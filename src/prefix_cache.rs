//! Content-addressed prefix cache over physical KV arena pages.
//!
//! The cache owns the arena page allocator. Slot 0 is an optional immutable
//! pinned prefix (`--prefix-file`) that is never evicted. Other cached prompt
//! prefixes are matched by longest common token prefix, verified by content
//! hash, and evicted LRU-style whenever a new key/value page is needed.
//!
//! Pages are reference-counted: a matching request shares the immutable
//! prefix pages and only allocates pages for the uncached tail. The total
//! resident KV bytes never exceed `arena_budget_bytes`; an allocation that
//! cannot be satisfied even after evicting all unpinned entries returns
//! [`InferError::KvBudgetExceeded`].

use crate::error::InferError;

/// FNV-1a content hash over a token sequence.
pub fn content_hash(tokens: &[u32]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for &token in tokens {
        for byte in token.to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    hash ^= tokens.len() as u64;
    hash.wrapping_mul(0x0000_0100_0000_01b3)
}

/// Snapshot of prefix-cache counters and memory usage.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CacheStats {
    /// Number of requests that consulted the cache.
    pub requests: u64,
    /// Number of requests that reused at least one prefix token.
    pub hits: u64,
    /// Total prompt tokens reused from cached KV pages.
    pub reused_tokens: u64,
    /// Total prompt tokens seen by cache-managed requests.
    pub prompt_tokens: u64,
    /// Number of unpinned cache entries evicted.
    pub evictions: u64,
    /// Arena page capacity.
    pub capacity_pages: usize,
    /// Pages currently unused.
    pub free_pages: usize,
    /// Pages currently referenced (pinned, cached or active).
    pub resident_pages: usize,
    /// Bytes currently referenced by the KV arena.
    pub resident_bytes: usize,
    /// Configured KV arena budget in bytes.
    pub budget_bytes: usize,
}

impl CacheStats {
    /// Reused prompt tokens divided by total prompt tokens (`0.0` when empty).
    pub fn token_hit_rate(&self) -> f64 {
        if self.prompt_tokens == 0 {
            0.0
        } else {
            self.reused_tokens as f64 / self.prompt_tokens as f64
        }
    }

    /// Requests with at least one reused prefix token divided by requests.
    pub fn request_hit_rate(&self) -> f64 {
        if self.requests == 0 {
            0.0
        } else {
            self.hits as f64 / self.requests as f64
        }
    }
}

struct PrefixEntry {
    tokens: Vec<u32>,
    pages: Vec<u32>,
    hash: u64,
    last_used: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MatchSource {
    Slot0,
    Entry(usize),
}

/// Bounded prefix cache and page allocator for a fixed number of KV pages.
pub struct PrefixCache {
    capacity_pages: usize,
    budget_bytes: usize,
    bytes_per_page: usize,
    page_refs: Vec<u32>,
    free_pages: Vec<u32>,
    active_pages: Vec<u32>,
    slot0: Option<PrefixEntry>,
    entries: Vec<PrefixEntry>,
    clock: u64,
    requests: u64,
    hits: u64,
    reused_tokens: u64,
    prompt_tokens: u64,
    evictions: u64,
}

impl std::fmt::Debug for PrefixCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PrefixCache")
            .field("capacity_pages", &self.capacity_pages)
            .field("budget_bytes", &self.budget_bytes)
            .field("stats", &self.stats())
            .finish()
    }
}

impl PrefixCache {
    /// Create a cache bounded to `capacity_pages * bytes_per_page` bytes.
    ///
    /// `capacity_pages * bytes_per_page` must fit within `budget_bytes`;
    /// otherwise the constructor returns [`InferError::KvBudgetExceeded`].
    pub fn new(
        capacity_pages: usize,
        budget_bytes: usize,
        bytes_per_page: usize,
    ) -> Result<Self, InferError> {
        if capacity_pages == 0 || bytes_per_page == 0 {
            return Err(InferError::InvalidConfig(
                "KV arena page count and page size must be positive".to_string(),
            ));
        }
        let requested = capacity_pages
            .checked_mul(bytes_per_page)
            .ok_or(InferError::Overflow("KV arena budget bytes"))?;
        if requested > budget_bytes {
            return Err(InferError::KvBudgetExceeded {
                requested_bytes: requested,
                budget_bytes,
                context: "KV arena exceeds arena_budget_bytes",
            });
        }
        let mut page_refs = Vec::new();
        page_refs
            .try_reserve_exact(capacity_pages)
            .map_err(|_| InferError::KvBudgetExceeded {
                requested_bytes: requested,
                budget_bytes,
                context: "prefix cache page table allocation",
            })?;
        page_refs.resize(capacity_pages, 0_u32);
        let mut free_pages = Vec::new();
        free_pages
            .try_reserve_exact(capacity_pages)
            .map_err(|_| InferError::KvBudgetExceeded {
                requested_bytes: requested,
                budget_bytes,
                context: "prefix cache free list allocation",
            })?;
        for page in 0..capacity_pages {
            free_pages.push(page as u32);
        }
        let mut active_pages = Vec::new();
        active_pages
            .try_reserve_exact(capacity_pages)
            .map_err(|_| InferError::KvBudgetExceeded {
                requested_bytes: requested,
                budget_bytes,
                context: "prefix cache active map allocation",
            })?;
        Ok(Self {
            capacity_pages,
            budget_bytes,
            bytes_per_page,
            page_refs,
            free_pages,
            active_pages,
            slot0: None,
            entries: Vec::new(),
            clock: 0,
            requests: 0,
            hits: 0,
            reused_tokens: 0,
            prompt_tokens: 0,
            evictions: 0,
        })
    }

    /// Number of token pages the cache can manage.
    pub fn capacity_pages(&self) -> usize {
        self.capacity_pages
    }

    /// Configured memory ceiling in bytes.
    pub fn budget_bytes(&self) -> usize {
        self.budget_bytes
    }

    /// Physical page ids for the active sequence, indexed by logical position.
    pub fn active_pages(&self) -> &[u32] {
        &self.active_pages
    }

    /// Current counters and memory usage.
    pub fn stats(&self) -> CacheStats {
        let free_pages = self.free_pages.len();
        let resident_pages = self.capacity_pages.saturating_sub(free_pages);
        CacheStats {
            requests: self.requests,
            hits: self.hits,
            reused_tokens: self.reused_tokens,
            prompt_tokens: self.prompt_tokens,
            evictions: self.evictions,
            capacity_pages: self.capacity_pages,
            free_pages,
            resident_pages,
            resident_bytes: resident_pages.saturating_mul(self.bytes_per_page),
            budget_bytes: self.budget_bytes,
        }
    }

    /// Whether slot 0 has a pinned prefix.
    pub fn has_pinned_prefix(&self) -> bool {
        self.slot0.is_some()
    }

    /// Pin the currently active pages as immutable slot 0.
    ///
    /// The caller must have populated the active pages with the KV of
    /// `tokens` (via [`Self::begin_pin`] and the model forward pass).
    pub fn commit_pinned(&mut self, tokens: Vec<u32>) -> Result<(), InferError> {
        if self.slot0.is_some() {
            return Err(InferError::InvalidConfig(
                "prefix cache slot 0 is already pinned".to_string(),
            ));
        }
        if tokens.is_empty() {
            return Err(InferError::InvalidArgument(
                "cannot pin an empty prefix".to_string(),
            ));
        }
        if tokens.len() != self.active_pages.len() {
            return Err(InferError::InvalidConfig(format!(
                "pinned prefix has {} tokens but {} active pages",
                tokens.len(),
                self.active_pages.len()
            )));
        }
        let mut pages = Vec::new();
        pages
            .try_reserve_exact(self.active_pages.len())
            .map_err(|_| self.budget_error(self.active_pages.len(), "pin slot 0 pages"))?;
        pages.extend_from_slice(&self.active_pages);
        let hash = content_hash(&tokens);
        self.clock += 1;
        let last_used = self.clock;
        // Ownership of the active references transfers to slot 0.
        self.active_pages.clear();
        self.slot0 = Some(PrefixEntry {
            tokens,
            pages,
            hash,
            last_used,
        });
        Ok(())
    }

    /// Allocate fresh pages for an uncached sequence (used to build slot 0).
    pub fn begin_pin(&mut self, token_count: usize) -> Result<(), InferError> {
        if self.slot0.is_some() {
            return Err(InferError::InvalidConfig(
                "prefix cache slot 0 is already pinned".to_string(),
            ));
        }
        if token_count == 0 {
            return Err(InferError::InvalidArgument(
                "prefix tokenized to zero tokens".to_string(),
            ));
        }
        self.release_active();
        let result = self.allocate_into_active(token_count, "pinned prefix");
        if result.is_err() {
            self.release_active();
        }
        result
    }

    /// Match the longest cached token prefix and prepare active pages for a
    /// sequence of `needed_len` tokens.
    ///
    /// Returns the number of leading prompt tokens whose KV pages were reused.
    /// Matching prefix pages are shared by reference; only the uncached tail
    /// allocates fresh pages. At least the last prompt token is always
    /// evaluated so the caller gets logits for sampling.
    pub fn begin_sequence(
        &mut self,
        prompt_tokens: &[u32],
        needed_len: usize,
    ) -> Result<usize, InferError> {
        if needed_len == 0 {
            return Err(InferError::InvalidArgument(
                "sequence length must be positive".to_string(),
            ));
        }
        if needed_len > self.capacity_pages {
            return Err(self.budget_error(needed_len, "sequence exceeds KV arena pages"));
        }
        self.release_active();
        let reuse_limit = prompt_tokens.len().saturating_sub(1).min(needed_len);
        let matched = self.find_longest_match(prompt_tokens, reuse_limit);
        let (source, reused) = match matched {
            Some(value) => value,
            None => (MatchSource::Slot0, 0),
        };
        let mut reused_pages = Vec::new();
        if reused > 0 {
            reused_pages
                .try_reserve_exact(reused)
                .map_err(|_| self.budget_error(reused, "prefix reuse map"))?;
        }
        if reused > 0 {
            let pages = match source {
                MatchSource::Slot0 => {
                    &self
                        .slot0
                        .as_ref()
                        .ok_or_else(|| InferError::InvalidConfig("missing pinned prefix".into()))?
                        .pages
                }
                MatchSource::Entry(index) => &self.entries[index].pages,
            };
            reused_pages.extend_from_slice(&pages[..reused]);
        }
        let allocation = (|| -> Result<(), InferError> {
            for &page in &reused_pages {
                self.retain_page(page)?;
                self.active_pages.push(page);
            }
            self.allocate_into_active(needed_len - reused, "prefix cache tail")?;
            Ok(())
        })();
        if let Err(error) = allocation {
            self.release_active();
            return Err(error);
        }
        self.clock += 1;
        match source {
            MatchSource::Slot0 => {
                if let Some(entry) = &mut self.slot0 {
                    entry.last_used = self.clock;
                }
            }
            MatchSource::Entry(index) => {
                if let Some(entry) = self.entries.get_mut(index) {
                    entry.last_used = self.clock;
                }
            }
        }
        self.requests += 1;
        self.prompt_tokens += prompt_tokens.len() as u64;
        self.reused_tokens += reused as u64;
        if reused > 0 {
            self.hits += 1;
        }
        Ok(reused)
    }

    /// Cache the active prompt prefix pages for future requests.
    ///
    /// The active references stay alive; the new entry takes its own
    /// references to the same immutable pages.
    pub fn cache_prompt(&mut self, tokens: &[u32]) -> Result<(), InferError> {
        if tokens.is_empty() {
            return Ok(());
        }
        if tokens.len() > self.active_pages.len() {
            return Err(InferError::InvalidConfig(format!(
                "cannot cache {} prompt tokens with only {} active pages",
                tokens.len(),
                self.active_pages.len()
            )));
        }
        let hash = content_hash(tokens);
        if let Some(entry) = &mut self.slot0 {
            if entry.tokens.as_slice() == tokens {
                self.clock += 1;
                entry.last_used = self.clock;
                return Ok(());
            }
        }
        for entry in &mut self.entries {
            if entry.tokens.as_slice() == tokens {
                self.clock += 1;
                entry.last_used = self.clock;
                return Ok(());
            }
        }
        let mut entry_tokens = Vec::new();
        entry_tokens
            .try_reserve_exact(tokens.len())
            .map_err(|_| self.budget_error(tokens.len(), "prefix token entry"))?;
        entry_tokens.extend_from_slice(tokens);
        let mut entry_pages = Vec::new();
        entry_pages
            .try_reserve_exact(tokens.len())
            .map_err(|_| self.budget_error(tokens.len(), "prefix page entry"))?;
        entry_pages.extend_from_slice(&self.active_pages[..tokens.len()]);
        self.entries
            .try_reserve(1)
            .map_err(|_| self.budget_error(tokens.len(), "prefix cache entry table"))?;
        for (index, &page) in entry_pages.iter().enumerate() {
            if let Err(error) = self.retain_page(page) {
                for &retained_page in &entry_pages[..index] {
                    self.release_page(retained_page);
                }
                return Err(error);
            }
        }
        self.clock += 1;
        let last_used = self.clock;
        self.entries.push(PrefixEntry {
            tokens: entry_tokens,
            pages: entry_pages,
            hash,
            last_used,
        });
        Ok(())
    }

    /// Release all pages referenced by the active sequence.
    pub fn release_active(&mut self) {
        while let Some(page) = self.active_pages.pop() {
            self.release_page(page);
        }
    }

    fn find_longest_match(
        &self,
        prompt_tokens: &[u32],
        max_len: usize,
    ) -> Option<(MatchSource, usize)> {
        if max_len == 0 {
            return None;
        }
        let mut best: Option<(MatchSource, usize)> = None;
        if let Some(entry) = &self.slot0 {
            if let Some(len) = self.match_entry(entry, prompt_tokens, max_len) {
                best = Some((MatchSource::Slot0, len));
            }
        }
        for (index, entry) in self.entries.iter().enumerate() {
            if let Some(len) = self.match_entry(entry, prompt_tokens, max_len) {
                if best.is_none_or(|(_, best_len)| len > best_len) {
                    best = Some((MatchSource::Entry(index), len));
                }
            }
        }
        best
    }

    fn match_entry(
        &self,
        entry: &PrefixEntry,
        prompt_tokens: &[u32],
        max_len: usize,
    ) -> Option<usize> {
        let limit = max_len.min(entry.tokens.len()).min(entry.pages.len());
        if limit == 0 {
            return None;
        }
        let mut len = 0usize;
        while len < limit && entry.tokens[len] == prompt_tokens[len] {
            len += 1;
        }
        if len == 0 {
            return None;
        }
        if content_hash(&entry.tokens[..len]) != content_hash(&prompt_tokens[..len]) {
            return None;
        }
        if entry.hash != content_hash(&entry.tokens) {
            return None;
        }
        Some(len)
    }

    fn allocate_into_active(
        &mut self,
        count: usize,
        context: &'static str,
    ) -> Result<(), InferError> {
        if count == 0 {
            return Ok(());
        }
        while self.free_pages.len() < count {
            self.evict_one()?;
        }
        for _ in 0..count {
            let page = self
                .free_pages
                .pop()
                .ok_or_else(|| self.budget_error(1, context))?;
            let slot = self.page_refs.get_mut(page as usize).ok_or_else(|| {
                InferError::InvalidConfig("prefix cache page index out of range".to_string())
            })?;
            if *slot != 0 {
                return Err(InferError::InvalidConfig(
                    "prefix cache free list page is still referenced".to_string(),
                ));
            }
            *slot = 1;
            self.active_pages.push(page);
        }
        Ok(())
    }

    fn evict_one(&mut self) -> Result<(), InferError> {
        let mut victim: Option<(usize, u64)> = None;
        for (index, entry) in self.entries.iter().enumerate() {
            if victim.is_none_or(|(_, oldest)| entry.last_used < oldest) {
                victim = Some((index, entry.last_used));
            }
        }
        let Some((index, _)) = victim else {
            return Err(InferError::KvBudgetExceeded {
                requested_bytes: self.bytes_per_page,
                budget_bytes: self.budget_bytes,
                context: "no evictable prefix cache entry (slot 0 is pinned)",
            });
        };
        let entry = self.entries.swap_remove(index);
        for &page in &entry.pages {
            self.release_page(page);
        }
        self.evictions += 1;
        Ok(())
    }

    fn retain_page(&mut self, page: u32) -> Result<(), InferError> {
        let slot = self.page_refs.get_mut(page as usize).ok_or_else(|| {
            InferError::InvalidConfig("prefix cache page index out of range".to_string())
        })?;
        *slot = slot
            .checked_add(1)
            .ok_or(InferError::Overflow("prefix cache page references"))?;
        Ok(())
    }

    fn release_page(&mut self, page: u32) {
        if let Some(slot) = self.page_refs.get_mut(page as usize) {
            if *slot > 0 {
                *slot -= 1;
                if *slot == 0 {
                    self.free_pages.push(page);
                }
            }
        }
    }

    fn budget_error(&self, requested_pages: usize, context: &'static str) -> InferError {
        InferError::KvBudgetExceeded {
            requested_bytes: requested_pages.saturating_mul(self.bytes_per_page),
            budget_bytes: self.budget_bytes,
            context,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_cache(pages: usize, bytes_per_page: usize) -> PrefixCache {
        PrefixCache::new(pages, pages * bytes_per_page, bytes_per_page).expect("cache")
    }

    #[test]
    fn constructor_rejects_capacity_above_budget() {
        let err = PrefixCache::new(4, 3 * 16, 16).expect_err("must reject budget overflow");
        assert!(matches!(err, InferError::KvBudgetExceeded { .. }));
        assert!(matches!(
            PrefixCache::new(0, 16, 16),
            Err(InferError::InvalidConfig(_))
        ));
    }

    #[test]
    fn content_hash_is_deterministic_and_sensitive() {
        assert_eq!(content_hash(&[1, 2, 3]), content_hash(&[1, 2, 3]));
        assert_ne!(content_hash(&[1, 2, 3]), content_hash(&[1, 2, 4]));
        assert_ne!(content_hash(&[1, 2]), content_hash(&[1, 2, 3]));
        assert_ne!(content_hash(&[]), content_hash(&[0]));
    }

    #[test]
    fn longest_prefix_match_reuses_pinned_slot0() {
        let mut cache = make_cache(8, 16);
        cache.begin_pin(3).expect("begin pin");
        cache.commit_pinned(vec![10, 20, 30]).expect("pin");
        assert!(cache.has_pinned_prefix());
        assert_eq!(cache.stats().resident_pages, 3);

        let reused = cache
            .begin_sequence(&[10, 20, 30, 40], 4)
            .expect("begin sequence");
        assert_eq!(reused, 3);
        assert_eq!(cache.active_pages().len(), 4);
        let stats = cache.stats();
        assert_eq!(stats.requests, 1);
        assert_eq!(stats.hits, 1);
        assert_eq!(stats.reused_tokens, 3);
        assert_eq!(stats.resident_pages, 4);
        cache.release_active();
        assert_eq!(cache.stats().resident_pages, 3);

        // Longer request reuses all 3 pinned tokens and appends fresh pages.
        let reused = cache
            .begin_sequence(&[10, 20, 30, 99, 100], 5)
            .expect("longer sequence");
        assert_eq!(reused, 3);
        cache.release_active();
    }

    #[test]
    fn last_prompt_token_is_always_evaluated() {
        let mut cache = make_cache(4, 16);
        cache.begin_pin(2).expect("begin pin");
        cache.commit_pinned(vec![1, 2]).expect("pin");
        let reused = cache.begin_sequence(&[1, 2], 2).expect("same prompt");
        assert_eq!(reused, 1);
        cache.release_active();
    }

    #[test]
    fn eviction_frees_lru_entries_but_never_slot0() {
        let mut cache = make_cache(4, 16);
        cache.begin_pin(2).expect("begin pin");
        cache.commit_pinned(vec![1, 2]).expect("pin");

        let reused = cache.begin_sequence(&[1, 2, 3], 3).expect("sequence 1");
        assert_eq!(reused, 2);
        cache.cache_prompt(&[1, 2, 3]).expect("cache prompt");
        cache.release_active();
        assert_eq!(cache.stats().resident_pages, 3);

        let reused = cache.begin_sequence(&[1, 2, 4], 3).expect("sequence 2");
        assert_eq!(reused, 2);
        cache.cache_prompt(&[1, 2, 4]).expect("cache prompt");
        cache.release_active();
        assert_eq!(cache.stats().resident_pages, 4);
        let before = cache.stats().evictions;

        let reused = cache
            .begin_sequence(&[1, 2, 5], 3)
            .expect("sequence 3 evicts");
        assert_eq!(reused, 2);
        assert!(cache.stats().evictions > before);
        cache.release_active();

        // Slot 0 remains pinned and matchable.
        let reused = cache
            .begin_sequence(&[1, 2, 6], 3)
            .expect("pinned still present");
        assert_eq!(reused, 2);
        cache.release_active();
        assert!(cache.has_pinned_prefix());
        assert!(cache.stats().resident_pages >= 2);
    }

    #[test]
    fn overflow_after_eviction_returns_budget_error() {
        let mut cache = make_cache(3, 32);
        cache.begin_pin(3).expect("pin all pages");
        cache.commit_pinned(vec![1, 2, 3]).expect("commit pin");
        let err = cache
            .begin_sequence(&[9, 8, 7], 3)
            .expect_err("pinned pages block allocation");
        assert!(matches!(err, InferError::KvBudgetExceeded { .. }));
        assert_eq!(cache.stats().free_pages, 0);

        let err = cache
            .begin_sequence(&[1, 2, 3], 4)
            .expect_err("needed_len above capacity");
        assert!(matches!(err, InferError::KvBudgetExceeded { .. }));
    }

    #[test]
    fn repeated_requests_do_not_leak_page_references() {
        let mut cache = make_cache(8, 16);
        cache.begin_pin(2).expect("pin");
        cache.commit_pinned(vec![5, 6]).expect("commit");
        for step in 0..50u32 {
            let prompt = [5, 6, step, step + 1];
            let reused = cache.begin_sequence(&prompt, 4).expect("begin");
            assert_eq!(reused, 2);
            cache.cache_prompt(&prompt).expect("cache prompt");
            cache.release_active();
            let stats = cache.stats();
            assert!(stats.resident_bytes <= stats.budget_bytes);
            assert_eq!(
                stats.resident_pages + stats.free_pages,
                stats.capacity_pages
            );
        }
    }

    #[test]
    fn duplicate_prompt_does_not_add_duplicate_entry() {
        let mut cache = make_cache(8, 16);
        cache.begin_pin(2).expect("pin");
        cache.commit_pinned(vec![1, 2]).expect("commit");
        let prompt = [1, 2, 3];
        for _ in 0..4 {
            let reused = cache.begin_sequence(&prompt, 3).expect("begin");
            assert_eq!(reused, 2);
            cache.cache_prompt(&prompt).expect("cache");
            cache.release_active();
        }
        let stats = cache.stats();
        assert_eq!(stats.requests, 4);
        assert_eq!(stats.hits, 4);
        assert_eq!(stats.evictions, 0);
        assert_eq!(stats.resident_pages, 3);
    }
}
