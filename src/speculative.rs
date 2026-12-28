//! Speculative draft/verify decoding paired with greedy-equivalent and exact
//! rejection sampling.
//!
//! A tiny draft model proposes a burst of `k` tokens; the main model verifies
//! them in a single batched CPU forward pass (or in a token-wise pass when
//! the main model is offloaded to Vulkan, where the existing shaders operate
//! one token at a time). Greedy (`temperature == 0`) output is bit-exact with
//! solo main-model decoding because every per-token kernel operation is the
//! same and performed in the same order. For positive temperatures the
//! accept/reject step uses exact speculative rejection sampling so the output
//! distribution matches the main model alone.
//!
//! Acceptance telemetry (`gamma = accepted / drafted`) feeds an adaptive
//! controller that shrinks `k` and, when acceptance stays below threshold,
//! falls back to solo decoding (`k = 0`) with zero drafting overhead.

use crate::error::InferError;
use crate::model::BatchScratch;
use crate::sampler::{sample_token, SeedRng};
use crate::{Engine, GenerateParams, GenerateResult};
use std::time::{Duration, Instant};

/// Default draft burst length.
pub const DEFAULT_DRAFT_K: usize = 4;
/// Maximum accepted draft burst length.
pub const MAX_DRAFT_K: usize = 32;
/// Default adaptive acceptance threshold below which `k` shrinks.
pub const DEFAULT_MIN_ACCEPTANCE: f32 = 0.35;

/// Parameters controlling speculative draft/verify decoding.
#[derive(Debug, Clone, PartialEq)]
pub struct SpecParams {
    /// Draft burst length (`1..=MAX_DRAFT_K`).
    pub draft_k: usize,
    /// Adaptive acceptance threshold in `[0, 1]` (or higher to force fallback).
    pub min_acceptance: f32,
    /// Whether acceptance drops shrink `k` and eventually fall back to solo.
    pub adaptive: bool,
}

impl Default for SpecParams {
    fn default() -> Self {
        Self {
            draft_k: DEFAULT_DRAFT_K,
            min_acceptance: DEFAULT_MIN_ACCEPTANCE,
            adaptive: true,
        }
    }
}

impl SpecParams {
    fn validate(&self) -> Result<(), InferError> {
        if self.draft_k == 0 || self.draft_k > MAX_DRAFT_K {
            return Err(InferError::InvalidArgument(format!(
                "draft_k {} must be between 1 and {MAX_DRAFT_K}",
                self.draft_k
            )));
        }
        if !self.min_acceptance.is_finite() || self.min_acceptance < 0.0 {
            return Err(InferError::InvalidArgument(format!(
                "min_acceptance {} must be finite and non-negative",
                self.min_acceptance
            )));
        }
        Ok(())
    }
}

/// Runtime telemetry for one speculative generation.
#[derive(Debug, Clone, PartialEq)]
pub struct SpecStats {
    /// Configured initial draft burst length.
    pub initial_k: usize,
    /// Adaptive `k` at the end of generation (`0` means solo fallback).
    pub final_k: usize,
    /// Draft tokens proposed across all bursts.
    pub drafted: u64,
    /// Draft tokens accepted by the main model.
    pub accepted: u64,
    /// Number of draft/verify bursts executed.
    pub bursts: u64,
    /// Bursts executed after the adaptive fallback to solo decoding.
    pub fallback_bursts: u64,
    /// Whether adaptive fallback to solo decoding was triggered.
    pub fallback: bool,
    /// Time spent in draft proposal forwards.
    pub draft_time: Duration,
    /// Time spent in main-model verification forwards.
    pub verify_time: Duration,
    /// Time spent catching the draft KV cache up to accepted tokens.
    pub catchup_time: Duration,
}

impl Default for SpecStats {
    fn default() -> Self {
        Self {
            initial_k: DEFAULT_DRAFT_K,
            final_k: DEFAULT_DRAFT_K,
            drafted: 0,
            accepted: 0,
            bursts: 0,
            fallback_bursts: 0,
            fallback: false,
            draft_time: Duration::ZERO,
            verify_time: Duration::ZERO,
            catchup_time: Duration::ZERO,
        }
    }
}

impl SpecStats {
    /// Acceptance rate `gamma = accepted / drafted` (`0.0` when no drafts).
    pub fn gamma(&self) -> f64 {
        if self.drafted == 0 {
            0.0
        } else {
            self.accepted as f64 / self.drafted as f64
        }
    }

    /// One-line telemetry summary printed by `--spec-stats`.
    pub fn summary(&self) -> String {
        format!(
            "drafted={} accepted={} gamma={:.4} bursts={} initial_k={} final_k={} \
             fallback={} fallback_bursts={} draft_ms={:.3} verify_ms={:.3} catchup_ms={:.3}",
            self.drafted,
            self.accepted,
            self.gamma(),
            self.bursts,
            self.initial_k,
            self.final_k,
            self.fallback,
            self.fallback_bursts,
            self.draft_time.as_secs_f64() * 1000.0,
            self.verify_time.as_secs_f64() * 1000.0,
            self.catchup_time.as_secs_f64() * 1000.0,
        )
    }
}

fn alloc_f32(len: usize, what: &'static str) -> Result<Vec<f32>, InferError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .map_err(|_| InferError::InvalidConfig(format!("cannot allocate {what}")))?;
    values.resize(len, 0.0_f32);
    Ok(values)
}

/// Softmax probabilities at `temperature` into `out`.
fn softmax_into(logits: &[f32], temperature: f32, out: &mut [f32]) -> Result<(), InferError> {
    if logits.is_empty() || out.len() != logits.len() {
        return Err(InferError::Numerical(
            "softmax input and output lengths mismatch".to_string(),
        ));
    }
    let mut max_value = f32::NEG_INFINITY;
    for (index, &value) in logits.iter().enumerate() {
        if !value.is_finite() {
            return Err(InferError::Numerical(format!(
                "logit {index} is not finite ({value})"
            )));
        }
        if value > max_value {
            max_value = value;
        }
    }
    let inverse_temperature = 1.0_f32 / temperature;
    let mut total = 0.0_f32;
    for (dst, &value) in out.iter_mut().zip(logits.iter()) {
        let weight = ((value - max_value) * inverse_temperature).exp();
        *dst = weight;
        total += weight;
    }
    if !total.is_finite() || total <= 0.0 {
        return Err(InferError::Numerical(
            "softmax normalization failed".to_string(),
        ));
    }
    let inverse_total = 1.0_f32 / total;
    for value in out.iter_mut() {
        *value *= inverse_total;
    }
    Ok(())
}

fn sample_probabilities(probs: &[f32], rng: &mut SeedRng) -> Result<u32, InferError> {
    if probs.is_empty() {
        return Err(InferError::Numerical(
            "cannot sample from empty probabilities".to_string(),
        ));
    }
    let mut total = 0.0_f32;
    for &p in probs {
        total += p;
    }
    if !total.is_finite() || total <= 0.0 {
        return Err(InferError::Numerical(
            "probability vector has invalid mass".to_string(),
        ));
    }
    let target = rng.next_f32() * total;
    let mut cumulative = 0.0_f32;
    let mut last = 0u32;
    for (index, &p) in probs.iter().enumerate() {
        cumulative += p;
        last = index as u32;
        if cumulative >= target {
            return Ok(last);
        }
    }
    Ok(last)
}

fn validate_spec_request(params: &GenerateParams, spec: &SpecParams) -> Result<(), InferError> {
    if params.max_tokens == 0 {
        return Err(InferError::InvalidArgument(
            "max_tokens must be greater than zero".to_string(),
        ));
    }
    if !params.temperature.is_finite() || params.temperature < 0.0 {
        return Err(InferError::InvalidArgument(format!(
            "temperature {} must be finite and non-negative",
            params.temperature
        )));
    }
    spec.validate()
}

impl Engine {
    /// Generate `params.max_tokens` tokens using `draft` for speculative draft
    /// proposals and `self` as the main target model.
    ///
    /// Both models must share a compatible tokenizer vocabulary. Greedy
    /// decoding (`params.temperature == 0.0`) is token-exact against
    /// [`Engine::generate`] on `self`; positive temperatures use exact
    /// speculative rejection sampling.
    pub fn generate_speculative<F: FnMut(&str)>(
        &self,
        draft: &Engine,
        prompt: &str,
        params: &GenerateParams,
        spec: &SpecParams,
        on_text: F,
    ) -> Result<GenerateResult, InferError> {
        validate_spec_request(params, spec)?;
        let prompt_ids = self.tokenizer.encode(prompt)?;
        if prompt_ids.is_empty() {
            return Err(InferError::InvalidArgument(
                "prompt tokenized to zero tokens".to_string(),
            ));
        }
        let draft_prompt_ids = draft.tokenizer.encode(prompt)?;
        if draft_prompt_ids != prompt_ids {
            return Err(InferError::InvalidConfig(
                "draft and main tokenizers disagree on the prompt".to_string(),
            ));
        }
        self.generate_speculative_ids(draft, &prompt_ids, params, spec, on_text)
    }

    /// Run speculative draft/verify decoding from pre-tokenized prompt ids.
    ///
    /// Mirrors [`Engine::generate_token_ids`] for prompts that embed
    /// tokenizer control tokens (such as ChatML `<|im_start|>` /
    /// `<|im_end|>`) which the byte-level BPE encoder cannot produce from
    /// plain text. Greedy output is token-exact against
    /// [`Engine::generate_token_ids`] on `self`.
    pub fn generate_token_ids_speculative<F: FnMut(&str)>(
        &self,
        draft: &Engine,
        prompt_ids: &[u32],
        params: &GenerateParams,
        spec: &SpecParams,
        on_text: F,
    ) -> Result<GenerateResult, InferError> {
        validate_spec_request(params, spec)?;
        if prompt_ids.is_empty() {
            return Err(InferError::InvalidArgument(
                "prompt tokenized to zero tokens".to_string(),
            ));
        }
        self.generate_speculative_ids(draft, prompt_ids, params, spec, on_text)
    }

    fn generate_speculative_ids<F: FnMut(&str)>(
        &self,
        draft: &Engine,
        prompt_ids: &[u32],
        params: &GenerateParams,
        spec: &SpecParams,
        mut on_text: F,
    ) -> Result<GenerateResult, InferError> {
        for &token in prompt_ids {
            if draft.tokenizer().token_text(token) != self.tokenizer.token_text(token) {
                return Err(InferError::InvalidConfig(
                    "draft and main tokenizers disagree on prompt token text".to_string(),
                ));
            }
        }
        let needed_len = prompt_ids
            .len()
            .checked_add(params.max_tokens - 1)
            .ok_or(InferError::Overflow("speculative generation capacity"))?;
        if needed_len > self.ctx_limit() {
            let runtime = self.runtime.borrow();
            return Err(InferError::KvBudgetExceeded {
                requested_bytes: needed_len.saturating_mul(runtime.arena.page_bytes()),
                budget_bytes: runtime.arena.total_bytes(),
                context: "prompt + max_tokens exceeds ctx_limit",
            });
        }
        if needed_len > draft.ctx_limit() {
            let runtime = draft.runtime.borrow();
            return Err(InferError::KvBudgetExceeded {
                requested_bytes: needed_len.saturating_mul(runtime.arena.page_bytes()),
                budget_bytes: runtime.arena.total_bytes(),
                context: "draft prompt + max_tokens exceeds draft ctx_limit",
            });
        }

        let bytes = self.mmap.as_slice();
        let draft_bytes = draft.mmap.as_slice();
        let vocab_size = self.config().vocab_size;
        let draft_vocab_size = draft.config().vocab_size;
        let mut main_runtime = self.runtime.borrow_mut();
        let mut draft_runtime = draft.runtime.borrow_mut();
        let crate::Runtime {
            arena: main_arena,
            prefix: main_prefix,
            scratch: main_scratch,
        } = &mut *main_runtime;
        let crate::Runtime {
            arena: draft_arena,
            prefix: draft_prefix,
            scratch: draft_scratch,
        } = &mut *draft_runtime;

        let prefill_start = Instant::now();
        let reused_main = main_prefix.begin_sequence(prompt_ids, needed_len)?;
        let reused_draft = match draft_prefix.begin_sequence(prompt_ids, needed_len) {
            Ok(reused) => reused,
            Err(error) => {
                main_prefix.release_active();
                return Err(error);
            }
        };
        let prefill_result = (|| -> Result<(), InferError> {
            crate::prefill_sequence(
                self,
                bytes,
                main_arena,
                main_prefix,
                main_scratch,
                prompt_ids,
                reused_main,
            )?;
            crate::prefill_sequence(
                draft,
                draft_bytes,
                draft_arena,
                draft_prefix,
                draft_scratch,
                prompt_ids,
                reused_draft,
            )?;
            Ok(())
        })();
        if let Err(error) = prefill_result {
            main_prefix.release_active();
            draft_prefix.release_active();
            return Err(error);
        }
        let prefill = prefill_start.elapsed();
        let initial_logits = main_scratch.logits.clone();

        let mut batch_scratch = BatchScratch::new(
            self.config(),
            main_arena.capacity(),
            spec.draft_k.saturating_add(1),
        )?;
        let use_gpu_main = self.model.gpu_layers() > 0;
        let mut draft_logits_buf = if params.temperature > 0.0 {
            alloc_f32(
                spec.draft_k
                    .checked_mul(draft_vocab_size)
                    .ok_or(InferError::Overflow("draft logits buffer"))?,
                "draft logits buffer",
            )?
        } else {
            Vec::new()
        };
        let mut target_probs = if params.temperature > 0.0 {
            alloc_f32(vocab_size, "target probability buffer")?
        } else {
            Vec::new()
        };
        let mut draft_probs = if params.temperature > 0.0 {
            alloc_f32(draft_vocab_size, "draft probability buffer")?
        } else {
            Vec::new()
        };
        let mut residual = if params.temperature > 0.0 {
            alloc_f32(vocab_size, "rejection residual buffer")?
        } else {
            Vec::new()
        };

        let mut rng = SeedRng::new(params.seed);
        let mut current_k = spec.draft_k;
        let mut adaptive_fallback = false;
        let mut window_drafted = 0u64;
        let mut window_accepted = 0u64;
        let mut stats = SpecStats {
            initial_k: spec.draft_k,
            final_k: spec.draft_k,
            ..SpecStats::default()
        };
        let mut all_tokens: Vec<u32> = Vec::new();
        all_tokens
            .try_reserve(
                prompt_ids
                    .len()
                    .saturating_add(params.max_tokens)
                    .saturating_add(spec.draft_k),
            )
            .map_err(|_| InferError::InvalidConfig("cannot allocate token sequence".to_string()))?;
        all_tokens.extend_from_slice(prompt_ids);
        let mut generated = Vec::new();
        generated.try_reserve(params.max_tokens).map_err(|_| {
            InferError::InvalidConfig("cannot allocate generated tokens".to_string())
        })?;
        let mut text = String::new();
        let mut pending_utf8: Vec<u8> = Vec::with_capacity(8);
        let mut raw_bytes: Vec<u8> = Vec::with_capacity(32);
        let mut drafts: Vec<u32> = Vec::with_capacity(spec.draft_k);
        let mut verify_inputs: Vec<u32> = Vec::with_capacity(spec.draft_k + 1);
        let mut main_fed = prompt_ids.len();
        let mut stopped = false;

        let decode_start = Instant::now();
        let decode_result = (|| -> Result<(), InferError> {
            while generated.len() < params.max_tokens && !stopped {
                let remaining = params.max_tokens - generated.len();
                let lag = all_tokens.len() - main_fed;
                if lag > 1 {
                    return Err(InferError::InvalidConfig(
                        "speculative main model fell more than one token behind".to_string(),
                    ));
                }
                let draft_budget = if adaptive_fallback {
                    0
                } else {
                    current_k.min(remaining.saturating_sub(1))
                };
                let k_eff = draft_budget;

                // 1. Draft burst: greedy argmax or sampled proposals.
                drafts.clear();
                let draft_start = Instant::now();
                for i in 0..k_eff {
                    if params.temperature > 0.0 {
                        let start = i * draft_vocab_size;
                        draft_logits_buf[start..start + draft_vocab_size]
                            .copy_from_slice(draft_scratch.logits.as_slice());
                    }
                    let proposed =
                        sample_token(&draft_scratch.logits, params.temperature, &mut rng)?;
                    if proposed as usize >= vocab_size {
                        return Err(InferError::InvalidConfig(format!(
                            "draft proposed token {proposed} outside main vocabulary {vocab_size}"
                        )));
                    }
                    drafts.push(proposed);
                    if i + 1 < k_eff {
                        let pos = all_tokens.len() + i;
                        draft.model.forward(
                            draft_bytes,
                            draft_arena,
                            draft_prefix.active_pages(),
                            draft_scratch,
                            proposed,
                            pos,
                        )?;
                    }
                }
                stats.draft_time += draft_start.elapsed();

                // 2. Main verification pass.
                verify_inputs.clear();
                if lag == 1 {
                    verify_inputs.push(all_tokens[main_fed]);
                }
                verify_inputs.extend_from_slice(&drafts);
                let input_count = verify_inputs.len();
                // Full GPU offload verifies the whole burst in one batched
                // GPU pass; partially offloaded GPUs keep the token-wise
                // early-stop path.
                let gpu_batch = use_gpu_main && self.model.gpu_batch_capable();
                let sequential = (use_gpu_main && !gpu_batch) || input_count <= 1;
                let sequential_greedy = sequential && params.temperature == 0.0;
                let verify_start = Instant::now();

                // 3. Accept drafts / choose the next token.
                let mut accepted = 0usize;
                let mut next_token = 0u32;
                let mut stop_in_draft = false;
                if sequential_greedy {
                    // Early-stop token-wise verification: the main model feeds
                    // exactly the token sequence solo greedy decoding would
                    // feed, so no rejected draft costs a main forward.
                    let mut fed = 0usize;
                    if lag == 1 {
                        let carry = all_tokens[main_fed];
                        self.model.forward(
                            bytes,
                            main_arena,
                            main_prefix.active_pages(),
                            main_scratch,
                            carry,
                            main_fed,
                        )?;
                        fed = 1;
                    }
                    for &draft_token in drafts.iter().take(k_eff) {
                        let logits: &[f32] = if fed == 0 {
                            &initial_logits
                        } else {
                            self.model.logits(main_scratch)
                        };
                        let predicted = sample_token(logits, 0.0, &mut rng)?;
                        if predicted == draft_token {
                            accepted += 1;
                            if self.tokenizer.is_stop_token(draft_token) {
                                stop_in_draft = true;
                                break;
                            }
                            let pos = main_fed + fed;
                            self.model.forward(
                                bytes,
                                main_arena,
                                main_prefix.active_pages(),
                                main_scratch,
                                draft_token,
                                pos,
                            )?;
                            fed += 1;
                        } else {
                            next_token = predicted;
                            break;
                        }
                    }
                    if !stop_in_draft && accepted == k_eff {
                        let logits: &[f32] = if fed == 0 {
                            &initial_logits
                        } else {
                            self.model.logits(main_scratch)
                        };
                        next_token = sample_token(logits, 0.0, &mut rng)?;
                    }
                } else {
                    if input_count > 0 {
                        if sequential {
                            for (offset, &token) in verify_inputs.iter().enumerate() {
                                self.model.forward(
                                    bytes,
                                    main_arena,
                                    main_prefix.active_pages(),
                                    main_scratch,
                                    token,
                                    main_fed + offset,
                                )?;
                                batch_scratch
                                    .logits_row_mut(offset)?
                                    .copy_from_slice(self.model.logits(main_scratch));
                            }
                        } else {
                            self.model.forward_batch(
                                bytes,
                                main_arena,
                                main_prefix.active_pages(),
                                &mut batch_scratch,
                                &verify_inputs,
                                main_fed,
                            )?;
                        }
                    }
                    if params.temperature == 0.0 {
                        for (i, &draft_token) in drafts.iter().enumerate().take(k_eff) {
                            let logits: &[f32] = if lag == 0 && i == 0 {
                                &initial_logits
                            } else if lag == 0 {
                                batch_scratch.logits_row(i - 1)?
                            } else {
                                batch_scratch.logits_row(i)?
                            };
                            let predicted = sample_token(logits, 0.0, &mut rng)?;
                            if predicted == draft_token {
                                accepted += 1;
                                if self.tokenizer.is_stop_token(draft_token) {
                                    stop_in_draft = true;
                                    break;
                                }
                            } else {
                                next_token = predicted;
                                break;
                            }
                        }
                        if !stop_in_draft && accepted == k_eff {
                            let logits: &[f32] = if input_count == 0 {
                                &initial_logits
                            } else {
                                batch_scratch.logits_row(input_count - 1)?
                            };
                            next_token = sample_token(logits, 0.0, &mut rng)?;
                        }
                    } else {
                        for (i, &draft_token) in drafts.iter().enumerate().take(k_eff) {
                            let logits: &[f32] = if lag == 0 && i == 0 {
                                &initial_logits
                            } else if lag == 0 {
                                batch_scratch.logits_row(i - 1)?
                            } else {
                                batch_scratch.logits_row(i)?
                            };
                            softmax_into(logits, params.temperature, &mut target_probs)?;
                            let q_start = i * draft_vocab_size;
                            softmax_into(
                                &draft_logits_buf[q_start..q_start + draft_vocab_size],
                                params.temperature,
                                &mut draft_probs,
                            )?;
                            let token = draft_token as usize;
                            if token >= vocab_size || token >= draft_vocab_size {
                                return Err(InferError::InvalidArgument(format!(
                                    "draft token {token} is outside vocabulary size {vocab_size}"
                                )));
                            }
                            let p_token = target_probs[token];
                            let q_token = draft_probs[token];
                            let accept = if q_token <= 0.0 {
                                true
                            } else {
                                let ratio = (p_token / q_token).min(1.0);
                                rng.next_f32() < ratio
                            };
                            if accept {
                                accepted += 1;
                                if self.tokenizer.is_stop_token(draft_token) {
                                    stop_in_draft = true;
                                    break;
                                }
                            } else {
                                let mut sum = 0.0_f32;
                                for ((dst, &p), &q) in residual
                                    .iter_mut()
                                    .zip(target_probs.iter())
                                    .zip(draft_probs.iter())
                                {
                                    let positive = (p - q).max(0.0);
                                    *dst = positive;
                                    sum += positive;
                                }
                                if sum <= 0.0 {
                                    next_token = sample_probabilities(&target_probs, &mut rng)?;
                                } else {
                                    let inverse = 1.0_f32 / sum;
                                    for value in residual.iter_mut() {
                                        *value *= inverse;
                                    }
                                    next_token = sample_probabilities(&residual, &mut rng)?;
                                }
                                break;
                            }
                        }
                        if !stop_in_draft && accepted == k_eff {
                            let logits: &[f32] = if input_count == 0 {
                                &initial_logits
                            } else {
                                batch_scratch.logits_row(input_count - 1)?
                            };
                            softmax_into(logits, params.temperature, &mut target_probs)?;
                            next_token = sample_probabilities(&target_probs, &mut rng)?;
                        }
                    }
                }
                stats.verify_time += verify_start.elapsed();

                stats.drafted += k_eff as u64;
                stats.accepted += accepted as u64;
                stats.bursts += 1;
                let old_len = all_tokens.len();
                for &token in drafts.iter().take(accepted) {
                    if self.tokenizer.is_stop_token(token) {
                        stopped = true;
                        break;
                    }
                    all_tokens.push(token);
                    generated.push(token);
                    raw_bytes.clear();
                    self.tokenizer.token_bytes_into(token, &mut raw_bytes)?;
                    crate::push_utf8_stream(&mut pending_utf8, &raw_bytes, &mut text, &mut on_text);
                }
                if !stopped && !stop_in_draft {
                    if self.tokenizer.is_stop_token(next_token) {
                        stopped = true;
                    } else {
                        all_tokens.push(next_token);
                        generated.push(next_token);
                        raw_bytes.clear();
                        self.tokenizer
                            .token_bytes_into(next_token, &mut raw_bytes)?;
                        crate::push_utf8_stream(
                            &mut pending_utf8,
                            &raw_bytes,
                            &mut text,
                            &mut on_text,
                        );
                    }
                }
                // 4. Adaptive controller based on measured acceptance.
                if k_eff > 0 {
                    window_drafted += k_eff as u64;
                    window_accepted += accepted as u64;
                    const ADAPT_WINDOW: u64 = 16;
                    if spec.adaptive && window_drafted >= ADAPT_WINDOW {
                        let window_gamma = window_accepted as f32 / window_drafted as f32;
                        window_drafted = 0;
                        window_accepted = 0;
                        if window_gamma < spec.min_acceptance && current_k > 0 {
                            current_k -= 1;
                            if current_k == 0 {
                                adaptive_fallback = true;
                                stats.fallback = true;
                            }
                        }
                    }
                }
                if adaptive_fallback && k_eff == 0 {
                    stats.fallback_bursts += 1;
                }

                if stopped {
                    break;
                }
                main_fed = old_len + accepted;

                // 5. Catch the draft KV cache up to the accepted prefix. Once
                // adaptive fallback selects solo decoding the draft model is
                // no longer consulted, so it pays zero per-token overhead.
                if !adaptive_fallback && generated.len() < params.max_tokens {
                    let catch_start = old_len + accepted.min(k_eff.saturating_sub(1));
                    let catchup_start = Instant::now();
                    for (offset, &token) in all_tokens[catch_start..].iter().enumerate() {
                        let pos = catch_start + offset;
                        draft.model.forward(
                            draft_bytes,
                            draft_arena,
                            draft_prefix.active_pages(),
                            draft_scratch,
                            token,
                            pos,
                        )?;
                    }
                    stats.catchup_time += catchup_start.elapsed();
                }
            }
            if !pending_utf8.is_empty() {
                let tail = String::from_utf8_lossy(&pending_utf8).into_owned();
                if !tail.is_empty() {
                    text.push_str(&tail);
                    on_text(&tail);
                }
            }
            Ok(())
        })();

        if let Err(error) = decode_result {
            main_prefix.release_active();
            draft_prefix.release_active();
            return Err(error);
        }
        if let Err(error) = main_prefix.cache_prompt(prompt_ids) {
            main_prefix.release_active();
            draft_prefix.release_active();
            return Err(error);
        }
        if let Err(error) = draft_prefix.cache_prompt(prompt_ids) {
            main_prefix.release_active();
            draft_prefix.release_active();
            return Err(error);
        }
        main_prefix.release_active();
        draft_prefix.release_active();
        let decode = decode_start.elapsed();
        stats.final_k = current_k;

        Ok(GenerateResult {
            prompt_tokens: prompt_ids.len(),
            tokens: generated,
            text,
            prefill,
            decode,
            prefix_reused_tokens: reused_main,
            prefix_hit: reused_main > 0,
            spec: Some(stats),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(not(debug_assertions))]
    use crate::{EngineOptions, KvQuant};

    #[cfg(not(debug_assertions))]
    const REAL_MODEL: &str =
        "/home/cmarin78/Documents/Projects/Antigravity/light-reasoning/models/qwen2.5-0.5b-instruct-q8_0.gguf";

    #[test]
    fn spec_params_validation_and_telemetry_gamma() {
        assert!(SpecParams::default().validate().is_ok());
        assert!(SpecParams {
            draft_k: 0,
            ..SpecParams::default()
        }
        .validate()
        .is_err());
        assert!(SpecParams {
            draft_k: MAX_DRAFT_K + 1,
            ..SpecParams::default()
        }
        .validate()
        .is_err());
        assert!(SpecParams {
            min_acceptance: f32::NAN,
            ..SpecParams::default()
        }
        .validate()
        .is_err());
        let stats = SpecStats {
            drafted: 20,
            accepted: 13,
            ..SpecStats::default()
        };
        assert!((stats.gamma() - 0.65).abs() < 1e-9);
        assert!(SpecStats::default().summary().contains("gamma=0.0000"));
    }

    #[test]
    fn softmax_and_sampling_helpers_are_deterministic() {
        let logits = [1.0_f32, 2.0, 3.0];
        let mut probs = [0.0_f32; 3];
        softmax_into(&logits, 1.0, &mut probs).expect("softmax");
        let sum: f32 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5);
        assert!(probs[0] < probs[1] && probs[1] < probs[2]);
        let mut rng_a = SeedRng::new(7);
        let mut rng_b = SeedRng::new(7);
        let a = sample_probabilities(&probs, &mut rng_a).expect("sample");
        let b = sample_probabilities(&probs, &mut rng_b).expect("sample");
        assert_eq!(a, b);
        assert!(softmax_into(&logits, 1.0, &mut [0.0_f32; 2]).is_err());
    }

    #[cfg(not(debug_assertions))]
    fn open_pair() -> Option<(Engine, Engine)> {
        if !std::path::Path::new(REAL_MODEL).exists() {
            eprintln!("skipping speculative test: {REAL_MODEL} not found");
            return None;
        }
        let options = EngineOptions {
            ctx_limit: 128,
            kv_quant: KvQuant::F32,
            ..EngineOptions::default()
        };
        let main = Engine::open_with_options(REAL_MODEL, options.clone()).expect("open main");
        let draft = Engine::open_with_options(REAL_MODEL, options).expect("open draft");
        Some((main, draft))
    }

    #[cfg(not(debug_assertions))]
    #[test]
    fn greedy_speculative_matches_solo_token_for_token() {
        let Some((main, draft)) = open_pair() else {
            return;
        };
        let prompt = "The capital of France is";
        let params = GenerateParams {
            max_tokens: 12,
            temperature: 0.0,
            seed: 42,
        };
        let solo = main.generate(prompt, &params, |_| {}).expect("solo");
        for k in [1usize, 4, 6] {
            let spec_params = SpecParams {
                draft_k: k,
                adaptive: false,
                ..SpecParams::default()
            };
            let mut streamed = String::new();
            let speculative = main
                .generate_speculative(&draft, prompt, &params, &spec_params, |piece| {
                    streamed.push_str(piece)
                })
                .expect("speculative");
            assert_eq!(speculative.tokens, solo.tokens, "k={k} tokens differ");
            assert_eq!(speculative.text, solo.text, "k={k} text differs");
            assert_eq!(streamed, solo.text, "k={k} streamed text differs");
            let stats = speculative.spec.expect("spec stats");
            assert_eq!(stats.initial_k, k);
            assert_eq!(stats.final_k, k);
            assert!(stats.bursts > 0);
            assert_eq!(stats.accepted, stats.drafted, "draft==main accepts all");
            assert!((stats.gamma() - 1.0).abs() < 1e-9);
        }
    }

    #[cfg(not(debug_assertions))]
    #[test]
    fn greedy_speculative_exact_with_prefix_reuse_and_fallback() {
        if !std::path::Path::new(REAL_MODEL).exists() {
            eprintln!("skipping speculative test: {REAL_MODEL} not found");
            return;
        }
        let options = EngineOptions {
            ctx_limit: 256,
            kv_quant: KvQuant::F32,
            ..EngineOptions::default()
        };
        let main = Engine::open_with_options(REAL_MODEL, options.clone()).expect("open main");
        let draft = Engine::open_with_options(REAL_MODEL, options).expect("open draft");
        let prefix = "You are a deterministic engineering assistant. Follow these rules.\n";
        main.pin_prefix(prefix).expect("pin main prefix");
        draft.pin_prefix(prefix).expect("pin draft prefix");
        let prompt = format!("{prefix}Name three metrics a local inference server should record.");
        let params = GenerateParams {
            max_tokens: 128,
            temperature: 0.0,
            seed: 42,
        };
        let solo = main.generate(&prompt, &params, |_| {}).expect("solo");
        let spec_params = SpecParams {
            draft_k: 4,
            min_acceptance: 1.5,
            adaptive: true,
        };
        let speculative = main
            .generate_speculative(&draft, &prompt, &params, &spec_params, |_| {})
            .expect("speculative");
        assert_eq!(speculative.tokens, solo.tokens);
        assert_eq!(speculative.text, solo.text);
        assert!(speculative.prefix_hit);
        assert!(speculative.prefix_reused_tokens > 0);
        let stats = speculative.spec.expect("spec stats");
        assert!(stats.fallback, "high threshold must trigger solo fallback");
        assert!(stats.final_k < 4);
        assert!(stats.fallback_bursts > 0);
    }

    #[cfg(not(debug_assertions))]
    #[test]
    fn batched_forward_logits_match_solo_forward() {
        if !std::path::Path::new(REAL_MODEL).exists() {
            eprintln!("skipping batch forward test: {REAL_MODEL} not found");
            return;
        }
        let options = EngineOptions {
            ctx_limit: 64,
            kv_quant: KvQuant::F32,
            ..EngineOptions::default()
        };
        let batched = Engine::open_with_options(REAL_MODEL, options.clone()).expect("open batched");
        let solo = Engine::open_with_options(REAL_MODEL, options).expect("open solo");
        let prompt = "The capital of France is";
        let prompt_ids = batched.tokenize(prompt).expect("tokenize");
        let drafts = vec![prompt_ids[1], prompt_ids[2], prompt_ids[3], prompt_ids[4]];
        let start_pos = prompt_ids.len();
        let needed_len = start_pos + drafts.len();

        let mut batch_runtime = batched.runtime.borrow_mut();
        let crate::Runtime {
            arena: batch_arena,
            prefix: batch_prefix,
            scratch: batch_scratch_single,
        } = &mut *batch_runtime;
        let reused = batch_prefix
            .begin_sequence(&prompt_ids, needed_len)
            .expect("begin batch sequence");
        for (pos, &token) in prompt_ids.iter().enumerate().skip(reused) {
            batched
                .model
                .forward(
                    batched.mmap.as_slice(),
                    batch_arena,
                    batch_prefix.active_pages(),
                    batch_scratch_single,
                    token,
                    pos,
                )
                .expect("batch prefill");
        }
        let mut batch_scratch =
            BatchScratch::new(&batched.config(), batch_arena.capacity(), drafts.len())
                .expect("batch scratch");
        batched
            .model
            .forward_batch(
                batched.mmap.as_slice(),
                batch_arena,
                batch_prefix.active_pages(),
                &mut batch_scratch,
                &drafts,
                start_pos,
            )
            .expect("batched forward");
        let batch_logits: Vec<Vec<f32>> = (0..drafts.len())
            .map(|index| batch_scratch.logits_row(index).expect("row").to_vec())
            .collect();
        batch_prefix.release_active();
        drop(batch_runtime);

        let mut solo_runtime = solo.runtime.borrow_mut();
        let crate::Runtime {
            arena: solo_arena,
            prefix: solo_prefix,
            scratch: solo_scratch,
        } = &mut *solo_runtime;
        let reused = solo_prefix
            .begin_sequence(&prompt_ids, needed_len)
            .expect("begin solo sequence");
        for (pos, &token) in prompt_ids.iter().enumerate().skip(reused) {
            solo.model
                .forward(
                    solo.mmap.as_slice(),
                    solo_arena,
                    solo_prefix.active_pages(),
                    solo_scratch,
                    token,
                    pos,
                )
                .expect("solo prefill");
        }
        for (offset, &token) in drafts.iter().enumerate() {
            solo.model
                .forward(
                    solo.mmap.as_slice(),
                    solo_arena,
                    solo_prefix.active_pages(),
                    solo_scratch,
                    token,
                    start_pos + offset,
                )
                .expect("solo decode");
            let expected = solo.model.logits(solo_scratch);
            let actual = &batch_logits[offset];
            assert_eq!(actual.len(), expected.len());
            let max_diff = actual
                .iter()
                .zip(expected.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert_eq!(
                max_diff, 0.0,
                "batched logits drift at draft token {offset}: {max_diff}"
            );
        }
        solo_prefix.release_active();
    }

    #[cfg(not(debug_assertions))]
    #[test]
    fn gpu_sequential_speculative_matches_solo_token_for_token() {
        let _guard = crate::GPU_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if !std::path::Path::new(REAL_MODEL).exists() {
            eprintln!("skipping GPU speculative test: {REAL_MODEL} not found");
            return;
        }
        let available = crate::vulkan::probe_devices().is_ok_and(|devices| {
            devices
                .iter()
                .any(|device| device.compute_queue_family.is_some() && !device.is_software)
        });
        if !available {
            eprintln!("skipping GPU speculative test: no compute device");
            return;
        }
        let gpu_options = EngineOptions {
            ctx_limit: 128,
            kv_quant: KvQuant::F32,
            device: crate::DeviceMode::Vulkan,
            ..EngineOptions::default()
        };
        let cpu_options = EngineOptions {
            ctx_limit: 128,
            kv_quant: KvQuant::F32,
            ..EngineOptions::default()
        };
        let main = Engine::open_with_options(REAL_MODEL, gpu_options).expect("open gpu main");
        let draft = Engine::open_with_options(REAL_MODEL, cpu_options).expect("open cpu draft");
        assert!(main.model().gpu_layers() > 0);
        let prompt = "The capital of France is";
        let params = GenerateParams {
            max_tokens: 12,
            temperature: 0.0,
            seed: 42,
        };
        let solo = main.generate(prompt, &params, |_| {}).expect("solo gpu");
        let spec_params = SpecParams {
            draft_k: 4,
            adaptive: false,
            ..SpecParams::default()
        };
        let speculative = main
            .generate_speculative(&draft, prompt, &params, &spec_params, |_| {})
            .expect("gpu speculative");
        assert_eq!(speculative.tokens, solo.tokens);
        assert_eq!(speculative.text, solo.text);
        let stats = speculative.spec.expect("spec stats");
        assert!(stats.bursts > 0);
        assert_eq!(stats.accepted, stats.drafted);
    }

    #[cfg(not(debug_assertions))]
    #[test]
    fn speculative_temperature_sampling_is_well_formed() {
        let Some((main, draft)) = open_pair() else {
            return;
        };
        let params = GenerateParams {
            max_tokens: 8,
            temperature: 0.7,
            seed: 42,
        };
        let spec_params = SpecParams {
            draft_k: 3,
            adaptive: false,
            ..SpecParams::default()
        };
        let result = main
            .generate_speculative(
                &draft,
                "The capital of France is",
                &params,
                &spec_params,
                |_| {},
            )
            .expect("temperature speculative");
        assert!(!result.tokens.is_empty());
        assert!(result.tokens.len() <= 8);
        assert!(!result.text.is_empty());
        let stats = result.spec.expect("spec stats");
        assert!(stats.drafted > 0);
    }
}
