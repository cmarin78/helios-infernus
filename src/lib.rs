//! `helios-infer` — zero-dependency GGUF loader and CPU quantized inference.
//!
//! Public entry point: [`Engine::open`] maps a GGUF file read-only and builds
//! the model, tokenizer and broadcast structure. All parsing is fail-closed
//! and returns [`InferError`] instead of panicking on malformed input.

pub mod dispatcher;
pub mod error;
pub mod gguf;
pub mod json;
pub mod kv_arena;
pub mod mmap;
pub mod model;
pub mod prefix_cache;
pub mod quant;
pub mod sampler;
pub mod server;
pub mod speculative;
pub mod ternary;
pub mod tokenizer;
pub mod vulkan;

pub use dispatcher::{SlotKind, SlotSpec, ThroughputDispatcher};
pub use error::InferError;
pub use kv_arena::{KvQuant, DEFAULT_CTX_LIMIT, MAX_CTX_LIMIT};
pub use model::ModelConfig;
pub use prefix_cache::{CacheStats, PrefixCache};
pub use speculative::{SpecParams, SpecStats};
pub use tokenizer::Tokenizer;
pub use vulkan::{DeviceMode, GpuLayers, DEFAULT_VRAM_BUDGET_BYTES};

use crate::gguf::Gguf;
use crate::kv_arena::KvArena;
use crate::mmap::Mmap;
use crate::model::{BatchScratch, ForwardScratch, Model, MAX_BATCH_TOKENS};
use crate::sampler::{sample_token, SeedRng};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::time::{Duration, Instant};

#[cfg(test)]
pub(crate) static GPU_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Summary printed by `helios-infer info`.
#[derive(Debug, Clone)]
pub struct EngineInfo {
    /// Model path passed to [`Engine::open`].
    pub path: String,
    /// File size in bytes.
    pub file_size: u64,
    /// GGUF version.
    pub gguf_version: u32,
    /// Number of tensors in the tensor table.
    pub tensor_count: usize,
    /// Tensor count per weight type name.
    pub tensor_type_counts: BTreeMap<String, usize>,
    /// Architecture (`qwen2` or `llama`).
    pub architecture: String,
    /// Optional `general.name`.
    pub name: Option<String>,
    /// Optional `general.file_type`.
    pub file_type: Option<u32>,
    /// Number of transformer blocks.
    pub layers: usize,
    /// Declared context length.
    pub context_length: usize,
    /// Embedding width.
    pub embedding_length: usize,
    /// Feed-forward width.
    pub feed_forward_length: usize,
    /// Query heads.
    pub heads: usize,
    /// Key/value heads.
    pub heads_kv: usize,
    /// Head dimension.
    pub head_dim: usize,
    /// RoPE frequency base.
    pub rope_theta: f32,
    /// RMSNorm epsilon.
    pub rms_eps: f32,
    /// Vocabulary size.
    pub vocab_size: usize,
}

/// Runtime KV and prefix-cache buffers pre-allocated at model load.
struct Runtime {
    arena: KvArena,
    prefix: PrefixCache,
    scratch: ForwardScratch,
}

/// Options controlling the bounded KV arena, prefix cache and compute backend.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineOptions {
    /// Token capacity of the pre-allocated KV arena (`1..=32768`).
    pub ctx_limit: usize,
    /// KV storage format (`f32`, `f16` or `Q8_0`).
    pub kv_quant: KvQuant,
    /// Compute backend selector (`cpu`, `vulkan` or `auto`).
    pub device: DeviceMode,
    /// Number of transformer layers offloaded to Vulkan.
    pub gpu_layers: GpuLayers,
    /// Soft VRAM budget enforced by the Vulkan backend.
    pub vram_budget_bytes: u64,
    /// Optional Vulkan physical-device selector (numeric index or
    /// case-insensitive name substring). When set, backend failures never
    /// fall back to CPU.
    pub gpu_device: Option<String>,
}

impl Default for EngineOptions {
    fn default() -> Self {
        Self {
            ctx_limit: DEFAULT_CTX_LIMIT,
            kv_quant: KvQuant::default(),
            device: DeviceMode::Cpu,
            gpu_layers: GpuLayers::Auto,
            vram_budget_bytes: DEFAULT_VRAM_BUDGET_BYTES,
            gpu_device: None,
        }
    }
}

/// A loaded model: read-only mapping, parsed GGUF, decoder and tokenizer.
pub struct Engine {
    path: String,
    mmap: Mmap,
    gguf: Gguf,
    model: Model,
    tokenizer: Tokenizer,
    runtime: RefCell<Runtime>,
    backend_note: Option<String>,
}

impl Engine {
    /// Map `path`, parse the GGUF header and tensor table, and build the
    /// tokenizer, decoder, bounded KV arena and prefix cache with defaults.
    pub fn open(path: &str) -> Result<Self, InferError> {
        Self::open_with_options(path, EngineOptions::default())
    }

    /// Like [`Self::open`], but with an explicit KV arena context ceiling and
    /// KV storage format.
    pub fn open_with_options(path: &str, options: EngineOptions) -> Result<Self, InferError> {
        let mmap = Mmap::open(path)?;
        let mut gguf = Gguf::parse(mmap.as_slice())?;
        let tokenizer = Tokenizer::from_gguf(&mut gguf)?;
        let mut model = Model::from_gguf(&gguf, mmap.as_slice())?;
        let arena = KvArena::new(&model.config, options.ctx_limit, options.kv_quant)?;
        let prefix = PrefixCache::new(arena.capacity(), arena.total_bytes(), arena.page_bytes())?;
        let scratch = ForwardScratch::new(&model.config, arena.capacity())?;
        if options.gpu_device.is_some() && options.device == DeviceMode::Cpu {
            return Err(InferError::InvalidArgument(
                "gpu device selector requires --device vulkan or auto".to_string(),
            ));
        }
        let mut backend_note = None;
        if options.device != DeviceMode::Cpu {
            let layers = options.gpu_layers.resolve(model.config.n_layers);
            if layers == 0 && options.gpu_device.is_some() {
                return Err(InferError::InvalidArgument(
                    "gpu device selector requires at least one offloaded layer".to_string(),
                ));
            }
            if layers > 0 {
                match vulkan::GpuBackend::new(
                    &model,
                    mmap.as_slice(),
                    arena.capacity(),
                    layers,
                    options.vram_budget_bytes,
                    options.gpu_device.as_deref(),
                ) {
                    Ok(gpu) => model.attach_gpu(gpu),
                    Err(error) => {
                        if matches!(&error, InferError::VramBudgetExceeded { .. })
                            || options.device == DeviceMode::Vulkan
                            || options.gpu_device.is_some()
                        {
                            return Err(error);
                        }
                        backend_note = Some(format!(
                            "vulkan backend unavailable, falling back to CPU: {error}"
                        ));
                    }
                }
            }
        }
        Ok(Self {
            path: path.to_string(),
            mmap,
            gguf,
            model,
            tokenizer,
            runtime: RefCell::new(Runtime {
                arena,
                prefix,
                scratch,
            }),
            backend_note,
        })
    }

    /// Note recorded when `--device auto` fell back to the CPU path.
    pub fn backend_note(&self) -> Option<&str> {
        self.backend_note.as_deref()
    }

    /// KV storage format selected for this engine.
    pub fn kv_quant(&self) -> KvQuant {
        self.runtime.borrow().arena.quant()
    }

    /// Configured KV context ceiling in tokens.
    pub fn ctx_limit(&self) -> usize {
        self.runtime.borrow().arena.capacity()
    }

    /// Snapshot of prefix-cache counters and KV arena usage.
    pub fn cache_stats(&self) -> CacheStats {
        self.runtime.borrow().prefix.stats()
    }

    /// Pin `text` as immutable prefix slot 0.
    ///
    /// The prefix is tokenized and evaluated once; its KV pages stay pinned in
    /// the arena for every subsequent request whose prompt starts with it.
    pub fn pin_prefix(&self, text: &str) -> Result<usize, InferError> {
        let tokens = self.tokenizer.encode(text)?;
        if tokens.is_empty() {
            return Err(InferError::InvalidArgument(
                "prefix tokenized to zero tokens".to_string(),
            ));
        }
        let token_count = tokens.len();
        let bytes = self.mmap.as_slice();
        let mut runtime = self.runtime.borrow_mut();
        let Runtime {
            arena,
            prefix,
            scratch,
        } = &mut *runtime;
        prefix.begin_pin(token_count)?;
        let forward_result = prefill_sequence(self, bytes, arena, prefix, scratch, &tokens, 0);
        if let Err(error) = forward_result {
            prefix.release_active();
            return Err(error);
        }
        if let Err(error) = prefix.commit_pinned(tokens) {
            prefix.release_active();
            return Err(error);
        }
        Ok(token_count)
    }

    /// Path of the mapped model.
    pub fn path(&self) -> &str {
        &self.path
    }

    /// File size in bytes.
    pub fn file_size(&self) -> u64 {
        self.mmap.len() as u64
    }

    /// Decoder model.
    pub fn model(&self) -> &Model {
        &self.model
    }

    /// Model hyperparameters.
    pub fn config(&self) -> &ModelConfig {
        &self.model.config
    }

    /// Embedded tokenizer.
    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    /// Summary metadata for the `info` command.
    pub fn info(&self) -> EngineInfo {
        let mut tensor_type_counts = BTreeMap::new();
        for tensor in &self.gguf.tensors {
            *tensor_type_counts
                .entry(tensor.ty.name().to_string())
                .or_insert(0) += 1;
        }
        let config = &self.model.config;
        EngineInfo {
            path: self.path.clone(),
            file_size: self.mmap.len() as u64,
            gguf_version: self.gguf.version,
            tensor_count: self.gguf.tensor_count,
            tensor_type_counts,
            architecture: config.architecture.clone(),
            name: config.name.clone(),
            file_type: config.file_type,
            layers: config.n_layers,
            context_length: config.context_length,
            embedding_length: config.n_embd,
            feed_forward_length: config.n_ff,
            heads: config.n_head,
            heads_kv: config.n_head_kv,
            head_dim: config.head_dim,
            rope_theta: config.rope_theta,
            rms_eps: config.rms_eps,
            vocab_size: config.vocab_size,
        }
    }

    /// Tokenize `text` with the embedded BPE tokenizer.
    pub fn tokenize(&self, text: &str) -> Result<Vec<u32>, InferError> {
        self.tokenizer.encode(text)
    }

    /// Run greedy or seeded sampling generation for `params.max_tokens`.
    ///
    /// `on_text` receives decoded text pieces as tokens are produced.
    pub fn generate<F: FnMut(&str)>(
        &self,
        prompt: &str,
        params: &GenerateParams,
        on_text: F,
    ) -> Result<GenerateResult, InferError> {
        validate_generate_params(params)?;
        let prompt_ids = self.tokenizer.encode(prompt)?;
        self.generate_token_ids(&prompt_ids, params, on_text)
    }

    /// Run greedy or seeded sampling generation from pre-tokenized prompt ids.
    ///
    /// This is the entry point for prompts that embed tokenizer control tokens
    /// (such as ChatML `<|im_start|>` / `<|im_end|>`) which the byte-level BPE
    /// encoder cannot produce by merging plain text. `on_text` receives decoded
    /// text pieces as tokens are produced.
    pub fn generate_token_ids<F: FnMut(&str)>(
        &self,
        prompt_ids: &[u32],
        params: &GenerateParams,
        mut on_text: F,
    ) -> Result<GenerateResult, InferError> {
        validate_generate_params(params)?;
        if prompt_ids.is_empty() {
            return Err(InferError::InvalidArgument(
                "prompt tokenized to zero tokens".to_string(),
            ));
        }
        let bytes = self.mmap.as_slice();
        let mut runtime = self.runtime.borrow_mut();
        let Runtime {
            arena,
            prefix,
            scratch,
        } = &mut *runtime;
        let context_limit = arena.capacity();
        let prompt_tokens = prompt_ids.len();
        if prompt_tokens > context_limit {
            return Err(InferError::KvBudgetExceeded {
                requested_bytes: prompt_tokens.saturating_mul(arena.page_bytes()),
                budget_bytes: arena.total_bytes(),
                context: "prompt exceeds ctx_limit",
            });
        }
        let needed_len = prompt_tokens
            .checked_add(params.max_tokens - 1)
            .ok_or(InferError::Overflow("generation capacity"))?;
        if needed_len > context_limit {
            return Err(InferError::KvBudgetExceeded {
                requested_bytes: needed_len.saturating_mul(arena.page_bytes()),
                budget_bytes: arena.total_bytes(),
                context: "prompt + max_tokens exceeds ctx_limit",
            });
        }

        let prefill_start = Instant::now();
        let reused = prefix.begin_sequence(prompt_ids, needed_len)?;
        let prefill_result =
            prefill_sequence(self, bytes, arena, prefix, scratch, prompt_ids, reused);
        if let Err(error) = prefill_result {
            prefix.release_active();
            return Err(error);
        }
        let prefill = prefill_start.elapsed();
        let mut pos = prompt_tokens;

        let decode_start = Instant::now();
        let decode_result = (|| -> Result<(Vec<u32>, String), InferError> {
            let mut rng = SeedRng::new(params.seed);
            let mut generated = Vec::with_capacity(params.max_tokens);
            let mut text = String::new();
            let mut pending: Vec<u8> = Vec::with_capacity(8);
            let mut raw_bytes: Vec<u8> = Vec::with_capacity(32);
            for step in 0..params.max_tokens {
                let token = sample_token(self.model.logits(scratch), params.temperature, &mut rng)?;
                if self.tokenizer.is_stop_token(token) {
                    break;
                }
                generated.push(token);
                raw_bytes.clear();
                self.tokenizer.token_bytes_into(token, &mut raw_bytes)?;
                push_utf8_stream(&mut pending, &raw_bytes, &mut text, &mut on_text);
                if step + 1 < params.max_tokens {
                    self.model
                        .forward(bytes, arena, prefix.active_pages(), scratch, token, pos)?;
                    pos += 1;
                }
            }
            if !pending.is_empty() {
                let tail = String::from_utf8_lossy(&pending).into_owned();
                if !tail.is_empty() {
                    text.push_str(&tail);
                    on_text(&tail);
                }
            }
            Ok((generated, text))
        })();
        let (generated, text) = match decode_result {
            Ok(value) => value,
            Err(error) => {
                prefix.release_active();
                return Err(error);
            }
        };
        if let Err(error) = prefix.cache_prompt(prompt_ids) {
            prefix.release_active();
            return Err(error);
        }
        prefix.release_active();
        let decode = decode_start.elapsed();

        Ok(GenerateResult {
            prompt_tokens,
            tokens: generated,
            text,
            prefill,
            decode,
            prefix_reused_tokens: reused,
            prefix_hit: reused > 0,
            spec: None,
        })
    }
}

/// Validate generation parameters shared by [`Engine::generate`] and
/// [`Engine::generate_token_ids`].
fn validate_generate_params(params: &GenerateParams) -> Result<(), InferError> {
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
    Ok(())
}

/// Evaluate `tokens[reused..]` into the KV cache and leave the last token's
/// logits in `scratch.logits`.
///
/// Fully offloaded Vulkan models run the remaining prompt in batches of up to
/// `MAX_BATCH_TOKENS` through the persistent batched GPU path (output
/// projection only for the last token); CPU and partially offloaded engines
/// keep the token-by-token path unchanged.
pub(crate) fn prefill_sequence(
    engine: &Engine,
    bytes: &[u8],
    arena: &mut KvArena,
    prefix: &PrefixCache,
    scratch: &mut ForwardScratch,
    tokens: &[u32],
    reused: usize,
) -> Result<(), InferError> {
    if reused >= tokens.len() {
        return Ok(());
    }
    let remaining = &tokens[reused..];
    if !engine.model.gpu_batch_capable() {
        for (offset, &token) in remaining.iter().enumerate() {
            engine.model.forward(
                bytes,
                arena,
                prefix.active_pages(),
                scratch,
                token,
                reused + offset,
            )?;
        }
        return Ok(());
    }
    let chunk_cap = remaining.len().min(MAX_BATCH_TOKENS);
    let mut batch_scratch = BatchScratch::new(engine.config(), arena.capacity(), chunk_cap)?;
    let total_chunks = remaining.len().div_ceil(MAX_BATCH_TOKENS);
    for (chunk_index, chunk) in remaining.chunks(MAX_BATCH_TOKENS).enumerate() {
        let start_pos = reused + chunk_index * MAX_BATCH_TOKENS;
        engine.model.forward_batch_inner(
            bytes,
            arena,
            prefix.active_pages(),
            &mut batch_scratch,
            chunk,
            start_pos,
            chunk.len() - 1,
        )?;
        if chunk_index + 1 == total_chunks {
            let last_row = batch_scratch.logits_row(chunk.len() - 1)?;
            scratch.logits.copy_from_slice(last_row);
        }
    }
    Ok(())
}

/// Generation parameters.
#[derive(Debug, Clone)]
pub struct GenerateParams {
    /// Maximum number of tokens to generate.
    pub max_tokens: usize,
    /// `0.0` = greedy; positive = seeded softmax sampling.
    pub temperature: f32,
    /// Deterministic seed for non-greedy sampling.
    pub seed: u64,
}

impl Default for GenerateParams {
    fn default() -> Self {
        Self {
            max_tokens: 16,
            temperature: 0.0,
            seed: 42,
        }
    }
}

/// Result of one generation run.
#[derive(Debug, Clone)]
pub struct GenerateResult {
    /// Number of tokens consumed by the prompt.
    pub prompt_tokens: usize,
    /// Generated token ids (excluding a terminating EOS token).
    pub tokens: Vec<u32>,
    /// Decoded generated text.
    pub text: String,
    /// Time spent evaluating the prompt.
    pub prefill: Duration,
    /// Time spent sampling and decoding generated tokens.
    pub decode: Duration,
    /// Number of prompt tokens served from the prefix cache.
    pub prefix_reused_tokens: usize,
    /// Whether any prompt tokens were served from the prefix cache.
    pub prefix_hit: bool,
    /// Speculative telemetry when the run used draft/verify decoding.
    pub spec: Option<SpecStats>,
}

impl GenerateResult {
    /// Decode throughput in tokens per second (0 when decode time is zero).
    pub fn tokens_per_second(&self) -> f64 {
        let seconds = self.decode.as_secs_f64();
        if seconds > 0.0 {
            self.tokens.len() as f64 / seconds
        } else {
            0.0
        }
    }
}

fn push_utf8_stream(
    pending: &mut Vec<u8>,
    bytes: &[u8],
    text: &mut String,
    on_text: &mut impl FnMut(&str),
) {
    pending.extend_from_slice(bytes);
    loop {
        let (valid, invalid) = match std::str::from_utf8(pending) {
            Ok(s) => {
                if !s.is_empty() {
                    text.push_str(s);
                    on_text(s);
                }
                pending.clear();
                break;
            }
            Err(err) => (err.valid_up_to(), err.error_len()),
        };
        if valid > 0 {
            if let Ok(s) = std::str::from_utf8(&pending[..valid]) {
                if !s.is_empty() {
                    text.push_str(s);
                    on_text(s);
                }
            }
            pending.drain(..valid);
        }
        match invalid {
            Some(count) => {
                text.push('\u{fffd}');
                on_text("\u{fffd}");
                pending.drain(..count);
            }
            None => break,
        }
    }
}

#[cfg(all(test, not(debug_assertions)))]
mod test_alloc {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::cell::Cell;

    thread_local! {
        static TRACKING: Cell<bool> = const { Cell::new(false) };
        static COUNT: Cell<usize> = const { Cell::new(0) };
    }

    pub struct CountingAlloc;

    fn record_alloc() {
        TRACKING.with(|tracking| {
            if tracking.get() {
                COUNT.with(|count| count.set(count.get() + 1));
            }
        });
    }

    unsafe impl GlobalAlloc for CountingAlloc {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            record_alloc();
            unsafe { System.alloc(layout) }
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            unsafe { System.dealloc(ptr, layout) }
        }

        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            record_alloc();
            unsafe { System.alloc_zeroed(layout) }
        }

        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            record_alloc();
            unsafe { System.realloc(ptr, layout, new_size) }
        }
    }

    struct ResetGuard;

    impl Drop for ResetGuard {
        fn drop(&mut self) {
            TRACKING.with(|tracking| tracking.set(false));
        }
    }

    pub fn measure_allocations<R>(f: impl FnOnce() -> R) -> (R, usize) {
        TRACKING.with(|tracking| tracking.set(true));
        COUNT.with(|count| count.set(0));
        let guard = ResetGuard;
        let result = f();
        drop(guard);
        let allocations = COUNT.with(|count| count.get());
        (result, allocations)
    }
}

#[cfg(all(test, not(debug_assertions)))]
#[global_allocator]
static TEST_ALLOCATOR: test_alloc::CountingAlloc = test_alloc::CountingAlloc;

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(not(debug_assertions))]
    const REAL_MODEL: &str =
        "/home/cmarin78/Documents/Projects/Antigravity/light-reasoning/models/qwen2.5-0.5b-instruct-q8_0.gguf";

    #[test]
    fn engine_options_defaults_match_phase2_ceiling() {
        let defaults = EngineOptions::default();
        assert_eq!(defaults.ctx_limit, DEFAULT_CTX_LIMIT);
        assert_eq!(defaults.ctx_limit, 4096);
        assert_eq!(defaults.kv_quant, KvQuant::F32);
        assert_eq!(MAX_CTX_LIMIT, 32768);
    }

    #[test]
    fn utf8_stream_handles_split_codepoints() {
        let mut pending = Vec::new();
        let mut text = String::new();
        let mut pieces = Vec::new();
        let bytes = "Héllo 世界".as_bytes();
        push_utf8_stream(&mut pending, &bytes[..2], &mut text, &mut |s| {
            pieces.push(s.to_string())
        });
        push_utf8_stream(&mut pending, &bytes[2..7], &mut text, &mut |s| {
            pieces.push(s.to_string())
        });
        push_utf8_stream(&mut pending, &bytes[7..], &mut text, &mut |s| {
            pieces.push(s.to_string())
        });
        assert_eq!(text, "Héllo 世界");
        assert!(pieces.iter().all(|p| !p.is_empty()));
    }

    #[cfg(not(debug_assertions))]
    #[test]
    fn real_model_info_and_greedy_smoke() {
        if !std::path::Path::new(REAL_MODEL).exists() {
            eprintln!("skipping real-model smoke test: {REAL_MODEL} not found");
            return;
        }
        let engine = Engine::open(REAL_MODEL).expect("open real model");
        let info = engine.info();
        assert_eq!(info.architecture, "qwen2");
        assert_eq!(info.layers, 24);
        assert_eq!(info.heads, 14);
        assert_eq!(info.heads_kv, 2);
        assert_eq!(info.context_length, 32768);
        assert_eq!(info.tensor_count, 291);
        assert_eq!(info.tensor_type_counts.get("Q8_0"), Some(&170));
        assert_eq!(info.tensor_type_counts.get("F32"), Some(&121));

        let params = GenerateParams {
            max_tokens: 8,
            temperature: 0.0,
            seed: 42,
        };
        let result = engine
            .generate("The capital of France is", &params, |_| {})
            .expect("generate");
        assert!(result.prompt_tokens >= 5);
        assert!(!result.tokens.is_empty());
        assert!(
            result.text.to_lowercase().contains("paris"),
            "expected Paris in greedy completion, got {:?}",
            result.text
        );
    }

    #[cfg(not(debug_assertions))]
    fn prefill_logits(engine: &Engine, prompt_ids: &[u32]) -> Result<Vec<f32>, InferError> {
        let mut runtime = engine.runtime.borrow_mut();
        let Runtime {
            arena,
            prefix,
            scratch,
        } = &mut *runtime;
        let reused = prefix.begin_sequence(prompt_ids, prompt_ids.len())?;
        let bytes = engine.mmap.as_slice();
        let result = (|| -> Result<(), InferError> {
            for (pos, &token) in prompt_ids.iter().enumerate().skip(reused) {
                engine
                    .model
                    .forward(bytes, arena, prefix.active_pages(), scratch, token, pos)?;
            }
            Ok(())
        })();
        if let Err(error) = result {
            prefix.release_active();
            return Err(error);
        }
        let logits = engine.model.logits(scratch).to_vec();
        prefix.release_active();
        Ok(logits)
    }

    #[cfg(not(debug_assertions))]
    #[test]
    fn prefix_cache_greedy_and_logit_equivalence() {
        if !std::path::Path::new(REAL_MODEL).exists() {
            eprintln!("skipping real-model prefix test: {REAL_MODEL} not found");
            return;
        }
        let prefix =
            "You are a deterministic engineering assistant. Follow these rules on every task.\n";
        let tails = [
            "Name three metrics a local inference server baseline should always record.",
            "Explain briefly how prefix caching changes time to first token.",
        ];
        let ctx_limit = 128usize;
        let params = GenerateParams {
            max_tokens: 4,
            temperature: 0.0,
            seed: 42,
        };
        let mut f32_reference: Vec<(Vec<f32>, Vec<u32>)> = Vec::new();

        for quant in [KvQuant::F32, KvQuant::F16, KvQuant::Q8_0] {
            let options = EngineOptions {
                ctx_limit,
                kv_quant: quant,
                ..EngineOptions::default()
            };
            let cached =
                Engine::open_with_options(REAL_MODEL, options.clone()).expect("open cached");
            let pinned = cached.pin_prefix(prefix).expect("pin prefix");
            if quant == KvQuant::F32 {
                let fixture_prefix = include_str!("../benches/prompts/fixed_prefix.txt");
                let fixture_tail = "Explain briefly how prefix caching changes time to first token when many requests share a long system prompt.";
                let fixture_prompt = format!("{fixture_prefix}{fixture_tail}");
                let fixture_ids = cached.tokenize(&fixture_prompt).expect("fixture prompt");
                let fixture_prefix_ids = cached.tokenize(fixture_prefix).expect("fixture prefix");
                assert!(
                    fixture_ids.starts_with(&fixture_prefix_ids),
                    "fixture prefix tokens must match a token prefix of the full prompt"
                );
                println!(
                    "benchmark_fixture_tokens: prefix={} full_prompt={}",
                    fixture_prefix_ids.len(),
                    fixture_ids.len()
                );
            }
            assert_eq!(
                cached.tokenize(prefix).expect("tokenize prefix").len(),
                pinned
            );
            for (tail_index, tail) in tails.iter().enumerate() {
                let cold =
                    Engine::open_with_options(REAL_MODEL, options.clone()).expect("open cold");
                let prompt = format!("{prefix}{tail}");
                let prompt_ids = cold.tokenize(&prompt).expect("tokenize prompt");
                assert!(prompt_ids.len() < ctx_limit);
                assert!(
                    prompt_ids.starts_with(&cached.tokenize(prefix).expect("prefix ids")),
                    "tokenized prefix must be a token prefix of the full prompt"
                );
                let cold_logits = prefill_logits(&cold, &prompt_ids).expect("cold prefill logits");
                let cached_logits =
                    prefill_logits(&cached, &prompt_ids).expect("cached prefill logits");
                let max_drift = cold_logits
                    .iter()
                    .zip(cached_logits.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    max_drift <= 1e-3,
                    "{quant:?} cached vs cold logit drift {max_drift} exceeds 1e-3"
                );
                let cold_result = cold
                    .generate(&prompt, &params, |_| {})
                    .expect("cold generate");
                let cached_result = cached
                    .generate(&prompt, &params, |_| {})
                    .expect("cached generate");
                assert_eq!(
                    cached_result.prefix_reused_tokens, pinned,
                    "{quant:?} expected collinear prefix hit"
                );
                assert!(cached_result.prefix_hit);
                assert_eq!(
                    cached_result.tokens, cold_result.tokens,
                    "{quant:?} cached greedy tokens differ from cold prefill"
                );
                assert_eq!(cached_result.text, cold_result.text);
                println!(
                    "prefix_equiv: quant={} max_logit_drift={:.6} cold_prefill_ms={:.3} \
                     cached_prefill_ms={:.3} reused={}",
                    quant.name(),
                    max_drift,
                    cold_result.prefill.as_secs_f64() * 1000.0,
                    cached_result.prefill.as_secs_f64() * 1000.0,
                    cached_result.prefix_reused_tokens
                );
                if quant == KvQuant::Q8_0 {
                    if let Some((reference, reference_tokens)) = f32_reference.get(tail_index) {
                        let drift = cold_logits
                            .iter()
                            .zip(reference.iter())
                            .map(|(a, b)| (a - b).abs())
                            .fold(0.0_f32, f32::max);
                        println!(
                            "q8_vs_f32: tail={} max_logit_drift={:.6} greedy_match={}",
                            tail_index + 1,
                            drift,
                            cold_result.tokens == *reference_tokens
                        );
                    }
                } else if quant == KvQuant::F32 {
                    f32_reference.push((cold_logits, cold_result.tokens.clone()));
                }
                drop(cold);
            }
            drop(cached);
        }
    }

    #[cfg(not(debug_assertions))]
    #[test]
    fn decode_forward_makes_zero_heap_allocations() {
        if !std::path::Path::new(REAL_MODEL).exists() {
            eprintln!("skipping real-model allocation test: {REAL_MODEL} not found");
            return;
        }
        let engine = Engine::open_with_options(
            REAL_MODEL,
            EngineOptions {
                ctx_limit: 128,
                kv_quant: KvQuant::F32,
                ..EngineOptions::default()
            },
        )
        .expect("open model");
        let ids = engine
            .tokenize("The capital of France is")
            .expect("tokenize");
        let mut runtime = engine.runtime.borrow_mut();
        let Runtime {
            arena,
            prefix,
            scratch,
        } = &mut *runtime;
        let needed = ids.len() + 8;
        let reused = prefix.begin_sequence(&ids, needed).expect("begin sequence");
        let bytes = engine.mmap.as_slice();
        for (pos, &token) in ids.iter().enumerate().skip(reused) {
            engine
                .model
                .forward(bytes, arena, prefix.active_pages(), scratch, token, pos)
                .expect("prefill token");
        }
        let decode_start = ids.len();
        let (result, allocations) =
            test_alloc::measure_allocations(|| -> Result<(), InferError> {
                for step in 0..8 {
                    engine.model.forward(
                        bytes,
                        arena,
                        prefix.active_pages(),
                        scratch,
                        ids[0],
                        decode_start + step,
                    )?;
                }
                Ok(())
            });
        prefix.release_active();
        result.expect("decode forwards");
        assert_eq!(
            allocations, 0,
            "decode forward loop allocated {allocations} times"
        );
    }

    #[cfg(not(debug_assertions))]
    #[test]
    fn arena_budget_errors_are_structured() {
        if !std::path::Path::new(REAL_MODEL).exists() {
            eprintln!("skipping real-model budget test: {REAL_MODEL} not found");
            return;
        }
        let err = match Engine::open_with_options(
            REAL_MODEL,
            EngineOptions {
                ctx_limit: MAX_CTX_LIMIT + 1,
                kv_quant: KvQuant::F32,
                ..EngineOptions::default()
            },
        ) {
            Err(error) => error,
            Ok(_) => panic!("ctx_limit above ceiling must fail"),
        };
        assert!(matches!(err, InferError::KvBudgetExceeded { .. }));

        let engine = Engine::open_with_options(
            REAL_MODEL,
            EngineOptions {
                ctx_limit: 64,
                kv_quant: KvQuant::Q8_0,
                ..EngineOptions::default()
            },
        )
        .expect("open small arena");
        let params = GenerateParams {
            max_tokens: 64,
            temperature: 0.0,
            seed: 42,
        };
        let err = engine
            .generate("The capital of France is", &params, |_| {})
            .expect_err("prompt + max_tokens above ctx_limit must fail");
        assert!(matches!(err, InferError::KvBudgetExceeded { .. }));

        let prefix = include_str!("../benches/prompts/fixed_prefix.txt");
        let err = engine
            .pin_prefix(prefix)
            .expect_err("pinned prefix above ctx_limit must fail");
        assert!(matches!(err, InferError::KvBudgetExceeded { .. }));
        let stats = engine.cache_stats();
        assert_eq!(stats.capacity_pages, 64);
        assert_eq!(stats.free_pages, 64);
        assert_eq!(stats.resident_pages, 0);
    }
    #[cfg(not(debug_assertions))]
    fn vulkan_compute_available() -> bool {
        crate::vulkan::probe_devices().is_ok_and(|devices| {
            devices
                .iter()
                .any(|device| device.compute_queue_family.is_some() && !device.is_software)
        })
    }

    #[cfg(not(debug_assertions))]
    fn max_abs_diff(left: &[f32], right: &[f32]) -> f32 {
        assert_eq!(left.len(), right.len());
        left.iter()
            .zip(right.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max)
    }

    #[cfg(not(debug_assertions))]
    #[test]
    fn vulkan_logits_match_cpu_partial_and_prefix_cache() {
        let guard = crate::GPU_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if !std::path::Path::new(REAL_MODEL).exists() {
            eprintln!("skipping Vulkan logits test: {REAL_MODEL} not found");
            return;
        }
        if !vulkan_compute_available() {
            eprintln!("skipping Vulkan logits test: no compute device");
            return;
        }
        let prompt = "The capital of France is";
        let cpu_engine = Engine::open_with_options(
            REAL_MODEL,
            EngineOptions {
                ctx_limit: 64,
                kv_quant: KvQuant::F32,
                device: DeviceMode::Cpu,
                ..EngineOptions::default()
            },
        )
        .expect("open CPU engine");
        let gpu_engine = Engine::open_with_options(
            REAL_MODEL,
            EngineOptions {
                ctx_limit: 64,
                kv_quant: KvQuant::F32,
                device: DeviceMode::Vulkan,
                gpu_layers: GpuLayers::Auto,
                ..EngineOptions::default()
            },
        )
        .expect("open Vulkan engine");
        assert_eq!(gpu_engine.model().gpu_layers(), 24);
        assert!(gpu_engine.model().gpu_device_name().is_some());
        assert!(gpu_engine.model().gpu_allocated_bytes().is_some());

        let ids = cpu_engine.tokenize(prompt).expect("tokenize");
        let cpu_logits = prefill_logits(&cpu_engine, &ids).expect("CPU prefill logits");
        let gpu_logits = prefill_logits(&gpu_engine, &ids).expect("GPU prefill logits");
        let max_diff = max_abs_diff(&cpu_logits, &gpu_logits);
        println!("vulkan_gpu_vs_cpu_max_logit_diff: {max_diff:.6}");
        assert!(
            max_diff < 5e-2,
            "GPU vs CPU max abs logit diff {max_diff} exceeds 5e-2"
        );

        let params = GenerateParams {
            max_tokens: 8,
            temperature: 0.0,
            seed: 42,
        };
        let cpu_result = cpu_engine
            .generate(prompt, &params, |_| {})
            .expect("CPU generate");
        let gpu_result = gpu_engine
            .generate(prompt, &params, |_| {})
            .expect("GPU generate");
        assert_eq!(gpu_result.tokens, cpu_result.tokens);
        assert_eq!(gpu_result.text, cpu_result.text);
        assert_eq!(gpu_engine.model().gpu_last_compute_barriers(), Some(122));

        let partial_engine = Engine::open_with_options(
            REAL_MODEL,
            EngineOptions {
                ctx_limit: 64,
                kv_quant: KvQuant::F32,
                device: DeviceMode::Vulkan,
                gpu_layers: GpuLayers::Count(4),
                ..EngineOptions::default()
            },
        )
        .expect("open partial Vulkan engine");
        assert_eq!(partial_engine.model().gpu_layers(), 4);
        let partial_logits = prefill_logits(&partial_engine, &ids).expect("partial prefill logits");
        let partial_diff = max_abs_diff(&cpu_logits, &partial_logits);
        println!("vulkan_partial_vs_cpu_max_logit_diff: {partial_diff:.6}");
        assert!(
            partial_diff < 5e-2,
            "partial GPU vs CPU max abs logit diff {partial_diff} exceeds 5e-2"
        );

        let prefix = "You are a deterministic engineering assistant.\n";
        let tail = "Name three metrics a local inference server baseline should always record.";
        let prompt_with_prefix = format!("{prefix}{tail}");
        let prompt_ids = gpu_engine
            .tokenize(&prompt_with_prefix)
            .expect("tokenize prefixed prompt");
        let cached_engine = Engine::open_with_options(
            REAL_MODEL,
            EngineOptions {
                ctx_limit: 128,
                kv_quant: KvQuant::F32,
                device: DeviceMode::Vulkan,
                ..EngineOptions::default()
            },
        )
        .expect("open cached Vulkan engine");
        let pinned = cached_engine.pin_prefix(prefix).expect("pin prefix on GPU");
        assert!(pinned > 0);
        let cached_logits =
            prefill_logits(&cached_engine, &prompt_ids).expect("cached GPU prefill logits");
        let cold_engine = Engine::open_with_options(
            REAL_MODEL,
            EngineOptions {
                ctx_limit: 128,
                kv_quant: KvQuant::F32,
                device: DeviceMode::Vulkan,
                ..EngineOptions::default()
            },
        )
        .expect("open cold Vulkan engine");
        let cold_logits =
            prefill_logits(&cold_engine, &prompt_ids).expect("cold GPU prefill logits");
        let drift = max_abs_diff(&cached_logits, &cold_logits);
        println!("vulkan_prefix_cached_vs_cold_max_logit_drift: {drift:.6}");
        assert!(
            drift <= 1e-3,
            "GPU cached vs cold logit drift {drift} exceeds 1e-3"
        );
        drop(guard);
    }

    #[cfg(not(debug_assertions))]
    #[test]
    fn vulkan_batched_forward_matches_cpu_reference() {
        let _guard = crate::GPU_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if !std::path::Path::new(REAL_MODEL).exists() || !vulkan_compute_available() {
            return;
        }
        let options = EngineOptions {
            ctx_limit: 128,
            kv_quant: KvQuant::F32,
            device: DeviceMode::Cpu,
            ..EngineOptions::default()
        };
        let cpu =
            Engine::open_with_options(REAL_MODEL, options.clone()).expect("open CPU reference");
        let gpu = Engine::open_with_options(
            REAL_MODEL,
            EngineOptions {
                device: DeviceMode::Vulkan,
                ..options
            },
        )
        .expect("open Vulkan engine");
        assert!(gpu.model().gpu_batch_capable());
        let prompt = "The capital of France is";
        let prompt_ids = cpu.tokenize(prompt).expect("tokenize");
        let drafts: Vec<u32> = (0..16).map(|i| prompt_ids[i % prompt_ids.len()]).collect();
        let start_pos = prompt_ids.len();
        let needed_len = start_pos + drafts.len();

        let mut cpu_runtime = cpu.runtime.borrow_mut();
        let crate::Runtime {
            arena: cpu_arena,
            prefix: cpu_prefix,
            scratch: cpu_scratch,
        } = &mut *cpu_runtime;
        let reused = cpu_prefix
            .begin_sequence(&prompt_ids, needed_len)
            .expect("CPU begin");
        for (pos, &token) in prompt_ids.iter().enumerate().skip(reused) {
            cpu.model
                .forward(
                    cpu.mmap.as_slice(),
                    cpu_arena,
                    cpu_prefix.active_pages(),
                    cpu_scratch,
                    token,
                    pos,
                )
                .expect("CPU prefill");
        }
        let mut cpu_logits: Vec<Vec<f32>> = Vec::with_capacity(drafts.len());
        for (offset, &token) in drafts.iter().enumerate() {
            cpu.model
                .forward(
                    cpu.mmap.as_slice(),
                    cpu_arena,
                    cpu_prefix.active_pages(),
                    cpu_scratch,
                    token,
                    start_pos + offset,
                )
                .expect("CPU token");
            cpu_logits.push(cpu.model.logits(cpu_scratch).to_vec());
        }
        cpu_prefix.release_active();
        drop(cpu_runtime);

        let mut gpu_runtime = gpu.runtime.borrow_mut();
        let crate::Runtime {
            arena: gpu_arena,
            prefix: gpu_prefix,
            scratch: gpu_scratch,
        } = &mut *gpu_runtime;
        let reused = gpu_prefix
            .begin_sequence(&prompt_ids, needed_len)
            .expect("GPU begin");
        for (pos, &token) in prompt_ids.iter().enumerate().skip(reused) {
            gpu.model
                .forward(
                    gpu.mmap.as_slice(),
                    gpu_arena,
                    gpu_prefix.active_pages(),
                    gpu_scratch,
                    token,
                    pos,
                )
                .expect("GPU prefill");
        }
        let mut batch_scratch =
            BatchScratch::new(&gpu.config(), gpu_arena.capacity(), drafts.len())
                .expect("batch scratch");
        gpu.model
            .forward_batch(
                gpu.mmap.as_slice(),
                gpu_arena,
                gpu_prefix.active_pages(),
                &mut batch_scratch,
                &drafts,
                start_pos,
            )
            .expect("GPU batched forward");
        let mut max_diff = 0.0_f32;
        for (offset, reference) in cpu_logits.iter().enumerate() {
            let actual = batch_scratch.logits_row(offset).expect("logits row");
            let row_diff = max_abs_diff(actual, reference);
            let arg_b = actual
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).expect("finite logits"))
                .map(|(index, _)| index);
            let arg_r = reference
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).expect("finite logits"))
                .map(|(index, _)| index);
            assert_eq!(
                arg_b, arg_r,
                "GPU batch vs CPU argmax differs at token {offset}"
            );
            max_diff = max_diff.max(row_diff);
        }
        println!("vulkan_batched_vs_cpu_max_abs_logit_diff: {max_diff:.6}");
        assert!(
            max_diff < 5e-2,
            "GPU batched vs CPU max abs logit diff {max_diff} exceeds 5e-2"
        );
        gpu_prefix.release_active();
    }

    #[cfg(not(debug_assertions))]
    #[test]
    fn vulkan_vram_budget_fails_closed() {
        let _guard = crate::GPU_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if !std::path::Path::new(REAL_MODEL).exists() {
            eprintln!("skipping Vulkan budget test: {REAL_MODEL} not found");
            return;
        }
        if !vulkan_compute_available() {
            eprintln!("skipping Vulkan budget test: no compute device");
            return;
        }
        for device in [DeviceMode::Vulkan, DeviceMode::Auto] {
            let result = Engine::open_with_options(
                REAL_MODEL,
                EngineOptions {
                    ctx_limit: 64,
                    kv_quant: KvQuant::F32,
                    device,
                    gpu_layers: GpuLayers::Auto,
                    vram_budget_bytes: 1024 * 1024,
                    gpu_device: None,
                },
            );
            match result {
                Err(InferError::VramBudgetExceeded {
                    requested_bytes,
                    budget_bytes,
                    ..
                }) => {
                    assert!(requested_bytes > budget_bytes);
                    assert_eq!(budget_bytes, 1024 * 1024);
                }
                Err(other) => panic!("expected VramBudgetExceeded, got {other}"),
                Ok(_) => panic!("VRAM budget overflow must fail closed"),
            }
        }
    }

    #[cfg(not(debug_assertions))]
    #[test]
    fn vulkan_forced_error_and_auto_fallback() {
        let _guard = crate::GPU_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if !std::path::Path::new(REAL_MODEL).exists() {
            eprintln!("skipping Vulkan fallback test: {REAL_MODEL} not found");
            return;
        }
        let previous = std::env::var_os(crate::vulkan::DEVICE_ENV);
        std::env::set_var(crate::vulkan::DEVICE_ENV, "__helios_missing_device__");
        let auto = Engine::open_with_options(
            REAL_MODEL,
            EngineOptions {
                ctx_limit: 64,
                kv_quant: KvQuant::F32,
                device: DeviceMode::Auto,
                ..EngineOptions::default()
            },
        );
        let forced = Engine::open_with_options(
            REAL_MODEL,
            EngineOptions {
                ctx_limit: 64,
                kv_quant: KvQuant::F32,
                device: DeviceMode::Vulkan,
                ..EngineOptions::default()
            },
        );
        match previous {
            Some(value) => std::env::set_var(crate::vulkan::DEVICE_ENV, value),
            None => std::env::remove_var(crate::vulkan::DEVICE_ENV),
        }
        let auto = auto.expect("--device auto must fall back to CPU");
        assert_eq!(auto.model().gpu_layers(), 0);
        assert!(auto.backend_note().is_some());
        let error = match forced {
            Err(error) => error,
            Ok(_) => panic!("--device vulkan must fail when no device matches"),
        };
        assert!(
            matches!(error, InferError::Vulkan(_)),
            "unexpected error: {error}"
        );
    }
}
