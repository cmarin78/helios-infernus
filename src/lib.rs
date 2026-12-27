//! `helios-infer` — zero-dependency GGUF loader and CPU quantized inference.
//!
//! Public entry point: [`Engine::open`] maps a GGUF file read-only and builds
//! the model, tokenizer and broadcast structure. All parsing is fail-closed
//! and returns [`InferError`] instead of panicking on malformed input.

pub mod error;
pub mod gguf;
pub mod mmap;
pub mod model;
pub mod quant;
pub mod sampler;
pub mod tokenizer;

pub use error::InferError;
pub use model::ModelConfig;
pub use tokenizer::Tokenizer;

use crate::gguf::Gguf;
use crate::mmap::Mmap;
use crate::model::{ForwardScratch, KvCache, Model};
use crate::sampler::{sample_token, SeedRng};
use std::collections::BTreeMap;
use std::time::{Duration, Instant};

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

/// A loaded model: read-only mapping, parsed GGUF, decoder and tokenizer.
pub struct Engine {
    path: String,
    mmap: Mmap,
    gguf: Gguf,
    model: Model,
    tokenizer: Tokenizer,
}

impl Engine {
    /// Map `path`, parse the GGUF header and tensor table, and build the
    /// tokenizer and decoder.
    pub fn open(path: &str) -> Result<Self, InferError> {
        let mmap = Mmap::open(path)?;
        let mut gguf = Gguf::parse(mmap.as_slice())?;
        let tokenizer = Tokenizer::from_gguf(&mut gguf)?;
        let model = Model::from_gguf(&gguf, mmap.as_slice())?;
        Ok(Self {
            path: path.to_string(),
            mmap,
            gguf,
            model,
            tokenizer,
        })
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
        mut on_text: F,
    ) -> Result<GenerateResult, InferError> {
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
        let prompt_ids = self.tokenizer.encode(prompt)?;
        if prompt_ids.is_empty() {
            return Err(InferError::InvalidArgument(
                "prompt tokenized to zero tokens".to_string(),
            ));
        }
        let context_limit = self.model.config.context_length;
        if prompt_ids.len() > context_limit {
            return Err(InferError::InvalidConfig(format!(
                "prompt has {} tokens, exceeding context_length {context_limit}",
                prompt_ids.len()
            )));
        }
        let needed_len = prompt_ids
            .len()
            .checked_add(params.max_tokens - 1)
            .ok_or(InferError::Overflow("generation capacity"))?;
        if needed_len > context_limit {
            return Err(InferError::InvalidConfig(format!(
                "prompt ({} tokens) + max_tokens ({}) exceeds context_length {context_limit}",
                prompt_ids.len(),
                params.max_tokens
            )));
        }

        let bytes = self.mmap.as_slice();
        let mut cache = KvCache::new(&self.model.config, needed_len)?;
        let mut scratch = ForwardScratch::new(&self.model.config, needed_len)?;

        let prefill_start = Instant::now();
        let mut pos = 0usize;
        for &token in &prompt_ids {
            self.model
                .forward(bytes, &mut cache, &mut scratch, token, pos)?;
            pos += 1;
        }
        let prefill = prefill_start.elapsed();

        let decode_start = Instant::now();
        let mut rng = SeedRng::new(params.seed);
        let mut generated = Vec::with_capacity(params.max_tokens);
        let mut text = String::new();
        let mut pending: Vec<u8> = Vec::new();
        let mut raw_bytes: Vec<u8> = Vec::new();
        for step in 0..params.max_tokens {
            let token = sample_token(self.model.logits(&scratch), params.temperature, &mut rng)?;
            if self.tokenizer.is_stop_token(token) {
                break;
            }
            generated.push(token);
            raw_bytes.clear();
            self.tokenizer.token_bytes_into(token, &mut raw_bytes)?;
            push_utf8_stream(&mut pending, &raw_bytes, &mut text, &mut on_text);
            if step + 1 < params.max_tokens {
                self.model
                    .forward(bytes, &mut cache, &mut scratch, token, pos)?;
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
        let decode = decode_start.elapsed();

        Ok(GenerateResult {
            prompt_tokens: prompt_ids.len(),
            tokens: generated,
            text,
            prefill,
            decode,
        })
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(not(debug_assertions))]
    const REAL_MODEL: &str =
        "/home/cmarin78/Documents/Projects/Antigravity/light-reasoning/models/qwen2.5-0.5b-instruct-q8_0.gguf";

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
}
