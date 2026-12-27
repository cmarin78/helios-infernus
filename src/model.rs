//! Qwen2.5 / Llama decoder: `RMSNorm`, `RoPE` (NeoX), `GQA`, `SwiGLU`.
//!
//! All activations are `f32`; weights stay quantized in the `mmap` and are
//! dequantized in registers by the kernels in [`crate::quant`].

use crate::error::InferError;
use crate::gguf::{Gguf, TensorInfo};
use crate::quant::{dequantize_row, Kernel, QuantType};

/// Model hyperparameters read from GGUF metadata.
#[derive(Debug, Clone)]
pub struct ModelConfig {
    /// Architecture name (`qwen2` or `llama`).
    pub architecture: String,
    /// Optional `general.name`.
    pub name: Option<String>,
    /// Optional `general.file_type`.
    pub file_type: Option<u32>,
    /// Number of transformer blocks.
    pub n_layers: usize,
    /// Maximum context length declared by the model.
    pub context_length: usize,
    /// Residual stream width.
    pub n_embd: usize,
    /// Feed-forward hidden width.
    pub n_ff: usize,
    /// Number of query heads.
    pub n_head: usize,
    /// Number of key/value heads (GQA).
    pub n_head_kv: usize,
    /// Dimension of each head.
    pub head_dim: usize,
    /// Dimension of one key/value vector (`n_head_kv * head_dim`).
    pub kv_dim: usize,
    /// RoPE frequency base.
    pub rope_theta: f32,
    /// RMSNorm epsilon.
    pub rms_eps: f32,
    /// Vocabulary size.
    pub vocab_size: usize,
}

/// Borrowed view of one tensor inside the mapped file.
#[derive(Debug, Clone, Copy)]
pub struct TensorRef {
    /// Absolute offset into the mapped bytes.
    pub offset: usize,
    /// Byte size of the payload.
    pub byte_size: usize,
    /// Weight type.
    pub ty: QuantType,
    /// Matrix rows.
    pub rows: usize,
    /// Matrix columns.
    pub cols: usize,
    /// Bytes per row.
    pub row_bytes: usize,
}

impl TensorRef {
    fn from_info(gguf: &Gguf, info: &TensorInfo) -> Result<Self, InferError> {
        let offset_u64 = u64::try_from(gguf.data_offset)
            .map_err(|_| InferError::Overflow("tensor data offset"))?
            .checked_add(info.offset)
            .ok_or(InferError::Overflow("tensor absolute offset"))?;
        let offset =
            usize::try_from(offset_u64).map_err(|_| InferError::Overflow("tensor offset"))?;
        let byte_size = usize::try_from(info.byte_size)
            .map_err(|_| InferError::Overflow("tensor byte size"))?;
        let end = offset
            .checked_add(byte_size)
            .ok_or(InferError::Overflow("tensor end"))?;
        if end > gguf.file_len {
            return Err(InferError::TensorOutOfBounds {
                name: info.name.clone(),
                offset: info.offset,
                size: info.byte_size,
                limit: (gguf.file_len - gguf.data_offset) as u64,
            });
        }
        let row_bytes = info.ty.row_bytes(info.cols).ok_or_else(|| {
            InferError::InvalidTensor(format!(
                "tensor `{}` columns {} are not aligned to {} block size {}",
                info.name,
                info.cols,
                info.ty.name(),
                info.ty.block_size()
            ))
        })?;
        Ok(Self {
            offset,
            byte_size,
            ty: info.ty,
            rows: info.rows,
            cols: info.cols,
            row_bytes,
        })
    }
}

/// Per-layer tensor references and loaded normalization/bias vectors.
#[derive(Debug, Clone)]
pub struct LayerWeights {
    /// `attn_norm.weight`.
    pub attn_norm: Vec<f32>,
    /// `attn_q.weight`.
    pub attn_q: TensorRef,
    /// `attn_k.weight`.
    pub attn_k: TensorRef,
    /// `attn_v.weight`.
    pub attn_v: TensorRef,
    /// `attn_output.weight`.
    pub attn_o: TensorRef,
    /// Optional `attn_q.bias`.
    pub attn_q_bias: Option<Vec<f32>>,
    /// Optional `attn_k.bias`.
    pub attn_k_bias: Option<Vec<f32>>,
    /// Optional `attn_v.bias`.
    pub attn_v_bias: Option<Vec<f32>>,
    /// `ffn_norm.weight`.
    pub ffn_norm: Vec<f32>,
    /// `ffn_gate.weight`.
    pub ffn_gate: TensorRef,
    /// `ffn_up.weight`.
    pub ffn_up: TensorRef,
    /// `ffn_down.weight`.
    pub ffn_down: TensorRef,
}

/// Loaded decoder model referencing weights inside the mapped file.
pub struct Model {
    /// Hyperparameters.
    pub config: ModelConfig,
    /// Per-layer weights.
    pub layers: Vec<LayerWeights>,
    /// `token_embd.weight`.
    pub token_embd: TensorRef,
    /// `output.weight`, or the tied embedding matrix when absent.
    pub output: TensorRef,
    /// Whether the output matrix is tied to the token embedding.
    pub tied_embeddings: bool,
    /// `output_norm.weight`.
    pub output_norm: Vec<f32>,
    /// RoPE inverse frequencies (`head_dim / 2` entries).
    pub rope_inv_freq: Vec<f32>,
    /// CPU kernels selected for this machine.
    pub kernel: Kernel,
}

/// Per-sequence key/value cache sized to the requested capacity.
pub struct KvCache {
    /// Token capacity.
    pub capacity: usize,
    /// Number of layers.
    pub n_layers: usize,
    /// Key/value dimension.
    pub kv_dim: usize,
    keys: Vec<f32>,
    values: Vec<f32>,
}

impl KvCache {
    /// Allocate a KV cache for `capacity` tokens.
    pub fn new(config: &ModelConfig, capacity: usize) -> Result<Self, InferError> {
        if capacity == 0 {
            return Err(InferError::InvalidConfig(
                "KV cache capacity must be positive".to_string(),
            ));
        }
        if capacity > config.context_length {
            return Err(InferError::InvalidConfig(format!(
                "KV cache capacity {capacity} exceeds model context_length {}",
                config.context_length
            )));
        }
        let per_layer = capacity
            .checked_mul(config.kv_dim)
            .ok_or(InferError::Overflow("KV cache layer size"))?;
        let total = config
            .n_layers
            .checked_mul(per_layer)
            .ok_or(InferError::Overflow("KV cache total size"))?;
        let mut keys = Vec::new();
        keys.try_reserve_exact(total)
            .map_err(|_| InferError::InvalidConfig("cannot allocate KV cache".to_string()))?;
        keys.resize(total, 0.0_f32);
        let mut values = Vec::new();
        values
            .try_reserve_exact(total)
            .map_err(|_| InferError::InvalidConfig("cannot allocate KV cache".to_string()))?;
        values.resize(total, 0.0_f32);
        Ok(Self {
            capacity,
            n_layers: config.n_layers,
            kv_dim: config.kv_dim,
            keys,
            values,
        })
    }
}

/// Reusable `f32` scratch buffers for one sequence (no per-token allocations).
pub struct ForwardScratch {
    x: Vec<f32>,
    norm: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn_out: Vec<f32>,
    proj: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    logits: Vec<f32>,
    scores: Vec<f32>,
    cos: Vec<f32>,
    sin: Vec<f32>,
}

impl ForwardScratch {
    /// Allocate scratch buffers for `config` and an attention capacity.
    pub fn new(config: &ModelConfig, capacity: usize) -> Result<Self, InferError> {
        let alloc = |len: usize, what: &'static str| -> Result<Vec<f32>, InferError> {
            let mut v = Vec::new();
            v.try_reserve_exact(len)
                .map_err(|_| InferError::InvalidConfig(format!("cannot allocate {what}")))?;
            v.resize(len, 0.0_f32);
            Ok(v)
        };
        let half = config.head_dim / 2;
        Ok(Self {
            x: alloc(config.n_embd, "residual buffer")?,
            norm: alloc(config.n_embd, "norm buffer")?,
            q: alloc(config.n_embd, "query buffer")?,
            k: alloc(config.kv_dim, "key buffer")?,
            v: alloc(config.kv_dim, "value buffer")?,
            attn_out: alloc(config.n_embd, "attention buffer")?,
            proj: alloc(config.n_embd, "projection buffer")?,
            gate: alloc(config.n_ff, "gate buffer")?,
            up: alloc(config.n_ff, "up buffer")?,
            logits: alloc(config.vocab_size, "logits buffer")?,
            scores: alloc(capacity, "attention scores buffer")?,
            cos: alloc(half, "rope cos buffer")?,
            sin: alloc(half, "rope sin buffer")?,
        })
    }

    fn matches(&self, config: &ModelConfig, capacity: usize) -> bool {
        self.x.len() == config.n_embd
            && self.norm.len() == config.n_embd
            && self.q.len() == config.n_embd
            && self.k.len() == config.kv_dim
            && self.v.len() == config.kv_dim
            && self.attn_out.len() == config.n_embd
            && self.proj.len() == config.n_embd
            && self.gate.len() == config.n_ff
            && self.up.len() == config.n_ff
            && self.logits.len() == config.vocab_size
            && self.scores.len() == capacity
            && self.cos.len() == config.head_dim / 2
            && self.sin.len() == config.head_dim / 2
    }
}

fn require_tensor<'a>(gguf: &'a Gguf, name: &str) -> Result<&'a TensorInfo, InferError> {
    gguf.tensor(name)
        .ok_or_else(|| InferError::MissingTensor(name.to_string()))
}

fn tensor_slice<'a>(
    bytes: &'a [u8],
    tensor: &TensorRef,
    name: &str,
) -> Result<&'a [u8], InferError> {
    let end = tensor
        .offset
        .checked_add(tensor.byte_size)
        .ok_or(InferError::Overflow("tensor slice end"))?;
    bytes
        .get(tensor.offset..end)
        .ok_or_else(|| InferError::TensorOutOfBounds {
            name: name.to_string(),
            offset: tensor.offset as u64,
            size: tensor.byte_size as u64,
            limit: bytes.len() as u64,
        })
}

fn expect_shape(
    name: &str,
    tensor: &TensorRef,
    rows: usize,
    cols: usize,
) -> Result<(), InferError> {
    if tensor.rows != rows || tensor.cols != cols {
        return Err(InferError::InvalidTensor(format!(
            "tensor `{name}` has shape {}x{} (rows x cols), expected {}x{}",
            tensor.rows, tensor.cols, rows, cols
        )));
    }
    Ok(())
}

fn load_vector(
    gguf: &Gguf,
    bytes: &[u8],
    name: &str,
    expected_len: usize,
) -> Result<Vec<f32>, InferError> {
    let info = require_tensor(gguf, name)?;
    if info.rows != 1 || info.cols != expected_len {
        return Err(InferError::InvalidTensor(format!(
            "vector tensor `{name}` has shape {}x{}, expected 1x{expected_len}",
            info.rows, info.cols
        )));
    }
    let tensor = TensorRef::from_info(gguf, info)?;
    let data = tensor_slice(bytes, &tensor, name)?;
    let mut out = Vec::new();
    out.try_reserve_exact(expected_len)
        .map_err(|_| InferError::InvalidConfig(format!("cannot allocate vector `{name}`")))?;
    out.resize(expected_len, 0.0_f32);
    dequantize_row(info.ty, data, &mut out)?;
    Ok(out)
}

fn optional_vector(
    gguf: &Gguf,
    bytes: &[u8],
    name: &str,
    expected_len: usize,
) -> Result<Option<Vec<f32>>, InferError> {
    if gguf.tensor(name).is_none() {
        return Ok(None);
    }
    Ok(Some(load_vector(gguf, bytes, name, expected_len)?))
}

fn metadata_u32(gguf: &Gguf, key: &str) -> Result<u32, InferError> {
    gguf.get_u32(key)
}

impl Model {
    /// Build a model view from parsed GGUF metadata and the mapped bytes.
    pub fn from_gguf(gguf: &Gguf, bytes: &[u8]) -> Result<Self, InferError> {
        if bytes.len() != gguf.file_len {
            return Err(InferError::InvalidConfig(format!(
                "mapped length {} does not match parsed GGUF length {}",
                bytes.len(),
                gguf.file_len
            )));
        }
        let architecture = gguf
            .get_string("general.architecture")
            .ok_or_else(|| InferError::MissingMetadata("general.architecture".to_string()))?
            .to_string();
        if architecture != "qwen2" && architecture != "llama" {
            return Err(InferError::UnsupportedArchitecture(architecture));
        }
        let name = gguf.get_opt_string("general.name");
        let file_type = match gguf.get("general.file_type") {
            None => None,
            Some(value) => Some(
                u32::try_from(value.as_u64().ok_or_else(|| {
                    InferError::Metadata("general.file_type is not an unsigned integer".to_string())
                })?)
                .map_err(|_| {
                    InferError::Metadata("general.file_type does not fit in u32".into())
                })?,
            ),
        };

        let n_layers = usize::try_from(metadata_u32(gguf, &format!("{architecture}.block_count"))?)
            .map_err(|_| InferError::Overflow("block_count"))?;
        let context_length = usize::try_from(metadata_u32(
            gguf,
            &format!("{architecture}.context_length"),
        )?)
        .map_err(|_| InferError::Overflow("context_length"))?;
        let n_embd = usize::try_from(metadata_u32(
            gguf,
            &format!("{architecture}.embedding_length"),
        )?)
        .map_err(|_| InferError::Overflow("embedding_length"))?;
        let n_ff = usize::try_from(metadata_u32(
            gguf,
            &format!("{architecture}.feed_forward_length"),
        )?)
        .map_err(|_| InferError::Overflow("feed_forward_length"))?;
        let n_head = usize::try_from(metadata_u32(
            gguf,
            &format!("{architecture}.attention.head_count"),
        )?)
        .map_err(|_| InferError::Overflow("head_count"))?;
        let n_head_kv = match gguf.get(&format!("{architecture}.attention.head_count_kv")) {
            Some(_) => usize::try_from(metadata_u32(
                gguf,
                &format!("{architecture}.attention.head_count_kv"),
            )?)
            .map_err(|_| InferError::Overflow("head_count_kv"))?,
            None => n_head,
        };

        if n_layers == 0 || n_layers > 1024 {
            return Err(InferError::InvalidConfig(format!(
                "block_count {n_layers} is out of range"
            )));
        }
        if context_length == 0 {
            return Err(InferError::InvalidConfig(
                "context_length must be positive".to_string(),
            ));
        }
        if n_embd == 0 || n_ff == 0 {
            return Err(InferError::InvalidConfig(
                "embedding_length and feed_forward_length must be positive".to_string(),
            ));
        }
        if n_head == 0 || n_head_kv == 0 || n_embd % n_head != 0 {
            return Err(InferError::InvalidConfig(format!(
                "invalid head configuration: embedding {n_embd}, heads {n_head}, kv heads {n_head_kv}"
            )));
        }
        if n_head % n_head_kv != 0 {
            return Err(InferError::InvalidConfig(format!(
                "head_count {n_head} is not a multiple of head_count_kv {n_head_kv}"
            )));
        }
        let head_dim = n_embd / n_head;
        if head_dim == 0 || head_dim % 2 != 0 {
            return Err(InferError::InvalidConfig(format!(
                "head_dim {head_dim} must be positive and even for RoPE"
            )));
        }
        let kv_dim = n_head_kv
            .checked_mul(head_dim)
            .ok_or(InferError::Overflow("kv_dim"))?;

        let rope_theta = match gguf.get(&format!("{architecture}.rope.freq_base")) {
            Some(_) => gguf.get_f32(&format!("{architecture}.rope.freq_base"))?,
            None => 10_000.0_f32,
        };
        if !rope_theta.is_finite() || rope_theta <= 0.0 {
            return Err(InferError::InvalidConfig(format!(
                "rope.freq_base {rope_theta} must be finite and positive"
            )));
        }
        let rms_eps = match gguf.get(&format!("{architecture}.attention.layer_norm_rms_epsilon")) {
            Some(_) => gguf.get_f32(&format!("{architecture}.attention.layer_norm_rms_epsilon"))?,
            None => 1e-5_f32,
        };
        if !rms_eps.is_finite() || rms_eps < 0.0 {
            return Err(InferError::InvalidConfig(format!(
                "rms epsilon {rms_eps} must be finite and non-negative"
            )));
        }

        let embd_info = require_tensor(gguf, "token_embd.weight")?;
        let token_embd = TensorRef::from_info(gguf, embd_info)?;
        expect_shape("token_embd.weight", &token_embd, embd_info.rows, n_embd)?;
        let vocab_size = token_embd.rows;
        if vocab_size == 0 {
            return Err(InferError::InvalidConfig(
                "vocabulary size must be positive".to_string(),
            ));
        }

        let (output, tied_embeddings) = match gguf.tensor("output.weight") {
            Some(info) => {
                let tensor = TensorRef::from_info(gguf, info)?;
                expect_shape("output.weight", &tensor, vocab_size, n_embd)?;
                (tensor, false)
            }
            None => (token_embd, true),
        };
        let output_norm = load_vector(gguf, bytes, "output_norm.weight", n_embd)?;

        let mut layers = Vec::new();
        layers
            .try_reserve_exact(n_layers)
            .map_err(|_| InferError::InvalidConfig("cannot allocate layer table".to_string()))?;
        for layer_idx in 0..n_layers {
            let prefix = format!("blk.{layer_idx}");
            let attn_norm =
                load_vector(gguf, bytes, &format!("{prefix}.attn_norm.weight"), n_embd)?;
            let attn_q_info = require_tensor(gguf, &format!("{prefix}.attn_q.weight"))?;
            let attn_q = TensorRef::from_info(gguf, attn_q_info)?;
            expect_shape(&format!("{prefix}.attn_q.weight"), &attn_q, n_embd, n_embd)?;
            let attn_k_info = require_tensor(gguf, &format!("{prefix}.attn_k.weight"))?;
            let attn_k = TensorRef::from_info(gguf, attn_k_info)?;
            expect_shape(&format!("{prefix}.attn_k.weight"), &attn_k, kv_dim, n_embd)?;
            let attn_v_info = require_tensor(gguf, &format!("{prefix}.attn_v.weight"))?;
            let attn_v = TensorRef::from_info(gguf, attn_v_info)?;
            expect_shape(&format!("{prefix}.attn_v.weight"), &attn_v, kv_dim, n_embd)?;
            let attn_o_info = require_tensor(gguf, &format!("{prefix}.attn_output.weight"))?;
            let attn_o = TensorRef::from_info(gguf, attn_o_info)?;
            expect_shape(
                &format!("{prefix}.attn_output.weight"),
                &attn_o,
                n_embd,
                n_embd,
            )?;
            let attn_q_bias =
                optional_vector(gguf, bytes, &format!("{prefix}.attn_q.bias"), n_embd)?;
            let attn_k_bias =
                optional_vector(gguf, bytes, &format!("{prefix}.attn_k.bias"), kv_dim)?;
            let attn_v_bias =
                optional_vector(gguf, bytes, &format!("{prefix}.attn_v.bias"), kv_dim)?;
            let ffn_norm = load_vector(gguf, bytes, &format!("{prefix}.ffn_norm.weight"), n_embd)?;
            let ffn_gate_info = require_tensor(gguf, &format!("{prefix}.ffn_gate.weight"))?;
            let ffn_gate = TensorRef::from_info(gguf, ffn_gate_info)?;
            expect_shape(
                &format!("{prefix}.ffn_gate.weight"),
                &ffn_gate,
                n_ff,
                n_embd,
            )?;
            let ffn_up_info = require_tensor(gguf, &format!("{prefix}.ffn_up.weight"))?;
            let ffn_up = TensorRef::from_info(gguf, ffn_up_info)?;
            expect_shape(&format!("{prefix}.ffn_up.weight"), &ffn_up, n_ff, n_embd)?;
            let ffn_down_info = require_tensor(gguf, &format!("{prefix}.ffn_down.weight"))?;
            let ffn_down = TensorRef::from_info(gguf, ffn_down_info)?;
            expect_shape(
                &format!("{prefix}.ffn_down.weight"),
                &ffn_down,
                n_embd,
                n_ff,
            )?;
            layers.push(LayerWeights {
                attn_norm,
                attn_q,
                attn_k,
                attn_v,
                attn_o,
                attn_q_bias,
                attn_k_bias,
                attn_v_bias,
                ffn_norm,
                ffn_gate,
                ffn_up,
                ffn_down,
            });
        }

        let half = head_dim / 2;
        let mut rope_inv_freq = Vec::new();
        rope_inv_freq
            .try_reserve_exact(half)
            .map_err(|_| InferError::InvalidConfig("cannot allocate RoPE table".to_string()))?;
        for i in 0..half {
            let exponent = (2 * i) as f32 / head_dim as f32;
            rope_inv_freq.push(rope_theta.powf(-exponent));
        }

        Ok(Self {
            config: ModelConfig {
                architecture,
                name,
                file_type,
                n_layers,
                context_length,
                n_embd,
                n_ff,
                n_head,
                n_head_kv,
                head_dim,
                kv_dim,
                rope_theta,
                rms_eps,
                vocab_size,
            },
            layers,
            token_embd,
            output,
            tied_embeddings,
            output_norm,
            rope_inv_freq,
            kernel: Kernel::detect(),
        })
    }

    fn matvec_into(
        &self,
        bytes: &[u8],
        tensor: &TensorRef,
        name: &str,
        x: &[f32],
        y: &mut [f32],
    ) -> Result<(), InferError> {
        let weights = tensor_slice(bytes, tensor, name)?;
        self.kernel
            .matvec(tensor.ty, tensor.rows, tensor.cols, weights, x, y)
    }

    /// Run one token at position `pos`, writing logits into `scratch.logits`.
    pub fn forward(
        &self,
        bytes: &[u8],
        cache: &mut KvCache,
        scratch: &mut ForwardScratch,
        token: u32,
        pos: usize,
    ) -> Result<(), InferError> {
        let config = &self.config;
        if pos >= cache.capacity {
            return Err(InferError::InvalidConfig(format!(
                "position {pos} exceeds KV cache capacity {}",
                cache.capacity
            )));
        }
        if cache.n_layers != config.n_layers || cache.kv_dim != config.kv_dim {
            return Err(InferError::InvalidConfig(
                "KV cache shape does not match the model".to_string(),
            ));
        }
        let layer_stride = cache
            .capacity
            .checked_mul(cache.kv_dim)
            .ok_or(InferError::Overflow("KV cache stride"))?;
        let expected_cache = config
            .n_layers
            .checked_mul(layer_stride)
            .ok_or(InferError::Overflow("KV cache size"))?;
        if cache.keys.len() != expected_cache || cache.values.len() != expected_cache {
            return Err(InferError::InvalidConfig(
                "KV cache buffers do not match the model".to_string(),
            ));
        }
        if !scratch.matches(config, cache.capacity) {
            return Err(InferError::InvalidConfig(
                "scratch buffers do not match the model or cache capacity".to_string(),
            ));
        }
        let token_index = token as usize;
        if token_index >= config.vocab_size {
            return Err(InferError::InvalidArgument(format!(
                "token id {token} is outside vocabulary size {}",
                config.vocab_size
            )));
        }

        // Embedding lookup: dequantize one row into the residual buffer.
        let embd_weights = tensor_slice(bytes, &self.token_embd, "token_embd.weight")?;
        let row_start = token_index
            .checked_mul(self.token_embd.row_bytes)
            .ok_or(InferError::Overflow("embedding row offset"))?;
        let row_end = row_start
            .checked_add(self.token_embd.row_bytes)
            .ok_or(InferError::Overflow("embedding row end"))?;
        let row = embd_weights.get(row_start..row_end).ok_or_else(|| {
            InferError::InvalidTensor(format!(
                "embedding row {token} lies outside token_embd.weight"
            ))
        })?;
        dequantize_row(self.token_embd.ty, row, &mut scratch.x)?;

        // RoPE tables for this position (shared by all heads and layers).
        let half = config.head_dim / 2;
        let pos_f = pos as f32;
        for i in 0..half {
            let angle = pos_f * self.rope_inv_freq[i];
            scratch.cos[i] = angle.cos();
            scratch.sin[i] = angle.sin();
        }

        let d = config.head_dim;
        let group = config.n_head / config.n_head_kv;
        let scale = 1.0_f32 / (d as f32).sqrt();

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            // Attention block.
            rms_norm(
                &scratch.x,
                &layer.attn_norm,
                config.rms_eps,
                &mut scratch.norm,
            )?;
            self.matvec_into(
                bytes,
                &layer.attn_q,
                "attn_q.weight",
                &scratch.norm,
                &mut scratch.q,
            )?;
            if let Some(bias) = &layer.attn_q_bias {
                for (v, b) in scratch.q.iter_mut().zip(bias.iter()) {
                    *v += *b;
                }
            }
            self.matvec_into(
                bytes,
                &layer.attn_k,
                "attn_k.weight",
                &scratch.norm,
                &mut scratch.k,
            )?;
            if let Some(bias) = &layer.attn_k_bias {
                for (v, b) in scratch.k.iter_mut().zip(bias.iter()) {
                    *v += *b;
                }
            }
            self.matvec_into(
                bytes,
                &layer.attn_v,
                "attn_v.weight",
                &scratch.norm,
                &mut scratch.v,
            )?;
            if let Some(bias) = &layer.attn_v_bias {
                for (v, b) in scratch.v.iter_mut().zip(bias.iter()) {
                    *v += *b;
                }
            }

            // NeoX-style RoPE on each query and key head.
            for head in scratch.q.chunks_exact_mut(d) {
                apply_rope(head, &scratch.cos, &scratch.sin)?;
            }
            for head in scratch.k.chunks_exact_mut(d) {
                apply_rope(head, &scratch.cos, &scratch.sin)?;
            }

            // Store the new key/value in the cache.
            let slot_start = layer_idx
                .checked_mul(layer_stride)
                .and_then(|base| base.checked_add(pos.checked_mul(config.kv_dim)?))
                .ok_or(InferError::Overflow("KV cache slot offset"))?;
            let slot_end = slot_start
                .checked_add(config.kv_dim)
                .ok_or(InferError::Overflow("KV cache slot end"))?;
            let k_slot = cache.keys.get_mut(slot_start..slot_end).ok_or_else(|| {
                InferError::InvalidConfig("KV cache key slot out of bounds".to_string())
            })?;
            k_slot.copy_from_slice(&scratch.k);
            let v_slot = cache.values.get_mut(slot_start..slot_end).ok_or_else(|| {
                InferError::InvalidConfig("KV cache value slot out of bounds".to_string())
            })?;
            v_slot.copy_from_slice(&scratch.v);

            // Multi-head attention with grouped KV heads.
            let layer_base = layer_idx * layer_stride;
            let kv_stride = config.kv_dim;
            for (head_idx, qh) in scratch.q.chunks_exact(d).enumerate() {
                let kv_head = head_idx / group;
                let kv_offset = kv_head * d;
                for t in 0..=pos {
                    let k_base = layer_base + t * kv_stride + kv_offset;
                    let k_vec = &cache.keys[k_base..k_base + d];
                    let mut dot = 0.0_f32;
                    for (qv, kv) in qh.iter().zip(k_vec.iter()) {
                        dot += *qv * *kv;
                    }
                    scratch.scores[t] = dot * scale;
                }
                softmax_in_place(&mut scratch.scores[..=pos])?;
                let out_head = &mut scratch.attn_out[head_idx * d..(head_idx + 1) * d];
                out_head.fill(0.0_f32);
                for t in 0..=pos {
                    let weight = scratch.scores[t];
                    let v_base = layer_base + t * kv_stride + kv_offset;
                    let v_vec = &cache.values[v_base..v_base + d];
                    for (ov, vv) in out_head.iter_mut().zip(v_vec.iter()) {
                        *ov += weight * *vv;
                    }
                }
            }

            self.matvec_into(
                bytes,
                &layer.attn_o,
                "attn_output.weight",
                &scratch.attn_out,
                &mut scratch.proj,
            )?;
            for (x, p) in scratch.x.iter_mut().zip(scratch.proj.iter()) {
                *x += *p;
            }

            // SwiGLU feed-forward block.
            rms_norm(
                &scratch.x,
                &layer.ffn_norm,
                config.rms_eps,
                &mut scratch.norm,
            )?;
            self.matvec_into(
                bytes,
                &layer.ffn_gate,
                "ffn_gate.weight",
                &scratch.norm,
                &mut scratch.gate,
            )?;
            self.matvec_into(
                bytes,
                &layer.ffn_up,
                "ffn_up.weight",
                &scratch.norm,
                &mut scratch.up,
            )?;
            swiglu_in_place(&mut scratch.gate, &scratch.up)?;
            self.matvec_into(
                bytes,
                &layer.ffn_down,
                "ffn_down.weight",
                &scratch.gate,
                &mut scratch.proj,
            )?;
            for (x, p) in scratch.x.iter_mut().zip(scratch.proj.iter()) {
                *x += *p;
            }
        }

        rms_norm(
            &scratch.x,
            &self.output_norm,
            config.rms_eps,
            &mut scratch.norm,
        )?;
        self.matvec_into(
            bytes,
            &self.output,
            "output.weight",
            &scratch.norm,
            &mut scratch.logits,
        )?;
        Ok(())
    }

    /// Current logits after the last `forward` call.
    pub fn logits<'a>(&self, scratch: &'a ForwardScratch) -> &'a [f32] {
        &scratch.logits
    }
}

/// RMS normalization: `out[i] = x[i] * weight[i] / sqrt(mean(x^2) + eps)`.
pub fn rms_norm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) -> Result<(), InferError> {
    if x.len() != weight.len() || x.len() != out.len() || x.is_empty() {
        return Err(InferError::InvalidConfig(
            "rms_norm length mismatch or empty input".to_string(),
        ));
    }
    let mut sum_sq = 0.0_f32;
    for &v in x {
        sum_sq += v * v;
    }
    let mean = sum_sq / x.len() as f32;
    let inv = 1.0_f32 / (mean + eps).sqrt();
    for ((o, &v), &w) in out.iter_mut().zip(x.iter()).zip(weight.iter()) {
        *o = v * inv * w;
    }
    Ok(())
}

/// Apply NeoX-style RoPE rotation to one head vector in place.
pub fn apply_rope(vec: &mut [f32], cos: &[f32], sin: &[f32]) -> Result<(), InferError> {
    if !vec.len().is_multiple_of(2) {
        return Err(InferError::InvalidConfig(
            "RoPE vector length must be even".to_string(),
        ));
    }
    let half = vec.len() / 2;
    if cos.len() < half || sin.len() < half {
        return Err(InferError::InvalidConfig(
            "RoPE table is shorter than half the head dimension".to_string(),
        ));
    }
    for i in 0..half {
        let x1 = vec[i];
        let x2 = vec[i + half];
        let c = cos[i];
        let s = sin[i];
        vec[i] = x1 * c - x2 * s;
        vec[i + half] = x2 * c + x1 * s;
    }
    Ok(())
}

/// SiLU activation: `x * sigmoid(x)`.
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// SwiGLU: `gate[i] = silu(gate[i]) * up[i]` in place.
pub fn swiglu_in_place(gate: &mut [f32], up: &[f32]) -> Result<(), InferError> {
    if gate.len() != up.len() {
        return Err(InferError::InvalidConfig(
            "swiglu length mismatch".to_string(),
        ));
    }
    for (g, &u) in gate.iter_mut().zip(up.iter()) {
        *g = silu(*g) * u;
    }
    Ok(())
}

/// Numerically stable in-place softmax.
pub fn softmax_in_place(values: &mut [f32]) -> Result<(), InferError> {
    if values.is_empty() {
        return Err(InferError::Numerical(
            "cannot compute softmax of empty slice".to_string(),
        ));
    }
    let mut max_value = f32::NEG_INFINITY;
    for &v in values.iter() {
        if v > max_value {
            max_value = v;
        }
    }
    if !max_value.is_finite() {
        return Err(InferError::Numerical(
            "softmax input contains no finite value".to_string(),
        ));
    }
    let mut sum = 0.0_f32;
    for v in values.iter_mut() {
        *v = (*v - max_value).exp();
        sum += *v;
    }
    if !sum.is_finite() || sum <= 0.0 {
        return Err(InferError::Numerical(
            "softmax normalization failed".to_string(),
        ));
    }
    let inv = 1.0_f32 / sum;
    for v in values.iter_mut() {
        *v *= inv;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rms_norm_known_values() {
        let x = [3.0_f32, 4.0];
        let w = [1.0_f32, 2.0];
        let mut out = [0.0_f32; 2];
        rms_norm(&x, &w, 0.0, &mut out).expect("rms_norm");
        let rsqrt = 1.0_f32 / 12.5_f32.sqrt();
        assert!((out[0] - 3.0 * rsqrt).abs() < 1e-6);
        assert!((out[1] - 8.0 * rsqrt).abs() < 1e-6);

        let mut out_eps = [0.0_f32; 2];
        rms_norm(&x, &w, 3.5, &mut out_eps).expect("rms_norm eps");
        let rsqrt_eps = 1.0_f32 / 16.0_f32.sqrt();
        assert!((out_eps[0] - 3.0 * rsqrt_eps).abs() < 1e-6);
        assert!(matches!(
            rms_norm(&x, &[1.0], 0.0, &mut out),
            Err(InferError::InvalidConfig(_))
        ));
    }

    #[test]
    fn rope_identity_and_rotation() {
        let mut v = [1.0_f32, 2.0, 3.0, 4.0];
        let cos = [1.0_f32, 1.0];
        let sin = [0.0_f32, 0.0];
        apply_rope(&mut v, &cos, &sin).expect("identity rope");
        assert_eq!(v, [1.0, 2.0, 3.0, 4.0]);

        let cos = [0.0_f32, 0.0];
        let sin = [1.0_f32, 1.0];
        apply_rope(&mut v, &cos, &sin).expect("quarter-turn rope");
        assert!((v[0] + 3.0).abs() < 1e-6);
        assert!((v[1] + 4.0).abs() < 1e-6);
        assert!((v[2] - 1.0).abs() < 1e-6);
        assert!((v[3] - 2.0).abs() < 1e-6);

        // Rotation preserves the L2 norm.
        let x = [0.7_f32, -1.3, 2.1, 0.4, 1.9, 0.2];
        let norm_before: f32 = x.iter().map(|v| v * v).sum();
        let mut rotated = x;
        let cos = [0.6_f32, 0.8, -0.3];
        let sin = [0.8_f32, -0.6, 0.953_939_1];
        apply_rope(&mut rotated, &cos, &sin).expect("rope");
        let norm_after: f32 = rotated.iter().map(|v| v * v).sum();
        assert!((norm_before - norm_after).abs() < 1e-4);
    }

    #[test]
    fn silu_and_swiglu() {
        assert_eq!(silu(0.0), 0.0);
        assert!((silu(1.0) - 0.731_058_6).abs() < 1e-5);
        let mut gate = [0.0_f32, 1.0];
        let up = [5.0_f32, 2.0];
        swiglu_in_place(&mut gate, &up).expect("swiglu");
        assert_eq!(gate[0], 0.0);
        assert!((gate[1] - 2.0 * 0.731_058_6).abs() < 1e-5);
        assert!(matches!(
            swiglu_in_place(&mut gate, &[1.0]),
            Err(InferError::InvalidConfig(_))
        ));
    }

    #[test]
    fn softmax_is_stable_and_normalized() {
        let mut v = [1.0_f32, 2.0, 3.0];
        softmax_in_place(&mut v).expect("softmax");
        let sum: f32 = v.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5);
        assert!(v[0] < v[1] && v[1] < v[2]);

        let mut large = [1000.0_f32, 1000.0];
        softmax_in_place(&mut large).expect("softmax large");
        assert!((large[0] - 0.5).abs() < 1e-6);
        assert!((large[1] - 0.5).abs() < 1e-6);

        assert!(matches!(
            softmax_in_place(&mut []),
            Err(InferError::Numerical(_))
        ));
        assert!(matches!(
            softmax_in_place(&mut [f32::NAN]),
            Err(InferError::Numerical(_))
        ));
    }
}
