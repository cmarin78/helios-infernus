//! Qwen2.5 / Llama decoder: `RMSNorm`, `RoPE` (NeoX), `GQA`, `SwiGLU`.
//!
//! All activations are `f32`; weights stay quantized in the `mmap` (`Q8_0`,
//! `Q4_K`, `Q6_K`) and are dequantized in registers by the kernels in
//! [`crate::quant`].

use crate::error::InferError;
use crate::gguf::{Gguf, TensorInfo};
use crate::kv_arena::KvArena;
use crate::quant::{dequantize_row, Kernel, QuantType};
use crate::vulkan::{GpuBackend, GpuProgress};
use std::cell::RefCell;
use std::sync::mpsc;

/// Maximum number of tokens processed by one batched GPU dispatch. Larger
/// batches are chunked by [`Model::forward_batch`] and the Engine prefill.
pub(crate) const MAX_BATCH_TOKENS: usize = 64;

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
    /// Optional Vulkan backend attached by the engine when offload is enabled.
    gpu: RefCell<Option<GpuBackend>>,
}

/// Reusable `f32` scratch buffers for one sequence (no per-token allocations).
pub struct ForwardScratch {
    pub(crate) x: Vec<f32>,
    pub(crate) norm: Vec<f32>,
    pub(crate) q: Vec<f32>,
    pub(crate) k: Vec<f32>,
    pub(crate) v: Vec<f32>,
    pub(crate) attn_out: Vec<f32>,
    pub(crate) proj: Vec<f32>,
    pub(crate) gate: Vec<f32>,
    pub(crate) up: Vec<f32>,
    pub(crate) logits: Vec<f32>,
    pub(crate) scores: Vec<f32>,
    pub(crate) cos: Vec<f32>,
    pub(crate) sin: Vec<f32>,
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

/// Reusable activation buffers for a batched verification pass.
///
/// Buffers use a token-major layout: token `b` occupies
/// `[b * stride, (b + 1) * stride)`. The batch size is fixed at construction.
pub struct BatchScratch {
    pub(crate) batch: usize,
    vocab_size: usize,
    pub(crate) x: Vec<f32>,
    norm: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn_out: Vec<f32>,
    proj: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    pub(crate) logits: Vec<f32>,
    scores: Vec<f32>,
    pub(crate) cos: Vec<f32>,
    pub(crate) sin: Vec<f32>,
}

impl BatchScratch {
    /// Allocate batch buffers for `batch` tokens, `capacity` KV pages.
    pub fn new(config: &ModelConfig, capacity: usize, batch: usize) -> Result<Self, InferError> {
        if batch == 0 {
            return Err(InferError::InvalidConfig(
                "batch size must be greater than zero".to_string(),
            ));
        }
        let alloc = |len: usize, what: &'static str| -> Result<Vec<f32>, InferError> {
            let total = len
                .checked_mul(batch)
                .ok_or(InferError::Overflow("batch scratch length"))?;
            let mut v = Vec::new();
            v.try_reserve_exact(total)
                .map_err(|_| InferError::InvalidConfig(format!("cannot allocate {what}")))?;
            v.resize(total, 0.0_f32);
            Ok(v)
        };
        let half = config.head_dim / 2;
        Ok(Self {
            batch,
            vocab_size: config.vocab_size,
            x: alloc(config.n_embd, "batched residual buffer")?,
            norm: alloc(config.n_embd, "batched norm buffer")?,
            q: alloc(config.n_embd, "batched query buffer")?,
            k: alloc(config.kv_dim, "batched key buffer")?,
            v: alloc(config.kv_dim, "batched value buffer")?,
            attn_out: alloc(config.n_embd, "batched attention buffer")?,
            proj: alloc(config.n_embd, "batched projection buffer")?,
            gate: alloc(config.n_ff, "batched gate buffer")?,
            up: alloc(config.n_ff, "batched up buffer")?,
            logits: alloc(config.vocab_size, "batched logits buffer")?,
            scores: {
                let mut v = Vec::new();
                v.try_reserve_exact(capacity)
                    .map_err(|_| InferError::InvalidConfig("cannot allocate scores".to_string()))?;
                v.resize(capacity, 0.0_f32);
                v
            },
            cos: alloc(half, "batched RoPE cos buffer")?,
            sin: alloc(half, "batched RoPE sin buffer")?,
        })
    }

    /// Logits row for token `index` (`vocab_size` values).
    pub fn logits_row(&self, index: usize) -> Result<&[f32], InferError> {
        if index >= self.batch {
            return Err(InferError::InvalidConfig(format!(
                "logits row {index} exceeds batch size {}",
                self.batch
            )));
        }
        let start = index * self.vocab_size;
        Ok(&self.logits[start..start + self.vocab_size])
    }

    /// Mutable logits row for token `index`.
    pub(crate) fn logits_row_mut(&mut self, index: usize) -> Result<&mut [f32], InferError> {
        if index >= self.batch {
            return Err(InferError::InvalidConfig(format!(
                "logits row {index} exceeds batch size {}",
                self.batch
            )));
        }
        let start = index * self.vocab_size;
        Ok(&mut self.logits[start..start + self.vocab_size])
    }

    fn matches(&self, config: &ModelConfig, capacity: usize, batch: usize) -> bool {
        batch >= 1
            && batch <= self.batch
            && self.vocab_size == config.vocab_size
            && self.x.len() == self.batch * config.n_embd
            && self.norm.len() == self.batch * config.n_embd
            && self.q.len() == self.batch * config.n_embd
            && self.k.len() == self.batch * config.kv_dim
            && self.v.len() == self.batch * config.kv_dim
            && self.attn_out.len() == self.batch * config.n_embd
            && self.proj.len() == self.batch * config.n_embd
            && self.gate.len() == self.batch * config.n_ff
            && self.up.len() == self.batch * config.n_ff
            && self.logits.len() == self.batch * config.vocab_size
            && self.scores.len() == capacity
            && self.cos.len() == self.batch * (config.head_dim / 2)
            && self.sin.len() == self.batch * (config.head_dim / 2)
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
            gpu: RefCell::new(None),
        })
    }

    /// Attach an initialized Vulkan backend to this model.
    pub fn attach_gpu(&mut self, gpu: GpuBackend) {
        *self.gpu.borrow_mut() = Some(gpu);
    }

    /// Number of transformer layers offloaded to the Vulkan backend (0 = CPU).
    pub fn gpu_layers(&self) -> usize {
        self.gpu.borrow().as_ref().map_or(0, GpuBackend::gpu_layers)
    }

    /// Name of the Vulkan device when the GPU backend is attached.
    pub fn gpu_device_name(&self) -> Option<String> {
        self.gpu
            .borrow()
            .as_ref()
            .map(|gpu| gpu.device_name().to_string())
    }

    /// Device bytes requested by the Vulkan backend, when attached.
    pub fn gpu_allocated_bytes(&self) -> Option<u64> {
        self.gpu.borrow().as_ref().map(GpuBackend::allocated_bytes)
    }

    /// Effective VRAM budget enforced by the Vulkan backend, when attached.
    pub fn gpu_budget_bytes(&self) -> Option<u64> {
        self.gpu.borrow().as_ref().map(GpuBackend::budget_bytes)
    }

    /// Compute barriers recorded by the most recent GPU forward pass.
    pub fn gpu_last_compute_barriers(&self) -> Option<u64> {
        self.gpu
            .borrow()
            .as_ref()
            .map(GpuBackend::last_compute_barriers)
    }

    /// Whether the attached GPU backend can run fully-offloaded batched
    /// forward passes (all layers + output projection on the device).
    pub(crate) fn gpu_batch_capable(&self) -> bool {
        self.gpu
            .borrow()
            .as_ref()
            .is_some_and(GpuBackend::supports_batch)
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

    /// Run one token at logical position `pos`, writing logits into `scratch.logits`.
    ///
    /// `token_pages` maps each logical sequence position to a physical page in
    /// `arena`; positions `0..=pos` must be present and populated.
    pub fn forward(
        &self,
        bytes: &[u8],
        arena: &mut KvArena,
        token_pages: &[u32],
        scratch: &mut ForwardScratch,
        token: u32,
        pos: usize,
    ) -> Result<(), InferError> {
        let config = &self.config;
        if arena.n_layers() != config.n_layers || arena.kv_dim() != config.kv_dim {
            return Err(InferError::InvalidConfig(
                "KV arena shape does not match the model".to_string(),
            ));
        }
        if pos >= arena.capacity() {
            return Err(InferError::InvalidConfig(format!(
                "position {pos} exceeds KV arena capacity {}",
                arena.capacity()
            )));
        }
        if token_pages.len() <= pos {
            return Err(InferError::InvalidConfig(format!(
                "position {pos} has no KV page mapping (sequence has {} pages)",
                token_pages.len()
            )));
        }
        if !scratch.matches(config, arena.capacity()) {
            return Err(InferError::InvalidConfig(
                "scratch buffers do not match the model or KV arena capacity".to_string(),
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

        let mut start_layer = 0usize;
        if let Some(gpu) = self.gpu.borrow_mut().as_mut() {
            match gpu.forward_prefix(scratch, arena, token_pages, pos)? {
                GpuProgress::Completed => return Ok(()),
                GpuProgress::CpuFromLayer(next) => start_layer = next,
            }
        }

        for (layer_idx, layer) in self.layers.iter().enumerate().skip(start_layer) {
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

            // Store the new key/value in the arena page mapped to `pos`.
            let page = token_pages[pos];
            arena.write_kv(page, layer_idx, &scratch.k, &scratch.v)?;

            // Multi-head attention with grouped KV heads over logical pages.
            for (head_idx, qh) in scratch.q.chunks_exact(d).enumerate() {
                let kv_head = head_idx / group;
                let kv_offset = kv_head * d;
                for (t, &key_page) in token_pages.iter().take(pos + 1).enumerate() {
                    scratch.scores[t] = arena.key_dot(key_page, layer_idx, kv_offset, qh, scale)?;
                }
                softmax_in_place(&mut scratch.scores[..=pos])?;
                let out_head = &mut scratch.attn_out[head_idx * d..(head_idx + 1) * d];
                out_head.fill(0.0_f32);
                for (t, &value_page) in token_pages.iter().take(pos + 1).enumerate() {
                    let weight = scratch.scores[t];
                    arena.value_axpy(value_page, layer_idx, kv_offset, weight, out_head)?;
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

    /// CPU batched forward pass for `tokens` starting at logical position
    /// `start_pos`, writing one logits row per token into `scratch`.
    ///
    /// The arithmetic of every per-token dot product, norm, RoPE, attention
    /// step and activation is identical to [`Self::forward`] (same kernels,
    /// same reduction order), so greedy verification is token-exact against
    /// solo decoding. Weight rows are shared across the whole batch: each
    /// worker reuses an L2-sized weight block for every token in the batch.
    pub fn forward_batch(
        &self,
        bytes: &[u8],
        arena: &mut KvArena,
        token_pages: &[u32],
        scratch: &mut BatchScratch,
        tokens: &[u32],
        start_pos: usize,
    ) -> Result<(), InferError> {
        self.forward_batch_inner(bytes, arena, token_pages, scratch, tokens, start_pos, 0)
    }

    /// Batched forward where only the logits rows `logits_from..tokens.len()`
    /// are computed/downloaded (used by prefill, which only samples the last
    /// token). `logits_from >= tokens.len()` skips the output projection.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_batch_inner(
        &self,
        bytes: &[u8],
        arena: &mut KvArena,
        token_pages: &[u32],
        scratch: &mut BatchScratch,
        tokens: &[u32],
        start_pos: usize,
        logits_from: usize,
    ) -> Result<(), InferError> {
        let config = &self.config;
        let batch = tokens.len();
        if arena.n_layers() != config.n_layers || arena.kv_dim() != config.kv_dim {
            return Err(InferError::InvalidConfig(
                "KV arena shape does not match the model".to_string(),
            ));
        }
        if !scratch.matches(config, arena.capacity(), batch) {
            return Err(InferError::InvalidConfig(format!(
                "batch scratch does not match the model or batch size {batch}"
            )));
        }
        for (offset, &token) in tokens.iter().enumerate() {
            let pos = start_pos
                .checked_add(offset)
                .ok_or(InferError::Overflow("batch position"))?;
            if pos >= arena.capacity() {
                return Err(InferError::InvalidConfig(format!(
                    "position {pos} exceeds KV arena capacity {}",
                    arena.capacity()
                )));
            }
            if token_pages.len() <= pos {
                return Err(InferError::InvalidConfig(format!(
                    "position {pos} has no KV page mapping (sequence has {} pages)",
                    token_pages.len()
                )));
            }
            if token as usize >= config.vocab_size {
                return Err(InferError::InvalidArgument(format!(
                    "token id {token} is outside vocabulary size {}",
                    config.vocab_size
                )));
            }
        }
        if batch == 0 {
            return Ok(());
        }
        let n_embd = config.n_embd;
        let kv_dim = config.kv_dim;
        let half = config.head_dim / 2;
        let embd_weights = tensor_slice(bytes, &self.token_embd, "token_embd.weight")?;
        for (b, &token) in tokens.iter().enumerate() {
            let token_index = token as usize;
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
            dequantize_row(
                self.token_embd.ty,
                row,
                &mut scratch.x[b * n_embd..(b + 1) * n_embd],
            )?;
            let pos_f = (start_pos + b) as f32;
            for i in 0..half {
                let angle = pos_f * self.rope_inv_freq[i];
                scratch.cos[b * half + i] = angle.cos();
                scratch.sin[b * half + i] = angle.sin();
            }
        }

        if self.gpu_batch_capable() {
            let mut gpu_ref = self.gpu.borrow_mut();
            let gpu = gpu_ref
                .as_mut()
                .ok_or_else(|| InferError::Vulkan("Vulkan: missing batch backend".to_string()))?;
            let mut chunk_offset = 0usize;
            for chunk in tokens.chunks(MAX_BATCH_TOKENS) {
                let chunk_len = chunk.len();
                let local_from = logits_from.saturating_sub(chunk_offset).min(chunk_len);
                gpu.forward_batch(
                    scratch,
                    arena,
                    token_pages,
                    chunk_offset,
                    chunk_len,
                    start_pos + chunk_offset,
                    local_from,
                )?;
                chunk_offset += chunk_len;
            }
            return Ok(());
        }

        let kernel = self.kernel;
        let threads = batch_thread_count();
        let d = config.head_dim;
        let group = config.n_head / config.n_head_kv;
        let scale = 1.0_f32 / (d as f32).sqrt();
        let eps = config.rms_eps;

        std::thread::scope(|scope| -> Result<(), InferError> {
            let (done_tx, done_rx) = mpsc::channel::<Result<(), InferError>>();
            let mut senders = Vec::with_capacity(threads);
            for _ in 0..threads {
                let (tx, rx) = mpsc::channel::<MatvecTask>();
                senders.push(tx);
                let done = done_tx.clone();
                scope.spawn(move || {
                    while let Ok(task) = rx.recv() {
                        let result = run_matvec_task(task);
                        let _ = done.send(result);
                    }
                });
            }
            drop(done_tx);

            for (layer_idx, layer) in self.layers.iter().enumerate() {
                for b in 0..batch {
                    rms_norm(
                        &scratch.x[b * n_embd..(b + 1) * n_embd],
                        &layer.attn_norm,
                        eps,
                        &mut scratch.norm[b * n_embd..(b + 1) * n_embd],
                    )?;
                }
                let w_q = tensor_slice(bytes, &layer.attn_q, "attn_q.weight")?;
                matmul_batch(
                    kernel,
                    layer.attn_q.ty,
                    layer.attn_q.rows,
                    layer.attn_q.cols,
                    w_q,
                    &scratch.norm,
                    &mut scratch.q,
                    batch,
                    &senders,
                    &done_rx,
                )?;
                if let Some(bias) = &layer.attn_q_bias {
                    for b in 0..batch {
                        let q = &mut scratch.q[b * n_embd..(b + 1) * n_embd];
                        for (v, add) in q.iter_mut().zip(bias.iter()) {
                            *v += *add;
                        }
                    }
                }
                let w_k = tensor_slice(bytes, &layer.attn_k, "attn_k.weight")?;
                matmul_batch(
                    kernel,
                    layer.attn_k.ty,
                    layer.attn_k.rows,
                    layer.attn_k.cols,
                    w_k,
                    &scratch.norm,
                    &mut scratch.k,
                    batch,
                    &senders,
                    &done_rx,
                )?;
                if let Some(bias) = &layer.attn_k_bias {
                    for b in 0..batch {
                        let k = &mut scratch.k[b * kv_dim..(b + 1) * kv_dim];
                        for (v, add) in k.iter_mut().zip(bias.iter()) {
                            *v += *add;
                        }
                    }
                }
                let w_v = tensor_slice(bytes, &layer.attn_v, "attn_v.weight")?;
                matmul_batch(
                    kernel,
                    layer.attn_v.ty,
                    layer.attn_v.rows,
                    layer.attn_v.cols,
                    w_v,
                    &scratch.norm,
                    &mut scratch.v,
                    batch,
                    &senders,
                    &done_rx,
                )?;
                if let Some(bias) = &layer.attn_v_bias {
                    for b in 0..batch {
                        let v = &mut scratch.v[b * kv_dim..(b + 1) * kv_dim];
                        for (val, add) in v.iter_mut().zip(bias.iter()) {
                            *val += *add;
                        }
                    }
                }

                for b in 0..batch {
                    let pos = start_pos + b;
                    let cos = &scratch.cos[b * half..(b + 1) * half];
                    let sin = &scratch.sin[b * half..(b + 1) * half];
                    let q = &mut scratch.q[b * n_embd..(b + 1) * n_embd];
                    let k = &mut scratch.k[b * kv_dim..(b + 1) * kv_dim];
                    let v = &scratch.v[b * kv_dim..(b + 1) * kv_dim];
                    for head in q.chunks_exact_mut(d) {
                        apply_rope(head, cos, sin)?;
                    }
                    for head in k.chunks_exact_mut(d) {
                        apply_rope(head, cos, sin)?;
                    }
                    let page = token_pages[pos];
                    arena.write_kv(page, layer_idx, k, v)?;
                    let attn_out = &mut scratch.attn_out[b * n_embd..(b + 1) * n_embd];
                    for (head_idx, qh) in q.chunks_exact(d).enumerate() {
                        let kv_head = head_idx / group;
                        let kv_offset = kv_head * d;
                        for (t, &key_page) in token_pages.iter().take(pos + 1).enumerate() {
                            scratch.scores[t] =
                                arena.key_dot(key_page, layer_idx, kv_offset, qh, scale)?;
                        }
                        softmax_in_place(&mut scratch.scores[..=pos])?;
                        let out_head = &mut attn_out[head_idx * d..(head_idx + 1) * d];
                        out_head.fill(0.0_f32);
                        for (t, &value_page) in token_pages.iter().take(pos + 1).enumerate() {
                            let weight = scratch.scores[t];
                            arena.value_axpy(value_page, layer_idx, kv_offset, weight, out_head)?;
                        }
                    }
                }

                let w_o = tensor_slice(bytes, &layer.attn_o, "attn_output.weight")?;
                matmul_batch(
                    kernel,
                    layer.attn_o.ty,
                    layer.attn_o.rows,
                    layer.attn_o.cols,
                    w_o,
                    &scratch.attn_out,
                    &mut scratch.proj,
                    batch,
                    &senders,
                    &done_rx,
                )?;
                for (x, p) in scratch.x.iter_mut().zip(scratch.proj.iter()) {
                    *x += *p;
                }

                for b in 0..batch {
                    rms_norm(
                        &scratch.x[b * n_embd..(b + 1) * n_embd],
                        &layer.ffn_norm,
                        eps,
                        &mut scratch.norm[b * n_embd..(b + 1) * n_embd],
                    )?;
                }
                let w_gate = tensor_slice(bytes, &layer.ffn_gate, "ffn_gate.weight")?;
                matmul_batch(
                    kernel,
                    layer.ffn_gate.ty,
                    layer.ffn_gate.rows,
                    layer.ffn_gate.cols,
                    w_gate,
                    &scratch.norm,
                    &mut scratch.gate,
                    batch,
                    &senders,
                    &done_rx,
                )?;
                let w_up = tensor_slice(bytes, &layer.ffn_up, "ffn_up.weight")?;
                matmul_batch(
                    kernel,
                    layer.ffn_up.ty,
                    layer.ffn_up.rows,
                    layer.ffn_up.cols,
                    w_up,
                    &scratch.norm,
                    &mut scratch.up,
                    batch,
                    &senders,
                    &done_rx,
                )?;
                swiglu_in_place(&mut scratch.gate, &scratch.up)?;
                let w_down = tensor_slice(bytes, &layer.ffn_down, "ffn_down.weight")?;
                matmul_batch(
                    kernel,
                    layer.ffn_down.ty,
                    layer.ffn_down.rows,
                    layer.ffn_down.cols,
                    w_down,
                    &scratch.gate,
                    &mut scratch.proj,
                    batch,
                    &senders,
                    &done_rx,
                )?;
                for (x, p) in scratch.x.iter_mut().zip(scratch.proj.iter()) {
                    *x += *p;
                }
            }

            for b in 0..batch {
                rms_norm(
                    &scratch.x[b * n_embd..(b + 1) * n_embd],
                    &self.output_norm,
                    eps,
                    &mut scratch.norm[b * n_embd..(b + 1) * n_embd],
                )?;
            }
            let w_out = tensor_slice(bytes, &self.output, "output.weight")?;
            matmul_batch(
                kernel,
                self.output.ty,
                self.output.rows,
                self.output.cols,
                w_out,
                &scratch.norm,
                &mut scratch.logits,
                batch,
                &senders,
                &done_rx,
            )?;
            // Dropping `senders` closes every worker channel; the scope joins
            // all workers before returning.
            drop(senders);
            Ok(())
        })?;
        Ok(())
    }
}

struct MatvecTask {
    kernel: Kernel,
    ty: QuantType,
    cols: usize,
    batch: usize,
    y_rows: usize,
    row_offset: usize,
    partition_rows: usize,
    weights: *const u8,
    xs: *const f32,
    y: *mut f32,
}

// SAFETY: the raw pointers refer to buffers owned by the scoped caller; each
// task writes only to its own disjoint row partition of `y` and the main
// thread waits for every worker before reading or mutating any buffer.
unsafe impl Send for MatvecTask {}

fn batch_thread_count() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .max(1)
}

fn run_matvec_task(task: MatvecTask) -> Result<(), InferError> {
    let row_bytes = task.ty.row_bytes(task.cols).ok_or_else(|| {
        InferError::InvalidTensor(format!(
            "columns {} are not aligned to {} block size {}",
            task.cols,
            task.ty.name(),
            task.ty.block_size()
        ))
    })?;
    let expected = task
        .partition_rows
        .checked_mul(row_bytes)
        .ok_or(InferError::Overflow("batch matvec weights"))?;
    // SAFETY: the caller validated the partition length before constructing
    // the task and `weights` points at `expected` live bytes for the scope.
    let weights = unsafe { std::slice::from_raw_parts(task.weights, expected) };
    #[cfg(target_arch = "x86_64")]
    if task.kernel.avx2
        && matches!(task.ty, QuantType::Q8_0 | QuantType::Q4K | QuantType::Q6K)
        && task.batch >= 2
    {
        let group_count = task.batch.div_ceil(5).max(1);
        let group_size = task.batch.div_ceil(group_count);
        for local in 0..task.partition_rows {
            // SAFETY: `local < partition_rows` and `weights` has
            // `partition_rows * row_bytes` bytes; AVX2 was detected. Wide
            // batches are split into balanced groups of at most five tokens
            // so the register-resident accumulators do not spill; the
            // weight row stays hot in L1 across groups.
            unsafe {
                let row = weights.as_ptr().add(local * row_bytes);
                let mut group_start = 0usize;
                while group_start < task.batch {
                    let count = group_size.min(task.batch - group_start);
                    match count {
                        1 => run_batched_row::<1>(
                            task.ty,
                            task.cols,
                            row,
                            task.xs.add(group_start * task.cols),
                            task.y,
                            task.y_rows,
                            task.row_offset,
                            local,
                            group_start,
                        ),
                        2 => run_batched_row::<2>(
                            task.ty,
                            task.cols,
                            row,
                            task.xs.add(group_start * task.cols),
                            task.y,
                            task.y_rows,
                            task.row_offset,
                            local,
                            group_start,
                        ),
                        3 => run_batched_row::<3>(
                            task.ty,
                            task.cols,
                            row,
                            task.xs.add(group_start * task.cols),
                            task.y,
                            task.y_rows,
                            task.row_offset,
                            local,
                            group_start,
                        ),
                        4 => run_batched_row::<4>(
                            task.ty,
                            task.cols,
                            row,
                            task.xs.add(group_start * task.cols),
                            task.y,
                            task.y_rows,
                            task.row_offset,
                            local,
                            group_start,
                        ),
                        5 => run_batched_row::<5>(
                            task.ty,
                            task.cols,
                            row,
                            task.xs.add(group_start * task.cols),
                            task.y,
                            task.y_rows,
                            task.row_offset,
                            local,
                            group_start,
                        ),
                        _ => unreachable!(),
                    }
                    group_start += count;
                }
            }
        }
        return Ok(());
    }
    let block_bytes = 512 * 1024;
    let block_rows = (block_bytes / row_bytes.max(1))
        .max(1)
        .min(task.partition_rows);
    let mut scratch = Vec::new();
    scratch.try_reserve_exact(block_rows).map_err(|_| {
        InferError::InvalidConfig("cannot allocate matvec block buffer".to_string())
    })?;
    scratch.resize(block_rows, 0.0_f32);
    let mut local = 0usize;
    while local < task.partition_rows {
        let count = block_rows.min(task.partition_rows - local);
        let w_block = &weights[local * row_bytes..(local + count) * row_bytes];
        for b in 0..task.batch {
            // SAFETY: `xs` points at `batch * cols` live values for the scope.
            let x = unsafe { std::slice::from_raw_parts(task.xs.add(b * task.cols), task.cols) };
            task.kernel
                .matvec(task.ty, count, task.cols, w_block, x, &mut scratch[..count])?;
            let offset = b * task.y_rows + task.row_offset + local;
            // SAFETY: `y` has `batch * y_rows` elements (validated by the
            // caller); each task owns a disjoint `row_offset..` partition and
            // the main thread waits for all workers before reading.
            unsafe {
                let dst = std::slice::from_raw_parts_mut(task.y.add(offset), count);
                dst.copy_from_slice(&scratch[..count]);
            }
        }
        local += count;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn matmul_batch(
    kernel: Kernel,
    ty: QuantType,
    rows: usize,
    cols: usize,
    weights: &[u8],
    xs: &[f32],
    ys: &mut [f32],
    batch: usize,
    senders: &[mpsc::Sender<MatvecTask>],
    done_rx: &mpsc::Receiver<Result<(), InferError>>,
) -> Result<(), InferError> {
    let row_bytes = ty.row_bytes(cols).ok_or_else(|| {
        InferError::InvalidTensor(format!(
            "columns {cols} are not aligned to {} block size {}",
            ty.name(),
            ty.block_size()
        ))
    })?;
    let expected = rows
        .checked_mul(row_bytes)
        .ok_or(InferError::Overflow("batch matmul weights"))?;
    if weights.len() != expected {
        return Err(InferError::InvalidTensor(format!(
            "batch matmul weights are {} bytes, expected {expected}",
            weights.len()
        )));
    }
    let expected_x = batch
        .checked_mul(cols)
        .ok_or(InferError::Overflow("batch matmul input"))?;
    if xs.len() < expected_x {
        return Err(InferError::InvalidTensor(format!(
            "batch matmul input is {} values, expected at least {expected_x}",
            xs.len()
        )));
    }
    let expected_y = batch
        .checked_mul(rows)
        .ok_or(InferError::Overflow("batch matmul output"))?;
    if ys.len() < expected_y {
        return Err(InferError::InvalidTensor(format!(
            "batch matmul output is {} values, expected at least {expected_y}",
            ys.len()
        )));
    }
    if senders.is_empty() {
        return Err(InferError::InvalidConfig(
            "batch matmul requires at least one worker".to_string(),
        ));
    }
    let workers = senders.len().min(rows.max(1));
    let chunk = rows.div_ceil(workers);
    let y = ys.as_mut_ptr();
    let mut pending = 0usize;
    for (worker, sender) in senders.iter().enumerate().take(workers) {
        let row_offset = worker * chunk;
        if row_offset >= rows {
            break;
        }
        let partition_rows = chunk.min(rows - row_offset);
        let weights_partition =
            &weights[row_offset * row_bytes..(row_offset + partition_rows) * row_bytes];
        let task = MatvecTask {
            kernel,
            ty,
            cols,
            batch,
            y_rows: rows,
            row_offset,
            partition_rows,
            weights: weights_partition.as_ptr(),
            xs: xs.as_ptr(),
            y,
        };
        sender
            .send(task)
            .map_err(|_| InferError::Dispatcher("matrix worker channel closed".to_string()))?;
        pending += 1;
    }
    let mut first_error = None;
    for _ in 0..pending {
        match done_rx.recv() {
            Ok(Ok(())) => {}
            Ok(Err(error)) => {
                if first_error.is_none() {
                    first_error = Some(error);
                }
            }
            Err(_) => {
                return Err(InferError::Dispatcher(
                    "matrix worker completion channel closed".to_string(),
                ));
            }
        }
    }
    match first_error {
        Some(error) => Err(error),
        None => Ok(()),
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn read_f16_local(ptr: *const u8) -> f32 {
    // SAFETY: callers guarantee two readable bytes at `ptr`.
    let bits = unsafe { std::ptr::read_unaligned(ptr as *const u16) };
    crate::quant::f16_to_f32(u16::from_le(bits))
}

#[inline]
fn get_scale_min_k4_local(j: usize, q: &[u8; 12]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        let d = (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4);
        let m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        (d, m)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hsum256_local(v: std::arch::x86_64::__m256) -> f32 {
    let mut lanes = [0.0_f32; 8];
    // SAFETY: two AVX2 intrinsics write all eight lanes.
    unsafe {
        std::arch::x86_64::_mm256_storeu_ps(lanes.as_mut_ptr(), v);
    }
    (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]) + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]))
}

/// Batched row runner: compute `N` token dot products for one weight row.
///
/// # Safety
///
/// `w_row` must point at `cols` quantized values, `xs` at `N * cols` live
/// `f32` values, `y` at `N * y_rows` valid `f32` slots, and AVX2 must be
/// enabled on the current CPU.
#[allow(clippy::too_many_arguments)]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn run_batched_row<const N: usize>(
    ty: QuantType,
    cols: usize,
    w_row: *const u8,
    xs: *const f32,
    y: *mut f32,
    y_rows: usize,
    row_offset: usize,
    local: usize,
    token_offset: usize,
) {
    let mut out = [0.0_f32; N];
    // SAFETY: validated by the caller; AVX2 is enabled.
    unsafe {
        match ty {
            QuantType::Q8_0 => dot_q8_0_batch::<N>(xs, cols, w_row, cols, &mut out),
            QuantType::Q4K => dot_q4_k_batch::<N>(xs, cols, w_row, cols, &mut out),
            QuantType::Q6K => dot_q6_k_batch::<N>(xs, cols, w_row, cols, &mut out),
            QuantType::F32 | QuantType::F16 => unreachable!(),
        }
    }
    for (b, value) in out.iter().enumerate() {
        // SAFETY: each task owns a disjoint row partition; the offset stays
        // inside the `batch * y_rows` output buffer.
        unsafe {
            *y.add((token_offset + b) * y_rows + row_offset + local) = *value;
        }
    }
}

/// Batched `Q8_0` dot identical in arithmetic order to [`crate::quant::Kernel`].
///
/// # Safety
///
/// AVX2 must be enabled; `xs` holds `N * x_stride` values, `w` holds
/// `cols / 32 * 34` bytes and `cols` is a multiple of 32.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::needless_range_loop)]
unsafe fn dot_q8_0_batch<const N: usize>(
    xs: *const f32,
    x_stride: usize,
    w: *const u8,
    cols: usize,
    out: &mut [f32; N],
) {
    use std::arch::x86_64::*;
    let blocks = cols / crate::quant::Q8_0_BLOCK_SIZE;
    let mut totals = [_mm256_setzero_ps(); N];
    let mut wp = w;
    for blk in 0..blocks {
        // SAFETY: `w` has `blocks * 34` readable bytes; `blk < blocks`.
        let (d, qs) = unsafe { (read_f16_local(wp), wp.add(2)) };
        let dv = _mm256_set1_ps(d);
        let mut qf = [_mm256_setzero_ps(); 4];
        for (k, slot) in qf.iter_mut().enumerate() {
            // SAFETY: `qs` holds 32 bytes per block.
            unsafe {
                let q8 = _mm_loadl_epi64(qs.add(k * 8) as *const __m128i);
                let q32 = _mm256_cvtepi8_epi32(q8);
                *slot = _mm256_cvtepi32_ps(q32);
            }
        }
        for b in 0..N {
            let mut acc = _mm256_setzero_ps();
            for k in 0..4 {
                // SAFETY: `xs` has `N * x_stride` values and `cols` spans the
                // current block; `k * 8` stays inside the 32-element block.
                let xv = unsafe {
                    _mm256_loadu_ps(
                        xs.add(b * x_stride + blk * crate::quant::Q8_0_BLOCK_SIZE + k * 8),
                    )
                };
                acc = _mm256_add_ps(acc, _mm256_mul_ps(xv, qf[k]));
            }
            totals[b] = _mm256_add_ps(totals[b], _mm256_mul_ps(acc, dv));
        }
        // SAFETY: one more 34-byte block remains for each iteration.
        wp = unsafe { wp.add(crate::quant::Q8_0_TYPE_SIZE) };
    }
    for (b, total) in totals.iter().enumerate() {
        // SAFETY: AVX2 is enabled.
        out[b] = unsafe { hsum256_local(*total) };
    }
}

/// Batched `Q4_K` dot identical in arithmetic order to [`crate::quant::Kernel`].
///
/// # Safety
///
/// AVX2 must be enabled; `xs` holds `N * x_stride` values, `w` holds
/// `cols / 256 * 144` bytes and `cols` is a multiple of 256.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::needless_range_loop)]
unsafe fn dot_q4_k_batch<const N: usize>(
    xs: *const f32,
    x_stride: usize,
    w: *const u8,
    cols: usize,
    out: &mut [f32; N],
) {
    use std::arch::x86_64::*;
    let blocks = cols / crate::quant::Q4_K_BLOCK_SIZE;
    let mut totals = [_mm256_setzero_ps(); N];
    let mut wp = w;
    let mask = _mm_set1_epi8(0x0f_i8);
    for blk in 0..blocks {
        // SAFETY: `w` has at least `blocks * 144` bytes; `blk < blocks`.
        let (d, dmin, scales, qs) = unsafe {
            let d = read_f16_local(wp);
            let dmin = read_f16_local(wp.add(2));
            let mut scales = [0u8; 12];
            std::ptr::copy_nonoverlapping(wp.add(4), scales.as_mut_ptr(), 12);
            (d, dmin, scales, wp.add(16))
        };
        let mut block_acc = [_mm256_setzero_ps(); N];
        for group in 0..4 {
            let is = group * 2;
            let (sc1, m1) = get_scale_min_k4_local(is, &scales);
            let (sc2, m2) = get_scale_min_k4_local(is + 1, &scales);
            let d1 = _mm256_set1_ps(d * sc1 as f32);
            let m1f = _mm256_set1_ps(dmin * m1 as f32);
            let d2 = _mm256_set1_ps(d * sc2 as f32);
            let m2f = _mm256_set1_ps(dmin * m2 as f32);
            let mut acc1 = [_mm256_setzero_ps(); N];
            let mut acc2 = [_mm256_setzero_ps(); N];
            let mut sx1 = [_mm256_setzero_ps(); N];
            let mut sx2 = [_mm256_setzero_ps(); N];
            for k in 0..4 {
                // SAFETY: `qs` has 128 bytes per block and each group reads
                // 32 of them; `k * 8` stays inside the group slice.
                let (lo_f, hi_f) = unsafe {
                    let packed = _mm_loadl_epi64(qs.add(group * 32 + k * 8) as *const __m128i);
                    let lo_bytes = _mm_and_si128(packed, mask);
                    let hi_bytes = _mm_and_si128(_mm_srli_epi16::<4>(packed), mask);
                    let lo_f = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo_bytes));
                    let hi_f = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi_bytes));
                    (lo_f, hi_f)
                };
                for b in 0..N {
                    // SAFETY: `xs` has `N * x_stride` values; base and both
                    // 32-element halves lie inside the current 256 block.
                    let (x1, x2) = unsafe {
                        let base = xs.add(
                            b * x_stride + blk * crate::quant::Q4_K_BLOCK_SIZE + group * 64 + k * 8,
                        );
                        (_mm256_loadu_ps(base), _mm256_loadu_ps(base.add(32)))
                    };
                    acc1[b] = _mm256_add_ps(acc1[b], _mm256_mul_ps(x1, lo_f));
                    acc2[b] = _mm256_add_ps(acc2[b], _mm256_mul_ps(x2, hi_f));
                    sx1[b] = _mm256_add_ps(sx1[b], x1);
                    sx2[b] = _mm256_add_ps(sx2[b], x2);
                }
            }
            for b in 0..N {
                let mut v = _mm256_mul_ps(acc1[b], d1);
                v = _mm256_sub_ps(v, _mm256_mul_ps(sx1[b], m1f));
                v = _mm256_add_ps(v, _mm256_mul_ps(acc2[b], d2));
                v = _mm256_sub_ps(v, _mm256_mul_ps(sx2[b], m2f));
                block_acc[b] = _mm256_add_ps(block_acc[b], v);
            }
        }
        for b in 0..N {
            totals[b] = _mm256_add_ps(totals[b], block_acc[b]);
        }
        // SAFETY: one more 144-byte block remains for each iteration.
        wp = unsafe { wp.add(crate::quant::Q4_K_TYPE_SIZE) };
    }
    for (b, total) in totals.iter().enumerate() {
        // SAFETY: AVX2 is enabled.
        out[b] = unsafe { hsum256_local(*total) };
    }
}

/// Batched `Q6_K` dot identical in arithmetic order to [`crate::quant::Kernel`].
///
/// # Safety
///
/// AVX2 must be enabled; `xs` holds `N * x_stride` values, `w` holds
/// `cols / 256 * 210` bytes and `cols` is a multiple of 256.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::needless_range_loop)]
unsafe fn dot_q6_k_batch<const N: usize>(
    xs: *const f32,
    x_stride: usize,
    w: *const u8,
    cols: usize,
    out: &mut [f32; N],
) {
    use std::arch::x86_64::*;
    let blocks = cols / crate::quant::Q6_K_BLOCK_SIZE;
    let mut totals = [_mm256_setzero_ps(); N];
    let mut wp = w;
    let mask_low = _mm256_set1_epi32(0x0f);
    let mask_two = _mm256_set1_epi32(0x03);
    let thirty_two = _mm256_set1_ps(32.0);
    for blk in 0..blocks {
        // SAFETY: `w` has `blocks * 210` readable bytes and `blk < blocks`.
        let (d, ql, qh, sc) = unsafe {
            let base = wp;
            (
                read_f16_local(base.add(208)),
                base,
                base.add(128),
                base.add(192),
            )
        };
        let mut block_acc = [_mm256_setzero_ps(); N];
        for half in 0..2usize {
            // SAFETY: the half slice lies inside the current 210-byte block.
            let (ql_half, qh_half, sc_half) =
                unsafe { (ql.add(half * 64), qh.add(half * 32), sc.add(half * 8)) };
            for chunk in 0..4usize {
                let l = chunk * 8;
                let is = l / 16;
                // SAFETY: each chunk reads 8 bytes from valid 64/32-byte halves.
                let (q1, q2, q3, q4) = unsafe {
                    let ql0 =
                        _mm256_cvtepu8_epi32(_mm_loadl_epi64(ql_half.add(l) as *const __m128i));
                    let ql1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(
                        ql_half.add(l + 32) as *const __m128i
                    ));
                    let qhv =
                        _mm256_cvtepu8_epi32(_mm_loadl_epi64(qh_half.add(l) as *const __m128i));
                    let lo0 = _mm256_and_si256(ql0, mask_low);
                    let lo1 = _mm256_and_si256(ql1, mask_low);
                    let hi0 = _mm256_and_si256(_mm256_srli_epi32::<4>(ql0), mask_low);
                    let hi1 = _mm256_and_si256(_mm256_srli_epi32::<4>(ql1), mask_low);
                    let q1 = _mm256_or_si256(
                        lo0,
                        _mm256_slli_epi32::<4>(_mm256_and_si256(qhv, mask_two)),
                    );
                    let q2 = _mm256_or_si256(
                        lo1,
                        _mm256_slli_epi32::<4>(_mm256_and_si256(
                            _mm256_srli_epi32::<2>(qhv),
                            mask_two,
                        )),
                    );
                    let q3 = _mm256_or_si256(
                        hi0,
                        _mm256_slli_epi32::<4>(_mm256_and_si256(
                            _mm256_srli_epi32::<4>(qhv),
                            mask_two,
                        )),
                    );
                    let q4 = _mm256_or_si256(
                        hi1,
                        _mm256_slli_epi32::<4>(_mm256_and_si256(
                            _mm256_srli_epi32::<6>(qhv),
                            mask_two,
                        )),
                    );
                    (
                        _mm256_sub_ps(_mm256_cvtepi32_ps(q1), thirty_two),
                        _mm256_sub_ps(_mm256_cvtepi32_ps(q2), thirty_two),
                        _mm256_sub_ps(_mm256_cvtepi32_ps(q3), thirty_two),
                        _mm256_sub_ps(_mm256_cvtepi32_ps(q4), thirty_two),
                    )
                };
                // SAFETY: scale bytes lie inside the current block.
                let (s1, s2, s3, s4) = unsafe {
                    (
                        _mm256_set1_ps(*sc_half.add(is) as i8 as f32),
                        _mm256_set1_ps(*sc_half.add(is + 2) as i8 as f32),
                        _mm256_set1_ps(*sc_half.add(is + 4) as i8 as f32),
                        _mm256_set1_ps(*sc_half.add(is + 6) as i8 as f32),
                    )
                };
                for b in 0..N {
                    // SAFETY: the offsets stay inside the current 128-element
                    // half of the current 256-element block for token `b`.
                    let (x1, x2, x3, x4) = unsafe {
                        let base = xs.add(
                            b * x_stride + blk * crate::quant::Q6_K_BLOCK_SIZE + half * 128 + l,
                        );
                        (
                            _mm256_loadu_ps(base),
                            _mm256_loadu_ps(base.add(32)),
                            _mm256_loadu_ps(base.add(64)),
                            _mm256_loadu_ps(base.add(96)),
                        )
                    };
                    let mut term = _mm256_mul_ps(_mm256_mul_ps(x1, q1), s1);
                    term = _mm256_add_ps(term, _mm256_mul_ps(_mm256_mul_ps(x2, q2), s2));
                    term = _mm256_add_ps(term, _mm256_mul_ps(_mm256_mul_ps(x3, q3), s3));
                    term = _mm256_add_ps(term, _mm256_mul_ps(_mm256_mul_ps(x4, q4), s4));
                    block_acc[b] = _mm256_add_ps(block_acc[b], term);
                }
            }
        }
        let dv = _mm256_set1_ps(d);
        for b in 0..N {
            totals[b] = _mm256_add_ps(totals[b], _mm256_mul_ps(block_acc[b], dv));
        }
        // SAFETY: one more 210-byte block remains for each iteration.
        wp = unsafe { wp.add(crate::quant::Q6_K_TYPE_SIZE) };
    }
    for (b, total) in totals.iter().enumerate() {
        // SAFETY: AVX2 is enabled.
        out[b] = unsafe { hsum256_local(*total) };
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

    #[cfg(target_arch = "x86_64")]
    #[test]
    #[allow(clippy::chunks_exact_to_as_chunks)]
    fn batched_quant_kernels_are_bit_exact_with_single_token_kernels() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        const N: usize = 4;
        const COLS: usize = 256;
        let mut state = 0x1234_5678_9abc_def0_u64;
        let mut next_byte = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 32) as u8
        };
        let xs: Vec<f32> = (0..N * COLS).map(|i| ((i as f32) * 0.013).sin()).collect();
        let x_stride = COLS;
        for ty in [QuantType::Q8_0, QuantType::Q4K, QuantType::Q6K] {
            let row_bytes = ty.row_bytes(COLS).expect("row bytes");
            let mut w: Vec<u8> = (0..row_bytes).map(|_| next_byte()).collect();
            match ty {
                QuantType::Q8_0 => {
                    for block in w.chunks_exact_mut(crate::quant::Q8_0_TYPE_SIZE) {
                        block[0] = 0x00;
                        block[1] = 0x3c;
                    }
                }
                QuantType::Q4K => {
                    for block in w.chunks_exact_mut(crate::quant::Q4_K_TYPE_SIZE) {
                        block[0] = 0x00;
                        block[1] = 0x3c;
                        block[2] = 0x00;
                        block[3] = 0x38;
                    }
                }
                QuantType::Q6K => {
                    for block in w.chunks_exact_mut(crate::quant::Q6_K_TYPE_SIZE) {
                        block[208] = 0x00;
                        block[209] = 0x3c;
                        for scale in &mut block[192..208] {
                            *scale = (*scale as i8).rem_euclid(9) as u8;
                        }
                    }
                }
                _ => unreachable!(),
            }
            let mut out = [0.0_f32; N];
            // SAFETY: AVX2 was detected, slices match COLS and the weight row
            // length, and all pointers are live for the call.
            unsafe {
                match ty {
                    QuantType::Q8_0 => {
                        dot_q8_0_batch::<N>(xs.as_ptr(), x_stride, w.as_ptr(), COLS, &mut out)
                    }
                    QuantType::Q4K => {
                        dot_q4_k_batch::<N>(xs.as_ptr(), x_stride, w.as_ptr(), COLS, &mut out)
                    }
                    QuantType::Q6K => {
                        dot_q6_k_batch::<N>(xs.as_ptr(), x_stride, w.as_ptr(), COLS, &mut out)
                    }
                    _ => unreachable!(),
                }
            }
            for b in 0..N {
                let xb = &xs[b * COLS..(b + 1) * COLS];
                // SAFETY: AVX2 was detected and lengths match the row.
                let expected = unsafe {
                    match ty {
                        QuantType::Q8_0 => crate::quant::dot_q8_0_avx2(xb, &w),
                        QuantType::Q4K => crate::quant::dot_q4_k_avx2(xb, &w),
                        QuantType::Q6K => crate::quant::dot_q6_k_avx2(xb, &w),
                        _ => unreachable!(),
                    }
                };
                assert_eq!(
                    out[b].to_bits(),
                    expected.to_bits(),
                    "{:?} batch token {b} drift: {} vs {expected}",
                    ty,
                    out[b]
                );
            }
        }
    }
}
