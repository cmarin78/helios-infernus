//! Pre-allocated bounded KV-cache arena with `f32`, `f16` and `Q8_0` pages.
//!
//! The arena is allocated once when the engine loads and split into fixed-size
//! token pages. Each page stores the key and value vectors for every layer of
//! one token. Pages are addressed by physical page id, which lets the prefix
//! cache share immutable prefix pages across requests without copying.
//!
//! No method on [`KvArena`] allocates: the decode loop only writes and reads
//! pre-allocated memory.

use crate::error::InferError;
use crate::model::ModelConfig;
use crate::quant::{f16_to_f32, Q8_0_BLOCK_SIZE, Q8_0_TYPE_SIZE};

/// Default KV context ceiling (tokens).
pub const DEFAULT_CTX_LIMIT: usize = 4096;
/// Maximum configurable KV context ceiling (tokens).
pub const MAX_CTX_LIMIT: usize = 32768;

/// Storage format of the KV arena pages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KvQuant {
    /// 32-bit float KV vectors (4 bytes per element).
    #[default]
    F32,
    /// IEEE-754 binary16 KV vectors (2 bytes per element).
    F16,
    /// `Q8_0` block-quantized KV vectors (34 bytes per 32 elements).
    Q8_0,
}

impl KvQuant {
    /// Parse the CLI spelling (`q8_0`, `f16` or `f32`).
    pub fn parse(raw: &str) -> Result<Self, InferError> {
        match raw.to_ascii_lowercase().as_str() {
            "f32" => Ok(Self::F32),
            "f16" => Ok(Self::F16),
            "q8_0" => Ok(Self::Q8_0),
            _ => Err(InferError::InvalidArgument(format!(
                "invalid --kv-quant `{raw}` (expected q8_0, f16 or f32)"
            ))),
        }
    }

    /// Canonical lower-case name.
    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::Q8_0 => "q8_0",
        }
    }
}

/// Convert an `f32` to IEEE-754 binary16 bits (round-to-nearest-even).
pub fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 0xff {
        let payload = if mant == 0 {
            0
        } else {
            (0x0200 | (mant >> 13).max(1)) as u16
        };
        return sign | 0x7c00 | payload;
    }
    let half_exp = exp - 127 + 15;
    if half_exp >= 0x1f {
        return sign | 0x7c00;
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign;
        }
        let extended = mant | 0x0080_0000;
        let shift = (14 - half_exp) as u32;
        let mut rounded = extended >> shift;
        let remainder = extended & ((1u32 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        if remainder > halfway || (remainder == halfway && (rounded & 1) == 1) {
            rounded += 1;
        }
        return sign | rounded as u16;
    }
    let mut half = sign | ((half_exp as u16) << 10) | ((mant >> 13) as u16);
    let remainder = mant & 0x1fff;
    let halfway = 0x1000;
    if remainder > halfway || (remainder == halfway && (half & 1) == 1) {
        half += 1;
    }
    half
}

enum KvStorage {
    F32 { keys: Vec<f32>, values: Vec<f32> },
    F16 { keys: Vec<u16>, values: Vec<u16> },
    Q8_0 { keys: Vec<u8>, values: Vec<u8> },
}

fn alloc_zeroed_f32(len: usize, total_bytes: usize) -> Result<Vec<f32>, InferError> {
    let mut v = Vec::new();
    v.try_reserve_exact(len)
        .map_err(|_| InferError::KvBudgetExceeded {
            requested_bytes: total_bytes,
            budget_bytes: total_bytes,
            context: "KV arena allocation",
        })?;
    v.resize(len, 0.0_f32);
    Ok(v)
}

fn alloc_zeroed_u16(len: usize, total_bytes: usize) -> Result<Vec<u16>, InferError> {
    let mut v = Vec::new();
    v.try_reserve_exact(len)
        .map_err(|_| InferError::KvBudgetExceeded {
            requested_bytes: total_bytes,
            budget_bytes: total_bytes,
            context: "KV arena allocation",
        })?;
    v.resize(len, 0_u16);
    Ok(v)
}

fn alloc_zeroed_u8(len: usize, total_bytes: usize) -> Result<Vec<u8>, InferError> {
    let mut v = Vec::new();
    v.try_reserve_exact(len)
        .map_err(|_| InferError::KvBudgetExceeded {
            requested_bytes: total_bytes,
            budget_bytes: total_bytes,
            context: "KV arena allocation",
        })?;
    v.resize(len, 0_u8);
    Ok(v)
}

fn quantize_q8_0(src: &[f32], dst: &mut [u8]) -> Result<(), InferError> {
    let blocks = src.len().div_ceil(Q8_0_BLOCK_SIZE);
    debug_assert_eq!(dst.len(), blocks * Q8_0_TYPE_SIZE);
    for (block_idx, block_dst) in dst
        .as_chunks_mut::<Q8_0_TYPE_SIZE>()
        .0
        .iter_mut()
        .enumerate()
    {
        let start = block_idx * Q8_0_BLOCK_SIZE;
        let end = (start + Q8_0_BLOCK_SIZE).min(src.len());
        let block_src = &src[start..end];
        let mut max_abs = 0.0_f32;
        for &value in block_src {
            if !value.is_finite() {
                return Err(InferError::Numerical(
                    "cannot quantize a non-finite KV element".to_string(),
                ));
            }
            let abs = value.abs();
            if abs > max_abs {
                max_abs = abs;
            }
        }
        let scale_bits = if max_abs == 0.0 {
            0
        } else {
            f32_to_f16(max_abs / 127.0)
        };
        block_dst[0..2].copy_from_slice(&scale_bits.to_le_bytes());
        let scale = f16_to_f32(scale_bits);
        for slot in 0..Q8_0_BLOCK_SIZE {
            let quant = if scale == 0.0 || slot >= block_src.len() {
                0_i8
            } else {
                (block_src[slot] / scale).round().clamp(-127.0, 127.0) as i8
            };
            block_dst[2 + slot] = quant as u8;
        }
    }
    Ok(())
}

/// Pre-allocated, fixed-capacity, paged KV cache.
pub struct KvArena {
    n_layers: usize,
    kv_dim: usize,
    capacity_pages: usize,
    quant: KvQuant,
    blocks_per_token: usize,
    vec_bytes: usize,
    page_bytes: usize,
    total_bytes: usize,
    storage: KvStorage,
}

impl std::fmt::Debug for KvArena {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KvArena")
            .field("n_layers", &self.n_layers)
            .field("kv_dim", &self.kv_dim)
            .field("capacity_pages", &self.capacity_pages)
            .field("quant", &self.quant)
            .field("page_bytes", &self.page_bytes)
            .field("total_bytes", &self.total_bytes)
            .finish()
    }
}

impl KvArena {
    /// Allocate an arena for `ctx_limit` token pages in `quant` format.
    ///
    /// The total allocation is checked against the configured arena ceiling
    /// (`MAX_CTX_LIMIT` and the model's declared `context_length`) before any
    /// memory is reserved; overflowing the ceiling returns
    /// [`InferError::KvBudgetExceeded`].
    pub fn new(config: &ModelConfig, ctx_limit: usize, quant: KvQuant) -> Result<Self, InferError> {
        if ctx_limit == 0 {
            return Err(InferError::InvalidConfig(
                "ctx_limit must be greater than zero".to_string(),
            ));
        }
        if config.kv_dim == 0 {
            return Err(InferError::InvalidConfig(
                "model kv_dim must be positive".to_string(),
            ));
        }
        let blocks_per_token = config.kv_dim.div_ceil(Q8_0_BLOCK_SIZE);
        let q8_vec_bytes = blocks_per_token
            .checked_mul(Q8_0_TYPE_SIZE)
            .ok_or(InferError::Overflow("Q8_0 KV vector bytes"))?;
        let vec_bytes = match quant {
            KvQuant::F32 => config
                .kv_dim
                .checked_mul(4)
                .ok_or(InferError::Overflow("f32 KV vector bytes"))?,
            KvQuant::F16 => config
                .kv_dim
                .checked_mul(2)
                .ok_or(InferError::Overflow("f16 KV vector bytes"))?,
            KvQuant::Q8_0 => q8_vec_bytes,
        };
        let page_bytes = config
            .n_layers
            .checked_mul(2)
            .and_then(|v| v.checked_mul(vec_bytes))
            .ok_or(InferError::Overflow("KV arena page bytes"))?;
        let max_pages = MAX_CTX_LIMIT.min(config.context_length);
        if ctx_limit > max_pages {
            return Err(InferError::KvBudgetExceeded {
                requested_bytes: ctx_limit.saturating_mul(page_bytes),
                budget_bytes: max_pages.saturating_mul(page_bytes),
                context: "ctx_limit exceeds KV arena ceiling",
            });
        }
        let total_bytes = ctx_limit
            .checked_mul(page_bytes)
            .ok_or(InferError::Overflow("KV arena total bytes"))?;
        let total_vectors = config
            .n_layers
            .checked_mul(ctx_limit)
            .ok_or(InferError::Overflow("KV arena vector count"))?;
        let storage = match quant {
            KvQuant::F32 => {
                let len = total_vectors
                    .checked_mul(config.kv_dim)
                    .ok_or(InferError::Overflow("f32 KV arena elements"))?;
                KvStorage::F32 {
                    keys: alloc_zeroed_f32(len, total_bytes)?,
                    values: alloc_zeroed_f32(len, total_bytes)?,
                }
            }
            KvQuant::F16 => {
                let len = total_vectors
                    .checked_mul(config.kv_dim)
                    .ok_or(InferError::Overflow("f16 KV arena elements"))?;
                KvStorage::F16 {
                    keys: alloc_zeroed_u16(len, total_bytes)?,
                    values: alloc_zeroed_u16(len, total_bytes)?,
                }
            }
            KvQuant::Q8_0 => {
                let len = total_vectors
                    .checked_mul(q8_vec_bytes)
                    .ok_or(InferError::Overflow("Q8_0 KV arena bytes"))?;
                KvStorage::Q8_0 {
                    keys: alloc_zeroed_u8(len, total_bytes)?,
                    values: alloc_zeroed_u8(len, total_bytes)?,
                }
            }
        };
        Ok(Self {
            n_layers: config.n_layers,
            kv_dim: config.kv_dim,
            capacity_pages: ctx_limit,
            quant,
            blocks_per_token,
            vec_bytes,
            page_bytes,
            total_bytes,
            storage,
        })
    }

    /// Number of token pages in the arena.
    pub fn capacity(&self) -> usize {
        self.capacity_pages
    }

    /// Number of layers stored per page.
    pub fn n_layers(&self) -> usize {
        self.n_layers
    }

    /// Key/value vector width.
    pub fn kv_dim(&self) -> usize {
        self.kv_dim
    }

    /// KV storage format.
    pub fn quant(&self) -> KvQuant {
        self.quant
    }

    /// Bytes occupied by one token page (all layers, keys and values).
    pub fn page_bytes(&self) -> usize {
        self.page_bytes
    }

    /// Total bytes reserved by the arena.
    pub fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    /// Store the key and value vectors for `layer` in physical `page`.
    pub fn write_kv(
        &mut self,
        page: u32,
        layer: usize,
        key: &[f32],
        value: &[f32],
    ) -> Result<(), InferError> {
        let page_idx = page as usize;
        if page_idx >= self.capacity_pages {
            return Err(InferError::InvalidConfig(format!(
                "KV page {page} exceeds arena capacity {}",
                self.capacity_pages
            )));
        }
        if layer >= self.n_layers {
            return Err(InferError::InvalidConfig(format!(
                "KV layer {layer} exceeds layer count {}",
                self.n_layers
            )));
        }
        if key.len() != self.kv_dim || value.len() != self.kv_dim {
            return Err(InferError::InvalidConfig(format!(
                "KV vector length {} does not match kv_dim {}",
                key.len().max(value.len()),
                self.kv_dim
            )));
        }
        let vector_index = layer
            .checked_mul(self.capacity_pages)
            .and_then(|v| v.checked_add(page_idx))
            .ok_or(InferError::Overflow("KV page vector index"))?;
        match &mut self.storage {
            KvStorage::F32 { keys, values } => {
                let start = vector_index * self.kv_dim;
                keys[start..start + self.kv_dim].copy_from_slice(key);
                values[start..start + self.kv_dim].copy_from_slice(value);
            }
            KvStorage::F16 { keys, values } => {
                let start = vector_index * self.kv_dim;
                for i in 0..self.kv_dim {
                    keys[start + i] = f32_to_f16(key[i]);
                    values[start + i] = f32_to_f16(value[i]);
                }
            }
            KvStorage::Q8_0 { keys, values } => {
                let start = vector_index * self.vec_bytes;
                quantize_q8_0(key, &mut keys[start..start + self.vec_bytes])?;
                quantize_q8_0(value, &mut values[start..start + self.vec_bytes])?;
            }
        }
        Ok(())
    }

    /// Dot product of `query` with the key slice `[kv_offset, kv_offset + query.len())`
    /// of `page`/`layer`, already multiplied by `scale`.
    #[inline]
    pub fn key_dot(
        &self,
        page: u32,
        layer: usize,
        kv_offset: usize,
        query: &[f32],
        scale: f32,
    ) -> Result<f32, InferError> {
        let base = self.vector_index(page, layer)?;
        let end = kv_offset
            .checked_add(query.len())
            .ok_or(InferError::Overflow("KV key slice"))?;
        if end > self.kv_dim {
            return Err(InferError::InvalidConfig(format!(
                "KV key slice {kv_offset}..{end} exceeds kv_dim {}",
                self.kv_dim
            )));
        }
        let dot = match &self.storage {
            KvStorage::F32 { keys, .. } => {
                let start = base * self.kv_dim + kv_offset;
                let key = &keys[start..start + query.len()];
                let mut sum = 0.0_f32;
                for (q, k) in query.iter().zip(key.iter()) {
                    sum += *q * *k;
                }
                sum
            }
            KvStorage::F16 { keys, .. } => {
                let start = base * self.kv_dim + kv_offset;
                let key = &keys[start..start + query.len()];
                let mut sum = 0.0_f32;
                for (q, bits) in query.iter().zip(key.iter()) {
                    sum += *q * f16_to_f32(*bits);
                }
                sum
            }
            KvStorage::Q8_0 { keys, .. } => {
                let key = &keys[base * self.vec_bytes..(base + 1) * self.vec_bytes];
                self.q8_dot(key, kv_offset, query)?
            }
        };
        Ok(dot * scale)
    }

    /// Accumulate `weight * value` into `out` for the value slice
    /// `[kv_offset, kv_offset + out.len())` of `page`/`layer`.
    #[inline]
    pub fn value_axpy(
        &self,
        page: u32,
        layer: usize,
        kv_offset: usize,
        weight: f32,
        out: &mut [f32],
    ) -> Result<(), InferError> {
        let base = self.vector_index(page, layer)?;
        let end = kv_offset
            .checked_add(out.len())
            .ok_or(InferError::Overflow("KV value slice"))?;
        if end > self.kv_dim {
            return Err(InferError::InvalidConfig(format!(
                "KV value slice {kv_offset}..{end} exceeds kv_dim {}",
                self.kv_dim
            )));
        }
        match &self.storage {
            KvStorage::F32 { values, .. } => {
                let start = base * self.kv_dim + kv_offset;
                let value = &values[start..start + out.len()];
                for (o, v) in out.iter_mut().zip(value.iter()) {
                    *o += weight * *v;
                }
            }
            KvStorage::F16 { values, .. } => {
                let start = base * self.kv_dim + kv_offset;
                let value = &values[start..start + out.len()];
                for (o, bits) in out.iter_mut().zip(value.iter()) {
                    *o += weight * f16_to_f32(*bits);
                }
            }
            KvStorage::Q8_0 { values, .. } => {
                let value = &values[base * self.vec_bytes..(base + 1) * self.vec_bytes];
                let mut i = 0;
                while i < out.len() {
                    let element = kv_offset + i;
                    let block = element / Q8_0_BLOCK_SIZE;
                    let in_block = element % Q8_0_BLOCK_SIZE;
                    let take = (Q8_0_BLOCK_SIZE - in_block).min(out.len() - i);
                    let block_start = block * Q8_0_TYPE_SIZE;
                    let scale = f16_to_f32(u16::from_le_bytes([
                        value[block_start],
                        value[block_start + 1],
                    ]));
                    for j in 0..take {
                        let quant = value[block_start + 2 + in_block + j] as i8 as f32;
                        out[i + j] += weight * scale * quant;
                    }
                    i += take;
                }
            }
        }
        Ok(())
    }

    #[inline]
    fn vector_index(&self, page: u32, layer: usize) -> Result<usize, InferError> {
        let page_idx = page as usize;
        if page_idx >= self.capacity_pages {
            return Err(InferError::InvalidConfig(format!(
                "KV page {page} exceeds arena capacity {}",
                self.capacity_pages
            )));
        }
        if layer >= self.n_layers {
            return Err(InferError::InvalidConfig(format!(
                "KV layer {layer} exceeds layer count {}",
                self.n_layers
            )));
        }
        layer
            .checked_mul(self.capacity_pages)
            .and_then(|v| v.checked_add(page_idx))
            .ok_or(InferError::Overflow("KV page vector index"))
    }

    #[inline]
    fn q8_dot(&self, key: &[u8], kv_offset: usize, query: &[f32]) -> Result<f32, InferError> {
        let blocks = self.blocks_per_token;
        let mut i = 0;
        let mut sum = 0.0_f32;
        while i < query.len() {
            let element = kv_offset + i;
            let block = element / Q8_0_BLOCK_SIZE;
            if block >= blocks {
                return Err(InferError::InvalidConfig(
                    "Q8_0 KV block index exceeds vector blocks".to_string(),
                ));
            }
            let in_block = element % Q8_0_BLOCK_SIZE;
            let take = (Q8_0_BLOCK_SIZE - in_block).min(query.len() - i);
            let block_start = block * Q8_0_TYPE_SIZE;
            let scale = f16_to_f32(u16::from_le_bytes([key[block_start], key[block_start + 1]]));
            for j in 0..take {
                let quant = key[block_start + 2 + in_block + j] as i8 as f32;
                sum += query[i + j] * scale * quant;
            }
            i += take;
        }
        Ok(sum)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_config(kv_dim: usize, context_length: usize) -> ModelConfig {
        ModelConfig {
            architecture: "qwen2".to_string(),
            name: None,
            file_type: None,
            n_layers: 2,
            context_length,
            n_embd: kv_dim,
            n_ff: kv_dim * 2,
            n_head: 1,
            n_head_kv: 1,
            head_dim: kv_dim,
            kv_dim,
            rope_theta: 10_000.0,
            rms_eps: 1e-5,
            vocab_size: 16,
        }
    }

    #[test]
    fn f16_conversion_roundtrips_representable_values() {
        for &value in &[
            0.0_f32, -0.0, 1.0, -2.5, 0.125, 42.0, 1024.0, 65504.0, 1.0e-4, -1.0e-5,
        ] {
            let bits = f32_to_f16(value);
            let back = f16_to_f32(bits);
            let tolerance = value.abs() * 1e-3 + 1e-6;
            assert!(
                (back - value).abs() <= tolerance,
                "value {value} -> bits {bits:#06x} -> {back}"
            );
        }
        assert_eq!(f32_to_f16(f32::INFINITY), 0x7c00);
        assert_eq!(f32_to_f16(f32::NEG_INFINITY), 0xfc00);
        assert!(f16_to_f32(f32_to_f16(f32::NAN)).is_nan());
        assert_eq!(f16_to_f32(f32_to_f16(0.0)), 0.0);
    }

    #[test]
    fn arena_bytes_scale_with_quantization() {
        let config = test_config(128, 4096);
        let f32_arena = KvArena::new(&config, 4096, KvQuant::F32).expect("f32 arena");
        let f16_arena = KvArena::new(&config, 4096, KvQuant::F16).expect("f16 arena");
        let q8_arena = KvArena::new(&config, 4096, KvQuant::Q8_0).expect("q8 arena");
        assert_eq!(f32_arena.total_bytes(), 2 * 2 * 4096 * 128 * 4);
        assert_eq!(f16_arena.total_bytes() * 2, f32_arena.total_bytes());
        let ratio = f32_arena.total_bytes() as f64 / q8_arena.total_bytes() as f64;
        assert!((3.5..4.0).contains(&ratio), "unexpected Q8_0 ratio {ratio}");
    }

    #[test]
    fn arena_rejects_ceiling_overflow() {
        let config = test_config(64, 128);
        let err = KvArena::new(&config, 129, KvQuant::F32)
            .expect_err("must reject ctx_limit above model context");
        assert!(matches!(err, InferError::KvBudgetExceeded { .. }));

        let config = test_config(64, MAX_CTX_LIMIT);
        let err = KvArena::new(&config, MAX_CTX_LIMIT + 1, KvQuant::F32)
            .expect_err("must reject ctx_limit above hard ceiling");
        assert!(matches!(err, InferError::KvBudgetExceeded { .. }));

        assert!(matches!(
            KvArena::new(&config, 0, KvQuant::F32),
            Err(InferError::InvalidConfig(_))
        ));
    }

    #[test]
    fn quantized_kv_dot_and_axpy_track_f32_reference() {
        let config = test_config(64, 8);
        let key: Vec<f32> = (0..64).map(|i| ((i as f32) - 31.5) * 0.05).collect();
        let value: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.03).sin()).collect();
        let query: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.07).cos()).collect();
        let offset = 16usize;
        let head_dim = 32usize;
        let slice_query = &query[..head_dim];
        let reference_dot: f32 = slice_query
            .iter()
            .zip(key[offset..offset + head_dim].iter())
            .map(|(q, k)| q * k)
            .sum::<f32>()
            * 0.5;
        let mut reference_out = vec![0.0_f32; head_dim];
        for (o, v) in reference_out
            .iter_mut()
            .zip(value[offset..offset + head_dim].iter())
        {
            *o += 0.25 * *v;
        }
        let tolerances = [
            (KvQuant::F32, 1e-3_f32),
            (KvQuant::F16, 5e-2_f32),
            (KvQuant::Q8_0, 2.5_f32),
        ];
        for (quant, tolerance) in tolerances {
            let mut arena = KvArena::new(&config, 8, quant).expect("arena");
            arena.write_kv(3, 1, &key, &value).expect("write kv");
            let dot = arena
                .key_dot(3, 1, offset, slice_query, 0.5)
                .expect("key dot");
            let mut out = vec![0.0_f32; head_dim];
            arena
                .value_axpy(3, 1, offset, 0.25, &mut out)
                .expect("value axpy");
            assert!(
                (dot - reference_dot).abs() < tolerance,
                "{quant:?} dot {dot} vs {reference_dot}"
            );
            for (index, (actual, expected)) in out.iter().zip(reference_out.iter()).enumerate() {
                assert!(
                    (actual - expected).abs() < tolerance,
                    "{quant:?} value[{index}] {actual} vs {expected}"
                );
            }
        }
    }

    #[test]
    fn out_of_bounds_access_is_fail_closed() {
        let config = test_config(64, 8);
        let mut arena = KvArena::new(&config, 8, KvQuant::F16).expect("arena");
        let vector = vec![0.0_f32; 64];
        assert!(arena.write_kv(8, 0, &vector, &vector).is_err());
        assert!(arena.write_kv(0, 2, &vector, &vector).is_err());
        assert!(arena.write_kv(0, 0, &vector[..32], &vector).is_err());
        assert!(arena.key_dot(0, 0, 32, &vector, 1.0).is_err());
        let mut out = vec![0.0_f32; 64];
        assert!(arena.value_axpy(0, 0, 1, 1.0, &mut out).is_err());
    }

    #[test]
    fn quant_parse_accepts_supported_formats() {
        assert_eq!(KvQuant::parse("f32").expect("f32"), KvQuant::F32);
        assert_eq!(KvQuant::parse("F16").expect("f16"), KvQuant::F16);
        assert_eq!(KvQuant::parse("q8_0").expect("q8"), KvQuant::Q8_0);
        assert!(KvQuant::parse("q4_k").is_err());
    }
}
