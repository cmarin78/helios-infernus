//! Quantized weight formats (`Q8_0`, `Q4_K`, `Q6_K`, plus `F32`/`F16` vectors)
//! and dot-product / matvec kernels.
//!
//! Weights stay quantized in the `mmap`; each block is dequantized into
//! registers inside the dot product. Activations are `f32`; no `f64` is used
//! in the hot path.

use crate::error::InferError;

/// GGML type id for `f32`.
pub const GGML_TYPE_F32: u32 = 0;
/// GGML type id for `f16`.
pub const GGML_TYPE_F16: u32 = 1;
/// GGML type id for `Q8_0`.
pub const GGML_TYPE_Q8_0: u32 = 8;
/// GGML type id for `Q4_K`.
pub const GGML_TYPE_Q4_K: u32 = 12;
/// GGML type id for `Q6_K`.
pub const GGML_TYPE_Q6_K: u32 = 14;

/// Number of elements in a `Q8_0` block.
pub const Q8_0_BLOCK_SIZE: usize = 32;
/// Bytes in a `Q8_0` block (`f16 d` + 32 `i8` quants).
pub const Q8_0_TYPE_SIZE: usize = 34;
/// Number of elements in a `Q4_K` super-block.
pub const Q4_K_BLOCK_SIZE: usize = 256;
/// Bytes in a `Q4_K` super-block (`f16 d`, `f16 dmin`, 12 scale bytes, 128 qs).
pub const Q4_K_TYPE_SIZE: usize = 144;
/// Number of elements in a `Q6_K` super-block.
pub const Q6_K_BLOCK_SIZE: usize = 256;
/// Bytes in a `Q6_K` super-block (`ql[128]`, `qh[64]`, 16 scales, `f16 d`).
pub const Q6_K_TYPE_SIZE: usize = 210;

/// A `Q8_0` block: one `f16` scale and 32 signed 8-bit quants.
#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct BlockQ8_0 {
    /// Scale stored as IEEE-754 binary16 bits.
    pub d: u16,
    /// Signed 8-bit quants.
    pub qs: [i8; Q8_0_BLOCK_SIZE],
}

/// A `Q4_K` super-block: two `f16` scales, 12 packed 6-bit scales/mins and
/// 128 bytes of 4-bit quants (256 values).
#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct BlockQ4K {
    /// Super-block scale for quantized scales (`f16` bits).
    pub d: u16,
    /// Super-block scale for quantized minimums (`f16` bits).
    pub dmin: u16,
    /// Six-bit scales and minimums.
    pub scales: [u8; 12],
    /// 4-bit quants, low nibble then high nibble per 32-element sub-block pair.
    pub qs: [u8; 128],
}

/// A `Q6_K` super-block: 128 low-4-bit bytes, 64 high-2-bit bytes, 16 signed
/// 8-bit scales and one `f16` super-block scale (256 values).
#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct BlockQ6K {
    /// Low 4 bits of the 6-bit quants.
    pub ql: [u8; 128],
    /// High 2 bits of the 6-bit quants.
    pub qh: [u8; 64],
    /// Signed 8-bit scales, one per 16-element group.
    pub scales: [i8; 16],
    /// Super-block scale stored as IEEE-754 binary16 bits.
    pub d: u16,
}

/// Supported tensor weight types.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantType {
    /// 32-bit float.
    F32,
    /// 16-bit float.
    F16,
    /// 8-bit block quantization (32 elements per 34-byte block).
    Q8_0,
    /// 4-bit K-quant (256 elements per 144-byte super-block).
    Q4K,
    /// 6-bit K-quant (256 elements per 210-byte super-block).
    Q6K,
}

impl QuantType {
    /// Map a GGML type id to a supported type; `None` for unsupported types.
    pub fn from_ggml(id: u32) -> Option<Self> {
        match id {
            GGML_TYPE_F32 => Some(Self::F32),
            GGML_TYPE_F16 => Some(Self::F16),
            GGML_TYPE_Q8_0 => Some(Self::Q8_0),
            GGML_TYPE_Q4_K => Some(Self::Q4K),
            GGML_TYPE_Q6_K => Some(Self::Q6K),
            _ => None,
        }
    }

    /// Canonical GGML type id.
    pub fn ggml_id(self) -> u32 {
        match self {
            Self::F32 => GGML_TYPE_F32,
            Self::F16 => GGML_TYPE_F16,
            Self::Q8_0 => GGML_TYPE_Q8_0,
            Self::Q4K => GGML_TYPE_Q4_K,
            Self::Q6K => GGML_TYPE_Q6_K,
        }
    }

    /// Human-readable type name.
    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::Q8_0 => "Q8_0",
            Self::Q4K => "Q4_K",
            Self::Q6K => "Q6_K",
        }
    }

    /// Elements per quantization block.
    pub fn block_size(self) -> usize {
        match self {
            Self::F32 | Self::F16 => 1,
            Self::Q8_0 => Q8_0_BLOCK_SIZE,
            Self::Q4K => Q4_K_BLOCK_SIZE,
            Self::Q6K => Q6_K_BLOCK_SIZE,
        }
    }

    /// Bytes per quantization block.
    pub fn type_size(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 => 2,
            Self::Q8_0 => Q8_0_TYPE_SIZE,
            Self::Q4K => Q4_K_TYPE_SIZE,
            Self::Q6K => Q6_K_TYPE_SIZE,
        }
    }

    /// Bytes needed to store `cols` consecutive elements of this type.
    ///
    /// Returns `None` when `cols` is not a multiple of the block size or the
    /// byte count overflows.
    pub fn row_bytes(self, cols: usize) -> Option<usize> {
        let block = self.block_size();
        if !cols.is_multiple_of(block) {
            return None;
        }
        (cols / block).checked_mul(self.type_size())
    }
}

/// Convert IEEE-754 binary16 bits to `f32`.
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits as u32) & 0x8000) << 16;
    let exp = (bits >> 10) & 0x1f;
    let mant = (bits & 0x03ff) as u32;
    let out = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Subnormal: normalize the mantissa.
            let mut m = mant;
            let mut e: u32 = 127 - 14;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        sign | ((exp as u32 + 127 - 15) << 23) | (mant << 13)
    };
    f32::from_bits(out)
}

#[inline]
fn read_f16(ptr: *const u8) -> f32 {
    // SAFETY: callers guarantee two readable bytes at `ptr`.
    let bits = unsafe { std::ptr::read_unaligned(ptr as *const u16) };
    f16_to_f32(u16::from_le(bits))
}

#[inline]
fn get_scale_min_k4(j: usize, q: &[u8; 12]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        let d = (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4);
        let m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        (d, m)
    }
}

/// Dequantize one row of `ty` weights into `out` (`f32`).
pub fn dequantize_row(ty: QuantType, row: &[u8], out: &mut [f32]) -> Result<(), InferError> {
    match ty {
        QuantType::F32 => {
            if row.len() != out.len().saturating_mul(4) {
                return Err(InferError::InvalidTensor(
                    "f32 row length does not match output".to_string(),
                ));
            }
            let (chunks, _) = row.as_chunks::<4>();
            for (i, chunk) in chunks.iter().enumerate() {
                out[i] = f32::from_le_bytes(*chunk);
            }
        }
        QuantType::F16 => {
            if row.len() != out.len().saturating_mul(2) {
                return Err(InferError::InvalidTensor(
                    "f16 row length does not match output".to_string(),
                ));
            }
            let (chunks, _) = row.as_chunks::<2>();
            for (i, chunk) in chunks.iter().enumerate() {
                out[i] = f16_to_f32(u16::from_le_bytes(*chunk));
            }
        }
        QuantType::Q8_0 => {
            if !out.len().is_multiple_of(Q8_0_BLOCK_SIZE) {
                return Err(InferError::InvalidTensor(
                    "Q8_0 output length is not a multiple of 32".to_string(),
                ));
            }
            let blocks = out.len() / Q8_0_BLOCK_SIZE;
            if row.len() != blocks * Q8_0_TYPE_SIZE {
                return Err(InferError::InvalidTensor(
                    "Q8_0 row length does not match output".to_string(),
                ));
            }
            for b in 0..blocks {
                let p = &row[b * Q8_0_TYPE_SIZE..(b + 1) * Q8_0_TYPE_SIZE];
                let d = f16_to_f32(u16::from_le_bytes([p[0], p[1]]));
                for i in 0..Q8_0_BLOCK_SIZE {
                    out[b * Q8_0_BLOCK_SIZE + i] = d * (p[2 + i] as i8 as f32);
                }
            }
        }
        QuantType::Q4K => {
            if !out.len().is_multiple_of(Q4_K_BLOCK_SIZE) {
                return Err(InferError::InvalidTensor(
                    "Q4_K output length is not a multiple of 256".to_string(),
                ));
            }
            let blocks = out.len() / Q4_K_BLOCK_SIZE;
            if row.len() != blocks * Q4_K_TYPE_SIZE {
                return Err(InferError::InvalidTensor(
                    "Q4_K row length does not match output".to_string(),
                ));
            }
            for b in 0..blocks {
                let p = &row[b * Q4_K_TYPE_SIZE..(b + 1) * Q4_K_TYPE_SIZE];
                let d = f16_to_f32(u16::from_le_bytes([p[0], p[1]]));
                let dmin = f16_to_f32(u16::from_le_bytes([p[2], p[3]]));
                let mut scales = [0u8; 12];
                scales.copy_from_slice(&p[4..16]);
                let qs = &p[16..144];
                let base = b * Q4_K_BLOCK_SIZE;
                for group in 0..4 {
                    let is = group * 2;
                    let (sc1, m1) = get_scale_min_k4(is, &scales);
                    let (sc2, m2) = get_scale_min_k4(is + 1, &scales);
                    let d1 = d * sc1 as f32;
                    let m1f = dmin * m1 as f32;
                    let d2 = d * sc2 as f32;
                    let m2f = dmin * m2 as f32;
                    let q = &qs[group * 32..group * 32 + 32];
                    for l in 0..32 {
                        let lo = (q[l] & 0x0f) as f32;
                        let hi = (q[l] >> 4) as f32;
                        out[base + group * 64 + l] = d1 * lo - m1f;
                        out[base + group * 64 + 32 + l] = d2 * hi - m2f;
                    }
                }
            }
        }
        QuantType::Q6K => {
            if !out.len().is_multiple_of(Q6_K_BLOCK_SIZE) {
                return Err(InferError::InvalidTensor(
                    "Q6_K output length is not a multiple of 256".to_string(),
                ));
            }
            let blocks = out.len() / Q6_K_BLOCK_SIZE;
            if row.len() != blocks * Q6_K_TYPE_SIZE {
                return Err(InferError::InvalidTensor(
                    "Q6_K row length does not match output".to_string(),
                ));
            }
            for b in 0..blocks {
                let p = &row[b * Q6_K_TYPE_SIZE..(b + 1) * Q6_K_TYPE_SIZE];
                let d = f16_to_f32(u16::from_le_bytes([p[208], p[209]]));
                let ql = &p[0..128];
                let qh = &p[128..192];
                let scales = &p[192..208];
                let base = b * Q6_K_BLOCK_SIZE;
                for half in 0..2 {
                    let ql_half = &ql[half * 64..half * 64 + 64];
                    let qh_half = &qh[half * 32..half * 32 + 32];
                    let sc_half = &scales[half * 8..half * 8 + 8];
                    let out_half = base + half * 128;
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = ((ql_half[l] & 0x0f) | ((qh_half[l] & 3) << 4)) as i32 - 32;
                        let q2 =
                            ((ql_half[l + 32] & 0x0f) | (((qh_half[l] >> 2) & 3) << 4)) as i32 - 32;
                        let q3 = ((ql_half[l] >> 4) | (((qh_half[l] >> 4) & 3) << 4)) as i32 - 32;
                        let q4 =
                            ((ql_half[l + 32] >> 4) | (((qh_half[l] >> 6) & 3) << 4)) as i32 - 32;
                        let s1 = sc_half[is] as i8 as f32;
                        let s2 = sc_half[is + 2] as i8 as f32;
                        let s3 = sc_half[is + 4] as i8 as f32;
                        let s4 = sc_half[is + 6] as i8 as f32;
                        out[out_half + l] = d * s1 * q1 as f32;
                        out[out_half + l + 32] = d * s2 * q2 as f32;
                        out[out_half + l + 64] = d * s3 * q3 as f32;
                        out[out_half + l + 96] = d * s4 * q4 as f32;
                    }
                }
            }
        }
    }
    Ok(())
}

/// Scalar `Q8_0` dot product: `sum_i x[i] * dequant(w)[i]`.
pub fn dot_q8_0_scalar(x: &[f32], w: &[u8]) -> f32 {
    let blocks = x.len() / Q8_0_BLOCK_SIZE;
    let mut total = 0.0_f32;
    for b in 0..blocks {
        let xb = &x[b * Q8_0_BLOCK_SIZE..(b + 1) * Q8_0_BLOCK_SIZE];
        let p = &w[b * Q8_0_TYPE_SIZE..(b + 1) * Q8_0_TYPE_SIZE];
        let d = f16_to_f32(u16::from_le_bytes([p[0], p[1]]));
        let mut sum = 0.0_f32;
        for i in 0..Q8_0_BLOCK_SIZE {
            sum += xb[i] * (p[2 + i] as i8 as f32);
        }
        total += d * sum;
    }
    total
}

/// Scalar `Q4_K` dot product: `sum_i x[i] * dequant(w)[i]`.
pub fn dot_q4_k_scalar(x: &[f32], w: &[u8]) -> f32 {
    let blocks = x.len() / Q4_K_BLOCK_SIZE;
    let mut total = 0.0_f32;
    for b in 0..blocks {
        let xb = &x[b * Q4_K_BLOCK_SIZE..(b + 1) * Q4_K_BLOCK_SIZE];
        let p = &w[b * Q4_K_TYPE_SIZE..(b + 1) * Q4_K_TYPE_SIZE];
        let d = f16_to_f32(u16::from_le_bytes([p[0], p[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([p[2], p[3]]));
        let mut scales = [0u8; 12];
        scales.copy_from_slice(&p[4..16]);
        let qs = &p[16..144];
        let mut block_sum = 0.0_f32;
        for group in 0..4 {
            let is = group * 2;
            let (sc1, m1) = get_scale_min_k4(is, &scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, &scales);
            let d1 = d * sc1 as f32;
            let m1f = dmin * m1 as f32;
            let d2 = d * sc2 as f32;
            let m2f = dmin * m2 as f32;
            let q = &qs[group * 32..group * 32 + 32];
            let x1 = &xb[group * 64..group * 64 + 32];
            let x2 = &xb[group * 64 + 32..group * 64 + 64];
            let mut s1 = 0.0_f32;
            let mut sx1 = 0.0_f32;
            let mut s2 = 0.0_f32;
            let mut sx2 = 0.0_f32;
            for l in 0..32 {
                let lo = (q[l] & 0x0f) as f32;
                let hi = (q[l] >> 4) as f32;
                s1 += x1[l] * lo;
                sx1 += x1[l];
                s2 += x2[l] * hi;
                sx2 += x2[l];
            }
            block_sum += d1 * s1 - m1f * sx1 + d2 * s2 - m2f * sx2;
        }
        total += block_sum;
    }
    total
}

/// Scalar `Q6_K` dot product: `sum_i x[i] * dequant(w)[i]`.
pub fn dot_q6_k_scalar(x: &[f32], w: &[u8]) -> f32 {
    let blocks = x.len() / Q6_K_BLOCK_SIZE;
    let mut total = 0.0_f32;
    for b in 0..blocks {
        let xb = &x[b * Q6_K_BLOCK_SIZE..(b + 1) * Q6_K_BLOCK_SIZE];
        let p = &w[b * Q6_K_TYPE_SIZE..(b + 1) * Q6_K_TYPE_SIZE];
        let d = f16_to_f32(u16::from_le_bytes([p[208], p[209]]));
        let ql = &p[0..128];
        let qh = &p[128..192];
        let scales = &p[192..208];
        let mut block_sum = 0.0_f32;
        for half in 0..2 {
            let ql_half = &ql[half * 64..half * 64 + 64];
            let qh_half = &qh[half * 32..half * 32 + 32];
            let sc_half = &scales[half * 8..half * 8 + 8];
            let x_half = &xb[half * 128..half * 128 + 128];
            for l in 0..32 {
                let is = l / 16;
                let q1 = ((ql_half[l] & 0x0f) | ((qh_half[l] & 3) << 4)) as i32 - 32;
                let q2 = ((ql_half[l + 32] & 0x0f) | (((qh_half[l] >> 2) & 3) << 4)) as i32 - 32;
                let q3 = ((ql_half[l] >> 4) | (((qh_half[l] >> 4) & 3) << 4)) as i32 - 32;
                let q4 = ((ql_half[l + 32] >> 4) | (((qh_half[l] >> 6) & 3) << 4)) as i32 - 32;
                let s1 = sc_half[is] as i8 as f32;
                let s2 = sc_half[is + 2] as i8 as f32;
                let s3 = sc_half[is + 4] as i8 as f32;
                let s4 = sc_half[is + 6] as i8 as f32;
                block_sum += s1 * q1 as f32 * x_half[l]
                    + s2 * q2 as f32 * x_half[l + 32]
                    + s3 * q3 as f32 * x_half[l + 64]
                    + s4 * q4 as f32 * x_half[l + 96];
            }
        }
        total += d * block_sum;
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hsum256(v: std::arch::x86_64::__m256) -> f32 {
    let mut lanes = [0.0_f32; 8];
    // SAFETY: `lanes` holds eight f32 values; the store writes all eight.
    unsafe {
        std::arch::x86_64::_mm256_storeu_ps(lanes.as_mut_ptr(), v);
    }
    (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]) + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]))
}

/// AVX2 `Q8_0` dot product.
///
/// # Safety
///
/// The caller must ensure the CPU supports AVX2, `x.len()` is a multiple of
/// 32, and `w.len() == x.len() / 32 * 34`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn dot_q8_0_avx2(x: &[f32], w: &[u8]) -> f32 {
    use std::arch::x86_64::*;
    let blocks = x.len() / Q8_0_BLOCK_SIZE;
    let mut total = _mm256_setzero_ps();
    let xp = x.as_ptr();
    let mut wp = w.as_ptr();
    for b in 0..blocks {
        let d = read_f16(wp);
        let dv = _mm256_set1_ps(d);
        let qs = unsafe { wp.add(2) };
        let mut acc = _mm256_setzero_ps();
        for k in 0..4 {
            // SAFETY: `x` has `blocks * 32` f32 values and `qs` 32 bytes.
            let (xv, qf) = unsafe {
                let xv = _mm256_loadu_ps(xp.add(b * Q8_0_BLOCK_SIZE + k * 8));
                let q8 = _mm_loadl_epi64(qs.add(k * 8) as *const __m128i);
                let q32 = _mm256_cvtepi8_epi32(q8);
                (xv, _mm256_cvtepi32_ps(q32))
            };
            acc = _mm256_add_ps(acc, _mm256_mul_ps(xv, qf));
        }
        total = _mm256_add_ps(total, _mm256_mul_ps(acc, dv));
        // SAFETY: one more 34-byte block remains for each iteration.
        wp = unsafe { wp.add(Q8_0_TYPE_SIZE) };
    }
    // SAFETY: AVX2 is enabled for this function.
    unsafe { hsum256(total) }
}

/// AVX2 `Q4_K` dot product.
///
/// # Safety
///
/// The caller must ensure the CPU supports AVX2, `x.len()` is a multiple of
/// 256, and `w.len() == x.len() / 256 * 144`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn dot_q4_k_avx2(x: &[f32], w: &[u8]) -> f32 {
    use std::arch::x86_64::*;
    let blocks = x.len() / Q4_K_BLOCK_SIZE;
    let mut total = _mm256_setzero_ps();
    let xp = x.as_ptr();
    let mut wp = w.as_ptr();
    let mask = _mm_set1_epi8(0x0f_i8);
    for b in 0..blocks {
        // SAFETY: `w` has at least `blocks * 144` bytes; `b < blocks`.
        let (d, dmin, scales, qs) = unsafe {
            let d = read_f16(wp);
            let dmin = read_f16(wp.add(2));
            let mut scales = [0u8; 12];
            std::ptr::copy_nonoverlapping(wp.add(4), scales.as_mut_ptr(), 12);
            (d, dmin, scales, wp.add(16))
        };
        let mut block_acc = _mm256_setzero_ps();
        for group in 0..4 {
            let is = group * 2;
            let (sc1, m1) = get_scale_min_k4(is, &scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, &scales);
            let d1 = d * sc1 as f32;
            let m1f = dmin * m1 as f32;
            let d2 = d * sc2 as f32;
            let m2f = dmin * m2 as f32;
            let mut acc1 = _mm256_setzero_ps();
            let mut acc2 = _mm256_setzero_ps();
            let mut sx1 = _mm256_setzero_ps();
            let mut sx2 = _mm256_setzero_ps();
            for k in 0..4 {
                // SAFETY: `x` has `blocks * 256` f32 values; `qs` has 128
                // bytes per block and each group reads 32 of them.
                let (x1, x2, lo_f, hi_f) = unsafe {
                    let base = b * Q4_K_BLOCK_SIZE + group * 64 + k * 8;
                    let x1 = _mm256_loadu_ps(xp.add(base));
                    let x2 = _mm256_loadu_ps(xp.add(base + 32));
                    let packed = _mm_loadl_epi64(qs.add(group * 32 + k * 8) as *const __m128i);
                    let lo_bytes = _mm_and_si128(packed, mask);
                    let hi_bytes = _mm_and_si128(_mm_srli_epi16::<4>(packed), mask);
                    let lo_f = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo_bytes));
                    let hi_f = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi_bytes));
                    (x1, x2, lo_f, hi_f)
                };
                acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(x1, lo_f));
                acc2 = _mm256_add_ps(acc2, _mm256_mul_ps(x2, hi_f));
                sx1 = _mm256_add_ps(sx1, x1);
                sx2 = _mm256_add_ps(sx2, x2);
            }
            let mut v = _mm256_mul_ps(acc1, _mm256_set1_ps(d1));
            v = _mm256_sub_ps(v, _mm256_mul_ps(sx1, _mm256_set1_ps(m1f)));
            v = _mm256_add_ps(v, _mm256_mul_ps(acc2, _mm256_set1_ps(d2)));
            v = _mm256_sub_ps(v, _mm256_mul_ps(sx2, _mm256_set1_ps(m2f)));
            block_acc = _mm256_add_ps(block_acc, v);
        }
        total = _mm256_add_ps(total, block_acc);
        // SAFETY: one more 144-byte block remains for each iteration.
        wp = unsafe { wp.add(Q4_K_TYPE_SIZE) };
    }
    // SAFETY: AVX2 is enabled for this function.
    unsafe { hsum256(total) }
}

/// AVX2 `Q6_K` dot product.
///
/// # Safety
///
/// The caller must ensure the CPU supports AVX2, `x.len()` is a multiple of
/// 256, and `w.len() == x.len() / 256 * 210`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn dot_q6_k_avx2(x: &[f32], w: &[u8]) -> f32 {
    use std::arch::x86_64::*;
    let blocks = x.len() / Q6_K_BLOCK_SIZE;
    let mut total = _mm256_setzero_ps();
    let xp = x.as_ptr();
    let mut wp = w.as_ptr();
    let mask_low = _mm256_set1_epi32(0x0f);
    let mask_two = _mm256_set1_epi32(0x03);
    let thirty_two = _mm256_set1_ps(32.0);
    for b in 0..blocks {
        // SAFETY: `w` has `blocks * 210` readable bytes and `b < blocks`.
        let (d, ql, qh, sc) = unsafe {
            let base = wp;
            (read_f16(base.add(208)), base, base.add(128), base.add(192))
        };
        let mut block_acc = _mm256_setzero_ps();
        for half in 0..2usize {
            // SAFETY: the half slice lies inside the current 210-byte block.
            let (ql_half, qh_half, sc_half) =
                unsafe { (ql.add(half * 64), qh.add(half * 32), sc.add(half * 8)) };
            let x_half = b * Q6_K_BLOCK_SIZE + half * 128;
            for chunk in 0..4usize {
                let l = chunk * 8;
                let is = l / 16;
                // SAFETY: each chunk reads 8 bytes from valid 64/32-byte halves.
                let (q1i, q2i, q3i, q4i) = unsafe {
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
                    (q1, q2, q3, q4)
                };
                let q1 = _mm256_sub_ps(_mm256_cvtepi32_ps(q1i), thirty_two);
                let q2 = _mm256_sub_ps(_mm256_cvtepi32_ps(q2i), thirty_two);
                let q3 = _mm256_sub_ps(_mm256_cvtepi32_ps(q3i), thirty_two);
                let q4 = _mm256_sub_ps(_mm256_cvtepi32_ps(q4i), thirty_two);
                // SAFETY: `x` has `blocks * 256` f32 values and the offsets
                // stay inside the current 128-element half.
                let (x1, x2, x3, x4) = unsafe {
                    let base = xp.add(x_half + l);
                    (
                        _mm256_loadu_ps(base),
                        _mm256_loadu_ps(base.add(32)),
                        _mm256_loadu_ps(base.add(64)),
                        _mm256_loadu_ps(base.add(96)),
                    )
                };
                // SAFETY: the scale bytes lie inside the current block.
                let (s1, s2, s3, s4) = unsafe {
                    (
                        *sc_half.add(is) as i8 as f32,
                        *sc_half.add(is + 2) as i8 as f32,
                        *sc_half.add(is + 4) as i8 as f32,
                        *sc_half.add(is + 6) as i8 as f32,
                    )
                };
                let mut term = _mm256_mul_ps(_mm256_mul_ps(x1, q1), _mm256_set1_ps(s1));
                term = _mm256_add_ps(
                    term,
                    _mm256_mul_ps(_mm256_mul_ps(x2, q2), _mm256_set1_ps(s2)),
                );
                term = _mm256_add_ps(
                    term,
                    _mm256_mul_ps(_mm256_mul_ps(x3, q3), _mm256_set1_ps(s3)),
                );
                term = _mm256_add_ps(
                    term,
                    _mm256_mul_ps(_mm256_mul_ps(x4, q4), _mm256_set1_ps(s4)),
                );
                block_acc = _mm256_add_ps(block_acc, term);
            }
        }
        total = _mm256_add_ps(total, _mm256_mul_ps(block_acc, _mm256_set1_ps(d)));
        // SAFETY: one more 210-byte block remains for each iteration.
        wp = unsafe { wp.add(Q6_K_TYPE_SIZE) };
    }
    // SAFETY: AVX2 is enabled for this function.
    unsafe { hsum256(total) }
}

/// Selected CPU kernels for the current machine.
#[derive(Clone, Copy, Debug)]
pub struct Kernel {
    /// Whether AVX2 kernels are available and enabled.
    pub avx2: bool,
}

impl Kernel {
    /// Detect the available kernels at runtime.
    pub fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            Self {
                avx2: std::arch::is_x86_feature_detected!("avx2"),
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            Self { avx2: false }
        }
    }

    /// Dot product of one row with an `f32` activation vector.
    fn dot_row(&self, ty: QuantType, x: &[f32], w: &[u8]) -> f32 {
        match ty {
            QuantType::F32 => {
                let mut sum = 0.0_f32;
                let (chunks, _) = w.as_chunks::<4>();
                for (v, chunk) in x.iter().zip(chunks.iter()) {
                    sum += *v * f32::from_le_bytes(*chunk);
                }
                sum
            }
            QuantType::F16 => {
                let mut sum = 0.0_f32;
                let (chunks, _) = w.as_chunks::<2>();
                for (v, chunk) in x.iter().zip(chunks.iter()) {
                    sum += *v * f16_to_f32(u16::from_le_bytes(*chunk));
                }
                sum
            }
            QuantType::Q8_0 => {
                #[cfg(target_arch = "x86_64")]
                if self.avx2 {
                    // SAFETY: AVX2 was detected; lengths are validated by
                    // `matvec` before `dot_row` is called.
                    return unsafe { dot_q8_0_avx2(x, w) };
                }
                dot_q8_0_scalar(x, w)
            }
            QuantType::Q4K => {
                #[cfg(target_arch = "x86_64")]
                if self.avx2 {
                    // SAFETY: AVX2 was detected; lengths are validated by
                    // `matvec` before `dot_row` is called.
                    return unsafe { dot_q4_k_avx2(x, w) };
                }
                dot_q4_k_scalar(x, w)
            }
            QuantType::Q6K => {
                #[cfg(target_arch = "x86_64")]
                if self.avx2 {
                    // SAFETY: AVX2 was detected; lengths are validated by
                    // `matvec` before `dot_row` is called.
                    return unsafe { dot_q6_k_avx2(x, w) };
                }
                dot_q6_k_scalar(x, w)
            }
        }
    }

    /// Compute `y = W * x` for a row-major `rows x cols` weight matrix.
    ///
    /// `weights` must be exactly `rows * row_bytes(cols)` bytes. All shape
    /// errors are reported as `InferError`, never as a panic.
    pub fn matvec(
        &self,
        ty: QuantType,
        rows: usize,
        cols: usize,
        weights: &[u8],
        x: &[f32],
        y: &mut [f32],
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
            .ok_or(InferError::Overflow("matvec weight size"))?;
        if weights.len() != expected {
            return Err(InferError::InvalidTensor(format!(
                "matvec weight buffer is {} bytes, expected {expected}",
                weights.len()
            )));
        }
        if x.len() != cols {
            return Err(InferError::InvalidTensor(format!(
                "matvec activation length is {}, expected {cols}",
                x.len()
            )));
        }
        if y.len() != rows {
            return Err(InferError::InvalidTensor(format!(
                "matvec output length is {}, expected {rows}",
                y.len()
            )));
        }
        for (row, out) in y.iter_mut().enumerate() {
            let w = &weights[row * row_bytes..(row + 1) * row_bytes];
            *out = self.dot_row(ty, x, w);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Lcg(u64);

    impl Lcg {
        fn next_u32(&mut self) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 32) as u32
        }

        fn next_f32(&mut self) -> f32 {
            let v = (self.next_u32() >> 8) as f32 / 16_777_216.0_f32;
            v * 2.0 - 1.0
        }

        fn next_byte(&mut self) -> u8 {
            (self.next_u32() >> 24) as u8
        }
    }

    fn f32_to_f16_bits(value: f32) -> u16 {
        let bits = value.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
        let mant = bits & 0x007f_ffff;
        if exp <= 0 {
            if exp < -10 {
                return sign;
            }
            let m = (mant | 0x0080_0000) >> (1 - exp + 13);
            return sign | (m as u16);
        }
        if exp >= 31 {
            return sign | 0x7c00;
        }
        sign | ((exp as u16) << 10) | ((mant >> 13) as u16)
    }

    fn make_q8_0_row(rng: &mut Lcg, blocks: usize) -> Vec<u8> {
        let mut w = Vec::with_capacity(blocks * Q8_0_TYPE_SIZE);
        for _ in 0..blocks {
            let d = 0.005_f32 + (rng.next_u32() % 100) as f32 * 0.0001_f32;
            w.extend_from_slice(&f32_to_f16_bits(d).to_le_bytes());
            for _ in 0..32 {
                w.push(rng.next_byte());
            }
        }
        w
    }

    fn make_q4_k_row(rng: &mut Lcg, blocks: usize) -> Vec<u8> {
        let mut w = Vec::with_capacity(blocks * Q4_K_TYPE_SIZE);
        for _ in 0..blocks {
            w.extend_from_slice(
                &f32_to_f16_bits(0.01 + (rng.next_u32() % 50) as f32 * 0.001).to_le_bytes(),
            );
            w.extend_from_slice(
                &f32_to_f16_bits(0.005 + (rng.next_u32() % 50) as f32 * 0.0005).to_le_bytes(),
            );
            for _ in 0..12 {
                w.push(rng.next_byte());
            }
            for _ in 0..128 {
                w.push(rng.next_byte());
            }
        }
        w
    }

    fn make_q6_k_row(rng: &mut Lcg, blocks: usize) -> Vec<u8> {
        let mut w = Vec::with_capacity(blocks * Q6_K_TYPE_SIZE);
        for _ in 0..blocks {
            for _ in 0..128 {
                w.push(rng.next_byte());
            }
            for _ in 0..64 {
                w.push(rng.next_byte());
            }
            for _ in 0..16 {
                let scale = (rng.next_byte() % 33) as i32 - 16;
                w.push(scale as i8 as u8);
            }
            let d = 0.005_f32 + (rng.next_u32() % 20) as f32 * 0.0005_f32;
            w.extend_from_slice(&f32_to_f16_bits(d).to_le_bytes());
        }
        w
    }

    fn reference_dot(ty: QuantType, x: &[f32], w: &[u8]) -> f32 {
        let mut deq = vec![0.0_f32; x.len()];
        dequantize_row(ty, w, &mut deq).expect("dequantize reference");
        let mut sum = 0.0_f32;
        for (a, b) in x.iter().zip(deq.iter()) {
            sum += *a * *b;
        }
        sum
    }

    #[test]
    fn f16_conversion_known_values() {
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0x3800), 0.5);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert!((f16_to_f32(0x0001) - 5.960_464_5e-8).abs() < 1e-12);
        assert!(f16_to_f32(0x7c00).is_infinite());
        assert!(f16_to_f32(0x7e00).is_nan());
    }

    #[test]
    fn q8_0_dequantize_known_block() {
        // d = 0.5, quants 0, 1, -1, 2, ...
        let mut row = Vec::new();
        row.extend_from_slice(&f32_to_f16_bits(0.5).to_le_bytes());
        let mut qs = [0i8; 32];
        qs[0] = 1;
        qs[1] = -2;
        qs[2] = 3;
        for q in qs {
            row.push(q as u8);
        }
        let mut out = [0.0_f32; 32];
        dequantize_row(QuantType::Q8_0, &row, &mut out).expect("dequantize");
        assert_eq!(out[0], 0.5);
        assert_eq!(out[1], -1.0);
        assert_eq!(out[2], 1.5);
        assert_eq!(out[3], 0.0);
    }

    #[test]
    fn q4_k_dequantize_known_block() {
        // d = 1.0, dmin = 0.5; scales[0]=1, scales[4]=2 for sub-block 0
        let mut row = vec![0u8; Q4_K_TYPE_SIZE];
        row[0..2].copy_from_slice(&f32_to_f16_bits(1.0).to_le_bytes());
        row[2..4].copy_from_slice(&f32_to_f16_bits(0.5).to_le_bytes());
        // j=0: sc = scales[0] & 63 = 1, m = scales[4] & 63 = 2
        row[4] = 1;
        row[8] = 2;
        // j=1: sc = scales[1] & 63 = 1, m = scales[5] & 63 = 2
        row[5] = 1;
        row[9] = 2;
        // qs[0] low nibble 5 -> element 0, high nibble 7 -> element 32
        row[16] = 5 | (7 << 4);
        let mut out = [0.0_f32; 256];
        dequantize_row(QuantType::Q4K, &row, &mut out).expect("dequantize");
        assert!((out[0] - (1.0 * 5.0 - 0.5 * 2.0)).abs() < 1e-6);
        assert!((out[32] - (1.0 * 7.0 - 0.5 * 2.0)).abs() < 1e-6);
    }

    #[test]
    fn q6_k_dequantize_known_block() {
        let mut row = vec![0u8; Q6_K_TYPE_SIZE];
        row[208..210].copy_from_slice(&f32_to_f16_bits(0.5).to_le_bytes());
        // l = 0 (is = 0): ql[0] low=5 high=9, ql[32] low=7 high=1,
        // qh[0] upper bits q1=2, q2=1, q3=3, q4=0.
        row[0] = 5 | (9 << 4);
        row[32] = 7 | (1 << 4);
        row[128] = 2 | (1 << 2) | (3 << 4);
        row[192] = 2u8;
        row[194] = (-3i8) as u8;
        row[196] = 4u8;
        row[198] = (-1i8) as u8;
        // l = 16 (is = 1): ql[16] low=4, qh[16] q1 upper bits=1.
        row[16] = 4;
        row[128 + 16] = 1;
        row[193] = (-2i8) as u8;
        let mut out = [0.0_f32; 256];
        dequantize_row(QuantType::Q6K, &row, &mut out).expect("dequantize");
        assert!((out[0] - 5.0).abs() < 1e-6, "out[0] = {}", out[0]);
        assert!((out[32] - 13.5).abs() < 1e-6, "out[32] = {}", out[32]);
        assert!((out[64] - 50.0).abs() < 1e-6, "out[64] = {}", out[64]);
        assert!((out[96] - 15.5).abs() < 1e-6, "out[96] = {}", out[96]);
        assert!((out[16] - 12.0).abs() < 1e-6, "out[16] = {}", out[16]);

        let err = dequantize_row(QuantType::Q6K, &row[..209], &mut out)
            .expect_err("truncated Q6_K block must fail");
        assert!(matches!(err, InferError::InvalidTensor(_)));
        let mut short_out = [0.0_f32; 255];
        let err = dequantize_row(QuantType::Q6K, &row, &mut short_out)
            .expect_err("misaligned Q6_K output must fail");
        assert!(matches!(err, InferError::InvalidTensor(_)));
    }

    #[test]
    fn q6_k_dot_matches_reference_within_tolerance() {
        let mut rng = Lcg(0x55aa_1234_9876_fedc);
        let cols = Q6_K_BLOCK_SIZE * 3;
        let rows = 3;
        let mut weights = Vec::new();
        for _ in 0..rows {
            weights.extend_from_slice(&make_q6_k_row(&mut rng, cols / Q6_K_BLOCK_SIZE));
        }
        let x: Vec<f32> = (0..cols).map(|_| rng.next_f32()).collect();
        let kernel = Kernel::detect();
        let mut y = vec![0.0_f32; rows];
        let row_bytes = QuantType::Q6K.row_bytes(cols).expect("row bytes");
        let mut max_diff = 0.0_f32;
        for r in 0..rows {
            let w = &weights[r * row_bytes..(r + 1) * row_bytes];
            let expected = reference_dot(QuantType::Q6K, &x, w);
            let scalar = dot_q6_k_scalar(&x, w);
            let actual = kernel.dot_row(QuantType::Q6K, &x, w);
            max_diff = max_diff.max((scalar - expected).abs());
            max_diff = max_diff.max((actual - expected).abs());
        }
        kernel
            .matvec(QuantType::Q6K, rows, cols, &weights, &x, &mut y)
            .expect("matvec");
        for (r, value) in y.iter().enumerate() {
            let w = &weights[r * row_bytes..(r + 1) * row_bytes];
            let expected = reference_dot(QuantType::Q6K, &x, w);
            max_diff = max_diff.max((*value - expected).abs());
        }
        println!("q6_k_cpu_max_abs_diff: {max_diff:.6}");
        assert!(max_diff < 1e-3, "Q6_K max abs diff {max_diff}");
    }

    #[test]
    fn q8_0_dot_matches_reference_within_tolerance() {
        let mut rng = Lcg(0x1234_5678_9abc_def0);
        let cols = 32 * 8;
        let rows = 4;
        let mut weights = Vec::new();
        for _ in 0..rows {
            weights.extend_from_slice(&make_q8_0_row(&mut rng, cols / 32));
        }
        let x: Vec<f32> = (0..cols).map(|_| rng.next_f32()).collect();
        let kernel = Kernel::detect();
        let mut y = vec![0.0_f32; rows];
        let row_bytes = QuantType::Q8_0.row_bytes(cols).expect("row bytes");
        let mut max_diff = 0.0_f32;
        for r in 0..rows {
            let w = &weights[r * row_bytes..(r + 1) * row_bytes];
            let expected = reference_dot(QuantType::Q8_0, &x, w);
            let scalar = dot_q8_0_scalar(&x, w);
            let actual = kernel.dot_row(QuantType::Q8_0, &x, w);
            max_diff = max_diff.max((scalar - expected).abs());
            max_diff = max_diff.max((actual - expected).abs());
        }
        kernel
            .matvec(QuantType::Q8_0, rows, cols, &weights, &x, &mut y)
            .expect("matvec");
        for (r, value) in y.iter().enumerate() {
            let w = &weights[r * row_bytes..(r + 1) * row_bytes];
            let expected = reference_dot(QuantType::Q8_0, &x, w);
            max_diff = max_diff.max((*value - expected).abs());
        }
        assert!(max_diff < 1e-3, "Q8_0 max abs diff {max_diff}");
    }

    #[test]
    fn q4_k_dot_matches_reference_within_tolerance() {
        let mut rng = Lcg(0x0fed_cba9_8765_4321);
        let cols = 256 * 3;
        let rows = 3;
        let mut weights = Vec::new();
        for _ in 0..rows {
            weights.extend_from_slice(&make_q4_k_row(&mut rng, cols / 256));
        }
        let x: Vec<f32> = (0..cols).map(|_| rng.next_f32()).collect();
        let kernel = Kernel::detect();
        let mut y = vec![0.0_f32; rows];
        let row_bytes = QuantType::Q4K.row_bytes(cols).expect("row bytes");
        let mut max_diff = 0.0_f32;
        for r in 0..rows {
            let w = &weights[r * row_bytes..(r + 1) * row_bytes];
            let expected = reference_dot(QuantType::Q4K, &x, w);
            let scalar = dot_q4_k_scalar(&x, w);
            let actual = kernel.dot_row(QuantType::Q4K, &x, w);
            max_diff = max_diff.max((scalar - expected).abs());
            max_diff = max_diff.max((actual - expected).abs());
        }
        kernel
            .matvec(QuantType::Q4K, rows, cols, &weights, &x, &mut y)
            .expect("matvec");
        for (r, value) in y.iter().enumerate() {
            let w = &weights[r * row_bytes..(r + 1) * row_bytes];
            let expected = reference_dot(QuantType::Q4K, &x, w);
            max_diff = max_diff.max((*value - expected).abs());
        }
        assert!(max_diff < 1e-3, "Q4_K max abs diff {max_diff}");
    }

    #[test]
    fn matvec_rejects_bad_shapes_without_panicking() {
        let kernel = Kernel::detect();
        let x = [1.0_f32; 4];
        let mut y = [0.0_f32; 2];
        let err = kernel
            .matvec(QuantType::Q8_0, 2, 4, &[0u8; 8], &x, &mut y)
            .expect_err("misaligned columns must fail");
        assert!(matches!(err, InferError::InvalidTensor(_)));

        let err = kernel
            .matvec(QuantType::F32, 2, 4, &[0u8; 8], &x, &mut y)
            .expect_err("short weights must fail");
        assert!(matches!(err, InferError::InvalidTensor(_)));

        let err = kernel
            .matvec(QuantType::F32, 2, 4, &[0u8; 32], &[0.0; 3], &mut y)
            .expect_err("wrong activation length must fail");
        assert!(matches!(err, InferError::InvalidTensor(_)));

        let err = kernel
            .matvec(
                QuantType::Q6K,
                1,
                250,
                &[0u8; 210],
                &[0.0; 250],
                &mut [0.0; 1],
            )
            .expect_err("misaligned Q6_K columns must fail");
        assert!(matches!(err, InferError::InvalidTensor(_)));

        let err = kernel
            .matvec(
                QuantType::Q6K,
                2,
                Q6_K_BLOCK_SIZE,
                &[0u8; 419],
                &[0.0; Q6_K_BLOCK_SIZE],
                &mut [0.0; 2],
            )
            .expect_err("truncated Q6_K weights must fail");
        assert!(matches!(err, InferError::InvalidTensor(_)));
    }

    #[test]
    fn unsupported_quant_types_are_rejected() {
        assert!(QuantType::from_ggml(2).is_none()); // Q4_0 not implemented
        assert!(QuantType::from_ggml(999).is_none());
        assert_eq!(QuantType::from_ggml(8), Some(QuantType::Q8_0));
        assert_eq!(QuantType::from_ggml(12), Some(QuantType::Q4K));
        assert_eq!(QuantType::from_ggml(14), Some(QuantType::Q6K));
        assert_eq!(QuantType::Q6K.ggml_id(), 14);
        assert_eq!(QuantType::Q6K.name(), "Q6_K");
        assert_eq!(QuantType::Q6K.block_size(), Q6_K_BLOCK_SIZE);
        assert_eq!(QuantType::Q6K.type_size(), Q6_K_TYPE_SIZE);
        assert_eq!(std::mem::size_of::<BlockQ6K>(), Q6_K_TYPE_SIZE);
    }
}
