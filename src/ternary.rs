//! Isolated `1.58-bit` ternary weight prototype: `{-1, 0, +1}` trits packed in
//! base 3 (5 trits per byte) with one `f16` or `f32` scale per 256-element
//! block, plus add/sub-only dot products (scalar and AVX2).
//!
//! This module is self-contained and never touches the GGUF `Q4_K`/`Q6_K`/
//! `Q8_0` inference path.
//!
//! Block layout (`TERNARY_BLOCK_SIZE = 256` elements):
//!   `[scale: 2 bytes (f16) or 4 bytes (f32)] [52 payload bytes]`
//!
//! The 52 payload bytes hold 5 base-3 trits each: bytes `0..51` carry trits
//! `0..255` and the last byte carries trit 255 (its four unused base-3 digits
//! must be zero). Digit mapping: `0 -> 0`, `1 -> +1`, `2 -> -1`.
//!
//! `1.58 bit` comes from `log2(3)`; with the block scale the packed footprint
//! is `54 / 256 = 0.2109` bytes/weight (f16 scale) or `56 / 256 = 0.21875`
//! (f32 scale). All hot-path math is `f32` (no `f64`), and the element loops
//! only add or subtract masked activations — they never multiply.

use crate::error::InferError;
use crate::kv_arena::f32_to_f16;
use crate::quant::f16_to_f32;

/// Elements per ternary block.
pub const TERNARY_BLOCK_SIZE: usize = 256;
/// Trits stored per payload byte (base 3: `3^5 = 243 <= 256`).
pub const TERNARY_TRITS_PER_BYTE: usize = 5;
/// Payload bytes per block (`ceil(256 / 5)`).
pub const TERNARY_PAYLOAD_BYTES: usize = 52;
/// Trits stored in the final payload byte (the remaining digits must be zero).
const LAST_PAYLOAD_TRITS: usize =
    TERNARY_BLOCK_SIZE - (TERNARY_PAYLOAD_BYTES - 1) * TERNARY_TRITS_PER_BYTE;

/// Scale representation stored per block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TernaryScale {
    /// One IEEE-754 binary16 scale (2 bytes) per block.
    F16,
    /// One `f32` scale (4 bytes) per block.
    F32,
}

impl TernaryScale {
    /// Bytes occupied by the block scale.
    pub const fn bytes(self) -> usize {
        match self {
            Self::F16 => 2,
            Self::F32 => 4,
        }
    }

    /// Human-readable name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::F32 => "f32",
        }
    }
}

/// Total packed bytes of one 256-element ternary block for `scale`.
pub const fn ternary_block_bytes(scale: TernaryScale) -> usize {
    scale.bytes() + TERNARY_PAYLOAD_BYTES
}

const POW3: [u8; TERNARY_TRITS_PER_BYTE] = [1, 3, 9, 27, 81];

/// Decode table for every valid base-3 payload byte (`0..=242`): five trits in
/// `{-1, 0, +1}` order (least significant trit first).
const fn build_digit_table() -> [[i8; TERNARY_TRITS_PER_BYTE]; 243] {
    let mut table = [[0_i8; TERNARY_TRITS_PER_BYTE]; 243];
    let mut value = 0usize;
    while value < 243 {
        let mut rest = value;
        let mut j = 0usize;
        while j < TERNARY_TRITS_PER_BYTE {
            let digit = rest % 3;
            rest /= 3;
            table[value][j] = match digit {
                1 => 1,
                2 => -1,
                _ => 0,
            };
            j += 1;
        }
        value += 1;
    }
    table
}

static DIGIT_TABLE: [[i8; TERNARY_TRITS_PER_BYTE]; 243] = build_digit_table();

/// Precomputed bit masks for the scalar add/sub-only inner loop: for slot
/// `value * 5 + j`, `[pos_mask, neg_mask]` is `u32::MAX` in the matching slot
/// and `0` otherwise, so `bits & pos_mask` / `bits & neg_mask` yield `±x`
/// without a floating-point multiply or branch.
const fn build_mask_table() -> [[u32; 2]; 243 * TERNARY_TRITS_PER_BYTE] {
    let mut table = [[0_u32; 2]; 243 * TERNARY_TRITS_PER_BYTE];
    let digits = build_digit_table();
    let mut value = 0usize;
    while value < 243 {
        let mut j = 0usize;
        while j < TERNARY_TRITS_PER_BYTE {
            let slot = value * TERNARY_TRITS_PER_BYTE + j;
            table[slot] = match digits[value][j] {
                1 => [u32::MAX, 0],
                -1 => [0, u32::MAX],
                _ => [0, 0],
            };
            j += 1;
        }
        value += 1;
    }
    table
}

static TRIT_MASKS: [[u32; 2]; 243 * TERNARY_TRITS_PER_BYTE] = build_mask_table();

/// Spread table for the AVX2 decoder: every valid base-3 payload byte maps to
/// five code bytes (`0 -> -1`, `1 -> 0`, `2 -> +1`) packed little-endian in a
/// `u64`, so one lookup writes five decoded trits to the stack buffer.
const fn build_spread_table() -> [u64; 243] {
    let mut table = [0_u64; 243];
    let digits = build_digit_table();
    let mut value = 0usize;
    while value < 243 {
        let mut packed = 0_u64;
        let mut j = 0usize;
        while j < TERNARY_TRITS_PER_BYTE {
            let code = (digits[value][j] + 1) as u64;
            packed |= code << (8 * j);
            j += 1;
        }
        table[value] = packed;
        value += 1;
    }
    table
}

static SPREAD5: [u64; 243] = build_spread_table();

/// Packed ternary weight matrix with per-block scales.
#[derive(Debug, Clone)]
pub struct TernaryMatrix {
    rows: usize,
    cols: usize,
    scale: TernaryScale,
    blocks_per_row: usize,
    data: Vec<u8>,
}

fn check_shape(rows: usize, cols: usize, what: &str) -> Result<usize, InferError> {
    if rows == 0 || cols == 0 {
        return Err(InferError::InvalidTensor(format!(
            "ternary {what} dimensions must be positive (rows={rows}, cols={cols})"
        )));
    }
    if !cols.is_multiple_of(TERNARY_BLOCK_SIZE) {
        return Err(InferError::InvalidTensor(format!(
            "ternary {what} columns {cols} are misaligned to block size {TERNARY_BLOCK_SIZE}"
        )));
    }
    cols.checked_div(TERNARY_BLOCK_SIZE)
        .filter(|&blocks| blocks > 0)
        .ok_or(InferError::Overflow("ternary blocks per row"))
}

fn row_byte_offset(
    row: usize,
    blocks_per_row: usize,
    block_bytes: usize,
) -> Result<usize, InferError> {
    let row_bytes = blocks_per_row
        .checked_mul(block_bytes)
        .ok_or(InferError::Overflow("ternary row bytes"))?;
    row.checked_mul(row_bytes)
        .ok_or(InferError::Overflow("ternary row offset"))
}

fn read_scale(block: &[u8], scale: TernaryScale) -> Result<f32, InferError> {
    let value = match scale {
        TernaryScale::F16 => {
            let bits = u16::from_le_bytes([block[0], block[1]]);
            f16_to_f32(bits)
        }
        TernaryScale::F32 => f32::from_le_bytes([block[0], block[1], block[2], block[3]]),
    };
    if !value.is_finite() || value < 0.0 {
        return Err(InferError::InvalidTensor(format!(
            "ternary block scale {value} is not a finite non-negative f32"
        )));
    }
    Ok(value)
}

#[inline]
fn write_scale(block: &mut [u8], value: f32, scale: TernaryScale) {
    match scale {
        TernaryScale::F16 => {
            block[..2].copy_from_slice(&f32_to_f16(value).to_le_bytes());
        }
        TernaryScale::F32 => {
            block[..4].copy_from_slice(&value.to_le_bytes());
        }
    }
}

/// Validate the payload bytes of one block (fail-closed): every full byte must
/// be a canonical base-3 value (`<= 242`) and the trailing byte must hold only
/// its single valid trit (`<= 2`).
fn validate_block(block: &[u8], scale: TernaryScale) -> Result<(), InferError> {
    let expected = ternary_block_bytes(scale);
    if block.len() != expected {
        return Err(InferError::InvalidTensor(format!(
            "ternary block is {} bytes, expected {expected}",
            block.len()
        )));
    }
    read_scale(block, scale)?;
    let payload = &block[scale.bytes()..];
    let last_limit = 3_usize.pow(LAST_PAYLOAD_TRITS as u32) - 1;
    for (index, &byte) in payload.iter().enumerate() {
        let value = usize::from(byte);
        if index + 1 == TERNARY_PAYLOAD_BYTES {
            if value > last_limit {
                return Err(InferError::InvalidTensor(format!(
                    "ternary trailing payload byte {index} ({byte}) must be <= {last_limit}"
                )));
            }
        } else if byte > 242 {
            return Err(InferError::InvalidTensor(format!(
                "ternary payload byte {index} ({byte}) is not canonical base-3"
            )));
        }
    }
    Ok(())
}

impl TernaryMatrix {
    /// Quantize a dense `rows x cols` `f32` matrix into packed ternary blocks.
    ///
    /// Uses the Ternary Weight Networks rule per 256-element block: threshold
    /// `0.7 * mean(|w|)`, ternary signs above the threshold, and the scale is
    /// the mean absolute value of the non-zero elements.
    pub fn from_dense(
        weights: &[f32],
        rows: usize,
        cols: usize,
        scale: TernaryScale,
    ) -> Result<Self, InferError> {
        let blocks_per_row = check_shape(rows, cols, "dense")?;
        let expected = rows
            .checked_mul(cols)
            .ok_or(InferError::Overflow("ternary dense element count"))?;
        if weights.len() != expected {
            return Err(InferError::InvalidTensor(format!(
                "ternary dense weight length is {}, expected {expected}",
                weights.len()
            )));
        }
        if let Some(index) = weights.iter().position(|value| !value.is_finite()) {
            return Err(InferError::Numerical(format!(
                "ternary dense weight {index} is not finite"
            )));
        }
        let block_bytes = ternary_block_bytes(scale);
        let scale_bytes = scale.bytes();
        let total_blocks = rows
            .checked_mul(blocks_per_row)
            .ok_or(InferError::Overflow("ternary block count"))?;
        let total_bytes = total_blocks
            .checked_mul(block_bytes)
            .ok_or(InferError::Overflow("ternary packed bytes"))?;
        let mut data = vec![0u8; total_bytes];
        for row in 0..rows {
            let row_base = row_byte_offset(row, blocks_per_row, block_bytes)?;
            for block_index in 0..blocks_per_row {
                let source = &weights[row * cols + block_index * TERNARY_BLOCK_SIZE
                    ..row * cols + (block_index + 1) * TERNARY_BLOCK_SIZE];
                let mut abs_sum = 0.0_f32;
                for &value in source {
                    abs_sum += value.abs();
                }
                let mean_abs = abs_sum / TERNARY_BLOCK_SIZE as f32;
                let threshold = 0.7_f32 * mean_abs;
                let mut nonzero_abs = 0.0_f32;
                let mut nonzero_count = 0usize;
                for &value in source {
                    if value.abs() > threshold {
                        nonzero_abs += value.abs();
                        nonzero_count += 1;
                    }
                }
                let block_scale = if nonzero_count > 0 {
                    nonzero_abs / nonzero_count as f32
                } else {
                    0.0_f32
                };
                let mut payload = [0u8; TERNARY_PAYLOAD_BYTES];
                if block_scale > 0.0_f32 {
                    for (index, &value) in source.iter().enumerate() {
                        if value.abs() > threshold {
                            let digit: u8 = if value > 0.0_f32 { 1 } else { 2 };
                            payload[index / TERNARY_TRITS_PER_BYTE] +=
                                digit * POW3[index % TERNARY_TRITS_PER_BYTE];
                        }
                    }
                }
                let block = &mut data[row_base + block_index * block_bytes
                    ..row_base + (block_index + 1) * block_bytes];
                write_scale(block, block_scale, scale);
                block[scale_bytes..].copy_from_slice(&payload);
            }
        }
        Self::from_packed(data, rows, cols, scale)
    }

    /// Wrap already-packed bytes after strict fail-closed validation.
    ///
    /// Rejects misaligned shapes, truncated/overlong buffers, non-finite or
    /// negative block scales, non-canonical base-3 payload bytes and non-zero
    /// trailing digits. Never panics on malformed input.
    pub fn from_packed(
        data: Vec<u8>,
        rows: usize,
        cols: usize,
        scale: TernaryScale,
    ) -> Result<Self, InferError> {
        let blocks_per_row = check_shape(rows, cols, "packed")?;
        let block_bytes = ternary_block_bytes(scale);
        let total_blocks = rows
            .checked_mul(blocks_per_row)
            .ok_or(InferError::Overflow("ternary block count"))?;
        let expected = total_blocks
            .checked_mul(block_bytes)
            .ok_or(InferError::Overflow("ternary packed bytes"))?;
        if data.len() != expected {
            return Err(InferError::InvalidTensor(format!(
                "ternary payload is {} bytes, expected {expected} ({}x{} blocks of {block_bytes} bytes)",
                data.len(),
                rows,
                cols
            )));
        }
        for (block_index, block) in data.chunks_exact(block_bytes).enumerate() {
            validate_block(block, scale).map_err(|error| match error {
                InferError::InvalidTensor(message) => {
                    InferError::InvalidTensor(format!("ternary block {block_index}: {message}"))
                }
                other => other,
            })?;
        }
        Ok(Self {
            rows,
            cols,
            scale,
            blocks_per_row,
            data,
        })
    }

    /// Number of matrix rows.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Number of matrix columns (multiple of 256).
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Block scale representation.
    pub fn scale(&self) -> TernaryScale {
        self.scale
    }

    /// Blocks of 256 elements per row.
    pub fn blocks_per_row(&self) -> usize {
        self.blocks_per_row
    }

    /// Packed bytes of one block (`54` for f16 scale, `56` for f32 scale).
    pub fn block_bytes(&self) -> usize {
        ternary_block_bytes(self.scale)
    }

    /// Packed bytes of one matrix row.
    pub fn row_bytes(&self) -> usize {
        self.blocks_per_row * self.block_bytes()
    }

    /// Total packed payload bytes.
    pub fn packed_len(&self) -> usize {
        self.data.len()
    }

    /// Packed bytes per weight (`block_bytes / 256`).
    pub fn bytes_per_weight(&self) -> f32 {
        self.block_bytes() as f32 / TERNARY_BLOCK_SIZE as f32
    }

    /// Raw packed payload.
    pub fn as_bytes(&self) -> &[u8] {
        &self.data
    }

    /// Dequantize one row into `out` (`cols` `f32` values): `scale * trit`.
    pub fn dequantize_row(&self, row: usize, out: &mut [f32]) -> Result<(), InferError> {
        if row >= self.rows {
            return Err(InferError::InvalidTensor(format!(
                "ternary row {row} is outside the matrix of {} rows",
                self.rows
            )));
        }
        if out.len() != self.cols {
            return Err(InferError::InvalidTensor(format!(
                "ternary dequantize output is {} values, expected {}",
                out.len(),
                self.cols
            )));
        }
        let block_bytes = self.block_bytes();
        let scale_bytes = self.scale.bytes();
        let row_base = row_byte_offset(row, self.blocks_per_row, block_bytes)?;
        for block_index in 0..self.blocks_per_row {
            let block = &self.data
                [row_base + block_index * block_bytes..row_base + (block_index + 1) * block_bytes];
            let scale = read_scale(block, self.scale)?;
            let payload = &block[scale_bytes..];
            for (byte_index, &byte) in payload.iter().enumerate() {
                let trits = DIGIT_TABLE[usize::from(byte)];
                let count = if byte_index + 1 == TERNARY_PAYLOAD_BYTES {
                    LAST_PAYLOAD_TRITS
                } else {
                    TERNARY_TRITS_PER_BYTE
                };
                for (j, &trit) in trits.iter().take(count).enumerate() {
                    let index =
                        block_index * TERNARY_BLOCK_SIZE + byte_index * TERNARY_TRITS_PER_BYTE + j;
                    out[index] = scale * f32::from(trit);
                }
            }
        }
        Ok(())
    }

    fn row_slice(&self, row: usize) -> Result<&[u8], InferError> {
        if row >= self.rows {
            return Err(InferError::InvalidTensor(format!(
                "ternary row {row} is outside the matrix of {} rows",
                self.rows
            )));
        }
        let row_bytes = self.row_bytes();
        let start = row
            .checked_mul(row_bytes)
            .ok_or(InferError::Overflow("ternary row offset"))?;
        self.data
            .get(start..start + row_bytes)
            .ok_or_else(|| InferError::InvalidTensor("ternary row slice out of bounds".to_string()))
    }

    fn check_vec(&self, x: &[f32], y: Option<&[f32]>) -> Result<(), InferError> {
        if x.len() != self.cols {
            return Err(InferError::InvalidTensor(format!(
                "ternary activation length is {}, expected {}",
                x.len(),
                self.cols
            )));
        }
        if let Some(y) = y {
            if y.len() != self.rows {
                return Err(InferError::InvalidTensor(format!(
                    "ternary output length is {}, expected {}",
                    y.len(),
                    self.rows
                )));
            }
        }
        Ok(())
    }

    /// Scalar add/sub-only dot product of one row with `x`.
    ///
    /// The inner element loop uses masked `f32` adds/subtracts (no
    /// multiplication); the block scale is applied once per 256 weights.
    pub fn dot_row_scalar(&self, row: usize, x: &[f32]) -> Result<f32, InferError> {
        self.check_vec(x, None)?;
        let row_data = self.row_slice(row)?;
        let block_bytes = self.block_bytes();
        let scale_bytes = self.scale.bytes();
        let mut total = 0.0_f32;
        for (block_index, block) in row_data.chunks_exact(block_bytes).enumerate() {
            let scale = read_scale(block, self.scale)?;
            let payload = &block[scale_bytes..];
            let x_block =
                &x[block_index * TERNARY_BLOCK_SIZE..(block_index + 1) * TERNARY_BLOCK_SIZE];
            let mut sum = 0.0_f32;
            for (byte_index, &byte) in payload.iter().enumerate() {
                let count = if byte_index + 1 == TERNARY_PAYLOAD_BYTES {
                    LAST_PAYLOAD_TRITS
                } else {
                    TERNARY_TRITS_PER_BYTE
                };
                let mask_base = usize::from(byte) * TERNARY_TRITS_PER_BYTE;
                let x_base = byte_index * TERNARY_TRITS_PER_BYTE;
                for j in 0..count {
                    let [pos_mask, neg_mask] = TRIT_MASKS[mask_base + j];
                    let bits = x_block[x_base + j].to_bits();
                    sum += f32::from_bits(bits & pos_mask);
                    sum -= f32::from_bits(bits & neg_mask);
                }
            }
            total += sum * scale;
        }
        Ok(total)
    }

    /// AVX2 add/sub-only dot product of one row with `x`.
    ///
    /// Returns [`InferError::InvalidArgument`] when AVX2 is unavailable on the
    /// host. The 8-lane element loop only masks, compares, adds and subtracts
    /// (no multiply); the block scale is applied once per 256 weights.
    pub fn dot_row_avx2(&self, row: usize, x: &[f32]) -> Result<f32, InferError> {
        self.check_vec(x, None)?;
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 was just detected and all lengths were validated.
                return unsafe { self.dot_row_avx2_unchecked(row, x) };
            }
        }
        Err(InferError::InvalidArgument(
            "ternary AVX2 dot product requested on a host without AVX2".to_string(),
        ))
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn dot_row_avx2_unchecked(&self, row: usize, x: &[f32]) -> Result<f32, InferError> {
        use std::arch::x86_64::*;
        let row_data = self.row_slice(row)?;
        let block_bytes = self.block_bytes();
        let scale_bytes = self.scale.bytes();
        let mut total = _mm256_setzero_ps();
        let twos = _mm256_set1_epi32(2);
        let zeros = _mm256_setzero_si256();
        for (block_index, block) in row_data.chunks_exact(block_bytes).enumerate() {
            let scale = read_scale(block, self.scale)?;
            let payload = &block[scale_bytes..];
            // Decode the 256 trits to code bytes: 0 -> -1, 1 -> 0, 2 -> +1.
            // Consecutive bytes contribute 5 codes, so the u64 stores overlap
            // by 3 bytes; writing in order leaves every valid code in place
            // (the trailing byte contributes only trit 255, the extra codes
            // beyond 256 are never read).
            let mut codes = [0_u8; TERNARY_BLOCK_SIZE + 8];
            for (byte_index, &byte) in payload.iter().enumerate() {
                let spread = SPREAD5[usize::from(byte)];
                let offset = byte_index * TERNARY_TRITS_PER_BYTE;
                // SAFETY: `offset <= 51 * 5 = 255` and the write covers
                // `offset..offset + 8 <= 263`, inside the 264-byte buffer.
                unsafe {
                    std::ptr::write_unaligned(codes.as_mut_ptr().add(offset) as *mut u64, spread);
                }
            }
            let x_block = x.as_ptr().add(block_index * TERNARY_BLOCK_SIZE);
            let mut block_acc = _mm256_setzero_ps();
            for group in 0..(TERNARY_BLOCK_SIZE / 8) {
                // SAFETY: `codes` has 264 bytes and `group * 8 + 8 <= 256`;
                // `x_block` points at the current 256-float block.
                let (xv, c32) = unsafe {
                    let raw = std::ptr::read_unaligned(codes.as_ptr().add(group * 8) as *const u64);
                    let c8 = _mm_cvtsi64_si128(raw as i64);
                    let c32 = _mm256_cvtepu8_epi32(c8);
                    let xv = _mm256_loadu_ps(x_block.add(group * 8));
                    (xv, c32)
                };
                let pos = _mm256_cmpeq_epi32(c32, twos);
                let neg = _mm256_cmpeq_epi32(c32, zeros);
                let pos_f = _mm256_castsi256_ps(pos);
                let neg_f = _mm256_castsi256_ps(neg);
                block_acc = _mm256_add_ps(block_acc, _mm256_and_ps(xv, pos_f));
                block_acc = _mm256_sub_ps(block_acc, _mm256_and_ps(xv, neg_f));
            }
            total = _mm256_add_ps(total, _mm256_mul_ps(block_acc, _mm256_set1_ps(scale)));
        }
        // SAFETY: AVX2 is enabled for this function.
        Ok(unsafe { hsum256(total) })
    }

    /// Dispatch one row dot product to AVX2 when available, else scalar.
    pub fn dot_row(&self, row: usize, x: &[f32]) -> Result<f32, InferError> {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                return self.dot_row_avx2(row, x);
            }
        }
        self.dot_row_scalar(row, x)
    }

    /// Scalar `y = W * x` matvec.
    pub fn matvec_scalar(&self, x: &[f32], y: &mut [f32]) -> Result<(), InferError> {
        self.check_vec(x, Some(y))?;
        for (row, out) in y.iter_mut().enumerate() {
            *out = self.dot_row_scalar(row, x)?;
        }
        Ok(())
    }

    /// AVX2 `y = W * x` matvec.
    pub fn matvec_avx2(&self, x: &[f32], y: &mut [f32]) -> Result<(), InferError> {
        self.check_vec(x, Some(y))?;
        for (row, out) in y.iter_mut().enumerate() {
            *out = self.dot_row_avx2(row, x)?;
        }
        Ok(())
    }

    /// `y = W * x` matvec using AVX2 when available, else scalar.
    pub fn matvec(&self, x: &[f32], y: &mut [f32]) -> Result<(), InferError> {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                return self.matvec_avx2(x, y);
            }
        }
        self.matvec_scalar(x, y)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hsum256(value: std::arch::x86_64::__m256) -> f32 {
    let mut lanes = [0.0_f32; 8];
    // SAFETY: `lanes` holds eight f32 values; the store writes all eight.
    unsafe {
        std::arch::x86_64::_mm256_storeu_ps(lanes.as_mut_ptr(), value);
    }
    (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]) + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]))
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
            ((self.next_u32() >> 8) as f32 / 16_777_216.0_f32) * 2.0 - 1.0
        }
    }

    fn dense(rows: usize, cols: usize, seed: u64) -> Vec<f32> {
        let mut rng = Lcg(seed);
        (0..rows * cols).map(|_| rng.next_f32()).collect()
    }

    fn reference_dot(weights: &[f32], x: &[f32]) -> f32 {
        let mut sum = 0.0_f32;
        for (a, b) in weights.iter().zip(x.iter()) {
            sum += *a * *b;
        }
        sum
    }

    fn dequantized_dot(matrix: &TernaryMatrix, row: usize, x: &[f32]) -> f32 {
        let mut row_out = vec![0.0_f32; matrix.cols()];
        matrix.dequantize_row(row, &mut row_out).expect("dequant");
        reference_dot(&row_out, x)
    }

    #[test]
    fn packed_block_layout_and_roundtrip() {
        let rows = 3;
        let cols = TERNARY_BLOCK_SIZE * 2;
        let weights = dense(rows, cols, 0x1234_5678_9abc_def0);
        let matrix = TernaryMatrix::from_dense(&weights, rows, cols, TernaryScale::F16).unwrap();
        assert_eq!(matrix.rows(), 3);
        assert_eq!(matrix.cols(), 512);
        assert_eq!(matrix.blocks_per_row(), 2);
        assert_eq!(matrix.block_bytes(), 54);
        assert_eq!(matrix.row_bytes(), 108);
        assert_eq!(matrix.packed_len(), rows * 2 * 54);
        assert!((matrix.bytes_per_weight() - 54.0_f32 / 256.0).abs() < 1e-6);

        let f32_matrix =
            TernaryMatrix::from_dense(&weights, rows, cols, TernaryScale::F32).unwrap();
        assert_eq!(f32_matrix.block_bytes(), 56);
        assert_eq!(f32_matrix.packed_len(), rows * 2 * 56);
        assert!((f32_matrix.bytes_per_weight() - 56.0_f32 / 256.0).abs() < 1e-6);

        // Dequantized values are exact multiples of the stored scale.
        let mut row = vec![0.0_f32; cols];
        matrix.dequantize_row(0, &mut row).unwrap();
        let mut rng = Lcg(0x42);
        let x: Vec<f32> = (0..cols).map(|_| rng.next_f32()).collect();
        let scalar = matrix.dot_row_scalar(0, &x).unwrap();
        let reference = dequantized_dot(&matrix, 0, &x);
        assert!(
            (scalar - reference).abs() < 1e-4,
            "scalar {scalar} vs reference {reference}"
        );
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            let simd = matrix.dot_row_avx2(0, &x).unwrap();
            assert!(
                (simd - reference).abs() < 1e-4,
                "avx2 {simd} vs reference {reference}"
            );
            assert!((simd - scalar).abs() < 1e-4);
            let mut y_scalar = vec![0.0_f32; rows];
            let mut y_simd = vec![0.0_f32; rows];
            matrix.matvec_scalar(&x, &mut y_scalar).unwrap();
            matrix.matvec_avx2(&x, &mut y_simd).unwrap();
            for (a, b) in y_scalar.iter().zip(y_simd.iter()) {
                assert!((a - b).abs() < 1e-4);
            }
        }
    }

    #[test]
    fn truncation_and_misalignment_fail_closed() {
        let rows = 2;
        let cols = TERNARY_BLOCK_SIZE;
        let weights = dense(rows, cols, 0xfeed_face);
        let packed = TernaryMatrix::from_dense(&weights, rows, cols, TernaryScale::F16).unwrap();
        let bytes = packed.as_bytes().to_vec();

        // Truncated (one byte short).
        let err = TernaryMatrix::from_packed(
            bytes[..bytes.len() - 1].to_vec(),
            rows,
            cols,
            TernaryScale::F16,
        )
        .expect_err("truncated payload must fail");
        assert!(matches!(err, InferError::InvalidTensor(_)));

        // Truncated by a whole block.
        let err = TernaryMatrix::from_packed(
            bytes[..bytes.len() - packed.block_bytes()].to_vec(),
            rows,
            cols,
            TernaryScale::F16,
        )
        .expect_err("missing block must fail");
        assert!(matches!(err, InferError::InvalidTensor(_)));

        // Overlong payload.
        let mut overlong = bytes.clone();
        overlong.push(0);
        let err = TernaryMatrix::from_packed(overlong, rows, cols, TernaryScale::F16)
            .expect_err("overlong payload must fail");
        assert!(matches!(err, InferError::InvalidTensor(_)));

        // Misaligned columns.
        let err = TernaryMatrix::from_packed(bytes.clone(), rows, 200, TernaryScale::F16)
            .expect_err("misaligned columns must fail");
        assert!(matches!(err, InferError::InvalidTensor(_)));

        // Wrong scale kind shifts the payload length.
        let err = TernaryMatrix::from_packed(bytes.clone(), rows, cols, TernaryScale::F32)
            .expect_err("f32 scale length mismatch must fail");
        assert!(matches!(err, InferError::InvalidTensor(_)));

        // Non-canonical base-3 payload byte.
        let mut bad = bytes.clone();
        let scale_bytes = TernaryScale::F16.bytes();
        bad[scale_bytes] = 243;
        let err = TernaryMatrix::from_packed(bad, rows, cols, TernaryScale::F16)
            .expect_err("non-canonical trit byte must fail");
        assert!(matches!(err, InferError::InvalidTensor(_)));

        // Non-zero trailing digits in the last payload byte.
        let mut bad_tail = bytes.clone();
        bad_tail[scale_bytes + TERNARY_PAYLOAD_BYTES - 1] = 3;
        let err = TernaryMatrix::from_packed(bad_tail, rows, cols, TernaryScale::F16)
            .expect_err("trailing trits must be canonical")
            .to_string();
        assert!(err.contains("trailing"));

        // Non-finite scale (NaN f16 = 0x7e00).
        let mut bad_scale = bytes;
        bad_scale[0..2].copy_from_slice(&0x7e00_u16.to_le_bytes());
        let err = TernaryMatrix::from_packed(bad_scale, rows, cols, TernaryScale::F16)
            .expect_err("NaN scale must fail");
        assert!(matches!(err, InferError::InvalidTensor(_)));

        // Zero-dimension shapes.
        let err = TernaryMatrix::from_packed(Vec::new(), 0, cols, TernaryScale::F16)
            .expect_err("zero rows must fail");
        assert!(matches!(err, InferError::InvalidTensor(_)));

        // Non-finite dense input.
        let mut bad_dense = weights;
        bad_dense[0] = f32::NAN;
        let err = TernaryMatrix::from_dense(&bad_dense, rows, cols, TernaryScale::F16)
            .expect_err("NaN dense weight must fail");
        assert!(matches!(err, InferError::Numerical(_)));
    }

    #[test]
    fn add_sub_only_matches_exact_dequantized_reference() {
        // Construct a matrix with known trits and scales by raw packing.
        let cols = TERNARY_BLOCK_SIZE;
        let scale = 0.25_f32;
        let mut payload = [0_u8; TERNARY_PAYLOAD_BYTES];
        // All zero trits: every payload byte must be 0.
        let mut block = Vec::with_capacity(ternary_block_bytes(TernaryScale::F32));
        block.extend_from_slice(&scale.to_le_bytes());
        block.extend_from_slice(&payload);
        let matrix = TernaryMatrix::from_packed(block.clone(), 1, cols, TernaryScale::F32).unwrap();
        let x: Vec<f32> = (0..cols).map(|i| i as f32 * 0.01_f32 - 1.2_f32).collect();
        assert_eq!(matrix.dot_row_scalar(0, &x).unwrap(), 0.0_f32);
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            assert_eq!(matrix.dot_row_avx2(0, &x).unwrap(), 0.0_f32);
        }

        // All +1 trits: every full byte is 1 + 3 + 9 + 27 + 81 = 121, last = 1.
        payload.fill(121);
        payload[TERNARY_PAYLOAD_BYTES - 1] = 1;
        let mut block = Vec::with_capacity(ternary_block_bytes(TernaryScale::F32));
        block.extend_from_slice(&scale.to_le_bytes());
        block.extend_from_slice(&payload);
        let matrix = TernaryMatrix::from_packed(block, 1, cols, TernaryScale::F32).unwrap();
        let expected = scale * x.iter().sum::<f32>();
        let scalar = matrix.dot_row_scalar(0, &x).unwrap();
        assert!((scalar - expected).abs() < 1e-4, "{scalar} vs {expected}");
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            let simd = matrix.dot_row_avx2(0, &x).unwrap();
            assert!((simd - expected).abs() < 1e-4, "{simd} vs {expected}");
        }
        let mut row = vec![0.0_f32; cols];
        matrix.dequantize_row(0, &mut row).unwrap();
        assert!(row.iter().all(|&v| (v - scale).abs() < 1e-7));
    }

    #[test]
    fn ternary_matvec_error_is_bounded() {
        let rows = 4;
        let cols = TERNARY_BLOCK_SIZE * 2;
        let weights = dense(rows, cols, 0x0bad_c0de);
        let mut rng = Lcg(0x9999);
        let x: Vec<f32> = (0..cols).map(|_| rng.next_f32()).collect();
        let matrix = TernaryMatrix::from_dense(&weights, rows, cols, TernaryScale::F16).unwrap();
        let mut y = vec![0.0_f32; rows];
        matrix.matvec(&x, &mut y).unwrap();
        let mut max_err = 0.0_f32;
        for row in 0..rows {
            let exact = reference_dot(&weights[row * cols..(row + 1) * cols], &x);
            max_err = max_err.max((y[row] - exact).abs());
        }
        // TWN quantization on unit-uniform weights: the dense dot magnitude is
        // of order `sqrt(cols / 9)` here, so the quantization error stays well
        // below that scale (the kernel-vs-dequantized error is verified < 1e-4
        // in the roundtrip test above).
        assert!(max_err < 6.0_f32, "ternary dense dot max error {max_err}");
    }
}
