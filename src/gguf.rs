//! GGUF v3 metadata and tensor-table parser.
//!
//! Parsing is fail-closed: every length, count and offset is bounds-checked
//! before it is used, arithmetic is checked, and malformed input produces an
//! `InferError` instead of a panic or an unbounded allocation.

use crate::error::InferError;
use crate::quant::QuantType;
use std::collections::HashMap;

/// Magic bytes at the start of a GGUF file.
pub const GGUF_MAGIC: &[u8; 4] = b"GGUF";
/// GGUF version supported by this parser.
pub const GGUF_VERSION: u32 = 3;
/// Default alignment of the tensor data section.
pub const DEFAULT_ALIGNMENT: usize = 32;
/// Upper bound on a single metadata array to fail closed on crafted counts.
const MAX_ARRAY_ELEMENTS: usize = 16_777_216;

/// A metadata value stored in the GGUF header.
#[derive(Debug, Clone, PartialEq)]
pub enum GgufValue {
    /// 8-bit unsigned integer.
    U8(u8),
    /// 8-bit signed integer.
    I8(i8),
    /// 16-bit unsigned integer.
    U16(u16),
    /// 16-bit signed integer.
    I16(i16),
    /// 32-bit unsigned integer.
    U32(u32),
    /// 32-bit signed integer.
    I32(i32),
    /// 32-bit float.
    F32(f32),
    /// Boolean.
    Bool(bool),
    /// UTF-8 string.
    String(String),
    /// Homogeneous array.
    Array(Vec<GgufValue>),
    /// 64-bit unsigned integer.
    U64(u64),
    /// 64-bit signed integer.
    I64(i64),
    /// 64-bit float (metadata only; never used in the hot path).
    F64(f64),
}

impl GgufValue {
    /// View this value as a string.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            GgufValue::String(s) => Some(s),
            _ => None,
        }
    }

    /// View this value as an unsigned integer when representable.
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            GgufValue::U8(v) => Some(u64::from(*v)),
            GgufValue::U16(v) => Some(u64::from(*v)),
            GgufValue::U32(v) => Some(u64::from(*v)),
            GgufValue::U64(v) => Some(*v),
            GgufValue::I8(v) => u64::try_from(*v).ok(),
            GgufValue::I16(v) => u64::try_from(*v).ok(),
            GgufValue::I32(v) => u64::try_from(*v).ok(),
            GgufValue::I64(v) => u64::try_from(*v).ok(),
            _ => None,
        }
    }

    /// View this value as an `f32`.
    pub fn as_f32(&self) -> Option<f32> {
        match self {
            GgufValue::F32(v) => Some(*v),
            GgufValue::F64(v) => Some(*v as f32),
            GgufValue::U8(v) => Some(f32::from(*v)),
            GgufValue::U16(v) => Some(f32::from(*v)),
            GgufValue::U32(v) => Some(*v as f32),
            GgufValue::U64(v) => Some(*v as f32),
            GgufValue::I8(v) => Some(f32::from(*v)),
            GgufValue::I16(v) => Some(f32::from(*v)),
            GgufValue::I32(v) => Some(*v as f32),
            GgufValue::I64(v) => Some(*v as f32),
            _ => None,
        }
    }

    /// View this value as a boolean.
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            GgufValue::Bool(v) => Some(*v),
            _ => None,
        }
    }

    /// View this value as an array.
    pub fn as_array(&self) -> Option<&[GgufValue]> {
        match self {
            GgufValue::Array(v) => Some(v),
            _ => None,
        }
    }
}

/// Description of one tensor in the GGUF tensor table.
#[derive(Debug, Clone)]
pub struct TensorInfo {
    /// Tensor name.
    pub name: String,
    /// Raw GGUF dimensions (`dims[0]` is the contiguous dimension).
    pub dims: Vec<u64>,
    /// Raw GGML type id.
    pub ggml_type: u32,
    /// Parsed, supported weight type.
    pub ty: QuantType,
    /// Byte offset relative to the start of the tensor data section.
    pub offset: u64,
    /// Number of matrix rows (`product(dims[1..])`, 1 for vectors).
    pub rows: usize,
    /// Number of matrix columns (`dims[0]`).
    pub cols: usize,
    /// Byte size of the tensor payload.
    pub byte_size: u64,
}

/// Parsed GGUF v3 header, metadata and tensor table.
#[derive(Debug)]
pub struct Gguf {
    /// GGUF format version (always 3).
    pub version: u32,
    /// Number of tensors in the tensor table.
    pub tensor_count: usize,
    /// Metadata key/value pairs.
    pub metadata: HashMap<String, GgufValue>,
    /// Tensor table entries.
    pub tensors: Vec<TensorInfo>,
    /// Absolute file offset where the tensor data section begins.
    pub data_offset: usize,
    /// Alignment used for the tensor data section.
    pub alignment: usize,
    /// Length of the whole input file in bytes.
    pub file_len: usize,
}

impl Gguf {
    /// Parse a GGUF v3 file from a byte slice.
    pub fn parse(buf: &[u8]) -> Result<Self, InferError> {
        let mut reader = Reader::new(buf);

        let magic = reader.take(4, "GGUF magic")?;
        let mut found = [0u8; 4];
        found.copy_from_slice(magic);
        if &found != GGUF_MAGIC {
            return Err(InferError::BadMagic(found));
        }
        let version = reader.u32("GGUF version")?;
        if version != GGUF_VERSION {
            return Err(InferError::UnsupportedVersion(version));
        }
        let tensor_count_raw = reader.u64("tensor count")?;
        let kv_count_raw = reader.u64("metadata count")?;

        let kv_count = check_count(
            kv_count_raw,
            13,
            reader.remaining(),
            reader.pos,
            "metadata entries",
        )?;
        let tensor_count = check_count(
            tensor_count_raw,
            24,
            reader.remaining(),
            reader.pos,
            "tensor infos",
        )?;

        let mut metadata = HashMap::new();
        for _ in 0..kv_count {
            let key = reader.string("metadata key")?;
            let value_type = reader.u32("metadata value type")?;
            let value = reader.value(value_type, 0)?;
            if metadata.insert(key.clone(), value).is_some() {
                return Err(InferError::Metadata(format!(
                    "duplicate metadata key `{key}`"
                )));
            }
        }

        let alignment = match metadata.get("general.alignment") {
            None => DEFAULT_ALIGNMENT,
            Some(value) => {
                let raw = value.as_u64().ok_or_else(|| {
                    InferError::Metadata("general.alignment is not an unsigned integer".to_string())
                })?;
                let alignment =
                    usize::try_from(raw).map_err(|_| InferError::Overflow("general.alignment"))?;
                if alignment == 0 {
                    return Err(InferError::Metadata(
                        "general.alignment must be non-zero".to_string(),
                    ));
                }
                alignment
            }
        };

        let mut tensors = Vec::new();
        tensors
            .try_reserve(tensor_count)
            .map_err(|_| InferError::Metadata("cannot allocate tensor table".to_string()))?;
        for _ in 0..tensor_count {
            tensors.push(parse_tensor_info(&mut reader)?);
        }

        let pos = reader.pos;
        let remainder = pos % alignment;
        let pad = if remainder == 0 {
            0
        } else {
            alignment - remainder
        };
        let data_offset = pos
            .checked_add(pad)
            .ok_or(InferError::Overflow("tensor data offset"))?;
        if data_offset > buf.len() {
            return Err(InferError::Truncated {
                context: "tensor data alignment padding",
                offset: pos,
                needed: pad,
                available: buf.len() - pos,
            });
        }

        let data_len = (buf.len() - data_offset) as u64;
        for tensor in &tensors {
            let end = tensor
                .offset
                .checked_add(tensor.byte_size)
                .ok_or(InferError::Overflow("tensor range"))?;
            if end > data_len {
                return Err(InferError::TensorOutOfBounds {
                    name: tensor.name.clone(),
                    offset: tensor.offset,
                    size: tensor.byte_size,
                    limit: data_len,
                });
            }
        }

        Ok(Self {
            version,
            tensor_count: tensors.len(),
            metadata,
            tensors,
            data_offset,
            alignment,
            file_len: buf.len(),
        })
    }

    /// Look up a metadata value.
    pub fn get(&self, key: &str) -> Option<&GgufValue> {
        self.metadata.get(key)
    }

    /// Look up a string metadata value.
    pub fn get_string(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).and_then(GgufValue::as_str)
    }

    /// Fetch a required unsigned integer metadata key.
    pub fn get_u64(&self, key: &str) -> Result<u64, InferError> {
        let value = self
            .metadata
            .get(key)
            .ok_or_else(|| InferError::MissingMetadata(key.to_string()))?;
        value
            .as_u64()
            .ok_or_else(|| InferError::Metadata(format!("key `{key}` is not an unsigned integer")))
    }

    /// Fetch a required `u32` metadata key.
    pub fn get_u32(&self, key: &str) -> Result<u32, InferError> {
        let value = self.get_u64(key)?;
        u32::try_from(value)
            .map_err(|_| InferError::Metadata(format!("key `{key}` does not fit in u32")))
    }

    /// Fetch a required `f32` metadata key.
    pub fn get_f32(&self, key: &str) -> Result<f32, InferError> {
        let value = self
            .metadata
            .get(key)
            .ok_or_else(|| InferError::MissingMetadata(key.to_string()))?;
        value
            .as_f32()
            .ok_or_else(|| InferError::Metadata(format!("key `{key}` is not numeric")))
    }

    /// Fetch an optional boolean metadata key.
    pub fn get_bool(&self, key: &str) -> Option<bool> {
        self.metadata.get(key).and_then(GgufValue::as_bool)
    }

    /// Fetch an optional string metadata key.
    pub fn get_opt_string(&self, key: &str) -> Option<String> {
        self.metadata
            .get(key)
            .and_then(GgufValue::as_str)
            .map(str::to_owned)
    }

    /// Remove and return a metadata value (used to move tokenizer tables out
    /// of the metadata map without cloning).
    pub fn take_metadata(&mut self, key: &str) -> Option<GgufValue> {
        self.metadata.remove(key)
    }

    /// Look up a tensor by name.
    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }
}

fn parse_tensor_info(reader: &mut Reader<'_>) -> Result<TensorInfo, InferError> {
    let name = reader.string("tensor name")?;
    let ndims = reader.u32("tensor dimension count")?;
    if ndims == 0 || ndims > 8 {
        return Err(InferError::InvalidTensor(format!(
            "tensor `{name}` declares {ndims} dimensions"
        )));
    }
    let mut dims = Vec::with_capacity(ndims as usize);
    for _ in 0..ndims {
        let dim = reader.u64("tensor dimension")?;
        if dim == 0 {
            return Err(InferError::InvalidTensor(format!(
                "tensor `{name}` has a zero dimension"
            )));
        }
        dims.push(dim);
    }
    let ggml_type = reader.u32("tensor type")?;
    let offset = reader.u64("tensor offset")?;

    let ty = QuantType::from_ggml(ggml_type).ok_or_else(|| InferError::UnsupportedQuantType {
        name: name.clone(),
        ggml_type,
    })?;

    let cols_u64 = dims[0];
    let mut rows_u64: u64 = 1;
    for &dim in &dims[1..] {
        rows_u64 = rows_u64
            .checked_mul(dim)
            .ok_or(InferError::Overflow("tensor row count"))?;
    }
    let cols = usize::try_from(cols_u64).map_err(|_| InferError::Overflow("tensor columns"))?;
    let rows = usize::try_from(rows_u64).map_err(|_| InferError::Overflow("tensor rows"))?;
    let row_bytes = ty.row_bytes(cols).ok_or_else(|| {
        InferError::InvalidTensor(format!(
            "tensor `{name}` has {} columns, not aligned to {} block size {}",
            cols,
            ty.name(),
            ty.block_size()
        ))
    })?;
    let byte_size = rows
        .checked_mul(row_bytes)
        .ok_or(InferError::Overflow("tensor byte size"))?;
    let byte_size_u64 =
        u64::try_from(byte_size).map_err(|_| InferError::Overflow("tensor size"))?;

    Ok(TensorInfo {
        name,
        dims,
        ggml_type,
        ty,
        offset,
        rows,
        cols,
        byte_size: byte_size_u64,
    })
}

fn check_count(
    count: u64,
    min_size: usize,
    remaining: usize,
    offset: usize,
    context: &'static str,
) -> Result<usize, InferError> {
    let max = (remaining / min_size) as u64;
    if count > max {
        let needed = count.saturating_mul(min_size as u64).min(usize::MAX as u64) as usize;
        return Err(InferError::Truncated {
            context,
            offset,
            needed,
            available: remaining,
        });
    }
    usize::try_from(count).map_err(|_| InferError::Overflow("entry count"))
}

fn min_value_size(value_type: u32) -> Option<usize> {
    match value_type {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        8 => Some(8),  // string length prefix
        9 => Some(12), // array element type + count
        10..=12 => Some(8),
        _ => None,
    }
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.buf.len() - self.pos
    }

    fn take(&mut self, n: usize, context: &'static str) -> Result<&'a [u8], InferError> {
        let available = self.remaining();
        if n > available {
            return Err(InferError::Truncated {
                context,
                offset: self.pos,
                needed: n,
                available,
            });
        }
        let start = self.pos;
        self.pos += n;
        Ok(&self.buf[start..self.pos])
    }

    fn u8(&mut self, context: &'static str) -> Result<u8, InferError> {
        Ok(self.take(1, context)?[0])
    }

    fn u16(&mut self, context: &'static str) -> Result<u16, InferError> {
        let b = self.take(2, context)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn u32(&mut self, context: &'static str) -> Result<u32, InferError> {
        let b = self.take(4, context)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn u64(&mut self, context: &'static str) -> Result<u64, InferError> {
        let b = self.take(8, context)?;
        let mut arr = [0u8; 8];
        arr.copy_from_slice(b);
        Ok(u64::from_le_bytes(arr))
    }

    fn string(&mut self, context: &'static str) -> Result<String, InferError> {
        let len = self.u64(context)?;
        let available = self.remaining() as u64;
        if len > available {
            return Err(InferError::Truncated {
                context,
                offset: self.pos,
                needed: len.min(usize::MAX as u64) as usize,
                available: self.remaining(),
            });
        }
        let len = len as usize;
        let bytes = self.take(len, context)?;
        let text = std::str::from_utf8(bytes).map_err(|_| InferError::InvalidUtf8 { context })?;
        Ok(text.to_owned())
    }

    fn value(&mut self, value_type: u32, depth: usize) -> Result<GgufValue, InferError> {
        if depth > 8 {
            return Err(InferError::Metadata(
                "metadata arrays nested too deeply".to_string(),
            ));
        }
        let value = match value_type {
            0 => GgufValue::U8(self.u8("metadata u8")?),
            1 => GgufValue::I8(self.u8("metadata i8")? as i8),
            2 => GgufValue::U16(self.u16("metadata u16")?),
            3 => GgufValue::I16(self.u16("metadata i16")? as i16),
            4 => GgufValue::U32(self.u32("metadata u32")?),
            5 => GgufValue::I32(self.u32("metadata i32")? as i32),
            6 => GgufValue::F32(f32::from_bits(self.u32("metadata f32")?)),
            7 => GgufValue::Bool(self.u8("metadata bool")? != 0),
            8 => GgufValue::String(self.string("metadata string")?),
            9 => {
                let element_type = self.u32("array element type")?;
                let count = self.u64("array count")?;
                let min_size = min_value_size(element_type).ok_or_else(|| {
                    InferError::Metadata(format!(
                        "unknown metadata array element type {element_type}"
                    ))
                })?;
                let max_count = (self.remaining() / min_size) as u64;
                if count > max_count {
                    let needed =
                        count.saturating_mul(min_size as u64).min(usize::MAX as u64) as usize;
                    return Err(InferError::Truncated {
                        context: "metadata array elements",
                        offset: self.pos,
                        needed,
                        available: self.remaining(),
                    });
                }
                if count > MAX_ARRAY_ELEMENTS as u64 {
                    return Err(InferError::Metadata(format!(
                        "metadata array count {count} exceeds limit {MAX_ARRAY_ELEMENTS}"
                    )));
                }
                let count = count as usize;
                let mut values = Vec::new();
                values.try_reserve(count).map_err(|_| {
                    InferError::Metadata("cannot allocate metadata array".to_string())
                })?;
                for _ in 0..count {
                    values.push(self.value(element_type, depth + 1)?);
                }
                GgufValue::Array(values)
            }
            10 => GgufValue::U64(self.u64("metadata u64")?),
            11 => GgufValue::I64(self.u64("metadata i64")? as i64),
            12 => GgufValue::F64(f64::from_bits(self.u64("metadata f64")?)),
            other => {
                return Err(InferError::Metadata(format!(
                    "unknown metadata value type {other}"
                )));
            }
        };
        Ok(value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn push_kv_str(buf: &mut Vec<u8>, key: &str, value: &str) {
        push_str(buf, key);
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_str(buf, value);
    }

    fn push_kv_u32(buf: &mut Vec<u8>, key: &str, value: u32) {
        push_str(buf, key);
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&value.to_le_bytes());
    }

    fn push_tensor_info(buf: &mut Vec<u8>, name: &str, dims: &[u64], ggml_type: u32, offset: u64) {
        push_str(buf, name);
        buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for dim in dims {
            buf.extend_from_slice(&dim.to_le_bytes());
        }
        buf.extend_from_slice(&ggml_type.to_le_bytes());
        buf.extend_from_slice(&offset.to_le_bytes());
    }

    fn valid_buffer() -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(GGUF_MAGIC);
        buf.extend_from_slice(&GGUF_VERSION.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes()); // tensor count
        buf.extend_from_slice(&2u64.to_le_bytes()); // kv count
        push_kv_str(&mut buf, "general.architecture", "llama");
        push_kv_u32(&mut buf, "general.alignment", 32);
        push_tensor_info(&mut buf, "test.weight", &[4, 2], 0, 0);
        let pos = buf.len();
        let pad = (32 - pos % 32) % 32;
        buf.extend(std::iter::repeat_n(0u8, pad));
        let data_offset = buf.len();
        for i in 0..8 {
            buf.extend_from_slice(&(i as f32).to_le_bytes());
        }
        let _ = data_offset;
        buf
    }

    #[test]
    fn parses_valid_synthetic_gguf() {
        let buf = valid_buffer();
        let gguf = Gguf::parse(&buf).expect("valid GGUF parses");
        assert_eq!(gguf.version, 3);
        assert_eq!(gguf.tensor_count, 1);
        assert_eq!(gguf.alignment, 32);
        assert_eq!(gguf.get_string("general.architecture"), Some("llama"));
        assert_eq!(gguf.get_u32("general.alignment").expect("alignment"), 32);
        let tensor = gguf.tensor("test.weight").expect("tensor exists");
        assert_eq!(tensor.ty, QuantType::F32);
        assert_eq!(tensor.dims, vec![4, 2]);
        assert_eq!(tensor.rows, 2);
        assert_eq!(tensor.cols, 4);
        assert_eq!(tensor.byte_size, 32);
        assert_eq!(tensor.offset, 0);
        let start = gguf.data_offset + tensor.offset as usize;
        let payload = &buf[start..start + 32];
        let first = f32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]);
        assert_eq!(first, 0.0);
        let second = f32::from_le_bytes([payload[4], payload[5], payload[6], payload[7]]);
        assert_eq!(second, 1.0);
        assert_eq!(buf.len() - gguf.data_offset, 32);
    }

    #[test]
    fn rejects_bad_magic_and_version() {
        let mut buf = valid_buffer();
        buf[0] = b'X';
        let err = Gguf::parse(&buf).expect_err("bad magic must fail");
        assert!(matches!(err, InferError::BadMagic(_)));

        let mut buf = valid_buffer();
        buf[4..8].copy_from_slice(&2u32.to_le_bytes());
        let err = Gguf::parse(&buf).expect_err("version 2 must fail");
        assert!(matches!(err, InferError::UnsupportedVersion(2)));
    }

    #[test]
    fn every_truncated_prefix_fails_closed() {
        let buf = valid_buffer();
        for len in 0..buf.len() {
            let err = Gguf::parse(&buf[..len])
                .err()
                .unwrap_or_else(|| panic!("prefix of {len} bytes unexpectedly parsed"));
            let _ = err.to_string();
        }
    }

    #[test]
    fn rejects_huge_array_count_without_allocating() {
        let mut buf = Vec::new();
        buf.extend_from_slice(GGUF_MAGIC);
        buf.extend_from_slice(&GGUF_VERSION.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        push_str(&mut buf, "evil");
        buf.extend_from_slice(&9u32.to_le_bytes()); // array
        buf.extend_from_slice(&0u32.to_le_bytes()); // element type u8
        buf.extend_from_slice(&u64::MAX.to_le_bytes()); // count
        let err = Gguf::parse(&buf).expect_err("huge array count must fail");
        assert!(matches!(
            err,
            InferError::Truncated { .. } | InferError::Metadata(_)
        ));
    }

    #[test]
    fn rejects_invalid_utf8_metadata() {
        let mut buf = Vec::new();
        buf.extend_from_slice(GGUF_MAGIC);
        buf.extend_from_slice(&GGUF_VERSION.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        push_str(&mut buf, "k");
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&2u64.to_le_bytes());
        buf.extend_from_slice(&[0xff, 0xfe]);
        let err = Gguf::parse(&buf).expect_err("invalid utf8 must fail");
        assert!(matches!(err, InferError::InvalidUtf8 { .. }));
    }

    #[test]
    fn rejects_unsupported_quant_type() {
        let mut buf = Vec::new();
        buf.extend_from_slice(GGUF_MAGIC);
        buf.extend_from_slice(&GGUF_VERSION.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        push_tensor_info(&mut buf, "t", &[4, 1], 77, 0);
        let pos = buf.len();
        buf.extend(std::iter::repeat_n(0u8, (32 - pos % 32) % 32));
        let err = Gguf::parse(&buf).expect_err("unsupported quant must fail");
        assert!(matches!(
            err,
            InferError::UnsupportedQuantType { ggml_type: 77, .. }
        ));
    }

    #[test]
    fn rejects_out_of_bounds_tensor_offset() {
        let mut buf = Vec::new();
        buf.extend_from_slice(GGUF_MAGIC);
        buf.extend_from_slice(&GGUF_VERSION.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        push_tensor_info(&mut buf, "t", &[4, 1], 0, 8);
        let pos = buf.len();
        buf.extend(std::iter::repeat_n(0u8, (32 - pos % 32) % 32));
        buf.extend_from_slice(&[0u8; 16]);
        let err = Gguf::parse(&buf).expect_err("out-of-bounds tensor must fail");
        assert!(matches!(err, InferError::TensorOutOfBounds { .. }));
    }

    #[test]
    fn q6_k_blocks_fail_closed_on_truncation_and_misalignment() {
        let make = |dims: &[u64], payload_len: usize| -> Vec<u8> {
            let mut buf = Vec::new();
            buf.extend_from_slice(GGUF_MAGIC);
            buf.extend_from_slice(&GGUF_VERSION.to_le_bytes());
            buf.extend_from_slice(&1u64.to_le_bytes());
            buf.extend_from_slice(&0u64.to_le_bytes());
            push_tensor_info(&mut buf, "q6k.weight", dims, 14, 0);
            let pos = buf.len();
            buf.extend(std::iter::repeat_n(0u8, (32 - pos % 32) % 32));
            buf.extend(std::iter::repeat_n(0x5a_u8, payload_len));
            buf
        };

        let buf = make(&[256, 2], 420);
        let gguf = Gguf::parse(&buf).expect("valid Q6_K parses");
        let tensor = gguf.tensor("q6k.weight").expect("tensor exists");
        assert_eq!(tensor.ty, QuantType::Q6K);
        assert_eq!(tensor.rows, 2);
        assert_eq!(tensor.cols, 256);
        assert_eq!(tensor.byte_size, 420);

        let misaligned = make(&[250, 1], 210);
        let err = Gguf::parse(&misaligned).expect_err("misaligned Q6_K columns must fail");
        assert!(matches!(err, InferError::InvalidTensor(_)));

        let truncated = make(&[256, 1], 209);
        let err = Gguf::parse(&truncated).expect_err("truncated Q6_K block must fail");
        assert!(matches!(err, InferError::TensorOutOfBounds { .. }));

        let truncated = make(&[256, 2], 419);
        let err = Gguf::parse(&truncated).expect_err("partial Q6_K block must fail");
        assert!(matches!(err, InferError::TensorOutOfBounds { .. }));
    }

    #[test]
    fn rejects_overflowing_dimensions_and_misaligned_columns() {
        let mut buf = Vec::new();
        buf.extend_from_slice(GGUF_MAGIC);
        buf.extend_from_slice(&GGUF_VERSION.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        push_tensor_info(&mut buf, "t", &[u64::MAX, u64::MAX], 0, 0);
        let err = Gguf::parse(&buf).expect_err("overflow must fail");
        assert!(matches!(
            err,
            InferError::Overflow(_) | InferError::InvalidTensor(_)
        ));

        let mut buf = Vec::new();
        buf.extend_from_slice(GGUF_MAGIC);
        buf.extend_from_slice(&GGUF_VERSION.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        push_tensor_info(&mut buf, "t", &[30, 1], 8, 0);
        let err = Gguf::parse(&buf).expect_err("misaligned Q8_0 must fail");
        assert!(matches!(err, InferError::InvalidTensor(_)));
    }
}
