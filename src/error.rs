//! Structured, fail-closed errors for `helios-infer`.
//!
//! Every fallible step of loading, parsing, tokenizing and inference returns
//! `Result<T, InferError>`. Input bytes never reach a `panic!` / `unwrap()`.

use std::fmt;

/// Error returned by every public operation of the crate.
#[derive(Debug)]
pub enum InferError {
    /// I/O failure while opening or reading a file.
    Io { path: String, message: String },
    /// Memory-mapping failure (refused symlink, empty file, `mmap` error).
    Mmap(String),
    /// The GGUF magic was not `GGUF`.
    BadMagic([u8; 4]),
    /// The GGUF version is not supported (only v3 is accepted).
    UnsupportedVersion(u32),
    /// The input ended before a structure could be read.
    Truncated {
        context: &'static str,
        offset: usize,
        needed: usize,
        available: usize,
    },
    /// Malformed metadata entry or value.
    Metadata(String),
    /// A required metadata key is absent.
    MissingMetadata(String),
    /// A metadata string was not valid UTF-8.
    InvalidUtf8 { context: &'static str },
    /// Arithmetic overflow while computing sizes or offsets.
    Overflow(&'static str),
    /// A tensor's byte range falls outside the file data section.
    TensorOutOfBounds {
        name: String,
        offset: u64,
        size: u64,
        limit: u64,
    },
    /// A tensor uses a GGML quant type the engine does not implement.
    UnsupportedQuantType { name: String, ggml_type: u32 },
    /// A tensor has invalid dimensions, alignment or payload size.
    InvalidTensor(String),
    /// A required tensor is absent from the model.
    MissingTensor(String),
    /// The model architecture is not supported.
    UnsupportedArchitecture(String),
    /// Model hyperparameters or runtime configuration are invalid.
    InvalidConfig(String),
    /// Tokenizer construction or encoding/decoding failed.
    Tokenizer(String),
    /// Invalid CLI argument or API parameter.
    InvalidArgument(String),
    /// Numerical failure (empty logits, non-finite values).
    Numerical(String),
    /// The configured KV arena budget or context ceiling was exceeded.
    KvBudgetExceeded {
        requested_bytes: usize,
        budget_bytes: usize,
        context: &'static str,
    },
    /// The optional Vulkan backend could not be opened or failed a call.
    Vulkan(String),
    /// The Vulkan backend allocation would exceed the configured VRAM budget.
    VramBudgetExceeded {
        requested_bytes: u64,
        budget_bytes: u64,
        context: &'static str,
    },
    /// The in-process work dispatcher failed or was misconfigured.
    Dispatcher(String),
    /// Malformed JSON, HTTP or `stdio` protocol input.
    Protocol(String),
}

impl fmt::Display for InferError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            InferError::Io { path, message } => {
                write!(f, "io error on `{path}`: {message}")
            }
            InferError::Mmap(message) => write!(f, "mmap error: {message}"),
            InferError::BadMagic(magic) => {
                write!(f, "bad GGUF magic: {:02x?}", magic)
            }
            InferError::UnsupportedVersion(version) => {
                write!(f, "unsupported GGUF version {version} (expected 3)")
            }
            InferError::Truncated {
                context,
                offset,
                needed,
                available,
            } => write!(
                f,
                "truncated input while reading {context} at offset {offset}: \
                 needed {needed} bytes, only {available} available"
            ),
            InferError::Metadata(message) => write!(f, "invalid GGUF metadata: {message}"),
            InferError::MissingMetadata(key) => {
                write!(f, "missing GGUF metadata key `{key}`")
            }
            InferError::InvalidUtf8 { context } => {
                write!(f, "invalid UTF-8 in {context}")
            }
            InferError::Overflow(context) => {
                write!(f, "arithmetic overflow while computing {context}")
            }
            InferError::TensorOutOfBounds {
                name,
                offset,
                size,
                limit,
            } => write!(
                f,
                "tensor `{name}` range [{offset}, {offset}+{size}) exceeds data section \
                 limit {limit}"
            ),
            InferError::UnsupportedQuantType { name, ggml_type } => write!(
                f,
                "tensor `{name}` uses unsupported GGML quant type {ggml_type}"
            ),
            InferError::InvalidTensor(message) => {
                write!(f, "invalid tensor: {message}")
            }
            InferError::MissingTensor(name) => write!(f, "missing tensor `{name}`"),
            InferError::UnsupportedArchitecture(arch) => {
                write!(f, "unsupported model architecture `{arch}`")
            }
            InferError::InvalidConfig(message) => {
                write!(f, "invalid model configuration: {message}")
            }
            InferError::Tokenizer(message) => write!(f, "tokenizer error: {message}"),
            InferError::InvalidArgument(message) => {
                write!(f, "invalid argument: {message}")
            }
            InferError::Numerical(message) => write!(f, "numerical error: {message}"),
            InferError::KvBudgetExceeded {
                requested_bytes,
                budget_bytes,
                context,
            } => write!(
                f,
                "KV budget exceeded ({context}): requested {requested_bytes} bytes, \
                 budget {budget_bytes} bytes"
            ),
            InferError::Vulkan(message) => write!(f, "vulkan error: {message}"),
            InferError::VramBudgetExceeded {
                requested_bytes,
                budget_bytes,
                context,
            } => write!(
                f,
                "VRAM budget exceeded ({context}): requested {requested_bytes} bytes, \
                 budget {budget_bytes} bytes"
            ),
            InferError::Dispatcher(message) => write!(f, "dispatcher error: {message}"),
            InferError::Protocol(message) => write!(f, "protocol error: {message}"),
        }
    }
}

impl std::error::Error for InferError {}
