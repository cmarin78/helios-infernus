//! Read-only, symlink-refusing memory mapping of weight files.
//!
//! Mirrors the confinement contract of `sourcelang/runtime/helios-rt/src/mmap.rs`:
//! the file is opened with `O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK`, must be a
//! regular non-empty file, and is mapped with `PROT_READ` only. The mapping is
//! zero-copy: the bytes seen by the kernels are the pages of the file.

use crate::error::InferError;
use std::ffi::c_void;
use std::fs::{File, OpenOptions};
use std::ptr;

#[cfg(target_os = "linux")]
use std::os::unix::fs::OpenOptionsExt;
#[cfg(target_os = "linux")]
use std::os::unix::io::AsRawFd;

/// `O_NOFOLLOW` on Linux (octal 0400000).
#[cfg(target_os = "linux")]
const O_NOFOLLOW: i32 = 0o400000;
/// `O_CLOEXEC` on Linux (octal 02000000).
#[cfg(target_os = "linux")]
const O_CLOEXEC: i32 = 0o2000000;
/// `O_NONBLOCK` on Linux (octal 04000).
#[cfg(target_os = "linux")]
const O_NONBLOCK: i32 = 0o4000;

#[cfg(target_os = "linux")]
const PROT_READ: i32 = 1;
#[cfg(target_os = "linux")]
const MAP_SHARED: i32 = 1;

#[cfg(target_os = "linux")]
unsafe extern "C" {
    fn mmap(
        addr: *mut c_void,
        length: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: i64,
    ) -> *mut c_void;
    fn munmap(addr: *mut c_void, length: usize) -> i32;
}

/// A read-only memory mapping of a regular file.
///
/// The owner keeps the file descriptor open for as long as the mapping lives.
#[derive(Debug)]
pub struct Mmap {
    ptr: *mut c_void,
    len: usize,
    _file: File,
}

// SAFETY: the mapping is immutable and read-only; sharing it across threads is
// equivalent to sharing an immutable slice.
unsafe impl Send for Mmap {}
unsafe impl Sync for Mmap {}

impl Mmap {
    /// Open `path` with `O_NOFOLLOW` and map it read-only.
    pub fn open(path: &str) -> Result<Self, InferError> {
        #[cfg(not(target_os = "linux"))]
        {
            let _ = path;
            return Err(InferError::Mmap(
                "read-only mmap is implemented for Linux only".to_string(),
            ));
        }

        #[cfg(target_os = "linux")]
        {
            let mut options = OpenOptions::new();
            options.read(true);
            options.custom_flags(O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK);
            let file = options.open(path).map_err(|error| InferError::Io {
                path: path.to_string(),
                message: error.to_string(),
            })?;
            let metadata = file.metadata().map_err(|error| InferError::Io {
                path: path.to_string(),
                message: error.to_string(),
            })?;
            if !metadata.is_file() {
                return Err(InferError::Mmap(format!("`{path}` is not a regular file")));
            }
            let len = usize::try_from(metadata.len())
                .map_err(|_| InferError::Mmap(format!("`{path}` is too large")))?;
            if len == 0 {
                return Err(InferError::Mmap(format!("`{path}` is empty")));
            }
            if len > isize::MAX as usize {
                return Err(InferError::Mmap(format!(
                    "`{path}` is larger than isize::MAX"
                )));
            }
            // SAFETY: the descriptor is valid, the length is non-zero and
            // bounded, the mapping is read-only and shared.
            let address = unsafe {
                mmap(
                    ptr::null_mut(),
                    len,
                    PROT_READ,
                    MAP_SHARED,
                    file.as_raw_fd(),
                    0,
                )
            };
            if address == usize::MAX as *mut c_void || address.is_null() {
                let reason = std::io::Error::last_os_error();
                return Err(InferError::Mmap(format!("cannot map `{path}`: {reason}")));
            }
            Ok(Self {
                ptr: address,
                len,
                _file: file,
            })
        }
    }

    /// The mapped bytes, borrowed for the lifetime of the mapping.
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: the mapping is valid for `len` bytes and immutable for the
        // lifetime of `self`; the slice never outlives `self`.
        unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.len) }
    }

    /// Length of the mapping in bytes.
    pub fn len(&self) -> usize {
        self.len
    }

    /// A mapping always has at least one byte.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Drop for Mmap {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        {
            // SAFETY: `self.ptr` and `self.len` are exactly the values returned
            // by a successful `mmap`; the mapping is unmapped once.
            unsafe {
                let _ = munmap(self.ptr, self.len);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    fn unique_path(tag: &str) -> String {
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        format!(
            "{}/helios-infer-mmap-{}-{}-{}",
            std::env::temp_dir().display(),
            std::process::id(),
            tag,
            n
        )
    }

    #[test]
    fn maps_regular_file_read_only() {
        let path = unique_path("ok");
        std::fs::write(&path, b"GGUF-mmap-payload").expect("write temp file");
        let mapped = Mmap::open(&path).expect("map temp file");
        assert_eq!(mapped.as_slice(), b"GGUF-mmap-payload");
        assert_eq!(mapped.len(), 17);
        assert!(!mapped.is_empty());
        drop(mapped);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn refuses_symlinks() {
        let target = unique_path("target");
        let link = unique_path("link");
        std::fs::write(&target, b"payload").expect("write temp file");
        std::os::unix::fs::symlink(&target, &link).expect("create symlink");
        let err = Mmap::open(&link).expect_err("symlink must be refused");
        assert!(matches!(err, InferError::Io { .. }));
        let _ = std::fs::remove_file(&link);
        let _ = std::fs::remove_file(&target);
    }

    #[test]
    fn refuses_empty_file_and_missing_file() {
        let path = unique_path("empty");
        std::fs::write(&path, b"").expect("write empty file");
        let err = Mmap::open(&path).expect_err("empty file must be refused");
        assert!(matches!(err, InferError::Mmap(_)));
        let _ = std::fs::remove_file(&path);

        let missing = unique_path("missing");
        let err = Mmap::open(&missing).expect_err("missing file must be refused");
        assert!(matches!(err, InferError::Io { .. }));
    }
}
