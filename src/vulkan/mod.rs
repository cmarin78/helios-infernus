//! Optional Vulkan compute backend (`dlopen`, zero compile-time C link).
//!
//! The backend is opt-in through [`DeviceMode`] and [`GpuLayers`]; the default
//! [`DeviceMode::Cpu`] path never opens `libvulkan.so.1`. When Vulkan is not
//! available, [`DeviceMode::Auto`] falls back to the CPU path; forcing
//! [`DeviceMode::Vulkan`] answers a controlled [`crate::InferError::Vulkan`].
//! Device allocations are checked against the configured VRAM budget and
//! exceeding it fails closed with [`crate::InferError::VramBudgetExceeded`].

mod kernels;
mod loader;

pub use kernels::{GpuBackend, GpuProgress, DEFAULT_VRAM_BUDGET_BYTES};
pub use loader::{probe_devices, DeviceInfo, DEVICE_ENV};

use crate::error::InferError;

/// Backend selector (`--device cpu|vulkan|auto`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DeviceMode {
    /// Pure CPU path (default); never opens `libvulkan.so.1`.
    #[default]
    Cpu,
    /// Force the Vulkan backend; fail with a controlled error when unavailable.
    Vulkan,
    /// Use Vulkan when available, otherwise fall back to CPU.
    Auto,
}

impl DeviceMode {
    /// Parse `cpu`, `vulkan` or `auto` (case-insensitive).
    pub fn parse(raw: &str) -> Result<Self, InferError> {
        match raw.to_ascii_lowercase().as_str() {
            "cpu" => Ok(Self::Cpu),
            "vulkan" => Ok(Self::Vulkan),
            "auto" => Ok(Self::Auto),
            _ => Err(InferError::InvalidArgument(format!(
                "invalid --device `{raw}` (expected cpu, vulkan or auto)"
            ))),
        }
    }

    /// Canonical lower-case name.
    pub fn name(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Vulkan => "vulkan",
            Self::Auto => "auto",
        }
    }
}

/// Layer offload selector (`--gpu-layers <N|auto>`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GpuLayers {
    /// Offload every transformer layer (and the output projection if supported).
    #[default]
    Auto,
    /// Offload the first `N` transformer layers (`0` keeps the CPU path).
    Count(usize),
}

impl GpuLayers {
    /// Parse `auto` or a non-negative layer count.
    pub fn parse(raw: &str) -> Result<Self, InferError> {
        if raw.eq_ignore_ascii_case("auto") {
            return Ok(Self::Auto);
        }
        raw.parse::<usize>().map(Self::Count).map_err(|_| {
            InferError::InvalidArgument(format!(
                "invalid --gpu-layers `{raw}` (expected a non-negative integer or auto)"
            ))
        })
    }

    /// Resolve to the number of offloaded layers for a model with `n_layers`.
    pub fn resolve(self, n_layers: usize) -> usize {
        match self {
            Self::Auto => n_layers,
            Self::Count(count) => count.min(n_layers),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_mode_parsing_is_strict() {
        assert_eq!(DeviceMode::parse("cpu").expect("cpu"), DeviceMode::Cpu);
        assert_eq!(
            DeviceMode::parse("VULKAN").expect("vulkan"),
            DeviceMode::Vulkan
        );
        assert_eq!(DeviceMode::parse("auto").expect("auto"), DeviceMode::Auto);
        assert!(matches!(
            DeviceMode::parse("cuda"),
            Err(InferError::InvalidArgument(_))
        ));
        assert_eq!(DeviceMode::default(), DeviceMode::Cpu);
    }

    #[test]
    fn gpu_layers_parsing_and_resolution() {
        assert_eq!(GpuLayers::parse("auto").expect("auto"), GpuLayers::Auto);
        assert_eq!(GpuLayers::parse("12").expect("count"), GpuLayers::Count(12));
        assert!(matches!(
            GpuLayers::parse("-1"),
            Err(InferError::InvalidArgument(_))
        ));
        assert_eq!(GpuLayers::Auto.resolve(28), 28);
        assert_eq!(GpuLayers::Count(8).resolve(28), 8);
        assert_eq!(GpuLayers::Count(99).resolve(28), 28);
        assert_eq!(GpuLayers::Count(0).resolve(28), 0);
    }
}
