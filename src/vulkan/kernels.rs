//! Vulkan compute kernels and persistent device resources for `helios-infer`.
//!
//! The backend keeps the offloaded layers' weights resident in device-local
//! memory, executes the quantized matvec, RMSNorm, RoPE, SwiGLU and causal
//! attention kernels on the GPU and mirrors the KV vectors of each generated
//! token into the CPU [`KvArena`] so the Phase 2 prefix cache keeps working
//! unchanged. The GPU KV cache is indexed by the same physical page ids as the
//! arena, so a prefix hit requires no KV copies.
//!
//! Every device allocation is checked against the configured VRAM budget before
//! any memory is reserved; exceeding it returns
//! [`InferError::VramBudgetExceeded`] and the driver is never asked for memory
//! past the ceiling.

use crate::error::InferError;
use crate::kv_arena::KvArena;
use crate::model::{
    BatchScratch, ForwardScratch, LayerWeights, Model, ModelConfig, TensorRef, MAX_BATCH_TOKENS,
};
use crate::quant::{
    f16_to_f32, QuantType, Q4_K_BLOCK_SIZE, Q4_K_TYPE_SIZE, Q6_K_BLOCK_SIZE, Q6_K_TYPE_SIZE,
};
use crate::vulkan::loader::{self, *};
use std::ffi::c_void;
use std::ptr;

/// Default soft VRAM ceiling: `14.5 GiB` (leaves ~1.5 GiB headroom on a 16 GB
/// RTX 4060 Ti, whose driver reports 16380 MiB).
pub const DEFAULT_VRAM_BUDGET_BYTES: u64 = 14_500 * 1024 * 1024;

/// Number of storage-buffer bindings in the shared descriptor set layout.
const NUM_BINDINGS: usize = 8;
/// Number of storage-buffer bindings in the dedicated layout used by the
/// fused QKV+RoPE kernels (15 live buffers plus the Q/K/V uvec4 meta views).
const FUSED_BINDINGS: usize = 18;
/// Push-constant range in the shared pipeline layout (the widest shader uses
/// 32 bytes; 64 bytes leaves headroom).
const PUSH_CONSTANT_BYTES: u32 = 64;
/// Persistent staging buffer used for device uploads.
const STAGING_BYTES: usize = 16 * 1024 * 1024;
/// Device bytes per `Q4_K` super-block: the GGUF block (`144` bytes) is
/// de-interleaved into a `128`-byte `qs` plane and a `16`-byte meta plane
/// (`f16 d`/`dmin` + the 12 packed scale bytes), so every fetched 32-byte
/// sector is fully consumed and the device footprint equals the GGUF footprint.
const Q4_K_DEVICE_BLOCK_SIZE: usize = 144;
/// Device bytes of the `qs` payload of one `Q4_K` super-block.
const Q4_K_QS_BYTES: usize = 128;
/// Device bytes of the meta plane entry of one `Q4_K` super-block.
const Q4_K_META_BYTES: usize = 16;
/// Word-aligned device stride of one repacked `Q6_K` super-block (`210 -> 212`).
const Q6_K_DEVICE_BLOCK_SIZE: usize = 212;
/// `VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC` (used by the batched per-token
/// descriptors so slot offsets ride on `vkCmdBindDescriptorSets`).
const VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC: u32 = 9;
/// Per-token slot alignment for batched activation buffers. Vulkan caps
/// `minStorageBufferOffsetAlignment` at 256 bytes, so aligning slots to 256
/// keeps every dynamic descriptor offset valid on every device.
const BATCH_SLOT_ALIGNMENT: usize = 256;

fn align_slot_bytes(bytes: usize) -> usize {
    let mask = BATCH_SLOT_ALIGNMENT - 1;
    bytes.saturating_add(mask) & !mask
}

/// Raw device-local or host-visible buffer with its bound allocation.
struct BufferGuard {
    api: &'static VulkanApi,
    device: Device,
    raw: Buffer,
    memory: DeviceMemory,
    size: u64,
    mapped: *mut u8,
    memory_size: u64,
}

impl BufferGuard {
    fn create(
        device: &DeviceGuard,
        size: u64,
        host_visible: bool,
        usage: u32,
        what: &str,
    ) -> Result<Self, InferError> {
        if size == 0 {
            return Err(InferError::Vulkan(format!(
                "Vulkan: the {what} buffer of size zero"
            )));
        }
        let create = loader::VkBufferCreateInfo {
            s_type: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            size,
            usage,
            sharing_mode: VK_SHARING_MODE_EXCLUSIVE,
            queue_family_index_count: 0,
            p_queue_family_indices: ptr::null(),
        };
        let mut raw: Buffer = ptr::null_mut();
        // SAFETY: the create info is live and the output handle is valid.
        let result =
            unsafe { (device.api.create_buffer)(device.raw, &create, ptr::null(), &mut raw) };
        if result != VK_SUCCESS {
            return Err(InferError::Vulkan(format!(
                "Vulkan: vkCreateBuffer failed for the {what} buffer with VkResult {result}"
            )));
        }
        if raw.is_null() {
            return Err(InferError::Vulkan(format!(
                "Vulkan: vkCreateBuffer answered no {what} buffer"
            )));
        }
        let mut guard = Self {
            api: device.api,
            device: device.raw,
            raw,
            memory: ptr::null_mut(),
            size,
            mapped: ptr::null_mut(),
            memory_size: 0,
        };
        let mut requirements = loader::VkMemoryRequirements {
            size: 0,
            alignment: 0,
            memory_type_bits: 0,
        };
        // SAFETY: the buffer is live and the requirements pointer is valid.
        unsafe {
            (guard.api.get_buffer_memory_requirements)(guard.device, guard.raw, &mut requirements)
        };
        let type_index = choose_memory_type(device, requirements.memory_type_bits, host_visible)
            .ok_or_else(|| {
                InferError::Vulkan(format!(
                    "Vulkan: no compatible memory type for the {what} buffer (bits {:#x})",
                    requirements.memory_type_bits
                ))
            })?;
        let allocate = loader::VkMemoryAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            p_next: ptr::null(),
            allocation_size: requirements.size,
            memory_type_index: type_index,
        };
        let mut memory: DeviceMemory = ptr::null_mut();
        // SAFETY: the device is live and the allocate info is valid.
        let result = unsafe {
            (guard.api.allocate_memory)(guard.device, &allocate, ptr::null(), &mut memory)
        };
        if result != VK_SUCCESS {
            if result == VK_ERROR_OUT_OF_DEVICE_MEMORY {
                return Err(InferError::VramBudgetExceeded {
                    requested_bytes: requirements.size,
                    budget_bytes: device.total_device_local_bytes,
                    context: "Vulkan vkAllocateMemory failed with out-of-device-memory",
                });
            }
            return Err(InferError::Vulkan(format!(
                "Vulkan: vkAllocateMemory failed for the {what} buffer with VkResult {result}"
            )));
        }
        if memory.is_null() {
            return Err(InferError::Vulkan(format!(
                "Vulkan: vkAllocateMemory answered no memory for the {what} buffer"
            )));
        }
        guard.memory = memory;
        guard.memory_size = requirements.size;
        // SAFETY: the buffer, memory and device belong to the guard.
        let result = unsafe { (guard.api.bind_buffer_memory)(guard.device, guard.raw, memory, 0) };
        if result != VK_SUCCESS {
            return Err(InferError::Vulkan(format!(
                "Vulkan: vkBindBufferMemory failed for the {what} buffer with VkResult {result}"
            )));
        }
        if host_visible {
            let mut pointer: *mut c_void = ptr::null_mut();
            // SAFETY: the memory is live and the pointer output is valid.
            let result = unsafe {
                (guard.api.map_memory)(
                    guard.device,
                    guard.memory,
                    0,
                    guard.memory_size,
                    0,
                    &mut pointer,
                )
            };
            if result != VK_SUCCESS {
                return Err(InferError::Vulkan(format!(
                    "Vulkan: vkMapMemory failed for the {what} buffer with VkResult {result}"
                )));
            }
            if pointer.is_null() {
                return Err(InferError::Vulkan(format!(
                    "Vulkan: vkMapMemory answered no pointer for the {what} buffer"
                )));
            }
            guard.mapped = pointer as *mut u8;
        }
        Ok(guard)
    }

    fn write_bytes(&self, offset: usize, source: &[u8]) -> Result<(), InferError> {
        if self.mapped.is_null() {
            return Err(InferError::Vulkan(
                "Vulkan: write to a buffer that is not host-visible".to_string(),
            ));
        }
        let end = offset
            .checked_add(source.len())
            .ok_or(InferError::Overflow("Vulkan buffer write"))?;
        if end as u64 > self.size {
            return Err(InferError::Vulkan(format!(
                "Vulkan: buffer write of {} bytes at offset {offset} exceeds {} bytes",
                source.len(),
                self.size
            )));
        }
        if !source.is_empty() {
            // SAFETY: the range was bounds-checked against the mapped
            // allocation and the GPU is idle while the host writes.
            unsafe {
                ptr::copy_nonoverlapping(source.as_ptr(), self.mapped.add(offset), source.len());
            }
        }
        Ok(())
    }

    fn mapped_ptr(&self) -> Result<*mut u8, InferError> {
        if self.mapped.is_null() {
            return Err(InferError::Vulkan(
                "Vulkan: buffer is not host-visible".to_string(),
            ));
        }
        Ok(self.mapped)
    }

    /// Read a mapped `f32` range after the queue fence has completed.
    fn mapped_f32(&self, offset_elems: usize, len: usize) -> Result<&[f32], InferError> {
        if self.mapped.is_null() {
            return Err(InferError::Vulkan(
                "Vulkan: buffer is not host-visible".to_string(),
            ));
        }
        let start = offset_elems
            .checked_mul(4)
            .ok_or(InferError::Overflow("Vulkan mapped read offset"))?;
        let bytes = len
            .checked_mul(4)
            .ok_or(InferError::Overflow("Vulkan mapped read length"))?;
        let end = start
            .checked_add(bytes)
            .ok_or(InferError::Overflow("Vulkan mapped read end"))?;
        if end as u64 > self.size {
            return Err(InferError::Vulkan(format!(
                "Vulkan: mapped read [{start}, {end}) exceeds {} bytes",
                self.size
            )));
        }
        // SAFETY: the pointer is page-aligned, the range is 4-byte aligned
        // and bounds-checked, and the GPU has completed the submission (the
        // caller only reads after a fence wait).
        Ok(unsafe { std::slice::from_raw_parts(self.mapped.add(start) as *const f32, len) })
    }
}

impl Drop for BufferGuard {
    fn drop(&mut self) {
        if !self.mapped.is_null() {
            // SAFETY: the mapping was created by this guard.
            unsafe { (self.api.unmap_memory)(self.device, self.memory) };
        }
        if !self.raw.is_null() {
            // SAFETY: the buffer belongs to this guard.
            unsafe { (self.api.destroy_buffer)(self.device, self.raw, ptr::null()) };
        }
        if !self.memory.is_null() {
            // SAFETY: the memory belongs to this guard.
            unsafe { (self.api.free_memory)(self.device, self.memory, ptr::null()) };
        }
    }
}

fn choose_memory_type(device: &DeviceGuard, type_bits: u32, host_visible: bool) -> Option<u32> {
    let host_required = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    if host_visible {
        let mut best: Option<(u8, u32)> = None;
        for (index, &flags) in device.memory_types.iter().enumerate().take(32) {
            if type_bits & (1u32 << index) == 0 {
                continue;
            }
            if flags & host_required != host_required {
                continue;
            }
            let score = if flags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT != 0 {
                3
            } else if flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT != 0 {
                2
            } else {
                1
            };
            if best.is_none_or(|(current, _)| score > current) {
                best = Some((score, index as u32));
            }
        }
        return best.map(|(_, index)| index);
    }
    for (index, &flags) in device.memory_types.iter().enumerate().take(32) {
        if type_bits & (1u32 << index) != 0 && flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT != 0 {
            return Some(index as u32);
        }
    }
    None
}

/// RAII guard of a `VkShaderModule`.
struct ShaderModuleGuard {
    api: &'static VulkanApi,
    device: Device,
    raw: ShaderModule,
}

impl ShaderModuleGuard {
    fn create(device: &DeviceGuard, bytes: &[u8]) -> Result<Self, InferError> {
        if bytes.is_empty() || !bytes.len().is_multiple_of(4) {
            return Err(InferError::Vulkan(
                "Vulkan: SPIR-V byte length is not a positive multiple of 4".to_string(),
            ));
        }
        let words: Vec<u32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| u32::from_le_bytes(*chunk))
            .collect();
        let create = loader::VkShaderModuleCreateInfo {
            s_type: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            code_size: bytes.len(),
            p_code: words.as_ptr(),
        };
        let mut raw: ShaderModule = ptr::null_mut();
        // SAFETY: the SPIR-V words are live for the call and the output handle
        // is valid.
        let result = unsafe {
            (device.api.create_shader_module)(device.raw, &create, ptr::null(), &mut raw)
        };
        if result != VK_SUCCESS {
            return Err(InferError::Vulkan(format!(
                "Vulkan: vkCreateShaderModule failed with VkResult {result}"
            )));
        }
        if raw.is_null() {
            return Err(InferError::Vulkan(
                "Vulkan: vkCreateShaderModule answered no module".to_string(),
            ));
        }
        Ok(Self {
            api: device.api,
            device: device.raw,
            raw,
        })
    }
}

impl Drop for ShaderModuleGuard {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: the module belongs to this guard.
            unsafe { (self.api.destroy_shader_module)(self.device, self.raw, ptr::null()) };
        }
    }
}

struct DescriptorSetLayoutGuard {
    api: &'static VulkanApi,
    device: Device,
    raw: DescriptorSetLayout,
}

impl DescriptorSetLayoutGuard {
    fn create(device: &DeviceGuard) -> Result<Self, InferError> {
        Self::create_with_bindings(device, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NUM_BINDINGS)
    }

    fn create_dynamic(device: &DeviceGuard) -> Result<Self, InferError> {
        Self::create_with_bindings(
            device,
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC,
            NUM_BINDINGS,
        )
    }

    fn create_fused(device: &DeviceGuard) -> Result<Self, InferError> {
        Self::create_with_bindings(device, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, FUSED_BINDINGS)
    }

    fn create_with_bindings(
        device: &DeviceGuard,
        descriptor_type: u32,
        binding_count: usize,
    ) -> Result<Self, InferError> {
        let bindings: Vec<loader::VkDescriptorSetLayoutBinding> = (0..binding_count)
            .map(|binding| loader::VkDescriptorSetLayoutBinding {
                binding: binding as u32,
                descriptor_type,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: ptr::null(),
            })
            .collect();
        let create = loader::VkDescriptorSetLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            binding_count: binding_count as u32,
            p_bindings: bindings.as_ptr(),
        };
        let mut raw: DescriptorSetLayout = ptr::null_mut();
        // SAFETY: the bindings and create info are live for the call.
        let result = unsafe {
            (device.api.create_descriptor_set_layout)(device.raw, &create, ptr::null(), &mut raw)
        };
        if result != VK_SUCCESS {
            return Err(InferError::Vulkan(format!(
                "Vulkan: vkCreateDescriptorSetLayout failed with VkResult {result}"
            )));
        }
        if raw.is_null() {
            return Err(InferError::Vulkan(
                "Vulkan: vkCreateDescriptorSetLayout answered no layout".to_string(),
            ));
        }
        Ok(Self {
            api: device.api,
            device: device.raw,
            raw,
        })
    }
}

impl Drop for DescriptorSetLayoutGuard {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: the layout belongs to this guard.
            unsafe { (self.api.destroy_descriptor_set_layout)(self.device, self.raw, ptr::null()) };
        }
    }
}

struct PipelineLayoutGuard {
    api: &'static VulkanApi,
    device: Device,
    raw: PipelineLayout,
}

impl PipelineLayoutGuard {
    fn create(device: &DeviceGuard, set_layout: DescriptorSetLayout) -> Result<Self, InferError> {
        let set_layouts = [set_layout];
        let range = loader::VkPushConstantRange {
            stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
            offset: 0,
            size: PUSH_CONSTANT_BYTES,
        };
        let create = loader::VkPipelineLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            set_layout_count: 1,
            p_set_layouts: set_layouts.as_ptr(),
            push_constant_range_count: 1,
            p_push_constant_ranges: &range,
        };
        let mut raw: PipelineLayout = ptr::null_mut();
        // SAFETY: the create info, layout and range are live for the call.
        let result = unsafe {
            (device.api.create_pipeline_layout)(device.raw, &create, ptr::null(), &mut raw)
        };
        if result != VK_SUCCESS {
            return Err(InferError::Vulkan(format!(
                "Vulkan: vkCreatePipelineLayout failed with VkResult {result}"
            )));
        }
        if raw.is_null() {
            return Err(InferError::Vulkan(
                "Vulkan: vkCreatePipelineLayout answered no layout".to_string(),
            ));
        }
        Ok(Self {
            api: device.api,
            device: device.raw,
            raw,
        })
    }
}

impl Drop for PipelineLayoutGuard {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: the layout belongs to this guard.
            unsafe { (self.api.destroy_pipeline_layout)(self.device, self.raw, ptr::null()) };
        }
    }
}

struct PipelineGuard {
    api: &'static VulkanApi,
    device: Device,
    raw: Pipeline,
}

impl PipelineGuard {
    fn create(
        device: &DeviceGuard,
        layout: PipelineLayout,
        module: ShaderModule,
    ) -> Result<Self, InferError> {
        Self::create_specialized(device, layout, module, &[])
    }

    fn create_specialized(
        device: &DeviceGuard,
        layout: PipelineLayout,
        module: ShaderModule,
        constants: &[(u32, u32)],
    ) -> Result<Self, InferError> {
        let entries: Vec<loader::VkSpecializationMapEntry> = constants
            .iter()
            .enumerate()
            .map(
                |(index, &(constant_id, _))| loader::VkSpecializationMapEntry {
                    constant_id,
                    offset: (index * 4) as u32,
                    size: 4,
                },
            )
            .collect();
        let values: Vec<u32> = constants.iter().map(|&(_, value)| value).collect();
        let spec = loader::VkSpecializationInfo {
            map_entry_count: entries.len() as u32,
            p_map_entries: entries.as_ptr(),
            data_size: values.len() * 4,
            p_data: values.as_ptr() as *const c_void,
        };
        let spec_ptr = if constants.is_empty() {
            ptr::null()
        } else {
            &spec as *const loader::VkSpecializationInfo as *const c_void
        };
        let entry_point = b"main\0";
        let stage = loader::VkPipelineShaderStageCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            stage: VK_SHADER_STAGE_COMPUTE_BIT,
            module,
            p_name: entry_point.as_ptr() as *const std::ffi::c_char,
            p_specialization_info: spec_ptr,
        };
        let create = loader::VkComputePipelineCreateInfo {
            s_type: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            stage,
            layout,
            base_pipeline_handle: ptr::null_mut(),
            base_pipeline_index: -1,
        };
        let mut raw: Pipeline = ptr::null_mut();
        // SAFETY: the create info, stage, specialization entries and data are
        // live for the call.
        let result = unsafe {
            (device.api.create_compute_pipelines)(
                device.raw,
                ptr::null_mut(),
                1,
                &create,
                ptr::null(),
                &mut raw,
            )
        };
        if result != VK_SUCCESS {
            return Err(InferError::Vulkan(format!(
                "Vulkan: vkCreateComputePipelines failed with VkResult {result}"
            )));
        }
        if raw.is_null() {
            return Err(InferError::Vulkan(
                "Vulkan: vkCreateComputePipelines answered no pipeline".to_string(),
            ));
        }
        Ok(Self {
            api: device.api,
            device: device.raw,
            raw,
        })
    }
}

impl Drop for PipelineGuard {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: the pipeline belongs to this guard.
            unsafe { (self.api.destroy_pipeline)(self.device, self.raw, ptr::null()) };
        }
    }
}

struct DescriptorPoolGuard {
    api: &'static VulkanApi,
    device: Device,
    raw: DescriptorPool,
}

impl DescriptorPoolGuard {
    fn create(
        device: &DeviceGuard,
        static_sets: u32,
        dynamic_sets: u32,
    ) -> Result<Self, InferError> {
        let mut sizes = Vec::with_capacity(2);
        if static_sets > 0 {
            sizes.push(loader::VkDescriptorPoolSize {
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: static_sets
                    .checked_mul(FUSED_BINDINGS as u32)
                    .ok_or(InferError::Overflow("Vulkan descriptor pool size"))?,
            });
        }
        if dynamic_sets > 0 {
            sizes.push(loader::VkDescriptorPoolSize {
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC,
                descriptor_count: dynamic_sets
                    .checked_mul(NUM_BINDINGS as u32)
                    .ok_or(InferError::Overflow("Vulkan descriptor pool size"))?,
            });
        }
        let max_sets = static_sets
            .checked_add(dynamic_sets)
            .ok_or(InferError::Overflow("Vulkan descriptor pool sets"))?;
        let create = loader::VkDescriptorPoolCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            max_sets,
            pool_size_count: sizes.len() as u32,
            p_pool_sizes: sizes.as_ptr(),
        };
        let mut raw: DescriptorPool = ptr::null_mut();
        // SAFETY: the create info and size are live for the call.
        let result = unsafe {
            (device.api.create_descriptor_pool)(device.raw, &create, ptr::null(), &mut raw)
        };
        if result != VK_SUCCESS {
            return Err(InferError::Vulkan(format!(
                "Vulkan: vkCreateDescriptorPool failed with VkResult {result}"
            )));
        }
        if raw.is_null() {
            return Err(InferError::Vulkan(
                "Vulkan: vkCreateDescriptorPool answered no pool".to_string(),
            ));
        }
        Ok(Self {
            api: device.api,
            device: device.raw,
            raw,
        })
    }
}

impl Drop for DescriptorPoolGuard {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: the pool owns its sets and no command buffer is pending.
            unsafe { (self.api.destroy_descriptor_pool)(self.device, self.raw, ptr::null()) };
        }
    }
}

struct CommandPoolGuard {
    api: &'static VulkanApi,
    device: Device,
    raw: CommandPool,
}

impl CommandPoolGuard {
    fn create(device: &DeviceGuard) -> Result<Self, InferError> {
        let create = loader::VkCommandPoolCreateInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            queue_family_index: device.queue_family,
        };
        let mut raw: CommandPool = ptr::null_mut();
        // SAFETY: the create info is live and the output handle is valid.
        let result =
            unsafe { (device.api.create_command_pool)(device.raw, &create, ptr::null(), &mut raw) };
        if result != VK_SUCCESS {
            return Err(InferError::Vulkan(format!(
                "Vulkan: vkCreateCommandPool failed with VkResult {result}"
            )));
        }
        if raw.is_null() {
            return Err(InferError::Vulkan(
                "Vulkan: vkCreateCommandPool answered no pool".to_string(),
            ));
        }
        Ok(Self {
            api: device.api,
            device: device.raw,
            raw,
        })
    }
}

impl Drop for CommandPoolGuard {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: the pool belongs to this guard and the fence was waited.
            unsafe { (self.api.destroy_command_pool)(self.device, self.raw, ptr::null()) };
        }
    }
}

struct FenceGuard {
    api: &'static VulkanApi,
    device: Device,
    raw: Fence,
}

impl FenceGuard {
    fn create(device: &DeviceGuard) -> Result<Self, InferError> {
        let create = loader::VkFenceCreateInfo {
            s_type: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
            p_next: ptr::null(),
            flags: VK_FENCE_CREATE_SIGNALED_BIT,
        };
        let mut raw: Fence = ptr::null_mut();
        // SAFETY: the create info is live and the output handle is valid.
        let result =
            unsafe { (device.api.create_fence)(device.raw, &create, ptr::null(), &mut raw) };
        if result != VK_SUCCESS {
            return Err(InferError::Vulkan(format!(
                "Vulkan: vkCreateFence failed with VkResult {result}"
            )));
        }
        if raw.is_null() {
            return Err(InferError::Vulkan(
                "Vulkan: vkCreateFence answered no fence".to_string(),
            ));
        }
        Ok(Self {
            api: device.api,
            device: device.raw,
            raw,
        })
    }
}

impl Drop for FenceGuard {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: the fence belongs to this guard and the queue is idle.
            unsafe { (self.api.destroy_fence)(self.device, self.raw, ptr::null()) };
        }
    }
}

/// Device, instance, queue, fence, command buffer and staging buffer shared by
/// every Vulkan resource of one engine.
pub(crate) struct VulkanContext {
    pub api: &'static VulkanApi,
    #[allow(dead_code)]
    command_pool: CommandPoolGuard,
    command_buffer: CommandBuffer,
    fence: FenceGuard,
    staging: BufferGuard,
    device: DeviceGuard,
    #[allow(dead_code)]
    instance: InstanceGuard,
    pub info: DeviceInfo,
    pub staging_size: usize,
    /// Number of compute barriers recorded since the last reset.
    barrier_counter: std::cell::Cell<u64>,
}

impl VulkanContext {
    pub(crate) fn open(selector: Option<&str>, staging_bytes: usize) -> Result<Self, InferError> {
        let api = loader::api()?;
        let (instance, device, info) = loader::open_device(selector)?;
        let command_pool = CommandPoolGuard::create(&device)?;
        let allocate = loader::VkCommandBufferAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            p_next: ptr::null(),
            command_pool: command_pool.raw,
            level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            command_buffer_count: 1,
        };
        let mut command_buffer: CommandBuffer = ptr::null_mut();
        // SAFETY: the pool is live and the output handle is valid.
        let result =
            unsafe { (api.allocate_command_buffers)(device.raw, &allocate, &mut command_buffer) };
        if result != VK_SUCCESS {
            return Err(InferError::Vulkan(format!(
                "Vulkan: vkAllocateCommandBuffers failed with VkResult {result}"
            )));
        }
        if command_buffer.is_null() {
            return Err(InferError::Vulkan(
                "Vulkan: vkAllocateCommandBuffers answered no buffer".to_string(),
            ));
        }
        let fence = FenceGuard::create(&device)?;
        let staging = BufferGuard::create(
            &device,
            staging_bytes as u64,
            true,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            "staging",
        )?;
        Ok(Self {
            api,
            command_pool,
            command_buffer,
            fence,
            staging,
            device,
            instance,
            info,
            staging_size: staging_bytes,
            barrier_counter: std::cell::Cell::new(0),
        })
    }

    fn reset_barrier_count(&self) {
        self.barrier_counter.set(0);
    }

    fn barrier_count(&self) -> u64 {
        self.barrier_counter.get()
    }

    fn begin_command(&self) -> Result<(), InferError> {
        let begin = loader::VkCommandBufferBeginInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            p_next: ptr::null(),
            flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            p_inheritance_info: ptr::null(),
        };
        // SAFETY: the command buffer is idle (the previous fence completed).
        let result = unsafe { (self.api.begin_command_buffer)(self.command_buffer, &begin) };
        if result != VK_SUCCESS {
            return Err(InferError::Vulkan(format!(
                "Vulkan: vkBeginCommandBuffer failed with VkResult {result}"
            )));
        }
        Ok(())
    }

    fn end_record(&self) -> Result<(), InferError> {
        // SAFETY: the command buffer was begun by begin_command.
        let result = unsafe { (self.api.end_command_buffer)(self.command_buffer) };
        if result != VK_SUCCESS {
            return Err(InferError::Vulkan(format!(
                "Vulkan: vkEndCommandBuffer failed with VkResult {result}"
            )));
        }
        Ok(())
    }

    fn submit_wait_recorded(&self) -> Result<(), InferError> {
        let fence_raw = self.fence.raw;
        // SAFETY: the previous wait completed, so the fence is safe to reset.
        let result = unsafe { (self.api.reset_fences)(self.device.raw, 1, &fence_raw) };
        if result != VK_SUCCESS {
            return Err(InferError::Vulkan(format!(
                "Vulkan: vkResetFences failed with VkResult {result}"
            )));
        }
        let command_buffers = [self.command_buffer];
        let submit = loader::VkSubmitInfo {
            s_type: VK_STRUCTURE_TYPE_SUBMIT_INFO,
            p_next: ptr::null(),
            wait_semaphore_count: 0,
            p_wait_semaphores: ptr::null(),
            p_wait_dst_stage_mask: ptr::null(),
            command_buffer_count: 1,
            p_command_buffers: command_buffers.as_ptr(),
            signal_semaphore_count: 0,
            p_signal_semaphores: ptr::null(),
        };
        // SAFETY: the queue is live and the fence is reset.
        let result = unsafe { (self.api.queue_submit)(self.device.queue, 1, &submit, fence_raw) };
        if result != VK_SUCCESS {
            return Err(InferError::Vulkan(format!(
                "Vulkan: vkQueueSubmit failed with VkResult {result}"
            )));
        }
        // SAFETY: the fence was submitted by this call; wait until completion.
        let result = unsafe {
            (self.api.wait_for_fences)(self.device.raw, 1, &fence_raw, VK_TRUE, u64::MAX)
        };
        if result != VK_SUCCESS {
            return Err(InferError::Vulkan(format!(
                "Vulkan: vkWaitForFences failed with VkResult {result}"
            )));
        }
        Ok(())
    }

    fn end_submit_wait(&self) -> Result<(), InferError> {
        self.end_record()?;
        self.submit_wait_recorded()
    }

    fn pipeline_barrier_compute(&self) -> Result<(), InferError> {
        self.barrier_counter
            .set(self.barrier_counter.get().saturating_add(1));
        let barrier = loader::VkMemoryBarrier {
            s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            p_next: ptr::null(),
            src_access_mask: VK_ACCESS_SHADER_WRITE_BIT,
            dst_access_mask: VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        };
        // SAFETY: the command buffer is recording and the barrier is live.
        unsafe {
            (self.api.cmd_pipeline_barrier)(
                self.command_buffer,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0,
                1,
                &barrier,
                0,
                ptr::null(),
                0,
                ptr::null(),
            );
        }
        Ok(())
    }

    #[allow(dead_code)]
    fn pipeline_barrier_host(&self) -> Result<(), InferError> {
        let barrier = loader::VkMemoryBarrier {
            s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            p_next: ptr::null(),
            src_access_mask: VK_ACCESS_SHADER_WRITE_BIT,
            dst_access_mask: VK_ACCESS_HOST_READ_BIT,
        };
        // SAFETY: the command buffer is recording and the barrier is live.
        unsafe {
            (self.api.cmd_pipeline_barrier)(
                self.command_buffer,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_HOST_BIT,
                0,
                1,
                &barrier,
                0,
                ptr::null(),
                0,
                ptr::null(),
            );
        }
        Ok(())
    }

    fn copy_staging_to_device(
        &self,
        destination: &BufferGuard,
        dst_offset: u64,
        len: u64,
    ) -> Result<(), InferError> {
        self.copy_buffer(&self.staging, 0, destination, dst_offset, len)
    }

    fn copy_buffer(
        &self,
        source: &BufferGuard,
        src_offset: u64,
        destination: &BufferGuard,
        dst_offset: u64,
        len: u64,
    ) -> Result<(), InferError> {
        let copy = loader::VkBufferCopy {
            src_offset,
            dst_offset,
            size: len,
        };
        // SAFETY: the command buffer is recording and both buffers are live.
        unsafe {
            (self.api.cmd_copy_buffer)(self.command_buffer, source.raw, destination.raw, 1, &copy);
        }
        Ok(())
    }

    fn pipeline_barrier_transfer(
        &self,
        src_stage: u32,
        dst_stage: u32,
        src_access: u32,
        dst_access: u32,
    ) -> Result<(), InferError> {
        let barrier = loader::VkMemoryBarrier {
            s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            p_next: ptr::null(),
            src_access_mask: src_access,
            dst_access_mask: dst_access,
        };
        // SAFETY: the command buffer is recording and the barrier is live.
        unsafe {
            (self.api.cmd_pipeline_barrier)(
                self.command_buffer,
                src_stage,
                dst_stage,
                0,
                1,
                &barrier,
                0,
                ptr::null(),
                0,
                ptr::null(),
            );
        }
        Ok(())
    }

    fn barrier_transfer_to_compute(&self) -> Result<(), InferError> {
        self.pipeline_barrier_transfer(
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        )
    }

    fn barrier_compute_to_transfer(&self) -> Result<(), InferError> {
        self.pipeline_barrier_transfer(
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_ACCESS_SHADER_WRITE_BIT,
            VK_ACCESS_TRANSFER_READ_BIT,
        )
    }

    fn barrier_transfer_to_host(&self) -> Result<(), InferError> {
        self.pipeline_barrier_transfer(
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_HOST_BIT,
            VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_ACCESS_HOST_READ_BIT,
        )
    }

    fn upload_raw(
        &self,
        destination: &BufferGuard,
        dst_offset: u64,
        source: &[u8],
    ) -> Result<(), InferError> {
        let mut offset = 0usize;
        while offset < source.len() {
            let chunk = (source.len() - offset).min(self.staging_size);
            self.staging
                .write_bytes(0, &source[offset..offset + chunk])?;
            self.begin_command()?;
            self.copy_staging_to_device(destination, dst_offset + offset as u64, chunk as u64)?;
            self.end_submit_wait()?;
            offset += chunk;
        }
        Ok(())
    }

    /// Repack GGUF Q8_0 blocks (34 bytes: f16 scale + 32 i8) into the 36-byte
    /// device layout (f32 scale + 32 i8) and upload them.
    fn upload_q8_0_repacked(
        &self,
        destination: &BufferGuard,
        source: &[u8],
        total_blocks: usize,
    ) -> Result<(), InferError> {
        let blocks_per_chunk = (self.staging_size / 36).max(1);
        let mut done = 0usize;
        while done < total_blocks {
            let count = (total_blocks - done).min(blocks_per_chunk);
            let dst_ptr = self.staging.mapped_ptr()?;
            for i in 0..count {
                let src_start = (done + i) * 34;
                let block = source.get(src_start..src_start + 34).ok_or_else(|| {
                    InferError::InvalidTensor(
                        "Q8_0 weight upload reads past the tensor payload".to_string(),
                    )
                })?;
                let scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
                let scale_bytes = scale.to_le_bytes();
                // SAFETY: `dst_ptr` maps the staging allocation and
                // `i * 36 + 36 <= count * 36 <= staging_size`.
                unsafe {
                    ptr::copy_nonoverlapping(scale_bytes.as_ptr(), dst_ptr.add(i * 36), 4);
                    ptr::copy_nonoverlapping(block[2..].as_ptr(), dst_ptr.add(i * 36 + 4), 32);
                }
            }
            self.begin_command()?;
            self.copy_staging_to_device(destination, (done * 36) as u64, (count * 36) as u64)?;
            self.end_submit_wait()?;
            done += count;
        }
        Ok(())
    }

    /// De-interleave GGUF Q4_K blocks (144 bytes: f16 d, f16 dmin, 12 scale
    /// bytes, 128 qs bytes) into the two-plane device layout: a `qs` plane of
    /// `total_blocks * 128` bytes followed by a meta plane of
    /// `total_blocks * 16` bytes (`[d/dmin 4][12 packed scale bytes]`). The
    /// scale bytes are repacked into four contiguous 24-bit groups (one per
    /// 64-element group `g`: `s0(6) | s1(6) << 6 | m0(6) << 12 | m1(6) << 18`)
    /// so the shaders extract their group with two overlapping word loads
    /// instead of a branchy 6-bit bitfield decode. The shaders read both
    /// planes sequentially, so the device traffic per block is exactly the 144
    /// GGUF bytes (the previous 160-byte padded layout fetched 10% more weight
    /// bytes per token).
    fn upload_q4_k_repacked(
        &self,
        destination: &BufferGuard,
        source: &[u8],
        total_blocks: usize,
    ) -> Result<(), InferError> {
        let blocks_per_chunk = (self.staging_size / Q4_K_DEVICE_BLOCK_SIZE).max(1);
        let qs_plane_bytes = (total_blocks as u64) * Q4_K_QS_BYTES as u64;
        let mut done = 0usize;
        while done < total_blocks {
            let count = (total_blocks - done).min(blocks_per_chunk);
            let meta_start = count * Q4_K_QS_BYTES;
            let dst_ptr = self.staging.mapped_ptr()?;
            for i in 0..count {
                let src_start = (done + i) * Q4_K_TYPE_SIZE;
                let block = source
                    .get(src_start..src_start + Q4_K_TYPE_SIZE)
                    .ok_or_else(|| {
                        InferError::InvalidTensor(
                            "Q4_K weight upload reads past the tensor payload".to_string(),
                        )
                    })?;
                let mut scales = [0u8; 12];
                scales.copy_from_slice(&block[4..16]);
                let mut meta = [0u8; Q4_K_META_BYTES];
                meta[..4].copy_from_slice(&block[..4]);
                for g in 0..4 {
                    let (s0, m0) = q4_k_scale_min(2 * g, &scales);
                    let (s1, m1) = q4_k_scale_min(2 * g + 1, &scales);
                    let bits = (s0 as u32)
                        | ((s1 as u32) << 6)
                        | ((m0 as u32) << 12)
                        | ((m1 as u32) << 18);
                    meta[4 + g * 3] = (bits & 0xff) as u8;
                    meta[4 + g * 3 + 1] = ((bits >> 8) & 0xff) as u8;
                    meta[4 + g * 3 + 2] = ((bits >> 16) & 0xff) as u8;
                }
                // SAFETY: `dst_ptr` maps the staging allocation and
                // `meta_start + (i + 1) * 16 <= count * 144 <= staging_size`.
                unsafe {
                    ptr::copy_nonoverlapping(
                        block[Q4_K_META_BYTES..].as_ptr(),
                        dst_ptr.add(i * Q4_K_QS_BYTES),
                        Q4_K_QS_BYTES,
                    );
                    ptr::copy_nonoverlapping(
                        meta.as_ptr(),
                        dst_ptr.add(meta_start + i * Q4_K_META_BYTES),
                        Q4_K_META_BYTES,
                    );
                }
            }
            self.begin_command()?;
            self.copy_buffer(
                &self.staging,
                0,
                destination,
                (done * Q4_K_QS_BYTES) as u64,
                (count * Q4_K_QS_BYTES) as u64,
            )?;
            self.copy_buffer(
                &self.staging,
                meta_start as u64,
                destination,
                qs_plane_bytes + (done * Q4_K_META_BYTES) as u64,
                (count * Q4_K_META_BYTES) as u64,
            )?;
            self.end_submit_wait()?;
            done += count;
        }
        Ok(())
    }

    /// Repack GGUF Q6_K blocks (210 bytes: 128 ql, 64 qh, 16 scales, f16 d)
    /// into the 212-byte word-aligned device layout and upload them.
    fn upload_q6_k_repacked(
        &self,
        destination: &BufferGuard,
        source: &[u8],
        total_blocks: usize,
    ) -> Result<(), InferError> {
        let blocks_per_chunk = (self.staging_size / Q6_K_DEVICE_BLOCK_SIZE).max(1);
        let mut done = 0usize;
        while done < total_blocks {
            let count = (total_blocks - done).min(blocks_per_chunk);
            let dst_ptr = self.staging.mapped_ptr()?;
            for i in 0..count {
                let src_start = (done + i) * Q6_K_TYPE_SIZE;
                let block = source
                    .get(src_start..src_start + Q6_K_TYPE_SIZE)
                    .ok_or_else(|| {
                        InferError::InvalidTensor(
                            "Q6_K weight upload reads past the tensor payload".to_string(),
                        )
                    })?;
                // SAFETY: `dst_ptr` maps the staging allocation and
                // `i * 212 + 212 <= count * 212 <= staging_size`.
                unsafe {
                    let dst = dst_ptr.add(i * Q6_K_DEVICE_BLOCK_SIZE);
                    ptr::copy_nonoverlapping(block.as_ptr(), dst, Q6_K_TYPE_SIZE);
                    ptr::write_bytes(dst.add(Q6_K_TYPE_SIZE), 0, 2);
                }
            }
            self.begin_command()?;
            self.copy_staging_to_device(
                destination,
                (done * Q6_K_DEVICE_BLOCK_SIZE) as u64,
                (count * Q6_K_DEVICE_BLOCK_SIZE) as u64,
            )?;
            self.end_submit_wait()?;
            done += count;
        }
        Ok(())
    }
}

fn allocate_descriptor_set(
    device: &DeviceGuard,
    pool: &DescriptorPoolGuard,
    set_layout: &DescriptorSetLayoutGuard,
) -> Result<DescriptorSet, InferError> {
    let layouts = [set_layout.raw];
    let allocate = loader::VkDescriptorSetAllocateInfo {
        s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        p_next: ptr::null(),
        descriptor_pool: pool.raw,
        set_layout_count: 1,
        p_set_layouts: layouts.as_ptr(),
    };
    let mut set: DescriptorSet = ptr::null_mut();
    // SAFETY: the pool and layout are live and the output is valid.
    let result = unsafe { (device.api.allocate_descriptor_sets)(device.raw, &allocate, &mut set) };
    if result != VK_SUCCESS {
        return Err(InferError::Vulkan(format!(
            "Vulkan: vkAllocateDescriptorSets failed with VkResult {result}"
        )));
    }
    if set.is_null() {
        return Err(InferError::Vulkan(
            "Vulkan: vkAllocateDescriptorSets answered no set".to_string(),
        ));
    }
    Ok(set)
}

fn update_descriptor_set_specs_with<const N: usize>(
    device: &DeviceGuard,
    set: DescriptorSet,
    descriptor_type: u32,
    bindings: usize,
    specs: [(&BufferGuard, u64, u64); N],
) -> Result<(), InferError> {
    let infos: Vec<loader::VkDescriptorBufferInfo> = (0..bindings)
        .map(|i| {
            let (buffer, offset, range) = if i < N {
                specs[i]
            } else {
                // Unused bindings: point at the first buffer with a valid
                // range; the shaders never read them.
                (specs[0].0, 0, specs[0].0.size)
            };
            loader::VkDescriptorBufferInfo {
                buffer: buffer.raw,
                offset,
                range,
            }
        })
        .collect();
    let writes: Vec<loader::VkWriteDescriptorSet> = (0..bindings)
        .map(|i| loader::VkWriteDescriptorSet {
            s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            p_next: ptr::null(),
            dst_set: set,
            dst_binding: i as u32,
            dst_array_element: 0,
            descriptor_count: 1,
            descriptor_type,
            p_image_info: ptr::null(),
            p_buffer_info: &infos[i],
            p_texel_buffer_view: ptr::null(),
        })
        .collect();
    // SAFETY: every write points to a live buffer info entry and the set is idle.
    unsafe {
        (device.api.update_descriptor_sets)(
            device.raw,
            writes.len() as u32,
            writes.as_ptr(),
            0,
            ptr::null(),
        );
    }
    Ok(())
}

fn update_descriptor_set_specs(
    device: &DeviceGuard,
    set: DescriptorSet,
    descriptor_type: u32,
    specs: [(&BufferGuard, u64, u64); NUM_BINDINGS],
) -> Result<(), InferError> {
    update_descriptor_set_specs_with(device, set, descriptor_type, NUM_BINDINGS, specs)
}

fn update_descriptor_set<const N: usize>(
    device: &DeviceGuard,
    set: DescriptorSet,
    buffers: [&BufferGuard; N],
) -> Result<(), InferError> {
    let specs: [(&BufferGuard, u64, u64); N] =
        std::array::from_fn(|i| (buffers[i], 0, buffers[i].size));
    update_descriptor_set_specs_with(
        device,
        set,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        NUM_BINDINGS,
        specs,
    )
}

fn update_descriptor_set_fused<const N: usize>(
    device: &DeviceGuard,
    set: DescriptorSet,
    buffers: [&BufferGuard; N],
) -> Result<(), InferError> {
    let specs: [(&BufferGuard, u64, u64); N] =
        std::array::from_fn(|i| (buffers[i], 0, buffers[i].size));
    update_descriptor_set_specs_with(
        device,
        set,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        FUSED_BINDINGS,
        specs,
    )
}

#[allow(clippy::too_many_arguments)]
fn record_dispatch_inner(
    ctx: &VulkanContext,
    pipeline: &PipelineGuard,
    layout: &PipelineLayoutGuard,
    set: DescriptorSet,
    push_words: &[u32],
    grid: (u32, u32, u32),
    dynamic_offsets: Option<&[u32; NUM_BINDINGS]>,
    barrier: bool,
) -> Result<(), InferError> {
    let sets = [set];
    // SAFETY: the command buffer is recording and every referenced object is
    // live for the duration of the recording.
    unsafe {
        (ctx.api.cmd_bind_pipeline)(
            ctx.command_buffer,
            VK_PIPELINE_BIND_POINT_COMPUTE,
            pipeline.raw,
        );
        match dynamic_offsets {
            Some(offsets) => {
                (ctx.api.cmd_bind_descriptor_sets)(
                    ctx.command_buffer,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    layout.raw,
                    0,
                    1,
                    sets.as_ptr(),
                    NUM_BINDINGS as u32,
                    offsets.as_ptr(),
                );
            }
            None => {
                (ctx.api.cmd_bind_descriptor_sets)(
                    ctx.command_buffer,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    layout.raw,
                    0,
                    1,
                    sets.as_ptr(),
                    0,
                    ptr::null(),
                );
            }
        }
        if !push_words.is_empty() {
            (ctx.api.cmd_push_constants)(
                ctx.command_buffer,
                layout.raw,
                VK_SHADER_STAGE_COMPUTE_BIT,
                0,
                (push_words.len() * 4) as u32,
                push_words.as_ptr() as *const c_void,
            );
        }
        (ctx.api.cmd_dispatch)(ctx.command_buffer, grid.0, grid.1, grid.2);
    }
    if barrier {
        ctx.pipeline_barrier_compute()?;
    }
    Ok(())
}

fn record_dispatch(
    ctx: &VulkanContext,
    pipeline: &PipelineGuard,
    layout: &PipelineLayoutGuard,
    set: DescriptorSet,
    push_words: &[u32],
    grid: (u32, u32, u32),
    barrier: bool,
) -> Result<(), InferError> {
    record_dispatch_inner(ctx, pipeline, layout, set, push_words, grid, None, barrier)
}

#[allow(clippy::too_many_arguments)]
fn record_dispatch_dynamic(
    ctx: &VulkanContext,
    pipeline: &PipelineGuard,
    layout: &PipelineLayoutGuard,
    set: DescriptorSet,
    push_words: &[u32],
    grid: (u32, u32, u32),
    dynamic_offsets: &[u32; NUM_BINDINGS],
    barrier: bool,
) -> Result<(), InferError> {
    record_dispatch_inner(
        ctx,
        pipeline,
        layout,
        set,
        push_words,
        grid,
        Some(dynamic_offsets),
        barrier,
    )
}

#[allow(dead_code)]
struct ShaderModules {
    q8_0: ShaderModuleGuard,
    q4_k: ShaderModuleGuard,
    q6_k: ShaderModuleGuard,
    q8_0_matmul: ShaderModuleGuard,
    q4_k_matmul: ShaderModuleGuard,
    q6_k_matmul: ShaderModuleGuard,
    q4_k_ffn: ShaderModuleGuard,
    q8_0_ffn: ShaderModuleGuard,
    q4_k_qkv: ShaderModuleGuard,
    q8_0_qkv: ShaderModuleGuard,
    rmsnorm: ShaderModuleGuard,
    rope: ShaderModuleGuard,
    swiglu: ShaderModuleGuard,
    attn: ShaderModuleGuard,
    attn_static: ShaderModuleGuard,
}

struct Pipelines {
    q8_0: PipelineGuard,
    q4_k: PipelineGuard,
    q6_k: PipelineGuard,
    q8_0_matmul: PipelineGuard,
    /// Specialization-constant instances of the Q4_K batched matmul:
    /// indices `0..16` are `(TOK = 1..=16, FULL = 1)` for exact batches and
    /// index `16` is `(TOK = 16, FULL = 0)` for split batches above 16.
    q4_k_matmul_tok: Vec<PipelineGuard>,
    /// Specialization-constant instances of the Q6_K batched matmul:
    /// indices `0..16` are `(TOK = 1..=16, FULL = 1)` for exact batches and
    /// index `16` is `(TOK = 16, FULL = 0)` for split batches above 16.
    q6_k_matmul_tok: Vec<PipelineGuard>,
    /// Fused single-token RMSNorm + SwiGLU FFN kernels.
    ffn_q4_k: PipelineGuard,
    ffn_q8_0: PipelineGuard,
    /// Fused single-token RMSNorm + QKV + RoPE + KV store kernels.
    qkv_q4_k: PipelineGuard,
    qkv_q8_0: PipelineGuard,
    qkv_q4_k_q6_v: PipelineGuard,
    rmsnorm: PipelineGuard,
    rope: PipelineGuard,
    swiglu: PipelineGuard,
    /// Single-token attention that reads the token position from the
    /// pre-recorded parameter buffer (replayable command buffer).
    attn_static: PipelineGuard,
    /// Token-wise kernels bound with the dynamic-offset descriptor set layout.
    rmsnorm_b: PipelineGuard,
    rope_b: PipelineGuard,
    swiglu_b: PipelineGuard,
    attn_b: PipelineGuard,
}

impl Pipelines {
    fn create(
        device: &DeviceGuard,
        layout: &PipelineLayoutGuard,
        batch_layout: &PipelineLayoutGuard,
        fused_layout: &PipelineLayoutGuard,
        q8_0_split: bool,
    ) -> Result<(ShaderModules, Pipelines), InferError> {
        let q8_0 =
            ShaderModuleGuard::create(device, include_bytes!("../../shaders/q8_0_matvec.spv"))?;
        let q4_k =
            ShaderModuleGuard::create(device, include_bytes!("../../shaders/q4_k_matvec.spv"))?;
        let q6_k =
            ShaderModuleGuard::create(device, include_bytes!("../../shaders/q6_k_matvec.spv"))?;
        let q8_0_matmul =
            ShaderModuleGuard::create(device, include_bytes!("../../shaders/q8_0_matmul.spv"))?;
        let q4_k_matmul =
            ShaderModuleGuard::create(device, include_bytes!("../../shaders/q4_k_matmul.spv"))?;
        let q6_k_matmul =
            ShaderModuleGuard::create(device, include_bytes!("../../shaders/q6_k_matmul.spv"))?;
        let q4_k_ffn_mod =
            ShaderModuleGuard::create(device, include_bytes!("../../shaders/q4_k_ffn.spv"))?;
        let q8_0_ffn_mod =
            ShaderModuleGuard::create(device, include_bytes!("../../shaders/q8_0_ffn.spv"))?;
        let q4_k_qkv_mod =
            ShaderModuleGuard::create(device, include_bytes!("../../shaders/q4_k_qkv.spv"))?;
        let q8_0_qkv_mod =
            ShaderModuleGuard::create(device, include_bytes!("../../shaders/q8_0_qkv.spv"))?;
        let rmsnorm_mod =
            ShaderModuleGuard::create(device, include_bytes!("../../shaders/rmsnorm.spv"))?;
        let rope_mod = ShaderModuleGuard::create(device, include_bytes!("../../shaders/rope.spv"))?;
        let swiglu_mod =
            ShaderModuleGuard::create(device, include_bytes!("../../shaders/swiglu.spv"))?;
        let attn_mod =
            ShaderModuleGuard::create(device, include_bytes!("../../shaders/softmax_attn.spv"))?;
        let attn_static_mod = ShaderModuleGuard::create(
            device,
            include_bytes!("../../shaders/softmax_attn_static.spv"),
        )?;
        let mut q4_k_matmul_tok = Vec::with_capacity(17);
        for index in 0..17u32 {
            let tok = if index < 16 { index + 1 } else { 16 };
            let rows = if tok <= 8 { 2 } else { 4 };
            let full = u32::from(index < 16);
            q4_k_matmul_tok.push(PipelineGuard::create_specialized(
                device,
                layout.raw,
                q4_k_matmul.raw,
                &[(0, tok), (1, rows), (2, full)],
            )?);
        }
        let mut q6_k_matmul_tok = Vec::with_capacity(17);
        for index in 0..17u32 {
            let tok = if index < 16 { index + 1 } else { 16 };
            let full = u32::from(index < 16);
            q6_k_matmul_tok.push(PipelineGuard::create_specialized(
                device,
                layout.raw,
                q6_k_matmul.raw,
                &[(0, tok), (2, full)],
            )?);
        }
        let q8_0_split_spec = u32::from(q8_0_split);
        let pipelines = Pipelines {
            q8_0: PipelineGuard::create_specialized(
                device,
                layout.raw,
                q8_0.raw,
                &[(0, q8_0_split_spec)],
            )?,
            q4_k: PipelineGuard::create(device, layout.raw, q4_k.raw)?,
            q6_k: PipelineGuard::create(device, layout.raw, q6_k.raw)?,
            q8_0_matmul: PipelineGuard::create(device, layout.raw, q8_0_matmul.raw)?,
            q4_k_matmul_tok,
            q6_k_matmul_tok,
            ffn_q4_k: PipelineGuard::create(device, layout.raw, q4_k_ffn_mod.raw)?,
            ffn_q8_0: PipelineGuard::create_specialized(
                device,
                layout.raw,
                q8_0_ffn_mod.raw,
                &[(0, q8_0_split_spec)],
            )?,
            qkv_q4_k: PipelineGuard::create(device, fused_layout.raw, q4_k_qkv_mod.raw)?,
            qkv_q8_0: PipelineGuard::create_specialized(
                device,
                fused_layout.raw,
                q8_0_qkv_mod.raw,
                &[(0, q8_0_split_spec)],
            )?,
            qkv_q4_k_q6_v: PipelineGuard::create_specialized(
                device,
                fused_layout.raw,
                q4_k_qkv_mod.raw,
                &[(0, 1)],
            )?,
            rmsnorm: PipelineGuard::create(device, layout.raw, rmsnorm_mod.raw)?,
            rope: PipelineGuard::create(device, layout.raw, rope_mod.raw)?,
            swiglu: PipelineGuard::create(device, layout.raw, swiglu_mod.raw)?,
            attn_static: PipelineGuard::create(device, layout.raw, attn_static_mod.raw)?,
            rmsnorm_b: PipelineGuard::create(device, batch_layout.raw, rmsnorm_mod.raw)?,
            rope_b: PipelineGuard::create(device, batch_layout.raw, rope_mod.raw)?,
            swiglu_b: PipelineGuard::create(device, batch_layout.raw, swiglu_mod.raw)?,
            attn_b: PipelineGuard::create(device, batch_layout.raw, attn_mod.raw)?,
        };
        Ok((
            ShaderModules {
                q8_0,
                q4_k,
                q6_k,
                q8_0_matmul,
                q4_k_matmul,
                q6_k_matmul,
                q4_k_ffn: q4_k_ffn_mod,
                q8_0_ffn: q8_0_ffn_mod,
                q4_k_qkv: q4_k_qkv_mod,
                q8_0_qkv: q8_0_qkv_mod,
                rmsnorm: rmsnorm_mod,
                rope: rope_mod,
                swiglu: swiglu_mod,
                attn: attn_mod,
                attn_static: attn_static_mod,
            },
            pipelines,
        ))
    }

    fn matvec(&self, kind: MatvecKind) -> &PipelineGuard {
        match kind {
            MatvecKind::Q8_0 => &self.q8_0,
            MatvecKind::Q4K => &self.q4_k,
            MatvecKind::Q6K => &self.q6_k,
        }
    }

    /// Batched matmul pipeline for `kind` specialized for `batch` tokens.
    fn matmul_for(&self, kind: MatvecKind, batch: usize) -> &PipelineGuard {
        let index = if batch <= 16 { batch - 1 } else { 16 };
        match kind {
            MatvecKind::Q4K => &self.q4_k_matmul_tok[index],
            MatvecKind::Q6K => &self.q6_k_matmul_tok[index],
            MatvecKind::Q8_0 => &self.q8_0_matmul,
        }
    }

    /// Fused single-token FFN pipeline for `kind`, or `None` when the fused
    /// kernel is not available (the caller then uses the separate path).
    fn ffn(&self, kind: MatvecKind) -> Option<&PipelineGuard> {
        match kind {
            MatvecKind::Q4K => Some(&self.ffn_q4_k),
            MatvecKind::Q8_0 => Some(&self.ffn_q8_0),
            MatvecKind::Q6K => None,
        }
    }

    /// Fused single-token QKV+RoPE pipeline for `kind`, or `None` when the
    /// fused kernel is not available.
    fn qkv(&self, kind: FusedQkvKind) -> &PipelineGuard {
        match kind {
            FusedQkvKind::Uniform(MatvecKind::Q4K) => &self.qkv_q4_k,
            FusedQkvKind::Uniform(MatvecKind::Q8_0) => &self.qkv_q8_0,
            FusedQkvKind::Uniform(MatvecKind::Q6K) => &self.qkv_q4_k,
            FusedQkvKind::Q4KQ6V => &self.qkv_q4_k_q6_v,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MatvecKind {
    Q8_0,
    Q4K,
    Q6K,
}

/// Variant of the fused single-token RMSNorm + QKV + RoPE kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FusedQkvKind {
    /// Q, K and V all in the same kind (`Q4_K` or `Q8_0`).
    Uniform(MatvecKind),
    /// Q/K in `Q4_K` and V in `Q6_K` (Qwen2.5 `Q4_K_M` recipe).
    Q4KQ6V,
}

#[allow(dead_code)]
struct GpuLayer {
    attn_norm_gamma: BufferGuard,
    attn_q: BufferGuard,
    attn_q_kind: MatvecKind,
    attn_k: BufferGuard,
    attn_k_kind: MatvecKind,
    attn_v: BufferGuard,
    attn_v_kind: MatvecKind,
    attn_o: BufferGuard,
    attn_o_kind: MatvecKind,
    attn_q_bias: Option<BufferGuard>,
    attn_k_bias: Option<BufferGuard>,
    attn_v_bias: Option<BufferGuard>,
    ffn_norm_gamma: BufferGuard,
    ffn_gate: BufferGuard,
    ffn_gate_kind: MatvecKind,
    ffn_up: BufferGuard,
    ffn_up_kind: MatvecKind,
    ffn_down: BufferGuard,
    ffn_down_kind: MatvecKind,
    /// Kind shared by gate/up when the fused RMSNorm+SwiGLU FFN kernel is
    /// usable for this layer.
    fused_ffn: Option<MatvecKind>,
    /// Variant of the fused RMSNorm+QKV+RoPE kernel usable for this layer.
    fused_qkv: Option<FusedQkvKind>,
}

#[derive(Clone, Copy)]
struct LayerSets {
    rmsnorm_attn: DescriptorSet,
    q: DescriptorSet,
    k: DescriptorSet,
    v: DescriptorSet,
    rope: DescriptorSet,
    attn: DescriptorSet,
    o: DescriptorSet,
    rmsnorm_ffn: DescriptorSet,
    gate: DescriptorSet,
    up: DescriptorSet,
    swiglu: DescriptorSet,
    down: DescriptorSet,
    /// Fused RMSNorm+SwiGLU FFN descriptor set.
    ffn: DescriptorSet,
    /// Fused RMSNorm+QKV+RoPE descriptor set.
    qkv: DescriptorSet,
}

struct Activations {
    x: BufferGuard,
    norm: BufferGuard,
    q: BufferGuard,
    k: BufferGuard,
    v: BufferGuard,
    attn_out: BufferGuard,
    gate: BufferGuard,
    up: BufferGuard,
    logits: BufferGuard,
    scores: BufferGuard,
    pages: BufferGuard,
    cos: BufferGuard,
    sin: BufferGuard,
    kv_staging: BufferGuard,
    params: BufferGuard,
    dummy: BufferGuard,
    /// Host-visible download buffers for the end-of-token readbacks.
    x_download: BufferGuard,
    logits_download: BufferGuard,
    kv_download: BufferGuard,
}

#[allow(dead_code)]
struct OutputGpu {
    weight: BufferGuard,
    kind: MatvecKind,
    norm_gamma: BufferGuard,
    sets: OutputSets,
}

#[derive(Clone, Copy)]
struct OutputSets {
    rmsnorm: DescriptorSet,
    matvec: DescriptorSet,
}

/// Padded per-token byte strides of the persistent batched activation buffers.
#[derive(Clone, Copy)]
struct BatchStrides {
    n_embd: u64,
    kv_dim: u64,
    n_ff: u64,
    vocab: u64,
    scores: u64,
    half: u64,
    kv_staging: u64,
}

impl BatchStrides {
    fn new(config: &ModelConfig, capacity: usize, layers: usize) -> Self {
        let stride = |elems: usize| align_slot_bytes(elems.saturating_mul(4)) as u64;
        Self {
            n_embd: stride(config.n_embd),
            kv_dim: stride(config.kv_dim),
            n_ff: stride(config.n_ff),
            vocab: stride(config.vocab_size),
            scores: stride(config.n_head.saturating_mul(capacity)),
            half: stride(config.head_dim / 2),
            kv_staging: stride(layers.saturating_mul(2).saturating_mul(config.kv_dim)),
        }
    }

    fn device_bytes(&self) -> u64 {
        let per_slot = self
            .n_embd
            .saturating_mul(4)
            .saturating_add(self.kv_dim.saturating_mul(2))
            .saturating_add(self.n_ff.saturating_mul(2))
            .saturating_add(self.vocab)
            .saturating_add(self.scores)
            .saturating_add(self.half.saturating_mul(2))
            .saturating_add(self.kv_staging);
        (MAX_BATCH_TOKENS as u64).saturating_mul(per_slot)
    }

    fn host_bytes(&self) -> u64 {
        (MAX_BATCH_TOKENS as u64).saturating_mul(self.vocab.saturating_add(self.kv_staging))
    }
}

/// Persistent device/host activations for batched (`B` tokens) GPU passes.
struct BatchActivations {
    x: BufferGuard,
    norm: BufferGuard,
    q: BufferGuard,
    k: BufferGuard,
    v: BufferGuard,
    attn_out: BufferGuard,
    gate: BufferGuard,
    up: BufferGuard,
    logits: BufferGuard,
    scores: BufferGuard,
    cos: BufferGuard,
    sin: BufferGuard,
    kv_staging: BufferGuard,
    logits_download: BufferGuard,
    kv_download: BufferGuard,
}

/// Per-layer descriptor sets used by the batched path: one dynamic-offset set
/// per token-wise op (offset = slot * stride) plus one static set per matmul.
struct BatchLayerSets {
    rmsnorm_attn: DescriptorSet,
    rope: DescriptorSet,
    attn: DescriptorSet,
    rmsnorm_ffn: DescriptorSet,
    swiglu: DescriptorSet,
    q: DescriptorSet,
    k: DescriptorSet,
    v: DescriptorSet,
    o: DescriptorSet,
    gate: DescriptorSet,
    up: DescriptorSet,
    down: DescriptorSet,
}

struct BatchOutputSets {
    rmsnorm: DescriptorSet,
    matmul: DescriptorSet,
}

struct BatchGpu {
    strides: BatchStrides,
    act: BatchActivations,
    layer_sets: Vec<BatchLayerSets>,
    output_sets: BatchOutputSets,
}

/// Outcome of the GPU prefix of one token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuProgress {
    /// All layers and the output projection ran on the GPU; `scratch.logits`
    /// holds the logits.
    Completed,
    /// The GPU ran layers `0..start` and downloaded the residual into
    /// `scratch.x`; the CPU must continue from `start` (the layer loop is empty
    /// when `start == n_layers`, leaving only the CPU output projection).
    CpuFromLayer(usize),
}

/// Persistent Vulkan model state: weights, KV cache, activations and kernels.
pub struct GpuBackend {
    pipelines: Pipelines,
    #[allow(dead_code)]
    modules: ShaderModules,
    pipeline_layout: PipelineLayoutGuard,
    #[allow(dead_code)]
    batch_pipeline_layout: PipelineLayoutGuard,
    #[allow(dead_code)]
    fused_pipeline_layout: PipelineLayoutGuard,
    #[allow(dead_code)]
    set_layout: DescriptorSetLayoutGuard,
    #[allow(dead_code)]
    batch_set_layout: DescriptorSetLayoutGuard,
    #[allow(dead_code)]
    fused_set_layout: DescriptorSetLayoutGuard,
    #[allow(dead_code)]
    descriptor_pool: DescriptorPoolGuard,
    layers: Vec<GpuLayer>,
    layer_sets: Vec<LayerSets>,
    output: Option<OutputGpu>,
    act: Activations,
    batch: Option<BatchGpu>,
    #[allow(dead_code)]
    kv_keys: BufferGuard,
    #[allow(dead_code)]
    kv_values: BufferGuard,
    ctx: VulkanContext,
    config: ModelConfig,
    info: DeviceInfo,
    gpu_layers: usize,
    output_on_gpu: bool,
    capacity: usize,
    allocated_bytes: u64,
    budget_bytes: u64,
    /// Compute barriers recorded for the most recent token forward.
    last_barriers: u64,
    /// Whether the single-token command buffer template is currently recorded
    /// in `ctx.command_buffer` (invalidated by batched forwards).
    prefix_template_valid: bool,
    /// Whether the device uses the two-warp-per-row Q8_0 kernels (AMD RDNA2).
    q8_0_split: bool,
}

fn f32_bytes(values: &[f32]) -> &[u8] {
    // SAFETY: f32 has no padding and the slice lives for the returned borrow.
    unsafe { std::slice::from_raw_parts(values.as_ptr() as *const u8, values.len() * 4) }
}

fn u32_bytes(values: &[u32]) -> &[u8] {
    // SAFETY: u32 has no padding and the slice lives for the returned borrow.
    unsafe { std::slice::from_raw_parts(values.as_ptr() as *const u8, values.len() * 4) }
}

/// Decode Q4_K sub-block `j` (0..8) into `(scale, min)` from the 12 packed
/// GGUF scale bytes, mirroring the reference `Q4_K` layout.
#[inline]
fn q4_k_scale_min(j: usize, q: &[u8; 12]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        let scale = (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4);
        let min = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        (scale, min)
    }
}

fn tensor_bytes<'a>(
    bytes: &'a [u8],
    tensor: &TensorRef,
    name: &str,
) -> Result<&'a [u8], InferError> {
    let end = tensor
        .offset
        .checked_add(tensor.byte_size)
        .ok_or(InferError::Overflow("Vulkan tensor slice end"))?;
    bytes
        .get(tensor.offset..end)
        .ok_or_else(|| InferError::TensorOutOfBounds {
            name: name.to_string(),
            offset: tensor.offset as u64,
            size: tensor.byte_size as u64,
            limit: bytes.len() as u64,
        })
}

fn matvec_kind(ty: QuantType, what: &str) -> Result<MatvecKind, InferError> {
    match ty {
        QuantType::Q8_0 => Ok(MatvecKind::Q8_0),
        QuantType::Q4K => Ok(MatvecKind::Q4K),
        QuantType::Q6K => Ok(MatvecKind::Q6K),
        other => Err(InferError::Vulkan(format!(
            "Vulkan backend: {what} uses {}, only Q8_0, Q4_K and Q6_K matrices are offloaded to the GPU",
            other.name()
        ))),
    }
}

fn device_tensor_bytes(tensor: &TensorRef) -> Result<u64, InferError> {
    match tensor.ty {
        QuantType::Q8_0 => {
            let blocks_per_row = tensor.cols / 32;
            let blocks = tensor
                .rows
                .checked_mul(blocks_per_row)
                .ok_or(InferError::Overflow("Vulkan Q8_0 block count"))?;
            let bytes = blocks
                .checked_mul(36)
                .ok_or(InferError::Overflow("Vulkan Q8_0 device bytes"))?;
            u64::try_from(bytes).map_err(|_| InferError::Overflow("Vulkan Q8_0 device bytes"))
        }
        QuantType::Q4K => {
            let blocks_per_row = tensor.cols / Q4_K_BLOCK_SIZE;
            let blocks = tensor
                .rows
                .checked_mul(blocks_per_row)
                .ok_or(InferError::Overflow("Vulkan Q4_K block count"))?;
            let bytes = blocks
                .checked_mul(Q4_K_DEVICE_BLOCK_SIZE)
                .ok_or(InferError::Overflow("Vulkan Q4_K device bytes"))?;
            u64::try_from(bytes).map_err(|_| InferError::Overflow("Vulkan Q4_K device bytes"))
        }
        QuantType::Q6K => {
            let blocks_per_row = tensor.cols / Q6_K_BLOCK_SIZE;
            let blocks = tensor
                .rows
                .checked_mul(blocks_per_row)
                .ok_or(InferError::Overflow("Vulkan Q6_K block count"))?;
            let bytes = blocks
                .checked_mul(Q6_K_DEVICE_BLOCK_SIZE)
                .ok_or(InferError::Overflow("Vulkan Q6_K device bytes"))?;
            u64::try_from(bytes).map_err(|_| InferError::Overflow("Vulkan Q6_K device bytes"))
        }
        other => Err(InferError::Vulkan(format!(
            "Vulkan backend: tensor type {} is not supported on the GPU",
            other.name()
        ))),
    }
}

fn upload_matrix(
    ctx: &VulkanContext,
    bytes: &[u8],
    tensor: &TensorRef,
    name: &str,
) -> Result<(BufferGuard, MatvecKind), InferError> {
    let kind = matvec_kind(tensor.ty, name)?;
    let size = device_tensor_bytes(tensor)?;
    let data = tensor_bytes(bytes, tensor, name)?;
    let buffer = BufferGuard::create(
        &ctx.device,
        size,
        false,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        "weight matrix",
    )?;
    match kind {
        MatvecKind::Q8_0 => {
            let blocks = (tensor.cols / 32)
                .checked_mul(tensor.rows)
                .ok_or(InferError::Overflow("Vulkan Q8_0 block count"))?;
            ctx.upload_q8_0_repacked(&buffer, data, blocks)?;
        }
        MatvecKind::Q4K => {
            let blocks = (tensor.cols / Q4_K_BLOCK_SIZE)
                .checked_mul(tensor.rows)
                .ok_or(InferError::Overflow("Vulkan Q4_K block count"))?;
            ctx.upload_q4_k_repacked(&buffer, data, blocks)?;
        }
        MatvecKind::Q6K => {
            let blocks = (tensor.cols / Q6_K_BLOCK_SIZE)
                .checked_mul(tensor.rows)
                .ok_or(InferError::Overflow("Vulkan Q6_K block count"))?;
            ctx.upload_q6_k_repacked(&buffer, data, blocks)?;
        }
    }
    Ok((buffer, kind))
}

fn upload_vector(
    ctx: &VulkanContext,
    values: &[f32],
    what: &str,
) -> Result<BufferGuard, InferError> {
    let size = (values.len() as u64)
        .checked_mul(4)
        .ok_or(InferError::Overflow("Vulkan vector bytes"))?;
    let buffer = BufferGuard::create(
        &ctx.device,
        size,
        false,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        what,
    )?;
    ctx.upload_raw(&buffer, 0, f32_bytes(values))?;
    Ok(buffer)
}

fn host_buffer(
    ctx: &VulkanContext,
    len_elems: usize,
    what: &'static str,
) -> Result<BufferGuard, InferError> {
    let size = (len_elems as u64)
        .checked_mul(4)
        .ok_or(InferError::Overflow("Vulkan host buffer bytes"))?;
    host_buffer_bytes(ctx, size, what)
}

fn host_buffer_bytes(
    ctx: &VulkanContext,
    size: u64,
    what: &'static str,
) -> Result<BufferGuard, InferError> {
    BufferGuard::create(
        &ctx.device,
        size,
        true,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
            | VK_BUFFER_USAGE_TRANSFER_DST_BIT
            | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        what,
    )
}

fn device_buffer(
    ctx: &VulkanContext,
    size: u64,
    what: &'static str,
) -> Result<BufferGuard, InferError> {
    BufferGuard::create(
        &ctx.device,
        size,
        false,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
            | VK_BUFFER_USAGE_TRANSFER_DST_BIT
            | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        what,
    )
}

fn grid_for_rows(rows: usize, local: usize, what: &str) -> Result<(u32, u32, u32), InferError> {
    let rows32 = u32::try_from(rows).map_err(|_| InferError::Overflow("Vulkan dispatch rows"))?;
    let grid = rows32.div_ceil(local as u32);
    if grid > 65_535 {
        return Err(InferError::Vulkan(format!(
            "Vulkan: {what} dispatch of {grid} workgroups exceeds the 65535 limit"
        )));
    }
    Ok((grid, 1, 1))
}

fn grid_for_matvec(
    kind: MatvecKind,
    rows: usize,
    split_q8_0: bool,
    what: &str,
) -> Result<(u32, u32, u32), InferError> {
    // Q4_K/Q6_K always split each row across two 32-lane warps (4 rows per
    // 256-thread workgroup). Q8_0 uses the same split on AMD RDNA2 and keeps
    // the one-warp-per-row (8 rows per workgroup) mapping on NVIDIA.
    let rows_per_wg = match kind {
        MatvecKind::Q8_0 => {
            if split_q8_0 {
                4
            } else {
                8
            }
        }
        _ => 4,
    };
    let workgroups = rows.div_ceil(rows_per_wg).max(1);
    let total =
        u64::try_from(workgroups).map_err(|_| InferError::Overflow("Vulkan dispatch rows"))?;
    let x = total.min(65_535) as u32;
    let y = total.div_ceil(x as u64);
    if y > 65_535 {
        return Err(InferError::Vulkan(format!(
            "Vulkan: {what} matvec dispatch of {y} y-workgroups exceeds the 65535 limit"
        )));
    }
    Ok((x, y as u32, 1))
}

/// Rows per workgroup of the batched matmul shaders.
///
/// The Q4_K shader is specialized per batch shape: 2 rows per warp for up to 8
/// tokens (`TOK <= 8`), 4 rows per warp for larger exact batches (`TOK > 8`),
/// and `wpr = 1/2/4` warps per row for batches above 16. The Q6_K shader
/// computes 2 rows per warp for up to 16 tokens with the same `wpr` split. A
/// workgroup covers `ROWS * (8 / wpr)` rows. The Q8_0 shader still tiles 4
/// rows per warp with 8 tokens per warp
/// (`warps_per_row = next_pow2(ceil(batch/8))`).
fn matmul_rows_per_workgroup(kind: MatvecKind, batch: usize) -> usize {
    let warps_per_row = if batch <= 16 {
        1
    } else if batch <= 32 {
        2
    } else {
        4
    };
    if kind == MatvecKind::Q4K {
        let tok = batch.min(16);
        let rows = if tok <= 8 { 2 } else { 4 };
        return rows * (8 / warps_per_row);
    }
    if kind == MatvecKind::Q6K {
        return 2 * (8 / warps_per_row);
    }
    let warps_per_row = if batch <= 8 {
        1
    } else if batch <= 16 {
        2
    } else if batch <= 32 {
        4
    } else {
        8
    };
    4 * (8 / warps_per_row)
}

fn grid_for_matmul(
    kind: MatvecKind,
    rows: usize,
    batch: usize,
    what: &str,
) -> Result<(u32, u32, u32), InferError> {
    let rows_per_wg = matmul_rows_per_workgroup(kind, batch);
    let workgroups = rows.div_ceil(rows_per_wg);
    if workgroups == 0 {
        return Ok((1, 1, 1));
    }
    let total =
        u64::try_from(workgroups).map_err(|_| InferError::Overflow("Vulkan dispatch rows"))?;
    // Use the 2D grid so large vocabularies (rows_per_wg = 1 at batch 64) stay
    // below the 65535-per-dimension dispatch limit.
    let x = total.min(65_535) as u32;
    let y = total.div_ceil(x as u64);
    if y > 65_535 {
        return Err(InferError::Vulkan(format!(
            "Vulkan: {what} batched matmul dispatch of {y} y-workgroups exceeds the 65535 limit"
        )));
    }
    Ok((x, y as u32, 1))
}

impl GpuBackend {
    /// Build the Vulkan backend for up to `gpu_layers` transformer layers.
    ///
    /// `device_selector` picks a physical device by index or case-insensitive
    /// name substring (`None` resolves the `HELIOS_GPU_DEVICE` environment
    /// variable or the default discrete GPU). Fails closed with
    /// [`InferError::VramBudgetExceeded`] when the requested weights, KV cache
    /// and activation buffers exceed `vram_budget_bytes` (or the device-local
    /// memory reported by the driver), and with [`InferError::Vulkan`] when
    /// the selector matches no usable device.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        model: &Model,
        bytes: &[u8],
        capacity: usize,
        gpu_layers: usize,
        vram_budget_bytes: u64,
        device_selector: Option<&str>,
    ) -> Result<Self, InferError> {
        let config = model.config.clone();
        if capacity == 0 || config.kv_dim == 0 || config.n_layers == 0 {
            return Err(InferError::InvalidConfig(
                "Vulkan backend requires positive model and KV dimensions".to_string(),
            ));
        }
        let layers = gpu_layers.min(config.n_layers);
        if layers == 0 {
            return Err(InferError::InvalidArgument(
                "Vulkan backend requested with zero offloaded layers".to_string(),
            ));
        }
        if !config.head_dim.is_multiple_of(2) {
            return Err(InferError::InvalidConfig(
                "Vulkan backend requires an even head_dim for RoPE".to_string(),
            ));
        }
        if !config.n_embd.is_multiple_of(4) {
            return Err(InferError::InvalidConfig(
                "Vulkan backend requires n_embd to be a multiple of 4 for vectorized RMSNorm"
                    .to_string(),
            ));
        }
        let ctx = VulkanContext::open(device_selector, STAGING_BYTES)?;
        let output_on_gpu = layers == config.n_layers
            && matches!(
                model.output.ty,
                QuantType::Q8_0 | QuantType::Q4K | QuantType::Q6K
            );
        // Validate the matrix kinds before allocating anything.
        for layer in model.layers.iter().take(layers) {
            matvec_kind(layer.attn_q.ty, "attn_q.weight")?;
            matvec_kind(layer.attn_k.ty, "attn_k.weight")?;
            matvec_kind(layer.attn_v.ty, "attn_v.weight")?;
            matvec_kind(layer.attn_o.ty, "attn_output.weight")?;
            matvec_kind(layer.ffn_gate.ty, "ffn_gate.weight")?;
            matvec_kind(layer.ffn_up.ty, "ffn_up.weight")?;
            matvec_kind(layer.ffn_down.ty, "ffn_down.weight")?;
        }
        if output_on_gpu {
            matvec_kind(model.output.ty, "output.weight")?;
        }

        // Compute the exact device allocation footprint before reserving memory.
        let mut requested: u64 = STAGING_BYTES as u64;
        for layer in model.layers.iter().take(layers) {
            for tensor in [
                &layer.attn_q,
                &layer.attn_k,
                &layer.attn_v,
                &layer.attn_o,
                &layer.ffn_gate,
                &layer.ffn_up,
                &layer.ffn_down,
            ] {
                requested = requested.saturating_add(device_tensor_bytes(tensor)?);
            }
            requested = requested.saturating_add((config.n_embd as u64) * 4 * 2); // norms
            requested = requested.saturating_add((config.n_embd as u64) * 4);
            requested = requested.saturating_add((config.kv_dim as u64) * 4 * 2);
        }
        if output_on_gpu {
            requested = requested
                .saturating_add(device_tensor_bytes(&model.output)?)
                .saturating_add((config.n_embd as u64) * 4);
        }
        let kv_bytes = (layers as u64)
            .checked_mul(capacity as u64)
            .and_then(|v| v.checked_mul(config.kv_dim as u64))
            .and_then(|v| v.checked_mul(4))
            .ok_or(InferError::Overflow("Vulkan KV cache bytes"))?;
        requested = requested.saturating_add(kv_bytes.saturating_mul(2));
        let host_act_bytes: u64 = [
            config.n_embd, // x
            config.n_embd, // norm
            config.n_embd, // q
            config.kv_dim, // k
            config.kv_dim, // v
            config.n_embd, // attn_out
            config.n_ff,
            config.n_ff,
            config.vocab_size,
            config.n_head * capacity,
            capacity,
            config.head_dim / 2,
            config.head_dim / 2,
            layers * 2 * config.kv_dim,
        ]
        .iter()
        .map(|&v| (v as u64).saturating_mul(4))
        .fold(16u64, |acc, v| acc.saturating_add(v));
        requested = requested.saturating_add(host_act_bytes).saturating_add(8);
        let batch_strides = BatchStrides::new(&config, capacity, layers);
        if output_on_gpu {
            requested = requested
                .saturating_add(batch_strides.device_bytes())
                .saturating_add(batch_strides.host_bytes());
        }

        let device_budget = if ctx.device.total_device_local_bytes > 0 {
            vram_budget_bytes.min(ctx.device.total_device_local_bytes)
        } else {
            vram_budget_bytes
        };
        if requested > device_budget {
            return Err(InferError::VramBudgetExceeded {
                requested_bytes: requested,
                budget_bytes: device_budget,
                context: "Vulkan backend weights + KV cache + activations",
            });
        }

        // Shared kernel layout and pipelines.
        let set_layout = DescriptorSetLayoutGuard::create(&ctx.device)?;
        let pipeline_layout = PipelineLayoutGuard::create(&ctx.device, set_layout.raw)?;
        // Dynamic-offset layout for the batched per-token dispatches.
        let batch_set_layout = DescriptorSetLayoutGuard::create_dynamic(&ctx.device)?;
        let batch_pipeline_layout = PipelineLayoutGuard::create(&ctx.device, batch_set_layout.raw)?;
        let fused_set_layout = DescriptorSetLayoutGuard::create_fused(&ctx.device)?;
        let fused_pipeline_layout = PipelineLayoutGuard::create(&ctx.device, fused_set_layout.raw)?;
        let split_q8_0 = ctx.info.vendor_id == 0x1002;
        let (modules, pipelines) = Pipelines::create(
            &ctx.device,
            &pipeline_layout,
            &batch_pipeline_layout,
            &fused_pipeline_layout,
            split_q8_0,
        )?;

        // Persistent activation buffers.
        let act = Activations {
            x: device_buffer(&ctx, (config.n_embd as u64) * 4, "x")?,
            norm: device_buffer(&ctx, (config.n_embd as u64) * 4, "norm")?,
            q: device_buffer(&ctx, (config.n_embd as u64) * 4, "q")?,
            k: device_buffer(&ctx, (config.kv_dim as u64) * 4, "k")?,
            v: device_buffer(&ctx, (config.kv_dim as u64) * 4, "v")?,
            attn_out: device_buffer(&ctx, (config.n_embd as u64) * 4, "attn_out")?,
            gate: device_buffer(&ctx, (config.n_ff as u64) * 4, "gate")?,
            up: device_buffer(&ctx, (config.n_ff as u64) * 4, "up")?,
            logits: device_buffer(&ctx, (config.vocab_size as u64) * 4, "logits")?,
            scores: device_buffer(
                &ctx,
                (config.n_head as u64) * (capacity as u64) * 4,
                "scores",
            )?,
            pages: device_buffer(&ctx, (capacity as u64) * 4, "pages")?,
            cos: device_buffer(&ctx, ((config.head_dim / 2) as u64) * 4, "cos")?,
            sin: device_buffer(&ctx, ((config.head_dim / 2) as u64) * 4, "sin")?,
            kv_staging: device_buffer(
                &ctx,
                (layers as u64) * 2 * (config.kv_dim as u64) * 4,
                "kv_staging",
            )?,
            params: device_buffer(&ctx, 8, "token params")?,
            dummy: host_buffer(&ctx, 4, "dummy")?,
            x_download: host_buffer(&ctx, config.n_embd, "x_download")?,
            logits_download: host_buffer(&ctx, config.vocab_size, "logits_download")?,
            kv_download: host_buffer(&ctx, layers * 2 * config.kv_dim, "kv_download")?,
        };

        // Persistent batched activations (`MAX_BATCH_TOKENS` slots each) are
        // allocated once for fully offloaded models so batched prefill and
        // speculative verification never allocate or destroy Vulkan buffers.
        let batch_act = if output_on_gpu {
            let slots = MAX_BATCH_TOKENS as u64;
            let s = batch_strides;
            let alloc_dev = |bytes_per_slot: u64, what: &'static str| {
                device_buffer(&ctx, slots * bytes_per_slot, what)
            };
            Some(BatchActivations {
                x: alloc_dev(s.n_embd, "batch x")?,
                norm: alloc_dev(s.n_embd, "batch norm")?,
                q: alloc_dev(s.n_embd, "batch q")?,
                k: alloc_dev(s.kv_dim, "batch k")?,
                v: alloc_dev(s.kv_dim, "batch v")?,
                attn_out: alloc_dev(s.n_embd, "batch attn_out")?,
                gate: alloc_dev(s.n_ff, "batch gate")?,
                up: alloc_dev(s.n_ff, "batch up")?,
                logits: alloc_dev(s.vocab, "batch logits")?,
                scores: alloc_dev(s.scores, "batch scores")?,
                cos: alloc_dev(s.half, "batch cos")?,
                sin: alloc_dev(s.half, "batch sin")?,
                kv_staging: alloc_dev(s.kv_staging, "batch kv_staging")?,
                logits_download: host_buffer_bytes(&ctx, slots * s.vocab, "batch logits_download")?,
                kv_download: host_buffer_bytes(&ctx, slots * s.kv_staging, "batch kv_download")?,
            })
        } else {
            None
        };

        // GPU KV cache, aligned to the CPU arena capacity and physical pages.
        let kv_keys = device_buffer(&ctx, kv_bytes, "kv keys")?;
        let kv_values = device_buffer(&ctx, kv_bytes, "kv values")?;

        // Layer weights.
        let mut layers_bufs = Vec::with_capacity(layers);
        for layer_idx in 0..layers {
            let lw: &LayerWeights = &model.layers[layer_idx];
            let prefix = format!("blk.{layer_idx}");
            let (attn_q, attn_q_kind) =
                upload_matrix(&ctx, bytes, &lw.attn_q, &format!("{prefix}.attn_q.weight"))?;
            let (attn_k, attn_k_kind) =
                upload_matrix(&ctx, bytes, &lw.attn_k, &format!("{prefix}.attn_k.weight"))?;
            let (attn_v, attn_v_kind) =
                upload_matrix(&ctx, bytes, &lw.attn_v, &format!("{prefix}.attn_v.weight"))?;
            let (attn_o, attn_o_kind) = upload_matrix(
                &ctx,
                bytes,
                &lw.attn_o,
                &format!("{prefix}.attn_output.weight"),
            )?;
            let (ffn_gate, ffn_gate_kind) = upload_matrix(
                &ctx,
                bytes,
                &lw.ffn_gate,
                &format!("{prefix}.ffn_gate.weight"),
            )?;
            let (ffn_up, ffn_up_kind) =
                upload_matrix(&ctx, bytes, &lw.ffn_up, &format!("{prefix}.ffn_up.weight"))?;
            let (ffn_down, ffn_down_kind) = upload_matrix(
                &ctx,
                bytes,
                &lw.ffn_down,
                &format!("{prefix}.ffn_down.weight"),
            )?;
            let attn_norm_gamma =
                upload_vector(&ctx, &lw.attn_norm, &format!("{prefix}.attn_norm"))?;
            let ffn_norm_gamma = upload_vector(&ctx, &lw.ffn_norm, &format!("{prefix}.ffn_norm"))?;
            let attn_q_bias = match &lw.attn_q_bias {
                Some(values) => Some(upload_vector(
                    &ctx,
                    values,
                    &format!("{prefix}.attn_q.bias"),
                )?),
                None => None,
            };
            let attn_k_bias = match &lw.attn_k_bias {
                Some(values) => Some(upload_vector(
                    &ctx,
                    values,
                    &format!("{prefix}.attn_k.bias"),
                )?),
                None => None,
            };
            let attn_v_bias = match &lw.attn_v_bias {
                Some(values) => Some(upload_vector(
                    &ctx,
                    values,
                    &format!("{prefix}.attn_v.bias"),
                )?),
                None => None,
            };
            let fusable_kind =
                |kind: MatvecKind| matches!(kind, MatvecKind::Q4K | MatvecKind::Q8_0);
            let fused_ffn = if ffn_gate_kind == ffn_up_kind && fusable_kind(ffn_gate_kind) {
                Some(ffn_gate_kind)
            } else {
                None
            };
            let fused_qkv = if attn_q_kind == attn_k_kind
                && attn_q_kind == attn_v_kind
                && fusable_kind(attn_q_kind)
            {
                Some(FusedQkvKind::Uniform(attn_q_kind))
            } else if attn_q_kind == MatvecKind::Q4K
                && attn_k_kind == MatvecKind::Q4K
                && attn_v_kind == MatvecKind::Q6K
            {
                Some(FusedQkvKind::Q4KQ6V)
            } else {
                None
            };
            layers_bufs.push(GpuLayer {
                attn_norm_gamma,
                attn_q,
                attn_q_kind,
                attn_k,
                attn_k_kind,
                attn_v,
                attn_v_kind,
                attn_o,
                attn_o_kind,
                attn_q_bias,
                attn_k_bias,
                attn_v_bias,
                ffn_norm_gamma,
                ffn_gate,
                ffn_gate_kind,
                ffn_up,
                ffn_up_kind,
                ffn_down,
                ffn_down_kind,
                fused_ffn,
                fused_qkv,
            });
        }

        let output_gpu = if output_on_gpu {
            let (weight, kind) = upload_matrix(&ctx, bytes, &model.output, "output.weight")?;
            let norm_gamma = upload_vector(&ctx, &model.output_norm, "output_norm")?;
            Some((weight, kind, norm_gamma))
        } else {
            None
        };

        let static_sets = layers * 14
            + if output_gpu.is_some() { 2 } else { 0 }
            + if batch_act.is_some() {
                layers * 7 + 1
            } else {
                0
            };
        let dynamic_sets = if batch_act.is_some() {
            layers * 5 + 1
        } else {
            0
        };
        let descriptor_pool =
            DescriptorPoolGuard::create(&ctx.device, static_sets as u32, dynamic_sets as u32)?;
        let mut layer_sets = Vec::with_capacity(layers);
        let dummy = &act.dummy;
        for layer in &layers_bufs {
            let allocate = || allocate_descriptor_set(&ctx.device, &descriptor_pool, &set_layout);
            let rmsnorm_attn = allocate()?;
            update_descriptor_set(
                &ctx.device,
                rmsnorm_attn,
                [
                    &act.x,
                    &layer.attn_norm_gamma,
                    &act.norm,
                    dummy,
                    dummy,
                    dummy,
                    dummy,
                    dummy,
                ],
            )?;
            let q_set = allocate()?;
            update_descriptor_set(
                &ctx.device,
                q_set,
                [
                    &layer.attn_q,
                    &act.norm,
                    &act.q,
                    layer.attn_q_bias.as_ref().unwrap_or(dummy),
                    dummy,
                    &layer.attn_q,
                    dummy,
                    dummy,
                ],
            )?;
            let k_set = allocate()?;
            update_descriptor_set(
                &ctx.device,
                k_set,
                [
                    &layer.attn_k,
                    &act.norm,
                    &act.k,
                    layer.attn_k_bias.as_ref().unwrap_or(dummy),
                    dummy,
                    &layer.attn_k,
                    dummy,
                    dummy,
                ],
            )?;
            let v_set = allocate()?;
            update_descriptor_set(
                &ctx.device,
                v_set,
                [
                    &layer.attn_v,
                    &act.norm,
                    &act.v,
                    layer.attn_v_bias.as_ref().unwrap_or(dummy),
                    dummy,
                    &layer.attn_v,
                    dummy,
                    dummy,
                ],
            )?;
            let rope_set = allocate()?;
            update_descriptor_set(
                &ctx.device,
                rope_set,
                [
                    &act.q,
                    &act.k,
                    &act.v,
                    &act.cos,
                    &act.sin,
                    &kv_keys,
                    &kv_values,
                    &act.kv_staging,
                ],
            )?;
            let attn_set = allocate()?;
            update_descriptor_set(
                &ctx.device,
                attn_set,
                [
                    &act.q,
                    &kv_keys,
                    &kv_values,
                    &act.pages,
                    &act.scores,
                    &act.attn_out,
                    &act.params,
                    dummy,
                ],
            )?;
            let o_set = allocate()?;
            update_descriptor_set(
                &ctx.device,
                o_set,
                [
                    &layer.attn_o,
                    &act.attn_out,
                    &act.x,
                    dummy,
                    &act.x,
                    &layer.attn_o,
                    dummy,
                    dummy,
                ],
            )?;
            let rmsnorm_ffn = allocate()?;
            update_descriptor_set(
                &ctx.device,
                rmsnorm_ffn,
                [
                    &act.x,
                    &layer.ffn_norm_gamma,
                    &act.norm,
                    dummy,
                    dummy,
                    dummy,
                    dummy,
                    dummy,
                ],
            )?;
            let gate_set = allocate()?;
            update_descriptor_set(
                &ctx.device,
                gate_set,
                [
                    &layer.ffn_gate,
                    &act.norm,
                    &act.gate,
                    dummy,
                    dummy,
                    &layer.ffn_gate,
                    dummy,
                    dummy,
                ],
            )?;
            let up_set = allocate()?;
            update_descriptor_set(
                &ctx.device,
                up_set,
                [
                    &layer.ffn_up,
                    &act.norm,
                    &act.up,
                    dummy,
                    dummy,
                    &layer.ffn_up,
                    dummy,
                    dummy,
                ],
            )?;
            let swiglu_set = allocate()?;
            update_descriptor_set(
                &ctx.device,
                swiglu_set,
                [&act.gate, &act.up, dummy, dummy, dummy, dummy, dummy, dummy],
            )?;
            let down_set = allocate()?;
            update_descriptor_set(
                &ctx.device,
                down_set,
                [
                    &layer.ffn_down,
                    &act.gate,
                    &act.x,
                    dummy,
                    &act.x,
                    &layer.ffn_down,
                    dummy,
                    dummy,
                ],
            )?;
            let ffn_set = allocate()?;
            update_descriptor_set(
                &ctx.device,
                ffn_set,
                [
                    &layer.ffn_gate,
                    &act.x,
                    &act.gate,
                    &layer.ffn_up,
                    &layer.ffn_norm_gamma,
                    &layer.ffn_gate,
                    &layer.ffn_up,
                    dummy,
                ],
            )?;
            let qkv_set =
                allocate_descriptor_set(&ctx.device, &descriptor_pool, &fused_set_layout)?;
            update_descriptor_set_fused(
                &ctx.device,
                qkv_set,
                [
                    &layer.attn_q,
                    &layer.attn_k,
                    &layer.attn_v,
                    &act.x,
                    &layer.attn_norm_gamma,
                    &act.q,
                    &act.cos,
                    &act.sin,
                    &kv_keys,
                    &kv_values,
                    &act.kv_staging,
                    layer.attn_q_bias.as_ref().unwrap_or(dummy),
                    layer.attn_k_bias.as_ref().unwrap_or(dummy),
                    layer.attn_v_bias.as_ref().unwrap_or(dummy),
                    &act.params,
                    &layer.attn_q,
                    &layer.attn_k,
                    &layer.attn_v,
                ],
            )?;
            layer_sets.push(LayerSets {
                rmsnorm_attn,
                q: q_set,
                k: k_set,
                v: v_set,
                rope: rope_set,
                attn: attn_set,
                o: o_set,
                rmsnorm_ffn,
                gate: gate_set,
                up: up_set,
                swiglu: swiglu_set,
                down: down_set,
                ffn: ffn_set,
                qkv: qkv_set,
            });
        }

        let output = match output_gpu {
            Some((weight, kind, norm_gamma)) => {
                let rmsnorm = allocate_descriptor_set(&ctx.device, &descriptor_pool, &set_layout)?;
                update_descriptor_set(
                    &ctx.device,
                    rmsnorm,
                    [
                        &act.x,
                        &norm_gamma,
                        &act.norm,
                        dummy,
                        dummy,
                        dummy,
                        dummy,
                        dummy,
                    ],
                )?;
                let matvec = allocate_descriptor_set(&ctx.device, &descriptor_pool, &set_layout)?;
                update_descriptor_set(
                    &ctx.device,
                    matvec,
                    [
                        &weight,
                        &act.norm,
                        &act.logits,
                        dummy,
                        dummy,
                        &weight,
                        dummy,
                        dummy,
                    ],
                )?;
                Some(OutputGpu {
                    weight,
                    kind,
                    norm_gamma,
                    sets: OutputSets { rmsnorm, matvec },
                })
            }
            None => None,
        };

        // Batched descriptor sets (dynamic-offset per-token sets + static
        // batched matmul sets) referencing the persistent batch buffers.
        let batch = match batch_act {
            Some(batch_act) => {
                let stride = batch_strides;
                let dummy = &act.dummy;
                let mut batch_layer_sets = Vec::with_capacity(layers);
                for layer in &layers_bufs {
                    let rmsnorm_attn =
                        allocate_descriptor_set(&ctx.device, &descriptor_pool, &batch_set_layout)?;
                    update_descriptor_set_specs(
                        &ctx.device,
                        rmsnorm_attn,
                        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC,
                        [
                            (&batch_act.x, 0, stride.n_embd),
                            (&layer.attn_norm_gamma, 0, layer.attn_norm_gamma.size),
                            (&batch_act.norm, 0, stride.n_embd),
                            (dummy, 0, dummy.size),
                            (dummy, 0, dummy.size),
                            (dummy, 0, dummy.size),
                            (dummy, 0, dummy.size),
                            (dummy, 0, dummy.size),
                        ],
                    )?;
                    let rope =
                        allocate_descriptor_set(&ctx.device, &descriptor_pool, &batch_set_layout)?;
                    update_descriptor_set_specs(
                        &ctx.device,
                        rope,
                        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC,
                        [
                            (&batch_act.q, 0, stride.n_embd),
                            (&batch_act.k, 0, stride.kv_dim),
                            (&batch_act.v, 0, stride.kv_dim),
                            (&batch_act.cos, 0, stride.half),
                            (&batch_act.sin, 0, stride.half),
                            (&kv_keys, 0, kv_keys.size),
                            (&kv_values, 0, kv_values.size),
                            (&batch_act.kv_staging, 0, stride.kv_staging),
                        ],
                    )?;
                    let attn =
                        allocate_descriptor_set(&ctx.device, &descriptor_pool, &batch_set_layout)?;
                    update_descriptor_set_specs(
                        &ctx.device,
                        attn,
                        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC,
                        [
                            (&batch_act.q, 0, stride.n_embd),
                            (&kv_keys, 0, kv_keys.size),
                            (&kv_values, 0, kv_values.size),
                            (&act.pages, 0, act.pages.size),
                            (&batch_act.scores, 0, stride.scores),
                            (&batch_act.attn_out, 0, stride.n_embd),
                            (dummy, 0, dummy.size),
                            (dummy, 0, dummy.size),
                        ],
                    )?;
                    let rmsnorm_ffn =
                        allocate_descriptor_set(&ctx.device, &descriptor_pool, &batch_set_layout)?;
                    update_descriptor_set_specs(
                        &ctx.device,
                        rmsnorm_ffn,
                        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC,
                        [
                            (&batch_act.x, 0, stride.n_embd),
                            (&layer.ffn_norm_gamma, 0, layer.ffn_norm_gamma.size),
                            (&batch_act.norm, 0, stride.n_embd),
                            (dummy, 0, dummy.size),
                            (dummy, 0, dummy.size),
                            (dummy, 0, dummy.size),
                            (dummy, 0, dummy.size),
                            (dummy, 0, dummy.size),
                        ],
                    )?;
                    let swiglu =
                        allocate_descriptor_set(&ctx.device, &descriptor_pool, &batch_set_layout)?;
                    update_descriptor_set_specs(
                        &ctx.device,
                        swiglu,
                        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC,
                        [
                            (&batch_act.gate, 0, stride.n_ff),
                            (&batch_act.up, 0, stride.n_ff),
                            (dummy, 0, dummy.size),
                            (dummy, 0, dummy.size),
                            (dummy, 0, dummy.size),
                            (dummy, 0, dummy.size),
                            (dummy, 0, dummy.size),
                            (dummy, 0, dummy.size),
                        ],
                    )?;
                    let alloc_static =
                        || allocate_descriptor_set(&ctx.device, &descriptor_pool, &set_layout);
                    let q = alloc_static()?;
                    update_descriptor_set(
                        &ctx.device,
                        q,
                        [
                            &layer.attn_q,
                            &batch_act.norm,
                            &batch_act.q,
                            layer.attn_q_bias.as_ref().unwrap_or(dummy),
                            dummy,
                            &layer.attn_q,
                            dummy,
                            dummy,
                        ],
                    )?;
                    let k = alloc_static()?;
                    update_descriptor_set(
                        &ctx.device,
                        k,
                        [
                            &layer.attn_k,
                            &batch_act.norm,
                            &batch_act.k,
                            layer.attn_k_bias.as_ref().unwrap_or(dummy),
                            dummy,
                            &layer.attn_k,
                            dummy,
                            dummy,
                        ],
                    )?;
                    let v = alloc_static()?;
                    update_descriptor_set(
                        &ctx.device,
                        v,
                        [
                            &layer.attn_v,
                            &batch_act.norm,
                            &batch_act.v,
                            layer.attn_v_bias.as_ref().unwrap_or(dummy),
                            dummy,
                            &layer.attn_v,
                            dummy,
                            dummy,
                        ],
                    )?;
                    let o = alloc_static()?;
                    update_descriptor_set(
                        &ctx.device,
                        o,
                        [
                            &layer.attn_o,
                            &batch_act.attn_out,
                            &batch_act.x,
                            dummy,
                            &batch_act.x,
                            &layer.attn_o,
                            dummy,
                            dummy,
                        ],
                    )?;
                    let gate = alloc_static()?;
                    update_descriptor_set(
                        &ctx.device,
                        gate,
                        [
                            &layer.ffn_gate,
                            &batch_act.norm,
                            &batch_act.gate,
                            dummy,
                            dummy,
                            &layer.ffn_gate,
                            dummy,
                            dummy,
                        ],
                    )?;
                    let up = alloc_static()?;
                    update_descriptor_set(
                        &ctx.device,
                        up,
                        [
                            &layer.ffn_up,
                            &batch_act.norm,
                            &batch_act.up,
                            dummy,
                            dummy,
                            &layer.ffn_up,
                            dummy,
                            dummy,
                        ],
                    )?;
                    let down = alloc_static()?;
                    update_descriptor_set(
                        &ctx.device,
                        down,
                        [
                            &layer.ffn_down,
                            &batch_act.gate,
                            &batch_act.x,
                            dummy,
                            &batch_act.x,
                            &layer.ffn_down,
                            dummy,
                            dummy,
                        ],
                    )?;
                    batch_layer_sets.push(BatchLayerSets {
                        rmsnorm_attn,
                        rope,
                        attn,
                        rmsnorm_ffn,
                        swiglu,
                        q,
                        k,
                        v,
                        o,
                        gate,
                        up,
                        down,
                    });
                }
                let output_gpu = output.as_ref().ok_or_else(|| {
                    InferError::Vulkan(
                        "Vulkan: missing batched output projection buffers".to_string(),
                    )
                })?;
                let out_rmsnorm =
                    allocate_descriptor_set(&ctx.device, &descriptor_pool, &batch_set_layout)?;
                update_descriptor_set_specs(
                    &ctx.device,
                    out_rmsnorm,
                    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC,
                    [
                        (&batch_act.x, 0, stride.n_embd),
                        (&output_gpu.norm_gamma, 0, output_gpu.norm_gamma.size),
                        (&batch_act.norm, 0, stride.n_embd),
                        (dummy, 0, dummy.size),
                        (dummy, 0, dummy.size),
                        (dummy, 0, dummy.size),
                        (dummy, 0, dummy.size),
                        (dummy, 0, dummy.size),
                    ],
                )?;
                let out_matmul =
                    allocate_descriptor_set(&ctx.device, &descriptor_pool, &set_layout)?;
                update_descriptor_set(
                    &ctx.device,
                    out_matmul,
                    [
                        &output_gpu.weight,
                        &batch_act.norm,
                        &batch_act.logits,
                        dummy,
                        dummy,
                        &output_gpu.weight,
                        dummy,
                        dummy,
                    ],
                )?;
                Some(BatchGpu {
                    strides: stride,
                    act: batch_act,
                    layer_sets: batch_layer_sets,
                    output_sets: BatchOutputSets {
                        rmsnorm: out_rmsnorm,
                        matmul: out_matmul,
                    },
                })
            }
            None => None,
        };

        let info = ctx.info.clone();
        Ok(Self {
            pipelines,
            modules,
            pipeline_layout,
            batch_pipeline_layout,
            fused_pipeline_layout,
            set_layout,
            batch_set_layout,
            fused_set_layout,
            descriptor_pool,
            layers: layers_bufs,
            layer_sets,
            output,
            act,
            batch,
            kv_keys,
            kv_values,
            ctx,
            config,
            info,
            gpu_layers: layers,
            output_on_gpu,
            capacity,
            allocated_bytes: requested,
            budget_bytes: device_budget,
            last_barriers: 0,
            prefix_template_valid: false,
            q8_0_split: split_q8_0,
        })
    }

    /// Name of the selected Vulkan device.
    pub fn device_name(&self) -> &str {
        &self.info.name
    }

    /// Number of transformer layers offloaded to the GPU.
    pub fn gpu_layers(&self) -> usize {
        self.gpu_layers
    }

    /// Whether the output projection also runs on the GPU.
    pub fn output_on_gpu(&self) -> bool {
        self.output_on_gpu
    }

    /// Whether the persistent batched GPU path is available (fully offloaded
    /// models with a GPU output projection).
    pub fn supports_batch(&self) -> bool {
        self.batch.is_some()
    }

    /// Total bytes requested from the device (weights + KV cache + activations).
    pub fn allocated_bytes(&self) -> u64 {
        self.allocated_bytes
    }

    /// Effective VRAM budget enforced at load time.
    pub fn budget_bytes(&self) -> u64 {
        self.budget_bytes
    }

    /// Compute barriers recorded for the most recent single-token forward.
    pub(crate) fn last_compute_barriers(&self) -> u64 {
        self.last_barriers
    }

    /// Run the GPU layers (and the output projection when fully offloaded) for
    /// one token. The caller has already filled `scratch.x`, `scratch.cos` and
    /// `scratch.sin` and validated the token/pages.
    pub fn forward_prefix(
        &mut self,
        scratch: &mut ForwardScratch,
        arena: &mut KvArena,
        token_pages: &[u32],
        pos: usize,
    ) -> Result<GpuProgress, InferError> {
        if pos >= self.capacity {
            return Err(InferError::InvalidConfig(format!(
                "position {pos} exceeds Vulkan KV capacity {}",
                self.capacity
            )));
        }
        if token_pages.len() <= pos {
            return Err(InferError::InvalidConfig(format!(
                "position {pos} has no KV page mapping (sequence has {} pages)",
                token_pages.len()
            )));
        }
        for (logical, &page) in token_pages.iter().take(pos + 1).enumerate() {
            if page as usize >= self.capacity {
                return Err(InferError::InvalidConfig(format!(
                    "KV page of logical position {logical} ({page}) exceeds capacity {}",
                    self.capacity
                )));
            }
        }
        let cfg = &self.config;
        let align16 = |value: usize| (value + 15) & !15;
        let x_bytes = cfg.n_embd * 4;
        let half_bytes = (cfg.head_dim / 2) * 4;
        let pages_bytes = self.capacity * 4;
        let off_x = 0usize;
        let off_cos = align16(off_x + x_bytes);
        let off_sin = align16(off_cos + half_bytes);
        let off_pages = align16(off_sin + half_bytes);
        let off_params = align16(off_pages + pages_bytes);
        let staging_need = off_params + 8;
        if staging_need > self.ctx.staging_size {
            return Err(InferError::Vulkan(format!(
                "Vulkan: token upload of {staging_need} bytes exceeds the staging buffer of {} bytes",
                self.ctx.staging_size
            )));
        }
        let page_here_u32 = token_pages
            .get(pos)
            .copied()
            .ok_or(InferError::Overflow("KV page index"))?;
        let pos32 = u32::try_from(pos).map_err(|_| InferError::Overflow("position"))?;
        let mut params_bytes = [0u8; 8];
        params_bytes[..4].copy_from_slice(&page_here_u32.to_le_bytes());
        params_bytes[4..].copy_from_slice(&pos32.to_le_bytes());
        self.ctx.staging.write_bytes(off_x, f32_bytes(&scratch.x))?;
        self.ctx
            .staging
            .write_bytes(off_cos, f32_bytes(&scratch.cos))?;
        self.ctx
            .staging
            .write_bytes(off_sin, f32_bytes(&scratch.sin))?;
        self.ctx
            .staging
            .write_bytes(off_pages, u32_bytes(&token_pages[..=pos]))?;
        self.ctx.staging.write_bytes(off_params, &params_bytes)?;

        let n_embd = u32::try_from(cfg.n_embd).map_err(|_| InferError::Overflow("n_embd"))?;
        let n_ff = u32::try_from(cfg.n_ff).map_err(|_| InferError::Overflow("n_ff"))?;
        let n_head = u32::try_from(cfg.n_head).map_err(|_| InferError::Overflow("n_head"))?;
        let n_head_kv =
            u32::try_from(cfg.n_head_kv).map_err(|_| InferError::Overflow("n_head_kv"))?;
        let head_dim = u32::try_from(cfg.head_dim).map_err(|_| InferError::Overflow("head_dim"))?;
        let kv_dim = u32::try_from(cfg.kv_dim).map_err(|_| InferError::Overflow("kv_dim"))?;
        let capacity =
            u32::try_from(self.capacity).map_err(|_| InferError::Overflow("capacity"))?;
        let vocab = u32::try_from(cfg.vocab_size).map_err(|_| InferError::Overflow("vocab"))?;
        let page_here = token_pages[pos];
        let scale = 1.0_f32 / (cfg.head_dim as f32).sqrt();
        let half = cfg.head_dim / 2;
        let template_capable = self.layers.iter().all(|layer| layer.fused_qkv.is_some());
        let needs_record = !template_capable || !self.prefix_template_valid;
        if needs_record {
            self.ctx.reset_barrier_count();
            self.ctx.begin_command()?;
            self.ctx.copy_buffer(
                &self.ctx.staging,
                off_x as u64,
                &self.act.x,
                0,
                x_bytes as u64,
            )?;
            self.ctx.copy_buffer(
                &self.ctx.staging,
                off_cos as u64,
                &self.act.cos,
                0,
                half_bytes as u64,
            )?;
            self.ctx.copy_buffer(
                &self.ctx.staging,
                off_sin as u64,
                &self.act.sin,
                0,
                half_bytes as u64,
            )?;
            self.ctx.copy_buffer(
                &self.ctx.staging,
                off_pages as u64,
                &self.act.pages,
                0,
                pages_bytes as u64,
            )?;
            self.ctx
                .copy_buffer(&self.ctx.staging, off_params as u64, &self.act.params, 0, 8)?;
            self.ctx.barrier_transfer_to_compute()?;
            for layer_idx in 0..self.gpu_layers {
                let layer = &self.layers[layer_idx];
                let sets = self.layer_sets[layer_idx];
                let layer32 =
                    u32::try_from(layer_idx).map_err(|_| InferError::Overflow("layer index"))?;
                let q_bias = u32::from(layer.attn_q_bias.is_some());
                let k_bias = u32::from(layer.attn_k_bias.is_some());
                let v_bias = u32::from(layer.attn_v_bias.is_some());
                if let Some(kind) = layer.fused_qkv {
                    let pipeline = self.pipelines.qkv(kind);
                    let bias_flags = q_bias | (k_bias << 1) | (v_bias << 2);
                    // Every fused QKV shader runs 4 warps per workgroup; the
                    // Q8_0 shader splits each RoPE row pair across two warps.
                    let pairs_per_wg = match kind {
                        FusedQkvKind::Uniform(MatvecKind::Q8_0) if !self.q8_0_split => 8,
                        _ => 4,
                    };
                    record_dispatch(
                        &self.ctx,
                        pipeline,
                        &self.fused_pipeline_layout,
                        sets.qkv,
                        &[
                            n_embd,
                            kv_dim,
                            head_dim,
                            layer32,
                            page_here,
                            capacity,
                            cfg.rms_eps.to_bits(),
                            bias_flags,
                        ],
                        grid_for_rows(cfg.n_embd / 2 + cfg.kv_dim, pairs_per_wg, "qkv_rope")?,
                        true,
                    )?;
                } else {
                    // 1. RMSNorm(attn_norm) -> norm
                    record_dispatch(
                        &self.ctx,
                        &self.pipelines.rmsnorm,
                        &self.pipeline_layout,
                        sets.rmsnorm_attn,
                        &[n_embd, cfg.rms_eps.to_bits()],
                        (1, 1, 1),
                        true,
                    )?;
                    // 2. Q/K/V projections (with optional attention biases).
                    record_dispatch(
                        &self.ctx,
                        self.pipelines.matvec(layer.attn_q_kind),
                        &self.pipeline_layout,
                        sets.q,
                        &[n_embd, n_embd, q_bias, 0],
                        grid_for_matvec(layer.attn_q_kind, cfg.n_embd, self.q8_0_split, "attn_q")?,
                        false,
                    )?;
                    record_dispatch(
                        &self.ctx,
                        self.pipelines.matvec(layer.attn_k_kind),
                        &self.pipeline_layout,
                        sets.k,
                        &[kv_dim, n_embd, k_bias, 0],
                        grid_for_matvec(layer.attn_k_kind, cfg.kv_dim, self.q8_0_split, "attn_k")?,
                        false,
                    )?;
                    record_dispatch(
                        &self.ctx,
                        self.pipelines.matvec(layer.attn_v_kind),
                        &self.pipeline_layout,
                        sets.v,
                        &[kv_dim, n_embd, v_bias, 0],
                        grid_for_matvec(layer.attn_v_kind, cfg.kv_dim, self.q8_0_split, "attn_v")?,
                        true,
                    )?;
                    // 3. RoPE + KV cache store + staging mirror.
                    record_dispatch(
                        &self.ctx,
                        &self.pipelines.rope,
                        &self.pipeline_layout,
                        sets.rope,
                        &[
                            n_head, n_head_kv, head_dim, layer32, page_here, capacity, kv_dim, 0,
                        ],
                        grid_for_rows(cfg.n_head * half, 64, "rope")?,
                        true,
                    )?;
                }
                // 4. Causal attention.
                record_dispatch(
                    &self.ctx,
                    &self.pipelines.attn_static,
                    &self.pipeline_layout,
                    sets.attn,
                    &[
                        n_head,
                        n_head_kv,
                        head_dim,
                        kv_dim,
                        layer32,
                        capacity,
                        pos32,
                        scale.to_bits(),
                    ],
                    (n_head, 1, 1),
                    true,
                )?;
                // 5. Attention output projection + residual into x.
                record_dispatch(
                    &self.ctx,
                    self.pipelines.matvec(layer.attn_o_kind),
                    &self.pipeline_layout,
                    sets.o,
                    &[n_embd, n_embd, 2, 0],
                    grid_for_matvec(
                        layer.attn_o_kind,
                        cfg.n_embd,
                        self.q8_0_split,
                        "attn_output",
                    )?,
                    true,
                )?;
                if let Some(kind) = layer.fused_ffn {
                    let pipeline = self.pipelines.ffn(kind).ok_or_else(|| {
                        InferError::Vulkan("Vulkan: missing fused FFN pipeline".to_string())
                    })?;
                    // Q4_K computes 4 output rows per 128-thread workgroup;
                    // Q8_0 splits each row pair across two warps (4 rows per
                    // 256-thread workgroup).
                    let rows_per_wg = if kind == MatvecKind::Q8_0 && !self.q8_0_split {
                        8
                    } else {
                        4
                    };
                    record_dispatch(
                        &self.ctx,
                        pipeline,
                        &self.fused_pipeline_layout,
                        sets.ffn,
                        &[n_ff, n_embd, cfg.rms_eps.to_bits(), 0],
                        grid_for_rows(cfg.n_ff, rows_per_wg, "ffn_swiglu")?,
                        true,
                    )?;
                } else {
                    // 6. RMSNorm(ffn_norm) -> norm
                    record_dispatch(
                        &self.ctx,
                        &self.pipelines.rmsnorm,
                        &self.pipeline_layout,
                        sets.rmsnorm_ffn,
                        &[n_embd, cfg.rms_eps.to_bits()],
                        (1, 1, 1),
                        true,
                    )?;
                    // 7. FFN gate/up projections.
                    record_dispatch(
                        &self.ctx,
                        self.pipelines.matvec(layer.ffn_gate_kind),
                        &self.pipeline_layout,
                        sets.gate,
                        &[n_ff, n_embd, 0, 0],
                        grid_for_matvec(
                            layer.ffn_gate_kind,
                            cfg.n_ff,
                            self.q8_0_split,
                            "ffn_gate",
                        )?,
                        false,
                    )?;
                    record_dispatch(
                        &self.ctx,
                        self.pipelines.matvec(layer.ffn_up_kind),
                        &self.pipeline_layout,
                        sets.up,
                        &[n_ff, n_embd, 0, 0],
                        grid_for_matvec(layer.ffn_up_kind, cfg.n_ff, self.q8_0_split, "ffn_up")?,
                        true,
                    )?;
                    // 8. SwiGLU.
                    record_dispatch(
                        &self.ctx,
                        &self.pipelines.swiglu,
                        &self.pipeline_layout,
                        sets.swiglu,
                        &[n_ff],
                        grid_for_rows(cfg.n_ff, 64, "swiglu")?,
                        true,
                    )?;
                }
                // 9. FFN down projection + residual into x.
                record_dispatch(
                    &self.ctx,
                    self.pipelines.matvec(layer.ffn_down_kind),
                    &self.pipeline_layout,
                    sets.down,
                    &[n_embd, n_ff, 2, 0],
                    grid_for_matvec(layer.ffn_down_kind, cfg.n_embd, self.q8_0_split, "ffn_down")?,
                    true,
                )?;
            }
            if self.output_on_gpu {
                let output = self.output.as_ref().ok_or_else(|| {
                    InferError::Vulkan("Vulkan: missing output buffers".to_string())
                })?;
                record_dispatch(
                    &self.ctx,
                    &self.pipelines.rmsnorm,
                    &self.pipeline_layout,
                    output.sets.rmsnorm,
                    &[n_embd, cfg.rms_eps.to_bits()],
                    (1, 1, 1),
                    true,
                )?;
                record_dispatch(
                    &self.ctx,
                    self.pipelines.matvec(output.kind),
                    &self.pipeline_layout,
                    output.sets.matvec,
                    &[vocab, n_embd, 0, 0],
                    grid_for_matvec(output.kind, cfg.vocab_size, self.q8_0_split, "output")?,
                    true,
                )?;
            }
            self.ctx.barrier_compute_to_transfer()?;
            self.ctx.copy_buffer(
                &self.act.kv_staging,
                0,
                &self.act.kv_download,
                0,
                ((self.gpu_layers * 2 * cfg.kv_dim) * 4) as u64,
            )?;
            if self.output_on_gpu {
                self.ctx.copy_buffer(
                    &self.act.logits,
                    0,
                    &self.act.logits_download,
                    0,
                    (cfg.vocab_size * 4) as u64,
                )?;
            } else {
                self.ctx.copy_buffer(
                    &self.act.x,
                    0,
                    &self.act.x_download,
                    0,
                    (cfg.n_embd * 4) as u64,
                )?;
            }
            self.ctx.barrier_transfer_to_host()?;
            self.ctx.end_record()?;
            self.last_barriers = self.ctx.barrier_count();
            self.prefix_template_valid = template_capable;
        }
        self.ctx.submit_wait_recorded()?;

        // Mirror the freshly written KV vectors into the CPU arena so the
        // prefix cache stays authoritative and interoperable.
        for layer_idx in 0..self.gpu_layers {
            let base = layer_idx * 2 * cfg.kv_dim;
            let key = self.act.kv_download.mapped_f32(base, cfg.kv_dim)?;
            let value = self
                .act
                .kv_download
                .mapped_f32(base + cfg.kv_dim, cfg.kv_dim)?;
            arena.write_kv(page_here, layer_idx, key, value)?;
        }

        if self.output_on_gpu {
            let logits = self.act.logits_download.mapped_f32(0, cfg.vocab_size)?;
            scratch.logits.copy_from_slice(logits);
            Ok(GpuProgress::Completed)
        } else {
            let x = self.act.x_download.mapped_f32(0, cfg.n_embd)?;
            scratch.x.copy_from_slice(x);
            Ok(GpuProgress::CpuFromLayer(self.gpu_layers))
        }
    }

    /// Run one batched GPU forward pass for `batch` tokens starting at logical
    /// position `start_pos`.
    ///
    /// The caller has already filled `scratch.x`/`scratch.cos`/`scratch.sin`
    /// rows `token_offset..token_offset + batch` and validated the token ids
    /// and KV page mappings. Logits are computed and downloaded only for local
    /// token indices `logits_from..batch` and written into `scratch.logits`
    /// rows `token_offset + logits_from..token_offset + batch`. KV vectors for
    /// every token in the batch are mirrored into the CPU arena.
    ///
    /// All device buffers and descriptor sets are persistent; this call only
    /// records commands into the existing command buffer and submits once.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_batch(
        &mut self,
        scratch: &mut BatchScratch,
        arena: &mut KvArena,
        token_pages: &[u32],
        token_offset: usize,
        batch: usize,
        start_pos: usize,
        logits_from: usize,
    ) -> Result<(), InferError> {
        self.prefix_template_valid = false;
        self.ctx.reset_barrier_count();
        if batch == 0 {
            return Ok(());
        }
        if batch > MAX_BATCH_TOKENS {
            return Err(InferError::InvalidConfig(format!(
                "Vulkan: batch of {batch} tokens exceeds the batched capacity of {MAX_BATCH_TOKENS}"
            )));
        }
        let end_pos = start_pos
            .checked_add(batch)
            .ok_or(InferError::Overflow("batch end position"))?;
        if end_pos > self.capacity {
            return Err(InferError::InvalidConfig(format!(
                "position {} exceeds Vulkan KV capacity {}",
                end_pos - 1,
                self.capacity
            )));
        }
        if token_pages.len() < end_pos {
            return Err(InferError::InvalidConfig(format!(
                "batch ending at position {} has only {} KV page mappings",
                end_pos - 1,
                token_pages.len()
            )));
        }
        for (logical, &page) in token_pages[..end_pos].iter().enumerate() {
            if page as usize >= self.capacity {
                return Err(InferError::InvalidConfig(format!(
                    "KV page of logical position {logical} ({page}) exceeds capacity {}",
                    self.capacity
                )));
            }
        }
        if token_offset + batch > scratch.batch {
            return Err(InferError::InvalidConfig(
                "batch scratch does not cover the requested token rows".to_string(),
            ));
        }
        let batch_gpu = self.batch.as_ref().ok_or_else(|| {
            InferError::Vulkan("Vulkan: batched path requested without batch buffers".to_string())
        })?;
        let cfg = &self.config;
        let s = batch_gpu.strides;
        let act = &batch_gpu.act;
        let align16 = |value: usize| (value + 15) & !15;
        let x_bytes = batch * s.n_embd as usize;
        let half_bytes = batch * s.half as usize;
        let pages_bytes = end_pos * 4;
        let off_x = 0usize;
        let off_cos = align16(off_x + x_bytes);
        let off_sin = align16(off_cos + half_bytes);
        let off_pages = align16(off_sin + half_bytes);
        let staging_need = off_pages + pages_bytes;
        if staging_need > self.ctx.staging_size {
            return Err(InferError::Vulkan(format!(
                "Vulkan: batch upload of {staging_need} bytes exceeds the staging buffer of {} bytes",
                self.ctx.staging_size
            )));
        }
        let n_embd = cfg.n_embd;
        let kv_dim = cfg.kv_dim;
        let half = cfg.head_dim / 2;
        for slot in 0..batch {
            let row = token_offset + slot;
            let x_src = &scratch.x[row * n_embd..(row + 1) * n_embd];
            self.ctx
                .staging
                .write_bytes(off_x + (s.n_embd as usize) * slot, f32_bytes(x_src))?;
            let cos_src = &scratch.cos[row * half..(row + 1) * half];
            self.ctx
                .staging
                .write_bytes(off_cos + (s.half as usize) * slot, f32_bytes(cos_src))?;
            let sin_src = &scratch.sin[row * half..(row + 1) * half];
            self.ctx
                .staging
                .write_bytes(off_sin + (s.half as usize) * slot, f32_bytes(sin_src))?;
        }
        self.ctx
            .staging
            .write_bytes(off_pages, u32_bytes(&token_pages[..end_pos]))?;

        let n_embd32 = u32::try_from(cfg.n_embd).map_err(|_| InferError::Overflow("n_embd"))?;
        let n_ff32 = u32::try_from(cfg.n_ff).map_err(|_| InferError::Overflow("n_ff"))?;
        let n_head32 = u32::try_from(cfg.n_head).map_err(|_| InferError::Overflow("n_head"))?;
        let n_head_kv32 =
            u32::try_from(cfg.n_head_kv).map_err(|_| InferError::Overflow("n_head_kv"))?;
        let head_dim32 =
            u32::try_from(cfg.head_dim).map_err(|_| InferError::Overflow("head_dim"))?;
        let kv_dim32 = u32::try_from(cfg.kv_dim).map_err(|_| InferError::Overflow("kv_dim"))?;
        let capacity32 =
            u32::try_from(self.capacity).map_err(|_| InferError::Overflow("capacity"))?;
        let vocab32 = u32::try_from(cfg.vocab_size).map_err(|_| InferError::Overflow("vocab"))?;
        let batch32 = u32::try_from(batch).map_err(|_| InferError::Overflow("batch size"))?;
        let ne_stride = u32::try_from(s.n_embd / 4).map_err(|_| InferError::Overflow("stride"))?;
        let kv_stride = u32::try_from(s.kv_dim / 4).map_err(|_| InferError::Overflow("stride"))?;
        let ff_stride = u32::try_from(s.n_ff / 4).map_err(|_| InferError::Overflow("stride"))?;
        let vocab_stride =
            u32::try_from(s.vocab / 4).map_err(|_| InferError::Overflow("stride"))?;
        let scale = 1.0_f32 / (cfg.head_dim as f32).sqrt();
        let eps_bits = cfg.rms_eps.to_bits();
        let slot_off =
            |stride_bytes: u64, slot: usize| -> u32 { (stride_bytes * slot as u64) as u32 };

        self.ctx.begin_command()?;
        self.ctx
            .copy_buffer(&self.ctx.staging, off_x as u64, &act.x, 0, x_bytes as u64)?;
        self.ctx.copy_buffer(
            &self.ctx.staging,
            off_cos as u64,
            &act.cos,
            0,
            half_bytes as u64,
        )?;
        self.ctx.copy_buffer(
            &self.ctx.staging,
            off_sin as u64,
            &act.sin,
            0,
            half_bytes as u64,
        )?;
        self.ctx.copy_buffer(
            &self.ctx.staging,
            off_pages as u64,
            &self.act.pages,
            0,
            pages_bytes as u64,
        )?;
        self.ctx.barrier_transfer_to_compute()?;

        for layer_idx in 0..self.gpu_layers {
            let layer = &self.layers[layer_idx];
            let bsets = &batch_gpu.layer_sets[layer_idx];
            let layer32 =
                u32::try_from(layer_idx).map_err(|_| InferError::Overflow("layer index"))?;
            // 1. RMSNorm(attn_norm) per token slot.
            for slot in 0..batch {
                let xo = slot_off(s.n_embd, slot);
                let offsets = [xo, 0, xo, 0, 0, 0, 0, 0];
                record_dispatch_dynamic(
                    &self.ctx,
                    &self.pipelines.rmsnorm_b,
                    &self.batch_pipeline_layout,
                    bsets.rmsnorm_attn,
                    &[n_embd32, eps_bits],
                    (1, 1, 1),
                    &offsets,
                    slot + 1 == batch,
                )?;
            }
            // 2. Batched Q/K/V projections.
            let q_flags = u32::from(layer.attn_q_bias.is_some());
            record_dispatch(
                &self.ctx,
                self.pipelines.matmul_for(layer.attn_q_kind, batch),
                &self.pipeline_layout,
                bsets.q,
                &[
                    n_embd32, n_embd32, q_flags, batch32, ne_stride, ne_stride, 0, 0,
                ],
                grid_for_matmul(layer.attn_q_kind, cfg.n_embd, batch, "attn_q")?,
                false,
            )?;
            let k_flags = u32::from(layer.attn_k_bias.is_some());
            record_dispatch(
                &self.ctx,
                self.pipelines.matmul_for(layer.attn_k_kind, batch),
                &self.pipeline_layout,
                bsets.k,
                &[
                    kv_dim32, n_embd32, k_flags, batch32, ne_stride, kv_stride, 0, 0,
                ],
                grid_for_matmul(layer.attn_k_kind, cfg.kv_dim, batch, "attn_k")?,
                false,
            )?;
            let v_flags = u32::from(layer.attn_v_bias.is_some());
            record_dispatch(
                &self.ctx,
                self.pipelines.matmul_for(layer.attn_v_kind, batch),
                &self.pipeline_layout,
                bsets.v,
                &[
                    kv_dim32, n_embd32, v_flags, batch32, ne_stride, kv_stride, 0, 0,
                ],
                grid_for_matmul(layer.attn_v_kind, cfg.kv_dim, batch, "attn_v")?,
                true,
            )?;
            // 3. RoPE + KV cache store + staging mirror for every token slot.
            for slot in 0..batch {
                let page_here = token_pages[start_pos + slot];
                let offsets = [
                    slot_off(s.n_embd, slot),
                    slot_off(s.kv_dim, slot),
                    slot_off(s.kv_dim, slot),
                    slot_off(s.half, slot),
                    slot_off(s.half, slot),
                    0,
                    0,
                    slot_off(s.kv_staging, slot),
                ];
                record_dispatch_dynamic(
                    &self.ctx,
                    &self.pipelines.rope_b,
                    &self.batch_pipeline_layout,
                    bsets.rope,
                    &[
                        n_head32,
                        n_head_kv32,
                        head_dim32,
                        layer32,
                        page_here,
                        capacity32,
                        kv_dim32,
                        0,
                    ],
                    grid_for_rows(cfg.n_head * half, 64, "rope")?,
                    &offsets,
                    slot + 1 == batch,
                )?;
            }
            // 4. Causal attention per token slot (positions in the same batch
            //    are already visible in the KV cache, matching causal order).
            for slot in 0..batch {
                let pos32 = u32::try_from(start_pos + slot)
                    .map_err(|_| InferError::Overflow("position"))?;
                let offsets = [
                    slot_off(s.n_embd, slot),
                    0,
                    0,
                    0,
                    slot_off(s.scores, slot),
                    slot_off(s.n_embd, slot),
                    0,
                    0,
                ];
                record_dispatch_dynamic(
                    &self.ctx,
                    &self.pipelines.attn_b,
                    &self.batch_pipeline_layout,
                    bsets.attn,
                    &[
                        n_head32,
                        n_head_kv32,
                        head_dim32,
                        kv_dim32,
                        layer32,
                        capacity32,
                        pos32,
                        scale.to_bits(),
                    ],
                    (n_head32, 1, 1),
                    &offsets,
                    slot + 1 == batch,
                )?;
            }
            // 5. Batched attention output projection + residual into x.
            record_dispatch(
                &self.ctx,
                self.pipelines.matmul_for(layer.attn_o_kind, batch),
                &self.pipeline_layout,
                bsets.o,
                &[n_embd32, n_embd32, 2, batch32, ne_stride, ne_stride, 0, 0],
                grid_for_matmul(layer.attn_o_kind, cfg.n_embd, batch, "attn_output")?,
                true,
            )?;
            // 6. RMSNorm(ffn_norm) per token slot.
            for slot in 0..batch {
                let xo = slot_off(s.n_embd, slot);
                let offsets = [xo, 0, xo, 0, 0, 0, 0, 0];
                record_dispatch_dynamic(
                    &self.ctx,
                    &self.pipelines.rmsnorm_b,
                    &self.batch_pipeline_layout,
                    bsets.rmsnorm_ffn,
                    &[n_embd32, eps_bits],
                    (1, 1, 1),
                    &offsets,
                    slot + 1 == batch,
                )?;
            }
            // 7. Batched FFN gate/up projections.
            record_dispatch(
                &self.ctx,
                self.pipelines.matmul_for(layer.ffn_gate_kind, batch),
                &self.pipeline_layout,
                bsets.gate,
                &[n_ff32, n_embd32, 0, batch32, ne_stride, ff_stride, 0, 0],
                grid_for_matmul(layer.ffn_gate_kind, cfg.n_ff, batch, "ffn_gate")?,
                false,
            )?;
            record_dispatch(
                &self.ctx,
                self.pipelines.matmul_for(layer.ffn_up_kind, batch),
                &self.pipeline_layout,
                bsets.up,
                &[n_ff32, n_embd32, 0, batch32, ne_stride, ff_stride, 0, 0],
                grid_for_matmul(layer.ffn_up_kind, cfg.n_ff, batch, "ffn_up")?,
                true,
            )?;
            // 8. SwiGLU per token slot.
            for slot in 0..batch {
                let fo = slot_off(s.n_ff, slot);
                let offsets = [fo, fo, 0, 0, 0, 0, 0, 0];
                record_dispatch_dynamic(
                    &self.ctx,
                    &self.pipelines.swiglu_b,
                    &self.batch_pipeline_layout,
                    bsets.swiglu,
                    &[n_ff32],
                    grid_for_rows(cfg.n_ff, 64, "swiglu")?,
                    &offsets,
                    slot + 1 == batch,
                )?;
            }
            // 9. Batched FFN down projection + residual into x.
            record_dispatch(
                &self.ctx,
                self.pipelines.matmul_for(layer.ffn_down_kind, batch),
                &self.pipeline_layout,
                bsets.down,
                &[n_embd32, n_ff32, 2, batch32, ff_stride, ne_stride, 0, 0],
                grid_for_matmul(layer.ffn_down_kind, cfg.n_embd, batch, "ffn_down")?,
                true,
            )?;
        }
        if logits_from < batch {
            let output = self.output.as_ref().ok_or_else(|| {
                InferError::Vulkan("Vulkan: missing batched output buffers".to_string())
            })?;
            // Only the tokens `logits_from..batch` need logits: normalize those
            // slots and run the output projection for that token range only
            // (the shader reads x at `x_offset + t` and writes y at `t`).
            let logits_batch = batch - logits_from;
            let logits_batch32 = u32::try_from(logits_batch)
                .map_err(|_| InferError::Overflow("logits batch size"))?;
            let x_offset32 = u32::try_from(logits_from)
                .map_err(|_| InferError::Overflow("logits token offset"))?;
            for slot in logits_from..batch {
                let xo = slot_off(s.n_embd, slot);
                let offsets = [xo, 0, xo, 0, 0, 0, 0, 0];
                record_dispatch_dynamic(
                    &self.ctx,
                    &self.pipelines.rmsnorm_b,
                    &self.batch_pipeline_layout,
                    batch_gpu.output_sets.rmsnorm,
                    &[n_embd32, eps_bits],
                    (1, 1, 1),
                    &offsets,
                    slot + 1 == batch,
                )?;
            }
            record_dispatch(
                &self.ctx,
                self.pipelines.matmul_for(output.kind, logits_batch),
                &self.pipeline_layout,
                batch_gpu.output_sets.matmul,
                &[
                    vocab32,
                    n_embd32,
                    0,
                    logits_batch32,
                    ne_stride,
                    vocab_stride,
                    x_offset32,
                    0,
                ],
                grid_for_matmul(output.kind, cfg.vocab_size, logits_batch, "output")?,
                true,
            )?;
        }
        self.ctx.barrier_compute_to_transfer()?;
        if logits_from < batch {
            let vocab_bytes = (cfg.vocab_size * 4) as u64;
            for slot in logits_from..batch {
                let j = (slot - logits_from) as u64;
                let src = j * s.vocab;
                let dst = j * s.vocab;
                self.ctx
                    .copy_buffer(&act.logits, src, &act.logits_download, dst, vocab_bytes)?;
            }
        }
        self.ctx.copy_buffer(
            &act.kv_staging,
            0,
            &act.kv_download,
            0,
            (batch as u64) * s.kv_staging,
        )?;
        self.ctx.barrier_transfer_to_host()?;
        self.ctx.end_submit_wait()?;
        self.last_barriers = self.ctx.barrier_count();

        let vocab = cfg.vocab_size;
        if logits_from < batch {
            let vocab_stride_elems = (s.vocab / 4) as usize;
            for slot in logits_from..batch {
                let j = slot - logits_from;
                let row = act
                    .logits_download
                    .mapped_f32(j * vocab_stride_elems, vocab)?;
                let target = token_offset + slot;
                scratch.logits[target * vocab..(target + 1) * vocab].copy_from_slice(row);
            }
        }
        let kv_elems = (s.kv_staging / 4) as usize;
        for slot in 0..batch {
            let page = token_pages[start_pos + slot];
            let slot_base = slot * kv_elems;
            for layer_idx in 0..self.gpu_layers {
                let base = slot_base + layer_idx * 2 * kv_dim;
                let key = act.kv_download.mapped_f32(base, kv_dim)?;
                let value = act.kv_download.mapped_f32(base + kv_dim, kv_dim)?;
                arena.write_kv(page, layer_idx, key, value)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kv_arena::f32_to_f16;
    use crate::quant::{Kernel as CpuKernel, Q4_K_BLOCK_SIZE, Q4_K_TYPE_SIZE, Q8_0_TYPE_SIZE};

    fn vulkan_available() -> bool {
        loader::probe_devices().is_ok_and(|devices| {
            devices
                .iter()
                .any(|d| d.compute_queue_family.is_some() && !d.is_software)
        })
    }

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
        fn next_byte(&mut self) -> u8 {
            (self.next_u32() >> 24) as u8
        }
    }

    fn make_q8_0(blocks: usize, rng: &mut Lcg) -> Vec<u8> {
        let mut w = Vec::with_capacity(blocks * Q8_0_TYPE_SIZE);
        for _ in 0..blocks {
            let d = 0.004_f32 + (rng.next_u32() % 50) as f32 * 0.0001_f32;
            w.extend_from_slice(&f32_to_f16(d).to_le_bytes());
            for _ in 0..32 {
                w.push(rng.next_byte());
            }
        }
        w
    }

    fn make_q4_k(blocks: usize, rng: &mut Lcg) -> Vec<u8> {
        let mut w = Vec::with_capacity(blocks * Q4_K_TYPE_SIZE);
        for _ in 0..blocks {
            w.extend_from_slice(
                &f32_to_f16(0.01 + (rng.next_u32() % 40) as f32 * 0.001).to_le_bytes(),
            );
            w.extend_from_slice(
                &f32_to_f16(0.005 + (rng.next_u32() % 40) as f32 * 0.0005).to_le_bytes(),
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

    fn make_q6_k(blocks: usize, rng: &mut Lcg) -> Vec<u8> {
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
            w.extend_from_slice(&f32_to_f16(d).to_le_bytes());
        }
        w
    }

    #[allow(clippy::too_many_arguments)]
    fn run_matvec(
        kind: MatvecKind,
        rows: usize,
        cols: usize,
        weights: &[u8],
        x: &[f32],
        bias: &[f32],
        residual: &[f32],
        flags: u32,
    ) -> Result<Vec<f32>, InferError> {
        let ctx = VulkanContext::open(None, STAGING_BYTES)?;
        let set_layout = DescriptorSetLayoutGuard::create(&ctx.device)?;
        let pipeline_layout = PipelineLayoutGuard::create(&ctx.device, set_layout.raw)?;
        let module = match kind {
            MatvecKind::Q8_0 => ShaderModuleGuard::create(
                &ctx.device,
                include_bytes!("../../shaders/q8_0_matvec.spv"),
            )?,
            MatvecKind::Q4K => ShaderModuleGuard::create(
                &ctx.device,
                include_bytes!("../../shaders/q4_k_matvec.spv"),
            )?,
            MatvecKind::Q6K => ShaderModuleGuard::create(
                &ctx.device,
                include_bytes!("../../shaders/q6_k_matvec.spv"),
            )?,
        };
        let pipeline = PipelineGuard::create(&ctx.device, pipeline_layout.raw, module.raw)?;
        let pool = DescriptorPoolGuard::create(&ctx.device, 1, 0)?;
        let device_weight_size = match kind {
            MatvecKind::Q8_0 => (rows * (cols / 32) * 36) as u64,
            MatvecKind::Q4K => (rows * (cols / Q4_K_BLOCK_SIZE) * Q4_K_DEVICE_BLOCK_SIZE) as u64,
            MatvecKind::Q6K => (rows * (cols / Q6_K_BLOCK_SIZE) * Q6_K_DEVICE_BLOCK_SIZE) as u64,
        };
        let device_weight = BufferGuard::create(
            &ctx.device,
            device_weight_size,
            false,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            "test weights",
        )?;
        match kind {
            MatvecKind::Q8_0 => {
                ctx.upload_q8_0_repacked(&device_weight, weights, rows * (cols / 32))?;
            }
            MatvecKind::Q4K => {
                ctx.upload_q4_k_repacked(&device_weight, weights, rows * (cols / Q4_K_BLOCK_SIZE))?;
            }
            MatvecKind::Q6K => {
                ctx.upload_q6_k_repacked(&device_weight, weights, rows * (cols / Q6_K_BLOCK_SIZE))?;
            }
        }
        let bx = upload_vector(&ctx, x, "test x")?;
        let by = host_buffer(&ctx, rows, "test y")?;
        let bbias = upload_vector(&ctx, bias, "test bias")?;
        let bres = upload_vector(&ctx, residual, "test residual")?;
        let dummy = host_buffer(&ctx, 4, "test dummy")?;
        let set = allocate_descriptor_set(&ctx.device, &pool, &set_layout)?;
        update_descriptor_set(
            &ctx.device,
            set,
            [
                &device_weight,
                &bx,
                &by,
                &bbias,
                &bres,
                &device_weight,
                &dummy,
                &dummy,
            ],
        )?;
        ctx.begin_command()?;
        record_dispatch(
            &ctx,
            &pipeline,
            &pipeline_layout,
            set,
            &[rows as u32, cols as u32, flags, 0],
            grid_for_matvec(kind, rows, true, "test matvec")?,
            true,
        )?;
        ctx.pipeline_barrier_host()?;
        ctx.end_submit_wait()?;
        let out = by.mapped_f32(0, rows)?.to_vec();
        // Explicit drops in child-before-device order are handled by scope exit.
        Ok(out)
    }

    #[test]
    fn q8_0_matvec_kernel_matches_cpu() {
        let _guard = crate::GPU_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if !vulkan_available() {
            eprintln!("skipping Vulkan Q8_0 kernel test: no compute device");
            return;
        }
        let mut rng = Lcg(0x1234_5678_9abc_def0);
        let cols = 32 * 4;
        let rows = 7;
        let mut weights = Vec::new();
        for _ in 0..rows {
            weights.extend_from_slice(&make_q8_0(cols / 32, &mut rng));
        }
        let x: Vec<f32> = (0..cols).map(|_| rng.next_f32()).collect();
        let bias: Vec<f32> = (0..rows).map(|_| rng.next_f32() * 0.1).collect();
        let residual: Vec<f32> = (0..rows).map(|_| rng.next_f32() * 0.1).collect();
        let gpu = run_matvec(
            MatvecKind::Q8_0,
            rows,
            cols,
            &weights,
            &x,
            &bias,
            &residual,
            3,
        )
        .expect("Vulkan Q8_0 matvec");
        let cpu_kernel = CpuKernel::detect();
        let mut expected = vec![0.0_f32; rows];
        cpu_kernel
            .matvec(QuantType::Q8_0, rows, cols, &weights, &x, &mut expected)
            .expect("CPU Q8_0 matvec");
        let mut max_diff = 0.0_f32;
        for r in 0..rows {
            let reference = expected[r] + bias[r] + residual[r];
            max_diff = max_diff.max((gpu[r] - reference).abs());
        }
        assert!(max_diff < 1e-3, "Q8_0 GPU vs CPU max abs diff {max_diff}");
    }

    #[test]
    fn q4_k_matvec_kernel_matches_cpu() {
        let _guard = crate::GPU_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if !vulkan_available() {
            eprintln!("skipping Vulkan Q4_K kernel test: no compute device");
            return;
        }
        let mut rng = Lcg(0x0fed_cba9_8765_4321);
        let cols = Q4_K_BLOCK_SIZE * 2;
        let rows = 5;
        let mut weights = Vec::new();
        for _ in 0..rows {
            weights.extend_from_slice(&make_q4_k(cols / Q4_K_BLOCK_SIZE, &mut rng));
        }
        let x: Vec<f32> = (0..cols).map(|_| rng.next_f32()).collect();
        let bias: Vec<f32> = (0..rows).map(|_| rng.next_f32() * 0.1).collect();
        let residual: Vec<f32> = (0..rows).map(|_| rng.next_f32() * 0.1).collect();
        let gpu = run_matvec(
            MatvecKind::Q4K,
            rows,
            cols,
            &weights,
            &x,
            &bias,
            &residual,
            3,
        )
        .expect("Vulkan Q4_K matvec");
        let cpu_kernel = CpuKernel::detect();
        let mut expected = vec![0.0_f32; rows];
        cpu_kernel
            .matvec(QuantType::Q4K, rows, cols, &weights, &x, &mut expected)
            .expect("CPU Q4_K matvec");
        let mut max_diff = 0.0_f32;
        for r in 0..rows {
            let reference = expected[r] + bias[r] + residual[r];
            max_diff = max_diff.max((gpu[r] - reference).abs());
        }
        assert!(max_diff < 1e-3, "Q4_K GPU vs CPU max abs diff {max_diff}");
    }

    #[test]
    fn q6_k_matvec_kernel_matches_cpu() {
        let _guard = crate::GPU_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if !vulkan_available() {
            eprintln!("skipping Vulkan Q6_K kernel test: no compute device");
            return;
        }
        let mut rng = Lcg(0x1357_9bdf_2468_ace0);
        let cols = Q6_K_BLOCK_SIZE * 2;
        let rows = 5;
        let mut weights = Vec::new();
        for _ in 0..rows {
            weights.extend_from_slice(&make_q6_k(cols / Q6_K_BLOCK_SIZE, &mut rng));
        }
        let x: Vec<f32> = (0..cols).map(|_| rng.next_f32()).collect();
        let bias: Vec<f32> = (0..rows).map(|_| rng.next_f32() * 0.1).collect();
        let residual: Vec<f32> = (0..rows).map(|_| rng.next_f32() * 0.1).collect();
        let gpu = run_matvec(
            MatvecKind::Q6K,
            rows,
            cols,
            &weights,
            &x,
            &bias,
            &residual,
            3,
        )
        .expect("Vulkan Q6_K matvec");
        let cpu_kernel = CpuKernel::detect();
        let mut expected = vec![0.0_f32; rows];
        cpu_kernel
            .matvec(QuantType::Q6K, rows, cols, &weights, &x, &mut expected)
            .expect("CPU Q6_K matvec");
        let mut max_diff = 0.0_f32;
        for r in 0..rows {
            let reference = expected[r] + bias[r] + residual[r];
            max_diff = max_diff.max((gpu[r] - reference).abs());
        }
        println!("q6_k_gpu_vs_cpu_max_abs_diff: {max_diff:.6}");
        assert!(max_diff < 1e-3, "Q6_K GPU vs CPU max abs diff {max_diff}");
    }

    #[test]
    fn dynamic_rmsnorm_smoke() {
        let _guard = crate::GPU_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if !vulkan_available() {
            return;
        }
        let ctx = VulkanContext::open(None, STAGING_BYTES).unwrap();
        let layout = DescriptorSetLayoutGuard::create_dynamic(&ctx.device).unwrap();
        let pipeline_layout = PipelineLayoutGuard::create(&ctx.device, layout.raw).unwrap();
        let module =
            ShaderModuleGuard::create(&ctx.device, include_bytes!("../../shaders/rmsnorm.spv"))
                .unwrap();
        let pipeline = PipelineGuard::create(&ctx.device, pipeline_layout.raw, module.raw).unwrap();
        let pool = DescriptorPoolGuard::create(&ctx.device, 0, 1).unwrap();
        let stride_bytes = 256usize;
        let n = 16usize;
        let mut x = vec![0.0_f32; (2 * stride_bytes) / 4];
        for i in 0..n {
            x[i] = 1.0 + i as f32 * 0.1;
            x[stride_bytes / 4 + i] = 2.0 + i as f32 * 0.1;
        }
        let weight = vec![1.0_f32; n];
        let bx = upload_vector(&ctx, &x, "dyn x").unwrap();
        let bw = upload_vector(&ctx, &weight, "dyn w").unwrap();
        let bout = host_buffer(&ctx, (2 * stride_bytes) / 4, "dyn out").unwrap();
        let dummy = host_buffer(&ctx, 4, "dyn dummy").unwrap();
        let set = allocate_descriptor_set(&ctx.device, &pool, &layout).unwrap();
        update_descriptor_set_specs(
            &ctx.device,
            set,
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC,
            [
                (&bx, 0, stride_bytes as u64),
                (&bw, 0, bw.size),
                (&bout, 0, stride_bytes as u64),
                (&dummy, 0, dummy.size),
                (&dummy, 0, dummy.size),
                (&dummy, 0, dummy.size),
                (&dummy, 0, dummy.size),
                (&dummy, 0, dummy.size),
            ],
        )
        .unwrap();
        ctx.begin_command().unwrap();
        for slot in 0..2usize {
            let off = (slot * stride_bytes) as u32;
            let offsets = [off, 0, off, 0, 0, 0, 0, 0];
            record_dispatch_dynamic(
                &ctx,
                &pipeline,
                &pipeline_layout,
                set,
                &[n as u32, 1e-5_f32.to_bits()],
                (1, 1, 1),
                &offsets,
                slot == 1,
            )
            .unwrap();
        }
        ctx.end_submit_wait().unwrap();
        let out = bout.mapped_f32(0, (2 * stride_bytes) / 4).unwrap();
        let rms0 = (x[..16].iter().map(|v| v * v).sum::<f32>() / 16.0 + 1e-5).sqrt();
        assert!(
            (out[0] - x[0] / rms0).abs() < 1e-4,
            "out={} exp={}",
            out[0],
            x[0] / rms0
        );
    }

    #[test]
    fn q8_0_matmul_smoke_batch_matches_cpu() {
        let _guard = crate::GPU_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if !vulkan_available() {
            return;
        }
        let mut rng = Lcg(0xdead_beef_1234_5678);
        let cols = 32 * 4;
        let rows = 16;
        let batch = 3usize;
        let mut weights = Vec::new();
        for _ in 0..rows {
            weights.extend_from_slice(&make_q8_0(cols / 32, &mut rng));
        }
        let x: Vec<f32> = (0..batch * cols).map(|_| rng.next_f32()).collect();
        let bias: Vec<f32> = (0..rows).map(|_| rng.next_f32() * 0.1).collect();
        let residual: Vec<f32> = (0..batch * rows).map(|_| rng.next_f32() * 0.1).collect();
        let ctx = VulkanContext::open(None, STAGING_BYTES).unwrap();
        let set_layout = DescriptorSetLayoutGuard::create(&ctx.device).unwrap();
        let pipeline_layout = PipelineLayoutGuard::create(&ctx.device, set_layout.raw).unwrap();
        let module =
            ShaderModuleGuard::create(&ctx.device, include_bytes!("../../shaders/q8_0_matmul.spv"))
                .unwrap();
        let pipeline = PipelineGuard::create(&ctx.device, pipeline_layout.raw, module.raw).unwrap();
        let pool = DescriptorPoolGuard::create(&ctx.device, 1, 0).unwrap();
        let device_weight = BufferGuard::create(
            &ctx.device,
            (rows * (cols / 32) * 36) as u64,
            false,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            "test batch weights",
        )
        .unwrap();
        ctx.upload_q8_0_repacked(&device_weight, &weights, rows * (cols / 32))
            .unwrap();
        let bx = upload_vector(&ctx, &x, "test batch x").unwrap();
        let by = host_buffer(&ctx, rows * batch, "test batch y").unwrap();
        let bbias = upload_vector(&ctx, &bias, "test batch bias").unwrap();
        let bres = upload_vector(&ctx, &residual, "test batch residual").unwrap();
        let dummy = host_buffer(&ctx, 4, "test batch dummy").unwrap();
        let set = allocate_descriptor_set(&ctx.device, &pool, &set_layout).unwrap();
        update_descriptor_set(
            &ctx.device,
            set,
            [
                &device_weight,
                &bx,
                &by,
                &bbias,
                &bres,
                &dummy,
                &dummy,
                &dummy,
            ],
        )
        .unwrap();
        ctx.begin_command().unwrap();
        record_dispatch(
            &ctx,
            &pipeline,
            &pipeline_layout,
            set,
            &[
                rows as u32,
                cols as u32,
                3,
                batch as u32,
                cols as u32,
                rows as u32,
                0,
                0,
            ],
            grid_for_matmul(MatvecKind::Q8_0, rows, batch, "test batch").unwrap(),
            true,
        )
        .unwrap();
        ctx.pipeline_barrier_host().unwrap();
        ctx.end_submit_wait().unwrap();
        let out = by.mapped_f32(0, rows * batch).unwrap().to_vec();
        let cpu_kernel = CpuKernel::detect();
        for b in 0..batch {
            let mut expected = vec![0.0_f32; rows];
            cpu_kernel
                .matvec(
                    QuantType::Q8_0,
                    rows,
                    cols,
                    &weights,
                    &x[b * cols..(b + 1) * cols],
                    &mut expected,
                )
                .unwrap();
            for r in 0..rows {
                let reference = expected[r] + bias[r] + residual[b * rows + r];
                assert!(
                    (out[b * rows + r] - reference).abs() < 1e-3,
                    "batch token {b} row {r}: {} vs {reference}",
                    out[b * rows + r]
                );
            }
        }
    }
}
