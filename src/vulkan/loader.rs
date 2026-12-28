//! Dynamic `libvulkan.so.1` loader (`dlopen`/`dlsym`, zero compile-time link).
//!
//! Mirrors the fail-closed contract of the platform Vulkan backend: a missing
//! loader, a missing device, an unmatched device selector or a failed Vulkan
//! call returns [`InferError::Vulkan`]; nothing panics and every handle is
//! owned by a drop guard. The crate never links `libvulkan`, `libcudart` or
//! `libcublas`; the only symbols are the libc `dlopen`/`dlsym` entry points.

use crate::error::InferError;
use std::ffi::{c_char, c_int, c_void, CStr};
use std::ptr;

/// Environment variable selecting the Vulkan physical device: a numeric index
/// or a case-insensitive substring of the device name (e.g. `"4060"`).
pub const DEVICE_ENV: &str = "HELIOS_GPU_DEVICE";

pub(crate) const VK_SUCCESS: i32 = 0;
pub(crate) const VK_INCOMPLETE: i32 = 5;
pub(crate) const VK_TRUE: u32 = 1;
pub(crate) const VK_FENCE_CREATE_SIGNALED_BIT: u32 = 1;

pub(crate) const VK_STRUCTURE_TYPE_APPLICATION_INFO: u32 = 0;
pub(crate) const VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO: u32 = 1;
pub(crate) const VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO: u32 = 2;
pub(crate) const VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO: u32 = 3;
pub(crate) const VK_STRUCTURE_TYPE_SUBMIT_INFO: u32 = 4;
pub(crate) const VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO: u32 = 5;
pub(crate) const VK_STRUCTURE_TYPE_FENCE_CREATE_INFO: u32 = 8;
pub(crate) const VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO: u32 = 12;
pub(crate) const VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO: u32 = 16;
pub(crate) const VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO: u32 = 18;
pub(crate) const VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO: u32 = 29;
pub(crate) const VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO: u32 = 30;
pub(crate) const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO: u32 = 32;
pub(crate) const VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO: u32 = 33;
pub(crate) const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO: u32 = 34;
pub(crate) const VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET: u32 = 35;
pub(crate) const VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO: u32 = 39;
pub(crate) const VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO: u32 = 40;
pub(crate) const VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO: u32 = 42;
pub(crate) const VK_STRUCTURE_TYPE_MEMORY_BARRIER: u32 = 46;

pub(crate) const VK_QUEUE_COMPUTE_BIT: u32 = 0x0000_0002;
pub(crate) const VK_BUFFER_USAGE_TRANSFER_SRC_BIT: u32 = 0x0000_0001;
pub(crate) const VK_BUFFER_USAGE_TRANSFER_DST_BIT: u32 = 0x0000_0002;
pub(crate) const VK_BUFFER_USAGE_STORAGE_BUFFER_BIT: u32 = 0x0000_0020;
pub(crate) const VK_SHARING_MODE_EXCLUSIVE: u32 = 0;
pub(crate) const VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT: u32 = 0x0000_0001;
pub(crate) const VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT: u32 = 0x0000_0002;
pub(crate) const VK_MEMORY_PROPERTY_HOST_COHERENT_BIT: u32 = 0x0000_0004;
pub(crate) const VK_MEMORY_PROPERTY_HOST_CACHED_BIT: u32 = 0x0000_0008;
pub(crate) const VK_MEMORY_HEAP_DEVICE_LOCAL_BIT: u32 = 0x0000_0001;
pub(crate) const VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: u32 = 7;
pub(crate) const VK_SHADER_STAGE_COMPUTE_BIT: u32 = 0x0000_0020;
pub(crate) const VK_PIPELINE_BIND_POINT_COMPUTE: u32 = 1;
pub(crate) const VK_COMMAND_BUFFER_LEVEL_PRIMARY: u32 = 0;
pub(crate) const VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT: u32 = 1;
pub(crate) const VK_ACCESS_SHADER_WRITE_BIT: u32 = 0x0000_0040;
pub(crate) const VK_ACCESS_SHADER_READ_BIT: u32 = 0x0000_0020;
pub(crate) const VK_ACCESS_HOST_READ_BIT: u32 = 0x0000_0200;
pub(crate) const VK_ACCESS_TRANSFER_READ_BIT: u32 = 0x0000_0800;
pub(crate) const VK_ACCESS_TRANSFER_WRITE_BIT: u32 = 0x0000_1000;
pub(crate) const VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT: u32 = 0x0000_0800;
pub(crate) const VK_PIPELINE_STAGE_TRANSFER_BIT: u32 = 0x0000_1000;
pub(crate) const VK_PIPELINE_STAGE_HOST_BIT: u32 = 0x0000_4000;
pub(crate) const VK_ERROR_OUT_OF_DEVICE_MEMORY: i32 = -2;

/// Opaque Vulkan handles.
pub(crate) type Instance = *mut c_void;
pub(crate) type PhysicalDevice = *mut c_void;
pub(crate) type Device = *mut c_void;
pub(crate) type Queue = *mut c_void;
pub(crate) type Buffer = *mut c_void;
pub(crate) type DeviceMemory = *mut c_void;
pub(crate) type ShaderModule = *mut c_void;
pub(crate) type DescriptorSetLayout = *mut c_void;
pub(crate) type PipelineLayout = *mut c_void;
pub(crate) type Pipeline = *mut c_void;
pub(crate) type PipelineCache = *mut c_void;
pub(crate) type DescriptorPool = *mut c_void;
pub(crate) type DescriptorSet = *mut c_void;
pub(crate) type CommandPool = *mut c_void;
pub(crate) type CommandBuffer = *mut c_void;
pub(crate) type Fence = *mut c_void;

#[repr(C)]
pub(crate) struct VkApplicationInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub p_application_name: *const c_char,
    pub application_version: u32,
    pub p_engine_name: *const c_char,
    pub engine_version: u32,
    pub api_version: u32,
}

#[repr(C)]
pub(crate) struct VkInstanceCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub p_application_info: *const VkApplicationInfo,
    pub enabled_layer_count: u32,
    pub pp_enabled_layer_names: *const *const c_char,
    pub enabled_extension_count: u32,
    pub pp_enabled_extension_names: *const *const c_char,
}

#[repr(C)]
pub(crate) struct VkDeviceQueueCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub queue_family_index: u32,
    pub queue_count: u32,
    pub p_queue_priorities: *const f32,
}

#[repr(C)]
pub(crate) struct VkDeviceCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub queue_create_info_count: u32,
    pub p_queue_create_infos: *const VkDeviceQueueCreateInfo,
    pub enabled_layer_count: u32,
    pub pp_enabled_layer_names: *const *const c_char,
    pub enabled_extension_count: u32,
    pub pp_enabled_extension_names: *const *const c_char,
    pub p_enabled_features: *const c_void,
}

#[repr(C)]
pub(crate) struct VkBufferCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub size: u64,
    pub usage: u32,
    pub sharing_mode: u32,
    pub queue_family_index_count: u32,
    pub p_queue_family_indices: *const u32,
}

#[repr(C)]
pub(crate) struct VkMemoryRequirements {
    pub size: u64,
    pub alignment: u64,
    pub memory_type_bits: u32,
}

#[repr(C)]
pub(crate) struct VkMemoryAllocateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub allocation_size: u64,
    pub memory_type_index: u32,
}

#[repr(C)]
pub(crate) struct VkShaderModuleCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub code_size: usize,
    pub p_code: *const u32,
}

#[repr(C)]
pub(crate) struct VkSpecializationMapEntry {
    pub constant_id: u32,
    pub offset: u32,
    pub size: usize,
}

#[repr(C)]
pub(crate) struct VkSpecializationInfo {
    pub map_entry_count: u32,
    pub p_map_entries: *const VkSpecializationMapEntry,
    pub data_size: usize,
    pub p_data: *const c_void,
}

#[repr(C)]
pub(crate) struct VkDescriptorSetLayoutBinding {
    pub binding: u32,
    pub descriptor_type: u32,
    pub descriptor_count: u32,
    pub stage_flags: u32,
    pub p_immutable_samplers: *const c_void,
}

#[repr(C)]
pub(crate) struct VkDescriptorSetLayoutCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub binding_count: u32,
    pub p_bindings: *const VkDescriptorSetLayoutBinding,
}

#[repr(C)]
pub(crate) struct VkPushConstantRange {
    pub stage_flags: u32,
    pub offset: u32,
    pub size: u32,
}

#[repr(C)]
pub(crate) struct VkPipelineLayoutCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub set_layout_count: u32,
    pub p_set_layouts: *const DescriptorSetLayout,
    pub push_constant_range_count: u32,
    pub p_push_constant_ranges: *const VkPushConstantRange,
}

#[repr(C)]
pub(crate) struct VkPipelineShaderStageCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub stage: u32,
    pub module: ShaderModule,
    pub p_name: *const c_char,
    pub p_specialization_info: *const c_void,
}

#[repr(C)]
pub(crate) struct VkComputePipelineCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub stage: VkPipelineShaderStageCreateInfo,
    pub layout: PipelineLayout,
    pub base_pipeline_handle: Pipeline,
    pub base_pipeline_index: i32,
}

#[repr(C)]
pub(crate) struct VkDescriptorPoolSize {
    pub descriptor_type: u32,
    pub descriptor_count: u32,
}

#[repr(C)]
pub(crate) struct VkDescriptorPoolCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub max_sets: u32,
    pub pool_size_count: u32,
    pub p_pool_sizes: *const VkDescriptorPoolSize,
}

#[repr(C)]
pub(crate) struct VkDescriptorSetAllocateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub descriptor_pool: DescriptorPool,
    pub set_layout_count: u32,
    pub p_set_layouts: *const DescriptorSetLayout,
}

#[repr(C)]
pub(crate) struct VkDescriptorBufferInfo {
    pub buffer: Buffer,
    pub offset: u64,
    pub range: u64,
}

#[repr(C)]
pub(crate) struct VkWriteDescriptorSet {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub dst_set: DescriptorSet,
    pub dst_binding: u32,
    pub dst_array_element: u32,
    pub descriptor_count: u32,
    pub descriptor_type: u32,
    pub p_image_info: *const c_void,
    pub p_buffer_info: *const VkDescriptorBufferInfo,
    pub p_texel_buffer_view: *const c_void,
}

#[repr(C)]
pub(crate) struct VkCommandPoolCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub queue_family_index: u32,
}

#[repr(C)]
pub(crate) struct VkCommandBufferAllocateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub command_pool: CommandPool,
    pub level: u32,
    pub command_buffer_count: u32,
}

#[repr(C)]
pub(crate) struct VkCommandBufferBeginInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub p_inheritance_info: *const c_void,
}

#[repr(C)]
pub(crate) struct VkFenceCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: u32,
}

#[repr(C)]
pub(crate) struct VkSubmitInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub wait_semaphore_count: u32,
    pub p_wait_semaphores: *const c_void,
    pub p_wait_dst_stage_mask: *const u32,
    pub command_buffer_count: u32,
    pub p_command_buffers: *const CommandBuffer,
    pub signal_semaphore_count: u32,
    pub p_signal_semaphores: *const c_void,
}

#[repr(C)]
pub(crate) struct VkBufferCopy {
    pub src_offset: u64,
    pub dst_offset: u64,
    pub size: u64,
}

#[repr(C)]
pub(crate) struct VkMemoryBarrier {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub src_access_mask: u32,
    pub dst_access_mask: u32,
}

#[derive(Clone, Copy, Default)]
#[repr(C)]
pub(crate) struct VkQueueFamilyProperties {
    pub queue_flags: u32,
    pub queue_count: u32,
    pub timestamp_valid_bits: u32,
    pub min_image_transfer_granularity: [u32; 3],
}

type FnCreateInstance =
    unsafe extern "C" fn(*const VkInstanceCreateInfo, *const c_void, *mut Instance) -> i32;
type FnDestroyInstance = unsafe extern "C" fn(Instance, *const c_void);
type FnEnumeratePhysicalDevices =
    unsafe extern "C" fn(Instance, *mut u32, *mut PhysicalDevice) -> i32;
type FnGetPhysicalDeviceProperties = unsafe extern "C" fn(PhysicalDevice, *mut c_void);
type FnGetPhysicalDeviceQueueFamilyProperties =
    unsafe extern "C" fn(PhysicalDevice, *mut u32, *mut VkQueueFamilyProperties);
type FnGetPhysicalDeviceMemoryProperties = unsafe extern "C" fn(PhysicalDevice, *mut c_void);
type FnCreateDevice = unsafe extern "C" fn(
    PhysicalDevice,
    *const VkDeviceCreateInfo,
    *const c_void,
    *mut Device,
) -> i32;
type FnDestroyDevice = unsafe extern "C" fn(Device, *const c_void);
type FnGetDeviceQueue = unsafe extern "C" fn(Device, u32, u32, *mut Queue);
type FnCreateBuffer =
    unsafe extern "C" fn(Device, *const VkBufferCreateInfo, *const c_void, *mut Buffer) -> i32;
type FnDestroyBuffer = unsafe extern "C" fn(Device, Buffer, *const c_void);
type FnGetBufferMemoryRequirements =
    unsafe extern "C" fn(Device, Buffer, *mut VkMemoryRequirements);
type FnAllocateMemory = unsafe extern "C" fn(
    Device,
    *const VkMemoryAllocateInfo,
    *const c_void,
    *mut DeviceMemory,
) -> i32;
type FnFreeMemory = unsafe extern "C" fn(Device, DeviceMemory, *const c_void);
type FnBindBufferMemory = unsafe extern "C" fn(Device, Buffer, DeviceMemory, u64) -> i32;
type FnMapMemory =
    unsafe extern "C" fn(Device, DeviceMemory, u64, u64, u32, *mut *mut c_void) -> i32;
type FnUnmapMemory = unsafe extern "C" fn(Device, DeviceMemory);
type FnCreateShaderModule = unsafe extern "C" fn(
    Device,
    *const VkShaderModuleCreateInfo,
    *const c_void,
    *mut ShaderModule,
) -> i32;
type FnDestroyShaderModule = unsafe extern "C" fn(Device, ShaderModule, *const c_void);
type FnCreateDescriptorSetLayout = unsafe extern "C" fn(
    Device,
    *const VkDescriptorSetLayoutCreateInfo,
    *const c_void,
    *mut DescriptorSetLayout,
) -> i32;
type FnDestroyDescriptorSetLayout =
    unsafe extern "C" fn(Device, DescriptorSetLayout, *const c_void);
type FnCreatePipelineLayout = unsafe extern "C" fn(
    Device,
    *const VkPipelineLayoutCreateInfo,
    *const c_void,
    *mut PipelineLayout,
) -> i32;
type FnDestroyPipelineLayout = unsafe extern "C" fn(Device, PipelineLayout, *const c_void);
type FnCreateComputePipelines = unsafe extern "C" fn(
    Device,
    PipelineCache,
    u32,
    *const VkComputePipelineCreateInfo,
    *const c_void,
    *mut Pipeline,
) -> i32;
type FnDestroyPipeline = unsafe extern "C" fn(Device, Pipeline, *const c_void);
type FnCreateDescriptorPool = unsafe extern "C" fn(
    Device,
    *const VkDescriptorPoolCreateInfo,
    *const c_void,
    *mut DescriptorPool,
) -> i32;
type FnDestroyDescriptorPool = unsafe extern "C" fn(Device, DescriptorPool, *const c_void);
type FnAllocateDescriptorSets =
    unsafe extern "C" fn(Device, *const VkDescriptorSetAllocateInfo, *mut DescriptorSet) -> i32;
type FnUpdateDescriptorSets =
    unsafe extern "C" fn(Device, u32, *const VkWriteDescriptorSet, u32, *const c_void);
type FnCreateCommandPool = unsafe extern "C" fn(
    Device,
    *const VkCommandPoolCreateInfo,
    *const c_void,
    *mut CommandPool,
) -> i32;
type FnDestroyCommandPool = unsafe extern "C" fn(Device, CommandPool, *const c_void);
type FnAllocateCommandBuffers =
    unsafe extern "C" fn(Device, *const VkCommandBufferAllocateInfo, *mut CommandBuffer) -> i32;
type FnBeginCommandBuffer =
    unsafe extern "C" fn(CommandBuffer, *const VkCommandBufferBeginInfo) -> i32;
type FnEndCommandBuffer = unsafe extern "C" fn(CommandBuffer) -> i32;
type FnCmdBindPipeline = unsafe extern "C" fn(CommandBuffer, u32, Pipeline);
type FnCmdBindDescriptorSets = unsafe extern "C" fn(
    CommandBuffer,
    u32,
    PipelineLayout,
    u32,
    u32,
    *const DescriptorSet,
    u32,
    *const u32,
);
type FnCmdPushConstants =
    unsafe extern "C" fn(CommandBuffer, PipelineLayout, u32, u32, u32, *const c_void);
type FnCmdDispatch = unsafe extern "C" fn(CommandBuffer, u32, u32, u32);
type FnCmdPipelineBarrier = unsafe extern "C" fn(
    CommandBuffer,
    u32,
    u32,
    u32,
    u32,
    *const VkMemoryBarrier,
    u32,
    *const c_void,
    u32,
    *const c_void,
) -> ();
type FnCmdCopyBuffer =
    unsafe extern "C" fn(CommandBuffer, Buffer, Buffer, u32, *const VkBufferCopy);
type FnCreateFence =
    unsafe extern "C" fn(Device, *const VkFenceCreateInfo, *const c_void, *mut Fence) -> i32;
type FnDestroyFence = unsafe extern "C" fn(Device, Fence, *const c_void);
type FnQueueSubmit = unsafe extern "C" fn(Queue, u32, *const VkSubmitInfo, Fence) -> i32;
type FnWaitForFences = unsafe extern "C" fn(Device, u32, *const Fence, u32, u64) -> i32;
type FnResetFences = unsafe extern "C" fn(Device, u32, *const Fence) -> i32;
type FnDeviceWaitIdle = unsafe extern "C" fn(Device) -> i32;

/// Every Vulkan entry point resolved from the runtime loader.
pub(crate) struct VulkanApi {
    pub(crate) create_instance: FnCreateInstance,
    pub(crate) destroy_instance: FnDestroyInstance,
    pub(crate) enumerate_physical_devices: FnEnumeratePhysicalDevices,
    pub(crate) get_physical_device_properties: FnGetPhysicalDeviceProperties,
    pub(crate) get_physical_device_queue_family_properties:
        FnGetPhysicalDeviceQueueFamilyProperties,
    pub(crate) get_physical_device_memory_properties: FnGetPhysicalDeviceMemoryProperties,
    pub(crate) create_device: FnCreateDevice,
    pub(crate) destroy_device: FnDestroyDevice,
    pub(crate) get_device_queue: FnGetDeviceQueue,
    pub(crate) create_buffer: FnCreateBuffer,
    pub(crate) destroy_buffer: FnDestroyBuffer,
    pub(crate) get_buffer_memory_requirements: FnGetBufferMemoryRequirements,
    pub(crate) allocate_memory: FnAllocateMemory,
    pub(crate) free_memory: FnFreeMemory,
    pub(crate) bind_buffer_memory: FnBindBufferMemory,
    pub(crate) map_memory: FnMapMemory,
    pub(crate) unmap_memory: FnUnmapMemory,
    pub(crate) create_shader_module: FnCreateShaderModule,
    pub(crate) destroy_shader_module: FnDestroyShaderModule,
    pub(crate) create_descriptor_set_layout: FnCreateDescriptorSetLayout,
    pub(crate) destroy_descriptor_set_layout: FnDestroyDescriptorSetLayout,
    pub(crate) create_pipeline_layout: FnCreatePipelineLayout,
    pub(crate) destroy_pipeline_layout: FnDestroyPipelineLayout,
    pub(crate) create_compute_pipelines: FnCreateComputePipelines,
    pub(crate) destroy_pipeline: FnDestroyPipeline,
    pub(crate) create_descriptor_pool: FnCreateDescriptorPool,
    pub(crate) destroy_descriptor_pool: FnDestroyDescriptorPool,
    pub(crate) allocate_descriptor_sets: FnAllocateDescriptorSets,
    pub(crate) update_descriptor_sets: FnUpdateDescriptorSets,
    pub(crate) create_command_pool: FnCreateCommandPool,
    pub(crate) destroy_command_pool: FnDestroyCommandPool,
    pub(crate) allocate_command_buffers: FnAllocateCommandBuffers,
    pub(crate) begin_command_buffer: FnBeginCommandBuffer,
    pub(crate) end_command_buffer: FnEndCommandBuffer,
    pub(crate) cmd_bind_pipeline: FnCmdBindPipeline,
    pub(crate) cmd_bind_descriptor_sets: FnCmdBindDescriptorSets,
    pub(crate) cmd_push_constants: FnCmdPushConstants,
    pub(crate) cmd_dispatch: FnCmdDispatch,
    pub(crate) cmd_pipeline_barrier: FnCmdPipelineBarrier,
    pub(crate) cmd_copy_buffer: FnCmdCopyBuffer,
    pub(crate) create_fence: FnCreateFence,
    pub(crate) destroy_fence: FnDestroyFence,
    pub(crate) queue_submit: FnQueueSubmit,
    pub(crate) wait_for_fences: FnWaitForFences,
    pub(crate) reset_fences: FnResetFences,
    pub(crate) device_wait_idle: FnDeviceWaitIdle,
    /// Opaque `dlopen` handle kept alive for the process lifetime (as `usize`
    /// so the API stays `Send + Sync` in a static).
    #[allow(dead_code)]
    library: usize,
}

extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *mut c_char;
}

const RTLD_NOW: c_int = 2;

fn last_dl_error() -> String {
    // SAFETY: `dlerror` returns either a null pointer or a NUL-terminated
    // string valid until the next dynamic-loader call.
    unsafe {
        let raw = dlerror();
        if raw.is_null() {
            "unknown dynamic loader error".to_string()
        } else {
            CStr::from_ptr(raw).to_string_lossy().into_owned()
        }
    }
}

fn open_library() -> Result<usize, String> {
    const NAMES: [&[u8]; 2] = [b"libvulkan.so.1\0", b"libvulkan.so\0"];
    let mut errors = Vec::new();
    for name in NAMES {
        // SAFETY: `name` is a live NUL-terminated byte string.
        let handle = unsafe { dlopen(name.as_ptr() as *const c_char, RTLD_NOW) };
        if !handle.is_null() {
            return Ok(handle as usize);
        }
        errors.push(last_dl_error());
    }
    Err(format!(
        "Vulkan: the loader could not be opened: {}",
        errors.join("; ")
    ))
}

macro_rules! load_symbol {
    ($library:expr, $name:literal, $kind:ty) => {{
        // SAFETY: the C string literal is NUL-terminated and the library
        // handle stays open for the process lifetime.
        let address = unsafe {
            dlsym(
                $library as *mut c_void,
                concat!($name, "\0").as_ptr() as *const c_char,
            )
        };
        if address.is_null() {
            return Err(format!("Vulkan: the loader does not expose `{}`", $name));
        }
        // SAFETY: the address is the symbol named in the literal, and the
        // function pointer type is the C ABI of that entry point.
        unsafe { std::mem::transmute::<*mut c_void, $kind>(address) }
    }};
}

fn load_api() -> Result<VulkanApi, String> {
    let library = open_library()?;
    Ok(VulkanApi {
        create_instance: load_symbol!(library, "vkCreateInstance", FnCreateInstance),
        destroy_instance: load_symbol!(library, "vkDestroyInstance", FnDestroyInstance),
        enumerate_physical_devices: load_symbol!(
            library,
            "vkEnumeratePhysicalDevices",
            FnEnumeratePhysicalDevices
        ),
        get_physical_device_properties: load_symbol!(
            library,
            "vkGetPhysicalDeviceProperties",
            FnGetPhysicalDeviceProperties
        ),
        get_physical_device_queue_family_properties: load_symbol!(
            library,
            "vkGetPhysicalDeviceQueueFamilyProperties",
            FnGetPhysicalDeviceQueueFamilyProperties
        ),
        get_physical_device_memory_properties: load_symbol!(
            library,
            "vkGetPhysicalDeviceMemoryProperties",
            FnGetPhysicalDeviceMemoryProperties
        ),
        create_device: load_symbol!(library, "vkCreateDevice", FnCreateDevice),
        destroy_device: load_symbol!(library, "vkDestroyDevice", FnDestroyDevice),
        get_device_queue: load_symbol!(library, "vkGetDeviceQueue", FnGetDeviceQueue),
        create_buffer: load_symbol!(library, "vkCreateBuffer", FnCreateBuffer),
        destroy_buffer: load_symbol!(library, "vkDestroyBuffer", FnDestroyBuffer),
        get_buffer_memory_requirements: load_symbol!(
            library,
            "vkGetBufferMemoryRequirements",
            FnGetBufferMemoryRequirements
        ),
        allocate_memory: load_symbol!(library, "vkAllocateMemory", FnAllocateMemory),
        free_memory: load_symbol!(library, "vkFreeMemory", FnFreeMemory),
        bind_buffer_memory: load_symbol!(library, "vkBindBufferMemory", FnBindBufferMemory),
        map_memory: load_symbol!(library, "vkMapMemory", FnMapMemory),
        unmap_memory: load_symbol!(library, "vkUnmapMemory", FnUnmapMemory),
        create_shader_module: load_symbol!(library, "vkCreateShaderModule", FnCreateShaderModule),
        destroy_shader_module: load_symbol!(
            library,
            "vkDestroyShaderModule",
            FnDestroyShaderModule
        ),
        create_descriptor_set_layout: load_symbol!(
            library,
            "vkCreateDescriptorSetLayout",
            FnCreateDescriptorSetLayout
        ),
        destroy_descriptor_set_layout: load_symbol!(
            library,
            "vkDestroyDescriptorSetLayout",
            FnDestroyDescriptorSetLayout
        ),
        create_pipeline_layout: load_symbol!(
            library,
            "vkCreatePipelineLayout",
            FnCreatePipelineLayout
        ),
        destroy_pipeline_layout: load_symbol!(
            library,
            "vkDestroyPipelineLayout",
            FnDestroyPipelineLayout
        ),
        create_compute_pipelines: load_symbol!(
            library,
            "vkCreateComputePipelines",
            FnCreateComputePipelines
        ),
        destroy_pipeline: load_symbol!(library, "vkDestroyPipeline", FnDestroyPipeline),
        create_descriptor_pool: load_symbol!(
            library,
            "vkCreateDescriptorPool",
            FnCreateDescriptorPool
        ),
        destroy_descriptor_pool: load_symbol!(
            library,
            "vkDestroyDescriptorPool",
            FnDestroyDescriptorPool
        ),
        allocate_descriptor_sets: load_symbol!(
            library,
            "vkAllocateDescriptorSets",
            FnAllocateDescriptorSets
        ),
        update_descriptor_sets: load_symbol!(
            library,
            "vkUpdateDescriptorSets",
            FnUpdateDescriptorSets
        ),
        create_command_pool: load_symbol!(library, "vkCreateCommandPool", FnCreateCommandPool),
        destroy_command_pool: load_symbol!(library, "vkDestroyCommandPool", FnDestroyCommandPool),
        allocate_command_buffers: load_symbol!(
            library,
            "vkAllocateCommandBuffers",
            FnAllocateCommandBuffers
        ),
        begin_command_buffer: load_symbol!(library, "vkBeginCommandBuffer", FnBeginCommandBuffer),
        end_command_buffer: load_symbol!(library, "vkEndCommandBuffer", FnEndCommandBuffer),
        cmd_bind_pipeline: load_symbol!(library, "vkCmdBindPipeline", FnCmdBindPipeline),
        cmd_bind_descriptor_sets: load_symbol!(
            library,
            "vkCmdBindDescriptorSets",
            FnCmdBindDescriptorSets
        ),
        cmd_push_constants: load_symbol!(library, "vkCmdPushConstants", FnCmdPushConstants),
        cmd_dispatch: load_symbol!(library, "vkCmdDispatch", FnCmdDispatch),
        cmd_pipeline_barrier: load_symbol!(library, "vkCmdPipelineBarrier", FnCmdPipelineBarrier),
        cmd_copy_buffer: load_symbol!(library, "vkCmdCopyBuffer", FnCmdCopyBuffer),
        create_fence: load_symbol!(library, "vkCreateFence", FnCreateFence),
        destroy_fence: load_symbol!(library, "vkDestroyFence", FnDestroyFence),
        queue_submit: load_symbol!(library, "vkQueueSubmit", FnQueueSubmit),
        wait_for_fences: load_symbol!(library, "vkWaitForFences", FnWaitForFences),
        reset_fences: load_symbol!(library, "vkResetFences", FnResetFences),
        device_wait_idle: load_symbol!(library, "vkDeviceWaitIdle", FnDeviceWaitIdle),
        library,
    })
}

static API: std::sync::LazyLock<Result<VulkanApi, String>> = std::sync::LazyLock::new(load_api);

/// Resolve the Vulkan API once; a missing loader or symbol answers a
/// fail-closed [`InferError::Vulkan`].
pub(crate) fn api() -> Result<&'static VulkanApi, InferError> {
    match &*API {
        Ok(api) => Ok(api),
        Err(reason) => Err(InferError::Vulkan(reason.clone())),
    }
}

/// The facts of one physical device reported by Vulkan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceInfo {
    /// Index in the enumeration of physical devices.
    pub index: usize,
    /// `deviceName` verbatim.
    pub name: String,
    /// PCI vendor identifier.
    pub vendor_id: u32,
    /// PCI device identifier.
    pub device_id: u32,
    /// Vulkan device type (2 is a discrete GPU, 4 is a CPU).
    pub device_type: u32,
    /// Vulkan API version reported by the device.
    pub api_version: u32,
    /// Whether the device is a software rasterizer.
    pub is_software: bool,
    /// Queue family with compute support, when the device has one.
    pub compute_queue_family: Option<u32>,
    /// Total bytes of device-local memory heaps.
    pub total_device_local_bytes: u64,
}

impl DeviceInfo {
    /// Human-readable device type name.
    pub fn device_type_name(&self) -> &'static str {
        match self.device_type {
            0 => "other",
            1 => "integrated_gpu",
            2 => "discrete_gpu",
            3 => "virtual_gpu",
            4 => "cpu",
            _ => "unknown",
        }
    }
}

pub(crate) struct RawDevice {
    pub handle: PhysicalDevice,
    pub info: DeviceInfo,
    pub memory_types: Vec<u32>,
}

fn read_u32(bytes: &[u8], offset: usize) -> u32 {
    let mut slot = [0u8; 4];
    if let Some(source) = bytes.get(offset..offset + 4) {
        slot.copy_from_slice(source);
    }
    u32::from_ne_bytes(slot)
}

fn read_u64(bytes: &[u8], offset: usize) -> u64 {
    let mut slot = [0u8; 8];
    if let Some(source) = bytes.get(offset..offset + 8) {
        slot.copy_from_slice(source);
    }
    u64::from_ne_bytes(slot)
}

fn device_name_of(bytes: &[u8]) -> String {
    let Some(name) = bytes.get(20..20 + 256) else {
        return String::new();
    };
    let end = name
        .iter()
        .position(|byte| *byte == 0)
        .unwrap_or(name.len());
    String::from_utf8_lossy(&name[..end]).into_owned()
}

fn is_software_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.contains("llvmpipe") || lower.contains("lavapipe") || lower.contains("swiftshader")
}

fn compute_queue_family(
    api: &VulkanApi,
    physical: PhysicalDevice,
) -> Result<Option<u32>, InferError> {
    let mut count: u32 = 0;
    // SAFETY: the handle is a live physical device and the count pointer is
    // valid for the duration of the call.
    unsafe {
        (api.get_physical_device_queue_family_properties)(physical, &mut count, ptr::null_mut());
    }
    if count == 0 {
        return Ok(None);
    }
    let mut families = vec![VkQueueFamilyProperties::default(); count as usize];
    // SAFETY: the buffer holds `count` entries and the count pointer is valid.
    unsafe {
        (api.get_physical_device_queue_family_properties)(
            physical,
            &mut count,
            families.as_mut_ptr(),
        );
    }
    families.truncate(count as usize);
    for (index, family) in families.iter().enumerate() {
        if family.queue_count > 0 && (family.queue_flags & VK_QUEUE_COMPUTE_BIT) != 0 {
            return Ok(u32::try_from(index).ok());
        }
    }
    Ok(None)
}

/// Parse `VkPhysicalDeviceMemoryProperties`: returns the property flags of
/// every memory type and the total bytes of device-local heaps.
fn memory_properties(api: &VulkanApi, physical: PhysicalDevice) -> (Vec<u32>, u64) {
    // VkPhysicalDeviceMemoryProperties is 520 bytes: the count, 32
    // VkMemoryType entries (flags + heap index) and up to 16 VkMemoryHeap
    // entries (size + flags).
    let mut raw = [0u64; 65];
    // SAFETY: the buffer is 520 bytes and 8-byte aligned, the size of the
    // structure the entry point writes.
    unsafe {
        (api.get_physical_device_memory_properties)(physical, raw.as_mut_ptr() as *mut c_void);
    }
    // SAFETY: the buffer lives for the whole function and is read-only here.
    let bytes = unsafe { std::slice::from_raw_parts(raw.as_ptr() as *const u8, 520) };
    let type_count = (read_u32(bytes, 0) as usize).min(32);
    let mut flags = Vec::with_capacity(type_count);
    for index in 0..type_count {
        flags.push(read_u32(bytes, 4 + index * 8));
    }
    let heap_count = (read_u32(bytes, 260) as usize).min(16);
    let mut total_local = 0u64;
    for index in 0..heap_count {
        let base = 264 + index * 16;
        let size = read_u64(bytes, base);
        let heap_flags = read_u32(bytes, base + 8);
        if heap_flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT != 0 {
            total_local = total_local.saturating_add(size);
        }
    }
    (flags, total_local)
}

fn physical_devices(api: &VulkanApi, instance: Instance) -> Result<Vec<RawDevice>, InferError> {
    let mut count: u32 = 0;
    // SAFETY: the instance is live and the count pointer is valid.
    let result = unsafe { (api.enumerate_physical_devices)(instance, &mut count, ptr::null_mut()) };
    if result != VK_SUCCESS {
        return Err(InferError::Vulkan(format!(
            "Vulkan: vkEnumeratePhysicalDevices failed with VkResult {result}"
        )));
    }
    if count == 0 {
        return Ok(Vec::new());
    }
    let mut handles = vec![ptr::null_mut::<c_void>(); count as usize];
    // SAFETY: the buffer holds `count` handles and the instance is live.
    let result =
        unsafe { (api.enumerate_physical_devices)(instance, &mut count, handles.as_mut_ptr()) };
    if result != VK_SUCCESS && result != VK_INCOMPLETE {
        return Err(InferError::Vulkan(format!(
            "Vulkan: vkEnumeratePhysicalDevices failed with VkResult {result}"
        )));
    }
    handles.truncate(count as usize);
    let mut devices = Vec::with_capacity(handles.len());
    for (index, handle) in handles.into_iter().enumerate() {
        if handle.is_null() {
            continue;
        }
        // The VkPhysicalDeviceProperties prefix we read ends at deviceName:
        // apiVersion, driverVersion, vendorID, deviceID, deviceType, name[256].
        let mut properties = [0u64; 128];
        // SAFETY: the buffer is 1024 bytes, 8-byte aligned, and larger than
        // the structure written by the entry point.
        unsafe {
            (api.get_physical_device_properties)(handle, properties.as_mut_ptr() as *mut c_void);
        }
        // SAFETY: the buffer lives for the whole loop iteration.
        let bytes = unsafe { std::slice::from_raw_parts(properties.as_ptr() as *const u8, 1024) };
        let api_version = read_u32(bytes, 0);
        let vendor_id = read_u32(bytes, 8);
        let device_id = read_u32(bytes, 12);
        let device_type = read_u32(bytes, 16);
        let name = device_name_of(bytes);
        let queue_family = compute_queue_family(api, handle)?;
        let (memory_types, total_device_local_bytes) = memory_properties(api, handle);
        let is_software = device_type == 4 || is_software_name(&name);
        devices.push(RawDevice {
            handle,
            info: DeviceInfo {
                index,
                name,
                vendor_id,
                device_id,
                device_type,
                api_version,
                is_software,
                compute_queue_family: queue_family,
                total_device_local_bytes,
            },
            memory_types,
        });
    }
    Ok(devices)
}

/// RAII guard of a `VkInstance`.
pub(crate) struct InstanceGuard {
    pub api: &'static VulkanApi,
    pub raw: Instance,
}

impl InstanceGuard {
    pub(crate) fn create(api: &'static VulkanApi) -> Result<Self, InferError> {
        let application_name = b"helios-infer\0";
        let engine_name = b"helios-infer\0";
        let application = VkApplicationInfo {
            s_type: VK_STRUCTURE_TYPE_APPLICATION_INFO,
            p_next: ptr::null(),
            p_application_name: application_name.as_ptr() as *const c_char,
            application_version: 1,
            p_engine_name: engine_name.as_ptr() as *const c_char,
            engine_version: 1,
            // VK_MAKE_VERSION(1, 0, 0): API version 1.0.
            api_version: 1 << 22,
        };
        let create = VkInstanceCreateInfo {
            s_type: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            p_application_info: &application,
            enabled_layer_count: 0,
            pp_enabled_layer_names: ptr::null(),
            enabled_extension_count: 0,
            pp_enabled_extension_names: ptr::null(),
        };
        let mut raw: Instance = ptr::null_mut();
        // SAFETY: the create info points to live stack structures and the
        // output handle is valid for the call.
        let result = unsafe { (api.create_instance)(&create, ptr::null(), &mut raw) };
        if result != VK_SUCCESS {
            return Err(InferError::Vulkan(format!(
                "Vulkan: vkCreateInstance failed with VkResult {result}"
            )));
        }
        if raw.is_null() {
            return Err(InferError::Vulkan(
                "Vulkan: vkCreateInstance answered no instance".to_string(),
            ));
        }
        Ok(Self { api, raw })
    }
}

impl Drop for InstanceGuard {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: the instance was created by this guard and no other
            // resource outlives the guard.
            unsafe { (self.api.destroy_instance)(self.raw, ptr::null()) };
        }
    }
}

/// RAII guard of a `VkDevice` plus its compute queue and memory types.
pub(crate) struct DeviceGuard {
    pub api: &'static VulkanApi,
    pub raw: Device,
    pub queue: Queue,
    pub queue_family: u32,
    pub memory_types: Vec<u32>,
    pub total_device_local_bytes: u64,
}

impl DeviceGuard {
    pub(crate) fn create(
        api: &'static VulkanApi,
        physical: PhysicalDevice,
        queue_family: u32,
        memory_types: Vec<u32>,
        total_device_local_bytes: u64,
    ) -> Result<Self, InferError> {
        let priority: f32 = 1.0;
        let queue_create = VkDeviceQueueCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            queue_family_index: queue_family,
            queue_count: 1,
            p_queue_priorities: &priority,
        };
        let create = VkDeviceCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            queue_create_info_count: 1,
            p_queue_create_infos: &queue_create,
            enabled_layer_count: 0,
            pp_enabled_layer_names: ptr::null(),
            enabled_extension_count: 0,
            pp_enabled_extension_names: ptr::null(),
            p_enabled_features: ptr::null(),
        };
        let mut raw: Device = ptr::null_mut();
        // SAFETY: the create info points to live stack structures and the
        // output handle is valid for the call.
        let result = unsafe { (api.create_device)(physical, &create, ptr::null(), &mut raw) };
        if result != VK_SUCCESS {
            return Err(InferError::Vulkan(format!(
                "Vulkan: vkCreateDevice failed with VkResult {result}"
            )));
        }
        if raw.is_null() {
            return Err(InferError::Vulkan(
                "Vulkan: vkCreateDevice answered no device".to_string(),
            ));
        }
        let mut guard = Self {
            api,
            raw,
            queue: ptr::null_mut(),
            queue_family,
            memory_types,
            total_device_local_bytes,
        };
        let mut queue: Queue = ptr::null_mut();
        // SAFETY: the device is live and the queue handle is valid.
        unsafe { (api.get_device_queue)(raw, queue_family, 0, &mut queue) };
        if queue.is_null() {
            return Err(InferError::Vulkan(
                "Vulkan: vkGetDeviceQueue answered no queue".to_string(),
            ));
        }
        guard.queue = queue;
        Ok(guard)
    }
}

impl Drop for DeviceGuard {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: every child object is dropped before this guard.
            unsafe {
                (self.api.device_wait_idle)(self.raw);
                (self.api.destroy_device)(self.raw, ptr::null());
            }
        }
    }
}

fn selector_from_env() -> Option<String> {
    match std::env::var(DEVICE_ENV) {
        Ok(value) => {
            let trimmed = value.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            }
        }
        Err(_) => None,
    }
}

fn resolve_selector(explicit: Option<&str>) -> Option<String> {
    match explicit {
        Some(value) => {
            let trimmed = value.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            }
        }
        None => selector_from_env(),
    }
}

fn list_names(devices: &[RawDevice]) -> String {
    devices
        .iter()
        .map(|device| format!("{}: {}", device.info.index, device.info.name))
        .collect::<Vec<_>>()
        .join(", ")
}

fn device_rank(info: &DeviceInfo) -> u8 {
    match info.device_type {
        2 => 0,
        1 => 1,
        3 => 2,
        _ => 3,
    }
}

fn name_carries_number(name: &str, number: usize) -> bool {
    let mut digits = String::new();
    for character in name.chars() {
        if character.is_ascii_digit() {
            digits.push(character);
        } else if !digits.is_empty() {
            let run = std::mem::take(&mut digits);
            if run.len() >= 2 && run.parse::<usize>() == Ok(number) {
                return true;
            }
        }
    }
    digits.len() >= 2 && digits.parse::<usize>() == Ok(number)
}

fn choose_device(devices: &[RawDevice], selector: Option<&str>) -> Result<usize, InferError> {
    if devices.is_empty() {
        return Err(InferError::Vulkan(
            "Vulkan: the loader reported no physical device".to_string(),
        ));
    }
    let available = list_names(devices);
    if let Some(selector) = selector {
        if let Ok(index) = selector.parse::<usize>() {
            for (position, device) in devices.iter().enumerate() {
                if device.info.index == index {
                    if device.info.compute_queue_family.is_none() {
                        return Err(InferError::Vulkan(format!(
                            "Vulkan: device {index} (`{}`) has no compute queue; available: {available}",
                            device.info.name
                        )));
                    }
                    return Ok(position);
                }
            }
            let mut matches = devices
                .iter()
                .enumerate()
                .filter(|(_, device)| {
                    device.info.compute_queue_family.is_some() && !device.info.is_software
                })
                .filter(|(_, device)| name_carries_number(&device.info.name, index));
            if let Some((position, _)) = matches.next() {
                if matches.next().is_some() {
                    return Err(InferError::Vulkan(format!(
                        "Vulkan: the selector `{selector}` is ambiguous: more than one device name carries the number {index}; available: {available}"
                    )));
                }
                return Ok(position);
            }
            return Err(InferError::Vulkan(format!(
                "Vulkan: no device at index {index} and no device name carries `{selector}`; available: {available}"
            )));
        }
        let needle = selector.to_ascii_lowercase();
        for (position, device) in devices.iter().enumerate() {
            if device.info.compute_queue_family.is_none() {
                continue;
            }
            if device.info.name.to_ascii_lowercase().contains(&needle) {
                return Ok(position);
            }
        }
        return Err(InferError::Vulkan(format!(
            "Vulkan: no device matches `{selector}`; available: {available}"
        )));
    }
    let mut best: Option<(u8, usize)> = None;
    for (position, device) in devices.iter().enumerate() {
        if device.info.compute_queue_family.is_none() || device.info.is_software {
            continue;
        }
        let rank = device_rank(&device.info);
        if best.is_none_or(|(current, _)| rank < current) {
            best = Some((rank, position));
        }
    }
    if let Some((_, position)) = best {
        return Ok(position);
    }
    Err(InferError::Vulkan(format!(
        "Vulkan: only software devices are available ({available}); set {DEVICE_ENV} to one of them explicitly"
    )))
}

/// Open the selected physical device and create its compute device.
///
/// Returns the instance guard, the device guard and the device facts. The
/// caller must keep the device guard dropped before the instance guard (declare
/// the device field before the instance field).
pub(crate) fn open_device(
    selector: Option<&str>,
) -> Result<(InstanceGuard, DeviceGuard, DeviceInfo), InferError> {
    let api = api()?;
    let instance = InstanceGuard::create(api)?;
    let devices = physical_devices(api, instance.raw)?;
    let resolved = resolve_selector(selector);
    let position = choose_device(&devices, resolved.as_deref())?;
    let Some(raw_device) = devices.get(position) else {
        return Err(InferError::Vulkan(
            "Vulkan: the selected device disappeared".to_string(),
        ));
    };
    let queue_family = raw_device.info.compute_queue_family.ok_or_else(|| {
        InferError::Vulkan(format!(
            "Vulkan: device `{}` has no compute queue",
            raw_device.info.name
        ))
    })?;
    let device = DeviceGuard::create(
        api,
        raw_device.handle,
        queue_family,
        raw_device.memory_types.clone(),
        raw_device.info.total_device_local_bytes,
    )?;
    Ok((instance, device, raw_device.info.clone()))
}

/// The facts of every physical device reported by Vulkan, in enumeration
/// order. The default CPU path never calls this function.
pub fn probe_devices() -> Result<Vec<DeviceInfo>, InferError> {
    let api = api()?;
    let instance = InstanceGuard::create(api)?;
    let devices = physical_devices(api, instance.raw)?;
    Ok(devices.into_iter().map(|device| device.info).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fake_device(index: usize, name: &str, device_type: u32, is_software: bool) -> RawDevice {
        RawDevice {
            handle: ptr::null_mut(),
            info: DeviceInfo {
                index,
                name: name.to_string(),
                vendor_id: if name.contains("NVIDIA") {
                    0x10de
                } else {
                    0x1002
                },
                device_id: 0,
                device_type,
                api_version: 0,
                is_software,
                compute_queue_family: Some(0),
                total_device_local_bytes: 1024,
            },
            memory_types: vec![0],
        }
    }

    fn pair() -> Vec<RawDevice> {
        vec![
            fake_device(0, "NVIDIA GeForce RTX 4060 Ti", 2, false),
            fake_device(1, "AMD Radeon RX 6700 XT (RADV NAVI22)", 2, false),
        ]
    }

    #[test]
    fn device_selector_resolves_index_and_substring() {
        let devices = pair();
        assert_eq!(choose_device(&devices, Some("0")).expect("index 0"), 0);
        assert_eq!(choose_device(&devices, Some("1")).expect("index 1"), 1);
        assert_eq!(
            choose_device(&devices, Some("radeon")).expect("substring"),
            1
        );
        assert_eq!(
            choose_device(&devices, Some("4060")).expect("name number"),
            0
        );
        assert_eq!(choose_device(&devices, None).expect("default"), 0);
    }

    #[test]
    fn device_selector_fails_closed_on_unknown_or_out_of_range() {
        let devices = pair();
        for selector in ["2", "99", "missing-gpu"] {
            assert!(
                matches!(
                    choose_device(&devices, Some(selector)),
                    Err(InferError::Vulkan(_))
                ),
                "selector {selector:?} must fail closed"
            );
        }
        assert!(matches!(
            choose_device(&[], Some("0")),
            Err(InferError::Vulkan(_))
        ));
    }

    #[test]
    fn software_only_devices_need_an_explicit_selector() {
        let devices = vec![fake_device(0, "llvmpipe", 4, true)];
        assert!(matches!(
            choose_device(&devices, None),
            Err(InferError::Vulkan(_))
        ));
        assert_eq!(
            choose_device(&devices, Some("llvmpipe")).expect("explicit software"),
            0
        );
    }
}
