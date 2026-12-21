#pragma once
#include "UploadTimeline.h"
#include "xrCommon/xr_string.h"
#include "xrCommon/xr_vector.h"

#include "BufferResource.h"

namespace xray::render::vulkan
{
constexpr size_t MAX_PENDING_BUFFER_UPLOADS = 16;
constexpr VkDeviceSize MAX_PENDING_BUFFER_STAGING_BYTES = 64u * 1024u * 1024u;

struct BufferUploadDispatch
{
    BufferResourceDispatch buffer{};
    PFN_vkAllocateCommandBuffers allocate_command_buffers{};
    PFN_vkFreeCommandBuffers free_command_buffers{};
    PFN_vkBeginCommandBuffer begin_command_buffer{};
    PFN_vkEndCommandBuffer end_command_buffer{};
    PFN_vkCmdCopyBuffer cmd_copy_buffer{};
    PFN_vkCmdPipelineBarrier cmd_pipeline_barrier{};
    PFN_vkQueueSubmit queue_submit{};
    PFN_vkCreateFence create_fence{};
    PFN_vkDestroyFence destroy_fence{};
    PFN_vkGetFenceStatus get_fence_status{};
    PFN_vkWaitForFences wait_for_fences{};
    UploadTimeline timeline{};
};

struct PendingBufferUpload
{
    BufferResource staging;
    VkCommandBuffer command_buffer = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    uint64_t serial{};
};

enum class BufferUploadPath
{
    Staging,
    PreferUnifiedMemory,
};

// Writes a device-local destination, using a staging copy unless the caller
// requests a direct write and the buffer supports coherent unified memory.
// Submit consumers on the same queue after this upload, or provide external
// synchronization if another queue will use the destination. Keep the buffer
// alive while it is in use, and retire pending uploads before destroying the
// device or command pool. The allocated capacity is rounded up to Vulkan's
// four-byte buffer-copy alignment; any tail padding is zeroed.
bool upload_buffer(VkDevice device, VkQueue queue, VkCommandPool pool, const VkPhysicalDeviceMemoryProperties& memory_properties,
    const BufferUploadDispatch& dispatch, const void* data, size_t size, VkBufferUsageFlags usage, BufferResource& result,
    xr_vector<PendingBufferUpload>& pending_uploads, xr_string& error, bool pooled_destination = false, BufferUploadPath path = BufferUploadPath::Staging);
void collect_completed_buffer_uploads(VkDevice device, VkCommandPool pool, const BufferUploadDispatch& dispatch, xr_vector<PendingBufferUpload>& pending_uploads);
bool wait_for_buffer_uploads(VkDevice device, VkCommandPool pool, const BufferUploadDispatch& dispatch, xr_vector<PendingBufferUpload>& pending_uploads);
} // namespace xray::render::vulkan
