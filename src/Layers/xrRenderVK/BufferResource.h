#pragma once

#include "xrCommon/xr_vector.h"
#include "xrCommon/xr_smart_pointers.h"
#include <vulkan/vulkan.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include "xrCommon/xr_string.h"

namespace nvrhi
{
class IBuffer;
class IDevice;
}

namespace xray::render::vulkan
{
struct BufferMemoryBlock;

struct BufferResourceDispatch
{
    PFN_vkCreateBuffer create_buffer{};
    PFN_vkDestroyBuffer destroy_buffer{};
    PFN_vkGetBufferMemoryRequirements get_buffer_memory_requirements{};
    PFN_vkAllocateMemory allocate_memory{};
    PFN_vkFreeMemory free_memory{};
    PFN_vkBindBufferMemory bind_buffer_memory{};
    PFN_vkMapMemory map_memory{};
    PFN_vkUnmapMemory unmap_memory{};
    nvrhi::IDevice* nvrhi_device{};
    uint32_t graphics_queue_family = VK_QUEUE_FAMILY_IGNORED;
    uint32_t compute_queue_family = VK_QUEUE_FAMILY_IGNORED;
    uint32_t transfer_queue_family = VK_QUEUE_FAMILY_IGNORED;
    bool buffer_device_address_enabled{};
    bool nvrhi_synchronization2_enabled{};
    VkMemoryPropertyFlags preferred_host_memory_properties{};
};

// A small mapped-buffer owner for host-visible coherent memory and an
// allocation owner for device-local buffers. Callers synchronize GPU use
// before modifying bytes that may still be read by an in-flight submission.
class BufferResource
{
public:
    BufferResource() = default;
    ~BufferResource();
    BufferResource(const BufferResource&) = delete;
    BufferResource& operator=(const BufferResource&) = delete;
    BufferResource(BufferResource&& other) noexcept;
    BufferResource& operator=(BufferResource&& other) noexcept;

    bool initialize(VkDevice device, VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags required_memory_properties,
        const VkPhysicalDeviceMemoryProperties& memory_properties, const BufferResourceDispatch& dispatch, xr_string& error, bool pooled = false,
        VkQueueFlags shared_queue_flags = 0, VkResult* allocation_result = nullptr);
    bool write(VkDeviceSize offset, const void* data, size_t size, xr_string& error);
    // Caller waits for the GPU write before reading coherent host memory.
    bool read(VkDeviceSize offset, void* data, size_t size, xr_string& error) const;
    void destroy();

    static uint64_t preferred_cached_allocations();

    VkBuffer handle() const
    {
        return m_buffer;
    }

    // Unlike Vulkan handle values, this identity is unique across reallocations.
    uint64_t allocation_id() const
    {
        return m_allocation_id;
    }

    // Borrowed from this owner; invalid after destroy or move.
    nvrhi::IBuffer* nvrhi_buffer() const
    {
        return m_nvrhi_buffer;
    }

    VkDeviceSize size() const
    {
        return m_size;
    }

    VkSharingMode sharing_mode() const
    {
        return m_sharing_mode;
    }

    const xr_vector<uint32_t>& sharing_queue_families() const
    {
        return m_sharing_queue_families;
    }

    bool host_visible() const
    {
        return m_mapped != nullptr;
    }

    // Borrowed coherent mapping. The caller synchronizes access and stays within size().
    void* mapped_data()
    {
        return m_mapped;
    }

private:
    VkDevice m_device = VK_NULL_HANDLE;
    VkBuffer m_buffer = VK_NULL_HANDLE;
    uint64_t m_allocation_id = 0;
    VkDeviceMemory m_memory = VK_NULL_HANDLE;
    VkSharingMode m_sharing_mode = VK_SHARING_MODE_EXCLUSIVE;
    xr_vector<uint32_t> m_sharing_queue_families;
    nvrhi::IBuffer* m_nvrhi_buffer{};
    VkDeviceSize m_size = 0;
    void* m_mapped = nullptr;
    xr_shared_ptr<BufferMemoryBlock> m_pool_block;
    VkDeviceSize m_pool_offset{};
    BufferResourceDispatch m_vk{};
};
} // namespace xray::render::vulkan
