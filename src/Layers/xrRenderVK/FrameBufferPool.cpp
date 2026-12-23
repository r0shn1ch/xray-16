#include "FrameBufferPool.h"
#include "xrCommon/xr_string.h"
#include "xrCommon/xr_smart_pointers.h"

namespace xray::render::vulkan
{
bool FrameBufferPool::initialize(VkDevice device, const VkPhysicalDeviceMemoryProperties& memory, const BufferResourceDispatch& dispatch)
{
    reset();
    if (!device ||
        !dispatch.create_buffer ||
        !dispatch.destroy_buffer ||
        !dispatch.get_buffer_memory_requirements ||
        !dispatch.allocate_memory ||
        !dispatch.free_memory ||
        !dispatch.bind_buffer_memory ||
        !dispatch.map_memory ||
        !dispatch.unmap_memory)
        return false;
    m_device = device;
    m_memory = memory;
    m_dispatch = dispatch;
    return true;
}

bool FrameBufferPool::acquire(VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags required_memory_properties, bool pooled_memory,
    BufferResource*& buffer, xr_string& error, VkQueueFlags shared_queue_flags)
{
    buffer = nullptr;
    if (!m_device || !size || !usage)
    {
        error = "frame buffer pool needs an initialized device, size and usage";
        return false;
    }
    const Descriptor descriptor{ size, usage, required_memory_properties, pooled_memory, shared_queue_flags };
    VkResult allocation_result{};
    const auto compatible = [](const Descriptor& existing, const Descriptor& request)
    {
        return existing.supports(request);
    };
    const auto create = [&]() -> xr_unique_ptr<BufferResource>
    {
        auto resource = xr_make_unique<BufferResource>();
        if (!resource
                ->initialize(m_device, size, usage, required_memory_properties, m_memory, m_dispatch, error, pooled_memory, shared_queue_flags, &allocation_result))
            return {};
        return resource;
    };
    buffer = m_resources.acquire(descriptor, compatible, create);
    if (!buffer && allocation_result == VK_ERROR_OUT_OF_DEVICE_MEMORY && m_resources.evict_idle())
        buffer = m_resources.acquire(descriptor, compatible, create);
    if (!buffer)
        return false;
    error.clear();
    return true;
}

bool FrameBufferPool::release(BufferResource* buffer)
{
    return m_resources.release(buffer);
}

void FrameBufferPool::tick()
{
    m_resources.tick();
}

void FrameBufferPool::reset()
{
    m_resources.reset();
    m_device = VK_NULL_HANDLE;
    m_memory = {};
    m_dispatch = {};
}
} // namespace xray::render::vulkan
