#pragma once

#include "BufferResource.h"
#include "../xrRenderGraph/ResourcePool.h"

#include "xrCommon/xr_string.h"

namespace xray::render::vulkan
{
// Exact-match pool for frame-graph buffer resources. Call release only after
// the last GPU use completes; tick evicts released buffers after four frames.
class FrameBufferPool
{
public:
    FrameBufferPool() = default;

    ~FrameBufferPool()
    {
        reset();
    }

    FrameBufferPool(const FrameBufferPool&) = delete;
    FrameBufferPool& operator=(const FrameBufferPool&) = delete;

    bool initialize(VkDevice device, const VkPhysicalDeviceMemoryProperties& memory, const BufferResourceDispatch& dispatch);

    bool initialized() const
    {
        return m_device != VK_NULL_HANDLE;
    }

    bool acquire(VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags required_memory_properties, bool pooled_memory, BufferResource*& buffer,
        xr_string& error, VkQueueFlags shared_queue_flags = 0);
    bool release(BufferResource* buffer);

    VkDeviceSize idle_bytes() const
    {
        VkDeviceSize bytes = 0;
        m_resources.visit_idle(
            [&](const BufferResource& buffer)
            {
                bytes += buffer.size();
            });
        return bytes;
    }

    bool trim()
    {
        return m_resources.evict_idle();
    }

    void tick();
    void reset();

private:
    struct Descriptor
    {
        VkDeviceSize size{};
        VkBufferUsageFlags usage{};
        VkMemoryPropertyFlags memory_properties{};
        bool pooled_memory{};
        VkQueueFlags shared_queue_flags{};

        bool operator==(const Descriptor& other) const
        {
            return size == other.size &&
                usage == other.usage &&
                memory_properties == other.memory_properties &&
                pooled_memory == other.pooled_memory &&
                shared_queue_flags == other.shared_queue_flags;
        }

        bool supports(const Descriptor& request) const
        {
            return size == request.size &&
                (usage & request.usage) == request.usage &&
                memory_properties == request.memory_properties &&
                pooled_memory == request.pooled_memory &&
                shared_queue_flags == request.shared_queue_flags;
        }
    };

    VkDevice m_device{};
    VkPhysicalDeviceMemoryProperties m_memory{};
    BufferResourceDispatch m_dispatch{};
    framegraph::ResourcePool<Descriptor, BufferResource> m_resources;
};
} // namespace xray::render::vulkan
