#pragma once
#include "BufferResource.h"
#include "xrCommon/xr_string.h"

namespace xray::render::vulkan
{
// Host-coherent per-frame uniform arena. Reset only after its frame fence.
class GpuParticleUniforms
{
public:
    bool initialize(VkDevice device, const VkPhysicalDeviceLimits& limits,
        const VkPhysicalDeviceMemoryProperties& memory, const BufferResourceDispatch& dispatch,
        uint32_t entries, xr_string& error);
    bool append(const void* data, size_t size, VkDescriptorBufferInfo& result, xr_string& error);
    void reset() { m_next = 0; }
    void destroy();
private:
    BufferResource m_buffer;
    VkDeviceSize m_stride{}, m_next{}, m_max_range{};
};
}
