#include "GpuParticleUniforms.h"
#include "GameDrawConstants.hpp"
#include "xrCommon/xr_string.h"
#include <algorithm>
#include <limits>

namespace xray::render::vulkan
{
bool GpuParticleUniforms::initialize(VkDevice device, const VkPhysicalDeviceLimits& limits,
    const VkPhysicalDeviceMemoryProperties& memory, const BufferResourceDispatch& dispatch,
    uint32_t entries, xr_string& error)
{
    destroy();
    const VkDeviceSize alignment = std::max<VkDeviceSize>(limits.minUniformBufferOffsetAlignment, 1);
    constexpr VkDeviceSize max_entry = sizeof(GameDrawConstants);
    if (!entries || limits.maxUniformBufferRange < max_entry ||
        alignment > std::numeric_limits<VkDeviceSize>::max() - max_entry + 1)
    { error = "invalid GPU particle uniform configuration"; return false; }
    m_stride = ((max_entry + alignment - 1) / alignment) * alignment;
    if (m_stride > std::numeric_limits<VkDeviceSize>::max() / entries)
    { error = "GPU particle uniform arena overflow"; destroy(); return false; }
    m_max_range = limits.maxUniformBufferRange;
    if (!m_buffer.initialize(device, m_stride * entries, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, memory, dispatch, error))
    { destroy(); return false; }
    error.clear(); return true;
}
bool GpuParticleUniforms::append(const void* data, size_t size, VkDescriptorBufferInfo& result, xr_string& error)
{
    if (!m_buffer.handle() || !data || !size || size > sizeof(GameDrawConstants) || size > m_max_range ||
        m_next > m_buffer.size() || m_stride > m_buffer.size() - m_next)
    { error = "GPU particle uniform arena exhausted or invalid"; return false; }
    if (!m_buffer.write(m_next, data, size, error)) return false;
    result = {m_buffer.handle(), m_next, size}; m_next += m_stride; error.clear(); return true;
}
void GpuParticleUniforms::destroy()
{
    m_buffer.destroy(); m_stride = m_next = m_max_range = 0;
}
}
