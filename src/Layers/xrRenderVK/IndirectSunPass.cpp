#include "IndirectSunPass.h"
#include "xrCommon/xr_string.h"
#include "CommandBarriers.h"
#include "IndirectSunShaders.h"
#include <cstring>

namespace xray::render::vulkan
{
namespace
{
template <class T>
T proc(VkDevice d, PFN_vkGetDeviceProcAddr get, const char* name)
{
    return reinterpret_cast<T>(get(d, name));
}
}

bool IndirectSunPass::initialize(VkDevice device, PFN_vkGetDeviceProcAddr get, uint32_t slots, VkDeviceSize max_storage_range, VkPipelineCache cache,
    xr_string& error, nvrhi::IDevice* rhi)
{
    destroy();
    if (!device || !get || !slots || slots > 16 || !max_storage_range)
    {
        error = "invalid indirect sun pass configuration";
        return false;
    }
    m_max_storage_range = max_storage_range;
    m_barrier = proc<PFN_vkCmdPipelineBarrier>(device, get, "vkCmdPipelineBarrier");
    auto fail = [&](const char* why)
    {
        error = why;
        destroy();
        return false;
    };
    if (!m_barrier)
        return fail("indirect sun Vulkan procedures unavailable");
    const VkDescriptorSetLayoutBinding bindings[]{
        { 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        { 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr }
    };
    VkDescriptorSetLayoutCreateInfo set_info{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    set_info.bindingCount = 2;
    set_info.pBindings = bindings;
    if (!m_sets.initialize(rhi, device, get, set_info, slots, 32))
        return fail("indirect sun descriptor allocation failed");
    if (!m_kernel.initialize(rhi, device, get, cache, m_sets, 32, indirect_sun_shaders::Generate, sizeof(indirect_sun_shaders::Generate), error))
    {
        destroy();
        return false;
    }
    error.clear();
    return true;
}

bool IndirectSunPass::record(VkCommandBuffer command, uint32_t slot, const BufferResource& surfaces, const BufferResource& rays, uint32_t count,
    const float* direction, xr_string& error) const
{
    const VkDeviceSize surface_bytes = VkDeviceSize(count) * sizeof(RaySurface);
    const VkDeviceSize ray_bytes = VkDeviceSize(count) * sizeof(RayQueryInput);
    if (!m_kernel ||
        !command ||
        slot >= m_sets.size() ||
        !direction ||
        !surfaces.handle() ||
        !rays.handle() ||
        surface_bytes > surfaces.size() ||
        ray_bytes > rays.size() ||
        surface_bytes > m_max_storage_range ||
        ray_bytes > m_max_storage_range ||
        (uint64_t(count) + 63) / 64 > uint64_t(65535) * 65535)
    {
        error = "invalid indirect sun buffers or dispatch";
        return false;
    }
    if (!count)
    {
        error.clear();
        return true;
    }
    const VkDescriptorBufferInfo infos[]{
        { surfaces.handle(), 0, surface_bytes },
        {     rays.handle(), 0,     ray_bytes }
    };
    const auto binding = m_sets.update(slot, infos);
    uint32_t groups = static_cast<uint32_t>((uint64_t(count) + 63) / 64);
    uint32_t groups_x = groups < 65535u ? groups : 65535u;

    struct Constants
    {
        float direction[4];
        uint32_t count, groups_x, pad[2];
    } constants{};

    std::memcpy(constants.direction, direction, sizeof(constants.direction));
    constants.count = count;
    constants.groups_x = groups_x;
    m_kernel.record(command, binding, &constants, groups_x, (groups + groups_x - 1) / groups_x);
    VkMemoryBarrier barrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    rhi_commands::barriers(m_barrier, command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
    error.clear();
    return true;
}

void IndirectSunPass::destroy()
{
    m_kernel.destroy();
    m_max_storage_range = 0;
    m_sets.clear();
}
} // namespace xray::render::vulkan
