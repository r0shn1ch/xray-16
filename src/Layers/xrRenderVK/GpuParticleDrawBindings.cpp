#include "GpuParticleDrawBindings.h"
#include "GameDrawConstants.hpp"
#include "xrCommon/xr_string.h"
#include "NvrhiCommands.h"
#include <algorithm>

namespace xray::render::vulkan
{
bool GpuParticleDrawBindings::initialize(VkDevice device, PFN_vkGetDeviceProcAddr get, const VkPhysicalDeviceLimits& limits, uint32_t slots, xr_string& error,
    nvrhi::IDevice* rhi)
{
    destroy();
    if (!device ||
        !get ||
        !slots ||
        slots > 4096 ||
        limits.maxPerStageDescriptorStorageBuffers < 5 ||
        limits.maxDescriptorSetStorageBuffers < 5 ||
        limits.maxPerStageDescriptorUniformBuffers < 3 ||
        limits.maxDescriptorSetUniformBuffers < 3 ||
        !limits.maxStorageBufferRange ||
        limits.maxPerStageResources < 6 ||
        limits.maxUniformBufferRange < sizeof(GameDrawConstants))
    {
        error = "device limits do not support GPU particle draw bindings";
        return false;
    }
    m_bind = reinterpret_cast<PFN_vkCmdBindDescriptorSets>(get(device, "vkCmdBindDescriptorSets"));
    if (!m_bind)
    {
        error = "GPU particle draw binding procedures unavailable";
        destroy();
        return false;
    }
    m_device = device;
    m_max_storage = limits.maxStorageBufferRange;
    m_max_uniform = limits.maxUniformBufferRange;
    m_uniform_alignment = std::max<VkDeviceSize>(limits.minUniformBufferOffsetAlignment, 1);
    VkDescriptorSetLayoutBinding bindings[8]{};
    for (uint32_t i = 0; i < 8; ++i)
        bindings[i] = { i, i >= 5 ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
            VkShaderStageFlags(i >= 6 ? VK_SHADER_STAGE_FRAGMENT_BIT :
                    i == 5            ? VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT :
                                        VK_SHADER_STAGE_VERTEX_BIT),
            nullptr };
    VkDescriptorSetLayoutCreateInfo li{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    li.bindingCount = 8;
    li.pBindings = bindings;
    if (!m_sets.initialize(rhi, device, get, li, slots, 0))
    {
        error = "GPU particle draw descriptor allocation failed";
        destroy();
        return false;
    }
    error.clear();
    return true;
}

bool GpuParticleDrawBindings::bind(VkCommandBuffer command, VkPipelineLayout pipeline_layout, uint32_t slot, const GpuParticleBuffers& buffers,
    VkDescriptorBufferInfo params, VkDescriptorBufferInfo material_params, xr_string& error, VkDescriptorBufferInfo lighting) const
{
    if (!m_device ||
        !command ||
        !pipeline_layout ||
        slot >= m_sets.size() ||
        !params.buffer ||
        params.range < sizeof(GpuParticleDrawParams) ||
        params.range > m_max_uniform ||
        params.offset % m_uniform_alignment ||
        !material_params.buffer ||
        material_params.range < sizeof(GameDrawConstants) ||
        material_params.range > m_max_uniform ||
        material_params.offset % m_uniform_alignment ||
        (lighting.buffer && (!lighting.range || lighting.range > m_max_uniform || lighting.offset % m_uniform_alignment)))
    {
        error = "invalid GPU particle draw binding";
        return false;
    }
    const GpuParticleBuffers::Resource resources[]{ GpuParticleBuffers::Particles, GpuParticleBuffers::Emitters, GpuParticleBuffers::Programs,
        GpuParticleBuffers::Indices, GpuParticleBuffers::BucketOffsets };
    VkDescriptorBufferInfo infos[8]{};
    for (size_t i = 0; i < 5; ++i)
    {
        const auto& buffer = buffers.get(resources[i]);
        if (!buffer.handle() || !buffer.size() || buffer.size() > m_max_storage)
        {
            error = "invalid GPU particle draw buffer";
            return false;
        }
        infos[i] = { buffer.handle(), 0, buffer.size() };
    }
    infos[5] = params;
    infos[6] = material_params;
    // A non-direct pipeline does not consume lighting, but the shared
    // update template needs a valid uniform buffer in every slot.
    infos[7] = lighting.buffer ? lighting : material_params;
    const auto binding = m_sets.update(slot, infos);
    rhi_commands::sets(m_bind, command, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout, 1, 1, &binding.set, 0, nullptr, &binding.owner);
    error.clear();
    return true;
}

void GpuParticleDrawBindings::destroy()
{
    m_device = VK_NULL_HANDLE;
    m_sets.clear();
    m_max_storage = m_max_uniform = m_uniform_alignment = 0;
}
} // namespace xray::render::vulkan
