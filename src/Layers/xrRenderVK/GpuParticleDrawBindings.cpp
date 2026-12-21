#include "GpuParticleDrawBindings.h"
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
        limits.maxUniformBufferRange < 256)
    {
        error = "device limits do not support GPU particle draw bindings";
        return false;
    }
    bind_ = reinterpret_cast<PFN_vkCmdBindDescriptorSets>(get(device, "vkCmdBindDescriptorSets"));
    if (!bind_)
    {
        error = "GPU particle draw binding procedures unavailable";
        destroy();
        return false;
    }
    device_ = device;
    max_storage_ = limits.maxStorageBufferRange;
    max_uniform_ = limits.maxUniformBufferRange;
    uniform_alignment_ = std::max<VkDeviceSize>(limits.minUniformBufferOffsetAlignment, 1);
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
    if (!sets_.initialize(rhi, device, get, li, slots, 0))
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
    if (!device_ ||
        !command ||
        !pipeline_layout ||
        slot >= sets_.size() ||
        !params.buffer ||
        params.range < sizeof(GpuParticleDrawParams) ||
        params.range > max_uniform_ ||
        params.offset % uniform_alignment_ ||
        !material_params.buffer ||
        material_params.range < 256 ||
        material_params.range > max_uniform_ ||
        material_params.offset % uniform_alignment_ ||
        (lighting.buffer && (!lighting.range || lighting.range > max_uniform_ || lighting.offset % uniform_alignment_)))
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
        if (!buffer.handle() || !buffer.size() || buffer.size() > max_storage_)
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
    const auto binding = sets_.update(slot, infos);
    rhi_commands::sets(bind_, command, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout, 1, 1, &binding.set, 0, nullptr, &binding.owner);
    error.clear();
    return true;
}

void GpuParticleDrawBindings::destroy()
{
    device_ = VK_NULL_HANDLE;
    sets_.clear();
    max_storage_ = max_uniform_ = uniform_alignment_ = 0;
}
} // namespace xray::render::vulkan
