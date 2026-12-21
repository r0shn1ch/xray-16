#include "RaySurface.h"
#include "xrCommon/xr_string.h"
#include "CommandBarriers.h"
#include "RaySurfaceShaders.h"

namespace xray::render::vulkan
{
namespace
{
template <typename T>
T procedure(VkDevice device, PFN_vkGetDeviceProcAddr get, const char* name)
{
    return reinterpret_cast<T>(get(device, name));
}
}

bool RaySurfacePass::initialize(VkDevice device, PFN_vkGetDeviceProcAddr get, uint32_t frame_slots, const VkPhysicalDeviceLimits& limits,
    const VkPhysicalDeviceDescriptorIndexingProperties& indexing, const BindlessTextureTable& textures, VkPipelineCache cache, xr_string& error,
    nvrhi::IDevice* rhi)
{
    destroy();
    if (!device ||
        !get ||
        !frame_slots ||
        frame_slots > LevelRayScene::FrameSlots ||
        !limits.maxStorageBufferRange ||
        limits.maxPerStageDescriptorStorageBuffers < 6 ||
        limits.maxDescriptorSetStorageBuffers < 6 ||
        limits.maxBoundDescriptorSets < 2 ||
        indexing.maxPerStageDescriptorUpdateAfterBindStorageBuffers < 6 ||
        indexing.maxDescriptorSetUpdateAfterBindStorageBuffers < 6 ||
        indexing.maxPerStageUpdateAfterBindResources < 6 ||
        !textures.layout() ||
        !textures.set() ||
        !textures.capacity() ||
        textures.capacity() > indexing.maxPerStageDescriptorUpdateAfterBindSampledImages ||
        textures.capacity() > indexing.maxPerStageDescriptorUpdateAfterBindSamplers ||
        textures.capacity() > indexing.maxDescriptorSetUpdateAfterBindSampledImages ||
        textures.capacity() > indexing.maxDescriptorSetUpdateAfterBindSamplers ||
        textures.capacity() > indexing.maxPerStageUpdateAfterBindResources - 6)
    {
        error = "invalid ray surface pass configuration";
        return false;
    }
    max_storage_range_ = limits.maxStorageBufferRange;
    texture_set_ = textures.binding();
    texture_capacity_ = textures.capacity();
    barrier_ = procedure<PFN_vkCmdPipelineBarrier>(device, get, "vkCmdPipelineBarrier");
    const auto fail = [&](const char* message)
    {
        error = message;
        destroy();
        return false;
    };
    if (!barrier_)
        return fail("ray surface compute procedures unavailable");

    VkDescriptorSetLayoutBinding bindings[6]{};
    for (uint32_t i = 0; i < 6; ++i)
    {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo set_info{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    set_info.bindingCount = 6;
    set_info.pBindings = bindings;
    if (!sets_.initialize(rhi, device, get, set_info, frame_slots, 3 * sizeof(uint32_t)))
        return fail("ray surface descriptor allocation failed");
    if (!kernel_.initialize(rhi, device, get, cache, sets_, 3 * sizeof(uint32_t), ray_surface_shaders::Reconstruct, sizeof(ray_surface_shaders::Reconstruct),
            error, {}, textures.layout()))
    {
        destroy();
        return false;
    }
    error.clear();
    return true;
}

bool RaySurfacePass::record(VkCommandBuffer command, uint32_t frame_slot, const LevelRayScene& scene, const BufferResource& rays, const BufferResource& hits,
    const BufferResource& surfaces, uint32_t count, xr_string& error) const
{
    if (!kernel_ || !command || frame_slot >= sets_.size() || frame_slot >= LevelRayScene::FrameSlots || (uint64_t(count) + 63) / 64 > uint64_t(65535) * 65535)
    {
        error = "invalid ray surface dispatch";
        return false;
    }
    if (!count)
    {
        error.clear();
        return true;
    }
    const BufferResource* buffers[]{ &rays, &hits, &scene.hit_batch_buffer(), &scene.hit_geometry_buffer(), &scene.texture_transform_buffer(frame_slot),
        &surfaces };
    const VkDeviceSize ranges[]{ VkDeviceSize(count) * sizeof(RayQueryInput), VkDeviceSize(count) * sizeof(RayQueryHit), buffers[2]->size(), buffers[3]->size(),
        buffers[4]->size(), VkDeviceSize(count) * sizeof(RaySurface) };
    VkDescriptorBufferInfo infos[6]{};
    for (uint32_t i = 0; i < 6; ++i)
    {
        if (!buffers[i]->handle() || !ranges[i] || ranges[i] > buffers[i]->size() || ranges[i] > max_storage_range_)
        {
            error = "ray surface buffer missing or exceeds storage descriptor range";
            return false;
        }
        infos[i] = { buffers[i]->handle(), 0, ranges[i] };
    }
    const auto binding = sets_.update(frame_slot, infos);
    const uint32_t groups = static_cast<uint32_t>((uint64_t(count) + 63) / 64);
    const uint32_t groups_x = groups < 65535u ? groups : 65535u;
    const uint32_t constants[]{ count, groups_x, texture_capacity_ };
    kernel_.record(command, binding, constants, groups_x, (groups + groups_x - 1) / groups_x, true, texture_set_);
    VkMemoryBarrier barrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_HOST_READ_BIT;
    rhi_commands::barriers(barrier_, command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, 0, 1,
        &barrier, 0, nullptr, 0, nullptr);
    error.clear();
    return true;
}

void RaySurfacePass::destroy()
{
    kernel_.destroy();

    sets_.clear();
    max_storage_range_ = 0;
    texture_set_ = VK_NULL_HANDLE;
    texture_capacity_ = 0;
}
} // namespace xray::render::vulkan
