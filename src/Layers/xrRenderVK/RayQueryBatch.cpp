#include "RayQueryBatch.h"
#include "xrCommon/xr_string.h"
#include "CommandBarriers.h"
#include "RayQueryBatchShaders.h"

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

bool RayQueryBatch::initialize(VkDevice device, PFN_vkGetDeviceProcAddr get, uint32_t frame_slots, VkPipelineCache cache, const BindlessTextureTable& textures,
    xr_string& error, nvrhi::IDevice* rhi)
{
    destroy();
    if (!device || !get || !frame_slots || frame_slots > 16 || !textures.layout() || !textures.set() || !textures.capacity())
    {
        error = "ray query batch requires a device and frame slots";
        return false;
    }
    m_device = device;
    m_texture_set = textures.binding();
    m_texture_capacity = textures.capacity();
    m_update_sets = procedure<PFN_vkUpdateDescriptorSets>(device, get, "vkUpdateDescriptorSets");
    m_barrier = procedure<PFN_vkCmdPipelineBarrier>(device, get, "vkCmdPipelineBarrier");
    const auto fail = [&](const char* message)
    {
        error = message;
        destroy();
        return false;
    };
    if (!m_update_sets || !m_barrier)
        return fail("ray query compute procedures unavailable");

    const VkDescriptorSetLayoutBinding bindings[]{
        { 0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        { 1,             VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        { 2,             VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        { 3,             VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        { 4,             VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        { 5,             VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr }
    };
    VkDescriptorSetLayoutCreateInfo set_info{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    set_info.bindingCount = 6;
    set_info.pBindings = bindings;
    if (!m_sets.initialize(rhi, device, get, set_info, frame_slots, 3 * sizeof(uint32_t)))
        return fail("ray query descriptor allocation failed");
    if (!m_kernel.initialize(rhi, device, get, cache, m_sets, 3 * sizeof(uint32_t), ray_query_batch_shaders::Query, sizeof(ray_query_batch_shaders::Query), error,
            {}, textures.layout()))
    {
        destroy();
        return false;
    }
    error.clear();
    return true;
}

bool RayQueryBatch::record(VkCommandBuffer command, uint32_t frame_slot, const LevelRayScene& scene, const BufferResource& rays, const BufferResource& hits,
    uint32_t ray_count, xr_string& error) const
{
    if (!ready() ||
        !command ||
        frame_slot >= m_sets.size() ||
        frame_slot >= LevelRayScene::FRAME_SLOTS ||
        !scene.handle() ||
        !m_texture_set ||
        !m_texture_capacity ||
        !rays.handle() ||
        !hits.handle() ||
        !scene.hit_batch_buffer().handle() ||
        !scene.hit_geometry_buffer().handle() ||
        VkDeviceSize(ray_count) * sizeof(RayQueryInput) > rays.size() ||
        VkDeviceSize(ray_count) * sizeof(RayQueryHit) > hits.size() ||
        (uint64_t(ray_count) + 63) / 64 > uint64_t(MAX_GROUPS_X) * 65535)
    {
        error = "invalid ray query batch recording request";
        return false;
    }
    if (!ray_count)
    {
        error.clear();
        return true;
    }
    VkDescriptorBufferInfo ray_info{ rays.handle(), 0, VkDeviceSize(ray_count) * sizeof(RayQueryInput) };
    VkDescriptorBufferInfo hit_info{ hits.handle(), 0, VkDeviceSize(ray_count) * sizeof(RayQueryHit) };
    VkDescriptorBufferInfo batch_info{ scene.hit_batch_buffer().handle(), 0, scene.hit_batch_buffer().size() };
    VkDescriptorBufferInfo geometry_info{ scene.hit_geometry_buffer().handle(), 0, scene.hit_geometry_buffer().size() };
    VkDescriptorBufferInfo transforms_info{ scene.texture_transform_buffer(frame_slot).handle(), 0, scene.texture_transform_buffer(frame_slot).size() };
    using Value = rhi_commands::DeferredValue;
    m_sets.write(m_update_sets, frame_slot,
        {
            { 0, scene.handle() },
            Value::storage(1, ray_info), Value::storage(2, hit_info), Value::storage(3, batch_info), Value::storage(4, geometry_info),
            Value::storage(5, transforms_info)
    });
    const uint32_t groups = static_cast<uint32_t>((uint64_t(ray_count) + 63) / 64);
    const uint32_t groups_x = groups < MAX_GROUPS_X ? groups : MAX_GROUPS_X;
    const uint32_t groups_y = (groups + groups_x - 1) / groups_x;
    const uint32_t constants[]{ ray_count, m_texture_capacity, groups_x };
    m_kernel.record(command, m_sets.binding(frame_slot), constants, groups_x, groups_y, true, m_texture_set);
    VkMemoryBarrier barrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_HOST_READ_BIT;
    rhi_commands::barriers(m_barrier, command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, 0, 1,
        &barrier, 0, nullptr, 0, nullptr);
    error.clear();
    return true;
}

void RayQueryBatch::destroy()
{
    m_kernel.destroy();
    m_texture_set = VK_NULL_HANDLE;
    m_texture_capacity = 0;

    m_sets.clear();
    m_device = VK_NULL_HANDLE;
    m_update_sets = nullptr;
    m_barrier = nullptr;
}
} // namespace xray::render::vulkan
