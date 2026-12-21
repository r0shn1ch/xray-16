#include "ReferencePathTracePass.h"
#include "xrCommon/xr_string.h"
#include "ReferencePathTraceShaders.h"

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

bool ReferencePathTracePass::initialize(VkDevice device, PFN_vkGetDeviceProcAddr get, uint32_t frame_slots, VkDeviceSize max_storage_range,
    VkPipelineCache cache, const BindlessTextureTable& textures, VkDescriptorSetLayout projection_layout, xr_string& error, nvrhi::IDevice* rhi)
{
    destroy();
    if (!device ||
        !get ||
        !frame_slots ||
        frame_slots > LevelRayScene::FrameSlots ||
        !max_storage_range ||
        !textures.layout() ||
        !textures.set() ||
        !textures.capacity())
    {
        error = "invalid reference path trace configuration";
        return false;
    }
    device_ = device;
    max_storage_range_ = max_storage_range;
    texture_set_ = textures.binding();
    texture_capacity_ = textures.capacity();
    if (!projection_layout)
    {
        if (!projection_fallback_.initialize(device, get, 1, error, 0, rhi))
        {
            destroy();
            return false;
        }
        projection_layout = projection_fallback_.layout();
    }
    update_sets_ = procedure<PFN_vkUpdateDescriptorSets>(device, get, "vkUpdateDescriptorSets");
    const auto fail = [&](const char* message)
    {
        error = message;
        destroy();
        return false;
    };
    if (!update_sets_)
        return fail("reference path trace Vulkan procedures unavailable");

    VkDescriptorSetLayoutBinding bindings[11]{};
    bindings[0] = { 0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr };
    for (uint32_t i = 1; i < 10; ++i)
    {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    bindings[10] = { 10, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr };
    VkDescriptorSetLayoutCreateInfo set_info{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    set_info.bindingCount = 11;
    set_info.pBindings = bindings;
    if (!sets_.initialize(rhi, device, get, set_info, frame_slots, sizeof(ReferencePathTraceParameters)))
        return fail("reference path trace descriptor allocation failed");

    if (!kernel_.initialize(rhi, device, get, cache, sets_, sizeof(ReferencePathTraceParameters), reference_path_trace_shaders::Trace,
            sizeof(reference_path_trace_shaders::Trace), error, {}, textures.layout(), projection_layout))
    {
        destroy();
        return false;
    }
    error.clear();
    return true;
}

bool ReferencePathTracePass::record(VkCommandBuffer command, uint32_t frame_slot, const LevelRayScene& scene, const BufferResource& primary_rays,
    const BufferResource& primary_surfaces, const BufferResource& previous_history, const BufferResource& next_history, const BufferResource& local_lights,
    TableBinding projection_set, VkImageView motion_view, VkSampler motion_sampler, const BufferResource& radiance,
    const ReferencePathTraceParameters& parameters, xr_string& error) const
{
    const uint32_t count = parameters.dimensions[0];
    if (!kernel_ ||
        !command ||
        frame_slot >= sets_.size() ||
        frame_slot >= LevelRayScene::FrameSlots ||
        !scene.handle() ||
        !texture_set_ ||
        !texture_capacity_ ||
        !primary_rays.handle() ||
        !primary_surfaces.handle() ||
        !radiance.handle() ||
        !scene.hit_batch_buffer().handle() ||
        !scene.hit_geometry_buffer().handle() ||
        !scene.texture_transform_buffer(frame_slot).handle() ||
        !previous_history.handle() ||
        !next_history.handle() ||
        !local_lights.handle() ||
        !motion_view ||
        !motion_sampler ||
        parameters.dimensions[2] != texture_capacity_ ||
        parameters.dimensions[1] == 0 ||
        VkDeviceSize(count) * sizeof(RayQueryInput) > primary_rays.size() ||
        VkDeviceSize(count) * sizeof(RaySurface) > primary_surfaces.size() ||
        VkDeviceSize(count) * sizeof(ReferencePathTraceHistoryCell) > previous_history.size() ||
        VkDeviceSize(count) * sizeof(ReferencePathTraceHistoryCell) > next_history.size() ||
        VkDeviceSize(count) * sizeof(float) * 4 > radiance.size() ||
        VkDeviceSize(parameters.dimensions[1]) * 64 > UINT32_MAX)
    {
        error = "invalid reference path trace recording request";
        return false;
    }
    if (!count)
    {
        error.clear();
        return true;
    }

    const VkDescriptorBufferInfo infos[]{
        {                               primary_rays.handle(), 0,                 VkDeviceSize(count) * sizeof(RayQueryInput) },
        {                           primary_surfaces.handle(), 0,                    VkDeviceSize(count) * sizeof(RaySurface) },
        {                   scene.hit_batch_buffer().handle(), 0,                             scene.hit_batch_buffer().size() },
        {                scene.hit_geometry_buffer().handle(), 0,                          scene.hit_geometry_buffer().size() },
        { scene.texture_transform_buffer(frame_slot).handle(), 0,           scene.texture_transform_buffer(frame_slot).size() },
        {                                   radiance.handle(), 0,                     VkDeviceSize(count) * sizeof(float) * 4 },
        {                           previous_history.handle(), 0, VkDeviceSize(count) * sizeof(ReferencePathTraceHistoryCell) },
        {                               next_history.handle(), 0, VkDeviceSize(count) * sizeof(ReferencePathTraceHistoryCell) },
        {                               local_lights.handle(), 0,                                         local_lights.size() }
    };
    VkDescriptorImageInfo motion_info{ motion_sampler, motion_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    for (const auto& buffer : infos)
        if (!buffer.buffer || !buffer.range || buffer.range > max_storage_range_)
        {
            error = "reference path trace descriptor exceeds storage buffer limits";
            return false;
        }
    using Value = rhi_commands::DeferredValue;
    sets_.write(update_sets_, frame_slot,
        {
            {  0, scene.handle() },
            Value::storage(1, infos[0]), Value::storage(2, infos[1]), Value::storage(3, infos[2]), Value::storage(4, infos[3]),
            Value::storage(5, infos[4]), Value::storage(6, infos[5]), Value::storage(7, infos[6]), Value::storage(8, infos[7]), Value::storage(9, infos[8]),
            { 10,    motion_info }
    });
    const uint32_t groups_x = parameters.dimensions[1];
    const uint64_t groups = (uint64_t(count) + 63u) / 64u;
    const uint32_t groups_y = static_cast<uint32_t>((groups + groups_x - 1u) / groups_x);
    kernel_.record(command, sets_.binding(frame_slot), &parameters, groups_x, groups_y, true, texture_set_,
        projection_set ? projection_set : projection_fallback_.binding());
    error.clear();
    return true;
}

void ReferencePathTracePass::destroy()
{
    kernel_.destroy();

    sets_.clear();
    device_ = VK_NULL_HANDLE;
    max_storage_range_ = 0;
    texture_set_ = VK_NULL_HANDLE;
    texture_capacity_ = 0;
    projection_fallback_.destroy();
    update_sets_ = nullptr;
}
} // namespace xray::render::vulkan
