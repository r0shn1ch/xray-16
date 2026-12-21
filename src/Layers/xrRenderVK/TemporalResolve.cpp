#include "TemporalResolve.h"
#include "xrCommon/xr_string.h"
#include "CommandBarriers.h"
#include "NvrhiCommands.h"
#include "TemporalResolveShaders.h"
#include "ComputePipeline.h"
#include "ShaderModule.h"
#include "xrCommon/xr_vector.h"
#include <algorithm>
#include <cmath>
#include <utility>

namespace xray::render::vulkan
{
namespace
{
template <typename T>
T procedure(VkDevice device, PFN_vkGetDeviceProcAddr get, pcstr name)
{
    return reinterpret_cast<T>(get(device, name));
}

struct Parameters
{
    float weight;
    uint32_t valid;
    uint32_t reprojected_depth;
    float current_x, current_y, previous_x, previous_y;
};

static_assert(sizeof(Parameters) == 28);
} // namespace

bool TemporalResolve::create_target(Target& target, const VkPhysicalDeviceMemoryProperties& memory, xr_string& error)
{
    VkImageCreateInfo info{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
    info.imageType = VK_IMAGE_TYPE_2D;
    info.format = VK_FORMAT_R16G16B16A16_SFLOAT;
    info.extent = { m_extent.width, m_extent.height, 1 };
    info.mipLevels = info.arrayLayers = 1;
    info.samples = VK_SAMPLE_COUNT_1_BIT;
    info.tiling = VK_IMAGE_TILING_OPTIMAL;
    info.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    m_sharing.apply(info);
    if (m_image_pool)
    {
        if (!m_image_pool->acquire(info, target.image, error, ImageOwner::History))
            return false;
    }
    else
    {
        if (m_images.create_image(m_device, &info, nullptr, &target.image) != VK_SUCCESS)
        {
            error = "temporal resolve image creation failed";
            return false;
        }
        VkMemoryRequirements requirements{};
        m_images.get_image_memory_requirements(m_device, target.image, &requirements);
        uint32_t type = UINT32_MAX;
        for (uint32_t i = 0; i < memory.memoryTypeCount; ++i)
            if ((requirements.memoryTypeBits & (1u << i)) && (memory.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
            {
                type = i;
                break;
            }
        if (type == UINT32_MAX)
        {
            error = "temporal resolve device memory unavailable";
            return false;
        }
        VkMemoryAllocateInfo allocation{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
        allocation.allocationSize = requirements.size;
        allocation.memoryTypeIndex = type;
        if (m_images.allocate_memory(m_device, &allocation, nullptr, &target.memory) != VK_SUCCESS ||
            m_images.bind_image_memory(m_device, target.image, target.memory, 0) != VK_SUCCESS)
        {
            error = "temporal resolve image allocation failed";
            return false;
        }
    }
    VkImageViewCreateInfo view{ VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
    view.image = target.image;
    view.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view.format = info.format;
    view.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
    if (m_images.create_image_view(m_device, &view, nullptr, &target.view) != VK_SUCCESS)
    {
        error = "temporal resolve image view creation failed";
        return false;
    }
    return true;
}

bool TemporalResolve::initialize(VkPhysicalDevice physical, VkDevice device, PFN_vkGetDeviceProcAddr get, VkExtent2D extent,
    const xr_vector<VkImageView>& scene_views, const xr_vector<VkImageView>& motion_views, const xr_vector<VkImageView>& depth_views,
    const VkPhysicalDeviceMemoryProperties& memory, const FrameDispatch& images, VkPipelineCache cache, xr_string& error, FrameImagePool* image_pool,
    bool reprojected_depth, bool indirect, bool upscale, FrameImageSharing sharing)
{
    destroy();
    m_reprojected_depth = reprojected_depth;
    m_indirect = indirect;
    m_upscale = upscale;
    m_sharing = std::move(sharing);
    if (!physical ||
        !device ||
        !get ||
        !extent.width ||
        !extent.height ||
        scene_views.empty() ||
        scene_views.size() != motion_views.size() ||
        scene_views.size() != depth_views.size() ||
        scene_views.size() > 16 ||
        std::any_of(scene_views.begin(), scene_views.end(),
            [](VkImageView view)
            {
                return !view;
            }) ||
        std::any_of(motion_views.begin(), motion_views.end(),
            [](VkImageView view)
            {
                return !view;
            }) ||
        std::any_of(depth_views.begin(), depth_views.end(),
            [](VkImageView view)
            {
                return !view;
            }) ||
        !images.get_format_properties ||
        !images.create_image ||
        !images.destroy_image ||
        !images.get_image_memory_requirements ||
        !images.allocate_memory ||
        !images.free_memory ||
        !images.bind_image_memory ||
        !images.create_image_view ||
        !images.destroy_image_view)
    {
        error = "temporal resolve requires scene, motion, depth and image procedures";
        return false;
    }
    VkFormatProperties support{};
    images.get_format_properties(physical, VK_FORMAT_R16G16B16A16_SFLOAT, &support);
    const VkFormatFeatureFlags required =
        VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | (indirect ? 0 : VK_FORMAT_FEATURE_BLIT_SRC_BIT);
    if ((support.optimalTilingFeatures & required) != required)
    {
        error = "RGBA16F temporal history format features unavailable";
        return false;
    }
    m_device = device;
    m_extent = extent;
    m_images = images;
    m_image_pool = image_pool;
    auto create_sampler = procedure<PFN_vkCreateSampler>(device, get, "vkCreateSampler");
    m_destroy_sampler = procedure<PFN_vkDestroySampler>(device, get, "vkDestroySampler");
    auto update_sets = procedure<PFN_vkUpdateDescriptorSets>(device, get, "vkUpdateDescriptorSets");
    m_barrier = procedure<PFN_vkCmdPipelineBarrier>(device, get, "vkCmdPipelineBarrier");
    const auto fail = [&](pcstr message)
    {
        error = message;
        destroy();
        return false;
    };
    if (!create_sampler || !m_destroy_sampler || !update_sets || !m_barrier)
        return fail("temporal resolve compute procedures unavailable");
    for (Target& target : m_targets)
        if (!create_target(target, memory, error))
        {
            destroy();
            return false;
        }
    VkSamplerCreateInfo sampler{ VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
    sampler.magFilter = sampler.minFilter = VK_FILTER_NEAREST;
    sampler.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sampler.addressModeU = sampler.addressModeV = sampler.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sampler.maxLod = VK_LOD_CLAMP_NONE;
    if (create_sampler(m_device, &sampler, nullptr, &m_sampler) != VK_SUCCESS)
        return fail("temporal resolve sampler creation failed");
    const VkDescriptorSetLayoutBinding bindings[]{
        { 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        { 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        { 2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        { 3,          VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        { 4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr }
    };
    VkDescriptorSetLayoutCreateInfo set_info{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    set_info.bindingCount = 5;
    set_info.pBindings = bindings;
    const uint32_t count = uint32_t(scene_views.size() * 2);
    if (!m_sets.initialize(images.compute_device, m_device, get, set_info, count, sizeof(Parameters)))
        return fail("TemporalResolve descriptor allocation failed");
    if (!m_pipeline.initialize(images.compute_device, m_device, get, cache, m_sets, sizeof(Parameters), temporal_resolve_shaders::Resolve,
            sizeof(temporal_resolve_shaders::Resolve), error))
    {
        destroy();
        return false;
    }
    for (uint32_t image = 0; image < scene_views.size(); ++image)
        for (uint32_t output = 0; output < 2; ++output)
        {
            const VkDescriptorImageInfo infos[]{
                {       m_sampler,        scene_views[image], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
                {       m_sampler,       motion_views[image], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
                {       m_sampler, m_targets[output ^ 1].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
                { VK_NULL_HANDLE,     m_targets[output].view,                  VK_IMAGE_LAYOUT_GENERAL },
                {       m_sampler,        depth_views[image], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL }
            };
            m_sets.write(update_sets, image * 2 + output,
                {
                    { 0, infos[0] },
                    { 1, infos[1] },
                    { 2, infos[2] },
                    { 3, infos[3], VK_DESCRIPTOR_TYPE_STORAGE_IMAGE },
                    { 4, infos[4] }
            });
        }
    reset_history();
    m_output_slot = 0;
    error.clear();
    return true;
}

void TemporalResolve::set_history_weight(float weight)
{
    m_history_weight = std::isfinite(weight) ? std::clamp(weight, 0.f, .95f) : .9f;
}

void TemporalResolve::set_jitter(float x, float y)
{
    m_current_jitter = { std::isfinite(x) ? x : 0.f, std::isfinite(y) ? y : 0.f };
}

bool TemporalResolve::record(const FrameRecordingContext& frame)
{
    if (!ready() || !m_active || !frame.command_buffer || frame.image_index * 2 + m_output_slot >= m_sets.size())
        return false;
    const Parameters params{ m_history_weight, m_history_valid ? 1u : 0u, (m_reprojected_depth ? 1u : 0u) | (m_indirect ? 2u : 0u) | (m_upscale ? 4u : 0u),
        m_current_jitter[0], m_current_jitter[1], m_previous_jitter[0], m_previous_jitter[1] };
    m_pipeline.record(frame.command_buffer, m_sets.binding(frame.image_index * 2 + m_output_slot), &params, (m_extent.width + 7) / 8, (m_extent.height + 7) / 8);
    m_recorded = true;
    return true;
}

bool TemporalResolve::record_standalone(const FrameRecordingContext& frame)
{
    if (!ready() || !m_active || !frame.command_buffer || frame.image_index * 2 + m_output_slot >= m_sets.size())
        return false;
    VkImageMemoryBarrier images[2]{};
    for (uint32_t slot = 0; slot < 2; ++slot)
    {
        auto& image = images[slot];
        image.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        image.srcAccessMask = m_layouts_initialized ? VK_ACCESS_SHADER_READ_BIT : 0;
        image.dstAccessMask = slot == m_output_slot ? VK_ACCESS_SHADER_WRITE_BIT : VK_ACCESS_SHADER_READ_BIT;
        image.oldLayout = m_layouts_initialized ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED;
        image.newLayout = slot == m_output_slot ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        image.srcQueueFamilyIndex = image.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        image.image = m_targets[slot].image;
        image.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
    }
    rhi_commands::barriers(m_barrier, frame.command_buffer, m_layouts_initialized ? VK_PIPELINE_STAGE_ALL_COMMANDS_BIT : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 2, images);
    if (!record(frame))
        return false;
    auto& output = images[m_output_slot];
    output.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    output.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    output.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
    output.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    rhi_commands::barriers(m_barrier, frame.command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &output);
    return true;
}

bool TemporalResolve::record_callback(const FrameRecordingContext& frame, void* user, xr_string& error)
{
    if (!user || !static_cast<TemporalResolve*>(user)->record(frame))
    {
        error = "Temporal resolve has invalid frame inputs";
        return false;
    }
    error.clear();
    return true;
}

bool TemporalResolve::history_valid_callback(void* user)
{
    return user && static_cast<TemporalResolve*>(user)->history_valid();
}

bool TemporalResolve::active_callback(void* user)
{
    return user && static_cast<TemporalResolve*>(user)->m_active;
}

uint32_t TemporalResolve::output_slot_callback(void* user)
{
    return user ? static_cast<TemporalResolve*>(user)->output_slot() : 0;
}

void TemporalResolve::destroy()
{
    if (m_device)
    {
        m_pipeline.destroy();
        m_sets.clear();
        if (m_sampler && m_destroy_sampler)
            m_destroy_sampler(m_device, m_sampler, nullptr);
        for (Target& target : m_targets)
        {
            if (target.view && m_images.destroy_image_view)
                m_images.destroy_image_view(m_device, target.view, nullptr);
            if (target.image)
            {
                if (m_image_pool)
                    m_image_pool->release(target.image);
                else if (m_images.destroy_image)
                    m_images.destroy_image(m_device, target.image, nullptr);
            }
            if (target.memory && m_images.free_memory)
                m_images.free_memory(m_device, target.memory, nullptr);
        }
    }
    m_targets = {};
    m_device = VK_NULL_HANDLE;
    m_extent = {};
    m_images = {};
    m_image_pool = nullptr;
    m_sharing = {};
    m_sampler = VK_NULL_HANDLE;
    m_output_slot = 0;
    m_active = false;
    m_reprojected_depth = false;
    m_indirect = false;
    m_upscale = false;
    m_current_jitter = {};
    m_previous_jitter = {};
    m_layouts_initialized = false;
    reset_history();
}
} // namespace xray::render::vulkan
