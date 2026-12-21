#include "TemporalExposure.h"
#include "xrCommon/xr_string.h"
#include "CommandBarriers.h"
#include "NvrhiCommands.h"
#include "TemporalExposureShaders.h"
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
    float middle_gray;
    float blend;
    float low_luminance;
    uint32_t history_valid;
    float amount;
};

static_assert(sizeof(Parameters) == 20);
constexpr VkDeviceSize HISTOGRAM_BYTES = 2u * 64u * sizeof(uint32_t);
// Matches the two strips merged by each group in temporal_exposure_histogram.comp.
constexpr uint32_t HISTOGRAM_TILE_EXTENT = 16;
} // namespace

bool TemporalExposure::initialize(VkPhysicalDevice physical, VkDevice device, PFN_vkGetDeviceProcAddr get, const xr_vector<VkImageView>& scene_views,
    const VkPhysicalDeviceMemoryProperties& memory, const FrameDispatch& images, VkPipelineCache cache, xr_string& error, FrameImagePool* image_pool,
    FrameImageSharing sharing)
{
    destroy();
    m_sharing = std::move(sharing);
    if (!physical ||
        !device ||
        !get ||
        scene_views.empty() ||
        scene_views.size() > 16 ||
        std::any_of(scene_views.begin(), scene_views.end(),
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
        error = "temporal exposure requires scene mip views and image procedures";
        return false;
    }
    VkFormatProperties support{};
    images.get_format_properties(physical, VK_FORMAT_R32_SFLOAT, &support);
    if ((support.optimalTilingFeatures & (VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT)) !=
        (VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT))
    {
        error = "R32F storage and sampling unavailable for temporal exposure";
        return false;
    }
    m_device = device;
    m_images = images;
    m_image_pool = image_pool;
    auto create_sampler = procedure<PFN_vkCreateSampler>(device, get, "vkCreateSampler");
    m_destroy_sampler = procedure<PFN_vkDestroySampler>(device, get, "vkDestroySampler");
    auto create_buffer = procedure<PFN_vkCreateBuffer>(device, get, "vkCreateBuffer");
    m_destroy_buffer = procedure<PFN_vkDestroyBuffer>(device, get, "vkDestroyBuffer");
    auto get_buffer_requirements = procedure<PFN_vkGetBufferMemoryRequirements>(device, get, "vkGetBufferMemoryRequirements");
    auto bind_buffer_memory = procedure<PFN_vkBindBufferMemory>(device, get, "vkBindBufferMemory");
    m_update_sets = procedure<PFN_vkUpdateDescriptorSets>(device, get, "vkUpdateDescriptorSets");
    m_fill_buffer = procedure<PFN_vkCmdFillBuffer>(device, get, "vkCmdFillBuffer");
    m_barrier = procedure<PFN_vkCmdPipelineBarrier>(device, get, "vkCmdPipelineBarrier");
    const auto fail = [&](pcstr message)
    {
        error = message;
        destroy();
        return false;
    };
    if (!create_sampler ||
        !m_destroy_sampler ||
        !create_buffer ||
        !m_destroy_buffer ||
        !get_buffer_requirements ||
        !bind_buffer_memory ||
        !m_fill_buffer ||
        !m_barrier ||
        !m_update_sets)
        return fail("temporal exposure compute procedures unavailable");

    VkBufferCreateInfo histogram_info{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
    histogram_info.size = HISTOGRAM_BYTES;
    histogram_info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    histogram_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (create_buffer(m_device, &histogram_info, nullptr, &m_histogram) != VK_SUCCESS)
        return fail("temporal exposure histogram buffer creation failed");
    VkMemoryRequirements histogram_requirements{};
    get_buffer_requirements(m_device, m_histogram, &histogram_requirements);
    uint32_t histogram_type = UINT32_MAX;
    for (uint32_t i = 0; i < memory.memoryTypeCount; ++i)
        if ((histogram_requirements.memoryTypeBits & (1u << i)) && (memory.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
        {
            histogram_type = i;
            break;
        }
    if (histogram_type == UINT32_MAX)
        return fail("temporal exposure histogram needs device-local buffer memory");
    VkMemoryAllocateInfo histogram_allocation{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
    histogram_allocation.allocationSize = histogram_requirements.size;
    histogram_allocation.memoryTypeIndex = histogram_type;
    if (m_images.allocate_memory(m_device, &histogram_allocation, nullptr, &m_histogram_memory) != VK_SUCCESS ||
        bind_buffer_memory(m_device, m_histogram, m_histogram_memory, 0) != VK_SUCCESS)
        return fail("temporal exposure histogram allocation failed");
    VkImageCreateInfo image{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
    image.imageType = VK_IMAGE_TYPE_2D;
    image.format = VK_FORMAT_R32_SFLOAT;
    image.extent = { 1, 1, 1 };
    image.mipLevels = image.arrayLayers = 1;
    image.samples = VK_SAMPLE_COUNT_1_BIT;
    image.tiling = VK_IMAGE_TILING_OPTIMAL;
    image.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    m_sharing.apply(image);
    if (m_image_pool)
    {
        if (!m_image_pool->acquire(image, m_image, error, ImageOwner::History))
        {
            error = "temporal exposure image: " + error;
            destroy();
            return false;
        }
    }
    else
    {
        if (m_images.create_image(m_device, &image, nullptr, &m_image) != VK_SUCCESS)
            return fail("temporal exposure image creation failed");
        VkMemoryRequirements requirements{};
        m_images.get_image_memory_requirements(m_device, m_image, &requirements);
        uint32_t type = UINT32_MAX;
        for (uint32_t i = 0; i < memory.memoryTypeCount; ++i)
            if ((requirements.memoryTypeBits & (1u << i)) && (memory.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
            {
                type = i;
                break;
            }
        if (type == UINT32_MAX)
            return fail("temporal exposure needs device-local image memory");
        VkMemoryAllocateInfo allocation{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
        allocation.allocationSize = requirements.size;
        allocation.memoryTypeIndex = type;
        if (m_images.allocate_memory(m_device, &allocation, nullptr, &m_memory) != VK_SUCCESS || m_images.bind_image_memory(m_device, m_image, m_memory, 0) != VK_SUCCESS)
            return fail("temporal exposure image allocation failed");
    }
    VkImageViewCreateInfo view{ VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
    view.image = m_image;
    view.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view.format = VK_FORMAT_R32_SFLOAT;
    view.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
    if (m_images.create_image_view(m_device, &view, nullptr, &m_view) != VK_SUCCESS)
        return fail("temporal exposure image view creation failed");
    VkSamplerCreateInfo sampler{ VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
    sampler.magFilter = sampler.minFilter = VK_FILTER_NEAREST;
    sampler.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sampler.addressModeU = sampler.addressModeV = sampler.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sampler.maxLod = VK_LOD_CLAMP_NONE;
    if (create_sampler(m_device, &sampler, nullptr, &m_sampler) != VK_SUCCESS)
        return fail("temporal exposure sampler creation failed");
    const VkDescriptorSetLayoutBinding bindings[]{
        { 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        { 1,          VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        { 2,         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr }
    };
    VkDescriptorSetLayoutCreateInfo set_info{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    set_info.bindingCount = 3;
    set_info.pBindings = bindings;
    const uint32_t count = static_cast<uint32_t>(scene_views.size());
    if (!m_sets.initialize(images.compute_device, m_device, get, set_info, count, sizeof(Parameters)))
        return fail("TemporalExposure descriptor allocation failed");
    if (!m_histogram_pipeline.initialize(images.compute_device, m_device, get, cache, m_sets, sizeof(Parameters), temporal_exposure_shaders::Histogram,
            sizeof(temporal_exposure_shaders::Histogram), error) ||
        !m_pipeline.initialize(images.compute_device, m_device, get, cache, m_sets, sizeof(Parameters), temporal_exposure_shaders::Adapt,
            sizeof(temporal_exposure_shaders::Adapt), error))
    {
        destroy();
        return false;
    }
    for (uint32_t i = 0; i < count; ++i)
    {
        const VkDescriptorImageInfo input{ m_sampler, scene_views[i], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
        const VkDescriptorImageInfo output{ VK_NULL_HANDLE, m_view, VK_IMAGE_LAYOUT_GENERAL };
        const VkDescriptorBufferInfo histogram_buffer{ m_histogram, 0, HISTOGRAM_BYTES };
        m_sets.write(m_update_sets, i,
            {
                { 0, input },
                { 1, output, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE },
                { 2, histogram_buffer, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER }
        });
    }
    m_bound_scene_views = scene_views;
    error.clear();
    return true;
}

void TemporalExposure::set_parameters(float middle_gray, float low_luminance, float delta_seconds, float adaptation_speed, float amount)
{
    m_amount = std::isfinite(amount) ? std::clamp(amount, 0.f, 1.f) : 1.f;
    m_middle_gray = std::isfinite(middle_gray) ? std::max(middle_gray, 0.f) : 1.f;
    m_low_luminance = std::isfinite(low_luminance) ? std::clamp(low_luminance, 0.0001f, 1.f) : 0.1f;
    const float delta = std::isfinite(delta_seconds) ? std::clamp(delta_seconds, 0.f, 1.f) : 0.f;
    const float speed = std::isfinite(adaptation_speed) ? std::max(adaptation_speed, 0.f) : 0.f;
    m_blend = 1.f - std::exp(-delta * speed);
}

bool TemporalExposure::record(const FrameRecordingContext& frame)
{
    if (!ready() || !m_histogram_pipeline || !frame.command_buffer || frame.image_index >= m_sets.size())
        return false;
    const VkExtent2D extent = frame.extent.width && frame.extent.height ? frame.extent : VkExtent2D{ 16, 16 };
    const uint64_t pixel_count = uint64_t(extent.width) * extent.height;
    if (pixel_count > UINT32_MAX)
        return false;

    VkImageView& bound_scene_view = m_bound_scene_views[frame.image_index];
    if (frame.postprocess_input && bound_scene_view != frame.postprocess_input)
    {
        // FrameContext has waited for the acquired image before recording.
        const VkDescriptorImageInfo input{ m_sampler, frame.postprocess_input, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
        m_sets.write(m_update_sets, frame.image_index,
            {
                { 0, input }
        });
        bound_scene_view = frame.postprocess_input;
    }

    VkBufferMemoryBarrier before_clear{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER };
    before_clear.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
    before_clear.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    before_clear.srcQueueFamilyIndex = before_clear.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    before_clear.buffer = m_histogram;
    before_clear.offset = 0;
    before_clear.size = HISTOGRAM_BYTES;
    rhi_commands::barriers(m_barrier, frame.command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 1,
        &before_clear, 0, nullptr);
    rhi_commands::clearBuffer(m_fill_buffer, frame.command_buffer, m_histogram, HISTOGRAM_BYTES);
    VkBufferMemoryBarrier clear_to_histogram{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER };
    clear_to_histogram.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    clear_to_histogram.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    clear_to_histogram.srcQueueFamilyIndex = clear_to_histogram.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    clear_to_histogram.buffer = m_histogram;
    clear_to_histogram.offset = 0;
    clear_to_histogram.size = HISTOGRAM_BYTES;
    rhi_commands::barriers(m_barrier, frame.command_buffer, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 1,
        &clear_to_histogram, 0, nullptr);

    m_histogram_pipeline.record(frame.command_buffer, m_sets.binding(frame.image_index), nullptr, (extent.width + HISTOGRAM_TILE_EXTENT - 1) / HISTOGRAM_TILE_EXTENT,
        (extent.height + HISTOGRAM_TILE_EXTENT - 1) / HISTOGRAM_TILE_EXTENT);

    VkBufferMemoryBarrier histogram_to_adapt{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER };
    histogram_to_adapt.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    histogram_to_adapt.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    histogram_to_adapt.srcQueueFamilyIndex = histogram_to_adapt.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    histogram_to_adapt.buffer = m_histogram;
    histogram_to_adapt.offset = 0;
    histogram_to_adapt.size = HISTOGRAM_BYTES;
    rhi_commands::barriers(m_barrier, frame.command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 1,
        &histogram_to_adapt, 0, nullptr);

    const Parameters params{ m_middle_gray, m_blend, m_low_luminance, m_history_valid ? 1u : 0u, m_amount };
    m_pipeline.record(frame.command_buffer, m_sets.binding(frame.image_index), &params, 1, 1);
    m_recorded = true;
    return true;
}

bool TemporalExposure::record_callback(const FrameRecordingContext& frame, void* user, xr_string& error)
{
    if (!user || !static_cast<TemporalExposure*>(user)->record(frame))
    {
        error = "Temporal exposure has invalid frame inputs";
        return false;
    }
    error.clear();
    return true;
}

bool TemporalExposure::history_valid_callback(void* user)
{
    return user && static_cast<TemporalExposure*>(user)->m_history_valid;
}

void TemporalExposure::destroy()
{
    if (m_device)
    {
        m_histogram_pipeline.destroy();
        m_pipeline.destroy();
        m_sets.clear();
        if (m_sampler && m_destroy_sampler)
            m_destroy_sampler(m_device, m_sampler, nullptr);
        if (m_view && m_images.destroy_image_view)
            m_images.destroy_image_view(m_device, m_view, nullptr);
        if (m_image)
        {
            if (m_image_pool)
                m_image_pool->release(m_image);
            else if (m_images.destroy_image)
                m_images.destroy_image(m_device, m_image, nullptr);
        }
        if (m_memory && m_images.free_memory)
            m_images.free_memory(m_device, m_memory, nullptr);
        if (m_histogram && m_destroy_buffer)
            m_destroy_buffer(m_device, m_histogram, nullptr);
        if (m_histogram_memory && m_images.free_memory)
            m_images.free_memory(m_device, m_histogram_memory, nullptr);
    }
    m_bound_scene_views.clear();
    m_device = VK_NULL_HANDLE;
    m_image = VK_NULL_HANDLE;
    m_image_pool = nullptr;
    m_sharing = {};
    m_memory = VK_NULL_HANDLE;
    m_histogram = VK_NULL_HANDLE;
    m_histogram_memory = VK_NULL_HANDLE;
    m_view = VK_NULL_HANDLE;
    m_sampler = VK_NULL_HANDLE;
    m_fill_buffer = nullptr;
    m_update_sets = nullptr;
    m_barrier = nullptr;
    reset_history();
}
} // namespace xray::render::vulkan
