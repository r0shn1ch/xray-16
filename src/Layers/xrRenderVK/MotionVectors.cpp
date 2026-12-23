#include "MotionVectors.h"
#include "xrCommon/xr_string.h"
#include "NvrhiCommands.h"
#include "MotionVectorShaders.h"
#include "ComputePipeline.h"
#include "FrameImageGraph.h"
#include "ShaderModule.h"
#include "xrCommon/xr_vector.h"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace xray::render::vulkan
{
namespace
{
template <typename T>
T procedure(VkDevice device, PFN_vkGetDeviceProcAddr get, pcstr name)
{
    return reinterpret_cast<T>(get(device, name));
}

std::array<float, 4> transform(const std::array<float, 16>& matrix, const std::array<float, 4>& point)
{
    std::array<float, 4> result{};
    for (unsigned row = 0; row < 4; ++row)
        for (unsigned column = 0; column < 4; ++column)
            result[row] += matrix[column * 4 + row] * point[column];
    return result;
}

bool camera_cut(const std::array<float, 16>& previous, const std::array<float, 16>& current_inverse)
{
    // Compare the previous screen position of several world points visible now.
    // A half-screen jump makes temporal reprojection more harmful than useful.
    constexpr std::array<std::array<float, 2>, 5> samples{
        { { 0.f, 0.f }, { -.7f, -.7f }, { .7f, -.7f }, { -.7f, .7f }, { .7f, .7f } }
    };
    for (const auto& xy : samples)
    {
        auto world = transform(current_inverse, { xy[0], xy[1], .9f, 1.f });
        if (!std::isfinite(world[3]) || std::abs(world[3]) < 1e-6f)
            return true;
        for (float& component : world)
            component /= world[3];
        const auto projected = transform(previous, world);
        if (!std::isfinite(projected[3]) || projected[3] <= 1e-6f)
            return true;
        const float dx = projected[0] / projected[3] - xy[0];
        const float dy = projected[1] / projected[3] - xy[1];
        const float previous_depth = projected[2] / projected[3];
        if (!std::isfinite(dx) ||
            !std::isfinite(dy) ||
            !std::isfinite(previous_depth) ||
            previous_depth < 0.f ||
            previous_depth > 1.f ||
            std::abs(dx) > 1.f ||
            std::abs(dy) > 1.f)
            return true;
    }
    return false;
}

bool inverse_pair(const float* matrix, const float* inverse)
{
    // Use double accumulation and a scale-aware tolerance: large world-space
    // translations can cancel in the product even for a valid float inverse.
    for (unsigned row = 0; row < 4; ++row)
        for (unsigned column = 0; column < 4; ++column)
        {
            double sum = 0.0, magnitude = 0.0;
            for (unsigned k = 0; k < 4; ++k)
            {
                const double term = double(matrix[k * 4 + row]) * inverse[column * 4 + k];
                sum += term;
                magnitude += std::abs(term);
            }
            const double expected = row == column ? 1.0 : 0.0;
            if (!std::isfinite(sum) || std::abs(sum - expected) > 1e-3 * std::max(1.0, magnitude))
                return false;
        }
    return true;
}
} // namespace

bool MotionVectors::initialize(VkPhysicalDevice physical, VkDevice device, PFN_vkGetDeviceProcAddr get, VkExtent2D extent,
    const xr_vector<VkImageView>& depth_views, const xr_vector<VkImage>& depth_images, const VkPhysicalDeviceMemoryProperties& memory,
    const FrameDispatch& images, VkPipelineCache cache, bool storage_extended_formats, xr_string& error, FrameImagePool* image_pool,
    bool prefer_reprojected_depth, const FrameImageSharing* sharing)
{
    destroy();
    if (!physical ||
        !device ||
        !get ||
        !extent.width ||
        !extent.height ||
        depth_views.empty() ||
        depth_views.size() > 16 ||
        depth_images.size() != depth_views.size() ||
        std::any_of(depth_images.begin(), depth_images.end(),
            [](VkImage image)
            {
                return !image;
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
        !images.destroy_image_view ||
        !images.cmd_pipeline_barrier)
    {
        error = "motion vectors require depth views and Vulkan image procedures";
        return false;
    }
    const VkFormatFeatureFlags required = VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
    if (storage_extended_formats && !prefer_reprojected_depth)
    {
        VkFormatProperties rg_support{};
        images.get_format_properties(physical, VK_FORMAT_R16G16_SFLOAT, &rg_support);
        if ((rg_support.optimalTilingFeatures & required) == required)
            m_format = VK_FORMAT_R16G16_SFLOAT;
    }
    if (m_format == VK_FORMAT_UNDEFINED)
    {
        VkFormatProperties rgba_support{};
        images.get_format_properties(physical, VK_FORMAT_R16G16B16A16_SFLOAT, &rgba_support);
        if ((rgba_support.optimalTilingFeatures & required) == required)
            m_format = VK_FORMAT_R16G16B16A16_SFLOAT;
    }
    if (m_format == VK_FORMAT_UNDEFINED && storage_extended_formats && prefer_reprojected_depth)
    {
        VkFormatProperties rg_support{};
        images.get_format_properties(physical, VK_FORMAT_R16G16_SFLOAT, &rg_support);
        if ((rg_support.optimalTilingFeatures & required) == required)
            m_format = VK_FORMAT_R16G16_SFLOAT;
    }
    if (m_format == VK_FORMAT_UNDEFINED)
    {
        error = "RG16F/RGBA16F storage and sampling are unavailable for motion vectors";
        return false;
    }
    if (m_format == VK_FORMAT_R16G16B16A16_SFLOAT)
    {
        VkFormatProperties rgba_support{};
        images.get_format_properties(physical, m_format, &rgba_support);
        m_color_attachment_ready = (rgba_support.optimalTilingFeatures & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT) != 0;
    }
    m_device = device;
    m_depth_images = depth_images;
    m_extent = extent;
    m_memory = memory;
    m_images = images;
    m_image_pool = image_pool;
    m_sharing = sharing ? *sharing : FrameImageSharing{};
    auto create_sampler = procedure<PFN_vkCreateSampler>(device, get, "vkCreateSampler");
    m_destroy_sampler = procedure<PFN_vkDestroySampler>(device, get, "vkDestroySampler");
    auto update_sets = procedure<PFN_vkUpdateDescriptorSets>(device, get, "vkUpdateDescriptorSets");
    const auto fail = [&](pcstr message)
    {
        error = message;
        destroy();
        return false;
    };
    if (!create_sampler || !m_destroy_sampler || !update_sets)
        return fail("motion-vector compute procedures unavailable");
    // The pipeline layout uses the Vulkan 1.0 minimum of 128 push-constant bytes.
    VkSamplerCreateInfo sampler{ VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
    sampler.magFilter = sampler.minFilter = VK_FILTER_NEAREST;
    sampler.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sampler.addressModeU = sampler.addressModeV = sampler.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sampler.maxLod = VK_LOD_CLAMP_NONE;
    sampler.maxAnisotropy = 1.f;
    if (create_sampler(m_device, &sampler, nullptr, &m_sampler) != VK_SUCCESS)
        return fail("motion-vector sampler creation failed");
    const VkDescriptorSetLayoutBinding bindings[]{
        { 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        { 1,          VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr }
    };
    VkDescriptorSetLayoutCreateInfo set_info{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    set_info.bindingCount = 2;
    set_info.pBindings = bindings;
    const uint32_t count = static_cast<uint32_t>(depth_views.size());
    if (!m_sets.initialize(images.compute_device, m_device, get, set_info, count, 128))
        return fail("MotionVectors descriptor allocation failed");
    const uint32_t* code = m_format == VK_FORMAT_R16G16_SFLOAT ? motion_vector_shaders::FillRg : motion_vector_shaders::FillRgba;
    const size_t code_size = m_format == VK_FORMAT_R16G16_SFLOAT ? sizeof(motion_vector_shaders::FillRg) : sizeof(motion_vector_shaders::FillRgba);
    if (!m_pipeline.initialize(images.compute_device, m_device, get, cache, m_sets, 128, code, code_size, error))
    {
        destroy();
        return false;
    }
    m_targets.resize(count);
    for (uint32_t i = 0; i < count; ++i)
    {
        Target& target = m_targets[i];
        if (!create_target(target, error))
        {
            destroy();
            return false;
        }
        const VkDescriptorImageInfo input{ m_sampler, depth_views[i], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
        const VkDescriptorImageInfo output{ VK_NULL_HANDLE, target.view, VK_IMAGE_LAYOUT_GENERAL };
        m_sets.write(update_sets, i,
            {
                { 0, input },
                { 1, output, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE }
        });
    }
    reset_history();
    error.clear();
    return true;
}

bool MotionVectors::create_target(Target& target, xr_string& error)
{
    VkImageCreateInfo image{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
    image.imageType = VK_IMAGE_TYPE_2D;
    image.format = m_format;
    image.extent = { m_extent.width, m_extent.height, 1 };
    image.mipLevels = image.arrayLayers = 1;
    image.samples = VK_SAMPLE_COUNT_1_BIT;
    image.tiling = VK_IMAGE_TILING_OPTIMAL;
    image.usage = VK_IMAGE_USAGE_STORAGE_BIT |
        VK_IMAGE_USAGE_SAMPLED_BIT |
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
        (m_color_attachment_ready ? VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT : 0);
    m_sharing.apply(image);
    if (m_image_pool)
    {
        if (!m_image_pool->acquire(image, target.image, error, ImageOwner::History))
        {
            error = "motion-vector image: " + error;
            return false;
        }
    }
    else if (m_images.create_image(m_device, &image, nullptr, &target.image) != VK_SUCCESS)
    {
        error = "motion-vector image creation failed";
        return false;
    }
    if (!m_image_pool)
    {
        VkMemoryRequirements requirements{};
        m_images.get_image_memory_requirements(m_device, target.image, &requirements);
        uint32_t type = UINT32_MAX;
        for (uint32_t i = 0; i < m_memory.memoryTypeCount; ++i)
            if ((requirements.memoryTypeBits & (1u << i)) && (m_memory.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
            {
                type = i;
                break;
            }
        if (type == UINT32_MAX)
        {
            error = "motion vectors need device-local image memory";
            return false;
        }
        VkMemoryAllocateInfo allocation{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
        allocation.allocationSize = requirements.size;
        allocation.memoryTypeIndex = type;
        if (m_images.allocate_memory(m_device, &allocation, nullptr, &target.memory) != VK_SUCCESS ||
            m_images.bind_image_memory(m_device, target.image, target.memory, 0) != VK_SUCCESS)
        {
            error = "motion-vector image memory allocation failed";
            return false;
        }
    }
    VkImageViewCreateInfo view{ VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
    view.image = target.image;
    view.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view.format = m_format;
    view.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    view.subresourceRange.levelCount = view.subresourceRange.layerCount = 1;
    if (m_images.create_image_view(m_device, &view, nullptr, &target.view) != VK_SUCCESS)
    {
        error = "motion-vector image view creation failed";
        return false;
    }
    return true;
}

void MotionVectors::set_view(const float* view_projection, const float* inverse_view_projection)
{
    const auto finite = [](const float* matrix)
    {
        return matrix &&
            std::all_of(matrix, matrix + 16,
                [](float value)
                {
                    return std::isfinite(value);
                });
    };
    m_current_view_valid = finite(view_projection) && finite(inverse_view_projection) && inverse_pair(view_projection, inverse_view_projection);
    if (!m_current_view_valid)
    {
        m_current_inverse.fill(0.f);
        reset_history();
        return;
    }
    std::copy_n(view_projection, 16, m_current_vp.begin());
    std::copy_n(inverse_view_projection, 16, m_current_inverse.begin());
    if (m_history_valid && camera_cut(m_previous_vp, m_current_inverse))
        reset_history();
}

void MotionVectors::commit_view()
{
    if (!m_current_view_valid)
        return;
    m_previous_vp = m_current_vp;
    m_history_valid = true;
}

void MotionVectors::reset_history()
{
    m_previous_vp.fill(0.f);
    m_history_valid = false;
}

bool MotionVectors::record(const FrameRecordingContext& frame, xr_string* error) const
{
    if (error)
        error->clear();
    const auto fail = [error](const xr_string& message)
    {
        if (error)
            *error = message;
        return false;
    };
    if (!ready())
        return fail("motion-vector pipeline is not initialized");
    if (!frame.command_buffer)
        return fail("motion-vector command buffer is null");
    if (frame.image_index >= m_targets.size())
        return fail("motion-vector image index is out of range");
    const Target& target = m_targets[frame.image_index];
    // This pass must precede the object-velocity attachment pass in the same
    // graphics prepass. Scheduling it on a generated compute submission would
    // run it after that prepass and overwrite the per-object motion vectors.
    const FrameSubmissionGraph::Queue compute_queue = frame.command_queue;
    std::array<float, 32> matrices{};
    std::copy(m_current_inverse.begin(), m_current_inverse.end(), matrices.begin());
    if (m_history_valid)
        std::copy(m_previous_vp.begin(), m_previous_vp.end(), matrices.begin() + 16);
    xr_string graph_error;
    ImageStateTracker states;
    const VkImageSubresourceRange depth_range{ VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 };
    if (!states.register_image(m_depth_images[frame.image_index], depth_range, ImageUse::SampledGraphicsCompute, graph_error))
        return fail(graph_error);
    const VkImageSubresourceRange range{ VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
    if (!states.register_image(target.image, range, ImageUse::Undefined, graph_error))
        return fail(graph_error);
    FrameImageGraph graph(compute_queue);
    FrameImageGraph::Resource depth;
    if (!graph.import_image(m_depth_images[frame.image_index], depth_range, depth, graph_error, FrameSubmissionGraph::Queue::Graphics, 0, m_sharing.mode,
            m_sharing.queue_families, ImageUse::SampledGraphicsCompute))
        return fail(graph_error);
    FrameImageGraph::Resource output;
    if (!graph.import_image(target.image, range, output, graph_error, compute_queue, 0, m_sharing.mode, m_sharing.queue_families, ImageUse::Undefined))
        return fail(graph_error);
    const auto fill = graph.add_command_pass("camera motion vectors", compute_queue,
        [&](VkCommandBuffer command)
        {
            m_pipeline.record(command, m_sets.binding(frame.image_index), matrices.data(), (m_extent.width + 7) / 8, (m_extent.height + 7) / 8);
        });
    if (!graph.read(fill, depth, ImageUse::ComputeSampled, graph_error))
        return fail(graph_error);
    if (!graph.write(fill, output, ImageUse::StorageWrite, output, graph_error))
        return fail(graph_error);
    const auto finish = graph.add_pass("motion vectors ready for sampling", compute_queue, [] {});
    if (!graph.read(finish, output, ImageUse::SampledGraphicsCompute, graph_error))
        return fail(graph_error);
    if (!graph.execute(frame.command_buffer, states, { m_images.cmd_pipeline_barrier }, graph_error, frame.command_queue_flags, frame.semaphore_handoff,
            frame.command_queue))
        return fail(graph_error);
    return true;
}

bool MotionVectors::prepare_unused_image(const FrameRecordingContext& frame, xr_string& error) const
{
    // The compositor still binds this image. Its contents can be discarded
    // after the image fence when the frame has no reader of motion vectors.
    const VkImage output = image(frame.image_index);
    const VkImageSubresourceRange range{ VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
    ImageStateTracker states;
    return states.register_image(output, range, ImageUse::Undefined, error) &&
        states.transition(frame.command_buffer, output, ImageUse::SampledGraphicsCompute, { m_images.cmd_pipeline_barrier }, error, frame.command_queue_flags,
            frame.semaphore_handoff);
}

VkImage MotionVectors::image(uint32_t index) const
{
    return index < m_targets.size() ? m_targets[index].image : VK_NULL_HANDLE;
}

VkImageView MotionVectors::view(uint32_t index) const
{
    return index < m_targets.size() ? m_targets[index].view : VK_NULL_HANDLE;
}

void MotionVectors::destroy()
{
    if (m_device)
    {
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
        m_pipeline.destroy();
        m_sets.clear();
        if (m_sampler && m_destroy_sampler)
            m_destroy_sampler(m_device, m_sampler, nullptr);
    }
    m_targets.clear();
    m_depth_images.clear();
    m_device = VK_NULL_HANDLE;
    m_extent = {};
    m_format = VK_FORMAT_UNDEFINED;
    m_color_attachment_ready = false;
    m_sampler = VK_NULL_HANDLE;
    m_image_pool = nullptr;
    m_sharing = {};
    m_current_view_valid = false;
    reset_history();
}
} // namespace xray::render::vulkan
