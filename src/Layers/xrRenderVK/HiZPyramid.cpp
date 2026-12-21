#include "HiZPyramid.h"
#include "xrCommon/xr_string.h"
#include "NvrhiCommands.h"
#include "HiZShaders.h"
#include "ComputePipeline.h"
#include "FrameImageGraph.h"
#include "ShaderModule.h"
#include "xrCommon/xr_vector.h"
#include <algorithm>

namespace xray::render::vulkan
{
namespace
{
template <typename T>
T procedure(VkDevice device, PFN_vkGetDeviceProcAddr get, pcstr name)
{
    return reinterpret_cast<T>(get(device, name));
}

// Keep the reduction within the Vulkan minimum push-constant capacity.
// Merge overflow with the rectangle that adds the fewest unmasked pixels.
struct ReductionOptions
{
    uint32_t dynamic{}, count{}, padding[2]{};
    HiZExclusions::Rect rects[7]{};

    void include(const HiZExclusions::Rect& rect)
    {
        if (count < std::size(rects))
        {
            rects[count++] = rect;
            return;
        }
        const auto area = [](const HiZExclusions::Rect& r)
        {
            return uint64_t(r[2] - r[0]) * (r[3] - r[1]);
        };
        uint64_t best = UINT64_MAX;
        uint32_t target = 0;
        HiZExclusions::Rect merged{};
        for (uint32_t i = 0; i < count; ++i)
        {
            const auto& r = rects[i];
            const HiZExclusions::Rect candidate{ std::min(r[0], rect[0]), std::min(r[1], rect[1]), std::max(r[2], rect[2]), std::max(r[3], rect[3]) };
            const auto extra = area(candidate) - area(r);
            if (extra < best)
            {
                best = extra;
                target = i;
                merged = candidate;
            }
        }
        rects[target] = merged;
    }
};

static_assert(sizeof(ReductionOptions) == 128);

uint32_t half(uint32_t size)
{
    return std::max(1u, size / 2);
}
} // namespace

bool HiZPyramid::initialize(VkPhysicalDevice physical, VkDevice device, PFN_vkGetDeviceProcAddr get, VkExtent2D scene_extent,
    const xr_vector<VkImageView>& depth_views, const xr_vector<VkImage>& depth_images, const xr_vector<VkImageView>& motion_views,
    const xr_vector<VkImage>& motion_images, const VkPhysicalDeviceMemoryProperties& memory, const FrameDispatch& images, VkPipelineCache cache,
    xr_string& error, FrameImagePool* image_pool, const FrameImageSharing* sharing)
{
    destroy();
    if (!physical ||
        !device ||
        !get ||
        !scene_extent.width ||
        !scene_extent.height ||
        depth_views.empty() ||
        depth_views.size() > 16 ||
        depth_images.size() != depth_views.size() ||
        motion_views.size() != depth_views.size() ||
        motion_images.size() != depth_views.size() ||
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
        std::any_of(motion_images.begin(), motion_images.end(),
            [](VkImage image)
            {
                return !image;
            }) ||
        std::any_of(motion_views.begin(), motion_views.end(),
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
        error = "Hi-Z requires depth views and Vulkan image procedures";
        return false;
    }
    VkFormatProperties support{};
    images.get_format_properties(physical, VK_FORMAT_R32_SFLOAT, &support);
    if ((support.optimalTilingFeatures & (VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT)) !=
        (VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT))
    {
        unsupported_format_ = true;
        error = "R32F storage and sampling are unavailable for Hi-Z";
        return false;
    }
    device_ = device;
    depth_images_ = depth_images;
    motion_images_ = motion_images;
    images_ = images;
    image_pool_ = image_pool;
    sharing_ = sharing ? *sharing : FrameImageSharing{};
    memory_ = memory;
    source_extent_ = scene_extent;
    extent_ = { half(scene_extent.width), half(scene_extent.height) };
    for (VkExtent2D size = extent_;; size = { half(size.width), half(size.height) })
    {
        ++levels_;
        if (size.width == 1 && size.height == 1)
            break;
    }
    auto create_sampler = procedure<PFN_vkCreateSampler>(device, get, "vkCreateSampler");
    destroy_sampler_ = procedure<PFN_vkDestroySampler>(device, get, "vkDestroySampler");
    auto update_sets = procedure<PFN_vkUpdateDescriptorSets>(device, get, "vkUpdateDescriptorSets");
    const auto fail = [&](pcstr message)
    {
        error = message;
        destroy();
        return false;
    };
    if (!create_sampler || !destroy_sampler_ || !update_sets)
        return fail("Hi-Z compute procedures unavailable");
    VkSamplerCreateInfo sampler{ VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
    sampler.magFilter = sampler.minFilter = VK_FILTER_NEAREST;
    sampler.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sampler.addressModeU = sampler.addressModeV = sampler.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    if (create_sampler(device_, &sampler, nullptr, &sampler_) != VK_SUCCESS)
        return fail("Hi-Z sampler creation failed");
    const VkDescriptorSetLayoutBinding bindings[]{
        { 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        { 1,          VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        { 2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        { 3,          VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr }
    };
    VkDescriptorSetLayoutCreateInfo set_info{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    set_info.bindingCount = std::size(bindings);
    set_info.pBindings = bindings;
    const uint32_t set_count = static_cast<uint32_t>(depth_views.size()) * levels_;
    if (!sets_.initialize(images.compute_device, device_, get, set_info, set_count, sizeof(ReductionOptions)))
        return fail("HiZPyramid descriptor allocation failed");
    if (!pipeline_.initialize(images.compute_device, device_, get, cache, sets_, sizeof(ReductionOptions), hiz_shaders::Build, sizeof(hiz_shaders::Build), error))
    {
        destroy();
        return false;
    }
    if (levels_ > 1)
    {
        xr_string paired_error;
        pair_pipeline_.initialize(images.compute_device, device_, get, cache, sets_, sizeof(ReductionOptions), hiz_shaders::BuildPair,
            sizeof(hiz_shaders::BuildPair), paired_error);
    }
    targets_.resize(depth_views.size());
    for (size_t i = 0; i < depth_views.size(); ++i)
    {
        if (!create_target(targets_[i], error))
        {
            destroy();
            return false;
        }
        for (uint32_t mip = 0; mip < levels_; ++mip)
        {
            const VkDescriptorImageInfo input{ sampler_, mip ? targets_[i].mips[mip - 1] : depth_views[i], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
            const VkDescriptorImageInfo output{ VK_NULL_HANDLE, targets_[i].mips[mip], VK_IMAGE_LAYOUT_GENERAL };
            const VkDescriptorImageInfo dynamic_mask{ sampler_, motion_views[i], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
            const VkDescriptorImageInfo next_output{ VK_NULL_HANDLE, targets_[i].mips[std::min(mip + 1, levels_ - 1)], VK_IMAGE_LAYOUT_GENERAL };
            sets_.write(update_sets, i * levels_ + mip,
                {
                    { 0, input },
                    { 1, output, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE },
                    { 2, dynamic_mask },
                    { 3, next_output, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE }
            });
        }
    }
    error.clear();
    return true;
}

bool HiZPyramid::create_target(Target& target, xr_string& error)
{
    VkImageCreateInfo image{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
    image.imageType = VK_IMAGE_TYPE_2D;
    image.format = VK_FORMAT_R32_SFLOAT;
    image.extent = { extent_.width, extent_.height, 1 };
    image.mipLevels = levels_;
    image.arrayLayers = 1;
    image.samples = VK_SAMPLE_COUNT_1_BIT;
    image.tiling = VK_IMAGE_TILING_OPTIMAL;
    image.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    sharing_.apply(image);
    if (image_pool_)
    {
        if (!image_pool_->acquire(image, target.image, error, ImageOwner::History))
        {
            error = "Hi-Z image: " + error;
            return false;
        }
    }
    else if (images_.create_image(device_, &image, nullptr, &target.image) != VK_SUCCESS)
    {
        error = "Hi-Z image creation failed";
        return false;
    }
    if (!image_pool_)
    {
        VkMemoryRequirements requirements{};
        images_.get_image_memory_requirements(device_, target.image, &requirements);
        uint32_t type = UINT32_MAX;
        for (uint32_t i = 0; i < memory_.memoryTypeCount; ++i)
            if ((requirements.memoryTypeBits & (1u << i)) && (memory_.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
            {
                type = i;
                break;
            }
        if (type == UINT32_MAX)
        {
            error = "Hi-Z needs device-local image memory";
            return false;
        }
        VkMemoryAllocateInfo allocation{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
        allocation.allocationSize = requirements.size;
        allocation.memoryTypeIndex = type;
        if (images_.allocate_memory(device_, &allocation, nullptr, &target.memory) != VK_SUCCESS ||
            images_.bind_image_memory(device_, target.image, target.memory, 0) != VK_SUCCESS)
        {
            error = "Hi-Z image memory allocation failed";
            return false;
        }
    }
    VkImageViewCreateInfo view{ VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
    view.image = target.image;
    view.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view.format = VK_FORMAT_R32_SFLOAT;
    view.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    view.subresourceRange.levelCount = levels_;
    view.subresourceRange.layerCount = 1;
    if (images_.create_image_view(device_, &view, nullptr, &target.view) != VK_SUCCESS)
    {
        error = "Hi-Z full image view creation failed";
        return false;
    }
    view.subresourceRange.levelCount = 1;
    for (uint32_t mip = 0; mip < levels_; ++mip)
    {
        view.subresourceRange.baseMipLevel = mip;
        VkImageView single{};
        if (images_.create_image_view(device_, &view, nullptr, &single) != VK_SUCCESS)
        {
            error = "Hi-Z mip view creation failed";
            return false;
        }
        target.mips.push_back(single);
    }
    return true;
}

bool HiZPyramid::record(const FrameRecordingContext& frame, bool reject_dynamic_occluders, bool pair_reduction, const HiZExclusions* exclusions)
{
    pending_image_index_ = UINT32_MAX;
    recorded_dispatches_ = 0;
    if (!ready() || !frame.command_buffer || frame.image_index >= targets_.size())
        return false;
    ReductionOptions options{};
    options.dynamic = reject_dynamic_occluders;
    if (exclusions)
    {
        if (exclusions->unknown || !exclusions->pending_particles.empty() || exclusions->width != source_extent_.width || exclusions->height != source_extent_.height)
            return false;
        for (const auto& rect : exclusions->rectangles)
        {
            if (rect[0] >= rect[2] || rect[1] >= rect[3] || rect[2] > source_extent_.width || rect[3] > source_extent_.height)
                return false;
            options.include(rect);
        }
    }
    Target& target = targets_[frame.image_index];
    const bool use_generated_compute = frame.compute_command_buffer &&
        frame.submission_graph &&
        frame.compute_submission_pass != FrameSubmissionGraph::InvalidPass &&
        frame.graphics_prepass_pass != FrameSubmissionGraph::InvalidPass &&
        frame.graphics_continuation_pass != FrameSubmissionGraph::InvalidPass &&
        frame.request_submission_command_buffer;
    const FrameSubmissionGraph::Queue compute_queue = use_generated_compute ? FrameSubmissionGraph::Queue::Compute : frame.command_queue;
    // The per-pass graphics query pool uses the graphics timestamp domain.
    const bool sample_graphics = compute_queue == FrameSubmissionGraph::Queue::Graphics;
    const ImageUse final_output_use = use_generated_compute ? ImageUse::ComputeSampled : ImageUse::SampledGraphicsCompute;
    xr_string error;
    ImageStateTracker states;
    const VkImageSubresourceRange depth_range{ VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 };
    if (!states.register_image(depth_images_[frame.image_index], depth_range, ImageUse::SampledGraphicsCompute, error))
        return false;
    const VkImageSubresourceRange motion_range{ VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
    if (reject_dynamic_occluders && !states.register_image(motion_images_[frame.image_index], motion_range, ImageUse::SampledGraphicsCompute, error))
        return false;
    const VkImageSubresourceRange whole{ VK_IMAGE_ASPECT_COLOR_BIT, 0, levels_, 0, 1 };
    if (!states.register_image(target.image, whole, target.initialized ? final_output_use : ImageUse::Undefined, error))
        return false;
    FrameImageGraph graph(compute_queue);
    FrameImageGraph::Resource depth;
    if (!graph.import_image(depth_images_[frame.image_index], depth_range, depth, error, FrameSubmissionGraph::Queue::Graphics, 0, sharing_.mode,
            sharing_.queue_families, ImageUse::SampledGraphicsCompute, frame.graphics_prepass_pass))
        return false;
    FrameImageGraph::Resource motion;
    if (!graph.import_image(motion_images_[frame.image_index], motion_range, motion, error, FrameSubmissionGraph::Queue::Graphics, 0, sharing_.mode,
            sharing_.queue_families, ImageUse::SampledGraphicsCompute, frame.geometry_motion_submission_pass))
        return false;
    const uint64_t previous_submission = target.initialized ? frame.previous_graphics_submission : 0;
    // FrameContext waits the acquired swapchain image's fence before this
    // target is reused. A zero cross-frame token is therefore valid here: the
    // fence has already completed the previous graphics continuation, which
    // itself waits for this target's compute producer.
    xr_vector<FrameImageGraph::Resource> mips;
    mips.reserve(levels_);
    for (uint32_t mip = 0; mip < levels_; ++mip)
    {
        const VkImageSubresourceRange range{ VK_IMAGE_ASPECT_COLOR_BIT, mip, 1, 0, 1 };
        FrameImageGraph::Resource resource;
        if (!graph.import_image(target.image, range, resource, error, target.initialized ? FrameSubmissionGraph::Queue::Graphics : compute_queue,
                previous_submission, sharing_.mode, sharing_.queue_families, target.initialized ? final_output_use : ImageUse::Undefined))
            return false;
        mips.push_back(resource);
    }
    VkExtent2D size = extent_;
    for (uint32_t mip = 0; mip < levels_;)
    {
        const bool pair = pair_reduction && pair_pipeline_ && mip + 1 < levels_;
        const uint32_t outputs = pair ? 2 : 1;
        const auto build = graph.add_command_pass("Hi-Z reduction", compute_queue,
            [&, mip, size, pair, outputs](VkCommandBuffer command)
            {
                if (sample_graphics && !mip)
                    frame.mark_pass(FrameRecordingContext::SampledPass::HiZ, 0, command);
                const ReductionOptions empty{};
                (pair ? pair_pipeline_ : pipeline_)
                    .record(command, sets_.binding(frame.image_index * levels_ + mip), mip ? &empty : &options, (size.width + 7) / 8, (size.height + 7) / 8);
                ++recorded_dispatches_;
                if (sample_graphics && mip + outputs == levels_)
                    frame.mark_pass(FrameRecordingContext::SampledPass::HiZ, 1, command);
            });
        if (!graph.read(build, mip ? mips[mip - 1] : depth, ImageUse::ComputeSampled, error))
            return false;
        if (reject_dynamic_occluders && mip == 0 && !graph.read(build, motion, ImageUse::ComputeSampled, error))
            return false;
        if (!graph.write(build, mips[mip], ImageUse::StorageWrite, mips[mip], error))
            return false;
        if (pair && !graph.write(build, mips[mip + 1], ImageUse::StorageWrite, mips[mip + 1], error))
            return false;
        size = { half(size.width), half(size.height) };
        if (pair)
            size = { half(size.width), half(size.height) };
        mip += outputs;
    }
    const auto finish = graph.add_pass("Hi-Z ready for sampling", compute_queue, [] {});
    for (const auto mip : mips)
        if (!graph.read(finish, mip, final_output_use, error))
            return false;
    if (use_generated_compute)
    {
        xr_vector<FrameImageGraph::QueueGroup> groups;
        xr_vector<FrameSubmissionGraph::Pass> submission_for_pass;
        const auto queue_family = [&frame](FrameSubmissionGraph::Queue queue)
        {
            if (queue == FrameSubmissionGraph::Queue::Compute)
                return frame.compute_queue_family;
            if (queue == FrameSubmissionGraph::Queue::Graphics)
                return frame.graphics_queue_family;
            return frame.copy_queue_family;
        };
        if (!graph.generate_submission_groups(*frame.submission_graph, queue_family, groups, submission_for_pass, error))
            return false;
        FrameImageGraph::ExecutionState execution;
        if (!graph.begin_execution(execution, error))
            return false;
        for (const FrameImageGraph::QueueGroup& group : groups)
        {
            VkCommandBuffer command = VK_NULL_HANDLE;
            if (group.submission == FrameSubmissionGraph::InvalidPass || !frame.request_submission_command_buffer(group.submission, group.queue, command, error))
                return false;
            if (!graph.execute_group(group, command, states, execution, { images_.cmd_pipeline_barrier }, error, frame.compute_queue_flags,
                    frame.semaphore_handoff))
                return false;
        }
    }
    else if (!graph.execute(frame.command_buffer, states, { images_.cmd_pipeline_barrier }, error, frame.command_queue_flags, frame.semaphore_handoff,
                 frame.command_queue))
        return false;
    pending_image_index_ = frame.image_index;
    pending_dynamic_safe_ = reject_dynamic_occluders;
    return true;
}

void HiZPyramid::commit_history(bool dynamic_mask_recorded)
{
    if (pending_image_index_ >= targets_.size())
    {
        // The camera history can advance even when no depth pyramid was recorded.
        reset_history();
        return;
    }
    targets_[pending_image_index_].initialized = true;
    last_image_index_ = pending_image_index_;
    pending_image_index_ = UINT32_MAX;
    history_valid_ = true;
    last_dynamic_safe_ = pending_dynamic_safe_ && dynamic_mask_recorded;
}

VkImageView HiZPyramid::view(uint32_t index) const
{
    return index < targets_.size() ? targets_[index].view : VK_NULL_HANDLE;
}

VkImage HiZPyramid::image(uint32_t index) const
{
    return index < targets_.size() ? targets_[index].image : VK_NULL_HANDLE;
}

void HiZPyramid::destroy()
{
    unsupported_format_ = false;
    if (device_)
    {
        for (Target& target : targets_)
        {
            if (images_.destroy_image_view)
            {
                for (VkImageView mip : target.mips)
                    if (mip)
                        images_.destroy_image_view(device_, mip, nullptr);
                if (target.view)
                    images_.destroy_image_view(device_, target.view, nullptr);
            }
            if (target.image)
            {
                if (image_pool_)
                    image_pool_->release(target.image);
                else if (images_.destroy_image)
                    images_.destroy_image(device_, target.image, nullptr);
            }
            if (target.memory && images_.free_memory)
                images_.free_memory(device_, target.memory, nullptr);
        }
        pipeline_.destroy();
        pair_pipeline_.destroy();
        sets_.clear();
        if (sampler_ && destroy_sampler_)
            destroy_sampler_(device_, sampler_, nullptr);
    }
    targets_.clear();
    depth_images_.clear();
    motion_images_.clear();
    reset_history();
    device_ = VK_NULL_HANDLE;
    extent_ = {};
    levels_ = 0;
    sampler_ = VK_NULL_HANDLE;
    recorded_dispatches_ = 0;
    image_pool_ = nullptr;
    sharing_ = {};
}
} // namespace xray::render::vulkan
