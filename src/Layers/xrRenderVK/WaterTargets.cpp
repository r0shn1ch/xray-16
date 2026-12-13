#include "WaterTargets.h"
#include "WaterReflectionMath.h"

#include <algorithm>
#include <cstring>

namespace xray::render::vulkan
{
bool WaterTargets::make_image(Image& target, std::string& error, bool attachment)
{
    return make_image(target, format_, extent_, VK_IMAGE_USAGE_SAMPLED_BIT |
        (attachment ? VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT : VK_IMAGE_USAGE_TRANSFER_DST_BIT),
        VK_IMAGE_ASPECT_COLOR_BIT, error);
}

static VkImageCreateInfo water_image_info(VkFormat format, VkExtent2D extent, VkImageUsageFlags usage)
{
    VkImageCreateInfo image{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    image.imageType = VK_IMAGE_TYPE_2D;
    image.format = format;
    image.extent = {extent.width, extent.height, 1};
    image.mipLevels = image.arrayLayers = 1;
    image.samples = VK_SAMPLE_COUNT_1_BIT;
    image.tiling = VK_IMAGE_TILING_OPTIMAL;
    image.usage = usage;
    image.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    return image;
}

bool WaterTargets::make_image(Image& target, VkFormat format, VkExtent2D extent, VkImageUsageFlags usage,
    VkImageAspectFlags aspect, std::string& error)
{
    const auto image = water_image_info(format, extent, usage);
    if (image_pool_)
    {
        if (!image_pool_->acquire(image, target.image, error, ImageOwner::Reflection))
        { error = "water color target: " + error; return false; }
    }
    else
    {
        if (vk_.create_image(device_, &image, nullptr, &target.image) != VK_SUCCESS)
        { error = "cannot create water color target"; return false; }
        VkMemoryRequirements requirements{};
        vk_.get_image_memory_requirements(device_, target.image, &requirements);
        uint32_t type = UINT32_MAX;
        for (uint32_t i = 0; i < memory_.memoryTypeCount; ++i)
            if ((requirements.memoryTypeBits & (1u << i)) &&
                (memory_.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
            { type = i; break; }
        if (type == UINT32_MAX)
        { error = "no device-local memory for water color target"; return false; }
        VkMemoryAllocateInfo allocation{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        allocation.allocationSize = requirements.size;
        allocation.memoryTypeIndex = type;
        if (vk_.allocate_memory(device_, &allocation, nullptr, &target.memory) != VK_SUCCESS ||
            vk_.bind_image_memory(device_, target.image, target.memory, 0) != VK_SUCCESS)
        { error = "cannot allocate water color target"; return false; }
    }
    VkImageViewCreateInfo view{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    view.image = target.image;
    view.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view.format = format;
    view.subresourceRange.aspectMask = aspect;
    view.subresourceRange.levelCount = view.subresourceRange.layerCount = 1;
    if (vk_.create_image_view(device_, &view, nullptr, &target.view) != VK_SUCCESS)
    { error = "cannot create water color view"; return false; }
    return true;
}

bool WaterTargets::initialize(VkPhysicalDevice physical, VkDevice device, VkFormat format, VkExtent2D extent,
    uint32_t count, const VkPhysicalDeviceMemoryProperties& memory,
    const FrameDispatch& dispatch, const BufferResourceDispatch& buffers,
    std::string& error, bool refraction_only, FrameImagePool* image_pool,
    VkRenderPass mask_pass, const std::vector<VkImageView>& depth_views)
{
    destroy();
    if (!physical || !device || format == VK_FORMAT_UNDEFINED || !extent.width || !extent.height ||
        !count || count > 16 || !dispatch.create_image || !dispatch.destroy_image ||
        !dispatch.get_format_properties ||
        !dispatch.get_image_memory_requirements || !dispatch.allocate_memory ||
        !dispatch.free_memory || !dispatch.bind_image_memory ||
        !dispatch.create_image_view || !dispatch.destroy_image_view ||
        !dispatch.cmd_copy_image || !dispatch.cmd_pipeline_barrier)
    { error = "water targets require complete Vulkan image and copy procedures"; return false; }
    VkFormatProperties properties{};
    dispatch.get_format_properties(physical, format, &properties);
    if (!(properties.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT))
    { error = "swapchain color format cannot be sampled by water targets"; return false; }
    const bool direct_mask = !refraction_only && mask_pass && depth_views.size() == count &&
        dispatch.create_framebuffer && dispatch.destroy_framebuffer &&
        (properties.optimalTilingFeatures & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT);
    physical_ = physical;
    device_ = device;
    format_ = format;
    extent_ = extent;
    memory_ = memory;
    vk_ = dispatch;
    image_pool_ = image_pool;
    targets_.resize(count);
    for (uint32_t index = 0; index < count; ++index)
    {
        auto& target = targets_[index];
        if (!make_image(target.refraction, error) || (!refraction_only && (!make_image(target.field, error, direct_mask) ||
            !target.constants.initialize(device, WaterUniformRange,
                VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                memory, buffers, error))))
        { destroy(); return false; }
        if (direct_mask)
        {
            const VkImageView attachments[]{target.field.view, depth_views[index]};
            VkFramebufferCreateInfo framebuffer{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
            framebuffer.renderPass = mask_pass;
            framebuffer.attachmentCount = 2;
            framebuffer.pAttachments = attachments;
            framebuffer.width = extent.width;
            framebuffer.height = extent.height;
            framebuffer.layers = 1;
            if (vk_.create_framebuffer(device_, &framebuffer, nullptr, &target.mask_framebuffer) != VK_SUCCESS)
            { error = "cannot create the Vulkan distortion field framebuffer"; destroy(); return false; }
        }
    }
    error.clear();
    return true;
}

bool WaterTargets::write_uniform(uint32_t index, const WaterSceneUniform& value,
    std::string& error)
{
    if (index >= targets_.size()) return false;
    auto& buffer = targets_[index].constants;
    const uint32_t header[4]{uint32_t(wave_upload_.count)};
    return buffer.write(0, &value, sizeof(value), error) &&
        buffer.write(sizeof(value), header, sizeof(header), error) &&
        (!wave_upload_.count || buffer.write(sizeof(value) + sizeof(header), wave_upload_.layers,
            wave_upload_.count * sizeof(WaterWaveUpload::Layer), error));
}

bool WaterTargets::can_cache_reflection(VkFormat depth_format, const MemoryBudget& budget) const
{
    if (std::none_of(budget.begin(), budget.end(), [](const HeapBudget& heap) { return heap.known(); }))
        return true;
    // Query the actual tiled requirements. The main and cached images have
    // different transfer usage and can select different memory types.
    MemoryForecast forecast;
    for (bool background : {false, true})
        for (bool depth : {false, true})
        {
            const auto format = depth ? depth_format : VK_FORMAT_R8G8B8A8_UNORM;
            const auto usage = (depth ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT :
                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) |
                (background ? VK_IMAGE_USAGE_TRANSFER_SRC_BIT : VK_IMAGE_USAGE_TRANSFER_DST_BIT) |
                (!background && !depth ? VK_IMAGE_USAGE_SAMPLED_BIT : 0);
            const auto info = water_image_info(format, reflection_extent_, usage);
            VkImage probe{};
            if (vk_.create_image(device_, &info, nullptr, &probe) != VK_SUCCESS)
                return false;
            VkMemoryRequirements requirements{};
            vk_.get_image_memory_requirements(device_, probe, &requirements);
            vk_.destroy_image(device_, probe, nullptr);
            uint32_t type = 0;
            for (; type < memory_.memoryTypeCount; ++type)
            {
                const auto flags = memory_.memoryTypes[type].propertyFlags;
                if ((requirements.memoryTypeBits & (1u << type)) && (flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) &&
                    !(flags & (VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT | VK_MEMORY_PROPERTY_PROTECTED_BIT)))
                    break;
            }
            if (type == memory_.memoryTypeCount) return false;
            forecast.add(memory_.memoryTypes[type].heapIndex, requirements.size, requirements.alignment);
        }
    return forecast.fits(budget);
}

bool WaterTargets::initialize_reflection(VkFormat depth_format, std::string& error, const MemoryBudget& budget)
{
    destroy_reflection();
    reflection_extent_ = {std::max(1u, extent_.width / 3), std::max(1u, extent_.height / 3)};
    const auto copyable = [&](VkFormat format) {
        VkFormatProperties properties{};
        vk_.get_format_properties(physical_, format, &properties);
        constexpr auto required = VK_FORMAT_FEATURE_TRANSFER_SRC_BIT | VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
        return (properties.optimalTilingFeatures & required) == required;
    };
    if (copyable(depth_format) && copyable(VK_FORMAT_R8G8B8A8_UNORM) &&
        can_cache_reflection(depth_format, budget) && create_reflection_targets(depth_format, true, error))
        return true;
    // Keep the original single pass on drivers without compatible copy formats
    // or when the extra color/depth pair could not be allocated.
    return create_reflection_targets(depth_format, false, error);
}

bool WaterTargets::create_reflection_targets(VkFormat depth_format, bool cache, std::string& error)
{
    // A reduced raster is sufficient for the rough water surface. The opaque
    // snapshot still uses full resolution for submerged geometry and glass.
    reflection_extent_ = {std::max(1u, extent_.width / 3), std::max(1u, extent_.height / 3)};
    constexpr auto color_format = VK_FORMAT_R8G8B8A8_UNORM;
    const auto fail = [&](const char* reason) {
        error = reason;
        destroy_reflection();
        return false;
    };
    if (!make_image(reflection_color_, color_format, reflection_extent_,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
            (cache ? VK_IMAGE_USAGE_TRANSFER_DST_BIT : 0), VK_IMAGE_ASPECT_COLOR_BIT, error) ||
        !make_image(reflection_depth_, depth_format, reflection_extent_,
            VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                (cache ? VK_IMAGE_USAGE_TRANSFER_DST_BIT : image_pool_ ? VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT : 0),
            VK_IMAGE_ASPECT_DEPTH_BIT, error))
    {
        destroy_reflection();
        return false;
    }
    VkAttachmentDescription attachments[2]{};
    attachments[0].format = color_format;
    attachments[0].samples = VK_SAMPLE_COUNT_1_BIT;
    attachments[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    attachments[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    attachments[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    attachments[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    attachments[0].finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    attachments[1] = attachments[0];
    attachments[1].format = depth_format;
    attachments[1].storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    attachments[1].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    const VkAttachmentReference color{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    const VkAttachmentReference depth{1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    VkSubpassDescription subpass{};
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.colorAttachmentCount = 1;
    subpass.pColorAttachments = &color;
    subpass.pDepthStencilAttachment = &depth;
    constexpr auto writes = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
        VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
    // Keep all three render passes compatible. On the graphics queue the
    // previous user may be a water sampler, a transfer or a depth attachment.
    constexpr auto access = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    const VkSubpassDependency dependencies[]{
        {VK_SUBPASS_EXTERNAL, 0, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT | writes, writes,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | access,
            access | VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT, 0},
        {0, VK_SUBPASS_EXTERNAL, writes, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            access, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT, 0}};
    VkRenderPassCreateInfo pass{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
    pass.attachmentCount = 2;
    pass.pAttachments = attachments;
    pass.subpassCount = 1;
    pass.pSubpasses = &subpass;
    pass.dependencyCount = 2;
    pass.pDependencies = dependencies;
    if (vk_.create_render_pass(device_, &pass, nullptr, &reflection_pass_) != VK_SUCCESS)
        return fail("cannot create water reflection pass");
    const VkImageView views[]{reflection_color_.view, reflection_depth_.view};
    VkFramebufferCreateInfo framebuffer{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
    framebuffer.renderPass = reflection_pass_;
    framebuffer.attachmentCount = 2;
    framebuffer.pAttachments = views;
    framebuffer.width = reflection_extent_.width;
    framebuffer.height = reflection_extent_.height;
    framebuffer.layers = 1;
    if (vk_.create_framebuffer(device_, &framebuffer, nullptr, &reflection_framebuffer_) != VK_SUCCESS)
        return fail("cannot create water reflection framebuffer");
    if (cache)
    {
        if (!make_image(background_color_, color_format, reflection_extent_,
                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                VK_IMAGE_ASPECT_COLOR_BIT, error) ||
            !make_image(background_depth_, depth_format, reflection_extent_,
                VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                VK_IMAGE_ASPECT_DEPTH_BIT, error))
        {
            destroy_reflection();
            return false;
        }
        attachments[0].finalLayout = attachments[1].finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        attachments[1].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        if (vk_.create_render_pass(device_, &pass, nullptr, &background_pass_) != VK_SUCCESS)
            return fail("cannot create water background pass");
        const VkImageView background_views[]{background_color_.view, background_depth_.view};
        framebuffer.renderPass = background_pass_;
        framebuffer.pAttachments = background_views;
        if (vk_.create_framebuffer(device_, &framebuffer, nullptr, &background_framebuffer_) != VK_SUCCESS)
            return fail("cannot create water background framebuffer");

        attachments[0].loadOp = attachments[1].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        attachments[0].initialLayout = attachments[1].initialLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        attachments[0].finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        attachments[1].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        attachments[1].storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        if (vk_.create_render_pass(device_, &pass, nullptr, &models_pass_) != VK_SUCCESS)
            return fail("cannot create dynamic water reflection pass");
    }
    error.clear();
    return true;
}

WaterTargets::ReflectionUpdate WaterTargets::reflection_view(
    const WaterSceneUniform& scene, float height, uint64_t revision, bool visible,
    const std::array<float, 12>& light, float (&projection)[16])
{
    if (!reflection_pass_ || !std::isfinite(height) || scene.camera_position[1] <= height)
        return ReflectionUpdate::Reuse;

    if (reflection_valid_ && reflection_revision_ == revision && height == reflection_height_ &&
        water_reflection_covers(reflection_camera_, scene.inverse_view_projection, reflection_eye_))
    {
        const float shift = std::hypot(scene.camera_position[0] - reflection_eye_[0],
            scene.camera_position[1] - reflection_eye_[1], scene.camera_position[2] - reflection_eye_[2]);
        const float distance = scene.camera_position[1] - height;
        const auto scale = [&](unsigned i) {
            return std::hypot(reflection_projection_[i], reflection_projection_[i+4], reflection_projection_[i+8]);
        };
        // At the nearest possible point on the plane, estimate parallax in
        // reflection texels. Keep the last valid image during occlusion.
        const float parallax = shift * .5f * std::max(scale(0) * reflection_extent_.width,
            scale(1) * reflection_extent_.height) / distance;
        if (!visible && parallax <= std::min(reflection_extent_.width, reflection_extent_.height) *
                (1.f - WaterReflectionGuardScale) * .5f)
            return ReflectionUpdate::Reuse;
        if (visible && background_pass_ && parallax <= 1.f && !water_reflection_light_changed(reflection_light_, light))
        {
            std::copy_n(reflection_projection_, 16, projection);
            return ReflectionUpdate::Models;
        }
    }
    // Leaving the guard band invalidates the image, not the occlusion result.
    // Keep measuring the actual water draws. Until a new capture is needed,
    // newly exposed pixels can use the shader's normal fallback.
    if (!visible || !water_reflection_projection(scene.view_projection, scene.inverse_view_projection, height, projection))
    {
        reflection_valid_ = false;
        return ReflectionUpdate::Reuse;
    }
    return background_pass_ ? ReflectionUpdate::Background : ReflectionUpdate::Full;
}

void WaterTargets::use_reflection(WaterSceneUniform& scene, float height, uint64_t revision) const
{
    scene.reflection_params[1] = reflection_valid_ && reflection_revision_ == revision &&
        std::abs(height - reflection_height_) < .05f && scene.camera_position[1] > height ? 1.f : 0.f;
    scene.reflection_params[0] = reflection_height_;
    std::copy_n(reflection_projection_, 16, scene.reflection_projection);
}

void WaterTargets::restore_background(VkCommandBuffer command) const
{
    // Restore both attachments so moving models can disappear and still be
    // occluded by the shore. Only the static pair survives between updates.
    const VkImage sources[]{background_color_.image, background_depth_.image};
    const VkImage destinations[]{reflection_color_.image, reflection_depth_.image};
    const VkImageAspectFlags aspects[]{VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_ASPECT_DEPTH_BIT};
    VkImageMemoryBarrier barriers[2]{};
    for (unsigned i = 0; i < 2; ++i)
    {
        auto& barrier = barriers[i];
        barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.image = destinations[i];
        barrier.subresourceRange = {aspects[i], 0, 1, 0, 1};
    }
    const auto previous = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
        VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
        VK_PIPELINE_STAGE_TRANSFER_BIT;
    vk_.cmd_pipeline_barrier(command, previous, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 2, barriers);
    for (unsigned i = 0; i < 2; ++i)
    {
        VkImageCopy region{};
        region.srcSubresource = region.dstSubresource = {aspects[i], 0, 0, 1};
        region.extent = {reflection_extent_.width, reflection_extent_.height, 1};
        vk_.cmd_copy_image(command, sources[i], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            destinations[i], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
    }
}

void WaterTargets::begin_reflection(const FrameRecordingContext& frame, FrameRecordingContext& reflection,
    ReflectionUpdate update) const
{
    if (update == ReflectionUpdate::Models)
        restore_background(frame.command_buffer);
    VkClearValue clear[2]{};
    clear[1].depthStencil.depth = 1.f;
    VkRenderPassBeginInfo begin{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
    begin.renderPass = update == ReflectionUpdate::Background ? background_pass_ :
        update == ReflectionUpdate::Models ? models_pass_ : reflection_pass_;
    begin.framebuffer = update == ReflectionUpdate::Background ? background_framebuffer_ : reflection_framebuffer_;
    begin.renderArea = {{0, 0}, reflection_extent_};
    begin.clearValueCount = 2;
    begin.pClearValues = clear;
    vk_.cmd_begin_render_pass(frame.command_buffer, &begin, VK_SUBPASS_CONTENTS_INLINE);
    reflection = frame;
    reflection.reflection_capture = true;
    reflection.render_pass = begin.renderPass;
    reflection.framebuffer = begin.framebuffer;
    reflection.extent = reflection_extent_;
    reflection.viewport_offset = {};
    reflection.geometry_scissor.reset();
}

void WaterTargets::end_reflection(const FrameRecordingContext& frame, const WaterSceneUniform& scene,
    const float (&projection)[16], float height, uint64_t revision, const std::array<float, 12>& light)
{
    vk_.cmd_end_render_pass(frame.command_buffer);
    if (frame.render_pass != models_pass_)
    {
        std::copy_n(projection, 16, reflection_projection_);
        std::copy_n(scene.camera_position, 3, reflection_eye_);
        std::copy_n(scene.view_projection, 16, reflection_camera_);
        reflection_height_ = height;
        reflection_revision_ = revision;
        reflection_light_ = light;
    }
    reflection_valid_ = reflection_initialized_ = true;
}

void WaterTargets::initialize_reflection_sample(const FrameRecordingContext& frame)
{
    if (!reflection_initialized_ && reflection_framebuffer_)
    {
        FrameRecordingContext reflection;
        begin_reflection(frame, reflection, ReflectionUpdate::Full);
        vk_.cmd_end_render_pass(frame.command_buffer);
        reflection_initialized_ = true;
    }
}

void WaterTargets::invalidate_reflection()
{
    reflection_valid_ = reflection_initialized_ = false;
    visibility_.invalidate();
}

bool WaterTargets::capture(VkCommandBuffer command, VkImage source, uint32_t index)
{
    return capture_images(command, source, index, false);
}

bool WaterTargets::capture_distortion(VkCommandBuffer command, VkImage source, uint32_t index)
{
    return capture_images(command, source, index, true);
}

VkFramebuffer WaterTargets::distortion_framebuffer(uint32_t index) const
{
    return index < targets_.size() ? targets_[index].mask_framebuffer : VK_NULL_HANDLE;
}

void WaterTargets::finish_distortion_field(VkCommandBuffer command, uint32_t index) const
{
    // The mask pass discards old contents on begin and leaves the current
    // color attachment ready for an explicit transition to shader reads.
    VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    barrier.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = targets_[index].field.image;
    barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vk_.cmd_pipeline_barrier(command, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &barrier);
}

bool WaterTargets::capture_images(VkCommandBuffer command, VkImage source, uint32_t index, bool distortion)
{
    if (!command || !source || index >= targets_.size() ||
        (distortion && (!targets_[index].field.image || targets_[index].mask_framebuffer))) return false;
    const auto& target = targets_[index];
    const VkImage destination = distortion ? target.field.image : target.refraction.image;
    // The caller transitions the source. We replace every pixel of the
    // destination after any earlier fragment reads on this queue finish.
    VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = destination;
    barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vk_.cmd_pipeline_barrier(command, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &barrier);

    VkImageCopy region{};
    region.srcSubresource = region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.extent = {extent_.width, extent_.height, 1};
    vk_.cmd_copy_image(command, source, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        destination, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    vk_.cmd_pipeline_barrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &barrier);
    return true;
}

VkImageView WaterTargets::refraction(uint32_t index) const
{ return index < targets_.size() ? targets_[index].refraction.view : VK_NULL_HANDLE; }
VkImageView WaterTargets::distortion_field(uint32_t index) const
{ return index < targets_.size() ? targets_[index].field.view : VK_NULL_HANDLE; }
VkBuffer WaterTargets::uniform(uint32_t index) const
{ return index < targets_.size() ? targets_[index].constants.handle() : VK_NULL_HANDLE; }

void WaterTargets::release_image(Image& image)
{
    if (image.view) vk_.destroy_image_view(device_, image.view, nullptr);
    if (image.image)
    {
        if (image_pool_) image_pool_->release(image.image);
        else vk_.destroy_image(device_, image.image, nullptr);
    }
    if (image.memory) vk_.free_memory(device_, image.memory, nullptr);
    image = {};
}

void WaterTargets::destroy_reflection()
{
    visibility_.destroy(device_, vk_);
    if (background_framebuffer_) vk_.destroy_framebuffer(device_, background_framebuffer_, nullptr);
    if (models_pass_) vk_.destroy_render_pass(device_, models_pass_, nullptr);
    if (background_pass_) vk_.destroy_render_pass(device_, background_pass_, nullptr);
    background_framebuffer_ = VK_NULL_HANDLE;
    background_pass_ = models_pass_ = VK_NULL_HANDLE;
    release_image(background_depth_);
    release_image(background_color_);
    if (reflection_framebuffer_) vk_.destroy_framebuffer(device_, reflection_framebuffer_, nullptr);
    if (reflection_pass_) vk_.destroy_render_pass(device_, reflection_pass_, nullptr);
    release_image(reflection_depth_);
    release_image(reflection_color_);
    reflection_pass_ = VK_NULL_HANDLE;
    reflection_framebuffer_ = VK_NULL_HANDLE;
    invalidate_reflection();
}

void WaterTargets::destroy()
{
    destroy_reflection();
    if (device_)
        for (auto& target : targets_)
        {
            if (target.mask_framebuffer)
                vk_.destroy_framebuffer(device_, target.mask_framebuffer, nullptr);
            target.constants.destroy();
            release_image(target.refraction);
            release_image(target.field);
        }
    targets_.clear();
    physical_ = VK_NULL_HANDLE;
    device_ = VK_NULL_HANDLE;
    format_ = VK_FORMAT_UNDEFINED;
    extent_ = {};
    vk_ = {};
    image_pool_ = nullptr;
}
}
