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

bool WaterTargets::make_image(Image& target, VkFormat format, VkExtent2D extent, VkImageUsageFlags usage,
    VkImageAspectFlags aspect, std::string& error)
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
    if (image_pool_)
    {
        if (!image_pool_->acquire(image, target.image, error))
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
            !target.constants.initialize(device, sizeof(WaterSceneUniform),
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
    return index < targets_.size() &&
        targets_[index].constants.write(0, &value, sizeof(value), error);
}

bool WaterTargets::initialize_reflection(VkFormat depth_format, std::string& error)
{
    destroy_reflection();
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
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_COLOR_BIT, error) ||
        !make_image(reflection_depth_, depth_format, reflection_extent_,
            VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_ASPECT_DEPTH_BIT, error))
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
    // This image is reused across frame slots, on the graphics queue only.
    const VkSubpassDependency dependencies[]{
        {VK_SUBPASS_EXTERNAL, 0, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | writes, writes,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, 0},
        {0, VK_SUBPASS_EXTERNAL, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, 0}};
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
    error.clear();
    return true;
}

bool WaterTargets::reflection_view(const WaterSceneUniform& scene, float height, uint64_t revision,
    float (&projection)[16])
{
    if (!reflection_pass_ || !std::isfinite(height) || scene.camera_position[1] <= height)
        return false;
    const auto elapsed = std::chrono::steady_clock::now() - reflection_time_;
    const float eye_shift = std::hypot(scene.camera_position[0] - reflection_eye_[0],
        scene.camera_position[1] - reflection_eye_[1], scene.camera_position[2] - reflection_eye_[2]);
    // Clip w carries the eye direction. TAA jitter only changes clip x/y.
    const auto& camera = scene.view_projection;
    const float alignment = reflection_direction_[0] * camera[3] + reflection_direction_[1] * camera[7] +
        reflection_direction_[2] * camera[11];
    const auto interval = std::chrono::milliseconds(eye_shift < .06f && alignment > .9999f ? 140 : 45);
    if (reflection_valid_ && reflection_revision_ == revision && std::abs(height - reflection_height_) < .05f &&
        eye_shift < 3.f && alignment > .975f && elapsed < interval)
        return false;
    if (!water_reflection_projection(scene.view_projection, scene.inverse_view_projection, height, projection))
    {
        invalidate_reflection();
        return false;
    }
    return true;
}

void WaterTargets::use_reflection(WaterSceneUniform& scene, float height, uint64_t revision) const
{
    scene.reflection_params[1] = reflection_valid_ && reflection_revision_ == revision &&
        std::abs(height - reflection_height_) < .05f && scene.camera_position[1] > height ? 1.f : 0.f;
    scene.reflection_params[0] = reflection_height_;
    std::copy_n(reflection_projection_, 16, scene.reflection_projection);
}

bool WaterTargets::begin_reflection(const FrameRecordingContext& frame, FrameRecordingContext& reflection) const
{
    if (!frame.command_buffer || !reflection_framebuffer_)
        return false;
    VkClearValue clear[2]{};
    clear[1].depthStencil.depth = 1.f;
    VkRenderPassBeginInfo begin{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
    begin.renderPass = reflection_pass_;
    begin.framebuffer = reflection_framebuffer_;
    begin.renderArea = {{0, 0}, reflection_extent_};
    begin.clearValueCount = 2;
    begin.pClearValues = clear;
    vk_.cmd_begin_render_pass(frame.command_buffer, &begin, VK_SUBPASS_CONTENTS_INLINE);
    reflection = frame;
    reflection.render_pass = reflection_pass_;
    reflection.framebuffer = reflection_framebuffer_;
    reflection.extent = reflection_extent_;
    reflection.viewport_offset = {};
    reflection.geometry_scissor.reset();
    return true;
}

void WaterTargets::end_reflection(const FrameRecordingContext& frame, const WaterSceneUniform& scene,
    const float (&projection)[16], float height, uint64_t revision)
{
    vk_.cmd_end_render_pass(frame.command_buffer);
    std::copy_n(projection, 16, reflection_projection_);
    std::copy_n(scene.camera_position, 3, reflection_eye_);
    reflection_direction_[0] = scene.view_projection[3];
    reflection_direction_[1] = scene.view_projection[7];
    reflection_direction_[2] = scene.view_projection[11];
    reflection_height_ = height;
    reflection_revision_ = revision;
    reflection_time_ = std::chrono::steady_clock::now();
    reflection_valid_ = reflection_initialized_ = true;
}

void WaterTargets::initialize_reflection_sample(const FrameRecordingContext& frame)
{
    FrameRecordingContext reflection;
    if (!reflection_initialized_ && begin_reflection(frame, reflection))
    {
        vk_.cmd_end_render_pass(frame.command_buffer);
        reflection_initialized_ = true;
    }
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
    device_ = VK_NULL_HANDLE;
    format_ = VK_FORMAT_UNDEFINED;
    extent_ = {};
    vk_ = {};
    image_pool_ = nullptr;
}
}
