#include "SunShadowTargets.h"
#include "xrCommon/xr_string.h"
#include "NvrhiCommands.h"
#include "ShadowRenderPass.h"
#include <algorithm>

namespace xray::render::vulkan
{
bool SunShadowTargets::initialize(VkDevice device, VkFormat format, uint32_t image_count, const VkPhysicalDeviceMemoryProperties& memory,
    const FrameDispatch& dispatch, const BufferResourceDispatch& buffers, PFN_vkCreateSampler create_sampler, PFN_vkDestroySampler destroy_sampler,
    xr_string& error, FrameImagePool* image_pool, uint32_t size, PFN_vkGetRenderAreaGranularity get_granularity)
{
    destroy();
    if (!device ||
        format == VK_FORMAT_UNDEFINED ||
        !image_count ||
        image_count > 16 ||
        !size ||
        !dispatch.create_image ||
        !dispatch.destroy_image ||
        !dispatch.get_image_memory_requirements ||
        !dispatch.allocate_memory ||
        !dispatch.bind_image_memory ||
        !dispatch.create_image_view ||
        !dispatch.create_framebuffer ||
        !dispatch.create_render_pass ||
        !dispatch.cmd_begin_render_pass ||
        !dispatch.cmd_end_render_pass ||
        !create_sampler ||
        !destroy_sampler)
    {
        error = "shadow targets need complete Vulkan image procedures";
        return false;
    }
    device_ = device;
    vk_ = dispatch;
    destroy_sampler_ = destroy_sampler;
    image_pool_ = image_pool;
    size_ = size;
    format_ = format;
    VkAttachmentDescription depth{};
    depth.format = format;
    depth.samples = VK_SAMPLE_COUNT_1_BIT;
    depth.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    depth.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    depth.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    depth.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    depth.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    depth.finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
    const VkAttachmentReference reference{ 0, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL };
    VkSubpassDescription subpass{};
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.pDepthStencilAttachment = &reference;
    VkRenderPassCreateInfo pass{ VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO };
    pass.attachmentCount = 1;
    pass.pAttachments = &depth;
    pass.subpassCount = 1;
    pass.pSubpasses = &subpass;
    pass.dependencyCount = static_cast<uint32_t>(ShadowSubpassDependencies.size());
    pass.pDependencies = ShadowSubpassDependencies.data();
    if (vk_.targets.create(vk_.create_render_pass, device, pass, &pass_) != VK_SUCCESS)
    {
        error = "cannot create shadow render pass";
        destroy();
        return false;
    }
    if (get_granularity)
    {
        // Compatible with the full-clear pass and its framebuffer.
        depth.initialLayout = depth.finalLayout;
        VkRenderPass compatible{};
        if (vk_.targets.create(vk_.create_render_pass, device, pass, &compatible) == VK_SUCCESS)
        {
            partial_pass_ = compatible;
            get_granularity(device, partial_pass_, &granularity_);
        }
    }
    VkSamplerCreateInfo sampler{ VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
    sampler.magFilter = sampler.minFilter = VK_FILTER_NEAREST;
    sampler.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sampler.addressModeU = sampler.addressModeV = sampler.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sampler.maxLod = VK_LOD_CLAMP_NONE;
    sampler.maxAnisotropy = 1.f;
    if (create_sampler(device, &sampler, nullptr, &sampler_) != VK_SUCCESS)
    {
        error = "cannot create shadow sampler";
        destroy();
        return false;
    }
    targets_.resize(image_count);
    for (Target& target : targets_)
    {
        VkImageCreateInfo image{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
        image.imageType = VK_IMAGE_TYPE_2D;
        image.format = format;
        image.extent = { size_, size_, 1 };
        image.mipLevels = image.arrayLayers = 1;
        image.samples = VK_SAMPLE_COUNT_1_BIT;
        image.tiling = VK_IMAGE_TILING_OPTIMAL;
        image.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        image.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (image_pool_)
        {
            if (!image_pool_->acquire(image, target.image, error, ImageOwner::Shadow))
            {
                error = "sun shadow image: " + error;
                destroy();
                return false;
            }
        }
        else
        {
            if (vk_.create_image(device, &image, nullptr, &target.image) != VK_SUCCESS)
            {
                error = "cannot create shadow depth image";
                destroy();
                return false;
            }
            VkMemoryRequirements requirements{};
            vk_.get_image_memory_requirements(device, target.image, &requirements);
            uint32_t type = UINT32_MAX;
            for (uint32_t i = 0; i < memory.memoryTypeCount; ++i)
                if ((requirements.memoryTypeBits & (1u << i)) && (memory.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
                {
                    type = i;
                    break;
                }
            if (type == UINT32_MAX)
            {
                error = "no device-local memory for shadow image";
                destroy();
                return false;
            }
            VkMemoryAllocateInfo allocation{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
            allocation.allocationSize = requirements.size;
            allocation.memoryTypeIndex = type;
            if (vk_.allocate_memory(device, &allocation, nullptr, &target.memory) != VK_SUCCESS ||
                vk_.bind_image_memory(device, target.image, target.memory, 0) != VK_SUCCESS)
            {
                error = "cannot bind shadow depth image";
                destroy();
                return false;
            }
        }
        VkImageViewCreateInfo view{ VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
        view.image = target.image;
        view.viewType = VK_IMAGE_VIEW_TYPE_2D;
        view.format = format;
        view.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
        view.subresourceRange.levelCount = view.subresourceRange.layerCount = 1;
        if (vk_.create_image_view(device, &view, nullptr, &target.view) != VK_SUCCESS)
        {
            error = "cannot create shadow image view";
            destroy();
            return false;
        }
        VkFramebufferCreateInfo framebuffer{ VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO };
        framebuffer.renderPass = pass_;
        framebuffer.attachmentCount = 1;
        framebuffer.pAttachments = &target.view;
        framebuffer.width = framebuffer.height = size_;
        framebuffer.layers = 1;
        if (vk_.targets.create(vk_.create_framebuffer, device, framebuffer, &target.framebuffer) != VK_SUCCESS ||
            !target.constants.initialize(device, sizeof(SunShadowUniform), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, memory, buffers, error))
        {
            if (error.empty())
                error = "cannot create shadow framebuffer";
            destroy();
            return false;
        }
    }
    error.clear();
    return true;
}

bool SunShadowTargets::update_uniform(uint32_t image, const SunShadowUniform& constants, xr_string& error)
{
    if (image >= targets_.size())
    {
        error = "invalid shadow uniform image";
        return false;
    }
    return targets_[image].constants.write(0, &constants, sizeof(constants), error);
}

bool SunShadowTargets::needs_pass(uint32_t image, bool draw_casters) const
{
    return draw_casters || image >= targets_.size() || !targets_[image].known_clear;
}

SunShadowTargets::Region SunShadowTargets::region(uint32_t image, std::optional<VkRect2D> caster_scissor) const
{
    Region result{
        { { 0, 0 }, { size_, size_ } },
        caster_scissor
    };
    if (!partial_pass_ || !caster_scissor || image >= targets_.size() || !targets_[image].contents_valid || !granularity_.width || !granularity_.height)
        return result;

    const auto& old = targets_[image].previous_casters;
    const auto& next = *caster_scissor;
    const auto aligned = [this](int32_t start, uint32_t extent, int32_t previous, uint32_t previous_extent, uint32_t step)
    {
        const uint32_t first = previous_extent ? std::min(start, previous) : start;
        const uint32_t last = std::max(uint64_t(start) + extent, uint64_t(previous) + previous_extent);
        const uint32_t begin = first / step * step;
        const uint32_t end = std::min<uint64_t>(size_, (uint64_t(last) + step - 1) / step * step);
        return std::pair{ int32_t(begin), end - begin };
    };
    const auto [x, width] = aligned(next.offset.x, next.extent.width, old.offset.x, old.extent.width, granularity_.width);
    const auto [y, height] = aligned(next.offset.y, next.extent.height, old.offset.y, old.extent.height, granularity_.height);
    if (width < size_ || height < size_)
    {
        result.clear_area = {
            {     x,      y },
            { width, height }
        };
        result.preserve_contents = true;
    }
    return result;
}

bool SunShadowTargets::begin(const FrameRecordingContext& frame, const Region& region, FrameRecordingContext& shadow_frame, xr_string& error)
{
    if (!pass_ || !frame.command_buffer || frame.image_index >= targets_.size())
    {
        error = "shadow render target is unavailable";
        return false;
    }
    VkRenderPassBeginInfo begin{ VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO };
    begin.renderPass = region.preserve_contents ? partial_pass_ : pass_;
    begin.framebuffer = targets_[frame.image_index].framebuffer;
    begin.renderArea = region.clear_area;
    begin.clearValueCount = 1;
    VkClearValue depth_clear{};
    depth_clear.depthStencil = { 1.f, 0 };
    begin.pClearValues = &depth_clear;
    rhi_commands::beginPass(vk_.cmd_begin_render_pass, frame.command_buffer, &begin, VK_SUBPASS_CONTENTS_INLINE, 1, &vk_.targets);
    shadow_frame = frame;
    // The pipeline and shader selection use the compatible pass's canonical identity.
    shadow_frame.render_pass = pass_;
    shadow_frame.framebuffer = begin.framebuffer;
    shadow_frame.extent = { size_, size_ };
    shadow_frame.geometry_scissor = region.caster_scissor;
    error.clear();
    return true;
}

void SunShadowTargets::swap(SunShadowTargets& other) noexcept
{
    using std::swap;
    swap(device_, other.device_);
    swap(pass_, other.pass_);
    swap(partial_pass_, other.partial_pass_);
    swap(granularity_, other.granularity_);
    swap(sampler_, other.sampler_);
    swap(size_, other.size_);
    swap(format_, other.format_);
    swap(vk_, other.vk_);
    swap(destroy_sampler_, other.destroy_sampler_);
    swap(image_pool_, other.image_pool_);
    swap(targets_, other.targets_);
}

void SunShadowTargets::end(const FrameRecordingContext& frame, bool drew_casters)
{
    rhi_commands::endPass(vk_.cmd_end_render_pass, frame.command_buffer);
    auto& target = targets_[frame.image_index];
    target.known_clear = !drew_casters;
    target.contents_valid = true;
    target.previous_casters = drew_casters ? frame.geometry_scissor.value_or(VkRect2D{
                                                 {     0,     0 },
                                                 { size_, size_ }
    }) :
                                             VkRect2D{};
}

void SunShadowTargets::invalidate_contents()
{
    for (auto& target : targets_)
    {
        target.known_clear = false;
        target.contents_valid = false;
    }
}

bool SunShadowTargets::set_visibility_enabled(uint32_t image, bool enabled, xr_string& error)
{
    if (image >= targets_.size())
    {
        error = "invalid sun visibility image";
        return false;
    }
    const float value = enabled ? 1.f : 0.f;
    return targets_[image].constants.write(offsetof(SunShadowUniform, ambient_color) + 3 * sizeof(float), &value, sizeof(value), error);
}

void SunShadowTargets::destroy()
{
    if (device_)
    {
        for (Target& target : targets_)
        {
            target.constants.destroy();
            if (target.framebuffer)
                vk_.targets.destroyFramebuffer(vk_.destroy_framebuffer, device_, target.framebuffer);
            if (target.view)
                vk_.destroy_image_view(device_, target.view, nullptr);
            if (target.image)
            {
                if (image_pool_)
                    image_pool_->release(target.image);
                else
                    vk_.destroy_image(device_, target.image, nullptr);
            }
            if (target.memory)
                vk_.free_memory(device_, target.memory, nullptr);
        }
        if (sampler_)
            destroy_sampler_(device_, sampler_, nullptr);
        if (partial_pass_)
            vk_.targets.destroy(vk_.destroy_render_pass, device_, partial_pass_);
        if (pass_)
            vk_.targets.destroy(vk_.destroy_render_pass, device_, pass_);
    }
    targets_.clear();
    device_ = VK_NULL_HANDLE;
    pass_ = VK_NULL_HANDLE;
    partial_pass_ = VK_NULL_HANDLE;
    granularity_ = { 1, 1 };
    sampler_ = VK_NULL_HANDLE;
    size_ = Size;
    format_ = VK_FORMAT_UNDEFINED;
    vk_ = {};
    destroy_sampler_ = nullptr;
    image_pool_ = nullptr;
}
} // namespace xray::render::vulkan
