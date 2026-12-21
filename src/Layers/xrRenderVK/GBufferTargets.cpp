#include "GBufferTargets.h"
#include "xrCommon/xr_string.h"
#include "NvrhiCommands.h"
#include "GBufferReads.h"
#include "FrameImageGraph.h"

#include <algorithm>
#include <chrono>

namespace xray::render::vulkan
{
bool negotiate_gbuffer_msaa(VkPhysicalDevice physical, const VkPhysicalDeviceProperties& properties, VkFormat color_format, VkFormat depth_format,
    VkSampleCountFlagBits requested, PFN_vkGetPhysicalDeviceImageFormatProperties image_properties,
    const VkPhysicalDeviceDepthStencilResolveProperties& resolve_properties, PFN_vkCreateRenderPass2 create_render_pass, GBufferMsaaConfig& result,
    xr_string& error, VkFormat scene_color_format)
{
    result = {};
    const uint32_t count = static_cast<uint32_t>(requested);
    constexpr uint32_t allowed =
        VK_SAMPLE_COUNT_2_BIT | VK_SAMPLE_COUNT_4_BIT | VK_SAMPLE_COUNT_8_BIT | VK_SAMPLE_COUNT_16_BIT | VK_SAMPLE_COUNT_32_BIT | VK_SAMPLE_COUNT_64_BIT;
    if (!physical ||
        !image_properties ||
        !create_render_pass ||
        !(count & allowed) ||
        (count & (count - 1)) ||
        color_format == VK_FORMAT_UNDEFINED ||
        depth_format == VK_FORMAT_UNDEFINED)
    {
        error = "invalid MSAA capability request";
        return false;
    }
    VkImageFormatProperties color{}, depth{}, scene_color{}, scene_depth{};
    if (image_properties(physical, color_format, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, 0,
            &color) != VK_SUCCESS ||
        image_properties(physical, depth_format, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL,
            VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, 0, &depth) != VK_SUCCESS ||
        image_properties(physical, depth_format, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL,
            VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, 0, &scene_depth) != VK_SUCCESS)
    {
        error = "MSAA attachment formats or usages are unsupported";
        return false;
    }
    if (scene_color_format != VK_FORMAT_UNDEFINED &&
        image_properties(physical, scene_color_format, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, 0, &scene_color) !=
            VK_SUCCESS)
    {
        error = "MSAA scene color format or usage is unsupported";
        return false;
    }
    const bool stencil =
        depth_format == VK_FORMAT_D16_UNORM_S8_UINT || depth_format == VK_FORMAT_D24_UNORM_S8_UINT || depth_format == VK_FORMAT_D32_SFLOAT_S8_UINT;
    const VkSampleCountFlags supported = color.sampleCounts &
        depth.sampleCounts &
        scene_depth.sampleCounts &
        (stencil ? properties.limits.framebufferStencilSampleCounts : ~VkSampleCountFlags{ 0 }) &
        (scene_color_format == VK_FORMAT_UNDEFINED ? ~VkSampleCountFlags{ 0 } : scene_color.sampleCounts) &
        properties.limits.framebufferColorSampleCounts &
        properties.limits.framebufferDepthSampleCounts;
    VkSampleCountFlagBits selected = VK_SAMPLE_COUNT_1_BIT;
    for (uint32_t candidate = count; candidate >= 2; candidate >>= 1)
        if (supported & candidate)
        {
            selected = static_cast<VkSampleCountFlagBits>(candidate);
            break;
        }
    if (selected == VK_SAMPLE_COUNT_1_BIT)
    {
        error = "no supported multisample count for color and depth";
        return false;
    }
    VkResolveModeFlags depth_modes = resolve_properties.supportedDepthResolveModes;
    const bool independent_none = resolve_properties.independentResolve || resolve_properties.independentResolveNone;
    if (stencil && !independent_none)
        depth_modes &= resolve_properties.supportedStencilResolveModes;
    const VkResolveModeFlagBits mode = depth_modes & VK_RESOLVE_MODE_MIN_BIT ? VK_RESOLVE_MODE_MIN_BIT :
        depth_modes & VK_RESOLVE_MODE_SAMPLE_ZERO_BIT                        ? VK_RESOLVE_MODE_SAMPLE_ZERO_BIT :
                                                                               VK_RESOLVE_MODE_NONE;
    if (mode == VK_RESOLVE_MODE_NONE)
    {
        error = "device has no compatible depth/stencil resolve mode";
        return false;
    }
    result.samples = selected;
    result.depth_resolve = mode;
    result.stencil_resolve = stencil && !independent_none ? mode : VK_RESOLVE_MODE_NONE;
    result.create_render_pass = create_render_pass;
    error.clear();
    return true;
}

bool GBufferTargets::create_attachment(VkFormat format, VkImageUsageFlags usage, VkImageAspectFlags aspect, Attachment& target, xr_string& error,
    VkSampleCountFlagBits samples)
{
    VkImageCreateInfo image{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
    image.imageType = VK_IMAGE_TYPE_2D;
    image.format = format;
    image.extent = { extent_.width, extent_.height, 1 };
    image.mipLevels = image.arrayLayers = 1;
    image.samples = samples;
    image.tiling = VK_IMAGE_TILING_OPTIMAL;
    image.usage = usage;
    sharing_.apply(image);
    if (image_pool_)
    {
        if (!image_pool_->acquire(image, target.image, error))
        {
            error = "Vulkan G-buffer image: " + error;
            return false;
        }
    }
    else if (vk_.create_image(device_, &image, nullptr, &target.image) != VK_SUCCESS)
    {
        error = "could not create Vulkan G-buffer image";
        return false;
    }
    if (!image_pool_)
    {
        VkMemoryRequirements requirements{};
        vk_.get_image_memory_requirements(device_, target.image, &requirements);
        uint32_t memory_type = UINT32_MAX;
        for (uint32_t i = 0; i < memory_.memoryTypeCount; ++i)
            if ((requirements.memoryTypeBits & (1u << i)) && (memory_.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
            {
                memory_type = i;
                break;
            }
        if (memory_type == UINT32_MAX)
        {
            error = "no device-local memory for G-buffer image";
            return false;
        }
        VkMemoryAllocateInfo allocation{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
        allocation.allocationSize = requirements.size;
        allocation.memoryTypeIndex = memory_type;
        if (vk_.allocate_memory(device_, &allocation, nullptr, &target.memory) != VK_SUCCESS ||
            vk_.bind_image_memory(device_, target.image, target.memory, 0) != VK_SUCCESS)
        {
            error = "could not allocate Vulkan G-buffer image memory";
            return false;
        }
    }
    VkImageViewCreateInfo view{ VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
    view.image = target.image;
    view.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view.format = format;
    view.subresourceRange.aspectMask = aspect;
    view.subresourceRange.levelCount = view.subresourceRange.layerCount = 1;
    if (vk_.create_image_view(device_, &view, nullptr, &target.view) != VK_SUCCESS)
    {
        error = "could not create Vulkan G-buffer image view";
        return false;
    }
    return true;
}

bool GBufferTargets::initialize(VkPhysicalDevice physical_device, VkDevice device, VkExtent2D extent, uint32_t image_count, VkFormat depth_format,
    const VkPhysicalDeviceMemoryProperties& memory, const FrameDispatch& dispatch, PFN_vkCreateSampler create_sampler, PFN_vkDestroySampler destroy_sampler,
    xr_string& error, FrameImagePool* image_pool, bool enable_depth_readback, const GBufferMsaaConfig* msaa, const FrameImageSharing* sharing,
    bool enable_pass_begin_probe, const GBufferCombineRequest* combine)
{
    if (combine &&
        !enable_pass_begin_probe &&
        !enable_depth_readback &&
        !msaa &&
        image_count &&
        image_count <= 16 &&
        combine->outputs.size() == image_count &&
        std::all_of(combine->outputs.begin(), combine->outputs.end(),
            [](VkImageView view)
            {
                return view != VK_NULL_HANDLE;
            }))
    {
        constexpr auto color = VK_FORMAT_R8G8B8A8_UNORM;
        const GBufferPassKey base{
            { color, color, color, depth_format }
        };
        const bool profiling =
            combine->queries && *combine->queries && combine->input.compatible() && combine->measurement.candidate == base.combined(combine->input);
        if ((profiling || combine->measurement.allows(device, base, combine->input, extent, combine->workload)) &&
            initialize_targets(physical_device, device, extent, image_count, depth_format, memory, dispatch, create_sampler, destroy_sampler, error, image_pool,
                false, nullptr, sharing, false, combine))
            return true;
    }
    // A driver may reject input usage or the additional framebuffer. Retry
    // with the original usage flags and release all partial targets first.
    return initialize_targets(physical_device, device, extent, image_count, depth_format, memory, dispatch, create_sampler, destroy_sampler, error, image_pool,
        enable_depth_readback, msaa, sharing, enable_pass_begin_probe, nullptr);
}

bool GBufferTargets::initialize_forward_depth(VkPhysicalDevice physical_device, VkDevice device, VkExtent2D extent, uint32_t image_count, VkFormat depth_format,
    const VkPhysicalDeviceMemoryProperties& memory, const FrameDispatch& dispatch, PFN_vkCreateSampler create_sampler, PFN_vkDestroySampler destroy_sampler,
    xr_string& error, FrameImagePool* image_pool, bool enable_depth_readback, const GBufferMsaaConfig* msaa, const FrameImageSharing* sharing)
{
    return initialize_targets(physical_device, device, extent, image_count, depth_format, memory, dispatch, create_sampler, destroy_sampler, error, image_pool,
        enable_depth_readback, msaa, sharing, false, nullptr, true);
}

bool GBufferTargets::initialize_targets(VkPhysicalDevice physical_device, VkDevice device, VkExtent2D extent, uint32_t image_count, VkFormat depth_format,
    const VkPhysicalDeviceMemoryProperties& memory, const FrameDispatch& dispatch, PFN_vkCreateSampler create_sampler, PFN_vkDestroySampler destroy_sampler,
    xr_string& error, FrameImagePool* image_pool, bool enable_depth_readback, const GBufferMsaaConfig* msaa, const FrameImageSharing* sharing,
    bool enable_pass_begin_probe, const GBufferCombineRequest* combine, bool depth_only)
{
    destroy();
    if (!physical_device ||
        !device ||
        !extent.width ||
        !extent.height ||
        !image_count ||
        image_count > 16 ||
        depth_format == VK_FORMAT_UNDEFINED ||
        !dispatch.get_format_properties ||
        !dispatch.create_image ||
        !dispatch.destroy_image ||
        !dispatch.allocate_memory ||
        !dispatch.free_memory ||
        !dispatch.bind_image_memory ||
        !dispatch.get_image_memory_requirements ||
        !dispatch.create_image_view ||
        !dispatch.destroy_image_view ||
        !dispatch.create_framebuffer ||
        !dispatch.destroy_framebuffer ||
        !dispatch.create_render_pass ||
        !dispatch.destroy_render_pass ||
        !dispatch.cmd_begin_render_pass ||
        !dispatch.cmd_end_render_pass ||
        !dispatch.cmd_pipeline_barrier ||
        !dispatch.cmd_copy_image ||
        !create_sampler ||
        !destroy_sampler)
    {
        error = "G-buffer targets need a device, formats and complete image procedures";
        return false;
    }
    const VkFormat color = VK_FORMAT_R8G8B8A8_UNORM;
    VkFormatProperties color_support{};
    if (!depth_only)
        dispatch.get_format_properties(physical_device, color, &color_support);
    if (!depth_only &&
        (color_support.optimalTilingFeatures & (VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT)) !=
            (VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT))
    {
        error = "RGBA8 cannot be used as a sampled G-buffer attachment";
        return false;
    }
    VkFormatProperties depth_support{};
    dispatch.get_format_properties(physical_device, depth_format, &depth_support);
    if ((depth_support.optimalTilingFeatures & (VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT)) !=
        (VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT))
    {
        error = "selected depth format cannot be stored and sampled as a G-buffer attachment";
        return false;
    }
    device_ = device;
    extent_ = extent;
    memory_ = memory;
    vk_ = dispatch;
    destroy_sampler_ = destroy_sampler;
    image_pool_ = image_pool;
    sharing_ = sharing ? *sharing : FrameImageSharing{};
    depth_format_ = depth_format;
    samples_ = msaa ? msaa->samples : VK_SAMPLE_COUNT_1_BIT;
    const bool multisampled = samples_ != VK_SAMPLE_COUNT_1_BIT;
    depth_only_ = depth_only;
    GBufferPassKey key{
        { color, color, color, depth_format },
        samples_
    };
    key.depth_only = depth_only;
    if (multisampled)
    {
        key.depth = msaa->depth_resolve;
        key.stencil = msaa->stencil_resolve;
    }
    if (!passes_.acquire(device, vk_, multisampled ? msaa->create_render_pass : nullptr, key, nullptr, pass_, error))
    {
        destroy();
        return false;
    }
    base_key_ = key;
    if (combine)
    {
        measurement_ = combine->measurement;
        queries_ = combine->queries;
        if (!passes_.acquire(device, vk_, nullptr, measurement_.candidate, &combine->input, combined_pass_, error))
        {
            destroy();
            return false;
        }
    }
    key.load = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    if (enable_pass_begin_probe && !multisampled && vk_.cmd_clear_attachments && !passes_.acquire(device, vk_, nullptr, key, nullptr, explicit_clear_pass_, error))
    {
        destroy();
        return false;
    }
    VkSamplerCreateInfo sampler{ VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
    sampler.magFilter = sampler.minFilter = VK_FILTER_NEAREST;
    sampler.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sampler.addressModeU = sampler.addressModeV = sampler.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sampler.maxLod = VK_LOD_CLAMP_NONE;
    sampler.maxAnisotropy = 1.f;
    if (create_sampler(device, &sampler, nullptr, &sampler_) != VK_SUCCESS)
    {
        error = "could not create G-buffer sampler";
        destroy();
        return false;
    }
    const VkImageUsageFlags input_usage = combine ? VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT : 0;
    targets_.resize(image_count);
    for (uint32_t index = 0; index < image_count; ++index)
    {
        auto& target = targets_[index];
        if (multisampled &&
            !depth_only &&
            (!create_attachment(color, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_COLOR_BIT, target.multisampled[0],
                 error, samples_) ||
                !create_attachment(color, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_COLOR_BIT, target.multisampled[1],
                    error, samples_) ||
                !create_attachment(color, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_COLOR_BIT, target.multisampled[2],
                    error, samples_)))
        {
            destroy();
            return false;
        }
        if (multisampled &&
            (!create_attachment(depth_format, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                 VK_IMAGE_ASPECT_DEPTH_BIT, target.multisampled[MultisampledDepthAttachment], error, samples_) ||
                !create_attachment(depth_format, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_ASPECT_DEPTH_BIT,
                    target.scene_depth, error, samples_)))
        {
            destroy();
            return false;
        }
        if (!depth_only &&
            (!create_attachment(color, input_usage | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_COLOR_BIT, target.albedo,
                 error) ||
                !create_attachment(color, input_usage | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_COLOR_BIT,
                    target.normal, error) ||
                !create_attachment(color, input_usage | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_COLOR_BIT,
                    target.surface, error)))
        {
            destroy();
            return false;
        }
        if (!create_attachment(depth_format,
                input_usage | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | (multisampled ? VK_IMAGE_USAGE_SAMPLED_BIT : 0),
                VK_IMAGE_ASPECT_DEPTH_BIT, target.depth, error) ||
            (!multisampled &&
                !create_attachment(depth_format,
                    VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | (enable_depth_readback ? VK_IMAGE_USAGE_TRANSFER_SRC_BIT : 0),
                    VK_IMAGE_ASPECT_DEPTH_BIT, target.sampled_depth, error)))
        {
            destroy();
            return false;
        }
        const VkImageView views[]{ target.multisampled[0].view, target.multisampled[1].view, target.multisampled[2].view,
            target.multisampled[MultisampledDepthAttachment].view, target.albedo.view, target.normal.view, target.surface.view, target.depth.view };
        VkFramebufferCreateInfo framebuffer{ VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO };
        framebuffer.renderPass = pass_;
        framebuffer.attachmentCount = multisampled ? 8 : 4;
        framebuffer.pAttachments = multisampled ? views : views + 4;
        const VkImageView depths[]{ target.multisampled[MultisampledDepthAttachment].view, target.depth.view };
        if (depth_only)
        {
            framebuffer.attachmentCount = multisampled ? 2 : 1;
            framebuffer.pAttachments = multisampled ? depths : depths + 1;
        }
        framebuffer.width = extent.width;
        framebuffer.height = extent.height;
        framebuffer.layers = 1;
        if (vk_.targets.create(vk_.create_framebuffer, device, framebuffer, &target.framebuffer) != VK_SUCCESS)
        {
            if (error.empty())
                error = "could not create G-buffer framebuffer";
            destroy();
            return false;
        }
        if (combine)
        {
            target.combined_output = combine->outputs[index];
            const VkImageView combined_views[]{ target.albedo.view, target.normal.view, target.surface.view, target.depth.view, combine->outputs[index] };
            framebuffer.renderPass = combined_pass_;
            framebuffer.attachmentCount = 5;
            framebuffer.pAttachments = combined_views;
            if (vk_.targets.create(vk_.create_framebuffer, device, framebuffer, &target.combined_framebuffer) != VK_SUCCESS)
            {
                destroy();
                return false;
            }
        }
    }
    error.clear();
    return true;
}

VkRenderPass GBufferTargets::trial_pass(const GBufferScenePlan& plan) const
{
    if (!queries_ || !plan.workload || !plan.input.compatible() || !(measurement_.candidate == base_key_.combined(plan.input)))
        return VK_NULL_HANDLE;
    return combined_pass_;
}

bool GBufferTargets::profile(const FrameRecordingContext& frame, const GBufferScenePlan& plan, const float* matrix, GBufferPassMeasurement& decision)
{
    decision = {};
    trial_candidate_ = false;
    if (!trial_pass(plan) ||
        !matrix ||
        frame.submission_graph ||
        frame.pass_begin_probe ||
        frame.image_index >= targets_.size() ||
        frame.prepass_color_view != targets_[frame.image_index].combined_output ||
        phase_ == QueryPhase::Finished ||
        (query_frame_ != UINT32_MAX && frame.frame_index != query_frame_))
        return false;
    // FrameContext has waited for this frame slot. A reset and a performance
    // query cannot share a submission, so alternate reset and sampled frames.
    query_frame_ = frame.frame_index;
    if (phase_ == QueryPhase::Pending)
    {
        GBufferQueries::Result result{};
        if (!queries_->read(0, result))
        {
            phase_ = QueryPhase::Finished;
            return false;
        }
        trial_.add({ result.ticks, result.read + result.written });
        if (trial_.done())
        {
            phase_ = QueryPhase::Finished;
            if (!trial_.summarize(measurement_))
                measurement_.workload = 0;
            decision = measurement_;
            return false;
        }
        phase_ = QueryPhase::Reset;
    }
    if (phase_ == QueryPhase::Reset)
    {
        if (queries_->reset(frame.command_buffer, 0))
            phase_ = QueryPhase::Ready;
        return false;
    }
    // A moving camera cannot complete the pair. Keep the reset slot
    // available until the view settles instead of profiling every turn.
    if (trial_.workload == plan.workload && std::memcmp(trial_.view.data(), matrix, sizeof(trial_.view)) != 0)
    {
        trial_.second = false;
        std::memcpy(trial_.view.data(), matrix, sizeof(trial_.view));
        return false;
    }
    if (!queries_->begin(frame.command_buffer, 0))
        return false;
    phase_ = QueryPhase::Pending;
    trial_candidate_ = trial_.select(plan.workload, matrix);
    return true;
}

VkRenderPass GBufferTargets::combined_pass(const GBufferInput& input, uint64_t workload) const
{
    const bool trial = trial_candidate_ && workload == trial_.workload && trial_pass({ input, workload });
    return combined_pass_ && (trial || measurement_.allows(device_, base_key_, input, extent_, workload)) ? combined_pass_ : VK_NULL_HANDLE;
}

bool GBufferTargets::begin_combined(const FrameRecordingContext& frame, FrameRecordingContext& geometry_frame, const GBufferInput& input, uint64_t workload,
    bool sample_load) const
{
    return frame.prepass_color_view &&
        frame.image_index < targets_.size() &&
        targets_[frame.image_index].combined_output == frame.prepass_color_view &&
        !frame.pass_begin_probe &&
        !frame.submission_graph &&
        combined_pass(input, workload) &&
        begin_pass(frame, geometry_frame, sample_load, true);
}

bool GBufferTargets::begin(const FrameRecordingContext& frame, FrameRecordingContext& geometry_frame, bool sample_load, bool secondary) const
{
    return begin_pass(frame, geometry_frame, sample_load, false, secondary);
}

bool GBufferTargets::begin_pass(const FrameRecordingContext& frame, FrameRecordingContext& geometry_frame, bool sample_load, bool combined, bool secondary) const
{
    if (!pass_ || !frame.command_buffer || frame.image_index >= targets_.size() || frame.extent.width != extent_.width || frame.extent.height != extent_.height)
        return false;
    VkClearValue clear[4]{};
    clear[0].color = {
        { 0, 0, 0, 0 }
    };
    clear[1].color = {
        { 0.5f, 0.5f, 1.0f, 0 }
    };
    clear[2].color = {
        { 0, 0, 0, 0 }
    };
    clear[3].depthStencil = { 1.0f, 0 };
    VkRenderPassBeginInfo info{ VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO };
    auto* probe = frame.pass_begin_probe;
    const bool explicit_clear = explicit_clear_pass_ && probe && probe->mode == PassBeginProbeMode::ExplicitGBufferClear;
    const auto& target = targets_[frame.image_index];
    info.renderPass = combined ? combined_pass_ : (explicit_clear ? explicit_clear_pass_ : pass_);
    info.framebuffer = combined ? target.combined_framebuffer : target.framebuffer;
    info.renderArea.extent = extent_;
    info.clearValueCount = explicit_clear ? 0u : depth_only_ ? 1u : 4u;
    info.pClearValues = explicit_clear ? nullptr : depth_only_ ? clear + 3 : clear;
    using SampledPass = FrameRecordingContext::SampledPass;
    if (sample_load)
    {
        frame.probe_pass_drain(SampledPass::GBufferDrain);
        frame.mark_pass(SampledPass::GBufferLoad, 0);
    }
    using Clock = std::chrono::steady_clock;
    const auto start = probe ? Clock::now() : Clock::time_point{};
    rhi_commands::beginPass(vk_.cmd_begin_render_pass, frame.command_buffer, &info,
        secondary ? VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS : VK_SUBPASS_CONTENTS_INLINE, combined ? 2 : 1, &vk_.targets);
    if (probe)
    {
        probe->gbuffer_begin_cpu_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        probe->gbuffer_explicit_clear = explicit_clear;
    }
    if (sample_load && !secondary)
        frame.mark_pass(SampledPass::GBufferLoad, 1);
    if (explicit_clear)
    {
        constexpr SampledPass clears[]{ SampledPass::GBufferClearAlbedo, SampledPass::GBufferClearNormal, SampledPass::GBufferClearSurface,
            SampledPass::GBufferClearDepth };
        const VkClearRect rect{
            { { 0, 0 }, extent_ },
            0, 1
        };
        for (uint32_t i = 0; i < 4; ++i)
        {
            const VkImageAspectFlags aspect = i == 3 ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
            const VkClearAttachment attachment{ aspect, i == 3 ? 0u : i, clear[i] };
            frame.mark_pass(clears[i], 0);
            rhi_commands::clearRegion(vk_.cmd_clear_attachments, frame.command_buffer, attachment, rect);
            frame.mark_pass(clears[i], 1);
        }
    }
    // Preserve queue families, submission graph and generated-command-buffer
    // callbacks from the frame. Geometry consumers use this copy while the
    // render pass is active; reconstructing only the first six fields silently
    // dropped the frame's asynchronous scheduling context.
    geometry_frame = frame;
    geometry_frame.render_pass = combined ? combined_pass_ : pass_;
    geometry_frame.framebuffer = info.framebuffer;
    geometry_frame.extent = extent_;
    return true;
}

void GBufferTargets::end(VkCommandBuffer command) const
{
    if (command && pass_)
        rhi_commands::endPass(vk_.cmd_end_render_pass, command);
}

uint32_t GBufferTargets::graph_attachment_count() const
{
    if (depth_only_)
        return samples_ == VK_SAMPLE_COUNT_1_BIT ? 1u : 2u;
    return samples_ == VK_SAMPLE_COUNT_1_BIT ? 4u : 8u;
}

VkImage GBufferTargets::graph_attachment_image(uint32_t image_index, uint32_t attachment_index) const
{
    if (image_index >= targets_.size() || attachment_index >= graph_attachment_count())
        return VK_NULL_HANDLE;
    const Target& target = targets_[image_index];
    if (depth_only_)
        return samples_ != VK_SAMPLE_COUNT_1_BIT && attachment_index == 0 ? target.multisampled[MultisampledDepthAttachment].image : target.depth.image;
    if (samples_ != VK_SAMPLE_COUNT_1_BIT && attachment_index < target.multisampled.size())
        return target.multisampled[attachment_index].image;
    switch (attachment_index - (samples_ == VK_SAMPLE_COUNT_1_BIT ? 0u : 4u))
    {
    case 0:  return target.albedo.image;
    case 1:  return target.normal.image;
    case 2:  return target.surface.image;
    case 3:  return target.depth.image;
    default: return VK_NULL_HANDLE;
    }
}

VkImageAspectFlags GBufferTargets::graph_attachment_aspect(uint32_t attachment_index) const
{
    if (attachment_index >= graph_attachment_count())
        return 0;
    const bool depth_attachment = depth_only_ || attachment_index == 3 || (samples_ != VK_SAMPLE_COUNT_1_BIT && attachment_index == 7);
    return depth_attachment ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
}

bool GBufferTargets::lighting_samples_attachment(uint32_t attachment_index) const
{
    if (depth_only_)
        return samples_ != VK_SAMPLE_COUNT_1_BIT && attachment_index == 0;
    constexpr auto reads = GBufferReads::for_consumers(GBufferReads::Combine | GBufferReads::LocalLights);
    return reads.lighting_attachment(attachment_index, samples_ != VK_SAMPLE_COUNT_1_BIT);
}

bool GBufferTargets::depth_copy_needed(uint32_t image_index, bool geometry_depth_is_clear) const
{
    if (image_index >= targets_.size())
        return true;
    return samples_ == VK_SAMPLE_COUNT_1_BIT && (!geometry_depth_is_clear || !targets_[image_index].sampled_depth_clear);
}

void GBufferTargets::invalidate_sampled_depth()
{
    for (auto& target : targets_)
        target.sampled_depth_clear = false;
}

bool GBufferTargets::copy_depth(const FrameRecordingContext& frame, bool geometry_depth_is_clear, ImageUse source_use) const
{
    if (!frame.command_buffer || frame.image_index >= targets_.size())
        return false;
    // With MSAA the single-sample resolve is already a sampled attachment.
    if (samples_ != VK_SAMPLE_COUNT_1_BIT)
        return true;
    const Target& target = targets_[frame.image_index];
    const VkImageSubresourceRange range{ VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 };
    ImageStateTracker states;
    xr_string error;
    // The geometry depth is read-only after the G-buffer pass. The snapshot
    // is fully overwritten whenever its previous content cannot be reused.
    if (!states.register_image(target.depth.image, range, source_use, error) ||
        !states.register_image(target.sampled_depth.image, range, ImageUse::Undefined, error))
        return false;
    FrameImageGraph graph;
    FrameImageGraph::Resource depth, sampled;
    if (!graph.import_image(target.depth.image, range, depth, error) || !graph.import_image(target.sampled_depth.image, range, sampled, error))
        return false;
    const auto copy = graph.add_checked_command_pass("G-buffer depth copy", FrameSubmissionGraph::Queue::Graphics,
        [this, image_index = frame.image_index](VkCommandBuffer recording_command, xr_string& pass_error)
        {
            if (!record_depth_copy(recording_command, image_index))
            {
                pass_error = "G-buffer depth copy recording failed";
                return false;
            }
            return true;
        });
    if (!graph.read(copy, depth, ImageUse::TransferSource, error) || !graph.write(copy, sampled, ImageUse::TransferDestination, sampled, error))
        return false;
    const auto finish = graph.add_pass("G-buffer depth ready", [] {});
    const ImageUse sampled_use = (frame.command_queue_flags & VK_QUEUE_COMPUTE_BIT) ? ImageUse::SampledGraphicsCompute : ImageUse::Sampled;
    const auto restored_depth_use = source_use == ImageUse::DepthStencilAttachment ? ImageUse::DepthStencilAttachment : ImageUse::DepthStencilReadOnly;
    if (!(restored_depth_use == ImageUse::DepthStencilAttachment ? graph.write(finish, depth, restored_depth_use, depth, error) :
                                                                   graph.read(finish, depth, restored_depth_use, error)) ||
        !graph.read(finish, sampled, sampled_use, error))
        return false;
    if (!graph.execute(frame.command_buffer, states, { vk_.cmd_pipeline_barrier }, error, frame.command_queue_flags))
        return false;
    target.sampled_depth_clear = geometry_depth_is_clear;
    return true;
}

bool GBufferTargets::copy_scene_depth(const FrameRecordingContext& frame) const
{
    if (samples_ == VK_SAMPLE_COUNT_1_BIT)
        return true;
    if (!frame.command_buffer || frame.image_index >= targets_.size())
        return false;
    const Target& target = targets_[frame.image_index];
    if (!target.multisampled[MultisampledDepthAttachment].image || !target.scene_depth.image)
        return false;
    const VkImageSubresourceRange range{ VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 };
    ImageStateTracker states;
    FrameImageGraph graph(FrameSubmissionGraph::Queue::Graphics);
    FrameImageGraph::Resource source, destination, copied;
    xr_string error;
    if (!states.register_image(target.multisampled[MultisampledDepthAttachment].image, range, ImageUse::DepthStencilProduced, error) ||
        !states.register_image(target.scene_depth.image, range, ImageUse::Undefined, error) ||
        !graph.import_image(target.multisampled[MultisampledDepthAttachment].image, range, source, error, FrameSubmissionGraph::Queue::Graphics, 0,
            sharing_.mode, sharing_.queue_families, ImageUse::DepthStencilProduced) ||
        !graph.import_image(target.scene_depth.image, range, destination, error, FrameSubmissionGraph::Queue::Graphics, 0, sharing_.mode,
            sharing_.queue_families, ImageUse::Undefined))
        return false;
    const auto copy = graph.add_checked_command_pass("G-buffer scene depth copy", FrameSubmissionGraph::Queue::Graphics,
        [this, index = frame.image_index](VkCommandBuffer command, xr_string& pass_error)
        {
            rhi_commands::copyDepth(vk_.cmd_copy_image, command, targets_[index].multisampled[MultisampledDepthAttachment].image,
                targets_[index].scene_depth.image, depth_format_, extent_, samples_);
            pass_error.clear();
            return true;
        });
    if (!graph.read(copy, source, ImageUse::TransferSource, error) || !graph.write(copy, destination, ImageUse::TransferDestination, copied, error))
        return false;
    const auto ready = graph.add_pass("G-buffer scene depth ready", [] {});
    if (!graph.read(ready, source, ImageUse::DepthStencilReadOnly, error) || !graph.read(ready, copied, ImageUse::DepthStencilReadOnly, error))
        return false;
    return graph.execute(frame.command_buffer, states, { vk_.cmd_pipeline_barrier }, error, frame.graphics_queue_flags);
}

bool GBufferTargets::record_depth_copy(VkCommandBuffer command, uint32_t image_index) const
{
    if (!command || image_index >= targets_.size() || !vk_.cmd_copy_image || samples_ != VK_SAMPLE_COUNT_1_BIT)
        return false;
    const Target& target = targets_[image_index];
    rhi_commands::copyDepth(vk_.cmd_copy_image, command, target.depth.image, target.sampled_depth.image, depth_format_, extent_, samples_);
    target.sampled_depth_clear = false;
    return true;
}

VkDescriptorSet GBufferTargets::lighting_set(uint32_t index) const
{
    return index < targets_.size() ? targets_[index].lighting : VK_NULL_HANDLE;
}

VkDescriptorSet GBufferTargets::multisampled_lighting_set(uint32_t index) const
{
    if (index >= targets_.size())
        return VK_NULL_HANDLE;
    const auto& target = targets_[index];
    return target.multisampled_lighting ? target.multisampled_lighting : target.lighting;
}

VkImageView GBufferTargets::depth_view(uint32_t index) const
{
    return index < targets_.size() ? targets_[index].depth.view : VK_NULL_HANDLE;
}

VkImage GBufferTargets::depth_image(uint32_t index) const
{
    return index < targets_.size() ? targets_[index].depth.image : VK_NULL_HANDLE;
}

VkImageView GBufferTargets::scene_depth_view(uint32_t index) const
{
    if (index >= targets_.size())
        return VK_NULL_HANDLE;
    const auto& target = targets_[index];
    return samples_ == VK_SAMPLE_COUNT_1_BIT ? target.depth.view : target.scene_depth.view;
}

VkImage GBufferTargets::scene_depth_image(uint32_t index) const
{
    if (index >= targets_.size())
        return VK_NULL_HANDLE;
    const auto& target = targets_[index];
    return samples_ == VK_SAMPLE_COUNT_1_BIT ? target.depth.image : target.scene_depth.image;
}

VkImageView GBufferTargets::sampled_depth_view(uint32_t index) const
{
    if (index >= targets_.size())
        return VK_NULL_HANDLE;
    const auto& target = targets_[index];
    return samples_ == VK_SAMPLE_COUNT_1_BIT ? target.sampled_depth.view : target.depth.view;
}

VkImage GBufferTargets::sampled_depth_image(uint32_t index) const
{
    if (index >= targets_.size())
        return VK_NULL_HANDLE;
    const auto& target = targets_[index];
    return samples_ == VK_SAMPLE_COUNT_1_BIT ? target.sampled_depth.image : target.depth.image;
}

VkImageView GBufferTargets::normal_view(uint32_t index) const
{
    return index < targets_.size() ? targets_[index].normal.view : VK_NULL_HANDLE;
}

VkImageView GBufferTargets::albedo_view(uint32_t index) const
{
    return index < targets_.size() ? targets_[index].albedo.view : VK_NULL_HANDLE;
}

VkImage GBufferTargets::albedo_image(uint32_t index) const
{
    return index < targets_.size() ? targets_[index].albedo.image : VK_NULL_HANDLE;
}

VkImage GBufferTargets::normal_image(uint32_t index) const
{
    return index < targets_.size() ? targets_[index].normal.image : VK_NULL_HANDLE;
}

VkImageView GBufferTargets::surface_view(uint32_t index) const
{
    return index < targets_.size() ? targets_[index].surface.view : VK_NULL_HANDLE;
}

VkImage GBufferTargets::surface_image(uint32_t index) const
{
    return index < targets_.size() ? targets_[index].surface.image : VK_NULL_HANDLE;
}

void GBufferTargets::destroy()
{
    if (device_)
    {
        for (auto& target : targets_)
        {
            if (target.combined_framebuffer)
                vk_.targets.destroyFramebuffer(vk_.destroy_framebuffer, device_, target.combined_framebuffer);
            if (target.framebuffer)
                vk_.targets.destroyFramebuffer(vk_.destroy_framebuffer, device_, target.framebuffer);
            for (Attachment* attachment : { &target.albedo, &target.normal, &target.surface, &target.depth, &target.sampled_depth, &target.scene_depth,
                     &target.multisampled[0], &target.multisampled[1], &target.multisampled[2], &target.multisampled[MultisampledDepthAttachment] })
            {
                if (attachment->view)
                    vk_.destroy_image_view(device_, attachment->view, nullptr);
                if (attachment->image)
                {
                    if (image_pool_)
                        image_pool_->release(attachment->image);
                    else
                        vk_.destroy_image(device_, attachment->image, nullptr);
                }
                if (attachment->memory)
                    vk_.free_memory(device_, attachment->memory, nullptr);
            }
        }
        if (sampler_)
            destroy_sampler_(device_, sampler_, nullptr);
        passes_.clear();
    }
    targets_.clear();
    sharing_ = {};
    device_ = VK_NULL_HANDLE;
    samples_ = VK_SAMPLE_COUNT_1_BIT;
    pass_ = VK_NULL_HANDLE;
    combined_pass_ = VK_NULL_HANDLE;
    measurement_ = {};
    queries_ = nullptr;
    phase_ = QueryPhase::Reset;
    query_frame_ = UINT32_MAX;
    trial_ = {};
    trial_candidate_ = false;
    base_key_ = {};
    depth_only_ = false;
    explicit_clear_pass_ = VK_NULL_HANDLE;
    sampler_ = VK_NULL_HANDLE;
    destroy_sampler_ = nullptr;
    image_pool_ = nullptr;
    vk_ = {};
}
} // namespace xray::render::vulkan
