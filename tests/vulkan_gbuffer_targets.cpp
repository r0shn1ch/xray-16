#include "src/Layers/xrRenderVK/GBufferTargets.h"
#include "xrCommon/xr_string.h"
#include "src/Layers/xrRenderVK/GBufferInput.h"
#include "xrCommon/xr_vector.h"

#include <algorithm>
#include <cassert>
#include <utility>

using namespace xray::render::vulkan;

namespace
{
uint32_t images, image_views, framebuffers, passes, samplers, begun, ended, depth_images, created_images;
VkImage copied_source{}, copied_destination{};
xr_vector<VkImageMemoryBarrier> depth_copy_barriers;
xr_vector<std::pair<VkPipelineStageFlags, VkPipelineStageFlags>> depth_copy_stages;
xr_vector<std::pair<VkSharingMode, xr_vector<uint32_t>>> image_sharing;
bool depth_sampling_supported = true;
uint32_t input_images{}, combined_attempts{}, reject_attempt{};

VkResult VKAPI_PTR create_image(VkDevice, const VkImageCreateInfo* info, const VkAllocationCallbacks*, VkImage* output)
{
    if (info->usage & VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT)
        ++input_images;
    xr_vector<uint32_t> families;
    if (info->pQueueFamilyIndices)
        families.assign(info->pQueueFamilyIndices, info->pQueueFamilyIndices + info->queueFamilyIndexCount);
    image_sharing.emplace_back(info->sharingMode, std::move(families));
    if (info->format == VK_FORMAT_D24_UNORM_S8_UINT)
    {
        const auto usage = info->usage & ~VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;
        assert(usage == (VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT) ||
            usage == (VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT) ||
            usage == (VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT) ||
            usage == (VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT));
        ++depth_images;
    }
    else
        assert((info->usage & (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT)) ==
            (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT));
    *output = reinterpret_cast<VkImage>(uintptr_t(++images));
    ++created_images;
    return VK_SUCCESS;
}

void VKAPI_PTR destroy_image(VkDevice, VkImage, const VkAllocationCallbacks*)
{
    --images;
}

void VKAPI_PTR requirements(VkDevice, VkImage, VkMemoryRequirements* output)
{
    *output = { 4096, 256, 1 };
}

VkResult VKAPI_PTR allocate(VkDevice, const VkMemoryAllocateInfo* info, const VkAllocationCallbacks*, VkDeviceMemory* output)
{
    assert(info->memoryTypeIndex == 0);
    *output = reinterpret_cast<VkDeviceMemory>(uintptr_t(info->allocationSize));
    return VK_SUCCESS;
}

void VKAPI_PTR free_memory(VkDevice, VkDeviceMemory, const VkAllocationCallbacks*) {}

VkResult VKAPI_PTR bind(VkDevice, VkImage, VkDeviceMemory, VkDeviceSize)
{
    return VK_SUCCESS;
}

VkResult VKAPI_PTR create_view(VkDevice, const VkImageViewCreateInfo* info, const VkAllocationCallbacks*, VkImageView* output)
{
    if (info->format == VK_FORMAT_D24_UNORM_S8_UINT)
        assert(info->subresourceRange.aspectMask == VK_IMAGE_ASPECT_DEPTH_BIT);
    *output = reinterpret_cast<VkImageView>(uintptr_t(++image_views));
    return VK_SUCCESS;
}

void VKAPI_PTR destroy_view(VkDevice, VkImageView, const VkAllocationCallbacks*)
{
    --image_views;
}

void VKAPI_PTR formats(VkPhysicalDevice, VkFormat format, VkFormatProperties* output)
{
    if (format == VK_FORMAT_D24_UNORM_S8_UINT)
        output->optimalTilingFeatures = VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT | (depth_sampling_supported ? VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT : 0);
    else
        output->optimalTilingFeatures = VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
}

VkResult VKAPI_PTR create_framebuffer(VkDevice, const VkFramebufferCreateInfo* info, const VkAllocationCallbacks*, VkFramebuffer* output)
{
    if (info->attachmentCount == 5)
    {
        assert(info->pAttachments[4]);
        if (++combined_attempts == reject_attempt)
            return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
    else
        assert((info->attachmentCount == 1 || info->attachmentCount == 2 || info->attachmentCount == 4 || info->attachmentCount == 8) && info->width == 640);
    *output = reinterpret_cast<VkFramebuffer>(uintptr_t(++framebuffers));
    return VK_SUCCESS;
}

void VKAPI_PTR destroy_framebuffer(VkDevice, VkFramebuffer, const VkAllocationCallbacks*)
{
    --framebuffers;
}

VkResult VKAPI_PTR create_pass(VkDevice, const VkRenderPassCreateInfo* info, const VkAllocationCallbacks*, VkRenderPass* output)
{
    if (info->attachmentCount == 5)
        assert(info->subpassCount == 2 && info->pSubpasses[1].inputAttachmentCount == 4);
    else
        assert(info->attachmentCount == 4 || info->attachmentCount == 1);
    if (info->attachmentCount == 1)
    {
        assert(info->pSubpasses[0].colorAttachmentCount == 0 && info->pSubpasses[0].pDepthStencilAttachment);
        assert(info->pAttachments[0].loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR &&
            info->pAttachments[0].storeOp == VK_ATTACHMENT_STORE_OP_STORE &&
            info->pAttachments[0].finalLayout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL);
    }
    *output = reinterpret_cast<VkRenderPass>(uintptr_t(++passes));
    return VK_SUCCESS;
}

void VKAPI_PTR destroy_pass(VkDevice, VkRenderPass, const VkAllocationCallbacks*)
{
    --passes;
}

VkResult VKAPI_PTR create_pass2(VkDevice, const VkRenderPassCreateInfo2* info, const VkAllocationCallbacks*, VkRenderPass* output)
{
    assert(info->attachmentCount == 8 || info->attachmentCount == 2);
    if (info->attachmentCount == 2)
    {
        assert(info->pAttachments[0].samples == VK_SAMPLE_COUNT_4_BIT && info->pAttachments[0].finalLayout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL);
        assert(info->pAttachments[1].samples == VK_SAMPLE_COUNT_1_BIT && info->pAttachments[1].finalLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        const auto& subpass = info->pSubpasses[0];
        assert(subpass.colorAttachmentCount == 0 && subpass.pDepthStencilAttachment->attachment == 0);
        const auto* resolve = static_cast<const VkSubpassDescriptionDepthStencilResolve*>(subpass.pNext);
        assert(resolve &&
            resolve->sType == VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_DEPTH_STENCIL_RESOLVE &&
            resolve->depthResolveMode == VK_RESOLVE_MODE_MIN_BIT &&
            resolve->pDepthStencilResolveAttachment->attachment == 1);
        assert(info->dependencyCount == 1 &&
            (info->pDependencies[0].srcAccessMask & VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT) &&
            (info->pDependencies[0].dstAccessMask & VK_ACCESS_SHADER_READ_BIT));
    }
    *output = reinterpret_cast<VkRenderPass>(uintptr_t(++passes));
    return VK_SUCCESS;
}

VkResult VKAPI_PTR create_sampler(VkDevice, const VkSamplerCreateInfo* info, const VkAllocationCallbacks*, VkSampler* output)
{
    assert(info->minFilter == VK_FILTER_NEAREST);
    *output = reinterpret_cast<VkSampler>(uintptr_t(++samplers));
    return VK_SUCCESS;
}

void VKAPI_PTR destroy_sampler(VkDevice, VkSampler, const VkAllocationCallbacks*)
{
    --samplers;
}

void VKAPI_PTR begin(VkCommandBuffer, const VkRenderPassBeginInfo* info, VkSubpassContents)
{
    assert((info->clearValueCount == 4 || info->clearValueCount == 1) && info->framebuffer);
    if (info->clearValueCount == 1)
        assert(info->pClearValues[0].depthStencil.depth == 1.f);
    ++begun;
}

unsigned probed_clears{};

void VKAPI_PTR probe_begin(VkCommandBuffer, const VkRenderPassBeginInfo* info, VkSubpassContents)
{
    assert(info->renderPass == reinterpret_cast<VkRenderPass>(uintptr_t(2)));
    assert(!info->clearValueCount && !info->pClearValues && info->framebuffer);
}

void VKAPI_PTR probe_clear(VkCommandBuffer, uint32_t count, const VkClearAttachment* attachment, uint32_t rect_count, const VkClearRect* rect)
{
    assert(count == 1 && rect_count == 1 && rect->rect.extent.width == 640 && rect->rect.extent.height == 480);
    if (probed_clears == 3)
        assert(attachment->aspectMask == VK_IMAGE_ASPECT_DEPTH_BIT && attachment->clearValue.depthStencil.depth == 1.f);
    else
    {
        assert(attachment->aspectMask == VK_IMAGE_ASPECT_COLOR_BIT && attachment->colorAttachment == probed_clears);
        assert(attachment->clearValue.color.float32[2] == (probed_clears == 1 ? 1.f : 0.f));
    }
    ++probed_clears;
}

void VKAPI_PTR end(VkCommandBuffer)
{
    ++ended;
}

void VKAPI_PTR barrier(VkCommandBuffer, VkPipelineStageFlags source_stage, VkPipelineStageFlags destination_stage, VkDependencyFlags, uint32_t,
    const VkMemoryBarrier*, uint32_t, const VkBufferMemoryBarrier*, uint32_t count, const VkImageMemoryBarrier* images)
{
    assert(count == 1 && images[0].image);
    depth_copy_barriers.push_back(images[0]);
    depth_copy_stages.emplace_back(source_stage, destination_stage);
}

void VKAPI_PTR copy(VkCommandBuffer, VkImage source_image, VkImageLayout source, VkImage destination_image, VkImageLayout destination, uint32_t count,
    const VkImageCopy* region)
{
    assert(source == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL &&
        destination == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL &&
        count == 1 &&
        region->srcSubresource.aspectMask == VK_IMAGE_ASPECT_DEPTH_BIT);
    copied_source = source_image;
    copied_destination = destination_image;
}
} // namespace

int main()
{
    FrameDispatch dispatch{};
    dispatch.create_image = create_image;
    dispatch.destroy_image = destroy_image;
    dispatch.get_image_memory_requirements = requirements;
    dispatch.allocate_memory = allocate;
    dispatch.free_memory = free_memory;
    dispatch.bind_image_memory = bind;
    dispatch.create_image_view = create_view;
    dispatch.destroy_image_view = destroy_view;
    dispatch.get_format_properties = formats;
    dispatch.create_framebuffer = create_framebuffer;
    dispatch.destroy_framebuffer = destroy_framebuffer;
    dispatch.create_render_pass = create_pass;
    dispatch.destroy_render_pass = destroy_pass;
    dispatch.cmd_begin_render_pass = begin;
    dispatch.cmd_end_render_pass = end;
    dispatch.cmd_pipeline_barrier = barrier;
    dispatch.cmd_copy_image = copy;
    VkPhysicalDeviceMemoryProperties memory{};
    memory.memoryTypeCount = 1;
    memory.memoryTypes[0].propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    using Reads = GBufferReads;
    constexpr auto local = Reads::for_consumers(Reads::Combine | Reads::Water | Reads::Postprocess);
    static_assert(local.pixel_local() && local.current == Reads::All);
    static_assert(local.later == Reads::Depth && local.later_neighbours == Reads::Depth);
    static_assert(Reads::for_consumers(Reads::LocalLights | Reads::LightGrid).later == Reads::All);
    static_assert(Reads::for_consumers(Reads::RayVisibility).before == (Reads::Normal | Reads::Depth));
    static_assert(Reads::for_consumers(Reads::IndirectRays).before == Reads::All);
    static_assert(Reads::for_consumers(Reads::IndirectUpsample).neighbours == (Reads::Normal | Reads::Depth));
    for (auto reader : { Reads::AmbientOcclusion, Reads::SunReceiver, Reads::IndirectUpsample, Reads::HierarchicalDepth, Reads::Motion, Reads::VirtualShadows,
             Reads::IndirectRays, Reads::RayVisibility })
        assert(!Reads::for_consumers(Reads::Combine | reader).pixel_local());
    for (auto reader : { Reads::Water, Reads::TemporalResolve, Reads::Postprocess, Reads::SunShafts, Reads::LocalReceiver, Reads::UiDepth, Reads::Transparent,
             Reads::UpscalerMasks })
        assert(Reads::for_consumers(reader).later & Reads::Depth);
    for (uint32_t i = 0; i <= 8; ++i)
    {
        assert(local.lighting_attachment(i, false) == (i < 3));
        assert(local.lighting_attachment(i, true) == (i < 7));
    }
    SunShadowUniform tile_shadow{};
    float sun[3]{};
    const auto eligible = [&](VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT)
    {
        return GBufferInput::describe(VK_FORMAT_R8G8B8A8_UNORM, samples, Reads::Combine | Reads::Water, tile_shadow, sun).compatible();
    };
    assert(eligible() && !eligible(VK_SAMPLE_COUNT_2_BIT));
    for (uint32_t readers : { 0u, uint32_t(Reads::Water), uint32_t(Reads::LocalLights) })
    {
        const auto plan = GBufferInput::describe(VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_1_BIT, Reads::Combine | readers, tile_shadow, sun);
        const auto device = reinterpret_cast<VkDevice>(uintptr_t(2));
        const GBufferPassKey base{
            { plan.output, plan.output, plan.output, VK_FORMAT_D32_SFLOAT }
        };
        GBufferPassMeasurement pair{
            device, base.combined(plan), { 640, 480 },
              1
        };
        const auto allowed = [&]
        {
            return pair.allows(device, base, plan, { 640, 480 }, 1);
        };
        assert(!allowed());
        pair.sampled = { 10, 90 };
        pair.combined = { 9, 90 };
        assert(!allowed());
        pair.combined = { 10, 80 };
        assert(!allowed());
        pair.combined = { 9, 80 };
        assert(allowed());
        assert(!pair.allows(device, base, plan, { 640, 481 }, 1));
        assert(!pair.allows(device, base, plan, { 640, 480 }, 2));
        const auto original = pair.candidate;
        pair.candidate.stores ^= Reads::Depth;
        assert(!allowed());
        pair.candidate = original;
        pair.candidate.geometry[1] = VK_FORMAT_R16G16B16A16_SFLOAT;
        assert(!allowed());
        pair.candidate = original;
        pair.candidate.samples = VK_SAMPLE_COUNT_4_BIT;
        assert(!allowed());
        for (uint32_t i = 0; i <= 4; ++i)
        {
            const bool keep = i == 4 || readers == Reads::LocalLights || (i == 3 && readers == Reads::Water);
            assert(plan.store(i) == (keep ? VK_ATTACHMENT_STORE_OP_STORE : VK_ATTACHMENT_STORE_OP_DONT_CARE));
        }
    }
    for (auto* setting : { &tile_shadow.options[1], &tile_shadow.options[3], &tile_shadow.hemi_color[3], &tile_shadow.ambient_color[3], &sun[1] })
    {
        *setting = 1.f;
        assert(!eligible());
        *setting = 0.f;
        assert(eligible());
    }
    GBufferTargets targets;
    xr_string error;
    depth_sampling_supported = false;
    assert(!targets.initialize(reinterpret_cast<VkPhysicalDevice>(uintptr_t(1)), reinterpret_cast<VkDevice>(uintptr_t(2)), { 640, 480 }, 2,
        VK_FORMAT_D24_UNORM_S8_UINT, memory, dispatch, create_sampler, destroy_sampler, error));
    assert(error.find("depth format") != xr_string::npos && !images && !passes);
    depth_sampling_supported = true;
    {
        auto probe_dispatch = dispatch;
        probe_dispatch.cmd_begin_render_pass = probe_begin;
        probe_dispatch.cmd_clear_attachments = probe_clear;
        assert(targets.initialize(reinterpret_cast<VkPhysicalDevice>(uintptr_t(1)), reinterpret_cast<VkDevice>(uintptr_t(2)), { 640, 480 }, 2,
            VK_FORMAT_D24_UNORM_S8_UINT, memory, probe_dispatch, create_sampler, destroy_sampler, error, nullptr, false, nullptr, nullptr, true));
        PassBeginProbe probe{ PassBeginProbeMode::ExplicitGBufferClear };
        FrameRecordingContext frame{
            reinterpret_cast<VkCommandBuffer>(uintptr_t(3)), VK_NULL_HANDLE, VK_NULL_HANDLE, { 640, 480 },
               1, 0
        };
        frame.pass_begin_probe = &probe;
        FrameRecordingContext geometry;
        assert(targets.begin(frame, geometry, true) && geometry.render_pass == targets.render_pass());
        assert(probe.gbuffer_explicit_clear && probed_clears == 4);
        targets.destroy();
        created_images = 0;
        depth_images = 0;
        image_sharing.clear();
    }
    assert(targets.initialize(reinterpret_cast<VkPhysicalDevice>(uintptr_t(1)), reinterpret_cast<VkDevice>(uintptr_t(2)), { 640, 480 }, 2,
        VK_FORMAT_D24_UNORM_S8_UINT, memory, dispatch, create_sampler, destroy_sampler, error));
    assert(images == 10 && depth_images == 4 && image_views == 10 && framebuffers == 2 && passes == 1 && samplers == 1);
    assert(targets.depth_view(0) && targets.depth_view(1) && !targets.depth_view(2));
    assert(targets.normal_view(0) && targets.normal_view(1) && !targets.normal_view(2));
    assert(targets.normal_image(0) && targets.normal_image(1) && !targets.normal_image(2));
    FrameRecordingContext frame{
        reinterpret_cast<VkCommandBuffer>(uintptr_t(3)), VK_NULL_HANDLE, VK_NULL_HANDLE, { 640, 480 },
           1, 0
    };
    frame.command_queue_flags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
    FrameRecordingContext geometry;
    assert(targets.begin(frame, geometry) && geometry.render_pass == targets.render_pass());
    targets.end(frame.command_buffer);
    assert(targets.copy_depth(frame));
    assert(begun == 1 && ended == 1);
    assert(depth_copy_barriers.size() == 4);
    assert(depth_copy_barriers[0].oldLayout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL &&
        depth_copy_barriers[0].newLayout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL &&
        depth_copy_barriers[0].srcAccessMask == VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
    assert(depth_copy_barriers[1].oldLayout == VK_IMAGE_LAYOUT_UNDEFINED && depth_copy_barriers[1].newLayout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    assert(depth_copy_barriers[2].newLayout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL &&
        depth_copy_barriers[3].newLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    assert((depth_copy_stages[0].first & VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT) != 0 && (depth_copy_stages[0].second & VK_PIPELINE_STAGE_TRANSFER_BIT) != 0);
    assert((depth_copy_stages[3].second & VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT) != 0 &&
        (depth_copy_stages[3].second & VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT) != 0);
    assert(targets.depth_copy_needed(frame.image_index, true));
    assert(targets.copy_depth(frame, true));
    assert(!targets.depth_copy_needed(frame.image_index, true));
    assert(targets.depth_copy_needed(1 - frame.image_index, true));
    assert(targets.depth_copy_needed(frame.image_index, false));
    assert(targets.record_depth_copy(frame.command_buffer, frame.image_index));
    assert(targets.depth_copy_needed(frame.image_index, true));
    assert(targets.copy_depth(frame, true));
    depth_copy_barriers.clear();
    assert(targets.copy_depth(frame, false, ImageUse::DepthStencilAttachment));
    assert(depth_copy_barriers.size() == 4);
    assert(depth_copy_barriers[0].image == targets.depth_image(frame.image_index) &&
        depth_copy_barriers[0].oldLayout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL &&
        depth_copy_barriers[0].newLayout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL &&
        (depth_copy_barriers[0].srcAccessMask & VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT));
    assert(depth_copy_barriers[3].image == targets.depth_image(frame.image_index) &&
        depth_copy_barriers[3].oldLayout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL &&
        depth_copy_barriers[3].newLayout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
    assert(std::any_of(depth_copy_barriers.begin(), depth_copy_barriers.end(),
        [&](const auto& barrier)
        {
            return barrier.image == targets.sampled_depth_image(frame.image_index) &&
                barrier.oldLayout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL &&
                barrier.newLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL &&
                (barrier.srcAccessMask & VK_ACCESS_TRANSFER_WRITE_BIT) &&
                (barrier.dstAccessMask & VK_ACCESS_SHADER_READ_BIT);
        }));
    assert(copied_source == targets.depth_image(frame.image_index) && copied_destination == targets.sampled_depth_image(frame.image_index));
    targets.invalidate_sampled_depth();
    assert(targets.depth_copy_needed(frame.image_index, true));
    assert(!targets.begin(
        {
            frame.command_buffer, VK_NULL_HANDLE, VK_NULL_HANDLE, { 640, 480 },
               2, 0
    },
        geometry));
    targets.destroy();
    assert(!images && depth_images == 4 && !image_views && !framebuffers && !passes && !samplers);
    for (const auto& sharing : image_sharing)
        assert(sharing.first == VK_SHARING_MODE_EXCLUSIVE && sharing.second.empty());

    FrameImagePool pool;
    const auto device = reinterpret_cast<VkDevice>(uintptr_t(2));
    assert(pool.initialize(device, memory, { create_image, destroy_image, requirements, allocate, free_memory, bind }));
    const FrameImageSharing sharing = frame_image_sharing(5, 2);
    assert(targets.initialize(reinterpret_cast<VkPhysicalDevice>(uintptr_t(1)), device, { 640, 480 }, 2, VK_FORMAT_D24_UNORM_S8_UINT, memory, dispatch,
        create_sampler, destroy_sampler, error, &pool, false, nullptr, &sharing));
    const auto first_created = created_images;
    assert(images == 10 && image_views == 10);
    assert(image_sharing.size() == created_images);
    for (size_t index = first_created; index < image_sharing.size(); ++index)
        assert(image_sharing[index].first == VK_SHARING_MODE_CONCURRENT && image_sharing[index].second == xr_vector<uint32_t>({ 2, 5 }));
    targets.destroy();
    assert(images == 10 && image_views == 0);
    assert(targets.initialize(reinterpret_cast<VkPhysicalDevice>(uintptr_t(1)), device, { 640, 480 }, 2, VK_FORMAT_D24_UNORM_S8_UINT, memory, dispatch,
        create_sampler, destroy_sampler, error, &pool, false, nullptr, &sharing));
    assert(images == 10 && created_images == first_created);
    targets.destroy();
    pool.reset();
    assert(!images && !image_views && !framebuffers && !passes && !samplers);

    GBufferMsaaConfig msaa{};
    msaa.samples = VK_SAMPLE_COUNT_4_BIT;
    msaa.depth_resolve = VK_RESOLVE_MODE_MIN_BIT;
    msaa.create_render_pass = create_pass2;
    assert(targets.initialize(reinterpret_cast<VkPhysicalDevice>(uintptr_t(1)), device, { 640, 480 }, 2, VK_FORMAT_D24_UNORM_S8_UINT, memory, dispatch,
        create_sampler, destroy_sampler, error, nullptr, false, &msaa));
    assert(images == 18 && image_views == 18);
    assert(targets.scene_depth_image(1) && targets.scene_depth_image(1) != targets.graph_attachment_image(1, 3));
    assert(targets.scene_depth_view(1) && targets.scene_depth_view(1) != targets.depth_view(1));
    assert(targets.sampled_depth_image(1) == targets.depth_image(1));
    assert(targets.sampled_depth_view(1) == targets.depth_view(1));
    assert(!targets.depth_copy_needed(frame.image_index, false));
    depth_copy_barriers.clear();
    copied_source = copied_destination = VK_NULL_HANDLE;
    assert(targets.copy_scene_depth(frame));
    assert(copied_source == targets.graph_attachment_image(1, 3));
    assert(copied_destination == targets.scene_depth_image(1));
    assert(depth_copy_barriers.size() == 4);
    assert(depth_copy_barriers[0].oldLayout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL &&
        depth_copy_barriers[0].newLayout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    assert(depth_copy_barriers[1].oldLayout == VK_IMAGE_LAYOUT_UNDEFINED && depth_copy_barriers[1].newLayout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    assert(depth_copy_barriers[2].newLayout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL &&
        depth_copy_barriers[3].newLayout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL);
    targets.destroy();
    assert(!images && !image_views && !framebuffers && !passes && !samplers);

    for (bool multisampled : { false, true })
    {
        depth_images = 0;
        assert(targets.initialize_forward_depth(reinterpret_cast<VkPhysicalDevice>(uintptr_t(1)), device, { 640, 480 }, 2, VK_FORMAT_D24_UNORM_S8_UINT, memory,
            dispatch, create_sampler, destroy_sampler, error, nullptr, false, multisampled ? &msaa : nullptr));
        assert(targets.depth_only() && images == (multisampled ? 6u : 4u) && depth_images == images);
        assert(!targets.albedo_view(1) && !targets.normal_view(1) && !targets.surface_view(1));
        assert(!targets.albedo_image(1) && !targets.normal_image(1) && !targets.surface_image(1));
        const auto count = targets.graph_attachment_count();
        assert(count == (multisampled ? 2u : 1u));
        for (uint32_t i = 0; i < count; ++i)
        {
            assert(targets.graph_attachment_image(1, i));
            assert(targets.graph_attachment_aspect(i) == VK_IMAGE_ASPECT_DEPTH_BIT);
            assert(targets.lighting_samples_attachment(i) == (multisampled && !i));
        }
        assert(!targets.graph_attachment_image(1, count) && !targets.graph_attachment_aspect(count));
        assert(targets.depth_image(1) == targets.graph_attachment_image(1, count - 1));
        assert(targets.begin(frame, geometry));
        targets.end(frame.command_buffer);
        copied_source = copied_destination = VK_NULL_HANDLE;
        assert(multisampled ? targets.copy_scene_depth(frame) : targets.copy_depth(frame));
        assert(copied_source == targets.graph_attachment_image(1, 0));
        assert(copied_destination == (multisampled ? targets.scene_depth_image(1) : targets.sampled_depth_image(1)));
        targets.destroy();
        assert(!targets.depth_only() && !images && !image_views && !framebuffers && !passes && !samplers);
    }

    constexpr auto color = VK_FORMAT_R8G8B8A8_UNORM;
    const GBufferPassKey base{
        { color, color, color, VK_FORMAT_D24_UNORM_S8_UINT }
    };
    GBufferCombineRequest request{};
    request.input = GBufferInput::describe(color, VK_SAMPLE_COUNT_1_BIT, Reads::Combine | Reads::Water, tile_shadow, sun);
    DeferredLight light{};
    WeatherLighting weather{};
    const auto scene = [&](uint64_t level, uint32_t extra, const WeatherLighting* environment)
    {
        return GBufferScenePlan::describe(color, VK_SAMPLE_COUNT_1_BIT, level, Reads::Combine | Reads::Water | extra, tile_shadow, light, environment);
    };
    request.workload = scene(42, 0, nullptr).workload;
    assert(request.workload && scene(43, 0, nullptr).workload != request.workload);
    assert(scene(42, Reads::LocalLights, nullptr).workload != request.workload);
    assert(scene(42, 0, &weather).workload != request.workload);
    for (auto reader : { Reads::Motion, Reads::HierarchicalDepth, Reads::RayVisibility, Reads::VirtualShadows })
        assert(!scene(42, reader, nullptr).workload);
    weather.sun_color_blend[0] = 1.f;
    assert(!scene(42, 0, &weather).workload);
    light.color[0] = 1.f;
    assert(!scene(42, 0, nullptr).workload);
    {
        GBufferTrial trial{};
        float view[16]{};
        assert(!trial.select(1, view));
        trial.add({ 10, 90 });
        view[0] = 1.f;
        assert(!trial.select(1, view) && !trial.second);
        trial.add({ 10, 90 });
        assert(!trial.select(2, view) && !trial.second);
        GBufferPassMeasurement measured{};
        assert(!trial.summarize(measured));
        for (unsigned i = 0; i < GBufferTrial::PAIRS; ++i)
        {
            for (unsigned half = 0; half < 2; ++half)
            {
                const bool combined = trial.select(2, view);
                assert(combined == bool((i + half) & 1));
                trial.add(combined ? GBufferTrial::Counters{ 7, 48 } : GBufferTrial::Counters{ 8, 64 });
            }
        }
        assert(trial.done() && trial.summarize(measured) && measured.workload == 2);
        assert(measured.combined.gpu_ticks == 7 && measured.sampled.external_bytes == 64);
        for (unsigned i = 0; i < GBufferTrial::PAIRS / 2; ++i)
            trial.combined[i].external_bytes = 64;
        assert(!trial.summarize(measured));
    }
    request.outputs = { reinterpret_cast<VkImageView>(uintptr_t(100)), reinterpret_cast<VkImageView>(uintptr_t(101)) };
    const auto initialize = [&]
    {
        assert(targets.initialize(reinterpret_cast<VkPhysicalDevice>(uintptr_t(1)), device, { 640, 480 }, 2, VK_FORMAT_D24_UNORM_S8_UINT, memory, dispatch,
            create_sampler, destroy_sampler, error, nullptr, false, nullptr, nullptr, false, &request));
        assert(error.empty());
    };
    initialize();
    assert(!input_images && !targets.combined_pass(request.input, request.workload));
    request.measurement = {
        device, base.combined(request.input), { 640, 480 },
          request.workload, {   8,  64 },
          {   7,  48 }
    };
    reject_attempt = 2;
    initialize();
    assert(combined_attempts == 2 && input_images == 8);
    assert(!targets.combined_pass(request.input, request.workload));
    assert(images == 10 && image_views == 10 && framebuffers == 2 && passes == 1 && samplers == 1);
    initialize();
    const auto pass = targets.combined_pass(request.input, request.workload);
    assert(pass && pass != targets.render_pass() && framebuffers == 4 && passes == 2);
    assert(!targets.begin_combined(frame, geometry, request.input, request.workload));
    frame.prepass_color_view = request.outputs[0];
    assert(!targets.begin_combined(frame, geometry, request.input, request.workload));
    frame.prepass_color_view = request.outputs[frame.image_index];
    assert(!targets.begin_combined(frame, geometry, request.input, request.workload + 1));
    auto changed = request.input;
    changed.reads.later |= Reads::Materials;
    assert(!targets.begin_combined(frame, geometry, changed, request.workload));
    assert(targets.begin_combined(frame, geometry, request.input, request.workload));
    assert(geometry.render_pass == pass);
    const auto combined_framebuffer = geometry.framebuffer;
    targets.end(frame.command_buffer);
    assert(targets.begin(frame, geometry) && geometry.render_pass == targets.render_pass());
    assert(geometry.framebuffer != combined_framebuffer);
    targets.end(frame.command_buffer);
    targets.destroy();
    assert(!images && !image_views && !framebuffers && !passes && !samplers);
}
