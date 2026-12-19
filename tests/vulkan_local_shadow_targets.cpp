#include "src/Layers/xrRenderVK/LocalShadowTargets.h"
#include "src/Layers/xrRenderVK/RenderPolicy.h"
#include "vulkan_mock_device.h"

#include <cassert>

using namespace xray::render::vulkan;
namespace
{
uint32_t copies{}, barriers{}, expected_copy_regions{1};
uint32_t expected_tile_size = LocalShadowSize;
uint32_t array_views{}, framebuffers{}, passes{}, begins{}, ends{};
bool legacy_clear_pass{}, legacy_load_pass{}, graph_clear_pass{}, graph_load_pass{};
VkResult VKAPI_PTR image(VkDevice d, const VkImageCreateInfo *info, const VkAllocationCallbacks *a, VkImage *out)
{
    assert(info->arrayLayers == 1);
    assert(info->extent.width > LocalShadowSize && info->extent.height > LocalShadowSize);
    assert((info->usage & VK_IMAGE_USAGE_SAMPLED_BIT) != 0);
    return vk_mock::create_image(d, info, a, out);
}
VkResult VKAPI_PTR view(VkDevice d, const VkImageViewCreateInfo *info, const VkAllocationCallbacks *a, VkImageView *out)
{
    assert(info->viewType == VK_IMAGE_VIEW_TYPE_2D_ARRAY && info->subresourceRange.layerCount == 1);
    ++array_views;
    return vk_mock::image_view(d, info, a, out);
}
void VKAPI_PTR destroy_view(VkDevice d, VkImageView v, const VkAllocationCallbacks *a)
{
    vk_mock::destroy_view(d, v, a);
}
VkResult VKAPI_PTR framebuffer(VkDevice, const VkFramebufferCreateInfo *info, const VkAllocationCallbacks *,
                               VkFramebuffer *out)
{
    assert(info->attachmentCount == 1 && info->width > LocalShadowSize);
    *out = vk_mock::handle<VkFramebuffer>(vk_mock::next_handle++);
    ++framebuffers;
    return VK_SUCCESS;
}
void VKAPI_PTR destroy_framebuffer(VkDevice, VkFramebuffer, const VkAllocationCallbacks *)
{
    --framebuffers;
}
VkResult VKAPI_PTR render_pass(VkDevice, const VkRenderPassCreateInfo *info, const VkAllocationCallbacks *,
                               VkRenderPass *out)
{
    assert(info->attachmentCount == 1 && info->pAttachments[0].storeOp == VK_ATTACHMENT_STORE_OP_STORE &&
           info->pAttachments[0].finalLayout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL);
    assert(info->dependencyCount == 2);
    const VkSubpassDependency &lighting = info->pDependencies[1];
    assert(lighting.srcSubpass == 0 && lighting.dstSubpass == VK_SUBPASS_EXTERNAL &&
        lighting.srcAccessMask == VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT &&
        lighting.dstAccessMask == VK_ACCESS_SHADER_READ_BIT &&
        (lighting.dependencyFlags & VK_DEPENDENCY_BY_REGION_BIT) == 0);
    // The compatible LOAD pass reads cached depth during its attachment load,
    // before either early or late depth tests can update it.
    if (info->pAttachments[0].loadOp == VK_ATTACHMENT_LOAD_OP_LOAD)
    {
        assert(info->pDependencies[0].dstAccessMask & VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT);
        assert(info->pDependencies[0].dstStageMask & VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT);
        assert(info->pDependencies[0].dstStageMask & VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT);
    }
    const bool load = info->pAttachments[0].loadOp == VK_ATTACHMENT_LOAD_OP_LOAD;
    switch (info->pAttachments[0].initialLayout)
    {
    case VK_IMAGE_LAYOUT_UNDEFINED:
        assert(!load);
        legacy_clear_pass = true;
        break;
    case VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL:
        legacy_load_pass |= load;
        break;
    case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
        (load ? graph_load_pass : graph_clear_pass) = true;
        break;
    default:
        assert(false);
    }
    *out = vk_mock::handle<VkRenderPass>(vk_mock::next_handle++);
    ++passes;
    return VK_SUCCESS;
}
void VKAPI_PTR destroy_pass(VkDevice, VkRenderPass, const VkAllocationCallbacks *)
{
    --passes;
}
void VKAPI_PTR begin(VkCommandBuffer, const VkRenderPassBeginInfo *info, VkSubpassContents)
{
    assert(info->renderArea.extent.width >= expected_tile_size);
    ++begins;
}
void VKAPI_PTR end(VkCommandBuffer)
{
    ++ends;
}
void VKAPI_PTR copy_image(VkCommandBuffer, VkImage, VkImageLayout source, VkImage, VkImageLayout destination,
                          uint32_t count, const VkImageCopy *copy)
{
    assert(source == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL && destination == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    assert(count == expected_copy_regions);
    for (uint32_t i = 0; i < count; ++i)
    {
        const auto& region = copy[i];
        assert(region.srcSubresource.baseArrayLayer == 0 && region.dstSubresource.baseArrayLayer == 0 &&
            region.srcOffset.x == region.dstOffset.x && region.srcOffset.y == region.dstOffset.y &&
            region.extent.width == (count == LocalShadowFaces + 1 && i == 0 ? 512 : expected_tile_size));
        for (uint32_t previous = 0; previous < i; ++previous)
            assert(copy[previous].dstOffset.x != region.dstOffset.x ||
                copy[previous].dstOffset.y != region.dstOffset.y);
    }
    ++copies;
}
void VKAPI_PTR barrier(VkCommandBuffer, VkPipelineStageFlags, VkPipelineStageFlags, VkDependencyFlags, uint32_t,
                       const VkMemoryBarrier *, uint32_t, const VkBufferMemoryBarrier *, uint32_t count,
                       const VkImageMemoryBarrier *images)
{
    assert(count == 2 && images[0].subresourceRange.baseArrayLayer == 0 &&
           images[1].subresourceRange.baseArrayLayer == 0);
    ++barriers;
}
void VKAPI_PTR host_buffer_requirements(VkDevice device, VkBuffer buffer, VkMemoryRequirements *out)
{
    vk_mock::requirements(device, buffer, out);
    out->memoryTypeBits = 2;
}
} // namespace

int main()
{
    FrameDispatch dispatch{};
    dispatch.create_image = image;
    dispatch.destroy_image = vk_mock::destroy_image;
    dispatch.get_image_memory_requirements = vk_mock::image_requirements;
    dispatch.allocate_memory = vk_mock::allocate;
    dispatch.free_memory = vk_mock::free_memory;
    dispatch.bind_image_memory = vk_mock::bind_image;
    dispatch.create_image_view = view;
    dispatch.destroy_image_view = destroy_view;
    dispatch.create_framebuffer = framebuffer;
    dispatch.destroy_framebuffer = destroy_framebuffer;
    dispatch.create_render_pass = render_pass;
    dispatch.destroy_render_pass = destroy_pass;
    dispatch.cmd_begin_render_pass = begin;
    dispatch.cmd_end_render_pass = end;
    VkPhysicalDeviceMemoryProperties memory{};
    memory.memoryTypeCount = 2;
    memory.memoryTypes[0].propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    memory.memoryTypes[1].propertyFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    // The mock buffer's memoryTypeBits includes both types while the image requires device-local.
    auto buffers = vk_mock::buffer_dispatch();
    buffers.get_buffer_memory_requirements = host_buffer_requirements;
    LocalShadowTargets targets;
    std::string error;
    const VkDevice device = vk_mock::handle<VkDevice>(1);
    assert(targets.initialize(device, VK_FORMAT_D24_UNORM_S8_UINT, 2, memory, dispatch, buffers, vk_mock::sampler,
                              vk_mock::destroy_sampler, error, 1024));
    assert(targets.uniform_stride() == 1024);
    assert(array_views == 2 && framebuffers == 2 && passes == 5);
    assert(legacy_clear_pass && legacy_load_pass && graph_clear_pass && graph_load_pass);
    FrameRecordingContext frame{vk_mock::handle<VkCommandBuffer>(2), VK_NULL_HANDLE, VK_NULL_HANDLE, {640, 480}, 1, 0};
    assert(targets.initialize_layers(frame));
    assert(begins == 1 && ends == 1);
    assert(targets.initialize_layers(frame) && begins == 1);
    LocalLightUniform light{};
    light.position_range[3] = 25.f;
    assert(targets.write_light(1, 0, light, error));
    assert(!targets.write_light(1, LocalLightCapacity, light, error));
    const auto other_image = targets.uniform(0);
    assert(targets.reserve_lights(1, LocalLightCapacity + 1, error));
    assert(targets.write_light(1, LocalLightCapacity, light, error));
    assert(targets.uniform(0) == other_image);
    FrameRecordingContext shadow;
    assert(targets.begin_face(frame, 3, 5, shadow));
    assert(shadow.render_pass == targets.render_pass() && shadow.extent.width == LocalShadowSize &&
        (shadow.viewport_offset.x || shadow.viewport_offset.y));
    targets.end(frame.command_buffer);
    assert(targets.begin_face(frame, 3, 5, shadow, false, false, true));
    assert(shadow.render_pass == targets.graph_render_pass());
    targets.end(frame.command_buffer);
    assert(!targets.begin_face(frame, 4, 0, shadow));
    targets.destroy();
    dispatch.cmd_copy_image = copy_image;
    dispatch.cmd_pipeline_barrier = barrier;
    assert(targets.initialize(device, VK_FORMAT_D32_SFLOAT, 2, memory, dispatch, buffers, vk_mock::sampler,
                              vk_mock::destroy_sampler, error));
    assert(targets.caching());
    assert(targets.initialize_layers(frame, true));
    float matrix[16]{};
    matrix[0] = matrix[5] = matrix[10] = matrix[15] = 1;
    assert(!targets.cached_face(1, 1, matrix));
    assert(targets.begin_face(frame, 1, 1, shadow, true));
    targets.end(frame.command_buffer);
    targets.remember_face(1, 1, matrix);
    assert(!targets.cached_face(1, 1, matrix)); // Recorded work is not submitted yet.
    targets.commit_cache();
    assert(targets.cached_face(1, 1, matrix));
    const LocalShadowTargets::FaceRanges single_face{{{}, {1, 1}}};
    assert(targets.copy_cached_faces(frame, {}) && copies == 0 && barriers == 0);
    assert(targets.copy_cached_faces(frame, single_face) && copies == 1 && barriers == 2);
    assert(targets.begin_face(frame, 1, 1, shadow, false, true));
    targets.end(frame.command_buffer);
    assert(targets.begin_face(frame, 1, 1, shadow, false, true, true));
    assert(shadow.render_pass == targets.graph_load_render_pass());
    targets.end(frame.command_buffer);
    matrix[12] = .01f;
    assert(!targets.cached_face(1, 1, matrix));
    targets.invalidate_cache();
    matrix[12] = 0;
    assert(!targets.cached_face(1, 1, matrix));
    targets.remember_face(1, 1, matrix);
    std::array<LocalShadowTargets::TileRequest, LocalShadowSlots> requests{};
    requests[0] = {512, 1};
    requests[1] = {128, LocalShadowFaces};
    targets.layout_tiles(requests);
    expected_tile_size = 128;
    assert(!targets.cached_face(1, 1, matrix));
    assert(targets.face_extent(0, 0).width == 512 && targets.face_extent(0, 1).width == 0);
    assert(targets.face_extent(1, 5).width == 128);
    assert(targets.begin_face(frame, 1, 1, shadow) && shadow.extent.width == 128);
    targets.end(frame.command_buffer);
    expected_copy_regions = LocalShadowFaces + 1;
    assert(targets.copy_cached_faces(frame, {{{0, 1}, {0, LocalShadowFaces}}}) && copies == 2 && barriers == 4);
    assert(!targets.copy_cached_faces(frame, {{{0, 2}}}) && copies == 2 && barriers == 4);
    assert(targets.copy_cached_faces(frame, {{{0, 1}, {0, LocalShadowFaces}}}, true) &&
        copies == 3 && barriers == 4);
    const uint32_t previous_begins = begins;
    std::array<FrameRecordingContext, LocalShadowFaces> overlay;
    assert(targets.begin_cached_overlay(frame, 1, LocalShadowFaces, overlay) && begins == previous_begins + 1);
    for (size_t face = 0; face < overlay.size(); ++face)
    {
        assert(overlay[face].extent.width == 128);
        for (size_t other = 0; other < face; ++other)
            assert(overlay[face].viewport_offset.x != overlay[other].viewport_offset.x ||
                overlay[face].viewport_offset.y != overlay[other].viewport_offset.y);
    }
    targets.end(frame.command_buffer);
    assert(targets.begin_cached_overlay(frame, 1, LocalShadowFaces, overlay, true) && begins == previous_begins + 2);
    for (const auto& face : overlay)
        assert(face.render_pass == targets.graph_load_render_pass());
    targets.end(frame.command_buffer);
    targets.remember_face(1, 1, matrix);
    targets.commit_cache();
    targets.layout_tiles(requests);
    assert(targets.cached_face(1, 1, matrix));
    targets.remember_face(0, 0, matrix);
    targets.commit_cache();
    std::array<uint64_t, LocalShadowSlots> slot_lights{};
    const auto initial_slots = retain_local_shadow_slots(slot_lights, {23, 41, 0, 0});
    assert(initial_slots[0] == 0 && initial_slots[1] == 1 && initial_slots[2] == -1);
    const auto reversed_slots = retain_local_shadow_slots(slot_lights, {41, 23, 0, 0});
    assert(reversed_slots[0] == 1 && reversed_slots[1] == 0);
    std::array<LocalShadowTargets::TileRequest, LocalShadowSlots> reordered_requests{};
    reordered_requests[reversed_slots[0]] = requests[1];
    reordered_requests[reversed_slots[1]] = requests[0];
    targets.layout_tiles(reordered_requests);
    assert(targets.cached_face(0, 0, matrix) && targets.cached_face(1, 1, matrix));
    const auto replacement_slots = retain_local_shadow_slots(slot_lights, {7, 41, 0, 0});
    assert(replacement_slots[0] == 0 && replacement_slots[1] == 1);
    const auto empty_slots = retain_local_shadow_slots(slot_lights, {});
    assert(empty_slots[0] == -1 && slot_lights[0] == 0 && slot_lights[1] == 0);
    requests[0] = {4096, LocalShadowFaces};
    requests[1] = {0, LocalShadowFaces};
    targets.layout_tiles(requests);
    for (uint32_t face = 0; face < LocalShadowFaces; ++face)
    {
        assert(targets.face_extent(0, face).width == 1024);
        assert(targets.face_extent(1, face).width == 0);
    }
    assert(!targets.cached_face(1, 1, matrix));
    targets.remember_face(1, 1, matrix);
    const auto previous_barriers = barriers;
    assert(!targets.cached_face(1, 1, matrix));
    assert(!targets.begin_face(frame, 1, 1, shadow));
    assert(!targets.copy_cached_faces(frame, single_face, true));
    assert(!targets.copy_cached_faces(frame, single_face) && barriers == previous_barriers && copies == 3);
    targets.destroy();
    assert(framebuffers == 0 && passes == 0 && vk_mock::images.empty() && vk_mock::buffers.empty() &&
           vk_mock::allocations.empty());
}
