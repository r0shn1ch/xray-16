#include "src/Layers/xrRenderVK/LocalShadowTargets.h"
#include "xrCommon/xr_string.h"
#include "src/Layers/xrRenderVK/RenderPolicy.h"
#include "src/Layers/xrRenderVK/ReceiverBounds.h"
#include <random>
#include "vulkan_mock_device.h"

#include <cassert>

using namespace xray::render::vulkan;

namespace
{
uint32_t expected_tile_size = LOCAL_SHADOW_SIZE;
uint32_t array_views{}, framebuffers{}, passes{}, begins{}, ends{}, cleared_tiles{};
bool legacy_clear_pass{}, graph_clear_pass{}, cache_load_pass{};

VkResult VKAPI_PTR image(VkDevice d, const VkImageCreateInfo* info, const VkAllocationCallbacks* a, VkImage* out)
{
    assert(info->arrayLayers == 1);
    assert(info->extent.width > LOCAL_SHADOW_SIZE && info->extent.height > LOCAL_SHADOW_SIZE);
    assert((info->usage & VK_IMAGE_USAGE_SAMPLED_BIT) != 0);
    return vk_mock::create_image(d, info, a, out);
}

VkResult VKAPI_PTR view(VkDevice d, const VkImageViewCreateInfo* info, const VkAllocationCallbacks* a, VkImageView* out)
{
    assert(info->viewType == VK_IMAGE_VIEW_TYPE_2D_ARRAY && info->subresourceRange.layerCount == 1);
    ++array_views;
    return vk_mock::image_view(d, info, a, out);
}

void VKAPI_PTR destroy_view(VkDevice d, VkImageView v, const VkAllocationCallbacks* a)
{
    vk_mock::destroy_view(d, v, a);
}

VkResult VKAPI_PTR framebuffer(VkDevice, const VkFramebufferCreateInfo* info, const VkAllocationCallbacks*, VkFramebuffer* out)
{
    assert(info->attachmentCount == 1 && info->width > LOCAL_SHADOW_SIZE);
    *out = vk_mock::handle<VkFramebuffer>(vk_mock::next_handle++);
    ++framebuffers;
    return VK_SUCCESS;
}

void VKAPI_PTR destroy_framebuffer(VkDevice, VkFramebuffer, const VkAllocationCallbacks*)
{
    --framebuffers;
}

VkResult VKAPI_PTR render_pass(VkDevice, const VkRenderPassCreateInfo* info, const VkAllocationCallbacks*, VkRenderPass* out)
{
    assert(info->attachmentCount == 1 &&
        info->pAttachments[0].storeOp == VK_ATTACHMENT_STORE_OP_STORE &&
        info->pAttachments[0].finalLayout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL);
    assert(info->dependencyCount == 2);
    const VkSubpassDependency& lighting = info->pDependencies[1];
    assert(lighting.srcSubpass == 0 &&
        lighting.dstSubpass == VK_SUBPASS_EXTERNAL &&
        lighting.srcAccessMask == VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT &&
        lighting.dstAccessMask == VK_ACCESS_SHADER_READ_BIT &&
        (lighting.dependencyFlags & VK_DEPENDENCY_BY_REGION_BIT) == 0);
    if (info->pAttachments[0].loadOp == VK_ATTACHMENT_LOAD_OP_LOAD)
    {
        assert(info->pAttachments[0].initialLayout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        cache_load_pass = true;
    }
    else
        assert(info->pAttachments[0].loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR);
    switch (info->pAttachments[0].initialLayout)
    {
    case VK_IMAGE_LAYOUT_UNDEFINED:                        legacy_clear_pass = true; break;
    case VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL:  break;
    case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL: graph_clear_pass = true; break;
    default:                                               assert(false);
    }
    *out = vk_mock::handle<VkRenderPass>(vk_mock::next_handle++);
    ++passes;
    return VK_SUCCESS;
}

void VKAPI_PTR destroy_pass(VkDevice, VkRenderPass, const VkAllocationCallbacks*)
{
    --passes;
}

void VKAPI_PTR begin(VkCommandBuffer, const VkRenderPassBeginInfo* info, VkSubpassContents)
{
    assert(info->renderArea.extent.width >= expected_tile_size);
    ++begins;
}

void VKAPI_PTR end(VkCommandBuffer)
{
    ++ends;
}

void VKAPI_PTR clear_tile(VkCommandBuffer, uint32_t count, const VkClearAttachment* clear, uint32_t rect_count, const VkClearRect* rect)
{
    assert(count == 1 && rect_count == 1 && rect->layerCount == 1);
    assert(clear->aspectMask == VK_IMAGE_ASPECT_DEPTH_BIT && clear->clearValue.depthStencil.depth == 1.f);
    assert(rect->rect.extent.width == expected_tile_size);
    ++cleared_tiles;
}

void VKAPI_PTR host_buffer_requirements(VkDevice device, VkBuffer buffer, VkMemoryRequirements* out)
{
    vk_mock::requirements(device, buffer, out);
    out->memoryTypeBits = 2;
}
} // namespace

int main()
{
    // Project camera-visible receivers onto all six padded faces and check
    // every valid PCF tap, including the overlap at cube edges.
    std::mt19937 rng(1701);
    std::uniform_real_distribution<float> position(-16.f, 16.f);
    std::uniform_real_distribution<float> unit(-1.f, 1.f);
    unsigned tested = 0, reduced = 0, rejected = 0;
    for (unsigned sample = 0; sample < 300; ++sample)
    {
        float camera[16]{};
        camera[0] = .8f;
        camera[5] = 1.4f;
        camera[11] = 1.f;
        camera[12] = position(rng);
        camera[13] = position(rng);
        camera[15] = position(rng);
        const float light[]{ position(rng), position(rng), position(rng), 15.f };
        for (unsigned side = 0; side < 6; ++side)
        {
            float face[16]{};
            const unsigned z = side / 2, x = (z + 1) % 3, y = (z + 2) % 3;
            face[4 * x] = face[4 * y + 1] = 1.f;
            face[4 * z + 3] = side % 2 ? -1.f : 1.f;
            const uint32_t size = sample % 2 ? 512 : 128;
            pad_point_shadow_projection(face, size);
            const auto rect = point_shadow_receivers(camera, face, light, { size, size });
            rejected += rect.extent.width == 0;
            reduced += rect.extent.width && rect.extent.width < size;
            for (unsigned ray = 0; ray < 300; ++ray)
            {
                const float u = unit(rng), v = unit(rng), d = 7.45f * (1.f + unit(rng)) + .1f;
                float p[]{ light[0], light[1], light[2] };
                p[x] += u * d / face[4 * x];
                p[y] += v * d / face[4 * y + 1];
                p[z] += d * face[4 * z + 3];
                const float w = p[2] + camera[15];
                if (std::abs(p[0] * camera[0] + camera[12]) > w || std::abs(p[1] * camera[5] + camera[13]) > w)
                    continue;
                const auto covers = [size](float value, int offset, int width)
                {
                    const int center = int(std::floor((value * .5f + .5f) * size - .5f));
                    return offset <= std::max(center - 1, 0) && offset + width > std::min(center + 2, int(size) - 1);
                };
                assert(covers(u, rect.offset.x, rect.extent.width));
                assert(covers(v, rect.offset.y, rect.extent.height));
                ++tested;
            }
        }
    }
    assert(tested > 10000 && reduced > 10 && rejected > 10);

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
    dispatch.cmd_clear_attachments = clear_tile;
    VkPhysicalDeviceMemoryProperties memory{};
    memory.memoryTypeCount = 2;
    memory.memoryTypes[0].propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    memory.memoryTypes[1].propertyFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    // The mock buffer's memoryTypeBits includes both types while the image requires device-local.
    auto buffers = vk_mock::buffer_dispatch();
    buffers.get_buffer_memory_requirements = host_buffer_requirements;
    LocalShadowTargets targets;
    xr_string error;
    const VkDevice device = vk_mock::handle<VkDevice>(1);
    assert(targets.initialize(device, VK_FORMAT_D24_UNORM_S8_UINT, 2, memory, dispatch, buffers, vk_mock::sampler, vk_mock::destroy_sampler, error, 1024));
    assert(targets.uniform_stride() == 1024);
    assert(array_views == 3 && framebuffers == 3 && passes == 4);
    assert(legacy_clear_pass && graph_clear_pass && cache_load_pass);
    FrameRecordingContext frame{
        vk_mock::handle<VkCommandBuffer>(2), VK_NULL_HANDLE, VK_NULL_HANDLE, { 640, 480 },
           1, 0
    };
    assert(targets.initialize_layers(frame));
    assert(begins == 2 && ends == 2);
    assert(targets.initialize_layers(frame) && begins == 2);
    LocalLightUniform light{};
    light.position_range[3] = 25.f;
    const LocalShadowTargets::FaceMasks dynamic_faces{ 1u << 3 };
    assert(targets.write_light(1, 0, light, dynamic_faces, error));
    assert(!targets.write_light(1, LOCAL_LIGHT_CAPACITY, light, dynamic_faces, error));
    const auto other_image = targets.uniform(0);
    assert(targets.reserve_lights(1, LOCAL_LIGHT_CAPACITY + 1, error));
    assert(targets.write_light(1, LOCAL_LIGHT_CAPACITY, light, dynamic_faces, error));
    light.shadow_params[2] = 1.f;
    assert(targets.light_tiles(light, light.shadow_tiles, dynamic_faces));
    assert(light.shadow_tiles[3][3] == 0 && light.shadow_tiles[2][3] == ~0);
    assert(targets.uniform(0) == other_image);
    FrameRecordingContext cached_atlas, cached_tile;
    assert(targets.begin_cached_faces(frame, { 1u, 2u }, cached_atlas));
    assert(cached_atlas.render_pass == targets.cache_render_pass());
    assert(targets.clear_cached_face(cached_atlas, 0, 0, cached_tile));
    assert(targets.clear_cached_face(cached_atlas, 1, 1, cached_tile));
    targets.end(frame.command_buffer);
    assert(cleared_tiles == 2);
    FrameRecordingContext shadow;
    assert(targets.begin_face(frame, 3, 5, shadow));
    assert(shadow.render_pass == targets.render_pass() && shadow.extent.width == LOCAL_SHADOW_SIZE && (shadow.viewport_offset.x || shadow.viewport_offset.y));
    targets.end(frame.command_buffer);
    assert(targets.begin_face(frame, 3, 5, shadow, false, true));
    assert(shadow.render_pass == targets.graph_render_pass());
    targets.end(frame.command_buffer);
    assert(!targets.begin_face(frame, 4, 0, shadow));
    targets.destroy();
    assert(targets.initialize(device, VK_FORMAT_D32_SFLOAT, 2, memory, dispatch, buffers, vk_mock::sampler, vk_mock::destroy_sampler, error));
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
    matrix[12] = .01f;
    assert(!targets.cached_face(1, 1, matrix));
    targets.invalidate_cache();
    matrix[12] = 0;
    assert(!targets.cached_face(1, 1, matrix));
    targets.remember_face(1, 1, matrix);
    std::array<LocalShadowTargets::TileRequest, LOCAL_SHADOW_SLOTS> requests{};
    requests[0] = { 512, 1 };
    requests[1] = { 128, LOCAL_SHADOW_FACES };
    targets.layout_tiles(requests);
    expected_tile_size = 128;
    assert(!targets.cached_face(1, 1, matrix));
    assert(targets.face_extent(0, 0).width == 512 && targets.face_extent(0, 1).width == 0);
    assert(targets.face_extent(1, 5).width == 128);
    assert(targets.begin_face(frame, 1, 1, shadow) && shadow.extent.width == 128);
    targets.end(frame.command_buffer);
    FrameRecordingContext atlas;
    const uint32_t previous_begins = begins;
    assert(targets.begin_dynamic_atlas(frame, { 1, LOCAL_SHADOW_FACES }, atlas) && begins == previous_begins + 1);
    std::array<FrameRecordingContext, LOCAL_SHADOW_FACES> overlay;
    for (size_t face = 0; face < overlay.size(); ++face)
    {
        assert(targets.dynamic_face(atlas, 1, uint32_t(face), overlay[face]));
        assert(overlay[face].extent.width == 128 && overlay[face].render_pass == targets.graph_render_pass());
        for (size_t other = 0; other < face; ++other)
            assert(overlay[face].viewport_offset.x != overlay[other].viewport_offset.x || overlay[face].viewport_offset.y != overlay[other].viewport_offset.y);
    }
    targets.end(frame.command_buffer);
    targets.remember_face(1, 1, matrix);
    targets.commit_cache();
    targets.layout_tiles(requests);
    assert(targets.cached_face(1, 1, matrix));
    targets.remember_face(0, 0, matrix);
    targets.commit_cache();
    std::array<uint64_t, LOCAL_SHADOW_SLOTS> slot_lights{};
    const auto initial_slots = retain_local_shadow_slots(slot_lights, { 23, 41, 0, 0 });
    assert(initial_slots[0] == 0 && initial_slots[1] == 1 && initial_slots[2] == -1);
    const auto reversed_slots = retain_local_shadow_slots(slot_lights, { 41, 23, 0, 0 });
    assert(reversed_slots[0] == 1 && reversed_slots[1] == 0);
    std::array<LocalShadowTargets::TileRequest, LOCAL_SHADOW_SLOTS> reordered_requests{};
    reordered_requests[reversed_slots[0]] = requests[1];
    reordered_requests[reversed_slots[1]] = requests[0];
    targets.layout_tiles(reordered_requests);
    assert(targets.cached_face(0, 0, matrix) && targets.cached_face(1, 1, matrix));
    targets.layout_tiles({});
    assert(!targets.cached_face(1, 1, matrix));
    targets.layout_tiles(requests);
    assert(targets.cached_face(1, 1, matrix));
    auto resized = requests;
    resized[1].resolution /= 2;
    targets.layout_tiles(resized);
    assert(!targets.cached_face(1, 1, matrix));
    targets.remember_face(1, 1, matrix);
    targets.commit_cache();
    targets.layout_tiles(requests);
    assert(!targets.cached_face(1, 1, matrix));
    targets.remember_face(1, 1, matrix);
    targets.commit_cache();
    const auto replacement_slots = retain_local_shadow_slots(slot_lights, { 7, 41, 0, 0 });
    assert(replacement_slots[0] == 2 && replacement_slots[1] == 1);
    const auto empty_slots = retain_local_shadow_slots(slot_lights, {});
    assert(empty_slots[0] == -1 && slot_lights[0] == 23 && slot_lights[1] == 41);
    const auto returning_slots = retain_local_shadow_slots(slot_lights, { 23, 7 });
    assert(returning_slots[0] == 0 && returning_slots[1] == 2);
    std::array<uint64_t, LOCAL_SHADOW_SLOTS> prioritized_lights{};
    const auto quality_slots = retain_local_shadow_slots(prioritized_lights, { 23, 41 }, { false, true }, LOCAL_SHADOW_LARGE_SLOTS);
    assert(quality_slots[0] == LOCAL_SHADOW_LARGE_SLOTS && quality_slots[1] == 0);
    const auto promoted = retain_local_shadow_slots(prioritized_lights, { 23, 41 }, { true, true }, LOCAL_SHADOW_LARGE_SLOTS);
    assert(promoted[0] == 1 && promoted[1] == 0 && !prioritized_lights[LOCAL_SHADOW_LARGE_SLOTS]);
    std::array<uint64_t, 3> full{
        { 41, 23, 7 }
    };
    const auto retained = retain_local_shadow_slots(full, { 23, 41, 7 }, { true, false, false }, 1);
    assert(retained[0] == 1 && retained[1] == 0 && retained[2] == 2);
    const auto reclaimed = retain_local_shadow_slots(full, { 23, 7, 99 }, { true, false, false }, 1);
    assert(reclaimed[0] == 0 && reclaimed[1] == 2 && reclaimed[2] == 1);
    assert(full[0] == 23 && full[1] == 99 && full[2] == 7);
    requests[0] = { 4096, LOCAL_SHADOW_FACES };
    requests[1] = { 0, LOCAL_SHADOW_FACES };
    targets.layout_tiles(requests);
    for (uint32_t face = 0; face < LOCAL_SHADOW_FACES; ++face)
    {
        assert(targets.face_extent(0, face).width == LOCAL_SHADOW_SIZE);
        assert(targets.face_extent(1, face).width == 0);
    }
    assert(!targets.cached_face(1, 1, matrix));
    targets.remember_face(1, 1, matrix);
    assert(!targets.cached_face(1, 1, matrix));
    assert(!targets.begin_face(frame, 1, 1, shadow));
    assert(!targets.begin_dynamic_atlas(frame, { 1, 1 }, atlas));
    assert(!targets.begin_dynamic_atlas(frame, {}, atlas));
    requests.fill({ LOCAL_SHADOW_MIN_SIZE, LOCAL_SHADOW_FACES });
    for (uint32_t slot = 0; slot < 4; ++slot)
        requests[slot].resolution = LOCAL_SHADOW_SIZE;
    targets.layout_tiles(requests);
    for (uint32_t slot = 0; slot < LOCAL_SHADOW_SLOTS; ++slot)
        for (uint32_t face = 0; face < LOCAL_SHADOW_FACES; ++face)
            assert(targets.face_extent(slot, face).width == requests[slot].resolution);
    targets.destroy();
    assert(framebuffers == 0 && passes == 0 && vk_mock::images.empty() && vk_mock::buffers.empty() && vk_mock::allocations.empty());
}
