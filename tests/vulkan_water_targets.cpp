#include "src/Layers/xrRenderVK/WaterTargets.h"
#include "xrCommon/xr_string.h"
#include "src/Include/xrRender/WaterContactEffect.h"
#include "src/Layers/xrRenderVK/WaterWaves.h"
#include "src/Layers/xrRenderVK/ReceiverBounds.h"
#include "vulkan_mock_device.h"
#include "xrCommon/xr_vector.h"
#include "xrCommon/xr_unordered_map.h"
#include "xrCommon/xr_unordered_set.h"

#include <cassert>

using namespace xray::render::vulkan;

namespace
{
uint32_t copies{}, barriers{}, fail_allocation{};

VkResult VKAPI_PTR allocate_water(VkDevice device, const VkMemoryAllocateInfo* info, const VkAllocationCallbacks* callbacks, VkDeviceMemory* memory)
{
    if (fail_allocation && !--fail_allocation)
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    return vk_mock::allocate(device, info, callbacks, memory);
}

xr_unordered_map<VkImage, VkImageLayout> image_layouts;
xr_unordered_set<VkImage> color_attachments;
uint32_t mask_framebuffers{};

void VKAPI_PTR buffer_requirements(VkDevice device, VkBuffer buffer, VkMemoryRequirements* out)
{
    vk_mock::requirements(device, buffer, out);
    out->memoryTypeBits = 2;
}

void VKAPI_PTR formats(VkPhysicalDevice, VkFormat, VkFormatProperties* out)
{
    out->optimalTilingFeatures = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT;
}

VkResult VKAPI_PTR image(VkDevice device, const VkImageCreateInfo* info, const VkAllocationCallbacks* callbacks, VkImage* result)
{
    assert(info->format == VK_FORMAT_B8G8R8A8_UNORM);
    const bool attachment = info->usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    assert(info->usage == (VK_IMAGE_USAGE_SAMPLED_BIT | (attachment ? VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT : VK_IMAGE_USAGE_TRANSFER_DST_BIT)));
    const auto status = vk_mock::create_image(device, info, callbacks, result);
    if (attachment && status == VK_SUCCESS)
        color_attachments.insert(*result);
    return status;
}

VkResult VKAPI_PTR framebuffer(VkDevice, const VkFramebufferCreateInfo* info, const VkAllocationCallbacks*, VkFramebuffer* result)
{
    assert(info->renderPass &&
        info->attachmentCount == 2 &&
        info->pAttachments[0] &&
        info->pAttachments[1] &&
        info->width == 800 &&
        info->height == 600 &&
        info->layers == 1);
    *result = vk_mock::handle<VkFramebuffer>(vk_mock::next_handle++);
    ++mask_framebuffers;
    return VK_SUCCESS;
}

void VKAPI_PTR destroy_framebuffer(VkDevice, VkFramebuffer, const VkAllocationCallbacks*)
{
    assert(mask_framebuffers);
    --mask_framebuffers;
}

void VKAPI_PTR copy(VkCommandBuffer, VkImage source, VkImageLayout source_layout, VkImage target, VkImageLayout target_layout, uint32_t count,
    const VkImageCopy* region)
{
    assert(source && vk_mock::images.count(target) && !color_attachments.count(target) && count == 1);
    assert(source_layout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL &&
        target_layout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL &&
        region->extent.width == 800 &&
        region->extent.height == 600);
    assert(image_layouts.at(target) == target_layout);
    ++copies;
}

void VKAPI_PTR barrier(VkCommandBuffer, VkPipelineStageFlags from, VkPipelineStageFlags to, VkDependencyFlags, uint32_t, const VkMemoryBarrier*, uint32_t,
    const VkBufferMemoryBarrier*, uint32_t count, const VkImageMemoryBarrier* images)
{
    assert(count == 1 && vk_mock::images.count(images[0].image));
    if (color_attachments.count(images[0].image))
    {
        assert(images[0].oldLayout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL && images[0].newLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        assert(from == VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT && to == VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
        assert(images[0].srcAccessMask == VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT && images[0].dstAccessMask == VK_ACCESS_SHADER_READ_BIT);
        ++barriers;
        return;
    }
    const auto previous = image_layouts.find(images[0].image);
    const VkImageLayout old_layout = previous == image_layouts.end() ? VK_IMAGE_LAYOUT_UNDEFINED : previous->second;
    const VkImageLayout new_layout =
        old_layout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    if (new_layout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL)
    {
        assert(images[0].oldLayout == VK_IMAGE_LAYOUT_UNDEFINED);
        assert(from == VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT && to == VK_PIPELINE_STAGE_TRANSFER_BIT);
        assert(images[0].srcAccessMask == 0 && images[0].dstAccessMask == VK_ACCESS_TRANSFER_WRITE_BIT);
    }
    else
    {
        assert(images[0].oldLayout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        assert(from == VK_PIPELINE_STAGE_TRANSFER_BIT && to == VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
        assert(images[0].srcAccessMask == VK_ACCESS_TRANSFER_WRITE_BIT && images[0].dstAccessMask == VK_ACCESS_SHADER_READ_BIT);
    }
    assert(images[0].newLayout == new_layout);
    image_layouts[images[0].image] = new_layout;
    ++barriers;
}
} // namespace

int main()
{
    {
        using Kind = WaterStepHit;

        struct Hit
        {
            float range;
            Kind kind;
        };

        const auto step = [](std::initializer_list<Hit> hits)
        {
            return water_step_surface(hits, 1.f, 0.15f,
                [](Hit h)
                {
                    return h.kind;
                });
        };
        assert(step({
                   {  1.1f, Kind::Liquid },
                   { 1.05f,  Kind::Solid }
        }) < 0);
        assert(step({
                   { 1.05f,  Kind::Solid },
                   {  1.1f, Kind::Liquid }
        }) < 0);
        assert(step({
                   { 1.1f, Kind::Solid }
        }) < 0);
        assert(step({
                   { 1.2f, Kind::Liquid }
        }) < 0);
        assert(step({
                   { 0.6f, Kind::Liquid },
                   { 0.8f,  Kind::Solid }
        }) < 0);
        assert(step({
                   { 1.05f,  Kind::Solid },
                   {  0.6f, Kind::Liquid },
                   {  0.8f, Kind::Ignore }
        }) == 0.6f);
        assert(step({
                   { 0.2f, Kind::Liquid },
                   { 0.9f, Kind::Liquid }
        }) == 0.9f);
    }
    {
        WaterSurfaceMask slope;
        const float a[]{ -1, -1, -1 }, b[]{ 1, 1, -1 }, c[]{ 0, 0, 1 };
        slope.add(a, b, c);
        slope.add(a, a, b);
        xr_vector<uint8_t> wet;
        slope.rasterize(wet, 8, .125f, -.5f, -.5f, .0625f);
        for (int j = 0; j < 8; ++j)
            for (int i = 0; i < 8; ++i)
                assert(bool(wet[j * 8 + i]) == (i == 4));
    }
    {
        WaterSurfaceMask surface;
        const auto quad = [&](float left, float right, float height)
        {
            const float a[]{ left, height, -4 }, b[]{ right, height, -4 };
            const float c[]{ right, height, 4 }, d[]{ left, height, 4 };
            surface.add(a, b, c);
            surface.add(a, d, c); // Opposite winding at the shared diagonal.
        };
        quad(-4, -.25f, 2);
        quad(.25f, 4, 2);
        quad(-4, 4, 5);
        WaterWaves waves;
        waves.update(true, 0, 0, 0, false, &surface);
        waves.contact(0, 2, 0, 1);
        waves.update(true, 0, 0, 0, false, &surface);
        assert(!waves.field(2)); // The dry bank is covered only at elevation 5.
        for (float height : { 2.f, 5.f })
            waves.contact(-.5f, height, 0, 1);
        waves.update(true, 0, 0, 0, false, &surface);
        for (int i = 0; i < 24; ++i)
            waves.update(true, i < 10 ? 0.f : 1.f, -.25f, WaterWaveField::STEP, false, &surface);
        assert(waves.field(2) && waves.field(5));
        assert(waves.field(2)->sample(-.5f, 0)->height != 0);
        assert(waves.field(5)->sample(.5f, 0)->height != 0);
        for (float x = -.25f; x < 4; x += WaterWaveField::SPACING)
        {
            const auto* cell = waves.field(2)->sample(x, 0);
            assert(cell && cell->height == 0 && cell->velocity == 0);
        }
        WaterWaveUpload upload{};
        waves.pack(upload, 2);
        assert(upload.count == 2 && upload.layers[0].elevation == 2);
        const auto& layer = upload.layers[0];
        for (int j = 0; j < WaterWaveUpload::WIDTH; ++j)
            for (int i = 0; i < WaterWaveUpload::WIDTH; ++i)
                if (layer.origin_x + i / layer.inverse_spacing > 0)
                {
                    const auto pair = layer.slopes[(j * WaterWaveUpload::WIDTH + i) / 2];
                    assert(((pair >> (16 * (i % 2))) & 0xffffu) == 0);
                }
    }
    {
        WaterWaves waves;
        waves.update(true, 0, 0, 0, false);
        waves.contact(0, 2, 0, 0.6f);
        waves.contact(2, 5, 0, 0.3f);
        waves.contact(12, 8, 0, 1);
        waves.update(true, 0, 0, 0, false);
        assert(waves.field(2)->sample(0, 0)->velocity == -0.6f);
        assert(!waves.field(5)->sample(0, 0)->velocity);
        assert(waves.field(5)->sample(2, 0)->velocity == -0.3f);
        assert(!waves.field(8));
        waves.contact(1, 2, 0, 1);
        waves.update(true, 0, 0, 1, true);
        waves.update(true, 0, 0, WaterWaveField::STEP, false);
        assert(!waves.field(2)->sample(1, 0)->velocity);
        assert(waves.field(2)->sample(0, 0)->height < 0.f);
        WaterWaveUpload upload;
        waves.pack(upload, 3);
        assert(upload.count == 2 && upload.layers[0].elevation == 2 && upload.layers[1].elevation == 5);
        waves.update(true, 0, 0, WaterWaveField::STEP, false);
        waves.pack(upload, 3);
        const auto& layer = upload.layers[0];
        const auto slope = layer.slopes[(30 * 60 + 28) / 2];
        assert(slope != 0);
        waves.update(true, WaterWaveField::SPACING, 0, 0, false);
        waves.pack(upload, 3);
        assert((layer.slopes[(30 * 60 + 28) / 2] & 65535u) == (slope >> 16));
        waves.update(false, 0, 0, 0, false);
        waves.pack(upload, 3);
        assert(upload.count == 0);
        assert(!waves.enabled() && !waves.field(2));
    }
    {
        WaterWaveField field;
        assert(field.center(1, 0, 0, 0) && field.impulse(0, 0, 1));
        field.advance(10, true);
        assert(field.sample(0, 0)->velocity == 1);
        auto fast = field;
        for (int i = 0; i < 15; ++i)
            field.advance(1. / 15, false);
        for (int i = 0; i < 144; ++i)
            fast.advance(1. / 144, false);
        assert(std::abs(field.sample(1.75f, 0)->height) > 0.0001f);
        assert(std::abs(field.sample(3, 0)->height) < 0.00001f);
        for (size_t i = 0; i < field.cells().size(); ++i)
        {
            assert(field.cells()[i].height == fast.cells()[i].height);
            assert(field.cells()[i].velocity == fast.cells()[i].velocity);
        }
        assert(field.center(1, 0, 1, -2));
        assert(field.sample(1.75f, 0)->height == fast.sample(1.75f, 0)->height);
        fast.advance(10, false);
        for (const auto& c : fast.cells())
            assert(!c.height && !c.velocity);
        assert(fast.impulse(-7.875f, 0, 1));
        fast.advance(WaterWaveField::STEP, false);
        assert(fast.sample(-7.875f, 0)->velocity < 0.6f);
        for (int i = 0; i < 320; ++i)
            field.advance(WaterWaveField::STEP, false);
        for (const auto& c : field.cells())
            assert(std::abs(c.height) < 0.0001f && std::abs(c.velocity) < 0.001f);
    }
    {
        WaterWaveField field;
        assert(!field.sample(0, 0));
        assert(field.center(1, 3, 0, 0));
        assert(field.impulse(-0.01f, 0.2f, 0.5f));
        assert(field.sample(0, 0.2f)->velocity == 0);
        assert(field.center(1, 3, 0.1f, 0.1f) && field.origin_x() == -8);
        for (float move : { 1.f, -2.f, 0.f })
        {
            assert(field.center(1, 3, move, -move));
            assert(field.sample(-0.01f, 0.2f)->velocity == 0.5f);
            assert(!field.impulse(move + 8, -move, 1));
            assert(field.sample(move - 8, -move)->velocity == 0);
        }
        assert(field.center(2, 3, 0, 0) && !field.sample(-0.01f, 0.2f)->velocity);
        assert(field.impulse(0, 0, 1));
        assert(field.center(2, 4, 0, 0) && !field.sample(0, 0)->velocity);
        assert(field.impulse(0, 0, 1));
        assert(field.center(2, 4, 16, 0) && !field.sample(16, 0)->velocity);
    }
    FrameDispatch dispatch{};
    dispatch.create_image = image;
    dispatch.get_format_properties = formats;
    dispatch.destroy_image = vk_mock::destroy_image;
    dispatch.get_image_memory_requirements = vk_mock::image_requirements;
    dispatch.allocate_memory = allocate_water;
    dispatch.free_memory = vk_mock::free_memory;
    dispatch.bind_image_memory = vk_mock::bind_image;
    dispatch.create_image_view = vk_mock::image_view;
    dispatch.destroy_image_view = vk_mock::destroy_view;
    dispatch.cmd_copy_image = copy;
    dispatch.cmd_pipeline_barrier = barrier;
    dispatch.create_framebuffer = framebuffer;
    dispatch.destroy_framebuffer = destroy_framebuffer;
    VkPhysicalDeviceMemoryProperties memory{};
    memory.memoryTypeCount = 2;
    memory.memoryTypes[0].propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    memory.memoryTypes[1].propertyFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    auto buffers = vk_mock::buffer_dispatch();
    buffers.get_buffer_memory_requirements = buffer_requirements;
    WaterTargets targets;
    xr_string error;
    assert(targets.initialize(vk_mock::handle<VkPhysicalDevice>(4), vk_mock::handle<VkDevice>(1), VK_FORMAT_B8G8R8A8_UNORM, { 800, 600 }, 2, memory, dispatch,
        buffers, error));
    assert(vk_mock::images.size() == 4 && targets.refraction(0) && targets.distortion_field(1));
    WaterSceneUniform scene{};
    scene.camera_position[3] = 1.f;
    assert(targets.uniform(1) && targets.write_uniform(1, scene, error));
    assert(targets.capture(vk_mock::handle<VkCommandBuffer>(2), vk_mock::handle<VkImage>(3), 1));
    assert(copies == 1 && barriers == 2);
    assert(targets.capture(vk_mock::handle<VkCommandBuffer>(2), vk_mock::handle<VkImage>(3), 1));
    assert(copies == 2 && barriers == 4);
    assert(targets.capture_distortion(vk_mock::handle<VkCommandBuffer>(2), vk_mock::handle<VkImage>(3), 1));
    assert(copies == 3 && barriers == 6);
    assert(!targets.capture(vk_mock::handle<VkCommandBuffer>(2), vk_mock::handle<VkImage>(3), 2));
    targets.destroy();
    assert(vk_mock::images.empty() && vk_mock::buffers.empty() && vk_mock::allocations.empty());
    // Native UI needs only a sampled color snapshot, without water's second
    // color image and camera constants for every presentation image.
    assert(targets.initialize(vk_mock::handle<VkPhysicalDevice>(4), vk_mock::handle<VkDevice>(1), VK_FORMAT_B8G8R8A8_UNORM, { 800, 600 }, 2, memory, dispatch,
        buffers, error, true));
    assert(vk_mock::images.size() == 2 && vk_mock::buffers.empty());
    assert(targets.refraction(1) && !targets.distortion_field(1) && !targets.uniform(1));
    assert(targets.capture(vk_mock::handle<VkCommandBuffer>(2), vk_mock::handle<VkImage>(3), 1));
    assert(copies == 4 && barriers == 8);
    assert(!targets.capture_distortion(vk_mock::handle<VkCommandBuffer>(2), vk_mock::handle<VkImage>(3), 1));
    assert(copies == 4 && barriers == 8);
    targets.destroy();
    assert(vk_mock::images.empty() && vk_mock::buffers.empty() && vk_mock::allocations.empty());

    const xr_vector<VkImageView> depth{ vk_mock::handle<VkImageView>(91), vk_mock::handle<VkImageView>(92) };
    assert(targets.initialize(vk_mock::handle<VkPhysicalDevice>(4), vk_mock::handle<VkDevice>(1), VK_FORMAT_B8G8R8A8_UNORM, { 800, 600 }, 2, memory, dispatch,
        buffers, error, false, nullptr, vk_mock::handle<VkRenderPass>(90), depth));
    assert(mask_framebuffers == 2 && color_attachments.size() == 2 && targets.distortion_framebuffer(1));
    assert(!targets.capture_distortion(vk_mock::handle<VkCommandBuffer>(2), vk_mock::handle<VkImage>(3), 1));
    targets.finish_distortion_field(vk_mock::handle<VkCommandBuffer>(2), 1);
    assert(copies == 4 && barriers == 9);
    targets.destroy();
    assert(mask_framebuffers == 0 && vk_mock::images.empty() && vk_mock::buffers.empty() && vk_mock::allocations.empty());
}
