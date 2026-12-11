#include "src/Layers/xrRenderVK/WaterTargets.h"
#include "src/Layers/xrRenderVK/WaterReflectionMath.h"
#include "vulkan_mock_device.h"

#include <cassert>
#include <unordered_map>
#include <unordered_set>

using namespace xray::render::vulkan;
namespace
{
uint32_t copies{}, barriers{};
std::unordered_map<VkImage, VkImageLayout> image_layouts;
std::unordered_set<VkImage> color_attachments;
uint32_t mask_framebuffers{};
void VKAPI_PTR buffer_requirements(VkDevice device, VkBuffer buffer,
    VkMemoryRequirements* out)
{
    vk_mock::requirements(device, buffer, out);
    out->memoryTypeBits = 2;
}
void VKAPI_PTR formats(VkPhysicalDevice, VkFormat, VkFormatProperties* out)
{ out->optimalTilingFeatures = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT; }
VkResult VKAPI_PTR image(VkDevice device, const VkImageCreateInfo* info,
    const VkAllocationCallbacks* callbacks, VkImage* result)
{
    assert(info->format == VK_FORMAT_B8G8R8A8_UNORM);
    const bool attachment = info->usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    assert(info->usage == (VK_IMAGE_USAGE_SAMPLED_BIT |
        (attachment ? VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT : VK_IMAGE_USAGE_TRANSFER_DST_BIT)));
    const auto status = vk_mock::create_image(device, info, callbacks, result);
    if (attachment && status == VK_SUCCESS)
        color_attachments.insert(*result);
    return status;
}
VkResult VKAPI_PTR framebuffer(VkDevice, const VkFramebufferCreateInfo* info,
    const VkAllocationCallbacks*, VkFramebuffer* result)
{
    assert(info->renderPass && info->attachmentCount == 2 && info->pAttachments[0] &&
        info->pAttachments[1] && info->width == 800 && info->height == 600 && info->layers == 1);
    *result = vk_mock::handle<VkFramebuffer>(vk_mock::next_handle++);
    ++mask_framebuffers;
    return VK_SUCCESS;
}
void VKAPI_PTR destroy_framebuffer(VkDevice, VkFramebuffer, const VkAllocationCallbacks*)
{
    assert(mask_framebuffers);
    --mask_framebuffers;
}
void VKAPI_PTR copy(VkCommandBuffer, VkImage source, VkImageLayout source_layout,
    VkImage target, VkImageLayout target_layout, uint32_t count, const VkImageCopy* region)
{
    assert(source && vk_mock::images.count(target) && !color_attachments.count(target) && count == 1);
    assert(source_layout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL &&
        target_layout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL &&
        region->extent.width == 800 && region->extent.height == 600);
    assert(image_layouts.at(target) == target_layout);
    ++copies;
}
void VKAPI_PTR barrier(VkCommandBuffer, VkPipelineStageFlags from, VkPipelineStageFlags to,
    VkDependencyFlags, uint32_t, const VkMemoryBarrier*, uint32_t,
    const VkBufferMemoryBarrier*, uint32_t count, const VkImageMemoryBarrier* images)
{
    assert(count == 1 && vk_mock::images.count(images[0].image));
    if (color_attachments.count(images[0].image))
    {
        assert(images[0].oldLayout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL &&
            images[0].newLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        assert(from == VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT && to == VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
        assert(images[0].srcAccessMask == VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT &&
            images[0].dstAccessMask == VK_ACCESS_SHADER_READ_BIT);
        ++barriers;
        return;
    }
    const auto previous = image_layouts.find(images[0].image);
    const VkImageLayout old_layout = previous == image_layouts.end() ? VK_IMAGE_LAYOUT_UNDEFINED : previous->second;
    const VkImageLayout new_layout = old_layout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL ?
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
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
}
int main()
{
    constexpr float identity[16]{1.f, 0.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f,
        0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 0.f, 1.f};
    float reflected[16]{};
    assert(water_reflection_projection(identity, identity, .25f, reflected));
    const auto reflect_y = [&](float y) { return reflected[5] * y + reflected[13]; };
    const auto clip_z = [&](float y) { return reflected[6] * y + reflected[14]; };
    assert(reflected[5] < 0.f && reflect_y(.55f) < reflect_y(.25f));
    assert(clip_z(.24f) < 0.f && clip_z(.27f) > 0.f);

    FrameDispatch dispatch{};
    dispatch.create_image = image;
    dispatch.get_format_properties = formats;
    dispatch.destroy_image = vk_mock::destroy_image;
    dispatch.get_image_memory_requirements = vk_mock::image_requirements;
    dispatch.allocate_memory = vk_mock::allocate;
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
    memory.memoryTypes[1].propertyFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    auto buffers = vk_mock::buffer_dispatch();
    buffers.get_buffer_memory_requirements = buffer_requirements;
    WaterTargets targets;
    std::string error;
    assert(targets.initialize(vk_mock::handle<VkPhysicalDevice>(4),
        vk_mock::handle<VkDevice>(1), VK_FORMAT_B8G8R8A8_UNORM,
        {800, 600}, 2, memory, dispatch, buffers, error));
    assert(vk_mock::images.size() == 4 && targets.refraction(0) && targets.distortion_field(1));
    WaterSceneUniform scene{};
    scene.camera_position[3] = 1.f;
    assert(targets.uniform(1) && targets.write_uniform(1, scene, error));
    assert(targets.capture(vk_mock::handle<VkCommandBuffer>(2),
        vk_mock::handle<VkImage>(3), 1));
    assert(copies == 1 && barriers == 2);
    assert(targets.capture(vk_mock::handle<VkCommandBuffer>(2),
        vk_mock::handle<VkImage>(3), 1));
    assert(copies == 2 && barriers == 4);
    assert(targets.capture_distortion(vk_mock::handle<VkCommandBuffer>(2),
        vk_mock::handle<VkImage>(3), 1));
    assert(copies == 3 && barriers == 6);
    assert(!targets.capture(vk_mock::handle<VkCommandBuffer>(2),
        vk_mock::handle<VkImage>(3), 2));
    targets.destroy();
    assert(vk_mock::images.empty() && vk_mock::buffers.empty() && vk_mock::allocations.empty());
    // Native UI needs only a sampled color snapshot, without water's second
    // color image and camera constants for every presentation image.
    assert(targets.initialize(vk_mock::handle<VkPhysicalDevice>(4),
        vk_mock::handle<VkDevice>(1), VK_FORMAT_B8G8R8A8_UNORM,
        {800, 600}, 2, memory, dispatch, buffers, error, true));
    assert(vk_mock::images.size() == 2 && vk_mock::buffers.empty());
    assert(targets.refraction(1) && !targets.distortion_field(1) && !targets.uniform(1));
    assert(targets.capture(vk_mock::handle<VkCommandBuffer>(2), vk_mock::handle<VkImage>(3), 1));
    assert(copies == 4 && barriers == 8);
    assert(!targets.capture_distortion(vk_mock::handle<VkCommandBuffer>(2), vk_mock::handle<VkImage>(3), 1));
    assert(copies == 4 && barriers == 8);
    targets.destroy();
    assert(vk_mock::images.empty() && vk_mock::buffers.empty() && vk_mock::allocations.empty());

    const std::vector<VkImageView> depth{vk_mock::handle<VkImageView>(91), vk_mock::handle<VkImageView>(92)};
    assert(targets.initialize(vk_mock::handle<VkPhysicalDevice>(4), vk_mock::handle<VkDevice>(1),
        VK_FORMAT_B8G8R8A8_UNORM, {800, 600}, 2, memory, dispatch, buffers, error, false,
        nullptr, vk_mock::handle<VkRenderPass>(90), depth));
    assert(mask_framebuffers == 2 && color_attachments.size() == 2 && targets.distortion_framebuffer(1));
    assert(!targets.capture_distortion(vk_mock::handle<VkCommandBuffer>(2), vk_mock::handle<VkImage>(3), 1));
    targets.finish_distortion_field(vk_mock::handle<VkCommandBuffer>(2), 1);
    assert(copies == 4 && barriers == 9);
    targets.destroy();
    assert(mask_framebuffers == 0 && vk_mock::images.empty() && vk_mock::buffers.empty() && vk_mock::allocations.empty());
}
