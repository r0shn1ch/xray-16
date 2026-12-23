#include "WaterTargets.h"
#include "xrCommon/xr_string.h"
#include "CommandBarriers.h"
#include "NvrhiCommands.h"
#include "xrCommon/xr_vector.h"

#include <algorithm>
#include <cstring>

namespace xray::render::vulkan
{
bool WaterTargets::make_image(Image& target, xr_string& error, bool attachment)
{
    return make_image(target, m_format, m_extent,
        VK_IMAGE_USAGE_SAMPLED_BIT | (attachment ? VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT : VK_IMAGE_USAGE_TRANSFER_DST_BIT), VK_IMAGE_ASPECT_COLOR_BIT, error);
}

static VkImageCreateInfo water_image_info(VkFormat format, VkExtent2D extent, VkImageUsageFlags usage)
{
    VkImageCreateInfo image{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
    image.imageType = VK_IMAGE_TYPE_2D;
    image.format = format;
    image.extent = { extent.width, extent.height, 1 };
    image.mipLevels = image.arrayLayers = 1;
    image.samples = VK_SAMPLE_COUNT_1_BIT;
    image.tiling = VK_IMAGE_TILING_OPTIMAL;
    image.usage = usage;
    image.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    return image;
}

bool WaterTargets::make_image(Image& target, VkFormat format, VkExtent2D extent, VkImageUsageFlags usage, VkImageAspectFlags aspect, xr_string& error)
{
    const auto image = water_image_info(format, extent, usage);
    if (m_image_pool)
    {
        if (!m_image_pool->acquire(image, target.image, error, ImageOwner::Water))
        {
            error = "water color target: " + error;
            return false;
        }
    }
    else
    {
        if (m_vk.create_image(m_device, &image, nullptr, &target.image) != VK_SUCCESS)
        {
            error = "cannot create water color target";
            return false;
        }
        VkMemoryRequirements requirements{};
        m_vk.get_image_memory_requirements(m_device, target.image, &requirements);
        uint32_t type = UINT32_MAX;
        for (uint32_t i = 0; i < m_memory.memoryTypeCount; ++i)
            if ((requirements.memoryTypeBits & (1u << i)) && (m_memory.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
            {
                type = i;
                break;
            }
        if (type == UINT32_MAX)
        {
            error = "no device-local memory for water color target";
            return false;
        }
        VkMemoryAllocateInfo allocation{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
        allocation.allocationSize = requirements.size;
        allocation.memoryTypeIndex = type;
        if (m_vk.allocate_memory(m_device, &allocation, nullptr, &target.memory) != VK_SUCCESS ||
            m_vk.bind_image_memory(m_device, target.image, target.memory, 0) != VK_SUCCESS)
        {
            error = "cannot allocate water color target";
            return false;
        }
    }
    VkImageViewCreateInfo view{ VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
    view.image = target.image;
    view.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view.format = format;
    view.subresourceRange.aspectMask = aspect;
    view.subresourceRange.levelCount = view.subresourceRange.layerCount = 1;
    if (m_vk.create_image_view(m_device, &view, nullptr, &target.view) != VK_SUCCESS)
    {
        error = "cannot create water color view";
        return false;
    }
    return true;
}

bool WaterTargets::initialize(VkPhysicalDevice physical, VkDevice device, VkFormat format, VkExtent2D extent, uint32_t count,
    const VkPhysicalDeviceMemoryProperties& memory, const FrameDispatch& dispatch, const BufferResourceDispatch& buffers, xr_string& error,
    bool refraction_only, FrameImagePool* image_pool, VkRenderPass mask_pass, const xr_vector<VkImageView>& depth_views)
{
    destroy();
    if (!physical ||
        !device ||
        format == VK_FORMAT_UNDEFINED ||
        !extent.width ||
        !extent.height ||
        !count ||
        count > 16 ||
        !dispatch.create_image ||
        !dispatch.destroy_image ||
        !dispatch.get_format_properties ||
        !dispatch.get_image_memory_requirements ||
        !dispatch.allocate_memory ||
        !dispatch.free_memory ||
        !dispatch.bind_image_memory ||
        !dispatch.create_image_view ||
        !dispatch.destroy_image_view ||
        !dispatch.cmd_copy_image ||
        !dispatch.cmd_pipeline_barrier)
    {
        error = "water targets require complete Vulkan image and copy procedures";
        return false;
    }
    VkFormatProperties properties{};
    dispatch.get_format_properties(physical, format, &properties);
    if (!(properties.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT))
    {
        error = "swapchain color format cannot be sampled by water targets";
        return false;
    }
    const bool direct_mask = !refraction_only &&
        mask_pass &&
        depth_views.size() == count &&
        dispatch.create_framebuffer &&
        dispatch.destroy_framebuffer &&
        (properties.optimalTilingFeatures & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT);
    m_device = device;
    m_format = format;
    m_extent = extent;
    m_memory = memory;
    m_vk = dispatch;
    m_image_pool = image_pool;
    m_targets.resize(count);
    for (uint32_t index = 0; index < count; ++index)
    {
        auto& target = m_targets[index];
        if (!make_image(target.refraction, error) ||
            (!refraction_only &&
                (!make_image(target.field, error, direct_mask) ||
                    !target.constants.initialize(device, WATER_UNIFORM_RANGE, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, memory, buffers, error))))
        {
            destroy();
            return false;
        }
        if (direct_mask)
        {
            const VkImageView attachments[]{ target.field.view, depth_views[index] };
            VkFramebufferCreateInfo framebuffer{ VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO };
            framebuffer.renderPass = mask_pass;
            framebuffer.attachmentCount = 2;
            framebuffer.pAttachments = attachments;
            framebuffer.width = extent.width;
            framebuffer.height = extent.height;
            framebuffer.layers = 1;
            if (m_vk.targets.create(m_vk.create_framebuffer, m_device, framebuffer, &target.mask_framebuffer) != VK_SUCCESS)
            {
                error = "cannot create the Vulkan distortion field framebuffer";
                destroy();
                return false;
            }
        }
    }
    error.clear();
    return true;
}

bool WaterTargets::write_uniform(uint32_t index, const WaterSceneUniform& value, xr_string& error)
{
    if (index >= m_targets.size())
        return false;
    auto& buffer = m_targets[index].constants;
    const uint32_t header[4]{ uint32_t(m_wave_upload.count) };
    return buffer.write(0, &value, sizeof(value), error) &&
        buffer.write(sizeof(value), header, sizeof(header), error) &&
        (!m_wave_upload.count || buffer.write(sizeof(value) + sizeof(header), m_wave_upload.layers, m_wave_upload.count * sizeof(WaterWaveUpload::Layer), error));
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
    return index < m_targets.size() ? m_targets[index].mask_framebuffer : VK_NULL_HANDLE;
}

void WaterTargets::finish_distortion_field(VkCommandBuffer command, uint32_t index) const
{
    // The mask pass discards old contents on begin and leaves the current
    // color attachment ready for an explicit transition to shader reads.
    VkImageMemoryBarrier barrier{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER };
    barrier.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    barrier.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = m_targets[index].field.image;
    barrier.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
    rhi_commands::barriers(m_vk.cmd_pipeline_barrier, command, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0,
        nullptr, 0, nullptr, 1, &barrier);
}

bool WaterTargets::capture_images(VkCommandBuffer command, VkImage source, uint32_t index, bool distortion)
{
    if (!command || !source || index >= m_targets.size() || (distortion && (!m_targets[index].field.image || m_targets[index].mask_framebuffer)))
        return false;
    const auto& target = m_targets[index];
    const VkImage destination = distortion ? target.field.image : target.refraction.image;
    // The caller transitions the source. We replace every pixel of the
    // destination after any earlier fragment reads on this queue finish.
    VkImageMemoryBarrier barrier{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER };
    barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = destination;
    barrier.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
    rhi_commands::barriers(m_vk.cmd_pipeline_barrier, command, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr,
        1, &barrier);

    rhi_commands::copyColor(m_vk.cmd_copy_image, command, source, destination, m_format, m_extent);

    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    rhi_commands::barriers(m_vk.cmd_pipeline_barrier, command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr,
        1, &barrier);
    return true;
}

VkImageView WaterTargets::refraction(uint32_t index) const
{
    return index < m_targets.size() ? m_targets[index].refraction.view : VK_NULL_HANDLE;
}

VkImageView WaterTargets::distortion_field(uint32_t index) const
{
    return index < m_targets.size() ? m_targets[index].field.view : VK_NULL_HANDLE;
}

VkBuffer WaterTargets::uniform(uint32_t index) const
{
    return index < m_targets.size() ? m_targets[index].constants.handle() : VK_NULL_HANDLE;
}

void WaterTargets::release_image(Image& image)
{
    if (image.view)
        m_vk.destroy_image_view(m_device, image.view, nullptr);
    if (image.image)
    {
        if (m_image_pool)
            m_image_pool->release(image.image);
        else
            m_vk.destroy_image(m_device, image.image, nullptr);
    }
    if (image.memory)
        m_vk.free_memory(m_device, image.memory, nullptr);
    image = {};
}

void WaterTargets::destroy()
{
    if (m_device)
        for (auto& target : m_targets)
        {
            if (target.mask_framebuffer)
                m_vk.targets.destroyFramebuffer(m_vk.destroy_framebuffer, m_device, target.mask_framebuffer);
            target.constants.destroy();
            release_image(target.refraction);
            release_image(target.field);
        }
    m_targets.clear();
    m_device = VK_NULL_HANDLE;
    m_format = VK_FORMAT_UNDEFINED;
    m_extent = {};
    m_vk = {};
    m_image_pool = nullptr;
}
} // namespace xray::render::vulkan
