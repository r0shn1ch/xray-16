#include "VsmAtlas.h"
#include "xrCommon/xr_string.h"
#include "CommandBarriers.h"
#include "NvrhiCommands.h"
#include "ShadowRenderPass.h"

namespace xray::render::vulkan
{
bool VsmAtlas::initialize(VkPhysicalDevice physical, VkDevice device, PFN_vkGetDeviceProcAddr get, VkFormat format, uint32_t page_size, uint32_t columns,
    uint32_t rows, const VkPhysicalDeviceLimits& limits, const VkPhysicalDeviceMemoryProperties& memory, const FrameDispatch& dispatch, xr_string& error,
    bool allow_readback, FrameImagePool* image_pool)
{
    destroy();
    if (!physical ||
        !device ||
        !get ||
        (format != VK_FORMAT_D32_SFLOAT && format != VK_FORMAT_D16_UNORM) ||
        !page_size ||
        !columns ||
        !rows ||
        uint64_t(page_size) * columns > UINT32_MAX ||
        uint64_t(page_size) * rows > UINT32_MAX ||
        !dispatch.get_format_properties ||
        !dispatch.create_image ||
        !dispatch.destroy_image ||
        !dispatch.get_image_memory_requirements ||
        !dispatch.allocate_memory ||
        !dispatch.free_memory ||
        !dispatch.bind_image_memory ||
        !dispatch.create_image_view ||
        !dispatch.destroy_image_view ||
        !dispatch.create_framebuffer ||
        !dispatch.destroy_framebuffer ||
        !dispatch.create_render_pass ||
        !dispatch.destroy_render_pass ||
        !dispatch.cmd_begin_render_pass ||
        !dispatch.cmd_end_render_pass ||
        !dispatch.cmd_pipeline_barrier ||
        !dispatch.cmd_clear_attachments)
    {
        error = "invalid VSM atlas dimensions or Vulkan procedures";
        return false;
    }
    const VkExtent2D extent{ page_size * columns, page_size * rows };
    if (extent.width > limits.maxImageDimension2D || extent.height > limits.maxImageDimension2D || extent.width > INT32_MAX || extent.height > INT32_MAX)
    {
        error = "VSM atlas exceeds maximum image dimensions";
        return false;
    }
    VkFormatProperties support{};
    dispatch.get_format_properties(physical, format, &support);
    const VkFormatFeatureFlags required = VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
    if ((support.optimalTilingFeatures & required) != required)
    {
        error = "VSM depth format is not renderable and sampled";
        return false;
    }
    const auto create_sampler = reinterpret_cast<PFN_vkCreateSampler>(get(device, "vkCreateSampler"));
    m_destroy_sampler = reinterpret_cast<PFN_vkDestroySampler>(get(device, "vkDestroySampler"));
    m_clear_depth = reinterpret_cast<PFN_vkCmdClearDepthStencilImage>(get(device, "vkCmdClearDepthStencilImage"));
    if (!create_sampler || !m_destroy_sampler || !m_clear_depth)
    {
        error = "VSM atlas sampler or clear procedure unavailable";
        return false;
    }
    m_device = device;
    m_vk = dispatch;
    m_image_pool = image_pool;
    m_extent = extent;
    m_page_size = page_size;
    m_columns = columns;
    m_rows = rows;
    const auto fail = [&](const char* why)
    {
        error = why;
        destroy();
        return false;
    };
    VkAttachmentDescription depth{};
    depth.format = format;
    depth.samples = VK_SAMPLE_COUNT_1_BIT;
    depth.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    depth.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    depth.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    depth.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    depth.initialLayout = depth.finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
    const VkAttachmentReference reference{ 0, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL };
    VkSubpassDescription subpass{};
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.pDepthStencilAttachment = &reference;
    VkRenderPassCreateInfo pass{ VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO };
    pass.attachmentCount = 1;
    pass.pAttachments = &depth;
    pass.subpassCount = 1;
    pass.pSubpasses = &subpass;
    // Page casters reuse the ordinary shadow pipelines. Vulkan requires the
    // subpass dependencies to match even though the atlas loads old pages.
    pass.dependencyCount = static_cast<uint32_t>(SHADOW_SUBPASS_DEPENDENCIES.size());
    pass.pDependencies = SHADOW_SUBPASS_DEPENDENCIES.data();
    if (m_vk.targets.create(m_vk.create_render_pass, device, pass, &m_pass) != VK_SUCCESS)
        return fail("cannot create VSM atlas render pass");
    VkImageCreateInfo image{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
    image.imageType = VK_IMAGE_TYPE_2D;
    image.format = format;
    image.extent = { extent.width, extent.height, 1 };
    image.mipLevels = image.arrayLayers = 1;
    image.samples = VK_SAMPLE_COUNT_1_BIT;
    image.tiling = VK_IMAGE_TILING_OPTIMAL;
    image.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
        VK_IMAGE_USAGE_SAMPLED_BIT |
        VK_IMAGE_USAGE_TRANSFER_DST_BIT |
        (allow_readback ? VK_IMAGE_USAGE_TRANSFER_SRC_BIT : 0);
    if (m_image_pool)
    {
        if (!m_image_pool->acquire(image, m_image, error, ImageOwner::Shadow))
        {
            error = "VSM atlas image: " + error;
            destroy();
            return false;
        }
    }
    else
    {
        if (m_vk.create_image(device, &image, nullptr, &m_image) != VK_SUCCESS)
            return fail("cannot create VSM atlas image");
        VkMemoryRequirements requirements{};
        m_vk.get_image_memory_requirements(device, m_image, &requirements);
        uint32_t type = UINT32_MAX;
        for (uint32_t i = 0; i < memory.memoryTypeCount; ++i)
            if ((requirements.memoryTypeBits & (1u << i)) && (memory.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
            {
                type = i;
                break;
            }
        if (type == UINT32_MAX)
            return fail("VSM atlas device-local memory unavailable");
        VkMemoryAllocateInfo allocation{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
        allocation.allocationSize = requirements.size;
        allocation.memoryTypeIndex = type;
        if (m_vk.allocate_memory(device, &allocation, nullptr, &m_memory) != VK_SUCCESS || m_vk.bind_image_memory(device, m_image, m_memory, 0) != VK_SUCCESS)
            return fail("cannot bind VSM atlas memory");
    }
    VkImageViewCreateInfo view{ VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
    view.image = m_image;
    view.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view.format = format;
    view.subresourceRange = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 };
    if (m_vk.create_image_view(device, &view, nullptr, &m_view) != VK_SUCCESS)
        return fail("cannot create VSM atlas view");
    VkFramebufferCreateInfo framebuffer{ VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO };
    framebuffer.renderPass = m_pass;
    framebuffer.attachmentCount = 1;
    framebuffer.pAttachments = &m_view;
    framebuffer.width = extent.width;
    framebuffer.height = extent.height;
    framebuffer.layers = 1;
    if (m_vk.targets.create(m_vk.create_framebuffer, device, framebuffer, &m_framebuffer) != VK_SUCCESS)
        return fail("cannot create VSM atlas framebuffer");
    VkSamplerCreateInfo sampler{ VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
    sampler.magFilter = sampler.minFilter = VK_FILTER_NEAREST;
    sampler.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sampler.addressModeU = sampler.addressModeV = sampler.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    if (create_sampler(device, &sampler, nullptr, &m_sampler) != VK_SUCCESS)
        return fail("cannot create VSM atlas sampler");
    error.clear();
    return true;
}

bool VsmAtlas::initialize_layout(VkCommandBuffer command, xr_string& error) const
{
    if (!command || !m_image || m_initialized || !m_clear_depth)
    {
        error = "invalid VSM atlas initial layout request";
        return false;
    }
    VkImageMemoryBarrier barrier{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER };
    barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = m_image;
    barrier.subresourceRange = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 };
    barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    rhi_commands::barriers(m_vk.cmd_pipeline_barrier, command, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1,
        &barrier);
    const VkClearDepthStencilValue clear{ 1.f, 0 };
    m_clear_depth(command, m_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &clear, 1, &barrier.subresourceRange);
    barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    barrier.newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    rhi_commands::barriers(m_vk.cmd_pipeline_barrier, command, VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &barrier);
    error.clear();
    return true;
}

void VsmAtlas::sync_compute_reads(VkCommandBuffer command, bool before_pages) const
{
    // Only the atlas is sampled by compute. Synchronize once per batch so
    // regular shadow passes need no compute stages or extra dependencies.
    constexpr VkPipelineStageFlags compute = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    constexpr VkPipelineStageFlags depth = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
    VkImageMemoryBarrier barrier{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER };
    barrier.srcAccessMask = before_pages ? VK_ACCESS_SHADER_READ_BIT : VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    barrier.dstAccessMask = before_pages ? VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT : VK_ACCESS_SHADER_READ_BIT;
    barrier.oldLayout = barrier.newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
    barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = m_image;
    barrier.subresourceRange = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 };
    rhi_commands::barriers(m_vk.cmd_pipeline_barrier, command, before_pages ? compute : depth,
        before_pages ? depth : compute, 0, 0, nullptr, 0, nullptr, 1, &barrier);
}

bool VsmAtlas::begin_page(const FrameRecordingContext& frame, uint32_t slot, FrameRecordingContext& page_frame, xr_string& error) const
{
    if (!m_initialized || !frame.command_buffer || slot >= uint64_t(m_columns) * m_rows)
    {
        error = "invalid VSM atlas page request";
        return false;
    }
    const VkOffset2D offset{ static_cast<int32_t>((slot % m_columns) * m_page_size), static_cast<int32_t>((slot / m_columns) * m_page_size) };
    VkRenderPassBeginInfo begin{ VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO };
    begin.renderPass = m_pass;
    begin.framebuffer = m_framebuffer;
    begin.renderArea = {
        offset, { m_page_size, m_page_size }
    };
    rhi_commands::beginPass(m_vk.cmd_begin_render_pass, frame.command_buffer, &begin, VK_SUBPASS_CONTENTS_INLINE, 1, &m_vk.targets);
    VkClearAttachment clear{};
    clear.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
    clear.clearValue.depthStencil = { 1.f, 0 };
    const VkClearRect rect{ begin.renderArea, 0, 1 };
    rhi_commands::clearRegion(m_vk.cmd_clear_attachments, frame.command_buffer, clear, rect);
    page_frame = frame;
    page_frame.render_pass = m_pass;
    page_frame.framebuffer = m_framebuffer;
    page_frame.extent = { m_page_size, m_page_size };
    page_frame.viewport_offset = offset;
    error.clear();
    return true;
}

void VsmAtlas::end_page(VkCommandBuffer command) const
{
    if (command && m_pass)
        rhi_commands::endPass(m_vk.cmd_end_render_pass, command);
}

void VsmAtlas::destroy()
{
    if (m_device)
    {
        if (m_framebuffer)
            m_vk.targets.destroyFramebuffer(m_vk.destroy_framebuffer, m_device, m_framebuffer);
        if (m_view)
            m_vk.destroy_image_view(m_device, m_view, nullptr);
        if (m_image)
        {
            if (m_image_pool)
                m_image_pool->release(m_image);
            else
                m_vk.destroy_image(m_device, m_image, nullptr);
        }
        if (m_memory)
            m_vk.free_memory(m_device, m_memory, nullptr);
        if (m_sampler)
            m_destroy_sampler(m_device, m_sampler, nullptr);
        if (m_pass)
            m_vk.targets.destroy(m_vk.destroy_render_pass, m_device, m_pass);
    }
    m_device = VK_NULL_HANDLE;
    m_vk = {};
    m_image_pool = nullptr;
    m_image = VK_NULL_HANDLE;
    m_memory = VK_NULL_HANDLE;
    m_view = VK_NULL_HANDLE;
    m_framebuffer = VK_NULL_HANDLE;
    m_pass = VK_NULL_HANDLE;
    m_sampler = VK_NULL_HANDLE;
    m_extent = {};
    m_page_size = m_columns = m_rows = 0;
    m_initialized = false;
    m_destroy_sampler = nullptr;
    m_clear_depth = nullptr;
}
} // namespace xray::render::vulkan
