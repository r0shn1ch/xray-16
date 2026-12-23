#include "RayVisibilityPass.h"
#include "xrCommon/xr_string.h"
#include "CommandBarriers.h"
#include "RayVisibilityShaders.h"
#include "IndirectResolveShaders.h"
#include "xrCommon/xr_vector.h"

namespace xray::render::vulkan
{
namespace
{
template <class T>
T proc(VkDevice d, PFN_vkGetDeviceProcAddr get, pcstr n)
{
    return reinterpret_cast<T>(get(d, n));
}
}

bool RayVisibilityPass::initialize(VkDevice device, PFN_vkGetDeviceProcAddr get, VkExtent2D extent, const xr_vector<VkImage>& images,
    const xr_vector<VkImageView>& views, const xr_vector<BufferResource*>& hits, VkPipelineCache cache, xr_string& error, Mode mode, nvrhi::IDevice* rhi)
{
    destroy();
    const uint64_t pixels = uint64_t(extent.width) * extent.height;
    const size_t element_size = mode == Mode::IndirectRadiance ? sizeof(float) * 4 : sizeof(RayQueryHit);
    if (!device ||
        !get ||
        !pixels ||
        pixels > UINT32_MAX ||
        images.empty() ||
        images.size() > 16 ||
        images.size() != views.size() ||
        images.size() != hits.size() ||
        (uint64_t(extent.width) + 7) / 8 > 65535 ||
        (uint64_t(extent.height) + 7) / 8 > 65535)
    {
        error = "invalid ray visibility extent or resources";
        return false;
    }
    for (size_t i = 0; i < images.size(); ++i)
        if (!images[i] || !views[i] || !hits[i] || !hits[i]->handle() || hits[i]->size() < pixels * element_size)
        {
            error = "ray visibility input or output is unavailable";
            return false;
        }
    m_device = device;
#define LOAD(field, type, name) field = proc<type>(device, get, name)
    auto update = proc<PFN_vkUpdateDescriptorSets>(device, get, "vkUpdateDescriptorSets");
    LOAD(m_barrier, PFN_vkCmdPipelineBarrier, "vkCmdPipelineBarrier");
#undef LOAD
    const auto fail = [&](pcstr why)
    {
        error = why;
        destroy();
        return false;
    };
    if (!update || !m_barrier)
        return fail("ray visibility Vulkan procedures unavailable");
    const VkDescriptorSetLayoutBinding bindings[] = {
        { 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        { 1,  VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr }
    };
    VkDescriptorSetLayoutCreateInfo set_info{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    set_info.bindingCount = 2;
    set_info.pBindings = bindings;
    uint32_t count = static_cast<uint32_t>(images.size());
    if (!m_sets.initialize(rhi, device, get, set_info, count, 0))
        return fail("ray visibility descriptor allocation failed");
    for (uint32_t i = 0; i < count; ++i)
    {
        const VkDescriptorBufferInfo buffer{ hits[i]->handle(), 0, pixels * element_size };
        const VkDescriptorImageInfo image{ VK_NULL_HANDLE, views[i], VK_IMAGE_LAYOUT_GENERAL };
        m_sets.write(update, i,
            {
                { 0, buffer, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER },
                { 1,  image,  VK_DESCRIPTOR_TYPE_STORAGE_IMAGE }
        });
    }
    const uint32_t* code = mode == Mode::IndirectRadiance ? indirect_resolve_shaders::Resolve : ray_visibility_shaders::Resolve;
    const size_t code_size = mode == Mode::IndirectRadiance ? sizeof(indirect_resolve_shaders::Resolve) : sizeof(ray_visibility_shaders::Resolve);
    if (!m_kernel.initialize(rhi, device, get, cache, m_sets, 0, code, code_size, error))
    {
        destroy();
        return false;
    }
    m_images = images;
    m_extent = extent;
    error.clear();
    return true;
}

bool RayVisibilityPass::record(const FrameRecordingContext& frame, VkImageLayout old_layout) const
{
    if (!m_kernel ||
        !frame.command_buffer ||
        frame.image_index >= m_sets.size() ||
        (old_layout != VK_IMAGE_LAYOUT_UNDEFINED && old_layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) ||
        frame.extent.width != m_extent.width ||
        frame.extent.height != m_extent.height)
        return false;
    VkImageMemoryBarrier image{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER };
    image.srcAccessMask = old_layout == VK_IMAGE_LAYOUT_UNDEFINED ? 0 : VK_ACCESS_SHADER_READ_BIT;
    image.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    image.oldLayout = old_layout;
    image.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    image.srcQueueFamilyIndex = image.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    image.image = m_images[frame.image_index];
    image.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
    rhi_commands::barriers(m_barrier, frame.command_buffer,
        old_layout == VK_IMAGE_LAYOUT_UNDEFINED ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT : VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &image);
    m_kernel.record(frame.command_buffer, m_sets.binding(frame.image_index), nullptr, (m_extent.width + 7) / 8, (m_extent.height + 7) / 8);
    image.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    image.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    image.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
    image.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    rhi_commands::barriers(m_barrier, frame.command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &image);
    return true;
}

void RayVisibilityPass::destroy()
{
    m_kernel.destroy();
    m_device = VK_NULL_HANDLE;
    m_extent = {};
    m_sets.clear();
    m_images.clear();
}
} // namespace xray::render::vulkan
