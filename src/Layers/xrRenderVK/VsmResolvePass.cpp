#include "VsmResolvePass.h"
#include "xrCommon/xr_string.h"
#include "CommandBarriers.h"
#include "VsmResolveShaders.h"
#include "xrCommon/xr_vector.h"
#include <algorithm>
#include <cmath>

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

bool VsmResolvePass::initialize(VkDevice device, PFN_vkGetDeviceProcAddr get, VkExtent2D extent, const xr_vector<VkImageView>& depths, VkImageView static_atlas,
    VkImageView dynamic_atlas, VkSampler sampler, const xr_vector<BufferResource*>& static_tables, const xr_vector<BufferResource*>& dynamic_tables,
    const xr_vector<BufferResource*>& parameters, const xr_vector<VkImage>& images, const xr_vector<VkImageView>& views, VkPipelineCache cache,
    xr_string& error, nvrhi::IDevice* rhi)
{
    destroy();
    if (!device ||
        !get ||
        !sampler ||
        !static_atlas ||
        !dynamic_atlas ||
        !extent.width ||
        !extent.height ||
        depths.empty() ||
        depths.size() > 16 ||
        depths.size() != static_tables.size() ||
        depths.size() != dynamic_tables.size() ||
        depths.size() != parameters.size() ||
        depths.size() != images.size() ||
        depths.size() != views.size() ||
        (uint64_t(extent.width) + 7) / 8 > 65535 ||
        (uint64_t(extent.height) + 7) / 8 > 65535)
    {
        error = "invalid VSM resolve extent or resources";
        return false;
    }
    for (size_t i = 0; i < depths.size(); ++i)
        if (!depths[i] ||
            !images[i] ||
            !views[i] ||
            !static_tables[i] ||
            !static_tables[i]->handle() ||
            !dynamic_tables[i] ||
            !dynamic_tables[i]->handle() ||
            !parameters[i] ||
            !parameters[i]->handle() ||
            parameters[i]->size() < sizeof(VsmResolveParameters))
        {
            error = "VSM resolve input or output unavailable";
            return false;
        }
    m_device = device;
#define LOAD(field, type, name) field = proc<type>(device, get, name)
    auto update = proc<PFN_vkUpdateDescriptorSets>(device, get, "vkUpdateDescriptorSets");
    m_update_sets = update;
    LOAD(m_barrier, PFN_vkCmdPipelineBarrier, "vkCmdPipelineBarrier");
#undef LOAD
    const auto fail = [&](pcstr why)
    {
        error = why;
        destroy();
        return false;
    };
    if (!update || !m_barrier)
        return fail("VSM resolve Vulkan procedures unavailable");
    VkDescriptorSetLayoutBinding bindings[8]{};
    for (uint32_t i = 0; i < 8; ++i)
    {
        bindings[i].binding = i;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        bindings[i].descriptorType = i < 3 || i == 7 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER :
            i < 6                                    ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER :
                                                       VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    }
    VkDescriptorSetLayoutCreateInfo set_info{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    set_info.bindingCount = 8;
    set_info.pBindings = bindings;
    const uint32_t count = static_cast<uint32_t>(depths.size());
    if (!m_sets.initialize(rhi, device, get, set_info, count, 0))
        return fail("VSM resolve descriptor allocation failed");
    for (uint32_t i = 0; i < count; ++i)
    {
        const VkDescriptorImageInfo sampled[]{
            { sampler,     depths[i],        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
            { sampler,  static_atlas, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL },
            { sampler, dynamic_atlas, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL }
        };
        const VkDescriptorBufferInfo buffers[]{
            {  static_tables[i]->handle(), 0,     static_tables[i]->size() },
            { dynamic_tables[i]->handle(), 0,    dynamic_tables[i]->size() },
            {     parameters[i]->handle(), 0, sizeof(VsmResolveParameters) }
        };
        const VkDescriptorImageInfo output{ VK_NULL_HANDLE, views[i], VK_IMAGE_LAYOUT_GENERAL };
        m_sets.write(update, i,
            {
                { 0, sampled[0] },
                { 1, sampled[1] },
                { 2, sampled[2] },
                { 3, buffers[0], VK_DESCRIPTOR_TYPE_STORAGE_BUFFER },
                { 4, buffers[1], VK_DESCRIPTOR_TYPE_STORAGE_BUFFER },
                { 5, buffers[2], VK_DESCRIPTOR_TYPE_STORAGE_BUFFER },
                { 6, output, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE },
                { 7, sampled[0] }
        });
    }
    if (!m_kernel.initialize(rhi, device, get, cache, m_sets, 0, vsm_resolve_shaders::Resolve, sizeof(vsm_resolve_shaders::Resolve), error))
    {
        destroy();
        return false;
    }
    m_extent = extent;
    m_images = images;
    m_fallback_views = depths;
    m_fallback_sampler = sampler;
    m_static_tables = static_tables;
    m_dynamic_tables = dynamic_tables;
    m_parameters = parameters;
    error.clear();
    return true;
}

bool VsmResolvePass::record(const FrameRecordingContext& frame, const VsmResolveParameters& params, VkImageLayout old_layout, xr_string& error,
    uint32_t table_image, const BufferResource* static_override, const BufferResource* dynamic_override, VkImageView ray_view, VkSampler ray_sampler) const
{
    if (table_image == UINT32_MAX)
        table_image = frame.image_index;
    if (!m_kernel ||
        !frame.command_buffer ||
        frame.image_index >= m_sets.size() ||
        table_image >= m_static_tables.size() ||
        !m_update_sets ||
        bool(ray_view) != bool(ray_sampler) ||
        frame.extent.width != m_extent.width ||
        frame.extent.height != m_extent.height ||
        (old_layout != VK_IMAGE_LAYOUT_UNDEFINED && old_layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) ||
        !params.axis ||
        params.axis > 65535 ||
        !params.levels ||
        params.levels > 6 ||
        !params.page_size ||
        !params.static_columns ||
        params.page_size > INT32_MAX ||
        (params.dynamic_enabled && !params.dynamic_columns) ||
        !std::isfinite(params.near_depth) ||
        !std::isfinite(params.inverse_depth_range) ||
        params.inverse_depth_range <= 0.f ||
        !std::isfinite(params.bias) ||
        params.bias < 0.f)
    {
        error = "invalid VSM resolve recording request";
        return false;
    }
    const auto atlas_fits = [](uint32_t size, uint32_t columns, uint32_t slots)
    {
        return uint64_t(size) * columns <= INT32_MAX && uint64_t(size) * ((uint64_t(slots) + columns - 1) / columns) <= INT32_MAX;
    };
    if (!atlas_fits(params.page_size, params.static_columns, params.static_slots) ||
        (params.dynamic_enabled && !atlas_fits(params.page_size, params.dynamic_columns, params.dynamic_slots)))
    {
        error = "VSM resolve atlas dimensions overflow";
        return false;
    }
    const auto* static_table = static_override ? static_override : m_static_tables[table_image];
    const auto* dynamic_table = dynamic_override ? dynamic_override : m_dynamic_tables[table_image];
    const uint64_t count = uint64_t(params.axis) * params.axis * params.levels;
    if (count > UINT32_MAX ||
        !static_table->handle() ||
        !dynamic_table->handle() ||
        static_table->size() < count * 4 ||
        dynamic_table->size() < count * 4 ||
        !std::all_of(params.inverse_view_projection, params.inverse_view_projection + 16,
            [](float v)
            {
                return std::isfinite(v);
            }) ||
        !std::all_of(params.light_view, params.light_view + 16,
            [](float v)
            {
                return std::isfinite(v);
            }))
    {
        error = "invalid VSM resolve tables or matrices";
        return false;
    }
    for (uint32_t i = 0; i < params.levels; ++i)
        if (!std::isfinite(params.level[i][0]) || !std::isfinite(params.level[i][1]) || !std::isfinite(params.level[i][2]) || params.level[i][2] <= 0.f)
        {
            error = "invalid VSM resolve clipmap level";
            return false;
        }
    auto effective_params = params;
    effective_params.reserved = ray_view ? 1.f : 0.f;
    if (!m_parameters[frame.image_index]->write(0, &effective_params, sizeof(effective_params), error))
        return false;
    // The descriptor belongs to the acquired image and is only updated after
    // its fence has completed. Table data may come from an earlier image.
    const VkDescriptorBufferInfo tables[]{
        {  static_table->handle(), 0,  static_table->size() },
        { dynamic_table->handle(), 0, dynamic_table->size() }
    };
    const VkDescriptorImageInfo ray{ ray_view ? ray_sampler : m_fallback_sampler, ray_view ? ray_view : m_fallback_views[frame.image_index],
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    m_sets.write(m_update_sets, frame.image_index,
        {
            { 3, tables[0], VK_DESCRIPTOR_TYPE_STORAGE_BUFFER },
            { 4, tables[1], VK_DESCRIPTOR_TYPE_STORAGE_BUFFER },
            { 7, ray }
    });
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
    VkMemoryBarrier tables_read{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
    tables_read.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
    tables_read.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    rhi_commands::barriers(m_barrier, frame.command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &tables_read, 0, nullptr, 1, &image);
    error.clear();
    return true;
}

void VsmResolvePass::destroy()
{
    m_kernel.destroy();
    m_device = VK_NULL_HANDLE;
    m_extent = {};
    m_sets.clear();
    m_images.clear();
    m_static_tables.clear();
    m_dynamic_tables.clear();
    m_parameters.clear();
    m_fallback_views.clear();
    m_fallback_sampler = VK_NULL_HANDLE;
    m_update_sets = nullptr;
}
} // namespace xray::render::vulkan
