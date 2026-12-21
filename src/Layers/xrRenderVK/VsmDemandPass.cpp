#include "NvrhiCommands.h"
#include "xrCommon/xr_string.h"
#include "VsmDemandPass.h"
#include "CommandBarriers.h"
#include "VsmDemandShaders.h"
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

bool VsmDemandPass::initialize(VkDevice device, PFN_vkGetDeviceProcAddr get, VkExtent2D extent, const xr_vector<VkImageView>& depths, VkSampler sampler,
    const xr_vector<BufferResource*>& parameters, const xr_vector<BufferResource*>& needed, VkPipelineCache cache, xr_string& error, nvrhi::IDevice* rhi)
{
    destroy();
    if (!device ||
        !get ||
        !sampler ||
        !extent.width ||
        !extent.height ||
        depths.empty() ||
        depths.size() > 16 ||
        depths.size() != parameters.size() ||
        depths.size() != needed.size() ||
        (uint64_t(extent.width) + 7) / 8 > 65535 ||
        (uint64_t(extent.height) + 7) / 8 > 65535)
    {
        error = "invalid VSM demand extent or resources";
        return false;
    }
    for (size_t i = 0; i < depths.size(); ++i)
        if (!depths[i] || !parameters[i] || !parameters[i]->handle() || parameters[i]->size() < sizeof(VsmDemandParameters) || !needed[i] || !needed[i]->handle())
        {
            error = "VSM demand input or output is unavailable";
            return false;
        }
    m_device = device;
#define LOAD(field, type, name) field = proc<type>(device, get, name)
    auto update = proc<PFN_vkUpdateDescriptorSets>(device, get, "vkUpdateDescriptorSets");
    LOAD(m_fill, PFN_vkCmdFillBuffer, "vkCmdFillBuffer");
    LOAD(m_barrier, PFN_vkCmdPipelineBarrier, "vkCmdPipelineBarrier");
#undef LOAD
    const auto fail = [&](pcstr why)
    {
        error = why;
        destroy();
        return false;
    };
    if (!update || !m_fill || !m_barrier)
        return fail("VSM demand Vulkan procedures unavailable");
    const VkDescriptorSetLayoutBinding bindings[]{
        { 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        { 1,         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        { 2,         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr }
    };
    VkDescriptorSetLayoutCreateInfo set_info{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    set_info.bindingCount = 3;
    set_info.pBindings = bindings;
    const uint32_t count = static_cast<uint32_t>(depths.size());
    if (!m_sets.initialize(rhi, device, get, set_info, count, 0))
        return fail("VSM demand descriptor allocation failed");
    for (uint32_t i = 0; i < count; ++i)
    {
        const VkDescriptorImageInfo image{ sampler, depths[i], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
        const VkDescriptorBufferInfo buffers[]{
            { parameters[i]->handle(), 0, sizeof(VsmDemandParameters) },
            {     needed[i]->handle(), 0,           needed[i]->size() }
        };
        m_sets.write(update, i,
            {
                { 0, image },
                { 1, buffers[0], VK_DESCRIPTOR_TYPE_STORAGE_BUFFER },
                { 2, buffers[1], VK_DESCRIPTOR_TYPE_STORAGE_BUFFER }
        });
    }
    if (!m_kernel.initialize(rhi, device, get, cache, m_sets, 0, vsm_demand_shaders::Mark, sizeof(vsm_demand_shaders::Mark), error))
    {
        destroy();
        return false;
    }
    m_extent = extent;
    m_parameters = parameters;
    m_needed = needed;
    error.clear();
    return true;
}

bool VsmDemandPass::record(const FrameRecordingContext& frame, const VsmDemandParameters& params, xr_string& error) const
{
    if (!m_kernel ||
        !frame.command_buffer ||
        frame.image_index >= m_sets.size() ||
        frame.extent.width != m_extent.width ||
        frame.extent.height != m_extent.height ||
        !params.axis ||
        params.axis > 65535 ||
        !params.levels ||
        params.levels > 6 ||
        !params.step ||
        params.step > 65535 ||
        params.lod_bias >= params.levels ||
        !std::isfinite(params.near_depth) ||
        !std::isfinite(params.inverse_depth_range) ||
        params.inverse_depth_range < 0.f)
    {
        error = "invalid VSM demand recording request";
        return false;
    }
    const uint64_t pages = uint64_t(params.axis) * params.axis * params.levels;
    if (pages > UINT32_MAX ||
        m_needed[frame.image_index]->size() < pages * 4 ||
        !std::all_of(params.inverse_view_projection, params.inverse_view_projection + 16,
            [](float value)
            {
                return std::isfinite(value);
            }) ||
        !std::all_of(params.light_view, params.light_view + 16,
            [](float value)
            {
                return std::isfinite(value);
            }))
    {
        error = "invalid VSM demand buffers or matrices";
        return false;
    }
    for (uint32_t i = 0; i < params.levels; ++i)
        if (!std::isfinite(params.level[i][0]) || !std::isfinite(params.level[i][1]) || !std::isfinite(params.level[i][2]) || params.level[i][2] <= 0.f)
        {
            error = "invalid VSM clipmap level";
            return false;
        }
    if (!m_parameters[frame.image_index]->write(0, &params, sizeof(params), error))
        return false;
    rhi_commands::clearBuffer(m_fill, frame.command_buffer, m_needed[frame.image_index]->handle(), pages * 4);
    VkMemoryBarrier before{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
    before.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT;
    before.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    rhi_commands::barriers(m_barrier, frame.command_buffer, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
        1, &before, 0, nullptr, 0, nullptr);
    const uint64_t stride = uint64_t(params.step) * 8;
    m_kernel.record(frame.command_buffer, m_sets.binding(frame.image_index), nullptr, static_cast<uint32_t>((m_extent.width + stride - 1) / stride),
        static_cast<uint32_t>((m_extent.height + stride - 1) / stride));
    VkMemoryBarrier after{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
    after.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    after.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
    rhi_commands::barriers(m_barrier, frame.command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &after, 0, nullptr, 0, nullptr);
    error.clear();
    return true;
}

void VsmDemandPass::destroy()
{
    m_kernel.destroy();
    m_device = VK_NULL_HANDLE;
    m_extent = {};
    m_sets.clear();
    m_parameters.clear();
    m_needed.clear();
}
} // namespace xray::render::vulkan
