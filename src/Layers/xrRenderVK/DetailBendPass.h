#pragma once

#include "DetailInstance.h"
#include "xrCommon/xr_string.h"
#include "DetailInteractionField.h"
#include "DetailBendShaders.h"

namespace xray::render::vulkan
{
// Add current and previous field displacement to compacted instance buffers.
// Record after culling on the same queue; each prototype uses a fenced slot.
class DetailBendPass
{
public:
    bool initialize(VkDevice device, PFN_vkGetDeviceProcAddr get, const VkPhysicalDeviceLimits& limits, uint32_t slots, VkPipelineCache cache,
        xr_string& error, nvrhi::IDevice* rhi = nullptr)
    {
        if (!get || limits.maxPushConstantsSize < sizeof(Parameters))
        {
            error = "detail bend compute limits unavailable";
            return false;
        }
        m_barrier = reinterpret_cast<PFN_vkCmdPipelineBarrier>(get(device, "vkCmdPipelineBarrier"));
        m_groups_x = std::min(limits.maxComputeWorkGroupCount[0], 65535u);
        m_groups_y = std::min(limits.maxComputeWorkGroupCount[1], 65535u);
        if (!m_barrier || !m_groups_x || !m_groups_y)
        {
            error = "detail bend compute procedures unavailable";
            return false;
        }
        return m_pass.initialize(device, get, slots,
            {
                { 0,         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER },
                { 1,         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER },
                { 2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER },
                { 3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER }
        },
            sizeof(Parameters), limits.maxStorageBufferRange, limits.maxUniformBufferRange, cache, detail_bend_shaders::Compute,
            sizeof(detail_bend_shaders::Compute), error, {}, rhi);
    }

    void begin(VkCommandBuffer command) const
    {
        VkMemoryBarrier dependency{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
        dependency.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        dependency.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        m_barrier(command, VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &dependency, 0, nullptr, 0, nullptr);
    }

    void end(VkCommandBuffer command) const
    {
        VkMemoryBarrier dependency{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
        dependency.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        dependency.dstAccessMask = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT;
        m_barrier(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_VERTEX_INPUT_BIT, 0, 1, &dependency, 0, nullptr, 0, nullptr);
    }

    // Record independent instance buffers between one begin/end pair.
    // arguments may be null for a CPU-prepared, directly drawn instance list.
    bool record(VkCommandBuffer command, uint32_t slot, const BufferResource& instances, const BufferResource* arguments, uint32_t capacity,
        const DetailInteractionField::Output& field, xr_string& error) const
    {
        const uint64_t groups = (uint64_t(capacity) + 63) / 64;
        const uint32_t x = static_cast<uint32_t>(std::min<uint64_t>(groups, m_groups_x));
        const uint64_t y = x ? (groups - 1) / x + 1 : 0;
        const VkDeviceSize bytes = VkDeviceSize(capacity) * sizeof(DetailInstance);
        if (!command ||
            !m_barrier ||
            !capacity ||
            !y ||
            y > m_groups_y ||
            !instances.handle() ||
            bytes > instances.size() ||
            (arguments && (!arguments->handle() || arguments->size() < sizeof(VkDrawIndexedIndirectCommand))) ||
            !field.view ||
            !field.previous_view ||
            !field.sampler ||
            !field.size ||
            !std::isfinite(field.texel_size) ||
            field.texel_size <= 0.f)
        {
            error = "invalid detail bend inputs";
            return false;
        }
        Parameters constants{};
        std::copy_n(field.origin, 2, constants.origin);
        std::copy_n(field.previous_origin, 2, constants.previous_origin);
        constants.texel_size = field.texel_size;
        constants.size = field.size;
        constants.capacity = capacity;
        constants.indirect = arguments != nullptr;
        constants.previous_valid = field.previous_valid;
        for (unsigned i = 0; i < 2; ++i)
            if (!std::isfinite(constants.origin[i]) || !std::isfinite(constants.previous_origin[i]))
            {
                error = "invalid detail bend window";
                return false;
            }
        const BufferResource& count = arguments ? *arguments : instances;
        return m_pass.record_mixed(command, slot,
            {
                { instances.handle(), 0,                                                    bytes },
                {     count.handle(), 0, arguments ? sizeof(VkDrawIndexedIndirectCommand) : bytes }
        },
            { { field.sampler, field.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
                { field.sampler, field.previous_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL } },
            &constants, x, static_cast<uint32_t>(y), error, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE, 0, StorageComputePass::OutputBarrier::Caller);
    }

private:
    struct Parameters
    {
        float origin[2], previous_origin[2], texel_size;
        uint32_t size, capacity, indirect, previous_valid;
    };

    static_assert(sizeof(Parameters) == 36);
    StorageComputePass m_pass;
    PFN_vkCmdPipelineBarrier m_barrier{};
    uint32_t m_groups_x{}, m_groups_y{};
};
} // namespace xray::render::vulkan
