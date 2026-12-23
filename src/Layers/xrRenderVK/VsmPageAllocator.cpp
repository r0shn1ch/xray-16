#include "NvrhiCommands.h"
#include "xrCommon/xr_string.h"
#include "VsmPageAllocator.h"
#include "CommandBarriers.h"
#include "VsmAllocateShaders.h"
#include "xrCommon/xr_vector.h"
#include <algorithm>
#include <limits>

namespace xray::render::vulkan
{
namespace
{
constexpr uint32_t ALLOCATION_PHASES = 4;
}

bool VsmPageAllocator::initialize(VkDevice device, PFN_vkGetDeviceProcAddr get, uint32_t frame_slots, VkDeviceSize max_storage_range, VkPipelineCache cache,
    xr_string& error, nvrhi::IDevice* rhi)
{
    destroy();
    if (!device || !get || frame_slots > UINT32_MAX / ALLOCATION_PHASES)
    {
        error = "VSM page allocator needs a Vulkan device and valid frame slots";
        return false;
    }
    m_fill = reinterpret_cast<PFN_vkCmdFillBuffer>(get(device, "vkCmdFillBuffer"));
    m_barrier = reinterpret_cast<PFN_vkCmdPipelineBarrier>(get(device, "vkCmdPipelineBarrier"));
    if (!m_fill ||
        !m_barrier ||
        !m_pass.initialize(device, get, frame_slots * ALLOCATION_PHASES, 4, 20, max_storage_range, cache, vsm_allocate_shaders::Dynamic,
            sizeof(vsm_allocate_shaders::Dynamic), error, rhi))
    {
        if (error.empty())
            error = "VSM page allocator procedures unavailable";
        destroy();
        return false;
    }
    return true;
}

bool VsmPageAllocator::record(VkCommandBuffer command, uint32_t frame_slot, uint32_t axis, uint32_t levels, uint32_t physical_pages,
    const BufferResource& needed, const BufferResource& table, const BufferResource& pages, const BufferResource& counters, xr_string& error) const
{
    if (!axis || axis > 65535u || !levels || levels > 65535u)
    {
        error = "VSM page allocator dimensions are invalid";
        return false;
    }
    const uint64_t count64 = uint64_t(axis) * axis * levels;
    if (!command ||
        !m_fill ||
        !m_barrier ||
        frame_slot >= UINT32_MAX / ALLOCATION_PHASES ||
        !count64 ||
        count64 > UINT32_MAX ||
        count64 > uint64_t(65535) * 65535 * 64 ||
        !needed.handle() ||
        !table.handle() ||
        !pages.handle() ||
        !counters.handle() ||
        needed.size() < count64 * 4 ||
        table.size() < count64 * 4 ||
        pages.size() < std::max<uint64_t>(1, physical_pages) * 16 ||
        counters.size() < (uint64_t(levels) + 1) * 4)
    {
        error = "VSM page allocator buffer sizes or dimensions are invalid";
        return false;
    }
    const uint32_t count = static_cast<uint32_t>(count64);
    const uint32_t groups = static_cast<uint32_t>((count64 + 63) / 64);
    const uint32_t groups_x = std::min(groups, 65535u);
    uint32_t constants[]{ count, axis, physical_pages, groups_x, 0 };
    rhi_commands::clearBuffer(m_fill, command, counters.handle(), (VkDeviceSize(levels) + 1) * 4);
    VkMemoryBarrier barrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    rhi_commands::barriers(m_barrier, command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
    const xr_vector<VkDescriptorBufferInfo> buffers{
        {   needed.handle(), 0,   needed.size() },
        {    table.handle(), 0,    table.size() },
        {    pages.handle(), 0,    pages.size() },
        { counters.handle(), 0, counters.size() }
    };
    const uint32_t groups_y = (groups + groups_x - 1) / groups_x;
    for (uint32_t phase = 0; phase < ALLOCATION_PHASES; ++phase)
    {
        constants[4] = phase;
        if (!m_pass.record(command, frame_slot * ALLOCATION_PHASES + phase, buffers, constants, groups_x, groups_y, error))
            return false;
    }
    return true;
}

void VsmPageAllocator::destroy()
{
    m_pass.destroy();
    m_fill = nullptr;
    m_barrier = nullptr;
}
} // namespace xray::render::vulkan
