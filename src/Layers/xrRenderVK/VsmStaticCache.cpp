#include "NvrhiCommands.h"
#include "xrCommon/xr_string.h"
#include "VsmStaticCache.h"
#include "CommandBarriers.h"
#include "VsmCacheShaders.h"
#include "xrCommon/xr_vector.h"
#include <algorithm>
#include <limits>

namespace xray::render::vulkan
{
namespace
{
constexpr uint32_t PREPARE_PHASES = 5;
}

bool VsmStaticCache::initialize(VkDevice device, PFN_vkGetDeviceProcAddr get, uint32_t frame_slots, VkDeviceSize max_storage_range, VkPipelineCache cache,
    xr_string& error, nvrhi::IDevice* rhi)
{
    destroy();
    if (!device || !get)
    {
        error = "VSM static cache needs a Vulkan device";
        return false;
    }
    m_fill = reinterpret_cast<PFN_vkCmdFillBuffer>(get(device, "vkCmdFillBuffer"));
    m_barrier = reinterpret_cast<PFN_vkCmdPipelineBarrier>(get(device, "vkCmdPipelineBarrier"));
    if (!m_fill ||
        !m_barrier ||
        frame_slots > UINT32_MAX / PREPARE_PHASES ||
        !m_prepare.initialize(device, get, frame_slots * PREPARE_PHASES, 4, sizeof(VsmStaticCacheParameters), max_storage_range, cache,
            vsm_cache_shaders::Prepare, sizeof(vsm_cache_shaders::Prepare), error, rhi) ||
        !m_publish.initialize(device, get, frame_slots, 4, sizeof(VsmStaticCacheParameters), max_storage_range, cache, vsm_cache_shaders::Publish,
            sizeof(vsm_cache_shaders::Publish), error, rhi))
    {
        if (error.empty())
            error = "VSM static cache procedures unavailable";
        destroy();
        return false;
    }
    return true;
}

bool VsmStaticCache::reset(VkCommandBuffer command, const BufferResource& slots, xr_string& error) const
{
    if (!command || !m_fill || !m_barrier || !slots.handle() || !slots.size() || slots.size() % 16)
    {
        error = "invalid VSM static cache reset";
        return false;
    }
    rhi_commands::clearBuffer(m_fill, command, slots.handle(), slots.size());
    VkMemoryBarrier barrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    rhi_commands::barriers(m_barrier, command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
    error.clear();
    return true;
}

bool VsmStaticCache::prepare(VkCommandBuffer command, uint32_t slot, VsmStaticCacheParameters params, const BufferResource& needed, const BufferResource& table,
    const BufferResource& slots, const BufferResource& work, xr_string& error) const
{
    return record(false, command, slot, params, needed, table, slots, work, error);
}

bool VsmStaticCache::publish(VkCommandBuffer command, uint32_t slot, VsmStaticCacheParameters params, const BufferResource& needed, const BufferResource& table,
    const BufferResource& slots, const BufferResource& work, xr_string& error) const
{
    return record(true, command, slot, params, needed, table, slots, work, error);
}

bool VsmStaticCache::render_and_publish(const VsmAtlas& atlas, const FrameRecordingContext& frame, const VsmPageProjection& projection,
    VsmStaticCacheParameters params, const BufferResource& needed, const BufferResource& table, const BufferResource& slots, const BufferResource& work,
    VsmPageDraw draw, void* user, xr_string& error, VsmPagePrepare prepare) const
{
    if (projection.axis != params.axis || projection.levels != params.levels || atlas.page_count() > UINT32_MAX)
    {
        error = "VSM static page projection does not match its cache";
        return false;
    }
    xr_vector<VsmPageJob> jobs;
    if (!read_vsm_static_jobs(work, params.axis, params.levels, params.budget, static_cast<uint32_t>(atlas.page_count()), jobs, error) ||
        !record_vsm_pages(atlas, frame, projection, jobs, draw, user, error, prepare))
        return false;
    return publish(frame.command_buffer, frame.frame_index, params, needed, table, slots, work, error);
}

bool VsmStaticCache::record(bool publication, VkCommandBuffer command, uint32_t frame_slot, VsmStaticCacheParameters params, const BufferResource& needed,
    const BufferResource& table, const BufferResource& slots, const BufferResource& work, xr_string& error) const
{
    if (!command ||
        !m_fill ||
        !m_barrier ||
        frame_slot >= UINT32_MAX / PREPARE_PHASES ||
        !params.axis ||
        params.axis > 32768 ||
        (params.axis & (params.axis - 1)) ||
        !params.levels ||
        params.levels > 6)
    {
        error = "invalid VSM static cache dimensions";
        return false;
    }
    const uint64_t count = uint64_t(params.axis) * params.axis * params.levels;
    if (count > UINT32_MAX ||
        params.budget > count ||
        !needed.handle() ||
        !table.handle() ||
        !slots.handle() ||
        !work.handle() ||
        needed.size() < count * 4 ||
        table.size() < count * 4 ||
        slots.size() < count * 16 ||
        work.size() < 16 + uint64_t(params.budget) * 16)
    {
        error = "invalid VSM static cache buffers or budget";
        return false;
    }
    for (uint32_t i = 0; i < params.levels; ++i)
        for (unsigned axis = 0; axis < 2; ++axis)
            if (int64_t(params.base[i][axis]) + params.axis - 1 > std::numeric_limits<int32_t>::max())
            {
                error = "VSM static cache page coordinates overflow";
                return false;
            }
    if (!publication)
    {
        rhi_commands::clearBuffer(m_fill, command, work.handle(), 16);
        VkMemoryBarrier barrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        rhi_commands::barriers(m_barrier, command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
    }
    const uint64_t items = publication ? std::max<uint64_t>(1, params.budget) : count;
    const uint32_t groups = static_cast<uint32_t>((items + 63) / 64);
    params.groups_x = std::min(groups, 65535u);
    const xr_vector<VkDescriptorBufferInfo> buffers{
        { needed.handle(), 0, needed.size() },
        {  table.handle(), 0,  table.size() },
        {  slots.handle(), 0,  slots.size() },
        {   work.handle(), 0,   work.size() }
    };
    const uint32_t groups_y = (groups + params.groups_x - 1) / params.groups_x;
    if (publication)
        return m_publish.record(command, frame_slot, buffers, &params, params.groups_x, groups_y, error);
    // Each request class fills missing pages before spending budget on refresh.
    for (uint32_t phase = 0; phase < PREPARE_PHASES; ++phase)
    {
        params.reserved = phase;
        if (!m_prepare.record(command, frame_slot * PREPARE_PHASES + phase, buffers, &params, params.groups_x, groups_y, error))
            return false;
    }
    return true;
}

void VsmStaticCache::destroy()
{
    m_prepare.destroy();
    m_publish.destroy();
    m_fill = nullptr;
    m_barrier = nullptr;
}
} // namespace xray::render::vulkan
