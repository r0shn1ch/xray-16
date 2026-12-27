#pragma once

#include "GBufferCounters.h"
#include "xrCommon/xr_vector.h"

namespace xray::render::vulkan
{
// Each slot is reset in a separate submission before the measured command
// buffer. Hold the profiling lock until all measured buffers are retired.
class GBufferQueries
{
public:
    struct Result
    {
        uint64_t ticks{}, read{}, written{};
    };

    GBufferQueries() = default;
    GBufferQueries(const GBufferQueries&) = delete;
    GBufferQueries& operator=(const GBufferQueries&) = delete;

    ~GBufferQueries()
    {
        destroy();
    }

    explicit operator bool() const
    {
        return !m_traffic.empty();
    }

    bool initialize(VkDevice device, PFN_vkGetDeviceProcAddr get, uint32_t family, const GBufferCounters& counters, uint32_t slots)
    {
        if (m_device || !device || !get || !counters || !slots || slots > UINT32_MAX / 2)
            return false;
        const auto acquire = reinterpret_cast<PFN_vkAcquireProfilingLockKHR>(get(device, "vkAcquireProfilingLockKHR"));
        m_release = reinterpret_cast<PFN_vkReleaseProfilingLockKHR>(get(device, "vkReleaseProfilingLockKHR"));
        const auto create = reinterpret_cast<PFN_vkCreateQueryPool>(get(device, "vkCreateQueryPool"));
        m_destroy = reinterpret_cast<PFN_vkDestroyQueryPool>(get(device, "vkDestroyQueryPool"));
        m_reset = reinterpret_cast<PFN_vkCmdResetQueryPool>(get(device, "vkCmdResetQueryPool"));
        m_begin = reinterpret_cast<PFN_vkCmdBeginQuery>(get(device, "vkCmdBeginQuery"));
        m_end = reinterpret_cast<PFN_vkCmdEndQuery>(get(device, "vkCmdEndQuery"));
        m_timestamp = reinterpret_cast<PFN_vkCmdWriteTimestamp>(get(device, "vkCmdWriteTimestamp"));
        m_results = reinterpret_cast<PFN_vkGetQueryPoolResults>(get(device, "vkGetQueryPoolResults"));
        if (!acquire || !m_release || !create || !m_destroy || !m_reset || !m_begin || !m_end || !m_timestamp || !m_results)
            return false;
        VkAcquireProfilingLockInfoKHR lock{};
        lock.sType = VK_STRUCTURE_TYPE_ACQUIRE_PROFILING_LOCK_INFO_KHR;
        if (acquire(device, &lock) != VK_SUCCESS)
            return false;
        m_device = device;
        m_slots = slots;
        m_mask = UINT64_MAX >> (64 - counters.timestamp_bits);
        VkQueryPoolCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        info.queryType = VK_QUERY_TYPE_TIMESTAMP;
        info.queryCount = slots * 2;
        VkQueryPool pool{};
        if (create(device, &info, nullptr, &pool) != VK_SUCCESS)
        {
            destroy();
            return false;
        }
        m_times = pool;
        const auto perf = counters.pool_info(family);
        info.pNext = &perf;
        info.queryType = VK_QUERY_TYPE_PERFORMANCE_QUERY_KHR;
        // Some implementations return no performance data at nonzero
        // query indices. Use index zero in independent per-frame pools.
        info.queryCount = 1;
        m_traffic.reserve(slots);
        for (uint32_t slot = 0; slot < slots; ++slot)
        {
            if (create(device, &info, nullptr, &pool) != VK_SUCCESS)
            {
                destroy();
                return false;
            }
            m_traffic.push_back(pool);
        }
        return true;
    }

    void destroy()
    {
        if (!m_device)
            return;
        for (auto pool : m_traffic)
            m_destroy(m_device, pool, nullptr);
        m_traffic.clear();
        if (m_times)
            m_destroy(m_device, m_times, nullptr);
        m_release(m_device);
        m_times = VK_NULL_HANDLE;
        m_device = VK_NULL_HANDLE;
        m_slots = 0;
    }

    bool reset(VkCommandBuffer command, uint32_t slot) const
    {
        if (!command || slot >= m_slots)
            return false;
        m_reset(command, m_traffic[slot], 0, 1);
        m_reset(command, m_times, slot * 2, 2);
        return true;
    }

    bool begin(VkCommandBuffer command, uint32_t slot) const
    {
        if (!command || slot >= m_slots)
            return false;
        m_begin(command, m_traffic[slot], 0, 0);
        m_timestamp(command, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, m_times, slot * 2);
        return true;
    }

    bool end(VkCommandBuffer command, uint32_t slot) const
    {
        if (!command || slot >= m_slots)
            return false;
        m_timestamp(command, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, m_times, slot * 2 + 1);
        m_end(command, m_traffic[slot], 0);
        return true;
    }

    // Poll only after the frame fence. Missing results must never stall rendering.
    bool read(uint32_t slot, Result& result) const
    {
        result = {};
        if (slot >= m_slots)
            return false;
        VkPerformanceCounterResultKHR bytes[2]{};
        uint64_t ticks[2]{};
        if (m_results(m_device, m_traffic[slot], 0, 1, sizeof(bytes), bytes, sizeof(bytes), 0) != VK_SUCCESS ||
            m_results(m_device, m_times, slot * 2, 2, sizeof(ticks), ticks, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) != VK_SUCCESS ||
            bytes[0].uint64 > UINT64_MAX - bytes[1].uint64)
            return false;
        result = { (ticks[1] - ticks[0]) & m_mask, bytes[0].uint64, bytes[1].uint64 };
        return result.ticks && (result.read || result.written);
    }

private:
    VkDevice m_device{};
    uint32_t m_slots{};
    uint64_t m_mask{};
    xr_vector<VkQueryPool> m_traffic;
    VkQueryPool m_times{};
    PFN_vkReleaseProfilingLockKHR m_release{};
    PFN_vkDestroyQueryPool m_destroy{};
    PFN_vkCmdResetQueryPool m_reset{};
    PFN_vkCmdBeginQuery m_begin{};
    PFN_vkCmdEndQuery m_end{};
    PFN_vkCmdWriteTimestamp m_timestamp{};
    PFN_vkGetQueryPoolResults m_results{};
};
} // namespace xray::render::vulkan
