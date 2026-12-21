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
        return !traffic_.empty();
    }

    bool initialize(VkDevice device, PFN_vkGetDeviceProcAddr get, uint32_t family, const GBufferCounters& counters, uint32_t slots)
    {
        if (device_ || !device || !get || !counters || !slots || slots > UINT32_MAX / 2)
            return false;
        const auto acquire = reinterpret_cast<PFN_vkAcquireProfilingLockKHR>(get(device, "vkAcquireProfilingLockKHR"));
        release_ = reinterpret_cast<PFN_vkReleaseProfilingLockKHR>(get(device, "vkReleaseProfilingLockKHR"));
        const auto create = reinterpret_cast<PFN_vkCreateQueryPool>(get(device, "vkCreateQueryPool"));
        destroy_ = reinterpret_cast<PFN_vkDestroyQueryPool>(get(device, "vkDestroyQueryPool"));
        reset_ = reinterpret_cast<PFN_vkCmdResetQueryPool>(get(device, "vkCmdResetQueryPool"));
        begin_ = reinterpret_cast<PFN_vkCmdBeginQuery>(get(device, "vkCmdBeginQuery"));
        end_ = reinterpret_cast<PFN_vkCmdEndQuery>(get(device, "vkCmdEndQuery"));
        timestamp_ = reinterpret_cast<PFN_vkCmdWriteTimestamp>(get(device, "vkCmdWriteTimestamp"));
        results_ = reinterpret_cast<PFN_vkGetQueryPoolResults>(get(device, "vkGetQueryPoolResults"));
        if (!acquire || !release_ || !create || !destroy_ || !reset_ || !begin_ || !end_ || !timestamp_ || !results_)
            return false;
        VkAcquireProfilingLockInfoKHR lock{ VK_STRUCTURE_TYPE_ACQUIRE_PROFILING_LOCK_INFO_KHR };
        if (acquire(device, &lock) != VK_SUCCESS)
            return false;
        device_ = device;
        slots_ = slots;
        mask_ = UINT64_MAX >> (64 - counters.timestamp_bits);
        VkQueryPoolCreateInfo info{ VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO };
        info.queryType = VK_QUERY_TYPE_TIMESTAMP;
        info.queryCount = slots * 2;
        VkQueryPool pool{};
        if (create(device, &info, nullptr, &pool) != VK_SUCCESS)
        {
            destroy();
            return false;
        }
        times_ = pool;
        const auto perf = counters.pool_info(family);
        info.pNext = &perf;
        info.queryType = VK_QUERY_TYPE_PERFORMANCE_QUERY_KHR;
        // Some implementations return no performance data at nonzero
        // query indices. Use index zero in independent per-frame pools.
        info.queryCount = 1;
        traffic_.reserve(slots);
        for (uint32_t slot = 0; slot < slots; ++slot)
        {
            if (create(device, &info, nullptr, &pool) != VK_SUCCESS)
            {
                destroy();
                return false;
            }
            traffic_.push_back(pool);
        }
        return true;
    }

    void destroy()
    {
        if (!device_)
            return;
        for (auto pool : traffic_)
            destroy_(device_, pool, nullptr);
        traffic_.clear();
        if (times_)
            destroy_(device_, times_, nullptr);
        release_(device_);
        times_ = VK_NULL_HANDLE;
        device_ = VK_NULL_HANDLE;
        slots_ = 0;
    }

    bool reset(VkCommandBuffer command, uint32_t slot) const
    {
        if (!command || slot >= slots_)
            return false;
        reset_(command, traffic_[slot], 0, 1);
        reset_(command, times_, slot * 2, 2);
        return true;
    }

    bool begin(VkCommandBuffer command, uint32_t slot) const
    {
        if (!command || slot >= slots_)
            return false;
        begin_(command, traffic_[slot], 0, 0);
        timestamp_(command, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, times_, slot * 2);
        return true;
    }

    bool end(VkCommandBuffer command, uint32_t slot) const
    {
        if (!command || slot >= slots_)
            return false;
        timestamp_(command, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, times_, slot * 2 + 1);
        end_(command, traffic_[slot], 0);
        return true;
    }

    // Poll only after the frame fence. Missing results must never stall rendering.
    bool read(uint32_t slot, Result& result) const
    {
        result = {};
        if (slot >= slots_)
            return false;
        VkPerformanceCounterResultKHR bytes[2]{};
        uint64_t ticks[2]{};
        if (results_(device_, traffic_[slot], 0, 1, sizeof(bytes), bytes, sizeof(bytes), 0) != VK_SUCCESS ||
            results_(device_, times_, slot * 2, 2, sizeof(ticks), ticks, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) != VK_SUCCESS ||
            bytes[0].uint64 > UINT64_MAX - bytes[1].uint64)
            return false;
        result = { (ticks[1] - ticks[0]) & mask_, bytes[0].uint64, bytes[1].uint64 };
        return result.ticks && (result.read || result.written);
    }

private:
    VkDevice device_{};
    uint32_t slots_{};
    uint64_t mask_{};
    xr_vector<VkQueryPool> traffic_;
    VkQueryPool times_{};
    PFN_vkReleaseProfilingLockKHR release_{};
    PFN_vkDestroyQueryPool destroy_{};
    PFN_vkCmdResetQueryPool reset_{};
    PFN_vkCmdBeginQuery begin_{};
    PFN_vkCmdEndQuery end_{};
    PFN_vkCmdWriteTimestamp timestamp_{};
    PFN_vkGetQueryPoolResults results_{};
};
} // namespace xray::render::vulkan
