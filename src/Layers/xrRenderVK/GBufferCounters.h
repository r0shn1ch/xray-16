#pragma once

#include "xrCommon/xr_vector.h"
#include <vulkan/vulkan.h>
#include <cstring>

namespace xray::render::vulkan
{
// Counter indices are per physical device and queue family. Never infer
// external traffic from cache accesses, bandwidth rates or attachment sizes.
struct GBufferCounters
{
    uint32_t indices[2]{ UINT32_MAX, UINT32_MAX };
    uint32_t timestamp_bits{};

    explicit operator bool() const
    {
        return timestamp_bits && timestamp_bits <= 64 && indices[0] != UINT32_MAX && indices[1] != UINT32_MAX && indices[0] != indices[1];
    }

    VkQueryPoolPerformanceCreateInfoKHR pool_info(uint32_t family) const
    {
        VkQueryPoolPerformanceCreateInfoKHR info{};
        info.sType = VK_STRUCTURE_TYPE_QUERY_POOL_PERFORMANCE_CREATE_INFO_KHR;
        info.queueFamilyIndex = family;
        info.counterIndexCount = 2;
        info.pCounterIndices = indices;
        return info;
    }

    static GBufferCounters probe(VkPhysicalDevice physical, uint32_t family, uint32_t bits, PFN_vkGetPhysicalDeviceFeatures2KHR features,
        PFN_vkEnumeratePhysicalDeviceQueueFamilyPerformanceQueryCountersKHR enumerate, PFN_vkGetPhysicalDeviceQueueFamilyPerformanceQueryPassesKHR passes)
    {
        if (!physical || !bits || bits > 64 || !features || !enumerate || !passes)
            return {};
        VkPhysicalDevicePerformanceQueryFeaturesKHR perf{};
        perf.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PERFORMANCE_QUERY_FEATURES_KHR;
        VkPhysicalDeviceFeatures2 supported{};
        supported.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        supported.pNext = &perf;
        features(physical, &supported);
        if (!perf.performanceCounterQueryPools)
            return {};
        uint32_t count{};
        if (enumerate(physical, family, &count, nullptr, nullptr) != VK_SUCCESS || count < 2)
            return {};
        VkPerformanceCounterKHR counter{};
        counter.sType = VK_STRUCTURE_TYPE_PERFORMANCE_COUNTER_KHR;
        VkPerformanceCounterDescriptionKHR description{};
        description.sType = VK_STRUCTURE_TYPE_PERFORMANCE_COUNTER_DESCRIPTION_KHR;
        xr_vector<VkPerformanceCounterKHR> counters(count, counter);
        xr_vector<VkPerformanceCounterDescriptionKHR> names(count, description);
        if (enumerate(physical, family, &count, counters.data(), names.data()) != VK_SUCCESS)
            return {};
        GBufferCounters result{};
        result.timestamp_bits = bits;
        for (uint32_t i = 0; i < count; ++i)
        {
            if (counters[i].unit != VK_PERFORMANCE_COUNTER_UNIT_BYTES_KHR ||
                counters[i].storage != VK_PERFORMANCE_COUNTER_STORAGE_UINT64_KHR ||
                counters[i].scope != VK_PERFORMANCE_COUNTER_SCOPE_COMMAND_KHR)
                continue;
            if (!std::strcmp(names[i].name, "GPU_MEMORY_BYTE_READ"))
                result.indices[0] = i;
            if (!std::strcmp(names[i].name, "GPU_MEMORY_BYTE_WRITE"))
                result.indices[1] = i;
        }
        if (!result)
            return {};
        const auto info = result.pool_info(family);
        uint32_t required{};
        passes(physical, &info, &required);
        return required == 1 ? result : GBufferCounters{};
    }
};
} // namespace xray::render::vulkan
