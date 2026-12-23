#pragma once
#include <array>
#include <vulkan/vulkan.h>

namespace xray::render::vulkan
{
struct HeapBudget
{
    VkDeviceSize budget{}, usage{};

    bool known() const
    {
        return budget != 0;
    }

    VkDeviceSize available() const
    {
        return budget > usage ? budget - usage : 0;
    }
};

using MemoryBudget = std::array<HeapBudget, VK_MAX_MEMORY_HEAPS>;

// Driver usage already includes old allocations. Only add the incremental
// bytes needed while the old targets are still alive.
struct MemoryForecast
{
    std::array<VkDeviceSize, VK_MAX_MEMORY_HEAPS> additional{};

    void add(uint32_t heap, VkDeviceSize size, VkDeviceSize alignment)
    {
        if (heap >= additional.size())
            return;
        const auto padding = alignment && size % alignment ? alignment - size % alignment : 0;
        auto& current = additional[heap];
        if (size > UINT64_MAX - padding || current > UINT64_MAX - (size + padding))
            current = UINT64_MAX;
        else
            current += size + padding;
    }

    VkDeviceSize deficit(const MemoryBudget& budget, uint32_t heap) const
    {
        if (heap >= additional.size() || !budget[heap].known())
            return 0;
        const auto available = budget[heap].available();
        return additional[heap] > available ? additional[heap] - available : 0;
    }

    bool fits(const MemoryBudget& budget) const
    {
        for (uint32_t i = 0; i < additional.size(); ++i)
            if (deficit(budget, i))
                return false;
        return true;
    }
};
} // namespace xray::render::vulkan
