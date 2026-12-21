#pragma once

#include "GBufferPassCache.h"
#include "GBufferQueries.h"
#include <algorithm>
#include <array>
#include <cstring>

namespace xray::render::vulkan
{
// Alternate AB and BA to distribute warm-up and clock changes. Both halves
// of each pair must observe the same view and lighting configuration.
struct GBufferTrial
{
    static constexpr unsigned Pairs = 8;
    using Counters = GBufferPassMeasurement::Counters;
    std::array<Counters, Pairs> sampled{}, combined{};
    std::array<float, 16> view{};
    uint64_t workload{};
    unsigned completed{};
    bool second{};

    bool candidate() const
    {
        return bool(completed & 1) != second;
    }

    bool done() const
    {
        return completed == Pairs;
    }

    bool select(uint64_t id, const float* matrix)
    {
        if (workload != id)
        {
            *this = {};
            workload = id;
        }
        if (second && std::memcmp(view.data(), matrix, sizeof(view)) != 0)
            second = false;
        if (!second)
            std::memcpy(view.data(), matrix, sizeof(view));
        return candidate();
    }

    void add(Counters value)
    {
        if (done() || !workload || !value.gpu_ticks || !value.external_bytes)
            return;
        (candidate() ? combined : sampled)[completed] = value;
        if (second)
            ++completed;
        second = !second;
    }

    bool summarize(GBufferPassMeasurement& result) const
    {
        if (!done())
            return false;
        const auto median = [](const auto& values, uint64_t Counters::* field)
        {
            std::array<uint64_t, Pairs> sorted{};
            for (unsigned i = 0; i < Pairs; ++i)
                sorted[i] = values[i].*field;
            std::sort(sorted.begin(), sorted.end());
            const auto low = sorted[Pairs / 2 - 1];
            return low + (sorted[Pairs / 2] - low) / 2;
        };
        result.workload = workload;
        result.sampled = { median(sampled, &Counters::gpu_ticks), median(sampled, &Counters::external_bytes) };
        result.combined = { median(combined, &Counters::gpu_ticks), median(combined, &Counters::external_bytes) };
        unsigned wins{};
        for (unsigned i = 0; i < Pairs; ++i)
            if (combined[i].gpu_ticks < sampled[i].gpu_ticks && combined[i].external_bytes < sampled[i].external_bytes)
                ++wins;
        return wins > Pairs / 2;
    }
};
} // namespace xray::render::vulkan
