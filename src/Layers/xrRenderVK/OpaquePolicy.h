#pragma once

#include <algorithm>
#include <array>
#include <cstdint>

namespace xray::render::vulkan
{
struct OpaqueCost
{
    double total{}, wait{}, assembly{};
    uint64_t commands{}, largest{};
    uint32_t jobs{};

    void packet(uint64_t size)
    {
        if (!size)
            return;
        ++jobs;
        commands += size;
        largest = (std::max)(largest, size);
    }
};

// CPU costs are measured on this pass, including packet construction and
// joining the workers. Compare alternating samples within a draw-count band.
// Keep separate decisions for small and large views of the same level.
class OpaquePolicy
{
    static constexpr unsigned PAIRS = 5;

    struct Band
    {
        std::array<double, PAIRS> savings{};
        unsigned pairs{}, next{}, until_probe{};
        uint32_t baseline_draws{};
        double baseline{};
        bool parallel{};
    };

    std::array<Band, 32> m_bands{};
    uint64_t m_revision{};
    uint32_t m_previous{};

    static unsigned band(uint32_t draws)
    {
        unsigned index = 0;
        while (draws >>= 1)
            ++index;
        return index;
    }

public:
    uint32_t split() const
    {
        return m_previous / 2;
    }

    bool choose(uint64_t revision, size_t workers)
    {
        if (m_revision != revision)
        {
            *this = {};
            m_revision = revision;
        }
        // Two recordings must at least amortize their begin/end and execute
        // commands, even before accounting for task scheduling.
        if (workers < 2 || m_previous <= 2 * 2 + 1)
            return false;
        const auto& b = m_bands[band(m_previous)];
        if (b.pairs < PAIRS)
            return b.baseline_draws != 0;
        return b.parallel && (b.until_probe || b.baseline_draws);
    }

    void observe(uint32_t draws, bool attempted, bool executed, const OpaqueCost& cost)
    {
        const auto old = m_previous;
        m_previous = draws;
        if (!draws || cost.total <= 0)
            return;
        auto& b = m_bands[band(draws)];
        if (b.pairs == PAIRS)
        {
            if (!b.parallel)
                return;
            if (attempted && !executed)
            {
                b.parallel = false;
                return;
            }
            // Recheck the winning parallel path after warm-up. Measure the
            // next adjacent serial/parallel pair in this same workload band.
            if (band(old) != band(draws))
                return;
            if (b.until_probe)
            {
                if (attempted)
                    --b.until_probe;
                return;
            }
        }
        if (!attempted)
        {
            b.baseline_draws = draws;
            b.baseline = cost.total / draws;
            return;
        }
        if (band(old) != band(draws) || !b.baseline_draws)
            return;
        // Only the work outside the heaviest packet can overlap. Reject
        // cases where even that optimistic saving cannot pay for assembly.
        const double overlap = cost.commands ? double(cost.commands - cost.largest) / cost.commands : 0.;
        const double serial = b.baseline * draws;
        const bool useful = executed && cost.jobs >= 2 && serial * overlap > cost.assembly && cost.wait + cost.assembly < serial;
        b.savings[b.next] = useful ? b.baseline - cost.total / draws : -b.baseline;
        b.next = (b.next + 1) % PAIRS;
        if (b.pairs < PAIRS)
            ++b.pairs;
        b.baseline_draws = 0;
        if (b.pairs == PAIRS)
        {
            auto ordered = b.savings;
            std::sort(ordered.begin(), ordered.end());
            // Require a saving at the lower quartile, tolerating one
            // scheduling outlier without locking in a noisy startup win.
            b.parallel = ordered[PAIRS / 4] > 0;
            b.until_probe = PAIRS * PAIRS;
        }
    }

    bool calibrated() const
    {
        return m_bands[band(m_previous)].pairs == PAIRS;
    }
};
} // namespace xray::render::vulkan
