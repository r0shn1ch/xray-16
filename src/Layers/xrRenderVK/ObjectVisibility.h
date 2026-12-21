#pragma once
#include "xrCommon/xr_unordered_map.h"
#include <array>
#include <cstdint>
#include <cmath>
#include <algorithm>
#include <iterator>

namespace xray::render::vulkan
{
inline constexpr float SKY_DIRECTIONS[26][3] = {
    { -0.26287, 0.52573,  0.80902 },
    {  0.27639, 0.44721,  0.85065 },
    { -0.95106, 0.00000,  0.30902 },
    { -0.95106, 0.00000, -0.30902 },
    {  0.58779, 0.00000, -0.80902 },
    {  0.58779, 0.00000,  0.80902 },

    { -0.00000, 0.00000,  1.00000 },
    {  0.52573, 0.85065,  0.00000 },
    { -0.26287, 0.52573, -0.80902 },
    { -0.42533, 0.85065,  0.30902 },
    {  0.95106, 0.00000,  0.30902 },
    {  0.95106, 0.00000, -0.30902 },

    {  0.00000, 1.00000,  0.00000 },
    { -0.58779, 0.00000,  0.80902 },
    { -0.72361, 0.44721,  0.52573 },
    { -0.72361, 0.44721, -0.52573 },
    { -0.58779, 0.00000, -0.80902 },
    {  0.16246, 0.85065, -0.50000 },

    {  0.89443, 0.44721,  0.00000 },
    { -0.85065, 0.52573, -0.00000 },
    {  0.16246, 0.85065,  0.50000 },
    {  0.68819, 0.52573, -0.50000 },
    {  0.27639, 0.44721, -0.85065 },
    {  0.00000, 0.00000, -1.00000 },

    { -0.42533, 0.85065, -0.30902 },
    {  0.68819, 0.52573,  0.50000 },
};
inline const auto SKY_FACE_WEIGHTS = []
{
    std::array<float, 6> weights{};
    for (const auto& direction : SKY_DIRECTIONS)
        for (unsigned axis = 0; axis < 3; ++axis)
        {
            const float component = direction[axis];
            const bool negative = component < 0.f;
            weights[axis + (negative ? 3 : 0)] += negative ? -component : component;
        }
    return weights;
}();

class ObjectVisibility
{
    struct Entry
    {
        std::array<float, 3> target{};
        uint32_t frame{};
        float value{};
        bool static_result{};
    };

    xr_unordered_map<uint64_t, Entry> m_local;
    std::array<float, 3> m_position{};
    std::array<float, 26> m_sky{};
    uint64_t m_static_revision{};
    uint32_t m_sky_valid{};
    unsigned m_sky_index{};
    bool m_positioned{};

public:
    // Revision zero leaves results uncached for queries against mutable geometry.
    void set_static_revision(uint64_t revision)
    {
        if (m_static_revision == revision)
            return;
        m_static_revision = revision;
        m_sky_valid = 0;
        for (auto& entry : m_local)
            entry.second.static_result = false;
    }

    void position(const std::array<float, 3>& p)
    {
        float distance = 0;
        for (unsigned i = 0; i < 3; ++i)
            distance += (p[i] - m_position[i]) * (p[i] - m_position[i]);
        if (!m_positioned || distance > .01f)
        {
            m_position = p;
            m_positioned = true;
            m_sky_valid = 0;
            for (auto& e : m_local)
                e.second.frame = 0;
        }
    }

    template <class Trace>
    float light(uint64_t id, const std::array<float, 3>& target, uint32_t frame, unsigned& budget, Trace trace, unsigned* reused = nullptr)
    {
        auto& e = m_local[id];
        float moved = 0;
        for (unsigned i = 0; i < 3; ++i)
            moved += std::abs(e.target[i] - target[i]);
        if (budget && (!e.frame || frame - e.frame >= 8 || moved > .1f))
        {
            // Reserve the same work from the shared budget even on a hit.
            --budget;
            if (e.frame && e.static_result && e.target == target)
            {
                if (reused)
                    ++*reused;
            }
            else
            {
                e.value = trace(m_position, target) ? 0.f : 1.f;
                e.static_result = m_static_revision != 0;
            }
            e.frame = frame ? frame : 1;
            e.target = target;
        }
        const float value = e.value;
        if (m_local.size() > 256)
            for (auto it = m_local.begin(); it != m_local.end();)
                if (frame - it->second.frame > 60)
                    it = m_local.erase(it);
                else
                    ++it;
        return value;
    }

    template <class Trace>
    void sky(unsigned& budget, Trace trace, unsigned* reused = nullptr)
    {
        if (!budget)
            return;
        --budget;
        static_assert(std::size(SKY_DIRECTIONS) <= 32);
        const uint32_t direction_bit = uint32_t{ 1 } << m_sky_index;
        if (m_sky_valid & direction_bit)
        {
            if (reused)
                ++*reused;
        }
        else
        {
            std::array<float, 3> end{};
            for (unsigned i = 0; i < 3; ++i)
                end[i] = m_position[i] + SKY_DIRECTIONS[m_sky_index][i] * 50.f;
            m_sky[m_sky_index] = trace(m_position, end) ? 0.f : 1.f;
            if (m_static_revision)
                m_sky_valid |= direction_bit;
        }
        m_sky_index = (m_sky_index + 1) % m_sky.size();
    }

    std::array<float, 6> faces(float scale) const
    {
        std::array<float, 6> result{};
        for (unsigned s = 0; s < m_sky.size(); ++s)
            for (unsigned axis = 0; axis < 3; ++axis)
                result[axis + (SKY_DIRECTIONS[s][axis] < 0 ? 3 : 0)] += std::abs(SKY_DIRECTIONS[s][axis]) * m_sky[s] * scale;
        for (float& f : result)
            f = std::clamp(f, 1.f / 255.f, 1.f);
        return result;
    }
};
} // namespace xray::render::vulkan
