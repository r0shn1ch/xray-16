#pragma once
#include "TrailState.h"
#include "xrCommon/xr_vector.h"
#include "xrCommon/xr_unordered_map.h"

namespace xray::render::vulkan
{
// A projectile owns its ribbon even when the gameplay bullet array is moved.
class TrailManager
{
public:
    void advance(uint32_t frame, float dt)
    {
        if (m_has_frame && frame == m_frame)
            return;
        m_has_frame = true;
        m_frame = frame;
        for (auto it = m_trails.begin(); it != m_trails.end();)
        {
            it->second.state.update(dt, nullptr, 0.f);
            if (!it->second.state.size())
                it = m_trails.erase(it);
            else
                ++it;
        }
    }

    bool observe(uint64_t id, const float* start, const float* end, float half_width, uint32_t frame, float dt, uint32_t color = 0xffffffffu)
    {
        if (!start || !end || !std::isfinite(half_width) || half_width < 0.f)
            return false;
        advance(frame, dt);
        auto found = m_trails.find(id);
        if (found == m_trails.end())
        {
            if (m_trails.size() >= 256)
                return false;
            found = m_trails.emplace(id, Entry{}).first;
            if (!found->second.state.update(0.f, start, half_width))
            {
                m_trails.erase(found);
                return false;
            }
        }
        else if (found->second.last_frame != frame && found->second.last_frame + 1 != frame)
        {
            found->second.state.break_group();
            if (!found->second.state.update(0.f, start, half_width))
                return false;
        }
        found->second.last_frame = frame;
        found->second.color = color;
        return found->second.state.update(0.f, end, half_width);
    }

    xr_vector<TrailState::Group> groups() const
    {
        xr_vector<const Entry*> ordered;
        for (const auto& item : m_trails)
            ordered.push_back(&item.second);
        std::sort(ordered.begin(), ordered.end(),
            [](const Entry* a, const Entry* b)
            {
                return a->last_frame > b->last_frame;
            });
        xr_vector<TrailState::Group> result;
        size_t remaining = TrailState::MAX_POINTS;
        for (const auto* entry : ordered)
            for (auto& group : entry->state.groups())
            {
                if (remaining < 2 || result.size() == 128)
                    return result;
                if (group.points.size() < 2)
                    continue;
                if (group.points.size() > remaining)
                    group.points.resize(remaining);
                group.color = entry->color;
                remaining -= group.points.size();
                result.push_back(std::move(group));
            }
        return result;
    }

    void clear()
    {
        m_trails.clear();
        m_has_frame = false;
    }

private:
    struct Entry
    {
        TrailState state;
        uint32_t last_frame{}, color{ 0xffffffffu };
    };

    xr_unordered_map<uint64_t, Entry> m_trails;
    uint32_t m_frame{};
    bool m_has_frame{};
};
} // namespace xray::render::vulkan
