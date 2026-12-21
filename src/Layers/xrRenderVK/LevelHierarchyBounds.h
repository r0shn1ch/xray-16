#pragma once
#include "LevelModels.h"
#include "xrCommon/xr_vector.h"
#include <array>
#include <algorithm>
#include <cmath>
#include <limits>

namespace xray::render::vulkan
{
using LevelCullSphere = std::array<float, 4>;

struct LevelCullBox
{
    std::array<float, 3> center, half_extent;
};

inline constexpr uint32_t SUN_SHADOW_RANGE_INDICES = 128 * 3;

inline xr_vector<LevelCullBox> sun_shadow_index_bounds(const LevelModel& model)
{
    if (model.indices.size() <= SUN_SHADOW_RANGE_INDICES || model.indices.size() % 3)
        return {};
    xr_vector<LevelCullBox> bounds;
    bounds.reserve(1 + (model.indices.size() - 1) / SUN_SHADOW_RANGE_INDICES);
    for (size_t first = 0; first < model.indices.size(); first += SUN_SHADOW_RANGE_INDICES)
    {
        const auto end = std::min(first + SUN_SHADOW_RANGE_INDICES, model.indices.size());
        const auto infinity = std::numeric_limits<float>::infinity();
        std::array<float, 3> lower{ infinity, infinity, infinity }, upper{ -infinity, -infinity, -infinity };
        for (size_t index = first; index < end; ++index)
        {
            const auto vertex = model.indices[index];
            if (vertex >= model.vertices.size())
                return {};
            for (size_t axis = 0; axis < lower.size(); ++axis)
            {
                const float position = model.vertices[vertex].position[axis];
                if (!std::isfinite(position))
                    return {};
                lower[axis] = std::min(lower[axis], position);
                upper[axis] = std::max(upper[axis], position);
            }
        }
        auto& box = bounds.emplace_back();
        for (size_t axis = 0; axis < lower.size(); ++axis)
        {
            const float center = lower[axis] * .5f + upper[axis] * .5f;
            const float guard = std::max(.001f, std::abs(center) * 1e-6f);
            box.center[axis] = center;
            box.half_extent[axis] = std::max(center - lower[axis], upper[axis] - center) + guard;
        }
    }
    return bounds;
}

template <class Visible>
SlideWindow trim_sun_shadow_indices(SlideWindow window, const xr_vector<LevelCullBox>& bounds, Visible visible)
{
    if (bounds.empty() || !window.index_count || window.offset % 3 || window.index_count % 3)
        return window;
    const uint64_t window_end = uint64_t(window.offset) + window.index_count;
    size_t first = window.offset / SUN_SHADOW_RANGE_INDICES;
    size_t end = static_cast<size_t>(1 + (window_end - 1) / SUN_SHADOW_RANGE_INDICES);
    if (end > bounds.size())
        return window;
    while (first < end && !visible(bounds[first]))
        ++first;
    if (first == end)
        return { window.offset, 0, window.vertex_count };
    // Keep interior gaps so the mesh still uses a single ordered draw range.
    while (end > first + 1 && !visible(bounds[end - 1]))
        --end;
    const auto offset = static_cast<uint32_t>(std::max<uint64_t>(window.offset, uint64_t(first) * SUN_SHADOW_RANGE_INDICES));
    const auto last = std::min(window_end, uint64_t(end) * SUN_SHADOW_RANGE_INDICES);
    return { offset, static_cast<uint32_t>(last - offset), window.vertex_count };
}

inline float wind_expanded_radius(float radius, float extent, float amplitude)
{
    if (!std::isfinite(radius) || radius <= 0.f)
        return radius;
    if (!std::isfinite(extent) || !std::isfinite(amplitude) || extent < 0.f || amplitude < 0.f)
        return std::numeric_limits<float>::infinity();
    return radius + extent * amplitude * 1.00001f;
}

// Largest wind displacement coefficient in each subtree, before multiplying
// by the current wind amplitude. Invalid hierarchies fail open for culling.
inline xr_vector<float> level_hierarchy_wind_extents(const xr_vector<LevelVisual>& visuals, const xr_vector<float>& mesh_extents)
{
    const float unbounded = std::numeric_limits<float>::infinity();
    xr_vector<float> result(visuals.size(), 0.f);
    xr_vector<uint8_t> state(visuals.size());
    const auto visit = [&](const auto& self, size_t index, unsigned depth) -> float
    {
        if (index >= visuals.size() || state[index] == 1 || depth > 512)
            return unbounded;
        if (state[index] == 2)
            return result[index];
        state[index] = 1;
        const auto& node = visuals[index];
        float extent = 0.f;
        if (node.mesh >= 0)
        {
            if (size_t(node.mesh) >= mesh_extents.size() || !std::isfinite(mesh_extents[node.mesh]) || mesh_extents[node.mesh] < 0.f)
                extent = unbounded;
            else
                extent = mesh_extents[node.mesh];
        }
        for (uint32_t child : node.children)
            extent = std::max(extent, self(self, child, depth + 1));
        result[index] = extent;
        state[index] = 2;
        return extent;
    };
    for (size_t i = 0; i < visuals.size(); ++i)
        visit(visit, i, 0);
    return result;
}

inline xr_vector<LevelCullSphere> level_hierarchy_bounds(const xr_vector<LevelVisual>& visuals)
{
    xr_vector<LevelCullSphere> result(visuals.size(), { 0, 0, 0, -1 });
    xr_vector<uint8_t> state(visuals.size());
    const auto valid = [](const LevelCullSphere& s)
    {
        return s[3] > 0 &&
            std::all_of(s.begin(), s.end(),
                [](float f)
                {
                    return std::isfinite(f);
                });
    };
    const auto visit = [&](const auto& self, size_t i, unsigned depth) -> bool
    {
        if (i >= visuals.size() || state[i] == 1 || depth > 512)
            return false;
        if (state[i] == 2)
            return valid(result[i]);
        state[i] = 1;
        const auto& node = visuals[i];
        LevelCullSphere sphere{ node.bounds[6], node.bounds[7], node.bounds[8], node.bounds[9] };
        bool have = false, okay = true;
        // A hierarchy's exported bounds may miss a child. Rebuild from the
        // children, retaining the original bounds only for its own geometry.
        if (node.children.empty() || node.mesh >= 0 || node.type == 6)
        {
            have = valid(sphere);
            okay = have;
        }
        for (uint32_t child : node.children)
        {
            if (!self(self, child, depth + 1))
            {
                okay = false;
                continue;
            }
            const auto& other = result[child];
            if (!have)
            {
                sphere = other;
                have = true;
                continue;
            }
            float delta[3]{ other[0] - sphere[0], other[1] - sphere[1], other[2] - sphere[2] };
            const float distance = std::sqrt(delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]);
            if (distance + other[3] <= sphere[3])
                continue;
            if (distance + sphere[3] <= other[3])
            {
                sphere = other;
                continue;
            }
            const float radius = (distance + sphere[3] + other[3]) * .5f;
            if (distance > 0)
                for (unsigned axis = 0; axis < 3; ++axis)
                    sphere[axis] += delta[axis] * ((radius - sphere[3]) / distance);
            sphere[3] = radius;
        }
        if (okay && have && valid(sphere))
        {
            sphere[3] += std::max(.001f, sphere[3] * 1e-5f); // roundoff guard
            result[i] = sphere;
        }
        state[i] = 2;
        return valid(result[i]);
    };
    for (size_t i = 0; i < visuals.size(); ++i)
        visit(visit, i, 0);
    return result;
}
} // namespace xray::render::vulkan
