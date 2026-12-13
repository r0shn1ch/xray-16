#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cmath>
#include <optional>
#include <vector>

namespace xray::render::vulkan
{
// Score each plane once, combining visible level sections at the same elevation.
// A hidden plane can retain a cached image but must never trigger a capture.
struct ReflectionPlane
{
    float height{};
    bool visible{};
};

class ReflectionPlanes
{
    struct Candidate { float height, score; };
    std::vector<Candidate> planes_;
    std::optional<Candidate> hidden_;
    std::optional<float> previous_;

    bool better(const Candidate& a, const Candidate& b) const
    {
        return a.score > b.score || (a.score == b.score && previous_ && a.height == *previous_);
    }

public:
    explicit ReflectionPlanes(std::optional<float> previous) : previous_(previous) {}

    void add(float low, float high, float score, bool visible)
    {
        if (!(high - low < .24f) || !(score > 0.f)) return;
        const Candidate candidate{(low + high) * .5f, score};
        if (!visible)
        {
            if (!hidden_ || better(candidate, *hidden_)) hidden_ = candidate;
            return;
        }
        for (auto& plane : planes_)
            if (plane.height == candidate.height)
            {
                plane.score += score;
                return;
            }
        planes_.push_back(candidate);
    }

    std::optional<ReflectionPlane> select() const
    {
        if (planes_.empty())
        {
            if (hidden_) return ReflectionPlane{hidden_->height, false};
            return std::nullopt;
        }
        auto best = planes_.front();
        for (const auto& plane : planes_)
            if (better(plane, best)) best = plane;
        return ReflectionPlane{best.height, true};
    }
};

inline constexpr float WaterReflectionGuardScale = .82f;

// Reproject through the capture camera. Rotation alone does not change a
// mirror ray at a fixed eye position, provided the old image covers the view.
inline bool water_reflection_covers(const float (&camera)[16], const float (&inverse)[16],
    const float (&eye)[3])
{
    // Match the edge fade and maximum ripple displacement in water.frag.
    constexpr float usable = 1.f - 2.f * (.06f + .006f);
    for (float x : {-1.f, 1.f})
        for (float y : {-1.f, 1.f})
        {
            const float w = x * inverse[3] + y * inverse[7] + inverse[11] + inverse[15];
            float ray[3];
            for (unsigned i = 0; i < 3; ++i)
                ray[i] = x * inverse[i] + y * inverse[i + 4] + inverse[i + 8] + inverse[i + 12] - eye[i] * w;
            const auto project = [&](unsigned i) {
                return camera[i] * ray[0] + camera[i + 4] * ray[1] + camera[i + 8] * ray[2];
            };
            const float depth = project(3);
            if (!(depth > 0.f && std::abs(project(0)) * WaterReflectionGuardScale <= depth * usable &&
                    std::abs(project(1)) * WaterReflectionGuardScale <= depth * usable))
                return false;
        }
    return true;
}

inline bool water_reflection_light_changed(const std::array<float, 12>& previous,
    const std::array<float, 12>& light)
{
    // Bound the lighting delta in the UNORM8 reflection image. Compare to the
    // last capture so that gradual weather changes cannot accumulate unnoticed.
    const float direction = std::hypot(previous[4] - light[4], previous[5] - light[5], previous[6] - light[6]);
    for (unsigned i = 0; i < 3; ++i)
        if (std::abs(previous[i] - light[i]) + std::abs(previous[8+i] - light[8+i]) +
            direction * std::abs(light[8+i]) >= 1.f / 255.f)
            return true;
    return false;
}

inline bool water_reflection_projection(const float (&camera)[16], const float (&inverse)[16],
    float height, float (&projection)[16])
{
    constexpr float guard_scale = WaterReflectionGuardScale;
    // Reflect world coordinates across the plane before applying the camera.
    std::copy_n(camera, 16, projection);
    for (unsigned row = 0; row < 4; ++row)
    {
        projection[4 + row] = -camera[4 + row];
        projection[12 + row] += 2.f * height * camera[4 + row];
    }
    for (unsigned column = 0; column < 16; column += 4)
    {
        projection[column] *= guard_scale;
        projection[column + 1] *= guard_scale;
    }

    // Replace the Vulkan near plane (clip.z >= 0) by the water plane.
    // Scale it by the reflected far corner furthest above the water.
    const float clip_height = height + .014f;
    float maximum = 0.f;
    for (float x : {-1.f / guard_scale, 1.f / guard_scale})
        for (float y : {-1.f / guard_scale, 1.f / guard_scale})
        {
            const float world_y = x * inverse[1] + y * inverse[5] + inverse[9] + inverse[13];
            const float world_w = x * inverse[3] + y * inverse[7] + inverse[11] + inverse[15];
            maximum = (std::max)(maximum, (2.f * height - clip_height) * world_w - world_y);
        }
    if (!std::isfinite(maximum) || maximum <= .0001f)
        return false;
    projection[2] = projection[10] = 0.f;
    projection[6] = 1.f / maximum;
    projection[14] = -clip_height / maximum;
    return true;
}
}
