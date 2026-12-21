#pragma once

#include "VulkanGameLightingMath.h"
#include "xrCommon/xr_vector.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <optional>

namespace xray::render::vulkan
{
struct HudShadowProjection
{
    using Matrix = std::array<float, 16>;
    using Vec = std::array<float, 3>;
    Matrix world_to_light{}, clip_to_light{};
    uint64_t light_id{};
    float influence{};
    Vec up_axis{};

    // Compare current-frame scores only. The incumbent gets a 10% margin
    // so small intensity variations cannot swap equally bright sources.
    bool preferred_to(const HudShadowProjection& other, std::optional<uint64_t> incumbent) const
    {
        const auto score = [incumbent](const HudShadowProjection& candidate)
        {
            return double(candidate.influence) * (incumbent == candidate.light_id ? 1.1 : 1.0);
        };
        return score(*this) > score(other) || (score(*this) == score(other) && light_id < other.light_id);
    }

    // Solve X * hudMvp = lightVP * world. The same skinned position is
    // consumed on both sides. Input clip coordinates precede Vulkan's Y flip.
    bool map_camera(const Matrix& hud, const Matrix& world)
    {
        double system[4][8]{};
        for (unsigned i = 0; i < 4; ++i)
            for (unsigned j = 0; j < 4; ++j)
            {
                system[i][j] = hud[i * 4 + j];
                for (unsigned k = 0; k < 4; ++k)
                    system[i][4 + j] += double(world[i * 4 + k]) * world_to_light[k * 4 + j];
            }
        for (unsigned i = 0; i < 4; ++i)
        {
            unsigned pivot = i;
            for (unsigned j = i + 1; j < 4; ++j)
                if (std::abs(system[j][i]) > std::abs(system[pivot][i]))
                    pivot = j;
            if (!(std::abs(system[pivot][i]) > 1e-12))
                return false;
            if (pivot != i)
                std::swap(system[pivot], system[i]);
            const double scale = system[i][i];
            for (auto& value : system[i])
                value /= scale;
            for (unsigned j = 0; j < 4; ++j)
            {
                if (i == j)
                    continue;
                const double factor = system[j][i];
                for (unsigned k = 0; k < 8; ++k)
                    system[j][k] -= factor * system[i][k];
            }
        }
        for (unsigned i = 0; i < 4; ++i)
            for (unsigned j = 0; j < 4; ++j)
            {
                const auto value = float(system[i][4 + j]);
                if (!std::isfinite(value))
                    return false;
                clip_to_light[i * 4 + j] = value;
            }
        return true;
    }

    static float dot(const Vec& a, const Vec& b)
    {
        return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    }

    static Vec cross(const Vec& a, const Vec& b)
    {
        return { a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0] };
    }

    // Fit the cone tangent to the receiver sphere. A point light inside
    // that sphere cannot cover it with a single perspective depth map.
    bool fit(const VulkanLightSnapshot& light, const Vec& center, float radius, const Vec* previous_up = nullptr)
    {
        if (!light.active ||
            !light.shadow ||
            light.hemi_only ||
            (light.type != VulkanLightType::Point && light.type != VulkanLightType::Spot) ||
            !(radius > 0.f) ||
            !std::isfinite(light.range))
            return false;
        Vec forward{};
        for (unsigned i = 0; i < 3; ++i)
            forward[i] = center[i] - light.position[i];
        const float distance = std::sqrt(dot(forward, forward));
        if (!(distance > radius && distance < light.range))
            return false;
        for (float& x : forward)
            x /= distance;
        if (light.type == VulkanLightType::Spot)
        {
            const float length = std::sqrt(dot(light.direction, light.direction));
            if (!(length > 0.f && light.cone > 0.f && dot(light.direction, forward) > length * std::cos(light.cone * .5f)))
                return false;
        }
        const float falloff = 1.f - distance / light.range;
        influence = dot(light.color, { .2126f, .7152f, .0722f }) * falloff * falloff / (distance * distance);
        if (!(influence > 0.f) || !std::isfinite(influence))
            return false;
        const Vec reference = std::abs(forward[1]) < .99f ? Vec{ 0, 1, 0 } : Vec{ 1, 0, 0 };
        auto right = cross(reference, forward);
        // Transport the last basis through the vertical direction without
        // snapping between the two fallback reference axes.
        if (previous_up)
        {
            const auto transported = cross(*previous_up, forward);
            if (dot(transported, transported) > 1e-4f)
                right = transported;
        }
        const float length = std::sqrt(dot(right, right));
        for (auto& x : right)
            x /= length;
        const Vec up = up_axis = cross(forward, right);
        const float near_z = distance - radius, far_z = distance + radius;
        const float scale = std::sqrt(near_z * far_z) / radius;
        const float depth = far_z / (2.f * radius);
        for (unsigned i = 0; i < 3; ++i)
        {
            world_to_light[4 * i] = right[i] * scale;
            world_to_light[4 * i + 1] = up[i] * scale;
            world_to_light[4 * i + 2] = forward[i] * depth;
            world_to_light[4 * i + 3] = forward[i];
        }
        world_to_light[12] = -dot(right, light.position) * scale;
        world_to_light[13] = -dot(up, light.position) * scale;
        world_to_light[14] = -(dot(forward, light.position) + near_z) * depth;
        world_to_light[15] = -dot(forward, light.position);
        light_id = light.id;
        return std::all_of(world_to_light.begin(), world_to_light.end(),
            [](float x)
            {
                return std::isfinite(x);
            });
    }
};

struct HudShadowHistory
{
    using Receiver = std::array<const void*, 3>;
    xr_vector<Receiver> receivers;
    std::optional<uint64_t> source;
    HudShadowProjection::Vec up{};

    void observe(size_t index, Receiver receiver)
    {
        if (index == receivers.size())
        {
            source.reset();
            receivers.push_back(receiver);
        }
        else if (receivers[index] != receiver)
        {
            source.reset();
            receivers[index] = receiver;
        }
    }

    void finish(size_t count)
    {
        if (!count || count != receivers.size())
            source.reset();
        receivers.resize(count);
    }
};
} // namespace xray::render::vulkan
