#pragma once

#include <algorithm>
#include <cmath>

namespace xray::render::vulkan
{
inline bool water_reflection_projection(const float (&camera)[16], const float (&inverse)[16],
    float height, float (&projection)[16])
{
    constexpr float guard_scale = .82f;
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
            maximum = std::max(maximum, (2.f * height - clip_height) * world_w - world_y);
        }
    if (!std::isfinite(maximum) || maximum <= .0001f)
        return false;
    projection[2] = projection[10] = 0.f;
    projection[6] = 1.f / maximum;
    projection[14] = -clip_height / maximum;
    return true;
}
}
