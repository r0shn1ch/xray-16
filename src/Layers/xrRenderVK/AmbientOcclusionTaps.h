#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace xray::render::vulkan
{
// One std140 ivec4 per direction, containing both rings' pixel offsets.
using AmbientOcclusionTaps = std::array<std::array<int32_t, 4>, 16>;

inline AmbientOcclusionTaps ambient_occlusion_taps(float scale_x, float scale_y)
{
    if (!(scale_x > 0.f && scale_y > 0.f) || !std::isfinite(scale_x) || !std::isfinite(scale_y))
        scale_x = scale_y = 1.f;
    constexpr int directions[][2]{
        {  1,  0 },
        {  0,  1 },
        { -1,  0 },
        {  0, -1 },
        {  1,  1 },
        { -1,  1 },
        { -1, -1 },
        {  1, -1 },
        {  2,  1 },
        { -1,  2 },
        { -2, -1 },
        {  1, -2 },
        {  1,  2 },
        { -2,  1 },
        { -1, -2 },
        {  2, -1 }
    };
    AmbientOcclusionTaps offsets{};
    for (std::size_t i = 0; i < offsets.size(); ++i)
    {
        const int x = directions[i][0], y = directions[i][1];
        const float inverse_length = 1.f / std::sqrt(float(x * x + y * y));
        const float nx = x * inverse_length, ny = y * inverse_length;
        offsets[i] = { int32_t(std::round(nx * 4.f * scale_x)), int32_t(std::round(ny * 4.f * scale_y)), int32_t(std::round(nx * 12.f * scale_x)),
            int32_t(std::round(ny * 12.f * scale_y)) };
    }
    return offsets;
}
} // namespace xray::render::vulkan
