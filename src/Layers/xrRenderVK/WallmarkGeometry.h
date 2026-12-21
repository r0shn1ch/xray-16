#pragma once

#include "xrCommon/xr_vector.h"
#include <array>

namespace xray::render::vulkan
{
struct WallmarkVertex
{
    std::array<float, 3> position{};
    float u{}, v{};
};

// Clip projected geometry to the decal's UV square before it reaches the GPU.
// Interpolation preserves positions on the source face at each clipped edge.
xr_vector<WallmarkVertex> clip_wallmark_triangle(const std::array<WallmarkVertex, 3>& triangle);
} // namespace xray::render::vulkan
