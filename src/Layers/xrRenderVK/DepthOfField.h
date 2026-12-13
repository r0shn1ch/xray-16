#pragma once

#include <cmath>

namespace xray::render::vulkan
{
// The final compositor has one scalar left in its 128-byte push constant block.
// Keep 0/1 for legacy focus, and use the sign for gameplay focus with overrides.
inline float dof_control(bool gameplay, bool has_kernel, float kernel)
{
    if (!has_kernel) return gameplay ? 1.f : 0.f;
    const float code = 2.f + std::round(kernel * 409.f);
    return gameplay ? -code : code;
}
}
