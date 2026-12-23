#pragma once

#include <algorithm>
#include <cmath>

namespace xray::render::vulkan
{
// The final compositor has one scalar left in its 128-byte push constant block.
// Keep 0/1 for legacy focus, and use the sign for gameplay focus with overrides.
// Two 12-bit integers are exactly representable in a float. Reserve zero
// in the upper half for absent sky, and zero in the lower half for legacy radius.
inline float dof_control(bool gameplay, bool has_kernel, float kernel, float sky_amount = -1.f)
{
    if (!has_kernel && sky_amount < 0.f)
        return gameplay ? 1.f : 0.f;
    const float radius = has_kernel ? 2.f + std::round(kernel * 409.f) : 0.f;
    const float sky = sky_amount >= 0.f ? 1.f + std::round(sky_amount * 4094.f) : 0.f;
    const float code = sky * 4096.f + radius;
    return gameplay ? -code : code;
}

// Evaluate the same smoothstep as the compositor before quantization.
// Quantizing projected depth itself would collapse distant sky and focus.
inline float sky_defocus(float depth, float focus, const float (&range)[3])
{
    const float distance = std::abs(depth - focus);
    const float limit = depth < focus ? range[0] : range[1];
    const float factor = range[2] == 1.f ? distance / std::max(std::abs(limit - focus), 1.e-6f) : (distance / std::max(1.f - focus, 1.e-5f) - .03f) / .67f;
    const float t = std::clamp(factor, 0.f, 1.f);
    return t * t * (3.f - 2.f * t);
}

struct DofFrame
{
    float focus{};
    float range[3]{};
};

// Derive the entire composite state anew. Neither gameplay transitions nor
// reapplying a preset may modify the saved focus, kernel or sky distance.
template <class Project>
DofFrame resolve_dof(float configured_focus, bool override_focus, float near_distance, float focus_distance, float far_distance, bool has_kernel, float kernel,
    bool has_sky, float sky, Project project)
{
    DofFrame result;
    const bool active = override_focus && std::isfinite(focus_distance);
    const bool range = active && std::isfinite(near_distance) && std::isfinite(far_distance) && near_distance < focus_distance && focus_distance < far_distance;
    result.focus = project(active ? focus_distance : configured_focus);
    if (range)
    {
        result.range[0] = project(near_distance);
        result.range[1] = project(far_distance);
        result.range[2] = 1.f;
    }
    const float amount = has_sky ? sky_defocus(project(sky), result.focus, result.range) : -1.f;
    result.range[2] = dof_control(range, has_kernel, kernel, amount);
    return result;
}
} // namespace xray::render::vulkan
