#pragma once

#include "ShadowStability.h"
#include <algorithm>
#include <array>
#include <cmath>

namespace xray::render::vulkan
{
struct DetailShadowCell
{
    std::array<float, 3> center, extent;

    // A detail slot spans two metres. Expand by the largest deformed
    // prototype in this slot, including placement height tolerance.
    static DetailShadowCell bounds(int x, int z, float ground, float height, float reach)
    {
        const float half = (height + .1f) * .5f;
        return {
            { 2.f * x + 1.f, ground + half, 2.f * z + 1.f },
            {   1.f + reach,  half + reach,   1.f + reach }
        };
    }

    bool overlaps(const std::array<float, 4>& sphere) const
    {
        float distance_squared = 0.f;
        for (size_t i = 0; i < 3; ++i)
        {
            const float distance = std::max(0.f, std::abs(center[i] - sphere[i]) - extent[i]);
            distance_squared += distance * distance;
        }
        return distance_squared <= sphere[3] * sphere[3];
    }

    template <class Frustum>
    bool casts_into_face(const std::array<float, 4>& light, const Frustum& face) const
    {
        return overlaps(light) && face.visible_box(center.data(), extent.data());
    }

    bool casts_into(const std::array<float, 4>& range, const SunShadowReceivers* receivers) const
    {
        return overlaps(range) && (!receivers || receivers->visible_box(center, extent));
    }
};
} // namespace xray::render::vulkan
