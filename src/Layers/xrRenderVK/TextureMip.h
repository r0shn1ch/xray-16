#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace xray::render::vulkan
{
// Half-open range in source DDS coordinates, independent of the view's LOD 0.
struct MipRange
{
    uint32_t first{}, end{};
};

struct MipChain
{
    uint32_t width{}, height{};
    MipRange resident{};
};

enum class MipRole : uint8_t { Color, Lightmap, Surface, Fixed };

// Conservative clipped screen span of the box enclosing a bounding sphere.
// A near-plane crossing or missing bounds must not reduce texture detail.
inline uint32_t mip_screen_span(const float* center, float radius, const float* mvp,
    uint32_t width, uint32_t height)
{
    if (!center || !mvp || !(radius > 0) || !width || !height) return UINT32_MAX;
    auto interval = [&](unsigned axis, float& lo, float& hi) {
        const float value = mvp[12 + axis] + center[0] * mvp[axis] +
            center[1] * mvp[4 + axis] + center[2] * mvp[8 + axis];
        const float delta = radius * (std::abs(mvp[axis]) + std::abs(mvp[4 + axis]) + std::abs(mvp[8 + axis]));
        lo = value - delta;
        hi = value + delta;
        return std::isfinite(lo) && std::isfinite(hi);
    };
    float near_w, far_w;
    if (!interval(3, near_w, far_w) || near_w <= 0) return UINT32_MAX;
    float span = 0;
    for (unsigned axis = 0; axis < 2; ++axis)
    {
        float low, high;
        if (!interval(axis, low, high)) return UINT32_MAX;
        low = (std::max)(-1.f, low / (low < 0 ? near_w : far_w));
        high = (std::min)(1.f, high / (high > 0 ? near_w : far_w));
        if (high <= low) return 0;
        span = (std::max)(span, (high - low) * .5f * (axis ? height : width));
    }
    return static_cast<uint32_t>(std::ceil(span));
}

struct MipDemand
{
    MipRange quality{}, requested{};
    uint32_t frame{}, pixels{};
    uint8_t roles{};

    void reset(MipRange allowed)
    {
        *this = {};
        quality = requested = allowed;
    }

    void include(const MipChain& chain, uint32_t stamp, uint32_t span, MipRole role)
    {
        if (!span || quality.first >= quality.end) return;
        if (!roles || frame != stamp)
        {
            frame = stamp;
            roles = 0;
            pixels = 0;
            requested = {quality.end - 1, quality.end};
        }
        roles |= uint8_t(1u << unsigned(role));
        pixels = (std::max)(pixels, span);
        // Tiled surface maps can repeat many times within one mesh. Until
        // UV density is known, only reduce single-use color and light maps.
        auto first = quality.first;
        if (role == MipRole::Color || role == MipRole::Lightmap)
        {
            const auto dimension = (std::max)(chain.width, chain.height);
            while (first + 1 < quality.end && first < 31 && (dimension >> (first + 1)) >= span)
                ++first;
        }
        requested.first = (std::min)(requested.first, first);
    }
};
}
