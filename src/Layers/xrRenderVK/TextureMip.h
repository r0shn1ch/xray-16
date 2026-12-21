#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include "xrCommon/xr_string.h"
#include <cctype>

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

enum class MipRole : uint8_t
{
    Color,
    Lightmap,
    Surface,
    Fixed
};

// Conservative clipped screen span of the box enclosing a bounding sphere.
// A near-plane crossing or missing bounds must not reduce texture detail.
inline uint32_t mip_screen_span(const float* center, float radius, const float* mvp, uint32_t width, uint32_t height)
{
    if (!center || !mvp || !(radius > 0) || !width || !height)
        return UINT32_MAX;
    auto interval = [&](unsigned axis, float& lo, float& hi)
    {
        const float value = mvp[12 + axis] + center[0] * mvp[axis] + center[1] * mvp[4 + axis] + center[2] * mvp[8 + axis];
        const float delta = radius * (std::abs(mvp[axis]) + std::abs(mvp[4 + axis]) + std::abs(mvp[8 + axis]));
        lo = value - delta;
        hi = value + delta;
        return std::isfinite(lo) && std::isfinite(hi);
    };
    float near_w, far_w;
    if (!interval(3, near_w, far_w) || near_w <= 0)
        return UINT32_MAX;
    float span = 0;
    for (unsigned axis = 0; axis < 2; ++axis)
    {
        float low, high;
        if (!interval(axis, low, high))
            return UINT32_MAX;
        low = (std::max)(-1.f, low / (low < 0 ? near_w : far_w));
        high = (std::min)(1.f, high / (high > 0 ? near_w : far_w));
        if (high <= low)
            return 0;
        span = (std::max)(span, (high - low) * .5f * (axis ? height : width));
    }
    return static_cast<uint32_t>(std::ceil(span));
}

// Source restrictions are additive to consumer restrictions. The UI can
// bind arbitrary world textures, so names alone cannot determine eligibility.
inline bool fixed_mip_source(xr_string name, bool managed, bool atlas, bool volume, uint32_t layers)
{
    if (!managed || atlas || volume || layers != 1 || name.empty() || name.front() == '$')
        return true;
    for (char& ch : name)
        ch = ch == '\\' ? '/' : char(std::tolower(static_cast<unsigned char>(ch)));
    for (const char* prefix : { "ui/", "fonts/", "font/", "ed/", "effects/", "fx/", "particles/", "shaders/", "sky/", "intro/", "map/", "wpn/wpn_crosshair" })
        if (name.rfind(prefix, 0) == 0)
            return true;
    return name.find("atlas") != xr_string::npos ||
        name.find("lmap") != xr_string::npos ||
        name.rfind("font_", 0) == 0 ||
        name.find("/font_") != xr_string::npos;
}

struct MipDemand
{
    MipRange quality{}, requested{};
    uint32_t frame{}, pixels{}, previous_pixels{};
    // Retain the finest demand across the current and previous sampling
    // windows. An approach is never delayed by the eviction policy.
    static constexpr uint32_t Window = 32;
    uint32_t recent_first{ UINT32_MAX }, prior_first{ UINT32_MAX };
    uint8_t roles{};
    bool pinned{};

    // Keep a pin until eviction, including frames where only a different
    // consumer of the same asset is visible. Cancel a pending downgrade.
    void pin()
    {
        pinned = true;
        requested = quality;
    }

    bool replaceable() const
    {
        return !pinned && quality.end > quality.first + 1;
    }

    void reset(MipRange allowed)
    {
        frame = pixels = previous_pixels = 0;
        recent_first = prior_first = UINT32_MAX;
        roles = 0;
        quality = requested = allowed;
    }

    // Predict the next visible footprint only on consecutive frames. A
    // newly visible or pinned asset still gets its full current request.
    uint32_t prefetch_first(const MipChain& chain) const
    {
        auto first = requested.first;
        if (!previous_pixels || pixels <= previous_pixels)
            return first;
        const uint64_t predicted = uint64_t(pixels) + (pixels - previous_pixels);
        const auto size = (std::max)(chain.width, chain.height);
        while (first > quality.first && first < 32 && (size >> first) < predicted)
            --first;
        return first;
    }

    void include(const MipChain& chain, uint32_t stamp, uint32_t span, MipRole role)
    {
        if (!span || quality.first >= quality.end)
            return;
        if (!roles || frame != stamp)
        {
            if (stamp / Window != frame / Window)
            {
                prior_first = stamp / Window == frame / Window + 1 ? recent_first : UINT32_MAX;
                recent_first = UINT32_MAX;
            }
            previous_pixels = roles && stamp - frame == 1 ? pixels : 0;
            frame = stamp;
            roles = 0;
            pixels = 0;
            requested = { quality.end - 1, quality.end };
        }
        roles |= uint8_t(1u << unsigned(role));
        pixels = (std::max)(pixels, span);
        // Tiled surface maps can repeat many times within one mesh. Until
        // UV density is known, only reduce single-use color and light maps.
        auto first = quality.first;
        if (replaceable() && (role == MipRole::Color || role == MipRole::Lightmap))
        {
            const auto dimension = (std::max)(chain.width, chain.height);
            while (first + 1 < quality.end && first < 31 && (dimension >> (first + 1)) >= span)
                ++first;
        }
        requested.first = (std::min)(requested.first, first);
        recent_first = (std::min)(recent_first, prefetch_first(chain));
    }

    uint32_t trim_first(const MipChain& chain, uint32_t now) const
    {
        const auto live = chain.resident.first;
        if (!replaceable() || !roles || chain.resident.end != quality.end)
            return live;
        // Leave one sharper mip for a returning camera. Offscreen objects
        // keep their last visible footprint until both windows have expired.
        const bool cold = now - frame >= 2 * Window;
        const auto needed = cold ? (std::min)(quality.end - 1, requested.first + 2) : (std::min)(recent_first, prior_first);
        if (needed == UINT32_MAX || needed <= live + 1)
            return live;
        return needed - 1;
    }
};
} // namespace xray::render::vulkan
