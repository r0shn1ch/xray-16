#pragma once

#include <array>
#include <cmath>
#include <cstdint>

namespace xray::render::vulkan
{
// World-space camera depth avoids dependence on framebuffer size, jitter,
// and the nonlinear depth encoding used by the projection.
struct alignas(16) LightGridDepth
{
    std::array<float, 4> plane{};
    std::array<float, 4> splits{}; // Three interior boundaries, then layer count.

    static LightGridDepth make(const std::array<float, 3>& eye, const std::array<float, 3>& direction, float near_plane, float far_plane)
    {
        const float length = std::sqrt(direction[0] * direction[0] + direction[1] * direction[1] + direction[2] * direction[2]);
        if (!(length > 0 && std::isfinite(length) && near_plane > 0 && far_plane > near_plane && std::isfinite(far_plane)))
            return {};
        LightGridDepth result;
        for (unsigned i = 0; i < 3; ++i)
        {
            result.plane[i] = direction[i] / length;
            result.plane[3] -= eye[i] * result.plane[i];
        }
        if (!std::isfinite(result.plane[3]))
            return {};
        const auto middle = [](float a, float b)
        {
            return float(std::sqrt(double(a) * b));
        };
        const float center = middle(near_plane, far_plane);
        result.splits = { middle(near_plane, center), center, middle(center, far_plane), 4.f };
        if (!(near_plane < result.splits[0] && result.splits[0] < center && center < result.splits[2] && result.splits[2] < far_plane))
            return {};
        return result;
    }

    uint32_t layers() const
    {
        return splits[3] == 4.f ? 4u : 1u;
    }

    bool worthwhile(uint32_t lights, uint64_t planar_bytes, uint32_t max_storage_range, uint64_t avoided, uint64_t pixels) const
    {
        return layers() > 1 && lights > layers() && planar_bytes <= max_storage_range / layers() && avoided > pixels;
    }

    uint32_t layer(float depth) const
    {
        if (layers() == 1)
            return 0;
        return uint32_t(depth >= splits[0]) + uint32_t(depth >= splits[1]) + uint32_t(depth >= splits[2]);
    }
};

static_assert(sizeof(LightGridDepth) == 32);
} // namespace xray::render::vulkan
