#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>
#include <limits>

namespace xray::render::vulkan
{
// Half-open rectangles in the full-resolution depth image, before mip reduction.
struct HiZExclusions
{
    using Rect = std::array<uint32_t, 4>;
    std::vector<Rect> rectangles;
    uint32_t width{}, height{};
    bool unknown{};

    void reset(uint32_t w, uint32_t h)
    {
        rectangles.clear();
        width = w;
        height = h;
        unknown = !w || !h;
    }

    void include(const float* center, float radius, const float* current, const float* previous = nullptr)
    {
        if (unknown)
            return;
        if (!center || !current || !(radius > 0) || !std::isfinite(radius))
        {
            unknown = true;
            return;
        }
        constexpr double infinity = std::numeric_limits<double>::infinity();
        double low[2]{infinity, infinity}, high[2]{-infinity, -infinity};
        for (const float* matrix : {current, previous})
        {
            if (!matrix)
                continue;
            // A box enclosing the sphere bounds the projected footprint when
            // every corner is in front of the eye. Otherwise division is unsafe.
            for (unsigned corner = 0; corner < 8; ++corner)
            {
                double clip[4]{};
                for (unsigned component = 0; component < 4; ++component)
                {
                    clip[component] = matrix[12 + component];
                    for (unsigned axis = 0; axis < 3; ++axis)
                        clip[component] += (double(center[axis]) + ((corner >> axis) & 1 ? radius : -radius)) *
                            matrix[axis * 4 + component];
                    if (!std::isfinite(clip[component]))
                    {
                        unknown = true;
                        return;
                    }
                }
                if (clip[3] <= 0)
                {
                    unknown = true;
                    return;
                }
                for (unsigned axis = 0; axis < 2; ++axis)
                {
                    const double ndc = clip[axis] / clip[3];
                    low[axis] = (std::min)(low[axis], ndc);
                    high[axis] = (std::max)(high[axis], ndc);
                }
            }
        }
        Rect rect{};
        for (unsigned axis = 0; axis < 2; ++axis)
        {
            const double size = axis ? height : width;
            const double first = std::floor((low[axis] + 1) * .5 * size) - 1;
            const double end = std::ceil((high[axis] + 1) * .5 * size) + 1;
            rect[axis] = uint32_t(std::clamp(first, 0., size));
            rect[axis + 2] = uint32_t(std::clamp(end, 0., size));
            if (rect[axis] >= rect[axis + 2])
                return;
        }
        rectangles.push_back(rect);
    }
};
}
