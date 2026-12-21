#pragma once
#include "xrCommon/xr_vector.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>

namespace xray::render::vulkan
{
// Half-open rectangles in the full-resolution depth image, before mip reduction.
struct HiZExclusions
{
    using Rect = std::array<uint32_t, 4>;
    xr_vector<Rect> rectangles;
    uint32_t width{}, height{};
    bool unknown{};

    struct ParticleBucket
    {
        const void* draw;
        uint32_t bucket;
    };

    xr_vector<ParticleBucket> pending_particles;

    // GPU emitters can diverge from their CPU simulation. Only the matching
    // velocity draw covers the actual sprites, including newly spawned children.
    void cover_particle(const void* draw, uint32_t bucket)
    {
        const auto found = std::find_if(pending_particles.begin(), pending_particles.end(),
            [=](const ParticleBucket& entry)
            {
                return entry.draw == draw && entry.bucket == bucket;
            });
        if (found != pending_particles.end())
        {
            *found = pending_particles.back();
            pending_particles.pop_back();
        }
    }

    template <class Vertex>
    void include_billboards(const Vertex* vertices, size_t count, const float* current)
    {
        if (!vertices || !count || count % 4)
        {
            unknown = true;
            return;
        }
        float low[3], high[3];
        for (unsigned axis = 0; axis < 3; ++axis)
            low[axis] = high[axis] = vertices[0].position[axis];
        for (size_t i = 0; i < count; ++i)
            for (unsigned axis = 0; axis < 3; ++axis)
            {
                const float value = vertices[i].position[axis];
                if (!std::isfinite(value))
                {
                    unknown = true;
                    return;
                }
                low[axis] = (std::min)(low[axis], value);
                high[axis] = (std::max)(high[axis], value);
            }
        float center[3], extent = 0;
        for (unsigned axis = 0; axis < 3; ++axis)
        {
            center[axis] = low[axis] * .5f + high[axis] * .5f;
            extent = (std::max)({ extent, center[axis] - low[axis], high[axis] - center[axis] });
        }
        include(center, extent, current);
    }

    void reset(uint32_t w, uint32_t h)
    {
        rectangles.clear();
        pending_particles.clear();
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
        double low[2]{ infinity, infinity }, high[2]{ -infinity, -infinity };
        for (const float* matrix : { current, previous })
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
                        clip[component] += (double(center[axis]) + ((corner >> axis) & 1 ? radius : -radius)) * matrix[axis * 4 + component];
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
} // namespace xray::render::vulkan
