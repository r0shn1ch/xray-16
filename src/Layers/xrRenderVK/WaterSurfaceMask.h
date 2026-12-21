#pragma once

#include "xrCommon/xr_vector.h"
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace xray::render::vulkan
{
// Keep only the surface positions. The local simulation rasterizes the union
// of their footprints when its world-space window crosses a cell boundary.
class WaterSurfaceMask
{
    struct Point
    {
        float x, y, z;
    };

    struct Triangle
    {
        Point a, b, c;
    };

    xr_vector<Triangle> m_triangles;

public:
    bool empty() const
    {
        return m_triangles.empty();
    }

    void add(const float* a, const float* b, const float* c)
    {
        for (const auto* p : { a, b, c })
            if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2]))
                return;
        m_triangles.push_back({
            { a[0], a[1], a[2] },
            { b[0], b[1], b[2] },
            { c[0], c[1], c[2] }
        });
    }

    void rasterize(xr_vector<uint8_t>& wet, int side, float spacing, float x, float z, float elevation) const
    {
        wet.assign(side * side, 0);
        const auto boundary = [=](float v)
        {
            return int(std::clamp(std::floor(v / spacing), 0.f, float(side)));
        };
        // Same vertical acceptance as local_wave in water.frag.
        constexpr float tolerance = 0.05f;
        for (const auto& [a, b, c] : m_triangles)
        {
            if (std::min({ a.y, b.y, c.y }) >= elevation + tolerance || std::max({ a.y, b.y, c.y }) <= elevation - tolerance)
                continue;
            const int first = boundary(std::min({ a.z, b.z, c.z }) - z);
            const int end = boundary(std::max({ a.z, b.z, c.z }) - z + spacing);
            if (first >= end || std::max({ a.x, b.x, c.x }) < x || std::min({ a.x, b.x, c.x }) >= x + side * spacing)
                continue;
            for (int j = first; j < end; ++j)
            {
                const float row = z + (j + .5f) * spacing;
                Point edges[2];
                int count = 0;
                const auto intersect = [&](Point p, Point q)
                {
                    if ((p.z > row) == (q.z > row))
                        return;
                    if (p.z > q.z)
                        std::swap(p, q);
                    const float t = (row - p.z) / (q.z - p.z);
                    edges[count++] = { p.x + t * (q.x - p.x), p.y + t * (q.y - p.y), row };
                };
                intersect(a, b);
                intersect(b, c);
                intersect(c, a);
                if (count != 2)
                    continue;
                if (edges[0].x > edges[1].x)
                    std::swap(edges[0], edges[1]);
                const auto& left = edges[0];
                const auto& right = edges[1];
                if (!(right.x > left.x))
                    continue;
                const int start = boundary(left.x - x + spacing * .5f);
                const int stop = boundary(right.x - x + spacing * .5f);
                auto* line = wet.data() + j * side;
                if (left.y == right.y)
                {
                    if (std::abs(left.y - elevation) < tolerance)
                        std::fill(line + start, line + stop, uint8_t(1));
                    continue;
                }
                const float slope = (right.y - left.y) / (right.x - left.x);
                for (int i = start; i < stop; ++i)
                    if (std::abs(left.y + (x + (i + .5f) * spacing - left.x) * slope - elevation) < tolerance)
                        line[i] = 1;
            }
        }
    }
};
} // namespace xray::render::vulkan
