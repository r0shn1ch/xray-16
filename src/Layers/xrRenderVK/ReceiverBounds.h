#pragma once

#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <cmath>

namespace xray::render::vulkan
{
// Convex polygon in homogeneous 2D coordinates. Clipping before the divide
// retains polygons crossing the eye plane, including water under the player.
struct ReceiverPolygon
{
    struct Point { float x, y, w; };
    std::array<Point, 24> points;
    unsigned count{4};

    void clip(float a, float b, float c)
    {
        if (!count)
            return;
        const auto distance = [&](Point p) { return a * p.x + b * p.y + c * p.w; };
        std::array<Point, 24> result;
        unsigned written = 0;
        auto last = points[count - 1];
        float d = distance(last);
        for (unsigned i = 0; i < count; ++i)
        {
            const auto next = points[i];
            const float e = distance(next);
            // Keep the larger input polygon on degenerate coordinates or overflow.
            if (!std::isfinite(e) || !std::isfinite(d) || written + 2 > result.size())
                return;
            if ((d < 0.f) != (e < 0.f))
            {
                const float t = d / (d - e);
                result[written++] = {last.x + t * (next.x - last.x), last.y + t * (next.y - last.y),
                    last.w + t * (next.w - last.w)};
            }
            if (e >= 0.f)
                result[written++] = next;
            last = next;
            d = e;
        }
        count = written;
        std::copy_n(result.begin(), count, points.begin());
    }
};

struct ReceiverBounds
{
    float left{1.f}, top{1.f}, right{-1.f}, bottom{-1.f};

    void include(const ReceiverPolygon& polygon)
    {
        for (unsigned i = 0; i < polygon.count; ++i)
        {
            const auto& p = polygon.points[i];
            if (!(p.w > 1e-5f) || !std::isfinite(p.x) || !std::isfinite(p.y))
            {
                *this = {-1.f, -1.f, 1.f, 1.f};
                return;
            }
            const float x = p.x / p.w, y = p.y / p.w;
            left = std::min(left, x);
            right = std::max(right, x);
            top = std::min(top, y);
            bottom = std::max(bottom, y);
        }
    }

    VkRect2D pixels(VkExtent2D extent, int extra) const
    {
        if (right < left || bottom < top)
            return {};
        const auto project = [](float x, uint32_t size) {
            return std::clamp(x * .5f + .5f, 0.f, 1.f) * float(size);
        };
        const int x = std::max(0, int(project(left, extent.width)) - extra);
        const int y = std::max(0, int(project(top, extent.height)) - extra);
        const int end_x = std::min(int(extent.width), int(std::ceil(project(right, extent.width))) + extra);
        const int end_y = std::min(int(extent.height), int(std::ceil(project(bottom, extent.height))) + extra);
        return {{x, y}, {uint32_t(end_x - x), uint32_t(end_y - y)}};
    }

    void include_water(const float (&projection)[16], float height, const float* box)
    {
        // water.frag samples the captured plane even between refreshes.
        // Include all water at this elevation, including areas outside the current view.
        if (height + .25f < box[1] || height - .25f > box[4])
            return;
        ReceiverPolygon quad;
        for (unsigned i = 0; i < 4; ++i)
        {
            const float x = box[i == 1 || i == 2 ? 3 : 0];
            const float z = box[i < 2 ? 2 : 5];
            const auto row = [&](unsigned r) {
                return x * projection[r] + height * projection[r + 4] + z * projection[r + 8] + projection[r + 12];
            };
            quad.points[i] = {row(0), row(1), row(3)};
        }
        // The normal-map ripple shifts each lookup by at most 0.006 UV.
        quad.clip(1, 0, 1.04f);
        quad.clip(-1, 0, 1.04f);
        quad.clip(0, 1, 1.04f);
        quad.clip(0, -1, 1.04f);
        include(quad);
    }
};

// Bound the directions on a point-light face that can reach the camera
// frustum. The padded cube projection has orthogonal rows X,Y,W. A world
// position along (u,v) is L + t * (u X/|X|^2 + v Y/|Y|^2 + W), t <= range.
// Divide each camera side plane by t, then eliminate 1/t between pairs
// of lower and upper bounds. No near/far rejection is needed here.
inline VkRect2D point_shadow_receivers(const float (&camera)[16], const float (&face)[16],
    const float (&light)[4], VkExtent2D size)
{
    const VkRect2D full{{}, size};
    const auto length2 = [&](unsigned i) {
        return face[i] * face[i] + face[i+4] * face[i+4] + face[i+8] * face[i+8];
    };
    const float xx = length2(0), yy = length2(1);
    if (!(xx > .5f && yy > .5f && std::abs(length2(3) - 1.f) < .001f && light[3] > .1f))
        return full;
    ReceiverPolygon polygon;
    polygon.points[0] = {-1, -1, 1};
    polygon.points[1] = {1, -1, 1};
    polygon.points[2] = {1, 1, 1};
    polygon.points[3] = {-1, 1, 1};
    struct Constraint { float a, b, c, d; };
    Constraint planes[4];
    for (unsigned i = 0; i < 4; ++i)
    {
        const auto plane = [&](unsigned col) {
            return camera[col + 3] + (i % 2 ? -1.f : 1.f) * camera[col + i / 2];
        };
        const auto dot = [&](const float* v, unsigned stride) {
            return plane(0) * v[0] + plane(4) * v[stride] + plane(8) * v[2 * stride];
        };
        planes[i] = {dot(face, 4) / xx, dot(face + 1, 4) / yy, dot(face + 3, 4),
            dot(light, 1) + plane(12) + .01f};
        const auto& p = planes[i];
        if (!std::isfinite(p.a + p.b + p.c + p.d))
            return full;
        if (p.d <= 0.f)
            polygon.clip(p.a, p.b, p.c + p.d / light[3] + .001f);
    }
    for (const auto& upper : planes)
        if (upper.d < 0.f)
            for (const auto& lower : planes)
                if (lower.d > 0.f)
                    polygon.clip(lower.d * upper.a - upper.d * lower.a,
                        lower.d * upper.b - upper.d * lower.b,
                        lower.d * upper.c - upper.d * lower.c + .001f * (lower.d - upper.d));
    ReceiverBounds bounds;
    bounds.include(polygon);
    // Keep the entire 4x4 PCF footprint including neighbouring cube faces.
    return bounds.pixels(size, 3);
}
}
