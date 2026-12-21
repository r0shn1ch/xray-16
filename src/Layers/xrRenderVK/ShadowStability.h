#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include "RenderPolicy.h"

namespace xray::render::vulkan
{
inline float sun_shadow_span(uint32_t quality)
{
    // Spend the available texels on nearby receivers on mobile presets.
    // Default and higher keep the original long-range coverage.
    return render_quality(quality).sun_span;
}

inline float orthographic_shadow_scale(const float (&matrix)[16], uint32_t width, uint32_t height)
{
    if (matrix[3] != 0.f || matrix[7] != 0.f || matrix[11] != 0.f || matrix[15] != 1.f)
        return 0.f;
    const float x = std::hypot(matrix[0], matrix[4], matrix[8]) * float(width);
    const float y = std::hypot(matrix[1], matrix[5], matrix[9]) * float(height);
    return .5f * std::max(x, y);
}

inline float sun_caster_lod(float radius, float shadow_scale)
{
    if (!std::isfinite(radius) || radius <= 0.f || !std::isfinite(shadow_scale) || shadow_scale <= 0.f)
        return 1.f;
    // Choose the silhouette by the caster's size in shadow texels. Moving
    // the eye closer does not make an orthographic shadow more detailed.
    return std::clamp((radius * shadow_scale - 6.f) / 42.f, 0.f, 1.f);
}

inline void stabilize_shadow_projection(float* matrix, uint32_t size, uint32_t depth_levels = 0)
{
    if (!matrix || !size)
        return;
    const double scale = double(size) * .5;
    // Snap the projected world origin; camera motion below one shadow texel
    // must not continuously slide the entire raster over static geometry.
    for (unsigned index = 12; index < 14; ++index)
        if (std::isfinite(matrix[index]))
            matrix[index] = float(std::round(double(matrix[index]) * scale) / scale);
    // Keep the receiver and caster aligned to the same fixed-point depth grid
    // when the camera moves along the light direction.
    if (depth_levels && std::isfinite(matrix[14]))
        matrix[14] = float(std::round(double(matrix[14]) * depth_levels) / depth_levels);
}

// Keep the shadow texel grid stationary near the viewer as the sun moves.
// Snapping the world origin alone magnifies small rotations by the distance
// from the level origin. Transport the phase at the camera, retaining
// whole-texel translation for ordinary camera motion.
class SunShadowGrid
{
public:
    // Keep the raster basis fixed until the solar arc moves a shadow by
    // half a texel at half the map span. Lighting still tracks the live sun.
    std::array<float, 3> raster_direction(std::array<float, 3> direction, uint32_t size)
    {
        const float dx = direction[0] - m_direction[0];
        const float dy = direction[1] - m_direction[1];
        const float dz = direction[2] - m_direction[2];
        if (!size || (dx * dx + dy * dy + dz * dz) * float(size) * float(size) >= 1.f)
            m_direction = direction;
        return m_direction;
    }

    void stabilize(float* matrix, uint32_t size, uint32_t depthLevels, const float (&camera)[3])
    {
        if (!size)
            return;
        const double scale = double(size) * .5;
        for (unsigned axis = 0; axis < 2; ++axis)
        {
            double delta = 0;
            for (unsigned i = 0; i < 3; ++i)
            {
                const float value = matrix[i * 4 + axis];
                delta += (double(m_basis[axis][i]) - value) * camera[i];
                m_basis[axis][i] = value;
            }
            m_phase[axis] = m_size == size ? std::remainder(m_phase[axis] + delta * scale, 1.0) : 0.0;
        }
        m_size = size;
        stabilize_shadow_projection(matrix, size, depthLevels);
        for (unsigned axis = 0; axis < 2; ++axis)
            matrix[12 + axis] = float(matrix[12 + axis] + m_phase[axis] / scale);
    }

private:
    uint32_t m_size{};
    std::array<float, 3> m_direction{};
    float m_basis[2][3]{};
    double m_phase[2]{};
};

inline float rain_shadow_span(float requested_span, float wetness_far, uint32_t size)
{
    const float reciprocal_size = 1.f / float(std::max(size, 64u));
    // Cover the wetness sphere even when a narrow camera reduces the
    // requested span. Allow for the normal offset, texel snapping and taps.
    const float fixed_offset_span = 2.f * (wetness_far + .035f) / (1.f - 4.f * reciprocal_size);
    const float texel_offset_span = 2.f * wetness_far / (1.f - 6.5f * reciprocal_size);
    return std::clamp(std::max({ requested_span, fixed_offset_span, texel_offset_span }), 40.f, 600.f);
}

inline std::array<uint32_t, 4> rain_shadow_raster_bounds(const float (&inverse_camera)[16], const float (&rain)[16], uint32_t size, float far_distance)
{
    const std::array<uint32_t, 4> full{ 0, 0, size, size };
    if (!size || !std::isfinite(far_distance) || far_distance <= 0.f || rain[3] != 0.f || rain[7] != 0.f || rain[11] != 0.f || rain[15] != 1.f)
        return full;

    // Match the eye reconstructed by the wetness shaders.
    const float* eye_clip = inverse_camera + 8;
    if (std::abs(eye_clip[3]) < 1e-6f)
        eye_clip = inverse_camera + 12;
    if (!std::isfinite(eye_clip[3]) || std::abs(eye_clip[3]) < 1e-6f)
        return full;
    const double x = eye_clip[0] / double(eye_clip[3]);
    const double y = eye_clip[1] / double(eye_clip[3]);
    const double z = eye_clip[2] / double(eye_clip[3]);

    // Wetness fades to zero outside the eye-centered sphere. Keep the
    // horizontal normal offset and both bilinear depth taps at its edge.
    const double texture_scale = size * .5;
    const double wetness_texel = 2. / std::max(std::hypot(double(rain[0]), double(rain[1]), double(rain[2])) * size, 1e-4);
    const double radius = far_distance + std::max(.035, 1.25 * wetness_texel) + .05;
    std::array<uint32_t, 4> bounds;
    for (size_t axis = 0; axis < 2; ++axis)
    {
        const double a = rain[axis], b = rain[axis + 4], c = rain[axis + 8];
        const double center = (a * x + b * y + c * z + rain[axis + 12] + 1.) * texture_scale;
        const double reach = std::hypot(a, b, c) * radius * texture_scale + 2.;
        if (!std::isfinite(center) || !std::isfinite(reach))
            return full;
        bounds[axis] = static_cast<uint32_t>(std::clamp(std::floor(center - reach), 0., double(size)));
        bounds[axis + 2] = static_cast<uint32_t>(std::clamp(std::ceil(center + reach), 0., double(size)));
    }
    return bounds;
}

class SunShadowReceivers
{
public:
    SunShadowReceivers(const float* camera, const float (&sun)[16], uint32_t size)
    {
        if (!camera || !size)
            return;
        const std::array<float, 3> direction{ sun[2], sun[6], sun[10] };
        const float direction_length = std::hypot(direction[0], direction[1], direction[2]);
        const float scale = std::min(std::hypot(sun[0], sun[4], sun[8]), std::hypot(sun[1], sun[5], sun[9]));
        if (!std::isfinite(direction_length) || !(direction_length > 0.f) || !std::isfinite(scale) || !(scale > 0.f))
            return;
        // Three texels cover the diagonal footprint of the 4x4 tent filter.
        m_margin = 6.f / (float(size) * scale) + .05f;

        // Use the camera side planes and near plane. Extend the receiver
        // volume upstream so an offscreen caster can still shadow the view.
        struct RayPlane
        {
            std::array<float, 4> plane;
            float slope;
        };

        std::array<RayPlane, 5> camera_planes{};
        const float min_slope = 1e-5f * direction_length;
        for (size_t i = 0; i < camera_planes.size(); ++i)
        {
            const size_t axis = i / 2;
            std::array<float, 4> plane;
            for (size_t component = 0; component < plane.size(); ++component)
            {
                const float* row = camera + component * 4;
                plane[component] = i == 4 ? row[2] : row[3] + (i % 2 ? -row[axis] : row[axis]);
            }
            const float length = std::hypot(plane[0], plane[1], plane[2]);
            if (!(length > 0.f) || !std::isfinite(length) || !std::isfinite(plane[3]))
                continue;
            for (float& component : plane)
                component /= length;
            const float slope = plane[0] * direction[0] + plane[1] * direction[1] + plane[2] * direction[2];
            camera_planes[i] = { plane, slope };
            if (slope < -min_slope || slope == 0.f)
                m_planes[m_count++] = plane;
        }
        for (const auto& exit : camera_planes)
        {
            if (exit.slope >= -min_slope)
                continue;
            for (const auto& entry : camera_planes)
            {
                if (entry.slope <= min_slope)
                    continue;
                // The ray must reach the entering plane before it leaves
                // the exiting plane. Combine their inequalities to remove
                // distance along the ray and obtain a silhouette plane.
                std::array<float, 4> plane;
                for (size_t i = 0; i < plane.size(); ++i)
                    plane[i] = exit.plane[i] * (entry.slope / direction_length) - entry.plane[i] * (exit.slope / direction_length);
                const float length = std::hypot(plane[0], plane[1], plane[2]);
                if (!(length > 1e-5f) || !std::isfinite(length) || !std::isfinite(plane[3]))
                    continue;
                for (float& component : plane)
                    component /= length;
                m_planes[m_count++] = plane;
            }
        }
    }

    // The wetness shader rejects receivers outside an eye-centred sphere.
    // Extrude it upwards along vertical rain rays. A roof above that sphere
    // still blocks rain, but the corners of its enclosing scissor cannot.
    void limit_vertical_rain(const float (&inverse_camera)[16], const float (&rain)[16], uint32_t size, float far_distance, float normal_offset)
    {
        m_rain_radius = 0.f;
        if (!size ||
            !(far_distance > 0.f) ||
            !std::isfinite(normal_offset) ||
            rain[1] != 0.f ||
            rain[4] != 0.f ||
            rain[5] != 0.f ||
            rain[8] != 0.f ||
            rain[2] != 0.f ||
            rain[10] != 0.f ||
            !(rain[6] < 0.f) ||
            rain[3] != 0.f ||
            rain[7] != 0.f ||
            rain[11] != 0.f ||
            rain[15] != 1.f)
            return;
        const float* eye = inverse_camera + (std::abs(inverse_camera[11]) < 1e-6f ? 12 : 8);
        const float scale = std::min(std::abs(rain[0]), std::abs(rain[9]));
        if (!(std::abs(eye[3]) >= 1e-6f) || !(scale > 0.f))
            return;
        for (size_t i = 0; i < 3; ++i)
        {
            m_rain_eye[i] = eye[i] / eye[3];
            if (!std::isfinite(m_rain_eye[i]))
                return;
        }
        // Two texels include the diagonal bilinear footprint and rounding.
        m_rain_radius = far_distance + std::abs(normal_offset) + 4.f / (size * scale) + .05f;
    }

    bool visible(float x, float y, float z, float radius) const
    {
        if (!(radius > 0.f) || !std::isfinite(radius))
            return true;
        if (m_rain_radius > 0.f && outside_rain(x, y, z, 0.f, 0.f, 0.f, m_rain_radius + radius))
            return false;
        for (size_t i = 0; i < m_count; ++i)
        {
            const auto& plane = m_planes[i];
            const float distance = plane[0] * x + plane[1] * y + plane[2] * z + plane[3];
            if (distance < -radius - m_margin)
                return false;
        }
        return true;
    }

    bool visible_box(const std::array<float, 3>& center, const std::array<float, 3>& half_extent) const
    {
        if (m_rain_radius > 0.f && outside_rain(center[0], center[1], center[2], half_extent[0], half_extent[1], half_extent[2], m_rain_radius))
            return false;
        for (size_t i = 0; i < m_count; ++i)
        {
            const auto& p = m_planes[i];
            const float distance = p[0] * center[0] + p[1] * center[1] + p[2] * center[2] + p[3];
            const float radius = std::abs(p[0]) * half_extent[0] + std::abs(p[1]) * half_extent[1] + std::abs(p[2]) * half_extent[2];
            if (distance < -radius - m_margin)
                return false;
        }
        return true;
    }

    // Returns exclusive raster bounds. The caster can be anywhere along its
    // light ray, so maximize each plane inequality over the map depth.
    std::array<uint32_t, 4> raster_bounds(const float (&sun)[16], uint32_t size) const
    {
        const std::array<uint32_t, 4> full{ 0, 0, size, size };
        if (!m_count || sun[3] != 0.f || sun[7] != 0.f || sun[11] != 0.f || sun[15] != 1.f)
            return full;
        using Vector = std::array<double, 3>;
        const Vector x{ sun[0], sun[4], sun[8] }, y{ sun[1], sun[5], sun[9] }, z{ sun[2], sun[6], sun[10] };
        const auto cross = [](const Vector& a, const Vector& b) -> Vector
        {
            return { a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0] };
        };
        const auto dot = [](const auto& a, const auto& b)
        {
            return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        };
        const Vector u = cross(y, z), v = cross(z, x), depth = cross(x, y);
        const double determinant = dot(x, u);
        if (!std::isfinite(determinant) || std::abs(determinant) < 1e-12)
            return full;
        using Point = std::array<double, 2>;
        std::array<Point, 16> polygon{
            { { -1., -1. }, { 1., -1. }, { 1., 1. }, { -1., 1. } }
        };
        size_t vertices = 4;
        for (size_t i = 0; i < m_count; ++i)
        {
            const auto& plane = m_planes[i];
            const double a = dot(plane, u) / determinant, b = dot(plane, v) / determinant;
            const double c = dot(plane, depth) / determinant;
            const double offset = plane[3] + double(m_margin) - a * sun[12] - b * sun[13] - c * sun[14] + std::max(0., c);
            if (!std::isfinite(offset))
                return full;
            const auto distance = [&](const Point& point)
            {
                return a * point[0] + b * point[1] + offset;
            };
            std::array<Point, 16> clipped;
            size_t kept = 0;
            Point previous = polygon[vertices - 1];
            double start = distance(previous);
            for (size_t j = 0; j < vertices; ++j)
            {
                const Point p = polygon[j];
                const double end = distance(p);
                if (kept + 2 > clipped.size())
                    return full;
                if ((start < 0.) != (end < 0.))
                {
                    const double t = start / (start - end);
                    clipped[kept++] = { previous[0] + t * (p[0] - previous[0]), previous[1] + t * (p[1] - previous[1]) };
                }
                if (end >= 0.)
                    clipped[kept++] = p;
                previous = p;
                start = end;
            }
            if (!kept)
                return full;
            std::copy_n(clipped.begin(), kept, polygon.begin());
            vertices = kept;
        }
        Point low = polygon[0], high = polygon[0];
        for (size_t i = 1; i < vertices; ++i)
            for (size_t axis = 0; axis < low.size(); ++axis)
            {
                low[axis] = std::min(low[axis], polygon[i][axis]);
                high[axis] = std::max(high[axis], polygon[i][axis]);
            }
        const auto pixel = [size](double ndc)
        {
            return (ndc * .5 + .5) * size;
        };
        const auto clamp = [size](double coordinate)
        {
            return static_cast<uint32_t>(std::clamp(coordinate, 0., double(size)));
        };
        // Keep the filter margin from the receiver planes plus a raster rounding pixel.
        return { clamp(std::floor(pixel(low[0])) - 1.), clamp(std::floor(pixel(low[1])) - 1.), clamp(std::ceil(pixel(high[0])) + 1.),
            clamp(std::ceil(pixel(high[1])) + 1.) };
    }

    bool visible(const float* world, float x, float y, float z, float radius) const
    {
        if (!(radius > 0.f) || !std::isfinite(radius) || world[3] != 0.f || world[7] != 0.f || world[11] != 0.f || world[15] != 1.f)
            return true;
        for (size_t i = 0; i < m_count; ++i)
        {
            const auto& p = m_planes[i];
            const float nx = p[0] * world[0] + p[1] * world[1] + p[2] * world[2];
            const float ny = p[0] * world[4] + p[1] * world[5] + p[2] * world[6];
            const float nz = p[0] * world[8] + p[1] * world[9] + p[2] * world[10];
            const float distance = nx * x + ny * y + nz * z + p[0] * world[12] + p[1] * world[13] + p[2] * world[14] + p[3];
            // In model space the plane normal's length gives the exact
            // reach of a transformed sphere along the world plane normal.
            const float separation = -distance - m_margin;
            if (separation > 0.f && std::isfinite(separation) && separation > radius * std::sqrt(nx * nx + ny * ny + nz * nz))
                return false;
        }
        return true;
    }

private:
    bool outside_rain(float x, float y, float z, float ex, float ey, float ez, float reach) const
    {
        const float dx = std::max(std::abs(x - m_rain_eye[0]) - ex, 0.f);
        const float dy = std::max(m_rain_eye[1] - y - ey, 0.f);
        const float dz = std::max(std::abs(z - m_rain_eye[2]) - ez, 0.f);
        return dx * dx + dy * dy + dz * dz > reach * reach;
    }

    std::array<float, 3> m_rain_eye{};
    float m_rain_radius{};
    // Five source planes and at most six entry/exit pairs.
    std::array<std::array<float, 4>, 11> m_planes{};
    size_t m_count{};
    float m_margin{};
};
} // namespace xray::render::vulkan
