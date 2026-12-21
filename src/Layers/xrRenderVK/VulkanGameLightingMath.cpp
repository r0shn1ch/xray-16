#include "VulkanGameLightingMath.h"
#include "xrCommon/xr_vector.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace xray::render::vulkan
{
namespace
{
float safe_nonnegative(float value)
{
    return std::isfinite(value) ? std::max(value, 0.f) : 0.f;
}

float luminance(const float *color)
{
    return 0.2126f * safe_nonnegative(color[0]) + 0.7152f * safe_nonnegative(color[1]) +
           0.0722f * safe_nonnegative(color[2]);
}

bool finite3(const std::array<float, 3> &value)
{
    return std::isfinite(value[0]) && std::isfinite(value[1]) && std::isfinite(value[2]);
}

double dot3(const std::array<double, 4> &a, const std::array<double, 4> &b)
{
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
} // namespace

std::array<float, 3> spot_shadow_up(const std::array<float, 3>& direction,
    const std::array<float, 3>& right)
{
    // Match the basis used to project the spotlight texture. Changing the
    // shadow axis at a vertical angle rotates the raster grid under the beam.
    const std::array<float, 3> up{direction[1] * right[2] - direction[2] * right[1],
        direction[2] * right[0] - direction[0] * right[2],
        direction[0] * right[1] - direction[1] * right[0]};
    const float length = std::hypot(up[0], up[1], up[2]);
    if (std::isfinite(length) && length > 1e-5f)
        return {up[0] / length, up[1] / length, up[2] / length};

    // The projected right vector is undefined for a missing axis or one
    // parallel to the beam. Choose a world axis with adequate separation.
    return std::abs(direction[1]) < .9f ? std::array{0.f, 1.f, 0.f} : std::array{0.f, 0.f, 1.f};
}

LightScreenProjection::LightScreenProjection(const float (&matrix)[16])
{
    for (size_t row = 0; row < rows_.size(); ++row)
        for (size_t col = 0; col < rows_[row].size(); ++col)
        {
            rows_[row][col] = matrix[col * 4 + row];
            valid_ &= std::isfinite(rows_[row][col]);
        }

    const auto normal_length = [&](size_t base, size_t axis, double sign) {
        std::array<double, 4> normal{};
        for (size_t j = 0; j < 3; ++j)
            normal[j] = rows_[base][j] + sign * rows_[axis][j];
        return std::sqrt(dot3(normal, normal));
    };
    clip_normal_lengths_ = {normal_length(3, 0, 1), normal_length(3, 0, -1),
        normal_length(3, 1, 1), normal_length(3, 1, -1), std::sqrt(dot3(rows_[2], rows_[2])),
        normal_length(3, 2, -1)};
    axis_length_squared_ = {dot3(rows_[0], rows_[0]), dot3(rows_[1], rows_[1]), dot3(rows_[3], rows_[3])};
    axis_dot_w_ = {dot3(rows_[0], rows_[3]), dot3(rows_[1], rows_[3])};
}

LightScreenBounds LightScreenProjection::bounds(
    const std::array<float, 3> &center, float radius, uint32_t width, uint32_t height) const
{
    const LightScreenBounds full{0, 0, width, height};
    if (!width || !height)
        return {};
    if (!valid_ || !finite3(center) || !std::isfinite(radius) || radius < 0.f)
        return full;

    // Pad the sphere for the fragment shader's single-precision world position.
    const double r = double(radius) + 4.0 * std::numeric_limits<float>::epsilon() *
        std::max({1.f, std::abs(center[0]), std::abs(center[1]), std::abs(center[2]), radius});
    const std::array<double, 4> world{center[0], center[1], center[2], 1.0};
    std::array<double, 4> clip{};
    for (size_t i = 0; i < clip.size(); ++i)
        clip[i] = dot3(rows_[i], world) + rows_[i][3];

    const double w = clip[3];
    const std::array<double, 6> distances{w + clip[0], w - clip[0], w + clip[1], w - clip[1],
        clip[2], w - clip[2]};
    for (size_t i = 0; i < distances.size(); ++i)
        if (distances[i] < -r * clip_normal_lengths_[i])
            return {};

    const double r2 = r * r;
    if (w <= r * std::sqrt(axis_length_squared_[2]))
        return full;

    // At an extremum p of clip[axis] / w, the plane clip[axis] - p*w touches the sphere.
    const double denom = w * w - r2 * axis_length_squared_[2];
    const auto projected_range = [&](size_t axis) {
        const double half_b = clip[axis] * w - r2 * axis_dot_w_[axis];
        const double c = clip[axis] * clip[axis] - r2 * axis_length_squared_[axis];
        const double root = std::sqrt(std::max(0.0, half_b * half_b - denom * c));
        return std::array<double, 2>{(half_b - root) / denom, (half_b + root) / denom};
    };
    const auto x = projected_range(0);
    const auto y = projected_range(1);
    if (!std::isfinite(x[0]) || !std::isfinite(x[1]) || !std::isfinite(y[0]) || !std::isfinite(y[1]))
        return full;
    const auto begin = [](double ndc, uint32_t size) {
        const double pixel = std::clamp(.5 * (ndc + 1.0), 0.0, 1.0) * size;
        return uint32_t(std::max(0.0, std::floor(pixel) - 1.0));
    };
    const auto end = [](double ndc, uint32_t size) {
        const double pixel = std::clamp(.5 * (ndc + 1.0), 0.0, 1.0) * size;
        return uint32_t(std::min(double(size), std::ceil(pixel) + 1.0));
    };
    return {begin(x[0], width), begin(-y[1], height), end(x[1], width), end(-y[0], height)};
}

VulkanObjectLighting evaluate_object_lighting(const std::array<float, 3> &position, const float *ambient,
                                              const float *hemi, const float *sun, uint32_t mode,
                                              const xr_vector<VulkanLightSnapshot> &lights,
                                              const std::array<float, 6> *sky_faces, float light_scale,
                                              float light_flow)
{
    const float ambient_light = mode & VulkanTraceHemi ? luminance(hemi) : 0.f;
    const float sun_light = mode & VulkanTraceSun ? 0.2f * luminance(sun) : 0.f;
    const float environment_light = (mode & VulkanTraceHemi ? luminance(ambient) : 0.f) + ambient_light + sun_light;
    float local_light = 0.f;
    constexpr std::array<std::array<float, 3>, 6> face_directions{{{{1.f, 0.f, 0.f}},
                                                                   {{0.f, 1.f, 0.f}},
                                                                   {{0.f, 0.f, 1.f}},
                                                                   {{-1.f, 0.f, 0.f}},
                                                                   {{0.f, -1.f, 0.f}},
                                                                   {{0.f, 0.f, -1.f}}}};
    VulkanObjectLighting result;
    // The shader consumes visibility, then applies the weather's RGB hemi.
    // Feeding radiance here multiplies the sky intensity a second time. Until
    // sky ray tracing is implemented, keep the same neutral 0.5 visibility as
    // an untraced desktop ROS, independent of weather color/intensity.
    result.hemi_cube.fill(mode & VulkanTraceHemi ? .5f : 0.f);
    if (sky_faces && (mode & VulkanTraceHemi))
        result.hemi_cube = *sky_faces;
    if ((mode & VulkanTraceLights) && finite3(position))
    {
        for (const VulkanLightSnapshot &light : lights)
        {
            if (!light.active || light.type == VulkanLightType::Direct || !std::isfinite(light.range) ||
                light.range <= 1e-5f || !finite3(light.position))
                continue;
            float to_light[3]{light.position[0] - position[0], light.position[1] - position[1],
                              light.position[2] - position[2]};
            const float distance_squared =
                to_light[0] * to_light[0] + to_light[1] * to_light[1] + to_light[2] * to_light[2];
            if (!std::isfinite(distance_squared) || distance_squared >= light.range * light.range)
                continue;
            const float distance = std::sqrt(distance_squared);
            const float inverse_distance = distance > 1e-6f ? 1.f / distance : 0.f;
            for (float &component : to_light)
                component *= inverse_distance;
            const float normalized_distance = distance / light.range;
            float attenuation = 1.f - normalized_distance * normalized_distance;
            if (light.hemi_only)
            {
                const auto &a = light.attenuation;
                const float denominator = a[0] + a[1] * distance + a[2] * distance_squared;
                if (!std::isfinite(denominator) || denominator <= 1e-6f)
                    continue;
                attenuation = std::max(1.f / denominator - distance * a[3], 0.f);
                if (!std::isfinite(attenuation))
                    continue;
            }
            if (light.type == VulkanLightType::Spot)
            {
                if (!finite3(light.direction))
                    continue;
                const float direction_dot = -(light.direction[0] * to_light[0] + light.direction[1] * to_light[1] +
                                              light.direction[2] * to_light[2]);
                const float cutoff = std::cos(std::clamp(light.cone, 0.f, 2.f) * 0.5f);
                if (!std::isfinite(direction_dot) || direction_dot <= cutoff)
                    continue;
                attenuation *= std::clamp((direction_dot - cutoff) / std::max(1.f - cutoff, 1e-4f), 0.f, 1.f);
            }
            const float local_energy =
                luminance(light.color.data()) * attenuation * std::clamp(light.visibility, 0.f, 1.f);
            local_light += local_energy;
            // LightTrack.cpp defaults: ps_r2_dhemi_light_scale=.2,
            // ps_r2_dhemi_light_flow=.1. Keep gameplay luminocity separate.
            const float energy = local_energy * light_scale * (light.hemi_only ? 1.f : 2.f);
            for (size_t face = 0; face < face_directions.size(); ++face)
            {
                const auto &normal = face_directions[face];
                const float dot = normal[0] * to_light[0] + normal[1] * to_light[1] + normal[2] * to_light[2];
                const float facing = (1.f - light_flow) * std::max(0.f, dot) + light_flow * std::max(0.f, -dot);
                result.hemi_cube[face] += energy * facing;
            }
        }
    }

    result.hemi_luminocity = std::clamp(ambient_light + local_light, 0.f, 1.f);
    result.luminocity = std::clamp(environment_light + local_light, 0.f, 1.f);
    for (float &value : result.hemi_cube)
        value = std::clamp(value, 0.f, 1.f);
    return result;
}
} // namespace xray::render::vulkan
