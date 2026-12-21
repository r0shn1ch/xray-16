#include "src/Layers/xrRenderVK/VulkanGameLightingMath.h"
#include "xrCommon/xr_string.h"
#include "src/Layers/xrRenderVK/LevelLights.h"
#include "xrCommon/xr_vector.h"

#include <cassert>
#include <cmath>
#include <limits>

using namespace xray::render::vulkan;

namespace
{
void check_light_screen_bounds()
{
    constexpr uint32_t width = 2400, height = 1080;
    constexpr float diagonal = .70710678f;
    constexpr float rotated[16] = { diagonal, 0, diagonal * 1.01f, diagonal, 0, 1.7f, 0, 0, -diagonal, 0, diagonal * 1.01f, diagonal, 0, 0, -.1f, 0 };
    const LightScreenProjection projection(rotated);
    // At this yaw the enclosing cube crosses w=0. The sphere in the upper
    // right still has a finite projection and must keep the Y flip.
    const auto near_bounds = projection.bounds({ 1.8f, .9f, .7f }, 1.3f, width, height);
    assert(near_bounds.left < near_bounds.right && near_bounds.top == 0 && near_bounds.bottom < height);
    assert(projection.bounds({ -12.f, 0, -12.f }, 1.f, width, height).right == 0);
    assert(projection.bounds({ 22.f, 0, -2.f }, 1.f, width, height).right == 0);
    const auto crossing = projection.bounds({ .1f, 0, .1f }, 1.f, width, height);
    assert(crossing.left == 0 && crossing.top == 0 && crossing.right == width && crossing.bottom == height);

    constexpr float orthographic[16] = { .2f, 0, 0, 0, 0, .4f, 0, 0, 0, 0, .01f, 0, .1f, -.3f, 0, 1 };
    const std::array<std::array<float, 3>, 6> centers{
        { { 1.8f, .9f, .7f }, { .1f, 0, .1f }, { 8.f, -1.2f, 4.f }, { 2.f, -1.f, 9.f }, { -1.2f, 2.2f, 3.4f }, { 40, 35, 40 } }
    };
    const auto check_projected_points = [&](const float (&matrix)[16])
    {
        const LightScreenProjection screen(matrix);
        for (const auto& center : centers)
        {
            constexpr float radius = 1.3f;
            const auto bounds = screen.bounds(center, radius, width, height);
            assert(bounds.left <= bounds.right && bounds.right <= width);
            assert(bounds.top <= bounds.bottom && bounds.bottom <= height);
            size_t visible = 0;
            for (int latitude = -24; latitude <= 24; ++latitude)
                for (int longitude = 0; longitude < 128; ++longitude)
                {
                    constexpr double pi = 3.141592653589793;
                    const double v = latitude * pi / 48, u = longitude * pi / 64;
                    const std::array<double, 3> point{ center[0] + radius * std::cos(v) * std::cos(u), center[1] + radius * std::sin(v),
                        center[2] + radius * std::cos(v) * std::sin(u) };
                    double clip[4];
                    for (size_t i = 0; i < 4; ++i)
                        clip[i] = point[0] * matrix[i] + point[1] * matrix[4 + i] + point[2] * matrix[8 + i] + matrix[12 + i];
                    const double w = clip[3];
                    if (w <= 0 || std::abs(clip[0]) >= w || std::abs(clip[1]) >= w || clip[2] < 0 || clip[2] > w)
                        continue;
                    ++visible;
                    const double x = .5 * (1.0 + clip[0] / w) * width, y = .5 * (1.0 - clip[1] / w) * height;
                    assert(x >= bounds.left && x < bounds.right && y >= bounds.top && y < bounds.bottom);
                }
            if (center == centers.front())
                assert(visible > 100);
        }
    };
    check_projected_points(rotated);
    check_projected_points(orthographic);
}
} // namespace

int main()
{
    // Crossing the previous vertical cutoff should preserve the authored roll.
    const auto before = spot_shadow_up({ 0.f, -.9499f, .31255f }, { 1.f, 0.f, 0.f });
    const auto after = spot_shadow_up({ 0.f, -.9501f, .31195f }, { 1.f, 0.f, 0.f });
    assert(before[1] * after[1] + before[2] * after[2] > .9999f);
    const auto vertical = spot_shadow_up({ 0.f, -1.f, 0.f }, { 1.f, 0.f, 0.f });
    assert((vertical == std::array{ 0.f, 0.f, 1.f }));
    const auto degenerate = spot_shadow_up({ 0.f, -1.f, 0.f }, { 0.f, -1.f, 0.f });
    assert(degenerate == vertical);

    check_light_screen_bounds();
    xr_vector<uint8_t> flight(108), baked(104);
    const auto integer = [](auto& b, size_t at, uint32_t v)
    {
        for (unsigned i = 0; i < 4; ++i)
            b[at + i] = uint8_t(v >> (8 * i));
    };
    const auto real = [&](auto& b, size_t at, float value)
    {
        uint32_t bits;
        std::memcpy(&bits, &value, 4);
        integer(b, at, bits);
    };
    integer(flight, 4, 1);
    real(flight, 8, .5f);
    real(flight, 12, .4f);
    real(flight, 16, .3f);
    real(flight, 56, 10);
    real(flight, 80, 20);
    xr_vector<VulkanLightSnapshot> decoded;
    xr_string error;
    assert(decode_level_lights({ flight.data(), flight.size() }, false, decoded, error));
    assert(decoded.size() == 1 && decoded[0].active && decoded[0].position[0] == 10 && decoded[0].range == 20 && decoded[0].color[1] == .4f);
    xr_vector<VulkanLightSnapshot> runtime(1), scene;
    runtime[0].id = 17;
    runtime[0].shadow = true;
    collect_scene_lights(scene, runtime, decoded, false);
    assert(scene.size() == 1 && scene[0].id == 17 && scene[0].shadow);
    collect_scene_lights(scene, runtime, decoded, true);
    assert(scene.size() == 2 && scene[1].id == decoded[0].id);
    collect_scene_lights(scene, runtime, decoded, false);
    assert(scene.size() == 1);
    assert(!decode_level_lights({ flight.data(), flight.size() - 1 }, false, decoded, error) && decoded.size() == 1);
    real(flight, 8, std::numeric_limits<float>::quiet_NaN());
    assert(!decode_level_lights({ flight.data(), flight.size() }, false, decoded, error) && decoded[0].color[0] == .5f);
    integer(flight, 4, 3); // Directional sun remains controlled by weather.
    assert(decode_level_lights({ flight.data(), flight.size() }, false, decoded, error) && decoded.empty());
    integer(baked, 0, 1);
    for (unsigned i = 0; i < 3; ++i)
        real(baked, 4 + i * 4, 1);
    real(baked, 24, 5);
    real(baked, 40, 10);
    real(baked, 48, .01f);
    real(baked, 52, 2);
    real(baked, 56, .1f);
    assert(decode_level_lights({ baked.data(), baked.size() }, true, decoded, error));
    assert(decoded.size() == 1 && decoded[0].hemi_only && decoded[0].position[2] == 5);
    VulkanHemiLightGrid grid;
    xr_vector<VulkanLightSnapshot> many = decoded;
    for (unsigned i = 0; i < 1000; ++i)
    {
        auto light = decoded[0];
        light.position = { float(i + 10) * 64, 0, 0 };
        many.push_back(light);
    }
    grid.reset(std::move(many));
    xr_vector<VulkanLightSnapshot> nearby;
    grid.append({ 0, 0, 0 }, nearby);
    assert(nearby.size() == 1);
    nearby.clear();
    grid.append({ 0, 100, 0 }, nearby);
    assert(nearby.empty());
    nearby.clear();
    grid.append({ -1, 0, 0 }, nearby);
    assert(nearby.size() == 1);
    grid.reset();
    nearby.clear();
    grid.append({ 0, 0, 0 }, nearby);
    assert(nearby.empty());
    auto scene_sources = decoded;
    scene_sources[0].id = 81;
    assert(grid.refresh(scene_sources));
    scene_sources[0].color[0] = .25f;
    scene_sources[0].direction = { 0.f, 1.f, 0.f };
    assert(!grid.refresh(scene_sources));
    grid.append({ 0, 0, 0 }, nearby);
    assert(nearby.size() == 1 && nearby[0].color[0] == .25f && nearby[0].direction[1] == 1.f);
    scene_sources[0].position[1] = 20.f;
    assert(!grid.refresh(scene_sources));
    nearby.clear();
    grid.append({ 0, 0, 0 }, nearby);
    assert(nearby.empty());
    grid.append({ 0, 20.f, 0 }, nearby);
    assert(nearby.size() == 1 && nearby[0].position[1] == 20.f);
    scene_sources[0].position = { 60.f, 0.f, 0.f };
    assert(grid.refresh(scene_sources));
    nearby.clear();
    grid.append({ 0, 0, 0 }, nearby);
    assert(nearby.empty());
    grid.append({ 60.f, 0.f, 0.f }, nearby);
    assert(nearby.size() == 1 && nearby[0].id == 81);
    assert(grid.refresh(scene_sources, 81));
    nearby.clear();
    grid.append({ 60.f, 0.f, 0.f }, nearby);
    assert(nearby.empty() && grid.size() == 0);
    const float ambient[]{ 0.1f, 0.1f, 0.1f };
    const float hemi[]{ 0.2f, 0.2f, 0.2f };
    const float sun[]{ 0.5f, 0.5f, 0.5f };
    const std::array<float, 3> origin{ 0.f, 0.f, 0.f };
    const auto from_baked = evaluate_object_lighting(origin, ambient, hemi, sun, VulkanTraceAll, decoded);
    assert(std::abs(from_baked.hemi_cube[2] - .563f) < 1e-5f);
    assert(std::abs(from_baked.hemi_cube[5] - .507f) < 1e-5f);

    VulkanLightSnapshot point;
    point.active = true;
    point.position = { 0.f, 0.f, 5.f };
    point.color = { 0.5f, 0.5f, 0.5f };
    point.range = 10.f;
    const xr_vector<VulkanLightSnapshot> point_lights{ point };
    const VulkanObjectLighting lit = evaluate_object_lighting(origin, ambient, hemi, sun, VulkanTraceAll, point_lights);
    // The original local-light attenuation is 1 - (distance / range)^2.
    assert(lit.luminocity > 0.77f && lit.luminocity < 0.78f);
    assert(lit.hemi_luminocity > 0.57f && lit.hemi_luminocity < 0.58f);
    assert(lit.hemi_cube[2] > lit.hemi_cube[5]);

    point.active = false;
    const VulkanObjectLighting unlit = evaluate_object_lighting(origin, ambient, hemi, sun, VulkanTraceAll, { point });
    assert(unlit.luminocity < lit.luminocity);
    assert(unlit.hemi_cube[4] == unlit.hemi_cube[5]);
    const float dark_sky[]{ .001f, .002f, .003f };
    const auto dark = evaluate_object_lighting(origin, ambient, dark_sky, sun, VulkanTraceAll, {});
    assert(dark.hemi_cube == unlit.hemi_cube);
    assert(dark.hemi_cube[0] == .5f && dark.luminocity < unlit.luminocity);

    // A light on +Z must reach the shader's positive Z face, not negative X.
    assert(lit.hemi_cube[VULKAN_SHADER_HEMI_FACE_ORDER[2]] > lit.hemi_cube[VULKAN_SHADER_HEMI_FACE_ORDER[5]]);
    assert(lit.hemi_cube[VULKAN_SHADER_HEMI_FACE_ORDER[3]] == lit.hemi_cube[VULKAN_SHADER_HEMI_FACE_ORDER[4]]);

    point.active = true;
    point.type = VulkanLightType::Spot;
    point.direction = { 0.f, 0.f, -1.f };
    const VulkanObjectLighting spot_lit = evaluate_object_lighting(origin, ambient, hemi, sun, VulkanTraceAll, { point });
    point.direction = { 0.f, 0.f, 1.f };
    const VulkanObjectLighting spot_dark = evaluate_object_lighting(origin, ambient, hemi, sun, VulkanTraceAll, { point });
    assert(spot_lit.luminocity > spot_dark.luminocity);

    point.type = VulkanLightType::Direct;
    const VulkanObjectLighting direct_excluded = evaluate_object_lighting(origin, ambient, hemi, sun, VulkanTraceAll, { point });
    assert(direct_excluded.luminocity == unlit.luminocity);

    point.type = VulkanLightType::Point;
    point.color.fill(std::numeric_limits<float>::quiet_NaN());
    const VulkanObjectLighting sanitized = evaluate_object_lighting(origin, ambient, hemi, sun, VulkanTraceLights, { point });
    assert(std::isfinite(sanitized.luminocity));
    assert(sanitized.luminocity == 0.f);
}
