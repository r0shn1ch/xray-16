#include "src/Layers/xrRenderVK/LevelVisibility.h"
#include "src/Layers/xrRenderVK/LevelHierarchyBounds.h"
#include "src/Layers/xrRenderVK/HiZExclusions.h"
#include "src/Layers/xrRenderVK/ShadowStability.h"
#include "src/Layers/xrRenderVK/DetailShadowCells.h"
#include "xrCommon/xr_vector.h"

#include <cassert>

using namespace xray::render::vulkan;

namespace
{
LevelPortal portal(uint16_t front, uint16_t back, float x)
{
    LevelPortal result;
    result.sector_front = front;
    result.sector_back = back;
    result.vertices = {
        { { x, -0.25f, 0.5f }, { x, 0.25f, 0.5f }, { x, 0.25f, 0.75f }, { x, -0.25f, 0.75f } }
    };
    result.center = { x, 0.f, 0.625f };
    result.radius = 0.36f;
    return result;
}

LevelPortal facing_portal(uint16_t front, uint16_t back, float x, float z)
{
    LevelPortal result;
    result.sector_front = front;
    result.sector_back = back;
    result.vertices = {
        { { x - .2f, -.2f, z }, { x + .2f, -.2f, z }, { x + .2f, .2f, z }, { x - .2f, .2f, z } }
    };
    result.center = { x, 0.f, z };
    result.radius = .3f;
    return result;
}
} // namespace

int main()
{
    {
        HiZExclusions mask;
        mask.reset(100, 50);
        float current[]{ 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, .5f, 0, 0, 1 };
        float previous[]{ 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, -.5f, 0, 0, 1 };
        float center[]{ 0, 0, .5f };

        struct Sprite
        {
            float position[3];
        };

        const Sprite quad[]{ { { -.25f, -.25f, .5f } }, { { .25f, -.25f, .5f } }, { { .25f, .25f, .5f } }, { { -.25f, .25f, .5f } } };
        mask.include_billboards(quad, 4, current);
        assert((mask.rectangles.front() == HiZExclusions::Rect{ 61, 17, 89, 33 }));
        mask.pending_particles.push_back({ current, 2 });
        mask.pending_particles.push_back({ current, 3 });
        mask.cover_particle(previous, 3);
        mask.cover_particle(current, 2);
        assert(mask.pending_particles.size() == 1 && mask.pending_particles.front().bucket == 3);
        mask.reset(100, 50);
        assert(mask.pending_particles.empty() && mask.rectangles.empty());
        mask.include(center, .25f, current, previous);
        assert(!mask.unknown && mask.rectangles.size() == 1);
        assert((mask.rectangles[0] == HiZExclusions::Rect{ 11, 17, 89, 33 }));
        current[12] = 2;
        mask.include(center, .25f, current);
        assert(mask.rectangles.size() == 1);
        current[12] = 1;
        mask.include(center, .25f, current);
        assert(mask.rectangles.size() == 2 && mask.rectangles.back()[2] == 100);
        current[15] = 0;
        mask.include(center, .25f, current);
        assert(mask.unknown);
        mask.reset(100, 50);
        mask.include(center, -1.f, previous);
        assert(mask.unknown && mask.rectangles.empty());
        mask.reset(100, 50);
        previous[0] = std::numeric_limits<float>::quiet_NaN();
        mask.include(center, .25f, previous);
        assert(mask.unknown);
    }
    const float scaled_projection[16]{ 2.f, 0.f, 0.f, 0.f, 0.f, 3.f, 0.f, 0.f, 0.f, 0.f, .5f, 0.f, 0.f, 0.f, 0.f, 1.f };
    const LevelSphereFrustum frustum(scaled_projection);
    assert(frustum.visible(0.f, 0.f, 1.f, .125f));
    assert(frustum.visible(.625f, 0.f, 1.f, .125f)); // touches the right plane
    assert(!frustum.visible(.75f, 0.f, 1.f, .125f));
    assert(!frustum.visible(0.f, 0.f, -.25f, .125f)); // Vulkan near plane is z=0
    assert(!frustum.visible(0.f, 0.f, 2.25f, .125f));
    assert(frustum.visible(10.f, 0.f, 1.f, -1.f)); // invalid bounds stay visible
    const std::array<float, 4> opening{ -.8f, -.2f, -.4f, .2f };
    const LevelSphereFrustum through_door(scaled_projection, &opening);
    assert(through_door.visible(-.3f, 0.f, 1.f, .05f));
    assert(through_door.visible(-.19f, 0.f, 1.f, .05f)); // overlaps the doorway edge
    assert(!through_door.visible(.2f, 0.f, 1.f, .05f));
    assert(!through_door.visible(-.3f, 0.f, -.25f, .05f)); // keep the original depth planes

    const float sun_along_x[16]{ 0.f, 0.f, 1.f, 0.f, 0.f, 1.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 1.f };
    const SunShadowReceivers receivers(scaled_projection, sun_along_x, 32);
    assert(receivers.visible(-3.f, 0.f, 1.f, .1f));  // offscreen but upstream
    assert(!receivers.visible(1.f, 0.f, 1.f, .1f));  // downstream of every receiver
    assert(receivers.visible(.75f, 0.f, 1.f, .1f));  // inside the filter margin
    assert(receivers.visible(1.f, 0.f, 1.f, -1.f));  // invalid bounds stay visible
    assert(!receivers.visible(-3.f, 1.f, 1.f, .1f)); // outside a plane parallel to the ray
    assert(SunShadowReceivers(nullptr, sun_along_x, 32).visible(1.f, 0.f, 1.f, .1f));
    assert(!receivers.visible_box({ 1.f, 0.f, 1.f }, { .1f, .1f, .1f }));
    assert(receivers.visible_box({ 1.f, 0.f, 1.f }, { 1.4f, .1f, .1f }));
    const std::array<float, 4> detail_range{ 0, 0, 0, 10 };
    assert(DetailShadowCell::bounds(-2, 0, 0, 1, .2f).casts_into(detail_range, &receivers));
    assert(!DetailShadowCell::bounds(2, 0, 0, 1, .2f).casts_into(detail_range, &receivers));
    assert(!DetailShadowCell::bounds(-20, 0, 0, 1, .2f).casts_into(detail_range, &receivers));
    assert(!DetailShadowCell::bounds(-2, 0, 5, 1, .2f).casts_into(detail_range, &receivers));
    assert(DetailShadowCell::bounds(-2, 0, 1, 1, .5f).casts_into(detail_range, &receivers));
    const auto near_grass = DetailShadowCell::bounds(0, 0, 0, .2f, .1f);
    assert(near_grass.casts_into_face({ 0, 0, 0, 3 }, frustum));
    assert(!near_grass.casts_into_face({ 5, 0, 0, 1 }, frustum)); // correct face, outside light radius
    assert(!DetailShadowCell::bounds(2, 0, 0, .2f, .1f).casts_into_face({ 0, 0, 0, 8 }, frustum));
    assert(DetailShadowCell::bounds(0, -1, 0, .2f, .1f).casts_into_face({ 0, 0, 0, 3 }, frustum)); // seam
    const SunShadowReceivers raster_receivers(scaled_projection, sun_along_x, 1024);
    const auto raster = raster_receivers.raster_bounds(sun_along_x, 1024);
    assert(raster[0] >= 480 && raster[0] <= 484 && raster[2] == 1024);
    assert(raster[1] >= 310 && raster[1] <= 314 && raster[3] >= 710 && raster[3] <= 714);
    const std::array<uint32_t, 4> full_raster{ 0, 0, 1024, 1024 };
    assert(SunShadowReceivers(nullptr, sun_along_x, 1024).raster_bounds(sun_along_x, 1024) == full_raster);
    const float inverse_rain_camera[16]{ 1.f, 0.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 73.f, 5.f, -101.f, 2.f, 0.f, 0.f, 0.f, 1.f };
    const float rain_map[16]{ .02f, 0.f, 0.f, 0.f, 0.f, 0.f, -.003f, 0.f, 0.f, -.02f, 0.f, 0.f, -.7f, -1.02f, .5f, 1.f };
    const auto rain_raster = rain_shadow_raster_bounds(inverse_rain_camera, rain_map, 1024, 20.f);
    assert(rain_raster[2] - rain_raster[0] < 430 && rain_raster[3] - rain_raster[1] < 430);
    for (size_t axis = 0; axis < 2; ++axis)
    {
        const float center = axis ? -.02f * -50.5f - 1.02f : .02f * 36.5f - .7f;
        const float tap_reach = .02f * (20.f + 1.25f * 100.f / 1024.f) * 512.f + .5f;
        const float middle = (center + 1.f) * 512.f;
        assert(float(rain_raster[axis]) <= std::floor(middle - tap_reach));
        assert(float(rain_raster[axis + 2]) > std::floor(middle + tap_reach) + 1.f);
    }
    assert(rain_shadow_raster_bounds(inverse_rain_camera, rain_map, 1024, 100.f) == full_raster);
    assert(rain_shadow_raster_bounds(inverse_rain_camera, rain_map, 1024, 0.f) == full_raster);
    SunShadowReceivers rain_coverage(nullptr, rain_map, 1024);
    rain_coverage.limit_vertical_rain(inverse_rain_camera, rain_map, 1024, 20.f, .125f);
    // Drop the corners of the square and geometry entirely below the wet
    // receiver sphere. Retain tall roofs and bounds crossing its rim.
    assert(!rain_coverage.visible(54.5f, 90.f, -32.5f, 1.f));
    assert(!rain_coverage.visible(36.5f, -21.f, -50.5f, 1.f));
    assert(rain_coverage.visible(56.7f, 90.f, -50.5f, .01f));
    assert(rain_coverage.visible(59.f, 90.f, -50.5f, 3.f));
    assert(!rain_coverage.visible_box({ 54.5f, 90.f, -32.5f }, { 1.f, 100.f, 1.f }));
    assert(rain_coverage.visible_box({ 54.5f, 90.f, -32.5f }, { 5.f, 1.f, 5.f }));
    for (const uint32_t size : { 64u, 256u, 2048u })
    {
        const float texel = 100.f / float(size);
        const float bias = std::max(.035f, 1.25f * texel);
        rain_coverage.limit_vertical_rain(inverse_rain_camera, rain_map, size, 20.f, bias);
        for (int i = 0; i < 360; ++i)
        {
            const float angle = i * .01745329252f;
            const float dx = std::cos(angle), dz = std::sin(angle);
            // Worst outward normal offset plus the four bilinear taps.
            for (float tx : { -texel, texel })
                for (float tz : { -texel, texel })
                {
                    const float x = 36.5f + dx * (20.f + bias) + tx;
                    const float z = -50.5f + dz * (20.f + bias) + tz;
                    assert(rain_coverage.visible(x, 120.f, z, .001f));
                    assert(rain_coverage.visible_box({ x, 120.f, z }, { .001f, .001f, .001f }));
                }
        }
    }
    rain_coverage.limit_vertical_rain(inverse_rain_camera, sun_along_x, 1024, 20.f, .125f);
    assert(rain_coverage.visible(54.5f, 90.f, -32.5f, 1.f));
    for (const uint32_t size : { 64u, 256u, 2048u })
    {
        const float span = rain_shadow_span(140.f, 100.f, size);
        const float texel = span / float(size);
        const float receiver_offset = std::max(.035f, 1.25f * texel);
        assert(span * .5f - receiver_offset - 2.f * texel >= 100.f - .0001f);
        assert(rain_shadow_span(300.f, 100.f, size) == 300.f);
    }
    const float ground_camera[16]{ 1.f, 0.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 0.f, 1.f, 1.f, 0.f, 0.f, -.1f, 0.f };
    const float centered_rain[16]{ .05f, 0.f, 0.f, 0.f, 0.f, 0.f, -.003f, 0.f, 0.f, -.05f, 0.f, 0.f, 0.f, 0.f, .5f, 1.f };
    const SunShadowReceivers rain_receivers(ground_camera, centered_rain, 256);
    const auto visible_rain = rain_receivers.raster_bounds(centered_rain, 256);
    assert(visible_rain[1] == 0 && visible_rain[3] < 140);
    assert(rain_receivers.visible(0.f, 15.f, 5.f, .1f)); // an offscreen roof above a visible receiver
    assert(!rain_receivers.visible(0.f, 0.f, -5.f, .1f));
    // At z=5 a roof just outside x=5 can still affect the edge through
    // the wet normal offset and bilinear rain taps. Farther away, an
    // object can lie inside the rectangular map but outside the footprint.
    assert(rain_receivers.visible_box({ 5.3f, 15.f, 5.f }, { .1f, .1f, .1f }));
    assert(!rain_receivers.visible_box({ 12.f, 15.f, 5.f }, { .1f, .1f, .1f }));
    assert(!rain_receivers.visible(-12.f, 15.f, 5.f, .2f));
    LevelModel shadow_mesh;
    shadow_mesh.vertices.resize(2);
    shadow_mesh.vertices[0].position[0] = 1.f;
    shadow_mesh.vertices[1].position[0] = -3.f;
    shadow_mesh.vertices[0].position[2] = shadow_mesh.vertices[1].position[2] = 1.f;
    for (uint32_t range = 0; range < 4; ++range)
        shadow_mesh.indices.insert(shadow_mesh.indices.end(), SUN_SHADOW_RANGE_INDICES, range % 2);
    shadow_mesh.indices.insert(shadow_mesh.indices.end(), 3, 0);
    const auto range_bounds = sun_shadow_index_bounds(shadow_mesh);
    assert(range_bounds.size() == 5);
    const auto visible = [&receivers](const LevelCullBox& box)
    {
        return receivers.visible_box(box.center, box.half_extent);
    };
    const SlideWindow full_window{ 0, static_cast<uint32_t>(shadow_mesh.indices.size()), 2 };
    const auto retained = trim_sun_shadow_indices(full_window, range_bounds, visible);
    assert(retained.offset == SUN_SHADOW_RANGE_INDICES && retained.index_count == 3 * SUN_SHADOW_RANGE_INDICES);
    const SlideWindow partial{ 3, 4 * SUN_SHADOW_RANGE_INDICES - 6, 2 };
    const auto retained_partial = trim_sun_shadow_indices(partial, range_bounds, visible);
    assert(retained_partial.offset == SUN_SHADOW_RANGE_INDICES);
    assert(retained_partial.index_count == 3 * SUN_SHADOW_RANGE_INDICES - 3 && retained_partial.vertex_count == 2);
    const SlideWindow unaligned{ 1, full_window.index_count - 3, 2 };
    assert(trim_sun_shadow_indices(unaligned, range_bounds, visible).offset == unaligned.offset);
    assert(receivers.visible_box({ 1.f, 0.f, 1.f }, { wind_expanded_radius(.1f, 2.f, .7f), .1f, .1f }));
    assert(!trim_sun_shadow_indices(full_window, range_bounds,
        [](const LevelCullBox&)
        {
            return false;
        }).index_count);
    shadow_mesh.indices.back() = 2;
    assert(sun_shadow_index_bounds(shadow_mesh).empty());
    float model_to_world[16]{ 1.f, 0.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 0.f, 1.f, 0.f, -3.f, 0.f, 1.f, 1.f };
    assert(receivers.visible(model_to_world, 0.f, 0.f, 0.f, .1f)); // offscreen upstream model
    model_to_world[13] = .75f;
    assert(!receivers.visible(model_to_world, 0.f, 0.f, 0.f, .1f));
    model_to_world[1] = 2.f; // shear brings the local sphere into the receiver margin
    assert(receivers.visible(model_to_world, 0.f, 0.f, 0.f, .1f));
    model_to_world[13] = .9f;
    assert(!receivers.visible(model_to_world, 0.f, 0.f, 0.f, .1f));
    model_to_world[3] = .1f; // non-affine transformations keep their casters
    assert(receivers.visible(model_to_world, 0.f, 0.f, 0.f, .1f));
    const float diagonal_sun[16]{ -1.f, 0.f, 1.f, 0.f, 1.f, 0.f, 1.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 0.f, 0.f, 1.f };
    const SunShadowReceivers diagonal(scaled_projection, diagonal_sun, 1024);
    assert(diagonal.visible(-3.f, -3.f, 1.f, .025f));   // reaches both sides
    assert(diagonal.visible(-2.f, -2.90f, 1.f, .025f)); // within the filter margin
    assert(!diagonal.visible(-2.f, -3.f, 1.f, .025f));  // exits X before entering Y

    LevelPortal floor_portal;
    floor_portal.sector_front = 3;
    floor_portal.sector_back = 7;
    floor_portal.vertices = {
        { { -1, 0, -1 }, { -1, 0, 1 }, { 1, 0, 1 }, { 1, 0, -1 } }
    };
    Fvector above, below, down, up;
    above.set(0, 1, 0);
    below.set(0, -1, 0);
    down.set(0, -1, 0);
    up.set(0, 1, 0);
    assert(camera_sector_from_portals({ floor_portal }, above, down, 5, 9) == 3);
    assert(camera_sector_from_portals({ floor_portal }, below, up, 5, 9) == 7);
    assert(camera_sector_from_portals({ floor_portal }, above, down, .5f, 9) == 9);
    above.x = 3;
    assert(camera_sector_from_portals({ floor_portal }, above, down, 5, 9) == 9);

    // The exported parent sphere is deliberately wrong; the rebuilt bounds
    // must still contain the distant child, including shared subtrees.
    xr_vector<LevelVisual> nodes(4);
    for (auto& node : nodes)
        node.bounds = { 0, 0, 0, 0, 0, 0, 0, 0, 0, 1 };
    nodes[0].children = { 1, 2 };
    nodes[1].children = { 3 };
    nodes[2].bounds[6] = -10;
    nodes[3].bounds[6] = 20;
    auto bounds = level_hierarchy_bounds(nodes);
    assert(bounds[0][0] - bounds[0][3] <= -11 && bounds[0][0] + bounds[0][3] >= 21);
    assert(bounds[1][0] + bounds[1][3] >= 21);
    nodes[3].children = { 0 };
    bounds = level_hierarchy_bounds(nodes);
    assert(bounds[0][3] < 0 && bounds[1][3] < 0); // cycle fails open
    nodes[3].children.clear();
    nodes[3].mesh = 0;
    auto wind_extents = level_hierarchy_wind_extents(nodes, { 4.f });
    assert(wind_extents[0] == 4.f && wind_extents[1] == 4.f && wind_extents[2] == 0.f);
    assert(wind_expanded_radius(2.f, wind_extents[0], .25f) >= 3.f);
    assert(wind_expanded_radius(-1.f, wind_extents[0], 1.f) == -1.f);
    nodes[3].children = { 0 };
    wind_extents = level_hierarchy_wind_extents(nodes, { 4.f });
    assert(!std::isfinite(wind_extents[0]));
    nodes[3].children.clear();
    nodes[3].bounds[9] = 0;
    bounds = level_hierarchy_bounds(nodes);
    assert(bounds[0][3] < 0 && bounds[1][3] < 0); // unknown bounds fail open
    Fmatrix view_projection;
    view_projection.identity();
    Fvector camera;
    camera.set(0.f, 0.f, 0.f);

    // The camera sector and a neighboring sector behind an in-frustum portal
    // are visited; the chain stops at a portal outside the view frustum.
    const xr_vector<LevelSector> sectors{
        { 0,    { 0 } },
        { 1, { 0, 1 } },
        { 2,    { 1 } }
    };
    const xr_vector<LevelPortal> portals{ portal(0, 1, 0.5f), portal(1, 2, 5.f) };
    xr_vector<uint32_t> roots;
    assert(select_visible_sector_roots(sectors, portals, 3, 0, view_projection, camera, roots));
    assert((roots == xr_vector<uint32_t>{ 0, 1 }));
    append_unsectored_level_roots({ 0, 1, 2, 3, 3 }, sectors, 4, roots);
    assert((roots == xr_vector<uint32_t>{ 0, 1, 3 }));

    // Both doors are on screen. The player cannot see the right door through
    // the left one, so the second sector is hidden around the corner.
    xr_vector<LevelPortal> corridor{ facing_portal(0, 1, -.6f, .25f), facing_portal(1, 2, .6f, .5f) };
    assert(select_visible_sector_roots(sectors, corridor, 3, 0, view_projection, camera, roots));
    assert((roots == xr_vector<uint32_t>{ 0, 1 }));
    corridor[0] = facing_portal(0, 1, -.6f, -.01f);
    assert(select_visible_sector_roots(sectors, corridor, 3, 0, view_projection, camera, roots));
    assert((roots == xr_vector<uint32_t>{ 0, 1, 2 })); // a near-plane opening fails open

    const xr_vector<LevelSector> branches{
        { 0,    { 2, 0 } },
        { 1, { 0, 1, 3 } },
        { 2,    { 2, 3 } },
        { 3,       { 1 } }
    };
    const xr_vector<LevelPortal> entrances{ facing_portal(0, 1, -.6f, .25f), facing_portal(1, 3, .6f, .6f), facing_portal(0, 2, .6f, .25f),
        facing_portal(2, 1, .6f, .4f) };
    xr_vector<std::array<float, 4>> openings;
    assert(select_visible_sector_roots(branches, entrances, 4, 0, view_projection, camera, roots, &openings));
    assert((roots == xr_vector<uint32_t>{ 0, 1, 2, 3 }));
    assert(openings.size() == roots.size());
    assert(openings[1][0] < -.8f && openings[1][2] > .8f);  // both routes into sector one
    assert(openings[3][0] > .39f && openings[3][2] < .81f); // exit only through the right half

    // A malformed portal reached after some valid sectors must not expose a
    // partial visibility set as a successful result.
    auto broken = portals;
    broken[1].sector_back = 99;
    assert(!select_visible_sector_roots(sectors, broken, 3, 1, view_projection, camera, roots));
    assert(roots.empty());

    // Any invalid visibility input asks the caller to fail open, and leaves
    // the output clear so stale roots cannot be reused.
    roots = { 99 };
    assert(!select_visible_sector_roots(sectors, portals, 3, sectors.size(), view_projection, camera, roots));
    assert(roots.empty());
}
