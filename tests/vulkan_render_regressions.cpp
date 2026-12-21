#include "src/Layers/xrRenderVK/DetailInstance.h"
#include "xrCommon/xr_to_string.h"
#include "src/Layers/xrRenderVK/ForwardLighting.h"
#include "src/Layers/xrRenderGraph/SkyProbeLayout.h"
#include "src/Layers/xrRenderVK/SkyProbeBakePass.h"
#include "src/Layers/xrRenderGraph/LocalAtlasAllocator.h"
#include "src/Layers/xrRenderVK/LevelLightmap.h"
#include "src/Layers/xrRenderVK/LevelModels.h"
#include "src/Layers/xrRenderVK/ModelPoseConstants.h"
#include "src/Layers/xrRenderVK/ObjectVisibility.h"
#include "src/Layers/xrRenderVK/ParticleSprite.h"
#include "src/Layers/xrRenderVK/ParticleGroupTiming.h"
#include "src/Layers/xrRenderVK/ResourceRetirement.h"
#include "src/Layers/xrRenderVK/ShaderPairCache.h"
#include "src/Layers/xrRenderVK/ShadowStability.h"
#include "src/Layers/xrRenderVK/TangentBasis.h"
#include "src/Layers/xrRenderVK/TextureQuality.h"
#include "src/Layers/xrRender/TextureLod.h"
#include "src/Layers/xrRenderVK/VulkanSettings.h"
#include "src/Include/xrRender/WaterContactEffect.h"
#include "xrCommon/xr_vector.h"
#include "xrCommon/xr_smart_pointers.h"
#include <array>
#include <cassert>
#include <cmath>
#include <cstring>
using namespace xray::render::vulkan;

int main()
{
    {
        ForwardLightUniform lights{};
        assert(lights.covers_opaque(0) && !lights.covers_opaque(1));
        lights.opaque_points[0] = UINT32_MAX;
        assert(lights.covers_opaque(32) && !lights.covers_opaque(33));
        lights.opaque_points[1] = UINT32_MAX;
        assert(lights.covers_opaque(64) && !lights.covers_opaque(65));
        lights.opaque_points[0] &= ~(1u << 7);
        assert(lights.covers_opaque(7) && !lights.covers_opaque(8) && !lights.covers_opaque(64));
    }
    {
        for (const uint32_t width : { 320u, 1600u, 2048u, 2049u, 3840u, 16384u })
        {
            const uint32_t height = width / 2 + 1;
            const auto tile = ForwardLightTiles::tile_size(width, height);
            assert(tile * ForwardLightTiles::SIZE >= width);
            ForwardLightTiles grid{};
            grid.rectangle(0, tile, 0, 0, tile, tile);
            grid.rectangle(31, tile, 0, 0, width, height);
            grid.rectangle(32, tile, tile - 1, tile - 1, tile + 1, tile + 1);
            grid.rectangle(63, tile, width - 1, height - 1, width, height);
            grid.rectangle(4, tile, 2, 1, 2, 3);
            grid.finish();
            for (unsigned y = 0; y < ForwardLightTiles::SIZE; ++y)
                for (unsigned x = 0; x < ForwardLightTiles::SIZE; ++x)
                {
                    uint32_t lo = x == 0 && y == 0 ? 1u : 0u;
                    if (x * tile < width && y * tile < height)
                        lo |= 1u << 31;
                    uint32_t hi = x <= 1 && y <= 1 ? 1u : 0u;
                    if (x == (width - 1) / tile && y == (height - 1) / tile)
                        hi |= 1u << 31;
                    assert((grid.axes[x][0] & grid.axes[y][2]) == lo);
                    assert((grid.axes[x][1] & grid.axes[y][3]) == hi);
                }
        }
    }
    {
        static_assert(sizeof(ForwardLightTiles::radial) == 64 * 2 * sizeof(uint32_t));
        for (const float distance : { 0.f, .25f, 1.f, 2.f, 12.f, 64.f, 255.f, 256.f, 1000.f })
            for (const float radius : { .2f, 1.f, 5.f, 128.f, 1000.f })
            {
                ForwardLightTiles grid{};
                for (unsigned index : { 0u, 31u, 32u, 63u })
                    grid.sphere(index, distance, radius);
                for (unsigned i = 0; i <= 256; ++i)
                {
                    const float d = std::abs(distance + radius * (float(i) / 128.f - 1.f));
                    const auto shell = grid.shell(d * d);
                    assert(shell < 64);
                    for (unsigned word = 0; word < 2; ++word)
                        assert(grid.radial[shell / 2][2 * (shell % 2) + word] == 0x80000001u);
                }
            }
        ForwardLightTiles grid{};
        grid.sphere(63, 512.f, 1.f);
        assert(grid.radial[31][3] == 0x80000000u);
        grid.sphere(32, 128.f, 2.f);
        assert(grid.radial[0][1] == 0);
        assert(grid.shell(1.f) == 0 && grid.shell(4.f) == 8 && grid.shell(65536.f) == 63);
    }
    using Phase = xray::render::vulkan::ParticleGroupEntryPhase;
    using xray::render::vulkan::advance_particle_group_entry;
    assert(advance_particle_group_entry(Phase::Waiting, .01f, .02f, .03f) == Phase::Waiting);
    const auto crossed = advance_particle_group_entry(Phase::Waiting, .04f, .02f, .03f);
    assert(crossed == Phase::Emitting);
    assert(advance_particle_group_entry(crossed, .06f, .02f, .03f) == Phase::Finished);
    assert(advance_particle_group_entry(Phase::Finished, .08f, .02f, .03f) == Phase::Finished);
    const auto looping = advance_particle_group_entry(Phase::Waiting, .016f, 0.f, 0.f);
    assert(looping == Phase::Emitting);
    assert(advance_particle_group_entry(looping, 60.f, 0.f, 0.f) == Phase::Emitting);
    assert(advance_particle_group_entry(Phase::Waiting, .4f, .5f, 0.f) == Phase::Waiting);
    assert(advance_particle_group_entry(Phase::Waiting, .6f, .5f, 0.f) == Phase::Emitting);
    {
        xray::render::framegraph::LocalAtlasAllocator atlas;
        std::array<uint32_t, 6> faces{};
        assert(!atlas.AllocateFaces(atlas.LevelOf(2048), 6, faces));
        assert(atlas.UsedTexels() == 0);
        assert(atlas.AllocateFaces(atlas.LevelOf(512), 6, faces));
        xray::render::framegraph::LocalAtlasAllocator bounded;
        bounded.Reset(3072, 2048);
        std::array<uint32_t, 6> bounded_faces{};
        assert(bounded.AllocateFaces(bounded.LevelOf(1024), 6, bounded_faces));
        assert(bounded.Alloc(bounded.LevelOf(1024)) == UINT32_MAX);
        for (auto face : bounded_faces)
        {
            uint32_t x{}, y{}, size{};
            bounded.Rect(face, x, y, size);
            assert(size == 1024 && x + size <= 3072 && y + size <= 2048);
            bounded.Free(face);
        }
        assert(bounded.UsedTexels() == 0 && bounded.Alloc(bounded.LevelOf(4096)) == UINT32_MAX);
        assert(atlas.UsedTexels() == 6 * 512 * 512);
        std::array<uint32_t, 6> origins{};
        for (size_t face = 0; face < faces.size(); ++face)
        {
            uint32_t x{}, y{}, size{};
            atlas.Rect(faces[face], x, y, size);
            assert(size == 512 && x + size <= 4096 && y + size <= 4096);
            origins[face] = y * 4096 + x;
            atlas.Free(faces[face]);
        }
        std::sort(origins.begin(), origins.end());
        assert(std::adjacent_find(origins.begin(), origins.end()) == origins.end());
        assert(atlas.UsedTexels() == 0 && atlas.Alloc(0) == 0);
        atlas.Free(0);
        for (uint32_t level = 0; level < xray::render::framegraph::LOCAL_ATLAS_LEVELS; ++level)
        {
            xr_vector<uint32_t> allocated;
            const uint32_t side = 1u << level;
            for (uint32_t i = 0; i < side * side; ++i)
            {
                const auto node = atlas.Alloc(level);
                assert(node < xray::render::framegraph::LOCAL_ATLAS_NODES);
                allocated.push_back(node);
            }
            assert(atlas.Alloc(level) == UINT32_MAX);
            assert(atlas.UsedTexels() == 4096 * 4096);
            std::sort(allocated.begin(), allocated.end());
            assert(std::adjacent_find(allocated.begin(), allocated.end()) == allocated.end());
            for (unsigned parity = 0; parity < 2; ++parity)
                for (size_t i = parity; i < allocated.size(); i += 2)
                    atlas.Free(allocated[i]);
            assert(atlas.UsedTexels() == 0 && atlas.Alloc(0) == 0);
            atlas.Free(0);
        }
    }
    {
        xray::render::framegraph::SkyProbeLayout sky;
        assert(sky.initialize({ -4.f, 0.f, 2.f }, { 4.f, 4.f, 6.f }, 2.f, 64));
        assert(sky.count == 45 && sky.spacing == 2.f);
        std::array<float, 3> position{};
        assert(sky.position(sky.count - 1, position));
        assert((position == std::array<float, 3>{ 4.f, 4.f, 6.f }));
        assert(sky.initialize({ -4.f, 0.f, 2.f }, { 4.f, 4.f, 6.f }, 2.f, 8));
        assert(sky.count == 8 && sky.spacing == 8.f);
        assert(!sky.position(8, position));
        assert(!sky.initialize({ 0.f, 0.f, 1.f }, { 0.f, 0.f, 0.f }, 2.f, 64));
        assert(sky.initialize({ 1000000.f, 0.f, 0.f }, { 1000001.f, 0.f, 0.f }, .3f, 64));
        assert(sky.position(1, position));
        xr_vector<xray::render::vulkan::SkyProbeVisibility> prefix(2);
        prefix[1].faces.fill(.75f);
        std::array<float, 6> sampled{};
        assert(xray::render::vulkan::sample_sky_probes(sky, prefix, position, sampled));
        assert(sampled == prefix[1].faces);
        assert(sky.initialize({ 1000000.f, 0.f, 0.f }, { 1000000.f, 0.f, 0.f }, .001f, 8));
        std::array<float, 3> neighbor{};
        assert(sky.position(0, position) && sky.position(1, neighbor) && neighbor[0] > position[0]);
    }
    const auto blade = detail_instance(10, 2, 3, 1.57079632679f, 2);
    const float point[]{ 1, 0, 0 };
    const auto transformed = detail_transform(blade, point);
    assert(std::abs(transformed[0] - 10) < 1e-5f && std::abs(transformed[1] - 2) < 1e-5f && std::abs(transformed[2] - 1) < 1e-5f);
    assert(sizeof(DetailInstance) * 10000 < sizeof(LevelVertex) * 4 * 10000);

    struct Retired
    {
        explicit Retired(int* value) : count(value) {}

        int* count;

        ~Retired()
        {
            ++*count;
        }
    };

    int deleted = 0;
    ResourceRetirement retirement(2);
    retirement.retire(xr_make_unique<Retired>(&deleted));
    retirement.complete(0);
    retirement.complete(0);
    assert(deleted == 0);
    retirement.retire(xr_make_unique<Retired>(&deleted));
    retirement.complete(1);
    assert(deleted == 1 && retirement.size() == 1);
    retirement.complete(1);
    assert(deleted == 1);
    retirement.complete(0);
    assert(deleted == 2 && retirement.size() == 0);
    retirement.retire(xr_make_unique<Retired>(&deleted));
    retirement.drain();
    assert(deleted == 3);
    retirement.defer(
        [&]
        {
            ++deleted;
        });
    retirement.complete(0);
    assert(deleted == 3);
    retirement.complete(1);
    assert(deleted == 4);
    retirement.defer_for_slots(1u << 1,
        [&]
        {
            ++deleted;
            retirement.defer_for_slots(1u << 0,
                [&]
                {
                    ++deleted;
                });
        });
    retirement.complete(0);
    assert(deleted == 4);
    retirement.complete(1);
    assert(deleted == 5 && retirement.size() == 1);
    retirement.complete(0);
    assert(deleted == 6 && retirement.size() == 0);
    const int before_nested_drain = deleted;
    retirement.defer(
        [&]
        {
            ++deleted;
            retirement.defer(
                [&]
                {
                    ++deleted;
                    retirement.defer(
                        [&]
                        {
                            ++deleted;
                        });
                });
        });
    retirement.drain();
    assert(deleted == before_nested_drain + 3 && retirement.size() == 0);
    ResourceRetirement full_mask_retirement(32);
    full_mask_retirement.defer_for_slots(1u << 31,
        [&]
        {
            ++deleted;
        });
    full_mask_retirement.retire(xr_make_unique<Retired>(&deleted));
    const int before_completion = deleted;
    for (uint32_t slot = 0; slot < 31; ++slot)
        full_mask_retirement.complete(slot);
    assert(deleted == before_completion && full_mask_retirement.size() == 2);
    full_mask_retirement.complete(31);
    assert(deleted == before_completion + 2 && full_mask_retirement.size() == 0);
    assert(glow_facing({ 0, 0, 0 }, { 0, 0, 1 }, { 0, 0, -1 }, .1f) == 0);
    assert(glow_facing({ 0, 0, 0 }, { 0, 0, 1 }, { 0, 0, .05f }, .1f) == 0);
    assert(glow_facing({ 0, 0, 0 }, { 0, 0, 1 }, { 0, 0, 1 }, .1f) == 1);
    ObjectVisibility visibility;
    visibility.position({ 0, 0, 0 });
    unsigned budget = 2, calls = 0;
    auto blocked = [&](const auto&, const auto&)
    {
        ++calls;
        return true;
    };
    unsigned exhausted_budget = 0;
    assert(visibility.light(1, { 1, 0, 0 }, 1, exhausted_budget, blocked) == 0 && calls == 0);
    for (float face : visibility.faces(.08f))
        assert(face == 1.f / 255.f);
    assert(visibility.light(1, { 1, 0, 0 }, 1, budget, blocked) == 0 && budget == 1 && calls == 1);
    assert(visibility.light(1, { 1, 0, 0 }, 2, budget, blocked) == 0 && budget == 1 && calls == 1);
    assert(visibility.light(1, { 2, 0, 0 }, 3, budget, blocked) == 0 && budget == 0 && calls == 2);
    budget = 0;
    visibility.sky(budget, blocked);
    assert(calls == 2);
    budget = 26;
    for (unsigned i = 0; i < 26; ++i)
        visibility.sky(budget, blocked);
    for (float face : visibility.faces(.08f))
        assert(face > 0 && face < .01f);
    const auto unoccluded = [](const auto&, const auto&)
    {
        return false;
    };
    budget = 2;
    assert(visibility.light(2, { 0, 0, 1 }, 1, budget, unoccluded) == 1 && budget == 1);
    visibility.sky(budget, unoccluded);
    assert(visibility.faces(.08f)[1] > 1.f / 255.f);

    ObjectVisibility static_visibility;
    static_visibility.set_static_revision(1);
    static_visibility.position({ 0, 0, 0 });
    calls = 0;
    unsigned reused = 0;
    budget = 26;
    for (unsigned i = 0; i < 26; ++i)
        static_visibility.sky(budget, blocked, &reused);
    const auto first_cycle = static_visibility.faces(.08f);
    assert(calls == 26 && reused == 0 && budget == 0);
    budget = 26;
    for (unsigned i = 0; i < 26; ++i)
        static_visibility.sky(budget, blocked, &reused);
    assert(calls == 26 && reused == 26 && budget == 0 && static_visibility.faces(.08f) == first_cycle);

    budget = 12;
    const std::array<float, 3> target{ 1, 0, 0 }, moved_target{ 1.01f, 0, 0 };
    assert(static_visibility.light(3, target, 1, budget, blocked, &reused) == 0 && calls == 27);
    assert(static_visibility.light(3, target, 9, budget, blocked, &reused) == 0 && reused == 27 && budget == 10);
    assert(static_visibility.light(3, moved_target, 17, budget, unoccluded, &reused) == 1 && budget == 9);
    static_visibility.set_static_revision(2);
    assert(static_visibility.light(3, moved_target, 18, budget, blocked, &reused) == 1 && budget == 9);
    assert(static_visibility.light(3, moved_target, 25, budget, blocked, &reused) == 0 && calls == 28 && budget == 8);
    static_visibility.sky(budget, blocked, &reused);
    assert(calls == 29 && reused == 27 && budget == 7);
    budget = 25;
    for (unsigned i = 0; i < 25; ++i)
        static_visibility.sky(budget, blocked, &reused);
    assert(calls == 54 && reused == 27 && budget == 0);
    budget = 2;
    static_visibility.position({ 0.11f, 0, 0 });
    static_visibility.sky(budget, blocked, &reused);
    assert(calls == 55 && reused == 27 && budget == 1);
    assert(static_visibility.light(3, moved_target, 26, budget, unoccluded, &reused) == 1 && budget == 0);

    xr_vector<LevelVertex> frame_vertices(3);
    frame_vertices[1].position[0] = 1;
    frame_vertices[2].position[1] = 1;
    frame_vertices[1].uv[0] = 1;
    frame_vertices[2].uv[1] = 1;
    prepare_tangent_basis(frame_vertices, { 0, 1, 2 });
    for (const auto& v : frame_vertices)
        assert(v.tangent[0] == 127 && v.bitangent[1] == 127);
    for (auto& v : frame_vertices)
    {
        v.uv[0] *= -1;
        v.tangent[0] = v.bitangent[1] = 0;
    }
    prepare_tangent_basis(frame_vertices, { 0, 1, 2 });
    for (const auto& v : frame_vertices)
        assert(v.tangent[0] == -127 && v.bitangent[1] == 127);
    // Nonzero authored vectors can still be parallel to the geometric normal.
    // Keeping them forces a camera-derivative fallback at grazing angles.
    for (auto& v : frame_vertices)
    {
        v.normal[0] = v.normal[1] = 0;
        v.normal[2] = 1;
        for (unsigned k = 0; k < 3; ++k)
            v.tangent[k] = v.bitangent[k] = k == 2 ? 127 : 0;
    }
    prepare_tangent_basis(frame_vertices, { 0, 1, 2 });
    for (const auto& v : frame_vertices)
    {
        assert(valid_tangent_basis(v));
        assert(v.tangent[0] == -127 && v.bitangent[1] == 127);
    }
    const auto valid_frames = frame_vertices;
    prepare_tangent_basis(frame_vertices, { 0, 1, 2 });
    assert(std::memcmp(frame_vertices.data(), valid_frames.data(), frame_vertices.size() * sizeof(LevelVertex)) == 0);
    assert(detail_grid_size(.25f) == 8 && detail_grid_size(.5f) == 4 && detail_grid_size(1.f) == 2);
    assert(detail_distance_scale(0.f) == 1.f && detail_distance_scale(.5625f) == 1.f);
    assert(detail_distance_scale(.78125f) == .5f);
    assert(detail_distance_scale(1.f) == 0.f && detail_distance_scale(1.1f) == 0.f);
    assert(detail_shadow_lod(0, 40, 0).coverage == 0.f);
    assert(detail_shadow_lod(400, 40, 20).coverage == 0.f);
    assert(detail_shadow_lod(312.5f, 40, 20).coverage == .5f);
    assert(detail_shadow_lod(312.5f, 40, 20).scale == 1.f);
    for (unsigned i = 0; i <= 1600; ++i)
    {
        const auto lod = detail_shadow_lod(float(i), 40, 80);
        assert(lod.scale == detail_distance_scale(float(i) / 1600.f));
        assert(lod.coverage == (lod.scale > 0.f ? 1.f : 0.f));
        assert(detail_shadow_lod(float(i), 40, 20).coverage >= detail_shadow_lod(float(i + 1), 40, 20).coverage);
    }
    // The streaming apron contains every cell accepted by the GPU distance
    // test, including the exact horizontal and vertical boundaries.
    assert(detail_streaming_cell(80.f * 80.f, 82.f, 2.f, 80.f));
    assert(detail_streaming_cell(83.f * 83.f, 85.f, 2.f, 80.f));
    assert(!detail_streaming_cell(85.f * 85.f, 0.f, 2.f, 80.f));
    assert(!detail_streaming_cell(0.f, 87.f, 2.f, 80.f));
    assert(!g_tessellation_enabled && !g_legacy_level_lights);
    assert(is_water_contact_effect("hit_fx\\effects\\hit_water_hit_distort_big"));
    assert(!is_water_contact_effect("hit_fx\\effects\\hit_water_hit_splash"));
    assert(is_water_contact_emitter("hit_fx\\hit_water_00"));
    assert(is_water_contact_emitter("hit_fx\\hit_water_01"));
    assert(is_water_contact_emitter("hit_fx\\effects\\hit_water_hit_distort"));
    assert(!is_water_contact_emitter("hit_fx\\hit_concrete_01"));
    // FireShotmark constructs pos.k from the hit normal, then orthogonal i/j.
    // Identity would describe an impact on a vertical wall, not flat water.
    const ParticleEmitterBasis emitter_basis{
        { 1.f, 0.f,  0.f },
        { 0.f, 0.f, -1.f },
        { 0.f, 1.f,  0.f }
    };
    const auto water_normal = particle_water_plane_normal(emitter_basis);
    assert(water_normal[0] == 0.f && water_normal[1] == 1.f && water_normal[2] == 0.f);
    const auto water_basis = particle_face_basis(water_normal);
    assert(water_basis.right[1] == 0.f && water_basis.up[1] == 0.f);
    const auto anchored = project_particle_to_water({ 1, 12, 2 }, { 0, 4, 0 }, { 0, -2, 0 });
    assert(std::abs(anchored[1] - 4.015f) < .0001f && anchored[0] == 1 && anchored[2] == 2);
    {
        // Contact effects can inherit translated/rotated emitter frames. Their
        // particles rise and fall during the atlas lifetime, but the rendered
        // distortion center must stay just above that same plane.
        const std::array<float, 3> origin{ 12.f, 5.f, -4.f };
        const std::array<float, 3> raw_normal{ .4f, .8f, -.2f };
        const auto basis = particle_face_basis(raw_normal);
        const float normal_length = std::sqrt(.4f * .4f + .8f * .8f + .2f * .2f);
        const std::array<float, 3> normal{ .4f / normal_length, .8f / normal_length, -.2f / normal_length };
        const auto dot = [](const auto& a, const auto& b)
        {
            return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        };
        assert(std::abs(dot(basis.right, normal)) < 1e-5f);
        assert(std::abs(dot(basis.up, normal)) < 1e-5f);
        assert(std::abs(dot(basis.right, basis.up)) < 1e-5f);
        for (int age = 0; age <= 12; ++age)
        {
            const float tangent_right = 1.5f, tangent_up = -.75f;
            const float drift = (age - 6) * .11f;
            std::array<float, 3> particle{};
            for (unsigned axis = 0; axis < 3; ++axis)
                particle[axis] = origin[axis] + basis.right[axis] * tangent_right + basis.up[axis] * tangent_up + normal[axis] * drift;
            const auto projected = project_particle_to_water(particle, origin, raw_normal);
            const std::array<float, 3> relative{ projected[0] - origin[0], projected[1] - origin[1], projected[2] - origin[2] };
            assert(std::abs(dot(relative, normal) - .015f) < 1e-5f);
            const std::array<float, 3> movement{ projected[0] - particle[0], projected[1] - particle[1], projected[2] - particle[2] };
            assert(std::abs(dot(movement, basis.right)) < 1e-5f);
            assert(std::abs(dot(movement, basis.up)) < 1e-5f);
        }
    }
    assert(render_quality(0).texture_limit < render_quality(2).texture_limit);
    assert(render_quality(1).texture_limit == 512 && render_quality(2).texture_limit == 1024);
    assert(render_quality(0).spot_shadows == 0 && render_quality(0).detail_distance == 0);
    assert(render_quality(4).point_shadows == 2 && render_quality(0).point_shadows == 0);

    for (float pitch : { 0.f, .5f, 1.4f, 1.57079632679f })
    {
        const auto basis = particle_path_basis({ 0, 1, 0 }, { 0, -std::sin(pitch), std::cos(pitch) });
        assert(basis.up[0] == 0 && basis.up[1] == 1 && basis.up[2] == 0);
        float length = 0, dot = 0;
        for (unsigned i = 0; i < 3; ++i)
        {
            length += basis.right[i] * basis.right[i];
            dot += basis.right[i] * basis.up[i];
        }
        assert(std::abs(length - 1) < 1e-5f && std::abs(dot) < 1e-5f);
    }
    LevelModel decal;
    decal.vertices.resize(1);
    decal.vertices[0].position[0] = 12;
    decal.vertices[0].normal[1] = 1;
    decal.vertices[0].uv[0] = .3f;
    offset_level_wallmark(decal);
    assert(decal.vertices[0].position[0] == 12 && std::abs(decal.vertices[0].position[1] - .007f) < 1e-7f && decal.vertices[0].uv[0] == .3f);
    g_quality_preset = 4;
    g_detail_radius = 80;
    g_detail_spacing = .25f;
    g_ambient_scale = .1f;
    g_hemisphere_scale = .2f;
    apply_vulkan_launch_settings("-cop -android-mobile-preset Minimum -vk-detail-distance 0 -vk-ambient-scale 1 -vk-hemi-scale 1");
    assert(g_quality_preset == 0 &&
        g_detail_radius == 0 &&
        g_detail_spacing == 1.f &&
        g_texture_anisotropy == 2 &&
        g_detail_update_cells == 8 &&
        g_point_shadow_budget == 0 &&
        g_spot_shadow_budget == 0 &&
        !g_sun_shadows_enabled && !g_detail_shadow_radius && effective_sun_shafts_strength() == 0.f &&
        !g_volumetric_lights_enabled && !g_dynamic_wet_surfaces &&
        !g_antialiasing && g_ao_strength == 0.f &&
        g_ambient_scale == 1 &&
        g_hemisphere_scale == 1);
    g_quality_preset = 0;
    apply_vulkan_launch_settings("-android-mobile-preset Default");
    assert(g_quality_preset == 2);
    assert(g_sun_shadows_enabled && g_detail_shadow_radius == g_detail_radius && effective_sun_shafts_strength() > 0.f);
    assert(g_volumetric_lights_enabled && g_dynamic_wet_surfaces && g_antialiasing && g_ao_strength > 0.f);
    apply_vulkan_launch_settings("-android-mobile-preset Extreme -vk-detail-distance 20");
    assert(g_quality_preset == 4 &&
        g_detail_radius == 20 &&
        g_detail_spacing == .25f &&
        g_texture_anisotropy == 16 &&
        g_detail_update_cells == 32 &&
        g_point_shadow_budget == 2 &&
        g_spot_shadow_budget == 2);
    apply_vulkan_launch_settings("-vk-hemi-scale nan -vk-detail-distance invalid");
    assert(g_hemisphere_scale == 1 && g_detail_radius == 20);
    assert(g_texture_anisotropy == 16);
    apply_vulkan_launch_settings("-vk-anisotropy 3");
    apply_vulkan_launch_settings("-vk-msaa 4");
    assert(g_gbuffer_msaa_samples == 4);
    apply_vulkan_launch_settings("-vk-msaa 2");
    assert(g_gbuffer_msaa_samples == 2);
    apply_vulkan_launch_settings("-vk-msaa 0");
    assert(g_gbuffer_msaa_samples == 1);
    apply_vulkan_launch_settings("-vk-msaa 4 -vk-msaa 1");
    assert(g_gbuffer_msaa_samples == 1);
    assert(g_texture_anisotropy == 3);
    // Commands loaded from user.ltx can override the preset independently.
    g_detail_radius = 37;
    apply_vulkan_launch_settings("-cop -renderer-vulkan -android-render-width 640");
    assert(g_quality_preset == 4 && g_detail_radius == 37 && g_texture_anisotropy == 3);

    LocalShadowBudget slots{ 2, 1, 1 };
    assert(local_shadow_resolution(1.f, 2.f, 1.f, 1080, 512, .2f, .5f) == 256);
    assert(local_shadow_resolution(100.f, 2.f, 1.f, 1080, 512, .2f, 1.f) == 128);
    assert(local_shadow_resolution(100.f, 2.f, 1.f, 1080, 512, .5f, .75f) == 192);
    assert(local_shadow_resolution(100.f, 2.f, 1.f, 1080, 512, 1.f, 1.f) == 256);
    assert(local_shadow_resolution(1.f, 2.f, 1.f, 1080, 512) == 512); // inside the light
    assert(local_shadow_resolution(100.f * 100.f, 2.f, 1.f, 1080, 512) == 128);
    assert(local_shadow_resolution(10.f * 10.f, 2.f, 1.f, 1080, 512) == 256);
    assert(local_shadow_resolution(5.f * 5.f, 2.f, 1.f, 1080, 512) == 512);
    assert(local_shadow_resolution(100.f, 2.f, 1.f, 2160, 512) == 512); // actual viewport pixels
    const auto challenger = local_shadow_rank_distance(3.86f * 3.86f, false);
    assert(local_shadow_rank_distance(3.91f * 3.91f, true) < challenger);
    assert(local_shadow_rank_distance(4.20f * 4.20f, true) > challenger);
    assert(local_shadow_priority(true, false, 16.f, 0.f, false, 2) < local_shadow_priority(false, true, 4.f, 0.f, true, 1));
    // Two lamps can reach the camera, but the lamp toward the viewed
    // geometry should receive the slot even when the other lamp is nearer.
    assert(local_shadow_priority(true, true, 25.f, 4.5f, false, 2) < local_shadow_priority(true, false, 9.f, -3.f, true, 1));
    assert(local_shadow_priority(true, false, 25.f, 4.5f, false, 2) < local_shadow_priority(true, false, 16.f, -3.f, true, 1));
    assert(local_shadow_priority(true, false, 16.f, -3.f, true, 1) < local_shadow_priority(true, false, 400.f, 20.f, false, 2));
    assert(local_shadow_priority(true, false, 16.f, 0.f, false, 1) < local_shadow_priority(true, false, 16.f, 0.f, false, 2));
    LocalShadowBudget distant_visible{ 1, 0, 1 };
    assert(distant_visible.reserve(true, true, 400.f, 2.f, true) == 0);
    assert(slots.reserve(true, false, 400.f, 2.f) == -1); // distant point
    assert(slots.reserve(true, true, 4.f, 5.f) == 0);
    assert(slots.reserve(true, true, 9.f, 5.f) == -1);
    assert(slots.reserve(true, false, 9.f, 5.f) == 1);
    assert(slots.reserve(true, false, 16.f, 5.f) == -1);
    ShaderPairCache<int> pair_cache;
    int first = 11, replacement = 22;
    assert(!pair_cache.find("model.vs", "flat.ps"));
    pair_cache.remember("model.vs", "flat.ps", &first);
    for (unsigned i = 0; i < 5000; ++i)
        assert(pair_cache.find("model.vs", "flat.ps") == &first);
    assert(!pair_cache.find("model.vs", "other.ps"));
    for (unsigned i = 0; i < 1000; ++i)
    {
        const xr_string name = "collision_" + xr_to_string(i);
        pair_cache.remember(name.c_str(), "flat.ps", &replacement);
        const int* hit = pair_cache.find("model.vs", "flat.ps");
        assert(!hit || hit == &first);
    }
    pair_cache.clear();
    assert(!pair_cache.find("model.vs", "flat.ps"));
    pair_cache.remember("model.vs", "flat.ps", &replacement);
    assert(pair_cache.find("model.vs", "flat.ps") == &replacement);
    pair_cache.remember("model.vs", "flat.ps", &first, 1);
    assert(pair_cache.find("model.vs", "flat.ps") == &replacement);
    assert(pair_cache.find("model.vs", "flat.ps", 1) == &first);

    const float rotation_rows[]{ 0, 0, 1, .2f, 0, 1, 0, .4f, -1, 0, 0, .6f };
    const auto q = model_rotation_quaternion(rotation_rows);
    assert(std::abs(q[1] - .70710678f) < 1e-5f && std::abs(q[3] - .70710678f) < 1e-5f);
    for (float pos : { 0.f, .2f, .9f, 1.f })
        for (float neg : { 0.f, .3f, .8f, 1.f })
        {
            const float packed = pack_model_hemi(pos, neg);
            assert(std::abs(std::floor(packed) / 1023.f - pos) < .001f);
            assert(std::abs((packed - std::floor(packed)) * 1024.f / 1023.f - neg) < .001f);
        }
    assert(sun_shadow_span(0) == 64.f && sun_shadow_span(1) == 96.f);
    assert(sun_shadow_span(2) == 120.f && sun_shadow_span(4) == 180.f);
    assert(select_level_lightmap("base, color_lmap, hemi_lmap") == "hemi_lmap");
    assert(select_level_lightmap("base, color_lmap, hemi_lmap", true) == "color_lmap");
    assert(select_level_lightmap("base, legacy_lmap") == "legacy_lmap");
    assert(select_level_lightmap("base, legacy_lmap, $null") == "legacy_lmap");
    assert(select_level_lightmap("base").empty());
    {
        constexpr float near_plane = .2f;
        constexpr float leaf = .1f;
        assert(weather_particle_opacity(near_plane, leaf, near_plane) == 0.f);
        assert(weather_particle_opacity(.42f, leaf, near_plane) < .05f);
        assert(weather_particle_opacity(2.f, leaf, near_plane) == 1.f);
        assert(weather_particle_opacity(near_plane, 6.f, near_plane) == 1.f);
        float previous = 0.f;
        for (int step = 0; step <= 200; ++step)
        {
            const float opacity = weather_particle_opacity(step * .01f, leaf, near_plane);
            assert(opacity >= previous && opacity <= 1.f);
            previous = opacity;
        }
    }
    for (unsigned corner = 0; corner < 4; ++corner)
    {
        auto p = particle_sprite_corner(corner, 2, 3, 0);
        assert((p.up > 0) == (p.v == 0));
        assert((p.right > 0) == (p.u == 1));
        auto rotated = particle_sprite_corner(corner, 2, 3, 1.57079632679f);
        assert(std::abs(rotated.right + p.up) < 1e-5f && std::abs(rotated.up - p.right) < 1e-5f);
    }
    std::array<float, 16> a{};
    a[0] = a[5] = a[10] = a[15] = 1;
    auto b = a;
    a[12] = .0001f;
    b[12] = .0002f;
    a[13] = -.0003f;
    b[13] = -.0004f;
    a[14] = 10000.1f / 65535.f;
    b[14] = 10000.3f / 65535.f;
    stabilize_shadow_projection(a.data(), 1024, 65535);
    stabilize_shadow_projection(b.data(), 1024, 65535);
    assert(a == b); // Small camera motion does not slide the shadow texel grid.
    b[12] += .002f;
    stabilize_shadow_projection(b.data(), 1024);
    assert(std::abs(b[12] - a[12] - 2.f / 1024.f) < 1e-6f);
    {
        SunShadowGrid grid;
        const auto sun = grid.raster_direction({ 0.f, -1.f, 0.f }, 2048);
        assert(grid.raster_direction({ .0001f, -1.f, 0.f }, 2048) == sun);
        assert(grid.raster_direction({ .001f, -1.f, 0.f }, 2048) != sun);
        const float camera[]{ 512.f, 0.f, 0.f };
        auto projection = a;
        grid.stabilize(projection.data(), 1024, 65535, camera);
        projection[1] = .00001f;
        projection[13] = -projection[1] * camera[0];
        grid.stabilize(projection.data(), 1024, 65535, camera);
        const float offset = (projection[1] * camera[0] + projection[13]) * 512.f;
        assert(std::abs(offset - std::round(offset)) < 1e-5f);
        const float moved[]{ 513.f, 0.f, 0.f };
        projection[13] = -projection[1] * moved[0];
        grid.stabilize(projection.data(), 1024, 65535, moved);
        const float next = (projection[1] * camera[0] + projection[13]) * 512.f;
        assert(std::abs(next - offset) < 1e-5f);
    }
    for (const auto& direction : {
             std::array<float, 3>{ 0, 1, 0 },
              std::array<float, 3>{ 0, 0, 0 }
    })
    {
        const auto plane = particle_face_basis(direction);
        for (unsigned corner = 0; corner < 4; ++corner)
        {
            const auto vertex = particle_sprite_corner(corner, 2, 3, .7f);
            assert(std::abs(plane.right[1] * vertex.right + plane.up[1] * vertex.up) < 1e-6f);
        }
    }
    apply_vulkan_launch_settings("-cop -android-mobile-preset Minimum -renderer-vulkan");
    for (const char* name : { "ui\\ui_actor_menu", "UI\\ui_font", "intro\\intro_zaton_1", "map\\zaton", "lmap#1", "sky\\sky_1_cube", "wpn\\wpn_crosshair" })
        assert(!world_texture_uses_quality(name));
    assert(world_texture_uses_quality("act\\stalker"));
    assert(g_quality_preset == 0 && render_quality(g_quality_preset).texture_limit == 512);
    apply_vulkan_launch_settings("-android-mobile-preset Low");
    assert(g_quality_preset == 1 && render_quality(g_quality_preset).texture_limit == 512);
    apply_vulkan_launch_settings("-android-mobile-preset LowExtra");
    assert(g_quality_preset == 1);
    apply_vulkan_launch_settings("-android-mobile-preset hIgH");
    assert(g_quality_preset == 3 && render_quality(g_quality_preset).texture_limit == 0);
    apply_vulkan_launch_settings("-vk-detail-distance 999 -vk-anisotropy 999");
    assert(g_detail_radius == 80 && g_texture_anisotropy == 16);
    using xray::render::GetTextureMipSkip;
    const std::pair<xr_string, int> entries[] = { { "stone", 0 }, { "grass", 0 } };
    assert(GetTextureMipSkip(1, "terrain_grass", entries) == 1);
    assert(GetTextureMipSkip(1, "terrain_road", entries) == 0);
    assert(GetTextureMipSkip(1, false) == 0 && GetTextureMipSkip(2, false) == 1);
    assert(GetTextureMipSkip(3, false) == 1 && GetTextureMipSkip(4, false) == 2);
    assert(GetTextureMipSkip(1, true) == 1 && GetTextureMipSkip(3, true) == 2);
    assert(!world_texture_uses_quality("ui\\ui_hud") && !world_texture_uses_quality("lmap#4_2"));
}
