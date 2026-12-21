#include "src/Layers/xrRenderVK/LevelPassGraph.h"
#include "src/Layers/xrRenderVK/TransparentDrawOrder.h"
#include "xrCommon/xr_vector.h"

#include "src/Layers/xrRenderVK/VisibilityTerrain.h"
#include "src/Layers/xrRenderVK/VisibilitySelection.h"
#include "src/Layers/xrRenderVK/HudDrawList.h"
#include "src/Layers/xrRenderVK/HudShadowProjection.h"
#include <cassert>
#include "xrCommon/xr_string.h"

using namespace xray::render::vulkan;

int main()
{
    {
        VisibilitySelection frame;
        frame.reset(101);
        frame.select(28, 68);
        assert(!frame.owns(28, 68)); // no completed resolve
        frame.publish();
        assert(frame.owns(28, 68) && frame.owns(32, 32));
        assert(!frame.owns(27, 68) && !frame.owns(28, 69));
        assert(!frame.owns(0, 0) && !frame.owns(UINT32_MAX, 2));
        frame.reset(101); // different progressive window in this slot
        frame.select(96, 5);
        frame.select(20, UINT32_MAX);
        frame.publish();
        assert(!frame.owns(28, 68) && frame.owns(96, 5));
        frame.reset();
        assert(!frame.owns(96, 5) && !frame.ready());
    }
    {
        struct Model
        {
            void collect_hud_receivers(size_t index, float lod, xr_vector<HudDrawList::Receiver>& out) const
            {
                if (lod > 0)
                    out.push_back({ index, 2 });
            }
        } model;

        struct Draw
        {
            bool hud, first_person_geometry;
            Model* model;
            float sort_distance, opacity{ 1.f }, lod{ 1.f };
        };

        HudDrawList hud;
        using Kind = HudDrawList::Kind;
        hud.add(Kind::Level, 0, 4.f, false);
        hud.add(Kind::Level, 1, 2.f, true);
        hud.add_model(0, Draw{ false, true, &model, 5.f });
        hud.add_model(1, Draw{ true, false, &model, 2.f });
        hud.add_model(2, Draw{ true, true, &model, 3.f });
        hud.add_model(3, Draw{ true, true, &model, 1.f, 0.f });
        hud.add_model(4, Draw{ true, true, &model, 1.f, 1.f, 0.f });
        hud.add(Kind::Particle, 0, 2.f, true);
        hud.add(Kind::Particle, 1, 8.f, true);
        hud.add(Kind::Particle, 2, 2.f, true);
        hud.sort();
        assert(hud.draws.size() == 8 && hud.draws.front().index == 2);
        assert(hud.draws[1].kind == Kind::Level && hud.draws[2].kind == Kind::Model);
        assert(hud.draws[3].kind == Kind::Model && hud.draws[4].kind == Kind::Model);
        assert(hud.draws[5].kind == Kind::Particle && hud.draws[5].index == 1);
        assert(hud.draws[6].kind == Kind::Particle && hud.draws[6].index == 0);
        assert(hud.draws[7].kind == Kind::Particle && hud.draws[7].index == 2);
        assert(hud.receivers.size() == 1 && hud.receivers[0].model == 2 && hud.receivers[0].mesh == 2);
        hud.clear();
        assert(hud.receivers.empty() && hud.draws.empty());
    }
    {
        using Projection = HudShadowProjection;
        using Point = std::array<float, 4>;
        const auto transform = [](const Projection::Matrix& m, const Point& p)
        {
            Point out{};
            for (size_t j = 0; j < 4; ++j)
                for (size_t i = 0; i < 4; ++i)
                    out[j] += m[4 * i + j] * p[i];
            return out;
        };
        VulkanLightSnapshot light;
        light.active = light.shadow = true;
        light.range = 8.f;
        light.position = { 1, 0, -2 };
        Projection a{}, b{};
        a.light_id = 1;
        b.light_id = 2;
        a.influence = b.influence = 1.f;
        assert(a.preferred_to(b, std::nullopt) && !b.preferred_to(a, std::nullopt));
        HudShadowHistory history;
        history.observe(0, { &a, &b, nullptr });
        history.finish(1);
        history.source = b.light_id;
        for (int i = 0; i < 16; ++i)
        {
            history.observe(0, { &a, &b, nullptr });
            history.finish(1);
            a.influence = i % 2 ? 1.05f : .95f;
            assert(b.preferred_to(a, history.source) && !a.preferred_to(b, history.source));
        }
        a.influence = 1.25f;
        assert(a.preferred_to(b, history.source));
        history.observe(0, { &a, &a, nullptr });
        history.finish(1);
        assert(!history.source);
        history.source = a.light_id;
        history.finish(0);
        assert(!history.source);
        assert(a.fit(light, { 1, 2, -1.70f }, .25f));
        assert(b.fit(light, { 1, 2, -1.74f }, .25f, &a.up_axis));
        assert(Projection::dot(a.up_axis, b.up_axis) > .99f);
        Projection projection;
        assert(projection.fit(light, { 1, 0, 2 }, 1.f));
        for (const float z : { 1.f, 3.f })
        {
            const auto v = transform(projection.world_to_light, { 1, 0, z, 1 });
            assert(std::abs(v[2] / v[3] - (z - 1.f) * .5f) < 1e-5f);
        }
        for (float scale : { 1.f, 2.5f })
        {
            Projection::Matrix world{ 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 2, 1 };
            Projection::Matrix hud{ scale, 0, 0, 0, 0, scale, 0, 0, 0, 0, 1, 1, scale, 0, 1.9f, 2 };
            assert(projection.map_camera(hud, world));
            for (float pose : { -.3f, 0.f, .3f })
            {
                const Point point{ pose, .1f, pose * .5f, 1 };
                const auto a = transform(projection.world_to_light, transform(world, point));
                const auto b = transform(projection.clip_to_light, transform(hud, point));
                for (unsigned j = 0; j < 4; ++j)
                    assert(std::abs(a[j] - b[j]) < 1e-4f);
            }
            assert(!projection.map_camera({}, world));
        }
        light.type = VulkanLightType::Spot;
        light.direction = { 0, 0, -1 };
        assert(!projection.fit(light, { 1, 0, 2 }, 1.f));
        light.direction = { 0, 0, 1 };
        assert(projection.fit(light, { 1, 0, 2 }, 1.f));
        assert(!projection.fit(light, { 1, 0, 10 }, 1.f));
        assert(!projection.fit(light, light.position, 1.f));
        light.active = false;
        assert(!projection.fit(light, { 1, 0, 2 }, 1.f));
    }
    LevelPassGraph graph;
    xr_string error;
    LevelPassSelection base;
    base.mode = SurfaceMode::Opaque;
    base.lightmapped = true;
    assert(build_level_pass_graph(base, graph, error));
    assert(graph.count == 1);
    assert(graph.passes[0].fragment == "vk\\level_lightmap.ps");
    assert(graph.passes[0].textures == (BaseRole | LightmapRole));
    base.surface_roles = BumpRole | BumpAuxRole | NormalRole | GlossRole | EmissiveRole;
    assert(build_level_pass_graph(base, graph, error));
    assert((graph.passes[0].textures & base.surface_roles) == base.surface_roles);
    base.surface_roles = 0;
    assert(graph.passes[0].depth_test && graph.passes[0].depth_write);
    base.surface_roles = BumpAuxRole;
    assert(!build_level_pass_graph(base, graph, error));
    assert(error.find("BumpAux texture without Bump") != xr_string::npos);
    base.surface_roles = 0;

    // World S_SET uses its own depth-tested forward shaders and blend factors.
    base = {};
    base.mode = SurfaceMode::Transparent;
    base.screen_blend = 0;
    assert(build_level_pass_graph(base, graph, error));
    assert(graph.passes[0].vertex == "vk\\level_opaque.vs" &&
        graph.passes[0].fragment == "vk\\world_set_set.ps" &&
        graph.passes[0].blend == LevelPassBlend::Replace &&
        graph.passes[0].depth_test &&
        graph.passes[0].depth_write);
    base.screen_blend = 1;
    assert(build_level_pass_graph(base, graph, error));
    assert(graph.passes[0].vertex == "vk\\level_opaque.vs" &&
        graph.passes[0].fragment == "vk\\world_set_blended.ps" &&
        graph.passes[0].blend == LevelPassBlend::Alpha);
    for (int blend = 2; blend <= 4; ++blend)
    {
        base.screen_blend = blend;
        assert(build_level_pass_graph(base, graph, error));
        assert(graph.count == 1 && graph.passes[0].vertex == "vk\\level_opaque.vs");
        assert(graph.passes[0].fragment ==
            (blend == 2        ? "vk\\world_set_additive.ps" :
                    blend == 3 ? "vk\\world_set_multiply.ps" :
                                 "vk\\world_set_multiply_2x.ps"));
        assert(graph.passes[0].blend == (blend == 2 ? LevelPassBlend::Additive : blend == 3 ? LevelPassBlend::Multiply : LevelPassBlend::Multiply2x));
        assert(graph.passes[0].target == LevelPassTarget::Forward && graph.passes[0].depth_test && !graph.passes[0].depth_write);
    }
    base.fog = true;
    assert(!build_level_pass_graph(base, graph, error));
    assert(error.find("S_SET blending") != xr_string::npos);
    base.fog = false;
    for (int blend = 7; blend <= 9; ++blend)
    {
        base.screen_blend = blend;
        assert(build_level_pass_graph(base, graph, error));
        assert(graph.passes[0].vertex == "vk\\level_opaque.vs");
        assert(graph.passes[0].fragment == (blend == 7 ? "vk\\world_set_set_2r.ps" : blend == 8 ? "vk\\world_set_blend_2r.ps" : "vk\\world_set_blend_4r.ps"));
        assert(graph.passes[0].blend == (blend == 7 ? LevelPassBlend::Replace : LevelPassBlend::Alpha));
        assert(graph.passes[0].depth_test && !graph.passes[0].depth_write);
    }
    base = {};
    base.mode = SurfaceMode::Opaque;
    base.lightmapped = true;

    base.detail = true;
    base.mode = SurfaceMode::Transparent;
    assert(build_level_pass_graph(base, graph, error));
    assert(graph.passes[0].fragment == "vk\\level_detail_blended.ps");
    assert(graph.passes[0].target == LevelPassTarget::Forward);
    assert(graph.passes[0].blend == LevelPassBlend::Alpha);
    assert(graph.passes[0].depth_test && !graph.passes[0].depth_write);
    assert(graph.passes[0].textures == (BaseRole | LightmapRole | DetailRole));
    base.lightmapped = false;
    assert(build_level_pass_graph(base, graph, error));
    assert(graph.passes[0].fragment == "vk\\level_detail_unlit_blended.ps");
    base.mode = SurfaceMode::AlphaTest;
    assert(build_level_pass_graph(base, graph, error));
    assert(graph.passes[0].fragment == "vk\\level_detail_unlit_cutout.ps");
    assert(graph.passes[0].depth_write);

    for (bool detail : { false, true })
    {
        assert(build_vegetation_pass_graph(SurfaceMode::Transparent, detail, 0, graph, error));
        assert(graph.count == 1 && graph.passes[0].target == LevelPassTarget::Forward);
        assert(graph.passes[0].depth_test && !graph.passes[0].depth_write);
        assert(graph.passes[0].blend == LevelPassBlend::Alpha);
        assert(graph.passes[0].vertex == "vk\\level_detail_blended.vs");
        assert(graph.passes[0].fragment == (detail ? "vk\\level_vegetation_detail_blended.ps" : "vk\\level_vegetation_blended.ps"));
        assert(graph.passes[0].textures == (BaseRole | (detail ? DetailRole : 0)));
        assert(build_vegetation_pass_graph(SurfaceMode::AlphaTest, detail, 0, graph, error));
        assert(graph.passes[0].depth_test && graph.passes[0].depth_write);
        assert(graph.passes[0].fragment == (detail ? "vk\\level_detail_unlit_cutout.ps" : "vk\\level_cutout.ps"));
    }

    base = {};
    base.mode = SurfaceMode::Opaque;
    base.lightmapped = true;
    base.environment = true;
    base.laemb = true;
    assert(build_level_pass_graph(base, graph, error));
    assert(graph.count == 2);
    assert(graph.passes[0].fragment == "vk\\level_laemb_base.ps");
    assert(graph.passes[0].textures == (BaseRole | LightmapRole | EnvironmentRole));
    assert(graph.passes[1].fragment == "vk\\level_laemb_multiply.ps");
    assert(graph.passes[1].blend == LevelPassBlend::Multiply2x);
    assert(graph.passes[1].previous_color_pass == 0);
    assert(graph.passes[1].depth_test && !graph.passes[1].depth_write);
    assert(supports_shared_geometry_passes(graph));
    LevelPassGraph single_pass;
    assert(build_level_pass_graph(LevelPassSelection{ SurfaceMode::Opaque }, single_pass, error));
    assert(supports_shared_geometry_passes(single_pass));
    LevelPassGraph invalid = graph;
    invalid.passes[1].previous_color_pass = -1;
    assert(!validate_level_pass_graph(invalid, error) && error.find("pass 1 missing ordered previous-color") != xr_string::npos);
    assert(!supports_shared_geometry_passes(invalid));
    invalid = graph;
    invalid.passes[1].target = LevelPassTarget::Forward;
    assert(!validate_level_pass_graph(invalid, error) && error.find("pass 1 previous-color blend") != xr_string::npos);
    invalid = graph;
    invalid.passes[1].depth_write = true;
    assert(!validate_level_pass_graph(invalid, error) && error.find("pass 1 previous-color blend") != xr_string::npos);
    invalid = graph;
    invalid.passes[1].textures = 0;
    assert(!validate_level_pass_graph(invalid, error) && error.find("pass 1 missing shader or base") != xr_string::npos);
    base.mode = SurfaceMode::Transparent;
    assert(!build_level_pass_graph(base, graph, error));
    assert(graph.count == 0 && error.find("incompatible") != xr_string::npos);

    base = {};
    base.mode = SurfaceMode::Opaque;
    base.terrain = true;
    base.lightmapped = true;
    assert(build_level_pass_graph(base, graph, error));
    assert(graph.count == 1);
    assert(graph.passes[0].textures == (BaseRole | LightmapRole | MaskRole | TerrainRRole | TerrainGRole | TerrainBRole | TerrainARole));
    {
        using T = VisibilityTerrain;
        namespace ids = xray::render::visibility;
        xr_vector<ids::DrawEntry> entries(4);
        VisibilityTerrainRow row{};
        row.slots.fill(UINT32_MAX);
        row.slots[T::MASK] = 17;
        row.flags = 0x800000;
        row.store(entries[3]);
        for (uint32_t lod = 0; lod < 2; ++lod)
        {
            auto& draw = entries[1 + lod];
            draw.first_index = 9 + 12 * lod;
            draw.index_count = 12;
            VisibilityTerrainRow::link(draw, 3);
            const auto id = ids::pack_id(1 + lod, 3);
            assert(ids::entry_index(id) == 1 + lod && ids::triangle_index(id) == 3);
            assert(entries[ids::entry_index(id)].detail_slot == 3);
            assert(visibility_cluster_range(9, 12 * lod, draw.index_count, 33));
            assert(draw.first_index + ids::triangle_index(id) * 3 == 18 + 12 * lod);
        }
        assert(entries[0].detail_mode != VisibilityTerrainRow::TAG);
        VisibilityTerrainRow decoded{};
        std::memcpy(static_cast<void*>(&decoded), &entries[3], sizeof(decoded));
        assert(decoded.tag == VisibilityTerrainRow::TAG && decoded.flags == row.flags && decoded.slots == row.slots);
        assert(!visibility_cluster_range(9, 12, 12, 32));
        assert(!visibility_cluster_range(UINT32_MAX, 1, 3, UINT32_MAX));
        assert(!visibility_cluster_range(0, 0, 387, 400));
        assert(!visibility_cluster_range(0, 0, 4, 400));
        auto terrain = graph;
        std::array<xr_string, T::SLOTS> names{};
        for (unsigned i = 0; i < 7; ++i)
            names[i] = "texture";
        const auto full = visibility_terrain(terrain, 0xffffffu, true, true, 4.f);
        assert(full.variant == T::Variant::Full && !full.complete(names));
        assert(T::uv(T::MASK) == T::UV::Base && T::uv(T::LIGHTMAP) == T::UV::Base);
        assert(T::clamp(T::LIGHTMAP) && !T::clamp(T::MASK));
        assert(T::linear(T::NORMAL) && T::linear(T::HEIGHT) && !T::linear(T::DIFFUSE));
        for (unsigned i = 0; i < T::SLOTS; ++i)
        {
            assert(full.needs(i) == (i != 9 && i != 10 && i != 36));
            if (full.needs(i))
                names[i] = "texture";
        }
        assert(full.complete(names));
        for (unsigned layer = 0; layer < 4; ++layer)
        {
            const auto one = visibility_terrain(terrain, (1u | 1u << 20) << layer, false, false, 1.f);
            assert(one.needs(T::BUMP + layer) && one.needs(T::AUX + layer) && one.needs(T::HEIGHT + layer));
            assert(!one.needs(T::PBR + layer) && !one.needs(T::BASE_BUMP));
            assert(T::uv(T::DIFFUSE + layer) == T::UV::ScaledDetail);
            names[T::AUX + layer].clear();
            assert(!one.complete(names));
            names[T::AUX + layer] = "texture";
        }
        terrain.passes[0].fragment = "vk\\level_terrain_legacy.ps";
        assert(visibility_terrain(terrain, 15, true, false, 1.f).variant == T::Variant::Legacy);
        assert(!visibility_terrain(terrain, 16, false, false, 1.f).complete(names));
        terrain.passes[0].fragment = "vk\\level_terrain_no_base_bump.ps";
        assert(visibility_terrain(terrain, 0, false, false, 1.f).variant == T::Variant::FlatBase);
        assert(!visibility_terrain(terrain, 0, true, false, 1.f).complete(names));
        terrain.passes[0].textures |= DetailRole;
        assert(!visibility_terrain(terrain, 0, false, false, 1.f).complete(names));
        terrain = graph;
        terrain.count = 2;
        assert(!visibility_terrain(terrain, 0, false, false, 1.f).complete(names));
    }
    base.lightmapped = false;
    assert(!build_level_pass_graph(base, graph, error));
    base.lightmapped = true;
    base.mode = SurfaceMode::Transparent;
    assert(!build_level_pass_graph(base, graph, error));

    base = {};
    base.mode = SurfaceMode::Opaque;
    assert(build_level_pass_graph(base, graph, error));
    assert(xr_string(graph.passes[0].vertex_for_visual(false, 7)) == "vk\\tree_opaque.vs");
    assert(xr_string(graph.passes[0].vertex_for_visual(true, 7)) == "vk\\progressive_opaque.vs");
    base.object_lod = true;
    base.mode = SurfaceMode::AlphaTest;
    assert(build_level_pass_graph(base, graph, error));
    assert(graph.passes[0].vertex == "vk\\level_tree_s.vs" &&
        graph.passes[0].fragment == "vk\\level_cutout.ps" &&
        xr_string(graph.passes[0].vertex_for_visual(false, 7)) == "vk\\level_tree_s.vs" &&
        xr_string(graph.passes[0].vertex_for_visual(true, 7)) == "vk\\level_tree_s.vs");

    RenderPassGraph common;
    RenderPassSelection object_lod{ RenderConsumer::Model, SurfaceMode::AlphaTest };
    object_lod.double_sided = object_lod.object_lod = true;
    assert(build_render_pass_graph(object_lod, common, error));
    assert(common.passes[0].vertex == "vk\\object_tree_s.vs" && common.passes[0].fragment == "vk\\object_cutout.ps");
    object_lod.animated = true;
    object_lod.skin_weights = 2;
    assert(!build_render_pass_graph(object_lod, common, error) && error.find("static two-sided") != xr_string::npos);
    assert(build_render_pass_graph({ RenderConsumer::Model, SurfaceMode::Opaque }, common, error));
    assert(common.passes[0].target == LevelPassTarget::GBuffer);
    assert(common.passes[0].fragment == "vk\\object_opaque.ps");
    assert(!build_render_pass_graph({ RenderConsumer::Model, SurfaceMode::Opaque, false, false, true }, common, error));
    assert(error.find("does not sample environment") != xr_string::npos);
    assert(!build_render_pass_graph({ RenderConsumer::Model, SurfaceMode::Opaque, false, true, true, false, 2 }, common, error));
    assert(error.find("does not sample environment") != xr_string::npos);
    assert(build_render_pass_graph({ RenderConsumer::Model, SurfaceMode::Transparent, false, true, true, false, 2 }, common, error));
    assert(common.passes[0].fragment == "vk\\skinned_environment.ps");
    assert(build_render_pass_graph({ RenderConsumer::Model, SurfaceMode::Transparent, true, true, true, false, 2 }, common, error));
    assert(common.count == 1 &&
        common.passes[0].target == LevelPassTarget::Hud &&
        common.passes[0].vertex == "vk\\hud_skinned_2.vs" &&
        common.passes[0].fragment == "vk\\skinned_hud_model_environment.ps");
    const char* world_model_fragments[]{ "set", "blended", "additive", "multiply", "multiply_2x", "alpha_add", "wallmark_multiply_2x", "set_2r", "blend_2r",
        "blend_4r" };
    for (int blend = 0; blend <= 9; ++blend)
    {
        RenderPassSelection model_set{ RenderConsumer::Model, SurfaceMode::Transparent };
        model_set.screen_blend = blend;
        assert(build_render_pass_graph(model_set, common, error));
        assert(common.count == 1 &&
            common.passes[0].target == LevelPassTarget::Forward &&
            common.passes[0].depth_test &&
            common.passes[0].depth_write == (blend == 0) &&
            common.passes[0].vertex == "vk\\object_blended.vs" &&
            common.passes[0].fragment == xr_string("vk\\model_set_") + world_model_fragments[blend] + ".ps");
        model_set.animated = true;
        model_set.skin_weights = 2;
        assert(build_render_pass_graph(model_set, common, error));
        assert(common.passes[0].vertex == "vk\\skinned_2.vs");
        model_set.hud = true;
        assert(build_render_pass_graph(model_set, common, error));
        assert(common.passes[0].target == LevelPassTarget::Hud &&
            common.passes[0].depth_test &&
            common.passes[0].depth_write == (blend == 0) &&
            common.passes[0].vertex == "vk\\hud_skinned_2.vs" &&
            common.passes[0].fragment == xr_string("vk\\hud_model_set_") + world_model_fragments[blend] + ".ps");
        model_set.animated = false;
        assert(build_render_pass_graph(model_set, common, error));
        assert(common.passes[0].vertex == "vk\\object_blended.vs");
    }
    assert(build_render_pass_graph({ RenderConsumer::Model, SurfaceMode::Opaque, false, false, false, false, 0, 1, 0, true }, common, error));
    assert(common.passes[0].fragment == "vk\\object_detail_opaque.ps");
    assert(common.passes[0].textures & DetailRole);
    assert(build_render_pass_graph({ RenderConsumer::Model, SurfaceMode::AlphaTest, false, true, false, false, 2, 1, 0, true }, common, error));
    assert(common.passes[0].fragment == "vk\\skinned_detail_cutout.ps");
    assert(build_render_pass_graph({ RenderConsumer::Model, SurfaceMode::Transparent, false, false, false, true, 0, 1, 0, true }, common, error));
    assert(common.passes[0].fragment == "vk\\object_detail_double_sided_blended.ps");
    assert(!build_render_pass_graph({ RenderConsumer::Model, SurfaceMode::Transparent, false, false, true, false, 0, 1, 0, true }, common, error));
    assert(error.find("diffuse detail with environment") != xr_string::npos);
    assert(build_render_pass_graph({ RenderConsumer::Model, SurfaceMode::AlphaTest, false, true, false, false, 2 }, common, error));
    assert(common.passes[0].vertex == "vk\\skinned_2.vs");
    assert(common.passes[0].fragment == "vk\\skinned_cutout.ps");
    assert(build_render_pass_graph({ RenderConsumer::Model, SurfaceMode::Opaque, true, true, false, false, 4 }, common, error));
    assert(common.passes[0].target == LevelPassTarget::Hud);
    assert(common.passes[0].vertex == "vk\\hud_skinned_4.vs");
    assert(!build_render_pass_graph({ RenderConsumer::Model, SurfaceMode::Opaque, false, true, false, false, 0 }, common, error));
    assert(common.count == 0);
    assert(build_render_pass_graph({ RenderConsumer::Particle, SurfaceMode::Transparent, true, false, false, false, 0, 5 }, common, error));
    assert(common.passes[0].vertex == "vk\\particle_sprite.vs");
    assert(common.passes[0].fragment == "vk\\particle_hud_alpha_add.ps");
    assert(common.passes[0].textures & EmissiveRole);
    assert(common.passes[0].target == LevelPassTarget::Hud);
    assert(build_render_pass_graph({ RenderConsumer::Ui, SurfaceMode::Transparent }, common, error));
    assert(common.passes[0].target == LevelPassTarget::Ui);
    assert(!common.passes[0].depth_test);
    for (SurfaceMode mode : { SurfaceMode::Opaque, SurfaceMode::AlphaTest, SurfaceMode::Transparent })
        for (bool animated : { false, true })
        {
            assert(build_render_pass_graph({ RenderConsumer::Model, mode, false, animated, false, false, static_cast<uint8_t>(animated ? 1 : 0) }, common, error));
            assert(common.count == 1);
            assert(common.passes[0].target == (mode == SurfaceMode::Transparent ? LevelPassTarget::Forward : LevelPassTarget::GBuffer));
            assert(common.passes[0].depth_write == (mode != SurfaceMode::Transparent));
            assert(build_render_pass_graph({ RenderConsumer::Model, mode, true, animated, false, false, static_cast<uint8_t>(animated ? 1 : 0) }, common, error));
            const auto& weapon = common.passes[0];
            assert(weapon.target == LevelPassTarget::Hud && weapon.depth_test);
            if (mode == SurfaceMode::Opaque)
            {
                assert(weapon.blend == LevelPassBlend::Replace && weapon.depth_write);
                assert(!weapon.vertex.empty() && weapon.fragment == (animated ? "vk\\skinned_priority_opaque.ps" : "vk\\hud_model_set_set.ps"));
            }
            else
                assert(weapon.blend == LevelPassBlend::Alpha);
        }
    for (int blend = 0; blend <= 5; ++blend)
        for (bool hud : { false, true })
        {
            assert(build_render_pass_graph({ RenderConsumer::Particle, SurfaceMode::Transparent, hud, false, false, false, 0, blend }, common, error));
            assert(common.passes[0].fragment.find(hud ? "particle_hud_" : "particle_world_") != xr_string::npos);
            assert(common.passes[0].target == (!hud && blend == 0 ? LevelPassTarget::GBuffer : hud ? LevelPassTarget::Hud : LevelPassTarget::Forward));
            if (!hud && blend == 0)
                assert(common.passes[0].fragment == "vk\\particle_world_deferred.ps");
            assert(common.passes[0].blend ==
                (blend == 0        ? LevelPassBlend::Replace :
                        blend == 2 ? LevelPassBlend::Additive :
                        blend == 3 ? LevelPassBlend::Multiply :
                        blend == 4 ? LevelPassBlend::Multiply2x :
                        blend == 5 ? LevelPassBlend::AlphaAdd :
                                     LevelPassBlend::Alpha));
            assert(common.passes[0].depth_write == (blend == 0));
            assert(build_render_pass_graph({ RenderConsumer::Particle, SurfaceMode::Transparent, hud, false, false, false, 0, blend, 0, false, -1, true },
                common, error));
            assert(common.passes[0].depth_test && common.passes[0].depth_write == (blend == 0));
            assert(common.passes[0].fragment ==
                (hud ? xr_string("vk\\hud_particle_screen_") +
                            (blend == 0        ? "set" :
                                    blend == 1 ? "blended" :
                                    blend == 2 ? "additive" :
                                    blend == 3 ? "multiply" :
                                    blend == 4 ? "multiply_2x" :
                                                 "alpha_add") +
                            ".ps" :
                        blend == 0 ? "vk\\world_set_set.ps" :
                        blend == 1 ? "vk\\world_set_blended.ps" :
                        blend == 5 ? "vk\\glow_alpha_add.ps" :
                                     xr_string("vk\\particle_world_") +
                            (blend == 2        ? "additive" :
                                    blend == 3 ? "multiply" :
                                                 "multiply_2x") +
                            ".ps"));
        }
    for (int blend = 0; blend <= 9; ++blend)
    {
        assert(build_render_pass_graph({ RenderConsumer::Ui, SurfaceMode::Transparent, false, false, false, false, 0, blend }, common, error));
        assert(common.passes[0].target == LevelPassTarget::Ui);
        assert(common.passes[0].blend ==
            (blend == 0 || blend == 7        ? LevelPassBlend::Replace :
                    blend == 2               ? LevelPassBlend::Additive :
                    blend == 3               ? LevelPassBlend::Multiply :
                    blend == 4 || blend == 6 ? LevelPassBlend::Multiply2x :
                    blend == 5               ? LevelPassBlend::AlphaAdd :
                                               LevelPassBlend::Alpha));
    }
    assert(!build_render_pass_graph({ RenderConsumer::Ui, SurfaceMode::Transparent, false, false, false, false, 0, 10 }, common, error));
    assert(error.find("S_SET Blending") != xr_string::npos);
    assert(!build_render_pass_graph({ RenderConsumer::Model, SurfaceMode::Opaque, false, false, false, false, 0, 1, BumpAuxRole }, common, error));
    assert(error.find("BumpAux texture without Bump") != xr_string::npos);
    for (SurfaceMode mode : { SurfaceMode::Opaque, SurfaceMode::AlphaTest, SurfaceMode::Transparent })
        for (uint16_t roles : { uint16_t(BumpRole | BumpAuxRole | GlossRole), uint16_t(NormalRole | GlossRole), uint16_t(EmissiveRole) })
        {
            assert(build_render_pass_graph({ RenderConsumer::Model, mode, false, false, false, false, 0, 1, roles }, common, error));
            assert((common.passes[0].textures & roles) == roles);
        }

    // Three overlapping translucent quads stand for a grass detail, an OGF
    // model and a particle. The real forward recorder uses this exact sort;
    // its stable tie rule also keeps repeated frames deterministic.
    const auto secondary = secondary_opaque_level_graph(NormalRole | GlossRole);
    assert(validate_level_pass_graph(secondary, error));
    assert(secondary.count == 1 &&
        secondary.passes[0].target == LevelPassTarget::Forward &&
        secondary.passes[0].blend == LevelPassBlend::Replace &&
        secondary.passes[0].depth_test &&
        secondary.passes[0].depth_write &&
        (secondary.passes[0].textures & (NormalRole | GlossRole)) == (NormalRole | GlossRole));
    const auto secondary_lightmap = secondary_opaque_level_graph(NormalRole, true);
    assert(validate_level_pass_graph(secondary_lightmap, error));
    assert(secondary_lightmap.passes[0].fragment == "vk\\level_priority_lightmap.ps" && (secondary_lightmap.passes[0].textures & LightmapRole));
    xr_vector<TransparentDrawRef> overlap = {
        {  4.f, false, 0, false,  true },
        { 16.f, false, 1, false, false },
        {  9.f,  true, 2, false, false },
        {  9.f, false, 3,  true, false },
    };
    sort_transparent_draws(overlap);
    assert(overlap[0].index == 1 && overlap[1].index == 2 && overlap[2].index == 3 && overlap[3].index == 0);
    xr_vector<TransparentDrawRef> priority_overlap = {
        { 100.f, false, 0, true, false, 3 },
        {   1.f, false, 1, true, false, 2 },
        {   5.f, false, 2, true, false, 2 },
        {   2.f, false, 3, true, false, 1 },
    };
    sort_transparent_draws(priority_overlap);
    assert(priority_overlap[0].index == 3 && priority_overlap[1].index == 2 && priority_overlap[2].index == 1 && priority_overlap[3].index == 0);
    // Alpha compositing a solid red model behind half-transparent blue
    // particle and green grass yields all three channels at this pixel.
    float pixel[3]{};
    for (const auto& draw : overlap)
    {
        const float color[3] = { draw.model ? 1.f : 0.f, draw.detail ? 1.f : 0.f, draw.particle ? 1.f : 0.f };
        for (int channel = 0; channel < 3; ++channel)
            pixel[channel] = color[channel] * .5f + pixel[channel] * .5f;
    }
    assert(pixel[0] == .125f && pixel[1] == .5f && pixel[2] == .25f);
}
