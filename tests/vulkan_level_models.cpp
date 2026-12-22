#include "src/Layers/xrRenderVK/LevelModels.h"
#include "xrCommon/xr_string.h"
#include "src/Layers/xrRenderVK/VisualCatalog.h"
#include "src/Layers/xrRenderVK/SpecialVisuals.h"
#include "src/Layers/xrRenderVK/PackedLevelGeometry.h"
#include "xrCommon/xr_vector.h"

#include <cassert>
#include <cstring>
#include <limits>

using namespace xray::render::vulkan;
using Bytes = xr_vector<uint8_t>;

static void writeU32(Bytes& data, uint32_t value)
{
    for (unsigned i = 0; i < 4; ++i)
        data.push_back(uint8_t(value >> (8 * i)));
}

static void writeU16(Bytes& data, uint16_t value)
{
    data.push_back(uint8_t(value));
    data.push_back(uint8_t(value >> 8));
}

static void writeF32(Bytes& data, float value)
{
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    writeU32(data, bits);
}

static void decl(Bytes& data, uint16_t offset, uint8_t type, uint8_t usage, uint8_t index = 0)
{
    data.insert(data.end(), { 0, 0, uint8_t(offset), uint8_t(offset >> 8), type, 0, usage, index });
}

static void part(Bytes& data, uint32_t id, const Bytes& value)
{
    writeU32(data, id);
    writeU32(data, static_cast<uint32_t>(value.size()));
    data.insert(data.end(), value.begin(), value.end());
}

int main()
{
    PackedLevelGeometry packed;
    LevelModel first, second;
    first.vertices.resize(3);
    first.vertices[1].uv[0] = .375f;
    first.vertices[1].normal[2] = 1.f;
    first.indices = { 0, 1, 2 };
    second.vertices.resize(4);
    second.indices = { 0, 2, 3, 0, 1, 2 };
    uint32_t vertex_base = 0, index_base = 0;
    xr_string packing_error;
    assert(packed.append(first, vertex_base, index_base, packing_error));
    assert(vertex_base == 0 && index_base == 0);
    assert(!packed.would_flush(second));
    assert(packed.append(second, vertex_base, index_base, packing_error));
    assert(vertex_base == 3 && index_base == 3 && packed.indices[index_base + 2] == 3 && packed.vertices[1].uv[0] == .375f && packed.vertices[1].normal[2] == 1.f);
    // Slide windows add their local first index to index_base, whereas
    // vertex_base stays at the beginning of the mesh.
    assert(packed.indices[index_base + 3] == 0);
    packed.reset();
    assert(packed.vertices.empty() && packed.indices.empty());
    assert(packed.append(first, vertex_base, index_base, packing_error, true));
    assert(packed.append(second, vertex_base, index_base, packing_error));
    assert(vertex_base == 3 && index_base == 0);
    assert(packed.append(second, vertex_base, index_base, packing_error, true));
    assert(vertex_base == 7 && index_base == 3);
    assert(packed.compact_indices[index_base + 2] == 3 && packed.indices[2] == 3);
    LevelModel wide;
    wide.vertices.resize(65537);
    wide.indices = { 0, 65535, 65536 };
    assert(!PackedLevelGeometry::fits_compact_indices(wide));
    assert(!packed.append(wide, vertex_base, index_base, packing_error, true));
    assert(packed.append(wide, vertex_base, index_base, packing_error));
    assert(vertex_base == 11 && index_base == 6 && packed.indices[index_base + 2] == 65536);
    packed.reset();
    assert(packed.compact_indices.empty() && packed.indices.empty());

    Bytes shaders{ 1, 0, 0, 0 };
    const char material[] = "def_shaders\\default/concrete";
    shaders.insert(shaders.end(), material, material + sizeof(material));
    Bytes vb;
    writeU32(vb, 1);
    decl(vb, 0, 2, 0);
    decl(vb, 12, 2, 3);
    decl(vb, 24, 1, 5);
    vb.insert(vb.end(), { 0xff, 0, 0, 0, 17, 0, 0, 0 });
    writeU32(vb, 3);
    for (int i = 0; i < 3; ++i)
    {
        float vertex[]{ float(i), 0, 0, 0, 0, 1, float(i) / 2, 0 };
        const auto* bytes = reinterpret_cast<const uint8_t*>(vertex);
        vb.insert(vb.end(), bytes, bytes + sizeof(vertex));
    }
    Bytes ib;
    writeU32(ib, 1);
    writeU32(ib, 3);
    ib.insert(ib.end(), { 0, 0, 1, 0, 2, 0 });
    Bytes visual, header(44, 0), container;
    header[0] = 4; // xrOGF_FormatVersion, MT_NORMAL, shader index zero
    part(visual, 1, header);
    writeU32(container, 0);
    writeU32(container, 0);
    writeU32(container, 3);
    writeU32(container, 0);
    writeU32(container, 0);
    writeU32(container, 3);
    part(visual, 21, container);
    Bytes visuals;
    part(visuals, 0, visual);
    auto input = [](const Bytes& bytes)
    {
        return LevelBytes{ bytes.data(), bytes.size() };
    };
    LevelModelData result;
    xr_string error;
    // Every game profile may carry either declaration in a modded archive.
    // Keep the format decision tied to the bytes rather than the game name.
    const Bytes level_header{ 14, 0, 1, 0 };
    for (auto profile : { LevelGameProfile::SoC, LevelGameProfile::CS, LevelGameProfile::CoP })
    {
        for (const bool use_packed : { false, true })
        {
            Bytes profile_vb = vb;
            if (use_packed)
            {
                profile_vb.clear();
                writeU32(profile_vb, 1);
                decl(profile_vb, 0, 2, 0);
                decl(profile_vb, 12, 4, 3);
                decl(profile_vb, 16, 4, 6);
                decl(profile_vb, 20, 4, 7);
                decl(profile_vb, 24, 6, 5);
                profile_vb.insert(profile_vb.end(), { 0xff, 0, 0, 0, 17, 0, 0, 0 });
                writeU32(profile_vb, 3);
                for (unsigned v = 0; v < 3; ++v)
                {
                    writeF32(profile_vb, float(v));
                    writeF32(profile_vb, 0);
                    writeF32(profile_vb, 0);
                    writeU32(profile_vb, 0x008080ffu | ((v * 127u) << 24));
                    writeU32(profile_vb, 0x7f000000);
                    writeU32(profile_vb, 0x3f000000);
                    writeU16(profile_vb, 1024);
                    writeU16(profile_vb, uint16_t(-1024));
                }
            }
            assert(load_game_level_models(profile, input(level_header), input(shaders), input(profile_vb), input(ib), input(visuals), result, error));
            assert(result.models.size() == 1 && result.materials[0].textures == "concrete");
            if (use_packed)
            {
                // Identical normals can face the sky indoors and outdoors.
                for (unsigned v = 0; v < 3; ++v)
                    assert(std::abs(result.models[0].vertices[v].baked[3] - float(v * 127) / 255.f) < 1e-6f);
                assert(result.models[0].vertices[0].uv[0] > 1.f);
                assert(result.models[0].vertices[0].uv[1] < -0.999f);
            }
            auto truncated = profile_vb;
            truncated.pop_back();
            assert(!load_game_level_models(profile, input(level_header), input(shaders), input(truncated), input(ib), input(visuals), result, error));
            assert(error.find(level_profile_name(profile)) != xr_string::npos && error.find("level.geom") != xr_string::npos);
            assert(result.models.size() == 1);
            assert(!load_game_level_models(profile, input(Bytes{ 13, 0, 1, 0 }), input(shaders), input(profile_vb), input(ib), input(visuals), result, error));
            assert(error.find("header") != xr_string::npos);
            assert(!load_game_level_models(profile, input(level_header), {}, input(profile_vb), input(ib), input(visuals), result, error));
            assert(error.find("shader") != xr_string::npos);
        }
        for (uint8_t quality = 0; quality <= 2; ++quality)
        {
            const Bytes accepted_header{ 14, 0, quality, 0 };
            assert(load_game_level_models(profile, input(accepted_header), input(shaders), input(vb), input(ib), input(visuals), result, error));
            assert(result.profile == profile);
            assert(result.models[0].material == 0 && result.models[0].indices[2] == 2);
        }
        for (const Bytes& rejected_header : {
                 Bytes{ 13, 0, 1, 0 },
                 Bytes{ 15, 0, 1, 0 },
                 Bytes{ 14, 0, 3, 0 }
        })
        {
            assert(!load_game_level_models(profile, input(rejected_header), input(shaders), input(vb), input(ib), input(visuals), result, error));
            assert(error.find(level_profile_name(profile)) != xr_string::npos && error.find("unsupported version=") != xr_string::npos);
        }
    }
    // A repeated TEXCOORD0 would silently replace the first UV declaration;
    // a sparse/invalid material ID must identify its visual and shader table.
    Bytes duplicate_uv;
    writeU32(duplicate_uv, 1);
    decl(duplicate_uv, 0, 2, 0);
    decl(duplicate_uv, 12, 2, 3);
    decl(duplicate_uv, 24, 1, 5);
    decl(duplicate_uv, 24, 1, 5);
    duplicate_uv.insert(duplicate_uv.end(), { 0xff, 0, 0, 0, 17, 0, 0, 0 });
    writeU32(duplicate_uv, 3);
    duplicate_uv.insert(duplicate_uv.end(), vb.end() - 3 * 32, vb.end());
    assert(!load_level_models(input(shaders), input(duplicate_uv), input(ib), input(visuals), result, error));
    assert(error.find("duplicate vertex semantic=TEXCOORD0 buffer=0") != xr_string::npos);
    Bytes invalid_material_visual = visual, invalid_material_visuals;
    invalid_material_visual[8 + 2] = 7; // OGF header material ID, no matching shader table entry.
    part(invalid_material_visuals, 0, invalid_material_visual);
    assert(!load_game_level_models(LevelGameProfile::CoP, input(Bytes{ 14, 0, 1, 0 }), input(shaders), input(vb), input(ib), input(invalid_material_visuals),
        result, error));
    assert(error.find("visual id=0 type=0 material_id=7") != xr_string::npos && error.find("invalid material ID") != xr_string::npos);
    Bytes sparse_shaders;
    writeU32(sparse_shaders, 8);
    sparse_shaders.insert(sparse_shaders.end(), 7, 0);
    const char sparse_name[] = "mod\\arbitrary_shader/mod\\arbitrary_texture";
    sparse_shaders.insert(sparse_shaders.end(), sparse_name, sparse_name + sizeof(sparse_name));
    for (auto profile : { LevelGameProfile::SoC, LevelGameProfile::CS, LevelGameProfile::CoP })
    {
        assert(load_game_level_models(profile, input(Bytes{ 14, 0, 2, 0 }), input(sparse_shaders), input(vb), input(ib), input(invalid_material_visuals),
            result, error));
        assert(result.models[0].material == 7 && result.materials.size() == 8);
        assert(result.materials[7].shader == "mod\\arbitrary_shader" &&
            result.materials[7].textures == "mod\\arbitrary_texture" &&
            result.materials[7].mode == SurfaceMode::Unresolved);
    }
    assert(load_level_models(input(shaders), input(vb), input(ib), input(visuals), result, error));
    assert(error.empty() && result.materials.size() == 1 && result.models.size() == 1);
    assert(result.materials[0].textures == "concrete");
    assert(result.models[0].vertices.size() == 3 && result.models[0].vertices[2].position[0] == 2);
    assert(result.models[0].indices[2] == 2);
    for (uint8_t type : { uint8_t(10), uint8_t(11) })
    {
        Bytes extended_vb;
        writeU32(extended_vb, 1);
        decl(extended_vb, 0, 2, 0);
        decl(extended_vb, 12, 2, 3);
        decl(extended_vb, 24, 1, 5);
        decl(extended_vb, 32, type, 5, 4);
        extended_vb.insert(extended_vb.end(), { 0xff, 0, 0, 0, 17, 0, 0, 0 });
        writeU32(extended_vb, 3);
        for (int i = 0; i < 3; ++i)
        {
            for (float value : { float(i), 0.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f })
                writeF32(extended_vb, value);
            extended_vb.insert(extended_vb.end(), type == 10 ? 8 : 4, 0);
        }
        assert(load_level_models(input(shaders), input(extended_vb), input(ib), input(visuals), result, error));
        assert(result.models[0].vertices[2].position[0] == 2.f);
    }
    Bytes lit_vb;
    writeU32(lit_vb, 1);
    decl(lit_vb, 0, 2, 0);
    decl(lit_vb, 12, 2, 3);
    decl(lit_vb, 24, 1, 5);
    decl(lit_vb, 32, 1, 5, 1);
    decl(lit_vb, 40, 4, 10);
    lit_vb.insert(lit_vb.end(), { 0xff, 0, 0, 0, 17, 0, 0, 0 });
    writeU32(lit_vb, 3);
    for (int i = 0; i < 3; ++i)
    {
        for (float value : { float(i), 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, .25f, .75f })
            writeF32(lit_vb, value);
        writeU32(lit_vb, 0xff4080c0u);
    }
    assert(load_level_models(input(shaders), input(lit_vb), input(ib), input(visuals), result, error));
    assert(result.models[0].lightmap_uv && result.models[0].vertices[1].lightmap_uv[1] == .75f);
    assert(result.models[0].vertices[0].baked[0] > .24f && result.models[0].vertices[0].baked[2] > .74f);
    Bytes packed_lit_vb;
    writeU32(packed_lit_vb, 1);
    decl(packed_lit_vb, 0, 2, 0);
    decl(packed_lit_vb, 12, 2, 3);
    decl(packed_lit_vb, 24, 1, 5);
    decl(packed_lit_vb, 32, 6, 5, 1);
    packed_lit_vb.insert(packed_lit_vb.end(), { 0xff, 0, 0, 0, 17, 0, 0, 0 });
    writeU32(packed_lit_vb, 3);
    for (int i = 0; i < 3; ++i)
    {
        for (float value : { float(i), 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f })
            writeF32(packed_lit_vb, value);
        writeU16(packed_lit_vb, 16384);
        writeU16(packed_lit_vb, 8192);
    }
    assert(load_level_models(input(shaders), input(packed_lit_vb), input(ib), input(visuals), result, error));
    assert(result.models[0].vertices[0].lightmap_uv[0] == .5f);
    assert(result.models[0].vertices[0].lightmap_uv[1] == .25f);
    assert(result.visuals.size() == 1 && result.roots.size() == 1 && result.roots[0] == 0);
    VisualRecord standalone;
    assert(parse_ogf_visual(input(visual), standalone, error));
    LevelModel container_model;
    assert(load_container_model(input(vb), input(ib), standalone, container_model, error));
    assert(container_model.vertices.size() == 3 && container_model.indices[2] == 2);
    Bytes corrupt_ib = ib;
    corrupt_ib.back() = 9;
    assert(!load_container_model(input(vb), input(corrupt_ib), standalone, container_model, error));
    assert(container_model.indices[2] == 2);
    Bytes packed_vb;
    writeU32(packed_vb, 1);
    decl(packed_vb, 0, 2, 0);
    decl(packed_vb, 12, 4, 3);
    decl(packed_vb, 16, 6, 5);
    packed_vb.insert(packed_vb.end(), { 0xff, 0, 0, 0, 17, 0, 0, 0 });
    writeU32(packed_vb, 3);
    for (int i = 0; i < 3; ++i)
    {
        writeF32(packed_vb, float(i));
        writeF32(packed_vb, 0.f);
        writeF32(packed_vb, 0.f);
        writeU32(packed_vb, 0xff808080);
        writeU16(packed_vb, 512);
        writeU16(packed_vb, 1024);
    }
    assert(load_container_model(input(packed_vb), input(ib), standalone, container_model, error));
    assert(container_model.vertices[1].uv[0] == 0.5f && container_model.vertices[1].normal[0] > 0.f);

    // Level portal records contain storage for six points even when only a
    // triangle or quad is active; unused point slots need not be initialized.
    result.visuals.push_back(result.visuals[0]);
    Bytes portal_data;
    writeU16(portal_data, 0);
    writeU16(portal_data, 1);
    const float portal_vertices[6][3] = {
        {                                      -1, -1, 0 },
        {                                       1, -1, 0 },
        {                                       1,  1, 0 },
        {                                      -1,  1, 0 },
        { std::numeric_limits<float>::quiet_NaN(),  0, 0 },
        { std::numeric_limits<float>::quiet_NaN(),  0, 0 }
    };
    for (const auto& vertex : portal_vertices)
        for (float coordinate : vertex)
            writeF32(portal_data, coordinate);
    writeU32(portal_data, 4);
    Bytes sector0_links, sector1_links, sector0, sector1, sector_data;
    writeU16(sector0_links, 0);
    writeU16(sector1_links, 0);
    part(sector0, 1, sector0_links);
    part(sector0, 2, Bytes(4));
    part(sector1, 1, sector1_links);
    Bytes sector1_root;
    writeU32(sector1_root, 1);
    part(sector1, 2, sector1_root);
    part(sector_data, 0, sector0);
    part(sector_data, 1, sector1);
    assert(parse_level_visibility(input(portal_data), input(sector_data), result, error));
    assert(error.empty() && result.sectors.size() == 2 && result.portals.size() == 1);
    assert(result.sectors[0].root == 0 && result.sectors[1].root == 1);
    assert(result.portals[0].vertices.size() == 4 && result.portals[0].center[0] == 0 && result.portals[0].center[1] == 0 && result.portals[0].radius > 1.4f);
    // Reject one-sided portal links atomically so the runtime can fail open.
    Bytes invalid_sector_data, invalid_sector1;
    part(invalid_sector1, 1, Bytes{});
    Bytes invalid_root;
    writeU32(invalid_root, 1);
    part(invalid_sector1, 2, invalid_root);
    part(invalid_sector_data, 0, sector0);
    part(invalid_sector_data, 1, invalid_sector1);
    assert(!parse_level_visibility(input(portal_data), input(invalid_sector_data), result, error));
    assert(result.sectors.size() == 2 && result.portals.size() == 1);

    // A linked hierarchy keeps stable visual IDs and draws its child once.
    Bytes hierarchy, links;
    header[1] = 1;
    part(hierarchy, 1, header);
    writeU32(links, 1);
    writeU32(links, 1);
    part(hierarchy, 10, links);
    header[1] = 2;
    visual.clear();
    part(visual, 1, header);
    part(visual, 21, container);
    Bytes swi;
    for (int n = 0; n < 4; ++n)
        writeU32(swi, 0);
    writeU32(swi, 1);
    writeU32(swi, 0);
    swi.insert(swi.end(), { 1, 0, 3, 0 });
    part(visual, 6, swi);
    visuals.clear();
    part(visuals, 0, hierarchy);
    part(visuals, 1, visual);
    assert(load_level_models(input(shaders), input(vb), input(ib), input(visuals), result, error));
    assert(result.models.size() == 1 &&
        result.visuals.size() == 2 &&
        result.roots.size() == 1 &&
        result.roots[0] == 0 &&
        result.visuals[0].children.size() == 1 &&
        result.visuals[0].children[0] == 1 &&
        result.visuals[1].mesh == 0);
    Bytes progressive_ib, progressive_container, progressive_swi, progressive_visual, progressive_visuals;
    writeU32(progressive_ib, 1);
    writeU32(progressive_ib, 6);
    for (uint16_t index : { 0, 1, 2, 0, 1, 2 })
        writeU16(progressive_ib, index);
    writeU32(progressive_container, 0);
    writeU32(progressive_container, 0);
    writeU32(progressive_container, 3);
    writeU32(progressive_container, 0);
    writeU32(progressive_container, 0);
    writeU32(progressive_container, 6);
    for (unsigned n = 0; n < 4; ++n)
        writeU32(progressive_swi, 0);
    writeU32(progressive_swi, 2);
    writeU32(progressive_swi, 0);
    writeU16(progressive_swi, 2);
    writeU16(progressive_swi, 3);
    writeU32(progressive_swi, 3);
    writeU16(progressive_swi, 1);
    writeU16(progressive_swi, 3);
    part(progressive_visual, 1, header);
    part(progressive_visual, 21, progressive_container);
    part(progressive_visual, 6, progressive_swi);
    part(progressive_visuals, 0, progressive_visual);
    assert(load_level_models(input(shaders), input(vb), input(progressive_ib), input(progressive_visuals), result, error));
    assert(result.models[0].indices.size() == 6 && result.models[0].windows.size() == 2);
    assert(select_slide_window(result.models[0].windows, 0.f, 6).offset == 3);
    Bytes fast_chunks, fast_visual, fast_visuals;
    part(fast_chunks, 21, progressive_container);
    part(fast_chunks, 6, progressive_swi);
    fast_visual = progressive_visual;
    part(fast_visual, 22, fast_chunks);
    part(fast_visuals, 0, fast_visual);
    assert(load_level_models(input(shaders), input(vb), input(progressive_ib), input(fast_visuals), result, error, input(vb), input(progressive_ib)));
    assert(result.models[0].fast && result.models[0].fast->windows.size() == 2);
    assert(select_slide_window(result.models[0].fast->windows, 0.f, 6).offset == 3);
    {
        // Zaton visual 91 has a valid empty terminal window in FASTPATH.
        // Decode the nested chunks without dropping geomX or changing the
        // primary geometry's nonempty terminal LOD.
        Bytes empty_swi(progressive_swi.begin(), progressive_swi.begin() + 28);
        writeU32(empty_swi, 0);
        writeU16(empty_swi, 0);
        writeU16(empty_swi, 2);
        Bytes empty_fast_chunks, empty_fast_visual = progressive_visual, empty_fast_visuals;
        part(empty_fast_chunks, 21, progressive_container);
        part(empty_fast_chunks, 6, empty_swi);
        part(empty_fast_visual, 22, empty_fast_chunks);
        part(empty_fast_visuals, 0, empty_fast_visual);
        bool rejected = true;
        xr_string reason = "previous rejection";
        assert(load_level_models(input(shaders), input(vb), input(progressive_ib), input(empty_fast_visuals), result, error, input(vb), input(progressive_ib),
            {}, &rejected, &reason));
        assert(error.empty() && !rejected && reason.empty() && result.models[0].fast);
        for (auto profile : { LevelGameProfile::SoC, LevelGameProfile::CS, LevelGameProfile::CoP })
        {
            assert(load_game_level_models(profile, input(level_header), input(shaders), input(vb), input(progressive_ib), input(empty_fast_visuals), result,
                error, input(vb), input(progressive_ib)));
            assert(error.empty() && result.models[0].fast);
            assert(result.models[0].fast->windows.size() == 2);
            const auto terminal = select_slide_window(result.models[0].fast->windows, 0.f, 6);
            assert(terminal.offset == 0 && terminal.index_count == 0 && terminal.vertex_count == 2);
            assert(select_slide_window(result.models[0].windows, 0.f, 6).index_count == 3);
        }
    }
    for (auto profile : { LevelGameProfile::SoC, LevelGameProfile::CS, LevelGameProfile::CoP })
    {
        assert(load_game_level_models(profile, input(level_header), input(shaders), input(vb), input(progressive_ib), input(fast_visuals), result, error,
            input(vb), input(progressive_ib)));
        assert(result.profile == profile && result.models[0].fast && result.models[0].windows.size() == 2 && result.models[0].fast->windows.size() == 2);
    }
    Bytes incompatible_fast_vb = vb;
    Bytes positions_only;
    writeU32(positions_only, 1);
    decl(positions_only, 0, 2, 0);
    positions_only.insert(positions_only.end(), { 0xff, 0, 0, 0, 17, 0, 0, 0 });
    writeU32(positions_only, 3);
    for (unsigned vertex = 0; vertex < 3; ++vertex)
    {
        writeF32(positions_only, float(vertex));
        writeF32(positions_only, 0);
        writeF32(positions_only, 0);
    }
    // Shipping geomX needs POSITION0 only. Never relax the primary geometry.
    assert(load_level_models(input(shaders), input(vb), input(progressive_ib), input(fast_visuals), result, error, input(positions_only), input(progressive_ib)));
    assert(result.models[0].fast && result.models[0].fast->depth_only);
    assert(result.models[0].fast->vertices[2].position[0] == 2);
    assert(!load_level_models(input(shaders), input(positions_only), input(progressive_ib), input(progressive_visuals), result, error));
    assert(error.find("POSITION0/NORMAL0/TEXCOORD0 required") != xr_string::npos);
    assert(use_fast_depth_proxy(SurfaceMode::Opaque, 0));
    assert(!use_fast_depth_proxy(SurfaceMode::Opaque, 0, true));
    assert(!use_fast_depth_proxy(SurfaceMode::AlphaTest, 0));
    assert(!use_fast_depth_proxy(SurfaceMode::Transparent, 0));
    assert(!use_fast_depth_proxy(SurfaceMode::Opaque, 1));
    // Static Fvisual also carries FASTPATH; unlike progressive meshes it
    // has no SWI chunk in the depth proxy.
    Bytes static_header = header;
    static_header[1] = 0;
    Bytes static_visual, static_fast, static_table;
    part(static_visual, 1, static_header);
    part(static_visual, 21, progressive_container);
    part(static_fast, 21, progressive_container);
    part(static_visual, 22, static_fast);
    part(static_table, 0, static_visual);
    assert(load_level_models(input(shaders), input(vb), input(progressive_ib), input(static_table), result, error, input(positions_only), input(progressive_ib)));
    assert(result.models[0].fast && result.models[0].fast->windows.empty());
    incompatible_fast_vb[0] = 0xff; // The normal geometry remains usable.
    bool skipped_fast_geometry = false;
    xr_string fallback_reason;
    assert(load_level_models(input(shaders), input(vb), input(progressive_ib), input(fast_visuals), result, error, input(incompatible_fast_vb),
        input(progressive_ib), {}, &skipped_fast_geometry, &fallback_reason));
    assert(skipped_fast_geometry && result.models.size() == 1 && !result.models[0].fast && result.models[0].indices.size() == 6);
    assert(fallback_reason == "truncated vertex declaration buffer=1");
    Bytes invalid_fast_ib = progressive_ib;
    invalid_fast_ib.pop_back();
    assert(load_level_models(input(shaders), input(vb), input(progressive_ib), input(fast_visuals), result, error, input(vb), input(invalid_fast_ib), {},
        &skipped_fast_geometry, &fallback_reason));
    assert(skipped_fast_geometry && fallback_reason == "truncated index payload buffer=0" && !result.models[0].fast);
    assert(load_level_models(input(shaders), input(vb), input(progressive_ib), input(fast_visuals), result, error, input(vb), {}, {}, &skipped_fast_geometry,
        &fallback_reason));
    assert(skipped_fast_geometry && fallback_reason == "missing index chunk" && result.models[0].indices.size() == 6 && !result.models[0].fast);
    assert(load_level_models(input(shaders), input(vb), input(progressive_ib), input(fast_visuals), result, error, {}, input(progressive_ib), {},
        &skipped_fast_geometry, &fallback_reason));
    assert(skipped_fast_geometry && fallback_reason == "missing vertex chunk" && result.models[0].indices.size() == 6 && !result.models[0].fast);
    assert(load_level_models(input(shaders), input(vb), input(progressive_ib), input(fast_visuals), result, error, input(vb), input(progressive_ib)));
    const Bytes valid_fast_visual = fast_visual;
    fast_chunks.pop_back(); // Bad optional SWI must not reject valid primary geometry.
    fast_visual = progressive_visual;
    fast_visuals.clear();
    part(fast_visual, 22, fast_chunks);
    part(fast_visuals, 0, fast_visual);
    assert(load_level_models(input(shaders), input(vb), input(progressive_ib), input(fast_visuals), result, error, input(positions_only), input(progressive_ib),
        {}, &skipped_fast_geometry, &fallback_reason));
    assert(error.empty() && skipped_fast_geometry && result.models.size() == 1 && !result.models[0].fast && result.models[0].windows.size() == 2);
    assert(fallback_reason.find("optional FASTPATH rejected: level OGF visual id=0 type=2") == 0);
    // An invalid proxy must preserve the valid proxy on a different visual.
    // Include the reported visual ID to exercise diagnostics past the first mesh.
    Bytes mixed;
    part(mixed, 0, valid_fast_visual);
    for (unsigned id = 1; id < 91; ++id)
        part(mixed, id, progressive_visual);
    part(mixed, 91, fast_visual);
    assert(load_level_models(input(shaders), input(vb), input(progressive_ib), input(mixed), result, error, input(positions_only), input(progressive_ib), {},
        &skipped_fast_geometry, &fallback_reason));
    assert(result.models.size() == 92 && result.visuals.size() == 92 && result.roots.size() == 92);
    assert(fallback_reason.find("visual id=91 type=2") != xr_string::npos);
    for (size_t id = 0; id < 92; ++id)
        assert(result.visuals[id].mesh == int32_t(id) && bool(result.models[id].fast) == (id == 0));
    // A missing fast SWI or an invalid fast container also uses primary geometry.
    for (bool bad_container : { false, true })
    {
        Bytes optional, bad_visual = progressive_visual, table;
        Bytes proxy_container = progressive_container;
        if (bad_container)
            proxy_container[0] = 0x7f;
        part(optional, 21, proxy_container);
        if (bad_container)
            part(optional, 6, progressive_swi);
        part(bad_visual, 22, optional);
        part(table, 0, bad_visual);
        assert(load_level_models(input(shaders), input(vb), input(progressive_ib), input(table), result, error, input(positions_only), input(progressive_ib),
            {}, &skipped_fast_geometry, &fallback_reason));
        assert(skipped_fast_geometry && error.empty() && !result.models[0].fast);
    }
    progressive_swi[20 + 8 + 6] = 2; // Index 2 is inactive with only two vertices.
    progressive_visual.clear();
    progressive_visuals.clear();
    part(progressive_visual, 1, header);
    part(progressive_visual, 21, progressive_container);
    part(progressive_visual, 6, progressive_swi);
    part(progressive_visuals, 0, progressive_visual);
    assert(!load_level_models(input(shaders), input(vb), input(progressive_ib), input(progressive_visuals), result, error));
    assert(result.models[0].windows.size() == 2); // Failed load keeps the old model.
    // geomX fallback never masks a broken primary SWI or replaces the good scene.
    assert(!load_level_models(input(shaders), input(vb), input(progressive_ib), input(progressive_visuals), result, error, input(positions_only),
        input(progressive_ib), {}, &skipped_fast_geometry, &fallback_reason));
    assert(!skipped_fast_geometry && fallback_reason.empty() && !error.empty() && result.models[0].windows.size() == 2);
    assert(load_level_models(input(shaders), input(vb), input(ib), input(visuals), result, error));
    Bytes embedded;
    part(embedded, 0, visual);
    hierarchy.clear();
    links.clear();
    header[1] = 1;
    part(hierarchy, 1, header);
    part(hierarchy, 9, embedded);
    visuals.clear();
    part(visuals, 0, hierarchy);
    assert(load_level_models(input(shaders), input(vb), input(ib), input(visuals), result, error));
    assert(result.visuals.size() == 2 && result.visuals[0].children[0] == 1 && result.roots.size() == 1 && result.models.size() == 1);
    // Reject a linked cycle without replacing the last good scene graph.
    hierarchy.clear();
    links.clear();
    writeU32(links, 1);
    writeU32(links, 0);
    part(hierarchy, 1, header);
    part(hierarchy, 10, links);
    visuals.clear();
    part(visuals, 0, hierarchy);
    assert(!load_level_models(input(shaders), input(vb), input(ib), input(visuals), result, error));
    visuals.clear();
    part(visuals, 0, visual);
    ib.back() = 9;
    assert(!load_level_models(input(shaders), input(vb), input(ib), input(visuals), result, error));
    assert(result.models.size() == 1); // failed load leaves previous data intact
    ib.back() = 0;
    header[1] = 3; // skeletal visuals require an independent path
    visual.clear();
    visuals.clear();
    part(visual, 1, header);
    part(visual, 21, container);
    part(visuals, 0, visual);
    assert(!load_level_models(input(shaders), input(vb), input(ib), input(visuals), result, error));

    // A failed replacement preserved the previous hierarchy. A subsequent
    // successful level replacement and an unload/reload must both rebuild IDs.
    assert(result.visuals.size() == 2 && result.visuals[0].children[0] == 1);
    for (uint8_t independent_type : { uint8_t(8), uint8_t(9), uint8_t(12) })
    {
        header[1] = independent_type;
        visual.clear();
        visuals.clear();
        part(visual, 1, header);
        part(visual, 21, container);
        part(visuals, 0, visual);
        assert(!load_level_models(input(shaders), input(vb), input(ib), input(visuals), result, error));
        assert(result.visuals.size() == 2);
    }
    header[1] = 0;
    visual.clear();
    visuals.clear();
    part(visual, 1, header);
    part(visual, 21, container);
    part(visuals, 0, visual);
    assert(load_level_models(input(shaders), input(vb), input(ib), input(visuals), result, error));
    assert(result.visuals.size() == 1 && result.visuals[0].mesh == 0 && result.visuals[0].children.empty() && result.roots.size() == 1);
    result = {};
    assert(result.visuals.empty() && result.models.empty());
    assert(load_level_models(input(shaders), input(vb), input(ib), input(visuals), result, error));
    assert(result.visuals.size() == 1 && result.models.size() == 1);

    // Type 6 preserves eight camera-facing impostor facets and its near child.
    Bytes facets;
    for (int face = 0; face < 8; ++face)
        for (int vertex = 0; vertex < 4; ++vertex)
        {
            writeF32(facets, vertex == 1 || vertex == 2 ? 1.f : 0.f);
            writeF32(facets, vertex >= 2 ? 1.f : 0.f);
            writeF32(facets, float(face));
            writeF32(facets, float(vertex & 1));
            writeF32(facets, float(vertex >> 1));
            writeU32(facets, 0);
            writeU32(facets, 0);
        }
    Bytes child, children, lod, lod_visuals;
    part(child, 1, header);
    part(child, 21, container);
    part(children, 0, child);
    header[1] = 6;
    part(lod, 1, header);
    part(lod, 9, children);
    part(lod, 11, facets);
    part(lod_visuals, 0, lod);
    assert(load_level_models(input(shaders), input(vb), input(ib), input(lod_visuals), result, error));
    assert(result.visuals.size() == 2 && result.models.size() == 9 && result.visuals[0].children[0] == 1 && result.visuals[0].lod_facets[7] == 7);
    for (auto profile : { LevelGameProfile::SoC, LevelGameProfile::CS, LevelGameProfile::CoP })
    {
        assert(load_game_level_models(profile, input(level_header), input(shaders), input(vb), input(ib), input(lod_visuals), result, error));
        assert(result.profile == profile && result.visuals[0].lod_facets[7] == 7);
    }
    assert(select_lod_facet(result.visuals[0].lod_normals, { 0, 0, -1 }) == 0);
    assert(result.models[0].lod_pairs && result.models[0].vertices.size() == 32 && result.models[0].indices.size() == 48);
    // Each pair keeps both positions/UVs for GPU interpolation; selection is
    // continuous at the bisector and prefers the authored view head-on.
    assert(result.models[0].vertices[4].normal[2] == 1.f);
    auto ranked = result.visuals[0].lod_normals;
    ranked[0] = { 1, 0, 0 };
    ranked[1] = { 0, 0, 1 };
    for (unsigned i = 2; i < 8; ++i)
        ranked[i] = { -1, 0, -1 };
    auto mix = select_lod_views(ranked, { 1, 0, 1 });
    assert(mix.first != mix.second && std::abs(mix.weight - .5f) < 1e-6f);
    auto head = select_lod_views(ranked, { 1, 0, 0 });
    assert(head.first == 0 && head.weight > mix.weight);
    ranked[5] = { .75f, 0, 0 };
    ranked[6] = { .5f, 0, 0 };
    auto oblique = select_lod_views(ranked, { 1, 0, 0 });
    assert(oblique.first == 0 && oblique.second == 5 && std::abs(oblique.weight - .75f) < 1e-6f);
    ranked.fill({ 0, 1, 0 });
    auto tied = select_lod_views(ranked, { 0, 1, 0 });
    assert(tied.first == 0 && tied.second == 1 && tied.weight == .5f);
    auto directional = result.visuals[0].lod_normals;
    directional[3] = { 1.f, 0.f, 0.f };
    assert(select_lod_facet(directional, { 1.f, 0.f, 0.f }) == 3);
    facets.pop_back();
    lod.clear();
    lod_visuals.clear();
    part(lod, 1, header);
    part(lod, 9, children);
    part(lod, 11, facets);
    part(lod_visuals, 0, lod);
    assert(!load_level_models(input(shaders), input(vb), input(ib), input(lod_visuals), result, error));
    assert(result.models.size() == 9);

    // Tree type 7 has a per-instance transform; tree type 11 additionally
    // selects windows from level.geom's fsL_SWIS table.
    Bytes tree_def, tree_visual, tree_visuals, tree_table, tree_ref;
    for (int i = 0; i < 16; ++i)
        writeF32(tree_def, i == 0 || i == 5 || i == 10 || i == 15 ? 1.f : i == 12 ? 3.f : i == 13 ? 2.f : 0.f);
    for (int i = 0; i < 10; ++i)
        writeF32(tree_def, i == 3 ? .6f : i == 8 ? .1f : 0.f);
    header[1] = 7;
    part(tree_visual, 1, header);
    part(tree_visual, 21, container);
    part(tree_visual, 12, tree_def);
    part(tree_visuals, 0, tree_visual);
    assert(load_level_models(input(shaders), input(vb), input(ib), input(tree_visuals), result, error));
    assert(result.models[0].vertices[1].position[0] == 4.f);
    assert(std::abs(result.models[0].vertices[1].baked[3] - .7f) < .001f);
    assert(result.visuals[0].bounds[9] >= 1.f);
    // Packed tree UVs use FTreeVisual's 16/32768 scale, not the ordinary
    // level shader's 32/32768 scale and T/B alpha fractions. Exercise both
    // SHORT2 and SHORT4, negative coordinates and a shared nonzero VB base.
    for (uint8_t uv_type : { 6, 7 })
    {
        Bytes packed_tree_vb;
        writeU32(packed_tree_vb, 1);
        decl(packed_tree_vb, 0, 2, 0);
        decl(packed_tree_vb, 12, 4, 3);
        decl(packed_tree_vb, 16, 4, 6);
        decl(packed_tree_vb, 20, 4, 7);
        decl(packed_tree_vb, 24, uv_type, 5);
        packed_tree_vb.insert(packed_tree_vb.end(), { 0xff, 0, 0, 0, 17, 0, 0, 0 });
        writeU32(packed_tree_vb, 4);
        for (unsigned v = 0; v < 4; ++v)
        {
            writeF32(packed_tree_vb, float(v));
            writeF32(packed_tree_vb, 0);
            writeF32(packed_tree_vb, 0);
            writeU32(packed_tree_vb, 0x008080ff);
            writeU32(packed_tree_vb, 0x7f0080ff);
            writeU32(packed_tree_vb, 0x3f80ff80);
            writeU16(packed_tree_vb, uint16_t(v * 1024));
            writeU16(packed_tree_vb, uint16_t(-int(v) * 1024));
            if (uv_type == 7)
            {
                writeU16(packed_tree_vb, 321);
                writeU16(packed_tree_vb, 0);
            }
        }
        Bytes shared_container = container;
        shared_container[4] = 1; // vbase: skip the first shared-buffer vertex
        for (uint8_t type : { 0, 7, 11 })
        {
            Bytes packed_visual, packed_visuals;
            header[1] = type;
            part(packed_visual, 1, header);
            part(packed_visual, 21, shared_container);
            if (type != 0)
                part(packed_visual, 12, tree_def);
            Bytes windows, reference;
            writeU32(windows, 1);
            windows.insert(windows.end(), 16, 0);
            writeU32(windows, 1);
            writeU32(windows, 0);
            writeU16(windows, 1);
            writeU16(windows, 3);
            if (type == 11)
            {
                writeU32(reference, 0);
                part(packed_visual, 20, reference);
            }
            part(packed_visuals, 0, packed_visual);
            assert(load_level_models(input(shaders), input(packed_tree_vb), input(ib), input(packed_visuals), result, error, {}, {}, input(windows)));
            const auto& uv = result.models[0].vertices[0].uv;
            if (type == 0)
            {
                const float u_fraction = uv_type == 6 ? 127.f / 255.f : 0.f;
                const float v_fraction = uv_type == 6 ? 63.f / 255.f : 0.f;
                assert(std::abs(uv[0] - (1024.f + u_fraction) / 1024.f) < 1e-6f);
                assert(std::abs(uv[1] - (-1024.f + v_fraction) / 1024.f) < 1e-6f);
            }
            else
            {
                assert(uv[0] == .5f && uv[1] == -.5f);
                assert(result.models[0].tree_wind_weights.size() == 3);
                assert(std::abs(result.models[0].tree_wind_weights[0] - (uv_type == 7 ? 321.f / 2048.f : 0.f)) < 1e-6f);
                assert(result.models[0].tree_wind_base_y == 2.f);
                auto& tree = result.models[0];
                auto& front = tree.vertices[0];
                auto& back = tree.vertices[1];
                front.position[1] = tree.tree_wind_base_y + 1.f;
                back = front;
                for (auto& component : back.normal)
                    component = -component;
                smooth_leaf_normals(tree);
                for (size_t axis = 0; axis < 3; ++axis)
                    assert(front.normal[axis] == back.normal[axis]);
                assert(pack_tree_wind_attributes(result.models[0]));
                assert(result.models[0].vertices[0].lightmap_uv[0] == result.models[0].tree_wind_weights[0]);
                assert(result.models[0].vertices[0].lightmap_uv[1] == 2.f);
            }
        }
    }
    header[1] = 11;
    tree_visual.clear();
    tree_visuals.clear();
    part(tree_visual, 1, header);
    part(tree_visual, 21, container);
    part(tree_visual, 12, tree_def);
    writeU32(tree_ref, 0);
    part(tree_visual, 20, tree_ref);
    part(tree_visuals, 0, tree_visual);
    writeU32(tree_table, 1);
    tree_table.insert(tree_table.end(), 16, 0);
    writeU32(tree_table, 1);
    writeU32(tree_table, 0);
    writeU16(tree_table, 1);
    writeU16(tree_table, 3);
    assert(load_level_models(input(shaders), input(vb), input(ib), input(tree_visuals), result, error, {}, {}, input(tree_table)));
    assert(result.models[0].windows.size() == 1 && result.models[0].indices.size() == 3);
    for (auto profile : { LevelGameProfile::SoC, LevelGameProfile::CS, LevelGameProfile::CoP })
    {
        assert(load_game_level_models(profile, input(level_header), input(shaders), input(vb), input(ib), input(tree_visuals), result, error, {}, {},
            input(tree_table)));
        assert(result.profile == profile && result.models[0].windows.size() == 1);
    }
    tree_table.pop_back();
    assert(!load_level_models(input(shaders), input(vb), input(ib), input(tree_visuals), result, error, {}, {}, input(tree_table)));
    assert(result.models[0].windows.size() == 1);

    // The OGF model pool has no type-12 case. DX11 loads its separate
    // level.fog_vol stream; an OGF type-12 must fail without partial visuals.
    header[1] = 12;
    tree_visual.clear();
    tree_visuals.clear();
    part(tree_visual, 1, header);
    part(tree_visual, 21, container);
    part(tree_visuals, 0, tree_visual);
    assert(!load_level_models(input(shaders), input(vb), input(ib), input(tree_visuals), result, error));
    assert(result.models[0].windows.size() == 1);
}
