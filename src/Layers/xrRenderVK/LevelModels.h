#pragma once

#include "xrCommon/xr_vector.h"
#include "xrCommon/xr_smart_pointers.h"
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include "xrCommon/xr_string.h"
#include "SlidingWindows.h"

namespace xray::render::vulkan
{
struct VisualRecord;
enum class SurfaceMode : uint8_t
{
    Unresolved,
    Opaque,
    AlphaTest,
    Transparent
};

inline bool use_fast_depth_proxy(SurfaceMode mode, uint8_t tessellation, bool treeWave = false)
{
    return mode == SurfaceMode::Opaque && tessellation == 0 && !treeWave;
}

// Decoded static subset of level.geom and the level's OGF visual table. The
// caller supplies decompressed chunk payloads from the engine's IReader.
struct LevelBytes
{
    const uint8_t* data{};
    size_t size{};
};

enum class LevelGameProfile : uint8_t
{
    SoC,
    CS,
    CoP,
    Unknown
};
pcstr level_profile_name(LevelGameProfile profile);
bool validate_level_header(LevelGameProfile profile, LevelBytes header, xr_string& error);

struct LevelMaterial
{
    xr_string shader;
    xr_string textures;
    SurfaceMode mode{ SurfaceMode::Unresolved };
};

struct LevelVertex
{
    float position[3]{};
    float normal[3]{};
    float uv[2]{};
    float lightmap_uv[2]{};
    float baked[4]{ 1.f, 1.f, 1.f, 1.f };
    int8_t tangent[4]{}, bitangent[4]{};
};

static_assert(offsetof(LevelVertex, uv) == 24);
static_assert(sizeof(LevelVertex) == 64);

struct ParticleSpriteVertex
{
    float position[3]{};
    float uv[2]{};
    uint8_t baked[4]{ 255, 255, 255, 255 };
    int8_t normal[4]{ 0, 127, 0, 0 };
    // The shared level shader's lightmap UV and tangent inputs are zero.
    uint8_t zero[4]{};
};

static_assert(sizeof(ParticleSpriteVertex) == 32);

struct RainVertex
{
    float position[3];
};

static_assert(sizeof(RainVertex) == 12);

using RainTexcoord = std::array<float, 2>;
static_assert(sizeof(RainTexcoord) == 8);

struct ParticleHistoryVertex
{
    float position[3];
    float history_valid;
};

static_assert(sizeof(ParticleHistoryVertex) == 16);

struct LevelModel
{
    uint16_t material{};
    bool lod_pairs{};
    bool tree{};
    bool lightmap_uv{};
    bool depth_only{}; // geomX may contain POSITION0 without shading attributes
    xr_vector<LevelVertex> vertices;
    xr_vector<uint32_t> indices;
    xr_vector<SlideWindow> windows;
    // Authored tree-wave rigidity, parallel to vertices. Positions are
    // transformed into world space; base height is the tree transform origin.
    xr_vector<float> tree_wind_weights;
    float tree_wind_base_y{};
    std::array<float, 2> tree_origin_xz{};
    xr_shared_ptr<LevelModel> fast;
};

// D_TREE wave materials do not use the lightmap UV channel. Pack only after
// material selection so other tree materials retain their original lightmap.
// Leaf cards can share a position with opposite normals. Project the outward
// direction onto the card normal so both sides receive the same lighting.
inline void smooth_leaf_normals(LevelModel& model)
{
    for (auto& vertex : model.vertices)
    {
        float x = vertex.position[0] - model.tree_origin_xz[0];
        float y = vertex.position[1] - model.tree_wind_base_y;
        float z = vertex.position[2] - model.tree_origin_xz[1];
        auto& n = vertex.normal;
        const float projection = x * n[0] + y * n[1] + z * n[2];
        x += n[0] * projection;
        y += n[1] * projection;
        z += n[2] * projection;
        const float length = std::sqrt(x * x + y * y + z * z);
        if (length > 0.f && std::isfinite(length))
        {
            n[0] = x / length;
            n[1] = y / length;
            n[2] = z / length;
        }
    }
}

inline bool pack_tree_wind_attributes(LevelModel& model)
{
    if (!model.tree || (!model.tree_wind_weights.empty() && model.tree_wind_weights.size() != model.vertices.size()))
        return false;
    for (size_t i = 0; i < model.vertices.size(); ++i)
    {
        model.vertices[i].lightmap_uv[0] = model.tree_wind_weights.empty() ? 0.f : model.tree_wind_weights[i];
        model.vertices[i].lightmap_uv[1] = model.tree_wind_base_y;
    }
    return true;
}

inline void offset_level_wallmark(LevelModel& model)
{
    // shared/wmark.h: NORMAL_SHIFT, in world-space metres. Keep this in the
    // uploaded decal geometry so coplanar precision does not depend only on
    // the hardware's depth-bias units. UVs and baked channels stay unchanged.
    for (auto& vertex : model.vertices)
        for (unsigned axis = 0; axis < 3; ++axis)
            vertex.position[axis] += vertex.normal[axis] * .007f;
}

// The index of a visual in the level OGF table is stable. Hierarchies keep
// their child references instead of duplicating every child as a scene draw.
struct LevelVisual
{
    uint8_t type{};
    int32_t mesh{ -1 };
    std::array<float, 10> bounds{}; // OGF box min/max, sphere center/radius
    xr_vector<uint32_t> children;
    std::array<int32_t, 8> lod_facets{ -1, -1, -1, -1, -1, -1, -1, -1 };
    std::array<std::array<float, 3>, 8> lod_normals{};
    float billboard_radius{};
};

struct LevelPortal
{
    uint16_t sector_front{};
    uint16_t sector_back{};
    xr_vector<std::array<float, 3>> vertices;
    std::array<float, 3> center{};
    float radius{};
};

struct LevelSector
{
    uint32_t root{};
    xr_vector<uint16_t> portals;
};

struct LevelModelData
{
    LevelGameProfile profile{ LevelGameProfile::Unknown };
    xr_vector<LevelMaterial> materials;
    xr_vector<LevelModel> models;
    xr_vector<LevelVisual> visuals;
    xr_vector<uint32_t> roots;
    xr_vector<LevelSector> sectors;
    xr_vector<LevelPortal> portals;
};

// Main geometry must decode completely. Incompatible optional fast geometry
// can be omitted, leaving the full quality level.geom models available.
bool load_level_models(LevelBytes shaders, LevelBytes vertex_buffers, LevelBytes index_buffers, LevelBytes visuals, LevelModelData& result, xr_string& error,
    LevelBytes fast_vertex_buffers = {}, LevelBytes fast_index_buffers = {}, LevelBytes tree_windows = {}, bool* skipped_fast_geometry = nullptr,
    xr_string* fast_fallback_reason = nullptr);
bool load_game_level_models(LevelGameProfile profile, LevelBytes header, LevelBytes shaders, LevelBytes vertex_buffers, LevelBytes index_buffers,
    LevelBytes visuals, LevelModelData& result, xr_string& error, LevelBytes fast_vertex_buffers = {}, LevelBytes fast_index_buffers = {},
    LevelBytes tree_windows = {});
// Resolve a standalone visual's GCONTAINER against level.geom, using the
// same bounds and index validation as the level visual table.
bool load_container_model(LevelBytes vertex_buffers, LevelBytes index_buffers, const VisualRecord& visual, LevelModel& result, xr_string& error,
    LevelBytes tree_windows = {}, bool depth_only = false);
bool parse_level_visibility(LevelBytes portals, LevelBytes sectors, LevelModelData& result, xr_string& error);
} // namespace xray::render::vulkan
