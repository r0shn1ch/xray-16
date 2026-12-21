#pragma once

#include "LevelPassGraph.h"
#include "xrCommon/xr_string.h"
#include "../xrRenderGraph/VisibilityId.h"
#include <cmath>
#include <cstring>

namespace xray::render::vulkan
{
// Slot numbers match opaque.ps and the ordinary surface descriptor layout.
// Terrain uses transformed base UV for the mask AND the lightmap. Base alpha
// stores hemisphere lighting, lightmap green stores the baked sun term.
// RGBA layers share transformed detail UV multiplied by terrain_scale.
struct VisibilityTerrain
{
    enum class Variant
    {
        Unsupported,
        FlatBase,
        Legacy,
        Full
    };
    enum class UV
    {
        Base,
        ScaledDetail
    };
    static constexpr uint32_t Slots = 41;
    static constexpr uint32_t Base = 0, Lightmap = 1, Mask = 2, Diffuse = 3;
    static constexpr uint32_t BaseBump = 7, BaseAux = 8, Bump = 11, Normal = 15, Aux = 16;
    static constexpr uint32_t Pbr = 20, Metallic = 24, Roughness = 28, Ao = 32, Height = 37;
    Variant variant{ Variant::Unsupported };
    uint64_t required{};
    uint32_t layer_flags{};

    bool needs(uint32_t slot) const
    {
        return slot < Slots && (required & (uint64_t(1) << slot));
    }

    static UV uv(uint32_t slot)
    {
        return (slot >= Diffuse && slot < BaseBump) || (slot >= Bump && slot != Normal) ? UV::ScaledDetail : UV::Base;
    }

    static bool linear(uint32_t slot)
    {
        return slot == Normal || slot >= Pbr;
    }

    static bool clamp(uint32_t slot)
    {
        return slot == Lightmap;
    }

    bool complete(const std::array<xr_string, Slots>& names) const
    {
        if (variant == Variant::Unsupported)
            return false;
        for (uint32_t slot = 0; slot < Slots; ++slot)
            if (needs(slot) && names[slot].empty())
                return false;
        return true;
    }
};

// Extra rows follow the complete indirect-command table. No visibility ID
// points at a material row. The same row can serve several batches and LODs.
struct VisibilityTerrainRow
{
    static constexpr uint32_t Tag = 0x54455252u;
    uint32_t tag{ Tag }, flags{}, variant{}, reserved{};
    std::array<uint32_t, VisibilityTerrain::Slots> slots;

    void store(visibility::DrawEntry& output) const
    {
        static_assert(sizeof(VisibilityTerrainRow) == sizeof(visibility::DrawEntry));
        std::memcpy(static_cast<void*>(&output), this, sizeof(*this));
    }

    static void link(visibility::DrawEntry& entry, uint32_t row)
    {
        entry.detail_mode = Tag;
        entry.detail_slot = row;
    }
};

inline bool visibility_cluster_range(uint32_t base, uint32_t first, uint32_t count, uint64_t capacity)
{
    const uint64_t end = uint64_t(base) + first + count;
    return count && !(count % 3) && count / 3 <= visibility::TrianglesPerEntry && end <= capacity && end <= UINT32_MAX;
}

inline VisibilityTerrain visibility_terrain(const LevelPassGraph& graph, uint32_t flags, bool base_bump, bool external_normal, float scale)
{
    using T = VisibilityTerrain;
    constexpr uint16_t roles = BaseRole | LightmapRole | MaskRole | TerrainRRole | TerrainGRole | TerrainBRole | TerrainARole;
    if (graph.count != 1 || flags >> 24 || !std::isfinite(scale))
        return {};
    const auto& node = graph.passes[0];
    if (node.target != LevelPassTarget::GBuffer ||
        node.blend != LevelPassBlend::Replace ||
        !node.depth_test ||
        !node.depth_write ||
        node.previous_color_pass != -1 ||
        (node.textures & ~(BumpRole | BumpAuxRole | NormalRole | GlossRole)) != roles ||
        node.vertex != "vk\\level_terrain.vs")
        return {};

    T result;
    if (node.fragment == "vk\\level_terrain.ps")
        result.variant = T::Variant::Full;
    else if (node.fragment == "vk\\level_terrain_legacy.ps" && !(flags & ~15u))
        result.variant = T::Variant::Legacy;
    else if (node.fragment == "vk\\level_terrain_no_base_bump.ps" && !(flags & ~15u) && !base_bump)
        result.variant = T::Variant::FlatBase;
    else
        return {};

    result.layer_flags = flags;
    const auto require = [&](uint32_t slot)
    {
        result.required |= uint64_t(1) << slot;
    };
    for (uint32_t i = T::Base; i < T::BaseBump; ++i)
        require(i);
    if (base_bump)
    {
        require(T::BaseBump);
        require(T::BaseAux);
    }
    if (external_normal)
        require(T::Normal);
    constexpr uint32_t maps[]{ T::Bump, T::Pbr, T::Metallic, T::Roughness, T::Ao, T::Height };
    for (uint32_t layer = 0; layer < 4; ++layer)
    {
        for (uint32_t kind = 0; kind < 6; ++kind)
            if (flags & (1u << (kind * 4 + layer)))
                require(maps[kind] + layer);
        if (flags & (1u << layer))
            require(T::Aux + layer);
    }
    return result;
}
} // namespace xray::render::vulkan
