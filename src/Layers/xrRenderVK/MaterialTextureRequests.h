#pragma once

#include "DeferredPass.h"
#include <unordered_set>

namespace xray::render::vulkan
{
inline bool surface_linear_slot(size_t i, const SurfaceParameters& parameters)
{
    const uint32_t surface_map_flags = static_cast<uint32_t>(parameters.external_normal + 0.5f);
    const uint32_t terrain_map_flags = static_cast<uint32_t>(parameters.terrain_bump + 0.5f);
    uint32_t terrain_pbr_flag = 0u;
    if (i >= 20 && i < 24) terrain_pbr_flag = 1u << (4 + (i - 20));
    else if (i < 28 && i >= 24) terrain_pbr_flag = 1u << (8 + (i - 24));
    else if (i < 32 && i >= 28) terrain_pbr_flag = 1u << (12 + (i - 28));
    else if (i < 36 && i >= 32) terrain_pbr_flag = 1u << (16 + (i - 32));
    const bool pbr_data = (i == 19 && (surface_map_flags & SurfaceMapPackedPbr)) ||
        (i == 16 && (surface_map_flags & SurfaceMapMetallic)) ||
        (i == 17 && (surface_map_flags & SurfaceMapRoughness)) ||
        (i == 18 && (surface_map_flags & SurfaceMapAo)) ||
        (i == 36 && (surface_map_flags & SurfaceMapParallax)) ||
        (i >= 37 && i < 41 && (terrain_map_flags & (1u << (20 + i - 37)))) ||
        (terrain_pbr_flag != 0u && (terrain_map_flags & terrain_pbr_flag) != 0u);
    return pbr_data || (i == 15 && (surface_map_flags & SurfaceMapExternalNormal));
}

struct MaterialTextureRequest
{
    std::string name;
    bool atlas{}, linear{};
};

// Preserve first-use order. The same file can require distinct views or
// mip policies. Resolved path aliases are handled by the texture factory.
class MaterialTextureRequests
{
public:
    void add(const std::string& raw, bool atlas = false, bool linear = false)
    {
        const auto first = raw.find_first_not_of(" \t");
        if (first == std::string::npos)
            return;
        auto name = raw.substr(first, raw.find_last_not_of(" \t") - first + 1);
        if (seen_[unsigned(atlas) + 2u * unsigned(linear)].insert(name).second)
            items_.push_back({std::move(name), atlas, linear});
    }

    void surface(const std::array<std::string, SurfaceMaterialTextureCount>& names,
        const SurfaceParameters& parameters)
    {
        for (size_t i = 0; i < names.size(); ++i)
            add(names[i].empty() ? names[0] : names[i], false, surface_linear_slot(i, parameters));
    }

    const std::vector<MaterialTextureRequest>& items() const { return items_; }

private:
    std::array<std::unordered_set<std::string>, 4> seen_;
    std::vector<MaterialTextureRequest> items_;
};
}
