#pragma once

#include "DeferredPass.h"
#include "xrCommon/xr_to_string.h"
#include "xrCommon/xr_vector.h"
#include "xrCommon/xr_unordered_map.h"
#include "xrCommon/xr_unordered_set.h"

namespace xray::render::vulkan
{
inline bool surface_linear_slot(size_t i, const SurfaceParameters& parameters)
{
    const uint32_t surface_map_flags = static_cast<uint32_t>(parameters.external_normal + 0.5f);
    const uint32_t terrain_map_flags = static_cast<uint32_t>(parameters.terrain_bump + 0.5f);
    uint32_t terrain_pbr_flag = 0u;
    if (i >= 20 && i < 24)
        terrain_pbr_flag = 1u << (4 + (i - 20));
    else if (i < 28 && i >= 24)
        terrain_pbr_flag = 1u << (8 + (i - 24));
    else if (i < 32 && i >= 28)
        terrain_pbr_flag = 1u << (12 + (i - 28));
    else if (i < 36 && i >= 32)
        terrain_pbr_flag = 1u << (16 + (i - 32));
    const bool pbr_data = (i == 19 && (surface_map_flags & SurfaceMapPackedPbr)) ||
        (i == 16 && (surface_map_flags & SurfaceMapMetallic)) ||
        (i == 17 && (surface_map_flags & SurfaceMapRoughness)) ||
        (i == 18 && (surface_map_flags & SurfaceMapAo)) ||
        (i == 36 && (surface_map_flags & SurfaceMapParallax)) ||
        (i >= 37 && i < 41 && (terrain_map_flags & (1u << (20 + i - 37)))) ||
        (terrain_pbr_flag != 0u && (terrain_map_flags & terrain_pbr_flag) != 0u);
    return pbr_data || (i == 15 && (surface_map_flags & SurfaceMapExternalNormal));
}

struct DdsSource
{
    xr_string path, name;
    uint32_t limit{}, skip{};
    bool atlas{}, linear{}, managed{};

    xr_string asset_key() const
    {
        return path + (atlas ? "|atlas-native" : "") + (linear ? "|linear" : "");
    }

    xr_string job_key(uint64_t generation) const
    {
        return asset_key() + "|" + xr_to_string(limit) + "|" + xr_to_string(skip) + "|" + xr_to_string(generation);
    }
};

class LevelTextureSources
{
public:
    void reset()
    {
        aliases_.clear();
        unique_.clear();
        sources_.clear();
        ++generation_;
    }

    void add(const xr_string& alias, DdsSource source)
    {
        const auto key = source.job_key(generation_);
        auto [it, first] = unique_.emplace(key, sources_.size());
        aliases_.emplace(alias_key(alias, source.atlas, source.linear), it->second);
        if (first)
            sources_.push_back(std::move(source));
    }

    const DdsSource* find(const xr_string& name, bool atlas, bool linear) const
    {
        if (aliases_.empty())
            return nullptr;
        const auto it = aliases_.find(alias_key(name, atlas, linear));
        return it == aliases_.end() ? nullptr : &sources_[it->second];
    }

    size_t index(const DdsSource& source) const
    {
        const auto it = unique_.find(source.job_key(generation_));
        return it == unique_.end() ? sources_.size() : it->second;
    }

    const xr_vector<DdsSource>& sources() const
    {
        return sources_;
    }

    uint64_t generation() const
    {
        return generation_;
    }

private:
    static xr_string alias_key(const xr_string& name, bool atlas, bool linear)
    {
        return name + char('0' + unsigned(atlas) + 2u * unsigned(linear));
    }

    uint64_t generation_{};
    xr_unordered_map<xr_string, size_t> aliases_, unique_;
    xr_vector<DdsSource> sources_;
};

struct MaterialTextureRequest
{
    xr_string name;
    bool atlas{}, linear{};
};

// Preserve first-use order. The same file can require distinct views or
// mip policies. Resolved path aliases are handled by the texture factory.
class MaterialTextureRequests
{
public:
    void add(const xr_string& raw, bool atlas = false, bool linear = false)
    {
        const auto first = raw.find_first_not_of(" \t");
        if (first == xr_string::npos)
            return;
        auto name = raw.substr(first, raw.find_last_not_of(" \t") - first + 1);
        if (seen_[unsigned(atlas) + 2u * unsigned(linear)].insert(name).second)
            items_.push_back({ std::move(name), atlas, linear });
    }

    void surface(const std::array<xr_string, SurfaceMaterialTextureCount>& names, const SurfaceParameters& parameters)
    {
        for (size_t i = 0; i < names.size(); ++i)
            add(names[i].empty() ? names[0] : names[i], false, surface_linear_slot(i, parameters));
    }

    const xr_vector<MaterialTextureRequest>& items() const
    {
        return items_;
    }

private:
    std::array<xr_unordered_set<xr_string>, 4> seen_;
    xr_vector<MaterialTextureRequest> items_;
};
} // namespace xray::render::vulkan
