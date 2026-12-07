#pragma once

#include "LevelModels.h"

#include <algorithm>
#include <cstdint>
#include <cstddef>
#include <limits>
#include <string>
#include <vector>

namespace xray::render::vulkan
{
// One pair of Vulkan buffers holds many complete meshes. Each index remains
// local to its mesh; vkCmdDrawIndexed adds first_vertex as vertexOffset.
// Keeping index values local preserves OGF sliding-window offsets and bounds.
struct PackedLevelGeometry
{
    static constexpr size_t TargetBytes = 16u * 1024u * 1024u;
    std::vector<LevelVertex> vertices;
    std::vector<uint32_t> indices;
    std::vector<uint16_t> compact_indices;
    std::vector<uint32_t> cluster_indices;

    static bool fits_compact_indices(const LevelModel& model)
    {
        return std::all_of(model.indices.begin(), model.indices.end(),
            [](uint32_t index) { return index <= UINT16_MAX; });
    }

    bool would_flush(const LevelModel& model, size_t cluster_index_count = 0, bool compact = false) const
    {
        return !vertices.empty() &&
            (vertices.size() * sizeof(LevelVertex) + indices.size() * sizeof(uint32_t) +
             compact_indices.size() * sizeof(uint16_t) +
             cluster_indices.size() * sizeof(uint32_t) + cluster_index_count * sizeof(uint32_t) +
             model.vertices.size() * sizeof(LevelVertex) +
             model.indices.size() * (compact ? sizeof(uint16_t) : sizeof(uint32_t)) > TargetBytes);
    }

    bool append(const LevelModel& model, uint32_t& first_vertex,
        uint32_t& first_index, std::string& error, bool compact = false)
    {
        const size_t index_base = compact ? compact_indices.size() : indices.size();
        if (model.vertices.empty() || model.indices.empty() ||
            model.vertices.size() > size_t(INT32_MAX) ||
            vertices.size() > size_t(INT32_MAX) - model.vertices.size() ||
            model.indices.size() > size_t(UINT32_MAX) ||
            index_base > size_t(UINT32_MAX) - model.indices.size())
        {
            error = "level geometry batch has empty mesh or index/vertex offset overflow";
            return false;
        }
        if (compact && !fits_compact_indices(model))
        {
            error = "level geometry index does not fit uint16";
            return false;
        }
        first_vertex = static_cast<uint32_t>(vertices.size());
        first_index = static_cast<uint32_t>(index_base);
        vertices.insert(vertices.end(), model.vertices.begin(), model.vertices.end());
        if (compact)
            compact_indices.insert(compact_indices.end(), model.indices.begin(), model.indices.end());
        else
            indices.insert(indices.end(), model.indices.begin(), model.indices.end());
        return true;
    }
    bool append_cluster_indices(const std::vector<uint32_t>& source, uint32_t& first_index, std::string& error)
    {
        if (source.size() > size_t(UINT32_MAX) || cluster_indices.size() > size_t(UINT32_MAX) - source.size())
        {
            error = "level cluster index batch exceeds Vulkan draw range";
            return false;
        }
        first_index = static_cast<uint32_t>(cluster_indices.size());
        cluster_indices.insert(cluster_indices.end(), source.begin(), source.end());
        return true;
    }
    void reset()
    {
        std::vector<LevelVertex>().swap(vertices);
        std::vector<uint32_t>().swap(indices);
        std::vector<uint16_t>().swap(compact_indices);
        std::vector<uint32_t>().swap(cluster_indices);
    }
};
}
