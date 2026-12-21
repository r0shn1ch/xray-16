#pragma once

#include "LevelModels.h"
#include "xrCommon/xr_vector.h"

#include <algorithm>
#include <cstdint>
#include <cstddef>
#include <limits>
#include "xrCommon/xr_string.h"

namespace xray::render::vulkan
{
// One pair of Vulkan buffers holds many complete meshes. Each index remains
// local to its mesh; vkCmdDrawIndexed adds first_vertex as vertexOffset.
// Keeping index values local preserves OGF sliding-window offsets and bounds.
struct PackedLevelGeometry
{
    static constexpr size_t TARGET_BYTES = (sizeof(void*) == 4 ? 2u : 16u) * 1024u * 1024u;
    xr_vector<LevelVertex> vertices;
    xr_vector<uint32_t> indices;
    xr_vector<uint16_t> compact_indices;

    static bool fits_compact_indices(const LevelModel& model)
    {
        return std::all_of(model.indices.begin(), model.indices.end(),
            [](uint32_t index)
            {
                return index <= UINT16_MAX;
            });
    }

    bool would_flush(const LevelModel& model, bool compact = false) const
    {
        return !vertices.empty() &&
            (vertices.size() * sizeof(LevelVertex) +
                    indices.size() * sizeof(uint32_t) +
                    compact_indices.size() * sizeof(uint16_t) +
                    model.vertices.size() * sizeof(LevelVertex) +
                    model.indices.size() * (compact ? sizeof(uint16_t) : sizeof(uint32_t)) >
                TARGET_BYTES);
    }

    bool append(const LevelModel& model, uint32_t& first_vertex, uint32_t& first_index, xr_string& error, bool compact = false)
    {
        const size_t index_base = compact ? compact_indices.size() : indices.size();
        if (model.vertices.empty() ||
            model.indices.empty() ||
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

    void reset()
    {
        xr_vector<LevelVertex>().swap(vertices);
        xr_vector<uint32_t>().swap(indices);
        xr_vector<uint16_t>().swap(compact_indices);
    }
};
} // namespace xray::render::vulkan
