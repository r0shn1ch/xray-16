#pragma once

#include "LevelModels.h"
#include "ModelGeometry.h"

#include <cstdint>
#include <string>
#include <vector>

namespace xray::render::vulkan
{
struct ClusterLodGroup
{
    int32_t depth{};
    float center[3]{};
    float radius{};
    float error{};
    uint32_t first_cluster{};
    uint32_t cluster_count{};
};

struct ClusterLodCluster
{
    int32_t refined_group{-1};
    float center[3]{};
    float radius{};
    float error{};
    uint32_t first_index{};
    uint32_t index_count{};
    uint32_t vertex_count{};
};

// Page IDs match group IDs. Offsets are relative to the hierarchy's packed base.
struct ClusterIndexPage
{
    uint32_t first_index{}, index_count{};
    uint32_t first_parent{}, parent_count{};
    uint64_t version{};
};

struct ClusterLodData
{
    std::vector<ClusterLodGroup> groups;
    std::vector<ClusterLodCluster> clusters;
    std::vector<uint32_t> indices;
    std::vector<ClusterIndexPage> pages;
    std::vector<uint32_t> page_parents;
    // Empty for a fully uploaded hierarchy. Publish only at a frame boundary.
    std::vector<uint8_t> reachable;
    // Streaming batches share one address space. Keep the logical offsets
    // intact for diagnostics, validation and backing-store lookups.
    std::vector<uint32_t> physical_indices;
    uint32_t draw_index(uint32_t base, uint32_t cluster) const
    {
        return physical_indices.empty() ? base + clusters[cluster].first_index : physical_indices[cluster];
    }
    float selection_error(size_t id) const
    {
        return reachable.empty() || reachable[id] ? groups[id].error : 0.f;
    }
    bool publish_residency(const std::vector<uint8_t>& resident);
    struct CameraUse { uint32_t last{}, hits{}; };
    mutable std::vector<CameraUse> camera_use;
};

// Builds the upstream meshoptimizer cluster LOD hierarchy for one decoded
// level mesh. Cluster indices refer to the original LevelModel vertex array.
bool build_cluster_lod(const LevelModel& mesh, ClusterLodData& result, std::string& error);
bool build_cluster_lod(const LevelModel& mesh, const SlideWindow& window,
    ClusterLodData& result, std::string& error);
bool build_cluster_lod(const ModelGeometry& mesh, ClusterLodData& result, std::string& error);
bool build_cluster_lod(const ModelGeometry& mesh, const SlideWindow& window,
    ClusterLodData& result, std::string& error);
bool append_packed_cluster_indices(std::vector<uint32_t>& packed, ClusterLodData& source,
    uint32_t& first_index, uint32_t& index_count, std::string& error);
}
