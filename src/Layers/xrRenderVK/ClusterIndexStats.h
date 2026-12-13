#pragma once

#include "ClusterLodBuilder.h"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <map>

namespace xray::render::vulkan
{
inline bool profile_cluster_indices()
{
    static const bool enabled = [] {
        const auto* value = std::getenv("XRAY_VK_CLUSTER_PROFILE");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

// Counts bytes in packed 32-bit index buffers, excluding original mesh
// indices, culling metadata and allocation padding. Camera hits are a
// frequency measurement only: shadow and reflection views can differ.
struct ClusterIndexStats
{
    struct Bucket
    {
        uint64_t groups{}, bytes{}, root_bytes{}, never_bytes{}, once_bytes{}, unknown_bytes{};
        uint64_t optional_bytes() const { return bytes - root_bytes; }
    };
    std::map<int32_t, Bucket> depths;
    uint64_t bytes{}, root_bytes{}, invalid_bytes{};

    void add(const ClusterLodData& data, uint64_t packed_bytes, bool sampled)
    {
        if (data.groups.empty() && !packed_bytes) return;
        bytes += packed_bytes;
        std::vector<uint8_t> referenced(data.groups.size());
        uint64_t indices = 0, clusters = 0;
        bool valid = !data.groups.empty();
        for (size_t g = 0; g < data.groups.size() && valid; ++g)
        {
            const auto& group = data.groups[g];
            if (group.depth < 0 || group.first_cluster != clusters ||
                group.cluster_count > data.clusters.size() - clusters)
            {
                valid = false;
                break;
            }
            for (uint32_t i = 0; i < group.cluster_count; ++i)
            {
                const auto& cluster = data.clusters[clusters++];
                if (cluster.first_index != indices || cluster.refined_group < -1 ||
                    (cluster.refined_group >= 0 && size_t(cluster.refined_group) >= g))
                {
                    valid = false;
                    break;
                }
                if (cluster.refined_group >= 0) referenced[cluster.refined_group] = 1;
                indices += cluster.index_count;
            }
        }
        if (!valid || clusters != data.clusters.size() || indices * sizeof(uint32_t) != packed_bytes)
        {
            invalid_bytes += packed_bytes;
            return;
        }
        for (size_t g = 0; g < data.groups.size(); ++g)
        {
            const auto& group = data.groups[g];
            auto& row = depths[group.depth];
            uint64_t size = 0;
            for (uint32_t i = 0; i < group.cluster_count; ++i)
                size += uint64_t(data.clusters[group.first_cluster + i].index_count) * sizeof(uint32_t);
            ++row.groups;
            row.bytes += size;
            if (!referenced[g])
            {
                row.root_bytes += size;
                root_bytes += size;
            }
            else if (!sampled) row.unknown_bytes += size;
            else
            {
                const auto hits = g < data.camera_use.size() ? data.camera_use[g].hits : 0;
                if (!hits) row.never_bytes += size;
                if (hits == 1) row.once_bytes += size;
            }
        }
    }
    uint64_t upper_bound() const { return bytes - root_bytes - invalid_bytes; }
};

// Repeated instances of a shared mesh count at most once per sample.
template<class Selected>
void sample_cluster_groups(const ClusterLodData& data, uint32_t frame, Selected selected)
{
    if (data.camera_use.size() != data.groups.size()) data.camera_use.resize(data.groups.size());
    for (size_t g = 0; g < data.groups.size(); ++g)
    {
        const auto& group = data.groups[g];
        auto& use = data.camera_use[g];
        if (use.hits && use.last == frame) continue;
        for (uint32_t i = 0; i < group.cluster_count; ++i)
            if (selected(group.first_cluster + i))
            {
                use.last = frame;
                ++use.hits;
                break;
            }
    }
}

inline void sample_cpu_clusters(const ClusterLodData& data, uint32_t frame, const std::vector<uint32_t>& selected)
{
    // Selection emits cluster IDs in hierarchy order.
    sample_cluster_groups(data, frame, [&](uint32_t id) {
        return std::binary_search(selected.begin(), selected.end(), id);
    });
}
}
