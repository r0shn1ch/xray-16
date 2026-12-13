#include <vulkan/vulkan.h>

#include "Layers/xrRenderVK/ClusterLodBuilder.h"
#include "Layers/xrRenderVK/ClusterDeviation.h"
#include "Layers/xrRenderVK/ClusterIndexStats.h"
#include "Layers/xrRenderVK/ClusterLodSelection.h"

#include "Layers/xrRenderVK/ClusterPageStream.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_set>

using namespace xray::render::vulkan;

namespace
{
LevelModel make_wavy_grid(uint32_t cells)
{
    LevelModel mesh;
    const uint32_t side = cells + 1;
    mesh.vertices.resize(size_t(side) * side);
    for (uint32_t y = 0; y < side; ++y)
    {
        for (uint32_t x = 0; x < side; ++x)
        {
            const float u = float(x) / float(cells);
            const float v = float(y) / float(cells);
            LevelVertex& vertex = mesh.vertices[size_t(y) * side + x];
            vertex.position[0] = -0.8f + 1.6f * u;
            vertex.position[1] = -0.8f + 1.6f * v;
            vertex.position[2] = 0.5f + 0.15f * std::sin(u * 6.2831853f) * std::cos(v * 6.2831853f);
            vertex.normal[2] = 1.f;
            vertex.uv[0] = u;
            vertex.uv[1] = v;
            vertex.lightmap_uv[0] = u;
            vertex.lightmap_uv[1] = v;
        }
    }

    mesh.indices.reserve(size_t(cells) * cells * 6);
    for (uint32_t y = 0; y < cells; ++y)
    {
        for (uint32_t x = 0; x < cells; ++x)
        {
            const uint32_t a = y * side + x;
            const uint32_t b = a + 1;
            const uint32_t c = a + side;
            const uint32_t d = c + 1;
            mesh.indices.insert(mesh.indices.end(), {a, b, c, b, d, c});
        }
    }
    return mesh;
}

void verify_selection(const std::vector<uint32_t>& selected, const ClusterLodData& data)
{
    assert(!selected.empty());
    std::unordered_set<uint32_t> seen;
    for (uint32_t index : selected)
    {
        assert(index < data.clusters.size());
        assert(seen.insert(index).second);
    }
}
}

int main()
{
    {
        // Coincident geometry with different attributes must not be pruned
        // just because a zero-distance position was already found.
        const float positions[]{0,0,0, 1,0,0, 0,1,0, 0,0,0, 1,0,0, 0,1,0};
        float attributes[6 * kClusterAttrStride]{};
        float weights[kClusterAttrWeighted]{1.f};
        for (size_t i = 3; i < 6; ++i) attributes[i * kClusterAttrStride] = .5f;
        const uint32_t first[]{0, 1, 2, 3, 4, 5};
        const uint32_t reverse[]{3, 4, 5, 0, 1, 2};
        float error = 0.f;
        assert(ClusterMeshDeviation(positions, 3, attributes, kClusterAttrStride, weights,
            kClusterAttrWeighted, first, 6, reverse, 6, error) && error == 0.f);
        assert(ClusterMeshDeviation(positions, 3, attributes, kClusterAttrStride, weights,
            kClusterAttrWeighted, first, 3, reverse, 3, error) && error == .5f);
    }
    {
        ClusterPagePool pool(36);
        assert(pool.reserve(12) == 0);
        assert(pool.reserve(15) == 12);
        assert(pool.reserve(9) == 27);
        pool.retire(12, 15, 5);
        pool.retire(0, 12, 1);
        pool.retire(27, 9, 0);
        pool.complete(2);
        pool.complete(1);
        assert(pool.reserve(10) == UINT32_MAX);
        pool.complete(0);
        assert(pool.reserve(36) == 0);
        assert(pool.reserve(1) == UINT32_MAX);
        ClusterPageStream stream;
        const std::vector<uint32_t> indices{300, 5, 0, 0, 5, 300, 90000, 13, 1};
        auto source = ClusterPageSource::encode(indices.data(), uint32_t(indices.size()));
        assert(source && stream.request(1, 4, source));
        ClusterPageStream::Result result{};
        while (!stream.take(result))
            std::this_thread::yield();
        assert(result.batch == 1 && result.page == 4 && result.indices == indices);
        for (unsigned i = 0; i < 128; ++i)
            assert(stream.request(2, i, source));
        stream.cancel();
        assert(!stream.take(result) && !stream.request(3, 0, source));
        assert(source.use_count() == 1);
    }
    {
        ClusterPageCache cache(9);
        ClusterPageStream stream;
        std::vector<uint32_t> mapped;
        ClusterLodData models[2];
        for (uint32_t i = 0; i < 2; ++i)
        {
            auto& data = models[i];
            data.groups.resize(2);
            data.clusters.resize(2);
            for (uint32_t j = 0; j < 2; ++j)
            {
                data.groups[j].center[0] = 100.f * i;
                data.groups[j].radius = .25f;
                data.groups[j].error = 1.f;
                data.groups[j].first_cluster = j;
                data.groups[j].cluster_count = 1;
                data.clusters[j].first_index = 3 * j;
                data.clusters[j].index_count = 3;
            }
            data.clusters[1].refined_group = 0;
            data.indices = {10 + i, 2, 1, 4 + i, 3, 0};
            std::vector<uint32_t> packed;
            uint32_t first{}, count{};
            std::string issue;
            assert(append_packed_cluster_indices(packed, data, first, count, issue));
            assert(cache.add(data, packed.data(), mapped));
        }
        assert((mapped == std::vector<uint32_t>{4, 3, 0, 5, 3, 0}));
        mapped.resize(9);
        const auto receive = [&] {
            ClusterPageStream::Result result{};
            while (!stream.take(result)) std::this_thread::yield();
            assert(result.batch == 8 && cache.accept(result, mapped.data()));
        };
        const float main_view[]{1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
        const float mirror[]{1,0,0,0, 0,-1,0,0, 0,0,1,0, -100,0,0,1};
        const float shadow[]{1,0,0,0, 0,1,0,0, 0,0,1,0, -100,0,0,1};
        const std::vector<ClusterPageView> left{{main_view, 32, 32}};
        const std::vector<ClusterPageView> right{{main_view, 32, 32}, {mirror, 64, 64}};
        assert(left.front().projected_error(models[1].groups[0]) == 0.f);
        assert(right.back().projected_error(models[1].groups[0]) > 1.f);
        cache.update(0, 8, left, stream);
        receive();
        cache.publish(0);
        assert(models[0].selection_error(0) && !models[1].selection_error(0));
        assert(mapped[models[0].draw_index(100, 0)] == 10);
        cache.update(1, 8, right, stream);
        cache.publish(1);
        assert(!models[0].selection_error(0) && !models[1].selection_error(0));
        assert(mapped[6] == 10 && mapped[models[1].draw_index(200, 1)] == 5);
        cache.update(0, 8, {{main_view, 32, 32}, {shadow, 64, 64}}, stream);
        receive();
        cache.publish(0);
        assert(!models[0].selection_error(0) && models[1].selection_error(0));
        assert(mapped[models[1].draw_index(200, 0)] == 11);
        cache.update(1, 8, right, stream);
        cache.publish(1);
        assert(models[1].selection_error(0) && mapped[models[1].draw_index(200, 0)] == 11);
        assert(!models[0].selection_error(0) && mapped[models[0].draw_index(100, 1)] == 4);
    }
    LevelModel mesh = make_wavy_grid(24);
    ClusterLodData lod;
    std::string error;
    assert(build_cluster_lod(mesh, lod, error));
    assert(!lod.groups.empty() && !lod.clusters.empty());
    assert(lod.groups.size() > 1);
    {
        ClusterIndexStats actual;
        actual.add(lod, lod.indices.size() * sizeof(uint32_t), false);
        assert(!actual.invalid_bytes && actual.root_bytes && actual.upper_bound());
        uint64_t sum = 0;
        for (const auto& entry : actual.depths)
        {
            sum += entry.second.bytes;
            assert(entry.second.unknown_bytes == entry.second.optional_bytes());
        }
        assert(sum == actual.bytes && sum == actual.root_bytes + actual.upper_bound());

        // Two terminal groups at different depths share a refinement.
        ClusterLodData dag;
        dag.groups.resize(3);
        dag.clusters.resize(4);
        for (uint32_t i = 0; i < 3; ++i)
        {
            dag.groups[i].depth = i;
            dag.groups[i].first_cluster = i ? i + 1 : 0;
            dag.groups[i].cluster_count = i ? 1 : 2;
        }
        for (uint32_t i = 0; i < 4; ++i)
        {
            dag.clusters[i].index_count = 3;
            dag.clusters[i].first_index = i * 3;
            if (i >= 2) dag.clusters[i].refined_group = 0;
        }
        ClusterIndexStats stats;
        sample_cpu_clusters(dag, 7, {0, 1});
        sample_cpu_clusters(dag, 7, {1});
        stats.add(dag, 48, true);
        assert(stats.bytes == 48 && stats.root_bytes == 24 && stats.upper_bound() == 24);
        assert(stats.depths.at(0).once_bytes == 24 && stats.depths.at(1).root_bytes == 12);
        sample_cpu_clusters(dag, 8, {0});
        stats.add(dag, 48, true);
        assert(stats.depths.at(0).once_bytes == 24 && stats.bytes == 96);
        dag.indices.resize(12);
        auto changed = dag;
        changed.indices[3] = 1;
        auto invalid = dag;
        std::vector<uint32_t> packed{99};
        uint32_t base = 0, count = 0;
        assert(append_packed_cluster_indices(packed, dag, base, count, error));
        assert(base == 1 && count == 12 && dag.pages.size() == 3);
        assert(dag.pages[0].parent_count == 2 && !dag.pages[1].parent_count && !dag.pages[2].parent_count);
        assert((dag.page_parents == std::vector<uint32_t>{1, 2}));
        assert(append_packed_cluster_indices(packed, changed, base, count, error));
        assert(changed.pages[0].version != dag.pages[0].version);
        assert(changed.pages[1].version == dag.pages[1].version);
        invalid.clusters[3].refined_group = 2;
        assert(!append_packed_cluster_indices(packed, invalid, base, count, error));
        invalid.clusters[3].refined_group = 0;
        invalid.clusters[2].first_index = UINT32_MAX;
        assert(!append_packed_cluster_indices(packed, invalid, base, count, error));
        assert(invalid.indices.size() == 12 && invalid.pages.empty() && packed.size() == 25 && base == 13);

        dag.clusters[3].refined_group = 2;
        stats.add(dag, 48, true);
        assert(stats.invalid_bytes == 48 && stats.upper_bound() == 48);
    }
    for (const ClusterLodGroup& group : lod.groups)
    {
        assert(group.first_cluster <= lod.clusters.size());
        assert(group.cluster_count <= lod.clusters.size() - group.first_cluster);
        assert(std::isfinite(group.center[0]) && std::isfinite(group.center[1]) &&
            std::isfinite(group.center[2]));
        assert(group.radius > 0.f);
    }
    for (const ClusterLodCluster& cluster : lod.clusters)
    {
        assert(cluster.first_index <= lod.indices.size());
        assert(cluster.index_count <= lod.indices.size() - cluster.first_index);
        assert(cluster.index_count % 3 == 0);
        assert(cluster.refined_group < 0 || size_t(cluster.refined_group) < lod.groups.size());
        for (uint32_t i = 0; i < cluster.index_count; ++i)
            assert(lod.indices[cluster.first_index + i] < mesh.vertices.size());
    }

    // Progressive OGF windows need independent hierarchies. Their packed GPU
    // index ranges are distinct, and each hierarchy must retain its own
    // original vertex block.
    ModelGeometry ogf;
    const size_t vertex_count = mesh.vertices.size();
    ogf.vertices.resize(vertex_count * 2);
    for (size_t block = 0; block < 2; ++block)
    {
        for (size_t i = 0; i < vertex_count; ++i)
        {
            const LevelVertex& source = mesh.vertices[i];
            ModelVertex& target = ogf.vertices[block * vertex_count + i];
            std::copy_n(source.position, 3, target.position);
            std::copy_n(source.normal, 3, target.normal);
            std::copy_n(source.uv, 2, target.uv);
            for (unsigned axis = 0; axis < 3; ++axis)
            {
                target.tangent[axis] = float(source.tangent[axis]) / 127.f;
                target.bitangent[axis] = float(source.bitangent[axis]) / 127.f;
            }
            target.position[0] += float(block) * 4.f;
        }
    }
    const uint32_t split = static_cast<uint32_t>((mesh.indices.size() / 6) * 3);
    ogf.indices.insert(ogf.indices.end(), mesh.indices.begin(), mesh.indices.begin() + split);
    ogf.windows.push_back({0, split, static_cast<uint16_t>(vertex_count)});
    const uint32_t second_offset = static_cast<uint32_t>(ogf.indices.size());
    for (size_t i = split; i < mesh.indices.size(); ++i)
        ogf.indices.push_back(static_cast<uint32_t>(vertex_count) + mesh.indices[i]);
    ogf.windows.push_back({second_offset, static_cast<uint32_t>(ogf.indices.size()) - second_offset,
        static_cast<uint16_t>(vertex_count * 2)});
    ClusterLodData first_window_lod, second_window_lod;
    assert(build_cluster_lod(ogf, ogf.windows[0], first_window_lod, error));
    assert(build_cluster_lod(ogf, ogf.windows[1], second_window_lod, error));
    assert(!first_window_lod.clusters.empty() && !second_window_lod.clusters.empty());
    assert(first_window_lod.indices.size() <= ogf.indices.size());
    assert(second_window_lod.indices.size() <= ogf.indices.size());
    for (uint32_t index : first_window_lod.indices)
        assert(index < vertex_count);
    for (uint32_t index : second_window_lod.indices)
        assert(index >= vertex_count && index < vertex_count * 2);

    LevelModel progressive;
    progressive.vertices = mesh.vertices;
    progressive.vertices.insert(progressive.vertices.end(), mesh.vertices.begin(), mesh.vertices.end());
    for (size_t i = 0; i < vertex_count; ++i)
        progressive.vertices[vertex_count + i].position[0] += 4.f;
    progressive.indices = ogf.indices;
    progressive.windows = ogf.windows;
    ClusterLodData level_first_window, level_second_window;
    assert(build_cluster_lod(progressive, progressive.windows[0], level_first_window, error));
    assert(build_cluster_lod(progressive, progressive.windows[1], level_second_window, error));
    for (uint32_t index : level_first_window.indices)
        assert(index < vertex_count);
    for (uint32_t index : level_second_window.indices)
        assert(index >= vertex_count && index < vertex_count * 2);
    std::vector<uint32_t> packed_window_indices{UINT32_MAX};
    uint32_t first_window_base = 0, first_window_count = 0;
    uint32_t second_window_base = 0, second_window_count = 0;
    assert(append_packed_cluster_indices(packed_window_indices, level_first_window,
        first_window_base, first_window_count, error));
    assert(append_packed_cluster_indices(packed_window_indices, level_second_window,
        second_window_base, second_window_count, error));
    assert(first_window_base == 1 && first_window_count > 0);
    assert(second_window_base == first_window_base + first_window_count && second_window_count > 0);
    assert(level_first_window.indices.empty() && level_second_window.indices.empty());
    for (const auto* window : {&level_first_window, &level_second_window})
    {
        assert(window->pages.size() == window->groups.size());
        uint32_t offset = 0;
        for (size_t id = 0; id < window->pages.size(); ++id)
        {
            const auto& page = window->pages[id];
            assert(page.first_index == offset && page.index_count);
            offset += page.index_count;
            uint32_t previous = static_cast<uint32_t>(id);
            for (uint32_t j = 0; j < page.parent_count; ++j)
            {
                const auto parent = window->page_parents.at(page.first_parent + j);
                assert(parent > previous && parent < window->pages.size());
                previous = parent;
            }
        }
        assert(offset == (window == &level_first_window ? first_window_count : second_window_count));
    }
    ClusterIndexStats packed_stats;
    packed_stats.add(level_first_window, uint64_t(first_window_count) * sizeof(uint32_t), false);
    packed_stats.add(level_second_window, uint64_t(second_window_count) * sizeof(uint32_t), false);
    assert(!packed_stats.invalid_bytes && packed_stats.bytes == (packed_window_indices.size() - 1) * sizeof(uint32_t));
    assert(packed_stats.root_bytes && packed_stats.upper_bound());
    for (const ClusterLodCluster& cluster : level_second_window.clusters)
    {
        assert(cluster.first_index <= second_window_count);
        assert(cluster.index_count <= second_window_count - cluster.first_index);
        for (uint32_t i = 0; i < cluster.index_count; ++i)
        {
            const uint32_t index = packed_window_indices[second_window_base + cluster.first_index + i];
            assert(index >= vertex_count && index < vertex_count * 2);
        }
    }
    // geomX progressive meshes can end at two vertices and zero triangles.
    // Retain that window without discarding the preceding cluster windows.
    const SlideWindow empty_window{0, 0, 2};
    ClusterLodData empty_level_lod = level_second_window;
    ClusterLodData empty_model_lod = second_window_lod;
    error = "previous failure";
    assert(build_cluster_lod(progressive, empty_window, empty_level_lod, error));
    assert(error.empty() && empty_level_lod.groups.empty() && empty_level_lod.clusters.empty() &&
        empty_level_lod.indices.empty());
    assert(build_cluster_lod(ogf, empty_window, empty_model_lod, error));
    assert(error.empty() && empty_model_lod.groups.empty() && empty_model_lod.clusters.empty() &&
        empty_model_lod.indices.empty());
    const auto packed_before_empty = packed_window_indices;
    uint32_t empty_base = UINT32_MAX, empty_count = UINT32_MAX;
    assert(append_packed_cluster_indices(packed_window_indices, empty_level_lod,
        empty_base, empty_count, error));
    assert(empty_base == packed_before_empty.size() && empty_count == 0);
    assert(packed_window_indices == packed_before_empty);
    const SlideWindow invalid_empty_window{static_cast<uint32_t>(progressive.indices.size() + 1), 0, 2};
    assert(!build_cluster_lod(progressive, invalid_empty_window, empty_level_lod, error));
    assert(!build_cluster_lod(ogf, invalid_empty_window, empty_model_lod, error));

    SlideWindow invalid_window{static_cast<uint32_t>(progressive.indices.size()), 3, 0};
    ClusterLodData invalid_window_lod;
    assert(!build_cluster_lod(progressive, invalid_window, invalid_window_lod, error));
    assert(invalid_window_lod.groups.empty() && invalid_window_lod.clusters.empty() &&
        invalid_window_lod.indices.empty());

    LevelModel invalid_index = mesh;
    invalid_index.indices[0] = static_cast<uint32_t>(invalid_index.vertices.size());
    ClusterLodData rejected;
    assert(!build_cluster_lod(invalid_index, rejected, error));
    assert(rejected.groups.empty() && rejected.clusters.empty() && rejected.indices.empty());
    LevelModel invalid_position = mesh;
    invalid_position.vertices[0].position[0] = std::numeric_limits<float>::quiet_NaN();
    assert(!build_cluster_lod(invalid_position, rejected, error));
    assert(rejected.groups.empty() && rejected.clusters.empty() && rejected.indices.empty());

    const float identity[16]{
        1.f, 0.f, 0.f, 0.f,
        0.f, 1.f, 0.f, 0.f,
        0.f, 0.f, 1.f, 0.f,
        0.f, 0.f, 0.f, 1.f};
    const VkExtent2D extent{1920, 1080};
    const std::array<float, 3> near_camera{0.f, 0.f, -2.f};
    const std::array<float, 3> far_camera{0.f, 0.f, -100000.f};
    {
        ClusterLodData shared;
        shared.groups.resize(4);
        shared.clusters.resize(5);
        shared.indices.resize(15);
        const int children[] = {-1, 0, 0, 1, 2};
        for (uint32_t i = 0; i < 5; ++i)
        {
            if (i < 4)
            {
                auto& group = shared.groups[i];
                group.error = 10.f;
                group.first_cluster = i;
                group.cluster_count = i == 3 ? 2 : 1;
            }
            shared.clusters[i].refined_group = children[i];
            shared.clusters[i].first_index = i * 3;
            shared.clusters[i].index_count = 3;
        }
        uint32_t base{}, count{};
        std::vector<uint32_t> packed;
        assert(append_packed_cluster_indices(packed, shared, base, count, error));
        auto check = [&](std::vector<uint32_t> expected) {
            for (float scale : {0.f, 540.f})
                assert(select_cluster_lod(shared, extent, identity, nullptr, near_camera, 60.f, scale).clusters == expected);
        };
        check({0});
        assert(shared.publish_residency({1, 0, 1, 1}));
        check({2, 3});
        assert(!shared.publish_residency({1, 1, 1, 0}));
        assert(!shared.publish_residency({1}));
        check({2, 3});
        assert(shared.publish_residency({1, 0, 0, 1}));
        check({3, 4});
        assert(select_cluster_lod(shared, extent, identity, nullptr, near_camera, 60.f, 0.f, true).disposition ==
            ClusterLodDisposition::UseOriginalMesh);
        assert(shared.publish_residency({0, 1, 1, 1}));
        check({1, 2});
        assert(shared.publish_residency({1, 1, 1, 1}));
        assert(select_cluster_lod(shared, extent, identity, nullptr, near_camera, 60.f, 0.f, true).clusters ==
            std::vector<uint32_t>{0});
        check({0});
    }
    const auto near_result = select_cluster_lod(lod, extent, identity, nullptr, near_camera, 60.f);
    const auto far_result = select_cluster_lod(lod, extent, identity, nullptr, far_camera, 60.f);
    sample_cpu_clusters(lod, 1, near_result.clusters);
    sample_cpu_clusters(lod, 2, far_result.clusters);
    ClusterIndexStats sampled_stats;
    sampled_stats.add(lod, lod.indices.size() * sizeof(uint32_t), true);
    for (const auto& [depth, row] : sampled_stats.depths)
    {
        assert(!row.unknown_bytes && row.never_bytes + row.once_bytes <= row.optional_bytes());
        std::printf("LOD %d bytes=%llu root=%llu optional=%llu never=%llu once=%llu\n", depth,
            (unsigned long long)row.bytes, (unsigned long long)row.root_bytes,
            (unsigned long long)row.optional_bytes(), (unsigned long long)row.never_bytes,
            (unsigned long long)row.once_bytes);
    }
    assert(near_result.disposition == ClusterLodDisposition::UseClusters && !near_result.clusters.empty());
    ClusterLodData low_error_lod = lod;
    for (ClusterLodGroup& group : low_error_lod.groups)
        group.error = 0.f;
    const auto original_mesh_result = select_cluster_lod(low_error_lod, extent, identity, nullptr,
        near_camera, 60.f);
    assert(original_mesh_result.disposition == ClusterLodDisposition::UseOriginalMesh &&
        original_mesh_result.clusters.empty());
    verify_selection(near_result.clusters, lod);
    verify_selection(far_result.clusters, lod);
    const auto near_shadow = select_cluster_lod(lod, extent, identity, nullptr, near_camera, 60.f, 540.f);
    const auto far_shadow = select_cluster_lod(lod, extent, identity, nullptr, far_camera, 90.f, 540.f);
    assert(near_shadow.disposition == ClusterLodDisposition::UseClusters && !near_shadow.clusters.empty());
    assert(near_shadow.disposition == far_shadow.disposition && near_shadow.clusters == far_shadow.clusters);

    LevelPassGraph opaque_pass_graph{};
    opaque_pass_graph.count = 1;
    opaque_pass_graph.passes[0].fragment = "vk\\level_lightmap.ps";
    LevelClusterLodEligibility eligibility{};
    eligibility.pass_graph = &opaque_pass_graph;
    assert(supports_level_cluster_lod(eligibility));
    eligibility.tree = true;
    assert(!supports_level_cluster_lod(eligibility));
    eligibility.static_tree = true;
    assert(supports_level_cluster_lod(eligibility));
    eligibility.tree = false;
    eligibility.mode = SurfaceMode::Transparent;
    assert(!supports_level_cluster_lod(eligibility));
    assert(near_result.clusters.size() >= far_result.clusters.size());

    float outside_frustum[16];
    std::copy(std::begin(identity), std::end(identity), std::begin(outside_frustum));
    outside_frustum[12] = 4.f;
    const auto culled_result = select_cluster_lod(lod, extent, outside_frustum, nullptr,
        near_camera, 60.f);
    assert(culled_result.disposition == ClusterLodDisposition::FullyCulled && culled_result.clusters.empty());
    assert(select_cluster_lod(lod, {1920, 0}, identity, nullptr,
        near_camera, 60.f).disposition == ClusterLodDisposition::Invalid);
    assert(select_cluster_lod(lod, extent, nullptr, nullptr,
        near_camera, 60.f).disposition == ClusterLodDisposition::Invalid);

    ClusterLodData malformed = lod;
    malformed.groups[0].first_cluster = std::numeric_limits<uint32_t>::max();
    malformed.groups[0].cluster_count = 1;
    malformed.groups[0].error = std::numeric_limits<float>::max();
    const auto malformed_result = select_cluster_lod(malformed, extent, identity,
        nullptr, near_camera, 60.f);
    assert(malformed_result.disposition == ClusterLodDisposition::Invalid);
    assert(malformed_result.clusters.empty());
}
