#include "xrEngine/stdafx.h"
#include "xrCommon/xr_string.h"
#include "src/Layers/xrRenderVK/ModelGeometry.h"
#include "src/Layers/xrRenderVK/ModelTessellation.h"
#include "src/Layers/xrRenderVK/SkinnedLod.h"
#include "src/Layers/xrRenderVK/VulkanModelVisual.h"
#include "src/Layers/xrRenderVK/VulkanVisual.h"
#include "xrCommon/xr_vector.h"
#include "xrCommon/xr_allocator.h"
#include "xrCommon/xr_smart_pointers.h"

#undef NDEBUG
#include <cassert>
#include <cmath>
#include <cstring>
#include <limits>

using namespace xray::render::vulkan;

namespace
{
void put32(xr_vector<uint8_t>& bytes, uint32_t n)
{
    for (unsigned i = 0; i < 4; ++i)
        bytes.push_back(static_cast<uint8_t>(n >> (i * 8)));
}

void put16(xr_vector<uint8_t>& bytes, uint16_t n)
{
    bytes.push_back(static_cast<uint8_t>(n));
    bytes.push_back(static_cast<uint8_t>(n >> 8));
}

void putfloat(xr_vector<uint8_t>& bytes, float value)
{
    uint32_t bits;
    std::memcpy(&bits, &value, 4);
    put32(bytes, bits);
}

void chunk(xr_vector<uint8_t>& dst, uint32_t id, const xr_vector<uint8_t>& body)
{
    put32(dst, id);
    put32(dst, static_cast<uint32_t>(body.size()));
    dst.insert(dst.end(), body.begin(), body.end());
}

void check_generated_skinned_lod()
{
    constexpr uint32_t side = 32;
    ModelGeometry grid;
    grid.type = 5;
    grid.skin_weights = 1;
    grid.vertices.resize(side * side);
    for (uint32_t y = 0; y < side; ++y)
        for (uint32_t x = 0; x < side; ++x)
        {
            auto& v = grid.vertices[y * side + x];
            v.position[0] = v.uv[0] = float(x) / (side - 1);
            v.position[1] = v.uv[1] = float(y) / (side - 1);
            v.normal[2] = 1.f;
            v.bones[0] = x < side / 2 ? 0 : 1;
            if (x + 1 < side && y + 1 < side)
            {
                const uint32_t a = y * side + x;
                grid.indices.insert(grid.indices.end(), { a, a + 1, a + side, a + 1, a + side + 1, a + side });
            }
        }
    const auto full_indices = grid.indices;
    auto authored = grid;
    authored.windows = {
        { 0, 3, 3 }
    };
    assert(!append_skinned_lod_windows(authored)[0].index_count && authored.indices == full_indices);
    const auto windows = append_skinned_lod_windows(grid);
    assert(windows[0].index_count && windows[1].index_count);
    assert(windows[0].offset == full_indices.size());
    assert(windows[0].index_count < full_indices.size() && windows[1].index_count < windows[0].index_count);
    assert(std::equal(full_indices.begin(), full_indices.end(), grid.indices.begin()));
    assert(!select_skinned_lod_window(windows, 1.f).index_count);
    assert(!select_skinned_lod_window(windows, std::numeric_limits<float>::quiet_NaN()).index_count);
    assert(select_skinned_lod_window(windows, .15f).offset == windows[0].offset);
    assert(select_skinned_lod_window(windows, 0.f).offset == windows[1].offset);
    for (const auto& window : windows)
    {
        xr_vector<bool> used(grid.vertices.size());
        for (uint32_t index = window.offset; index < window.offset + window.index_count; ++index)
        {
            assert(grid.indices[index] < grid.vertices.size());
            used[grid.indices[index]] = true;
        }
        for (uint32_t y = 0; y < side; ++y)
        {
            assert(used[y * side + side / 2 - 1]);
            assert(used[y * side + side / 2]);
        }
    }
}

VisualRecord record(unsigned links)
{
    VisualRecord child;
    child.type = 5;
    xr_vector<uint8_t> vertices, indices;
    constexpr uint32_t formats[]{ 0, 0x12071980, 0x240e3300, 0x481c6600, 0x5a237f80 };
    put32(vertices, formats[links]);
    put32(vertices, 3);
    for (unsigned v = 0; v < 3; ++v)
    {
        if (links > 1)
            for (unsigned i = 0; i < links; ++i)
                put16(vertices, i);
        for (unsigned i = 0; i < 12; ++i)
            putfloat(vertices, i == 0 ? float(v) : i == 6 ? .6f : i == 10 ? -.8f : 0.f);
        if (links > 1)
            for (unsigned i = 0; i + 1 < links; ++i)
                putfloat(vertices, links == 2 ? 0.25f : 1.0f / links);
        putfloat(vertices, 0.5f);
        putfloat(vertices, 0.75f);
        if (links == 1)
            put32(vertices, 3);
    }
    put32(indices, 3);
    put16(indices, 0);
    put16(indices, 1);
    put16(indices, 2);
    chunk(child.source, 3, vertices);
    chunk(child.source, 4, indices);
    VisualRecord root;
    root.type = 3;
    root.embedded_children.push_back(std::move(child));
    return root;
}
} // namespace

int main()
{
    check_generated_skinned_lod();
    Core.Initialize("vulkan_model_geometry_test", nullptr, false);
    {
        VisualRecord static_record;
        static_record.type = 0;
        static_record.bounds = { -1, -2, -3, 1, 2, 3 };
        auto shared_geometry = std::allocate_shared<GpuModel>(xr_allocator<GpuModel>{});
        const std::weak_ptr<GpuModel> lifetime = shared_geometry;
        auto first = xr_make_unique<VulkanModelVisual>(static_record, "test.ogf", shared_geometry);
        auto second = xr_make_unique<VulkanModelVisual>(*first);
        assert(&first->gpu() == &second->gpu());
        assert(&first->getVisData() != &second->getVisData());
        first->getVisData().box.vMin.x = -9;
        assert(second->getVisData().box.vMin.x == -1);
        shared_geometry.reset();
        first.reset();
        assert(!lifetime.expired());
        second.reset();
        assert(lifetime.expired());

        // Embedded hierarchy instances own separate child identities and bounds,
        // while every duplicate keeps the same leaf buffers alive.
        VisualRecord hierarchy;
        hierarchy.type = 1;
        hierarchy.bounds = { -2, -2, -2, 2, 2, 2, 0, 0, 0, 3 };
        auto leaf_gpu = std::allocate_shared<GpuModel>(xr_allocator<GpuModel>{});
        const std::weak_ptr<GpuModel> leaf_lifetime = leaf_gpu;
        auto parent = xr_make_unique<VulkanModelVisual>(hierarchy, "tree.ogf", nullptr);
        parent->add_child(xr_make_unique<VulkanModelVisual>(static_record, "", leaf_gpu));
        auto parent_copy = xr_make_unique<VulkanModelVisual>(*parent);
        auto* child = parent->getSubModel(0);
        auto* child_copy = parent_copy->getSubModel(0);
        assert(parent->getType() == 1 && parent->getSubModel(1) == nullptr);
        assert(child && child_copy && child != child_copy);
        assert(parent_copy->find(child_copy) && !parent->find(child_copy));
        assert(&static_cast<VulkanModelVisual*>(child)->gpu() == &static_cast<VulkanModelVisual*>(child_copy)->gpu());
        child->getVisData().sphere.R = 12;
        assert(child_copy->getVisData().sphere.R != 12);
        assert(parent_copy->getVisData().sphere.R == 3);
        parent->getVisData().box.vMin.x = -99;
        parent->getVisData().marker[0] = 123;
        vis_data external;
        parent->getVisData().obj_data = external.obj_data;
        parent->reset_instance_state();
        assert(parent->getVisData().box.vMin.x == -2);
        assert(parent->getVisData().marker[0] == 0 && parent->getVisData().obj_data != external.obj_data);
        assert(child->getVisData().sphere.R == 0);
        leaf_gpu.reset();
        parent.reset();
        assert(!leaf_lifetime.expired());
        parent_copy.reset();
        assert(leaf_lifetime.expired());

        GpuLevel level;
        VisualRecord linked;
        linked.type = 1;
        linked.linked_children = { 0 };
        VulkanModelVisual borrowed(linked, "", nullptr, &level);
        assert(borrowed.linked_valid() && borrowed.getSubModel(0) == nullptr);
        level.destroy();
        assert(!borrowed.linked_valid() && borrowed.getSubModel(0) == nullptr);

        for (unsigned links = 1; links <= 4; ++links)
        {
            auto visual = record(links);
            ModelGeometry geometry;
            xr_string error;
            assert(decode_model_geometry(visual, geometry, error));
            assert(geometry.type == 3 && geometry.children.size() == 1);
            const auto& child = geometry.children[0];
            assert(child.skin_weights == links);
            assert(child.vertices.size() == 3 && child.indices.size() == 3);
            assert(child.vertices[2].position[0] == 2 && child.vertices[2].uv[1] == 0.75f);
            assert(child.vertices[2].tangent[0] == .6f && child.vertices[2].bitangent[1] == -.8f);
            float total = 0;
            for (unsigned i = 0; i < links; ++i)
                total += child.vertices[0].weights[i];
            assert(std::abs(total - 1) < 0.0001f);
            if (links == 2)
                assert(child.vertices[0].weights[0] == 0.75f);
            float pose[4][16]{};
            for (unsigned bone = 0; bone < 4; ++bone)
            {
                pose[bone][0] = pose[bone][5] = pose[bone][10] = pose[bone][15] = 1;
                pose[bone][12] = float(bone);
            }
            xr_vector<LevelVertex> skinned;
            assert(skin_model_mesh(child, &pose[0][0], 4, skinned, error));
            assert(skinned.size() == 3);
            if (links == 2)
                assert(std::abs(skinned[0].position[0] - 0.25f) < 0.0001f);
            assert(!skin_model_mesh(child, &pose[0][0], 1, skinned, error));
            // Optional exporter tangent data must not prevent a detector/NPC mesh
            // from loading. Keep geometry, UVs and skin weights strictly validated.
            const size_t base = links == 1 ? 0 : links * 2;
            auto changed = [&](size_t field, float value)
            {
                auto copy = record(links);
                uint32_t bits;
                std::memcpy(&bits, &value, sizeof(bits));
                auto& bytes = copy.embedded_children[0].source;
                const size_t at = 16 + base + field;
                for (unsigned i = 0; i < 4; ++i)
                    bytes[at + i] = uint8_t(bits >> (i * 8));
                return copy;
            };
            for (auto field : { 24u, 36u })
                for (float value : { std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(), std::numeric_limits<float>::max() })
                {
                    ModelGeometry sanitized;
                    assert(decode_model_geometry(changed(field, value), sanitized, error));
                    const auto& vertex = sanitized.children[0].vertices[0];
                    for (unsigned axis = 0; axis < 3; ++axis)
                        assert(vertex.tangent[axis] == 0 && vertex.bitangent[axis] == 0);
                    assert(vertex.uv[0] == .5f && vertex.uv[1] == .75f);
                    assert(skin_model_mesh(sanitized.children[0], &pose[0][0], 4, skinned, error));
                }
            for (auto field : { 0u, 12u })
            {
                ModelGeometry rejected;
                assert(!decode_model_geometry(changed(field, std::numeric_limits<float>::quiet_NaN()), rejected, error));
                assert(error.find("vertex=0 format=") != xr_string::npos && error.find("non-finite position/normal") != xr_string::npos);
            }
            const size_t uv = 48 + (links == 1 ? 0 : (links - 1) * 4);
            ModelGeometry rejected;
            assert(!decode_model_geometry(changed(uv, std::numeric_limits<float>::infinity()), rejected, error));
            assert(error.find("non-finite texture coordinates") != xr_string::npos);
            if (links == 2)
            {
                ModelGeometry rounded;
                assert(decode_model_geometry(changed(48, std::nextafter(1.f, 2.f)), rounded, error));
                const auto& vertex = rounded.children[0].vertices[0];
                assert(vertex.weights[0] == 0.f && vertex.weights[1] == 1.f);
                assert(skin_model_mesh(rounded.children[0], &pose[0][0], 4, skinned, error));
            }
            if (links > 1)
            {
                assert(!decode_model_geometry(changed(48, 2.f), rejected, error));
                assert(error.find("invalid skin weight influence=") != xr_string::npos);
            }
            visual.embedded_children[0].source.pop_back();
            assert(!decode_model_geometry(visual, geometry, error));
        }
        // Skeletal progressive children use the same active index windows as
        // static progressive meshes, with vertices evaluated per instance.
        auto animated = record(1);
        auto& progressive_child = animated.embedded_children[0];
        progressive_child.type = 4;
        auto& source = progressive_child.source;
        const size_t vertex_chunk = 8 + 8 + 3 * 60;
        source.resize(vertex_chunk);
        xr_vector<uint8_t> skinned_indices, skinned_windows;
        put32(skinned_indices, 6);
        for (uint16_t index : { 0, 1, 2, 0, 1, 2 })
            put16(skinned_indices, index);
        chunk(source, 4, skinned_indices);
        for (unsigned i = 0; i < 4; ++i)
            put32(skinned_windows, 0);
        put32(skinned_windows, 2);
        put32(skinned_windows, 0);
        put16(skinned_windows, 2);
        put16(skinned_windows, 3);
        put32(skinned_windows, 3);
        put16(skinned_windows, 1);
        put16(skinned_windows, 3);
        chunk(source, 6, skinned_windows);
        ModelGeometry skinned_geometry;
        xr_string skinned_error;
        assert(decode_model_geometry(animated, skinned_geometry, skinned_error));
        assert(skinned_geometry.children[0].windows.size() == 2);
        assert(select_slide_window(skinned_geometry.children[0].windows, 0.f, 6).offset == 3);
        float first_pose[4][16]{}, second_pose[4][16]{};
        for (unsigned bone = 0; bone < 4; ++bone)
        {
            first_pose[bone][0] = first_pose[bone][5] = first_pose[bone][10] = first_pose[bone][15] = 1.f;
            second_pose[bone][0] = second_pose[bone][5] = second_pose[bone][10] = second_pose[bone][15] = 1.f;
            second_pose[bone][12] = 4.f;
        }
        xr_vector<LevelVertex> first_vertices, second_vertices;
        assert(skin_model_mesh(skinned_geometry.children[0], &first_pose[0][0], 4, first_vertices, skinned_error));
        assert(skin_model_mesh(skinned_geometry.children[0], &second_pose[0][0], 4, second_vertices, skinned_error));
        assert(second_vertices[0].position[0] == first_vertices[0].position[0] + 4.f);
        VisualRecord plain;
        plain.type = 0;
        xr_vector<uint8_t> vertices, indices;
        put32(vertices, 0x112);
        put32(vertices, 3);
        for (unsigned i = 0; i < 3; ++i)
        {
            putfloat(vertices, float(i));
            for (unsigned j = 1; j < 8; ++j)
                putfloat(vertices, 0);
        }
        put32(indices, 3);
        put16(indices, 0);
        put16(indices, 1);
        put16(indices, 2);
        chunk(plain.source, 3, vertices);
        chunk(plain.source, 4, indices);
        ModelGeometry geometry;
        xr_string error;
        assert(decode_model_geometry(plain, geometry, error));
        assert(geometry.vertices[2].position[0] == 2 && geometry.indices.size() == 3);
        auto unknown_encoding = plain;
        unknown_encoding.source[8] = 0x13; // Valid chunk framing, unsupported vertex format.
        assert(!decode_model_geometry(unknown_encoding, geometry, error));
        assert(error.find("unsupported OGF mesh vertex encoding=275 type=0") != xr_string::npos);
        assert(geometry.vertices[2].position[0] == 2); // The previous geometry is retained.
        VisualRecord progressive = plain;
        progressive.type = 2;
        progressive.source.clear();
        indices.clear();
        put32(indices, 6);
        for (uint16_t index : { 0, 1, 2, 0, 1, 2 })
            put16(indices, index);
        chunk(progressive.source, 3, vertices);
        chunk(progressive.source, 4, indices);
        xr_vector<uint8_t> windows;
        for (unsigned i = 0; i < 4; ++i)
            put32(windows, 0);
        put32(windows, 2);
        put32(windows, 0);
        put16(windows, 2);
        put16(windows, 3);
        put32(windows, 3);
        put16(windows, 1);
        put16(windows, 3);
        chunk(progressive.source, 6, windows);
        assert(decode_model_geometry(progressive, geometry, error));
        assert(geometry.indices.size() == 6 && geometry.windows.size() == 2);
        assert(select_slide_window(geometry.windows, 1.f, geometry.indices.size()).index_count == 6);
        assert(select_slide_window(geometry.windows, 0.f, geometry.indices.size()).offset == 3);
        ModelGeometry patch;
        patch.vertices.resize(3);
        patch.indices = { 0, 1, 2, 0, 1, 2 };
        patch.windows = {
            { 0, 6, 3 },
            { 3, 3, 3 }
        };
        patch.vertices[0].position[0] = 0;
        patch.vertices[1].position[0] = 1;
        patch.vertices[2].position[1] = 1;
        patch.vertices[0].normal[0] = .6f;
        for (auto& v : patch.vertices)
        {
            v.normal[2] = .8f;
            v.tangent[0] = 1;
            v.bitangent[1] = 1;
        }
        patch.vertices[1].uv[0] = 1;
        patch.vertices[2].uv[1] = 1;
        patch.vertices[0].bones[0] = 3;
        patch.vertices[1].bones[0] = 4;
        patch.vertices[2].bones[0] = 5;
        HeightField heights{
            2, 2, { 255, 255, 255, 255 }
        };
        ModelGeometry pn = patch, combined = patch;
        assert(tessellate_model(pn, 1, nullptr, 1.f, error));
        assert(tessellate_model(combined, 3, &heights, 1.f, error));
        assert(pn.vertices[3].tangent[0] == 1 && pn.vertices[3].bitangent[1] == 1);
        assert(pn.indices.size() == 24 &&
            pn.vertices.size() == 12 &&
            select_slide_window(pn.windows, 0.f, pn.indices.size()).offset == 12 &&
            select_slide_window(pn.windows, 0.f, pn.indices.size()).index_count == 12);
        assert(std::abs(pn.vertices[3].uv[0] - .5f) < 1e-5f);
        assert(std::abs(pn.vertices[3].normal[2]) > .1f);
        assert(std::abs(pn.vertices[3].weights[0] + pn.vertices[3].weights[1] - 1.f) < 1e-5f);
        assert(std::abs(combined.vertices[0].position[2] - pn.vertices[0].position[2] - .4f) < 1e-5f);
        LevelModel level_patch;
        level_patch.vertices.resize(3);
        level_patch.indices = { 0, 1, 2 };
        for (auto& v : level_patch.vertices)
            v.normal[2] = 1;
        level_patch.vertices[1].lightmap_uv[0] = 1;
        level_patch.vertices[1].baked[0] = 0;
        for (auto& v : level_patch.vertices)
            v.lightmap_uv[1] = 2.f;
        assert(tessellate_level(level_patch, 2, &heights, 1.f, error));
        assert(level_patch.vertices.size() == 6 &&
            level_patch.indices.size() == 12 &&
            std::abs(level_patch.vertices[3].lightmap_uv[0] - .5f) < 1e-5f &&
            std::abs(level_patch.vertices[3].baked[0] - .5f) < 1e-5f &&
            level_patch.vertices[3].lightmap_uv[1] == 2.f);
    }
    Core._destroy();
}
