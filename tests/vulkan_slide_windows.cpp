#include "src/Layers/xrRenderVK/SlidingWindows.h"
#include "xrCommon/xr_string.h"
#include "src/Layers/xrRenderVK/ModelGeometry.h"
#include "xrCommon/xr_vector.h"

#include <cassert>
#include <cmath>
#include <limits>
#include <cstring>

using namespace xray::render::vulkan;

static void writeU16(xr_vector<uint8_t>& bytes, uint16_t value)
{
    bytes.push_back(uint8_t(value));
    bytes.push_back(uint8_t(value >> 8));
}

static void writeU32(xr_vector<uint8_t>& bytes, uint32_t value)
{
    for (unsigned i = 0; i < 4; ++i)
        bytes.push_back(uint8_t(value >> (8 * i)));
}

static void chunk(xr_vector<uint8_t>& bytes, uint32_t id, const xr_vector<uint8_t>& body)
{
    writeU32(bytes, id);
    writeU32(bytes, static_cast<uint32_t>(body.size()));
    bytes.insert(bytes.end(), body.begin(), body.end());
}

static void writeF32(xr_vector<uint8_t>& bytes, float value)
{
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    writeU32(bytes, bits);
}

int main()
{
    const xr_vector<uint32_t> indices{ 0, 1, 2, 0, 2, 3, 0, 1, 2 };
    xr_vector<uint8_t> source;
    for (unsigned i = 0; i < 4; ++i)
        writeU32(source, 0);
    writeU32(source, 2);
    writeU32(source, 0);
    writeU16(source, 2);
    writeU16(source, 4);
    writeU32(source, 6);
    writeU16(source, 1);
    writeU16(source, 3);
    xr_vector<SlideWindow> windows;
    xr_string error;
    assert(decode_slide_windows(source.data(), source.size(), indices, 4, windows, error));
    assert(windows.size() == 2 && windows[0].index_count == 6 && windows[1].offset == 6);
    assert(select_slide_window_index(windows, 1.f) == 0);
    assert(select_slide_window_index(windows, 0.5f) == 1);
    assert(select_slide_window_index(windows, 0.f) == 1);
    assert(select_slide_window_index(windows, -1.f) == 1);
    assert(select_slide_window_index(windows, std::numeric_limits<float>::quiet_NaN()) == 0);
    assert(select_slide_window(windows, lod_for_distance(1.f, 1.f), indices.size()).index_count == 6);
    assert(select_slide_window(windows, lod_for_distance(1.f, 10000.f), indices.size()).offset == 6);
    assert(select_slide_window(windows, -1.f, indices.size()).offset == 6);
    assert(select_slide_window(windows, std::numeric_limits<float>::quiet_NaN(), indices.size()).offset == 0);
    assert(select_slide_window({}, 0.f, indices.size()).index_count == indices.size());
    assert(lod_for_distance(0.f, 10000.f) == 1.f);
    const float normal = lod_for_distance(1.f, 400.f);
    assert(std::abs(normal - (0.05f - 0.01f) / 0.09f) < 1e-6f);
    assert(lod_for_distance(1.f, 400.f, DEFAULT_GEOMETRY_LOD) == normal);
    assert(lod_for_distance(1.f, 400.f, 0.1f) < normal);
    assert(lod_for_distance(1.f, 400.f, 2.f) > normal);
    assert(select_slide_window_index(windows, lod_for_distance(1.f, 400.f, 0.1f)) == 1);
    assert(select_slide_window_index(windows, lod_for_distance(1.f, 400.f, 2.f)) == 0);
    assert(lod_for_distance(1.f, 400.f, std::numeric_limits<float>::quiet_NaN()) == normal);

    source[20 + 8] = 8; // The second window extends past the index buffer.
    assert(!decode_slide_windows(source.data(), source.size(), indices, 4, windows, error));
    assert(windows.size() == 2);
    source[20 + 8] = 6;
    source[20 + 8 + 6] = 2; // Index 2 is now outside the active vertex count.
    assert(!decode_slide_windows(source.data(), source.size(), indices, 4, windows, error));
    assert(windows.size() == 2);

    auto empty_lod = source;
    empty_lod[28] = empty_lod[29] = 0;
    empty_lod[32] = empty_lod[33] = 0;
    assert(decode_slide_windows(empty_lod.data(), empty_lod.size(), indices, 4, windows, error));
    assert(windows.back().vertex_count == 2 && select_slide_window(windows, 0.f, indices.size()).index_count == 0);

    // Compare overlapping, nested and disjoint windows with a full scan.
    // The limit can also decrease in reverse order in authored meshes.
    for (uint32_t offset : { 0u, 3u, 6u, 9u })
    {
        for (uint16_t limit : { 3, 4, 5 })
        {
            xr_vector<uint8_t> table(16);
            writeU32(table, 2);
            writeU32(table, 3);
            writeU16(table, 2);
            writeU16(table, 4);
            writeU32(table, offset);
            writeU16(table, 2);
            writeU16(table, limit);
            for (size_t pos = 0; pos < 15; ++pos)
            {
                for (uint32_t index : { 2u, 3u, 4u, 5u })
                {
                    xr_vector<uint32_t> mesh(15, 0);
                    mesh[pos] = index;
                    const bool first = pos < 3 || pos >= 9 || index < 4;
                    const bool second = pos < offset || pos >= offset + 6 || index < limit;
                    assert(decode_slide_windows(table.data(), table.size(), mesh, 5, windows, error) == (first && second));
                    if (first && second)
                        assert(windows.size() == 2 && windows.front().offset == 3 && windows.back().offset == offset);
                }
            }
        }
    }

    // A progressive child in an OGF hierarchy keeps every index and window.
    xr_vector<uint8_t> vertices, serialized_indices;
    writeU32(vertices, 0x112);
    writeU32(vertices, 3);
    for (unsigned vertex = 0; vertex < 3; ++vertex)
        for (unsigned component = 0; component < 8; ++component)
            writeF32(vertices, component == 0 ? float(vertex) : 0.f);
    writeU32(serialized_indices, 6);
    for (uint16_t index : { 0, 1, 2, 0, 1, 2 })
        writeU16(serialized_indices, index);
    xr_vector<uint8_t> serialized_windows;
    for (unsigned i = 0; i < 4; ++i)
        writeU32(serialized_windows, 0);
    writeU32(serialized_windows, 2);
    writeU32(serialized_windows, 0);
    writeU16(serialized_windows, 2);
    writeU16(serialized_windows, 3);
    writeU32(serialized_windows, 3);
    writeU16(serialized_windows, 1);
    writeU16(serialized_windows, 3);
    VisualRecord child;
    child.type = 2;
    chunk(child.source, 3, vertices);
    chunk(child.source, 4, serialized_indices);
    chunk(child.source, 6, serialized_windows);
    VisualRecord parent;
    parent.type = 1;
    parent.embedded_children.push_back(std::move(child));
    ModelGeometry geometry;
    assert(decode_model_geometry(parent, geometry, error));
    assert(geometry.children.size() == 1 && geometry.children[0].indices.size() == 6);
    assert(select_slide_window(geometry.children[0].windows, 0.f, 6).offset == 3);
}
