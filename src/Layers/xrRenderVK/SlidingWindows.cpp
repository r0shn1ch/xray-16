#include "SlidingWindows.h"
#include "xrCommon/xr_string.h"
#include "xrCommon/xr_vector.h"

#include <algorithm>
#include <cmath>

namespace xray::render::vulkan
{
namespace
{
uint16_t u16(const uint8_t* p)
{
    return uint16_t(p[0]) | (uint16_t(p[1]) << 8);
}

uint32_t u32(const uint8_t* p)
{
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}
} // namespace

bool decode_slide_windows(const uint8_t* data, size_t size, const xr_vector<uint32_t>& indices, size_t vertex_count, xr_vector<SlideWindow>& result,
    xr_string& error)
{
    if (!data || size < 28 || indices.size() > UINT32_MAX)
    {
        error = "invalid OGF sliding window header or geometry";
        return false;
    }
    const uint32_t count = u32(data + 16);
    if (!count || count > 65536 || size != 20 + size_t(count) * 8)
    {
        error = "invalid OGF sliding window table size";
        return false;
    }
    xr_vector<SlideWindow> windows;
    windows.reserve(count);
    for (uint32_t i = 0; i < count; ++i)
    {
        const uint8_t* p = data + 20 + size_t(i) * 8;
        const uint32_t offset = u32(p), triangles = u16(p + 4);
        const uint16_t vertices = u16(p + 6);
        // Progressive simplification can end with two vertices and no faces.
        if (!vertices || vertices > vertex_count || offset > indices.size() || triangles > (indices.size() - offset) / 3)
        {
            error = "OGF sliding window exceeds its buffers";
            return false;
        }
        windows.push_back({ offset, triangles * 3, vertices });
    }

    // Adjacent LODs share most indices. Check coarser windows first so their
    // vertex limit also proves the shared range valid for the finer window.
    SlideWindow checked{};
    for (auto it = windows.rbegin(); it != windows.rend(); ++it)
    {
        const size_t begin = it->offset;
        const size_t end = begin + it->index_count;
        const auto valid = [&](size_t first, size_t last)
        {
            for (size_t j = first; j < last; ++j)
                if (indices[j] >= it->vertex_count)
                    return false;
            return true;
        };
        const size_t shared_begin = std::max<size_t>(begin, checked.offset);
        const size_t shared_end = std::min<size_t>(end, size_t(checked.offset) + checked.index_count);
        const bool overlap = checked.vertex_count <= it->vertex_count && shared_begin < shared_end;
        if (!(overlap ? valid(begin, shared_begin) && valid(shared_end, end) : valid(begin, end)))
        {
            error = "OGF sliding window references an inactive vertex";
            return false;
        }
        checked = *it;
    }
    result = std::move(windows);
    error.clear();
    return true;
}

SlideWindow select_slide_window(const xr_vector<SlideWindow>& windows, float lod, size_t full_index_count)
{
    if (windows.empty())
        return { 0, static_cast<uint32_t>(full_index_count), 0 };
    return windows[select_slide_window_index(windows, lod)];
}

size_t select_slide_window_index(const xr_vector<SlideWindow>& windows, float lod)
{
    if (windows.empty())
        return 0;
    const float clamped = std::isfinite(lod) ? std::clamp(lod, 0.f, 1.f) : 1.f;
    return static_cast<size_t>((1.f - clamped) * float(windows.size() - 1) + 0.5f);
}

float lod_for_distance(float radius, float distance_squared, float geometry_lod)
{
    if (!std::isfinite(radius) || radius <= 0.f || !std::isfinite(distance_squared) || distance_squared < 0.f)
        return 1.f;
    // Approximate angular radius. A radius spanning roughly 10% of the view
    // stays at full detail; past 1% it uses the coarsest available window.
    // Geometry detail scales projected area. Apply the ratio to squared
    // distance so the default preserves the original window transitions.
    if (geometry_lod != DEFAULT_GEOMETRY_LOD && std::isfinite(geometry_lod) && geometry_lod > 0.f)
        distance_squared *= DEFAULT_GEOMETRY_LOD / geometry_lod;
    const float projected = radius / std::sqrt(std::max(distance_squared, 0.0001f));
    return std::clamp((projected - 0.01f) / 0.09f, 0.f, 1.f);
}
} // namespace xray::render::vulkan
