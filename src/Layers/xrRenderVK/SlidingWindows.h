#pragma once

#include "xrCommon/xr_vector.h"
#include <cstddef>
#include <cstdint>
#include "xrCommon/xr_string.h"

namespace xray::render::vulkan
{
struct SlideWindow
{
    uint32_t offset{};
    uint32_t index_count{};
    uint16_t vertex_count{};
};

// OGF_SWIDATA stores four reserved words, a count, then FSlideWindow records.
// Validate every window before exposing any of them to vkCmdDrawIndexed.
bool decode_slide_windows(const uint8_t* data, size_t size, const xr_vector<uint32_t>& indices, size_t vertex_count, xr_vector<SlideWindow>& result,
    xr_string& error);
SlideWindow select_slide_window(const xr_vector<SlideWindow>& windows, float lod, size_t full_index_count);
size_t select_slide_window_index(const xr_vector<SlideWindow>& windows, float lod);
inline constexpr float DEFAULT_GEOMETRY_LOD = 0.75f;
float lod_for_distance(float radius, float distance_squared, float geometry_lod = DEFAULT_GEOMETRY_LOD);
} // namespace xray::render::vulkan
