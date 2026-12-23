#pragma once

#include "LevelModels.h"
#include "xrCommon/xr_string.h"
#include "xrCommon/xr_vector.h"

#include <array>

namespace xray::render::vulkan
{
// A lossless OGF catalogue for the level visual table and standalone model
// files. It preserves unsupported vertex encodings and animation chunks for
// their dedicated runtime factories; parsing a record does not make it drawable.
struct VisualRecord
{
    uint8_t type{};
    uint16_t shader_id{};
    std::array<float, 10> bounds{};
    xr_string shader;
    xr_string texture;
    // Optional external low-detail model referenced by OGF_S_LODS on skeletons.
    xr_string skeleton_lod;
    xr_vector<uint32_t> linked_children;
    xr_vector<VisualRecord> embedded_children;
    xr_vector<uint8_t> source;
};

constexpr bool is_static_skeleton_lod_type(uint8_t type) noexcept
{
    return type == 0 || type == 1 || type == 2 || type == 6 || type == 7 || type == 11;
}

bool parse_ogf_visual(LevelBytes bytes, VisualRecord& result, xr_string& error);
bool parse_owned_ogf_visual(xr_vector<uint8_t>&& bytes, VisualRecord& result, xr_string& error);
bool parse_level_visuals(LevelBytes bytes, xr_vector<VisualRecord>& result, xr_string& error);
} // namespace xray::render::vulkan
