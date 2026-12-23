#pragma once

#include "LevelModels.h"
#include "xrCommon/xr_vector.h"

#include <array>
#include "xrCommon/xr_string.h"

namespace xray::render::vulkan
{
struct DetailPrototype
{
    xr_string shader, texture;
    uint32_t flags{};
    float min_scale{}, max_scale{};
    xr_vector<LevelVertex> vertices;
    xr_vector<uint32_t> indices;

    std::array<float, 2> placement_scale_range() const
    {
        // Match the classic level.details decompressor at its default detail height.
        return { min_scale * .5f, max_scale * .9f };
    }
};

struct DetailCell
{
    float ground{}, height{};
    std::array<uint8_t, 4> ids{};
    std::array<std::array<uint8_t, 4>, 4> palette{};
    uint8_t baked_hemisphere{ 15 };
};

struct DetailAssets
{
    int32_t offset_x{}, offset_z{};
    uint32_t width{}, height{};
    xr_vector<DetailPrototype> prototypes;
    xr_vector<DetailCell> cells;
};

// A level detail prototype and a standalone .dm mesh share this format.
bool decode_detail_prototype(LevelBytes source, DetailPrototype& result);

// The three decompressed chunks of level.details. No engine pointers or
// renderer resources escape the decoder; failure leaves result unchanged.
bool decode_detail_assets(LevelBytes header, const xr_vector<LevelBytes>& objects, LevelBytes slots, DetailAssets& result, xr_string& error);
} // namespace xray::render::vulkan
