#pragma once

#include "LevelModels.h"
#include "xrCommon/xr_vector.h"

#include <array>
#include <cstddef>
#include "xrCommon/xr_string.h"

namespace xray::render::vulkan
{
constexpr size_t MAX_VULKAN_SKELETON_BONES = 256;

struct SkeletonBone
{
    xr_string name;
    uint16_t parent = UINT16_MAX;
    std::array<uint8_t, 60> obb{};
    // One validated OGF_S_IKDATA record, including its version and material.
    xr_vector<uint8_t> ik_data;
};

struct SkeletonBones
{
    xr_vector<SkeletonBone> bones;
    uint16_t root = UINT16_MAX;
    xr_vector<uint8_t> user_data;
};

// Parses raw, uncompressed OGF chunks without touching engine/GPU state.
// The caller has already decompressed the IReader's chunk payload.
bool parse_skeleton_bones(LevelBytes ogf, SkeletonBones& result, xr_string& error);
} // namespace xray::render::vulkan
