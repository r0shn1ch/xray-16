#pragma once

#include "LevelModels.h"
#include "xrCommon/xr_vector.h"

#include <array>
#include <functional>
#include "xrCommon/xr_string.h"
#include <utility>

namespace xray::render::vulkan
{
struct MotionMark
{
    xr_string name;
    xr_vector<std::array<float, 2>> intervals;
};

struct MotionDefinition
{
    xr_string name;
    uint32_t flags{};
    uint16_t bone_or_part{};
    uint16_t motion{};
    std::array<float, 4> parameters{}; // speed, power, accrue, falloff
    xr_vector<MotionMark> marks;
};

struct BoneMotion
{
    uint8_t flags{};
    // Quantized quaternion keys and translation keys, in file order.
    xr_vector<std::array<int16_t, 4>> rotations;
    xr_vector<std::array<int16_t, 3>> translations16;
    xr_vector<std::array<int8_t, 3>> translations8;
    std::array<float, 3> translation_size{};
    std::array<float, 3> translation_init{};
};

struct MotionClip
{
    xr_string name;
    uint32_t frames{};
    // Indexed by the skeleton's bone ID, not the OMF partition order.
    xr_vector<BoneMotion> bones;
};

struct MotionSlot
{
    xr_string source;
    xr_vector<uint8_t> raw; // retained for legacy IKinematicsAnimated motion access
    xr_vector<xr_string> partition_names;
    xr_vector<xr_vector<uint16_t>> partitions;
    xr_vector<MotionDefinition> definitions;
    xr_vector<MotionClip> clips;
};

using MotionFile = std::pair<xr_string, xr_vector<uint8_t>>;
using MotionResolver = std::function<bool(const xr_string&, xr_vector<MotionFile>&, xr_string&)>;

xr_string motion_reference_key(LevelBytes ogf, const xr_vector<xr_string>& bones);

// Reads embedded OGF motions or referenced OMF slots. The resolver receives
// a filename or wildcard including .omf and supplies matching engine IReader bytes.
// Result remains unchanged if any slot is missing or malformed.
bool parse_skeleton_motions(LevelBytes ogf, const xr_vector<xr_string>& bone_names, const xr_string& model_name, const MotionResolver& resolve,
    xr_vector<MotionSlot>& result, xr_string& error);
} // namespace xray::render::vulkan
