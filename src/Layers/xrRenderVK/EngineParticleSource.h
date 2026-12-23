#pragma once
#include "xrCommon/xr_vector.h"
#include <cstdint>
#include <array>
#include "xrCommon/xr_string.h"
class IReader;

namespace xray::render::vulkan
{
inline constexpr std::array<u32, 14> PARTICLE_EFFECT_CHUNK_IDS{
    { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 0x21, 0x22, 0x25 }
};
inline constexpr std::array<u32, 5> PARTICLE_GROUP_CHUNK_IDS{
    { 1, 2, 3, 4, 5 }
};
xr_vector<u8> particle_library_bytes(IReader& source);
inline constexpr size_t EDITOR_LIBRARY_LIMIT = 64 * 1024 * 1024;
bool editable_particle_library_bytes(IReader& source, xr_vector<u8>& bytes, xr_string& error);
}
