#pragma once
#include "xrCommon/xr_string.h"
#include <algorithm>
#include <cctype>

namespace xray::render::vulkan
{
inline bool world_texture_uses_quality(xr_string name)
{
    std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    // Interface atlases, fonts, maps, loading screens and baked-light atlases
    // keep their original texel grids. Cubes are preserved by the DDS decoder.
    if (name.find("lmap") != xr_string::npos)
        return false;
    for (const char *prefix : {"ui", "intro", "map", "sky", "wpn\\wpn_crosshair"})
        if (name.rfind(prefix, 0) == 0)
            return false;
    return true;
}
} // namespace xray::render::vulkan
