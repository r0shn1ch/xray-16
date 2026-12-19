#pragma once

#include "ModelGeometry.h"
#include <array>

namespace xray::render::vulkan
{
using SkinnedLodWindows = std::array<SlideWindow, 2>;

// Keep the full index range as a prefix for HUD, near rendering and ray geometry.
SkinnedLodWindows append_skinned_lod_windows(ModelGeometry& mesh);
SlideWindow select_skinned_lod_window(const SkinnedLodWindows& windows, float lod);
}
