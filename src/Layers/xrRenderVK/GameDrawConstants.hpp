#pragma once

#include <array>
#include <cstdint>

namespace xray::render::vulkan
{
// Shared by the game shader push range and its uniform-buffer fallback.
using GameDrawConstants = std::array<float, 64>;
static_assert(sizeof(GameDrawConstants) == 256);
} // namespace xray::render::vulkan
