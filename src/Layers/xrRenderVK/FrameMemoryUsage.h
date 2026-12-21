#pragma once
#include <cstdint>

namespace xray::render::vulkan
{
enum class ImageOwner : uint8_t
{
    Frame,
    Shadow,
    Water,
    History
};

struct FrameMemoryUsage
{
    uint64_t frame{}, shadows{}, water{}, history{}, idle_images{}, idle_buffers{};
};
} // namespace xray::render::vulkan
