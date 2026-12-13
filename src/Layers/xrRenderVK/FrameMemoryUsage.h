#pragma once
#include <cstdint>

namespace xray::render::vulkan
{
enum class ImageOwner : uint8_t { Frame, Shadow, Reflection, History };

struct FrameMemoryUsage
{
    uint64_t frame{}, shadows{}, reflections{}, history{}, idle_images{}, idle_buffers{};
};
}
