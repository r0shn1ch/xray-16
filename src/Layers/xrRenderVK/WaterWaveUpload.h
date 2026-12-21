#pragma once

#include <cstddef>
#include <cstdint>

namespace xray::render::vulkan
{
// Two signed bytes per XZ slope. The complete scene block stays below
// Vulkan's minimum uniform buffer range, including both elevation layers.
struct alignas(16) WaterWaveUpload
{
    static constexpr int width = 60;

    struct Layer
    {
        float origin_x, origin_z, elevation, inverse_spacing;
        uint32_t slopes[width * width / 2];
    };

    Layer layers[2];
    size_t count{};
};
} // namespace xray::render::vulkan
