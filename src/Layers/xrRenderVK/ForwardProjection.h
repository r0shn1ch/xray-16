#pragma once

#include "DdsTexture.h"
#include "xrCommon/xr_vector.h"
#include <algorithm>
#include <cmath>
#include <utility>

namespace xray::render::vulkan
{
// Spot lighting samples only red. All projectors share one array descriptor,
// including on devices without non-uniform sampled image indexing.
inline bool make_forward_projection(const xr_vector<DdsTexture>& sources, DdsTexture& result)
{
    if (sources.empty() || sources.size() > UINT32_MAX)
        return false;
    DdsTexture array;
    array.format = VK_FORMAT_R8_UNORM;
    array.extent = { 1, 1, 1 };
    // TextureUpload chooses a 2D array view only for multiple layers.
    array.layers = (std::max)(2u, uint32_t(sources.size()));
    for (const auto& source : sources)
    {
        if (source.volume ||
            source.cube ||
            source.layers != 1 ||
            source.extent.depth != 1 ||
            !source.extent.width ||
            !source.extent.height ||
            source.copies.empty() ||
            source.copies.size() != source.mip_levels)
            return false;
        array.extent.width = (std::max)(array.extent.width, source.extent.width);
        array.extent.height = (std::max)(array.extent.height, source.extent.height);
        array.mip_levels = (std::max)(array.mip_levels, source.mip_levels);
    }
    const auto side = (std::max)(array.extent.width, array.extent.height);
    if (array.mip_levels > 32 || !(side >> (array.mip_levels - 1)))
        return false;
    for (uint32_t layer = 0; layer < array.layers; ++layer)
    {
        const auto& source = sources[(std::min)(layer, uint32_t(sources.size() - 1))];
        const bool gray = source.format == VK_FORMAT_R8_UNORM;
        const bool bgra = source.format == VK_FORMAT_B8G8R8A8_UNORM || source.format == VK_FORMAT_B8G8R8A8_SRGB;
        const bool srgb = source.format == VK_FORMAT_B8G8R8A8_SRGB || source.format == VK_FORMAT_R8G8B8A8_SRGB;
        if (!gray && !bgra && !srgb && source.format != VK_FORMAT_R8G8B8A8_UNORM)
            return false;
        uint8_t linear[256];
        for (unsigned i = 0; i < 256; ++i)
        {
            const float c = i / 255.f;
            const float value = c <= .04045f ? c / 12.92f : std::pow((c + .055f) / 1.055f, 2.4f);
            linear[i] = srgb ? uint8_t(value * 255.f + .5f) : uint8_t(i);
        }
        for (uint32_t mip = 0; mip < array.mip_levels; ++mip)
        {
            const uint32_t w = (std::max)(1u, array.extent.width >> mip);
            const uint32_t h = (std::max)(1u, array.extent.height >> mip);
            const auto& copy = source.copies[(std::min)(mip, source.mip_levels - 1)];
            const auto sw = copy.imageExtent.width, sh = copy.imageExtent.height;
            const unsigned stride = gray ? 1u : 4u;
            if (!sw || !sh || copy.bufferRowLength || copy.bufferOffset > source.pixels.size() || sw > (source.pixels.size() - copy.bufferOffset) / stride / sh)
                return false;
            const auto* pixels = source.pixels.data() + copy.bufferOffset + (bgra ? 2 : 0);
            const auto offset = (array.pixels.size() + 3u) & ~size_t(3);
            if (offset > array.pixels.max_size() || w > (array.pixels.max_size() - offset) / h)
                return false;
            array.pixels.resize(offset + size_t(w) * h);
            auto* out = array.pixels.data() + offset;
            if (w == sw && h == sh)
            {
                for (size_t i = 0; i < size_t(w) * h; ++i)
                    out[i] = linear[pixels[i * stride]];
            }
            else
            {
                // Keep normalized UVs and the original sampler's repeat addressing.
                const auto fetch = [&](int x, int y)
                {
                    const auto sx = (x + int(sw)) % int(sw);
                    const auto sy = (y + int(sh)) % int(sh);
                    return float(linear[pixels[(size_t(sy) * sw + sx) * stride]]);
                };
                for (uint32_t y = 0; y < h; ++y)
                    for (uint32_t x = 0; x < w; ++x)
                    {
                        const float u = (x + .5f) * sw / w - .5f, v = (y + .5f) * sh / h - .5f;
                        const int a = int(std::floor(u)), b = int(std::floor(v));
                        const float tx = u - a, ty = v - b;
                        const float top = fetch(a, b) * (1 - tx) + fetch(a + 1, b) * tx;
                        const float bottom = fetch(a, b + 1) * (1 - tx) + fetch(a + 1, b + 1) * tx;
                        out[size_t(y) * w + x] = uint8_t(top * (1 - ty) + bottom * ty + .5f);
                    }
            }
            VkBufferImageCopy region{};
            region.bufferOffset = offset;
            region.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, mip, layer, 1 };
            region.imageExtent = { w, h, 1 };
            array.copies.push_back(region);
        }
    }
    result = std::move(array);
    return true;
}
} // namespace xray::render::vulkan
