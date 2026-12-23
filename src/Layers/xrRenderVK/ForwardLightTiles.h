#pragma once

#include <algorithm>
#include <cstdint>
#include <cmath>
#include <cstring>
#include "LightingLimits.h"

namespace xray::render::vulkan
{
// Each conservative light bound is a rectangle. Its intersection with
// a tile factors into two 1D tests, so X and Y need only two 64-bit masks
// per coordinate. All operations use 32-bit words on the GPU.
struct alignas(16) ForwardLightTiles
{
    static constexpr uint32_t SIZE = XRAY_VK_FORWARD_AXES;
    static_assert(XRAY_VK_MAX_LOCAL_LIGHTS == 64);
    uint32_t axes[SIZE][4]{};

    // Four intervals per power of two in squared camera distance. The
    // extreme bins also cover distances below 1 m and beyond 256 m.
    // Two pairs of words per uint4 keep std140 and HLSL packing identical.
    static constexpr uint32_t SHELL_COUNT = 64;
    static_assert(SHELL_COUNT % 2 == 0);
    uint32_t radial[SHELL_COUNT / 2][4]{};

    static uint32_t shell(float distance_squared)
    {
        uint32_t bits;
        static_assert(sizeof(bits) == sizeof(distance_squared));
        std::memcpy(&bits, &distance_squared, sizeof(bits));
        return std::clamp(bits >> 21, 127u * 4, 127u * 4 + SHELL_COUNT - 1) - 127u * 4;
    }

    void sphere(uint32_t light, float distance, float radius)
    {
        if (light >= 64)
            return;
        uint32_t first = 0, last = SHELL_COUNT - 1;
        if (std::isfinite(distance) && std::isfinite(radius) && distance >= 0 && radius >= 0)
        {
            // Include adjacent shells to tolerate rounding on either side
            // of a boundary when CPU and GPU evaluate different points.
            const float near_edge = (std::max)(0.f, distance - radius);
            const float far_edge = distance + radius;
            first = shell(near_edge * near_edge);
            if (first)
                --first;
            last = (std::min)(SHELL_COUNT - 1, shell(far_edge * far_edge) + 1);
        }
        for (auto i = first; i <= last; ++i)
            radial[i / 2][2 * (i % 2) + light / 32] |= 1u << (light % 32);
    }

    static uint32_t tile_size(uint32_t width, uint32_t height)
    {
        uint32_t tile = XRAY_VK_LIGHT_TILE_SIZE;
        while (uint64_t(tile) * SIZE < (std::max)(width, height))
            tile *= 2;
        return tile;
    }

    // Mark the exclusive ends. The prefix XOR below builds all the
    // lists in O(number of lights + length of the two axes).
    void rectangle(uint32_t light, uint32_t tile, uint32_t left, uint32_t top, uint32_t right, uint32_t bottom)
    {
        if (light >= 64 || !tile || left >= right || top >= bottom)
            return;
        const uint32_t bit = 1u << (light % 32);
        const auto mark = [&](uint32_t i, uint32_t word)
        {
            if (i < SIZE)
                axes[i][word + light / 32] ^= bit;
        };
        mark(left / tile, 0);
        mark((right - 1) / tile + 1, 0);
        mark(top / tile, 2);
        mark((bottom - 1) / tile + 1, 2);
    }

    void finish()
    {
        for (uint32_t i = 1; i < SIZE; ++i)
            for (unsigned j = 0; j < 4; ++j)
                axes[i][j] ^= axes[i - 1][j];
    }
};
} // namespace xray::render::vulkan
