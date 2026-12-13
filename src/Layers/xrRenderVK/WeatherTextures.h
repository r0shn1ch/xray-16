#pragma once

#include <array>
#include <vulkan/vulkan.h>

namespace xray::render::vulkan
{
// Binding order matches DeferredPass::weather_set. Missing environment cubes
// sample the sky, so equivalent fallback and explicit bindings share one key.
struct WeatherTextures
{
    std::array<VkImageView, 6> views{};
    float blend{};

    bool select(std::array<VkImageView, 6> next, float weight)
    {
        blend = weight;
        if (!next[4]) next[4] = next[0];
        if (!next[5]) next[5] = next[1];
        if (views == next)
            return false;
        views = next;
        return true;
    }
};
}
