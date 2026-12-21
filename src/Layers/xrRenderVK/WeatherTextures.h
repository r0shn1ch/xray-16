#pragma once

#include "ResourceRetirement.h"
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
    uint64_t surface{};

    // A failed or still uploading pair must not change even the active blend.
    template <class Prepare>
    bool activate(const WeatherTextures& requested, uint64_t generation, Prepare prepare)
    {
        if (requested.surface != generation)
            return false;
        if (views != requested.views && !prepare(requested.views))
            return false;
        *this = requested;
        return true;
    }

    template <class Release>
    void retire(ResourceRetirement& retired, VkDescriptorSet set, Release release) const
    {
        if (set)
            retired.defer(
                [set, images = views, release]
                {
                    release(set, images);
                });
    }

    bool select(std::array<VkImageView, 6> next, float weight, uint64_t generation)
    {
        surface = generation;
        blend = weight;
        if (!next[4])
            next[4] = next[0];
        if (!next[5])
            next[5] = next[1];
        if (views == next)
            return false;
        views = next;
        return true;
    }
};
} // namespace xray::render::vulkan
