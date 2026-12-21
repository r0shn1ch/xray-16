#pragma once

#include <vulkan/vulkan.h>
#include <algorithm>
#include <cstdint>

namespace xray::render::vulkan
{
struct LevelBindlessLimits
{
    uint32_t images{}, samplers{};
};

inline bool supports_level_batch(const VkPhysicalDeviceLimits& limits, const VkPhysicalDeviceFeatures& features,
    bool indexing_enabled, VkDeviceSize record_bytes)
{
    return indexing_enabled && features.multiDrawIndirect && features.drawIndirectFirstInstance &&
        limits.maxDrawIndirectCount > 1 && limits.maxBoundDescriptorSets >= 3 &&
        limits.maxPushConstantsSize >= 128 && limits.maxStorageBufferRange >= record_bytes &&
        limits.maxDescriptorSetStorageBuffers && limits.maxPerStageDescriptorStorageBuffers;
}

inline LevelBindlessLimits level_bindless_limits(const VkPhysicalDeviceDescriptorIndexingProperties& p,
    uint32_t shared, uint32_t frames)
{
    const auto images = std::min(p.maxDescriptorSetUpdateAfterBindSampledImages,
        p.maxPerStageDescriptorUpdateAfterBindSampledImages);
    const auto samplers = std::min(p.maxDescriptorSetUpdateAfterBindSamplers,
        p.maxPerStageDescriptorUpdateAfterBindSamplers);
    if (!frames || images <= shared || samplers <= shared || !p.maxDescriptorSetUpdateAfterBindStorageBuffers ||
        !p.maxPerStageDescriptorUpdateAfterBindStorageBuffers || p.maxPerStageUpdateAfterBindResources <= shared + 1)
        return {};
    // Only the texture set uses an update-after-bind pool. Fragment stages
    // also see the shared material layout and the record buffer.
    const auto slots = std::min(p.maxUpdateAfterBindDescriptorsInAllPools / frames,
        p.maxPerStageUpdateAfterBindResources - shared - 1);
    if (slots < 2)
        return {};
    const auto sampler_count = std::min({16u, samplers - shared, slots - 1});
    return {std::min({8192u, images - shared, slots - sampler_count}), sampler_count};
}
}
