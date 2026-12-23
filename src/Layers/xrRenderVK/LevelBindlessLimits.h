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

inline bool supports_level_batch(const VkPhysicalDeviceLimits& limits, const VkPhysicalDeviceFeatures& features, bool indexing_enabled, VkDeviceSize record_bytes)
{
    return indexing_enabled &&
        features.multiDrawIndirect &&
        features.drawIndirectFirstInstance &&
        limits.maxDrawIndirectCount > 1 &&
        limits.maxBoundDescriptorSets >= 3 &&
        limits.maxPushConstantsSize >= 128 &&
        limits.maxStorageBufferRange >= record_bytes &&
        limits.maxDescriptorSetStorageBuffers &&
        limits.maxPerStageDescriptorStorageBuffers;
}

inline bool supports_packed_level(const VkPhysicalDeviceLimits& limits, const VkPhysicalDeviceDescriptorIndexingProperties& p, LevelBindlessLimits table,
    uint32_t shared, bool direct = false)
{
    // Keep the material layout prefix. The extra set adds rain and two environment
    // samplers and a uniform buffer alongside the existing record buffer.
    // The direct pass also reads the sun, depth, two shadow atlases, projector array, screen visibility, indirect radiance and shadow UBO.
    const uint64_t samplers = uint64_t(shared) + (direct ? 10 : 3);
    return limits.maxBoundDescriptorSets >= 4 &&
        (!direct || (p.maxDescriptorSetUpdateAfterBindStorageBuffers >= 2 && p.maxPerStageDescriptorUpdateAfterBindStorageBuffers >= 2)) &&
        p.maxPerStageDescriptorUpdateAfterBindUniformBuffers >= (direct ? 2u : 1u) &&
        p.maxDescriptorSetUpdateAfterBindUniformBuffers >= (direct ? 2u : 1u) &&
        table.images + samplers <= std::min(p.maxDescriptorSetUpdateAfterBindSampledImages, p.maxPerStageDescriptorUpdateAfterBindSampledImages) &&
        table.samplers + samplers <= std::min(p.maxDescriptorSetUpdateAfterBindSamplers, p.maxPerStageDescriptorUpdateAfterBindSamplers) &&
        table.images + samplers + table.samplers + (direct ? 4 : 2) <= p.maxPerStageUpdateAfterBindResources;
}

inline LevelBindlessLimits level_bindless_limits(const VkPhysicalDeviceDescriptorIndexingProperties& p, uint32_t shared, uint32_t frames, bool direct = false)
{
    const auto images = std::min(p.maxDescriptorSetUpdateAfterBindSampledImages, p.maxPerStageDescriptorUpdateAfterBindSampledImages);
    const auto samplers = std::min(p.maxDescriptorSetUpdateAfterBindSamplers, p.maxPerStageDescriptorUpdateAfterBindSamplers);
    // The direct pass needs record and overflow SSBOs plus lighting and shadow UBOs.
    const uint32_t buffers = direct ? 4 : 1;
    if (direct && (p.maxDescriptorSetUpdateAfterBindStorageBuffers < 2 || p.maxPerStageDescriptorUpdateAfterBindStorageBuffers < 2))
        return {};
    if (direct)
        shared += 10;
    if (!frames ||
        images <= shared ||
        samplers <= shared ||
        !p.maxDescriptorSetUpdateAfterBindStorageBuffers ||
        !p.maxPerStageDescriptorUpdateAfterBindStorageBuffers ||
        p.maxPerStageUpdateAfterBindResources <= shared + buffers)
        return {};
    // Only the texture set uses an update-after-bind pool. Fragment stages
    // also see the shared material layout and the record buffer.
    const auto slots = std::min(p.maxUpdateAfterBindDescriptorsInAllPools / frames, p.maxPerStageUpdateAfterBindResources - shared - buffers);
    if (slots < 2)
        return {};
    const auto sampler_count = std::min({ 16u, samplers - shared, slots - 1 });
    return { std::min({ 8192u, images - shared, slots - sampler_count }), sampler_count };
}
} // namespace xray::render::vulkan
