#pragma once

#include <cstdint>

#include <cstddef>

namespace xray::render::vulkan
{

constexpr uint32_t kClusterAttrDirections = 9;
constexpr uint32_t kClusterAttrWeighted = kClusterAttrDirections + 2;
constexpr uint32_t kClusterAttrStride = kClusterAttrWeighted + 2;
constexpr uint32_t kClusterAttrProtectMask =
    ((1u << (kClusterAttrStride - kClusterAttrDirections)) - 1u) << kClusterAttrDirections;

bool ClusterMeshDeviation(
    const float* positions, size_t positionStride,
    const float* attributes, size_t attributeStride,
    const float* attributeWeights, uint32_t attributeCount,
    const uint32_t* source, size_t sourceCount,
    const uint32_t* result, size_t resultCount,
    float& outDeviation);

}
