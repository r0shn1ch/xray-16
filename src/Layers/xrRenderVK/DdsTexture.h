#pragma once

#include "xrCommon/xr_vector.h"
#include <vulkan/vulkan.h>

#include <cstddef>
#include <cstdint>
#include "xrCommon/xr_string.h"

namespace xray::render::vulkan
{
struct DdsTexture
{
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkExtent3D extent{};
    uint32_t mip_levels{};
    // Vulkan array layers; cube maps use six layers as well.
    uint32_t layers = 1;
    bool cube{};
    // Volume images use extent.depth and always have one array layer.
    bool volume{};
    xr_vector<std::uint8_t> pixels;
    xr_vector<VkBufferImageCopy> copies;
    uint32_t source_width{}, source_height{}, first_mip{};
};

// Accepts legacy 2D/cube/volume DDS and DX10 2D/cube arrays and volumes from
// the game's virtual filesystem. 1D targets are unsupported.
bool decode_dds(const void* data, size_t size, bool bc_supported, DdsTexture& result, xr_string& error, uint32_t maximum_dimension = 0, uint32_t mip_skip = 0);
} // namespace xray::render::vulkan
