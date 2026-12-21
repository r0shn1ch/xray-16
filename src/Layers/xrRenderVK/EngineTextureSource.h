#pragma once

#include "TextureUpload.h"
#include "xrCommon/xr_string.h"
#include "xrCommon/xr_vector.h"

namespace xray::render::vulkan
{
void apply_texture_color_space(DdsTexture& decoded, bool force_linear);

// The caller owns filesystem lookup and the reader. These bytes may come from
// loose game files, archives, or mod overrides; no host filesystem path is needed.
bool upload_engine_texture(VkDevice device, VkQueue queue, VkCommandPool pool, const VkPhysicalDeviceMemoryProperties& memory_types,
    const TextureUploadDispatch& vk, const void* bytes, size_t size, bool bc_supported, UploadedTexture& result, xr_vector<PendingTextureUpload>& pending,
    ImageStateTracker& states, xr_string& error, VkExtent3D* decoded_extent = nullptr, bool* decoded_cube = nullptr, uint32_t maximum_dimension = 0,
    uint32_t mip_skip = 0, bool force_linear = false, uint32_t* decoded_layers = nullptr, bool* decoded_volume = nullptr);
} // namespace xray::render::vulkan
