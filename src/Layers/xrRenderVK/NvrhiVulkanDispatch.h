#pragma once

#include <nvrhi/vulkan.h>

namespace xray::render::vulkan
{
nvrhi::vulkan::DeviceHandle create_nvrhi_vulkan_device(const nvrhi::vulkan::DeviceDesc& description,
    PFN_vkGetInstanceProcAddr get_instance_proc, uint32_t api_version);
}
