#pragma once

#include <vulkan/vulkan.h>

#include "xrCommon/xr_string.h"

namespace xray::render::vulkan
{
struct VulkanLoaderDispatch
{
    int (*load_library)(const char* path){};
    void (*unload_library)(){};
    PFN_vkGetInstanceProcAddr (*get_instance_proc_addr)(){};
    const char* (*get_error)(){};
};

// Tests the loader, instance and a graphics device with the swapchain extension.
// Surface presentation support is checked once SDL has created the game window.
bool probe_vulkan_loader(xr_string& error, const VulkanLoaderDispatch& dispatch);
bool probe_vulkan_loader(xr_string& error);
} // namespace xray::render::vulkan
