#pragma once

#if defined(XR_PLATFORM_ANDROID)

#include "xrCommon/xr_string.h"

namespace AndroidVulkanSmoke
{
// Draws and reads back a Vulkan triangle without game assets in smoke mode.
// This is an independent diagnostic path, not a gameplay renderer.
bool Run(xr_string& reason);
}

#endif
