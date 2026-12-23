#pragma once
#include "xrCommon/xr_smart_pointers.h"
#include <vulkan/vulkan.h>
#include <memory>

namespace nvrhi
{
class IDevice;
}

namespace xray::render::vulkan
{
class UploadListCache;

// All tracked copies use the same graphics queue. Other queues retain their
// native fences, and must never be compared to this submission counter.
struct UploadTimeline
{
    nvrhi::IDevice* owner{};
    VkQueue queue{};
    VkSemaphore semaphore{};
    PFN_vkWaitSemaphores wait{};
    PFN_vkGetSemaphoreCounterValue counter{};
    xr_shared_ptr<UploadListCache> lists;
};
} // namespace xray::render::vulkan
