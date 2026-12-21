#pragma once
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
    std::shared_ptr<UploadListCache> lists;
};
} // namespace xray::render::vulkan
