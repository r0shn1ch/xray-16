#pragma once
#include <nvrhi/vulkan.h>
#include <functional>
#include <utility>

namespace nvrhi::vulkan
{
// One synchronous createTexture call. TextureDesc cannot express input or
// transient attachments, queue sharing or an exact set of transfer usages.
struct FrameTextureRequest
{
    using Allocate = std::function<bool(VkImage, const VkAllocationCallbacks*, VkDeviceMemory&)>;
    const TextureDesc& desc;
    const VkImageCreateInfo& info;
    Allocate allocate;
    const FrameTextureRequest* previous;

    static inline thread_local const FrameTextureRequest* s_current{};

    FrameTextureRequest(const TextureDesc& d, const VkImageCreateInfo& i, Allocate a) : desc(d), info(i), allocate(std::move(a)), previous(s_current)
    {
        s_current = this;
    }

    ~FrameTextureRequest()
    {
        s_current = previous;
    }

    FrameTextureRequest(const FrameTextureRequest&) = delete;
    FrameTextureRequest& operator=(const FrameTextureRequest&) = delete;
};
} // namespace nvrhi::vulkan
