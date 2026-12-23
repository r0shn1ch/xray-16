#pragma once
#include <nvrhi/vulkan.h>
#include <functional>
#include <memory>
#include <utility>

namespace nvrhi::vulkan
{
// One synchronous createTexture call. TextureDesc cannot express input or
// transient attachments, queue sharing or an exact set of transfer usages.
struct FrameTextureRequest
{
    using Allocate = std::function<bool(VkImage, const VkAllocationCallbacks*, VkDeviceMemory&)>;
    // The backend exposes the creation info for the lifetime of the texture.
    using QueueFamilies = std::unique_ptr<uint32_t[], void (*)(uint32_t*)>;
    QueueFamilies families{ nullptr, nullptr };
    const TextureDesc& desc;
    const VkImageCreateInfo& info;
    Allocate allocate;
    FrameTextureRequest* previous;

    static inline thread_local FrameTextureRequest* s_current{};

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
