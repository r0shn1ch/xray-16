#pragma once

#include "FrameMemoryUsage.h"
#include "MemoryBudget.h"
#include "xrCommon/xr_vector.h"
#include <vulkan/vulkan.h>
#include <nvrhi/vulkan.h>

#include <cstdint>
#include "xrCommon/xr_string.h"

namespace xray::render::vulkan
{
struct FrameImagePoolDispatch
{
    PFN_vkCreateImage create_image{};
    PFN_vkDestroyImage destroy_image{};
    PFN_vkGetImageMemoryRequirements get_requirements{};
    PFN_vkAllocateMemory allocate_memory{};
    PFN_vkFreeMemory free_memory{};
    PFN_vkBindImageMemory bind_memory{};
};

// Resources shared by graphics and compute use concurrent sharing only when
// those roles belong to different Vulkan queue families. Queue indices within
// one family do not require an ownership transfer.
struct FrameImageSharing
{
    VkSharingMode mode = VK_SHARING_MODE_EXCLUSIVE;
    xr_vector<uint32_t> queue_families;

    void apply(VkImageCreateInfo& info) const
    {
        info.sharingMode = mode;
        info.queueFamilyIndexCount = static_cast<uint32_t>(queue_families.size());
        info.pQueueFamilyIndices = queue_families.empty() ? nullptr : queue_families.data();
    }
};

FrameImageSharing frame_image_sharing(uint32_t graphics_family, uint32_t compute_family);

// Exact-match Vulkan image pool for renderer-owned offscreen targets.
// release() is called only after all GPU use has completed; views and framebuffers must be
// destroyed before releasing their image. In-use entries are never recycled.
class FrameImagePool
{
public:
    FrameImagePool() = default;

    ~FrameImagePool()
    {
        reset();
    }

    FrameImagePool(const FrameImagePool&) = delete;
    FrameImagePool& operator=(const FrameImagePool&) = delete;

    bool initialize(VkDevice device, const VkPhysicalDeviceMemoryProperties& memory, const FrameImagePoolDispatch& dispatch,
        nvrhi::vulkan::DeviceHandle nvrhi_device = {});

    nvrhi::IDevice* nvrhi_device() const
    {
        return m_nvrhi_device.Get();
    }

    bool initialized() const
    {
        return m_device != VK_NULL_HANDLE;
    }

    bool acquire(const VkImageCreateInfo& info, VkImage& image, xr_string& error, ImageOwner owner = ImageOwner::Frame);
    FrameMemoryUsage usage() const;
    MemoryForecast forecast_resize(VkExtent2D scene, VkExtent2D next_scene, VkExtent2D output, VkExtent2D next_output, VkSampleCountFlagBits samples) const;
    // Borrowed while acquired. Native-only formats and image flags have no NVRHI handle.
    nvrhi::ITexture* nvrhi_texture(VkImage image) const;

    VkDeviceSize allocation_bytes(VkImage image) const
    {
        for (const auto& entry : m_entries)
            if (entry.in_use && entry.image == image)
                return entry.allocation;
        return 0;
    }

    bool release(VkImage image);
    VkDeviceSize trim(const MemoryForecast& forecast, const MemoryBudget& budget);
    void tick();
    void reset();

private:
    struct Descriptor
    {
        VkImageCreateFlags flags{};
        VkImageType type{};
        VkFormat format{};
        VkExtent3D extent{};
        uint32_t mips{}, layers{};
        VkSampleCountFlagBits samples{};
        VkImageTiling tiling{};
        VkImageUsageFlags usage{};
        VkSharingMode sharing{};
        xr_vector<uint32_t> sharing_queue_families;
        VkImageLayout initial_layout{};

        bool operator==(const Descriptor& other) const
        {
            return usage == other.usage && same_layout(other);
        }

        bool same_layout(const Descriptor& other) const
        {
            return flags == other.flags &&
                type == other.type &&
                format == other.format &&
                extent.width == other.extent.width &&
                extent.height == other.extent.height &&
                extent.depth == other.extent.depth &&
                mips == other.mips &&
                layers == other.layers &&
                samples == other.samples &&
                tiling == other.tiling &&
                sharing == other.sharing &&
                sharing_queue_families == other.sharing_queue_families &&
                initial_layout == other.initial_layout;
        }
    };

    struct Entry
    {
        Descriptor descriptor{};
        VkImage image{};
        VkDeviceMemory memory{};
        nvrhi::TextureHandle nvrhi_texture;
        uint64_t last_used{};
        bool in_use{};
        ImageOwner owner{};
        VkDeviceSize allocation{};
        uint32_t heap{};
        VkDeviceSize alignment{};
    };

    static Descriptor describe(const VkImageCreateInfo& info);
    void destroy(Entry& entry);

    VkDevice m_device{};
    VkPhysicalDeviceMemoryProperties m_memory{};
    FrameImagePoolDispatch m_vk{};
    nvrhi::vulkan::DeviceHandle m_nvrhi_device;
    xr_vector<Entry> m_entries;
    mutable FrameMemoryUsage m_usage{};
    mutable bool m_usage_dirty{ true };
    uint64_t m_frame{};
    static constexpr uint64_t EVICT_AFTER_FRAMES = 4;
};
} // namespace xray::render::vulkan
