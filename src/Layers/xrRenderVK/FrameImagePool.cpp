#include "FrameImagePool.h"
#include "xrCommon/xr_string.h"
#include "xrCommon/xr_vector.h"
#include <cmath>

#include <algorithm>
#include <utility>

#if defined(XRAY_HAS_NVRHI_VULKAN)
#    include "NvrhiFrameTexture.h"
#    include "xrCore/xrMemory.h"

namespace
{
nvrhi::Format to_nvrhi_format(VkFormat format)
{
    for (uint32_t i = 1; i < static_cast<uint32_t>(nvrhi::Format::COUNT); ++i)
    {
        const auto candidate = static_cast<nvrhi::Format>(i);
        if (nvrhi::vulkan::convertFormat(candidate) == format)
            return candidate;
    }
    return nvrhi::Format::UNKNOWN;
}
} // namespace
#endif

namespace xray::render::vulkan
{
FrameImageSharing frame_image_sharing(uint32_t graphics_family, uint32_t compute_family)
{
    FrameImageSharing sharing;
    if (graphics_family == VK_QUEUE_FAMILY_IGNORED || compute_family == VK_QUEUE_FAMILY_IGNORED || graphics_family == compute_family)
        return sharing;
    sharing.mode = VK_SHARING_MODE_CONCURRENT;
    sharing.queue_families = { graphics_family, compute_family };
    std::sort(sharing.queue_families.begin(), sharing.queue_families.end());
    return sharing;
}

FrameImagePool::Descriptor FrameImagePool::describe(const VkImageCreateInfo& info)
{
    Descriptor descriptor{ info.flags, info.imageType, info.format, info.extent, info.mipLevels, info.arrayLayers, info.samples, info.tiling, info.usage,
        info.sharingMode, {}, info.initialLayout };
    if (info.sharingMode == VK_SHARING_MODE_CONCURRENT && info.pQueueFamilyIndices)
    {
        descriptor.sharing_queue_families.assign(info.pQueueFamilyIndices, info.pQueueFamilyIndices + info.queueFamilyIndexCount);
        std::sort(descriptor.sharing_queue_families.begin(), descriptor.sharing_queue_families.end());
    }
    return descriptor;
}

bool FrameImagePool::initialize(VkDevice device, const VkPhysicalDeviceMemoryProperties& memory, const FrameImagePoolDispatch& dispatch,
    nvrhi::vulkan::DeviceHandle nvrhi_device)
{
    reset();
    if (!device ||
        !dispatch.create_image ||
        !dispatch.destroy_image ||
        !dispatch.get_requirements ||
        !dispatch.allocate_memory ||
        !dispatch.free_memory ||
        !dispatch.bind_memory)
        return false;
    m_device = device;
    m_memory = memory;
    m_vk = dispatch;
    m_nvrhi_device = std::move(nvrhi_device);
    return true;
}

MemoryForecast FrameImagePool::forecast_resize(VkExtent2D scene, VkExtent2D next_scene, VkExtent2D output, VkExtent2D next_output,
    VkSampleCountFlagBits samples) const
{
    MemoryForecast forecast;
    for (const auto& entry : m_entries)
    {
        if (!entry.in_use)
            continue;
        const auto& d = entry.descriptor;
        const auto matches = [&](VkExtent2D extent)
        {
            return d.extent.width == extent.width && d.extent.height == extent.height;
        };
        // Use the driver's actual allocation footprint, including tiling and
        // mips. For ambiguous equal-size targets take the larger growth.
        const auto growth = [](VkExtent2D old, VkExtent2D next) -> double
        {
            if (!old.width || !old.height)
                return 1.;
            return (double(next.width) * next.height) / (double(old.width) * old.height);
        };
        double scale = 1.;
        if (matches(scene) || entry.owner == ImageOwner::Water)
            scale = (std::max)(scale, growth(scene, next_scene));
        if (matches(output))
            scale = (std::max)(scale, growth(output, next_output));
        if (matches(scene) &&
            samples > d.samples &&
            entry.owner == ImageOwner::Frame &&
            (d.usage & (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)))
            scale *= double(samples) / double(d.samples);
        const double bytes = double(entry.allocation) * scale;
        forecast.add(entry.heap, bytes >= double(UINT64_MAX) ? UINT64_MAX : VkDeviceSize(std::ceil(bytes)), entry.alignment);
    }
    return forecast;
}

FrameMemoryUsage FrameImagePool::usage() const
{
    if (!m_usage_dirty)
        return m_usage;
    m_usage = {};
    // Count each allocation once, regardless of which backend owns it.
    for (const auto& entry : m_entries)
    {
        if (!entry.in_use)
            m_usage.idle_images += entry.allocation;
        else if (entry.owner == ImageOwner::Shadow)
            m_usage.shadows += entry.allocation;
        else if (entry.owner == ImageOwner::Water)
            m_usage.water += entry.allocation;
        else if (entry.owner == ImageOwner::History)
            m_usage.history += entry.allocation;
        else
            m_usage.frame += entry.allocation;
    }
    m_usage_dirty = false;
    return m_usage;
}

bool FrameImagePool::acquire(const VkImageCreateInfo& info, VkImage& image, xr_string& error, ImageOwner owner)
{
    m_usage_dirty = true;
    image = VK_NULL_HANDLE;
    const bool valid_shape = (info.imageType == VK_IMAGE_TYPE_1D && info.extent.height == 1 && info.extent.depth == 1) ||
        (info.imageType == VK_IMAGE_TYPE_2D && info.extent.depth == 1) ||
        (info.imageType == VK_IMAGE_TYPE_3D && info.extent.depth && info.arrayLayers == 1);
    if (!m_device ||
        info.sType != VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO ||
        info.pNext ||
        !valid_shape ||
        !info.extent.width ||
        !info.extent.height ||
        !info.mipLevels ||
        !info.arrayLayers ||
        (info.sharingMode == VK_SHARING_MODE_EXCLUSIVE && (info.queueFamilyIndexCount != 0 || info.pQueueFamilyIndices != nullptr)) ||
        (info.sharingMode == VK_SHARING_MODE_CONCURRENT && (info.queueFamilyIndexCount < 2 || !info.pQueueFamilyIndices)) ||
        (info.sharingMode != VK_SHARING_MODE_EXCLUSIVE && info.sharingMode != VK_SHARING_MODE_CONCURRENT))
    {
        error = "frame image pool needs a valid image shape and sharing description";
        return false;
    }
    Descriptor descriptor = describe(info);
    const auto& families = descriptor.sharing_queue_families;
    if (!families.empty() &&
        (families.back() == VK_QUEUE_FAMILY_IGNORED || std::adjacent_find(families.begin(), families.end()) != families.end()))
    {
        error = "frame image pool needs distinct concurrent queue families";
        return false;
    }
    constexpr VkImageUsageFlags reusable_usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
        VK_IMAGE_USAGE_TRANSFER_DST_BIT |
        VK_IMAGE_USAGE_SAMPLED_BIT |
        VK_IMAGE_USAGE_STORAGE_BIT |
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
    Entry* reusable = nullptr;
    for (Entry& entry : m_entries)
    {
        if (entry.in_use)
            continue;
        if (entry.descriptor == descriptor)
        {
            reusable = &entry;
            break;
        }
        if (!reusable &&
            descriptor.initial_layout == VK_IMAGE_LAYOUT_UNDEFINED &&
            !(entry.descriptor.usage & ~reusable_usage) &&
            (entry.descriptor.usage & descriptor.usage) == descriptor.usage &&
            entry.descriptor.same_layout(descriptor))
            reusable = &entry;
    }
    if (reusable)
    {
        reusable->owner = owner;
        reusable->in_use = true;
        reusable->last_used = m_frame;
        image = reusable->image;
        error.clear();
        return true;
    }

    VkMemoryRequirements requirements{};
    VkMemoryAllocateInfo allocation{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
    const auto allocate = [&](VkImage created, const VkAllocationCallbacks* callbacks, VkDeviceMemory& memory)
    {
        m_vk.get_requirements(m_device, created, &requirements);
        uint32_t regular = UINT32_MAX, lazy = UINT32_MAX;
        for (uint32_t i = 0; i < m_memory.memoryTypeCount; ++i)
        {
            const auto flags = m_memory.memoryTypes[i].propertyFlags;
            if (!(requirements.memoryTypeBits & (1u << i)) || !(flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) || (flags & VK_MEMORY_PROPERTY_PROTECTED_BIT))
                continue;
            if (flags & VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT)
            {
                if ((info.usage & VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT) && lazy == UINT32_MAX)
                    lazy = i;
            }
            else if (regular == UINT32_MAX)
                regular = i;
        }
        if (regular == UINT32_MAX && lazy == UINT32_MAX)
        {
            error = "frame image pool has no device-local memory type";
            return false;
        }
        allocation.allocationSize = requirements.size;
        allocation.memoryTypeIndex = lazy != UINT32_MAX ? lazy : regular;
        VkResult allocated = m_vk.allocate_memory(m_device, &allocation, callbacks, &memory);
        if (allocated == VK_ERROR_OUT_OF_DEVICE_MEMORY && lazy != UINT32_MAX && regular != UINT32_MAX)
        {
            allocation.memoryTypeIndex = regular;
            allocated = m_vk.allocate_memory(m_device, &allocation, callbacks, &memory);
        }
        if (allocated == VK_ERROR_OUT_OF_DEVICE_MEMORY)
        {
            const auto before = m_entries.size();
            m_entries.erase(std::remove_if(m_entries.begin(), m_entries.end(),
                               [&](Entry& entry)
                               {
                                   if (entry.in_use)
                                       return false;
                                   destroy(entry);
                                   return true;
                               }),
                m_entries.end());
            if (m_entries.size() != before)
                allocated = m_vk.allocate_memory(m_device, &allocation, callbacks, &memory);
        }
        if (allocated != VK_SUCCESS)
        {
            error = "frame image pool could not allocate memory";
            return false;
        }
        if (m_vk.bind_memory(m_device, created, memory, 0) != VK_SUCCESS)
        {
            m_vk.free_memory(m_device, memory, callbacks);
            memory = VK_NULL_HANDLE;
            error = "frame image pool could not bind memory";
            return false;
        }
        return true;
    };
    VkImage created{};
    VkDeviceMemory memory{};
    nvrhi::TextureHandle texture;
#if defined(XRAY_HAS_NVRHI_VULKAN)
    constexpr VkImageUsageFlags frame_usage = reusable_usage | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT;
    if (m_nvrhi_device && !info.flags && info.tiling == VK_IMAGE_TILING_OPTIMAL && info.initialLayout == VK_IMAGE_LAYOUT_UNDEFINED && !(info.usage & ~frame_usage))
    {
        const nvrhi::Format format = to_nvrhi_format(info.format);
        if (format != nvrhi::Format::UNKNOWN)
        {
            nvrhi::TextureDesc texture_desc{};
            texture_desc.width = info.extent.width;
            texture_desc.height = info.extent.height;
            texture_desc.depth = info.extent.depth;
            texture_desc.arraySize = info.arrayLayers;
            texture_desc.mipLevels = info.mipLevels;
            texture_desc.sampleCount = static_cast<uint32_t>(info.samples);
            texture_desc.format = format;
            using Dimension = nvrhi::TextureDimension;
            const bool array = info.arrayLayers > 1;
            if (info.imageType == VK_IMAGE_TYPE_3D)
                texture_desc.dimension = Dimension::Texture3D;
            else if (info.imageType == VK_IMAGE_TYPE_1D)
                texture_desc.dimension = array ? Dimension::Texture1DArray : Dimension::Texture1D;
            else if (info.samples != VK_SAMPLE_COUNT_1_BIT)
                texture_desc.dimension = array ? Dimension::Texture2DMSArray : Dimension::Texture2DMS;
            else
                texture_desc.dimension = array ? Dimension::Texture2DArray : Dimension::Texture2D;
            texture_desc.isShaderResource = (info.usage & VK_IMAGE_USAGE_SAMPLED_BIT) != 0;
            texture_desc.isRenderTarget = (info.usage & (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)) != 0;
            texture_desc.isUAV = (info.usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0;
            texture_desc.debugName = "Vulkan frame image pool";

            nvrhi::vulkan::FrameTextureRequest request(texture_desc, info, allocate);
            if (!families.empty())
            {
                request.families = { xr_alloc<uint32_t>(families.size()), [](uint32_t* data) { xr_free(data); } };
                std::copy_n(info.pQueueFamilyIndices, families.size(), request.families.get());
            }
            error.clear();
            texture = m_nvrhi_device->createTexture(texture_desc);
            if (!texture)
            {
                if (error.empty())
                    error = "NVRHI frame texture creation failed";
                return false;
            }
            created = VkImage(texture->getNativeObject(nvrhi::ObjectTypes::VK_Image).integer);
            if (!created || !allocation.allocationSize)
            {
                error = "NVRHI frame texture did not use the frame pool allocator";
                return false;
            }
        }
    }
#endif
    if (!texture)
    {
        if (m_vk.create_image(m_device, &info, nullptr, &created) != VK_SUCCESS)
        {
            error = "frame image pool could not create image";
            return false;
        }
        if (!allocate(created, nullptr, memory))
        {
            m_vk.destroy_image(m_device, created, nullptr);
            return false;
        }
    }
    m_entries.push_back({ std::move(descriptor), created, memory, std::move(texture), m_frame, true, owner, allocation.allocationSize,
        m_memory.memoryTypes[allocation.memoryTypeIndex].heapIndex, requirements.alignment });
    image = created;
    error.clear();
    return true;
}

nvrhi::ITexture* FrameImagePool::nvrhi_texture(VkImage image) const
{
    for (const Entry& entry : m_entries)
        if (entry.in_use && entry.image == image)
            return entry.nvrhi_texture.Get();
    return nullptr;
}

bool FrameImagePool::release(VkImage image)
{
    for (Entry& entry : m_entries)
        if (entry.image == image && entry.in_use)
        {
            m_usage_dirty = true;
            entry.in_use = false;
            entry.last_used = m_frame;
            return true;
        }
    return false;
}

void FrameImagePool::destroy(Entry& entry)
{
    m_usage_dirty = true;
    if (entry.nvrhi_texture)
        entry.nvrhi_texture = nullptr;
    else if (entry.image)
        m_vk.destroy_image(m_device, entry.image, nullptr);
    if (entry.memory)
        m_vk.free_memory(m_device, entry.memory, nullptr);
}

VkDeviceSize FrameImagePool::trim(const MemoryForecast& forecast, const MemoryBudget& budget)
{
    VkDeviceSize freed = 0;
    for (uint32_t heap = 0; heap < budget.size(); ++heap)
    {
        auto remaining = forecast.deficit(budget, heap);
        while (remaining)
        {
            auto oldest = m_entries.end();
            for (auto it = m_entries.begin(); it != m_entries.end(); ++it)
                if (!it->in_use && it->heap == heap && (oldest == m_entries.end() || it->last_used < oldest->last_used))
                    oldest = it;
            if (oldest == m_entries.end())
                break;
            remaining -= (std::min)(remaining, oldest->allocation);
            freed += oldest->allocation;
            destroy(*oldest);
            m_entries.erase(oldest);
        }
    }
    return freed;
}

void FrameImagePool::tick()
{
    ++m_frame;
    for (size_t i = 0; i < m_entries.size();)
        if (!m_entries[i].in_use && m_frame - m_entries[i].last_used >= EVICT_AFTER_FRAMES)
        {
            destroy(m_entries[i]);
            m_entries[i] = m_entries.back();
            m_entries.pop_back();
        }
        else
            ++i;
}

void FrameImagePool::reset()
{
    if (m_device)
        for (Entry& entry : m_entries)
            destroy(entry);
    m_entries.clear();
    m_nvrhi_device = nullptr;
    m_device = VK_NULL_HANDLE;
    m_memory = {};
    m_vk = {};
    m_frame = 0;
}
} // namespace xray::render::vulkan
