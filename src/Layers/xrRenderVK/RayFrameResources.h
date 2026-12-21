#pragma once
#include "RayGeneratePass.h"
#include "xrCommon/xr_string.h"
#include "RayVisibilityPass.h"
#include "FrameImagePool.h"
#include "xrCommon/xr_vector.h"

namespace xray::render::vulkan
{
// The image pool, G-buffer views and sampler outlive this object. The owner
// waits for GPU idle before destroying or rebuilding these frame resources.
class RayFrameResources
{
public:
    ~RayFrameResources()
    {
        destroy();
    }

    RayFrameResources() = default;
    RayFrameResources(const RayFrameResources&) = delete;
    RayFrameResources& operator=(const RayFrameResources&) = delete;
    bool initialize(VkPhysicalDevice physical, VkDevice device, PFN_vkGetDeviceProcAddr get, VkExtent2D extent, const xr_vector<VkImageView>& depth,
        const xr_vector<VkImageView>& normal, VkSampler sampler, const VkPhysicalDeviceProperties& properties, const VkPhysicalDeviceMemoryProperties& memory,
        const BufferResourceDispatch& buffers, const FrameDispatch& images, FrameImagePool& pool, VkPipelineCache cache, xr_string& error,
        bool reconstruct_normals = false);
    void destroy();

    RayGeneratePass& generator()
    {
        return m_generator;
    }

    RayVisibilityPass& visibility()
    {
        return m_visibility;
    }

    BufferResource& rays(uint32_t index)
    {
        return m_rays.at(index);
    }

    BufferResource& hits(uint32_t index)
    {
        return m_hits.at(index);
    }

    VkImageView view(uint32_t index) const
    {
        return index < m_views.size() ? m_views[index] : VK_NULL_HANDLE;
    }

    VkImage image(uint32_t index) const
    {
        return index < m_images.size() ? m_images[index] : VK_NULL_HANDLE;
    }

    uint32_t count() const
    {
        return static_cast<uint32_t>(m_views.size());
    }

    VkImageLayout layout(uint32_t index) const
    {
        return m_layouts.at(index);
    }

    void mark_recorded(uint32_t index)
    {
        m_layouts.at(index) = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }

private:
    VkDevice m_device{};
    FrameDispatch m_image_dispatch{};
    FrameImagePool* m_pool{};
    xr_vector<BufferResource> m_rays, m_hits;
    xr_vector<VkImage> m_images;
    xr_vector<VkImageView> m_views;
    xr_vector<VkImageLayout> m_layouts;
    RayGeneratePass m_generator;
    RayVisibilityPass m_visibility;
};
} // namespace xray::render::vulkan
