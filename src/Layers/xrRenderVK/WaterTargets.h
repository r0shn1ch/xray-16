#pragma once

#include "FrameContext.h"
#include "xrCommon/xr_string.h"
#include "BufferResource.h"
#include "WaterWaveUpload.h"
#include "xrCommon/xr_vector.h"

namespace xray::render::vulkan
{
struct alignas(16) WaterSceneUniform
{
    float inverse_view_projection[16]{};
    float camera_position[4]{};
    float fog_plane[4]{ 0.f, 0.f, 0.f, 1.f };
    float fog_color[3]{};
    float environment_blend{};
};

static_assert(sizeof(WaterSceneUniform) == 112);
constexpr size_t WATER_UNIFORM_RANGE = sizeof(WaterSceneUniform) + 16 + sizeof(WaterWaveUpload::layers);
static_assert(WATER_UNIFORM_RANGE <= 16384);
static_assert(sizeof(WaterWaveUpload::Layer) == 16 + 450 * 16);

// The opaque snapshot serves water refraction. After
// transparent world rendering, particles reuse that snapshot and the field image.
class WaterTargets
{
public:
    WaterWaveUpload m_wave_upload;

    ~WaterTargets()
    {
        destroy();
    }

    bool initialize(VkPhysicalDevice physical, VkDevice device, VkFormat format, VkExtent2D extent, uint32_t count,
        const VkPhysicalDeviceMemoryProperties& memory, const FrameDispatch& dispatch, const BufferResourceDispatch& buffers, xr_string& error,
        bool refraction_only = false, FrameImagePool* image_pool = nullptr, VkRenderPass mask_pass = VK_NULL_HANDLE,
        const xr_vector<VkImageView>& depth_views = {});
    bool write_uniform(uint32_t index, const WaterSceneUniform& value, xr_string& error);
    bool capture(VkCommandBuffer command, VkImage source, uint32_t index);
    bool capture_distortion(VkCommandBuffer command, VkImage source, uint32_t index);
    VkFramebuffer distortion_framebuffer(uint32_t index) const;
    void finish_distortion_field(VkCommandBuffer command, uint32_t index) const;
    VkImageView refraction(uint32_t index) const;
    VkImageView distortion_field(uint32_t index) const;
    VkBuffer uniform(uint32_t index) const;
    void destroy();

private:
    struct Image
    {
        VkImage image{};
        VkDeviceMemory memory{};
        VkImageView view{};
    };

    struct Target
    {
        Image refraction, field;
        BufferResource constants;
        VkFramebuffer mask_framebuffer{};
    };

    bool make_image(Image& image, xr_string& error, bool attachment = false);
    bool make_image(Image& image, VkFormat format, VkExtent2D extent, VkImageUsageFlags usage, VkImageAspectFlags aspect, xr_string& error);
    void release_image(Image& image);
    bool capture_images(VkCommandBuffer command, VkImage source, uint32_t index, bool distortion);
    VkDevice m_device{};
    VkFormat m_format{ VK_FORMAT_UNDEFINED };
    VkExtent2D m_extent{};
    VkPhysicalDeviceMemoryProperties m_memory{};
    FrameDispatch m_vk{};
    FrameImagePool* m_image_pool{};
    xr_vector<Target> m_targets;
};
} // namespace xray::render::vulkan
