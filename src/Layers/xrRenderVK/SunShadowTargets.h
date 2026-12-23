#pragma once

#include "AmbientOcclusionTaps.h"
#include "xrCommon/xr_string.h"
#include "BufferResource.h"
#include "FrameContext.h"
#include "xrCommon/xr_vector.h"

namespace xray::render::vulkan
{
inline constexpr float SUN_SHADOW_NEAR_PLANE = 1.f;
inline constexpr float SUN_SHADOW_FAR_PLANE = 320.f;
// Three centimeters cover more than six D16 depth steps over this span.
// The caster pass also applies its own raster depth bias.
inline constexpr float SUN_SHADOW_RECEIVER_OFFSET = .03f;

struct alignas(16) SunShadowUniform
{
    float inverse_view_projection[16]{};
    float sun_view_projection[16]{};
    // Bias, diagnostic mode, map edge fade (negative disables the map).
    float options[4]{ SUN_SHADOW_RECEIVER_OFFSET / (SUN_SHADOW_FAR_PLANE - SUN_SHADOW_NEAR_PLANE), 0.f, 0.f, 0.f };
    float ambient_color[4]{}; // RGB ambient; alpha enables RT visibility sampling
    float hemi_color[4]{};
    float rain_view_projection[16]{};
    // Density, near/far distance falloff, and animation time.
    float rain_params[4]{};
    // Legacy fog visibility plane and its weather color.
    float fog_plane[4]{ 0.f, 0.f, 0.f, 1.f };
    float fog_color[3]{};
    float rain_receiver_offset{ .035f };
    float ao_settings[4]{}; // directions, AO mode, sun filter relative to medium, reserved
    AmbientOcclusionTaps ao_tap_offsets{};
};

static_assert(sizeof(SunShadowUniform) == 560);

// Each acquired swapchain image owns a depth map and its uniform buffer;
// neither is overwritten while that image may still be in flight.
class SunShadowTargets
{
public:
    struct Region
    {
        VkRect2D clear_area;
        std::optional<VkRect2D> caster_scissor;
        bool preserve_contents{};
    };

    ~SunShadowTargets()
    {
        destroy();
    }

    bool initialize(VkDevice device, VkFormat depth_format, uint32_t image_count, const VkPhysicalDeviceMemoryProperties& memory, const FrameDispatch& dispatch,
        const BufferResourceDispatch& buffers, PFN_vkCreateSampler create_sampler, PFN_vkDestroySampler destroy_sampler, xr_string& error,
        FrameImagePool* image_pool = nullptr, uint32_t size = SIZE, PFN_vkGetRenderAreaGranularity get_granularity = nullptr);
    bool update_uniform(uint32_t image, const SunShadowUniform& constants, xr_string& error);
    bool needs_pass(uint32_t image, bool draw_casters) const;
    Region region(uint32_t image, std::optional<VkRect2D> caster_scissor) const;
    bool begin(const FrameRecordingContext& frame, const Region& region, FrameRecordingContext& shadow_frame, xr_string& error);
    void end(const FrameRecordingContext& frame, bool drew_casters);
    void invalidate_contents();
    bool set_visibility_enabled(uint32_t image, bool enabled, xr_string& error);

    VkRenderPass render_pass() const
    {
        return m_pass;
    }

    VkImage image(uint32_t index) const
    {
        return index < m_targets.size() ? m_targets[index].image : VK_NULL_HANDLE;
    }

    VkImageView view(uint32_t index) const
    {
        return index < m_targets.size() ? m_targets[index].view : VK_NULL_HANDLE;
    }

    VkBuffer uniform(uint32_t index) const
    {
        return index < m_targets.size() ? m_targets[index].constants.handle() : VK_NULL_HANDLE;
    }

    VkSampler sampler() const
    {
        return m_sampler;
    }

    uint32_t size() const
    {
        return m_size;
    }

    VkFormat format() const
    {
        return m_format;
    }

    void swap(SunShadowTargets& other) noexcept;
    void destroy();
    static constexpr uint32_t SIZE = 1024;

private:
    struct Target
    {
        VkImage image{};
        VkImageView view{};
        VkDeviceMemory memory{};
        VkFramebuffer framebuffer{};
        BufferResource constants;
        VkRect2D previous_casters{};
        bool contents_valid{};
        bool known_clear{};
    };

    VkDevice m_device{};
    VkRenderPass m_pass{};
    VkRenderPass m_partial_pass{};
    VkExtent2D m_granularity{ 1, 1 };
    VkSampler m_sampler{};
    uint32_t m_size{ SIZE };
    VkFormat m_format{ VK_FORMAT_UNDEFINED };
    FrameDispatch m_vk{};
    PFN_vkDestroySampler m_destroy_sampler{};
    FrameImagePool* m_image_pool{};
    xr_vector<Target> m_targets;
};
} // namespace xray::render::vulkan
