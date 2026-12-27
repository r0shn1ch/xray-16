#pragma once

#include "FrameContext.h"
#include "FsrMaskPass.h"
#include "xrCommon/xr_vector.h"
#include "xrCommon/xr_smart_pointers.h"

#include <array>
#include <cstdint>
#include "xrCommon/xr_string.h"
#include <utility>

#if defined(XRAY_HAS_FSR3)
#    include <FidelityFX/host/ffx_fsr3.h>
#    include <FidelityFX/host/backends/vk/ffx_vk.h>
#endif

namespace xray::render::vulkan
{
class Fsr3Upscaler
{
public:
    Fsr3Upscaler() = default;

    ~Fsr3Upscaler()
    {
        destroy();
    }

    Fsr3Upscaler(const Fsr3Upscaler&) = delete;
    Fsr3Upscaler& operator=(const Fsr3Upscaler&) = delete;

    bool initialize(VkInstance instance, PFN_vkGetInstanceProcAddr get_instance, VkPhysicalDevice physical, VkDevice device, PFN_vkGetDeviceProcAddr get,
        uint32_t api_version, PFN_vkGetPhysicalDeviceFormatProperties get_format_properties, VkExtent2D render_extent, VkExtent2D display_extent,
        VkFormat scene_format, VkFormat display_format, VkFormat depth_format, VkFormat motion_format, uint32_t scene_mip_levels,
        const xr_vector<VkImage>& color_images, const xr_vector<VkImage>& depth_images, const xr_vector<VkImage>& motion_images, FrameImagePool& image_pool,
        xr_string& error, FrameImageSharing sharing = {});

    void request_frame_generation(bool requested)
    {
        if (m_frame_generation_requested != requested)
            m_interpolation_history_valid = m_interpolation_prepared = false;
        m_frame_generation_requested = requested;
    }

    bool frame_generation_active() const
    {
        return m_frame_generation_context;
    }

    uint64_t frame_generation_present_count() const;

    bool frame_generation_ready() const
    {
        return m_frame_generation_frame_enabled && m_interpolation_prepared;
    }

    void release_swapchain_views();
    void reset_for_reinitialize();
    void destroy();

    bool ready() const
    {
        return m_context_initialized;
    }

    bool matches_render_extent(VkExtent2D extent) const
    {
        return ready() && extent.width == m_render_extent.width && extent.height == m_render_extent.height;
    }

    FsrMaskSources* mask_sources()
    {
        return m_active ? &m_mask_sources : nullptr;
    }

    void begin_mask_sources()
    {
        m_mask_sources.begin(m_active, m_masks_ready);
    }

    bool needs_mask_setup() const
    {
        return m_active && !m_mask_setup_attempted;
    }

    bool setup_masks(FrameContext& frame, const xr_vector<VkImageView>& depth, VkDescriptorSetLayout material, VkDescriptorSetLayout water,
        VkDescriptorSetLayout particles, VkPipelineCache cache, xr_string& error, const xr_shared_ptr<rhi_commands::DeferredPipelines>& pipelines);

    bool active() const
    {
        return m_active;
    }

    void set_active(bool active)
    {
        active = ready() && active;
        if (m_active != active)
            reset_history();
        m_active = active;
    }

    void reset_history()
    {
        m_history_valid = m_interpolation_history_valid = false;
        m_upscale_recorded = m_interpolation_prepared = false;
    }

    bool history_valid() const
    {
        return m_history_valid;
    }

    void commit_frame()
    {
        if (!m_active || !m_upscale_recorded)
        {
            reset_history();
            return;
        }
        m_history_frame_id = m_frame_id;
        m_history_valid = true;
        m_interpolation_history_valid = m_interpolation_prepared;
    }

    void set_frame(uint64_t frame_id, float delta_ms, float camera_near, float camera_far, float camera_fov_vertical);

    void set_jitter(float x, float y)
    {
        m_jitter = { x, y };
    }

    bool jitter_offset(uint32_t sample, float& x, float& y) const;
    VkImage output_image(uint32_t image_index) const;
    VkImageView output_view(uint32_t image_index) const;
    static bool active_callback(void* user);
    static bool record_callback(const FrameRecordingContext& frame, void* user, xr_string& error);
    static bool frame_generation_ui_active_callback(void* user);
    static bool register_frame_generation_ui_callback(VkImage image, VkFormat format, VkExtent2D extent, VkImageUsageFlags usage, void* user, xr_string& error);
    static bool swapchain_create_callback(VkSwapchainCreateInfoKHR& create_info, const FrameSwapchainCreateContext& context, FrameDispatch& dispatch,
        VkSwapchainKHR& swapchain, bool& frame_interpolation, void* user_data, xr_string& error);
    static void swapchain_destroyed_callback(void* user_data);

private:
    bool record(const FrameRecordingContext& frame, xr_string& error);
    bool register_frame_generation_ui(VkImage image, VkFormat format, VkExtent2D extent, VkImageUsageFlags usage, xr_string& error);
    void release_output_resources();
    VkFormat upscale_output_format() const
    {
        return m_scene_format == VK_FORMAT_R16G16B16A16_SFLOAT ? m_scene_format : VK_FORMAT_R8G8B8A8_UNORM;
    }

#if defined(XRAY_HAS_BETTER_FSR3)
    struct BetterContext;
    xr_shared_ptr<BetterContext> m_better;
    bool initialize_better(PFN_vkGetPhysicalDeviceFeatures2 get_features, xr_string& error);
    bool record_better(const FrameRecordingContext& frame, xr_string& error);
    bool jitter_better(uint32_t sample, float& x, float& y) const;
#endif
#if defined(XRAY_HAS_FSR3)
    bool create_backend_interface(FfxInterface& iface, xr_vector<uint8_t>& scratch, size_t max_contexts, xr_string& error);
    bool initialize_backend_interfaces(xr_string& error);
    bool create_context(VkExtent2D render_extent, VkExtent2D display_extent, VkFormat back_buffer_format, bool frame_generation, bool hdr_input,
        xr_string& error);


    bool create_frame_generation_swapchain(VkSwapchainCreateInfoKHR& create_info, const FrameSwapchainCreateContext& context, FrameDispatch& dispatch,
        VkSwapchainKHR& swapchain, xr_string& error);
    void destroy_context();
    void configure_frame_generation(bool enabled);
#endif

    VkInstance m_instance{};
    PFN_vkGetInstanceProcAddr m_get_instance{};
    VkPhysicalDevice m_physical{};
    VkDevice m_device{};
    PFN_vkGetDeviceProcAddr m_get{};
    FrameImagePool* m_image_pool{};
    FrameImageSharing m_sharing{};
    VkExtent2D m_render_extent{};
    VkExtent2D m_display_extent{};
    VkFormat m_scene_format = VK_FORMAT_UNDEFINED;
    VkFormat m_display_format = VK_FORMAT_UNDEFINED;
    VkFormat m_depth_format = VK_FORMAT_UNDEFINED;
    VkFormat m_motion_format = VK_FORMAT_UNDEFINED;
    uint32_t m_scene_mip_levels{ 1 };
    PFN_vkCreateImageView m_create_image_view{};
    PFN_vkDestroyImageView m_destroy_image_view{};
    xr_vector<VkImage> m_color_images;
    xr_vector<VkImage> m_depth_images;
    xr_vector<VkImage> m_motion_images;
    xr_vector<VkImage> m_output_images;
#if defined(XRAY_HAS_FSR3) && defined(XR_PLATFORM_ANDROID)
    xr_vector<std::pair<VkImageViewCreateInfo, VkImageView>> m_sdk_image_views;
#endif
    xr_vector<VkImageView> m_output_views;
#if defined(XRAY_HAS_FSR3)
    xr_vector<uint8_t> m_scratch_shared;
    xr_vector<uint8_t> m_scratch_upscaling;
    xr_vector<uint8_t> m_scratch_frame_interpolation;
    FfxInterface m_backend_shared{};
    FfxInterface m_backend_upscaling{};
    FfxInterface m_backend_frame_interpolation{};
    FfxFsr3Context m_context{};
    PFN_getLastPresentCountFFX m_frame_generation_present_counter{};
#endif
    uint64_t m_frame_id{};
    uint64_t m_history_frame_id{};
    float m_delta_ms{ 16.67f };
    float m_camera_near{ 0.1f };
    float m_camera_far{ 500.f };
    float m_camera_fov_vertical{ 1.04719755f };
    std::array<float, 2> m_jitter{};
    int32_t m_jitter_phase_count{ 1 };
    bool m_context_initialized{};
    bool m_backend_interfaces_initialized{};
    bool m_frame_generation_requested{};
    bool m_frame_generation_context{};
    bool m_frame_generation_frame_enabled{};
    [[maybe_unused]] bool m_frame_generation_config_valid{};
    bool m_interpolation_prepared{};
    bool m_interpolation_history_valid{};
    VkSwapchainKHR m_frame_interpolation_swapchain = VK_NULL_HANDLE;
    FsrMaskSources m_mask_sources{};
    FsrMaskPass m_reactive_mask, m_composition_mask;
    bool m_masks_ready{}, m_mask_setup_attempted{};
    bool m_active{};
    bool m_upscale_recorded{};
    bool m_history_valid{};
};
} // namespace xray::render::vulkan
