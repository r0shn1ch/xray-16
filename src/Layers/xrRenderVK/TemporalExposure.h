#pragma once

#include "FrameContext.h"
#include "FrameKernel.h"
#include "xrCommon/xr_vector.h"
#include "xrCommon/xr_string.h"

namespace xray::render::vulkan
{
// Single-queue GPU adaptation. The compute pass samples the complete scene,
// accumulates a full-resolution histogram, then updates the shared 1x1 image.
class TemporalExposure
{
public:
    TemporalExposure() = default;

    ~TemporalExposure()
    {
        destroy();
    }

    TemporalExposure(const TemporalExposure&) = delete;
    TemporalExposure& operator=(const TemporalExposure&) = delete;

    bool initialize(VkPhysicalDevice physical, VkDevice device, PFN_vkGetDeviceProcAddr get, const xr_vector<VkImageView>& scene_views,
        const VkPhysicalDeviceMemoryProperties& memory, const FrameDispatch& images, VkPipelineCache cache, xr_string& error,
        FrameImagePool* image_pool = nullptr, FrameImageSharing sharing = {});
    void set_parameters(float middle_gray, float low_luminance, float delta_seconds, float adaptation_speed, float amount = 1.f);

    bool history_valid() const
    {
        return m_history_valid;
    }

    void commit_frame()
    {
        m_history_valid = m_recorded;
        m_recorded = false;
    }

    void reset_history()
    {
        m_history_valid = m_recorded = false;
    }

    bool record(const FrameRecordingContext& frame);
    static bool record_callback(const FrameRecordingContext& frame, void* user, xr_string& error);
    static bool history_valid_callback(void* user);

    bool ready() const
    {
        return bool(m_pipeline) && bool(m_histogram_pipeline);
    }

    VkImage image() const
    {
        return m_image;
    }

    VkImageView view() const
    {
        return m_view;
    }

    VkSampler sampler() const
    {
        return m_sampler;
    }

    void destroy();

private:
    VkDevice m_device{};
    VkImage m_image{};
    VkDeviceMemory m_memory{};
    VkImageView m_view{};
    VkSampler m_sampler{};
    VkBuffer m_histogram{};
    VkDeviceMemory m_histogram_memory{};
    FrameBindings m_sets;
    FrameKernel m_pipeline{};
    xr_vector<VkImageView> m_bound_scene_views;
    FrameDispatch m_images{};
    FrameImagePool* m_image_pool{};
    FrameImageSharing m_sharing{};
    float m_middle_gray{ 1.f };
    float m_amount{ 1.f };
    float m_low_luminance{ 0.1f };
    float m_blend{ 1.f };
    bool m_history_valid{};
    bool m_recorded{};
    PFN_vkDestroySampler m_destroy_sampler{};
    PFN_vkDestroyBuffer m_destroy_buffer{};
    PFN_vkUpdateDescriptorSets m_update_sets{};
    PFN_vkCmdFillBuffer m_fill_buffer{};
    PFN_vkCmdPipelineBarrier m_barrier{};
    FrameKernel m_histogram_pipeline{};
};
} // namespace xray::render::vulkan
