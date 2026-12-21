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
        return history_valid_;
    }

    void commit_frame()
    {
        history_valid_ = recorded_;
        recorded_ = false;
    }

    void reset_history()
    {
        history_valid_ = recorded_ = false;
    }

    bool record(const FrameRecordingContext& frame);
    static bool record_callback(const FrameRecordingContext& frame, void* user, xr_string& error);
    static bool history_valid_callback(void* user);

    bool ready() const
    {
        return bool(pipeline_) && bool(histogram_pipeline_);
    }

    VkImage image() const
    {
        return image_;
    }

    VkImageView view() const
    {
        return view_;
    }

    VkSampler sampler() const
    {
        return sampler_;
    }

    void destroy();

private:
    VkDevice device_{};
    VkImage image_{};
    VkDeviceMemory memory_{};
    VkImageView view_{};
    VkSampler sampler_{};
    VkBuffer histogram_{};
    VkDeviceMemory histogram_memory_{};
    FrameBindings sets_;
    FrameKernel pipeline_{};
    xr_vector<VkImageView> bound_scene_views_;
    FrameDispatch images_{};
    FrameImagePool* image_pool_{};
    FrameImageSharing sharing_{};
    float middle_gray_{ 1.f };
    float amount_{ 1.f };
    float low_luminance_{ 0.1f };
    float blend_{ 1.f };
    bool history_valid_{};
    bool recorded_{};
    PFN_vkDestroySampler destroy_sampler_{};
    PFN_vkDestroyBuffer destroy_buffer_{};
    PFN_vkUpdateDescriptorSets update_sets_{};
    PFN_vkCmdFillBuffer fill_buffer_{};
    PFN_vkCmdPipelineBarrier barrier_{};
    FrameKernel histogram_pipeline_{};
};
} // namespace xray::render::vulkan
