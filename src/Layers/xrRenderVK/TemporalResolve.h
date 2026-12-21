#pragma once

#include "FrameContext.h"
#include "FrameKernel.h"
#include "xrCommon/xr_vector.h"
#include <array>
#include "xrCommon/xr_string.h"

namespace xray::render::vulkan
{
// Ping-pong full-resolution color history. Caller waits for GPU idle before
// destroy/reinitialize and commits the output slot only after a successful submit.
class TemporalResolve
{
public:
    TemporalResolve() = default;

    ~TemporalResolve()
    {
        destroy();
    }

    TemporalResolve(const TemporalResolve&) = delete;
    TemporalResolve& operator=(const TemporalResolve&) = delete;

    bool initialize(VkPhysicalDevice physical, VkDevice device, PFN_vkGetDeviceProcAddr get, VkExtent2D extent, const xr_vector<VkImageView>& scene_views,
        const xr_vector<VkImageView>& motion_views, const xr_vector<VkImageView>& depth_views, const VkPhysicalDeviceMemoryProperties& memory,
        const FrameDispatch& images, VkPipelineCache cache, xr_string& error, FrameImagePool* image_pool = nullptr, bool reprojected_depth = false,
        bool indirect = false, bool upscale = false, FrameImageSharing sharing = {});
    bool record(const FrameRecordingContext& frame);
    // Standalone mode owns history-image transitions; commit after submission.
    bool record_standalone(const FrameRecordingContext& frame);

    void commit_standalone()
    {
        m_layouts_initialized |= m_recorded;
        commit_frame();
    }

    static bool record_callback(const FrameRecordingContext& frame, void* user, xr_string& error);
    static bool history_valid_callback(void* user);
    static bool active_callback(void* user);
    static uint32_t output_slot_callback(void* user);

    void commit_frame()
    {
        m_history_valid = m_recorded;
        if (!m_recorded)
            return;
        m_recorded = false;
        m_previous_jitter = m_current_jitter;
        m_output_slot ^= 1;
    }

    void reset_history()
    {
        m_history_valid = m_recorded = false;
    }

    void set_active(bool active)
    {
        if (!active)
            reset_history();
        m_active = active;
    }

    void set_history_weight(float weight);
    void set_jitter(float x, float y);

    bool ready() const
    {
        return bool(m_pipeline);
    }

    bool active() const
    {
        return m_active;
    }

    bool history_valid() const
    {
        return m_history_valid;
    }

    uint32_t output_slot() const
    {
        return m_output_slot;
    }

    VkImage image(uint32_t slot) const
    {
        return slot < 2 ? m_targets[slot].image : VK_NULL_HANDLE;
    }

    VkImageView view(uint32_t slot) const
    {
        return slot < 2 ? m_targets[slot].view : VK_NULL_HANDLE;
    }

    void destroy();

private:
    struct Target
    {
        VkImage image{};
        VkDeviceMemory memory{};
        VkImageView view{};
    };

    bool create_target(Target& target, const VkPhysicalDeviceMemoryProperties& memory, xr_string& error);
    VkDevice m_device{};
    VkExtent2D m_extent{};
    std::array<Target, 2> m_targets{};
    FrameDispatch m_images{};
    FrameImagePool* m_image_pool{};
    FrameImageSharing m_sharing{};
    VkSampler m_sampler{};
    FrameBindings m_sets;
    FrameKernel m_pipeline{};
    uint32_t m_output_slot{};
    bool m_history_valid{};
    bool m_recorded{};
    bool m_active{};
    bool m_reprojected_depth{};
    bool m_indirect{};
    bool m_upscale{};
    bool m_layouts_initialized{};
    std::array<float, 2> m_current_jitter{}, m_previous_jitter{};
    float m_history_weight{ .9f };
    PFN_vkDestroySampler m_destroy_sampler{};
    PFN_vkCmdPipelineBarrier m_barrier{};
};
} // namespace xray::render::vulkan
