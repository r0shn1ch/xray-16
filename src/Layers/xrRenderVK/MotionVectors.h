#pragma once

#include "FrameContext.h"
#include "FrameKernel.h"
#include "xrCommon/xr_vector.h"
#include <array>
#include "xrCommon/xr_string.h"

namespace xray::render::vulkan
{
// Reprojects opaque depth through the previous camera into half-float UV velocity.
// RGBA16F also stores projected previous-camera depth in its third channel.
// A depth-equal raster overlay replaces camera velocity for moving rigid and
// CPU-skinned opaque models and moved linked level visuals; cutouts, GPU
// skinning, particles and LOD billboards remain separate.
// An optional image pool must outlive the targets; destroy after GPU idle.
class MotionVectors
{
public:
    MotionVectors() = default;

    ~MotionVectors()
    {
        destroy();
    }

    MotionVectors(const MotionVectors&) = delete;
    MotionVectors& operator=(const MotionVectors&) = delete;

    bool initialize(VkPhysicalDevice physical, VkDevice device, PFN_vkGetDeviceProcAddr get, VkExtent2D extent, const xr_vector<VkImageView>& depth_views,
        const xr_vector<VkImage>& depth_images, const VkPhysicalDeviceMemoryProperties& memory, const FrameDispatch& images, VkPipelineCache cache,
        bool storage_extended_formats, xr_string& error, FrameImagePool* image_pool = nullptr, bool prefer_reprojected_depth = false,
        const FrameImageSharing* sharing = nullptr);
    void set_view(const float* view_projection, const float* inverse_view_projection);
    void commit_view();
    void reset_history();

    bool current_view_valid() const
    {
        return m_current_view_valid;
    }

    bool history_valid() const
    {
        return m_history_valid;
    }

    const float* previous_view_projection() const
    {
        return m_previous_vp.data();
    }

    bool record(const FrameRecordingContext& frame, xr_string* error = nullptr) const;
    bool prepare_unused_image(const FrameRecordingContext& frame, xr_string& error) const;
    VkImage image(uint32_t index) const;
    VkImageView view(uint32_t index) const;

    bool ready() const
    {
        return bool(m_pipeline);
    }

    VkFormat format() const
    {
        return m_format;
    }

    bool color_attachment_ready() const
    {
        return m_color_attachment_ready;
    }

    void destroy();

private:
    struct Target
    {
        VkImage image{};
        VkDeviceMemory memory{};
        VkImageView view{};
    };

    bool create_target(Target& target, xr_string& error);
    VkDevice m_device{};
    VkExtent2D m_extent{};
    VkFormat m_format{ VK_FORMAT_UNDEFINED };
    bool m_color_attachment_ready{};
    VkPhysicalDeviceMemoryProperties m_memory{};
    FrameDispatch m_images{};
    FrameImagePool* m_image_pool{};
    FrameImageSharing m_sharing{};
    xr_vector<Target> m_targets;
    xr_vector<VkImage> m_depth_images;
    std::array<float, 16> m_current_vp{};
    std::array<float, 16> m_current_inverse{};
    std::array<float, 16> m_previous_vp{};
    bool m_current_view_valid{};
    bool m_history_valid{};
    VkSampler m_sampler{};
    FrameBindings m_sets;
    FrameKernel m_pipeline{};
    PFN_vkDestroySampler m_destroy_sampler{};
};
} // namespace xray::render::vulkan
