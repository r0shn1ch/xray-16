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
        return current_view_valid_;
    }

    bool history_valid() const
    {
        return history_valid_;
    }

    const float* previous_view_projection() const
    {
        return previous_vp_.data();
    }

    bool record(const FrameRecordingContext& frame, xr_string* error = nullptr) const;
    bool prepare_unused_image(const FrameRecordingContext& frame, xr_string& error) const;
    VkImage image(uint32_t index) const;
    VkImageView view(uint32_t index) const;

    bool ready() const
    {
        return bool(pipeline_);
    }

    VkFormat format() const
    {
        return format_;
    }

    bool color_attachment_ready() const
    {
        return color_attachment_ready_;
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
    VkDevice device_{};
    VkExtent2D extent_{};
    VkFormat format_{ VK_FORMAT_UNDEFINED };
    bool color_attachment_ready_{};
    VkPhysicalDeviceMemoryProperties memory_{};
    FrameDispatch images_{};
    FrameImagePool* image_pool_{};
    FrameImageSharing sharing_{};
    xr_vector<Target> targets_;
    xr_vector<VkImage> depth_images_;
    std::array<float, 16> current_vp_{};
    std::array<float, 16> current_inverse_{};
    std::array<float, 16> previous_vp_{};
    bool current_view_valid_{};
    bool history_valid_{};
    VkSampler sampler_{};
    FrameBindings sets_;
    FrameKernel pipeline_{};
    PFN_vkDestroySampler destroy_sampler_{};
};
} // namespace xray::render::vulkan
