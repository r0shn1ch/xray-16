#pragma once

#include "FrameContext.h"
#include "FrameKernel.h"
#include "HiZExclusions.h"
#include "xrCommon/xr_vector.h"
#include "xrCommon/xr_string.h"

namespace xray::render::vulkan
{
struct HiZFrameStatus
{
    bool eligible{}, missing_history{}, unsafe_history{}, unsupported_format{};
    bool missing_velocity{}, incomplete_geometry{}, particle_depth{};

    bool invalid_projection{}, bounded{};

    bool can_build() const
    {
        return eligible && !unsupported_format && !missing_velocity && !invalid_projection && (bounded || (!incomplete_geometry && !particle_depth));
    }

    bool can_cull() const
    {
        return can_build() && !missing_history && !unsafe_history;
    }
};

// Maximum depth reduction, with one half-resolution R32F pyramid per acquired
// image. The caller waits for GPU idle before destroying or resizing it.
// An optional image pool must outlive the pyramid and its Vulkan device.
class HiZPyramid
{
public:
    ~HiZPyramid()
    {
        destroy();
    }

    HiZPyramid(const HiZPyramid&) = delete;
    HiZPyramid& operator=(const HiZPyramid&) = delete;
    HiZPyramid() = default;

    bool initialize(VkPhysicalDevice physical, VkDevice device, PFN_vkGetDeviceProcAddr get, VkExtent2D scene_extent, const xr_vector<VkImageView>& depth_views,
        const xr_vector<VkImage>& depth_images, const xr_vector<VkImageView>& motion_views, const xr_vector<VkImage>& motion_images,
        const VkPhysicalDeviceMemoryProperties& memory, const FrameDispatch& images, VkPipelineCache cache, xr_string& error,
        FrameImagePool* image_pool = nullptr, const FrameImageSharing* sharing = nullptr);
    bool record(const FrameRecordingContext& frame, bool reject_dynamic_occluders, bool pair_reduction = false, const HiZExclusions* exclusions = nullptr);

    uint32_t recorded_dispatches() const
    {
        return recorded_dispatches_;
    }

    void commit_history(bool dynamic_mask_recorded = true);
    VkImage image(uint32_t image_index) const;
    VkImageView view(uint32_t image_index) const;

    VkImage previous_image() const
    {
        return history_valid_ ? image(last_image_index_) : VK_NULL_HANDLE;
    }

    VkImageView previous_view() const
    {
        return history_valid_ ? view(last_image_index_) : VK_NULL_HANDLE;
    }

    const FrameImageSharing& sharing() const
    {
        return sharing_;
    }

    VkSampler sampler() const
    {
        return sampler_;
    }

    bool history_valid() const
    {
        return history_valid_ && last_image_index_ < targets_.size();
    }

    bool previous_view_is_dynamic_safe() const
    {
        return history_valid() && last_dynamic_safe_;
    }

    void begin_view(uint64_t revision, bool valid_projection)
    {
        if (revision != view_revision_ || !valid_projection)
            reset_history();
        view_revision_ = revision;
    }

    void reset_history()
    {
        history_valid_ = false;
        last_dynamic_safe_ = pending_dynamic_safe_ = false;
        last_image_index_ = pending_image_index_ = UINT32_MAX;
    }

    uint32_t levels() const
    {
        return levels_;
    }

    VkExtent2D extent() const
    {
        return extent_;
    }

    bool unsupported_format() const
    {
        return unsupported_format_;
    }

    bool ready() const
    {
        return bool(pipeline_);
    }

    void destroy();

private:
    struct Target
    {
        VkImage image{};
        VkDeviceMemory memory{};
        VkImageView view{};
        xr_vector<VkImageView> mips;
        bool initialized{};
    };

    bool create_target(Target& target, xr_string& error);
    VkDevice device_{};
    VkExtent2D source_extent_{}, extent_{};
    uint32_t levels_{};
    VkSampler sampler_{};
    FrameBindings sets_;
    FrameKernel pipeline_{};
    FrameKernel pair_pipeline_{};
    uint32_t recorded_dispatches_{};
    VkPhysicalDeviceMemoryProperties memory_{};
    FrameDispatch images_{};
    FrameImagePool* image_pool_{};
    FrameImageSharing sharing_{};
    PFN_vkDestroySampler destroy_sampler_{};
    xr_vector<Target> targets_;
    xr_vector<VkImage> depth_images_;
    xr_vector<VkImage> motion_images_;
    uint32_t last_image_index_{ UINT32_MAX };
    uint32_t pending_image_index_{ UINT32_MAX };
    bool pending_dynamic_safe_{};
    uint64_t view_revision_{};
    bool history_valid_{};
    bool unsupported_format_{};
    bool last_dynamic_safe_{};
};
} // namespace xray::render::vulkan
