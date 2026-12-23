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
        return m_recorded_dispatches;
    }

    void commit_history(bool dynamic_mask_recorded = true);
    VkImage image(uint32_t image_index) const;
    VkImageView view(uint32_t image_index) const;

    VkImage previous_image() const
    {
        return m_history_valid ? image(m_last_image_index) : VK_NULL_HANDLE;
    }

    VkImageView previous_view() const
    {
        return m_history_valid ? view(m_last_image_index) : VK_NULL_HANDLE;
    }

    const FrameImageSharing& sharing() const
    {
        return m_sharing;
    }

    VkSampler sampler() const
    {
        return m_sampler;
    }

    bool history_valid() const
    {
        return m_history_valid && m_last_image_index < m_targets.size();
    }

    bool previous_view_is_dynamic_safe() const
    {
        return history_valid() && m_last_dynamic_safe;
    }

    void begin_view(uint64_t revision, bool valid_projection)
    {
        if (revision != m_view_revision || !valid_projection)
            reset_history();
        m_view_revision = revision;
    }

    void reset_history()
    {
        m_history_valid = false;
        m_last_dynamic_safe = m_pending_dynamic_safe = false;
        m_last_image_index = m_pending_image_index = UINT32_MAX;
    }

    uint32_t levels() const
    {
        return m_levels;
    }

    VkExtent2D extent() const
    {
        return m_extent;
    }

    bool unsupported_format() const
    {
        return m_unsupported_format;
    }

    bool ready() const
    {
        return bool(m_pipeline);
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
    VkDevice m_device{};
    VkExtent2D m_source_extent{}, m_extent{};
    uint32_t m_levels{};
    VkSampler m_sampler{};
    FrameBindings m_sets;
    FrameKernel m_pipeline{};
    FrameKernel m_pair_pipeline{};
    uint32_t m_recorded_dispatches{};
    VkPhysicalDeviceMemoryProperties m_memory{};
    FrameDispatch m_images{};
    FrameImagePool* m_image_pool{};
    FrameImageSharing m_sharing{};
    PFN_vkDestroySampler m_destroy_sampler{};
    xr_vector<Target> m_targets;
    xr_vector<VkImage> m_depth_images;
    xr_vector<VkImage> m_motion_images;
    uint32_t m_last_image_index{ UINT32_MAX };
    uint32_t m_pending_image_index{ UINT32_MAX };
    bool m_pending_dynamic_safe{};
    uint64_t m_view_revision{};
    bool m_history_valid{};
    bool m_unsupported_format{};
    bool m_last_dynamic_safe{};
};
} // namespace xray::render::vulkan
