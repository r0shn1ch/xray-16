#pragma once

#include "BufferResource.h"
#include "xrCommon/xr_string.h"
#include "FrameContext.h"
#include "VulkanGameLightingMath.h"
#include "LightingLimits.h"
#include "xrCommon/xr_vector.h"

#include <array>
#include <cmath>

namespace xray::render::vulkan
{
constexpr uint32_t LOCAL_SHADOW_SLOTS = XRAY_VK_FORWARD_SHADOW_SLOTS;
constexpr uint32_t LOCAL_SHADOW_LARGE_SLOTS = 4;
constexpr uint32_t LOCAL_SHADOW_FACES = 6;
constexpr uint32_t LOCAL_SHADOW_SIZE = 512;
constexpr uint32_t LOCAL_SHADOW_MIN_SIZE = 128;
constexpr float LOCAL_SHADOW_RECEIVER_OFFSET = .005f; // metres toward the light
constexpr uint32_t LOCAL_LIGHT_CAPACITY = XRAY_VK_MAX_LOCAL_LIGHTS;

inline void pad_point_shadow_projection(float (&matrix)[16], uint32_t resolution)
{
    // Keep the two texels required by the 4x4 filter on either side of
    // the nominal cube face. Depth and the perspective divide stay intact.
    constexpr uint32_t padding = 2 * 2;
    if (resolution <= padding)
        return;
    const float scale = float(resolution - padding) / float(resolution);
    for (uint32_t column = 0; column < 16; column += 4)
    {
        matrix[column] *= scale;
        matrix[column + 1] *= scale;
    }
}

struct alignas(16) LocalLightUniform
{
    float inverse_view_projection[16]{};
    float shadow_matrices[LOCAL_SHADOW_FACES][16]{};
    float position_range[4]{};
    float direction_cone[4]{};
    float color_type[4]{};
    float shadow_params[4]{};                    // first face, world-space bias, enabled, projection enabled
    float spot_right[4]{};                       // right.xyz, tan(cone/2)
    float debug_mode[4]{};                       // debug pane, volumetric intensity, quality, range multiplier
    int32_t shadow_tiles[LOCAL_SHADOW_FACES][4]{}; // x, y, size, layer (~layer for static-only)

    bool can_tile_surface() const
    {
        // Point and cone attenuation need only ForwardLightUniform. Projectors,
        // shadow receivers and volume integration still need the per-light set.
        if (shadow_params[2] >= .5f || shadow_params[3] > .5f || debug_mode[0] > .5f || volumetric())
            return false;
        if (color_type[3] < .5f)
            return true;
        const float length2 = direction_cone[0] * direction_cone[0] + direction_cone[1] * direction_cone[1] + direction_cone[2] * direction_cone[2];
        return length2 > 0.f && std::isfinite(length2) && direction_cone[3] < 1.f;
    }

    bool volumetric() const
    {
        return debug_mode[1] > 0.f && debug_mode[2] > 0.f && debug_mode[3] > 0.f;
    }
};

static_assert(sizeof(LocalLightUniform) % 16 == 0);

// A bounded, frame-image-owned array avoids reusing a depth layer or uniform
// while that swapchain image is in flight. Slots are reassigned after its fence.
class LocalShadowTargets
{
public:
    ~LocalShadowTargets()
    {
        destroy();
    }

    bool initialize(VkDevice device, VkFormat format, uint32_t image_count, const VkPhysicalDeviceMemoryProperties& memory, const FrameDispatch& dispatch,
        const BufferResourceDispatch& buffers, PFN_vkCreateSampler create_sampler, PFN_vkDestroySampler destroy_sampler, xr_string& error,
        VkDeviceSize uniform_alignment = 256, FrameImagePool* image_pool = nullptr);
    bool reserve_lights(uint32_t image, size_t count, xr_string& error);

    struct TileRequest
    {
        uint32_t resolution{}, faces{};
    };

    using FaceMasks = std::array<uint32_t, LOCAL_SHADOW_SLOTS>;
    bool write_light(uint32_t image, uint32_t index, const LocalLightUniform& value, const FaceMasks& dynamic_faces, xr_string& error);
    bool light_tiles(const LocalLightUniform& light, int32_t (&tiles)[LOCAL_SHADOW_FACES][4], const FaceMasks& dynamic_faces) const;

    const auto& tile_requests() const
    {
        return m_last_tile_requests;
    }

    void layout_tiles(const std::array<TileRequest, LOCAL_SHADOW_SLOTS>& requests);
    VkExtent2D face_extent(uint32_t slot, uint32_t face) const;
    bool initialize_layers(const FrameRecordingContext& frame, bool graph_managed_layouts = false);
    bool begin_face(const FrameRecordingContext& frame, uint32_t slot, uint32_t face, FrameRecordingContext& shadow_frame, bool cached = false,
        bool graph_managed_layouts = false) const;
    bool begin_dynamic_atlas(const FrameRecordingContext& frame, const std::array<uint32_t, LOCAL_SHADOW_SLOTS>& face_counts, FrameRecordingContext& atlas) const;
    bool begin_dynamic_faces(const FrameRecordingContext& frame, const FaceMasks& face_masks, FrameRecordingContext& atlas) const;
    bool begin_cached_faces(const FrameRecordingContext& frame, const FaceMasks& face_masks, FrameRecordingContext& atlas) const;
    bool clear_cached_face(const FrameRecordingContext& atlas, uint32_t slot, uint32_t face, FrameRecordingContext& recording) const;
    bool dynamic_face(const FrameRecordingContext& atlas, uint32_t slot, uint32_t face, FrameRecordingContext& recording) const;
    bool cached_face(uint32_t slot, uint32_t face, const float* matrix) const;
    void remember_face(uint32_t slot, uint32_t face, const float* matrix);
    void commit_cache();

    bool caching() const
    {
        return m_cache_index != UINT32_MAX;
    }

    void invalidate_cache()
    {
        m_cache_signatures.fill(0);
        m_pending_cache_signatures.fill(0);
    }

    void end(VkCommandBuffer command) const;
    VkImageView view(uint32_t image) const;

    VkImageView cache_view() const
    {
        return caching() ? m_targets[m_cache_index].array_view : VK_NULL_HANDLE;
    }

    VkImage image(uint32_t index) const
    {
        return index < m_image_count ? m_targets[index].image : VK_NULL_HANDLE;
    }

    VkImage cache_image() const
    {
        return caching() && m_cache_index < m_targets.size() ? m_targets[m_cache_index].image : VK_NULL_HANDLE;
    }

    VkImageAspectFlags image_aspects() const
    {
        return m_barrier_aspects;
    }

    bool layers_initialized(uint32_t image) const
    {
        return image < m_image_count && m_targets[image].initialized;
    }

    bool cache_layers_initialized() const
    {
        return caching() && m_cache_index < m_targets.size() && m_targets[m_cache_index].initialized;
    }

    VkBuffer uniform(uint32_t image) const;

    VkSampler sampler() const
    {
        return m_sampler;
    }

    VkRenderPass render_pass() const
    {
        return m_tile_pass;
    }

    VkRenderPass graph_render_pass() const
    {
        return m_graph_pass;
    }

    VkRenderPass cache_render_pass() const
    {
        return m_cache_pass;
    }

    VkDeviceSize uniform_stride() const
    {
        return m_uniform_stride;
    }

    void destroy();

private:
    struct Target
    {
        VkImage image{};
        VkDeviceMemory memory{};
        VkImageView array_view{};
        VkFramebuffer framebuffer{};
        BufferResource constants;
        bool initialized{};
    };

    bool begin_faces(const FrameRecordingContext& frame, const FaceMasks& face_masks, uint32_t target, VkRenderPass render_pass,
        FrameRecordingContext& atlas) const;
    VkExtent2D m_atlas_extent{};
    std::array<VkRect2D, LOCAL_SHADOW_SLOTS * LOCAL_SHADOW_FACES> m_tiles{}, m_fixed_tiles{};
    std::array<TileRequest, LOCAL_SHADOW_SLOTS> m_last_tile_requests{};
    bool m_tile_layout_valid{};
    VkImageAspectFlags m_barrier_aspects{ VK_IMAGE_ASPECT_DEPTH_BIT };
    VkDevice m_device{};
    VkRenderPass m_pass{}, m_tile_pass{}, m_graph_pass{}, m_cache_pass{};
    uint32_t m_image_count{}, m_cache_index{ UINT32_MAX };
    std::array<uint64_t, LOCAL_SHADOW_SLOTS * LOCAL_SHADOW_FACES> m_cache_signatures{};
    std::array<uint64_t, LOCAL_SHADOW_SLOTS * LOCAL_SHADOW_FACES> m_pending_cache_signatures{};
    VkSampler m_sampler{};
    PFN_vkDestroySampler m_destroy_sampler{};
    FrameDispatch m_vk{};
    VkPhysicalDeviceMemoryProperties m_memory{};
    BufferResourceDispatch m_buffers{};
    FrameImagePool* m_image_pool{};
    VkDeviceSize m_uniform_stride{ sizeof(LocalLightUniform) };
    xr_vector<Target> m_targets;
};
} // namespace xray::render::vulkan
