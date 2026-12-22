#pragma once

#include "Common/Common.hpp"
#include "xrCommon/xr_string.h"
#include "RayGeneratePass.h"
#include "RaySurface.h"
#include "IndirectSunPass.h"
#include "StorageComputePass.h"
#include "RayVisibilityPass.h"
#include "ReferencePathTracePass.h"
#include "xrCore/xrCore.h"
#include "xrCommon/xr_vector.h"
#include "xrCommon/xr_smart_pointers.h"
#include <functional>
#include <memory>

namespace xray::render::vulkan
{
constexpr float INDIRECT_LOCAL_LIGHT_SPOT_FLAG = 1.f;
constexpr float INDIRECT_LOCAL_LIGHT_SHADOW_FLAG = 2.f;

struct IndirectLocalLight
{
    float position_range[4]{};
    float direction_cone[4]{};
    float color_type[4]{};
    float spot_right[4]{}; // normalized basis and tan(half cone)
    uint32_t projection_slot{ UINT32_MAX }, padding[3]{};
};

static_assert(sizeof(IndirectLocalLight) == 80);

struct RestirGIReservoir
{
    float radiance[4]{};
    uint32_t packed_direction[2]{};
    float weight_sum{};
    uint32_t sample_count{};
    float target{};
    float proposal_pdf{};
    uint32_t packed_surface[2]{};
};

static_assert(sizeof(RestirGIReservoir) == 48);

// Input views and both material tables outlive the indirect frames.
// Destroy or rebuild only after GPU work is idle.
class IndirectRayFrames
{
public:
    ~IndirectRayFrames()
    {
        destroy();
    }

    IndirectRayFrames() = default;
    IndirectRayFrames(const IndirectRayFrames&) = delete;
    IndirectRayFrames& operator=(const IndirectRayFrames&) = delete;
    bool initialize(VkDevice device, PFN_vkGetDeviceProcAddr get, VkExtent2D extent, const xr_vector<VkImageView>& depth, const xr_vector<VkImageView>& normal,
        VkSampler sampler, const VkPhysicalDeviceProperties& properties, const VkPhysicalDeviceMemoryProperties& memory, const BufferResourceDispatch& buffers,
        const BindlessTextureTable& alpha_textures, const RaySurfacePass& surfaces, const VkPhysicalDeviceDescriptorIndexingProperties& indexing,
        VkPipelineCache cache, xr_string& error, const xr_vector<VkImage>& depth_images = {},
        const xr_vector<VkImage>& normal_images = {}, const xr_vector<VkImageView>& albedo_views = {}, const xr_vector<VkImageView>& surface_views = {},
        const xr_vector<VkImage>& albedo_images = {}, const xr_vector<VkImage>& surface_images = {}, const FrameImageSharing* sharing = nullptr,
        bool reconstruct_normals = false);
    // Images must be RGBA16F with storage and sampled usage and outlive this object.
    bool attach_output(VkDevice device, PFN_vkGetDeviceProcAddr get, const xr_vector<VkImage>& images, const xr_vector<VkImageView>& views,
        VkPipelineCache cache, xr_string& error);
    bool prepare_output(VkPhysicalDevice physical, VkDevice device, PFN_vkGetDeviceProcAddr get, const FrameDispatch& dispatch, FrameImagePool& pool,
        VkPipelineCache cache, xr_string& error);
    bool record(const FrameRecordingContext& frame, const LevelRayScene& scene, RaySurfacePass& surface_pass, const float* inverse_view_projection,
        float max_distance, uint32_t seed, const float* sun_direction_distance, const float* sky_color, const float* sun_color,
        const xr_vector<IndirectLocalLight>& local_lights, xr_string& error, const xr_vector<VkImageView>& projections = {},
        VkSampler projection_sampler = VK_NULL_HANDLE, VkImageView motion_view = VK_NULL_HANDLE, bool motion_history_valid = false,
        bool temporal_history_valid = false, VkImage motion_image = VK_NULL_HANDLE, bool motion_has_previous_depth = false,
        const std::function<bool(const FrameRecordingContext&)>& temporal_resolve = {});

    void reset_reservoir_history()
    {
        m_reservoir_history_valid = false;
        m_reservoir_history_index = 0;
        m_world_cache_clear_pending = true;
    }

    void commit_reservoir_history()
    {
        m_reservoir_history_index = m_reservoir_output_index;
        m_reservoir_history_valid = true;
        m_world_cache_clear_pending = false;
    }

    void destroy();

    const BufferResource& surfaces(uint32_t index) const
    {
        return m_surfaces.at(index);
    }

    const BufferResource& sun_hits(uint32_t index) const
    {
        return m_sun_hits.at(index);
    }

    const BufferResource& sun_rays(uint32_t index) const
    {
        return m_sun_rays.at(index);
    }

    const BufferResource& radiance(uint32_t index) const
    {
        return m_radiance.at(index);
    }

    VkExtent2D extent() const
    {
        return m_extent;
    }

    VkImageView output_view(uint32_t index) const
    {
        return index < m_output_views.size() ? m_output_views[index] : VK_NULL_HANDLE;
    }

    VkImage output_image(uint32_t index) const
    {
        return index < m_owned_images.size() ? m_owned_images[index] : VK_NULL_HANDLE;
    }

    uint32_t projection_capacity() const
    {
        return m_projection_tables.empty() ? 0 : m_projection_tables[0]->capacity();
    }

    bool reference_path_trace_enabled() const
    {
        return m_path_trace_enabled;
    }

    bool reference_path_trace_history_reused() const
    {
        return m_path_trace_history_reused;
    }

    void mark_output_recorded(uint32_t index)
    {
        m_output_layouts.at(index) = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }

private:
    VkExtent2D m_extent{};
    bool m_local_shadows{};
    xr_vector<VkImage> m_depth_images, m_normal_images;
    xr_vector<VkImage> m_albedo_images, m_surface_images;
    xr_vector<VkImageView> m_normal_views, m_albedo_views, m_surface_views;
    xr_vector<BufferResource> m_rays, m_hits, m_surfaces, m_primary_surfaces, m_sun_rays, m_sun_hits;
    xr_vector<BufferResource> m_local_rays, m_local_hits, m_radiance, m_restir_radiance;
    xr_vector<BufferResource> m_reservoir_history;
    xr_vector<BufferResource> m_path_trace_history;
    BufferResource m_world_radiance_cache;
    StorageComputePass m_world_cache_update_pass;
    xr_vector<BufferResource> m_local_lights;
    RayGeneratePass m_generator;
    RayQueryBatch m_queries;
    IndirectSunPass m_sun_generator;
    RayQueryBatch m_sun_queries;
    StorageComputePass m_local_generator;
    RayQueryBatch m_local_queries;
    StorageComputePass m_radiance_pass;
    ReferencePathTracePass m_reference_path_trace_pass;
    StorageComputePass m_restir_spatial_pass;
    PFN_vkCmdPipelineBarrier m_cmd_pipeline_barrier{};
    PFN_vkCmdFillBuffer m_cmd_fill_buffer{};
    bool m_world_cache_clear_pending{ true };
    uint32_t m_world_cache_signature{};
    bool m_path_trace_enabled{};
    bool m_path_trace_history_reused{};
    uint32_t m_reservoir_history_index{};
    uint32_t m_reservoir_output_index{};
    uint32_t m_material_texture_capacity{};
    bool m_reservoir_history_valid{};
    xr_vector<xr_unique_ptr<BindlessTextureTable>> m_projection_tables;
    RayVisibilityPass m_image_resolve;
    xr_vector<VkImageLayout> m_output_layouts;
    nvrhi::IDevice* m_compute_device{};
    VkDevice m_output_device{};
    PFN_vkDestroyImageView m_destroy_output_view{};
    FrameImagePool* m_output_pool{};
    FrameImageSharing m_sharing{};
    xr_vector<VkImage> m_owned_images;
    xr_vector<VkImageView> m_output_views;
    void release_output();
};
} // namespace xray::render::vulkan
