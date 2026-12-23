#pragma once

#include "FrameContext.h"
#include "GeometryCommandCache.h"
#include "xrCommon/xr_vector.h"
#include "xrCommon/xr_smart_pointers.h"
#include <array>
#include <functional>
#include "xrCommon/xr_string.h"

namespace xray::render::vulkan
{
struct TreeWindParameters;
struct DetailWindParameters;

// Depth-equal raster overlay for opaque and cutout meshes. LevelVertex draws
// bind current and previous vertices; ModelVertex draws bind two bone poses.
class ObjectVelocityPass
{
public:
    ~ObjectVelocityPass()
    {
        destroy();
    }

    ObjectVelocityPass() = default;
    ObjectVelocityPass(const ObjectVelocityPass&) = delete;
    ObjectVelocityPass& operator=(const ObjectVelocityPass&) = delete;

    bool initialize(VkDevice device, PFN_vkGetDeviceProcAddr get, VkExtent2D extent, VkFormat depth_format, const xr_vector<VkImageView>& velocity_views,
        const xr_vector<VkImageView>& depth_views, VkPipelineCache cache, xr_string& error, VkDescriptorSetLayout material_layout = VK_NULL_HANDLE,
        VkDescriptorSetLayout pose_layout = VK_NULL_HANDLE, uint32_t max_draw_indirect_count = 1, const DrawUniformBinding* draw_uniforms = nullptr,
        bool store_none = false, xr_shared_ptr<rhi_commands::DeferredPipelines> pipelines = {}, uint32_t vendor_id = 0, bool resolved_depth = false);

    void set_material_reader(std::function<void(VkDescriptorSet)> read)
    {
        m_material_reader = std::move(read);
    }

    bool begin(const FrameRecordingContext& frame) const;

    // External GPU particle draws bind their own pipeline and constants.
    void invalidate_bindings() const
    {
        m_command_cache.invalidate();
    }

    // A scope for consecutive mesh, detail or particle draws on this pass.
    GeometryCommandCache::Batch geometry_batch() const
    {
        return GeometryCommandCache::Batch(m_command_cache);
    }

    void draw(const FrameRecordingContext& frame, VkBuffer vertices, VkBuffer previous_vertices, IndexBufferBinding indices, uint32_t index_count,
        uint32_t first_index, int32_t vertex_offset, const float* current_mvp, const float* previous_mvp, VkDescriptorSet material = VK_NULL_HANDLE,
        float alpha_ref = 0.5f, const float* base_rows = nullptr, const TreeWindParameters* current_wind = nullptr,
        const TreeWindParameters* previous_wind = nullptr, VkBuffer indirect_commands = VK_NULL_HANDLE, VkDeviceSize indirect_offset = 0,
        uint32_t indirect_draw_count = 0) const;
    void draw_skinned(const FrameRecordingContext& frame, VkBuffer vertices, VkBuffer indices, uint32_t index_count, uint32_t first_index,
        const float* current_mvp, const float* previous_mvp, VkDescriptorSet current_pose, VkDescriptorSet previous_pose,
        VkDescriptorSet material = VK_NULL_HANDLE, float alpha_ref = 0.5f, const float* base_rows = nullptr) const;
    bool draw_details(const FrameRecordingContext& frame, VkBuffer vertices, IndexBufferBinding indices, uint32_t index_count, VkBuffer instances,
        uint32_t instance_count, const float* current_mvp, const float* previous_mvp, const DetailWindParameters& current_wind,
        const DetailWindParameters& previous_wind, VkDescriptorSet material = VK_NULL_HANDLE, float alpha_ref = .5f, const float* base_rows = nullptr,
        VkBuffer indirect_commands = VK_NULL_HANDLE, bool transparent = false, VkDeviceSize instance_offset = 0) const;
    void draw_lod(const FrameRecordingContext& frame, VkBuffer vertices, IndexBufferBinding indices, uint32_t index_count, uint32_t first_index,
        const float* mvp, VkDescriptorSet material, float alpha_ref, float blend) const;
    bool draw_particle_velocity(const FrameRecordingContext& frame, VkBuffer vertices, VkBuffer previous_vertices, VkBuffer indices, uint32_t index_count,
        const float* current_mvp, const float* previous_mvp, VkDescriptorSet material, float alpha_ref, const float* base_rows, bool transparent = false,
        int32_t vertex_base = 0) const;
    void end(const FrameRecordingContext& frame) const;

    bool ready() const
    {
        return m_pipeline != VK_NULL_HANDLE;
    }

    bool lod_ready() const
    {
        return m_lod_pipeline != VK_NULL_HANDLE;
    }

    VkRenderPass render_pass() const
    {
        return m_pass;
    }

    void destroy();

private:
    std::function<void(VkDescriptorSet)> m_material_reader;
    const DrawUniformBinding* m_draw_uniforms{};
    VkDevice m_device{};
    VkExtent2D m_extent{};
    VkRenderPass m_pass{};
    VkPipelineLayout m_layout{};
    VkPipeline m_pipeline{};
    VkPipeline m_cutout_pipeline{};
    VkPipeline m_detail_pipeline{}, m_detail_cutout_pipeline{};
    VkPipeline m_detail_transparent_pipeline{};
    VkPipeline m_lod_pipeline{};
    VkPipeline m_particle_velocity_pipeline{};
    VkPipeline m_particle_transparent_velocity_pipeline{};
    VkPipeline m_skinned_pipeline{};
    VkPipeline m_skinned_cutout_pipeline{};
    xr_vector<VkFramebuffer> m_framebuffers;
    rhi_commands::Targets m_owners;
    PFN_vkDestroyRenderPass m_destroy_pass{};
    PFN_vkDestroyFramebuffer m_destroy_framebuffer{};
    PFN_vkCmdPipelineBarrier m_order_skinned{};
    mutable bool m_wrote_skinned{};
    PFN_vkCmdBeginRenderPass m_begin_pass{};
    PFN_vkCmdEndRenderPass m_end_pass{};
    PFN_vkCmdBindPipeline m_bind_pipeline{};
    PFN_vkCmdBindDescriptorSets m_bind_sets{};
    PFN_vkCmdSetViewport m_set_viewport{};
    PFN_vkCmdSetScissor m_set_scissor{};
    PFN_vkCmdBindVertexBuffers m_bind_vertices{};
    PFN_vkCmdBindIndexBuffer m_bind_indices{};
    PFN_vkCmdPushConstants m_push_constants{};
    PFN_vkCmdDrawIndexed m_draw_indexed{};
    PFN_vkCmdDrawIndexedIndirect m_draw_indexed_indirect{};
    ScenePassDispatch m_geometry_dispatch{};
    mutable GeometryCommandCache m_command_cache;
    uint32_t m_max_draw_indirect_count{ 1 };
};
} // namespace xray::render::vulkan
