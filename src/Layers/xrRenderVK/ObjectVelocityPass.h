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
        material_reader_ = std::move(read);
    }

    bool begin(const FrameRecordingContext& frame) const;

    // External GPU particle draws bind their own pipeline and constants.
    void invalidate_bindings() const
    {
        command_cache_.invalidate();
    }

    // A scope for consecutive mesh, detail or particle draws on this pass.
    GeometryCommandCache::Batch geometry_batch() const
    {
        return GeometryCommandCache::Batch(command_cache_);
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
        return pipeline_ != VK_NULL_HANDLE;
    }

    bool lod_ready() const
    {
        return lod_pipeline_ != VK_NULL_HANDLE;
    }

    VkRenderPass render_pass() const
    {
        return pass_;
    }

    void destroy();

private:
    std::function<void(VkDescriptorSet)> material_reader_;
    const DrawUniformBinding* draw_uniforms_{};
    VkDevice device_{};
    VkExtent2D extent_{};
    VkRenderPass pass_{};
    VkPipelineLayout layout_{};
    VkPipeline pipeline_{};
    VkPipeline cutout_pipeline_{};
    VkPipeline detail_pipeline_{}, detail_cutout_pipeline_{};
    VkPipeline detail_transparent_pipeline_{};
    VkPipeline lod_pipeline_{};
    VkPipeline particle_velocity_pipeline_{};
    VkPipeline particle_transparent_velocity_pipeline_{};
    VkPipeline skinned_pipeline_{};
    VkPipeline skinned_cutout_pipeline_{};
    xr_vector<VkFramebuffer> framebuffers_;
    rhi_commands::Targets owners_;
    PFN_vkDestroyRenderPass destroy_pass_{};
    PFN_vkDestroyFramebuffer destroy_framebuffer_{};
    PFN_vkCmdPipelineBarrier order_skinned_{};
    mutable bool wrote_skinned_{};
    PFN_vkCmdBeginRenderPass begin_pass_{};
    PFN_vkCmdEndRenderPass end_pass_{};
    PFN_vkCmdBindPipeline bind_pipeline_{};
    PFN_vkCmdBindDescriptorSets bind_sets_{};
    PFN_vkCmdSetViewport set_viewport_{};
    PFN_vkCmdSetScissor set_scissor_{};
    PFN_vkCmdBindVertexBuffers bind_vertices_{};
    PFN_vkCmdBindIndexBuffer bind_indices_{};
    PFN_vkCmdPushConstants push_constants_{};
    PFN_vkCmdDrawIndexed draw_indexed_{};
    PFN_vkCmdDrawIndexedIndirect draw_indexed_indirect_{};
    ScenePassDispatch geometry_dispatch_{};
    mutable GeometryCommandCache command_cache_;
    uint32_t max_draw_indirect_count_{ 1 };
};
} // namespace xray::render::vulkan
