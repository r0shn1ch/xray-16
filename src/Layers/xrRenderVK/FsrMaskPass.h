#pragma once

#include "FrameImagePool.h"
#include "xrCommon/xr_string.h"
#include "NvrhiTargets.h"
#include "ScenePassDispatch.h"
#include "FsrMaskSources.h"
#include "xrCommon/xr_vector.h"
#include "xrCommon/xr_smart_pointers.h"

namespace xray::render::vulkan
{
// Single-channel coverage replay. The frame graph owns transitions, and
// the mask pass never binds the scene color as a render target.
class FsrMaskPass
{
public:
    FsrMaskPass() = default;

    ~FsrMaskPass()
    {
        destroy();
    }

    FsrMaskPass(const FsrMaskPass&) = delete;
    FsrMaskPass& operator=(const FsrMaskPass&) = delete;

    bool initialize(VkDevice device, PFN_vkGetDeviceProcAddr get, VkExtent2D extent, FrameImagePool& pool, const FrameImageSharing& sharing,
        VkFormat depth_format, const xr_vector<VkImageView>& depth, VkDescriptorSetLayout material, VkPipelineCache cache, xr_string& error,
        VkDescriptorSetLayout particles = {}, VkShaderModule particle_vertex = {}, VkDescriptorSetLayout water = {},
        xr_shared_ptr<rhi_commands::DeferredPipelines> pipelines = {});
    void destroy();

    VkImage image(uint32_t index) const
    {
        return index < m_targets.size() ? m_targets[index].image : VK_NULL_HANDLE;
    }

    bool record(VkCommandBuffer command, uint32_t index, const FsrMaskSources& sources) const;

private:
    struct Target
    {
        VkImage image{};
        VkImageView view{};
        VkFramebuffer framebuffer{};
    };

    VkDevice m_device{};
    PFN_vkGetDeviceProcAddr m_get{};
    VkExtent2D m_extent{};
    FrameImagePool* m_pool{};
    xr_vector<Target> m_targets;
    bool m_composition{};
    rhi_commands::Targets m_owners;
    ScenePassDispatch m_geometry{};
    PFN_vkCmdSetViewport m_viewport{};
    PFN_vkCmdSetScissor m_scissor{};
    VkRenderPass m_pass{};
    VkPipelineLayout m_layout{};
    VkPipeline m_sprite{}, m_indirect{};
    PFN_vkCmdBeginRenderPass m_begin{};
    PFN_vkCmdEndRenderPass m_end{};
    PFN_vkCmdBindPipeline m_bind_pipeline{};
    PFN_vkCmdBindDescriptorSets m_bind_sets{};
    PFN_vkCmdBindVertexBuffers m_vertices{};
    PFN_vkCmdBindIndexBuffer m_indices{};
    PFN_vkCmdPushConstants m_push{};
    PFN_vkCmdDrawIndexed m_indexed{};
    PFN_vkCmdDrawIndirect m_indirect_draw{};
};
} // namespace xray::render::vulkan
