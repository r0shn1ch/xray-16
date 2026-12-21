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
        return index < targets_.size() ? targets_[index].image : VK_NULL_HANDLE;
    }

    bool record(VkCommandBuffer command, uint32_t index, const FsrMaskSources& sources) const;

private:
    struct Target
    {
        VkImage image{};
        VkImageView view{};
        VkFramebuffer framebuffer{};
    };

    VkDevice device_{};
    PFN_vkGetDeviceProcAddr get_{};
    VkExtent2D extent_{};
    FrameImagePool* pool_{};
    xr_vector<Target> targets_;
    bool composition_{};
    rhi_commands::Targets owners_;
    ScenePassDispatch geometry_{};
    PFN_vkCmdSetViewport viewport_{};
    PFN_vkCmdSetScissor scissor_{};
    VkRenderPass pass_{};
    VkPipelineLayout layout_{};
    VkPipeline sprite_{}, indirect_{};
    PFN_vkCmdBeginRenderPass begin_{};
    PFN_vkCmdEndRenderPass end_{};
    PFN_vkCmdBindPipeline bind_pipeline_{};
    PFN_vkCmdBindDescriptorSets bind_sets_{};
    PFN_vkCmdBindVertexBuffers vertices_{};
    PFN_vkCmdBindIndexBuffer indices_{};
    PFN_vkCmdPushConstants push_{};
    PFN_vkCmdDrawIndexed indexed_{};
    PFN_vkCmdDrawIndirect indirect_draw_{};
};
} // namespace xray::render::vulkan
