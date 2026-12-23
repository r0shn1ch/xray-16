#pragma once
#include "xrCommon/xr_smart_pointers.h"
#include <cstdint>
#include <memory>
#include <vulkan/vulkan.h>

namespace nvrhi
{
class IDevice;
}

namespace xray::render::vulkan
{
namespace rhi_commands
{
class DeferredPipelines;
}

struct ScenePassDispatch
{
    PFN_vkCreatePipelineLayout create_pipeline_layout{};
    PFN_vkDestroyPipelineLayout destroy_pipeline_layout{};
    PFN_vkCreateGraphicsPipelines create_graphics_pipelines{};
    PFN_vkDestroyPipeline destroy_pipeline{};
    PFN_vkCmdBindPipeline cmd_bind_pipeline{};
    PFN_vkCmdSetViewport cmd_set_viewport{};
    PFN_vkCmdSetScissor cmd_set_scissor{};
    PFN_vkCmdBindVertexBuffers cmd_bind_vertex_buffers{};
    PFN_vkCmdBindIndexBuffer cmd_bind_index_buffer{};
    PFN_vkCmdPushConstants cmd_push_constants{};
    PFN_vkCmdDrawIndexed cmd_draw_indexed{};
    PFN_vkCmdDrawIndexedIndirect cmd_draw_indexed_indirect{};
    PFN_vkCmdDrawIndexedIndirectCount cmd_draw_indexed_indirect_count{};
    PFN_vkCreateDescriptorSetLayout create_descriptor_set_layout{};
    PFN_vkDestroyDescriptorSetLayout destroy_descriptor_set_layout{};
    PFN_vkCreateDescriptorPool create_descriptor_pool{};
    PFN_vkDestroyDescriptorPool destroy_descriptor_pool{};
    PFN_vkAllocateDescriptorSets allocate_descriptor_sets{};
    PFN_vkFreeDescriptorSets free_descriptor_sets{};
    PFN_vkUpdateDescriptorSets update_descriptor_sets{};
    PFN_vkCmdBindDescriptorSets cmd_bind_descriptor_sets{};
    PFN_vkCmdDraw cmd_draw{};
    VkPipelineCache pipeline_cache{};
    VkShaderStageFlags game_stage_flags{ VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT };
    VkSampleCountFlagBits gbuffer_samples{ VK_SAMPLE_COUNT_1_BIT };
    uint32_t max_draw_indirect_count{ 1 };
    bool multi_draw_indirect{};
    bool draw_indirect_first_instance{};
    bool buffered_draws{};
    bool compact_materials{};
    bool independent_blend{ true };
    uint32_t sampler_limit{ UINT32_MAX };
    nvrhi::IDevice* scene_device{};
    VkFormat scene_color{}, presentation_color{}, scene_depth{};
    VkFormat shadow_depth{}, auxiliary_shadow_depth{};
    VkRenderPass auxiliary_shadow_pass{};
    xr_shared_ptr<rhi_commands::DeferredPipelines> deferred_pipelines;
};
} // namespace xray::render::vulkan
