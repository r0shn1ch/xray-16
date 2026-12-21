#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "src/Layers/xrRenderVK/WeatherTextures.h"
#include "src/Layers/xrRenderVK/LocalShadowTargets.h"
#include "src/Layers/xrRenderVK/MaterialTextureRequests.h"
#include "src/Layers/xrRenderVK/DeferredPass.h"
#include "src/Layers/xrRenderVK/TextureUpload.h"
#include "src/Layers/xrRenderVK/SunShadowTargets.h"
#include "src/Layers/xrRenderVK/ModelGeometry.h"
#include "src/Layers/xrRenderVK/GameShaderResources.h"
#include "src/Layers/xrRenderVK/LevelPassGraph.h"
#include "src/Layers/xrRenderVK/DetailInstance.h"
#include "xrCommon/xr_vector.h"
#include "xrCommon/xr_unordered_map.h"

#include <cassert>
#include <cstddef>
#include <cmath>
#include <cstring>
#include <limits>
#include <type_traits>
#include <utility>

using namespace xray::render::vulkan;

namespace
{
template <typename T> T handle(uintptr_t value)
{
    if constexpr (std::is_pointer_v<T>)
        return reinterpret_cast<T>(value);
    else
        return static_cast<T>(value);
}

uint32_t pipeline_count{}, draw_count{}, descriptor_updates{}, descriptor_frees{};
uint32_t optional_stage_count{}, level_creates{}, wind_creates{};
unsigned input_transitions{};
void VKAPI_PTR next_input(VkCommandBuffer, VkSubpassContents contents)
{
    assert(contents == VK_SUBPASS_CONTENTS_INLINE);
    ++input_transitions;
}
VkSampleCountFlagBits expected_samples = VK_SAMPLE_COUNT_4_BIT;
bool fail_scene_alpha_pipeline{};
constexpr VkShaderStageFlags expected_game_stage_flags = VK_SHADER_STAGE_VERTEX_BIT |
    VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT | VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT |
    VK_SHADER_STAGE_GEOMETRY_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
uint32_t pipeline_destroys{};
uint32_t expected_first_index{};
int32_t expected_vertex_base{};
bool sky_test{};
bool weather_bind{}, weather_push{}, points_bind{};
bool cutout_alpha_push{}, cutout_scale_push{}, forward_detail_scale_push{};
SurfaceParameters expected_surface{};
bool surface_push{};
bool environment_camera_push{}, environment_surface_push{};
bool world_alpha_push{};
float expected_world_alpha_ref{.25f};
bool distinct_surface_images{}, surface_bindings_checked{};
float expected_environment_camera[4]{2.f, 3.f, 4.f, 1.f};
VkPipeline bound_pipeline{};
xr_unordered_map<VkPipeline, VkRenderPass> shadow_pipeline_passes;
bool instanced_detail_probe{};
uint32_t detail_instance_binds{}, detail_instance_draws{};
VkDeviceSize expected_instance_offset{};
DetailWindParameters expected_detail_wind{};
VkPipelineLayout geometry_layout{}, skinned_layout{}, lighting_layout{}, weather_layout{}, points_layout{};
VkDescriptorSet updated_material{};
VkImageView updated_albedo{}, expected_replacement{};
VkSampler updated_sampler{};
float expected_mvp[16]{};

VkResult VKAPI_PTR create_layout(VkDevice, const VkPipelineLayoutCreateInfo *info, const VkAllocationCallbacks *,
                                 VkPipelineLayout *output)
{
    assert(info->setLayoutCount >= 1 && info->setLayoutCount <= 4);
    if (!info->pushConstantRangeCount)
    {
        assert(info->setLayoutCount == 2);
        *output = handle<VkPipelineLayout>(45);
        return VK_SUCCESS;
    }
    if (info->pushConstantRangeCount == 2)
    {
        assert(info->setLayoutCount == 3 && info->pPushConstantRanges[0].size == sizeof(expected_mvp) &&
               info->pPushConstantRanges[1].offset == sizeof(expected_mvp));
        *output = handle<VkPipelineLayout>(46);
        return VK_SUCCESS;
    }
    assert(info->pushConstantRangeCount == 1);
    const auto &range = info->pPushConstantRanges[0];
    if (range.stageFlags & VK_SHADER_STAGE_VERTEX_BIT)
    {
        assert(range.stageFlags == expected_game_stage_flags);
        assert(range.size == sizeof(float) * 64);
        *output = info->setLayoutCount == 4 ? (skinned_layout = handle<VkPipelineLayout>(44))
                                            : (geometry_layout = handle<VkPipelineLayout>(41));
    }
    else
    {
        assert(range.stageFlags == VK_SHADER_STAGE_FRAGMENT_BIT);
        if (info->setLayoutCount == 2 || info->setLayoutCount == 3)
        {
            assert(range.size == sizeof(WeatherLighting));
            if (info->setLayoutCount == 3)
                *output = points_layout = handle<VkPipelineLayout>(47);
            else
                *output = weather_layout = handle<VkPipelineLayout>(43);
        }
        else
        {
            assert(range.size == sizeof(DeferredLight));
            *output = lighting_layout = handle<VkPipelineLayout>(42);
        }
    }
    return VK_SUCCESS;
}
void VKAPI_PTR destroy_layout(VkDevice, VkPipelineLayout, const VkAllocationCallbacks *)
{
}

VkResult VKAPI_PTR create_pipeline(VkDevice, VkPipelineCache cache, uint32_t count, const VkGraphicsPipelineCreateInfo *info,
                                   const VkAllocationCallbacks *, VkPipeline *output)
{
    if (info->stageCount > 1 && info->pStages[1].module == handle<VkShaderModule>(919))
    {
        assert(info->layout == points_layout && info->renderPass == handle<VkRenderPass>(11));
        *output = handle<VkPipeline>(919);
        return VK_SUCCESS;
    }
    if (info->pStages[0].module == handle<VkShaderModule>(718))
    {
        const auto& input = *info->pVertexInputState;
        bool wind_attribute = false;
        for (uint32_t i = 0; i < input.vertexAttributeDescriptionCount; ++i)
            wind_attribute |= input.pVertexAttributeDescriptions[i].location == 11;
        assert(wind_attribute && wind_creates < 8);
        assert(info->pStages[1].module == handle<VkShaderModule>(702 + (wind_creates / 2) * 4 + wind_creates % 2));
        *output = handle<VkPipeline>(850 + wind_creates++);
        return VK_SUCCESS;
    }
    if (info->pStages[0].module == handle<VkShaderModule>(720))
    {
        const auto color = info->renderPass == handle<VkRenderPass>(11);
        assert(info->pColorBlendState->attachmentCount == unsigned(color));
        assert(info->pDepthStencilState->depthTestEnable);
        assert(info->pDepthStencilState->depthWriteEnable == !color);
        if (color)
            assert(info->stageCount == 2 && info->pDepthStencilState->depthCompareOp == VK_COMPARE_OP_EQUAL);
        if (info->stageCount == 2)
            assert(info->pStages[1].module == handle<VkShaderModule>(color ? 722 : 721));
        *output = handle<VkPipeline>(color ? 722 : 721);
        return VK_SUCCESS;
    }
    if (info->pStages[0].module == handle<VkShaderModule>(701))
    {
        assert(cache == handle<VkPipelineCache>(700));
        assert(info->pMultisampleState->rasterizationSamples == expected_samples);
        const auto locations = info->pColorBlendState->attachmentCount;
        if (locations == 0)
        {
            assert(info->renderPass == handle<VkRenderPass>(10));
            assert(info->pDepthStencilState->depthTestEnable && info->pDepthStencilState->depthWriteEnable);
            assert(info->stageCount == (DeferredPass::level_bindless_variants[level_creates % 16].alpha_test ? 2 : 1));
        }
        else if (locations == 1)
        {
            assert(info->renderPass == handle<VkRenderPass>(11) && info->stageCount == 2);
            assert(info->pDepthStencilState->depthTestEnable && !info->pDepthStencilState->depthWriteEnable);
            assert(info->pDepthStencilState->depthCompareOp == VK_COMPARE_OP_EQUAL);
            assert(!info->pColorBlendState->pAttachments[0].blendEnable);
        }
        else assert(locations == 3);
        if (info->stageCount == 2)
            assert(info->pStages[1].module == handle<VkShaderModule>(702 + level_creates % 16));
        *output = handle<VkPipeline>(800 + level_creates++);
        return VK_SUCCESS;
    }
    if (optional_stage_count)
    {
        assert(count == 1 && info->stageCount == optional_stage_count);
        assert(info->pStages[0].stage == VK_SHADER_STAGE_VERTEX_BIT);
        assert(info->pStages[info->stageCount - 1].stage == VK_SHADER_STAGE_FRAGMENT_BIT);
        assert(info->pStages[0].module == handle<VkShaderModule>(210));
        assert(info->pStages[info->stageCount - 1].module == handle<VkShaderModule>(214));
        assert(info->pStages[1].stage == (optional_stage_count == 5 ?
            VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT : VK_SHADER_STAGE_GEOMETRY_BIT));
        assert(info->pInputAssemblyState->topology == (optional_stage_count == 5 ?
            VK_PRIMITIVE_TOPOLOGY_PATCH_LIST : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST));
        assert((info->pTessellationState != nullptr) == (optional_stage_count == 5));
        if (info->pTessellationState) assert(info->pTessellationState->patchControlPoints == 3);
        *output = handle<VkPipeline>(100 + pipeline_count++);
        return VK_SUCCESS;
    }
    assert(count == 1 && info->stageCount == 2);
    if (!info->pColorBlendState->attachmentCount)
    {
        assert(info->pMultisampleState->rasterizationSamples == VK_SAMPLE_COUNT_1_BIT);
        assert(info->pDepthStencilState->depthTestEnable && info->pDepthStencilState->depthWriteEnable);
        *output = handle<VkPipeline>(100 + pipeline_count++);
        const bool skinned = info->pStages[0].module == handle<VkShaderModule>(218);
        const auto& input = *info->pVertexInputState;
        const auto* attributes = input.pVertexAttributeDescriptions;
        assert(input.vertexAttributeDescriptionCount == (skinned ? 4u : 3u));
        assert(attributes[0].location == 0 && attributes[1].location == 2);
        if (skinned)
        {
            assert(attributes[2].location == 3 && attributes[2].offset == offsetof(ModelVertex, bones));
            assert(attributes[3].location == 4 && attributes[3].offset == offsetof(ModelVertex, weights));
        }
        else
            assert(attributes[2].location == 11 && attributes[2].offset == offsetof(LevelVertex, lightmap_uv));
        shadow_pipeline_passes.emplace(*output, info->renderPass);
        return VK_SUCCESS;
    }
    assert(info->pMultisampleState->rasterizationSamples == expected_samples);
    if (info->renderPass == handle<VkRenderPass>(901))
    {
        if (info->subpass == 0)
        {
            assert(info->pColorBlendState->attachmentCount == 3 && info->pDepthStencilState->depthTestEnable);
            if (info->pStages[1].module == handle<VkShaderModule>(914)) return VK_ERROR_INITIALIZATION_FAILED;
            *output = handle<VkPipeline>(uintptr_t(info->pStages[1].module) + 1000);
            return VK_SUCCESS;
        }
        assert(info->subpass == 1 && info->pColorBlendState->attachmentCount == 1);
        assert(!info->pDepthStencilState->depthTestEnable);
        if (info->pStages[1].module == handle<VkShaderModule>(904)) return VK_ERROR_INITIALIZATION_FAILED;
        *output = handle<VkPipeline>(info->pStages[1].module == handle<VkShaderModule>(902) ? 902 : 903);
        return VK_SUCCESS;
    }
    assert(!info->subpass);
    if (expected_samples != VK_SAMPLE_COUNT_4_BIT)
    {
        if (fail_scene_alpha_pipeline && info->pStages[1].module == handle<VkShaderModule>(14))
            return VK_ERROR_INITIALIZATION_FAILED;
        *output = handle<VkPipeline>(100 + pipeline_count++);
        return VK_SUCCESS;
    }
    if (info->pStages[1].module == handle<VkShaderModule>(103) ||
        info->pStages[1].module == handle<VkShaderModule>(105))
    {
        assert(info->renderPass == handle<VkRenderPass>(10));
        assert(info->layout ==
               (info->pStages[1].module == handle<VkShaderModule>(105) ? skinned_layout : geometry_layout));
        assert(info->pDepthStencilState->depthTestEnable && info->pDepthStencilState->depthWriteEnable);
        assert(info->pColorBlendState->attachmentCount == 3 && !info->pColorBlendState->pAttachments[0].blendEnable);
    }
    else if (uintptr_t(info->pStages[1].module) >= 107 && uintptr_t(info->pStages[1].module) <= 109)
    {
        assert(info->renderPass == handle<VkRenderPass>(11) && info->layout == geometry_layout);
        assert(info->pDepthStencilState->depthTestEnable && !info->pDepthStencilState->depthWriteEnable);
        const auto &color = info->pColorBlendState->pAttachments[0];
        assert(info->pColorBlendState->attachmentCount == 1 && color.blendEnable);
        const auto module = uintptr_t(info->pStages[1].module);
        assert(color.srcColorBlendFactor == (module == 107 ? VK_BLEND_FACTOR_ONE : VK_BLEND_FACTOR_DST_COLOR));
        assert(color.dstColorBlendFactor == (module == 107   ? VK_BLEND_FACTOR_ONE
                                             : module == 108 ? VK_BLEND_FACTOR_ZERO
                                                             : VK_BLEND_FACTOR_SRC_COLOR));
    }
    else if (uintptr_t(info->pStages[1].module) >= 110 && uintptr_t(info->pStages[1].module) <= 113)
    {
        assert(info->renderPass == handle<VkRenderPass>(11) && info->layout == geometry_layout);
        assert(info->pDepthStencilState->depthTestEnable && !info->pDepthStencilState->depthWriteEnable);
        const auto &color = info->pColorBlendState->pAttachments[0];
        assert(info->pColorBlendState->attachmentCount == 1);
        const bool replace = info->pStages[1].module == handle<VkShaderModule>(110);
        assert(color.blendEnable == (replace ? VK_FALSE : VK_TRUE));
        if (!replace)
            assert(color.srcColorBlendFactor == VK_BLEND_FACTOR_SRC_ALPHA &&
                   color.dstColorBlendFactor == VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA);
    }
    else if (info->pStages[1].module == handle<VkShaderModule>(114))
    {
        assert(info->renderPass == handle<VkRenderPass>(11) && info->layout == geometry_layout);
        assert(info->pDepthStencilState->depthTestEnable && info->pDepthStencilState->depthWriteEnable);
        assert(info->pColorBlendState->attachmentCount == 1 && !info->pColorBlendState->pAttachments[0].blendEnable);
    }
    else if (info->pStages[1].module == handle<VkShaderModule>(116))
    {
        assert(info->renderPass == handle<VkRenderPass>(11) && info->layout == skinned_layout);
        assert(info->pVertexInputState->pVertexBindingDescriptions[0].stride == sizeof(ModelVertex));
        assert(info->pDepthStencilState->depthTestEnable && !info->pDepthStencilState->depthWriteEnable);
        const auto &color = info->pColorBlendState->pAttachments[0];
        assert(color.blendEnable && color.srcColorBlendFactor == VK_BLEND_FACTOR_SRC_ALPHA &&
               color.dstColorBlendFactor == VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA);
    }
    else if (uintptr_t(info->pStages[1].module) >= 117 && uintptr_t(info->pStages[1].module) <= 126)
    {
        const unsigned mode = unsigned(uintptr_t(info->pStages[1].module) - 117);
        const auto &color = info->pColorBlendState->pAttachments[0];
        assert(info->renderPass == handle<VkRenderPass>(11) && info->pColorBlendState->attachmentCount == 1);
        assert(info->pDepthStencilState->depthTestEnable && info->pDepthStencilState->depthWriteEnable == (mode == 0));
        assert(color.blendEnable == (mode != 0 && mode != 7));
        if (mode == 2)
            assert(color.srcColorBlendFactor == VK_BLEND_FACTOR_ONE &&
                   color.dstColorBlendFactor == VK_BLEND_FACTOR_ONE);
        if (mode == 3 || mode == 4 || mode == 6)
            assert(color.srcColorBlendFactor == VK_BLEND_FACTOR_DST_COLOR &&
                   color.dstColorBlendFactor == (mode == 3 ? VK_BLEND_FACTOR_ZERO : VK_BLEND_FACTOR_SRC_COLOR));
        if (mode == 5)
            assert(color.srcColorBlendFactor == VK_BLEND_FACTOR_SRC_ALPHA &&
                   color.dstColorBlendFactor == VK_BLEND_FACTOR_ONE);
    }
    else if (uintptr_t(info->pStages[1].module) >= 128 && uintptr_t(info->pStages[1].module) <= 147)
    {
        const unsigned module = unsigned(uintptr_t(info->pStages[1].module));
        const unsigned mode = module >= 138 ? module - 138 : module - 128;
        const auto &color = info->pColorBlendState->pAttachments[0];
        assert(info->renderPass == handle<VkRenderPass>(11) &&
               info->layout == (module >= 138 ? skinned_layout : geometry_layout));
        assert(info->pDepthStencilState->depthTestEnable && info->pDepthStencilState->depthWriteEnable == (mode == 0));
        assert(color.blendEnable == (mode != 0 && mode != 7));
        if (mode == 2)
            assert(color.srcColorBlendFactor == VK_BLEND_FACTOR_ONE &&
                   color.dstColorBlendFactor == VK_BLEND_FACTOR_ONE);
        if (mode == 3 || mode == 4 || mode == 6)
            assert(color.srcColorBlendFactor == VK_BLEND_FACTOR_DST_COLOR &&
                   color.dstColorBlendFactor == (mode == 3 ? VK_BLEND_FACTOR_ZERO : VK_BLEND_FACTOR_SRC_COLOR));
        if (mode == 5)
            assert(color.srcColorBlendFactor == VK_BLEND_FACTOR_SRC_ALPHA &&
                   color.dstColorBlendFactor == VK_BLEND_FACTOR_ONE);
    }
    else if (uintptr_t(info->pStages[1].module) >= 148 && uintptr_t(info->pStages[1].module) <= 153)
    {
        const unsigned mode = unsigned(uintptr_t(info->pStages[1].module) - 148);
        const auto &color = info->pColorBlendState->pAttachments[0];
        assert(info->renderPass == handle<VkRenderPass>(11) && info->pDepthStencilState->depthTestEnable &&
               info->pDepthStencilState->depthWriteEnable == (mode == 0));
        assert(color.blendEnable == (mode != 0));
        if (mode == 2)
            assert(color.srcColorBlendFactor == VK_BLEND_FACTOR_ONE &&
                   color.dstColorBlendFactor == VK_BLEND_FACTOR_ONE);
        if (mode == 3 || mode == 4)
            assert(color.srcColorBlendFactor == VK_BLEND_FACTOR_DST_COLOR &&
                   color.dstColorBlendFactor == (mode == 3 ? VK_BLEND_FACTOR_ZERO : VK_BLEND_FACTOR_SRC_COLOR));
        if (mode == 5)
            assert(color.srcColorBlendFactor == VK_BLEND_FACTOR_SRC_ALPHA &&
                   color.dstColorBlendFactor == VK_BLEND_FACTOR_ONE);
    }
    else if (info->pStages[1].module == handle<VkShaderModule>(127))
    {
        assert(info->renderPass == handle<VkRenderPass>(11) && info->pColorBlendState->attachmentCount == 1 &&
               info->pColorBlendState->pAttachments[0].blendEnable);
        assert(info->pDepthStencilState->depthTestEnable && !info->pDepthStencilState->depthWriteEnable);
    }
    else if (info->pStages[1].module == handle<VkShaderModule>(95) ||
             info->pStages[1].module == handle<VkShaderModule>(101))
    {
        assert(info->renderPass == handle<VkRenderPass>(10));
        assert(info->layout == geometry_layout);
        assert(info->pDepthStencilState->depthTestEnable == VK_TRUE &&
               info->pDepthStencilState->depthWriteEnable == VK_TRUE);
        assert(info->pColorBlendState->attachmentCount == 3 &&
               info->pColorBlendState->pAttachments[0].blendEnable == VK_FALSE);
    }
    else if (info->pStages[1].module == handle<VkShaderModule>(97) ||
             info->pStages[1].module == handle<VkShaderModule>(99))
    {
        assert(info->renderPass == handle<VkRenderPass>(11));
        assert(info->layout == geometry_layout);
        assert(info->pDepthStencilState->depthTestEnable == VK_TRUE &&
               info->pDepthStencilState->depthWriteEnable == VK_FALSE);
        assert(info->pColorBlendState->attachmentCount == 1);
        const auto &color = info->pColorBlendState->pAttachments[0];
        assert(color.blendEnable == VK_TRUE && color.srcColorBlendFactor == VK_BLEND_FACTOR_SRC_ALPHA &&
               color.dstColorBlendFactor == VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA);
    }
    else if (info->pStages[1].module == handle<VkShaderModule>(91))
    {
        assert(info->renderPass == handle<VkRenderPass>(10));
        assert(info->pDepthStencilState->depthTestEnable == VK_TRUE);
        assert(info->pDepthStencilState->depthWriteEnable == VK_FALSE);
        assert(info->pDepthStencilState->depthCompareOp == VK_COMPARE_OP_LESS_OR_EQUAL);
        assert(info->pColorBlendState->attachmentCount == 3);
        const auto *attachments = info->pColorBlendState->pAttachments;
        assert(attachments[0].blendEnable == VK_TRUE);
        assert(attachments[0].srcColorBlendFactor == VK_BLEND_FACTOR_DST_COLOR);
        assert(attachments[0].dstColorBlendFactor == VK_BLEND_FACTOR_SRC_COLOR);
        assert(attachments[0].colorWriteMask ==
               (VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT));
        assert(attachments[1].colorWriteMask == 0);
        assert(attachments[2].colorWriteMask == 0);
    }
    else if (info->pStages[1].module == handle<VkShaderModule>(201))
    {
        assert(info->renderPass == handle<VkRenderPass>(10));
        assert(info->pDepthStencilState->depthTestEnable && info->pDepthStencilState->depthWriteEnable);
        assert(info->pColorBlendState->attachmentCount == 3 && !info->pColorBlendState->pAttachments[0].blendEnable);
    }
    else if (info->pStages[1].module == handle<VkShaderModule>(202))
    {
        assert(info->renderPass == handle<VkRenderPass>(10));
        assert(info->pDepthStencilState->depthTestEnable && info->pDepthStencilState->depthWriteEnable);
        assert(!info->pColorBlendState->pAttachments[0].blendEnable);
        const auto& input = *info->pVertexInputState;
        assert(input.pVertexBindingDescriptions[0].stride == sizeof(ParticleSpriteVertex));
        assert(input.pVertexAttributeDescriptions[4].location == 6 &&
            input.pVertexAttributeDescriptions[4].format == VK_FORMAT_R8G8B8A8_UNORM &&
            input.pVertexAttributeDescriptions[4].offset == offsetof(ParticleSpriteVertex, baked));
    }
    else if (info->pStages[1].module == handle<VkShaderModule>(203))
    {
        assert(info->renderPass == handle<VkRenderPass>(11));
        const auto& inputs = *info->pVertexInputState;
        assert(inputs.vertexBindingDescriptionCount == 2 && inputs.vertexAttributeDescriptionCount == 10);
        assert(inputs.pVertexBindingDescriptions[1].stride == sizeof(DetailInstance) &&
            inputs.pVertexBindingDescriptions[1].inputRate == VK_VERTEX_INPUT_RATE_INSTANCE);
        assert(inputs.pVertexAttributeDescriptions[7].location == 9 &&
            inputs.pVertexAttributeDescriptions[8].location == 10);
        const auto& hemisphere = inputs.pVertexAttributeDescriptions[9];
        assert(hemisphere.location == 13 && hemisphere.binding == 1 &&
            hemisphere.format == VK_FORMAT_R32_SFLOAT && hemisphere.offset == offsetof(DetailInstance, hemisphere));
        assert(info->pColorBlendState->attachmentCount == 1 &&
            info->pColorBlendState->pAttachments[0].blendEnable &&
            info->pDepthStencilState->depthTestEnable && !info->pDepthStencilState->depthWriteEnable);
    }
    else if (pipeline_count < 2)
    {
        assert(info->renderPass == handle<VkRenderPass>(10));
        assert(info->pVertexInputState->vertexAttributeDescriptionCount == 5);
        const auto *attributes = info->pVertexInputState->pVertexAttributeDescriptions;
        assert(attributes[0].format == VK_FORMAT_R32G32B32_SFLOAT &&
               attributes[0].offset == offsetof(LevelVertex, position));
        assert(attributes[1].format == VK_FORMAT_R32G32B32_SFLOAT &&
               attributes[1].offset == offsetof(LevelVertex, normal));
        assert(attributes[2].format == VK_FORMAT_R32G32_SFLOAT && attributes[2].offset == offsetof(LevelVertex, uv));
        assert(attributes[3].location == 7 && attributes[3].format == VK_FORMAT_R8G8B8A8_SNORM &&
               attributes[3].offset == offsetof(LevelVertex, tangent));
        assert(attributes[4].location == 8 && attributes[4].format == VK_FORMAT_R8G8B8A8_SNORM &&
               attributes[4].offset == offsetof(LevelVertex, bitangent));
        assert(info->pColorBlendState->attachmentCount == 3);
        assert(info->pDepthStencilState->depthTestEnable == VK_TRUE);
        assert(info->pDepthStencilState->depthCompareOp == VK_COMPARE_OP_LESS_OR_EQUAL);
        assert(info->pDepthStencilState->depthWriteEnable == VK_TRUE);
        assert(info->pColorBlendState->pAttachments[0].blendEnable == VK_FALSE);
    }
    else if (pipeline_count == 2 || pipeline_count == 3)
    {
        assert(info->pStages[1].module == handle<VkShaderModule>(18));
        assert(info->renderPass == handle<VkRenderPass>(11));
        assert(info->pColorBlendState->attachmentCount == 1);
        assert(info->pDepthStencilState->depthTestEnable == VK_TRUE);
        assert(info->pDepthStencilState->depthWriteEnable == (pipeline_count == 3 ? VK_TRUE : VK_FALSE));
        assert(info->pDepthStencilState->depthCompareOp == VK_COMPARE_OP_LESS_OR_EQUAL);
        assert(info->pColorBlendState->pAttachments[0].blendEnable == VK_TRUE);
    }
    else if (pipeline_count < 6)
    {
        assert((pipeline_count == 4 || pipeline_count == 5) && info->renderPass == handle<VkRenderPass>(11));
        assert(info->pVertexInputState->vertexBindingDescriptionCount == 0);
        assert(info->pColorBlendState->attachmentCount == 1);
    }
    else
    {
        const bool skinned = pipeline_count == 8 || (pipeline_count >= 13 && pipeline_count <= 16);
        // The synthetic legacy vertex entry point declares no input variables.
        const bool empty_interface = info->pStages[0].module == handle<VkShaderModule>(72);
        assert(info->pVertexInputState->vertexAttributeDescriptionCount == (empty_interface ? 0u : skinned ? 7u : 8u));
        if (skinned)
        {
            assert(info->layout == skinned_layout);
            assert(info->pVertexInputState->pVertexBindingDescriptions[0].stride == sizeof(ModelVertex));
            assert(info->pVertexInputState->pVertexAttributeDescriptions[3].format == VK_FORMAT_R16G16B16A16_UINT);
        }
        assert(info->pStages[0].module == handle<VkShaderModule>(50 + 2 * (pipeline_count - 6)));
        assert(info->pStages[1].module == handle<VkShaderModule>(51 + 2 * (pipeline_count - 6)));
        const bool present = pipeline_count == 7 || pipeline_count == 16;
        assert(info->renderPass == handle<VkRenderPass>(present ? 11 : 10));
        assert(info->pColorBlendState->pAttachments[0].blendEnable == (present ? VK_TRUE : VK_FALSE));
        assert(info->pRasterizationState->cullMode == VK_CULL_MODE_NONE);
        if (pipeline_count == 11 || pipeline_count == 12 || (pipeline_count >= 13 && pipeline_count <= 15))
            assert(info->pDepthStencilState->depthWriteEnable == VK_TRUE);
        if (pipeline_count == 16)
            assert(info->pDepthStencilState->depthWriteEnable == VK_TRUE);
    }
    *output = handle<VkPipeline>(100 + pipeline_count++);
    return VK_SUCCESS;
}
void VKAPI_PTR destroy_pipeline(VkDevice, VkPipeline, const VkAllocationCallbacks *)
{
    ++pipeline_destroys;
}
void VKAPI_PTR bind_pipeline(VkCommandBuffer, VkPipelineBindPoint, VkPipeline pipeline)
{
    bound_pipeline = pipeline;
}
void VKAPI_PTR viewport(VkCommandBuffer, uint32_t, uint32_t, const VkViewport *value)
{
    if (sky_test) assert(value->minDepth == 1.f && value->maxDepth == 1.f);
    assert(value->width == 640 && value->height == 480);
}
void VKAPI_PTR scissor(VkCommandBuffer, uint32_t, uint32_t, const VkRect2D *value)
{
    assert(value->extent.width == 640 && value->extent.height == 480);
}
void VKAPI_PTR bind_vertices(VkCommandBuffer, uint32_t first, uint32_t count, const VkBuffer *value, const VkDeviceSize *offset)
{
    if (instanced_detail_probe)
    {
        assert(first == 0 && count == 2 && value[1] == handle<VkBuffer>(25));
        assert(offset[0] == 0 && offset[1] == 0);
        ++detail_instance_binds;
    }
    assert(*value == handle<VkBuffer>(20));
}
void VKAPI_PTR bind_indices(VkCommandBuffer, VkBuffer value, VkDeviceSize, VkIndexType type)
{
    assert(value == handle<VkBuffer>(21) && type == VK_INDEX_TYPE_UINT32);
}
void VKAPI_PTR push_constants(VkCommandBuffer, VkPipelineLayout layout, VkShaderStageFlags stage, uint32_t offset,
                              uint32_t size, const void *data)
{
    if (layout == lighting_layout)
    {
        assert(stage == VK_SHADER_STAGE_FRAGMENT_BIT && size == sizeof(DeferredLight));
        return;
    }
    if (layout == weather_layout || layout == points_layout)
    {
        assert(stage == VK_SHADER_STAGE_FRAGMENT_BIT && size == sizeof(WeatherLighting));
        weather_push = true;
        return;
    }
    assert(layout == geometry_layout || layout == skinned_layout);
    if (offset == 240)
    {
        assert(stage == expected_game_stage_flags);
        if (layout == skinned_layout && size == sizeof(uint32_t))
        {
            assert(*static_cast<const uint32_t *>(data) == 1);
            return;
        }
        assert(size == 16);
        if (instanced_detail_probe)
            assert(std::memcmp(data, expected_detail_wind.directions, 16) == 0);
        return;
    }
    if (offset == 128)
    {
        assert(stage == expected_game_stage_flags);
        assert(size == sizeof(float) * 28);
        const float *rows = static_cast<const float *>(data);
        if (instanced_detail_probe) assert(rows[2] == expected_detail_wind.phase);
        assert(rows[0] == 1.f && rows[5] == 1.f && rows[8] == 1.f && rows[13] == 1.f && rows[16] == 1.f &&
               rows[21] == 1.f && rows[26] == 1.f);
        return;
    }
    if (offset == 112)
    {
        assert(stage == expected_game_stage_flags && size == sizeof(expected_environment_camera));
        float camera[4]{};
        std::memcpy(camera, data, sizeof(camera));
        assert(camera[3] == 1.f && std::isfinite(camera[0]) && std::isfinite(camera[1]) &&
            std::isfinite(camera[2]));
        return;
    }
    if (offset != 0)
    {
        assert(stage == expected_game_stage_flags);
        if (offset == 96)
        {
            assert(size == sizeof(SurfaceParameters) &&
                   std::memcmp(data, &expected_surface, sizeof(expected_surface)) == 0);
            environment_surface_push = true;
            return;
        }
        if (offset == 64 && size == sizeof(expected_environment_camera))
        {
            assert(std::memcmp(data, expected_environment_camera, size) == 0);
            environment_camera_push = true;
            return;
        }
        if (offset == 64 && size == sizeof(float) && uintptr_t(bound_pipeline) >= 128)
        {
            assert(*static_cast<const float *>(data) == expected_world_alpha_ref);
            world_alpha_push = true;
        }
        if (offset == 80)
        {
            assert(size == sizeof(SurfaceParameters) &&
                   std::memcmp(data, &expected_surface, sizeof(expected_surface)) == 0);
            surface_push = true;
            return;
        }
        assert((offset == sizeof(expected_mvp) || offset == sizeof(expected_mvp) + sizeof(float)) &&
               size == sizeof(float));
        if (bound_pipeline == handle<VkPipeline>(119) || bound_pipeline == handle<VkPipeline>(122))
        {
            float value;
            std::memcpy(&value, data, sizeof(value));
            if (offset == sizeof(expected_mvp))
            {
                assert(std::abs(value - .4f) < 1e-6f);
                cutout_alpha_push = true;
            }
            else
            {
                assert(std::abs(value - 2.5f) < 1e-6f);
                cutout_scale_push = true;
            }
        }
        if ((bound_pipeline == handle<VkPipeline>(120) || bound_pipeline == handle<VkPipeline>(121)) &&
            offset == sizeof(expected_mvp) + sizeof(float))
        {
            float value;
            std::memcpy(&value, data, sizeof(value));
            assert(std::abs(value - 1.75f) < 1e-6f || std::abs(value - 1.f) < 1e-6f);
            if (std::abs(value - 1.75f) < 1e-6f)
                forward_detail_scale_push = true;
        }
        return;
    }
    assert(stage == expected_game_stage_flags && offset == 0 &&
           size == sizeof(expected_mvp));
    assert(std::memcmp(data, expected_mvp, sizeof(expected_mvp)) == 0);
}
uint32_t counted_draws{}, fixed_draws{};
void VKAPI_PTR draw_counted(VkCommandBuffer, VkBuffer commands, VkDeviceSize offset, VkBuffer counters,
    VkDeviceSize counter, uint32_t maximum, uint32_t stride)
{
    assert(commands == handle<VkBuffer>(60) && counters == commands);
    // Two packed indirect commands, a count and two parallel source IDs.
    constexpr auto packet = 2 * sizeof(VkDrawIndexedIndirectCommand) + 3 * sizeof(uint32_t);
    assert(stride == sizeof(VkDrawIndexedIndirectCommand) &&
        counter == 400 + counted_draws * packet && offset == counter + sizeof(uint32_t));
    assert(maximum == (counted_draws == 2 ? 1u : 2u));
    ++counted_draws;
}
void VKAPI_PTR draw_fixed(VkCommandBuffer, VkBuffer commands, VkDeviceSize offset, uint32_t count, uint32_t stride)
{
    assert(commands == handle<VkBuffer>(60) && stride == 20 && offset == 40 + fixed_draws * 40);
    assert(count == (fixed_draws == 2 ? 1u : 2u));
    ++fixed_draws;
}
void VKAPI_PTR draw_indexed(VkCommandBuffer, uint32_t count, uint32_t instances, uint32_t first_index,
                            int32_t vertex_base, uint32_t first_instance)
{
    assert(count == 6 && instances == 1);
    assert(first_index == expected_first_index);
    assert(vertex_base == expected_vertex_base);
    if (bound_pipeline == handle<VkPipeline>(1913) || bound_pipeline == handle<VkPipeline>(1013))
        return;
    if (shadow_pipeline_passes.count(bound_pipeline))
        return;
    if (instanced_detail_probe)
    {
        assert(detail_instance_binds == 1);
        assert(VkDeviceSize(first_instance) * sizeof(DetailInstance) == expected_instance_offset);
        ++detail_instance_draws;
        return;
    }
    constexpr uintptr_t expected_pipelines[]{
        100, 106, 108, 101, 102, 107, 103, 110, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132,
        133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153,
        154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 118, 172};
    assert(draw_count < std::size(expected_pipelines));
    if (bound_pipeline != handle<VkPipeline>(expected_pipelines[draw_count]))
        std::fprintf(stderr, "draw=%u expected pipeline=%zu actual=%zu\n", draw_count,
                     size_t(expected_pipelines[draw_count]), size_t(uintptr_t(bound_pipeline)));
    assert(bound_pipeline == handle<VkPipeline>(expected_pipelines[draw_count]));
    ++draw_count;
}
void VKAPI_PTR draw(VkCommandBuffer, uint32_t, uint32_t, uint32_t, uint32_t)
{
}

VkResult VKAPI_PTR create_descriptor_layout(VkDevice, const VkDescriptorSetLayoutCreateInfo *info,
                                            const VkAllocationCallbacks *, VkDescriptorSetLayout *output)
{
    if (info->pBindings[0].descriptorType == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT)
    {
        assert(info->bindingCount == 6);
        *output = handle<VkDescriptorSetLayout>(905);
        return VK_SUCCESS;
    }
    assert(info->bindingCount >= 1 && info->bindingCount <= SurfaceMaterialTextureCount);
    assert(info->pBindings[0].descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
           info->pBindings[0].descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER ||
           info->pBindings[0].descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
    if (info->bindingCount == std::size(DeferredPass::ParticleGbufferBindings) &&
        info->pBindings[1].binding == DeferredPass::ParticleGbufferBindings[1])
    {
        for (uint32_t i = 0; i < info->bindingCount; ++i)
        {
            assert(info->pBindings[i].binding == DeferredPass::ParticleGbufferBindings[i]);
            assert(info->pBindings[i].stageFlags == VK_SHADER_STAGE_FRAGMENT_BIT);
        }
        static bool fail_once = true;
        if (fail_once)
        {
            fail_once = false;
            return VK_ERROR_OUT_OF_DEVICE_MEMORY;
        }
    }
    else if (info->bindingCount >= 2)
        assert(info->pBindings[1].binding == 1);
    if (info->bindingCount == SurfaceMaterialTextureCount ||
        info->pBindings[0].descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
        for (uint32_t i = 0; i < info->bindingCount; ++i)
            assert(info->pBindings[i].stageFlags == expected_game_stage_flags);
    *output = handle<VkDescriptorSetLayout>(
        info->pBindings[0].descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER ? 39 : 30 + info->bindingCount);
    return VK_SUCCESS;
}
void VKAPI_PTR destroy_descriptor_layout(VkDevice, VkDescriptorSetLayout, const VkAllocationCallbacks *)
{
}
VkResult VKAPI_PTR create_pool(VkDevice, const VkDescriptorPoolCreateInfo *info, const VkAllocationCallbacks *,
                               VkDescriptorPool *output)
{
    if (info->pPoolSizes[0].type == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT)
    {
        assert(info->maxSets == 2 && info->pPoolSizes[0].descriptorCount == 8);
        *output = handle<VkDescriptorPool>(906);
        return VK_SUCCESS;
    }
    assert(info->maxSets == 8192 && info->poolSizeCount == 3 && info->pPoolSizes[0].descriptorCount == 393216 &&
           info->pPoolSizes[1].type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER &&
           info->pPoolSizes[2].type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
    *output = handle<VkDescriptorPool>(33);
    return VK_SUCCESS;
}
void VKAPI_PTR destroy_pool(VkDevice, VkDescriptorPool, const VkAllocationCallbacks *)
{
}
VkResult VKAPI_PTR allocate_sets(VkDevice, const VkDescriptorSetAllocateInfo *info, VkDescriptorSet *output)
{
    if (info->descriptorPool == handle<VkDescriptorPool>(906))
    {
        assert(info->descriptorSetCount == 2);
        output[0] = handle<VkDescriptorSet>(907);
        output[1] = handle<VkDescriptorSet>(908);
        return VK_SUCCESS;
    }
    assert(info->descriptorPool == handle<VkDescriptorPool>(33));
    if (*info->pSetLayouts == handle<VkDescriptorSetLayout>(42))
        *output = handle<VkDescriptorSet>(48);
    else if (*info->pSetLayouts == handle<VkDescriptorSetLayout>(39))
        *output = handle<VkDescriptorSet>(35);
    else
        *output = updated_material = handle<VkDescriptorSet>(34);
    return VK_SUCCESS;
}
VkResult VKAPI_PTR free_sets(VkDevice, VkDescriptorPool, uint32_t, const VkDescriptorSet *)
{
    ++descriptor_frees;
    return VK_SUCCESS;
}
void VKAPI_PTR update_sets(VkDevice, uint32_t count, const VkWriteDescriptorSet *writes, uint32_t,
                           const VkCopyDescriptorSet *)
{
    if (expected_replacement)
        for (uint32_t i = 0; i < count; ++i)
            for (uint32_t j = 0; j < writes[i].descriptorCount; ++j)
            {
                const auto& image = writes[i].pImageInfo[j];
                assert(image.imageView == expected_replacement && image.sampler == updated_sampler);
                assert(image.imageLayout == VK_IMAGE_LAYOUT_GENERAL);
            }
    if (count && writes[0].descriptorType == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT)
    {
        assert(count == 6 && writes[3].dstBinding == 2 && writes[4].pBufferInfo->buffer &&
            writes[5].dstBinding == 10);
        return;
    }
    if (count == std::size(DeferredPass::ParticleGbufferBindings) &&
        writes[1].dstBinding == DeferredPass::ParticleGbufferBindings[1])
    {
        for (uint32_t i = 0; i < count; ++i)
        {
            assert(writes[i].dstBinding == DeferredPass::ParticleGbufferBindings[i]);
            assert(writes[i].pImageInfo->imageView && writes[i].pImageInfo->sampler);
        }
        ++descriptor_updates;
        return;
    }
    assert(count == 1 || count == 2 || count == 4 || count == 6 || count == 7 ||
        count == SurfaceMaterialExtraTextureCount || count == SurfaceMaterialTextureCount);
    if (writes[0].descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
    {
        assert(count == 1);
        assert(writes[0].pBufferInfo->buffer == handle<VkBuffer>(23));
        return;
    }
    if (writes[0].descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER)
    {
        assert(writes[0].pBufferInfo->buffer == handle<VkBuffer>(24) &&
               writes[0].pBufferInfo->range == sizeof(ForwardLightUniform));
        assert(count == 1);
        return;
    }
    if (count == 2 && writes[0].dstBinding == 3)
    {
        assert(writes[1].dstBinding == 4 && writes[1].pBufferInfo->range == sizeof(SunShadowUniform));
        return;
    }
    assert(writes[0].descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
    const bool layout_supported = writes[0].pImageInfo->imageLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL ||
           ((writes[0].dstBinding == 0 || writes[0].dstBinding >= 7 ||
             (count == 6 && writes[0].pImageInfo->imageView == handle<VkImageView>(60))) &&
            writes[0].pImageInfo->imageLayout == VK_IMAGE_LAYOUT_GENERAL) ||
           ((writes[0].dstBinding == 0 || writes[0].dstBinding == 3 || writes[0].dstBinding == 10 ||
             writes[0].dstBinding == 14 || writes[0].dstBinding == 15) &&
            writes[0].pImageInfo->imageLayout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL);
    assert(layout_supported);
    if (count == 6 && writes[0].pImageInfo->imageView == handle<VkImageView>(60))
    {
        for (uint32_t i = 0; i < count; ++i)
            assert(writes[i].dstBinding == i && writes[i].pImageInfo->imageView == handle<VkImageView>(60 + i));
    }
    if (count == 7 || count == SurfaceMaterialTextureCount)
        for (uint32_t i = 0; i < count; ++i)
        {
            assert(writes[i].dstBinding == i && writes[i].descriptorCount == 1);
            assert(writes[i].pImageInfo->imageView && writes[i].pImageInfo->sampler);
        }
    if (distinct_surface_images)
    {
        assert(count == SurfaceMaterialTextureCount);
        for (uint32_t i = 0; i < count; ++i)
        {
            const bool extra = i >= SurfaceMaterialBaseTextureCount;
            assert(writes[i].pImageInfo->imageView == handle<VkImageView>(
                extra ? 201 + i - SurfaceMaterialBaseTextureCount : 101 + i));
            assert(writes[i].pImageInfo->sampler == handle<VkSampler>(extra ? 53 : i == 1 ? 52 : 51));
        }
        surface_bindings_checked = true;
    }
    updated_albedo = writes[0].pImageInfo->imageView;
    updated_sampler = writes[0].pImageInfo->sampler;
    ++descriptor_updates;
}
void VKAPI_PTR bind_sets(VkCommandBuffer, VkPipelineBindPoint, VkPipelineLayout layout, uint32_t first_set,
                         uint32_t count, const VkDescriptorSet *sets, uint32_t, const uint32_t *)
{
    if (layout == lighting_layout)
    {
        assert(count == 1 && sets[0] == handle<VkDescriptorSet>(908));
        return;
    }
    if (layout == points_layout)
    {
        assert(first_set == 0 && count == 3 && sets[0] && sets[1] && sets[2]);
        points_bind = true;
        return;
    }
    if (layout == weather_layout)
    {
        if (sky_test) assert(first_set == 1 && count == 1 && sets[0]);
        else assert(count == 2 && sets[0] && sets[1]);
        weather_bind = true;
        return;
    }
    if (layout == skinned_layout)
    {
        assert(first_set == 0 && (count == 2 || count == 3) && sets[0] == updated_material && sets[1]);
        if (count == 3) assert(sets[2]);
        return;
    }
    assert(layout == geometry_layout &&
        count == 1 && *sets == updated_material);
}
} // namespace

static VkResult VKAPI_PTR create_render_pass(VkDevice, const VkRenderPassCreateInfo *info,
                                             const VkAllocationCallbacks *, VkRenderPass *result)
{
    assert(info->attachmentCount == 4 && info->subpassCount == 1);
    assert(info->pAttachments[0].format == VK_FORMAT_R8G8B8A8_UNORM);
    assert(info->pAttachments[1].format == VK_FORMAT_R8G8B8A8_UNORM);
    assert(info->pAttachments[2].format == VK_FORMAT_R8G8B8A8_UNORM);
    assert(info->pAttachments[3].format == VK_FORMAT_D24_UNORM_S8_UINT);
    assert(info->pAttachments[0].loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR);
    assert(info->pAttachments[1].loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR);
    assert(info->pAttachments[2].loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR);
    assert(info->pSubpasses[0].colorAttachmentCount == 3);
    assert(info->pSubpasses[0].pDepthStencilAttachment->attachment == 3);
    assert(info->pAttachments[0].finalLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    assert(info->pAttachments[1].finalLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    assert(info->pAttachments[0].storeOp == VK_ATTACHMENT_STORE_OP_STORE);
    assert(info->pAttachments[1].storeOp == VK_ATTACHMENT_STORE_OP_STORE);
    assert(info->pAttachments[2].storeOp == VK_ATTACHMENT_STORE_OP_STORE);
    assert(info->pAttachments[2].finalLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    assert(info->pAttachments[3].finalLayout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL);
    assert(info->dependencyCount == 2);
    assert(info->pDependencies[1].dstAccessMask & VK_ACCESS_SHADER_READ_BIT);
    assert(info->pDependencies[1].srcAccessMask & VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
    assert(info->pDependencies[1].srcStageMask & VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT);
    *result = reinterpret_cast<VkRenderPass>(uintptr_t(3));
    return VK_SUCCESS;
}

static void test_material_pools()
{
    const auto device = handle<VkDevice>(1);
    const auto layout = handle<VkDescriptorSetLayout>(100);
    static unsigned created{}, destroyed{}, next_set{};
    static VkDescriptorPool last_free{};
    static bool fail{};
    ScenePassDispatch vk{};
    vk.create_descriptor_pool = [](VkDevice, const VkDescriptorPoolCreateInfo* info,
        const VkAllocationCallbacks*, VkDescriptorPool* pool) -> VkResult {
        assert(info->poolSizeCount == 1 && info->flags == VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT);
        assert(info->pPoolSizes[0].type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        assert(info->maxSets == (created == 1 ? 256u : 64u));
        const uint32_t per_set = created < 2 ? 6 : created == 2 ? 21 : 16;
        assert(info->pPoolSizes[0].descriptorCount == info->maxSets * per_set);
        *pool = handle<VkDescriptorPool>(++created);
        return VK_SUCCESS;
    };
    vk.allocate_descriptor_sets = [](VkDevice, const VkDescriptorSetAllocateInfo* info,
        VkDescriptorSet* set) -> VkResult {
        assert(info->descriptorSetCount == 1 && info->descriptorPool);
        if (fail)
            return VK_ERROR_OUT_OF_DEVICE_MEMORY;
        *set = handle<VkDescriptorSet>(++next_set);
        return VK_SUCCESS;
    };
    vk.free_descriptor_sets = [](VkDevice, VkDescriptorPool pool, uint32_t count,
        const VkDescriptorSet*) -> VkResult {
        assert(count == 1);
        last_free = pool;
        return VK_SUCCESS;
    };
    vk.destroy_descriptor_pool = [](VkDevice, VkDescriptorPool, const VkAllocationCallbacks*) { ++destroyed; };
    MaterialDescriptorPools pools;
    VkDescriptorSet first{}, set{};
    assert(pools.allocate(device, vk, layout, 6, first) == VK_SUCCESS);
    for (unsigned i = 1; i < 65; ++i)
        assert(pools.allocate(device, vk, layout, 6, set) == VK_SUCCESS);
    assert(created == 2 && pools.release(device, vk, first) && last_free == handle<VkDescriptorPool>(1));
    assert(!pools.release(device, vk, first));
    assert(pools.allocate(device, vk, layout, 6, set) == VK_SUCCESS && created == 2);
    assert(pools.release(device, vk, set) && last_free == handle<VkDescriptorPool>(1));
    assert(pools.allocate(device, vk, layout, 21, set) == VK_SUCCESS && created == 3);
    assert(pools.release(device, vk, set) && last_free == handle<VkDescriptorPool>(3));
    fail = true;
    assert(pools.allocate(device, vk, layout, 16, set) == VK_ERROR_OUT_OF_DEVICE_MEMORY);
    assert(!set && destroyed == 1);
    pools.destroy(device, vk);
    assert(created == destroyed);
}

int main()
{
    {
        LevelTextureSources sources;
        DdsSource dds{"level/one.dds", "one", 512, 1};
        sources.add("one", dds);
        sources.add("one.dds", dds);
        assert(sources.find("one", false, false) == sources.find("one.dds", false, false));
        assert(sources.sources().size() == 1);
        const auto key = dds.job_key(sources.generation());
        dds.linear = true;
        sources.add("one", dds);
        dds.atlas = true;
        sources.add("one", dds);
        assert(sources.sources().size() == 3);
        dds.linear = dds.atlas = false;
        ++dds.skip;
        assert(dds.job_key(sources.generation()) != key);
        --dds.skip;
        sources.reset();
        assert(!sources.find("one", false, false) && dds.job_key(sources.generation()) != key);
        MaterialTextureRequests requests;
        std::array<std::string, SurfaceMaterialTextureCount> names{};
        names[0] = " base ";
        names[7] = "bump";
        names[8] = "bump#";
        names[15] = "base";
        names[20] = "terrain";
        names[40] = "parallax";
        SurfaceParameters settings{};
        settings.external_normal = SurfaceMapExternalNormal;
        settings.terrain_bump = float((1u << 4) | (1u << 23));
        requests.surface(names, settings);
        requests.surface(names, settings);
        requests.add("base", true);
        const auto& items = requests.items();
        assert(items.size() == 7 && items[0].name == "base" && !items[0].linear);
        assert(items[1].name == "bump" && items[2].name == "bump#");
        assert(items[3].name == "base" && items[3].linear);
        assert(items[4].linear && items[5].linear && items[6].atlas);
    }
    test_material_pools();
    DeferredEnvironment environment;
    environment.sun_direction[0] = 0.f;
    environment.sun_direction[1] = -4.f;
    environment.sun_direction[2] = 0.f;
    environment.sun_color[0] = 0.3f;
    environment.sun_color[1] = 0.6f;
    environment.sun_color[2] = 0.9f;
    environment.ambient_color[0] = 0.2f;
    environment.ambient_color[1] = 0.2f;
    environment.ambient_color[2] = 0.2f;
    environment.hemi_color[0] = 0.4f;
    environment.hemi_color[1] = 0.4f;
    environment.hemi_color[2] = 0.4f;
    const DeferredLight environment_light = make_environment_deferred_light(environment);
    assert(environment_light.direction_ambient[0] == 0.f);
    assert(environment_light.direction_ambient[1] == -1.f);
    assert(environment_light.direction_ambient[2] == 0.f);
    assert(environment_light.color[0] == 0.3f && environment_light.color[1] == 0.6f &&
           environment_light.color[2] == 0.9f);
    assert(environment_light.direction_ambient[3] > 0.19f && environment_light.direction_ambient[3] < 0.21f);
    assert(environment_light.grade[3] > 0.39f && environment_light.grade[3] < 0.41f);
    environment.sun_direction[0] = environment.sun_direction[1] = environment.sun_direction[2] = 0.f;
    environment.sun_color[0] = -1.f;
    environment.ambient_color[0] = std::numeric_limits<float>::quiet_NaN();
    const DeferredLight safe_light = make_environment_deferred_light(environment);
    assert(safe_light.direction_ambient[1] == -1.f && safe_light.color[0] == 0.f);
    assert(std::isfinite(safe_light.direction_ambient[3]));

    VkRenderPass result{};
    std::string error;
    FrameDispatch dispatch{};
    assert(!create_gbuffer_render_pass(VK_NULL_HANDLE, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM,
                                       VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_D24_UNORM_S8_UINT, dispatch, result, error));
    dispatch.create_render_pass = create_render_pass;
    assert(create_gbuffer_render_pass(reinterpret_cast<VkDevice>(uintptr_t(2)), VK_FORMAT_R8G8B8A8_UNORM,
                                      VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_D24_UNORM_S8_UINT,
                                      dispatch, result, error));
    assert(result && error.empty());

    {
        FsrMaskSources sources;
        FrameRecordingContext scene{};
        scene.fsr_mask_sources = &sources;
        sources.begin(true);
        scene.note_fsr_source(FsrMaskSource::Opaque);
        scene.note_fsr_source(FsrMaskSource::Presentation);
        assert(!sources.reactive() && !sources.composition());
        scene.note_fsr_source(FsrMaskSource::Particle);
        assert(sources.reactive() && !sources.composition());
        scene.note_fsr_source(FsrMaskSource::Glass);
        sources.seal();
        scene.note_fsr_source(FsrMaskSource::Water);
        assert(sources.composition() && !sources.contains(FsrMaskSource::Water));
        sources.begin(true);
        scene.note_fsr_source(FsrMaskSource::Water);
        assert(!sources.reactive() && sources.composition() && !sources.contains(FsrMaskSource::Glass));
        scene.note_fsr_source(FsrMaskSource::Distortion);
        assert(sources.reactive());
        sources.begin(false);
        scene.note_fsr_source(FsrMaskSource::Particle);
        assert(!sources.reactive() && !sources.composition());
    }
    {
        LocalLightUniform light{};
        assert(light.can_tile_surface());
        light.color_type[3] = 1.f;
        assert(!light.can_tile_surface());
        light.direction_cone[1] = -1.f;
        light.direction_cone[3] = .95f;
        assert(light.can_tile_surface());
        light.shadow_params[2] = .5f;
        assert(!light.can_tile_surface());
        light.shadow_params[2] = 0.f;
        light.shadow_params[3] = 1.f;
        assert(!light.can_tile_surface());
        light.shadow_params[3] = 0.f;
        light.debug_mode[0] = 1.f;
        assert(!light.can_tile_surface());
        light.debug_mode[0] = 0.f;
        light.debug_mode[1] = light.debug_mode[2] = light.debug_mode[3] = 1.f;
        assert(!light.can_tile_surface());
    }
    ScenePassDispatch pass_dispatch{};
    pass_dispatch.pipeline_cache = handle<VkPipelineCache>(700);
    pass_dispatch.game_stage_flags = expected_game_stage_flags;
    pass_dispatch.gbuffer_samples = VK_SAMPLE_COUNT_4_BIT;
    pass_dispatch.create_pipeline_layout = create_layout;
    pass_dispatch.destroy_pipeline_layout = destroy_layout;
    pass_dispatch.create_graphics_pipelines = create_pipeline;
    pass_dispatch.destroy_pipeline = destroy_pipeline;
    pass_dispatch.cmd_bind_pipeline = bind_pipeline;
    pass_dispatch.cmd_set_viewport = viewport;
    pass_dispatch.cmd_set_scissor = scissor;
    pass_dispatch.cmd_bind_vertex_buffers = bind_vertices;
    pass_dispatch.cmd_bind_index_buffer = bind_indices;
    pass_dispatch.cmd_push_constants = push_constants;
    pass_dispatch.cmd_draw_indexed = draw_indexed;
    pass_dispatch.cmd_draw_indexed_indirect_count = draw_counted;
    pass_dispatch.cmd_draw_indexed_indirect = draw_fixed;
    pass_dispatch.multi_draw_indirect = true;
    pass_dispatch.max_draw_indirect_count = 2;
    pass_dispatch.create_descriptor_set_layout = create_descriptor_layout;
    pass_dispatch.destroy_descriptor_set_layout = destroy_descriptor_layout;
    pass_dispatch.create_descriptor_pool = create_pool;
    pass_dispatch.destroy_descriptor_pool = destroy_pool;
    pass_dispatch.allocate_descriptor_sets = allocate_sets;
    pass_dispatch.free_descriptor_sets = free_sets;
    pass_dispatch.update_descriptor_sets = update_sets;
    pass_dispatch.cmd_bind_descriptor_sets = bind_sets;
    pass_dispatch.cmd_draw = draw;

    DeferredPass deferred;
    {
        using Record = DeferredPass::LevelBindlessMaterial;
        std::array<Record, 48> cpu{}, gpu{};
        xr_vector<Record> snapshot;
        snapshot.reserve(cpu.size());
        DeferredPass::LevelBindlessFrame frame{};
        frame.cpu_records = cpu.data();
        frame.gpu_records = gpu.data();
        frame.uploaded_records = &snapshot;
        const auto upload = [&](uint32_t count) {
            frame.count = count;
            frame.uploaded_bytes = 0;
            DeferredPass::LevelBindlessScope scope(deferred, &frame);
            scope.finish();
            assert(std::memcmp(cpu.data(), gpu.data(), count * sizeof(Record)) == 0);
            return frame.uploaded_bytes;
        };
        assert(upload(cpu.size()) == cpu.size() * sizeof(Record));
        assert(upload(cpu.size()) == 0);
        cpu.back().texture_slots[0] = 123;
        const auto dirty_bytes = upload(cpu.size());
        assert(dirty_bytes >= sizeof(Record) && dirty_bytes < cpu.size() * sizeof(Record));
        assert(upload(10) == 0);
        assert(upload(cpu.size()) == 0);
        snapshot.clear();
        assert(upload(10) == 10 * sizeof(Record));
        assert(upload(cpu.size()) > 0);
    }
    {
        using Record = DeferredPass::LevelBindlessMaterial;
        using Use = DeferredPass::LevelBindlessRecordUse;
        std::array<Record, 3> cpu{}, gpu{};
        std::array<Use, 3> usage{};
        xr_vector<Record> snapshot;
        snapshot.reserve(cpu.size());
        DeferredPass::LevelBindlessFrame frame{};
        frame.capacity = static_cast<uint32_t>(cpu.size());
        frame.cpu_records = cpu.data();
        frame.gpu_records = gpu.data();
        frame.uploaded_records = &snapshot;
        frame.record_use = usage.data();
        DeferredPass::LevelBindlessSlot a{}, b{};
        Record first{}, second{};
        first.texture_slots[0] = 23;
        second.texture_slots[0] = 45;
        {
            DeferredPass::LevelBindlessScope scope(deferred, &frame);
            assert(frame.store_record(a, first, nullptr, 1, 1) == 0);
            assert(frame.store_record(b, second, nullptr, 1, 1) == 1);
            auto animated = first;
            animated.texture_rows[0][3] = 0.25f;
            assert(frame.store_record(a, animated, nullptr, 1, 1) == 2);
            assert(frame.store_record(a, first, nullptr, 1, 1) == 0);
            assert(frame.store_record(a, animated, nullptr, 1, 1) == 2);
            assert(!frame.store_record(a, second, nullptr, 1, 1));
        }
        assert(frame.uploaded_bytes == 3 * sizeof(Record));
        assert(gpu[0].texture_rows[0][3] == 0.f && gpu[2].texture_rows[0][3] == 0.25f);
        usage = {};
        frame.count = frame.uploaded_bytes = 0;
        {
            DeferredPass::LevelBindlessScope scope(deferred, &frame);
            assert(frame.store_record(b, second, nullptr, 1, 1) == 1);
            assert(frame.store_record(a, first, nullptr, 1, 1) == 0);
        }
        assert(frame.uploaded_bytes == 0);
        usage = {};
        frame.count = frame.uploaded_bytes = 0;
        first.texture_slots[0] = 67;
        {
            DeferredPass::LevelBindlessScope scope(deferred, &frame);
            assert(frame.store_record(a, first, nullptr, 1, 1) == 0);
        }
        assert(frame.uploaded_bytes == sizeof(Record));
        assert(gpu[0].texture_slots[0] == 67 && gpu[1].texture_slots[0] == 45);
    }
    {
        using Record = DeferredPass::LevelBindlessMaterial;
        Record staging{}, gpu[2]{}, record{};
        xr_vector<Record> snapshots[2];
        DeferredPass::LevelBindlessFrame frame{};
        DeferredPass::LevelBindlessSlot slot{};
        frame.capacity = 1;
        frame.cpu_records = &staging;
        frame.gpu_records = &gpu[0];
        frame.uploaded_records = &snapshots[0];
        unsigned attempts = 0;
        frame.next_page = [&](auto& current) {
            ++attempts;
            if (current.page)
                return false;
            current.gpu_records = &gpu[1];
            current.uploaded_records = &snapshots[1];
            return true;
        };
        {
            DeferredPass::LevelBindlessScope scope(deferred, &frame);
            assert(!frame.advance_page() && !attempts);
            record.texture_slots[0] = 17;
            record.texture_rows[1][2] = .25f;
            assert(frame.store_record(slot, record, nullptr, 1, 1) == 0);
            assert(!frame.store_record(slot, record, nullptr, 1, 1));
            assert(frame.advance_page() && frame.page == 1 && frame.completed_draws == 1);
            record.texture_slots[0] = 3;
            record.texture_rows[1][2] = .75f;
            assert(frame.store_record(slot, record, nullptr, 1, 1) == 0);
            assert(!frame.advance_page() && !frame.advance_page() && attempts == 2);
        }
        assert(gpu[0].texture_slots[0] == 17 && gpu[0].texture_rows[1][2] == .25f);
        assert(gpu[1].texture_slots[0] == 3 && gpu[1].texture_rows[1][2] == .75f);
    }
    assert(deferred.initialize(handle<VkDevice>(2), handle<VkRenderPass>(10), handle<VkRenderPass>(11),
                               handle<VkShaderModule>(12), handle<VkShaderModule>(13), handle<VkShaderModule>(14),
                               handle<VkShaderModule>(18), handle<VkShaderModule>(15), handle<VkShaderModule>(16),
                               handle<VkShaderModule>(17), pass_dispatch, error));
    DeferredPass::GamePipelineStages level_stages;
    level_stages.material_image_shapes[0] = {ShaderImageDimension::TwoD, false, false};
    assert(deferred.create_game_pipeline("vk\\level_opaque.vs", "vk\\level_opaque.ps", handle<VkShaderModule>(50),
                                         handle<VkShaderModule>(51), SurfaceMode::Opaque, false, error, false,
                                         level_stages));
    assert(deferred.create_game_pipeline("vk\\level_opaque.vs", "vk\\level_opaque.ps", handle<VkShaderModule>(50),
                                         handle<VkShaderModule>(51), SurfaceMode::Opaque, false, error, false,
                                         level_stages));
    assert(pipeline_count == 7);
    assert(!deferred.create_game_pipeline("vk\\level_opaque.vs", "vk\\level_opaque.ps", handle<VkShaderModule>(50),
                                          handle<VkShaderModule>(51), SurfaceMode::AlphaTest, false, error));
    assert(deferred.create_game_pipeline("vk\\object_blended.vs", "vk\\object_blended.ps", handle<VkShaderModule>(52),
                                         handle<VkShaderModule>(53), SurfaceMode::Transparent, false, error, false, level_stages));
    assert(deferred.create_game_pipeline("vk\\skinned_4.vs", "vk\\object_opaque.ps", handle<VkShaderModule>(54),
                                         handle<VkShaderModule>(55), SurfaceMode::Opaque, false, error, true));
    assert(deferred.has_game_pipeline("vk\\object_blended.vs", "vk\\object_blended.ps"));
    assert(deferred.require_game_pipeline("vk\\level_opaque.vs", "vk\\level_opaque.ps", SurfaceMode::Opaque, false,
                                          false, error));
    assert(!deferred.require_game_pipeline("missing.vs", "missing.ps", SurfaceMode::Opaque, false, false, error) &&
           error.find("unknown") != std::string::npos);
    assert(!deferred.require_game_pipeline("vk\\level_opaque.vs", "vk\\level_opaque.ps", SurfaceMode::AlphaTest, false,
                                           false, error) &&
           error.find("parameters") != std::string::npos);
    assert(!deferred.create_game_pipeline("wrong.ps", "wrong.vs", handle<VkShaderModule>(60),
                                          handle<VkShaderModule>(61), SurfaceMode::Opaque, false, error) &&
           error.find("stages") != std::string::npos);
    VkDescriptorSet material{};
    const auto albedo = handle<VkImageView>(50);
    const auto sampler = handle<VkSampler>(51);
    assert(deferred.material(albedo, sampler, material, error));
    assert(material == updated_material && descriptor_updates == 1 && updated_albedo == albedo &&
           updated_sampler == sampler);
    xr_vector<PendingTextureUpload> pending_images(2);
    pending_images[0].view = albedo;
    pending_images[1].view = handle<VkImageView>(9999);
    deferred.track_uploads(&pending_images);
    assert(!deferred.prepare_particle_gbuffer());
    assert(!deferred.particle_gbuffer_set(material));
    assert(deferred.prepare_particle_gbuffer());
    assert(deferred.particle_gbuffer_set(material) == handle<VkDescriptorSet>(48));
    assert(deferred.particle_gbuffer_set(material) == handle<VkDescriptorSet>(48));
    assert(descriptor_updates == 2);
    assert(!pending_images[0].prefetch && pending_images[1].prefetch);
    assert(pending_images[0].consumers == uint32_t(TextureConsumer::Material));
    deferred.require_material(material, true);
    assert((pending_images[0].consumers & uint32_t(TextureConsumer::Bindless)) != 0);
    assert(pending_images[1].prefetch);
    // Both the ordinary set and its cached compact variant must change
    // together, without allocating a replacement descriptor handle.
    expected_replacement = pending_images[1].view;
    deferred.replace_material_view(albedo, expected_replacement);
    assert(descriptor_updates == 4 && updated_albedo == expected_replacement);
    pending_images[0].prefetch = true;
    deferred.require_material(material, true);
    assert(pending_images[0].prefetch && !pending_images[1].prefetch);
    assert(deferred.particle_gbuffer_set(material) == handle<VkDescriptorSet>(48));
    deferred.replace_material_view(albedo, expected_replacement);
    assert(descriptor_updates == 4);
    expected_replacement = albedo;
    deferred.replace_material_view(pending_images[1].view, albedo);
    assert(descriptor_updates == 6);
    expected_replacement = {};
    deferred.update_material(material, albedo, sampler);
    assert(descriptor_updates == 6);
    deferred.update_material(material, handle<VkImageView>(503), sampler);
    assert(descriptor_updates == 8);
    deferred.update_material(material, albedo, sampler);
    assert(descriptor_updates == 10);
    deferred.track_uploads(nullptr);
    expected_surface.bump_mode = 3.f;
    expected_surface.detail_normal = 2.f;
    expected_surface.material = 2.f;
    expected_surface.material_weight = .35f;
    deferred.set_surface_parameters(material, expected_surface);

    FrameRecordingContext geometry_frame{
        handle<VkCommandBuffer>(17), handle<VkRenderPass>(10), handle<VkFramebuffer>(18), {640, 480}, 0, 0};
    for (unsigned i = 0; i < 16; ++i)
        expected_mvp[i] = static_cast<float>(i + 1);
    expected_vertex_base = 7;
    assert(deferred.record_geometry(geometry_frame, handle<VkBuffer>(20), handle<VkBuffer>(21), 6, expected_mvp,
                                    material, SurfaceMode::Opaque, 0, nullptr, nullptr, 128.f / 255.f, nullptr, 1.f,
                                    nullptr, nullptr, expected_vertex_base));
    expected_vertex_base = 0;
    assert(bound_pipeline == handle<VkPipeline>(100));
    assert(surface_push);
    for (const VkDeviceSize packet : {VkDeviceSize(400), VkDeviceSize(VK_WHOLE_SIZE)})
        assert(deferred.record_geometry(geometry_frame, handle<VkBuffer>(20), handle<VkBuffer>(21), 0,
            expected_mvp, material, SurfaceMode::Opaque, 0, nullptr, nullptr, 128.f / 255.f,
            nullptr, 1.f, nullptr, nullptr, 0, nullptr, VK_NULL_HANDLE, 1, handle<VkBuffer>(60),
            40, 5, 0, nullptr, packet));
    assert(counted_draws == 3 && fixed_draws == 3);
    DeferredPass::GeometryPipelineRef level_pipeline_ref;
    const auto record_cached_level = [&] {
        return deferred.record_geometry(geometry_frame, handle<VkBuffer>(20), handle<VkBuffer>(21), 6, expected_mvp,
            material, SurfaceMode::Opaque, expected_first_index, "vk\\level_opaque.vs", "vk\\level_opaque.ps",
            128.f / 255.f, nullptr, 1.f, nullptr, nullptr, 0, nullptr, VK_NULL_HANDLE, 1, VK_NULL_HANDLE,
            0, 0, 0, &level_pipeline_ref);
    };
    assert(record_cached_level());
    assert(bound_pipeline == handle<VkPipeline>(106));
    std::array<ShaderImageShape, SurfaceMaterialTextureCount> changed_shapes;
    changed_shapes.fill({ShaderImageDimension::TwoD, false, false});
    changed_shapes[0].dimension = ShaderImageDimension::Cube;
    deferred.set_material_image_shapes(material, changed_shapes);
    assert(!record_cached_level());
    changed_shapes[0].dimension = ShaderImageDimension::TwoD;
    deferred.set_material_image_shapes(material, changed_shapes);
    assert(!deferred.record_geometry(geometry_frame, handle<VkBuffer>(20), handle<VkBuffer>(21), 6, expected_mvp,
                                     material, SurfaceMode::Opaque, 0, "missing.vs", "missing.ps"));
    VkDescriptorSet pose{};
    assert(deferred.storage_descriptor(handle<VkBuffer>(23), sizeof(float) * 32, pose, error));
    assert(deferred.record_skinned(geometry_frame, handle<VkBuffer>(20), handle<VkBuffer>(21), 6, expected_mvp,
                                   material, pose, 1, SurfaceMode::Opaque, false, 0, "vk\\skinned_4.vs",
                                   "vk\\object_opaque.ps"));
    assert(bound_pipeline == handle<VkPipeline>(108));
    assert(deferred.record_geometry(geometry_frame, handle<VkBuffer>(20), handle<VkBuffer>(21), 6, expected_mvp,
                                    material, SurfaceMode::AlphaTest));
    assert(bound_pipeline == handle<VkPipeline>(101));
    expected_first_index = 3;
    assert(!deferred.record_geometry(geometry_frame, handle<VkBuffer>(20), handle<VkBuffer>(21), 6, expected_mvp,
                                     material, SurfaceMode::Transparent, 3));
    assert(draw_count == 4);
    FrameRecordingContext hud_frame{
        handle<VkCommandBuffer>(17), handle<VkRenderPass>(11), handle<VkFramebuffer>(18), {640, 480}, 0, 0};
    assert(deferred.forward_set(0, handle<VkBuffer>(24), error));
    assert(!deferred.record_transparent(geometry_frame, handle<VkBuffer>(20), handle<VkBuffer>(21), 6, expected_mvp,
                                        material, 3));
    assert(deferred.record_transparent(hud_frame, handle<VkBuffer>(20), handle<VkBuffer>(21), 6, expected_mvp, material,
                                       3));
    assert(bound_pipeline == handle<VkPipeline>(102));
    DeferredPass::GeometryPipelineRef transparent_ref;
    const auto record_cached_transparent = [&] {
        return deferred.record_transparent(hud_frame, handle<VkBuffer>(20), handle<VkBuffer>(21), 6,
            expected_mvp, material, 3, "vk\\object_blended.vs", "vk\\object_blended.ps",
            nullptr, 0.f, nullptr, 1.f, 0, nullptr, 0, VK_NULL_HANDLE, 0, &transparent_ref);
    };
    assert(record_cached_transparent());
    assert(bound_pipeline == handle<VkPipeline>(107));
    changed_shapes[0].dimension = ShaderImageDimension::Cube;
    deferred.set_material_image_shapes(material, changed_shapes);
    assert(!record_cached_transparent());
    changed_shapes[0].dimension = ShaderImageDimension::TwoD;
    deferred.set_material_image_shapes(material, changed_shapes);
    assert(deferred.record_hud(hud_frame, handle<VkBuffer>(20), handle<VkBuffer>(21), 6, expected_mvp, material, 3));
    assert(bound_pipeline == handle<VkPipeline>(103));
    assert(draw_count == 7);
    VkDescriptorSet gbuffer{}, weather_set{};
    assert(deferred.gbuffer(albedo, handle<VkImageView>(52), handle<VkImageView>(53), handle<VkImageView>(54), sampler,
                            gbuffer, error));
    deferred.bind_sun_shadow(gbuffer, handle<VkImageView>(55), sampler, handle<VkBuffer>(25));
    const std::array<ShaderImageShape, 6> weather_shapes{};
    assert(deferred.weather_set(handle<VkImageView>(60), handle<VkImageView>(61), handle<VkImageView>(62),
                                handle<VkImageView>(63), handle<VkImageView>(64), handle<VkImageView>(65), sampler,
                                weather_set, weather_shapes, error));
    {
        WeatherTextures selection;
        std::array<VkImageView, 6> views{handle<VkImageView>(60), handle<VkImageView>(61),
            handle<VkImageView>(62), handle<VkImageView>(63)};
        assert(selection.select(views, 0.f, 1));
        const auto recorded = selection.views;
        assert(!selection.select(views, 0.5f, 1) && selection.blend == 0.5f);
        views[4] = views[0];
        assert(!selection.select(views, 1.f, 1) && selection.blend == 1.f);
        for (size_t i = 0; i < views.size(); ++i)
        {
            views[i] = handle<VkImageView>(70 + i);
            assert(selection.select(views, 0.f, 1));
            assert(!selection.select(views, 0.25f, 1));
        }
        WeatherTextures active{recorded, 0.75f};
        unsigned attempts = 0;
        auto unavailable = [&](const auto&) { ++attempts; return false; };
        assert(!active.activate(selection, 1, unavailable));
        assert(active.views == recorded && active.blend == 0.75f);
        assert(active.activate(selection, 1, [](const auto&) { return true; }));
        selection.blend = 0.8f;
        assert(active.activate(selection, 1, unavailable));
        assert(active.views == selection.views && active.blend == 0.8f && attempts == 1);
        ResourceRetirement retired(2);
        unsigned releases = 0;
        const auto leased = active.views;
        active.retire(retired, weather_set, [&](VkDescriptorSet old, const auto& images)
        {
            assert(old == weather_set && images == leased);
            ++releases;
        });
        active = {};
        retired.complete(1);
        retired.complete(1);
        assert(!releases && retired.size() == 1);
        retired.complete(0);
        assert(releases == 1 && retired.size() == 0);
        // Several requests race a surface reset. No old request may allocate
        // a descriptor, even when the new surface reuses the same images.
        for (unsigned i = 0; i < 4; ++i)
        {
            views[1] = handle<VkImageView>(80 + i);
            assert(selection.select(views, 0.3f, 1));
            assert(!active.activate(selection, 2, unavailable));
        }
        assert(attempts == 1);
        assert(!selection.select(views, 0.4f, 2));
        assert(active.activate(selection, 2, [](const auto&) { return true; }));
        for (unsigned i = 0; i < 4; ++i)
        {
            active.retire(retired, weather_set, [&](VkDescriptorSet, const auto&) { ++releases; });
            views[0] = handle<VkImageView>(90 + i);
            assert(selection.select(views, 0.5f, 2));
            assert(active.activate(selection, 2, [](const auto&) { return true; }));
        }
        retired.drain();
        assert(releases == 5 && !retired.size() && active.views == views);
        assert(recorded[0] == handle<VkImageView>(60) && recorded[4] == recorded[0]);
    }
    WeatherLighting weather{};
    assert(deferred.record_lighting(hud_frame, gbuffer, environment_light, weather_set, &weather));
    assert(bound_pipeline == handle<VkPipeline>(105) && weather_bind && weather_push);
    assert(!deferred.enable_forward_points(true));
    // A resolved descriptor cannot be used with the multisample shader.
    assert(deferred.initialize_forward_points(handle<VkShaderModule>(15), handle<VkShaderModule>(919), {}, true, error));
    assert(deferred.enable_forward_points(true));
    assert(deferred.record_lighting(hud_frame, gbuffer, environment_light, weather_set, &weather));
    assert(!hud_frame.forward_points_written && bound_pipeline == handle<VkPipeline>(105));
    assert(deferred.initialize_forward_points(handle<VkShaderModule>(15), handle<VkShaderModule>(919), {}, false, error));
    assert(deferred.enable_forward_points(true));
    assert(deferred.record_lighting(hud_frame, gbuffer, environment_light, weather_set, &weather));
    assert(points_bind && hud_frame.forward_points_written && bound_pipeline == handle<VkPipeline>(919));
    // No forward descriptor for this swapchain image. Keep the individual light draws.
    hud_frame.image_index = 1;
    assert(deferred.record_lighting(hud_frame, gbuffer, environment_light, weather_set, &weather));
    assert(!hud_frame.forward_points_written && bound_pipeline == handle<VkPipeline>(105));
    hud_frame.image_index = 0;
    deferred.enable_forward_points(false);
    assert(deferred.record_lighting(hud_frame, gbuffer, environment_light, weather_set, &weather));
    assert(!hud_frame.forward_points_written && bound_pipeline == handle<VkPipeline>(105));
    deferred.release_gbuffer(gbuffer);
    deferred.release_gbuffer(weather_set);
    deferred.release_gbuffer(material);
    deferred.release_storage_descriptor(pose);
    deferred.release_forward_sets();
    assert(material == VK_NULL_HANDLE && pose == VK_NULL_HANDLE && descriptor_frees == 6);
    assert(pipeline_destroys == 1); // replaced MSAA lighting variant
    const auto before_reload = pipeline_destroys;
    deferred.begin_game_pipeline_reload();
    assert(deferred.create_game_pipeline("vk\\level_opaque.vs", "vk\\level_opaque.ps", handle<VkShaderModule>(56),
                                         handle<VkShaderModule>(57), SurfaceMode::Opaque, false, error));
    deferred.abort_game_pipeline_reload();
    assert(deferred.has_game_pipeline("vk\\object_blended.vs", "vk\\object_blended.ps"));
    assert(pipeline_destroys == before_reload + 1);
    deferred.begin_game_pipeline_reload();
    assert(deferred.create_game_pipeline("vk\\level_opaque.vs", "vk\\level_opaque.ps", handle<VkShaderModule>(58),
                                         handle<VkShaderModule>(59), SurfaceMode::Opaque, false, error));
    deferred.commit_game_pipeline_reload();
    assert(deferred.has_game_pipeline("vk\\level_opaque.vs", "vk\\level_opaque.ps"));
    assert(!deferred.has_game_pipeline("vk\\object_blended.vs", "vk\\object_blended.ps"));
    assert(pipeline_destroys == before_reload + 4);
    assert(deferred.material(albedo, sampler, material, error));
    deferred.set_surface_parameters(material, expected_surface);
    assert(record_cached_level());
    assert(bound_pipeline == handle<VkPipeline>(110));
    const VkDescriptorSet released_material = material;
    deferred.release_gbuffer(material);
    material = released_material;
    assert(!record_cached_level());
    material = VK_NULL_HANDLE;
    assert(deferred.create_game_pipeline("vk\\object_cutout.vs", "vk\\object_cutout.ps", handle<VkShaderModule>(60),
                                         handle<VkShaderModule>(61), SurfaceMode::AlphaTest, false, error));
    assert(deferred.create_game_pipeline("vk\\object_double_sided.vs", "vk\\object_double_sided.ps",
                                         handle<VkShaderModule>(62), handle<VkShaderModule>(63), SurfaceMode::Opaque,
                                         false, error));
    for (unsigned weights = 1; weights <= 3; ++weights)
    {
        const auto vertex = "vk\\skinned_" + std::to_string(weights) + ".vs";
        assert(deferred.create_game_pipeline(
            vertex, "vk\\object_opaque.ps", handle<VkShaderModule>(64 + 2 * (weights - 1)),
            handle<VkShaderModule>(65 + 2 * (weights - 1)), SurfaceMode::Opaque, false, error, true));
        assert(deferred.has_game_pipeline(vertex, "vk\\object_opaque.ps"));
    }
    assert(deferred.create_game_pipeline("vk\\hud_skinned_4.vs", "vk\\object_blended.ps", handle<VkShaderModule>(70),
                                         handle<VkShaderModule>(71), SurfaceMode::Opaque, true, error, true));

    uint32_t module_creates = 0, module_destroys = 0, source_reads = 0;
    static uint32_t *creates;
    static uint32_t *destroys;
    creates = &module_creates;
    destroys = &module_destroys;
    GameShaderResources resources;
    deferred.set_game_pipeline_request(
        [&](const std::string &vs, const std::string &ps, SurfaceMode mode, bool hud, bool skinned,
            std::string &reason) { return resources.pipeline(deferred, vs, ps, mode, hud, skinned, reason); });
    ShaderModuleDispatch modules{
        +[](VkDevice, const VkShaderModuleCreateInfo *, const VkAllocationCallbacks *, VkShaderModule *out) {
            *out = handle<VkShaderModule>(72 + (*creates)++);
            return VK_SUCCESS;
        },
        +[](VkDevice, VkShaderModule, const VkAllocationCallbacks *) { ++*destroys; }};
    resources.configure(
        handle<VkDevice>(2), modules, [&](const std::string &name, xr_vector<uint8_t> &bytes, std::string &reason) {
            ++source_reads;
            if (name != "legacy\\deffer_base.vs.spv" && name != "legacy\\deffer_base.ps.spv" &&
                name != "legacy\\light_grid.cs.spv")
            {
                reason = "missing precompiled SPIR-V: " + name;
                return false;
            }
            const uint32_t code[]{
                0x07230203, 0x00010000, 0, 2, 0, 0x0005000f,
                name.find(".vs.") != std::string::npos ? 0u :
                    name.find(".cs.") != std::string::npos ? 5u : 4u,
                1,          0x6e69616d, 0};
            bytes.assign(reinterpret_cast<const uint8_t *>(code),
                         reinterpret_cast<const uint8_t *>(code) + sizeof(code));
            return true;
        });
    GameShaderResource *svs = nullptr;
    assert(resources.shader("legacy/deffer_base", GameShaderStage::Vertex, "main", 0, svs, error));
    assert(svs && svs->stage == GameShaderStage::Vertex && svs->module.handle() == handle<VkShaderModule>(72));
    const uint32_t reads_after_vertex = source_reads;
    assert(deferred.request_game_pipeline("legacy/deffer_base", "legacy/deffer_base.ps", SurfaceMode::Opaque, false,
                                          false, error));
    // Cached modules re-read effective shader bytes to reject stale overrides.
    assert(pipeline_count == 18 && module_creates == 2 && source_reads > reads_after_vertex);
    const uint32_t reads_after_pipeline_request = source_reads;
    assert(resources.pipeline(deferred, "legacy\\deffer_base.vs.spv", "legacy/deffer_base", SurfaceMode::Opaque, false,
                              false, error));
    assert(pipeline_count == 18 && module_creates == 2 && source_reads > reads_after_pipeline_request);
    assert(deferred.require_game_pipeline("legacy\\deffer_base.vs", "legacy\\deffer_base.ps", SurfaceMode::Opaque,
                                          false, false, error));
    assert(!deferred.request_game_pipeline("unknown", "legacy/deffer_base", SurfaceMode::Opaque, false, false, error) &&
           error.find("unknown.vs") != std::string::npos);
    assert(!resources.pipeline(deferred, "legacy/deffer_base.ps", "legacy/deffer_base", SurfaceMode::Opaque, false,
                               false, error) &&
           error.find("stage mismatch") != std::string::npos);
    assert(!resources.pipeline(deferred, "legacy/deffer_base", "legacy/deffer_base", SurfaceMode::AlphaTest, false,
                               false, error) &&
           error.find("incompatible") != std::string::npos);
    assert(!resources.shader("legacy/deffer_base", GameShaderStage::Vertex, "main", 1, svs, error));
    assert(!svs && error.find("no usable matching precompiled SPIR-V") != std::string::npos);
    assert(!resources.shader("../escape", GameShaderStage::Vertex, "main", 0, svs, error));
    GameShaderResource *compute = nullptr;
    GameShaderStage target_stage{};
    assert(GameShaderResources::stage_from_target("cs_6_0", target_stage) &&
        target_stage == GameShaderStage::Compute);
    assert(GameShaderResources::stage_from_target("gs_5_0", target_stage) &&
        target_stage == GameShaderStage::Geometry);
    assert(!GameShaderResources::stage_from_target("", target_stage));
    assert(!GameShaderResources::stage_from_target("invalid", target_stage));
    const uint32_t reads_before_compute = source_reads;
    assert(resources.shader("legacy/light_grid", GameShaderStage::Compute, "main", 0, compute, error));
    assert(compute && compute->stage == GameShaderStage::Compute && source_reads > reads_before_compute);
    assert(!resources.shader("legacy/light_grid.cs", GameShaderStage::Pixel, "main", 0, compute, error));
    assert(!compute && error.find("stage mismatch") != std::string::npos);
    for (const auto item : {std::pair{GameShaderStage::Hull, "legacy\\stage.hs"},
                            std::pair{GameShaderStage::Domain, "legacy\\stage.ds"},
                            std::pair{GameShaderStage::Geometry, "legacy\\stage.gs"}})
    {
        std::string canonical;
        assert(GameShaderResources::canonical_name("legacy/stage", item.first, canonical, error));
        assert(canonical == item.second);
    }
    assert(deferred.create_game_pipeline("vk\\level_laemb_base.vs", "vk\\level_laemb_multiply.ps",
                                         handle<VkShaderModule>(90), handle<VkShaderModule>(91), SurfaceMode::Opaque,
                                         false, error));
    assert(deferred.create_game_pipeline("vk\\level_detail_cutout.vs", "vk\\level_detail_cutout.ps",
                                         handle<VkShaderModule>(94), handle<VkShaderModule>(95), SurfaceMode::AlphaTest,
                                         false, error));
    assert(pipeline_count == 20);
    std::array<VkImageView, 7> views{};
    for (size_t i = 0; i < views.size(); ++i)
        views[i] = handle<VkImageView>(101 + i);
    VkDescriptorSet detail{};
    assert(deferred.terrain_material(views, sampler, detail, error));
    std::array<VkImageView, SurfaceMaterialTextureCount> surface_images{};
    std::copy(views.begin(), views.end(), surface_images.begin());
    for (size_t i = views.size(); i < surface_images.size(); ++i)
        surface_images[i] = handle<VkImageView>(201 + i - views.size());
    const auto updates_before_rebind = descriptor_updates;
    distinct_surface_images = true;
    for (int repeat = 0; repeat < 2; ++repeat)
        deferred.update_surface_material(detail, surface_images, sampler, handle<VkSampler>(52), handle<VkSampler>(53));
    assert(surface_bindings_checked && descriptor_updates == updates_before_rebind + 1);
    distinct_surface_images = false;
    expected_surface = {};
    assert(deferred.record_geometry(geometry_frame, handle<VkBuffer>(20), handle<VkBuffer>(21), 6, expected_mvp, detail,
                                    SurfaceMode::AlphaTest, 3, "vk\\level_detail_cutout.vs",
                                    "vk\\level_detail_cutout.ps", .4f, nullptr, 2.5f));
    assert(cutout_alpha_push && cutout_scale_push);
    assert(deferred.create_game_pipeline("vk\\level_detail_blended.vs", "vk\\level_detail_blended.ps",
                                         handle<VkShaderModule>(96), handle<VkShaderModule>(97),
                                         SurfaceMode::Transparent, false, error));
    assert(deferred.create_game_pipeline("vk\\level_detail_blended.vs", "vk\\level_detail_unlit_blended.ps",
                                         handle<VkShaderModule>(98), handle<VkShaderModule>(99),
                                         SurfaceMode::Transparent, false, error));
    assert(pipeline_count == 22);
    assert(deferred.forward_set(0, handle<VkBuffer>(24), error));
    assert(deferred.record_transparent(hud_frame, handle<VkBuffer>(20), handle<VkBuffer>(21), 6, expected_mvp, detail,
                                       3, "vk\\level_detail_blended.vs", "vk\\level_detail_blended.ps", nullptr, 0.f,
                                       nullptr, 1.75f));
    assert(deferred.record_transparent(hud_frame, handle<VkBuffer>(20), handle<VkBuffer>(21), 6, expected_mvp, detail,
                                       3, "vk\\level_detail_blended.vs", "vk\\level_detail_unlit_blended.ps", nullptr,
                                       0.f, nullptr, 1.75f));
    assert(forward_detail_scale_push);
    assert(deferred.create_game_pipeline("vk\\level_detail_cutout.vs", "vk\\level_detail_unlit_cutout.ps",
                                         handle<VkShaderModule>(100), handle<VkShaderModule>(101),
                                         SurfaceMode::AlphaTest, false, error));
    assert(pipeline_count == 23);
    assert(deferred.record_geometry(geometry_frame, handle<VkBuffer>(20), handle<VkBuffer>(21), 6, expected_mvp, detail,
                                    SurfaceMode::AlphaTest, 3, "vk\\level_detail_cutout.vs",
                                    "vk\\level_detail_unlit_cutout.ps", .4f, nullptr, 2.5f));
    assert(deferred.create_game_pipeline("vk\\object_environment.vs", "vk\\object_environment_opaque.ps",
                                         handle<VkShaderModule>(102), handle<VkShaderModule>(103), SurfaceMode::Opaque,
                                         false, error));
    assert(deferred.create_game_pipeline("vk\\skinned_2.vs", "vk\\skinned_environment_opaque.ps",
                                         handle<VkShaderModule>(104), handle<VkShaderModule>(105), SurfaceMode::Opaque,
                                         false, error, true));
    expected_first_index = 0;
    environment_camera_push = environment_surface_push = false;
    assert(deferred.record_geometry(geometry_frame, handle<VkBuffer>(20), handle<VkBuffer>(21), 6, expected_mvp, detail,
                                    SurfaceMode::Opaque, 0, "vk\\object_environment.vs",
                                    "vk\\object_environment_opaque.ps", 0.f, nullptr, 1.f,
                                    expected_environment_camera));
    assert(environment_camera_push && environment_surface_push);
    environment_camera_push = environment_surface_push = false;
    assert(deferred.storage_descriptor(handle<VkBuffer>(23), sizeof(float) * 32, pose, error));
    assert(deferred.record_skinned(geometry_frame, handle<VkBuffer>(20), handle<VkBuffer>(21), 6, expected_mvp, detail,
                                   pose, 1, SurfaceMode::Opaque, false, 0, "vk\\skinned_2.vs",
                                   "vk\\skinned_environment_opaque.ps", 0.f, nullptr, 1.f,
                                   expected_environment_camera));
    assert(environment_camera_push && environment_surface_push);
    for (unsigned blend = 0; blend < 3; ++blend)
    {
        const char *fragment = blend == 0   ? "vk\\world_set_additive.ps"
                               : blend == 1 ? "vk\\world_set_multiply.ps"
                                            : "vk\\world_set_multiply_2x.ps";
        assert(deferred.create_game_pipeline("vk\\level_opaque.vs", fragment, handle<VkShaderModule>(106),
                                             handle<VkShaderModule>(107 + blend), SurfaceMode::Transparent, false,
                                             error));
        assert(deferred.record_transparent(hud_frame, handle<VkBuffer>(20), handle<VkBuffer>(21), 6, expected_mvp,
                                           detail, 0, "vk\\level_opaque.vs", fragment));
    }
    for (unsigned blend = 0; blend < 4; ++blend)
    {
        const char *fragment = blend == 0   ? "vk\\world_set_set_2r.ps"
                               : blend == 1 ? "vk\\world_set_blend_2r.ps"
                               : blend == 2 ? "vk\\world_set_blend_4r.ps"
                                            : "vk\\world_set_blended.ps";
        assert(deferred.create_game_pipeline("vk\\level_opaque.vs", fragment, handle<VkShaderModule>(106),
                                             handle<VkShaderModule>(110 + blend), SurfaceMode::Transparent, false,
                                             error));
        world_alpha_push = false;
        assert(deferred.record_transparent(hud_frame, handle<VkBuffer>(20), handle<VkBuffer>(21), 6, expected_mvp,
                                           detail, 0, "vk\\level_opaque.vs", fragment, nullptr, .25f));
        assert(world_alpha_push);
    }
    assert(deferred.create_game_pipeline("vk\\level_opaque.vs", "vk\\world_set_set.ps", handle<VkShaderModule>(106),
                                         handle<VkShaderModule>(114), SurfaceMode::Transparent, false, error));
    assert(deferred.record_transparent(hud_frame, handle<VkBuffer>(20), handle<VkBuffer>(21), 6, expected_mvp, detail,
                                       0, "vk\\level_opaque.vs", "vk\\world_set_set.ps"));
    assert(deferred.create_game_pipeline("vk\\skinned_2.vs", "vk\\model_set_blended.ps", handle<VkShaderModule>(115),
                                         handle<VkShaderModule>(116), SurfaceMode::Transparent, false, error, true));
    world_alpha_push = false;
    assert(deferred.record_skinned(hud_frame, handle<VkBuffer>(20), handle<VkBuffer>(21), 6, expected_mvp, detail, pose, 1,
                                   SurfaceMode::Transparent, false, 0, "vk\\skinned_2.vs", "vk\\model_set_blended.ps",
                                   .25f));
    assert(world_alpha_push);
    const char *model_fragments[]{
        "set",    "blended",  "additive", "multiply", "multiply_2x", "alpha_add", "wallmark_multiply_2x",
        "set_2r", "blend_2r", "blend_4r"};
    for (unsigned mode = 0; mode < 10; ++mode)
    {
        const std::string fragment = std::string("vk\\model_set_") + model_fragments[mode] + ".ps";
        assert(deferred.create_game_pipeline("vk\\object_blended.vs", fragment, handle<VkShaderModule>(106),
                                             handle<VkShaderModule>(117 + mode), SurfaceMode::Transparent, false,
                                             error));
        assert(deferred.record_transparent(hud_frame, handle<VkBuffer>(20), handle<VkBuffer>(21), 6, expected_mvp,
                                           detail, 0, "vk\\object_blended.vs", fragment.c_str(), nullptr, .25f));
    }
    assert(deferred.create_game_pipeline("vk\\level_opaque.vs", "vk\\level_fog.ps", handle<VkShaderModule>(106),
                                         handle<VkShaderModule>(127), SurfaceMode::Transparent, false, error));
    world_alpha_push = false;
    assert(deferred.record_transparent(hud_frame, handle<VkBuffer>(20), handle<VkBuffer>(21), 6, expected_mvp, detail,
                                       0, "vk\\level_opaque.vs", "vk\\level_fog.ps", nullptr, .25f));
    assert(world_alpha_push);
    for (unsigned mode = 0; mode < 10; ++mode)
    {
        const std::string fragment = std::string("vk\\hud_model_set_") + model_fragments[mode] + ".ps";
        assert(deferred.create_game_pipeline("vk\\object_blended.vs", fragment, handle<VkShaderModule>(106),
                                             handle<VkShaderModule>(128 + mode), SurfaceMode::Opaque, true, error));
        expected_world_alpha_ref = mode == 7 ? 0.f : .25f;
        world_alpha_push = false;
        assert(deferred.record_hud(hud_frame, handle<VkBuffer>(20), handle<VkBuffer>(21), 6, expected_mvp, detail, 0,
                                   "vk\\object_blended.vs", fragment.c_str(), expected_world_alpha_ref));
        assert(world_alpha_push == (mode == 1 || mode == 5 || mode == 7 || mode == 8 || mode == 9));
    }
    for (unsigned mode = 0; mode < 10; ++mode)
    {
        const std::string fragment = std::string("vk\\hud_model_set_") + model_fragments[mode] + ".ps";
        assert(deferred.create_game_pipeline("vk\\hud_skinned_2.vs", fragment, handle<VkShaderModule>(115),
                                             handle<VkShaderModule>(138 + mode), SurfaceMode::Opaque, true, error,
                                             true));
        expected_world_alpha_ref = mode == 7 ? 0.f : .25f;
        world_alpha_push = false;
        assert(deferred.record_skinned(hud_frame, handle<VkBuffer>(20), handle<VkBuffer>(21), 6, expected_mvp, detail,
                                       pose, 1, SurfaceMode::Opaque, true, 0, "vk\\hud_skinned_2.vs", fragment.c_str(),
                                       expected_world_alpha_ref));
        assert(world_alpha_push == (mode == 1 || mode == 5 || mode == 7 || mode == 8 || mode == 9));
    }
    const char *screen_particle_fragments[]{"set", "blended", "additive", "multiply", "multiply_2x", "alpha_add"};
    for (unsigned mode = 0; mode < 6; ++mode)
    {
        const std::string fragment = std::string("vk\\hud_particle_screen_") + screen_particle_fragments[mode] + ".ps";
        assert(deferred.create_game_pipeline("vk\\particle_sprite.vs", fragment, handle<VkShaderModule>(106),
                                             handle<VkShaderModule>(148 + mode), SurfaceMode::Opaque, true, error));
        world_alpha_push = false;
        assert(deferred.record_hud(hud_frame, handle<VkBuffer>(20), handle<VkBuffer>(21), 6, expected_mvp, detail, 0,
                                   "vk\\particle_sprite.vs", fragment.c_str(), .25f));
        assert(world_alpha_push == (mode == 1 || mode == 5));
    }
    LevelPassGraph two_pass;
    assert(build_level_pass_graph({SurfaceMode::Opaque, true, false, false, true, true}, two_pass, error) &&
           two_pass.count == 2);
    assert(two_pass.passes[1].previous_color_pass == 0 && two_pass.passes[1].target == LevelPassTarget::GBuffer &&
           two_pass.passes[1].textures == BaseRole);
    assert(deferred.create_game_pipeline(two_pass.passes[0].vertex, two_pass.passes[0].fragment,
                                         handle<VkShaderModule>(200), handle<VkShaderModule>(201), SurfaceMode::Opaque,
                                         false, error));
    const auto prior_draws = draw_count;
    for (uint8_t step = 0; step < two_pass.count; ++step)
        assert(deferred.record_geometry(geometry_frame, handle<VkBuffer>(20), handle<VkBuffer>(21), 6, expected_mvp,
                                        detail, SurfaceMode::Opaque, 0, two_pass.passes[step].vertex.c_str(),
                                        two_pass.passes[step].fragment.c_str(), 0.f, nullptr, 1.f,
                                        step == 0 ? expected_environment_camera : nullptr));
    assert(draw_count == prior_draws + 2 && bound_pipeline == handle<VkPipeline>(118));
    assert(deferred.create_game_pipeline("vk\\particle_sprite.vs", "vk\\particle_world_deferred.ps",
                                         handle<VkShaderModule>(106), handle<VkShaderModule>(202),
                                         SurfaceMode::AlphaTest, false, error));
    assert(!deferred.record_transparent(hud_frame, handle<VkBuffer>(20), handle<VkBuffer>(21), 6, expected_mvp, detail,
                                        0, "vk\\particle_sprite.vs", "vk\\particle_world_deferred.ps"));
    expected_world_alpha_ref = 200.f / 255.f;
    assert(deferred.record_geometry(geometry_frame, handle<VkBuffer>(20), handle<VkBuffer>(21), 6, expected_mvp, detail,
                                    SurfaceMode::AlphaTest, 0, "vk\\particle_sprite.vs", "vk\\particle_world_deferred.ps",
                                    200.f / 255.f));
    assert(draw_count == prior_draws + 3);
    DeferredPass::GamePipelineStages detail_stages;
    detail_stages.vertex_locations = ~((1u << 11) | (1u << 12));
    assert(deferred.create_game_pipeline("vk\\level_detail_instanced.vs", "vk\\level_detail_unlit_blended.ps",
        handle<VkShaderModule>(204), handle<VkShaderModule>(203), SurfaceMode::Transparent, false, error, false,
        detail_stages));
    instanced_detail_probe = true;
    expected_detail_wind = {{.1f, .2f, .3f, .4f}, .7f};
    deferred.set_detail_wind(expected_detail_wind);
    const auto record_detail = [&](VkBuffer instances, VkDeviceSize offset, const char* vertex = "vk\\level_detail_instanced.vs") {
        return deferred.record_transparent(hud_frame, handle<VkBuffer>(20), handle<VkBuffer>(21), 6,
            expected_mvp, detail, 0, vertex, "vk\\level_detail_unlit_blended.ps", nullptr, 0.f, nullptr,
            1.75f, 0, nullptr, 0, instances, offset);
    };
    assert(!record_detail(VK_NULL_HANDLE, 0));
    assert(!record_detail(handle<VkBuffer>(25), 1));
    assert(!record_detail(handle<VkBuffer>(25), 0, "vk\\level_detail_blended.vs"));
    assert(detail_instance_binds == 0 && detail_instance_draws == 0);
    assert(!record_detail(handle<VkBuffer>(25), (VkDeviceSize(UINT32_MAX) + 1) * sizeof(DetailInstance)));
    {
        const auto batch = deferred.geometry_batch();
        for (const VkDeviceSize offset : {VkDeviceSize(2 * sizeof(DetailInstance)), VkDeviceSize(0)})
        {
            expected_instance_offset = offset;
            assert(record_detail(handle<VkBuffer>(25), offset));
        }
    }
    assert(detail_instance_binds == 1 && detail_instance_draws == 2);
    instanced_detail_probe = false;
    DeferredPass::GamePipelineStages optional;
    optional.hull = handle<VkShaderModule>(211);
    optional.domain = handle<VkShaderModule>(212);
    optional.geometry = handle<VkShaderModule>(213);
    optional.hull_name = "vk\\optional.hs";
    optional.domain_name = "vk\\optional.ds";
    optional.geometry_name = "vk\\optional.gs";
    optional_stage_count = 5;
    assert(deferred.create_game_pipeline("vk\\optional.vs", "vk\\optional.ps",
        handle<VkShaderModule>(210), handle<VkShaderModule>(214), SurfaceMode::Opaque,
        false, error, false, optional));
    assert(!deferred.create_game_pipeline("vk\\optional.vs", "vk\\optional.ps",
        handle<VkShaderModule>(210), handle<VkShaderModule>(214), SurfaceMode::Opaque,
        false, error));
    optional.hull = optional.domain = VK_NULL_HANDLE;
    optional.hull_name.clear();
    optional.domain_name.clear();
    optional_stage_count = 3;
    assert(deferred.create_game_pipeline("vk\\geometry_only.vs", "vk\\geometry_only.ps",
        handle<VkShaderModule>(210), handle<VkShaderModule>(214), SurfaceMode::Opaque,
        false, error, false, optional));
    optional_stage_count = 0;
    deferred.release_storage_descriptor(pose);
    deferred.release_gbuffer(detail);
    deferred.release_forward_sets();
    const auto records_layout = deferred.storage_layout();
    assert(records_layout == handle<VkDescriptorSetLayout>(39));
    std::array<VkShaderModule, 16> level_modules{};
    for (size_t i = 0; i < level_modules.size(); ++i)
        level_modules[i] = handle<VkShaderModule>(702 + i);
    const auto prepare_level = [&](uintptr_t textures, uint32_t images) {
        return deferred.initialize_level_bindless(handle<VkDescriptorSetLayout>(textures), records_layout,
            handle<VkShaderModule>(701), level_modules, error, UINT32_MAX, images, 8);
    };
    assert(prepare_level(651, 128) && prepare_level(652, 128) && level_creates == 16);
    assert(!deferred.initialize_direct_level(handle<VkDescriptorSetLayout>(651), level_modules, error));
    assert(!prepare_level(653, 64));
    assert(!deferred.level_bindless_ready(records_layout, 128, 4));
    std::swap(level_modules[0], level_modules[1]);
    assert(!prepare_level(651, 128));
    std::swap(level_modules[0], level_modules[1]);
    expected_samples = VK_SAMPLE_COUNT_2_BIT;
    const auto rebuild = [&] {
        return deferred.rebuild_scene_pipelines(handle<VkRenderPass>(10), handle<VkRenderPass>(11), expected_samples,
            handle<VkShaderModule>(12), handle<VkShaderModule>(13), handle<VkShaderModule>(14),
            handle<VkShaderModule>(18), handle<VkShaderModule>(15), handle<VkShaderModule>(16),
            handle<VkShaderModule>(17), {}, {}, {}, {}, {}, error);
    };
    const auto destroyed_before_rebuild = pipeline_destroys;
    fail_scene_alpha_pipeline = true;
    assert(!rebuild() && pipeline_destroys == destroyed_before_rebuild + 1);
    fail_scene_alpha_pipeline = false;
    assert(deferred.level_bindless_ready(records_layout, 128, 8));
    assert(rebuild() && pipeline_destroys == destroyed_before_rebuild + 7 + 16 + 1);
    assert(!deferred.enable_forward_points(true));
    assert(!deferred.level_bindless_ready(records_layout, 128, 8));
    assert(deferred.initialize_level_bindless(handle<VkDescriptorSetLayout>(653), records_layout,
        handle<VkShaderModule>(701), level_modules, error, UINT32_MAX, 64, 8, handle<VkShaderModule>(718),
        (1u << 11) | 1u));
    assert(level_creates == 32 && wind_creates == 8);
    assert(!prepare_level(653, 64));
    const auto before_wind_release = pipeline_destroys;
    deferred.release_level_bindless();
    assert(pipeline_destroys == before_wind_release + 24);
    const uint32_t reads_before_msaa_pipeline_rebuild = source_reads;
    assert(resources.rebuild_pipelines(deferred, error));
    assert(source_reads == reads_before_msaa_pipeline_rebuild);
    assert(deferred.require_game_pipeline("legacy\\deffer_base.vs", "legacy\\deffer_base.ps",
        SurfaceMode::Opaque, false, false, error));
    resources.clear();
    assert(module_destroys == 3 && resources.size() == 0);
    resources.destroy();

    {
        const auto pass = handle<VkRenderPass>(901);
        DeferredPass::InputLightingResources inputs{};
        inputs.views.fill(handle<VkImageView>(50));
        inputs.uniform = {handle<VkBuffer>(52), 0, sizeof(SunShadowUniform)};
        inputs.rain = {handle<VkSampler>(53), handle<VkImageView>(54), VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
        const auto prepare = [&](unsigned module) {
            return deferred.prepare_input_lighting(pass, next_input, handle<VkShaderModule>(15),
                handle<VkShaderModule>(902), handle<VkShaderModule>(module), {inputs, inputs}, error);
        };
        assert(!prepare(903));
        expected_samples = VK_SAMPLE_COUNT_1_BIT;
        assert(rebuild());
        assert(prepare_level(651, 128) && level_creates == 48);
        assert(!deferred.needs_direct_level());
        assert(!deferred.initialize_direct_level(handle<VkDescriptorSetLayout>(651), level_modules, error));
        assert(level_creates == 48);
        const auto before_level_release = pipeline_destroys;
        deferred.release_level_bindless();
        assert(pipeline_destroys == before_level_release + 16);
        auto depth_modules = level_modules;
        for (size_t i = 0; i < depth_modules.size(); ++i)
            if (!DeferredPass::level_bindless_variants[i].alpha_test)
                depth_modules[i] = VK_NULL_HANDLE;
        assert(deferred.initialize_level_bindless(handle<VkDescriptorSetLayout>(651), records_layout,
            handle<VkShaderModule>(701), depth_modules, error, UINT32_MAX, 128, 8, VK_NULL_HANDLE, 0, true));
        assert(deferred.level_bindless_ready(records_layout, 128, 8, true));
        assert(!deferred.level_bindless_ready(records_layout, 128, 8));
        assert(deferred.needs_direct_level());
        assert(deferred.initialize_direct_level(handle<VkDescriptorSetLayout>(651), level_modules, error));
        assert(deferred.initialize_direct_level(handle<VkDescriptorSetLayout>(651), level_modules, error));
        assert(level_creates == 80 && !deferred.needs_direct_level());
        deferred.release_level_bindless();
        assert(pipeline_destroys == before_level_release + 48);
        deferred.set_forward_only(true);
        deferred.begin_game_pipeline_reload();
        DeferredPass::GamePipelineStages stages;
        assert(deferred.create_game_pipeline("vk\\object.vs", "vk\\object_opaque.ps",
            handle<VkShaderModule>(720), handle<VkShaderModule>(722), SurfaceMode::Opaque, false, error, false, stages));
        stages.depth_fragment = handle<VkShaderModule>(721);
        assert(deferred.create_game_pipeline("vk\\skin.vs", "vk\\skinned_cutout.ps",
            handle<VkShaderModule>(720), handle<VkShaderModule>(722), SurfaceMode::AlphaTest, false, error, true, stages));
        deferred.abort_game_pipeline_reload();
        deferred.set_forward_only(false);
        assert(pipeline_destroys == before_level_release + 52);
        const auto before = pipeline_destroys;
        assert(!prepare(904) && pipeline_destroys == before + 1);
        assert(!deferred.input_lighting_ready(pass, 0));
        assert(prepare(903) && !deferred.input_lighting_ready(pass, 2));
        auto frame = hud_frame;
        frame.render_pass = pass;
        frame.image_index = 1;
        assert(deferred.prepare_input_geometry(handle<VkShaderModule>(12), handle<VkShaderModule>(13),
            handle<VkShaderModule>(14), error));
        assert(!deferred.input_geometry_ready(pass, 1));
        const auto replay = [&](unsigned fragment) {
            deferred.begin_game_pipeline_reload();
            assert(deferred.create_game_pipeline("vk\\level_opaque.vs", "vk\\level_opaque.ps",
                handle<VkShaderModule>(12), handle<VkShaderModule>(fragment), SurfaceMode::Opaque, false, error));
            deferred.commit_game_pipeline_reload();
        };
        replay(914);
        assert(!deferred.input_geometry_ready(pass, 1));
        assert(deferred.require_game_pipeline("vk\\level_opaque.vs", "vk\\level_opaque.ps",
            SurfaceMode::Opaque, false, false, error));
        replay(913);
        assert(deferred.input_geometry_ready(pass, 1) && !deferred.input_geometry_ready(pass, 2));
        VkDescriptorSet input_material{};
        assert(deferred.material(albedo, sampler, input_material, error));
        deferred.set_surface_parameters(input_material, expected_surface);
        assert(deferred.record_geometry(frame, handle<VkBuffer>(20), handle<VkBuffer>(21), 6, expected_mvp,
            input_material, SurfaceMode::Opaque, 0, nullptr, nullptr));
        assert(bound_pipeline == handle<VkPipeline>(1013));
        assert(deferred.record_geometry(frame, handle<VkBuffer>(20), handle<VkBuffer>(21), 6, expected_mvp,
            input_material, SurfaceMode::Opaque, 0, "vk\\level_opaque.vs", "vk\\level_opaque.ps"));
        assert(bound_pipeline == handle<VkPipeline>(1913));
        deferred.release_gbuffer(input_material);
        assert(!deferred.record_input_lighting(frame, environment_light, {}, &weather));
        assert(deferred.record_input_lighting(frame, environment_light, {}, nullptr));
        assert(bound_pipeline == handle<VkPipeline>(902));
        weather_bind = weather_push = false;
        assert(deferred.record_input_lighting(frame, environment_light, handle<VkDescriptorSet>(910), &weather));
        assert(bound_pipeline == handle<VkPipeline>(903) && input_transitions == 2 && weather_bind && weather_push);
        expected_samples = VK_SAMPLE_COUNT_2_BIT;
        assert(rebuild() && !deferred.input_lighting_ready(pass, 1));
    }

    deferred.set_forward_only(true);
    const auto before_sky = pipeline_count;
    assert(rebuild() && pipeline_count == before_sky + 3); // transparency, HUD, sky
    sky_test = true;
    weather_bind = weather_push = false;
    assert(deferred.record_lighting(hud_frame, {}, environment_light, handle<VkDescriptorSet>(910), &weather));
    assert(weather_bind && weather_push);
    sky_test = false;

    // A dedicated primary depth format requires compatible auxiliary pipelines.
    // Recreated render passes retain the same choice for subsequent frames.
    const auto sun_pass = handle<VkRenderPass>(200);
    const auto rain_pass = handle<VkRenderPass>(201);
    auto shadow_dispatch = pass_dispatch;
    shadow_dispatch.gbuffer_samples = expected_samples;
    DeferredPass shadows;
    assert(shadows.initialize(handle<VkDevice>(2), handle<VkRenderPass>(10), handle<VkRenderPass>(11),
        handle<VkShaderModule>(12), handle<VkShaderModule>(13), handle<VkShaderModule>(14),
        handle<VkShaderModule>(18), handle<VkShaderModule>(15), handle<VkShaderModule>(16),
        handle<VkShaderModule>(17), shadow_dispatch, error, sun_pass,
        handle<VkShaderModule>(215), handle<VkShaderModule>(216), handle<VkShaderModule>(217),
        {}, {}, {}, handle<VkShaderModule>(218), {}, {}, {}, rain_pass));
    assert(shadow_pipeline_passes.size() == 12);
    const auto recreated_sun = handle<VkRenderPass>(202);
    const auto recreated_rain = handle<VkRenderPass>(203);
    shadows.rebind_compatible_render_passes(geometry_frame.render_pass, handle<VkRenderPass>(11),
        recreated_sun, {}, {}, recreated_rain);
    const auto spot_pass = handle<VkRenderPass>(204);
    shadows.set_local_shadow_graph_pass(spot_pass);
    assert(shadows.is_rain_shadow_pass(recreated_rain));
    assert(!shadows.is_rain_shadow_pass(recreated_sun));
    assert(!shadows.is_rain_shadow_pass(spot_pass));
    assert(!shadows.is_rain_shadow_pass(rain_pass));
    assert(!shadows.is_rain_shadow_pass(VK_NULL_HANDLE));
    for (const auto [frame_pass, pipeline_pass] : {std::pair{recreated_sun, sun_pass},
            std::pair{recreated_rain, rain_pass}, std::pair{spot_pass, rain_pass}})
    {
        auto shadow_frame = geometry_frame;
        shadow_frame.render_pass = frame_pass;
        assert(shadows.record_sun_shadow(shadow_frame, handle<VkBuffer>(20), handle<VkBuffer>(21),
            6, expected_mvp, {}, false, expected_first_index, 0.f, expected_vertex_base));
        assert(shadow_pipeline_passes.at(bound_pipeline) == pipeline_pass);
    }
}
