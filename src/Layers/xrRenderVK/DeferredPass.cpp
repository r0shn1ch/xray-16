#include "xrEngine/stdafx.h"
#include "DeferredPass.h"
#include "GBufferInput.h"
#include "TextureUpload.h"
#include "ClusterVisibility.h"
#include "VertexInputLocations.h"
#include "BindlessTextureTable.h"
#include "GraphicsShaderStages.h"
#include "SunShadowTargets.h"
#include "WaterTargets.h"
#include "ShaderMaterialLibrary.h"
#include "ModelGeometry.h"
#include "ModelPoseConstants.h"
#include "GeometryDepth.h"
#include "DetailInstance.h"
#include "VulkanSettings.h"
#include "xrEngine/device.h"
#if defined(XR_PLATFORM_ANDROID)
#include "xrEngine/x_ray.h"
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <string_view>

namespace xray::render::vulkan
{
namespace
{
enum class PipelineFlag : uint32_t
{
    None = 0,
    Geometry = 1u << 0,
    GBuffer = 1u << 1,
    Transparent = 1u << 2,
    Hud = 1u << 3,
    Skinned = 1u << 4,
    Shadow = 1u << 5,
    Additive = 1u << 6,
    AlphaAdditive = 1u << 7,
    Multiply = 1u << 8,
    Multiply2x = 1u << 9,
    ParticleSet = 1u << 10,
    WaterDepthWrite = 1u << 11,
    Wallmark = 1u << 12,
    LegacyMultiply = 1u << 13,
    ReplaceNoDepth = 1u << 14,
    HudSetNoDepthWrite = 1u << 15,
    Cutout = 1u << 16,
    Instanced = 1u << 17,
    ParticleSprite = 1u << 18,
    Rain = 1u << 19,
    Reflection = 1u << 20,
    HudShadow = 1u << 21,
};
constexpr PipelineFlag operator|(PipelineFlag a, PipelineFlag b)
{
    return PipelineFlag(uint32_t(a) | uint32_t(b));
}
constexpr bool has(PipelineFlag value, PipelineFlag flag)
{
    return (uint32_t(value) & uint32_t(flag)) != 0;
}

bool instanced_game_vertex(std::string_view name)
{
    return name == "vk\\level_detail_instanced.vs" || name == "vk\\level_detail_interaction.vs";
}

bool make_pipeline(VkDevice device, VkRenderPass pass, VkPipelineLayout layout, VkShaderModule vertex,
                   VkShaderModule fragment, PipelineFlag options, const ScenePassDispatch &vk, VkPipeline &pipeline,
                    std::string &error, const char *label,
                    uint32_t vertex_locations = vertex_inputs::GBuffer,
                    const DeferredPass::GamePipelineStages &game_stages = {}, uint32_t subpass = 0)
{
    const bool geometry_input = has(options, PipelineFlag::Geometry);
    const bool gbuffer = has(options, PipelineFlag::GBuffer);
    const bool transparent = has(options, PipelineFlag::Transparent);
    const bool hud = has(options, PipelineFlag::Hud);
    const bool skinned = has(options, PipelineFlag::Skinned);
    const bool shadow = has(options, PipelineFlag::Shadow);
    const bool reflection = has(options, PipelineFlag::Reflection);
    const bool additive = has(options, PipelineFlag::Additive);
    const bool alpha_additive = has(options, PipelineFlag::AlphaAdditive);
    const bool multiply = has(options, PipelineFlag::Multiply);
    const bool multiply_2x = has(options, PipelineFlag::Multiply2x);
    const bool particle_set = has(options, PipelineFlag::ParticleSet);
    const bool water_depth_write = has(options, PipelineFlag::WaterDepthWrite);
    const bool wallmark = has(options, PipelineFlag::Wallmark);
    const bool legacy_multiply = has(options, PipelineFlag::LegacyMultiply);
    const bool replace_no_depth = has(options, PipelineFlag::ReplaceNoDepth);
    const bool hud_set_no_depth_write = has(options, PipelineFlag::HudSetNoDepthWrite);
    const bool cutout = has(options, PipelineFlag::Cutout);

    GraphicsShaderStages shader_stages;
    if (!build_graphics_shader_stages({vertex, game_stages.hull, game_stages.domain,
            game_stages.geometry, fragment}, shader_stages, error))
        return false;
    for (uint32_t index = 0; index < shader_stages.count; ++index)
    {
        VkPipelineShaderStageCreateInfo& stage = shader_stages.stages[index];
        switch (stage.stage)
        {
        case VK_SHADER_STAGE_VERTEX_BIT: stage.pSpecializationInfo = game_stages.vertex_specialization; break;
        case VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT: stage.pSpecializationInfo = game_stages.hull_specialization; break;
        case VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT: stage.pSpecializationInfo = game_stages.domain_specialization; break;
        case VK_SHADER_STAGE_GEOMETRY_BIT: stage.pSpecializationInfo = game_stages.geometry_specialization; break;
        case VK_SHADER_STAGE_FRAGMENT_BIT: stage.pSpecializationInfo = game_stages.fragment_specialization; break;
        default: break;
        }
    }
    const bool particle_sprite = has(options, PipelineFlag::ParticleSprite);
    const VkVertexInputBindingDescription binding{
        0, static_cast<uint32_t>(skinned ? sizeof(ModelVertex) :
            particle_sprite ? sizeof(ParticleSpriteVertex) : sizeof(LevelVertex)), VK_VERTEX_INPUT_RATE_VERTEX};
    const VkVertexInputAttributeDescription attributes[]{
        {0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0},
        {1, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(LevelVertex, normal)},
        {2, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(LevelVertex, uv)},
        {3, 0, VK_FORMAT_R16G16B16A16_UINT, offsetof(ModelVertex, bones)},
        {4, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(ModelVertex, weights)},
        {5, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(LevelVertex, lightmap_uv)},
        {6, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(LevelVertex, baked)}};
    const VkVertexInputAttributeDescription skinned_attributes[]{
        attributes[0],
        attributes[1],
        attributes[2],
        attributes[3],
        attributes[4],
        {7, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(ModelVertex, tangent)},
        {8, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(ModelVertex, bitangent)}};
    const VkVertexInputAttributeDescription static_attributes[]{
        attributes[0],
        attributes[1],
        attributes[2],
        attributes[5],
        attributes[6],
        {7, 0, VK_FORMAT_R8G8B8A8_SNORM, offsetof(LevelVertex, tangent)},
        {8, 0, VK_FORMAT_R8G8B8A8_SNORM, offsetof(LevelVertex, bitangent)},
        {11, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(LevelVertex, lightmap_uv)}};
    const VkVertexInputAttributeDescription particle_attributes[]{
        {0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(ParticleSpriteVertex, position)},
        {1, 0, VK_FORMAT_R8G8B8A8_SNORM, offsetof(ParticleSpriteVertex, normal)},
        {2, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(ParticleSpriteVertex, uv)},
        {5, 0, VK_FORMAT_R8G8B8A8_UNORM, offsetof(ParticleSpriteVertex, zero)},
        {6, 0, VK_FORMAT_R8G8B8A8_UNORM, offsetof(ParticleSpriteVertex, baked)},
        {7, 0, VK_FORMAT_R8G8B8A8_SNORM, offsetof(ParticleSpriteVertex, zero)},
        {8, 0, VK_FORMAT_R8G8B8A8_SNORM, offsetof(ParticleSpriteVertex, zero)},
        {11, 0, VK_FORMAT_R8G8B8A8_UNORM, offsetof(ParticleSpriteVertex, zero)}};
    const bool rain = has(options, PipelineFlag::Rain);
    const VkVertexInputBindingDescription rain_bindings[]{
        {0, sizeof(RainVertex), VK_VERTEX_INPUT_RATE_VERTEX},
        {1, sizeof(RainVertexAttributes), VK_VERTEX_INPUT_RATE_INSTANCE},
        {2, sizeof(RainTexcoord), VK_VERTEX_INPUT_RATE_VERTEX}};
    const VkVertexInputAttributeDescription rain_attributes[]{
        {0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(RainVertex, position)},
        {1, 1, VK_FORMAT_R8G8B8A8_SNORM, offsetof(RainVertexAttributes, normal)},
        {2, 2, VK_FORMAT_R32G32_SFLOAT, 0},
        {5, 1, VK_FORMAT_R8G8B8A8_UNORM, offsetof(RainVertexAttributes, zero)},
        {6, 1, VK_FORMAT_R8G8B8A8_UNORM, offsetof(RainVertexAttributes, baked)},
        {7, 1, VK_FORMAT_R8G8B8A8_SNORM, offsetof(RainVertexAttributes, zero)},
        {8, 1, VK_FORMAT_R8G8B8A8_SNORM, offsetof(RainVertexAttributes, zero)},
        {11, 1, VK_FORMAT_R8G8B8A8_UNORM, offsetof(RainVertexAttributes, zero)}};
    const bool instanced = has(options, PipelineFlag::Instanced);
    const VkVertexInputBindingDescription instance_bindings[]{
        binding, {1, sizeof(DetailInstance), VK_VERTEX_INPUT_RATE_INSTANCE}};
    const VkVertexInputAttributeDescription instance_attributes[]{
        static_attributes[0],
        static_attributes[1],
        static_attributes[2],
        static_attributes[3],
        static_attributes[4],
        static_attributes[5],
        static_attributes[6],
        static_attributes[7],
        {9, 1, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(DetailInstance, position_scale)},
        {10, 1, VK_FORMAT_R32G32_SFLOAT, offsetof(DetailInstance, rotation)},
        {12, 1, VK_FORMAT_R32G32_SFLOAT, offsetof(DetailInstance, interaction)},
        {13, 1, VK_FORMAT_R32_SFLOAT, offsetof(DetailInstance, hemisphere)}};
    VkPipelineVertexInputStateCreateInfo inputs{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    inputs.vertexBindingDescriptionCount = geometry_input ? (rain ? std::size(rain_bindings) : instanced ? 2 : 1) : 0;
    inputs.pVertexBindingDescriptions = geometry_input ? (instanced ? instance_bindings :
        rain ? rain_bindings : &binding) : nullptr;
    inputs.vertexAttributeDescriptionCount = geometry_input ? (instanced ? 12 : skinned ? 7 : 8) : 0;
    inputs.pVertexAttributeDescriptions = geometry_input ? (instanced ? instance_attributes
        : rain ? rain_attributes : skinned ? skinned_attributes :
        particle_sprite ? particle_attributes : static_attributes) : nullptr;
    // Filter only the pipeline description. Vertex buffers, binding strides
    // and offsets (including bones, wind and instance data) stay unchanged.
    VkVertexInputAttributeDescription used_attributes[std::size(instance_attributes)];
    if (geometry_input && vertex_locations != UINT32_MAX)
    {
        uint32_t count = 0;
        for (uint32_t i = 0; i < inputs.vertexAttributeDescriptionCount; ++i)
        {
            const auto& attribute = inputs.pVertexAttributeDescriptions[i];
            if (attribute.location >= 32 || (vertex_locations & vertex_inputs::location(attribute.location)))
                used_attributes[count++] = attribute;
        }
        inputs.pVertexAttributeDescriptions = used_attributes;
        inputs.vertexAttributeDescriptionCount = count;
    }
    VkPipelineInputAssemblyStateCreateInfo assembly{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    assembly.topology = shader_stages.tessellation ? VK_PRIMITIVE_TOPOLOGY_PATCH_LIST :
        VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineTessellationStateCreateInfo tessellation{VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO};
    tessellation.patchControlPoints = 3;
    VkPipelineViewportStateCreateInfo viewport{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    viewport.viewportCount = viewport.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo raster{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    raster.polygonMode = VK_POLYGON_MODE_FILL;
    raster.cullMode = VK_CULL_MODE_NONE;
    raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    raster.lineWidth = 1.0f;
    // Depth precision on shallow terrain slopes otherwise produces long,
    // repeating self-shadow bands. Apply bias while writing shadow depth,
    // in addition to the small receiver bias used by the lighting shader.
    const auto bias = geometry_depth_bias(shadow, wallmark, transparent && geometry_input && !water_depth_write);
    raster.depthBiasEnable = bias.enabled;
    raster.depthBiasConstantFactor = bias.constant;
    raster.depthBiasSlopeFactor = bias.slope;
    VkPipelineMultisampleStateCreateInfo multi{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    multi.rasterizationSamples = shadow || reflection ? VK_SAMPLE_COUNT_1_BIT : vk.gbuffer_samples;
    VkPipelineDepthStencilStateCreateInfo depth{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    // The present pass has its own cleared depth attachment. HUD geometry
    // draws after world lighting, so depth testing here orders HUD surfaces
    // against one another without occluding the HUD with world geometry.
    depth.depthTestEnable =
        (gbuffer || hud || transparent || shadow || reflection) &&
            (!additive && !alpha_additive || transparent || hud) ? VK_TRUE
                                                                                                          : VK_FALSE;
    depth.depthWriteEnable = !legacy_multiply && ((gbuffer && !transparent) || (hud && !hud_set_no_depth_write) ||
                                                  shadow || reflection || particle_set || water_depth_write)
                                 ? VK_TRUE
                                 : VK_FALSE;
    // Decal polygons lie on top of the level surface. Strict LESS rejects
    // coplanar pixels and makes papers/wallmarks blink as the view moves.
    // R_Backend uses LESSEQUAL for ordinary geometry, including alpha decals.
    // Equality must survive the forward pass that loads the floor's depth.
    depth.depthCompareOp = has(options, PipelineFlag::HudShadow) ?
        VK_COMPARE_OP_EQUAL : geometry_depth_compare(shadow);
    VkPipelineColorBlendAttachmentState attachments[3]{};
    for (auto &attachment : attachments)
    {
        attachment.colorWriteMask =
            VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        attachment.blendEnable = transparent || hud ? VK_TRUE : VK_FALSE;
        attachment.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
        attachment.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        attachment.colorBlendOp = VK_BLEND_OP_ADD;
        attachment.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        attachment.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        attachment.alphaBlendOp = VK_BLEND_OP_ADD;
        if (additive)
        {
            attachment.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT;
            attachment.blendEnable = VK_TRUE;
            attachment.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
            attachment.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
        }
        if (alpha_additive)
        {
            attachment.blendEnable = VK_TRUE;
            attachment.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
            attachment.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
        }
        if (multiply || multiply_2x)
        {
            attachment.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT;
            attachment.blendEnable = VK_TRUE;
            attachment.srcColorBlendFactor = VK_BLEND_FACTOR_DST_COLOR;
            attachment.dstColorBlendFactor = multiply_2x ? VK_BLEND_FACTOR_SRC_COLOR : VK_BLEND_FACTOR_ZERO;
        }
        if (particle_set || replace_no_depth)
            attachment.blendEnable = VK_FALSE;
    }
    if (legacy_multiply)
    {
        attachments[0].blendEnable = VK_TRUE;
        attachments[0].colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT;
        attachments[0].srcColorBlendFactor = VK_BLEND_FACTOR_DST_COLOR;
        attachments[0].dstColorBlendFactor = VK_BLEND_FACTOR_SRC_COLOR;
        attachments[1] = attachments[0];
        if (vk.independent_blend)
        {
            attachments[1].colorWriteMask = 0;
            attachments[1].blendEnable = VK_FALSE;
        }
        attachments[2] = attachments[1];
    }
    VkPipelineColorBlendStateCreateInfo blend{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    blend.attachmentCount = shadow ? 0 : gbuffer ? 3 : 1;
    blend.pAttachments = attachments;
    const VkDynamicState states[]{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dynamic.dynamicStateCount = 2;
    dynamic.pDynamicStates = states;
    VkGraphicsPipelineCreateInfo info{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    info.stageCount = shader_stages.count;
    info.pStages = shader_stages.stages.data();
    info.pVertexInputState = &inputs;
    info.pInputAssemblyState = &assembly;
    info.pTessellationState = shader_stages.tessellation ? &tessellation : nullptr;
    info.pViewportState = &viewport;
    info.pRasterizationState = &raster;
    info.pMultisampleState = &multi;
    info.pDepthStencilState = &depth;
    info.pColorBlendState = &blend;
    info.pDynamicState = &dynamic;
    info.layout = layout;
    info.renderPass = pass;
    info.subpass = subpass;
#if defined(XR_PLATFORM_ANDROID)
    char context[160];
    std::snprintf(context, sizeof(context), "vulkan pipeline: %s", label ? label : "unknown");
    android_set_load_context(context);
#endif
    const VkResult result = vk.create_graphics_pipelines(device, vk.pipeline_cache, 1, &info, nullptr, &pipeline);
#if defined(XR_PLATFORM_ANDROID)
    android_set_load_context("vulkan pipeline: created");
#endif
    if (result != VK_SUCCESS)
    {
        error = std::string("vkCreateGraphicsPipelines(") + label +
                ") failed: VkResult=" + std::to_string(static_cast<int>(result));
        return false;
    }
    return true;
}

void viewport_scissor(const FrameRecordingContext &frame, const ScenePassDispatch &vk)
{
    const VkViewport viewport{float(frame.viewport_offset.x), float(frame.viewport_offset.y),
        float(frame.extent.width), float(frame.extent.height), 0, 1};
    const VkRect2D scissor{frame.viewport_offset, frame.extent};
    vk.cmd_set_viewport(frame.command_buffer, 0, 1, &viewport);
    vk.cmd_set_scissor(frame.command_buffer, 0, 1, &scissor);
}
} // namespace

const std::array<DeferredPass::LevelBindlessVariant, 16> DeferredPass::level_bindless_variants{{
    {"vk\\level_opaque.ps", "vk\\level_bindless.ps", false},
    {"vk\\level_cutout.ps", "vk\\level_bindless_alpha_test.ps", true},
    {"vk\\level_lightmap.ps", "vk\\level_bindless_lightmap.ps", false},
    {"vk\\level_lightmap_cutout.ps", "vk\\level_bindless_lightmap_alpha_test.ps", true},
    {"vk\\level_detail_unlit.ps", "vk\\level_bindless_detail.ps", false},
    {"vk\\level_detail_unlit_cutout.ps", "vk\\level_bindless_detail_alpha_test.ps", true},
    {"vk\\level_detail.ps", "vk\\level_bindless_lightmap_detail.ps", false},
    {"vk\\level_detail_cutout.ps", "vk\\level_bindless_lightmap_detail_alpha_test.ps", true},
    {"vk\\level_opaque_legacy_maps.ps", "vk\\level_bindless_legacy_surface_maps.ps", false},
    {"vk\\level_cutout_legacy_maps.ps", "vk\\level_bindless_alpha_test_legacy_surface_maps.ps", true},
    {"vk\\level_lightmap_legacy_maps.ps", "vk\\level_bindless_lightmap_legacy_surface_maps.ps", false},
    {"vk\\level_lightmap_cutout_legacy_maps.ps", "vk\\level_bindless_lightmap_alpha_test_legacy_surface_maps.ps", true},
    {"vk\\level_detail_unlit_legacy_maps.ps", "vk\\level_bindless_detail_legacy_surface_maps.ps", false},
    {"vk\\level_detail_unlit_cutout_legacy_maps.ps", "vk\\level_bindless_detail_alpha_test_legacy_surface_maps.ps", true},
    {"vk\\level_detail_legacy_maps.ps", "vk\\level_bindless_lightmap_detail_legacy_surface_maps.ps", false},
    {"vk\\level_detail_cutout_legacy_maps.ps", "vk\\level_bindless_lightmap_detail_alpha_test_legacy_surface_maps.ps", true},
}};

bool DeferredPass::level_bindless_ready(VkDescriptorSetLayout records, uint32_t images, uint32_t samplers) const
{
    const auto& key = level_pipeline_key_;
    return level_bindless_layout_ && key.records == records && key.images == images && key.samplers == samplers &&
        key.buffered == vk_.buffered_draws && key.samples == vk_.gbuffer_samples;
}

bool DeferredPass::initialize_level_bindless(VkDescriptorSetLayout textures, VkDescriptorSetLayout records,
    VkShaderModule vertex, const std::array<VkShaderModule, 16>& fragments, std::string& error,
    uint32_t vertex_locations, uint32_t images, uint32_t samplers)
{
    if (level_bindless_layout_)
    {
        if (level_bindless_ready(records, images, samplers) && level_pipeline_key_.vertex == vertex &&
            level_pipeline_key_.locations == vertex_locations && level_pipeline_key_.fragments == fragments)
            return true;
        // Never retire an in-flight pipeline from the command recording path.
        error = "level pipeline layout or shader changed before scene rebuild";
        return false;
    }
    // Keep set 0 compatible when ordinary G-buffer geometry binds its material.
    const VkDescriptorSetLayout sets[]{material_layout_, records, textures};
    const VkPushConstantRange constants{game_stage_flags_, 0, vk_.buffered_draws ? 128u : 256u};
    VkPipelineLayoutCreateInfo info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    info.setLayoutCount = std::size(sets);
    info.pSetLayouts = sets;
    info.pushConstantRangeCount = 1;
    info.pPushConstantRanges = &constants;
    if (vk_.create_pipeline_layout(device_, &info, nullptr, &level_bindless_layout_) != VK_SUCCESS)
    {
        error = "unable to create the bindless level layout";
        return false;
    }
    for (size_t i = 0; i < fragments.size(); ++i)
    {
        const auto cutout = level_bindless_variants[i].alpha_test ? PipelineFlag::Cutout : PipelineFlag::None;
        if (!make_pipeline(device_, geometry_pass_, level_bindless_layout_, vertex, fragments[i],
                PipelineFlag::Geometry | PipelineFlag::GBuffer | cutout, vk_, level_bindless_pipelines_[i],
                error, "bindless level G-buffer", vertex_locations))
        {
            release_level_bindless();
            return false;
        }
    }
    level_pipeline_key_ = {records, images, samplers, vk_.buffered_draws, vk_.gbuffer_samples,
        vertex, vertex_locations, fragments};
    return true;
}

void DeferredPass::release_level_bindless()
{
    if (level_bindless_layout_)
    {
        for (auto pipeline : level_bindless_pipelines_)
            if (pipeline)
                vk_.destroy_pipeline(device_, pipeline, nullptr);
        vk_.destroy_pipeline_layout(device_, level_bindless_layout_, nullptr);
    }
    level_pipeline_key_ = {};
    level_bindless_pipelines_ = {};
    level_bindless_layout_ = {};
}

std::optional<uint32_t> DeferredPass::LevelBindlessFrame::store_record(LevelBindlessSlot& material,
    const LevelBindlessMaterial& record, const TextureMatrixSet* matrices, float alpha, float scale)
{
    if (!record_use)
    {
        if (count >= capacity)
            return std::nullopt;
        cpu_records[count] = record;
        return count++;
    }

    if (matrices && !matrices->enabled[0] && !matrices->enabled[1])
        matrices = nullptr;
    auto& previous = *uploaded_records;
    // The same transform object may be evaluated with different values in
    // one submission. Never rewrite a record already referenced by a draw.
    uint32_t index = capacity;
    for (const auto& entry : material.records)
    {
        if (entry.matrices != matrices || entry.alpha != alpha || entry.scale != scale)
            continue;
        if (entry.index >= previous.size() || entry.index >= capacity)
            return std::nullopt;
        auto& use = record_use[entry.index];
        const auto& original = use == LevelBindlessRecordUse::Dirty ? cpu_records[entry.index] : previous[entry.index];
        if (std::memcmp(&original, &record, sizeof(record)) == 0)
        {
            if (use == LevelBindlessRecordUse::Unused)
                use = LevelBindlessRecordUse::Retained;
            ++count;
            return entry.index;
        }
        if (use == LevelBindlessRecordUse::Unused && index == capacity)
            index = entry.index;
    }
    if (index == capacity)
    {
        if (previous.size() >= capacity)
            return std::nullopt;
        index = static_cast<uint32_t>(previous.size());
        material.records.push_back({matrices, alpha, scale, index});
        previous.emplace_back();
    }
    cpu_records[index] = record;
    record_use[index] = LevelBindlessRecordUse::Dirty;
    ++count;
    return index;
}

void DeferredPass::LevelBindlessScope::finish()
{
    auto* frame = pass_.level_bindless_frame_;
    pass_.level_bindless_frame_ = nullptr;
    if (frame)
        frame->upload_page();
}

bool DeferredPass::LevelBindlessFrame::advance_page()
{
    if (!count || !next_page || allocation_failed)
        return false;
    upload_page();
    if (!next_page(*this))
    {
        allocation_failed = true;
        return false;
    }
    completed_draws += count;
    count = 0;
    ++page;
    return true;
}

void DeferredPass::LevelBindlessFrame::upload_page()
{
    if (!count)
        return;
    auto& previous = *uploaded_records;
    auto* device_records = static_cast<std::byte*>(gpu_records);
    if (record_use)
    {
        for (size_t first = 0; first < previous.size();)
        {
            if (record_use[first] != LevelBindlessRecordUse::Dirty)
            {
                ++first;
                continue;
            }
            size_t end = first + 1;
            while (end < previous.size() && record_use[end] == LevelBindlessRecordUse::Dirty)
                ++end;
            const auto bytes = (end - first) * sizeof(LevelBindlessMaterial);
            std::memcpy(device_records + first * sizeof(LevelBindlessMaterial), cpu_records + first, bytes);
            std::memcpy(previous.data() + first, cpu_records + first, bytes);
            uploaded_bytes += static_cast<uint32_t>(bytes);
            first = end;
        }
        return;
    }
    const size_t initialized = previous.size();
    if (count > initialized)
        previous.resize(count);
    constexpr size_t records_per_block = 4096 / sizeof(LevelBindlessMaterial);
    for (size_t first = 0; first < count; first += records_per_block)
    {
        const auto block_count = std::min(records_per_block, size_t(count) - first);
        const auto bytes = block_count * sizeof(LevelBindlessMaterial);
        const auto* source = cpu_records + first;
        auto* snapshot = previous.data() + first;
        if (first + block_count <= initialized && std::memcmp(source, snapshot, bytes) == 0)
            continue;
        std::memcpy(device_records + first * sizeof(LevelBindlessMaterial), source, bytes);
        std::memcpy(snapshot, source, bytes);
        uploaded_bytes += static_cast<uint32_t>(bytes);
    }
}

bool DeferredPass::level_bindless_slots_changed(const LevelBindlessSlots& slots) const
{
    for (const auto& entry : slots)
    {
        const auto revision = level_material_revisions_.find(entry.first);
        if (revision == level_material_revisions_.end() || revision->second != entry.second.revision)
            return true;
    }
    return false;
}

void DeferredPass::update_level_material_images(VkDescriptorSet set, uint32_t first,
    const VkDescriptorImageInfo* values, size_t count)
{
    auto& images = material_image_descriptors_[set];
    bool changed = false;
    for (size_t i = 0; i < count; ++i)
    {
        auto& current = images[first + i];
        const auto& next = values[i];
        if (current.imageView == next.imageView && current.imageLayout == next.imageLayout &&
            current.sampler == next.sampler)
            continue;
        current = next;
        changed = true;
    }
    if (changed)
        level_material_revisions_[set] = ++level_material_change_;
}

bool DeferredPass::try_level_bindless(const FrameRecordingContext& frame, VkBuffer vertices,
    IndexBufferBinding indices, uint32_t index_count, uint32_t first_index, int32_t vertex_base,
    const float (&mvp)[16], const char* vertex_name, const char* fragment_name, VkDescriptorSet material,
    float alpha_ref, float scale, const TextureMatrixSet* matrices, bool retry) const
{
    auto* batch = level_bindless_frame_;
    if (!batch || !level_bindless_layout_ || !vertex_name || !fragment_name)
        return false;
    using Clock = std::chrono::steady_clock;
    auto sample_start = batch->profile ? Clock::now() : Clock::time_point{};
    const auto sample = [&](double& elapsed) {
        if (batch->profile)
        {
            const auto now = Clock::now();
            elapsed += std::chrono::duration<double, std::milli>(now - sample_start).count();
            sample_start = now;
        }
    };
    // These built-in vertex aliases all use the same opaque.vs interface.
    constexpr std::string_view vertices_by_name[]{
        "vk\\level_opaque.vs", "vk\\level_lightmap.vs", "vk\\level_detail.vs",
        "vk\\level_detail_unlit.vs", "vk\\level_lightmap_cutout.vs", "vk\\level_detail_cutout.vs",
        "vk\\level_cutout.vs", "vk\\progressive_opaque.vs", "vk\\tree_opaque.vs"};
    if (std::find(std::begin(vertices_by_name), std::end(vertices_by_name), vertex_name) ==
        std::end(vertices_by_name))
    {
        ++batch->unsupported_vertex;
        sample(batch->selection_ms);
        return false;
    }
    const auto variant = std::find_if(level_bindless_variants.begin(), level_bindless_variants.end(),
        [fragment_name](const auto& entry) { return std::string_view(fragment_name) == entry.original; });
    sample(batch->selection_ms);
    if (variant == level_bindless_variants.end())
    {
        ++batch->unsupported_fragment;
        return false;
    }
    // Retry once with a fresh descriptor namespace. Re-intern every role
    // because image and sampler indices are local to the page.
    const auto retry_on_next_page = [&]() {
        return retry && batch->advance_page() &&
            try_level_bindless(frame, vertices, indices, index_count, first_index, vertex_base, mvp,
                vertex_name, fragment_name, material, alpha_ref, scale, matrices, false);
    };
    auto slots = batch->texture_slots->find(material);
    if (slots == batch->texture_slots->end())
    {
        const auto source = material_image_descriptors_.find(material);
        const auto revision = level_material_revisions_.find(material);
        if (source == material_image_descriptors_.end() || revision == level_material_revisions_.end())
        {
            ++batch->missing_material;
            sample(batch->material_ms);
            return false;
        }
        constexpr uint32_t bindings[]{0, 1, 2, 36, 7, 8, 9, 10, 15, 19, 16, 17, 18};
        std::array<uint32_t, 16> texture_slots{};
        std::string error;
        for (size_t i = 0; i < std::size(bindings); ++i)
        {
            bool full{};
            const auto slot = batch->textures->intern(source->second[bindings[i]], error, &full);
            if (!slot)
            {
                if (full && retry_on_next_page())
                    return true;
                ++batch->missing_material;
                sample(batch->material_ms);
                return false;
            }
            texture_slots[i] = *slot;
        }
        slots = batch->texture_slots->emplace(material,
            LevelBindlessSlot{texture_slots, revision->second}).first;
    }

    LevelBindlessMaterial record{};
    record.surface = material_surface(material);
    auto flags = static_cast<uint32_t>(std::max(record.surface.external_normal, 0.f) + .5f);
    if (steep_parallax)
        flags |= SurfaceMapSteepParallax;
    else
        flags &= ~SurfaceMapSteepParallax;
    record.surface.external_normal = static_cast<float>(flags);
    record.alpha_and_scale = {alpha_ref, scale, 0, 0};
    for (size_t slot = 0; slot < 2; ++slot)
    {
        auto* rows = record.texture_rows.data() + slot * 2;
        rows[0][0] = rows[1][1] = 1.f;
        if (matrices && matrices->enabled[slot])
        {
            const auto matrix = matrices->values[slot].evaluate(Device.fTimeGlobal,
                reinterpret_cast<const float*>(&Device.mView));
            std::copy_n(matrix.begin(), 2, rows);
        }
    }
    record.texture_slots = slots->second.indices;
    const auto first_instance = batch->store_record(slots->second, record, matrices, alpha_ref, scale);
    sample(batch->material_ms);
    if (!first_instance)
        return retry_on_next_page();
    require_material(material, true);
    const auto pipeline = level_bindless_pipelines_[variant - level_bindless_variants.begin()];
    command_cache_.bind(vk_, frame, pipeline, level_bindless_layout_, vertices, indices, VK_NULL_HANDLE,
        VK_NULL_HANDLE, batch->profile ? &batch->bindings : nullptr);
    sample(batch->state_ms);
    batch->table_binds += command_cache_.bind_level_materials(vk_, frame.command_buffer, level_bindless_layout_,
        geometry_layout_, batch->records, batch->textures->set());
    sample(batch->auxiliary_ms);
    command_cache_.push(vk_, frame.command_buffer, level_bindless_layout_, game_stage_flags_, 0, sizeof(mvp), mvp);
    const float camera[4]{Device.vCameraPosition.x, Device.vCameraPosition.y, Device.vCameraPosition.z, 1.f};
    command_cache_.push(vk_, frame.command_buffer, level_bindless_layout_, game_stage_flags_, 112, sizeof(camera), camera);
    sample(batch->push_ms);
    command_cache_.draw_indexed(vk_, frame.command_buffer, index_count, 1, first_index, vertex_base,
        level_bindless_indirect, *first_instance);
    sample(batch->draw_ms);
    return true;
}

bool DeferredPass::create_visibility_gbuffer_pipeline(VkRenderPass render_pass, VkPipelineLayout layout,
    VkShaderModule vertex, VkShaderModule fragment, VkPipeline& pipeline, std::string& error) const
{
    return make_pipeline(device_, render_pass, layout, vertex, fragment, PipelineFlag::GBuffer,
        vk_, pipeline, error, "visibility G-buffer resolve");
}

void DeferredPass::draw_visibility_gbuffer(const FrameRecordingContext& frame, VkPipeline pipeline,
    VkPipelineLayout layout, VkDescriptorSet sources) const
{
    viewport_scissor(frame, vk_);
    vk_.cmd_bind_pipeline(frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    vk_.cmd_bind_descriptor_sets(frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &sources, 0, nullptr);
    vk_.cmd_draw(frame.command_buffer, 3, 1, 0, 0);
}

DeferredLight make_environment_deferred_light(const DeferredEnvironment &environment)
{
    const auto safe_nonnegative = [](float value) { return std::isfinite(value) ? std::max(value, 0.f) : 0.f; };
    float direction[3]{environment.sun_direction[0], environment.sun_direction[1], environment.sun_direction[2]};
    const float magnitude =
        std::sqrt(direction[0] * direction[0] + direction[1] * direction[1] + direction[2] * direction[2]);
    if (std::isfinite(magnitude) && magnitude > 1e-6f)
        for (float &value : direction)
            value /= magnitude;
    else
    {
        direction[0] = 0.f;
        direction[1] = -1.f;
        direction[2] = 0.f;
    }

    const auto luminance = [&](const float(&color)[3]) {
        return 0.2126f * safe_nonnegative(color[0]) + 0.7152f * safe_nonnegative(color[1]) +
               0.0722f * safe_nonnegative(color[2]);
    };
    // The static hemisphere channel already records visibility. Keep its
    // weather intensity separate from ambient so indoor lightmaps can supply
    // the actual indirect contribution instead of multiplying a small ambient.
    const float ambient = luminance(environment.ambient_color);
    return {{direction[0], direction[1], direction[2], ambient},
            {safe_nonnegative(environment.sun_color[0]), safe_nonnegative(environment.sun_color[1]),
             safe_nonnegative(environment.sun_color[2]), 0.f},
            {1.f, 1.f, 1.f, luminance(environment.hemi_color)}};
}

bool DeferredPass::initialize(VkDevice device, VkRenderPass geometry_pass, VkRenderPass light_pass,
                              VkShaderModule geometry_vertex, VkShaderModule geometry_fragment,
                              VkShaderModule alpha_test_fragment, VkShaderModule transparent_fragment,
                              VkShaderModule light_vertex, VkShaderModule light_fragment,
                              VkShaderModule weather_fragment, const ScenePassDispatch &dispatch, std::string &error,
                              VkRenderPass shadow_pass, VkShaderModule shadow_vertex, VkShaderModule shadow_opaque,
                              VkShaderModule shadow_cutout, VkRenderPass local_shadow_pass,
                              VkShaderModule local_light_fragment, VkShaderModule water_fragment,
                              VkShaderModule shadow_skin, VkShaderModule multisampled_light_fragment,
                              VkShaderModule multisampled_weather_fragment,
                              VkShaderModule multisampled_local_light_fragment, VkRenderPass auxiliary_shadow_pass,
                              VkRenderPass color_lighting_pass, VkShaderModule water_environment_fragment,
                              VkShaderModule shadow_detail, VkShaderModule detail_cutout)
{
    destroy();
    if (!device || !geometry_pass || !light_pass || !geometry_vertex || !geometry_fragment || !alpha_test_fragment ||
        !transparent_fragment || !light_vertex || bool(light_fragment) != bool(weather_fragment) ||
        !dispatch.create_pipeline_layout || !dispatch.destroy_pipeline_layout || !dispatch.create_graphics_pipelines ||
        !dispatch.destroy_pipeline || !dispatch.create_descriptor_set_layout ||
        !dispatch.destroy_descriptor_set_layout || !dispatch.create_descriptor_pool ||
        !dispatch.destroy_descriptor_pool || !dispatch.allocate_descriptor_sets || !dispatch.update_descriptor_sets ||
        !dispatch.cmd_bind_pipeline || !dispatch.cmd_set_viewport || !dispatch.cmd_set_scissor ||
        !dispatch.cmd_bind_vertex_buffers || !dispatch.cmd_bind_index_buffer || !dispatch.cmd_bind_descriptor_sets ||
        !dispatch.cmd_push_constants || !dispatch.cmd_draw_indexed || !dispatch.cmd_draw)
    {
        error = "deferred pass requires Vulkan shaders and procedures";
        return false;
    }
    constexpr VkShaderStageFlags base_stages = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    constexpr VkShaderStageFlags optional_stages = VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT |
        VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT | VK_SHADER_STAGE_GEOMETRY_BIT;
    if ((dispatch.game_stage_flags & base_stages) != base_stages ||
        (dispatch.game_stage_flags & ~(base_stages | optional_stages)) ||
        bool(dispatch.game_stage_flags & VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT) !=
            bool(dispatch.game_stage_flags & VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT))
    {
        error = "invalid Vulkan game shader stage mask";
        return false;
    }
    error.clear();
    device_ = device;
    geometry_pass_ = geometry_pass;
    light_pass_ = light_pass;
    shadow_pass_ = shadow_pass;
    local_shadow_pass_ = local_shadow_pass;
    vk_ = dispatch;
    game_stage_flags_ = dispatch.game_stage_flags;
#define VK_STEP(label, expression)                                                                                     \
    do                                                                                                                 \
    {                                                                                                                  \
        const VkResult step_result = (expression);                                                                     \
        if (step_result != VK_SUCCESS)                                                                                 \
        {                                                                                                              \
            error = std::string(label) + " failed: VkResult=" + std::to_string(static_cast<int>(step_result));         \
            goto failed;                                                                                               \
        }                                                                                                              \
    } while (false)
    const VkDescriptorSetLayoutBinding bindings[]{
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr}};
    const VkDescriptorSetLayoutBinding gbuffer_bindings[]{
        bindings[0],
        bindings[1],
        bindings[2],
        bindings[3],
        {4, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {6, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {7, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {8, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {9, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {10, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr}};
    VkDescriptorSetLayoutBinding weather_bindings[]{
        bindings[0],
        bindings[1],
        bindings[2],
        bindings[3],
        {4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr}};
    const VkDescriptorSetLayoutBinding pose_binding{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, game_stage_flags_,
                                                    nullptr};
    const VkDescriptorSetLayoutBinding forward_bindings[]{
        {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, game_stage_flags_, nullptr},
        {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1, game_stage_flags_, nullptr}};
    const VkDescriptorSetLayoutBinding local_bindings[]{
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr}};
    const VkDescriptorSetLayoutBinding water_bindings[]{
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {3, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr}};
    VkDescriptorSetLayoutCreateInfo descriptor{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    std::array<VkDescriptorSetLayoutBinding, SurfaceMaterialTextureCount> material_bindings{};
    // Water needs four additional scene samplers and six weather samplers.
    // Keep common material bindings shared. Only shaders using extra maps
    // need a sparse layout derived from their actual SPIR-V bindings.
    base_material_counts_.fill(0);
    for (uint32_t i = 0; i < material_bindings.size(); ++i)
    {
        const bool shared = vk_.sampler_limit >= 31 ? i < 20 || i == 36 :
            i < 4 || i == 15 || i == 36;
        if (!shared && (vk_.compact_materials || vk_.sampler_limit < SurfaceMaterialTextureCount + 10))
            continue;
        base_material_counts_[i] = 1;
        material_bindings[descriptor.bindingCount++] = {i, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            1, game_stage_flags_, nullptr};
    }
    for (auto &binding : weather_bindings) binding.stageFlags = game_stage_flags_;
    descriptor.pBindings = material_bindings.data();
    VK_STEP("vkCreateDescriptorSetLayout(material)",
            vk_.create_descriptor_set_layout(device, &descriptor, nullptr, &material_layout_));
    descriptor.bindingCount = 1;
    descriptor.pBindings = &pose_binding;
    VK_STEP("vkCreateDescriptorSetLayout(pose)",
            vk_.create_descriptor_set_layout(device, &descriptor, nullptr, &pose_layout_));
    descriptor.pBindings = gbuffer_bindings;
    descriptor.bindingCount = 11;
    VK_STEP("vkCreateDescriptorSetLayout(gbuffer)",
            vk_.create_descriptor_set_layout(device, &descriptor, nullptr, &gbuffer_layout_));
    descriptor.pBindings = weather_bindings;
    descriptor.bindingCount = 6;
    VK_STEP("vkCreateDescriptorSetLayout(weather)",
            vk_.create_descriptor_set_layout(device, &descriptor, nullptr, &weather_set_layout_));
    descriptor.pBindings = local_bindings;
    descriptor.bindingCount = std::size(local_bindings);
    VK_STEP("vkCreateDescriptorSetLayout(local light)",
            vk_.create_descriptor_set_layout(device, &descriptor, nullptr, &local_set_layout_));
    descriptor.pBindings = water_bindings;
    descriptor.bindingCount = std::size(water_bindings);
    VK_STEP("vkCreateDescriptorSetLayout(water)",
            vk_.create_descriptor_set_layout(device, &descriptor, nullptr, &water_set_layout_));
    descriptor.pBindings = forward_bindings;
    descriptor.bindingCount = vk_.buffered_draws ? 2 : 1;
    VK_STEP("vkCreateDescriptorSetLayout(forward)",
            vk_.create_descriptor_set_layout(device, &descriptor, nullptr, &forward_layout_));
    {
        // Mobile material sets live in separate on-demand pools. Reserve
        // the general pool for G-buffer, lights, weather and water bindings.
        const VkDescriptorPoolSize sizes[]{{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                           compact_materials() ? 16384u : 393216u},
                                           {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4096},
                                           {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 4096},
                                           {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 4096}};
        VkDescriptorPoolCreateInfo pool{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pool.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
        pool.maxSets = 8192;
        pool.poolSizeCount = vk_.buffered_draws ? 4 : 3;
        pool.pPoolSizes = sizes;
        VK_STEP("vkCreateDescriptorPool(deferred)", vk_.create_descriptor_pool(device, &pool, nullptr, &pool_));
    }
    {
        // Shadow and reflection pushes always fit the 128-byte core limit.
        const VkPushConstantRange camera{game_stage_flags_, 0, vk_.buffered_draws ? 128u : 256u};
        const VkPushConstantRange light{VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(DeferredLight)};
        VkPipelineLayoutCreateInfo layout{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        layout.pushConstantRangeCount = 1;
        const VkDescriptorSetLayout forward_sets[]{material_layout_, forward_layout_, weather_set_layout_};
        layout.setLayoutCount = 3;
        layout.pSetLayouts = forward_sets;
        layout.pPushConstantRanges = &camera;
        VK_STEP("vkCreatePipelineLayout(geometry)",
                vk_.create_pipeline_layout(device, &layout, nullptr, &geometry_layout_));
        const VkDescriptorSetLayout skinned_sets[]{material_layout_, pose_layout_, forward_layout_,
                                                   weather_set_layout_};
        layout.setLayoutCount = 4;
        layout.pSetLayouts = skinned_sets;
        VK_STEP("vkCreatePipelineLayout(skinned)",
                vk_.create_pipeline_layout(device, &layout, nullptr, &skinned_layout_));
        layout.setLayoutCount = 1;
        layout.pSetLayouts = &gbuffer_layout_;
        layout.pPushConstantRanges = &light;
        VK_STEP("vkCreatePipelineLayout(light)", vk_.create_pipeline_layout(device, &layout, nullptr, &light_layout_));
        const VkDescriptorSetLayout weather_sets[]{gbuffer_layout_, weather_set_layout_};
        const VkPushConstantRange weather_range{VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(WeatherLighting)};
        layout.setLayoutCount = 2;
        layout.pSetLayouts = weather_sets;
        layout.pPushConstantRanges = &weather_range;
        VK_STEP("vkCreatePipelineLayout(weather)",
                vk_.create_pipeline_layout(device, &layout, nullptr, &weather_layout_));
        const VkDescriptorSetLayout local_sets[]{gbuffer_layout_, local_set_layout_};
        layout.pSetLayouts = local_sets;
        layout.pushConstantRangeCount = 0;
        layout.pPushConstantRanges = nullptr;
        VK_STEP("vkCreatePipelineLayout(local light)",
                vk_.create_pipeline_layout(device, &layout, nullptr, &local_light_layout_));
        const VkDescriptorSetLayout water_sets[]{material_layout_, water_set_layout_, weather_set_layout_};
        const VkPushConstantRange water_ranges[]{{VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(float) * 16},
                                                 {VK_SHADER_STAGE_FRAGMENT_BIT, sizeof(float) * 16, sizeof(float) * 5}};
        layout.setLayoutCount = std::size(water_sets);
        layout.pSetLayouts = water_sets;
        layout.pushConstantRangeCount = 2;
        layout.pPushConstantRanges = water_ranges;
        VK_STEP("vkCreatePipelineLayout(water)", vk_.create_pipeline_layout(device, &layout, nullptr, &water_layout_));
    }
    if (!rebuild_scene_pipelines(geometry_pass, light_pass, dispatch.gbuffer_samples,
            geometry_vertex, geometry_fragment, alpha_test_fragment, transparent_fragment,
            light_vertex, light_fragment, weather_fragment, local_light_fragment, water_fragment,
            multisampled_light_fragment, multisampled_weather_fragment, multisampled_local_light_fragment, error,
            color_lighting_pass, water_environment_fragment))
        goto failed;
    if (shadow_pass)
    {
        constexpr VkSpecializationMapEntry wind_entry{0, 0, sizeof(VkBool32)};
        constexpr VkBool32 wind_disabled = VK_FALSE;
        const VkSpecializationInfo rigid_specialization{1, &wind_entry, sizeof(wind_disabled), &wind_disabled};
        GamePipelineStages rigid;
        rigid.vertex_specialization = &rigid_specialization;
        constexpr auto flags = PipelineFlag::Geometry | PipelineFlag::Shadow;
        constexpr auto skin_flags = flags | PipelineFlag::Skinned;
        const auto build_shadows = [&](VkRenderPass pass, ShadowPipelines& pipelines) {
            if (!make_pipeline(device, pass, geometry_layout_, shadow_vertex, shadow_opaque,
                    flags, vk_, pipelines.opaque, error, "shadow opaque", vertex_inputs::Shadow, rigid) ||
                !make_pipeline(device, pass, geometry_layout_, shadow_vertex, shadow_cutout,
                    flags, vk_, pipelines.cutout, error, "shadow cutout", vertex_inputs::Shadow, rigid) ||
                !make_pipeline(device, pass, geometry_layout_, shadow_vertex, shadow_opaque,
                    flags, vk_, pipelines.wind_opaque, error, "wind shadow opaque", vertex_inputs::Shadow) ||
                !make_pipeline(device, pass, geometry_layout_, shadow_vertex, shadow_cutout,
                    flags, vk_, pipelines.wind_cutout, error, "wind shadow cutout", vertex_inputs::Shadow))
                return false;
            constexpr auto detail_inputs = vertex_inputs::location(0) | vertex_inputs::location(2) |
                vertex_inputs::location(5) | vertex_inputs::location(9) | vertex_inputs::location(10) |
                vertex_inputs::location(12) | vertex_inputs::location(13);
            if (shadow_detail && !make_pipeline(device, pass, geometry_layout_, shadow_detail, detail_cutout,
                    flags | PipelineFlag::Instanced, vk_, pipelines.detail_cutout, error, "detail shadow", detail_inputs))
                return false;
            return !shadow_skin ||
                (make_pipeline(device, pass, skinned_layout_, shadow_skin, shadow_opaque,
                    skin_flags, vk_, pipelines.skin_opaque, error, "GPU skinned shadow", vertex_inputs::ShadowSkin) &&
                 make_pipeline(device, pass, skinned_layout_, shadow_skin, shadow_cutout,
                    skin_flags, vk_, pipelines.skin_cutout, error, "GPU skinned cutout shadow", vertex_inputs::ShadowSkin));
        };
        if (!shadow_vertex || !shadow_opaque || !shadow_cutout ||
            !build_shadows(shadow_pass, shadow_pipelines_) ||
            (auxiliary_shadow_pass && !build_shadows(auxiliary_shadow_pass, auxiliary_shadow_pipelines_)))
            goto failed;
    }
    error.clear();
    return true;
failed:
    if (error.empty())
        error = "missing shader or render pass for Vulkan deferred pipeline";
    destroy();
    return false;
#undef VK_STEP
}

bool DeferredPass::rebuild_scene_pipelines(VkRenderPass geometry_pass, VkRenderPass light_pass, VkSampleCountFlagBits samples,
        VkShaderModule geometry_vertex, VkShaderModule geometry_fragment, VkShaderModule alpha_test_fragment,
        VkShaderModule transparent_fragment, VkShaderModule light_vertex, VkShaderModule light_fragment,
        VkShaderModule weather_fragment, VkShaderModule local_light_fragment, VkShaderModule water_fragment,
        VkShaderModule multisampled_light_fragment, VkShaderModule multisampled_weather_fragment,
        VkShaderModule multisampled_local_light_fragment, std::string& error, VkRenderPass color_lighting_pass,
        VkShaderModule water_environment_fragment)
{
    const VkDevice device = device_;
    const VkRenderPass shadow_pass = shadow_pass_, local_shadow_pass = local_shadow_pass_;
    auto dispatch = vk_;
    dispatch.gbuffer_samples = samples;
    struct Pipelines
    {
        VkPipeline geometry_{};
        VkPipeline alpha_test_{};
        VkPipeline transparent_{};
        VkPipeline hud_{};
        VkPipeline lighting_{};
        VkPipeline weather_pipeline_{};
        VkPipeline sunless_weather_pipeline_{};
        VkPipeline multisampled_lighting_{};
        VkPipeline multisampled_weather_pipeline_{};
        VkPipeline local_light_pipeline_{};
        VkPipeline multisampled_local_light_pipeline_{};
        VkPipeline water_pipeline_{}, water_environment_pipeline_{};
        ColorLightingPipelines color_lighting{};
    } next;
    const auto release = [&]
    {
        if (next.geometry_) vk_.destroy_pipeline(device_, next.geometry_, nullptr);
        if (next.alpha_test_) vk_.destroy_pipeline(device_, next.alpha_test_, nullptr);
        if (next.transparent_) vk_.destroy_pipeline(device_, next.transparent_, nullptr);
        if (next.hud_) vk_.destroy_pipeline(device_, next.hud_, nullptr);
        if (next.lighting_) vk_.destroy_pipeline(device_, next.lighting_, nullptr);
        if (next.weather_pipeline_) vk_.destroy_pipeline(device_, next.weather_pipeline_, nullptr);
        if (next.sunless_weather_pipeline_) vk_.destroy_pipeline(device_, next.sunless_weather_pipeline_, nullptr);
        if (next.multisampled_lighting_) vk_.destroy_pipeline(device_, next.multisampled_lighting_, nullptr);
        if (next.multisampled_weather_pipeline_) vk_.destroy_pipeline(device_, next.multisampled_weather_pipeline_, nullptr);
        if (next.local_light_pipeline_) vk_.destroy_pipeline(device_, next.local_light_pipeline_, nullptr);
        if (next.multisampled_local_light_pipeline_) vk_.destroy_pipeline(device_, next.multisampled_local_light_pipeline_, nullptr);
        if (next.water_pipeline_) vk_.destroy_pipeline(device_, next.water_pipeline_, nullptr);
        if (next.water_environment_pipeline_) vk_.destroy_pipeline(device_, next.water_environment_pipeline_, nullptr);
        for (const auto pipeline : {next.color_lighting.combine, next.color_lighting.weather,
                next.color_lighting.sunless_weather, next.color_lighting.local_light})
            if (pipeline) vk_.destroy_pipeline(device_, pipeline, nullptr);
    };
    if (!make_pipeline(device, geometry_pass, geometry_layout_, geometry_vertex, geometry_fragment,
                       PipelineFlag::Geometry | PipelineFlag::GBuffer, dispatch, next.geometry_, error, "geometry") ||
        !make_pipeline(device, geometry_pass, geometry_layout_, geometry_vertex, alpha_test_fragment,
                       PipelineFlag::Geometry | PipelineFlag::GBuffer | PipelineFlag::Cutout, dispatch, next.alpha_test_, error,
                       "alpha test") ||
        !make_pipeline(device, light_pass, geometry_layout_, geometry_vertex, transparent_fragment,
                       PipelineFlag::Geometry | PipelineFlag::Transparent, dispatch, next.transparent_, error, "transparent") ||
        !make_pipeline(device, light_pass, geometry_layout_, geometry_vertex, transparent_fragment,
                       PipelineFlag::Geometry | PipelineFlag::Hud, dispatch, next.hud_, error, "HUD"))
        goto failed;
    if (light_fragment &&
        (!make_pipeline(device, light_pass, light_layout_, light_vertex, light_fragment, PipelineFlag::None, dispatch,
                       next.lighting_, error, "lighting") ||
        !make_pipeline(device, light_pass, weather_layout_, light_vertex, weather_fragment, PipelineFlag::None, dispatch,
                       next.weather_pipeline_, error, "weather")))
        goto failed;
    if (multisampled_light_fragment && multisampled_weather_fragment &&
        (!make_pipeline(device, light_pass, light_layout_, light_vertex, multisampled_light_fragment,
                        PipelineFlag::None, dispatch, next.multisampled_lighting_, error, "multisample lighting") ||
         !make_pipeline(device, light_pass, weather_layout_, light_vertex, multisampled_weather_fragment,
                        PipelineFlag::None, dispatch, next.multisampled_weather_pipeline_, error, "multisample weather")))
        goto failed;
    if (light_fragment && local_shadow_pass &&
        (!shadow_pass || !local_light_fragment ||
         !make_pipeline(device, light_pass, local_light_layout_, light_vertex, local_light_fragment,
                        PipelineFlag::Additive, dispatch, next.local_light_pipeline_, error, "local light")))
        goto failed;
    if (local_shadow_pass && multisampled_local_light_fragment &&
        !make_pipeline(device, light_pass, local_light_layout_, light_vertex, multisampled_local_light_fragment,
                       PipelineFlag::Additive, dispatch, next.multisampled_local_light_pipeline_, error,
                       "multisample local light"))
        goto failed;
    if (water_fragment &&
        !make_pipeline(device, light_pass, water_layout_, geometry_vertex, water_fragment,
                       PipelineFlag::Geometry | PipelineFlag::Transparent | PipelineFlag::WaterDepthWrite, dispatch,
                       next.water_pipeline_, error, "water"))
        goto failed;
    if (water_environment_fragment &&
        !make_pipeline(device, light_pass, water_layout_, geometry_vertex, water_environment_fragment,
                       PipelineFlag::Geometry | PipelineFlag::Transparent | PipelineFlag::WaterDepthWrite, dispatch,
                       next.water_environment_pipeline_, error, "water environment"))
        goto failed;
    if (light_fragment && color_lighting_pass &&
        (!make_pipeline(device, color_lighting_pass, light_layout_, light_vertex, light_fragment,
             PipelineFlag::None, dispatch, next.color_lighting.combine, error, "color-only lighting") ||
         !make_pipeline(device, color_lighting_pass, weather_layout_, light_vertex, weather_fragment,
             PipelineFlag::None, dispatch, next.color_lighting.weather, error, "color-only weather") ||
         (local_shadow_pass && !make_pipeline(device, color_lighting_pass, local_light_layout_, light_vertex,
             local_light_fragment, PipelineFlag::Additive, dispatch, next.color_lighting.local_light,
             error, "color-only local light"))))
        goto failed;
    if (weather_fragment && samples == VK_SAMPLE_COUNT_1_BIT)
    {
        constexpr VkSpecializationMapEntry sunless_entry{0, 0, sizeof(VkBool32)};
        constexpr VkBool32 sunless = VK_TRUE;
        const VkSpecializationInfo specialization{1, &sunless_entry, sizeof(sunless), &sunless};
        GamePipelineStages stages;
        stages.fragment_specialization = &specialization;
        const auto build_sunless = [&](VkRenderPass pass, VkPipeline& pipeline)
        {
            std::string variant_error;
            if (make_pipeline(device, pass, weather_layout_, light_vertex, weather_fragment,
                    PipelineFlag::None, dispatch, pipeline, variant_error, "sunless weather", 0, stages))
                return;
            if (pipeline)
                vk_.destroy_pipeline(device_, pipeline, nullptr);
            pipeline = VK_NULL_HANDLE;
            Msg("! [renderer-vulkan] generic weather pipeline selected: %s", variant_error.c_str());
        };
        build_sunless(light_pass, next.sunless_weather_pipeline_);
        if (color_lighting_pass)
            build_sunless(color_lighting_pass, next.color_lighting.sunless_weather);
    }
    std::swap(geometry_, next.geometry_);
    std::swap(alpha_test_, next.alpha_test_);
    std::swap(transparent_, next.transparent_);
    std::swap(hud_, next.hud_);
    std::swap(lighting_, next.lighting_);
    std::swap(weather_pipeline_, next.weather_pipeline_);
    std::swap(sunless_weather_pipeline_, next.sunless_weather_pipeline_);
    std::swap(multisampled_lighting_, next.multisampled_lighting_);
    std::swap(multisampled_weather_pipeline_, next.multisampled_weather_pipeline_);
    std::swap(local_light_pipeline_, next.local_light_pipeline_);
    std::swap(multisampled_local_light_pipeline_, next.multisampled_local_light_pipeline_);
    std::swap(water_pipeline_, next.water_pipeline_);
    std::swap(water_environment_pipeline_, next.water_environment_pipeline_);
    std::swap(color_lighting_, next.color_lighting);
    release();
    release_input_lighting();
    release_level_bindless();
    geometry_pass_ = geometry_pass;
    light_pass_ = light_pass;
    vk_.gbuffer_samples = samples;
    error.clear();
    return true;
failed:
    release();
    if (error.empty())
        error = "missing shader or render pass for Vulkan deferred pipeline";
    return false;
}

bool DeferredPass::allocate_set(VkDescriptorSetLayout layout, VkDescriptorSet& set, std::string& error)
{
    set = VK_NULL_HANDLE;
    if (!pool_)
    {
        error = "missing deferred texture or descriptor pool";
        return false;
    }
    VkDescriptorSetAllocateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    info.descriptorPool = pool_;
    info.descriptorSetCount = 1;
    info.pSetLayouts = &layout;
    if (vk_.allocate_descriptor_sets(device_, &info, &set) != VK_SUCCESS)
    {
        error = "deferred texture descriptor pool is exhausted";
        return false;
    }
    return true;
}

bool DeferredPass::allocate(VkDescriptorSetLayout layout, VkImageView first, VkImageView second, VkSampler sampler,
                            VkDescriptorSet &set, std::string &error)
{
    set = VK_NULL_HANDLE;
    if (!first || !sampler || (layout == gbuffer_layout_ && !second))
    {
        error = "missing deferred texture or descriptor pool";
        return false;
    }
    if (!allocate_set(layout, set, error))
        return false;
    const VkDescriptorImageInfo images[]{{sampler, first, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {sampler, second, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}};
    VkWriteDescriptorSet writes[2]{};
    for (uint32_t i = 0; i < (second ? 2u : 1u); ++i)
    {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = set;
        writes[i].dstBinding = i;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        writes[i].descriptorCount = 1;
        writes[i].pImageInfo = &images[i];
    }
    vk_.update_descriptor_sets(device_, second ? 2 : 1, writes, 0, nullptr);
    error.clear();
    return true;
}

void DeferredPass::set_material_image_shapes(VkDescriptorSet set,
    const std::array<ShaderImageShape, SurfaceMaterialTextureCount>& shapes)
{
    if (set)
    {
        material_image_shapes_[set] = shapes;
        ++material_generation_;
    }
}

bool DeferredPass::material_image_shapes_match(VkDescriptorSet set, const GamePipeline& pipeline) const
{
    const auto found = material_image_shapes_.find(set);
    if (found == material_image_shapes_.end() || !pipeline.material_image_layout_valid)
        return false;
    for (const auto& [binding, expected] : pipeline.material_images)
    {
        const ShaderImageShape& actual = found->second[binding];
        if (actual.dimension != expected.dimension || actual.arrayed != expected.arrayed ||
            actual.multisampled != expected.multisampled)
            return false;
    }
    return true;
}

bool DeferredPass::write_material_descriptor_set(VkDescriptorSet target,
    const std::array<uint32_t, SurfaceMaterialTextureCount>& counts,
    const std::array<VkDescriptorImageInfo, SurfaceMaterialTextureCount>& images) const
{
    if (!target || !vk_.update_descriptor_sets)
        return false;
    std::array<VkWriteDescriptorSet, SurfaceMaterialTextureCount> writes;
    uint32_t used = 0;
    for (uint32_t binding = 0; binding < counts.size(); ++binding)
    {
        const uint32_t count = counts[binding];
        if (!count)
            continue;
        if (count > counts.size() - binding)
            return false;
        for (uint32_t element = 0; element < count; ++element)
            if (!images[binding + element].imageView || !images[binding + element].sampler)
                return false;
        VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        write.dstSet = target;
        write.dstBinding = binding;
        write.descriptorCount = count;
        write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        write.pImageInfo = images.data() + binding;
        writes[used++] = write;
    }
    vk_.update_descriptor_sets(device_, used, writes.data(), 0, nullptr);
    return true;
}

void DeferredPass::refresh_material_descriptor_sets(VkDescriptorSet set)
{
    const auto images = material_image_descriptors_.find(set);
    const auto variants = material_descriptor_variants_.find(set);
    if (images == material_image_descriptors_.end() || variants == material_descriptor_variants_.end())
        return;
    for (const auto& [layout, variant] : variants->second)
        write_material_descriptor_set(variant.set, variant.counts, images->second);
}

bool DeferredPass::allocate_material_set(VkDescriptorSetLayout layout,
    const std::array<uint32_t, SurfaceMaterialTextureCount>& counts, VkDescriptorSet& set) const
{
    if (compact_materials())
    {
        uint32_t descriptors = 0;
        for (const auto count : counts)
            descriptors += count;
        return material_pools_.allocate(device_, vk_, layout, descriptors, set) == VK_SUCCESS;
    }
    VkDescriptorSetAllocateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    info.descriptorPool = pool_;
    info.descriptorSetCount = 1;
    info.pSetLayouts = &layout;
    return vk_.allocate_descriptor_sets(device_, &info, &set) == VK_SUCCESS && set;
}

void DeferredPass::free_material_set(VkDescriptorSet set) const
{
    if (!material_pools_.release(device_, vk_, set))
        vk_.free_descriptor_sets(device_, pool_, 1, &set);
}

bool DeferredPass::prepare_particle_gbuffer()
{
    if (particle_gbuffer_layout())
        return true;
    if (!device_ || vk_.sampler_limit < std::size(ParticleGbufferBindings))
        return false;
    VkDescriptorSetLayoutBinding bindings[std::size(ParticleGbufferBindings)]{};
    VkDescriptorSetLayoutCreateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    info.pBindings = bindings;
    for (const uint32_t slot : ParticleGbufferBindings)
        bindings[info.bindingCount++] = {slot, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,
            VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    VkDescriptorSetLayout layout{};
    if (vk_.create_descriptor_set_layout(device_, &info, nullptr, &layout) != VK_SUCCESS || !layout)
        return false;
    particle_gbuffer_.material_layout = layout;
    for (const uint32_t slot : ParticleGbufferBindings)
        particle_gbuffer_.material_descriptor_counts[slot] = 1;
    return true;
}

VkDescriptorSet DeferredPass::particle_gbuffer_set(VkDescriptorSet material) const
{
    return particle_gbuffer_layout() ? material_descriptor_set(material, &particle_gbuffer_) : VK_NULL_HANDLE;
}

void DeferredPass::require_material(VkDescriptorSet material, bool bindless) const
{
    if (!uploads_ || uploads_->empty() || !material)
        return;
    const auto source = material_image_descriptors_.find(material);
    if (source == material_image_descriptors_.end())
        return;
    for (auto& upload : *uploads_)
    {
        if (!upload.view)
            continue;
        for (const auto& descriptor : source->second)
            if (descriptor.imageView == upload.view)
            {
                upload.request(bindless ? TextureConsumer::Bindless : TextureConsumer::Material,
                    VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, true);
                break;
            }
    }
}

VkDescriptorSet DeferredPass::material_descriptor_set(VkDescriptorSet set, const GamePipeline* pipeline) const
{
    require_material(set);
    if (!pipeline || !pipeline->material_layout)
        return set;
    const auto images = material_image_descriptors_.find(set);
    if (images == material_image_descriptors_.end() || !pool_ || !vk_.allocate_descriptor_sets)
        return VK_NULL_HANDLE;
    auto& variants = material_descriptor_variants_[set];
    if (const auto found = variants.find(pipeline->material_layout); found != variants.end())
        return found->second.set;
    VkDescriptorSet result{};
    if (!allocate_material_set(pipeline->material_layout, pipeline->material_descriptor_counts, result))
        return VK_NULL_HANDLE;
    if (!write_material_descriptor_set(result, pipeline->material_descriptor_counts, images->second))
    {
        if (vk_.free_descriptor_sets)
            free_material_set(result);
        return VK_NULL_HANDLE;
    }
    variants.emplace(pipeline->material_layout,
        MaterialDescriptorVariant{result, pipeline->material_descriptor_counts});
    return result;
}

bool DeferredPass::weather_image_shapes_match(VkDescriptorSet set,
    const std::array<ShaderImageShape, 6>& expected, const std::array<uint32_t, 6>& counts) const
{
    const auto found = weather_image_shapes_.find(set);
    if (found == weather_image_shapes_.end())
        return false;
    for (size_t binding = 0; binding < expected.size(); ++binding)
    {
        const ShaderImageShape& shader_shape = expected[binding];
        if (shader_shape.dimension == ShaderImageDimension::Unknown)
            continue;
        const size_t count = std::max<size_t>(counts[binding], 1);
        if (count > expected.size() - binding)
            return false;
        for (size_t element = 0; element < count; ++element)
        {
            const ShaderImageShape& view_shape = found->second[binding + element];
            if (view_shape.dimension == ShaderImageDimension::Unknown ||
                shader_shape.dimension != view_shape.dimension ||
                shader_shape.arrayed != view_shape.arrayed ||
                shader_shape.multisampled != view_shape.multisampled)
                return false;
        }
    }
    return true;
}

bool DeferredPass::write_weather_descriptor_set(VkDescriptorSet target, const std::array<uint32_t, 6>& counts,
    const std::array<VkDescriptorImageInfo, 6>& images) const
{
    if (!target || !vk_.update_descriptor_sets)
        return false;
    for (uint32_t binding = 0; binding < counts.size(); ++binding)
    {
        const uint32_t count = counts[binding];
        if (count > counts.size() - binding)
            return false;
        for (uint32_t element = 0; element < count; ++element)
            if (!images[binding + element].imageView || !images[binding + element].sampler)
                return false;
    }
    std::array<VkWriteDescriptorSet, 6> writes{};
    uint32_t written = 0;
    for (uint32_t binding = 0; binding < counts.size(); ++binding)
    {
        if (!counts[binding])
            continue;
        VkWriteDescriptorSet& write = writes[written++];
        write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        write.dstSet = target;
        write.dstBinding = binding;
        write.descriptorCount = counts[binding];
        write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        write.pImageInfo = images.data() + binding;
    }
    vk_.update_descriptor_sets(device_, written, writes.data(), 0, nullptr);
    return true;
}

VkDescriptorSet DeferredPass::weather_descriptor_set(VkDescriptorSet set, const GamePipeline* pipeline) const
{
    if (pipeline && pipeline->omit_weather)
        return VK_NULL_HANDLE;
    if (!pipeline || !pipeline->weather_layout)
        return set;
    const auto images = weather_image_descriptors_.find(set);
    if (images == weather_image_descriptors_.end() || !pool_ || !vk_.allocate_descriptor_sets ||
        !weather_image_shapes_match(set, pipeline->weather_image_shapes, pipeline->weather_descriptor_counts))
        return VK_NULL_HANDLE;
    auto& variants = weather_descriptor_variants_[set];
    if (const auto found = variants.find(pipeline->weather_layout); found != variants.end())
        return found->second;
    VkDescriptorSetAllocateInfo allocate{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    allocate.descriptorPool = pool_;
    allocate.descriptorSetCount = 1;
    allocate.pSetLayouts = &pipeline->weather_layout;
    VkDescriptorSet result{};
    if (vk_.allocate_descriptor_sets(device_, &allocate, &result) != VK_SUCCESS || !result)
        return VK_NULL_HANDLE;
    if (!write_weather_descriptor_set(result, pipeline->weather_descriptor_counts, images->second))
    {
        if (vk_.free_descriptor_sets)
            vk_.free_descriptor_sets(device_, pool_, 1, &result);
        return VK_NULL_HANDLE;
    }
    variants.emplace(pipeline->weather_layout, result);
    return result;
}

void DeferredPass::release_material_descriptor_sets(VkDescriptorSet set)
{
    const auto found = material_descriptor_variants_.find(set);
    if (found != material_descriptor_variants_.end() && device_ && pool_ && vk_.free_descriptor_sets)
        for (const auto& [layout, variant] : found->second)
            if (variant.set)
                free_material_set(variant.set);
    if (found != material_descriptor_variants_.end())
        material_descriptor_variants_.erase(found);
    const auto weather = weather_descriptor_variants_.find(set);
    if (weather != weather_descriptor_variants_.end() && device_ && pool_ && vk_.free_descriptor_sets)
        for (const auto& [layout, variant] : weather->second)
            if (variant)
                vk_.free_descriptor_sets(device_, pool_, 1, &variant);
    if (weather != weather_descriptor_variants_.end())
        weather_descriptor_variants_.erase(weather);
}

void DeferredPass::release_all_material_descriptor_sets()
{
    while (!material_descriptor_variants_.empty() || !weather_descriptor_variants_.empty())
    {
        if (!material_descriptor_variants_.empty())
            release_material_descriptor_sets(material_descriptor_variants_.begin()->first);
        else
            release_material_descriptor_sets(weather_descriptor_variants_.begin()->first);
    }
}

void DeferredPass::destroy_game_pipeline(GamePipeline& pipeline)
{
    if (!device_)
        return;
    if (pipeline.input_handle && vk_.destroy_pipeline)
        vk_.destroy_pipeline(device_, pipeline.input_handle, nullptr);
    if (pipeline.handle && vk_.destroy_pipeline)
        vk_.destroy_pipeline(device_, pipeline.handle, nullptr);
    if (pipeline.layout && vk_.destroy_pipeline_layout)
        vk_.destroy_pipeline_layout(device_, pipeline.layout, nullptr);
    if (pipeline.material_layout && vk_.destroy_descriptor_set_layout)
        vk_.destroy_descriptor_set_layout(device_, pipeline.material_layout, nullptr);
    if (pipeline.weather_layout && vk_.destroy_descriptor_set_layout)
        vk_.destroy_descriptor_set_layout(device_, pipeline.weather_layout, nullptr);
    pipeline = {};
}

bool DeferredPass::material(VkImageView albedo, VkSampler sampler, VkDescriptorSet &set, std::string &error)
{
    std::array<VkImageView, SurfaceMaterialTextureCount> views;
    views.fill(albedo);
    return surface_material(views, sampler, set, error);
}

bool DeferredPass::lightmapped_material(VkImageView albedo, VkImageView lightmap, VkSampler sampler,
                                        VkDescriptorSet &set, std::string &error, VkSampler lightmap_sampler)
{
    if (!albedo || !lightmap)
    {
        error = "lightmapped material needs both textures";
        return false;
    }
    std::array<VkImageView, SurfaceMaterialTextureCount> views;
    views.fill(albedo);
    views[1] = lightmap;
    return surface_material(views, sampler, set, error, lightmap_sampler);
}

bool DeferredPass::terrain_material(
    const std::array<VkImageView, SurfaceMaterialBaseTextureCount> &views, VkSampler sampler, VkDescriptorSet &set,
                                    std::string &error, VkSampler lightmap_sampler)
{
    if (std::any_of(views.begin(), views.end(), [](VkImageView view) { return !view; }))
    {
        error = "terrain material needs all seven textures";
        return false;
    }
    std::array<VkImageView, SurfaceMaterialTextureCount> complete;
    complete.fill(views[0]);
    std::copy(views.begin(), views.end(), complete.begin());
    return surface_material(complete, sampler, set, error, lightmap_sampler);
}

bool DeferredPass::surface_material(const std::array<VkImageView, SurfaceMaterialTextureCount>& views,
    VkSampler sampler, VkDescriptorSet& set, std::string& error, VkSampler lightmap_sampler)
{
    set = VK_NULL_HANDLE;
    if (!sampler || std::any_of(views.begin(), views.end(), [](VkImageView view) { return !view; }))
    {
        error = "missing deferred material texture or sampler";
        return false;
    }
    if (!pool_ || !allocate_material_set(material_layout_, base_material_counts_, set))
    {
        error = "could not allocate Vulkan surface material descriptors";
        return false;
    }
    std::array<VkDescriptorImageInfo, SurfaceMaterialTextureCount> images;
    for (size_t binding = 0; binding < views.size(); ++binding)
        images[binding] = {binding == 1 && lightmap_sampler ? lightmap_sampler : sampler,
            views[binding], VK_IMAGE_LAYOUT_GENERAL};
    if (!write_material_descriptor_set(set, base_material_counts_, images))
    {
        release_gbuffer(set);
        error = "could not write deferred material descriptors";
        return false;
    }
    material_image_descriptors_[set] = images;
    level_material_revisions_[set] = ++level_material_change_;
    material_image_shapes_[set].fill({ShaderImageDimension::TwoD, false, false});
    error.clear();
    return true;
}

void DeferredPass::push_surface(const FrameRecordingContext &frame, VkPipelineLayout layout, VkDescriptorSet material,
                                uint32_t offset) const
{
    const auto found = surface_parameters_.find(material);
    const SurfaceParameters empty{};
    SurfaceParameters parameters = found == surface_parameters_.end() ? empty : found->second;
    uint32_t map_flags = static_cast<uint32_t>(std::max(parameters.external_normal, 0.f) + 0.5f);
    if (steep_parallax)
        map_flags |= SurfaceMapSteepParallax;
    else
        map_flags &= ~SurfaceMapSteepParallax;
#ifdef XRAY_VK_GBUFFER_MATERIAL_PROBE
    if (frame.render_pass == geometry_pass_ && frame.pass_begin_probe)
    {
        ++frame.pass_begin_probe->material_draws;
        if (frame.probe_mode(PassBeginProbeMode::GBufferSimpleMaterials))
            map_flags |= 1u << 12;
    }
#endif
    parameters.external_normal = static_cast<float>(map_flags);
    command_cache_.push_draw(vk_, frame.command_buffer, layout, game_stage_flags_,
                        offset, sizeof(parameters), &parameters);
}

void DeferredPass::update_surface_textures(VkDescriptorSet set,
                                           const std::array<VkImageView, SurfaceMaterialExtraTextureCount> &views,
                                           VkSampler sampler)
{
    if (!device_ || !set)
        return;
    std::array<VkDescriptorImageInfo, SurfaceMaterialExtraTextureCount> images{};
    std::array<VkWriteDescriptorSet, SurfaceMaterialExtraTextureCount> writes{};
    uint32_t used = 0;
    for (uint32_t i = 0; i < views.size(); ++i)
    {
        images[i] = {sampler, views[i], VK_IMAGE_LAYOUT_GENERAL};
        const uint32_t binding = i + SurfaceMaterialBaseTextureCount;
        if (!base_material_counts_[binding])
            continue;
        auto& write = writes[used++];
        write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        write.dstSet = set;
        write.dstBinding = binding;
        write.descriptorCount = 1;
        write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        write.pImageInfo = &images[i];
    }
    vk_.update_descriptor_sets(device_, used, writes.data(), 0, nullptr);
    update_level_material_images(set, SurfaceMaterialBaseTextureCount, images.data(), images.size());
    refresh_material_descriptor_sets(set);
}

const DeferredPass::GamePipeline *DeferredPass::game_pipeline(const char *vertex_name, const char *fragment_name,
    uint64_t variant_hash) const
{
    if (!vertex_name || !fragment_name || !*vertex_name || !*fragment_name)
        return nullptr;
    if (const auto *cached = pipeline_lookup_cache_.find(vertex_name, fragment_name, variant_hash))
        return cached;
    std::string key(vertex_name);
    key.push_back('\0');
    key += fragment_name;
    key.push_back('\0');
    key += std::to_string(variant_hash);
    const auto found = game_pipelines_.find(key);
    if (found == game_pipelines_.end())
        return nullptr;
    pipeline_lookup_cache_.remember(vertex_name, fragment_name, &found->second, variant_hash);
    return &found->second;
}

const DeferredPass::GamePipeline* DeferredPass::geometry_pipeline(const char* vertex_name,
    const char* fragment_name, uint64_t variant_hash, GeometryPipelineRef* pipeline_ref) const
{
    if (!vertex_name && !fragment_name)
        return nullptr;
    if (pipeline_ref && pipeline_ref->generation_ == pipeline_generation_ && pipeline_ref->pipeline_)
        return pipeline_ref->pipeline_;
    const auto* pair = game_pipeline(vertex_name, fragment_name, variant_hash);
    if (pair && pipeline_ref)
    {
        pipeline_ref->generation_ = pipeline_generation_;
        pipeline_ref->pipeline_ = pair;
        pipeline_ref->material_ = VK_NULL_HANDLE;
    }
    return pair;
}

VkDescriptorSet DeferredPass::geometry_material(VkDescriptorSet material, const GamePipeline* pair,
    GeometryPipelineRef* pipeline_ref, const char** failure) const
{
    if (pair && pipeline_ref && pipeline_ref->material_ == material &&
        pipeline_ref->material_generation_ == material_generation_)
    {
        require_material(material);
        return pipeline_ref->draw_material_;
    }
    if (pair && !material_image_shapes_match(material, *pair))
    {
        if (failure)
            *failure = "material image view does not match shader image dimension";
        return VK_NULL_HANDLE;
    }
    const auto resolved = material_descriptor_set(material, pair);
    if (!resolved)
    {
        if (failure)
            *failure = "failed to allocate material descriptor array set";
        return VK_NULL_HANDLE;
    }
    if (pair && pipeline_ref)
    {
        pipeline_ref->material_generation_ = material_generation_;
        pipeline_ref->material_ = material;
        pipeline_ref->draw_material_ = resolved;
    }
    return resolved;
}

bool DeferredPass::has_game_pipeline(const std::string &vertex_name, const std::string &fragment_name,
    uint64_t variant_hash) const
{
    return game_pipeline(vertex_name.c_str(), fragment_name.c_str(), variant_hash) != nullptr;
}

bool DeferredPass::require_game_pipeline(const char *vertex_name, const char *fragment_name, SurfaceMode mode, bool hud,
                                         bool skinned, std::string &error, uint64_t variant_hash) const
{
    const auto *pair = game_pipeline(vertex_name, fragment_name, variant_hash);
    if (!pair)
        error = "unknown Vulkan SVS/SPS pair: " + std::string(vertex_name ? vertex_name : "<null>") + " / " +
                (fragment_name ? fragment_name : "<null>");
    else if (pair->mode != mode || pair->hud != hud || pair->skinned != skinned)
        error = "incompatible Vulkan SVS/SPS pass parameters: " + std::string(vertex_name) + " / " + fragment_name;
    else
    {
        error.clear();
        return true;
    }
    return false;
}

void DeferredPass::abort_game_pipeline_reload()
{
    for (auto& [name, pipeline] : pending_game_pipelines_)
        destroy_game_pipeline(pipeline);
    pending_game_pipelines_.clear();
    reloading_game_pipelines_ = false;
}

void DeferredPass::begin_game_pipeline_reload()
{
    abort_game_pipeline_reload();
    reloading_game_pipelines_ = true;
}

void DeferredPass::invalidate_game_pipeline_refs()
{
    static std::atomic<uint64_t> next_generation{1};
    pipeline_lookup_cache_.clear();
    pipeline_generation_ = next_generation.fetch_add(1, std::memory_order_relaxed);
}

void DeferredPass::commit_game_pipeline_reload()
{
    if (!reloading_game_pipelines_)
        return;
    invalidate_game_pipeline_refs();
    release_all_material_descriptor_sets();
    for (auto& [name, pipeline] : game_pipelines_)
        destroy_game_pipeline(pipeline);
    game_pipelines_ = std::move(pending_game_pipelines_);
    if (input_lighting_.geometry[0])
        input_lighting_.materials_ready = std::all_of(game_pipelines_.begin(), game_pipelines_.end(),
            [](const auto& entry) {
                const auto& p = entry.second;
                return p.hud || p.mode == SurfaceMode::Transparent || p.input_handle;
            });
    pending_game_pipelines_.clear();
    reloading_game_pipelines_ = false;
}

bool DeferredPass::create_game_pipeline(const std::string &vertex_name, const std::string &fragment_name,
                                         VkShaderModule vertex, VkShaderModule fragment, SurfaceMode mode, bool hud,
                                         std::string &error, bool skinned)
{
    return create_game_pipeline(vertex_name, fragment_name, vertex, fragment, mode, hud, error,
        skinned, GamePipelineStages{});
}

bool DeferredPass::create_game_pipeline(const std::string &vertex_name, const std::string &fragment_name,
                                        VkShaderModule vertex, VkShaderModule fragment, SurfaceMode mode, bool hud,
                                         std::string &error, bool skinned, const GamePipelineStages &stages)
{
    const auto has_suffix = [](const std::string &name, const char *suffix) {
        const size_t length = std::strlen(suffix);
        return name.size() > length && name.compare(name.size() - length, length, suffix) == 0;
    };
    if (!has_suffix(vertex_name, ".vs") || !has_suffix(fragment_name, ".ps"))
    {
        error = "invalid Vulkan SVS/SPS shader stages: " + vertex_name + " / " + fragment_name;
        return false;
    }
    if (!device_ || vertex_name.empty() || fragment_name.empty() || !vertex || !fragment ||
        (hud && mode == SurfaceMode::AlphaTest))
    {
        error = "invalid Vulkan game shader pair or pass state: " + vertex_name + " / " + fragment_name;
        return false;
    }
    if (bool(stages.hull) != bool(stages.domain) ||
        bool(stages.hull) != !stages.hull_name.empty() ||
        bool(stages.domain) != !stages.domain_name.empty() ||
        bool(stages.geometry) != !stages.geometry_name.empty() ||
        (!stages.hull_name.empty() && !has_suffix(stages.hull_name, ".hs")) ||
        (!stages.domain_name.empty() && !has_suffix(stages.domain_name, ".ds")) ||
        (!stages.geometry_name.empty() && !has_suffix(stages.geometry_name, ".gs")))
    {
        error = "invalid Vulkan optional game shader stages: " + vertex_name + " / " + fragment_name;
        return false;
    }
    if ((stages.hull && (game_stage_flags_ &
            (VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT | VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT)) !=
            (VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT | VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT)) ||
        (stages.geometry && !(game_stage_flags_ & VK_SHADER_STAGE_GEOMETRY_BIT)))
    {
        error = "Vulkan game shader stages are missing from the pipeline layout";
        return false;
    }
    std::string key = vertex_name;
    key.push_back('\0');
    key += fragment_name;
    key.push_back('\0');
    key += std::to_string(stages.shader_variant_hash);
    auto &registry = reloading_game_pipelines_ ? pending_game_pipelines_ : game_pipelines_;
    const auto existing = registry.find(key);
    if (existing != registry.end())
    {
        if (existing->second.mode != mode || existing->second.hud != hud || existing->second.skinned != skinned ||
            existing->second.hull_name != stages.hull_name ||
            existing->second.domain_name != stages.domain_name ||
            existing->second.geometry_name != stages.geometry_name ||
            existing->second.specialization_hash != stages.specialization_hash ||
            existing->second.shader_fingerprint != stages.shader_fingerprint ||
            existing->second.shader_variant_hash != stages.shader_variant_hash ||
            existing->second.material_descriptor_counts != stages.material_descriptor_counts ||
            existing->second.weather_descriptor_counts != stages.weather_descriptor_counts)
        {
            error = "Vulkan game shader pair requested with incompatible pass state: " + vertex_name + " / " +
                    fragment_name;
            return false;
        }
        error.clear();
        return true;
    }
    const bool transparent = mode == SurfaceMode::Transparent;
    VkPipeline pipeline{};
    VkDescriptorSetLayout custom_material_layout{}, custom_weather_layout{};
    VkPipelineLayout custom_pipeline_layout{};
    VkPipelineLayout game_layout = skinned ? skinned_layout_ : geometry_layout_;
    bool custom_material = false, has_weather_arrays = false;
    uint32_t material_count = 0, weather_count = 0;
    for (uint32_t binding = 0; binding < stages.material_descriptor_counts.size(); ++binding)
    {
        const uint32_t count = stages.material_descriptor_counts[binding];
        if ((!count && !compact_materials()) || count > stages.material_descriptor_counts.size() - binding)
        {
            error = "invalid Vulkan game material descriptor count at binding " + std::to_string(binding);
            return false;
        }
        custom_material |= count > base_material_counts_[binding];
        material_count += count;
    }
    for (uint32_t binding = 0; binding < stages.weather_descriptor_counts.size(); ++binding)
    {
        const uint32_t count = stages.weather_descriptor_counts[binding];
        if ((!count && !compact_materials()) || count > stages.weather_descriptor_counts.size() - binding)
        {
            error = "invalid Vulkan game weather descriptor count at binding " + std::to_string(binding);
            return false;
        }
        has_weather_arrays |= count > 1;
        weather_count += count;
    }
    // Transparent materials use the two environment maps, while water and
    // lighting need the entire six-image weather set. Keep their layouts separate.
    const bool omit_weather = custom_material && !weather_count;
    const bool custom_weather = has_weather_arrays || (custom_material && !omit_weather &&
        weather_count < stages.weather_descriptor_counts.size());
    const uint32_t layout_material_count = custom_material ? material_count :
        uint32_t(std::count(base_material_counts_.begin(), base_material_counts_.end(), 1u));
    const uint32_t layout_weather_count = omit_weather ? 0u : custom_weather ? weather_count :
        uint32_t(stages.weather_descriptor_counts.size());
    if (layout_material_count + layout_weather_count > vk_.sampler_limit)
    {
        error = "Vulkan sampler limit " + std::to_string(vk_.sampler_limit) +
            " exceeded by " + vertex_name + " / " + fragment_name;
        return false;
    }
    if (custom_material || custom_weather)
    {
        if (!vk_.free_descriptor_sets)
        {
            error = "Vulkan game descriptor arrays require vkFreeDescriptorSets";
            return false;
        }
        if (custom_material)
        {
            std::array<VkDescriptorSetLayoutBinding, SurfaceMaterialTextureCount> bindings{};
            VkDescriptorSetLayoutCreateInfo descriptor_layout{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
            for (uint32_t binding = 0; binding < bindings.size(); ++binding)
                if (const auto count = stages.material_descriptor_counts[binding])
                    bindings[descriptor_layout.bindingCount++] = {binding, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                        count, game_stage_flags_, nullptr};
            descriptor_layout.pBindings = bindings.data();
            if (!vk_.create_descriptor_set_layout ||
                vk_.create_descriptor_set_layout(device_, &descriptor_layout, nullptr,
                    &custom_material_layout) != VK_SUCCESS)
            {
                error = "failed to create Vulkan game material array descriptor layout";
                return false;
            }
        }
        if (custom_weather)
        {
            std::array<VkDescriptorSetLayoutBinding, 6> bindings{};
            VkDescriptorSetLayoutCreateInfo descriptor_layout{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
            for (uint32_t binding = 0; binding < bindings.size(); ++binding)
                if (const auto count = stages.weather_descriptor_counts[binding])
                    bindings[descriptor_layout.bindingCount++] = {binding, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                        count, game_stage_flags_, nullptr};
            descriptor_layout.pBindings = bindings.data();
            if (!vk_.create_descriptor_set_layout ||
                vk_.create_descriptor_set_layout(device_, &descriptor_layout, nullptr,
                    &custom_weather_layout) != VK_SUCCESS)
            {
                if (custom_material_layout && vk_.destroy_descriptor_set_layout)
                    vk_.destroy_descriptor_set_layout(device_, custom_material_layout, nullptr);
                error = "failed to create Vulkan game weather array descriptor layout";
                return false;
            }
        }
        const VkDescriptorSetLayout material_set = custom_material_layout ? custom_material_layout : material_layout_;
        const VkDescriptorSetLayout weather_set = custom_weather_layout ? custom_weather_layout : weather_set_layout_;
        const VkDescriptorSetLayout forward_sets[]{material_set, forward_layout_, weather_set};
        const VkDescriptorSetLayout skinned_sets[]{material_set, pose_layout_, forward_layout_, weather_set};
        const VkPushConstantRange camera{game_stage_flags_, 0, vk_.buffered_draws ? 128u : 256u};
        VkPipelineLayoutCreateInfo pipeline_layout{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pipeline_layout.setLayoutCount = (skinned ? 4 : 3) - int(omit_weather);
        pipeline_layout.pSetLayouts = skinned ? skinned_sets : forward_sets;
        pipeline_layout.pushConstantRangeCount = 1;
        pipeline_layout.pPushConstantRanges = &camera;
        if (!vk_.create_pipeline_layout ||
            vk_.create_pipeline_layout(device_, &pipeline_layout, nullptr, &custom_pipeline_layout) != VK_SUCCESS)
        {
            if (vk_.destroy_descriptor_set_layout)
            {
                if (custom_weather_layout)
                    vk_.destroy_descriptor_set_layout(device_, custom_weather_layout, nullptr);
                if (custom_material_layout)
                    vk_.destroy_descriptor_set_layout(device_, custom_material_layout, nullptr);
            }
            error = "failed to create Vulkan game descriptor array pipeline layout";
            return false;
        }
        game_layout = custom_pipeline_layout;
    }
    const bool particle_additive = (fragment_name.find("particle_") != std::string::npos ||
                                    fragment_name.find("world_set_") != std::string::npos ||
                                    fragment_name.find("model_set_") != std::string::npos) &&
                                   fragment_name.find("_additive.ps") != std::string::npos;
    const bool particle_alpha_add = fragment_name.find("particle_") != std::string::npos &&
                                    fragment_name.find("_alpha_add.ps") != std::string::npos;
    const bool glow_alpha_add = fragment_name == "vk\\glow_alpha_add.ps" ||
                                fragment_name == "vk\\model_set_alpha_add.ps" ||
                                fragment_name == "vk\\hud_model_set_alpha_add.ps";
    const bool particle_multiply = (fragment_name.find("particle_") != std::string::npos ||
                                    fragment_name.find("world_set_") != std::string::npos ||
                                    fragment_name.find("model_set_") != std::string::npos) &&
                                   fragment_name.find("_multiply.ps") != std::string::npos;
    const bool particle_multiply_2x = (fragment_name.find("particle_") != std::string::npos ||
                                       fragment_name.find("world_set_") != std::string::npos ||
                                       fragment_name.find("model_set_") != std::string::npos) &&
                                      fragment_name.find("_multiply_2x.ps") != std::string::npos;
    const bool wallmark_multiply_2x = fragment_name == "vk\\wallmark_multiply_2x.ps" ||
                                      fragment_name == "vk\\model_set_wallmark_multiply_2x.ps" ||
                                      fragment_name == "vk\\hud_model_set_wallmark_multiply_2x.ps";
    const bool particle_set =
        fragment_name.find("particle_") != std::string::npos && fragment_name.find("_set.ps") != std::string::npos;
    const bool world_set_depth_write =
        fragment_name == "vk\\world_set_set.ps" || fragment_name == "vk\\level_priority_opaque.ps" ||
        fragment_name == "vk\\level_priority_lightmap.ps" || fragment_name == "vk\\object_priority_opaque.ps" ||
        fragment_name == "vk\\level_priority_detail.ps" ||
        fragment_name == "vk\\level_priority_detail_lightmap.ps" ||
        fragment_name == "vk\\skinned_priority_opaque.ps" || fragment_name == "vk\\model_set_set.ps" ||
        fragment_name == "vk\\hud_model_set_set.ps";
    const bool world_set_replace =
        fragment_name == "vk\\world_set_set_2r.ps" || fragment_name == "vk\\level_priority_opaque.ps" ||
        fragment_name == "vk\\level_priority_lightmap.ps" || fragment_name == "vk\\object_priority_opaque.ps" ||
        fragment_name == "vk\\level_priority_detail.ps" ||
        fragment_name == "vk\\level_priority_detail_lightmap.ps" ||
        fragment_name == "vk\\skinned_priority_opaque.ps" || fragment_name == "vk\\model_set_set_2r.ps" ||
        fragment_name == "vk\\hud_model_set_set_2r.ps";
    const bool hud_set_no_depth_write =
        hud &&
        ((fragment_name.find("vk\\hud_model_set_") == 0 && !world_set_depth_write) ||
         (fragment_name.find("vk\\hud_particle_screen_") == 0 && fragment_name != "vk\\hud_particle_screen_set.ps"));
    const bool legacy_multiply = fragment_name == "vk\\level_laemb_multiply.ps";
    const bool instanced = instanced_game_vertex(vertex_name);
    const auto flags = (instanced ? PipelineFlag::Instanced : PipelineFlag::None) |
                PipelineFlag::Geometry |
                (!transparent && !hud ? PipelineFlag::GBuffer : PipelineFlag::None) |
                (transparent ? PipelineFlag::Transparent : PipelineFlag::None) |
                (hud ? PipelineFlag::Hud : PipelineFlag::None) |
                (skinned ? PipelineFlag::Skinned : PipelineFlag::None) |
                (particle_additive ? PipelineFlag::Additive : PipelineFlag::None) |
                (particle_alpha_add || glow_alpha_add ? PipelineFlag::AlphaAdditive : PipelineFlag::None) |
                (particle_multiply ? PipelineFlag::Multiply : PipelineFlag::None) |
                (particle_multiply_2x || wallmark_multiply_2x ? PipelineFlag::Multiply2x : PipelineFlag::None) |
                (particle_set || world_set_depth_write ? PipelineFlag::ParticleSet : PipelineFlag::None) |
                (wallmark_multiply_2x ? PipelineFlag::Wallmark : PipelineFlag::None) |
                (legacy_multiply ? PipelineFlag::LegacyMultiply : PipelineFlag::None) |
                (world_set_replace ? PipelineFlag::ReplaceNoDepth : PipelineFlag::None) |
                (hud_set_no_depth_write ? PipelineFlag::HudSetNoDepthWrite : PipelineFlag::None) |
                (vertex_name == "vk\\particle_sprite.vs" ? PipelineFlag::ParticleSprite : PipelineFlag::None) |
                (mode == SurfaceMode::AlphaTest ? PipelineFlag::Cutout : PipelineFlag::None);
    if (!make_pipeline(device_, transparent || hud ? light_pass_ : geometry_pass_, game_layout,
            vertex, fragment, flags, vk_, pipeline, error, "game shader pair", stages.vertex_locations, stages))
    {
        if (custom_pipeline_layout && vk_.destroy_pipeline_layout)
            vk_.destroy_pipeline_layout(device_, custom_pipeline_layout, nullptr);
        if (custom_material_layout && vk_.destroy_descriptor_set_layout)
            vk_.destroy_descriptor_set_layout(device_, custom_material_layout, nullptr);
        if (custom_weather_layout && vk_.destroy_descriptor_set_layout)
            vk_.destroy_descriptor_set_layout(device_, custom_weather_layout, nullptr);
        error += ": " + vertex_name + " / " + fragment_name;
        return false;
    }
    GamePipeline game_pipeline;
    game_pipeline.handle = pipeline;
    if (!transparent && !hud && input_lighting_.geometry[0])
    {
        // Keep the ordinary pipeline usable if the optional variant fails.
        // Never bind a single-subpass pipeline in the combined render pass.
        std::string optional_error;
        if (!make_pipeline(device_, input_lighting_.pass, game_layout, vertex, fragment, flags, vk_,
                game_pipeline.input_handle, optional_error, "input game shader pair", stages.vertex_locations, stages))
        {
            game_pipeline.input_handle = VK_NULL_HANDLE;
            if (!reloading_game_pipelines_) input_lighting_.materials_ready = false;
        }
    }
    game_pipeline.layout = custom_pipeline_layout;
    game_pipeline.material_layout = custom_material_layout;
    game_pipeline.weather_layout = custom_weather_layout;
    game_pipeline.mode = mode;
    game_pipeline.hud = hud;
    game_pipeline.skinned = skinned;
    game_pipeline.instanced = instanced;
    game_pipeline.tree_wind = vertex_name.find("level_tree_w.vs") != std::string::npos;
    const auto fragment_contains = [&fragment_name](const char* name) {
        return fragment_name.find(name) != std::string::npos;
    };
    game_pipeline.geometry_environment = fragment_contains("level_environment.ps") ||
        fragment_contains("object_environment_opaque.ps") || fragment_contains("level_laemb_base.ps");
    game_pipeline.skinned_environment = fragment_contains("skinned_environment_opaque.ps");
    game_pipeline.forward_alpha_ref =
        (fragment_contains("particle_") && fragment_contains("_set.ps") && !fragment_contains("particle_screen_set.ps")) ||
        fragment_contains("world_set_blended.ps") || fragment_contains("model_set_blended.ps") ||
        fragment_contains("world_set_set_2r.ps") || fragment_contains("model_set_set_2r.ps") ||
        fragment_contains("world_set_blend_2r.ps") || fragment_contains("model_set_blend_2r.ps") ||
        fragment_contains("world_set_blend_4r.ps") || fragment_contains("model_set_blend_4r.ps") ||
        fragment_contains("model_set_alpha_add.ps") || fragment_contains("model_set_fog_blended.ps") ||
        fragment_contains("skinned_model_set_fog_blended.ps") || fragment_contains("object_wallmark_blended.ps") ||
        fragment_contains("level_fog.ps") || fragment_contains("glow_alpha_add.ps");
    game_pipeline.hull_name = stages.hull_name;
    game_pipeline.domain_name = stages.domain_name;
    game_pipeline.geometry_name = stages.geometry_name;
    game_pipeline.specialization_hash = stages.specialization_hash;
    game_pipeline.shader_fingerprint = stages.shader_fingerprint;
    game_pipeline.shader_variant_hash = stages.shader_variant_hash;
    for (size_t binding = 0; binding < stages.material_image_shapes.size(); ++binding)
    {
        const auto& shape = stages.material_image_shapes[binding];
        if (shape.dimension == ShaderImageDimension::Unknown)
            continue;
        const size_t count = std::max<size_t>(stages.material_descriptor_counts[binding], 1);
        if (count > stages.material_image_shapes.size() - binding)
        {
            game_pipeline.material_image_layout_valid = false;
            break;
        }
        for (size_t element = 0; element < count; ++element)
            game_pipeline.material_images.push_back({binding + element, shape});
    }
    game_pipeline.material_descriptor_counts = stages.material_descriptor_counts;
    game_pipeline.omit_weather = omit_weather;
    // Sparse mobile layouts still describe the same individual 2D textures.
    // The level table does not represent descriptor arrays or cube maps.
    game_pipeline.level_table_compatible = game_pipeline.material_image_layout_valid &&
        std::none_of(stages.material_descriptor_counts.begin(), stages.material_descriptor_counts.end(),
            [](uint32_t count) { return count > 1; }) &&
        std::all_of(game_pipeline.material_images.begin(), game_pipeline.material_images.end(), [](const auto& image) {
            return image.shape.dimension == ShaderImageDimension::TwoD && !image.shape.arrayed && !image.shape.multisampled;
        });
    game_pipeline.weather_image_shapes = stages.weather_image_shapes;
    game_pipeline.weather_descriptor_counts = stages.weather_descriptor_counts;
    registry.emplace(std::move(key), std::move(game_pipeline));
    error.clear();
    return true;
}

bool DeferredPass::pose_descriptor(VkBuffer pose, VkDeviceSize bytes, VkDescriptorSet &result, std::string &error)
{
    result = VK_NULL_HANDLE;
    if (!device_ || !pose_layout_ || !pool_ || !pose || !bytes)
    {
        error = "invalid Vulkan skeletal pose buffer";
        return false;
    }
    VkDescriptorSetAllocateInfo allocate{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    allocate.descriptorPool = pool_;
    allocate.descriptorSetCount = 1;
    allocate.pSetLayouts = &pose_layout_;
    if (vk_.allocate_descriptor_sets(device_, &allocate, &result) != VK_SUCCESS)
    {
        error = "Vulkan skeletal pose descriptor pool is exhausted";
        return false;
    }
    const VkDescriptorBufferInfo buffer{pose, 0, bytes};
    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = result;
    write.dstBinding = 0;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    write.pBufferInfo = &buffer;
    vk_.update_descriptor_sets(device_, 1, &write, 0, nullptr);
    error.clear();
    return true;
}

void DeferredPass::release_pose_descriptor(VkDescriptorSet &set)
{
    if (device_ && pool_ && set && vk_.free_descriptor_sets)
        vk_.free_descriptor_sets(device_, pool_, 1, &set);
    set = VK_NULL_HANDLE;
}

void DeferredPass::push_texture_matrices(const FrameRecordingContext &frame, VkPipelineLayout layout,
                                         const TextureMatrixSet *matrices, const float *normal_rows, bool tree_wave,
                                         bool detail_wave) const
{
    // Seven float4 rows: base UV, detail UV, environment UV/direction.
    float rows[28]{};
    rows[0] = rows[5] = rows[8] = rows[13] = rows[16] = rows[21] = rows[26] = 1.f;
    if (matrices)
        for (size_t slot = 0; slot < 3; ++slot)
        {
            if (!matrices->enabled[slot])
                continue;
            const auto result =
                matrices->values[slot].evaluate(Device.fTimeGlobal, reinterpret_cast<const float *>(&Device.mView));
            const size_t first = slot == 0 ? 0 : slot == 1 ? 2 : 4;
            for (size_t row = 0; row < (slot == 2 ? 3u : 2u); ++row)
                std::copy(result[row].begin(), result[row].end(), rows + (first + row) * 4);
            if (slot == 2 && matrices->values[slot].mode == 2)
                rows[27] = 1.f; // sphere reflection uses the world normal
        }
    // UV matrix rows use x, y and w (the coordinate's z is always zero).
    // Preserve the transform, including its translation in w, and carry
    // packed model hemi pairs in the unused z components of base U/V and detail U.
    for (unsigned axis = 0; axis < 3; ++axis)
        rows[axis * 4 + 2] =
            pack_model_hemi(normal_rows ? normal_rows[axis * 4 + 3] : -1.f, model_hemi_negative_[axis]);
    if (tree_wave) { rows[2] = tree_wind_.direction[0]; rows[6] = tree_wind_.direction[1]; }
    if (detail_wave) rows[2] = detail_wind_.phase;
    command_cache_.push_draw(vk_, frame.command_buffer, layout, game_stage_flags_,
                        128, sizeof(rows), rows);
    auto rotation = model_rotation_quaternion(normal_rows);
    if (tree_wave) std::copy_n(tree_wind_.wave, 4, rotation.begin());
    if (detail_wave) std::copy_n(detail_wind_.directions, 4, rotation.begin());
    command_cache_.push_draw(vk_, frame.command_buffer, layout, game_stage_flags_,
                        240, sizeof(rotation), rotation.data());
}

bool DeferredPass::record_skinned(const FrameRecordingContext &frame, VkBuffer vertices, VkBuffer indices,
                                  uint32_t index_count, const float (&mvp)[16], VkDescriptorSet material_set,
                                  VkDescriptorSet pose_set, uint32_t object_pose_index, SurfaceMode mode,
                                  bool hud, uint32_t first_index,
                                  const char *vertex_name, const char *fragment_name, float alpha_ref,
                                  const float *normal_rows, float detail_scale, const float *environment_camera,
                                  const TextureMatrixSet *matrices, uint64_t variant_hash) const
{
    command_cache_.invalidate();
    const auto *pair = game_pipeline(vertex_name, fragment_name, variant_hash);
    const bool use_forward_lighting = mode == SurfaceMode::Transparent && !hud;
    const bool combined = !hud && mode != SurfaceMode::Transparent &&
        input_geometry_ready(frame.render_pass, frame.image_index);
    if (!pair || !pair->skinned || pair->mode != mode || pair->hud != hud ||
        ((hud || mode == SurfaceMode::Transparent) ? !lighting_compatible(frame) :
            (combined ? !pair->input_handle : frame.render_pass != geometry_pass_)) ||
        !frame.command_buffer || !frame.extent.width || !frame.extent.height || !vertices || !indices || !index_count ||
        !material_set || !pose_set || !material_image_shapes_match(material_set, *pair) ||
        (use_forward_lighting &&
            (frame.image_index >= forward_sets_.size() || !forward_sets_[frame.image_index])))
        return false;
    const VkPipelineLayout layout = pair->layout ? pair->layout : skinned_layout_;
    const VkDescriptorSet draw_material_set = material_descriptor_set(material_set, pair);
    if (!draw_material_set)
        return false;
    if (pair->weather_layout && (!forward_weather_ ||
            !weather_image_shapes_match(forward_weather_, pair->weather_image_shapes,
                pair->weather_descriptor_counts)))
        return false;
    const VkDescriptorSet draw_weather_set = weather_descriptor_set(forward_weather_, pair);
    if (pair->weather_layout && !draw_weather_set)
        return false;
    vk_.cmd_bind_pipeline(frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
        combined ? pair->input_handle : pair->handle);
    viewport_scissor(frame, vk_);
    const VkDeviceSize offset = 0;
    vk_.cmd_bind_vertex_buffers(frame.command_buffer, 0, 1, &vertices, &offset);
    vk_.cmd_bind_index_buffer(frame.command_buffer, indices, 0, VK_INDEX_TYPE_UINT32);
    const VkDescriptorSet sets[]{draw_material_set, pose_set};
    vk_.cmd_bind_descriptor_sets(frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 2, sets, 0,
                                 nullptr);
    command_cache_.push_draw(vk_, frame.command_buffer, layout,
                        game_stage_flags_, 0, sizeof(mvp), mvp);
    const bool opaque_environment = mode == SurfaceMode::Opaque && pair->skinned_environment;
    push_surface(frame, layout, material_set, opaque_environment ? 96 : 80);
    if (opaque_environment)
    {
        const float origin[4]{};
        command_cache_.push_draw(vk_, frame.command_buffer, layout,
                            game_stage_flags_, 64, sizeof(origin),
                            environment_camera ? environment_camera : origin);
    }
    else
        command_cache_.push_draw(vk_, frame.command_buffer, layout,
                            game_stage_flags_, 68, sizeof(detail_scale),
                            &detail_scale);
    if (mode == SurfaceMode::AlphaTest ||
        (fragment_name &&
         (std::strstr(fragment_name, "world_set_blended.ps") || std::strstr(fragment_name, "model_set_blended.ps") ||
          std::strstr(fragment_name, "world_set_set_2r.ps") || std::strstr(fragment_name, "model_set_set_2r.ps") ||
          std::strstr(fragment_name, "world_set_blend_2r.ps") || std::strstr(fragment_name, "model_set_blend_2r.ps") ||
          std::strstr(fragment_name, "world_set_blend_4r.ps") || std::strstr(fragment_name, "model_set_blend_4r.ps") ||
          std::strstr(fragment_name, "model_set_alpha_add.ps") ||
          std::strstr(fragment_name, "model_set_fog_blended.ps") ||
          std::strstr(fragment_name, "skinned_model_set_fog_blended.ps") ||
          std::strstr(fragment_name, "object_wallmark_blended.ps") ||
          std::strstr(fragment_name, "glow_alpha_add.ps"))))
        command_cache_.push_draw(vk_, frame.command_buffer, layout,
                            game_stage_flags_, sizeof(mvp), sizeof(alpha_ref),
                            &alpha_ref);
    if (use_forward_lighting)
    {
        if (!vk_.buffered_draws)
            vk_.cmd_bind_descriptor_sets(frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 2, 1,
                &forward_sets_[frame.image_index], 0, nullptr);
        if (draw_weather_set)
            vk_.cmd_bind_descriptor_sets(frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 3, 1,
                                         &draw_weather_set, 0, nullptr);
    }
    push_texture_matrices(frame, layout, matrices);
    // Skinned shaders use the rotation from the pose instead of the rigid draw's quaternion.
    command_cache_.push_draw(vk_, frame.command_buffer, layout, game_stage_flags_,
                        skinned_object_pose_index_offset, sizeof(object_pose_index), &object_pose_index);
    if (mode != SurfaceMode::Transparent && !opaque_environment)
    {
        const bool hud_environment = hud && fragment_name && std::strstr(fragment_name, "hud_model_environment.ps");
        const Fvector& source = hud_environment ? Device.vCameraDirection : Device.vCameraPosition;
        const float camera[4]{source.x, source.y, source.z, hud_environment ? 0.f : 1.f};
        command_cache_.push_draw(vk_, frame.command_buffer, layout, game_stage_flags_, 112, sizeof(camera), camera);
    }
    if (!command_cache_.bind_draw(draw_uniforms(), frame, layout, 2))
        return false;
    vk_.cmd_draw_indexed(frame.command_buffer, index_count, 1, first_index, 0, 0);
    ++draw_calls_;
    triangles_ += index_count / 3;
    return true;
}

// Between frames, after all users of the old descriptors have retired.
// Keep the original sampler, layout and all aliases, including fallback
// bindings and compact shader variants. The owner patches bindless slots
// in place in this same transaction, so material indices remain valid.
void DeferredPass::replace_material_view(VkImageView previous, VkImageView next)
{
    if (!previous || !next || previous == next) return;
    for (auto& [set, images] : material_image_descriptors_)
    {
        bool changed = false;
        for (auto& image : images)
            if (image.imageView == previous)
            {
                image.imageView = next;
                changed = true;
            }
        if (!changed) continue;
        write_material_descriptor_set(set, base_material_counts_, images);
        refresh_material_descriptor_sets(set);
    }
}

void DeferredPass::update_material(VkDescriptorSet set, VkImageView view, VkSampler sampler)
{
    const VkDescriptorImageInfo image{sampler, view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = set;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    write.pImageInfo = &image;
    vk_.update_descriptor_sets(device_, 1, &write, 0, nullptr);
    std::array<VkImageView, SurfaceMaterialBaseTextureCount> base{};
    base.fill(view);
    update_terrain_material(set, base, sampler);
    std::array<VkImageView, SurfaceMaterialExtraTextureCount> fallback{};
    fallback.fill(view);
    update_surface_textures(set, fallback, sampler);
}

void DeferredPass::update_lightmapped_material(VkDescriptorSet set, VkImageView albedo, VkImageView lightmap,
                                               VkSampler sampler, VkSampler lightmap_sampler)
{
    if (!device_ || !set || !albedo || !lightmap)
        return;
    const VkDescriptorImageInfo images[]{
        {sampler, albedo, VK_IMAGE_LAYOUT_GENERAL},
        {lightmap_sampler ? lightmap_sampler : sampler, lightmap, VK_IMAGE_LAYOUT_GENERAL}};
    VkWriteDescriptorSet writes[2]{};
    for (uint32_t i = 0; i < 2; ++i)
    {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = set;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        writes[i].pImageInfo = &images[i];
    }
    vk_.update_descriptor_sets(device_, 2, writes, 0, nullptr);
    std::array<VkImageView, SurfaceMaterialBaseTextureCount> base{};
    base.fill(albedo);
    base[1] = lightmap;
    update_terrain_material(set, base, sampler, lightmap_sampler);
    std::array<VkImageView, SurfaceMaterialExtraTextureCount> fallback{};
    fallback.fill(albedo);
    update_surface_textures(set, fallback, sampler);
}

void DeferredPass::update_terrain_material(
    VkDescriptorSet set, const std::array<VkImageView, SurfaceMaterialBaseTextureCount> &views,
                                           VkSampler sampler, VkSampler lightmap_sampler)
{
    if (!device_ || !set)
        return;
    std::array<VkDescriptorImageInfo, 7> images{};
    std::array<VkWriteDescriptorSet, 7> writes{};
    uint32_t used = 0;
    for (uint32_t i = 0; i < views.size(); ++i)
    {
        images[i] = {i == 1 && lightmap_sampler ? lightmap_sampler : sampler, views[i], VK_IMAGE_LAYOUT_GENERAL};
        if (!base_material_counts_[i])
            continue;
        auto& write = writes[used++];
        write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        write.dstSet = set;
        write.dstBinding = i;
        write.descriptorCount = 1;
        write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        write.pImageInfo = &images[i];
    }
    vk_.update_descriptor_sets(device_, used, writes.data(), 0, nullptr);
    update_level_material_images(set, 0, images.data(), images.size());
    refresh_material_descriptor_sets(set);
}

bool DeferredPass::gbuffer(VkImageView albedo, VkImageView normal, VkImageView depth, VkImageView surface,
                           VkSampler sampler, VkDescriptorSet &set, std::string &error)
{
    if (!depth || !surface || !allocate(gbuffer_layout_, albedo, normal, sampler, set, error))
        return false;
    const VkDescriptorImageInfo images[]{{sampler, depth, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                                         {sampler, surface, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                                         {sampler, depth, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                                         {sampler, normal, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}};
    const uint32_t slots[]{2, 5, 8, 9};
    VkWriteDescriptorSet writes[4]{};
    for (uint32_t i = 0; i < 4; ++i)
    {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = set;
        writes[i].dstBinding = slots[i];
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        writes[i].descriptorCount = 1;
        writes[i].pImageInfo = &images[i];
    }
    vk_.update_descriptor_sets(device_, 4, writes, 0, nullptr);
    // Keep the additional descriptor valid until an RT visibility image is bound.
    bind_ray_visibility(set, depth, sampler);
    bind_indirect_light(set, depth, sampler);
    bind_rain_shadow(set, depth, sampler);
    return true;
}

bool DeferredPass::gbuffer_multisampled(VkImageView albedo, VkImageView normal, VkImageView depth,
                                        VkImageView surface, VkImageView resolved_depth,
                                        VkImageView resolved_normal, VkSampler sampler,
                                        VkDescriptorSet &set, std::string &error)
{
    if (!albedo || !normal || !depth || !surface || !resolved_depth || !resolved_normal || !sampler ||
        !allocate(gbuffer_layout_, albedo, normal, sampler, set, error))
        return false;
    const VkDescriptorImageInfo images[]{{sampler, depth, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL},
                                         {sampler, surface, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                                         {sampler, resolved_depth, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                                         {sampler, resolved_normal, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}};
    const uint32_t slots[]{2, 5, 8, 9};
    VkWriteDescriptorSet writes[4]{};
    for (uint32_t i = 0; i < 4; ++i)
    {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = set;
        writes[i].dstBinding = slots[i];
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        writes[i].descriptorCount = 1;
        writes[i].pImageInfo = &images[i];
    }
    vk_.update_descriptor_sets(device_, 4, writes, 0, nullptr);
    bind_ray_visibility(set, resolved_depth, sampler);
    bind_indirect_light(set, resolved_depth, sampler);
    bind_rain_shadow(set, resolved_depth, sampler);
    multisampled_gbuffer_sets_.insert(set);
    error.clear();
    return true;
}

void DeferredPass::pair_gbuffer_sets(VkDescriptorSet resolved_set, VkDescriptorSet multisampled_set)
{
    if (resolved_set && multisampled_gbuffer_sets_.count(multisampled_set))
        gbuffer_msaa_pairs_[resolved_set] = multisampled_set;
}

void DeferredPass::bind_ray_visibility(VkDescriptorSet set, VkImageView view, VkSampler sampler)
{
    if (!set || !view || !sampler) return;
    const VkDescriptorImageInfo image{sampler, view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkWriteDescriptorSet writes[2]{};
    uint32_t count = 1;
    writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[0].dstSet = set;
    writes[0].dstBinding = 6;
    writes[0].descriptorCount = 1;
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[0].pImageInfo = &image;
    if (const auto pair = gbuffer_msaa_pairs_.find(set); pair != gbuffer_msaa_pairs_.end())
    {
        writes[1] = writes[0];
        writes[1].dstSet = pair->second;
        count = 2;
    }
    vk_.update_descriptor_sets(device_, count, writes, 0, nullptr);
}

void DeferredPass::bind_indirect_light(VkDescriptorSet set, VkImageView view, VkSampler sampler)
{
    if (!set || !view || !sampler) return;
    const VkDescriptorImageInfo image{sampler, view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkWriteDescriptorSet writes[2]{};
    uint32_t count = 1;
    writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[0].dstSet = set;
    writes[0].dstBinding = 7;
    writes[0].descriptorCount = 1;
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[0].pImageInfo = &image;
    if (const auto pair = gbuffer_msaa_pairs_.find(set); pair != gbuffer_msaa_pairs_.end())
    {
        writes[1] = writes[0];
        writes[1].dstSet = pair->second;
        count = 2;
    }
    vk_.update_descriptor_sets(device_, count, writes, 0, nullptr);
}

void DeferredPass::bind_sun_shadow(VkDescriptorSet set, VkImageView view, VkSampler sampler, VkBuffer uniform)
{
    if (!set || !view || !sampler || !uniform)
        return;
    const VkDescriptorImageInfo image{sampler, view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
    const VkDescriptorBufferInfo buffer{uniform, 0, sizeof(SunShadowUniform)};
    VkWriteDescriptorSet writes[4]{};
    uint32_t count = 2;
    for (uint32_t i = 0; i < count; ++i)
    {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = set;
        writes[i].descriptorCount = 1;
    }
    writes[0].dstBinding = 3;
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[0].pImageInfo = &image;
    writes[1].dstBinding = 4;
    writes[1].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    writes[1].pBufferInfo = &buffer;
    if (const auto pair = gbuffer_msaa_pairs_.find(set); pair != gbuffer_msaa_pairs_.end())
    {
        writes[2] = writes[0];
        writes[2].dstSet = pair->second;
        writes[3] = writes[1];
        writes[3].dstSet = pair->second;
        count = 4;
    }
    vk_.update_descriptor_sets(device_, count, writes, 0, nullptr);
}

void DeferredPass::bind_rain_shadow(VkDescriptorSet set, VkImageView view, VkSampler sampler)
{
    if (!set || !view || !sampler)
        return;
    const VkDescriptorImageInfo image{sampler, view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
    VkWriteDescriptorSet writes[2]{};
    writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[0].dstSet = set;
    writes[0].dstBinding = 10;
    writes[0].descriptorCount = 1;
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[0].pImageInfo = &image;
    uint32_t count = 1;
    if (const auto pair = gbuffer_msaa_pairs_.find(set); pair != gbuffer_msaa_pairs_.end())
    {
        writes[1] = writes[0];
        writes[1].dstSet = pair->second;
        count = 2;
    }
    vk_.update_descriptor_sets(device_, count, writes, 0, nullptr);
}

bool DeferredPass::local_light_set(VkImageView shadow_array, VkImageView static_shadow_array, VkSampler sampler,
                                   VkBuffer uniform, VkDeviceSize offset,
                                   VkDeviceSize range, VkDescriptorSet &set, std::string &error, VkImageView projection)
{
    set = VK_NULL_HANDLE;
    if (!pool_ || !shadow_array || !static_shadow_array || !sampler || !uniform || !range || !projection)
    {
        error = "local light needs shadow array, projection texture and uniform buffer";
        return false;
    }
    VkDescriptorSetAllocateInfo allocation{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    allocation.descriptorPool = pool_;
    allocation.descriptorSetCount = 1;
    allocation.pSetLayouts = &local_set_layout_;
    if (vk_.allocate_descriptor_sets(device_, &allocation, &set) != VK_SUCCESS)
    {
        error = "local light descriptor pool exhausted";
        return false;
    }
    const VkDescriptorImageInfo image{sampler, shadow_array, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo static_image{sampler, static_shadow_array, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
    const VkDescriptorBufferInfo buffer{uniform, offset, range};
    VkWriteDescriptorSet writes[3]{};
    for (auto &write : writes)
    {
        write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        write.dstSet = set;
        write.descriptorCount = 1;
    }
    writes[0].dstBinding = 0;
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[0].pImageInfo = &image;
    writes[1].dstBinding = 1;
    writes[1].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    writes[1].pBufferInfo = &buffer;
    writes[2].dstBinding = 3;
    writes[2].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[2].pImageInfo = &static_image;
    vk_.update_descriptor_sets(device_, std::size(writes), writes, 0, nullptr);
    if (projection)
        update_light_projection(set, projection, sampler);
    error.clear();
    return true;
}

void DeferredPass::update_light_projection(VkDescriptorSet set, VkImageView projection, VkSampler sampler)
{
    const VkDescriptorImageInfo image{sampler, projection, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = set;
    write.dstBinding = 2;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    write.pImageInfo = &image;
    vk_.update_descriptor_sets(device_, 1, &write, 0, nullptr);
}

bool DeferredPass::water_set(uint32_t image_index, VkImageView refraction, VkImageView distortion_field, VkImageView depth,
                             VkSampler sampler, VkSampler depth_sampler, VkBuffer scene_uniform,
                             std::string &error, VkImageView reflection)
{
    if (!pool_ || !refraction || !distortion_field || !depth || !sampler || !depth_sampler || !scene_uniform ||
        image_index >= 16)
    {
        error = "water needs a scene snapshot, distortion field and opaque depth";
        return false;
    }
    if (water_sets_.size() <= image_index)
        water_sets_.resize(image_index + 1);
    VkDescriptorSet &set = water_sets_[image_index];
    // Switching reflection modes only changes the image bound at slot 4.
    // The owner retires all frame references before rewriting this set.
    if (!set)
    {
        VkDescriptorSetAllocateInfo allocation{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        allocation.descriptorPool = pool_;
        allocation.descriptorSetCount = 1;
        allocation.pSetLayouts = &water_set_layout_;
        if (vk_.allocate_descriptor_sets(device_, &allocation, &set) != VK_SUCCESS)
        {
            error = "water descriptor pool exhausted";
            return false;
        }
    }
    const VkImageView views[]{refraction, distortion_field, depth, reflection ? reflection : refraction};
    VkDescriptorImageInfo images[4]{};
    VkWriteDescriptorSet writes[5]{};
    for (uint32_t i = 0; i < std::size(views); ++i)
    {
        images[i] = {i == 2 ? depth_sampler : sampler, views[i], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = set;
        writes[i].dstBinding = i == 3 ? 4 : i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        writes[i].pImageInfo = &images[i];
    }
    const VkDescriptorBufferInfo buffer{scene_uniform, 0, WaterUniformRange};
    writes[4].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[4].dstSet = set;
    writes[4].dstBinding = 3;
    writes[4].descriptorCount = 1;
    writes[4].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    writes[4].pBufferInfo = &buffer;
    vk_.update_descriptor_sets(device_, std::size(writes), writes, 0, nullptr);
    error.clear();
    return true;
}

void DeferredPass::release_water_sets()
{
    for (auto &set : water_sets_)
        release_gbuffer(set);
    water_sets_.clear();
}

bool DeferredPass::initialize_water_reflection(VkRenderPass target, VkShaderModule vertex, VkShaderModule skin,
    VkShaderModule fragment, std::string& error)
{
    release_water_reflection();
    constexpr auto flags = PipelineFlag::Geometry | PipelineFlag::Reflection;
    if (!make_pipeline(device_, target, geometry_layout_, vertex, fragment, flags, vk_,
            water_reflection_, error, "planar water reflection", vertex_inputs::Reflection) ||
        !make_pipeline(device_, target, skinned_layout_, skin, fragment, flags | PipelineFlag::Skinned, vk_,
            water_reflection_skin_, error, "skinned planar water reflection", vertex_inputs::ReflectionSkin))
    {
        release_water_reflection();
        return false;
    }
    water_reflection_pass_ = target;
    return true;
}

void DeferredPass::release_water_reflection()
{
    if (water_reflection_) vk_.destroy_pipeline(device_, water_reflection_, nullptr);
    if (water_reflection_skin_) vk_.destroy_pipeline(device_, water_reflection_skin_, nullptr);
    water_reflection_ = water_reflection_skin_ = VK_NULL_HANDLE;
    water_reflection_pass_ = VK_NULL_HANDLE;
}

void DeferredPass::set_water_reflection_lighting(const float* ambient, const float* hemi, const DeferredLight& light) const
{
    for (size_t i = 0; i < 3; ++i)
    {
        water_reflection_lighting_[i] = std::clamp(ambient[i] + .65f * hemi[i], .04f, 1.f);
        water_reflection_lighting_[4 + i] = -light.direction_ambient[i];
        water_reflection_lighting_[8 + i] = light.color[i] * .60f;
    }
}

void DeferredPass::configure_draw_uniforms(const VkPhysicalDeviceMemoryProperties& memory,
    const BufferResourceDispatch& buffers)
{
    if (!vk_.buffered_draws)
        return;
    draw_memory_ = memory;
    draw_buffers_ = buffers;
    draw_binding_.layout = forward_layout_;
    draw_binding_.bind = [this](const FrameRecordingContext& frame, VkPipelineLayout layout,
        uint32_t set, const void* data) {
        if (frame.image_index >= draw_images_.size())
            return false;
        auto& image = draw_images_[frame.image_index];
        const size_t page_index = image.used / DrawsPerPage;
        if (page_index == image.pages.size())
        {
            std::string error;
            if (!add_draw_page(image, error))
            {
                Msg("! [renderer-vulkan] draw uniform allocation failed: %s", error.c_str());
                return false;
            }
        }
        auto& page = image.pages[page_index];
        const uint32_t offset = uint32_t(image.used++ % DrawsPerPage) * DrawStride;
        std::memcpy(static_cast<uint8_t*>(page.buffer.mapped_data()) + offset, data, DrawStride);
        vk_.cmd_bind_descriptor_sets(frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
            layout, set, 1, &page.set, 1, &offset);
        return true;
    };
}

bool DeferredPass::add_draw_page(DrawImage& image, std::string& error)
{
    DrawPage page;
    if (!page.buffer.initialize(device_, DrawStride * DrawsPerPage, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            draw_memory_, draw_buffers_, error) || !allocate_set(forward_layout_, page.set, error))
        return false;
    const VkDescriptorBufferInfo infos[]{{image.lights, 0, sizeof(ForwardLightUniform)},
        {page.buffer.handle(), 0, DrawStride}};
    VkWriteDescriptorSet writes[2]{};
    for (uint32_t i = 0; i < 2; ++i)
    {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = page.set;
        writes[i].dstBinding = i;
        writes[i].descriptorType = i ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC : VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        writes[i].descriptorCount = 1;
        writes[i].pBufferInfo = &infos[i];
    }
    vk_.update_descriptor_sets(device_, 2, writes, 0, nullptr);
    image.pages.push_back(std::move(page));
    return true;
}

bool DeferredPass::forward_set(uint32_t image, VkBuffer buffer, std::string &error)
{
    if (!pool_ || !forward_layout_ || !buffer || image >= 16)
    {
        error = "invalid forward light uniform";
        return false;
    }
    if (forward_sets_.size() <= image)
        forward_sets_.resize(image + 1);
    if (vk_.buffered_draws)
    {
        if (draw_images_.size() <= image)
            draw_images_.resize(image + 1);
        auto& state = draw_images_[image];
        for (auto& page : state.pages)
            release_gbuffer(page.set);
        state = {};
        state.lights = buffer;
        forward_sets_[image] = VK_NULL_HANDLE;
        if (!add_draw_page(state, error))
            return false;
        forward_sets_[image] = state.pages.front().set;
        return true;
    }
    release_gbuffer(forward_sets_[image]);
    VkDescriptorSetAllocateInfo allocation{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    allocation.descriptorPool = pool_;
    allocation.descriptorSetCount = 1;
    allocation.pSetLayouts = &forward_layout_;
    VkDescriptorSet &set = forward_sets_[image];
    if (vk_.allocate_descriptor_sets(device_, &allocation, &set) != VK_SUCCESS)
    {
        error = "forward light descriptor pool exhausted";
        return false;
    }
    const VkDescriptorBufferInfo info{buffer, 0, sizeof(ForwardLightUniform)};
    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = set;
    write.dstBinding = 0;
    write.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    write.descriptorCount = 1;
    write.pBufferInfo = &info;
    vk_.update_descriptor_sets(device_, 1, &write, 0, nullptr);
    error.clear();
    return true;
}

void DeferredPass::release_forward_sets()
{
    if (draw_images_.empty())
    {
        for (auto &set : forward_sets_)
            release_gbuffer(set);
    }
    else
    {
        for (auto& image : draw_images_)
            for (auto& page : image.pages)
                release_gbuffer(page.set);
        draw_images_.clear();
    }
    forward_sets_.clear();
}

bool DeferredPass::weather_set(VkImageView sky_a, VkImageView sky_b, VkImageView clouds_a, VkImageView clouds_b,
                               VkImageView environment_a, VkImageView environment_b, VkSampler sampler,
                               VkDescriptorSet &set, const std::array<ShaderImageShape, 6>& image_shapes,
                               std::string &error)
{
    set = VK_NULL_HANDLE;
    if (!pool_ || !sampler || !sky_a || !sky_b || !clouds_a || !clouds_b || !environment_a || !environment_b)
    {
        error = "weather requires sky, environment and cloud textures";
        return false;
    }
    VkDescriptorSetAllocateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    info.descriptorPool = pool_;
    info.descriptorSetCount = 1;
    info.pSetLayouts = &weather_set_layout_;
    if (vk_.allocate_descriptor_sets(device_, &info, &set) != VK_SUCCESS)
    {
        error = "weather descriptor pool is exhausted";
        return false;
    }
    const VkImageView views[]{sky_a, sky_b, clouds_a, clouds_b, environment_a, environment_b};
    std::array<VkDescriptorImageInfo, 6> images{};
    VkWriteDescriptorSet writes[6]{};
    for (uint32_t i = 0; i < 6; ++i)
    {
        images[i] = {sampler, views[i], VK_IMAGE_LAYOUT_GENERAL};
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = set;
        writes[i].dstBinding = i;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        writes[i].descriptorCount = 1;
        writes[i].pImageInfo = &images[i];
    }
    vk_.update_descriptor_sets(device_, 6, writes, 0, nullptr);
    weather_image_descriptors_[set] = images;
    weather_image_shapes_[set] = image_shapes;
    error.clear();
    return true;
}

void DeferredPass::release_gbuffer(VkDescriptorSet &set)
{
    release_material_descriptor_sets(set);
    surface_parameters_.erase(set);
    if (material_image_shapes_.erase(set))
        ++material_generation_;
    level_material_change_ += material_image_descriptors_.erase(set);
    level_material_revisions_.erase(set);
    weather_image_descriptors_.erase(set);
    weather_image_shapes_.erase(set);
    VkDescriptorSet paired{};
    if (const auto found = gbuffer_msaa_pairs_.find(set); found != gbuffer_msaa_pairs_.end())
    {
        paired = found->second;
        multisampled_gbuffer_sets_.erase(paired);
        gbuffer_msaa_pairs_.erase(found);
    }
    else if (multisampled_gbuffer_sets_.erase(set))
    {
        for (auto it = gbuffer_msaa_pairs_.begin(); it != gbuffer_msaa_pairs_.end(); ++it)
            if (it->second == set)
            {
                paired = it->first;
                gbuffer_msaa_pairs_.erase(it);
                break;
            }
    }
    if (device_ && pool_ && set && vk_.free_descriptor_sets)
    {
        if (paired)
        {
            VkDescriptorSet sets[]{set, paired};
            vk_.free_descriptor_sets(device_, pool_, 2, sets);
        }
        else
            free_material_set(set);
    }
    set = VK_NULL_HANDLE;
}

uint32_t DeferredPass::cluster_count_limit() const
{
    return vk_.cmd_draw_indexed_indirect_count && vk_.multi_draw_indirect ?
        (std::min)(vk_.max_draw_indirect_count, ClusterVisibility::MaxBatch) : 0;
}

bool DeferredPass::record_geometry(const FrameRecordingContext &frame, VkBuffer vertices, IndexBufferBinding indices,
                                   uint32_t index_count, const float (&mvp)[16], VkDescriptorSet material_set,
                                   SurfaceMode mode, uint32_t first_index, const char *vertex_name,
                                   const char *fragment_name, float alpha_ref, const float *normal_rows,
                                   float terrain_scale, const float *environment_camera,
                                   const float *environment_factor, int32_t vertex_base,
                                   const TextureMatrixSet *matrices, VkBuffer instances, uint32_t instance_count,
                                   VkBuffer indirect_commands, VkDeviceSize indirect_offset,
                                   uint32_t indirect_draw_count, uint64_t variant_hash,
                                   GeometryPipelineRef* pipeline_ref, VkDeviceSize compact_offset) const
{
    const auto* pair = geometry_pipeline(vertex_name, fragment_name, variant_hash, pipeline_ref);
    const bool instanced = pair && pair->instanced;
    if (instanced != bool(instances) || !instance_count)
        return false;
    if ((indirect_commands && (!vk_.cmd_draw_indexed_indirect || !indirect_draw_count)) ||
        (!indirect_commands && indirect_draw_count))
        return false;
    if (mode == SurfaceMode::Transparent)
        return false;
    const bool combined = input_geometry_ready(frame.render_pass, frame.image_index);
    VkPipeline pipeline = combined ? input_lighting_.geometry[mode == SurfaceMode::AlphaTest] :
        (mode == SurfaceMode::AlphaTest ? alpha_test_ : geometry_);
    if (vertex_name || fragment_name)
    {
        if (!pair || pair->mode != mode || pair->hud || pair->skinned)
            return false;
        pipeline = combined ? pair->input_handle : pair->handle;
    }
    if (!pipeline || (!combined && frame.render_pass != geometry_pass_) || !frame.command_buffer || !frame.extent.width ||
        !frame.extent.height || !vertices || !indices || (!index_count && !indirect_commands) || !material_set)
        return false;
    if (!combined && level_bindless_frame_ && pair && !indirect_commands &&
        !instances && instance_count == 1 && !normal_rows && !pair->specialization_hash &&
        pair->level_table_compatible && pair->hull_name.empty() && pair->domain_name.empty() &&
        pair->geometry_name.empty() && !frame.pass_begin_probe &&
        try_level_bindless(frame, vertices, indices, index_count, first_index, vertex_base, mvp,
            vertex_name, fragment_name, material_set, alpha_ref, terrain_scale, matrices))
    {
        ++draw_calls_;
        triangles_ += index_count / 3;
        return true;
    }
    const VkPipelineLayout layout = pair && pair->layout ? pair->layout : geometry_layout_;
    const VkDescriptorSet draw_material_set = geometry_material(material_set, pair, pipeline_ref);
    if (!draw_material_set)
        return false;
    if (instances || indirect_commands)
        command_cache_.flush_draws();
    command_cache_.bind(vk_, frame, pipeline, layout, vertices, indices, draw_material_set);
    command_cache_.push_draw(vk_, frame.command_buffer, layout,
                        game_stage_flags_, 0, sizeof(mvp), mvp);
    const bool environment_variant = pair && pair->geometry_environment;
    push_surface(frame, layout, material_set, environment_variant ? 96 : 80);
    if (mode == SurfaceMode::AlphaTest)
        command_cache_.push_draw(vk_, frame.command_buffer, layout,
                            game_stage_flags_, sizeof(mvp), sizeof(alpha_ref),
                            &alpha_ref);
    if (!environment_variant)
        command_cache_.push_draw(vk_, frame.command_buffer, layout,
                            game_stage_flags_, sizeof(mvp) + sizeof(alpha_ref),
                            sizeof(terrain_scale), &terrain_scale);
    if (environment_variant)
    {
        const float zero_camera[4]{};
        command_cache_.push_draw(vk_, frame.command_buffer, layout,
                            game_stage_flags_, 64, sizeof(zero_camera),
                            environment_camera ? environment_camera : zero_camera);
        if (environment_factor)
            command_cache_.push_draw(vk_, frame.command_buffer, layout,
                                game_stage_flags_, 80, sizeof(float) * 4,
                                environment_factor);
    }
    push_texture_matrices(frame, layout, matrices, normal_rows, pair && pair->tree_wind, instanced);
    if (!environment_variant)
    {
        const float camera[4]{Device.vCameraPosition.x, Device.vCameraPosition.y, Device.vCameraPosition.z, 1.f};
        command_cache_.push_draw(vk_, frame.command_buffer, layout, game_stage_flags_, 112, sizeof(camera), camera);
    }
    if (vk_.buffered_draws && !pair)
        command_cache_.push(vk_, frame.command_buffer, layout, game_stage_flags_, 0, sizeof(mvp), mvp);
    if (!command_cache_.bind_draw(draw_uniforms(), frame, layout, 1))
        return false;
    if (instances)
    {
        const VkDeviceSize offset = 0;
        vk_.cmd_bind_vertex_buffers(frame.command_buffer, 1, 1, &instances, &offset);
    }
    if (indirect_commands)
    {
        const bool compact = compact_offset != VK_WHOLE_SIZE && mode == SurfaceMode::Opaque &&
            !instances && cluster_count_limit() > 1;
        const uint32_t max_count = compact ? cluster_count_limit() :
            (vk_.multi_draw_indirect ? std::max(vk_.max_draw_indirect_count, 1u) : 1u);
        for (uint32_t first = 0; first < indirect_draw_count;)
        {
            const uint32_t count = std::min(indirect_draw_count - first, max_count);
            if (compact)
            {
                const auto offset = compact_offset + sizeof(uint32_t);
                vk_.cmd_draw_indexed_indirect_count(frame.command_buffer, indirect_commands, offset,
                    indirect_commands, compact_offset, count, ClusterVisibility::CompactStride);
                compact_offset = offset + count * ClusterVisibility::CompactStride;
            }
            else
                vk_.cmd_draw_indexed_indirect(frame.command_buffer, indirect_commands,
                    indirect_offset + VkDeviceSize(first) * sizeof(VkDrawIndexedIndirectCommand), count,
                    sizeof(VkDrawIndexedIndirectCommand));
            first += count;
        }
    }
    else
        command_cache_.draw_indexed(vk_, frame.command_buffer, index_count, instance_count,
            first_index, vertex_base, effective_level_indirect_batch() && !instances);
    ++draw_calls_;
    if (!indirect_commands)
        triangles_ += index_count / 3 * instance_count;
    return true;
}

bool DeferredPass::record_sun_shadow(const FrameRecordingContext &frame, VkBuffer vertices, IndexBufferBinding indices,
                                     uint32_t index_count, const float (&mvp)[16], VkDescriptorSet material,
                                     bool alpha_test, uint32_t first_index, float alpha_ref, int32_t vertex_base,
                                     VkDescriptorSet pose, bool tree_wave, const TextureMatrixSet* matrices,
                                     VkBuffer indirect_commands, VkDeviceSize indirect_offset,
                                     uint32_t indirect_draw_count, uint32_t indirect_triangles,
                                     VkBuffer detail_instances, uint32_t instance_count, uint32_t first_instance) const
{
    if (detail_instances && (pose || tree_wave || !alpha_test || !instance_count || frame.reflection_capture ||
            frame.render_pass == water_reflection_pass_))
        return false;
    if (water_reflection_pass_ && (frame.render_pass == water_reflection_pass_ || frame.reflection_capture))
    {
        if (!vertices || !indices || !material || !index_count || indirect_commands)
            return false;
        const auto pipeline = pose ? water_reflection_skin_ : water_reflection_;
        const auto layout = pose ? skinned_layout_ : geometry_layout_;
        require_material(material);
        command_cache_.bind(vk_, frame, pipeline, layout, vertices, indices, material);
        command_cache_.push(vk_, frame.command_buffer, layout, game_stage_flags_, 0, sizeof(mvp), mvp);
        const float cutoff = alpha_test ? alpha_ref : 0.f;
        command_cache_.push(vk_, frame.command_buffer, layout, game_stage_flags_, 64, sizeof(cutoff), &cutoff);
        command_cache_.push(vk_, frame.command_buffer, layout, game_stage_flags_, 80,
            sizeof(water_reflection_lighting_), water_reflection_lighting_.data());
        if (pose)
            vk_.cmd_bind_descriptor_sets(frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 1, 1, &pose, 0,
                nullptr);
        vk_.cmd_draw_indexed(frame.command_buffer, index_count, 1, first_index, vertex_base, 0);
        ++draw_calls_;
        triangles_ += index_count / 3;
        return true;
    }
    const auto& pipelines = frame.render_pass != shadow_pass_ && auxiliary_shadow_pipelines_.opaque ?
        auxiliary_shadow_pipelines_ : shadow_pipelines_;
    const VkPipeline pipeline = detail_instances ? pipelines.detail_cutout :
        pose ? (alpha_test ? pipelines.skin_cutout : pipelines.skin_opaque) :
        tree_wave ? (alpha_test ? pipelines.wind_cutout : pipelines.wind_opaque) :
                    (alpha_test ? pipelines.cutout : pipelines.opaque);
    const auto layout = pose ? skinned_layout_ : geometry_layout_;
    if (!pipeline || !frame.command_buffer ||
        (frame.render_pass != shadow_pass_ && frame.render_pass != local_shadow_pass_ &&
         frame.render_pass != local_shadow_graph_pass_ && frame.render_pass != local_shadow_cache_pass_ &&
         frame.render_pass != rain_shadow_pass_ && frame.render_pass != hud_shadow_.depth_pass &&
         frame.render_pass != vsm_shadow_pass_ && frame.render_pass != vsm_dynamic_shadow_pass_) || !vertices || !indices ||
        (alpha_test && !material) || (!index_count && !indirect_commands) ||
        (indirect_commands && (!vk_.cmd_draw_indexed_indirect || !indirect_draw_count)) ||
        (!indirect_commands && indirect_draw_count))
        return false;
    if (alpha_test) require_material(material);
    command_cache_.bind(vk_, frame, pipeline, layout, vertices, indices, alpha_test ? material : VK_NULL_HANDLE,
        detail_instances);
    command_cache_.push(vk_, frame.command_buffer, layout, game_stage_flags_, 0,
                        sizeof(mvp), mvp);
    if (alpha_test)
    {
        // Depth cutouts only use the two base UV rows. Their unused z
        // components carry wind, just like the full material transform.
        float rows[8]{1.f, 0.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f};
        if (matrices && matrices->enabled[0])
        {
            const auto base = matrices->values[0].evaluate(Device.fTimeGlobal,
                reinterpret_cast<const float*>(&Device.mView));
            std::copy_n(base[0].begin(), 4, rows);
            std::copy_n(base[1].begin(), 4, rows + 4);
        }
        if (detail_instances)
        {
            rows[2] = detail_wind_.phase;
            command_cache_.push(vk_, frame.command_buffer, layout, game_stage_flags_, 112,
                sizeof(detail_wind_.directions), detail_wind_.directions);
        }
        else if (tree_wave && !pose)
        {
            rows[2] = tree_wind_.direction[0];
            rows[6] = tree_wind_.direction[1];
        }
        command_cache_.push(vk_, frame.command_buffer, layout, game_stage_flags_, 80, sizeof(rows), rows);
        command_cache_.push(vk_, frame.command_buffer, layout, game_stage_flags_, 64, sizeof(alpha_ref), &alpha_ref);
    }
    else if (tree_wave && !pose)
    {
        command_cache_.push(vk_, frame.command_buffer, layout, game_stage_flags_, 88, sizeof(float),
            &tree_wind_.direction[0]);
        command_cache_.push(vk_, frame.command_buffer, layout, game_stage_flags_, 104, sizeof(float),
            &tree_wind_.direction[1]);
    }
    if (tree_wave && !pose)
        command_cache_.push(vk_, frame.command_buffer, layout, game_stage_flags_, 112, sizeof(tree_wind_.wave),
            tree_wind_.wave);
    if (pose)
        vk_.cmd_bind_descriptor_sets(frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 1, 1, &pose, 0,
                                     nullptr);
    if (indirect_commands)
    {
        const uint32_t max_count = vk_.multi_draw_indirect ? std::max(vk_.max_draw_indirect_count, 1u) : 1u;
        for (uint32_t first = 0; first < indirect_draw_count;)
        {
            const uint32_t count = std::min(indirect_draw_count - first, max_count);
            vk_.cmd_draw_indexed_indirect(frame.command_buffer, indirect_commands,
                indirect_offset + VkDeviceSize(first) * sizeof(VkDrawIndexedIndirectCommand), count,
                sizeof(VkDrawIndexedIndirectCommand));
            first += count;
        }
    }
    else
        vk_.cmd_draw_indexed(frame.command_buffer, index_count, instance_count, first_index, vertex_base, first_instance);
    ++draw_calls_;
    triangles_ += indirect_commands ? indirect_triangles : (index_count / 3) * instance_count;
    return true;
}

bool DeferredPass::record_transparent(const FrameRecordingContext &frame, VkBuffer vertices, IndexBufferBinding indices,
                                      uint32_t index_count, const float (&mvp)[16], VkDescriptorSet material_set,
                                      uint32_t first_index, const char *vertex_name, const char *fragment_name,
                                      const char **failure, float alpha_ref, const float *normal_rows,
                                      float detail_scale, int32_t vertex_base, const TextureMatrixSet *matrices,
                                      uint64_t variant_hash, VkBuffer instances, VkDeviceSize instance_offset,
                                      GeometryPipelineRef* pipeline_ref) const
{
    const auto reject = [failure](const char *reason) {
        if (failure)
            *failure = reason;
        return false;
    };
    const auto* pair = geometry_pipeline(vertex_name, fragment_name, variant_hash, pipeline_ref);
    const bool instanced = pair ? pair->instanced : vertex_name && instanced_game_vertex(vertex_name);
    if (instanced != bool(instances) || (!instances && instance_offset) ||
        instance_offset % sizeof(DetailInstance))
        return reject("incompatible instance buffer or offset");
    VkPipeline pipeline = transparent_;
    if (vertex_name || fragment_name)
    {
        if (!pair || pair->mode != SurfaceMode::Transparent || pair->hud || pair->skinned)
            return reject("incompatible shader pair");
        pipeline = pair->handle;
    }
    if (!pipeline)
        return reject("missing pipeline");
    if (!lighting_compatible(frame))
        return reject("incompatible render pass");
    if (!frame.command_buffer)
        return reject("missing command buffer");
    if (!frame.extent.width || !frame.extent.height)
        return reject("empty frame extent");
    if (!vertices)
        return reject("missing vertex buffer");
    if (!indices)
        return reject("missing index buffer");
    if (!index_count)
        return reject("empty index window");
    if (!material_set)
        return reject("missing material descriptor");
    // A rejected draw must not leave half-recorded commands in the frame.
    // Check the forward set before binding the pipeline or issuing writes.
    if ((vertex_name || fragment_name) &&
        (frame.image_index >= forward_sets_.size() || !forward_sets_[frame.image_index]))
        return reject("missing forward lighting descriptor");
    if (pair && pair->weather_layout && (!forward_weather_ ||
            !weather_image_shapes_match(forward_weather_, pair->weather_image_shapes,
                pair->weather_descriptor_counts)))
        return reject("weather image views do not match shader descriptor array");
    const VkPipelineLayout layout = pair && pair->layout ? pair->layout : geometry_layout_;
    const VkDescriptorSet draw_material_set = geometry_material(material_set, pair, pipeline_ref, failure);
    if (!draw_material_set)
        return false;
    const VkDescriptorSet draw_weather_set = weather_descriptor_set(forward_weather_, pair);
    if (pair && pair->weather_layout && !draw_weather_set)
        return reject("failed to allocate weather descriptor array set");
    command_cache_.bind(vk_, frame, pipeline, layout, vertices, indices, draw_material_set);
    command_cache_.push_draw(vk_, frame.command_buffer, layout,
                        game_stage_flags_, 0, sizeof(mvp), mvp);
    push_surface(frame, layout, material_set);
    command_cache_.push_draw(vk_, frame.command_buffer, layout,
                        game_stage_flags_, 68, sizeof(detail_scale),
                        &detail_scale);
    if (pair && pair->forward_alpha_ref)
        command_cache_.push_draw(vk_, frame.command_buffer, layout,
                            game_stage_flags_, sizeof(mvp), sizeof(alpha_ref),
                            &alpha_ref);
    if (vertex_name || fragment_name)
    {
        if (!vk_.buffered_draws)
            vk_.cmd_bind_descriptor_sets(frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 1, 1,
                &forward_sets_[frame.image_index], 0, nullptr);
        if (draw_weather_set)
            vk_.cmd_bind_descriptor_sets(frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 2, 1,
                                         &draw_weather_set, 0, nullptr);
    }
    push_texture_matrices(frame, layout, matrices, normal_rows, false, instanced);
    if (instances)
        vk_.cmd_bind_vertex_buffers(frame.command_buffer, 1, 1, &instances, &instance_offset);
    if (vk_.buffered_draws && !pair)
        command_cache_.push(vk_, frame.command_buffer, layout, game_stage_flags_, 0, sizeof(mvp), mvp);
    if (!command_cache_.bind_draw(draw_uniforms(), frame, layout, 1))
        return false;
    vk_.cmd_draw_indexed(frame.command_buffer, index_count, 1, first_index, vertex_base, 0);
    ++draw_calls_;
    triangles_ += index_count / 3;
    return true;
}

void DeferredPass::release_hud_shadow()
{
    auto& h = hud_shadow_;
    if (h.rigid) vk_.destroy_pipeline(device_, h.rigid, nullptr);
    if (h.skin) vk_.destroy_pipeline(device_, h.skin, nullptr);
    if (h.layout) vk_.destroy_pipeline_layout(device_, h.layout, nullptr);
    if (h.pool) vk_.destroy_descriptor_pool(device_, h.pool, nullptr);
    if (h.textures) vk_.destroy_descriptor_set_layout(device_, h.textures, nullptr);
    h = {};
    hud_receiver_ = nullptr;
}

bool DeferredPass::prepare_hud_shadow(VkRenderPass depth_pass, VkSampler sampler,
    const std::vector<VkImageView>& views, VkShaderModule rigid, VkShaderModule skin,
    VkShaderModule fragment, std::string& error)
{
    auto& h = hud_shadow_;
    const auto fail = [&](const char* reason) {
        release_hud_shadow();
        error = reason;
        return false;
    };
    if (!device_ || !depth_pass || !sampler || views.empty() || !rigid || !skin || !fragment || !pose_layout_)
        return fail("HUD shadow resources unavailable");
    VkDescriptorSetLayoutBinding texture{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,
        VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    info.bindingCount = 1;
    info.pBindings = &texture;
    if (vk_.create_descriptor_set_layout(device_, &info, nullptr, &h.textures) != VK_SUCCESS)
        return fail("HUD shadow texture layout failed");
    const auto count = uint32_t(views.size());
    VkDescriptorPoolSize size{texture.descriptorType, count};
    VkDescriptorPoolCreateInfo pool{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool.maxSets = count;
    pool.poolSizeCount = 1;
    pool.pPoolSizes = &size;
    if (vk_.create_descriptor_pool(device_, &pool, nullptr, &h.pool) != VK_SUCCESS)
        return fail("HUD shadow descriptor pool failed");
    std::vector<VkDescriptorSetLayout> layouts(count, h.textures);
    h.sets.resize(count);
    VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    alloc.descriptorPool = h.pool;
    alloc.pSetLayouts = layouts.data();
    alloc.descriptorSetCount = count;
    if (vk_.allocate_descriptor_sets(device_, &alloc, h.sets.data()) != VK_SUCCESS)
        return fail("HUD shadow descriptor allocation failed");
    for (uint32_t i = 0; i < count; ++i)
    {
        VkDescriptorImageInfo image{sampler, views[i], VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
        VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        write.dstSet = h.sets[i];
        write.descriptorCount = 1;
        write.descriptorType = texture.descriptorType;
        write.pImageInfo = &image;
        vk_.update_descriptor_sets(device_, 1, &write, 0, nullptr);
    }
    const VkDescriptorSetLayout sets[]{h.textures, pose_layout_};
    VkPipelineLayoutCreateInfo layout{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    const VkPushConstantRange range{VK_SHADER_STAGE_VERTEX_BIT, 0, 128};
    layout.pushConstantRangeCount = 1;
    layout.pPushConstantRanges = &range;
    layout.setLayoutCount = 2;
    layout.pSetLayouts = sets;
    if (vk_.create_pipeline_layout(device_, &layout, nullptr, &h.layout) != VK_SUCCESS)
        return fail("HUD shadow pipeline layout failed");
    constexpr auto options = PipelineFlag::Geometry | PipelineFlag::Hud | PipelineFlag::Multiply |
        PipelineFlag::HudSetNoDepthWrite | PipelineFlag::HudShadow;
    if (!make_pipeline(device_, light_pass_, h.layout, rigid, fragment, options, vk_, h.rigid, error,
            "HUD shadow receiver", 1u) ||
        !make_pipeline(device_, light_pass_, h.layout, skin, fragment, options | PipelineFlag::Skinned, vk_, h.skin,
            error, "animated HUD shadow receiver", 1u | (1u << 3) | (1u << 4)))
    {
        release_hud_shadow();
        return false;
    }
    h.depth_pass = depth_pass;
    return true;
}

void DeferredPass::shade_hud_receiver(const FrameRecordingContext& frame, VkBuffer vertices, VkBuffer indices,
    uint32_t count, uint32_t first, const float* mvp, VkDescriptorSet pose) const
{
    const auto& h = hud_shadow_;
    if (!hud_receiver_ || frame.image_index >= h.sets.size() || !lighting_compatible(frame)) return;
    command_cache_.invalidate();
    const auto cb = frame.command_buffer;
    vk_.cmd_bind_pipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pose ? h.skin : h.rigid);
    viewport_scissor(frame, vk_);
    const VkDeviceSize offset = 0;
    vk_.cmd_bind_vertex_buffers(cb, 0, 1, &vertices, &offset);
    vk_.cmd_bind_index_buffer(cb, indices, 0, VK_INDEX_TYPE_UINT32);
    const VkDescriptorSet sets[]{h.sets[frame.image_index], pose};
    vk_.cmd_bind_descriptor_sets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, h.layout, 0, pose ? 2 : 1, sets, 0, nullptr);
    vk_.cmd_push_constants(cb, h.layout, VK_SHADER_STAGE_VERTEX_BIT, 0, 64, mvp);
    vk_.cmd_push_constants(cb, h.layout, VK_SHADER_STAGE_VERTEX_BIT, 64, 64, hud_receiver_);
    vk_.cmd_draw_indexed(cb, count, 1, first, 0, 0);
    ++draw_calls_;
    triangles_ += count / 3;
}

bool DeferredPass::record_hud(const FrameRecordingContext &frame, VkBuffer vertices, IndexBufferBinding indices,
                              uint32_t index_count, const float (&mvp)[16], VkDescriptorSet material_set,
                              uint32_t first_index, const char *vertex_name, const char *fragment_name, float alpha_ref,
                              const float *normal_rows, int32_t vertex_base, const TextureMatrixSet *matrices,
                              uint64_t variant_hash) const
{
    command_cache_.invalidate();
    VkPipeline pipeline = hud_;
    const GamePipeline *pair = nullptr;
    if (vertex_name || fragment_name)
    {
        pair = game_pipeline(vertex_name, fragment_name, variant_hash);
        if (!pair || !pair->hud || pair->skinned)
            return false;
        if (!material_image_shapes_match(material_set, *pair))
            return false;
        pipeline = pair->handle;
    }
    if (!pipeline || !lighting_compatible(frame) || !frame.command_buffer || !frame.extent.width ||
        !frame.extent.height || !vertices || !indices || !index_count || !material_set)
        return false;
    const VkPipelineLayout layout = pair && pair->layout ? pair->layout : geometry_layout_;
    const VkDescriptorSet draw_material_set = material_descriptor_set(material_set, pair);
    if (!draw_material_set)
        return false;
    vk_.cmd_bind_pipeline(frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    viewport_scissor(frame, vk_);
    const VkDeviceSize offset = 0;
    vk_.cmd_bind_vertex_buffers(frame.command_buffer, 0, 1, &vertices, &offset);
    vk_.cmd_bind_index_buffer(frame.command_buffer, indices.buffer, 0, indices.type);
    vk_.cmd_bind_descriptor_sets(frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1,
                                 &draw_material_set, 0, nullptr);
    command_cache_.push_draw(vk_, frame.command_buffer, layout,
                        game_stage_flags_, 0, sizeof(mvp), mvp);
    if (fragment_name &&
        ((std::strstr(fragment_name, "particle_") && std::strstr(fragment_name, "_set.ps") &&
          !std::strstr(fragment_name, "particle_screen_set.ps")) ||
         std::strstr(fragment_name, "model_set_blended.ps") || std::strstr(fragment_name, "model_set_set_2r.ps") ||
         std::strstr(fragment_name, "model_set_blend_2r.ps") || std::strstr(fragment_name, "model_set_blend_4r.ps") ||
         std::strstr(fragment_name, "model_set_alpha_add.ps") || std::strstr(fragment_name, "world_set_blended.ps") ||
         std::strstr(fragment_name, "glow_alpha_add.ps") ||
         std::strstr(fragment_name, "hud_particle_screen_blended.ps") ||
         std::strstr(fragment_name, "hud_particle_screen_alpha_add.ps")))
        command_cache_.push_draw(vk_, frame.command_buffer, layout,
                            game_stage_flags_, sizeof(mvp), sizeof(alpha_ref),
                            &alpha_ref);
    if (fragment_name && std::strstr(fragment_name, "hud_model_environment.ps"))
    {
        const float camera[4]{Device.vCameraDirection.x, Device.vCameraDirection.y, Device.vCameraDirection.z, 0.f};
        command_cache_.push_draw(vk_, frame.command_buffer, layout, game_stage_flags_, 112, sizeof(camera), camera);
    }
    push_texture_matrices(frame, layout, matrices, normal_rows);
    if (vk_.buffered_draws && !pair)
        command_cache_.push(vk_, frame.command_buffer, layout, game_stage_flags_, 0, sizeof(mvp), mvp);
    if (!command_cache_.bind_draw(draw_uniforms(), frame, layout, 1))
        return false;
    vk_.cmd_draw_indexed(frame.command_buffer, index_count, 1, first_index, vertex_base, 0);
    ++draw_calls_;
    triangles_ += index_count / 3;
    return true;
}

void DeferredPass::release_input_lighting()
{
    auto& state = input_lighting_;
    if (state.geometry[0])
    {
        for (auto* registry : {&game_pipelines_, &pending_game_pipelines_})
            for (auto& entry : *registry)
            {
                auto& handle = entry.second.input_handle;
                if (handle) vk_.destroy_pipeline(device_, handle, nullptr);
                handle = VK_NULL_HANDLE;
            }
    }
    for (auto pipeline : state.geometry)
        if (pipeline) vk_.destroy_pipeline(device_, pipeline, nullptr);
    for (auto pipeline : state.pipelines)
        if (pipeline) vk_.destroy_pipeline(device_, pipeline, nullptr);
    for (auto layout : state.layouts)
        if (layout) vk_.destroy_pipeline_layout(device_, layout, nullptr);
    if (state.pool) vk_.destroy_descriptor_pool(device_, state.pool, nullptr);
    if (state.descriptors) vk_.destroy_descriptor_set_layout(device_, state.descriptors, nullptr);
    state = {};
}

bool DeferredPass::prepare_input_lighting(VkRenderPass pass, PFN_vkCmdNextSubpass next, VkShaderModule vertex,
    VkShaderModule plain, VkShaderModule weather, const std::vector<InputLightingResources>& frames,
    std::string& error)
{
    release_input_lighting();
    if (!device_ || !pass || !next || !vertex || !plain || !weather || !weather_set_layout_ ||
        vk_.gbuffer_samples != VK_SAMPLE_COUNT_1_BIT || frames.empty() || frames.size() > 16)
    {
        error = "invalid input lighting configuration";
        return false;
    }
    for (const auto& frame : frames)
        if (!frame.uniform.buffer || frame.uniform.range < sizeof(SunShadowUniform) ||
            !frame.rain.imageView || !frame.rain.sampler ||
            !std::all_of(frame.views.begin(), frame.views.end(), [](VkImageView view) { return view != VK_NULL_HANDLE; }))
        {
            error = "incomplete input lighting resources";
            return false;
        }
    auto& state = input_lighting_;
    const auto fail = [&](const char* reason) {
        if (reason) error = reason;
        release_input_lighting();
        return false;
    };
    constexpr auto bindings = GBufferInput::descriptors();
    VkDescriptorSetLayoutCreateInfo descriptors{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    descriptors.bindingCount = uint32_t(bindings.size());
    descriptors.pBindings = bindings.data();
    if (vk_.create_descriptor_set_layout(device_, &descriptors, nullptr, &state.descriptors) != VK_SUCCESS)
        return fail("input lighting descriptor layout failed");
    const auto count = uint32_t(frames.size());
    const VkDescriptorPoolSize sizes[]{{VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, 4 * count},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, count}, {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, count}};
    VkDescriptorPoolCreateInfo pool{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool.maxSets = count;
    pool.poolSizeCount = 3;
    pool.pPoolSizes = sizes;
    if (vk_.create_descriptor_pool(device_, &pool, nullptr, &state.pool) != VK_SUCCESS)
        return fail("input lighting descriptor pool failed");
    state.sets.resize(count);
    const std::vector<VkDescriptorSetLayout> layouts(count, state.descriptors);
    VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    alloc.descriptorPool = state.pool;
    alloc.descriptorSetCount = count;
    alloc.pSetLayouts = layouts.data();
    if (vk_.allocate_descriptor_sets(device_, &alloc, state.sets.data()) != VK_SUCCESS)
        return fail("input lighting descriptor allocation failed");
    for (uint32_t i = 0; i < count; ++i)
        GBufferInput::update(device_, vk_.update_descriptor_sets, state.sets[i], frames[i].views.data(),
            frames[i].uniform, frames[i].rain);
    const VkDescriptorSetLayout sets[]{state.descriptors, weather_set_layout_};
    for (uint32_t i = 0; i < 2; ++i)
    {
        const VkPushConstantRange range{VK_SHADER_STAGE_FRAGMENT_BIT, 0,
            uint32_t(i ? sizeof(WeatherLighting) : sizeof(DeferredLight))};
        VkPipelineLayoutCreateInfo layout{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        layout.setLayoutCount = i + 1;
        layout.pSetLayouts = sets;
        layout.pushConstantRangeCount = 1;
        layout.pPushConstantRanges = &range;
        if (vk_.create_pipeline_layout(device_, &layout, nullptr, &state.layouts[i]) != VK_SUCCESS)
            return fail("input lighting pipeline layout failed");
        if (!make_pipeline(device_, pass, state.layouts[i], vertex, i ? weather : plain,
                PipelineFlag::None, vk_, state.pipelines[i], error, i ? "input weather" : "input lighting",
                vertex_inputs::GBuffer, {}, 1))
            return fail(nullptr);
    }
    state.pass = pass;
    state.next = next;
    error.clear();
    return true;
}

bool DeferredPass::prepare_input_geometry(VkShaderModule vertex, VkShaderModule opaque,
    VkShaderModule cutout, std::string& error)
{
    auto& state = input_lighting_;
    if (!state.pass || state.geometry[0] || !vertex || !opaque || !cutout || reloading_game_pipelines_)
    {
        error = "invalid combined geometry configuration";
        return false;
    }
    for (unsigned i = 0; i < 2; ++i)
    {
        const auto flags = PipelineFlag::Geometry | PipelineFlag::GBuffer |
            (i ? PipelineFlag::Cutout : PipelineFlag::None);
        if (!make_pipeline(device_, state.pass, geometry_layout_, vertex, i ? cutout : opaque,
                flags, vk_, state.geometry[i], error, "input geometry"))
        {
            release_input_lighting();
            return false;
        }
    }
    // Existing materials need a recipe replay before this path can be used.
    state.materials_ready = game_pipelines_.empty();
    error.clear();
    return true;
}

bool DeferredPass::input_geometry_ready(VkRenderPass pass, uint32_t image) const
{
    return input_lighting_.materials_ready && input_lighting_ready(pass, image);
}

bool DeferredPass::input_lighting_ready(VkRenderPass pass, uint32_t image) const
{
    return pass && pass == input_lighting_.pass && image < input_lighting_.sets.size();
}

bool DeferredPass::record_input_lighting(const FrameRecordingContext& frame, const DeferredLight& light,
    VkDescriptorSet weather_set, const WeatherLighting* weather) const
{
    if (!input_lighting_ready(frame.render_pass, frame.image_index) || bool(weather_set) != bool(weather))
        return false;
    const auto& state = input_lighting_;
    const unsigned i = weather ? 1 : 0;
    command_cache_.invalidate();
    if (!GBufferInput::record(vk_, state.next, frame.command_buffer, frame.extent, state.pipelines[i],
            state.layouts[i], state.sets[frame.image_index], weather_set,
            weather ? static_cast<const void*>(weather) : static_cast<const void*>(&light),
            weather ? sizeof(WeatherLighting) : sizeof(DeferredLight)))
        return false;
    ++draw_calls_;
    ++triangles_;
    return true;
}

bool DeferredPass::record_lighting(const FrameRecordingContext &frame, VkDescriptorSet gbuffer_set,
                                   const DeferredLight &light, VkDescriptorSet weather_set,
                                   const WeatherLighting *weather, bool allow_sunless_variant) const
{
    command_cache_.invalidate();
    const bool color_only = frame.lighting_without_depth;
    const VkPipeline combine = color_only ? color_lighting_.combine : lighting_;
    const VkPipeline weather_pipeline = color_only ? color_lighting_.weather : weather_pipeline_;
    const VkPipeline sunless_pipeline = color_only ? color_lighting_.sunless_weather : sunless_weather_pipeline_;
    if (!combine || (!color_only && frame.render_pass != light_pass_) || !frame.command_buffer || !frame.extent.width ||
        !frame.extent.height || !gbuffer_set || !vk_.cmd_draw)
        return false;
    const bool is_multisampled = multisampled_gbuffer_sets_.count(gbuffer_set) != 0;
    if (is_multisampled && (!multisampled_lighting_ ||
        (weather_set && weather && !multisampled_weather_pipeline_)))
        return false;
    const bool has_weather = weather_set && weather &&
        (is_multisampled ? multisampled_weather_pipeline_ : weather_pipeline);
    const VkPipelineLayout layout = has_weather ? weather_layout_ : light_layout_;
    const bool sunless = has_weather && !is_multisampled && sunless_pipeline && allow_sunless_variant &&
        weather->sun_color_blend[0] <= .0001f && weather->sun_color_blend[1] <= .0001f &&
        weather->sun_color_blend[2] <= .0001f;
    const VkPipeline pipeline = has_weather ?
        (sunless ? sunless_pipeline : is_multisampled ? multisampled_weather_pipeline_ : weather_pipeline) :
        (is_multisampled && multisampled_lighting_ ? multisampled_lighting_ : combine);
#ifdef XRAY_VK_CAPTURE_DIAGNOSTICS
    if (vulkan_diagnostic_sample(Device.dwFrame))
        Msg("[renderer-vulkan] lighting.combine.variant frame=%u variant=%s", Device.dwFrame,
            sunless ? "sunless" : has_weather ? "weather" : "plain");
#endif
    vk_.cmd_bind_pipeline(frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                          pipeline);
    viewport_scissor(frame, vk_);
    const VkDescriptorSet sets[]{gbuffer_set, weather_set};
    vk_.cmd_bind_descriptor_sets(frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, has_weather ? 2 : 1,
                                 sets, 0, nullptr);
    command_cache_.push(vk_, frame.command_buffer, layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                        has_weather ? sizeof(WeatherLighting) : sizeof(light),
                        has_weather ? static_cast<const void *>(weather) : static_cast<const void *>(&light));
    vk_.cmd_draw(frame.command_buffer, 3, 1, 0, 0);
    ++draw_calls_;
    ++triangles_;
    return true;
}

bool DeferredPass::record_local_light(const FrameRecordingContext &frame, VkDescriptorSet gbuffer_set,
                                      VkDescriptorSet local_set, const VkRect2D &scissor) const
{
    command_cache_.invalidate();
    const bool is_multisampled = multisampled_gbuffer_sets_.count(gbuffer_set) != 0;
    const bool color_only = frame.lighting_without_depth;
    const VkPipeline pipeline = color_only ? color_lighting_.local_light :
        is_multisampled ? multisampled_local_light_pipeline_ : local_light_pipeline_;
    if (!pipeline || (!color_only && frame.render_pass != light_pass_) ||
        !frame.command_buffer || !gbuffer_set || !local_set)
        return false;
    vk_.cmd_bind_pipeline(frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    viewport_scissor(frame, vk_);
    vk_.cmd_set_scissor(frame.command_buffer, 0, 1, &scissor);
    const VkDescriptorSet sets[]{gbuffer_set, local_set};
    vk_.cmd_bind_descriptor_sets(frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, local_light_layout_, 0, 2, sets,
                                 0, nullptr);
    vk_.cmd_draw(frame.command_buffer, 3, 1, 0, 0);
    ++draw_calls_;
    ++triangles_;
    return true;
}

bool DeferredPass::initialize_rain_pipeline(VkShaderModule vertex, VkShaderModule fragment, std::string& error)
{
    VkPipeline replacement{};
    if (!make_pipeline(device_, light_pass_, geometry_layout_, vertex, fragment,
            PipelineFlag::Geometry | PipelineFlag::Transparent | PipelineFlag::Rain,
            vk_, replacement, error, "rain"))
        return false;
    std::swap(rain_pipeline_, replacement);
    if (replacement)
        vk_.destroy_pipeline(device_, replacement, nullptr);
    return true;
}

bool DeferredPass::record_rain(const FrameRecordingContext& frame, VkBuffer vertices, VkBuffer attributes,
    VkBuffer texcoords, IndexBufferBinding indices, uint32_t index_count, const float (&mvp)[16],
    VkDescriptorSet material, uint32_t first_index, int32_t vertex_offset, VkDeviceSize texcoord_offset) const
{
    if (!rain_pipeline_ || !lighting_compatible(frame) || !frame.command_buffer || !frame.extent.width ||
        !frame.extent.height || !vertices || !attributes || !texcoords || !indices || !index_count || !material)
        return false;
    require_material(material);
    command_cache_.bind(vk_, frame, rain_pipeline_, geometry_layout_, vertices, indices, material, attributes);
    vk_.cmd_bind_vertex_buffers(frame.command_buffer, 2, 1, &texcoords, &texcoord_offset);
    command_cache_.push_draw(vk_, frame.command_buffer, geometry_layout_, game_stage_flags_, 0, sizeof(mvp), mvp);
    push_surface(frame, geometry_layout_, material);
    constexpr float detail_scale = 1.f;
    command_cache_.push_draw(vk_, frame.command_buffer, geometry_layout_, game_stage_flags_, 68,
        sizeof(detail_scale), &detail_scale);
    push_texture_matrices(frame, geometry_layout_, nullptr);
    if (vk_.buffered_draws)
        command_cache_.push(vk_, frame.command_buffer, geometry_layout_, game_stage_flags_, 0, sizeof(mvp), mvp);
    if (!command_cache_.bind_draw(draw_uniforms(), frame, geometry_layout_, 1))
        return false;
    vk_.cmd_draw_indexed(frame.command_buffer, index_count, 1, first_index, vertex_offset, 0);
    ++draw_calls_;
    triangles_ += index_count / 3;
    return true;
}

bool DeferredPass::initialize_distortion(VkShaderModule vertex, VkShaderModule fragment, VkShaderModule screen_vertex,
                                          VkShaderModule composite, std::string &error)
{
    if (!device_ || !water_layout_ || !vertex || !fragment)
    {
        error = "distortion requires initialized scene descriptors and shader stages";
        return false;
    }
    VkPipeline distortion{}, fullscreen{};
    const bool built = make_pipeline(device_, light_pass_, water_layout_, vertex, fragment,
        PipelineFlag::Geometry | PipelineFlag::Transparent | PipelineFlag::ParticleSprite,
        vk_, distortion, error, "particle distortion", vertex_inputs::Distortion) &&
        make_pipeline(device_, light_pass_, water_layout_, screen_vertex, composite,
            PipelineFlag::None, vk_, fullscreen, error, "distortion composite");
    if (built)
    {
        std::swap(distortion_pipeline_, distortion);
        std::swap(distortion_composite_, fullscreen);
    }
    if (distortion)
        vk_.destroy_pipeline(device_, distortion, nullptr);
    if (fullscreen)
        vk_.destroy_pipeline(device_, fullscreen, nullptr);
    return built;
}

bool DeferredPass::composite_distortion(const FrameRecordingContext &frame, bool preserve_scene) const
{
    if (!distortion_composite_ || !lighting_compatible(frame) || frame.image_index >= water_sets_.size())
        return false;
    command_cache_.invalidate();
    vk_.cmd_bind_pipeline(frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, distortion_composite_);
    viewport_scissor(frame, vk_);
    vk_.cmd_bind_descriptor_sets(frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, water_layout_, 1, 1,
                                 &water_sets_[frame.image_index], 0, nullptr);
    const float preserve = preserve_scene ? 1.f : 0.f;
    vk_.cmd_push_constants(frame.command_buffer, water_layout_, VK_SHADER_STAGE_FRAGMENT_BIT,
        sizeof(float) * 16, sizeof(preserve), &preserve);
    vk_.cmd_draw(frame.command_buffer, 3, 1, 0, 0);
    ++draw_calls_;
    ++triangles_;
    return true;
}

bool DeferredPass::record_distortion(const FrameRecordingContext &frame, VkBuffer vertices, VkBuffer indices,
                                     uint32_t index_count, const float (&mvp)[16], VkDescriptorSet material, bool field) const
{
    command_cache_.invalidate();
    if (!distortion_pipeline_ || !lighting_compatible(frame) || !frame.command_buffer ||
        frame.image_index >= water_sets_.size() || !water_sets_[frame.image_index] || !vertices || !indices ||
        !index_count || !material || !frame.extent.width || !frame.extent.height)
        return false;
    vk_.cmd_bind_pipeline(frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, distortion_pipeline_);
    viewport_scissor(frame, vk_);
    const VkDeviceSize offset = 0;
    vk_.cmd_bind_vertex_buffers(frame.command_buffer, 0, 1, &vertices, &offset);
    vk_.cmd_bind_index_buffer(frame.command_buffer, indices, 0, VK_INDEX_TYPE_UINT32);
    require_material(material);
    const VkDescriptorSet sets[]{material, water_sets_[frame.image_index]};
    vk_.cmd_bind_descriptor_sets(frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, water_layout_, 0, 2, sets, 0,
                                 nullptr);
    command_cache_.push(vk_, frame.command_buffer, water_layout_, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(mvp), mvp);
    const float params[]{0.f, 1.f / frame.extent.width, 1.f / frame.extent.height, field ? 1.f : 0.f};
    command_cache_.push(vk_, frame.command_buffer, water_layout_, VK_SHADER_STAGE_FRAGMENT_BIT, sizeof(mvp),
                        sizeof(params), params);
    vk_.cmd_draw_indexed(frame.command_buffer, index_count, 1, 0, 0, 0);
    ++draw_calls_;
    triangles_ += index_count / 3;
    return true;
}

bool DeferredPass::record_water(const FrameRecordingContext &frame, VkBuffer vertices, IndexBufferBinding indices,
                                uint32_t index_count, const float (&mvp)[16], VkDescriptorSet material,
                                uint32_t first_index, float time, float opacity, int32_t vertex_base, uint32_t surface) const
{
    command_cache_.invalidate();
    if (!water_pipeline_ || !lighting_compatible(frame) || !frame.command_buffer ||
        frame.image_index >= water_sets_.size() || !water_sets_[frame.image_index] || !vertices || !indices ||
        !index_count || !material || !frame.extent.width || !frame.extent.height)
        return false;
    const bool reflect_environment = opacity >= 0.f && forward_weather_ && water_environment_pipeline_;
    vk_.cmd_bind_pipeline(frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
        reflect_environment ? water_environment_pipeline_ : water_pipeline_);
    viewport_scissor(frame, vk_);
    const VkDeviceSize offset = 0;
    vk_.cmd_bind_vertex_buffers(frame.command_buffer, 0, 1, &vertices, &offset);
    vk_.cmd_bind_index_buffer(frame.command_buffer, indices.buffer, 0, indices.type);
    require_material(material);
    const VkDescriptorSet sets[]{material, water_sets_[frame.image_index]};
    vk_.cmd_bind_descriptor_sets(frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, water_layout_, 0, 2, sets, 0,
                                 nullptr);
    command_cache_.push(vk_, frame.command_buffer, water_layout_, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(mvp), mvp);
    if (reflect_environment)
        vk_.cmd_bind_descriptor_sets(frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, water_layout_, 2, 1,
            &forward_weather_, 0, nullptr);
    const bool has_normal_map = (static_cast<uint32_t>(material_surface(material).external_normal) &
        SurfaceMapExternalNormal) != 0;
    const float params[]{time, 1.f / frame.extent.width, 1.f / frame.extent.height, opacity,
        has_normal_map ? 1.f : 0.f};
    command_cache_.push(vk_, frame.command_buffer, water_layout_, VK_SHADER_STAGE_FRAGMENT_BIT, sizeof(mvp),
                        sizeof(params), params);
    using SampledPass = FrameRecordingContext::SampledPass;
    const auto surface_pass = opacity < 0.f ? SampledPass::RefractiveGlass : SampledPass::WaterSurface;
    frame.mark_checkpoint(surface_pass, 0);
    auto* visibility = opacity >= 0.f ? frame.water_visibility : nullptr;
    if (visibility) visibility->begin(frame.command_buffer, surface);
    vk_.cmd_draw_indexed(frame.command_buffer, index_count, 1, first_index, vertex_base, 0);
    if (visibility) visibility->end(frame.command_buffer);
    frame.note_fsr_source(opacity < 0.f ? FsrMaskSource::Glass : FsrMaskSource::Water);
    if (frame.fsr_mask_sources && !frame.reflection_capture && frame.fsr_mask_sources->capturing())
    {
        FsrMaskDraw draw(mvp, material);
        draw.vertices = vertices;
        draw.indices = indices.buffer;
        draw.index_type = indices.type;
        draw.first = first_index;
        draw.count = index_count;
        draw.base = vertex_base;
        draw.auxiliary = water_sets_[frame.image_index];
        draw.constants[16] = opacity;
        draw.constants[17] = reflect_environment ? 1.f : 0.f;
        frame.fsr_mask_sources->surface(draw);
    }
    frame.mark_checkpoint(surface_pass, 1);
    ++draw_calls_;
    triangles_ += index_count / 3;
    return true;
}

void DeferredPass::destroy()
{
    opaque_policy_ = {};
    release_hud_shadow();
    uploads_ = nullptr;
    release_input_lighting();
    release_water_reflection();
    release_level_bindless();
    invalidate_game_pipeline_refs();
    command_cache_.invalidate();
    game_pipeline_request_ = {};
    release_forward_sets();
    release_water_sets();
    abort_game_pipeline_reload();
    release_all_material_descriptor_sets();
    if (device_ && vk_.destroy_pipeline)
    {
        for (auto& [name, pipeline] : game_pipelines_)
            destroy_game_pipeline(pipeline);
        if (geometry_)
            vk_.destroy_pipeline(device_, geometry_, nullptr);
        if (alpha_test_)
            vk_.destroy_pipeline(device_, alpha_test_, nullptr);
        if (transparent_)
            vk_.destroy_pipeline(device_, transparent_, nullptr);
        if (hud_)
            vk_.destroy_pipeline(device_, hud_, nullptr);
        if (lighting_)
            vk_.destroy_pipeline(device_, lighting_, nullptr);
        if (weather_pipeline_)
            vk_.destroy_pipeline(device_, weather_pipeline_, nullptr);
        if (sunless_weather_pipeline_)
            vk_.destroy_pipeline(device_, sunless_weather_pipeline_, nullptr);
        if (multisampled_lighting_)
            vk_.destroy_pipeline(device_, multisampled_lighting_, nullptr);
        if (multisampled_weather_pipeline_)
            vk_.destroy_pipeline(device_, multisampled_weather_pipeline_, nullptr);
        if (multisampled_local_light_pipeline_)
            vk_.destroy_pipeline(device_, multisampled_local_light_pipeline_, nullptr);
        for (const auto* shadows : {&shadow_pipelines_, &auxiliary_shadow_pipelines_})
            for (VkPipeline pipeline : {shadows->opaque, shadows->cutout, shadows->wind_opaque,
                    shadows->wind_cutout, shadows->detail_cutout, shadows->skin_opaque, shadows->skin_cutout})
                if (pipeline)
                    vk_.destroy_pipeline(device_, pipeline, nullptr);
        if (local_light_pipeline_)
            vk_.destroy_pipeline(device_, local_light_pipeline_, nullptr);
        for (const auto pipeline : {color_lighting_.combine, color_lighting_.weather,
                color_lighting_.sunless_weather, color_lighting_.local_light})
            if (pipeline) vk_.destroy_pipeline(device_, pipeline, nullptr);
        if (water_pipeline_)
            vk_.destroy_pipeline(device_, water_pipeline_, nullptr);
        if (water_environment_pipeline_)
            vk_.destroy_pipeline(device_, water_environment_pipeline_, nullptr);
        if (distortion_composite_)
            vk_.destroy_pipeline(device_, distortion_composite_, nullptr);
        if (distortion_pipeline_)
            vk_.destroy_pipeline(device_, distortion_pipeline_, nullptr);
        if (rain_pipeline_)
            vk_.destroy_pipeline(device_, rain_pipeline_, nullptr);
    }
    game_pipelines_.clear();
    surface_parameters_.clear();
    material_image_shapes_.clear();
    material_image_descriptors_.clear();
    level_material_revisions_.clear();
    material_descriptor_variants_.clear();
    weather_image_descriptors_.clear();
    weather_image_shapes_.clear();
    weather_descriptor_variants_.clear();
    if (device_ && vk_.destroy_pipeline_layout)
    {
        if (geometry_layout_)
            vk_.destroy_pipeline_layout(device_, geometry_layout_, nullptr);
        if (skinned_layout_)
            vk_.destroy_pipeline_layout(device_, skinned_layout_, nullptr);
        if (light_layout_)
            vk_.destroy_pipeline_layout(device_, light_layout_, nullptr);
        if (weather_layout_)
            vk_.destroy_pipeline_layout(device_, weather_layout_, nullptr);
        if (local_light_layout_)
            vk_.destroy_pipeline_layout(device_, local_light_layout_, nullptr);
        if (water_layout_)
            vk_.destroy_pipeline_layout(device_, water_layout_, nullptr);
    }
    material_pools_.destroy(device_, vk_);
    if (device_ && vk_.destroy_descriptor_pool && pool_)
        vk_.destroy_descriptor_pool(device_, pool_, nullptr);
    if (device_ && vk_.destroy_descriptor_set_layout)
    {
        if (particle_gbuffer_layout())
            vk_.destroy_descriptor_set_layout(device_, particle_gbuffer_layout(), nullptr);
        if (material_layout_)
            vk_.destroy_descriptor_set_layout(device_, material_layout_, nullptr);
        if (pose_layout_)
            vk_.destroy_descriptor_set_layout(device_, pose_layout_, nullptr);
        if (gbuffer_layout_)
            vk_.destroy_descriptor_set_layout(device_, gbuffer_layout_, nullptr);
        if (weather_set_layout_)
            vk_.destroy_descriptor_set_layout(device_, weather_set_layout_, nullptr);
        if (local_set_layout_)
            vk_.destroy_descriptor_set_layout(device_, local_set_layout_, nullptr);
        if (water_set_layout_)
            vk_.destroy_descriptor_set_layout(device_, water_set_layout_, nullptr);
        if (forward_layout_)
            vk_.destroy_descriptor_set_layout(device_, forward_layout_, nullptr);
    }
    device_ = VK_NULL_HANDLE;
    geometry_pass_ = light_pass_ = shadow_pass_ = local_shadow_pass_ = local_shadow_graph_pass_ = local_shadow_cache_pass_ =
         vsm_shadow_pass_ = overlay_pass_ = VK_NULL_HANDLE;
    vsm_dynamic_shadow_pass_ = VK_NULL_HANDLE;
    rain_shadow_pass_ = VK_NULL_HANDLE;
    geometry_ = alpha_test_ = transparent_ = hud_ = lighting_ = weather_pipeline_ = VK_NULL_HANDLE;
    sunless_weather_pipeline_ = VK_NULL_HANDLE;
    multisampled_lighting_ = multisampled_weather_pipeline_ = multisampled_local_light_pipeline_ = VK_NULL_HANDLE;
    shadow_pipelines_ = {};
    auxiliary_shadow_pipelines_ = {};
    local_light_pipeline_ = VK_NULL_HANDLE;
    color_lighting_ = {};
    water_pipeline_ = water_environment_pipeline_ = VK_NULL_HANDLE;
    distortion_pipeline_ = distortion_composite_ = VK_NULL_HANDLE;
    rain_pipeline_ = VK_NULL_HANDLE;
    geometry_layout_ = skinned_layout_ = light_layout_ = weather_layout_ = VK_NULL_HANDLE;
    local_light_layout_ = VK_NULL_HANDLE;
    water_layout_ = VK_NULL_HANDLE;
    particle_gbuffer_ = {};
    material_layout_ = pose_layout_ = gbuffer_layout_ = weather_set_layout_ = VK_NULL_HANDLE;
    local_set_layout_ = VK_NULL_HANDLE;
    water_set_layout_ = VK_NULL_HANDLE;
    forward_layout_ = VK_NULL_HANDLE;
    pool_ = VK_NULL_HANDLE;
    multisampled_gbuffer_sets_.clear();
    gbuffer_msaa_pairs_.clear();
    vk_ = {};
}
} // namespace xray::render::vulkan
