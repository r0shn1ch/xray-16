#include "xrEngine/stdafx.h"
#include "xrCommon/xr_to_string.h"
#include "NvrhiCommands.h"
#include "NvrhiDeferred.h"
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
#include "xrCommon/xr_vector.h"
#include "xrCommon/xr_smart_pointers.h"
#if defined(XR_PLATFORM_ANDROID)
#    include "xrEngine/x_ray.h"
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
constexpr uint32_t game_push_size(bool buffered)
{
    // Buffered draws keep only the core Vulkan push range in the pipeline layout.
    constexpr uint32_t corePushBytes = 128;
    return buffered ? corePushBytes : sizeof(GameDrawConstants);
}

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
    HudShadow = 1u << 21,
    ForwardDepth = 1u << 22,
    ForwardColor = 1u << 23,
    CullBack = 1u << 24,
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

bool make_pipeline(VkDevice device, VkRenderPass pass, VkPipelineLayout layout, VkShaderModule vertex, VkShaderModule fragment, PipelineFlag options,
    const ScenePassDispatch& vk, VkPipeline& pipeline, xr_string& error, pcstr label, uint32_t vertex_locations = vertex_inputs::G_BUFFER,
    const DeferredPass::GamePipelineStages& game_stages = {}, uint32_t subpass = 0, ForwardSpecializations* variants = nullptr)
{
    const bool geometry_input = has(options, PipelineFlag::Geometry);
    const bool gbuffer = has(options, PipelineFlag::GBuffer);
    const bool forward_depth = has(options, PipelineFlag::ForwardDepth);
    const bool forward_color = has(options, PipelineFlag::ForwardColor);
    const bool transparent = has(options, PipelineFlag::Transparent);
    const bool hud = has(options, PipelineFlag::Hud);
    const bool skinned = has(options, PipelineFlag::Skinned);
    const bool shadow = has(options, PipelineFlag::Shadow);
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
    if (!build_graphics_shader_stages({ vertex, game_stages.hull, game_stages.domain, game_stages.geometry, fragment }, shader_stages, error,
            forward_depth && !cutout))
        return false;
    for (uint32_t index = 0; index < shader_stages.count; ++index)
    {
        VkPipelineShaderStageCreateInfo& stage = shader_stages.stages[index];
        switch (stage.stage)
        {
        case VK_SHADER_STAGE_VERTEX_BIT:                  stage.pSpecializationInfo = game_stages.vertex_specialization; break;
        case VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT:    stage.pSpecializationInfo = game_stages.hull_specialization; break;
        case VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT: stage.pSpecializationInfo = game_stages.domain_specialization; break;
        case VK_SHADER_STAGE_GEOMETRY_BIT:                stage.pSpecializationInfo = game_stages.geometry_specialization; break;
        case VK_SHADER_STAGE_FRAGMENT_BIT:                stage.pSpecializationInfo = game_stages.fragment_specialization; break;
        default:                                          break;
        }
    }
    const bool particle_sprite = has(options, PipelineFlag::ParticleSprite);
    const VkVertexInputBindingDescription binding{ 0,
        static_cast<uint32_t>(skinned ? sizeof(ModelVertex) :
                particle_sprite       ? sizeof(ParticleSpriteVertex) :
                                        sizeof(LevelVertex)),
        VK_VERTEX_INPUT_RATE_VERTEX };
    const VkVertexInputAttributeDescription attributes[]{
        { 0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0 },
        { 1, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(LevelVertex, normal) },
        { 2, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(LevelVertex, uv) },
        { 3, 0, VK_FORMAT_R16G16B16A16_UINT, offsetof(ModelVertex, bones) },
        { 4, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(ModelVertex, weights) },
        { 5, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(LevelVertex, lightmap_uv) },
        { 6, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(LevelVertex, baked) }
    };
    const VkVertexInputAttributeDescription skinned_attributes[]{
        attributes[0], attributes[1], attributes[2], attributes[3], attributes[4], { 7, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(ModelVertex,   tangent) },
        { 8, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(ModelVertex, bitangent) }
    };
    const VkVertexInputAttributeDescription static_attributes[]{
        attributes[0], attributes[1], attributes[2], attributes[5], attributes[6], {  7, 0, VK_FORMAT_R8G8B8A8_SNORM, offsetof(LevelVertex,     tangent) },
        {  8, 0, VK_FORMAT_R8G8B8A8_SNORM, offsetof(LevelVertex,   bitangent) },
             { 11, 0,  VK_FORMAT_R32G32_SFLOAT, offsetof(LevelVertex, lightmap_uv) }
    };
    const VkVertexInputAttributeDescription particle_attributes[]{
        {  0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(ParticleSpriteVertex, position) },
        {  1, 0,   VK_FORMAT_R8G8B8A8_SNORM, offsetof(ParticleSpriteVertex,   normal) },
        {  2, 0,    VK_FORMAT_R32G32_SFLOAT, offsetof(ParticleSpriteVertex,       uv) },
        {  5, 0,   VK_FORMAT_R8G8B8A8_UNORM, offsetof(ParticleSpriteVertex,     zero) },
        {  6, 0,   VK_FORMAT_R8G8B8A8_UNORM, offsetof(ParticleSpriteVertex,    baked) },
        {  7, 0,   VK_FORMAT_R8G8B8A8_SNORM, offsetof(ParticleSpriteVertex,     zero) },
        {  8, 0,   VK_FORMAT_R8G8B8A8_SNORM, offsetof(ParticleSpriteVertex,     zero) },
        { 11, 0,   VK_FORMAT_R8G8B8A8_UNORM, offsetof(ParticleSpriteVertex,     zero) }
    };
    const bool rain = has(options, PipelineFlag::Rain);
    const VkVertexInputBindingDescription rain_bindings[]{
        { 0,   sizeof(RainVertex), VK_VERTEX_INPUT_RATE_VERTEX },
        { 1, sizeof(RainTexcoord), VK_VERTEX_INPUT_RATE_VERTEX }
    };
    const VkVertexInputAttributeDescription rain_attributes[]{
        { 0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(RainVertex, position) },
        { 2, 1, VK_FORMAT_R32G32_SFLOAT, 0 }
    };
    const bool instanced = has(options, PipelineFlag::Instanced);
    const VkVertexInputBindingDescription instance_bindings[]{
        binding, { 1, sizeof(DetailInstance), VK_VERTEX_INPUT_RATE_INSTANCE }
    };
    const VkVertexInputAttributeDescription instance_attributes[]{
        static_attributes[0], static_attributes[1], static_attributes[2], static_attributes[3], static_attributes[4], static_attributes[5],
        static_attributes[6], static_attributes[7], {  9, 1, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(DetailInstance, position_scale) },
        { 10, 1,       VK_FORMAT_R32G32_SFLOAT, offsetof(DetailInstance,       rotation) },
          { 12, 1,       VK_FORMAT_R32G32_SFLOAT, offsetof(DetailInstance,    interaction) },
        { 13, 1,          VK_FORMAT_R32_SFLOAT, offsetof(DetailInstance,     hemisphere) }
    };
    VkPipelineVertexInputStateCreateInfo inputs{ VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
    inputs.vertexBindingDescriptionCount = geometry_input ? (rain ? std::size(rain_bindings) : instanced ? 2 : 1) : 0;
    inputs.pVertexBindingDescriptions = geometry_input ? (instanced ? instance_bindings : rain ? rain_bindings : &binding) : nullptr;
    inputs.vertexAttributeDescriptionCount = geometry_input ? (rain ? std::size(rain_attributes) : instanced ? 12 : skinned ? 7 : 8) : 0;
    inputs.pVertexAttributeDescriptions = geometry_input ? (instanced              ? instance_attributes :
                                                                   rain            ? rain_attributes :
                                                                   skinned         ? skinned_attributes :
                                                                   particle_sprite ? particle_attributes :
                                                                                     static_attributes) :
                                                           nullptr;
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
    VkPipelineInputAssemblyStateCreateInfo assembly{ VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO };
    assembly.topology = shader_stages.tessellation ? VK_PRIMITIVE_TOPOLOGY_PATCH_LIST : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineTessellationStateCreateInfo tessellation{ VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO };
    tessellation.patchControlPoints = 3;
    VkPipelineViewportStateCreateInfo viewport{ VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO };
    viewport.viewportCount = viewport.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo raster{ VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO };
    raster.polygonMode = VK_POLYGON_MODE_FILL;
    const bool cullBack = has(options, PipelineFlag::CullBack);
    raster.cullMode = cullBack ? VK_CULL_MODE_BACK_BIT : VK_CULL_MODE_NONE;
    raster.frontFace = cullBack ? VK_FRONT_FACE_CLOCKWISE : VK_FRONT_FACE_COUNTER_CLOCKWISE;
    raster.lineWidth = 1.0f;
    // Depth precision on shallow terrain slopes otherwise produces long,
    // repeating self-shadow bands. Apply bias while writing shadow depth,
    // in addition to the small receiver bias used by the lighting shader.
    const auto bias = geometry_depth_bias(shadow, wallmark, transparent && geometry_input && !water_depth_write);
    raster.depthBiasEnable = bias.enabled;
    raster.depthBiasConstantFactor = bias.constant;
    raster.depthBiasSlopeFactor = bias.slope;
    VkPipelineMultisampleStateCreateInfo multi{ VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO };
    multi.rasterizationSamples = shadow ? VK_SAMPLE_COUNT_1_BIT : vk.gbuffer_samples;
    VkPipelineDepthStencilStateCreateInfo depth{ VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO };
    // The present pass has its own cleared depth attachment. HUD geometry
    // draws after world lighting, so depth testing here orders HUD surfaces
    // against one another without occluding the HUD with world geometry.
    depth.depthTestEnable =
        (gbuffer || hud || transparent || shadow || forward_depth || forward_color) && (!additive && !alpha_additive || transparent || hud) ? VK_TRUE : VK_FALSE;
    depth.depthWriteEnable =
        !legacy_multiply && (forward_depth || (gbuffer && !transparent) || (hud && !hud_set_no_depth_write) || shadow || particle_set || water_depth_write) ?
        VK_TRUE :
        VK_FALSE;
    // Decal polygons lie on top of the level surface. Strict LESS rejects
    // coplanar pixels and makes papers/wallmarks blink as the view moves.
    // R_Backend uses LESSEQUAL for ordinary geometry, including alpha decals.
    // Equality must survive the forward pass that loads the floor's depth.
    depth.depthCompareOp = forward_color || has(options, PipelineFlag::HudShadow) ? VK_COMPARE_OP_EQUAL : geometry_depth_compare(shadow);
    VkPipelineColorBlendAttachmentState attachments[3]{};
    for (auto& attachment : attachments)
    {
        attachment.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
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
    VkPipelineColorBlendStateCreateInfo blend{ VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO };
    blend.attachmentCount = shadow || forward_depth ? 0 : gbuffer ? 3 : 1;
    blend.pAttachments = attachments;
    const VkDynamicState states[]{ VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
    VkPipelineDynamicStateCreateInfo dynamic{ VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO };
    dynamic.dynamicStateCount = 2;
    dynamic.pDynamicStates = states;
    VkGraphicsPipelineCreateInfo info{ VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO };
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
    const VkResult result = rhi_commands::createDeferred(vk, device, info, pipeline, forward_depth);
    // Prepare the reduced variants now so moving a light never triggers
    // pipeline compilation while recording a frame.
    if (result == VK_SUCCESS && variants && !game_stages.fragment_specialization)
    {
        VkSpecializationMapEntry entry{ 0, 0, sizeof(VkBool32) };
        constexpr VkBool32 effects = VK_FALSE;
        const VkSpecializationInfo specialization{ 1, &entry, sizeof(effects), &effects };
        for (uint32_t i = 0; i < shader_stages.count; ++i)
        {
            auto& stage = shader_stages.stages[i];
            if (stage.stage != VK_SHADER_STAGE_FRAGMENT_BIT)
                continue;
            stage.pSpecializationInfo = &specialization;
            for (VkPipeline& variant : *variants)
            {
                if (rhi_commands::createDeferred(vk, device, info, variant, false) != VK_SUCCESS)
                    variant = VK_NULL_HANDLE;
                ++entry.constantID;
            }
            break;
        }
    }
#if defined(XR_PLATFORM_ANDROID)
    android_set_load_context("vulkan pipeline: created");
#endif
    if (result != VK_SUCCESS)
    {
        error = xr_string("vkCreateGraphicsPipelines(") + label + ") failed: VkResult=" + xr_to_string(static_cast<int>(result));
        return false;
    }
    return true;
}

// Match the depth and material raster footprints, including odd window sizes.
template <class Draw>
void draw_panels(const FrameRecordingContext& frame, const ScenePassDispatch& vk, Draw draw)
{
    const float w = frame.extent.width * .5f, h = frame.extent.height * .5f;
    for (unsigned pane = 0; pane < 4; ++pane)
    {
        const VkViewport view{ frame.viewport_offset.x + (pane & 1) * w, frame.viewport_offset.y + (pane >> 1) * h, w, h, 0, 1 };
        rhi_commands::rasterRegion(vk.cmd_set_viewport, nullptr, frame.command_buffer, &view, nullptr);
        draw();
    }
    const VkViewport full{ float(frame.viewport_offset.x), float(frame.viewport_offset.y), float(frame.extent.width), float(frame.extent.height), 0, 1 };
    rhi_commands::rasterRegion(vk.cmd_set_viewport, nullptr, frame.command_buffer, &full, nullptr);
}

void viewport_scissor(const FrameRecordingContext& frame, const ScenePassDispatch& vk, float min_depth = 0.f)
{
    const VkViewport viewport{ float(frame.viewport_offset.x), float(frame.viewport_offset.y), float(frame.extent.width), float(frame.extent.height), min_depth,
        1 };
    const VkRect2D scissor{ frame.viewport_offset, frame.extent };
    rhi_commands::rasterRegion(vk.cmd_set_viewport, vk.cmd_set_scissor, frame.command_buffer, &viewport, &scissor);
}
} // namespace

const std::array<DeferredPass::LevelBindlessVariant, 16> DeferredPass::LEVEL_BINDLESS_VARIANTS{
    {
     { "vk\\level_opaque.ps", "vk\\level_bindless.ps", false },
     { "vk\\level_cutout.ps", "vk\\level_bindless_alpha_test.ps", true },
     { "vk\\level_lightmap.ps", "vk\\level_bindless_lightmap.ps", false },
     { "vk\\level_lightmap_cutout.ps", "vk\\level_bindless_lightmap_alpha_test.ps", true },
     { "vk\\level_detail_unlit.ps", "vk\\level_bindless_detail.ps", false },
     { "vk\\level_detail_unlit_cutout.ps", "vk\\level_bindless_detail_alpha_test.ps", true },
     { "vk\\level_detail.ps", "vk\\level_bindless_lightmap_detail.ps", false },
     { "vk\\level_detail_cutout.ps", "vk\\level_bindless_lightmap_detail_alpha_test.ps", true },
     { "vk\\level_opaque_legacy_maps.ps", "vk\\level_bindless_legacy_surface_maps.ps", false },
     { "vk\\level_cutout_legacy_maps.ps", "vk\\level_bindless_alpha_test_legacy_surface_maps.ps", true },
     { "vk\\level_lightmap_legacy_maps.ps", "vk\\level_bindless_lightmap_legacy_surface_maps.ps", false },
     { "vk\\level_lightmap_cutout_legacy_maps.ps", "vk\\level_bindless_lightmap_alpha_test_legacy_surface_maps.ps", true },
     { "vk\\level_detail_unlit_legacy_maps.ps", "vk\\level_bindless_detail_legacy_surface_maps.ps", false },
     { "vk\\level_detail_unlit_cutout_legacy_maps.ps", "vk\\level_bindless_detail_alpha_test_legacy_surface_maps.ps", true },
     { "vk\\level_detail_legacy_maps.ps", "vk\\level_bindless_lightmap_detail_legacy_surface_maps.ps", false },
     { "vk\\level_detail_cutout_legacy_maps.ps", "vk\\level_bindless_lightmap_detail_alpha_test_legacy_surface_maps.ps", true },
     }
};

bool DeferredPass::level_bindless_ready(VkDescriptorSetLayout records, uint32_t images, uint32_t samplers, bool depth_only) const
{
    const auto& key = m_level_pipeline_key;
    return m_level_bindless_layout &&
        key.depth_only == depth_only &&
        key.records == records &&
        key.images == images &&
        key.samplers == samplers &&
        key.buffered == m_vk.buffered_draws &&
        key.samples == m_vk.gbuffer_samples;
}

bool DeferredPass::initialize_level_bindless(VkDescriptorSetLayout textures, VkDescriptorSetLayout records, VkShaderModule vertex,
    const std::array<VkShaderModule, 16>& fragments, xr_string& error, uint32_t vertex_locations, uint32_t images, uint32_t samplers,
    VkShaderModule wind_vertex, uint32_t wind_locations, bool depth_only, const LevelVertices& linked)
{
    if (m_level_bindless_layout)
    {
        if (level_bindless_ready(records, images, samplers, depth_only) &&
            m_level_pipeline_key.vertex == vertex &&
            m_level_pipeline_key.locations == vertex_locations &&
            m_level_pipeline_key.fragments == fragments &&
            m_level_pipeline_key.wind_vertex == wind_vertex &&
            m_level_pipeline_key.wind_locations == wind_locations)
            return true;
        // Never retire an in-flight pipeline from the command recording path.
        error = "level pipeline layout or shader changed before scene rebuild";
        return false;
    }
    const auto target = depth_only ? PipelineFlag::ForwardDepth : PipelineFlag::GBuffer;
    // Keep set 0 compatible when ordinary G-buffer geometry binds its material.
    const VkDescriptorSetLayout sets[]{ m_material_layout, records, textures };
    const VkPushConstantRange constants{ m_game_stage_flags, 0, game_push_size(m_vk.buffered_draws) };
    VkPipelineLayoutCreateInfo info{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
    info.setLayoutCount = std::size(sets);
    info.pSetLayouts = sets;
    info.pushConstantRangeCount = 1;
    info.pPushConstantRanges = &constants;
    if (rhi_commands::createLayout(m_vk, m_device, info, &m_level_bindless_layout) != VK_SUCCESS)
    {
        error = "unable to create the bindless level layout";
        return false;
    }
    // Opaque depth draws have no fragment stage. Material variants with
    // the same vertex shader can share the pipeline and one indirect batch.
    const auto prepare = [&](size_t i, const auto& modules, VkShaderModule fallback, uint32_t locations, auto& pipelines, xr_string& issue)
    {
        const auto module = modules[i] ? modules[i] : fallback;
        const bool alpha = LEVEL_BINDLESS_VARIANTS[i].alpha_test;
        if (depth_only && !alpha && !fragments[i])
        {
            for (size_t j = 0; j < i; ++j)
            {
                if (pipelines[j] && !LEVEL_BINDLESS_VARIANTS[j].alpha_test && !fragments[j] && (modules[j] ? modules[j] : fallback) == module)
                {
                    pipelines[i] = pipelines[j];
                    return true;
                }
            }
        }
        const auto cutout = alpha ? PipelineFlag::Cutout : PipelineFlag::None;
        VkPipeline pipeline{};
        if (!make_pipeline(m_device, m_geometry_pass, m_level_bindless_layout, module, fragments[i], PipelineFlag::Geometry | target | cutout,
                m_vk, pipeline, issue, "bindless level geometry", locations))
            return false;
        pipelines[i] = pipeline;
        return true;
    };
    for (size_t i = 0; i < fragments.size(); ++i)
    {
        if (!prepare(i, linked.rigid, vertex, vertex_locations, m_level_bindless_pipelines, error))
        {
            release_level_bindless();
            return false;
        }
    }
    m_level_pipeline_key = { records, images, samplers, m_vk.buffered_draws, m_vk.gbuffer_samples, vertex, vertex_locations, fragments, wind_vertex,
        wind_locations, depth_only };
    // Animated trees store wind weights in the lightmap channel. Only build
    // unlightmapped variants. Missing optional pipelines use the regular draw.
    if (wind_vertex)
    {
        for (size_t i = 0; i < fragments.size(); ++i)
        {
            if (std::string_view(LEVEL_BINDLESS_VARIANTS[i].bindless).find("lightmap") != std::string_view::npos)
                continue;
            xr_string wind_error;
            prepare(i, linked.wind, wind_vertex, wind_locations, m_level_wind_pipelines, wind_error);
        }
    }
    return true;
}

DeferredPass::LevelVariants DeferredPass::missing_direct_variants() const
{
    LevelVariants result{};
    for (const auto& [name, pipeline] : m_game_pipelines)
    {
        const auto i = pipeline.level_variant;
        if (i == UINT32_MAX)
            continue;
        if (pipeline.tree_wind)
            result.wind[i] = m_level_wind_pipelines[i] && !m_direct_level.wind[i].full;
        else
            result.rigid[i] = !m_direct_level.rigid[i].full;
    }
    return result;
}

bool DeferredPass::create_direct_level_layout(VkDescriptorSetLayout textures, xr_string& error)
{
    auto& packed = m_direct_level;
    const auto& key = m_level_pipeline_key;
    // Keep the same set-zero prefix as ordinary geometry. Interleaved
    // material draws can then retain the indexed table and lighting.
    const VkDescriptorSetLayoutBinding bindings[]{
        {  0,         VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr },
        {  1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr },
        {  2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr },
        {  3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr },
        {  4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr },
        {  5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr },
        {  6,         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr },
        {  7, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr },
        {  8, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr },
        {  9,         VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr },
        { 10, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr },
        { 11, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr },
        { 12, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr }
    };
    VkDescriptorSetLayoutCreateInfo descriptors{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    descriptors.bindingCount = std::size(bindings);
    descriptors.pBindings = bindings;
    if (rhi_commands::createSetLayout(m_vk, m_device, descriptors, &packed.lighting_layout) != VK_SUCCESS)
    {
        packed.lighting_layout = VK_NULL_HANDLE;
        error = "unable to create the Forward+ lighting layout";
        return false;
    }
    const VkDescriptorSetLayout sets[]{ m_material_layout, key.records, textures, packed.lighting_layout };
    const VkPushConstantRange constants{ m_game_stage_flags, 0, game_push_size(key.buffered) };
    VkPipelineLayoutCreateInfo info{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
    info.setLayoutCount = std::size(sets);
    info.pSetLayouts = sets;
    info.pushConstantRangeCount = 1;
    info.pPushConstantRanges = &constants;
    if (rhi_commands::createLayout(m_vk, m_device, info, &packed.layout) != VK_SUCCESS)
    {
        rhi_commands::destroySetLayout(m_vk, m_device, packed.lighting_layout);
        packed.lighting_layout = VK_NULL_HANDLE;
        packed.layout = VK_NULL_HANDLE;
        error = "unable to create the Forward+ level layout";
        return false;
    }
    return true;
}

bool DeferredPass::initialize_direct_level(VkDescriptorSetLayout textures, const std::array<VkShaderModule, 16>& fragments, xr_string& error,
    const LevelVariants& variants, const LevelVertices& linked)
{
    auto& packed = m_direct_level;
    const auto& key = m_level_pipeline_key;
    if (!m_level_bindless_layout || !textures || !key.depth_only)
    {
        error = "missing Forward+ depth pipelines";
        return false;
    }
    if (!packed.layout && !create_direct_level_layout(textures, error))
        return false;
    for (size_t i = 0; i < fragments.size(); ++i)
    {
        const bool rigid = variants.rigid[i] && !packed.rigid[i].full;
        const bool wind = variants.wind[i] && !packed.wind[i].full && m_level_wind_pipelines[i];
        if (!rigid && !wind)
            continue;
        if (!fragments[i])
        {
            error = "missing Forward+ level lighting shader";
            return false;
        }
        const auto flags = PipelineFlag::Geometry | PipelineFlag::ForwardColor |
            (LEVEL_BINDLESS_VARIANTS[i].alpha_test ? PipelineFlag::Cutout : PipelineFlag::None);
        if (rigid && !make_pipeline(m_device, m_light_pass, packed.layout, linked.rigid[i] ? linked.rigid[i] : key.vertex, fragments[i], flags,
                         m_vk, packed.rigid[i].full, error, "Forward+ level", key.locations, {}, 0, &packed.rigid[i].specialized))
            return false;
        if (wind && !make_pipeline(m_device, m_light_pass, packed.layout, linked.wind[i] ? linked.wind[i] : key.wind_vertex, fragments[i], flags,
                        m_vk, packed.wind[i].full, error, "Forward+ tree", key.wind_locations, {}, 0, &packed.wind[i].specialized))
            return false;
    }
    return true;
}

// Slot-local copy: binding 2 is unused cloud data for opaque materials.
bool DeferredPass::prepare_direct_weather(const FrameRecordingContext& frame, VkImageView rain, VkSampler sampler, VkDescriptorImageInfo sun,
    VkDescriptorImageInfo depth, VkDescriptorBufferInfo extra, VkDescriptorImageInfo dynamic_atlas, VkDescriptorImageInfo static_atlas,
    VkDescriptorBufferInfo shadows, VkDescriptorImageInfo projection, VkDescriptorImageInfo visibility, VkDescriptorImageInfo indirect, ForwardReceiverMode receiver_mode)
{
    m_receiver_mode = receiver_mode;
    m_direct_environment = VK_NULL_HANDLE;
    const auto source = m_weather_image_descriptors.find(m_forward_weather);
    const auto shapes = m_weather_image_shapes.find(m_forward_weather);
    if (!rain ||
        !sampler ||
        !extra.buffer ||
        !extra.range ||
        frame.frame_index >= m_direct_weather.size() ||
        source == m_weather_image_descriptors.end() ||
        shapes == m_weather_image_shapes.end())
        return false;
    auto& set = m_direct_weather[frame.frame_index];
    auto& resources = m_direct_resources[frame.frame_index];
    const auto& previous = resources.extra;
    auto images = source->second;
    auto image_shapes = shapes->second;
    if (sun.imageView || depth.imageView)
    {
        if (!sun.imageView || !sun.sampler || !depth.imageView || !depth.sampler)
            return false;
        images[0] = sun;
        images[1] = depth;
        image_shapes[0] = image_shapes[1] = { ShaderImageDimension::TwoD, false, false };
    }
    if (!static_atlas.imageView || !static_atlas.sampler || !shadows.buffer || !shadows.range || !projection.imageView || !projection.sampler)
        return false;
    images[3] = dynamic_atlas;
    image_shapes[3] = { ShaderImageDimension::TwoD, true, false };
    image_shapes[2] = { ShaderImageDimension::TwoD, false, false };
    images[2] = { sampler, rain, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL };
    if (set)
    {
        const auto& old = m_weather_image_descriptors.at(set);
        if (resources.shadows.buffer == shadows.buffer &&
            resources.static_atlas.imageView == static_atlas.imageView &&
            resources.static_atlas.sampler == static_atlas.sampler &&
            resources.projection.imageView == projection.imageView &&
            resources.projection.sampler == projection.sampler &&
            resources.projection.imageLayout == projection.imageLayout &&
            resources.visibility.imageView == visibility.imageView &&
            resources.visibility.sampler == visibility.sampler &&
            resources.visibility.imageLayout == visibility.imageLayout &&
            resources.indirect.imageView == indirect.imageView &&
            resources.indirect.sampler == indirect.sampler &&
            resources.indirect.imageLayout == indirect.imageLayout &&
            previous.buffer == extra.buffer &&
            previous.range == extra.range &&
            previous.offset == extra.offset &&
            std::equal(images.begin(), images.end(), old.begin(),
                [](const auto& a, const auto& b)
                {
                    return a.imageView == b.imageView && a.sampler == b.sampler && a.imageLayout == b.imageLayout;
                }))
        {
            m_direct_environment = set;
            return true;
        }
        release_material_descriptor_sets(set);
    }
    else
    {
        xr_string error;
        if (!allocate_set(m_direct_set_layout, set, error))
            return false;
    }
    if (!write_weather_descriptor_set(set, { 1, 1, 1, 1, 1, 1 }, images))
    {
        release_gbuffer(set);
        return false;
    }
    m_weather_image_descriptors[set] = images;
    m_weather_image_shapes[set] = image_shapes;
    rhi_commands::writeDeferred(m_vk, m_device, set,
        {
            { 6, extra, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER },
            { 7, static_atlas },
            { 8, shadows },
            { 9, projection },
            { 10, visibility },
            { 11, indirect }
    });
    resources = { extra, shadows, static_atlas, projection, visibility, indirect };
    m_direct_environment = set;
    return true;
}

VkDescriptorSet DeferredPass::direct_level_lighting(const FrameRecordingContext& frame, VkBuffer lights)
{
    const bool direct = m_level_pipeline_key.depth_only;
    const bool ready =
        direct && lighting_compatible(frame) && m_direct_environment && frame.image_index < m_forward_sets.size() && m_forward_sets[frame.image_index];
    if (!m_direct_level.layout || !ready || frame.frame_index >= m_direct_level.lighting.size())
        return VK_NULL_HANDLE;
    auto& set = m_direct_level.lighting[frame.frame_index];
    if (!lights || (!set && !try_allocate_set(m_direct_level.lighting_layout, set)))
        return VK_NULL_HANDLE;
    const auto& images = m_weather_image_descriptors.at(m_direct_environment);
    const auto& resources = m_direct_resources[frame.frame_index];
    const VkDescriptorBufferInfo uniform{ lights, 0, sizeof(ForwardLightUniform) };
    rhi_commands::writeDeferred(m_vk, m_device, set,
        {
            { 0, uniform },
            { 1, images[4] },
            { 2, images[5] },
            { 3, images[2] },
            { 4, images[0] },
            { 5, images[1] },
            { 6, resources.extra, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER },
            { 7, images[3] },
            { 8, resources.static_atlas },
            { 9, resources.shadows },
            { 10, resources.projection },
            { 11, resources.visibility },
            { 12, resources.indirect }
    });
    return set;
}

void DeferredPass::release_level_bindless()
{
    for (auto& set : m_direct_level.lighting)
        if (set)
            release_gbuffer(set);
    for (const auto* group : { &m_direct_level.wind, &m_direct_level.rigid })
        for (const auto& color : *group)
            destroy_forward_color(color);
    if (m_direct_level.layout)
        rhi_commands::destroyLayout(m_vk, m_device, m_direct_level.layout);
    if (m_direct_level.lighting_layout)
        rhi_commands::destroySetLayout(m_vk, m_device, m_direct_level.lighting_layout);
    m_direct_level = {};
    if (m_level_bindless_layout)
    {
        const auto release = [&](const auto& pipelines)
        {
            for (auto it = pipelines.begin(); it != pipelines.end(); ++it)
                if (*it && std::find(pipelines.begin(), it, *it) == it)
                    rhi_commands::destroyPipeline(m_vk, m_device, *it);
        };
        release(m_level_wind_pipelines);
        release(m_level_bindless_pipelines);
        rhi_commands::destroyLayout(m_vk, m_device, m_level_bindless_layout);
    }
    m_level_pipeline_key = {};
    m_level_bindless_pipelines = {};
    m_level_wind_pipelines = {};
    m_level_bindless_layout = {};
}

std::optional<uint32_t> DeferredPass::LevelBindlessFrame::store_record(LevelBindlessSlot& material, const LevelBindlessMaterial& record,
    const TextureMatrixSet* matrices, float alpha, float scale)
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
        material.records.push_back({ matrices, alpha, scale, index });
        previous.emplace_back();
    }
    cpu_records[index] = record;
    record_use[index] = LevelBindlessRecordUse::Dirty;
    ++count;
    return index;
}

void DeferredPass::LevelBindlessScope::finish()
{
    auto* frame = m_pass.m_level_bindless_frame;
    m_pass.m_level_bindless_frame = nullptr;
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
        const auto revision = m_level_material_revisions.find(entry.first);
        if (revision == m_level_material_revisions.end() || revision->second != entry.second.revision)
            return true;
    }
    return false;
}

bool DeferredPass::try_level_bindless(const FrameRecordingContext& frame, VkBuffer vertices, IndexBufferBinding indices, uint32_t index_count,
    uint32_t first_index, int32_t vertex_base, const float (&mvp)[16], const GamePipeline& game, VkDescriptorSet material, float alpha_ref,
    float scale, const TextureMatrixSet* matrices, bool retry) const
{
    auto* batch = m_level_bindless_frame;
    if (!batch || !m_level_bindless_layout)
        return false;
    using Clock = std::chrono::steady_clock;
    auto sample_start = batch->profile ? Clock::now() : Clock::time_point{};
    const auto sample = [&](double& elapsed)
    {
        if (batch->profile)
        {
            const auto now = Clock::now();
            elapsed += std::chrono::duration<double, std::milli>(now - sample_start).count();
            sample_start = now;
        }
    };
    const auto index = game.level_variant;
    const bool wind = game.tree_wind;
    const auto& variant = LEVEL_BINDLESS_VARIANTS[index];
    const auto direct = (wind ? m_direct_level.wind : m_direct_level.rigid)[index].select(m_receiver_mode);
    const bool packed = direct && batch->lighting;
    if (m_level_pipeline_key.depth_only && packed != lighting_compatible(frame))
        return false;
    const auto layout = packed ? m_direct_level.layout : m_level_bindless_layout;
    const auto pipeline = packed ? direct : (wind ? m_level_wind_pipelines : m_level_bindless_pipelines)[index];
    if (!pipeline)
    {
        ++batch->unsupported_vertex;
        return false;
    }
    // With no fragment stage, only position and wind affect depth. Avoid
    // building a material record or touching the texture table for this draw.
    if (m_level_pipeline_key.depth_only && !packed && !variant.alpha_test)
    {
        m_command_cache.bind(m_vk, frame, pipeline, layout, vertices, indices, VK_NULL_HANDLE);
        m_command_cache.push(m_vk, frame.command_buffer, layout, m_game_stage_flags, 0, sizeof(mvp), mvp);
        if (wind)
            m_command_cache.push(m_vk, frame.command_buffer, layout, m_game_stage_flags, 64, sizeof(m_tree_wind), &m_tree_wind);
        m_command_cache.draw_indexed(m_vk, frame.command_buffer, index_count, 1, first_index, vertex_base, g_level_bindless_indirect);
        return true;
    }
    // Retry once with a fresh descriptor namespace. Re-intern every role
    // because image and sampler indices are local to the page.
    const auto retry_on_next_page = [&]()
    {
        return retry &&
            batch->advance_page() &&
            try_level_bindless(frame, vertices, indices, index_count, first_index, vertex_base, mvp, game, material, alpha_ref, scale,
                matrices, false);
    };
    auto slots = batch->texture_slots->find(material);
    if (slots == batch->texture_slots->end())
    {
        const auto source = m_material_image_descriptors.find(material);
        const auto revision = m_level_material_revisions.find(material);
        if (source == m_material_image_descriptors.end() || revision == m_level_material_revisions.end())
        {
            ++batch->missing_material;
            sample(batch->material_ms);
            return false;
        }
        constexpr uint32_t bindings[]{ 0, 1, 2, 36, 7, 8, 9, 10, 15, 19, 16, 17, 18 };
        std::array<uint32_t, 16> texture_slots{};
        xr_string error;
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
        slots = batch->texture_slots->emplace(material, LevelBindlessSlot{ texture_slots, revision->second }).first;
    }

    LevelBindlessMaterial record{};
    record.surface = material_surface(material);
    // Keep the diffuse channel selection when disabling the normal map.
    if (!g_detail_bump)
        record.surface.detail_normal = -record.surface.detail_normal;
    auto flags = static_cast<uint32_t>(std::max(record.surface.external_normal, 0.f) + .5f);
    if (g_steep_parallax)
        flags |= SURFACE_MAP_STEEP_PARALLAX;
    else
        flags &= ~SURFACE_MAP_STEEP_PARALLAX;
    record.surface.external_normal = static_cast<float>(flags);
    record.alpha_and_scale = { alpha_ref, scale, 0, 0 };
    for (size_t slot = 0; slot < 2; ++slot)
    {
        auto* rows = record.texture_rows.data() + slot * 2;
        rows[0][0] = rows[1][1] = 1.f;
        if (matrices && matrices->enabled[slot])
        {
            const auto matrix = matrices->values[slot].evaluate(Device.fTimeGlobal, reinterpret_cast<const float*>(&Device.mView));
            std::copy_n(matrix.begin(), 2, rows);
        }
    }
    record.texture_slots = slots->second.indices;
    const auto first_instance = batch->store_record(slots->second, record, matrices, alpha_ref, scale);
    sample(batch->material_ms);
    if (!first_instance)
        return retry_on_next_page();
    require_material(material, true);
    m_command_cache.bind(m_vk, frame, pipeline, layout, vertices, indices, VK_NULL_HANDLE, VK_NULL_HANDLE, batch->profile ? &batch->bindings : nullptr);
    sample(batch->state_ms);
    const bool bound = m_command_cache.bind_auxiliary_sets(m_vk, frame.command_buffer, layout, m_geometry_layout, batch->records, batch->textures->set(),
        batch->textures->table());
    batch->table_binds += bound;
    if (packed)
    {
        if (bound)
            rhi_commands::sets(m_vk.cmd_bind_descriptor_sets, frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 3, 1, &batch->lighting, 0, nullptr);
    }
    sample(batch->auxiliary_ms);
    m_command_cache.push(m_vk, frame.command_buffer, layout, m_game_stage_flags, 0, sizeof(mvp), mvp);
    const float camera[4]{ Device.vCameraPosition.x, Device.vCameraPosition.y, Device.vCameraPosition.z, 1.f };
    if (wind)
    {
        static_assert(sizeof(TreeWindParameters) == 24 && offsetof(TreeWindParameters, direction) == 16);
        m_command_cache.push(m_vk, frame.command_buffer, layout, m_game_stage_flags, 64, sizeof(m_tree_wind), &m_tree_wind);
    }
    m_command_cache.push(m_vk, frame.command_buffer, layout, m_game_stage_flags, 112, sizeof(camera), camera);
    sample(batch->push_ms);
    m_command_cache.draw_indexed(m_vk, frame.command_buffer, index_count, 1, first_index, vertex_base, g_level_bindless_indirect, *first_instance);
    sample(batch->draw_ms);
    return true;
}

bool DeferredPass::create_visibility_gbuffer_pipeline(VkRenderPass render_pass, VkPipelineLayout layout, VkShaderModule vertex, VkShaderModule fragment,
    VkPipeline& pipeline, xr_string& error) const
{
    return make_pipeline(m_device, render_pass, layout, vertex, fragment, PipelineFlag::GBuffer, m_vk, pipeline, error, "visibility G-buffer resolve");
}

void DeferredPass::draw_visibility_gbuffer(const FrameRecordingContext& frame, VkPipeline pipeline, VkPipelineLayout layout, FrameBinding sources) const
{
    viewport_scissor(frame, m_vk);
    rhi_commands::pipeline(m_vk.cmd_bind_pipeline, frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline, m_vk.deferred_pipelines.get());
    rhi_commands::sets(m_vk.cmd_bind_descriptor_sets, frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &sources.set, 0, nullptr,
        &sources.owner);
    rhi_commands::draw(m_vk.cmd_draw, frame.command_buffer, 3, 1, 0, 0);
}

DeferredLight make_environment_deferred_light(const DeferredEnvironment& environment)
{
    const auto safe_nonnegative = [](float value)
    {
        return std::isfinite(value) ? std::max(value, 0.f) : 0.f;
    };
    float direction[3]{ environment.sun_direction[0], environment.sun_direction[1], environment.sun_direction[2] };
    const float magnitude = std::sqrt(direction[0] * direction[0] + direction[1] * direction[1] + direction[2] * direction[2]);
    if (std::isfinite(magnitude) && magnitude > 1e-6f)
        for (float& value : direction)
            value /= magnitude;
    else
    {
        direction[0] = 0.f;
        direction[1] = -1.f;
        direction[2] = 0.f;
    }

    const auto luminance = [&](const float (&color)[3])
    {
        return 0.2126f * safe_nonnegative(color[0]) + 0.7152f * safe_nonnegative(color[1]) + 0.0722f * safe_nonnegative(color[2]);
    };
    // The static hemisphere channel already records visibility. Keep its
    // weather intensity separate from ambient so indoor lightmaps can supply
    // the actual indirect contribution instead of multiplying a small ambient.
    const float ambient = luminance(environment.ambient_color);
    return {
        {                               direction[0],                               direction[1],                               direction[2],                           ambient },
        { safe_nonnegative(environment.sun_color[0]), safe_nonnegative(environment.sun_color[1]), safe_nonnegative(environment.sun_color[2]),                               0.f },
        {                                        1.f,                                        1.f,                                        1.f, luminance(environment.hemi_color) }
    };
}

bool DeferredPass::initialize(VkDevice device, VkRenderPass geometry_pass, VkRenderPass light_pass, VkShaderModule geometry_vertex,
    VkShaderModule geometry_fragment, VkShaderModule alpha_test_fragment, VkShaderModule transparent_fragment, VkShaderModule light_vertex,
    VkShaderModule light_fragment, VkShaderModule weather_fragment, const ScenePassDispatch& dispatch, xr_string& error, VkRenderPass shadow_pass,
    VkShaderModule shadow_vertex, VkShaderModule shadow_opaque, VkShaderModule shadow_cutout, VkRenderPass local_shadow_pass,
    VkShaderModule local_light_fragment, VkShaderModule water_fragment, VkShaderModule shadow_skin, VkShaderModule multisampled_light_fragment,
    VkShaderModule multisampled_weather_fragment, VkShaderModule multisampled_local_light_fragment, VkRenderPass auxiliary_shadow_pass,
    VkRenderPass color_lighting_pass, VkShaderModule water_environment_fragment, VkShaderModule shadow_detail, VkShaderModule detail_cutout)
{
    destroy();
    if (!device ||
        !geometry_pass ||
        !light_pass ||
        !geometry_vertex ||
        !geometry_fragment ||
        !alpha_test_fragment ||
        !transparent_fragment ||
        !light_vertex ||
        bool(light_fragment) != bool(weather_fragment) ||
        !dispatch.create_pipeline_layout ||
        !dispatch.destroy_pipeline_layout ||
        !dispatch.create_graphics_pipelines ||
        !dispatch.destroy_pipeline ||
        !dispatch.create_descriptor_set_layout ||
        !dispatch.destroy_descriptor_set_layout ||
        !dispatch.create_descriptor_pool ||
        !dispatch.destroy_descriptor_pool ||
        !dispatch.allocate_descriptor_sets ||
        !dispatch.update_descriptor_sets ||
        !dispatch.cmd_bind_pipeline ||
        !dispatch.cmd_set_viewport ||
        !dispatch.cmd_set_scissor ||
        !dispatch.cmd_bind_vertex_buffers ||
        !dispatch.cmd_bind_index_buffer ||
        !dispatch.cmd_bind_descriptor_sets ||
        !dispatch.cmd_push_constants ||
        !dispatch.cmd_draw_indexed ||
        !dispatch.cmd_draw)
    {
        error = "deferred pass requires Vulkan shaders and procedures";
        return false;
    }
    constexpr VkShaderStageFlags base_stages = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    constexpr VkShaderStageFlags optional_stages =
        VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT | VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT | VK_SHADER_STAGE_GEOMETRY_BIT;
    if ((dispatch.game_stage_flags & base_stages) != base_stages ||
        (dispatch.game_stage_flags & ~(base_stages | optional_stages)) ||
        bool(dispatch.game_stage_flags & VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT) !=
            bool(dispatch.game_stage_flags & VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT))
    {
        error = "invalid Vulkan game shader stage mask";
        return false;
    }
    error.clear();
    m_device = device;
    m_geometry_pass = geometry_pass;
    m_light_pass = light_pass;
    m_shadow_pass = shadow_pass;
    m_local_shadow_pass = local_shadow_pass;
    m_vk = dispatch;
    if (m_vk.scene_device)
        m_vk.deferred_pipelines = rhi_commands::makeDeferredPipelines(*m_vk.scene_device);
    m_game_stage_flags = dispatch.game_stage_flags;
#define VK_STEP(label, expression)                                                                             \
    do                                                                                                         \
    {                                                                                                          \
        const VkResult step_result = (expression);                                                             \
        if (step_result != VK_SUCCESS)                                                                         \
        {                                                                                                      \
            error = xr_string(label) + " failed: VkResult=" + xr_to_string(static_cast<int>(step_result)); \
            goto failed;                                                                                       \
        }                                                                                                      \
    } while (false)
    const VkDescriptorSetLayoutBinding bindings[]{
        { 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr },
        { 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr },
        { 2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr },
        { 3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr }
    };
    const VkDescriptorSetLayoutBinding gbuffer_bindings[]{
        bindings[0], bindings[1], bindings[2], bindings[3], {  4,         VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr },
        {  5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr },
        {  6, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr },
        {  7, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr },
        {  8, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr },
        {  9, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr },
        { 10, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr }
    };
    VkDescriptorSetLayoutBinding weather_bindings[]{
        bindings[0], bindings[1], bindings[2], bindings[3], {  4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr },
        {  5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr },
        {  6,         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr },
        {  7, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr },
        {  8,         VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr },
        {  9, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr },
        { 10, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr },
        { 11, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr }
    };
    const VkDescriptorSetLayoutBinding storage_binding{ 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, m_game_stage_flags, nullptr };
    const VkDescriptorSetLayoutBinding forward_bindings[]{
        { 0,         VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, m_game_stage_flags, nullptr },
        { 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1, m_game_stage_flags, nullptr }
    };
    const VkDescriptorSetLayoutBinding local_bindings[]{
        { 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr },
        { 1,         VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr },
        { 2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr },
        { 3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr }
    };
    const VkDescriptorSetLayoutBinding water_bindings[]{
        { 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr },
        { 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr },
        { 2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr },
        { 3,         VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr }
    };
    VkDescriptorSetLayoutCreateInfo descriptor{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    std::array<VkDescriptorSetLayoutBinding, SURFACE_MATERIAL_TEXTURE_COUNT> material_bindings{};
    // Water needs three additional scene samplers and six weather samplers.
    // Keep common material bindings shared. Only shaders using extra maps
    // need a sparse layout derived from their actual SPIR-V bindings.
    m_base_material_counts.fill(0);
    for (uint32_t i = 0; i < material_bindings.size(); ++i)
    {
        const bool shared = m_vk.sampler_limit >= 31 ? i < 20 || i == 36 : i < 4 || i == 15 || i == 36;
        if (!shared && (m_vk.compact_materials || m_vk.sampler_limit < SURFACE_MATERIAL_TEXTURE_COUNT + 10))
            continue;
        m_base_material_counts[i] = 1;
        material_bindings[descriptor.bindingCount++] = { i, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, m_game_stage_flags, nullptr };
    }
    for (auto& binding : weather_bindings)
        binding.stageFlags = m_game_stage_flags;
    descriptor.pBindings = material_bindings.data();
    VK_STEP("vkCreateDescriptorSetLayout(material)", rhi_commands::createSetLayout(m_vk, device, descriptor, &m_material_layout));
    descriptor.bindingCount = 1;
    descriptor.pBindings = &storage_binding;
    VK_STEP("vkCreateDescriptorSetLayout(storage)", rhi_commands::createSetLayout(m_vk, device, descriptor, &m_storage_layout));
    descriptor.pBindings = gbuffer_bindings;
    descriptor.bindingCount = 11;
    VK_STEP("vkCreateDescriptorSetLayout(gbuffer)", rhi_commands::createSetLayout(m_vk, device, descriptor, &m_gbuffer_layout));
    descriptor.pBindings = weather_bindings;
    descriptor.bindingCount = 6;
    VK_STEP("vkCreateDescriptorSetLayout(weather)", rhi_commands::createSetLayout(m_vk, device, descriptor, &m_weather_set_layout));
    descriptor.bindingCount = std::size(weather_bindings);
    VK_STEP("vkCreateDescriptorSetLayout(direct)", rhi_commands::createSetLayout(m_vk, device, descriptor, &m_direct_set_layout));
    descriptor.pBindings = local_bindings;
    descriptor.bindingCount = std::size(local_bindings);
    VK_STEP("vkCreateDescriptorSetLayout(local light)", rhi_commands::createSetLayout(m_vk, device, descriptor, &m_local_set_layout));
    descriptor.pBindings = water_bindings;
    descriptor.bindingCount = std::size(water_bindings);
    VK_STEP("vkCreateDescriptorSetLayout(water)", rhi_commands::createSetLayout(m_vk, device, descriptor, &m_water_set_layout));
    descriptor.pBindings = forward_bindings;
    descriptor.bindingCount = m_vk.buffered_draws ? 2 : 1;
    VK_STEP("vkCreateDescriptorSetLayout(forward)", rhi_commands::createSetLayout(m_vk, device, descriptor, &m_forward_layout));
    if (!m_vk.deferred_pipelines)
    {
        // Mobile material sets live in separate on-demand pools. Reserve
        // the general pool for G-buffer, lights, weather and water bindings.
        const VkDescriptorPoolSize sizes[]{
            { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, compact_materials() ? 16384u : 393216u },
            {         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,                                   4096 },
            {         VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,                                   4096 },
            { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,                                   4096 }
        };
        VkDescriptorPoolCreateInfo pool{ VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
        pool.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
        pool.maxSets = 8192;
        pool.poolSizeCount = m_vk.buffered_draws ? 4 : 3;
        pool.pPoolSizes = sizes;
        VK_STEP("vkCreateDescriptorPool(deferred)", m_vk.create_descriptor_pool(device, &pool, nullptr, &m_pool));
    }
    {
        // Shadow pushes always fit the 128-byte core limit.
        const VkPushConstantRange camera{ m_game_stage_flags, 0, game_push_size(m_vk.buffered_draws) };
        const VkPushConstantRange light{ VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(DeferredLight) };
        VkPipelineLayoutCreateInfo layout{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
        layout.pushConstantRangeCount = 1;
        const VkDescriptorSetLayout forward_sets[]{ m_material_layout, m_forward_layout, m_weather_set_layout };
        layout.setLayoutCount = 3;
        layout.pSetLayouts = forward_sets;
        layout.pPushConstantRanges = &camera;
        VK_STEP("vkCreatePipelineLayout(geometry)", rhi_commands::createLayout(m_vk, device, layout, &m_geometry_layout));
        const VkDescriptorSetLayout skinned_sets[]{ m_material_layout, m_storage_layout, m_forward_layout, m_weather_set_layout };
        layout.setLayoutCount = 4;
        layout.pSetLayouts = skinned_sets;
        VK_STEP("vkCreatePipelineLayout(skinned)", rhi_commands::createLayout(m_vk, device, layout, &m_skinned_layout));
        layout.setLayoutCount = 1;
        layout.pSetLayouts = &m_gbuffer_layout;
        layout.pPushConstantRanges = &light;
        VK_STEP("vkCreatePipelineLayout(light)", rhi_commands::createLayout(m_vk, device, layout, &m_light_layout));
        const VkDescriptorSetLayout weather_sets[]{ m_gbuffer_layout, m_weather_set_layout };
        const VkPushConstantRange weather_range{ VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(WeatherLighting) };
        layout.setLayoutCount = 2;
        layout.pSetLayouts = weather_sets;
        layout.pPushConstantRanges = &weather_range;
        VK_STEP("vkCreatePipelineLayout(weather)", rhi_commands::createLayout(m_vk, device, layout, &m_weather_layout));
        const VkDescriptorSetLayout local_sets[]{ m_gbuffer_layout, m_local_set_layout };
        layout.pSetLayouts = local_sets;
        layout.pushConstantRangeCount = 0;
        layout.pPushConstantRanges = nullptr;
        VK_STEP("vkCreatePipelineLayout(local light)", rhi_commands::createLayout(m_vk, device, layout, &m_local_light_layout));
        const VkDescriptorSetLayout water_sets[]{ m_material_layout, m_water_set_layout, m_weather_set_layout };
        const VkPushConstantRange water_ranges[]{
            {   VK_SHADER_STAGE_VERTEX_BIT,                  0, sizeof(float) * 16 },
            { VK_SHADER_STAGE_FRAGMENT_BIT, sizeof(float) * 16,  sizeof(float) * 6 }
        };
        layout.setLayoutCount = std::size(water_sets);
        layout.pSetLayouts = water_sets;
        layout.pushConstantRangeCount = 2;
        layout.pPushConstantRanges = water_ranges;
        VK_STEP("vkCreatePipelineLayout(water)", rhi_commands::createLayout(m_vk, device, layout, &m_water_layout));
    }
    if (!rebuild_scene_pipelines(geometry_pass, light_pass, dispatch.gbuffer_samples, geometry_vertex, geometry_fragment, alpha_test_fragment,
            transparent_fragment, light_vertex, light_fragment, weather_fragment, local_light_fragment, water_fragment, multisampled_light_fragment,
            multisampled_weather_fragment, multisampled_local_light_fragment, error, color_lighting_pass, water_environment_fragment))
        goto failed;
    if (shadow_pass)
    {
        constexpr VkSpecializationMapEntry wind_entry{ 0, 0, sizeof(VkBool32) };
        constexpr VkBool32 wind_disabled = VK_FALSE;
        const VkSpecializationInfo rigid_specialization{ 1, &wind_entry, sizeof(wind_disabled), &wind_disabled };
        GamePipelineStages rigid;
        rigid.vertex_specialization = &rigid_specialization;
        constexpr auto flags = PipelineFlag::Geometry | PipelineFlag::Shadow;
        constexpr auto skin_flags = flags | PipelineFlag::Skinned;
        const auto build_shadows = [&](VkRenderPass pass, ShadowPipelines& pipelines)
        {
            if (!make_pipeline(device, pass, m_geometry_layout, shadow_vertex, shadow_opaque, flags, m_vk, pipelines.opaque, error, "shadow opaque",
                    vertex_inputs::SHADOW, rigid) ||
                !make_pipeline(device, pass, m_geometry_layout, shadow_vertex, shadow_cutout, flags, m_vk, pipelines.cutout, error, "shadow cutout",
                    vertex_inputs::SHADOW, rigid) ||
                !make_pipeline(device, pass, m_geometry_layout, shadow_vertex, shadow_opaque, flags, m_vk, pipelines.wind_opaque, error, "wind shadow opaque",
                    vertex_inputs::SHADOW) ||
                !make_pipeline(device, pass, m_geometry_layout, shadow_vertex, shadow_cutout, flags, m_vk, pipelines.wind_cutout, error, "wind shadow cutout",
                    vertex_inputs::SHADOW))
                return false;
            constexpr auto detail_inputs = vertex_inputs::location(0) |
                vertex_inputs::location(2) |
                vertex_inputs::location(5) |
                vertex_inputs::location(9) |
                vertex_inputs::location(10) |
                vertex_inputs::location(12) |
                vertex_inputs::location(13);
            if (shadow_detail &&
                !make_pipeline(device, pass, m_geometry_layout, shadow_detail, detail_cutout, flags | PipelineFlag::Instanced, m_vk, pipelines.detail_cutout,
                    error, "detail shadow", detail_inputs))
                return false;
            return !shadow_skin ||
                (make_pipeline(device, pass, m_skinned_layout, shadow_skin, shadow_opaque, skin_flags, m_vk, pipelines.skin_opaque, error, "GPU skinned shadow",
                     vertex_inputs::SHADOW_SKIN) &&
                    make_pipeline(device, pass, m_skinned_layout, shadow_skin, shadow_cutout, skin_flags, m_vk, pipelines.skin_cutout, error,
                        "GPU skinned cutout shadow", vertex_inputs::SHADOW_SKIN));
        };
        if (!shadow_vertex ||
            !shadow_opaque ||
            !shadow_cutout ||
            !build_shadows(shadow_pass, m_shadow_pipelines) ||
            (auxiliary_shadow_pass && !build_shadows(auxiliary_shadow_pass, m_auxiliary_shadow_pipelines)))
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

bool DeferredPass::rebuild_scene_pipelines(VkRenderPass geometry_pass, VkRenderPass light_pass, VkSampleCountFlagBits samples, VkShaderModule geometry_vertex,
    VkShaderModule geometry_fragment, VkShaderModule alpha_test_fragment, VkShaderModule transparent_fragment, VkShaderModule light_vertex,
    VkShaderModule light_fragment, VkShaderModule weather_fragment, VkShaderModule local_light_fragment, VkShaderModule water_fragment,
    VkShaderModule multisampled_light_fragment, VkShaderModule multisampled_weather_fragment, VkShaderModule multisampled_local_light_fragment,
    xr_string& error, VkRenderPass color_lighting_pass, VkShaderModule water_environment_fragment)
{
    const VkDevice device = m_device;
    const VkRenderPass shadow_pass = m_shadow_pass, local_shadow_pass = m_local_shadow_pass;
    auto dispatch = m_vk;
    dispatch.gbuffer_samples = samples;

    struct Pipelines
    {
        VkPipeline m_geometry{};
        VkPipeline m_alpha_test{};
        VkPipeline m_transparent{};
        VkPipeline m_hud{};
        VkPipeline m_lighting{};
        VkPipeline m_weather_pipeline{};
        VkPipeline m_sunless_weather_pipeline{};
        VkPipeline m_multisampled_lighting{};
        VkPipeline m_multisampled_weather_pipeline{};
        VkPipeline m_local_light_pipeline{};
        VkPipeline m_multisampled_local_light_pipeline{};
        VkPipeline m_water_pipeline{}, m_water_environment_pipeline{};
        ColorLightingPipelines color_lighting{};
    } next;

    const auto release = [&]
    {
        if (next.m_geometry)
            rhi_commands::destroyPipeline(m_vk, m_device, next.m_geometry);
        if (next.m_alpha_test)
            rhi_commands::destroyPipeline(m_vk, m_device, next.m_alpha_test);
        if (next.m_transparent)
            rhi_commands::destroyPipeline(m_vk, m_device, next.m_transparent);
        if (next.m_hud)
            rhi_commands::destroyPipeline(m_vk, m_device, next.m_hud);
        if (next.m_lighting)
            rhi_commands::destroyPipeline(m_vk, m_device, next.m_lighting);
        if (next.m_weather_pipeline)
            rhi_commands::destroyPipeline(m_vk, m_device, next.m_weather_pipeline);
        if (next.m_sunless_weather_pipeline)
            rhi_commands::destroyPipeline(m_vk, m_device, next.m_sunless_weather_pipeline);
        if (next.m_multisampled_lighting)
            rhi_commands::destroyPipeline(m_vk, m_device, next.m_multisampled_lighting);
        if (next.m_multisampled_weather_pipeline)
            rhi_commands::destroyPipeline(m_vk, m_device, next.m_multisampled_weather_pipeline);
        if (next.m_local_light_pipeline)
            rhi_commands::destroyPipeline(m_vk, m_device, next.m_local_light_pipeline);
        if (next.m_multisampled_local_light_pipeline)
            rhi_commands::destroyPipeline(m_vk, m_device, next.m_multisampled_local_light_pipeline);
        if (next.m_water_pipeline)
            rhi_commands::destroyPipeline(m_vk, m_device, next.m_water_pipeline);
        if (next.m_water_environment_pipeline)
            rhi_commands::destroyPipeline(m_vk, m_device, next.m_water_environment_pipeline);
        for (const auto pipeline :
            { next.color_lighting.combine, next.color_lighting.weather, next.color_lighting.sunless_weather, next.color_lighting.local_light })
            if (pipeline)
                rhi_commands::destroyPipeline(m_vk, m_device, pipeline);
    };
    if (!m_forward_only &&
        (!make_pipeline(device, geometry_pass, m_geometry_layout, geometry_vertex, geometry_fragment, PipelineFlag::Geometry | PipelineFlag::GBuffer, dispatch,
             next.m_geometry, error, "geometry") ||
            !make_pipeline(device, geometry_pass, m_geometry_layout, geometry_vertex, alpha_test_fragment,
                PipelineFlag::Geometry | PipelineFlag::GBuffer | PipelineFlag::Cutout, dispatch, next.m_alpha_test, error, "alpha test")))
        goto failed;
    if (!make_pipeline(device, light_pass, m_geometry_layout, geometry_vertex, transparent_fragment, PipelineFlag::Geometry | PipelineFlag::Transparent,
            dispatch, next.m_transparent, error, "transparent") ||
        !make_pipeline(device, light_pass, m_geometry_layout, geometry_vertex, transparent_fragment, PipelineFlag::Geometry | PipelineFlag::Hud, dispatch,
            next.m_hud, error, "HUD"))
        goto failed;
    if (m_forward_only &&
        !make_pipeline(device, light_pass, m_weather_layout, light_vertex, weather_fragment, PipelineFlag::ForwardColor, dispatch, next.m_weather_pipeline, error,
            "forward sky"))
        goto failed;
    if (!m_forward_only &&
        light_fragment &&
        (!make_pipeline(device, light_pass, m_light_layout, light_vertex, light_fragment, PipelineFlag::None, dispatch, next.m_lighting, error, "lighting") ||
            !make_pipeline(device, light_pass, m_weather_layout, light_vertex, weather_fragment, PipelineFlag::None, dispatch, next.m_weather_pipeline, error,
                "weather")))
        goto failed;
    if (!m_forward_only &&
        multisampled_light_fragment &&
        multisampled_weather_fragment &&
        (!make_pipeline(device, light_pass, m_light_layout, light_vertex, multisampled_light_fragment, PipelineFlag::None, dispatch, next.m_multisampled_lighting,
             error, "multisample lighting") ||
            !make_pipeline(device, light_pass, m_weather_layout, light_vertex, multisampled_weather_fragment, PipelineFlag::None, dispatch,
                next.m_multisampled_weather_pipeline, error, "multisample weather")))
        goto failed;
    if (m_forward_only && local_shadow_pass && local_light_fragment)
    {
        if (!m_forward_volume_layout)
        {
            const VkDescriptorSetLayout sets[]{ m_direct_set_layout, m_local_set_layout };
            const VkPushConstantRange fog{ VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(float) * 4 };
            VkPipelineLayoutCreateInfo layout{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
            layout.setLayoutCount = std::size(sets);
            layout.pSetLayouts = sets;
            layout.pushConstantRangeCount = 1;
            layout.pPushConstantRanges = &fog;
            if (rhi_commands::createLayout(m_vk, device, layout, &m_forward_volume_layout) != VK_SUCCESS)
            {
                error = "vkCreatePipelineLayout(forward volume) failed";
                goto failed;
            }
        }
        if (!make_pipeline(device, light_pass, m_forward_volume_layout, light_vertex, local_light_fragment, PipelineFlag::Additive, dispatch,
                next.m_local_light_pipeline, error, "forward volumetric light"))
            goto failed;
    }
    if (!m_forward_only &&
        light_fragment &&
        local_shadow_pass &&
        (!shadow_pass ||
            !local_light_fragment ||
            !make_pipeline(device, light_pass, m_local_light_layout, light_vertex, local_light_fragment, PipelineFlag::Additive, dispatch,
                next.m_local_light_pipeline, error, "local light")))
        goto failed;
    if (!m_forward_only &&
        local_shadow_pass &&
        multisampled_local_light_fragment &&
        !make_pipeline(device, light_pass, m_local_light_layout, light_vertex, multisampled_local_light_fragment, PipelineFlag::Additive, dispatch,
            next.m_multisampled_local_light_pipeline, error, "multisample local light"))
        goto failed;
    if (water_fragment &&
        !make_pipeline(device, light_pass, m_water_layout, geometry_vertex, water_fragment,
            PipelineFlag::Geometry | PipelineFlag::Transparent | PipelineFlag::WaterDepthWrite, dispatch, next.m_water_pipeline, error, "water"))
        goto failed;
    if (water_environment_fragment &&
        !make_pipeline(device, light_pass, m_water_layout, geometry_vertex, water_environment_fragment,
            PipelineFlag::Geometry | PipelineFlag::Transparent | PipelineFlag::WaterDepthWrite, dispatch, next.m_water_environment_pipeline, error,
            "water environment"))
        goto failed;
    if (!m_forward_only &&
        light_fragment &&
        color_lighting_pass &&
        (!make_pipeline(device, color_lighting_pass, m_light_layout, light_vertex, light_fragment, PipelineFlag::None, dispatch, next.color_lighting.combine,
             error, "color-only lighting") ||
            !make_pipeline(device, color_lighting_pass, m_weather_layout, light_vertex, weather_fragment, PipelineFlag::None, dispatch,
                next.color_lighting.weather, error, "color-only weather") ||
            (local_shadow_pass &&
                !make_pipeline(device, color_lighting_pass, m_local_light_layout, light_vertex, local_light_fragment, PipelineFlag::Additive, dispatch,
                    next.color_lighting.local_light, error, "color-only local light"))))
        goto failed;
    if (!m_forward_only && weather_fragment && samples == VK_SAMPLE_COUNT_1_BIT)
    {
        constexpr VkSpecializationMapEntry sunless_entry{ 0, 0, sizeof(VkBool32) };
        constexpr VkBool32 sunless = VK_TRUE;
        const VkSpecializationInfo specialization{ 1, &sunless_entry, sizeof(sunless), &sunless };
        GamePipelineStages stages;
        stages.fragment_specialization = &specialization;
        const auto build_sunless = [&](VkRenderPass pass, VkPipeline& pipeline)
        {
            xr_string variant_error;
            if (make_pipeline(device, pass, m_weather_layout, light_vertex, weather_fragment, PipelineFlag::None, dispatch, pipeline, variant_error,
                    "sunless weather", 0, stages))
                return;
            if (pipeline)
                rhi_commands::destroyPipeline(m_vk, m_device, pipeline);
            pipeline = VK_NULL_HANDLE;
            Msg("! [renderer-vulkan] generic weather pipeline selected: %s", variant_error.c_str());
        };
        build_sunless(light_pass, next.m_sunless_weather_pipeline);
        if (color_lighting_pass)
            build_sunless(color_lighting_pass, next.color_lighting.sunless_weather);
    }
    if (m_volume_pipeline)
    {
        rhi_commands::destroyPipeline(m_vk, m_device, m_volume_pipeline);
        m_volume_pipeline = VK_NULL_HANDLE;
    }
    std::swap(m_geometry, next.m_geometry);
    std::swap(m_alpha_test, next.m_alpha_test);
    std::swap(m_transparent, next.m_transparent);
    std::swap(m_hud, next.m_hud);
    std::swap(m_lighting, next.m_lighting);
    std::swap(m_weather_pipeline, next.m_weather_pipeline);
    std::swap(m_sunless_weather_pipeline, next.m_sunless_weather_pipeline);
    std::swap(m_multisampled_lighting, next.m_multisampled_lighting);
    std::swap(m_multisampled_weather_pipeline, next.m_multisampled_weather_pipeline);
    std::swap(m_local_light_pipeline, next.m_local_light_pipeline);
    std::swap(m_multisampled_local_light_pipeline, next.m_multisampled_local_light_pipeline);
    std::swap(m_water_pipeline, next.m_water_pipeline);
    std::swap(m_water_environment_pipeline, next.m_water_environment_pipeline);
    std::swap(m_color_lighting, next.color_lighting);
    release();
    release_input_lighting();
    release_forward_points();
    release_level_bindless();
    m_geometry_pass = geometry_pass;
    m_light_pass = light_pass;
    m_vk.gbuffer_samples = samples;
    error.clear();
    return true;
failed:
    release();
    if (error.empty())
        error = "missing shader or render pass for Vulkan deferred pipeline";
    return false;
}

bool DeferredPass::try_allocate_set(VkDescriptorSetLayout layout, VkDescriptorSet& set) const
{
    set = VK_NULL_HANDLE;
    if (m_vk.deferred_pipelines)
        return rhi_commands::allocateDeferredSet(*m_vk.deferred_pipelines, layout, set);
    VkDescriptorSetAllocateInfo info{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
    info.descriptorPool = m_pool;
    info.descriptorSetCount = 1;
    info.pSetLayouts = &layout;
    return m_vk.allocate_descriptor_sets(m_device, &info, &set) == VK_SUCCESS && set;
}

bool DeferredPass::allocate_set(VkDescriptorSetLayout layout, VkDescriptorSet& set, xr_string& error)
{
    set = VK_NULL_HANDLE;
    if (!has_descriptor_pool())
    {
        error = "missing deferred texture or descriptor pool";
        return false;
    }
    if (!try_allocate_set(layout, set))
    {
        error = "deferred texture descriptor pool is exhausted";
        return false;
    }
    return true;
}

bool DeferredPass::allocate(VkDescriptorSetLayout layout, VkImageView first, VkImageView second, VkSampler sampler, VkDescriptorSet& set, xr_string& error)
{
    set = VK_NULL_HANDLE;
    if (!first || !sampler || (layout == m_gbuffer_layout && !second))
    {
        error = "missing deferred texture or descriptor pool";
        return false;
    }
    if (!allocate_set(layout, set, error))
        return false;
    const VkDescriptorImageInfo images[]{
        { sampler,  first, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
        { sampler, second, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL }
    };
    rhi_commands::writeDeferredImages(m_vk, m_device, set, 0, second ? 2 : 1, images);
    error.clear();
    return true;
}

void DeferredPass::set_material_image_shapes(VkDescriptorSet set, const std::array<ShaderImageShape, SURFACE_MATERIAL_TEXTURE_COUNT>& shapes)
{
    if (set)
    {
        m_material_image_shapes[set] = shapes;
        ++m_material_generation;
    }
}

bool DeferredPass::material_image_shapes_match(VkDescriptorSet set, const GamePipeline& pipeline) const
{
    const auto found = m_material_image_shapes.find(set);
    if (found == m_material_image_shapes.end() || !pipeline.material_image_layout_valid)
        return false;
    for (const auto& [binding, expected] : pipeline.material_images)
    {
        const ShaderImageShape& actual = found->second[binding];
        if (actual.dimension != expected.dimension || actual.arrayed != expected.arrayed || actual.multisampled != expected.multisampled)
            return false;
    }
    return true;
}

bool DeferredPass::write_material_descriptor_set(VkDescriptorSet target, const std::array<uint32_t, SURFACE_MATERIAL_TEXTURE_COUNT>& counts,
    const std::array<VkDescriptorImageInfo, SURFACE_MATERIAL_TEXTURE_COUNT>& images) const
{
    if (!target || !m_vk.update_descriptor_sets)
        return false;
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
    }
    rhi_commands::writeDeferredImages(m_vk, m_device, target, 0, uint32_t(images.size()), images.data(), counts.data());
    return true;
}

void DeferredPass::refresh_material_descriptor_sets(VkDescriptorSet set)
{
    const auto images = m_material_image_descriptors.find(set);
    const auto variants = m_material_descriptor_variants.find(set);
    if (images == m_material_image_descriptors.end() || variants == m_material_descriptor_variants.end())
        return;
    for (const auto& [layout, variant] : variants->second)
        write_material_descriptor_set(variant.set, variant.counts, images->second);
}

bool DeferredPass::allocate_material_set(VkDescriptorSetLayout layout, const std::array<uint32_t, SURFACE_MATERIAL_TEXTURE_COUNT>& counts, VkDescriptorSet& set) const
{
    if (!m_vk.deferred_pipelines && compact_materials())
    {
        uint32_t descriptors = 0;
        for (const auto count : counts)
            descriptors += count;
        return m_material_pools.allocate(m_device, m_vk, layout, descriptors, set) == VK_SUCCESS;
    }
    return try_allocate_set(layout, set);
}

void DeferredPass::free_set(VkDescriptorSet set) const
{
    if (m_vk.deferred_pipelines)
        rhi_commands::releaseDeferredSet(*m_vk.deferred_pipelines, set);
    else if (!m_material_pools.release(m_device, m_vk, set))
        m_vk.free_descriptor_sets(m_device, m_pool, 1, &set);
}

bool DeferredPass::prepare_particle_gbuffer()
{
    if (particle_gbuffer_layout())
        return true;
    if (!m_device || m_vk.sampler_limit < std::size(PARTICLE_GBUFFER_BINDINGS))
        return false;
    VkDescriptorSetLayoutBinding bindings[std::size(PARTICLE_GBUFFER_BINDINGS)]{};
    VkDescriptorSetLayoutCreateInfo info{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    info.pBindings = bindings;
    for (const uint32_t slot : PARTICLE_GBUFFER_BINDINGS)
        bindings[info.bindingCount++] = { slot, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr };
    VkDescriptorSetLayout layout{};
    if (rhi_commands::createSetLayout(m_vk, m_device, info, &layout) != VK_SUCCESS || !layout)
        return false;
    m_particle_gbuffer.material_layout = layout;
    for (const uint32_t slot : PARTICLE_GBUFFER_BINDINGS)
        m_particle_gbuffer.material_descriptor_counts[slot] = 1;
    return true;
}

VkDescriptorSet DeferredPass::particle_gbuffer_set(VkDescriptorSet material) const
{
    return particle_gbuffer_layout() ? material_descriptor_set(material, &m_particle_gbuffer) : VK_NULL_HANDLE;
}

void DeferredPass::require_material(VkDescriptorSet material, bool bindless) const
{
    if (!m_uploads || m_uploads->empty() || !material)
        return;
    const auto source = m_material_image_descriptors.find(material);
    if (source == m_material_image_descriptors.end())
        return;
    for (auto& upload : *m_uploads)
    {
        if (!upload.view)
            continue;
        for (const auto& descriptor : source->second)
            if (descriptor.imageView == upload.view)
            {
                upload.request(bindless ? TextureConsumer::Bindless : TextureConsumer::Material, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, true);
                break;
            }
    }
}

VkDescriptorSet DeferredPass::material_descriptor_set(VkDescriptorSet set, const GamePipeline* pipeline) const
{
    require_material(set);
    if (!pipeline || !pipeline->material_layout)
        return set;
    const auto images = m_material_image_descriptors.find(set);
    if (images == m_material_image_descriptors.end() || !has_descriptor_pool() || !m_vk.allocate_descriptor_sets)
        return VK_NULL_HANDLE;
    auto& variants = m_material_descriptor_variants[set];
    if (const auto found = variants.find(pipeline->material_layout); found != variants.end())
        return found->second.set;
    VkDescriptorSet result{};
    if (!allocate_material_set(pipeline->material_layout, pipeline->material_descriptor_counts, result))
        return VK_NULL_HANDLE;
    if (!write_material_descriptor_set(result, pipeline->material_descriptor_counts, images->second))
    {
        if (m_vk.free_descriptor_sets)
            free_set(result);
        return VK_NULL_HANDLE;
    }
    variants.emplace(pipeline->material_layout, MaterialDescriptorVariant{ result, pipeline->material_descriptor_counts });
    return result;
}

bool DeferredPass::weather_image_shapes_match(VkDescriptorSet set, const std::array<ShaderImageShape, 6>& expected, const std::array<uint32_t, 6>& counts) const
{
    const auto found = m_weather_image_shapes.find(set);
    if (found == m_weather_image_shapes.end())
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
    if (!target || !m_vk.update_descriptor_sets)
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
    rhi_commands::writeDeferredImages(m_vk, m_device, target, 0, uint32_t(images.size()), images.data(), counts.data());
    return true;
}

VkDescriptorSet DeferredPass::weather_descriptor_set(VkDescriptorSet set, const GamePipeline* pipeline) const
{
    if (pipeline && pipeline->omit_weather)
        return VK_NULL_HANDLE;
    if (!pipeline || !pipeline->weather_layout)
        return set;
    const auto images = m_weather_image_descriptors.find(set);
    if (images == m_weather_image_descriptors.end() ||
        !has_descriptor_pool() ||
        !m_vk.allocate_descriptor_sets ||
        !weather_image_shapes_match(set, pipeline->weather_image_shapes, pipeline->weather_descriptor_counts))
        return VK_NULL_HANDLE;
    auto& variants = m_weather_descriptor_variants[set];
    if (const auto found = variants.find(pipeline->weather_layout); found != variants.end())
        return found->second;
    VkDescriptorSet result{};
    if (!try_allocate_set(pipeline->weather_layout, result))
        return VK_NULL_HANDLE;
    if (!write_weather_descriptor_set(result, pipeline->weather_descriptor_counts, images->second))
    {
        if (m_vk.free_descriptor_sets)
            free_set(result);
        return VK_NULL_HANDLE;
    }
    variants.emplace(pipeline->weather_layout, result);
    return result;
}

void DeferredPass::release_material_descriptor_sets(VkDescriptorSet set)
{
    const auto found = m_material_descriptor_variants.find(set);
    if (found != m_material_descriptor_variants.end() && m_device && has_descriptor_pool() && m_vk.free_descriptor_sets)
        for (const auto& [layout, variant] : found->second)
            if (variant.set)
                free_set(variant.set);
    if (found != m_material_descriptor_variants.end())
        m_material_descriptor_variants.erase(found);
    const auto weather = m_weather_descriptor_variants.find(set);
    if (weather != m_weather_descriptor_variants.end() && m_device && has_descriptor_pool() && m_vk.free_descriptor_sets)
        for (const auto& [layout, variant] : weather->second)
            if (variant)
                free_set(variant);
    if (weather != m_weather_descriptor_variants.end())
        m_weather_descriptor_variants.erase(weather);
}

void DeferredPass::release_all_material_descriptor_sets()
{
    while (!m_material_descriptor_variants.empty() || !m_weather_descriptor_variants.empty())
    {
        if (!m_material_descriptor_variants.empty())
            release_material_descriptor_sets(m_material_descriptor_variants.begin()->first);
        else
            release_material_descriptor_sets(m_weather_descriptor_variants.begin()->first);
    }
}

void DeferredPass::destroy_forward_color(const ForwardColor& color)
{
    if (!m_vk.destroy_pipeline)
        return;
    if (color.full)
        rhi_commands::destroyPipeline(m_vk, m_device, color.full);
    for (VkPipeline variant : color.specialized)
        if (variant)
            rhi_commands::destroyPipeline(m_vk, m_device, variant);
}

void DeferredPass::destroy_game_pipeline(GamePipeline& pipeline)
{
    if (!m_device)
        return;
    destroy_forward_color(pipeline.direct);
    if (pipeline.input_handle && m_vk.destroy_pipeline)
        rhi_commands::destroyPipeline(m_vk, m_device, pipeline.input_handle);
    if (pipeline.handle && m_vk.destroy_pipeline)
        rhi_commands::destroyPipeline(m_vk, m_device, pipeline.handle);
    if (pipeline.layout && m_vk.destroy_pipeline_layout)
        rhi_commands::destroyLayout(m_vk, m_device, pipeline.layout);
    if (pipeline.material_layout && m_vk.destroy_descriptor_set_layout)
        rhi_commands::destroySetLayout(m_vk, m_device, pipeline.material_layout);
    if (pipeline.weather_layout && m_vk.destroy_descriptor_set_layout)
        rhi_commands::destroySetLayout(m_vk, m_device, pipeline.weather_layout);
    pipeline = {};
}

bool DeferredPass::material(VkImageView albedo, VkSampler sampler, VkDescriptorSet& set, xr_string& error)
{
    std::array<VkImageView, SURFACE_MATERIAL_TEXTURE_COUNT> views;
    views.fill(albedo);
    return surface_material(views, sampler, set, error);
}

bool DeferredPass::lightmapped_material(VkImageView albedo, VkImageView lightmap, VkSampler sampler, VkDescriptorSet& set, xr_string& error,
    VkSampler lightmap_sampler)
{
    if (!albedo || !lightmap)
    {
        error = "lightmapped material needs both textures";
        return false;
    }
    std::array<VkImageView, SURFACE_MATERIAL_TEXTURE_COUNT> views;
    views.fill(albedo);
    views[1] = lightmap;
    return surface_material(views, sampler, set, error, lightmap_sampler);
}

bool DeferredPass::terrain_material(const std::array<VkImageView, SURFACE_MATERIAL_BASE_TEXTURE_COUNT>& views, VkSampler sampler, VkDescriptorSet& set,
    xr_string& error, VkSampler lightmap_sampler)
{
    if (std::any_of(views.begin(), views.end(),
            [](VkImageView view)
            {
                return !view;
            }))
    {
        error = "terrain material needs all seven textures";
        return false;
    }
    std::array<VkImageView, SURFACE_MATERIAL_TEXTURE_COUNT> complete;
    complete.fill(views[0]);
    std::copy(views.begin(), views.end(), complete.begin());
    return surface_material(complete, sampler, set, error, lightmap_sampler);
}

bool DeferredPass::surface_material(const std::array<VkImageView, SURFACE_MATERIAL_TEXTURE_COUNT>& views, VkSampler sampler, VkDescriptorSet& set,
    xr_string& error, VkSampler lightmap_sampler)
{
    set = VK_NULL_HANDLE;
    if (!sampler ||
        std::any_of(views.begin(), views.end(),
            [](VkImageView view)
            {
                return !view;
            }))
    {
        error = "missing deferred material texture or sampler";
        return false;
    }
    if (!has_descriptor_pool() || !allocate_material_set(m_material_layout, m_base_material_counts, set))
    {
        error = "could not allocate Vulkan surface material descriptors";
        return false;
    }
    std::array<VkDescriptorImageInfo, SURFACE_MATERIAL_TEXTURE_COUNT> images;
    for (size_t binding = 0; binding < views.size(); ++binding)
        images[binding] = { binding == 1 && lightmap_sampler ? lightmap_sampler : sampler, views[binding], VK_IMAGE_LAYOUT_GENERAL };
    if (!write_material_descriptor_set(set, m_base_material_counts, images))
    {
        release_gbuffer(set);
        error = "could not write deferred material descriptors";
        return false;
    }
    m_material_image_descriptors[set] = images;
    m_level_material_revisions[set] = ++m_level_material_change;
    m_material_image_shapes[set].fill({ ShaderImageDimension::TwoD, false, false });
    error.clear();
    return true;
}

void DeferredPass::push_surface(const FrameRecordingContext& frame, VkPipelineLayout layout, VkDescriptorSet material, uint32_t offset) const
{
    const auto found = m_surface_parameters.find(material);
    const SurfaceParameters empty{};
    SurfaceParameters parameters = found == m_surface_parameters.end() ? empty : found->second;
    if (!g_detail_bump)
        parameters.detail_normal = -parameters.detail_normal;
    uint32_t map_flags = static_cast<uint32_t>(std::max(parameters.external_normal, 0.f) + 0.5f);
    if (g_steep_parallax)
        map_flags |= SURFACE_MAP_STEEP_PARALLAX;
    else
        map_flags &= ~SURFACE_MAP_STEEP_PARALLAX;
#ifdef XRAY_VK_GBUFFER_MATERIAL_PROBE
    if (frame.render_pass == m_geometry_pass && frame.pass_begin_probe)
    {
        ++frame.pass_begin_probe->material_draws;
        if (frame.probe_mode(PassBeginProbeMode::GBufferSimpleMaterials))
            map_flags |= 1u << 12;
    }
#endif
    parameters.external_normal = static_cast<float>(map_flags);
    m_command_cache.push_draw(m_vk, frame.command_buffer, layout, m_game_stage_flags, offset, sizeof(parameters), &parameters);
}

const DeferredPass::GamePipeline* DeferredPass::game_pipeline(pcstr vertex_name, pcstr fragment_name, uint64_t variant_hash) const
{
    if (!vertex_name || !fragment_name || !*vertex_name || !*fragment_name)
        return nullptr;
    if (const auto* cached = m_pipeline_lookup_cache.find(vertex_name, fragment_name, variant_hash))
        return cached;
    xr_string key(vertex_name);
    key.push_back('\0');
    key += fragment_name;
    key.push_back('\0');
    key += xr_to_string(variant_hash);
    const auto found = m_game_pipelines.find(key);
    if (found == m_game_pipelines.end())
        return nullptr;
    m_pipeline_lookup_cache.remember(vertex_name, fragment_name, &found->second, variant_hash);
    return &found->second;
}

const DeferredPass::GamePipeline* DeferredPass::geometry_pipeline(pcstr vertex_name, pcstr fragment_name, uint64_t variant_hash,
    GeometryPipelineRef* pipeline_ref) const
{
    if (!vertex_name && !fragment_name)
        return nullptr;
    if (pipeline_ref && pipeline_ref->m_generation == m_pipeline_generation && pipeline_ref->m_pipeline)
        return pipeline_ref->m_pipeline;
    const auto* pair = game_pipeline(vertex_name, fragment_name, variant_hash);
    if (pair && pipeline_ref)
    {
        pipeline_ref->m_generation = m_pipeline_generation;
        pipeline_ref->m_pipeline = pair;
        pipeline_ref->m_material = VK_NULL_HANDLE;
    }
    return pair;
}

VkDescriptorSet DeferredPass::geometry_material(VkDescriptorSet material, const GamePipeline* pair, GeometryPipelineRef* pipeline_ref, pcstr* failure) const
{
    if (pair && pipeline_ref && pipeline_ref->m_material == material && pipeline_ref->m_material_generation == m_material_generation)
    {
        require_material(material);
        return pipeline_ref->m_draw_material;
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
        pipeline_ref->m_material_generation = m_material_generation;
        pipeline_ref->m_material = material;
        pipeline_ref->m_draw_material = resolved;
    }
    return resolved;
}

bool DeferredPass::has_game_pipeline(const xr_string& vertex_name, const xr_string& fragment_name, uint64_t variant_hash) const
{
    return game_pipeline(vertex_name.c_str(), fragment_name.c_str(), variant_hash) != nullptr;
}

bool DeferredPass::require_game_pipeline(pcstr vertex_name, pcstr fragment_name, SurfaceMode mode, bool hud, bool skinned, xr_string& error,
    uint64_t variant_hash) const
{
    const auto* pair = game_pipeline(vertex_name, fragment_name, variant_hash);
    if (!pair)
        error = "unknown Vulkan SVS/SPS pair: " + xr_string(vertex_name ? vertex_name : "<null>") + " / " + (fragment_name ? fragment_name : "<null>");
    else if (pair->mode != mode || pair->hud != hud || pair->skinned != skinned)
        error = "incompatible Vulkan SVS/SPS pass parameters: " + xr_string(vertex_name) + " / " + fragment_name;
    else
    {
        error.clear();
        return true;
    }
    return false;
}

void DeferredPass::abort_game_pipeline_reload()
{
    for (auto& [name, pipeline] : m_pending_game_pipelines)
        destroy_game_pipeline(pipeline);
    m_pending_game_pipelines.clear();
    m_reloading_game_pipelines = false;
}

void DeferredPass::begin_game_pipeline_reload()
{
    abort_game_pipeline_reload();
    m_reloading_game_pipelines = true;
}

void DeferredPass::invalidate_game_pipeline_refs()
{
    static std::atomic<uint64_t> next_generation{ 1 };
    m_pipeline_lookup_cache.clear();
    m_pipeline_generation = next_generation.fetch_add(1, std::memory_order_relaxed);
}

void DeferredPass::commit_game_pipeline_reload()
{
    if (!m_reloading_game_pipelines)
        return;
    invalidate_game_pipeline_refs();
    release_all_material_descriptor_sets();
    for (auto& [name, pipeline] : m_game_pipelines)
        destroy_game_pipeline(pipeline);
    m_game_pipelines = std::move(m_pending_game_pipelines);
    if (m_input_lighting.geometry[0])
        m_input_lighting.materials_ready = std::all_of(m_game_pipelines.begin(), m_game_pipelines.end(),
            [](const auto& entry)
            {
                const auto& p = entry.second;
                return p.hud || p.mode == SurfaceMode::Transparent || p.input_handle;
            });
    m_pending_game_pipelines.clear();
    m_reloading_game_pipelines = false;
}

bool DeferredPass::create_game_pipeline(const xr_string& vertex_name, const xr_string& fragment_name, VkShaderModule vertex, VkShaderModule fragment,
    SurfaceMode mode, bool hud, xr_string& error, bool skinned)
{
    return create_game_pipeline(vertex_name, fragment_name, vertex, fragment, mode, hud, error, skinned, GamePipelineStages{});
}

bool DeferredPass::create_game_pipeline(const xr_string& vertex_name, const xr_string& fragment_name, VkShaderModule vertex, VkShaderModule fragment,
    SurfaceMode mode, bool hud, xr_string& error, bool skinned, const GamePipelineStages& stages)
{
    const auto has_suffix = [](const xr_string& name, pcstr suffix)
    {
        const size_t length = std::strlen(suffix);
        return name.size() > length && name.compare(name.size() - length, length, suffix) == 0;
    };
    if (!has_suffix(vertex_name, ".vs") || !has_suffix(fragment_name, ".ps"))
    {
        error = "invalid Vulkan SVS/SPS shader stages: " + vertex_name + " / " + fragment_name;
        return false;
    }
    if (!m_device || vertex_name.empty() || fragment_name.empty() || !vertex || !fragment || (hud && mode == SurfaceMode::AlphaTest))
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
    if ((stages.hull &&
            (m_game_stage_flags & (VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT | VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT)) !=
                (VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT | VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT)) ||
        (stages.geometry && !(m_game_stage_flags & VK_SHADER_STAGE_GEOMETRY_BIT)))
    {
        error = "Vulkan game shader stages are missing from the pipeline layout";
        return false;
    }
    xr_string key = vertex_name;
    key.push_back('\0');
    key += fragment_name;
    key.push_back('\0');
    key += xr_to_string(stages.shader_variant_hash);
    auto& registry = m_reloading_game_pipelines ? m_pending_game_pipelines : m_game_pipelines;
    const auto existing = registry.find(key);
    if (existing != registry.end())
    {
        if (existing->second.mode != mode ||
            existing->second.hud != hud ||
            existing->second.skinned != skinned ||
            existing->second.hull_name != stages.hull_name ||
            existing->second.domain_name != stages.domain_name ||
            existing->second.geometry_name != stages.geometry_name ||
            existing->second.specialization_hash != stages.specialization_hash ||
            existing->second.shader_fingerprint != stages.shader_fingerprint ||
            existing->second.shader_variant_hash != stages.shader_variant_hash ||
            existing->second.material_descriptor_counts != stages.material_descriptor_counts ||
            existing->second.weather_descriptor_counts != stages.weather_descriptor_counts)
        {
            error = "Vulkan game shader pair requested with incompatible pass state: " + vertex_name + " / " + fragment_name;
            return false;
        }
        error.clear();
        return true;
    }
    const bool transparent = mode == SurfaceMode::Transparent;
    VkPipeline pipeline{};
    VkDescriptorSetLayout custom_material_layout{}, custom_weather_layout{};
    VkPipelineLayout custom_pipeline_layout{};
    VkPipelineLayout game_layout = skinned ? m_skinned_layout : m_geometry_layout;
    bool custom_material = false, has_weather_arrays = false;
    uint32_t material_count = 0, weather_count = 0;
    for (uint32_t binding = 0; binding < stages.material_descriptor_counts.size(); ++binding)
    {
        const uint32_t count = stages.material_descriptor_counts[binding];
        if ((!count && !compact_materials()) || count > stages.material_descriptor_counts.size() - binding)
        {
            error = "invalid Vulkan game material descriptor count at binding " + xr_to_string(binding);
            return false;
        }
        custom_material |= count > m_base_material_counts[binding];
        material_count += count;
    }
    for (uint32_t binding = 0; binding < stages.weather_descriptor_counts.size(); ++binding)
    {
        const uint32_t count = stages.weather_descriptor_counts[binding];
        if ((!count && !compact_materials()) || count > stages.weather_descriptor_counts.size() - binding)
        {
            error = "invalid Vulkan game weather descriptor count at binding " + xr_to_string(binding);
            return false;
        }
        has_weather_arrays |= count > 1;
        weather_count += count;
    }
    // Transparent materials use the two environment maps, while water and
    // lighting need the entire six-image weather set. Keep their layouts separate.
    const bool particle_depth = fragment_name.find("particle_world_soft_") != xr_string::npos;
    const bool direct = m_forward_only && !transparent && !hud;
    const bool direct_lighting = direct || stages.direct_transparent;
    const bool omit_weather = !direct_lighting && !particle_depth && custom_material && !weather_count;
    const bool custom_weather = !direct_lighting &&
        (has_weather_arrays || (!particle_depth && custom_material && !omit_weather && weather_count < stages.weather_descriptor_counts.size()));
    const uint32_t layout_material_count =
        custom_material ? material_count : uint32_t(std::count(m_base_material_counts.begin(), m_base_material_counts.end(), 1u));
    const uint32_t layout_weather_count = direct_lighting ? 10u :
        omit_weather                                      ? 0u :
        custom_weather                                    ? weather_count :
                                                            uint32_t(stages.weather_descriptor_counts.size());
    if (layout_material_count + layout_weather_count > m_vk.sampler_limit)
    {
        error = "Vulkan sampler limit " + xr_to_string(m_vk.sampler_limit) + " exceeded by " + vertex_name + " / " + fragment_name;
        return false;
    }
    if (direct_lighting || custom_material || custom_weather || particle_depth)
    {
        if (!m_vk.free_descriptor_sets)
        {
            error = "Vulkan game descriptor arrays require vkFreeDescriptorSets";
            return false;
        }
        if (custom_material)
        {
            std::array<VkDescriptorSetLayoutBinding, SURFACE_MATERIAL_TEXTURE_COUNT> bindings{};
            VkDescriptorSetLayoutCreateInfo descriptor_layout{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
            for (uint32_t binding = 0; binding < bindings.size(); ++binding)
                if (const auto count = stages.material_descriptor_counts[binding])
                    bindings[descriptor_layout.bindingCount++] = { binding, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, count, m_game_stage_flags, nullptr };
            descriptor_layout.pBindings = bindings.data();
            if (!m_vk.create_descriptor_set_layout || rhi_commands::createSetLayout(m_vk, m_device, descriptor_layout, &custom_material_layout) != VK_SUCCESS)
            {
                error = "failed to create Vulkan game material array descriptor layout";
                return false;
            }
        }
        if (custom_weather)
        {
            std::array<VkDescriptorSetLayoutBinding, 6> bindings{};
            VkDescriptorSetLayoutCreateInfo descriptor_layout{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
            for (uint32_t binding = 0; binding < bindings.size(); ++binding)
                if (const auto count = stages.weather_descriptor_counts[binding])
                    bindings[descriptor_layout.bindingCount++] = { binding, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, count, m_game_stage_flags, nullptr };
            descriptor_layout.pBindings = bindings.data();
            if (!m_vk.create_descriptor_set_layout || rhi_commands::createSetLayout(m_vk, m_device, descriptor_layout, &custom_weather_layout) != VK_SUCCESS)
            {
                if (custom_material_layout && m_vk.destroy_descriptor_set_layout)
                    rhi_commands::destroySetLayout(m_vk, m_device, custom_material_layout);
                error = "failed to create Vulkan game weather array descriptor layout";
                return false;
            }
        }
        const VkDescriptorSetLayout material_set = custom_material_layout ? custom_material_layout : m_material_layout;
        const VkDescriptorSetLayout weather_set = direct_lighting ? m_direct_set_layout :
            particle_depth                                        ? m_water_set_layout :
            custom_weather_layout                                 ? custom_weather_layout :
                                                                    m_weather_set_layout;
        const VkDescriptorSetLayout forward_sets[]{ material_set, m_forward_layout, weather_set };
        const VkDescriptorSetLayout skinned_sets[]{ material_set, m_storage_layout, m_forward_layout, weather_set };
        const VkPushConstantRange camera{ m_game_stage_flags, 0, game_push_size(m_vk.buffered_draws) };
        VkPipelineLayoutCreateInfo pipeline_layout{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
        pipeline_layout.setLayoutCount = (skinned ? 4 : 3) - int(omit_weather);
        pipeline_layout.pSetLayouts = skinned ? skinned_sets : forward_sets;
        pipeline_layout.pushConstantRangeCount = 1;
        pipeline_layout.pPushConstantRanges = &camera;
        if (!m_vk.create_pipeline_layout || rhi_commands::createLayout(m_vk, m_device, pipeline_layout, &custom_pipeline_layout) != VK_SUCCESS)
        {
            if (m_vk.destroy_descriptor_set_layout)
            {
                if (custom_weather_layout)
                    rhi_commands::destroySetLayout(m_vk, m_device, custom_weather_layout);
                if (custom_material_layout)
                    rhi_commands::destroySetLayout(m_vk, m_device, custom_material_layout);
            }
            error = "failed to create Vulkan game descriptor array pipeline layout";
            return false;
        }
        game_layout = custom_pipeline_layout;
    }
    const bool particle_additive = (fragment_name.find("particle_") != xr_string::npos ||
                                       fragment_name.find("world_set_") != xr_string::npos ||
                                       fragment_name.find("model_set_") != xr_string::npos) &&
        fragment_name.find("_additive.ps") != xr_string::npos;
    const bool particle_alpha_add = fragment_name.find("particle_") != xr_string::npos && fragment_name.find("_alpha_add.ps") != xr_string::npos;
    // Light planes contain separate front and back triangles. Drawing both doubles their additive contribution.
    const bool lightPlanes = fragment_name == "vk\\skinned_lightplanes_alpha_add.ps" || fragment_name == "vk\\object_lightplanes_alpha_add.ps";
    const bool glow_alpha_add = lightPlanes ||
        fragment_name == "vk\\glow_alpha_add.ps" || fragment_name == "vk\\model_set_alpha_add.ps" || fragment_name == "vk\\hud_model_set_alpha_add.ps";
    const bool particle_multiply = (fragment_name.find("particle_") != xr_string::npos ||
                                       fragment_name.find("world_set_") != xr_string::npos ||
                                       fragment_name.find("model_set_") != xr_string::npos) &&
        fragment_name.find("_multiply.ps") != xr_string::npos;
    const bool particle_multiply_2x = (fragment_name.find("particle_") != xr_string::npos ||
                                          fragment_name.find("world_set_") != xr_string::npos ||
                                          fragment_name.find("model_set_") != xr_string::npos) &&
        fragment_name.find("_multiply_2x.ps") != xr_string::npos;
    const bool wallmark_multiply_2x = fragment_name == "vk\\wallmark_blended.ps" ||
        fragment_name == "vk\\object_wallmark_blended.ps" ||
        fragment_name == "vk\\skinned_object_wallmark_blended.ps" ||
        fragment_name == "vk\\wallmark_multiply_2x.ps" ||
        fragment_name == "vk\\model_set_wallmark_multiply_2x.ps" ||
        fragment_name == "vk\\hud_model_set_wallmark_multiply_2x.ps";
    const bool particle_set = fragment_name.find("particle_") != xr_string::npos && fragment_name.find("_set.ps") != xr_string::npos;
    const bool world_set_depth_write = fragment_name == "vk\\world_set_set.ps" ||
        fragment_name == "vk\\level_priority_opaque.ps" ||
        fragment_name == "vk\\level_priority_lightmap.ps" ||
        fragment_name == "vk\\object_priority_opaque.ps" ||
        fragment_name == "vk\\level_priority_detail.ps" ||
        fragment_name == "vk\\level_priority_detail_lightmap.ps" ||
        fragment_name == "vk\\skinned_priority_opaque.ps" ||
        fragment_name == "vk\\model_set_set.ps" ||
        fragment_name == "vk\\hud_model_set_set.ps";
    const bool world_set_replace = fragment_name == "vk\\world_set_set_2r.ps" ||
        fragment_name == "vk\\level_priority_opaque.ps" ||
        fragment_name == "vk\\level_priority_lightmap.ps" ||
        fragment_name == "vk\\object_priority_opaque.ps" ||
        fragment_name == "vk\\level_priority_detail.ps" ||
        fragment_name == "vk\\level_priority_detail_lightmap.ps" ||
        fragment_name == "vk\\skinned_priority_opaque.ps" ||
        fragment_name == "vk\\model_set_set_2r.ps" ||
        fragment_name == "vk\\hud_model_set_set_2r.ps";
    const bool hud_set_no_depth_write = hud &&
        ((fragment_name.find("vk\\hud_model_set_") == 0 && !world_set_depth_write) ||
            (!particle_set && (fragment_name.find("vk\\particle_hud_") == 0 || fragment_name.find("vk\\hud_particle_screen_") == 0)));
    const bool legacy_multiply = fragment_name == "vk\\level_laemb_multiply.ps";
    const bool instanced = instanced_game_vertex(vertex_name);
    const auto flags = (instanced ? PipelineFlag::Instanced : PipelineFlag::None) |
        PipelineFlag::Geometry |
        (!direct && !transparent && !hud ? PipelineFlag::GBuffer : PipelineFlag::None) |
        (transparent ? PipelineFlag::Transparent : PipelineFlag::None) |
        (hud ? PipelineFlag::Hud : PipelineFlag::None) |
        (skinned ? PipelineFlag::Skinned : PipelineFlag::None) |
        (particle_additive ? PipelineFlag::Additive : PipelineFlag::None) |
        (lightPlanes ? PipelineFlag::CullBack : PipelineFlag::None) |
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
    ForwardColor color;
    if (!make_pipeline(m_device, transparent || hud ? m_light_pass : m_geometry_pass, game_layout, direct && stages.depth_vertex ? stages.depth_vertex : vertex,
            direct ? stages.depth_fragment : fragment, direct ? flags | PipelineFlag::ForwardDepth : flags, m_vk, pipeline, error, "game shader pair",
            stages.vertex_locations, stages) ||
        (direct &&
            !make_pipeline(m_device, m_light_pass, game_layout, vertex, fragment, flags | PipelineFlag::ForwardColor, m_vk, color.full, error, "forward game color",
                stages.vertex_locations, stages, 0, &color.specialized)))
    {
        if (pipeline && m_vk.destroy_pipeline)
            rhi_commands::destroyPipeline(m_vk, m_device, pipeline);
        if (custom_pipeline_layout && m_vk.destroy_pipeline_layout)
            rhi_commands::destroyLayout(m_vk, m_device, custom_pipeline_layout);
        if (custom_material_layout && m_vk.destroy_descriptor_set_layout)
            rhi_commands::destroySetLayout(m_vk, m_device, custom_material_layout);
        if (custom_weather_layout && m_vk.destroy_descriptor_set_layout)
            rhi_commands::destroySetLayout(m_vk, m_device, custom_weather_layout);
        error += ": " + vertex_name + " / " + fragment_name;
        return false;
    }
    GamePipeline game_pipeline;
    game_pipeline.handle = pipeline;
    game_pipeline.direct = color;
    if (!direct && !transparent && !hud && m_input_lighting.geometry[0])
    {
        // Keep the ordinary pipeline usable if the optional variant fails.
        // Never bind a single-subpass pipeline in the combined render pass.
        xr_string optional_error;
        if (!make_pipeline(m_device, m_input_lighting.pass, game_layout, vertex, fragment, flags, m_vk, game_pipeline.input_handle, optional_error,
                "input game shader pair", stages.vertex_locations, stages))
        {
            game_pipeline.input_handle = VK_NULL_HANDLE;
            if (!m_reloading_game_pipelines)
                m_input_lighting.materials_ready = false;
        }
    }
    game_pipeline.layout = custom_pipeline_layout;
    game_pipeline.material_layout = custom_material_layout;
    game_pipeline.weather_layout = custom_weather_layout;
    game_pipeline.particle_depth = particle_depth;
    game_pipeline.direct_transparent = stages.direct_transparent;
    game_pipeline.mode = mode;
    game_pipeline.hud = hud;
    game_pipeline.skinned = skinned;
    game_pipeline.instanced = instanced;
    game_pipeline.billboard = vertex_name == "vk\\level_lod.vs" && fragment_name == "vk\\level_lod.ps";
    game_pipeline.tree_wind = vertex_name.find("level_tree_w.vs") != xr_string::npos;
    const auto fragment_contains = [&fragment_name](pcstr name)
    {
        return fragment_name.find(name) != xr_string::npos;
    };
    game_pipeline.geometry_environment =
        fragment_contains("level_environment.ps") || fragment_contains("object_environment_opaque.ps") || fragment_contains("level_laemb_base.ps");
    game_pipeline.skinned_environment = fragment_contains("skinned_environment_opaque.ps");
    game_pipeline.hud_environment = hud && fragment_contains("hud_model_environment.ps");
    const bool particleAlpha = fragment_contains("particle_") && fragment_contains("_set.ps") && !fragment_contains("particle_screen_set.ps");
    const bool materialAlpha = fragment_contains("world_set_blended.ps") ||
        fragment_contains("model_set_blended.ps") ||
        fragment_contains("model_set_set_2r.ps") ||
        fragment_contains("model_set_blend_2r.ps") ||
        fragment_contains("model_set_blend_4r.ps") ||
        fragment_contains("model_set_alpha_add.ps") ||
        fragment_contains("glow_alpha_add.ps");
    game_pipeline.skinned_alpha_ref = materialAlpha ||
        fragment_contains("world_set_set_2r.ps") ||
        fragment_contains("world_set_blend_2r.ps") ||
        fragment_contains("world_set_blend_4r.ps") ||
        fragment_contains("model_set_fog_blended.ps") ||
        fragment_contains("object_wallmark_blended.ps");
    game_pipeline.forward_alpha_ref = game_pipeline.skinned_alpha_ref || particleAlpha || fragment_contains("level_fog.ps");
    game_pipeline.hud_alpha_ref =
        materialAlpha || particleAlpha || fragment_contains("hud_particle_screen_blended.ps") || fragment_contains("hud_particle_screen_alpha_add.ps");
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
            game_pipeline.material_images.push_back({ binding + element, shape });
    }
    game_pipeline.material_descriptor_counts = stages.material_descriptor_counts;
    game_pipeline.omit_weather = omit_weather;
    // Sparse mobile layouts still describe the same individual 2D textures.
    // The level table does not represent descriptor arrays or cube maps.
    const bool level_table_compatible = game_pipeline.material_image_layout_valid && !stages.specialization_hash &&
        stages.hull_name.empty() && stages.domain_name.empty() && stages.geometry_name.empty() &&
        std::none_of(stages.material_descriptor_counts.begin(), stages.material_descriptor_counts.end(),
            [](uint32_t count)
            {
                return count > 1;
            }) &&
        std::all_of(game_pipeline.material_images.begin(), game_pipeline.material_images.end(),
            [](const auto& image)
            {
                return image.shape.dimension == ShaderImageDimension::TwoD && !image.shape.arrayed && !image.shape.multisampled;
            });
    // These built-in vertex aliases all use the same opaque.vs interface.
    constexpr std::string_view vertices_by_name[]{ "vk\\level_opaque.vs", "vk\\level_lightmap.vs", "vk\\level_detail.vs", "vk\\level_detail_unlit.vs",
        "vk\\level_lightmap_cutout.vs", "vk\\level_detail_cutout.vs", "vk\\level_cutout.vs", "vk\\progressive_opaque.vs", "vk\\level_tree_s.vs" };
    if (level_table_compatible &&
        (vertex_name == "vk\\level_tree_w.vs" ||
            std::find(std::begin(vertices_by_name), std::end(vertices_by_name), vertex_name.c_str()) != std::end(vertices_by_name)))
    {
        for (uint32_t i = 0; i < LEVEL_BINDLESS_VARIANTS.size(); ++i)
            if (fragment_name == LEVEL_BINDLESS_VARIANTS[i].original)
            {
                game_pipeline.level_variant = i;
                break;
            }
    }
    game_pipeline.weather_image_shapes = stages.weather_image_shapes;
    game_pipeline.weather_descriptor_counts = stages.weather_descriptor_counts;
    registry.emplace(std::move(key), std::move(game_pipeline));
    error.clear();
    return true;
}

bool DeferredPass::storage_descriptor(VkBuffer source, VkDeviceSize bytes, VkDescriptorSet& result, xr_string& error)
{
    result = VK_NULL_HANDLE;
    if (!m_device || !m_storage_layout || !has_descriptor_pool() || !source || !bytes)
    {
        error = "invalid Vulkan storage buffer";
        return false;
    }
    if (!try_allocate_set(m_storage_layout, result))
    {
        error = "Vulkan storage descriptor pool is exhausted";
        return false;
    }
    const VkDescriptorBufferInfo buffer{ source, 0, bytes };
    rhi_commands::writeDeferred(m_vk, m_device, result,
        {
            { 0, buffer, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER }
    });
    error.clear();
    return true;
}

void DeferredPass::release_storage_descriptor(VkDescriptorSet& set)
{
    if (m_device && has_descriptor_pool() && set && m_vk.free_descriptor_sets)
        free_set(set);
    set = VK_NULL_HANDLE;
}

void DeferredPass::push_texture_matrices(const FrameRecordingContext& frame, VkPipelineLayout layout, const TextureMatrixSet* matrices,
    const float* normal_rows, bool tree_wave, bool detail_wave) const
{
    // Seven float4 rows: base UV, detail UV, environment UV/direction.
    float rows[28]{};
    rows[0] = rows[5] = rows[8] = rows[13] = rows[16] = rows[21] = rows[26] = 1.f;
    if (matrices)
        for (size_t slot = 0; slot < 3; ++slot)
        {
            if (!matrices->enabled[slot])
                continue;
            const auto result = matrices->values[slot].evaluate(Device.fTimeGlobal, reinterpret_cast<const float*>(&Device.mView));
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
        rows[axis * 4 + 2] = pack_model_hemi(normal_rows ? normal_rows[axis * 4 + 3] : -1.f, m_model_hemi_negative[axis]);
    if (tree_wave)
    {
        rows[2] = m_tree_wind.direction[0];
        rows[6] = m_tree_wind.direction[1];
    }
    if (detail_wave)
        rows[2] = m_detail_wind.phase;
    m_command_cache.push_draw(m_vk, frame.command_buffer, layout, m_game_stage_flags, 128, sizeof(rows), rows);
    auto rotation = model_rotation_quaternion(normal_rows);
    if (tree_wave)
        std::copy_n(m_tree_wind.wave, 4, rotation.begin());
    if (detail_wave)
        std::copy_n(m_detail_wind.directions, 4, rotation.begin());
    m_command_cache.push_draw(m_vk, frame.command_buffer, layout, m_game_stage_flags, 240, sizeof(rotation), rotation.data());
}

bool DeferredPass::record_skinned(const FrameRecordingContext& frame, VkBuffer vertices, VkBuffer indices, uint32_t index_count, const float (&mvp)[16],
    VkDescriptorSet material_set, VkDescriptorSet pose_set, uint32_t object_pose_index, SurfaceMode mode, bool hud, uint32_t first_index, pcstr vertex_name,
    pcstr fragment_name, float alpha_ref, const float* normal_rows, float detail_scale, const float* environment_camera, const TextureMatrixSet* matrices,
    uint64_t variant_hash) const
{
    m_command_cache.invalidate();
    const auto* pair = game_pipeline(vertex_name, fragment_name, variant_hash);
    const bool direct = pair && pair->direct.full && lighting_compatible(frame);
    const bool litHud = hud && fragment_name && std::string_view(fragment_name) == "vk\\skinned_priority_opaque.ps";
    const bool use_forward_lighting = direct || mode == SurfaceMode::Transparent || litHud;
    const bool combined = !hud && mode != SurfaceMode::Transparent && input_geometry_ready(frame.render_pass, frame.image_index);
    if (!pair ||
        !pair->skinned ||
        pair->mode != mode ||
        pair->hud != hud ||
        ((direct || hud || mode == SurfaceMode::Transparent) ? !lighting_compatible(frame) :
                                                               (combined ? !pair->input_handle : frame.render_pass != m_geometry_pass)) ||
        !frame.command_buffer ||
        !frame.extent.width ||
        !frame.extent.height ||
        !vertices ||
        !indices ||
        !index_count ||
        !material_set ||
        !pose_set ||
        !material_image_shapes_match(material_set, *pair) ||
        (use_forward_lighting && (frame.image_index >= m_forward_sets.size() || !m_forward_sets[frame.image_index])))
        return false;
    const VkPipelineLayout layout = pair->layout ? pair->layout : m_skinned_layout;
    const VkDescriptorSet draw_material_set = material_descriptor_set(material_set, pair);
    if (!draw_material_set)
        return false;
    const bool direct_lighting = direct || pair->direct_transparent;
    const auto weather = direct_lighting ? m_direct_environment : m_forward_weather;
    if (direct_lighting && !weather)
        return false;
    if (pair->weather_layout && (!weather || !weather_image_shapes_match(weather, pair->weather_image_shapes, pair->weather_descriptor_counts)))
        return false;
    const VkDescriptorSet draw_weather_set = weather_descriptor_set(weather, pair);
    if (pair->weather_layout && !draw_weather_set)
        return false;
    rhi_commands::pipeline(m_vk.cmd_bind_pipeline, frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
        direct       ? pair->direct.select(m_receiver_mode) :
            combined ? pair->input_handle :
                       pair->handle,
        m_vk.deferred_pipelines.get());
    viewport_scissor(frame, m_vk);
    const VkDeviceSize offset = 0;
    rhi_commands::vertices(m_vk.cmd_bind_vertex_buffers, frame.command_buffer, 0, 1, &vertices, &offset);
    rhi_commands::indices(m_vk.cmd_bind_index_buffer, frame.command_buffer, indices, 0, VK_INDEX_TYPE_UINT32);
    const bool static_lights = use_forward_lighting && !m_vk.buffered_draws;
    const VkDescriptorSet sets[]{ draw_material_set, pose_set, static_lights ? m_forward_sets[frame.image_index] : VK_NULL_HANDLE, draw_weather_set };
    rhi_commands::sets(m_vk.cmd_bind_descriptor_sets, frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0,
        static_lights ? (draw_weather_set ? 4u : 3u) : 2u, sets, 0, nullptr);
    m_command_cache.push_draw(m_vk, frame.command_buffer, layout, m_game_stage_flags, 0, sizeof(mvp), mvp);
    const bool opaque_environment = mode == SurfaceMode::Opaque && pair->skinned_environment;
    push_surface(frame, layout, material_set, opaque_environment ? 96 : 80);
    if (opaque_environment)
    {
        const float origin[4]{};
        m_command_cache.push_draw(m_vk, frame.command_buffer, layout, m_game_stage_flags, 64, sizeof(origin), environment_camera ? environment_camera : origin);
    }
    else
        m_command_cache.push_draw(m_vk, frame.command_buffer, layout, m_game_stage_flags, 68, sizeof(detail_scale), &detail_scale);
    if (mode == SurfaceMode::AlphaTest || pair->skinned_alpha_ref)
        m_command_cache.push_draw(m_vk, frame.command_buffer, layout, m_game_stage_flags, sizeof(mvp), sizeof(alpha_ref), &alpha_ref);
    if (use_forward_lighting && m_vk.buffered_draws && draw_weather_set)
        rhi_commands::sets(m_vk.cmd_bind_descriptor_sets, frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 3, 1, &draw_weather_set, 0, nullptr);
    push_texture_matrices(frame, layout, matrices);
    // Skinned shaders use the rotation from the pose instead of the rigid draw's quaternion.
    m_command_cache
        .push_draw(m_vk, frame.command_buffer, layout, m_game_stage_flags, SKINNED_OBJECT_POSE_INDEX_OFFSET, sizeof(object_pose_index), &object_pose_index);
    if (mode != SurfaceMode::Transparent && !opaque_environment && !litHud)
    {
        const bool hud_environment = pair->hud_environment;
        const Fvector& source = hud_environment ? Device.vCameraDirection : Device.vCameraPosition;
        const float camera[4]{ source.x, source.y, source.z, hud_environment ? 0.f : 1.f };
        m_command_cache.push_draw(m_vk, frame.command_buffer, layout, m_game_stage_flags, 112, sizeof(camera), camera);
    }
    if (!m_command_cache.bind_draw(draw_uniforms(), frame, layout, 2))
        return false;
    const auto draw = [&]
    {
        rhi_commands::indexed(m_vk.cmd_draw_indexed, frame.command_buffer, index_count, 1, first_index, 0, 0);
    };
    if (m_light_panels && !hud && mode != SurfaceMode::Transparent)
        draw_panels(frame, m_vk, draw);
    else
        draw();
    ++m_draw_calls;
    m_triangles += index_count / 3;
    return true;
}

// Between frames, after all users of the old descriptors have retired.
// Keep the original sampler, layout and all aliases, including fallback
// bindings and compact shader variants. The owner patches bindless slots
// in place in this same transaction, so material indices remain valid.
void DeferredPass::replace_material_view(VkImageView previous, VkImageView next)
{
    if (!previous || !next || previous == next)
        return;
    for (auto& [set, images] : m_material_image_descriptors)
    {
        bool changed = false;
        for (auto& image : images)
            if (image.imageView == previous)
            {
                image.imageView = next;
                changed = true;
            }
        if (!changed)
            continue;
        write_material_descriptor_set(set, m_base_material_counts, images);
        refresh_material_descriptor_sets(set);
    }
}

void DeferredPass::update_material(VkDescriptorSet set, VkImageView view, VkSampler sampler)
{
    update_lightmapped_material(set, view, view, sampler);
}

void DeferredPass::update_lightmapped_material(VkDescriptorSet set, VkImageView albedo, VkImageView lightmap, VkSampler sampler, VkSampler lightmap_sampler)
{
    std::array<VkImageView, SURFACE_MATERIAL_TEXTURE_COUNT> views;
    views.fill(albedo);
    views[1] = lightmap;
    update_surface_material(set, views, sampler, lightmap_sampler, sampler);
}

void DeferredPass::update_surface_material(VkDescriptorSet set, const std::array<VkImageView, SURFACE_MATERIAL_TEXTURE_COUNT>& views, VkSampler sampler,
    VkSampler lightmap_sampler, VkSampler extra_sampler)
{
    if (!m_device ||
        !set ||
        !sampler ||
        !extra_sampler ||
        std::any_of(views.begin(), views.end(),
            [](VkImageView view)
            {
                return !view;
            }))
        return;

    // Rebinding a sampler or reloading a texture affects all aliases. Publish
    // the complete image table once before refreshing sparse shader variants.
    auto& images = m_material_image_descriptors[set];
    bool changed = false;
    for (size_t i = 0; i < views.size(); ++i)
    {
        const auto selected = i >= SURFACE_MATERIAL_BASE_TEXTURE_COUNT ? extra_sampler : i == 1 && lightmap_sampler ? lightmap_sampler : sampler;
        auto& current = images[i];
        if (current.imageView == views[i] && current.sampler == selected && current.imageLayout == VK_IMAGE_LAYOUT_GENERAL)
            continue;
        current = { selected, views[i], VK_IMAGE_LAYOUT_GENERAL };
        changed = true;
    }
    if (!changed)
        return;
    m_level_material_revisions[set] = ++m_level_material_change;
    rhi_commands::writeDeferredImages(m_vk, m_device, set, 0, uint32_t(images.size()), images.data(), m_base_material_counts.data());
    refresh_material_descriptor_sets(set);
}

bool DeferredPass::gbuffer(VkImageView albedo, VkImageView normal, VkImageView depth, VkImageView surface, VkSampler sampler, VkDescriptorSet& set,
    xr_string& error)
{
    if (!depth || !surface || !allocate(m_gbuffer_layout, albedo, normal, sampler, set, error))
        return false;
    const VkDescriptorImageInfo images[]{
        { sampler,   depth, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
        { sampler, surface, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
        { sampler,   depth, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
        { sampler,  normal, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL }
    };
    rhi_commands::writeDeferred(m_vk, m_device, set,
        {
            { 2, images[0] },
            { 5, images[1] },
            { 8, images[2] },
            { 9, images[3] }
    });
    // Keep the additional descriptor valid until an RT visibility image is bound.
    bind_ray_visibility(set, depth, sampler);
    bind_indirect_light(set, depth, sampler);
    bind_rain_shadow(set, depth, sampler);
    return true;
}

bool DeferredPass::gbuffer_multisampled(VkImageView albedo, VkImageView normal, VkImageView depth, VkImageView surface, VkImageView resolved_depth,
    VkImageView resolved_normal, VkSampler sampler, VkDescriptorSet& set, xr_string& error)
{
    if (!albedo || !normal || !depth || !surface || !resolved_depth || !resolved_normal || !sampler || !allocate(m_gbuffer_layout, albedo, normal, sampler, set, error))
        return false;
    const VkDescriptorImageInfo images[]{
        { sampler,           depth, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL },
        { sampler,         surface,        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
        { sampler,  resolved_depth,        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
        { sampler, resolved_normal,        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL }
    };
    rhi_commands::writeDeferred(m_vk, m_device, set,
        {
            { 2, images[0] },
            { 5, images[1] },
            { 8, images[2] },
            { 9, images[3] }
    });
    bind_ray_visibility(set, resolved_depth, sampler);
    bind_indirect_light(set, resolved_depth, sampler);
    bind_rain_shadow(set, resolved_depth, sampler);
    m_multisampled_gbuffer_sets.insert(set);
    error.clear();
    return true;
}

void DeferredPass::pair_gbuffer_sets(VkDescriptorSet resolved_set, VkDescriptorSet multisampled_set)
{
    if (resolved_set && m_multisampled_gbuffer_sets.count(multisampled_set))
        m_gbuffer_msaa_pairs[resolved_set] = multisampled_set;
}

void DeferredPass::bind_ray_visibility(VkDescriptorSet set, VkImageView view, VkSampler sampler)
{
    if (!set || !view || !sampler)
        return;
    const VkDescriptorImageInfo image{ sampler, view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    const std::initializer_list<rhi_commands::DeferredValue> values{
        { 6, image }
    };
    rhi_commands::writeDeferred(m_vk, m_device, set, values);
    if (const auto pair = m_gbuffer_msaa_pairs.find(set); pair != m_gbuffer_msaa_pairs.end())
        rhi_commands::writeDeferred(m_vk, m_device, pair->second, values);
}

void DeferredPass::bind_indirect_light(VkDescriptorSet set, VkImageView view, VkSampler sampler)
{
    if (!set || !view || !sampler)
        return;
    const VkDescriptorImageInfo image{ sampler, view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    const std::initializer_list<rhi_commands::DeferredValue> values{
        { 7, image }
    };
    rhi_commands::writeDeferred(m_vk, m_device, set, values);
    if (const auto pair = m_gbuffer_msaa_pairs.find(set); pair != m_gbuffer_msaa_pairs.end())
        rhi_commands::writeDeferred(m_vk, m_device, pair->second, values);
}

void DeferredPass::bind_sun_shadow(VkDescriptorSet set, VkImageView view, VkSampler sampler, VkBuffer uniform)
{
    if (!set || !view || !sampler || !uniform)
        return;
    const VkDescriptorImageInfo image{ sampler, view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL };
    const VkDescriptorBufferInfo buffer{ uniform, 0, sizeof(SunShadowUniform) };
    const std::initializer_list<rhi_commands::DeferredValue> values{
        { 3,  image },
        { 4, buffer }
    };
    rhi_commands::writeDeferred(m_vk, m_device, set, values);
    if (const auto pair = m_gbuffer_msaa_pairs.find(set); pair != m_gbuffer_msaa_pairs.end())
        rhi_commands::writeDeferred(m_vk, m_device, pair->second, values);
}

void DeferredPass::bind_rain_shadow(VkDescriptorSet set, VkImageView view, VkSampler sampler)
{
    if (!set || !view || !sampler)
        return;
    const VkDescriptorImageInfo image{ sampler, view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL };
    const std::initializer_list<rhi_commands::DeferredValue> values{
        { 10, image }
    };
    rhi_commands::writeDeferred(m_vk, m_device, set, values);
    if (const auto pair = m_gbuffer_msaa_pairs.find(set); pair != m_gbuffer_msaa_pairs.end())
        rhi_commands::writeDeferred(m_vk, m_device, pair->second, values);
}

bool DeferredPass::local_light_set(VkImageView shadow_array, VkImageView static_shadow_array, VkSampler sampler, VkBuffer uniform, VkDeviceSize offset,
    VkDeviceSize range, VkDescriptorSet& set, xr_string& error, VkImageView projection)
{
    set = VK_NULL_HANDLE;
    if (!has_descriptor_pool() || !shadow_array || !static_shadow_array || !sampler || !uniform || !range || !projection)
    {
        error = "local light needs shadow array, projection texture and uniform buffer";
        return false;
    }
    if (!try_allocate_set(m_local_set_layout, set))
    {
        error = "local light descriptor pool exhausted";
        return false;
    }
    const VkDescriptorImageInfo image{ sampler, shadow_array, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL };
    const VkDescriptorImageInfo static_image{ sampler, static_shadow_array, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL };
    const VkDescriptorBufferInfo buffer{ uniform, offset, range };
    const VkDescriptorImageInfo projected{ sampler, projection, VK_IMAGE_LAYOUT_GENERAL };
    rhi_commands::writeDeferred(m_vk, m_device, set,
        {
            { 0,        image },
            { 1,       buffer },
            { 2,    projected },
            { 3, static_image }
    });
    error.clear();
    return true;
}

void DeferredPass::update_light_projection(VkDescriptorSet set, VkImageView projection, VkSampler sampler)
{
    const VkDescriptorImageInfo image{ sampler, projection, VK_IMAGE_LAYOUT_GENERAL };
    rhi_commands::writeDeferredImages(m_vk, m_device, set, 2, 1, &image);
}

bool DeferredPass::water_set(uint32_t image_index, VkImageView refraction, VkImageView distortion_field, VkImageView depth, VkSampler sampler,
    VkSampler depth_sampler, VkBuffer scene_uniform, xr_string& error)
{
    if (!has_descriptor_pool() || !refraction || !distortion_field || !depth || !sampler || !depth_sampler || !scene_uniform || image_index >= 16)
    {
        error = "water needs a scene snapshot, distortion field and opaque depth";
        return false;
    }
    if (m_water_sets.size() <= image_index)
        m_water_sets.resize(image_index + 1);
    VkDescriptorSet& set = m_water_sets[image_index];
    if (!set)
    {
        if (!try_allocate_set(m_water_set_layout, set))
        {
            error = "water descriptor pool exhausted";
            return false;
        }
    }
    const VkImageView views[]{ refraction, distortion_field, depth };
    VkDescriptorImageInfo images[std::size(views)]{};
    for (uint32_t i = 0; i < std::size(views); ++i)
        images[i] = { i == 2 ? depth_sampler : sampler, views[i], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    const VkDescriptorBufferInfo buffer{ scene_uniform, 0, WATER_UNIFORM_RANGE };
    rhi_commands::writeDeferred(m_vk, m_device, set,
        {
            { 0, images[0] },
            { 1, images[1] },
            { 2, images[2] },
            { 3,    buffer }
    });
    error.clear();
    return true;
}

void DeferredPass::release_water_sets()
{
    for (auto& set : m_water_sets)
        release_gbuffer(set);
    m_water_sets.clear();
}

void DeferredPass::configure_draw_uniforms(const VkPhysicalDeviceMemoryProperties& memory, const BufferResourceDispatch& buffers)
{
    if (!m_vk.buffered_draws)
        return;
    m_draw_memory = memory;
    m_draw_buffers = buffers;
    m_draw_binding.layout = m_forward_layout;
    m_draw_binding.bind = [this](const FrameRecordingContext& frame, VkPipelineLayout layout, uint32_t set, const void* data)
    {
        if (frame.image_index >= m_draw_images.size())
            return false;
        auto& image = m_draw_images[frame.image_index];
        const size_t page_index = image.used / DRAWS_PER_PAGE;
        if (page_index == image.pages.size())
        {
            xr_string error;
            if (!add_draw_page(image, error))
            {
                Msg("! [renderer-vulkan] draw uniform allocation failed: %s", error.c_str());
                return false;
            }
        }
        auto& page = image.pages[page_index];
        const uint32_t offset = uint32_t(image.used++ % DRAWS_PER_PAGE) * DRAW_STRIDE;
        std::memcpy(static_cast<uint8_t*>(page.buffer.mapped_data()) + offset, data, DRAW_STRIDE);
        rhi_commands::sets(m_vk.cmd_bind_descriptor_sets, frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, set, 1, &page.set, 1, &offset);
        return true;
    };
}

bool DeferredPass::add_draw_page(DrawImage& image, xr_string& error)
{
    DrawPage page;
    if (!page.buffer.initialize(m_device, DRAW_STRIDE * DRAWS_PER_PAGE, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, m_draw_memory, m_draw_buffers, error) ||
        !allocate_set(m_forward_layout, page.set, error))
        return false;
    const VkDescriptorBufferInfo infos[]{
        {         image.lights, 0, sizeof(ForwardLightUniform) },
        { page.buffer.handle(), 0,                  DRAW_STRIDE }
    };
    rhi_commands::writeDeferred(m_vk, m_device, page.set,
        {
            { 0, infos[0] },
            { 1, infos[1], VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC }
    });
    image.pages.push_back(std::move(page));
    return true;
}

bool DeferredPass::forward_set(uint32_t image, VkBuffer buffer, xr_string& error)
{
    if (!has_descriptor_pool() || !m_forward_layout || !buffer || image >= 16)
    {
        error = "invalid forward light uniform";
        return false;
    }
    if (m_forward_sets.size() <= image)
        m_forward_sets.resize(image + 1);
    if (m_vk.buffered_draws)
    {
        if (m_draw_images.size() <= image)
            m_draw_images.resize(image + 1);
        auto& state = m_draw_images[image];
        for (auto& page : state.pages)
            release_gbuffer(page.set);
        state = {};
        state.lights = buffer;
        m_forward_sets[image] = VK_NULL_HANDLE;
        if (!add_draw_page(state, error))
            return false;
        m_forward_sets[image] = state.pages.front().set;
        return true;
    }
    release_gbuffer(m_forward_sets[image]);
    VkDescriptorSet& set = m_forward_sets[image];
    if (!try_allocate_set(m_forward_layout, set))
    {
        error = "forward light descriptor pool exhausted";
        return false;
    }
    const VkDescriptorBufferInfo info{ buffer, 0, sizeof(ForwardLightUniform) };
    rhi_commands::writeDeferred(m_vk, m_device, set,
        {
            { 0, info }
    });
    error.clear();
    return true;
}

void DeferredPass::release_forward_sets()
{
    m_direct_environment = VK_NULL_HANDLE;
    for (auto& set : m_direct_weather)
        if (set)
            release_gbuffer(set);
    if (m_draw_images.empty())
    {
        for (auto& set : m_forward_sets)
            release_gbuffer(set);
    }
    else
    {
        for (auto& image : m_draw_images)
            for (auto& page : image.pages)
                release_gbuffer(page.set);
        m_draw_images.clear();
    }
    m_forward_sets.clear();
}

bool DeferredPass::weather_set(VkImageView sky_a, VkImageView sky_b, VkImageView clouds_a, VkImageView clouds_b, VkImageView environment_a,
    VkImageView environment_b, VkSampler sampler, VkDescriptorSet& set, const std::array<ShaderImageShape, 6>& image_shapes, xr_string& error)
{
    set = VK_NULL_HANDLE;
    if (!has_descriptor_pool() || !sampler || !sky_a || !sky_b || !clouds_a || !clouds_b || !environment_a || !environment_b)
    {
        error = "weather requires sky, environment and cloud textures";
        return false;
    }
    if (!try_allocate_set(m_weather_set_layout, set))
    {
        error = "weather descriptor pool is exhausted";
        return false;
    }
    const VkImageView views[]{ sky_a, sky_b, clouds_a, clouds_b, environment_a, environment_b };
    std::array<VkDescriptorImageInfo, 6> images{};
    for (uint32_t i = 0; i < 6; ++i)
        images[i] = { sampler, views[i], VK_IMAGE_LAYOUT_GENERAL };
    rhi_commands::writeDeferredImages(m_vk, m_device, set, 0, uint32_t(images.size()), images.data());
    m_weather_image_descriptors[set] = images;
    m_weather_image_shapes[set] = image_shapes;
    error.clear();
    return true;
}

void DeferredPass::release_gbuffer(VkDescriptorSet& set)
{
    release_material_descriptor_sets(set);
    m_surface_parameters.erase(set);
    if (m_material_image_shapes.erase(set))
        ++m_material_generation;
    m_level_material_change += m_material_image_descriptors.erase(set);
    m_level_material_revisions.erase(set);
    m_weather_image_descriptors.erase(set);
    m_weather_image_shapes.erase(set);
    VkDescriptorSet paired{};
    if (const auto found = m_gbuffer_msaa_pairs.find(set); found != m_gbuffer_msaa_pairs.end())
    {
        paired = found->second;
        m_multisampled_gbuffer_sets.erase(paired);
        m_gbuffer_msaa_pairs.erase(found);
    }
    else if (m_multisampled_gbuffer_sets.erase(set))
    {
        for (auto it = m_gbuffer_msaa_pairs.begin(); it != m_gbuffer_msaa_pairs.end(); ++it)
            if (it->second == set)
            {
                paired = it->first;
                m_gbuffer_msaa_pairs.erase(it);
                break;
            }
    }
    if (m_device && has_descriptor_pool() && set && m_vk.free_descriptor_sets)
    {
        if (paired && !m_vk.deferred_pipelines)
        {
            VkDescriptorSet sets[]{ set, paired };
            m_vk.free_descriptor_sets(m_device, m_pool, 2, sets);
        }
        else
        {
            free_set(set);
            if (paired)
                free_set(paired);
        }
    }
    set = VK_NULL_HANDLE;
}

uint32_t DeferredPass::cluster_count_limit() const
{
    return m_vk.cmd_draw_indexed_indirect_count && m_vk.multi_draw_indirect ? (std::min)(m_vk.max_draw_indirect_count, ClusterVisibility::MAX_BATCH) : 0;
}

bool DeferredPass::record_geometry(const FrameRecordingContext& frame, VkBuffer vertices, IndexBufferBinding indices, uint32_t index_count,
    const float (&mvp)[16], VkDescriptorSet material_set, SurfaceMode mode, uint32_t first_index, pcstr vertex_name, pcstr fragment_name, float alpha_ref,
    const float* normal_rows, float terrain_scale, const float* environment_camera, const float* environment_factor, int32_t vertex_base,
    const TextureMatrixSet* matrices, VkBuffer instances, uint32_t instance_count, VkBuffer indirect_commands, VkDeviceSize indirect_offset,
    uint32_t indirect_draw_count, uint64_t variant_hash, GeometryPipelineRef* pipeline_ref, VkDeviceSize compact_offset) const
{
    const auto* pair = geometry_pipeline(vertex_name, fragment_name, variant_hash, pipeline_ref);
    const bool instanced = pair && pair->instanced;
    if (instanced != bool(instances) || !instance_count)
        return false;
    if ((indirect_commands && (!m_vk.cmd_draw_indexed_indirect || !indirect_draw_count)) || (!indirect_commands && indirect_draw_count))
        return false;
    if (mode == SurfaceMode::Transparent)
        return false;
    const bool combined = input_geometry_ready(frame.render_pass, frame.image_index);
    VkPipeline pipeline = combined ? m_input_lighting.geometry[mode == SurfaceMode::AlphaTest] : (mode == SurfaceMode::AlphaTest ? m_alpha_test : m_geometry);
    if (vertex_name || fragment_name)
    {
        if (!pair || pair->mode != mode || pair->hud || pair->skinned)
            return false;
        pipeline = combined ? pair->input_handle : pair->handle;
    }
    const bool forward_color = (m_level_pipeline_key.depth_only || m_forward_only) && lighting_compatible(frame);
    if (!pipeline ||
        (!combined && !forward_color && frame.render_pass != m_geometry_pass) ||
        !frame.command_buffer ||
        !frame.extent.width ||
        !frame.extent.height ||
        !vertices ||
        !indices ||
        (!index_count && !indirect_commands) ||
        !material_set)
        return false;
    if (!m_light_panels &&
        !combined &&
        m_level_bindless_frame &&
        pair &&
        !indirect_commands &&
        !instances &&
        instance_count == 1 &&
        !normal_rows &&
        pair->level_variant != UINT32_MAX &&
        !frame.pass_begin_probe &&
        try_level_bindless(frame, vertices, indices, index_count, first_index, vertex_base, mvp, *pair, material_set, alpha_ref,
            terrain_scale, matrices))
    {
        ++m_draw_calls;
        m_triangles += index_count / 3;
        return true;
    }
    if (forward_color)
    {
        if (!pair || !pair->direct.full || frame.image_index >= m_forward_sets.size() || !m_forward_sets[frame.image_index])
            return false;
        pipeline = pair->direct.select(m_receiver_mode);
    }
    const VkPipelineLayout layout = pair && pair->layout ? pair->layout : m_geometry_layout;
    const VkDescriptorSet draw_material_set = geometry_material(material_set, pair, pipeline_ref);
    if (!draw_material_set)
        return false;
    const bool packed = forward_color;
    VkDescriptorSet environment{};
    if (packed)
    {
        environment = weather_descriptor_set(m_direct_environment, pair);
        if (!environment)
            return false;
    }
    // bind_draw and bind_auxiliary_sets flush when a descriptor actually changes.
    if (instances || indirect_commands)
        m_command_cache.flush_draws();
    m_command_cache.bind(m_vk, frame, pipeline, layout, vertices, indices, draw_material_set, instances);
    if (pair && pair->billboard && !frame.pass_begin_probe)
    {
        // The two atlas views use only the shifted transform, cutoff and blend.
        float constants[18];
        std::copy_n(mvp, 16, constants);
        constants[16] = alpha_ref;
        constants[17] = terrain_scale;
        m_command_cache.push_draw(m_vk, frame.command_buffer, layout, m_game_stage_flags, 0, sizeof(constants), constants);
    }
    else
    {
        m_command_cache.push_draw(m_vk, frame.command_buffer, layout, m_game_stage_flags, 0, sizeof(mvp), mvp);
        const bool environment_variant = pair && pair->geometry_environment;
        push_surface(frame, layout, material_set, environment_variant ? 96 : 80);
        if (mode == SurfaceMode::AlphaTest)
            m_command_cache.push_draw(m_vk, frame.command_buffer, layout, m_game_stage_flags, sizeof(mvp), sizeof(alpha_ref), &alpha_ref);
        if (!environment_variant)
            m_command_cache.push_draw(m_vk, frame.command_buffer, layout, m_game_stage_flags, sizeof(mvp) + sizeof(alpha_ref), sizeof(terrain_scale), &terrain_scale);
        if (environment_variant)
        {
            const float zero_camera[4]{};
            m_command_cache
                .push_draw(m_vk, frame.command_buffer, layout, m_game_stage_flags, 64, sizeof(zero_camera), environment_camera ? environment_camera : zero_camera);
            if (environment_factor)
                m_command_cache.push_draw(m_vk, frame.command_buffer, layout, m_game_stage_flags, 80, sizeof(float) * 4, environment_factor);
        }
        push_texture_matrices(frame, layout, matrices, normal_rows, pair && pair->tree_wind, instanced);
        if (!environment_variant)
        {
            const float camera[4]{ Device.vCameraPosition.x, Device.vCameraPosition.y, Device.vCameraPosition.z, 1.f };
            m_command_cache.push_draw(m_vk, frame.command_buffer, layout, m_game_stage_flags, 112, sizeof(camera), camera);
        }
    }
    if (m_vk.buffered_draws && !pair)
        m_command_cache.push(m_vk, frame.command_buffer, layout, m_game_stage_flags, 0, sizeof(mvp), mvp);
    if (!m_command_cache.bind_draw(draw_uniforms(), frame, layout, 1))
        return false;
    if (packed)
    {
        if (!m_vk.buffered_draws)
            m_command_cache.bind_auxiliary_sets(m_vk, frame.command_buffer, layout, layout, m_forward_sets[frame.image_index], environment);
        else
            rhi_commands::sets(m_vk.cmd_bind_descriptor_sets, frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 2, 1, &environment, 0, nullptr);
    }
    if (instances)
    {
        const VkDeviceSize offset = 0;
        rhi_commands::vertices(m_vk.cmd_bind_vertex_buffers, frame.command_buffer, 1, 1, &instances, &offset);
    }
    auto draw = [&, compact_offset]() mutable
    {
        if (indirect_commands)
        {
            const bool compact = compact_offset != VK_WHOLE_SIZE && mode == SurfaceMode::Opaque && !instances && cluster_count_limit() > 1;
            const uint32_t max_count = compact ? cluster_count_limit() : (m_vk.multi_draw_indirect ? std::max(m_vk.max_draw_indirect_count, 1u) : 1u);
            for (uint32_t first = 0; first < indirect_draw_count;)
            {
                const uint32_t count = std::min(indirect_draw_count - first, max_count);
                if (compact)
                {
                    const auto offset = compact_offset + sizeof(uint32_t);
                    rhi_commands::indexedCount(m_vk.cmd_draw_indexed_indirect_count, frame.command_buffer, indirect_commands, offset, indirect_commands,
                        compact_offset, count, ClusterVisibility::COMPACT_STRIDE);
                    compact_offset = offset + count * ClusterVisibility::COMPACT_ENTRY_BYTES;
                }
                else
                    rhi_commands::indexedIndirect(m_vk.cmd_draw_indexed_indirect, frame.command_buffer, indirect_commands,
                        indirect_offset + VkDeviceSize(first) * sizeof(VkDrawIndexedIndirectCommand), count, sizeof(VkDrawIndexedIndirectCommand));
                first += count;
            }
        }
        else
            m_command_cache.draw_indexed(m_vk, frame.command_buffer, index_count, instance_count, first_index, vertex_base, !instances && !m_light_panels);
    };
    if (m_light_panels)
        draw_panels(frame, m_vk, draw);
    else
        draw();
    ++m_draw_calls;
    if (!indirect_commands)
        m_triangles += index_count / 3 * instance_count;
    return true;
}

bool DeferredPass::record_sun_shadow(const FrameRecordingContext& frame, VkBuffer vertices, IndexBufferBinding indices, uint32_t index_count,
    const float (&mvp)[16], VkDescriptorSet material, bool alpha_test, uint32_t first_index, float alpha_ref, int32_t vertex_base, VkDescriptorSet pose,
    bool tree_wave, const TextureMatrixSet* matrices, VkBuffer indirect_commands, VkDeviceSize indirect_offset, uint32_t indirect_draw_count,
    uint32_t indirect_triangles, VkBuffer detail_instances, uint32_t instance_count, uint32_t first_instance) const
{
    if (detail_instances && (pose || tree_wave || !alpha_test || !instance_count))
        return false;
    const auto& pipelines = frame.render_pass != m_shadow_pass && m_auxiliary_shadow_pipelines.opaque ? m_auxiliary_shadow_pipelines : m_shadow_pipelines;
    const VkPipeline pipeline = detail_instances ? pipelines.detail_cutout :
        pose                                     ? (alpha_test ? pipelines.skin_cutout : pipelines.skin_opaque) :
        tree_wave                                ? (alpha_test ? pipelines.wind_cutout : pipelines.wind_opaque) :
                                                   (alpha_test ? pipelines.cutout : pipelines.opaque);
    const auto layout = pose ? m_skinned_layout : m_geometry_layout;
    if (!pipeline ||
        !frame.command_buffer ||
        (frame.render_pass != m_shadow_pass &&
            frame.render_pass != m_local_shadow_pass &&
            frame.render_pass != m_local_shadow_graph_pass &&
            frame.render_pass != m_local_shadow_cache_pass &&
            frame.render_pass != m_rain_shadow_pass &&
            frame.render_pass != m_hud_shadow.depth_pass &&
            frame.render_pass != m_vsm_shadow_pass &&
            frame.render_pass != m_vsm_dynamic_shadow_pass) ||
        !vertices ||
        !indices ||
        (alpha_test && !material) ||
        (!index_count && !indirect_commands) ||
        (indirect_commands && (!m_vk.cmd_draw_indexed_indirect || !indirect_draw_count)) ||
        (!indirect_commands && indirect_draw_count))
        return false;
    if (alpha_test)
        require_material(material);
    m_command_cache.bind(m_vk, frame, pipeline, layout, vertices, indices, alpha_test ? material : VK_NULL_HANDLE, detail_instances);
    m_command_cache.push(m_vk, frame.command_buffer, layout, m_game_stage_flags, 0, sizeof(mvp), mvp);
    if (alpha_test)
    {
        // Depth cutouts only use the two base UV rows. Their unused z
        // components carry wind, just like the full material transform.
        float rows[8]{ 1.f, 0.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f };
        if (matrices && matrices->enabled[0])
        {
            const auto base = matrices->values[0].evaluate(Device.fTimeGlobal, reinterpret_cast<const float*>(&Device.mView));
            std::copy_n(base[0].begin(), 4, rows);
            std::copy_n(base[1].begin(), 4, rows + 4);
        }
        if (detail_instances)
        {
            rows[2] = m_detail_wind.phase;
            m_command_cache.push(m_vk, frame.command_buffer, layout, m_game_stage_flags, 112, sizeof(m_detail_wind.directions), m_detail_wind.directions);
        }
        else if (tree_wave && !pose)
        {
            rows[2] = m_tree_wind.direction[0];
            rows[6] = m_tree_wind.direction[1];
        }
        m_command_cache.push(m_vk, frame.command_buffer, layout, m_game_stage_flags, 80, sizeof(rows), rows);
        m_command_cache.push(m_vk, frame.command_buffer, layout, m_game_stage_flags, 64, sizeof(alpha_ref), &alpha_ref);
    }
    else if (tree_wave && !pose)
    {
        m_command_cache.push(m_vk, frame.command_buffer, layout, m_game_stage_flags, 88, sizeof(float), &m_tree_wind.direction[0]);
        m_command_cache.push(m_vk, frame.command_buffer, layout, m_game_stage_flags, 104, sizeof(float), &m_tree_wind.direction[1]);
    }
    if (tree_wave && !pose)
        m_command_cache.push(m_vk, frame.command_buffer, layout, m_game_stage_flags, 112, sizeof(m_tree_wind.wave), m_tree_wind.wave);
    if (pose)
        rhi_commands::sets(m_vk.cmd_bind_descriptor_sets, frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 1, 1, &pose, 0, nullptr);
    if (indirect_commands)
    {
        const uint32_t max_count = m_vk.multi_draw_indirect ? std::max(m_vk.max_draw_indirect_count, 1u) : 1u;
        for (uint32_t first = 0; first < indirect_draw_count;)
        {
            const uint32_t count = std::min(indirect_draw_count - first, max_count);
            rhi_commands::indexedIndirect(m_vk.cmd_draw_indexed_indirect, frame.command_buffer, indirect_commands,
                indirect_offset + VkDeviceSize(first) * sizeof(VkDrawIndexedIndirectCommand), count, sizeof(VkDrawIndexedIndirectCommand));
            first += count;
        }
    }
    else
        rhi_commands::indexed(m_vk.cmd_draw_indexed, frame.command_buffer, index_count, instance_count, first_index, vertex_base, first_instance);
    ++m_draw_calls;
    m_triangles += indirect_commands ? indirect_triangles : (index_count / 3) * instance_count;
    return true;
}

bool DeferredPass::record_transparent(const FrameRecordingContext& frame, VkBuffer vertices, IndexBufferBinding indices, uint32_t index_count,
    const float (&mvp)[16], VkDescriptorSet material_set, uint32_t first_index, pcstr vertex_name, pcstr fragment_name, pcstr* failure, float alpha_ref,
    const float* normal_rows, float detail_scale, int32_t vertex_base, const TextureMatrixSet* matrices, uint64_t variant_hash, VkBuffer instances,
    VkDeviceSize instance_offset, GeometryPipelineRef* pipeline_ref) const
{
    const auto reject = [failure](pcstr reason)
    {
        if (failure)
            *failure = reason;
        return false;
    };
    const auto* pair = geometry_pipeline(vertex_name, fragment_name, variant_hash, pipeline_ref);
    const bool instanced = pair ? pair->instanced : vertex_name && instanced_game_vertex(vertex_name);
    if (instanced != bool(instances) ||
        (!instances && instance_offset) ||
        instance_offset % sizeof(DetailInstance) ||
        instance_offset / sizeof(DetailInstance) > UINT32_MAX)
        return reject("incompatible instance buffer or offset");
    VkPipeline pipeline = m_transparent;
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
    if ((vertex_name || fragment_name) && (frame.image_index >= m_forward_sets.size() || !m_forward_sets[frame.image_index]))
        return reject("missing forward lighting descriptor");
    const auto weather = pair && pair->direct_transparent ? m_direct_environment : m_forward_weather;
    if (pair && pair->weather_layout && (!weather || !weather_image_shapes_match(weather, pair->weather_image_shapes, pair->weather_descriptor_counts)))
        return reject("weather image views do not match shader descriptor array");
    const VkPipelineLayout layout = pair && pair->layout ? pair->layout : m_geometry_layout;
    const VkDescriptorSet draw_material_set = geometry_material(material_set, pair, pipeline_ref, failure);
    if (!draw_material_set)
        return false;
    const bool particle_depth = pair && pair->particle_depth;
    const VkDescriptorSet draw_weather_set = particle_depth ? water_scene_set(frame.image_index) : weather_descriptor_set(weather, pair);
    if (pair && (particle_depth || pair->direct_transparent || pair->weather_layout) && !draw_weather_set)
        return reject("failed to allocate weather descriptor array set");
    // Direct indexed draws can select an instance without rebinding stream 1.
    m_command_cache.bind(m_vk, frame, pipeline, layout, vertices, indices, draw_material_set, instances);
    m_command_cache.push_draw(m_vk, frame.command_buffer, layout, m_game_stage_flags, 0, sizeof(mvp), mvp);
    if (particle_depth)
        m_command_cache.push_draw(m_vk, frame.command_buffer, layout, m_game_stage_flags, 80, sizeof(m_particle_projection), m_particle_projection.data());
    else
        push_surface(frame, layout, material_set);
    m_command_cache.push_draw(m_vk, frame.command_buffer, layout, m_game_stage_flags, 68, sizeof(detail_scale), &detail_scale);
    if (pair && pair->forward_alpha_ref)
        m_command_cache.push_draw(m_vk, frame.command_buffer, layout, m_game_stage_flags, sizeof(mvp), sizeof(alpha_ref), &alpha_ref);
    if (vertex_name || fragment_name)
    {
        if (!m_vk.buffered_draws)
            m_command_cache.bind_auxiliary_sets(m_vk, frame.command_buffer, layout, layout, m_forward_sets[frame.image_index], draw_weather_set);
        else if (draw_weather_set)
            rhi_commands::sets(m_vk.cmd_bind_descriptor_sets, frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 2, 1, &draw_weather_set, 0, nullptr);
    }
    push_texture_matrices(frame, layout, matrices, normal_rows, false, instanced);
    if (m_vk.buffered_draws && !pair)
        m_command_cache.push(m_vk, frame.command_buffer, layout, m_game_stage_flags, 0, sizeof(mvp), mvp);
    if (!m_command_cache.bind_draw(draw_uniforms(), frame, layout, 1))
        return false;
    rhi_commands::indexed(m_vk.cmd_draw_indexed, frame.command_buffer, index_count, 1, first_index, vertex_base,
        uint32_t(instance_offset / sizeof(DetailInstance)));
    ++m_draw_calls;
    m_triangles += index_count / 3;
    return true;
}

void DeferredPass::release_hud_shadow()
{
    auto& h = m_hud_shadow;
    if (h.rigid)
        rhi_commands::destroyPipeline(m_vk, m_device, h.rigid);
    if (h.skin)
        rhi_commands::destroyPipeline(m_vk, m_device, h.skin);
    if (h.layout)
        rhi_commands::destroyLayout(m_vk, m_device, h.layout);
    h = {};
    m_hud_receiver = nullptr;
}

bool DeferredPass::prepare_hud_shadow(VkRenderPass depth_pass, VkSampler sampler, const xr_vector<VkImageView>& views, VkShaderModule rigid,
    VkShaderModule skin, VkShaderModule fragment, xr_string& error)
{
    auto& h = m_hud_shadow;
    const auto fail = [&](pcstr reason)
    {
        release_hud_shadow();
        error = reason;
        return false;
    };
    if (!m_device || !depth_pass || !sampler || views.empty() || !rigid || !skin || !fragment || !m_storage_layout)
        return fail("HUD shadow resources unavailable");
    VkDescriptorSetLayoutBinding texture{ 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr };
    VkDescriptorSetLayoutCreateInfo info{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    info.bindingCount = 1;
    info.pBindings = &texture;
    const auto count = uint32_t(views.size());
    h.sets = xr_make_unique<FrameBindings>();
    if (!h.sets->initialize(rhi_commands::deferredDevice(m_vk), m_device, nullptr, info, count, 0, &m_vk))
        return fail("HUD shadow descriptor allocation failed");
    for (uint32_t i = 0; i < count; ++i)
    {
        VkDescriptorImageInfo image{ sampler, views[i], VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL };
        rhi_commands::writeDeferredImages(m_vk, m_device, (*h.sets)[i], 0, 1, &image);
    }
    const VkDescriptorSetLayout sets[]{ h.sets->pipelineLayoutBinding(), m_storage_layout };
    VkPipelineLayoutCreateInfo layout{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
    const VkPushConstantRange range{ VK_SHADER_STAGE_VERTEX_BIT, 0, 128 };
    layout.pushConstantRangeCount = 1;
    layout.pPushConstantRanges = &range;
    layout.setLayoutCount = 2;
    layout.pSetLayouts = sets;
    if (rhi_commands::createLayout(m_vk, m_device, layout, &h.layout, h.sets->ownedLayout()) != VK_SUCCESS)
        return fail("HUD shadow pipeline layout failed");
    constexpr auto options = PipelineFlag::Geometry | PipelineFlag::Hud | PipelineFlag::Multiply | PipelineFlag::HudSetNoDepthWrite | PipelineFlag::HudShadow;
    if (!make_pipeline(m_device, m_light_pass, h.layout, rigid, fragment, options, m_vk, h.rigid, error, "HUD shadow receiver", 1u) ||
        !make_pipeline(m_device, m_light_pass, h.layout, skin, fragment, options | PipelineFlag::Skinned, m_vk, h.skin, error, "animated HUD shadow receiver",
            1u | (1u << 3) | (1u << 4)))
    {
        release_hud_shadow();
        return false;
    }
    h.depth_pass = depth_pass;
    return true;
}

void DeferredPass::shade_hud_receiver(const FrameRecordingContext& frame, VkBuffer vertices, VkBuffer indices, uint32_t count, uint32_t first, const float* mvp,
    VkDescriptorSet pose) const
{
    const auto& h = m_hud_shadow;
    if (!m_hud_receiver || !h.sets || frame.image_index >= h.sets->size() || !lighting_compatible(frame))
        return;
    m_command_cache.invalidate();
    const auto cb = frame.command_buffer;
    rhi_commands::pipeline(m_vk.cmd_bind_pipeline, cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pose ? h.skin : h.rigid, m_vk.deferred_pipelines.get());
    viewport_scissor(frame, m_vk);
    const VkDeviceSize offset = 0;
    rhi_commands::vertices(m_vk.cmd_bind_vertex_buffers, cb, 0, 1, &vertices, &offset);
    rhi_commands::indices(m_vk.cmd_bind_index_buffer, cb, indices, 0, VK_INDEX_TYPE_UINT32);
    const auto depth = h.sets->binding(frame.image_index);
    const VkDescriptorSet sets[]{ depth.set, pose };
    nvrhi::IBindingSet* owners[]{ depth.owner, nullptr };
    rhi_commands::sets(m_vk.cmd_bind_descriptor_sets, cb, VK_PIPELINE_BIND_POINT_GRAPHICS, h.layout, 0, pose ? 2 : 1, sets, 0, nullptr, owners);
    rhi_commands::constantRange(m_vk.cmd_push_constants, cb, h.layout, VK_SHADER_STAGE_VERTEX_BIT, 0, 64, mvp);
    rhi_commands::constantRange(m_vk.cmd_push_constants, cb, h.layout, VK_SHADER_STAGE_VERTEX_BIT, 64, 64, m_hud_receiver);
    rhi_commands::indexed(m_vk.cmd_draw_indexed, cb, count, 1, first, 0, 0);
    ++m_draw_calls;
    m_triangles += count / 3;
}

bool DeferredPass::record_hud(const FrameRecordingContext& frame, VkBuffer vertices, IndexBufferBinding indices, uint32_t index_count, const float (&mvp)[16],
    VkDescriptorSet material_set, uint32_t first_index, pcstr vertex_name, pcstr fragment_name, float alpha_ref, const float* normal_rows, int32_t vertex_base,
    const TextureMatrixSet* matrices, uint64_t variant_hash) const
{
    m_command_cache.invalidate();
    VkPipeline pipeline = m_hud;
    const GamePipeline* pair = nullptr;
    if (vertex_name || fragment_name)
    {
        pair = game_pipeline(vertex_name, fragment_name, variant_hash);
        if (!pair || !pair->hud || pair->skinned)
            return false;
        if (!material_image_shapes_match(material_set, *pair))
            return false;
        pipeline = pair->handle;
    }
    if (!pipeline ||
        !lighting_compatible(frame) ||
        !frame.command_buffer ||
        !frame.extent.width ||
        !frame.extent.height ||
        !vertices ||
        !indices ||
        !index_count ||
        !material_set)
        return false;
    const VkPipelineLayout layout = pair && pair->layout ? pair->layout : m_geometry_layout;
    const VkDescriptorSet draw_material_set = material_descriptor_set(material_set, pair);
    if (!draw_material_set)
        return false;
    rhi_commands::pipeline(m_vk.cmd_bind_pipeline, frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline, m_vk.deferred_pipelines.get());
    viewport_scissor(frame, m_vk);
    const VkDeviceSize offset = 0;
    rhi_commands::vertices(m_vk.cmd_bind_vertex_buffers, frame.command_buffer, 0, 1, &vertices, &offset);
    rhi_commands::indices(m_vk.cmd_bind_index_buffer, frame.command_buffer, indices.buffer, 0, indices.type);
    rhi_commands::sets(m_vk.cmd_bind_descriptor_sets, frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &draw_material_set, 0, nullptr);
    m_command_cache.push_draw(m_vk, frame.command_buffer, layout, m_game_stage_flags, 0, sizeof(mvp), mvp);
    if (pair && pair->hud_alpha_ref)
        m_command_cache.push_draw(m_vk, frame.command_buffer, layout, m_game_stage_flags, sizeof(mvp), sizeof(alpha_ref), &alpha_ref);
    if (pair && pair->hud_environment)
    {
        const float camera[4]{ Device.vCameraDirection.x, Device.vCameraDirection.y, Device.vCameraDirection.z, 0.f };
        m_command_cache.push_draw(m_vk, frame.command_buffer, layout, m_game_stage_flags, 112, sizeof(camera), camera);
    }
    push_texture_matrices(frame, layout, matrices, normal_rows);
    if (m_vk.buffered_draws && !pair)
        m_command_cache.push(m_vk, frame.command_buffer, layout, m_game_stage_flags, 0, sizeof(mvp), mvp);
    if (!m_command_cache.bind_draw(draw_uniforms(), frame, layout, 1))
        return false;
    rhi_commands::indexed(m_vk.cmd_draw_indexed, frame.command_buffer, index_count, 1, first_index, vertex_base, 0);
    ++m_draw_calls;
    m_triangles += index_count / 3;
    return true;
}

void DeferredPass::release_input_lighting()
{
    auto& state = m_input_lighting;
    if (state.geometry[0])
    {
        for (auto* registry : { &m_game_pipelines, &m_pending_game_pipelines })
            for (auto& entry : *registry)
            {
                auto& handle = entry.second.input_handle;
                if (handle)
                    rhi_commands::destroyPipeline(m_vk, m_device, handle);
                handle = VK_NULL_HANDLE;
            }
    }
    for (auto pipeline : state.geometry)
        if (pipeline)
            rhi_commands::destroyPipeline(m_vk, m_device, pipeline);
    for (auto pipeline : state.pipelines)
        if (pipeline)
            rhi_commands::destroyPipeline(m_vk, m_device, pipeline);
    for (auto layout : state.layouts)
        if (layout)
            rhi_commands::destroyLayout(m_vk, m_device, layout);
    state = {};
}

bool DeferredPass::prepare_input_lighting(VkRenderPass pass, PFN_vkCmdNextSubpass next, VkShaderModule vertex, VkShaderModule plain, VkShaderModule weather,
    const xr_vector<InputLightingResources>& frames, xr_string& error)
{
    release_input_lighting();
    if (!m_device ||
        !pass ||
        !next ||
        !vertex ||
        !plain ||
        !weather ||
        !m_weather_set_layout ||
        m_vk.gbuffer_samples != VK_SAMPLE_COUNT_1_BIT ||
        frames.empty() ||
        frames.size() > 16)
    {
        error = "invalid input lighting configuration";
        return false;
    }
    for (const auto& frame : frames)
        if (!frame.uniform.buffer ||
            frame.uniform.range < sizeof(SunShadowUniform) ||
            !frame.rain.imageView ||
            !frame.rain.sampler ||
            !std::all_of(
                frame.views.begin(), frame.views.end(),
                [](VkImageView view)
                {
                    return view != VK_NULL_HANDLE;
                }))
        {
            error = "incomplete input lighting resources";
            return false;
        }
    auto& state = m_input_lighting;
    const auto fail = [&](pcstr reason)
    {
        if (reason)
            error = reason;
        release_input_lighting();
        return false;
    };
    constexpr auto bindings = GBufferInput::descriptors();
    VkDescriptorSetLayoutCreateInfo descriptors{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    descriptors.bindingCount = uint32_t(bindings.size());
    descriptors.pBindings = bindings.data();
    const auto count = uint32_t(frames.size());
    state.sets = xr_make_unique<FrameBindings>();
    if (!state.sets->initialize(rhi_commands::deferredDevice(m_vk), m_device, nullptr, descriptors, count, 0, &m_vk))
        return fail("input lighting descriptor allocation failed");
    for (uint32_t i = 0; i < count; ++i)
        GBufferInput::update(m_device, m_vk.update_descriptor_sets, (*state.sets)[i], frames[i].views.data(), frames[i].uniform, frames[i].rain);
    const VkDescriptorSetLayout sets[]{ state.sets->pipelineLayoutBinding(), m_weather_set_layout };
    for (uint32_t i = 0; i < 2; ++i)
    {
        const VkPushConstantRange range{ VK_SHADER_STAGE_FRAGMENT_BIT, 0, uint32_t(i ? sizeof(WeatherLighting) : sizeof(DeferredLight)) };
        VkPipelineLayoutCreateInfo layout{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
        layout.setLayoutCount = i + 1;
        layout.pSetLayouts = sets;
        layout.pushConstantRangeCount = 1;
        layout.pPushConstantRanges = &range;
        if (rhi_commands::createLayout(m_vk, m_device, layout, &state.layouts[i], state.sets->ownedLayout()) != VK_SUCCESS)
            return fail("input lighting pipeline layout failed");
        if (!make_pipeline(m_device, pass, state.layouts[i], vertex, i ? weather : plain, PipelineFlag::None, m_vk, state.pipelines[i], error,
                i ? "input weather" : "input lighting", vertex_inputs::G_BUFFER, {}, 1))
            return fail(nullptr);
    }
    state.pass = pass;
    state.next = next;
    error.clear();
    return true;
}

bool DeferredPass::prepare_input_geometry(VkShaderModule vertex, VkShaderModule opaque, VkShaderModule cutout, xr_string& error)
{
    auto& state = m_input_lighting;
    if (!state.pass || state.geometry[0] || !vertex || !opaque || !cutout || m_reloading_game_pipelines)
    {
        error = "invalid combined geometry configuration";
        return false;
    }
    for (unsigned i = 0; i < 2; ++i)
    {
        const auto flags = PipelineFlag::Geometry | PipelineFlag::GBuffer | (i ? PipelineFlag::Cutout : PipelineFlag::None);
        if (!make_pipeline(m_device, state.pass, m_geometry_layout, vertex, i ? cutout : opaque, flags, m_vk, state.geometry[i], error, "input geometry"))
        {
            release_input_lighting();
            return false;
        }
    }
    // Existing materials need a recipe replay before this path can be used.
    state.materials_ready = m_game_pipelines.empty();
    error.clear();
    return true;
}

bool DeferredPass::input_geometry_ready(VkRenderPass pass, uint32_t image) const
{
    return m_input_lighting.materials_ready && input_lighting_ready(pass, image);
}

bool DeferredPass::input_lighting_ready(VkRenderPass pass, uint32_t image) const
{
    return pass && pass == m_input_lighting.pass && m_input_lighting.sets && image < m_input_lighting.sets->size();
}

bool DeferredPass::record_input_lighting(const FrameRecordingContext& frame, const DeferredLight& light, VkDescriptorSet weather_set,
    const WeatherLighting* weather) const
{
    if (!input_lighting_ready(frame.render_pass, frame.image_index) || bool(weather_set) != bool(weather))
        return false;
    const auto& state = m_input_lighting;
    const unsigned i = weather ? 1 : 0;
    m_command_cache.invalidate();
    if (!GBufferInput::record(m_vk, state.next, frame.command_buffer, frame.extent, state.pipelines[i], state.layouts[i], state.sets->binding(frame.image_index),
            weather_set, weather ? static_cast<const void*>(weather) : static_cast<const void*>(&light),
            weather ? sizeof(WeatherLighting) : sizeof(DeferredLight)))
        return false;
    ++m_draw_calls;
    ++m_triangles;
    return true;
}

void DeferredPass::release_forward_points()
{
    if (m_forward_points.scene)
        rhi_commands::destroyPipeline(m_vk, m_device, m_forward_points.scene);
    if (m_forward_points.color)
        rhi_commands::destroyPipeline(m_vk, m_device, m_forward_points.color);
    if (m_forward_points.layout)
        rhi_commands::destroyLayout(m_vk, m_device, m_forward_points.layout);
    m_forward_points = {};
}

bool DeferredPass::initialize_forward_points(VkShaderModule vertex, VkShaderModule fragment, VkRenderPass color_pass, bool multisampled, xr_string& error)
{
    release_forward_points();
    m_forward_points.multisampled = multisampled;
    const VkDescriptorSetLayout sets[]{ m_gbuffer_layout, m_weather_set_layout, m_forward_layout };
    const VkPushConstantRange range{ VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(WeatherLighting) };
    VkPipelineLayoutCreateInfo info{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
    info.setLayoutCount = 3;
    info.pSetLayouts = sets;
    info.pushConstantRangeCount = 1;
    info.pPushConstantRanges = &range;
    auto& p = m_forward_points;
    if (rhi_commands::createLayout(m_vk, m_device, info, &p.layout) != VK_SUCCESS)
    {
        error = "Forward point layout unavailable";
        p.layout = VK_NULL_HANDLE;
        return false;
    }
    if (!make_pipeline(m_device, m_light_pass, p.layout, vertex, fragment, PipelineFlag::None, m_vk, p.scene, error, "forward points") ||
        (color_pass && !make_pipeline(m_device, color_pass, p.layout, vertex, fragment, PipelineFlag::None, m_vk, p.color, error, "forward points color")))
    {
        release_forward_points();
        return false;
    }
    return true;
}

bool DeferredPass::record_lighting(const FrameRecordingContext& frame, VkDescriptorSet gbuffer_set, const DeferredLight& light, VkDescriptorSet weather_set,
    const WeatherLighting* weather, bool allow_sunless_variant) const
{
    m_command_cache.invalidate();
    const bool color_only = frame.lighting_without_depth;
    if (m_forward_only)
    {
        if (color_only || frame.render_pass != m_light_pass || !m_weather_pipeline || !frame.command_buffer || !frame.extent.width || !frame.extent.height)
            return false;
        // A scene without weather keeps its clear color. Restrict sky shading to
        // samples left at the depth clear value, including MSAA foliage edges.
        if (!weather_set || !weather)
            return true;
        rhi_commands::pipeline(m_vk.cmd_bind_pipeline, frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, m_weather_pipeline, m_vk.deferred_pipelines.get());
        viewport_scissor(frame, m_vk, 1.f);
        rhi_commands::sets(m_vk.cmd_bind_descriptor_sets, frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, m_weather_layout, 1, 1, &weather_set, 0, nullptr);
        m_command_cache.push(m_vk, frame.command_buffer, m_weather_layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(WeatherLighting), weather);
        rhi_commands::draw(m_vk.cmd_draw, frame.command_buffer, 3, 1, 0, 0);
        return true;
    }
    const VkPipeline combine = color_only ? m_color_lighting.combine : m_lighting;
    const VkPipeline weather_pipeline = color_only ? m_color_lighting.weather : m_weather_pipeline;
    const VkPipeline sunless_pipeline = color_only ? m_color_lighting.sunless_weather : m_sunless_weather_pipeline;
    if (!combine ||
        (!color_only && frame.render_pass != m_light_pass) ||
        !frame.command_buffer ||
        !frame.extent.width ||
        !frame.extent.height ||
        !gbuffer_set ||
        !m_vk.cmd_draw)
        return false;
    const bool is_multisampled = m_multisampled_gbuffer_sets.count(gbuffer_set) != 0;
    if (is_multisampled && (!m_multisampled_lighting || (weather_set && weather && !m_multisampled_weather_pipeline)))
        return false;
    const bool has_weather = weather_set && weather && (is_multisampled ? m_multisampled_weather_pipeline : weather_pipeline);
    const VkPipeline tiled = color_only ? m_forward_points.color : m_forward_points.scene;
    const bool points = m_forward_points.active &&
        tiled &&
        has_weather &&
        is_multisampled == m_forward_points.multisampled &&
        !frame.pass_begin_probe &&
        frame.image_index < m_forward_sets.size() &&
        m_forward_sets[frame.image_index];
    const VkPipelineLayout layout = points ? m_forward_points.layout : has_weather ? m_weather_layout : m_light_layout;
    const bool sunless = has_weather &&
        !is_multisampled &&
        sunless_pipeline &&
        allow_sunless_variant &&
        weather->sun_color_blend[0] <= .0001f &&
        weather->sun_color_blend[1] <= .0001f &&
        weather->sun_color_blend[2] <= .0001f;
    const VkPipeline pipeline = points ? tiled :
        has_weather                    ? (sunless                ? sunless_pipeline :
                                                 is_multisampled ? m_multisampled_weather_pipeline :
                                                                   weather_pipeline) :
                                         (is_multisampled && m_multisampled_lighting ? m_multisampled_lighting : combine);
#ifdef XRAY_VK_CAPTURE_DIAGNOSTICS
    if (vulkan_diagnostic_sample(Device.dwFrame))
        Msg("[renderer-vulkan] lighting.combine.variant frame=%u variant=%s", Device.dwFrame,
            points          ? "forward-points" :
                sunless     ? "sunless" :
                has_weather ? "weather" :
                              "plain");
#endif
    rhi_commands::pipeline(m_vk.cmd_bind_pipeline, frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline, m_vk.deferred_pipelines.get());
    viewport_scissor(frame, m_vk);
    const VkDescriptorSet sets[]{ gbuffer_set, weather_set, points ? m_forward_sets[frame.image_index] : VK_NULL_HANDLE };
    const uint32_t zero = 0;
    const bool dynamic = points && m_vk.buffered_draws;
    rhi_commands::sets(m_vk.cmd_bind_descriptor_sets, frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0,
        points          ? 3 :
            has_weather ? 2 :
                          1,
        sets, dynamic ? 1 : 0, dynamic ? &zero : nullptr);
    frame.forward_points_written = points;
    m_command_cache.push(m_vk, frame.command_buffer, layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, has_weather ? sizeof(WeatherLighting) : sizeof(light),
        has_weather ? static_cast<const void*>(weather) : static_cast<const void*>(&light));
    rhi_commands::draw(m_vk.cmd_draw, frame.command_buffer, 3, 1, 0, 0);
    ++m_draw_calls;
    ++m_triangles;
    return true;
}

bool DeferredPass::record_local_light(const FrameRecordingContext& frame, VkDescriptorSet gbuffer_set, VkDescriptorSet local_set, const VkRect2D& scissor,
    const float* fog_plane) const
{
    if (m_forward_only)
    {
        if (!fog_plane || !m_forward_volume_layout)
            return false;
        gbuffer_set = m_direct_environment;
    }
    const auto layout = m_forward_only ? m_forward_volume_layout : m_local_light_layout;
    m_command_cache.invalidate();
    const bool is_multisampled = m_multisampled_gbuffer_sets.count(gbuffer_set) != 0;
    const bool color_only = frame.lighting_without_depth;
    const VkPipeline pipeline = color_only ? m_color_lighting.local_light : is_multisampled ? m_multisampled_local_light_pipeline : m_local_light_pipeline;
    if (!pipeline || (!color_only && frame.render_pass != m_light_pass) || !frame.command_buffer || !gbuffer_set || !local_set)
        return false;
    rhi_commands::pipeline(m_vk.cmd_bind_pipeline, frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline, m_vk.deferred_pipelines.get());
    viewport_scissor(frame, m_vk);
    rhi_commands::rasterRegion(nullptr, m_vk.cmd_set_scissor, frame.command_buffer, nullptr, &scissor);
    const VkDescriptorSet sets[]{ gbuffer_set, local_set };
    if (m_forward_only)
        m_command_cache.push(m_vk, frame.command_buffer, layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(float) * 4, fog_plane);
    rhi_commands::sets(m_vk.cmd_bind_descriptor_sets, frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 2, sets, 0, nullptr);
    rhi_commands::draw(m_vk.cmd_draw, frame.command_buffer, 3, 1, 0, 0);
    ++m_draw_calls;
    ++m_triangles;
    return true;
}

bool DeferredPass::initialize_volume_pipeline(VkShaderModule vertex, VkShaderModule fragment, xr_string& error)
{
    static_assert(sizeof(FogVolumeDraw) <= sizeof(WeatherLighting));
    return m_volume_pipeline ||
        make_pipeline(m_device, m_light_pass, m_weather_layout, vertex, fragment, PipelineFlag::Transparent, m_vk, m_volume_pipeline, error, "fog volume");
}

bool DeferredPass::record_volume(const FrameRecordingContext& frame, VkDescriptorSet gbuffer, const FogVolumeDraw& draw, const VkRect2D& scissor) const
{
    if (!m_volume_pipeline || !lighting_compatible(frame) || !frame.command_buffer || !gbuffer || !m_vk.cmd_draw)
        return false;
    m_command_cache.invalidate();
    rhi_commands::pipeline(m_vk.cmd_bind_pipeline, frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, m_volume_pipeline, m_vk.deferred_pipelines.get());
    viewport_scissor(frame, m_vk);
    rhi_commands::rasterRegion(nullptr, m_vk.cmd_set_scissor, frame.command_buffer, nullptr, &scissor);
    rhi_commands::sets(m_vk.cmd_bind_descriptor_sets, frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, m_weather_layout, 0, 1, &gbuffer, 0, nullptr);
    m_command_cache.push(m_vk, frame.command_buffer, m_weather_layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(draw), &draw);
    rhi_commands::draw(m_vk.cmd_draw, frame.command_buffer, 3, 1, 0, 0);
    ++m_draw_calls;
    ++m_triangles;
    const VkRect2D full{
        { 0, 0 },
        frame.extent
    };
    rhi_commands::rasterRegion(nullptr, m_vk.cmd_set_scissor, frame.command_buffer, nullptr, &full);
    m_command_cache.invalidate();
    return true;
}

bool DeferredPass::initialize_rain_pipeline(VkShaderModule vertex, VkShaderModule fragment, xr_string& error)
{
    VkPipeline replacement{};
    if (!make_pipeline(m_device, m_light_pass, m_geometry_layout, vertex, fragment, PipelineFlag::Geometry | PipelineFlag::Transparent | PipelineFlag::Rain, m_vk,
            replacement, error, "rain"))
        return false;
    std::swap(m_rain_pipeline, replacement);
    if (replacement)
        rhi_commands::destroyPipeline(m_vk, m_device, replacement);
    return true;
}

bool DeferredPass::record_rain(const FrameRecordingContext& frame, VkBuffer vertices, const float (&tint)[4], VkBuffer texcoords, IndexBufferBinding indices,
    uint32_t index_count, const float (&mvp)[16], VkDescriptorSet material, uint32_t first_index, int32_t vertex_offset, VkDeviceSize texcoord_offset) const
{
    if (!m_rain_pipeline ||
        !lighting_compatible(frame) ||
        !frame.command_buffer ||
        !frame.extent.width ||
        !frame.extent.height ||
        !vertices ||
        !texcoords ||
        !indices ||
        !index_count ||
        !material)
        return false;
    require_material(material);
    m_command_cache.bind(m_vk, frame, m_rain_pipeline, m_geometry_layout, vertices, indices, material);
    rhi_commands::vertices(m_vk.cmd_bind_vertex_buffers, frame.command_buffer, 1, 1, &texcoords, &texcoord_offset);
    // The MVP and weather tint fit the portable push constant range, even
    // when other game shaders require a dynamic draw uniform buffer.
    m_command_cache.push(m_vk, frame.command_buffer, m_geometry_layout, m_game_stage_flags, 0, sizeof(mvp), mvp);
    m_command_cache.push(m_vk, frame.command_buffer, m_geometry_layout, m_game_stage_flags, sizeof(mvp), sizeof(tint), tint);
    rhi_commands::indexed(m_vk.cmd_draw_indexed, frame.command_buffer, index_count, 1, first_index, vertex_offset, 0);
    ++m_draw_calls;
    m_triangles += index_count / 3;
    return true;
}

bool DeferredPass::initialize_distortion(VkShaderModule vertex, VkShaderModule fragment, VkShaderModule screen_vertex, VkShaderModule composite,
    xr_string& error)
{
    if (!m_device || !m_water_layout || !vertex || !fragment)
    {
        error = "distortion requires initialized scene descriptors and shader stages";
        return false;
    }
    VkPipeline distortion{}, fullscreen{};
    const bool built =
        make_pipeline(m_device, m_light_pass, m_water_layout, vertex, fragment, PipelineFlag::Geometry | PipelineFlag::Transparent | PipelineFlag::ParticleSprite,
            m_vk, distortion, error, "particle distortion", vertex_inputs::DISTORTION) &&
        make_pipeline(m_device, m_light_pass, m_water_layout, screen_vertex, composite, PipelineFlag::None, m_vk, fullscreen, error, "distortion composite");
    if (built)
    {
        std::swap(m_distortion_pipeline, distortion);
        std::swap(m_distortion_composite, fullscreen);
    }
    if (distortion)
        rhi_commands::destroyPipeline(m_vk, m_device, distortion);
    if (fullscreen)
        rhi_commands::destroyPipeline(m_vk, m_device, fullscreen);
    return built;
}

bool DeferredPass::composite_distortion(const FrameRecordingContext& frame, bool preserve_scene) const
{
    if (!m_distortion_composite || !lighting_compatible(frame) || frame.image_index >= m_water_sets.size())
        return false;
    m_command_cache.invalidate();
    rhi_commands::pipeline(m_vk.cmd_bind_pipeline, frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, m_distortion_composite, m_vk.deferred_pipelines.get());
    viewport_scissor(frame, m_vk);
    rhi_commands::sets(m_vk.cmd_bind_descriptor_sets, frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, m_water_layout, 1, 1,
        &m_water_sets[frame.image_index], 0, nullptr);
    const float preserve = preserve_scene ? 1.f : 0.f;
    rhi_commands::constantRange(m_vk.cmd_push_constants, frame.command_buffer, m_water_layout, VK_SHADER_STAGE_FRAGMENT_BIT, sizeof(float) * 16, sizeof(preserve),
        &preserve);
    rhi_commands::draw(m_vk.cmd_draw, frame.command_buffer, 3, 1, 0, 0);
    ++m_draw_calls;
    ++m_triangles;
    return true;
}

bool DeferredPass::record_distortion(const FrameRecordingContext& frame, VkBuffer vertices, VkBuffer indices, uint32_t index_count, const float (&mvp)[16],
    VkDescriptorSet material, bool field) const
{
    m_command_cache.invalidate();
    if (!m_distortion_pipeline ||
        !lighting_compatible(frame) ||
        !frame.command_buffer ||
        frame.image_index >= m_water_sets.size() ||
        !m_water_sets[frame.image_index] ||
        !vertices ||
        !indices ||
        !index_count ||
        !material ||
        !frame.extent.width ||
        !frame.extent.height)
        return false;
    rhi_commands::pipeline(m_vk.cmd_bind_pipeline, frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, m_distortion_pipeline, m_vk.deferred_pipelines.get());
    viewport_scissor(frame, m_vk);
    const VkDeviceSize offset = 0;
    rhi_commands::vertices(m_vk.cmd_bind_vertex_buffers, frame.command_buffer, 0, 1, &vertices, &offset);
    rhi_commands::indices(m_vk.cmd_bind_index_buffer, frame.command_buffer, indices, 0, VK_INDEX_TYPE_UINT32);
    require_material(material);
    const VkDescriptorSet sets[]{ material, m_water_sets[frame.image_index] };
    rhi_commands::sets(m_vk.cmd_bind_descriptor_sets, frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, m_water_layout, 0, 2, sets, 0, nullptr);
    m_command_cache.push(m_vk, frame.command_buffer, m_water_layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(mvp), mvp);
    const float params[]{ 0.f, 1.f / frame.extent.width, 1.f / frame.extent.height, field ? 1.f : 0.f };
    m_command_cache.push(m_vk, frame.command_buffer, m_water_layout, VK_SHADER_STAGE_FRAGMENT_BIT, sizeof(mvp), sizeof(params), params);
    rhi_commands::indexed(m_vk.cmd_draw_indexed, frame.command_buffer, index_count, 1, 0, 0, 0);
    ++m_draw_calls;
    m_triangles += index_count / 3;
    return true;
}

bool DeferredPass::record_water(const FrameRecordingContext& frame, VkBuffer vertices, IndexBufferBinding indices, uint32_t index_count, const float (&mvp)[16],
    VkDescriptorSet material, uint32_t first_index, float time, float opacity, int32_t vertex_base) const
{
    m_command_cache.invalidate();
    if (!m_water_pipeline ||
        !lighting_compatible(frame) ||
        !frame.command_buffer ||
        frame.image_index >= m_water_sets.size() ||
        !m_water_sets[frame.image_index] ||
        !vertices ||
        !indices ||
        !index_count ||
        !material ||
        !frame.extent.width ||
        !frame.extent.height)
        return false;
    const bool reflect_environment = opacity >= 0.f && m_forward_weather && m_water_environment_pipeline;
    rhi_commands::pipeline(m_vk.cmd_bind_pipeline, frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
        reflect_environment ? m_water_environment_pipeline : m_water_pipeline, m_vk.deferred_pipelines.get());
    viewport_scissor(frame, m_vk);
    const VkDeviceSize offset = 0;
    rhi_commands::vertices(m_vk.cmd_bind_vertex_buffers, frame.command_buffer, 0, 1, &vertices, &offset);
    rhi_commands::indices(m_vk.cmd_bind_index_buffer, frame.command_buffer, indices.buffer, 0, indices.type);
    require_material(material);
    const VkDescriptorSet sets[]{ material, m_water_sets[frame.image_index] };
    rhi_commands::sets(m_vk.cmd_bind_descriptor_sets, frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, m_water_layout, 0, 2, sets, 0, nullptr);
    m_command_cache.push(m_vk, frame.command_buffer, m_water_layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(mvp), mvp);
    if (reflect_environment)
        rhi_commands::sets(m_vk.cmd_bind_descriptor_sets, frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, m_water_layout, 2, 1, &m_forward_weather, 0,
            nullptr);
    const bool has_normal_map = (static_cast<uint32_t>(material_surface(material).external_normal) & SURFACE_MAP_EXTERNAL_NORMAL) != 0;
    const float params[]{ time, 1.f / frame.extent.width, 1.f / frame.extent.height, opacity, has_normal_map ? 1.f : 0.f, float(g_soft_water) };
    m_command_cache.push(m_vk, frame.command_buffer, m_water_layout, VK_SHADER_STAGE_FRAGMENT_BIT, sizeof(mvp), sizeof(params), params);
    using SampledPass = FrameRecordingContext::SampledPass;
    const auto surface_pass = opacity < 0.f ? SampledPass::RefractiveGlass : SampledPass::WaterSurface;
    frame.mark_checkpoint(surface_pass, 0);
    rhi_commands::indexed(m_vk.cmd_draw_indexed, frame.command_buffer, index_count, 1, first_index, vertex_base, 0);
    frame.note_fsr_source(opacity < 0.f ? FsrMaskSource::Glass : FsrMaskSource::Water);
    if (frame.fsr_mask_sources && frame.fsr_mask_sources->capturing())
    {
        FsrMaskDraw draw(mvp, material);
        draw.vertices = vertices;
        draw.indices = indices.buffer;
        draw.index_type = indices.type;
        draw.first = first_index;
        draw.count = index_count;
        draw.base = vertex_base;
        draw.auxiliary = m_water_sets[frame.image_index];
        draw.constants[16] = opacity;
        draw.constants[17] = reflect_environment ? 1.f : 0.f;
        draw.constants[18] = float(g_soft_water);
        frame.fsr_mask_sources->surface(draw);
    }
    frame.mark_checkpoint(surface_pass, 1);
    ++m_draw_calls;
    m_triangles += index_count / 3;
    return true;
}

void DeferredPass::destroy()
{
    m_opaque_policy = {};
    release_hud_shadow();
    m_uploads = nullptr;
    release_input_lighting();
    release_forward_points();
    release_level_bindless();
    invalidate_game_pipeline_refs();
    m_command_cache.invalidate();
    m_game_pipeline_request = {};
    release_forward_sets();
    release_water_sets();
    abort_game_pipeline_reload();
    release_all_material_descriptor_sets();
    if (m_device && m_vk.destroy_pipeline)
    {
        for (auto& [name, pipeline] : m_game_pipelines)
            destroy_game_pipeline(pipeline);
        if (m_geometry)
            rhi_commands::destroyPipeline(m_vk, m_device, m_geometry);
        if (m_alpha_test)
            rhi_commands::destroyPipeline(m_vk, m_device, m_alpha_test);
        if (m_transparent)
            rhi_commands::destroyPipeline(m_vk, m_device, m_transparent);
        if (m_hud)
            rhi_commands::destroyPipeline(m_vk, m_device, m_hud);
        if (m_lighting)
            rhi_commands::destroyPipeline(m_vk, m_device, m_lighting);
        if (m_weather_pipeline)
            rhi_commands::destroyPipeline(m_vk, m_device, m_weather_pipeline);
        if (m_sunless_weather_pipeline)
            rhi_commands::destroyPipeline(m_vk, m_device, m_sunless_weather_pipeline);
        if (m_multisampled_lighting)
            rhi_commands::destroyPipeline(m_vk, m_device, m_multisampled_lighting);
        if (m_multisampled_weather_pipeline)
            rhi_commands::destroyPipeline(m_vk, m_device, m_multisampled_weather_pipeline);
        if (m_multisampled_local_light_pipeline)
            rhi_commands::destroyPipeline(m_vk, m_device, m_multisampled_local_light_pipeline);
        for (const auto* shadows : { &m_shadow_pipelines, &m_auxiliary_shadow_pipelines })
            for (VkPipeline pipeline : { shadows->opaque, shadows->cutout, shadows->wind_opaque, shadows->wind_cutout, shadows->detail_cutout,
                     shadows->skin_opaque, shadows->skin_cutout })
                if (pipeline)
                    rhi_commands::destroyPipeline(m_vk, m_device, pipeline);
        if (m_local_light_pipeline)
            rhi_commands::destroyPipeline(m_vk, m_device, m_local_light_pipeline);
        for (const auto pipeline : { m_color_lighting.combine, m_color_lighting.weather, m_color_lighting.sunless_weather, m_color_lighting.local_light })
            if (pipeline)
                rhi_commands::destroyPipeline(m_vk, m_device, pipeline);
        if (m_water_pipeline)
            rhi_commands::destroyPipeline(m_vk, m_device, m_water_pipeline);
        if (m_water_environment_pipeline)
            rhi_commands::destroyPipeline(m_vk, m_device, m_water_environment_pipeline);
        if (m_distortion_composite)
            rhi_commands::destroyPipeline(m_vk, m_device, m_distortion_composite);
        if (m_distortion_pipeline)
            rhi_commands::destroyPipeline(m_vk, m_device, m_distortion_pipeline);
        if (m_volume_pipeline)
            rhi_commands::destroyPipeline(m_vk, m_device, m_volume_pipeline);
        if (m_rain_pipeline)
            rhi_commands::destroyPipeline(m_vk, m_device, m_rain_pipeline);
    }
    m_game_pipelines.clear();
    m_surface_parameters.clear();
    m_material_image_shapes.clear();
    m_material_image_descriptors.clear();
    m_level_material_revisions.clear();
    m_material_descriptor_variants.clear();
    m_weather_image_descriptors.clear();
    m_weather_image_shapes.clear();
    m_weather_descriptor_variants.clear();
    if (m_device && m_vk.destroy_pipeline_layout)
    {
        if (m_geometry_layout)
            rhi_commands::destroyLayout(m_vk, m_device, m_geometry_layout);
        if (m_skinned_layout)
            rhi_commands::destroyLayout(m_vk, m_device, m_skinned_layout);
        if (m_light_layout)
            rhi_commands::destroyLayout(m_vk, m_device, m_light_layout);
        if (m_weather_layout)
            rhi_commands::destroyLayout(m_vk, m_device, m_weather_layout);
        if (m_forward_volume_layout)
            rhi_commands::destroyLayout(m_vk, m_device, m_forward_volume_layout);
        if (m_local_light_layout)
            rhi_commands::destroyLayout(m_vk, m_device, m_local_light_layout);
        if (m_water_layout)
            rhi_commands::destroyLayout(m_vk, m_device, m_water_layout);
    }
    m_material_pools.destroy(m_device, m_vk);
    if (m_device && m_vk.destroy_descriptor_pool && m_pool)
        m_vk.destroy_descriptor_pool(m_device, m_pool, nullptr);
    if (m_device && m_vk.destroy_descriptor_set_layout)
    {
        if (particle_gbuffer_layout())
            rhi_commands::destroySetLayout(m_vk, m_device, particle_gbuffer_layout());
        if (m_material_layout)
            rhi_commands::destroySetLayout(m_vk, m_device, m_material_layout);
        if (m_storage_layout)
            rhi_commands::destroySetLayout(m_vk, m_device, m_storage_layout);
        if (m_gbuffer_layout)
            rhi_commands::destroySetLayout(m_vk, m_device, m_gbuffer_layout);
        if (m_direct_set_layout)
            rhi_commands::destroySetLayout(m_vk, m_device, m_direct_set_layout);
        if (m_weather_set_layout)
            rhi_commands::destroySetLayout(m_vk, m_device, m_weather_set_layout);
        if (m_local_set_layout)
            rhi_commands::destroySetLayout(m_vk, m_device, m_local_set_layout);
        if (m_water_set_layout)
            rhi_commands::destroySetLayout(m_vk, m_device, m_water_set_layout);
        if (m_forward_layout)
            rhi_commands::destroySetLayout(m_vk, m_device, m_forward_layout);
    }
    m_device = VK_NULL_HANDLE;
    m_geometry_pass = m_light_pass = m_shadow_pass = m_local_shadow_pass = m_local_shadow_graph_pass = m_local_shadow_cache_pass = m_vsm_shadow_pass = m_overlay_pass =
        VK_NULL_HANDLE;
    m_vsm_dynamic_shadow_pass = VK_NULL_HANDLE;
    m_rain_shadow_pass = VK_NULL_HANDLE;
    m_geometry = m_alpha_test = m_transparent = m_hud = m_lighting = m_weather_pipeline = VK_NULL_HANDLE;
    m_sunless_weather_pipeline = VK_NULL_HANDLE;
    m_multisampled_lighting = m_multisampled_weather_pipeline = m_multisampled_local_light_pipeline = VK_NULL_HANDLE;
    m_shadow_pipelines = {};
    m_auxiliary_shadow_pipelines = {};
    m_local_light_pipeline = VK_NULL_HANDLE;
    m_color_lighting = {};
    m_water_pipeline = m_water_environment_pipeline = VK_NULL_HANDLE;
    m_distortion_pipeline = m_distortion_composite = VK_NULL_HANDLE;
    m_volume_pipeline = m_rain_pipeline = VK_NULL_HANDLE;
    m_geometry_layout = m_skinned_layout = m_light_layout = m_weather_layout = VK_NULL_HANDLE;
    m_forward_volume_layout = VK_NULL_HANDLE;
    m_local_light_layout = VK_NULL_HANDLE;
    m_water_layout = VK_NULL_HANDLE;
    m_particle_gbuffer = {};
    m_material_layout = m_storage_layout = m_gbuffer_layout = m_weather_set_layout = m_direct_set_layout = VK_NULL_HANDLE;
    m_local_set_layout = VK_NULL_HANDLE;
    m_water_set_layout = VK_NULL_HANDLE;
    m_forward_layout = VK_NULL_HANDLE;
    m_pool = VK_NULL_HANDLE;
    m_multisampled_gbuffer_sets.clear();
    m_gbuffer_msaa_pairs.clear();
    m_vk = {};
}
} // namespace xray::render::vulkan
