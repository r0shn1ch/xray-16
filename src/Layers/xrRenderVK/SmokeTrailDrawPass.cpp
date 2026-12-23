#include "xrEngine/stdafx.h"
#include "xrCommon/xr_string.h"
#include "NvrhiCommands.h"
#include "NvrhiDeferred.h"
#include "SmokeTrailDrawPass.h"
#include "ShaderModule.h"
#include "xrCommon/xr_vector.h"
#include "xrCommon/xr_smart_pointers.h"

namespace xray::render::vulkan
{
bool SmokeTrailDrawPass::initialize(VkDevice device, PFN_vkGetDeviceProcAddr get, const VkPhysicalDeviceLimits& limits,
    const VkPhysicalDeviceMemoryProperties& memory, const BufferResourceDispatch& dispatch, VkRenderPass render_pass, const ScenePassDispatch& scene_api,
    uint32_t frames, const GpuParticleCompute::Source& source, xr_string& error, bool trail_mode, VkSampleCountFlagBits scene_samples)
{
    destroy();
    const uint32_t sample_count = static_cast<uint32_t>(scene_samples);
    if (!device ||
        !get ||
        !render_pass ||
        !source ||
        !frames ||
        frames > 5 ||
        !sample_count ||
        (sample_count & (sample_count - 1)) ||
        sample_count > 64 ||
        limits.maxPushConstantsSize < 64 ||
        limits.maxPerStageDescriptorStorageBuffers < (trail_mode ? 1u : 2u) ||
        limits.maxPerStageDescriptorSampledImages < 1 ||
        limits.maxPerStageDescriptorSamplers < 1 ||
        limits.maxPerStageDescriptorUniformBuffers < 1 ||
        limits.maxPerStageResources < (trail_mode ? 2u : 4u) ||
        (trail_mode &&
            (limits.maxStorageBufferRange < TrailState::MAX_POINTS * sizeof(TrailControlPoint) ||
                limits.minStorageBufferOffsetAlignment > (UINT64_MAX - TrailState::MAX_POINTS * sizeof(TrailControlPoint)) / MAX_TRAIL_GROUPS)))
    {
        error = "device limits do not support smoke trail drawing";
        return false;
    }
#define SMOKE_PROC(type, name) reinterpret_cast<type>(get(device, name))
    m_bind_pipeline = SMOKE_PROC(PFN_vkCmdBindPipeline, "vkCmdBindPipeline");
    m_bind_sets = SMOKE_PROC(PFN_vkCmdBindDescriptorSets, "vkCmdBindDescriptorSets");
    m_viewport = SMOKE_PROC(PFN_vkCmdSetViewport, "vkCmdSetViewport");
    m_scissor = SMOKE_PROC(PFN_vkCmdSetScissor, "vkCmdSetScissor");
    m_push = SMOKE_PROC(PFN_vkCmdPushConstants, "vkCmdPushConstants");
    m_draw = SMOKE_PROC(PFN_vkCmdDrawIndirect, "vkCmdDrawIndirect");
    m_draw_direct = SMOKE_PROC(PFN_vkCmdDraw, "vkCmdDraw");
    ShaderModuleDispatch shaders{ SMOKE_PROC(PFN_vkCreateShaderModule, "vkCreateShaderModule"), SMOKE_PROC(PFN_vkDestroyShaderModule, "vkDestroyShaderModule") };
#undef SMOKE_PROC
    if (!scene_api.create_pipeline_layout ||
        !scene_api.create_graphics_pipelines ||
        !scene_api.destroy_pipeline_layout ||
        !scene_api.destroy_pipeline ||
        !m_bind_pipeline ||
        !m_bind_sets ||
        !m_viewport ||
        !m_scissor ||
        !m_push ||
        !m_draw ||
        !m_draw_direct ||
        !shaders.create ||
        !shaders.destroy)
    {
        error = "smoke trail graphics procedures unavailable";
        destroy();
        return false;
    }
    m_device = device;
    m_render_pass = render_pass;
    m_trail_mode = trail_mode;
    VkDescriptorSetLayoutBinding bindings[4]{};
    bindings[0] = { 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr };
    bindings[1] = { 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr };
    bindings[2] = { 2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr };
    bindings[3] = { 3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr };
    if (trail_mode)
    {
        bindings[1] = { 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr };
        bindings[2] = { 2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr };
    }
    VkDescriptorSetLayoutCreateInfo si{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    si.bindingCount = trail_mode ? 3 : 4;
    si.pBindings = bindings;
    const uint32_t set_count = frames * (trail_mode ? MAX_TRAIL_GROUPS : 1);
    if (!m_sets.initialize(rhi_commands::deferredDevice(scene_api), device, get, si, set_count, 0))
    {
        error = "smoke trail descriptors failed";
        destroy();
        return false;
    }
    const auto set_layout = m_sets.pipelineLayoutBinding();
    const VkPushConstantRange push_range{ VK_SHADER_STAGE_VERTEX_BIT, 0, 64 };
    VkPipelineLayoutCreateInfo li{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
    li.setLayoutCount = 1;
    li.pSetLayouts = &set_layout;
    li.pushConstantRangeCount = 1;
    li.pPushConstantRanges = &push_range;
    m_api = scene_api;
    if (rhi_commands::createLayout(m_api, device, li, &m_layout, m_sets.ownedLayout()) != VK_SUCCESS)
    {
        error = "smoke trail pipeline layout failed";
        destroy();
        return false;
    }
    pcstr names[]{ trail_mode ? "vk/trail.vs.spv" : "vk/smoke_trail.vs.spv", trail_mode ? "vk/trail.ps.spv" : "vk/smoke_trail.ps.spv" };
    ShaderModule modules[2];
    for (uint32_t i = 0; i < 2; ++i)
    {
        xr_vector<uint8_t> bytes;
        if (!source(names[i], bytes, error) ||
            !has_spirv_entry(bytes.data(), bytes.size(), i ? 4 : 0, "main") ||
            !modules[i].initialize_bytes(device, shaders, bytes.data(), bytes.size(), error))
        {
            if (error.empty())
                error = "invalid smoke trail graphics shader";
            destroy();
            return false;
        }
    }
    VkPipelineShaderStageCreateInfo stages[2]{};
    for (auto& stage : stages)
    {
        stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stage.pName = "main";
    }
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = modules[0].handle();
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = modules[1].handle();
    VkPipelineVertexInputStateCreateInfo vi{ VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
    VkPipelineInputAssemblyStateCreateInfo ia{ VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO };
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo vs{ VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO };
    vs.viewportCount = vs.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo rs{ VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO };
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rs.lineWidth = 1.f;
    VkPipelineMultisampleStateCreateInfo ms{ VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO };
    ms.rasterizationSamples = scene_samples;
    VkPipelineDepthStencilStateCreateInfo ds{ VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO };
    ds.depthTestEnable = VK_TRUE;
    ds.depthWriteEnable = VK_FALSE;
    ds.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
    VkPipelineColorBlendAttachmentState attachment{};
    attachment.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    attachment.blendEnable = VK_TRUE;
    attachment.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
    attachment.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    attachment.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    attachment.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    attachment.colorBlendOp = attachment.alphaBlendOp = VK_BLEND_OP_ADD;
    VkPipelineColorBlendStateCreateInfo bs{ VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO };
    bs.attachmentCount = 1;
    bs.pAttachments = &attachment;
    const VkDynamicState states[]{ VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
    VkPipelineDynamicStateCreateInfo dy{ VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO };
    dy.dynamicStateCount = 2;
    dy.pDynamicStates = states;
    VkGraphicsPipelineCreateInfo ci{ VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO };
    ci.stageCount = 2;
    ci.pStages = stages;
    ci.pVertexInputState = &vi;
    ci.pInputAssemblyState = &ia;
    ci.pViewportState = &vs;
    ci.pRasterizationState = &rs;
    ci.pMultisampleState = &ms;
    ci.pDepthStencilState = &ds;
    ci.pColorBlendState = &bs;
    ci.pDynamicState = &dy;
    ci.layout = m_layout;
    ci.renderPass = render_pass;
    if (rhi_commands::createDeferred(m_api, device, ci, m_pipeline) != VK_SUCCESS)
    {
        error = "smoke trail graphics pipeline failed";
        destroy();
        return false;
    }
    for (uint32_t i = 0; i < frames; ++i)
    {
        auto uniform = xr_make_unique<GpuParticleUniforms>();
        if (!uniform->initialize(device, limits, memory, dispatch, trail_mode ? MAX_TRAIL_GROUPS : 1, error))
        {
            destroy();
            return false;
        }
        m_uniforms.push_back(std::move(uniform));
        if (trail_mode)
        {
            m_trail_alignment = std::max<VkDeviceSize>(limits.minStorageBufferOffsetAlignment, 1);
            const VkDeviceSize capacity = TrailState::MAX_POINTS * sizeof(TrailControlPoint) + MAX_TRAIL_GROUPS * m_trail_alignment;
            auto buffer = xr_make_unique<BufferResource>();
            if (!buffer->initialize(device, capacity, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, memory, dispatch, error))
            {
                destroy();
                return false;
            }
            m_trail_buffers.push_back(std::move(buffer));
        }
    }
    error.clear();
    return true;
}

bool SmokeTrailDrawPass::record(const FrameRecordingContext& frame, const SmokeTrailCompute& smoke, VkImageView noise, VkSampler sampler,
    const SmokeTrailDrawParams& params, const float* mvp, xr_string& error)
{
    if (m_trail_mode ||
        !m_pipeline ||
        !frame.command_buffer ||
        frame.render_pass != m_render_pass ||
        frame.frame_index >= m_sets.size() ||
        !frame.extent.width ||
        !frame.extent.height ||
        !noise ||
        !sampler ||
        !mvp ||
        !params.use_gpu_state ||
        !smoke.get(SmokeTrailCompute::DrawArguments).handle())
    {
        error = "invalid smoke trail draw";
        return false;
    }
    auto& uniform = *m_uniforms[frame.frame_index];
    uniform.reset();
    VkDescriptorBufferInfo infos[3]{
        { smoke.get(SmokeTrailCompute::ControlPoints).handle(), 0, smoke.get(SmokeTrailCompute::ControlPoints).size() },
        { smoke.get(SmokeTrailCompute::State).handle(), 0, smoke.get(SmokeTrailCompute::State).size() },
        {}
    };
    if (!infos[0].buffer || !infos[1].buffer || !uniform.append(&params, sizeof(params), infos[2], error))
        return false;
    VkDescriptorImageInfo image{ sampler, noise, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    const auto binding = m_sets.update(frame.frame_index, infos, &image);
    rhi_commands::pipeline(m_bind_pipeline, frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, m_pipeline, m_api.deferred_pipelines.get());
    VkViewport viewport{ float(frame.viewport_offset.x), float(frame.viewport_offset.y), float(frame.extent.width), float(frame.extent.height), 0.f, 1.f };
    VkRect2D scissor{ frame.viewport_offset, frame.extent };
    rhi_commands::rasterRegion(m_viewport, m_scissor, frame.command_buffer, &viewport, &scissor);
    rhi_commands::sets(m_bind_sets, frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, m_layout, 0, 1, &binding.set, 0, nullptr, &binding.owner);
    rhi_commands::constantRange(m_push, frame.command_buffer, m_layout, VK_SHADER_STAGE_VERTEX_BIT, 0, 64, mvp);
    rhi_commands::indirect(m_draw, frame.command_buffer, smoke.get(SmokeTrailCompute::DrawArguments).handle(), 0, 1, sizeof(VkDrawIndirectCommand));
    error.clear();
    return true;
}

bool SmokeTrailDrawPass::record_trail(const FrameRecordingContext& frame, const xr_vector<TrailState::Group>& groups, const SmokeTrailDrawParams& params,
    const float* mvp, VkImageView texture, VkSampler sampler, xr_string& error)
{
    if (!m_trail_mode ||
        !m_pipeline ||
        !frame.command_buffer ||
        frame.render_pass != m_render_pass ||
        frame.frame_index >= m_uniforms.size() ||
        frame.frame_index >= m_trail_buffers.size() ||
        !mvp ||
        !texture ||
        !sampler ||
        !frame.extent.width ||
        !frame.extent.height ||
        !params.subdivisions ||
        params.subdivisions > 256 ||
        params.smoothing > 1 ||
        params.edge_policy > 1 ||
        params.uv_policy > 2)
    {
        error = "invalid trail draw";
        return false;
    }
    size_t point_count = 0, draws = 0;
    for (const auto& group : groups)
    {
        point_count += group.points.size();
        if (group.points.size() >= 2)
            ++draws;
        if (point_count > TrailState::MAX_POINTS || draws > MAX_TRAIL_GROUPS)
        {
            error = "trail point or group capacity exceeded";
            return false;
        }
    }
    auto& uniform = *m_uniforms[frame.frame_index];
    uniform.reset();
    auto& buffer = *m_trail_buffers[frame.frame_index];
    VkDeviceSize offset = 0;
    uint32_t draw_index = 0;
    VkViewport viewport{ float(frame.viewport_offset.x), float(frame.viewport_offset.y), float(frame.extent.width), float(frame.extent.height), 0.f, 1.f };
    VkRect2D scissor{ frame.viewport_offset, frame.extent };
    rhi_commands::pipeline(m_bind_pipeline, frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, m_pipeline, m_api.deferred_pipelines.get());
    rhi_commands::rasterRegion(m_viewport, m_scissor, frame.command_buffer, &viewport, &scissor);
    rhi_commands::constantRange(m_push, frame.command_buffer, m_layout, VK_SHADER_STAGE_VERTEX_BIT, 0, 64, mvp);
    for (const auto& group : groups)
    {
        if (group.points.size() < 2)
            continue;
        const VkDeviceSize size = group.points.size() * sizeof(TrailControlPoint);
        offset = ((offset + m_trail_alignment - 1) / m_trail_alignment) * m_trail_alignment;
        if (offset > buffer.size() || size > buffer.size() - offset || !buffer.write(offset, group.points.data(), size, error))
        {
            if (error.empty())
                error = "trail upload buffer exhausted";
            return false;
        }
        SmokeTrailDrawParams constants = params;
        constants.point_count = static_cast<uint32_t>(group.points.size());
        constants.material_id = group.color;
        constants.total_distance = group.points.back().distance;
        constants.use_gpu_state = 0;
        VkDescriptorBufferInfo infos[2]{
            { buffer.handle(), offset, size },
            {}
        };
        if (!uniform.append(&constants, sizeof(constants), infos[1], error))
            return false;
        const auto slot = frame.frame_index * MAX_TRAIL_GROUPS + draw_index++;
        VkDescriptorImageInfo image{ sampler, texture, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
        const auto binding = m_sets.update(slot, infos, &image);
        rhi_commands::sets(m_bind_sets, frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, m_layout, 0, 1, &binding.set, 0, nullptr, &binding.owner);
        rhi_commands::draw(m_draw_direct, frame.command_buffer, (constants.point_count - 1) * constants.subdivisions * 6, 1, 0, 0);
        offset += size;
    }
    error.clear();
    return true;
}

void SmokeTrailDrawPass::destroy()
{
    m_uniforms.clear();
    m_trail_buffers.clear();
    if (m_device && m_pipeline)
        rhi_commands::destroyPipeline(m_api, m_device, m_pipeline);
    if (m_device && m_layout)
        rhi_commands::destroyLayout(m_api, m_device, m_layout);
    m_api = {};
    m_device = VK_NULL_HANDLE;
    m_render_pass = VK_NULL_HANDLE;
    m_pipeline = VK_NULL_HANDLE;
    m_layout = VK_NULL_HANDLE;
    m_sets.clear();
    m_trail_mode = false;
    m_trail_alignment = 0;
}
} // namespace xray::render::vulkan
