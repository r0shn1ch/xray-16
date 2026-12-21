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
            (limits.maxStorageBufferRange < TrailState::MaxPoints * sizeof(TrailControlPoint) ||
                limits.minStorageBufferOffsetAlignment > (UINT64_MAX - TrailState::MaxPoints * sizeof(TrailControlPoint)) / MaxTrailGroups)))
    {
        error = "device limits do not support smoke trail drawing";
        return false;
    }
#define SMOKE_PROC(type, name) reinterpret_cast<type>(get(device, name))
    bind_pipeline_ = SMOKE_PROC(PFN_vkCmdBindPipeline, "vkCmdBindPipeline");
    bind_sets_ = SMOKE_PROC(PFN_vkCmdBindDescriptorSets, "vkCmdBindDescriptorSets");
    viewport_ = SMOKE_PROC(PFN_vkCmdSetViewport, "vkCmdSetViewport");
    scissor_ = SMOKE_PROC(PFN_vkCmdSetScissor, "vkCmdSetScissor");
    push_ = SMOKE_PROC(PFN_vkCmdPushConstants, "vkCmdPushConstants");
    draw_ = SMOKE_PROC(PFN_vkCmdDrawIndirect, "vkCmdDrawIndirect");
    draw_direct_ = SMOKE_PROC(PFN_vkCmdDraw, "vkCmdDraw");
    ShaderModuleDispatch shaders{ SMOKE_PROC(PFN_vkCreateShaderModule, "vkCreateShaderModule"), SMOKE_PROC(PFN_vkDestroyShaderModule, "vkDestroyShaderModule") };
#undef SMOKE_PROC
    if (!scene_api.create_pipeline_layout ||
        !scene_api.create_graphics_pipelines ||
        !scene_api.destroy_pipeline_layout ||
        !scene_api.destroy_pipeline ||
        !bind_pipeline_ ||
        !bind_sets_ ||
        !viewport_ ||
        !scissor_ ||
        !push_ ||
        !draw_ ||
        !draw_direct_ ||
        !shaders.create ||
        !shaders.destroy)
    {
        error = "smoke trail graphics procedures unavailable";
        destroy();
        return false;
    }
    device_ = device;
    render_pass_ = render_pass;
    trail_mode_ = trail_mode;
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
    const uint32_t set_count = frames * (trail_mode ? MaxTrailGroups : 1);
    if (!sets_.initialize(rhi_commands::deferredDevice(scene_api), device, get, si, set_count, 0))
    {
        error = "smoke trail descriptors failed";
        destroy();
        return false;
    }
    const auto set_layout = sets_.pipelineLayoutBinding();
    const VkPushConstantRange push_range{ VK_SHADER_STAGE_VERTEX_BIT, 0, 64 };
    VkPipelineLayoutCreateInfo li{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
    li.setLayoutCount = 1;
    li.pSetLayouts = &set_layout;
    li.pushConstantRangeCount = 1;
    li.pPushConstantRanges = &push_range;
    api_ = scene_api;
    if (rhi_commands::createLayout(api_, device, li, &layout_, sets_.ownedLayout()) != VK_SUCCESS)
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
    ci.layout = layout_;
    ci.renderPass = render_pass;
    if (rhi_commands::createDeferred(api_, device, ci, pipeline_) != VK_SUCCESS)
    {
        error = "smoke trail graphics pipeline failed";
        destroy();
        return false;
    }
    for (uint32_t i = 0; i < frames; ++i)
    {
        auto uniform = xr_make_unique<GpuParticleUniforms>();
        if (!uniform->initialize(device, limits, memory, dispatch, trail_mode ? MaxTrailGroups : 1, error))
        {
            destroy();
            return false;
        }
        uniforms_.push_back(std::move(uniform));
        if (trail_mode)
        {
            trail_alignment_ = std::max<VkDeviceSize>(limits.minStorageBufferOffsetAlignment, 1);
            const VkDeviceSize capacity = TrailState::MaxPoints * sizeof(TrailControlPoint) + MaxTrailGroups * trail_alignment_;
            auto buffer = xr_make_unique<BufferResource>();
            if (!buffer->initialize(device, capacity, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, memory, dispatch, error))
            {
                destroy();
                return false;
            }
            trail_buffers_.push_back(std::move(buffer));
        }
    }
    error.clear();
    return true;
}

bool SmokeTrailDrawPass::record(const FrameRecordingContext& frame, const SmokeTrailCompute& smoke, VkImageView noise, VkSampler sampler,
    const SmokeTrailDrawParams& params, const float* mvp, xr_string& error)
{
    if (trail_mode_ ||
        !pipeline_ ||
        !frame.command_buffer ||
        frame.render_pass != render_pass_ ||
        frame.frame_index >= sets_.size() ||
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
    auto& uniform = *uniforms_[frame.frame_index];
    uniform.reset();
    VkDescriptorBufferInfo infos[3]{
        { smoke.get(SmokeTrailCompute::ControlPoints).handle(), 0, smoke.get(SmokeTrailCompute::ControlPoints).size() },
        { smoke.get(SmokeTrailCompute::State).handle(), 0, smoke.get(SmokeTrailCompute::State).size() },
        {}
    };
    if (!infos[0].buffer || !infos[1].buffer || !uniform.append(&params, sizeof(params), infos[2], error))
        return false;
    VkDescriptorImageInfo image{ sampler, noise, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    const auto binding = sets_.update(frame.frame_index, infos, &image);
    rhi_commands::pipeline(bind_pipeline_, frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_, api_.deferred_pipelines.get());
    VkViewport viewport{ float(frame.viewport_offset.x), float(frame.viewport_offset.y), float(frame.extent.width), float(frame.extent.height), 0.f, 1.f };
    VkRect2D scissor{ frame.viewport_offset, frame.extent };
    rhi_commands::rasterRegion(viewport_, scissor_, frame.command_buffer, &viewport, &scissor);
    rhi_commands::sets(bind_sets_, frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, layout_, 0, 1, &binding.set, 0, nullptr, &binding.owner);
    rhi_commands::constantRange(push_, frame.command_buffer, layout_, VK_SHADER_STAGE_VERTEX_BIT, 0, 64, mvp);
    rhi_commands::indirect(draw_, frame.command_buffer, smoke.get(SmokeTrailCompute::DrawArguments).handle(), 0, 1, sizeof(VkDrawIndirectCommand));
    error.clear();
    return true;
}

bool SmokeTrailDrawPass::record_trail(const FrameRecordingContext& frame, const xr_vector<TrailState::Group>& groups, const SmokeTrailDrawParams& params,
    const float* mvp, VkImageView texture, VkSampler sampler, xr_string& error)
{
    if (!trail_mode_ ||
        !pipeline_ ||
        !frame.command_buffer ||
        frame.render_pass != render_pass_ ||
        frame.frame_index >= uniforms_.size() ||
        frame.frame_index >= trail_buffers_.size() ||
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
        if (point_count > TrailState::MaxPoints || draws > MaxTrailGroups)
        {
            error = "trail point or group capacity exceeded";
            return false;
        }
    }
    auto& uniform = *uniforms_[frame.frame_index];
    uniform.reset();
    auto& buffer = *trail_buffers_[frame.frame_index];
    VkDeviceSize offset = 0;
    uint32_t draw_index = 0;
    VkViewport viewport{ float(frame.viewport_offset.x), float(frame.viewport_offset.y), float(frame.extent.width), float(frame.extent.height), 0.f, 1.f };
    VkRect2D scissor{ frame.viewport_offset, frame.extent };
    rhi_commands::pipeline(bind_pipeline_, frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_, api_.deferred_pipelines.get());
    rhi_commands::rasterRegion(viewport_, scissor_, frame.command_buffer, &viewport, &scissor);
    rhi_commands::constantRange(push_, frame.command_buffer, layout_, VK_SHADER_STAGE_VERTEX_BIT, 0, 64, mvp);
    for (const auto& group : groups)
    {
        if (group.points.size() < 2)
            continue;
        const VkDeviceSize size = group.points.size() * sizeof(TrailControlPoint);
        offset = ((offset + trail_alignment_ - 1) / trail_alignment_) * trail_alignment_;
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
        const auto slot = frame.frame_index * MaxTrailGroups + draw_index++;
        VkDescriptorImageInfo image{ sampler, texture, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
        const auto binding = sets_.update(slot, infos, &image);
        rhi_commands::sets(bind_sets_, frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, layout_, 0, 1, &binding.set, 0, nullptr, &binding.owner);
        rhi_commands::draw(draw_direct_, frame.command_buffer, (constants.point_count - 1) * constants.subdivisions * 6, 1, 0, 0);
        offset += size;
    }
    error.clear();
    return true;
}

void SmokeTrailDrawPass::destroy()
{
    uniforms_.clear();
    trail_buffers_.clear();
    if (device_ && pipeline_)
        rhi_commands::destroyPipeline(api_, device_, pipeline_);
    if (device_ && layout_)
        rhi_commands::destroyLayout(api_, device_, layout_);
    api_ = {};
    device_ = VK_NULL_HANDLE;
    render_pass_ = VK_NULL_HANDLE;
    pipeline_ = VK_NULL_HANDLE;
    layout_ = VK_NULL_HANDLE;
    sets_.clear();
    trail_mode_ = false;
    trail_alignment_ = 0;
}
} // namespace xray::render::vulkan
