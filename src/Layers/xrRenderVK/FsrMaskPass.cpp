#include "FsrMaskPass.h"
#include "xrCommon/xr_string.h"
#include "NvrhiCommands.h"
#include "NvrhiDeferred.h"
#include "FsrMaskCapabilities.h"
#include "LevelModels.h"
#include "ObjectVelocityShaders.h"
#include "ShaderModule.h"
#include "xrCommon/xr_vector.h"
#include "xrCommon/xr_smart_pointers.h"

namespace xray::render::vulkan
{
#define MASK_PROC(name) reinterpret_cast<PFN_vk##name>(m_get(m_device, "vk" #name))

void FsrMaskPass::destroy()
{
    if (!m_device)
        return;
    for (const auto& target : m_targets)
    {
        if (target.framebuffer)
            m_owners.destroyFramebuffer(MASK_PROC(DestroyFramebuffer), m_device, target.framebuffer);
        if (target.view)
            MASK_PROC(DestroyImageView)(m_device, target.view, nullptr);
        if (target.image)
            m_pool->release(target.image);
    }
    m_targets.clear();
    if (m_indirect)
        rhi_commands::destroyPipeline(m_geometry, m_device, m_indirect);
    if (m_sprite)
        rhi_commands::destroyPipeline(m_geometry, m_device, m_sprite);
    if (m_layout)
        rhi_commands::destroyLayout(m_geometry, m_device, m_layout);
    if (m_pass)
        m_owners.destroy(MASK_PROC(DestroyRenderPass), m_device, m_pass);
    m_indirect = m_sprite = {};
    m_layout = {};
    m_pass = {};
    m_device = {};
    m_pool = nullptr;
    m_owners = {};
    m_geometry = {};
}

bool FsrMaskPass::initialize(VkDevice device, PFN_vkGetDeviceProcAddr get, VkExtent2D extent, FrameImagePool& pool, const FrameImageSharing& sharing,
    VkFormat depth_format, const xr_vector<VkImageView>& depth, VkDescriptorSetLayout material, VkPipelineCache cache, xr_string& error,
    VkDescriptorSetLayout particles, VkShaderModule particle_vertex, VkDescriptorSetLayout water, xr_shared_ptr<rhi_commands::DeferredPipelines> pipelines)
{
    destroy();
    m_composition = water != VK_NULL_HANDLE;
    if ((m_composition && particles) ||
        !device ||
        !get ||
        !extent.width ||
        !extent.height ||
        !pool.initialized() ||
        !material ||
        depth.empty() ||
        !depth_format ||
        !!particles != !!particle_vertex ||
        std::any_of(depth.begin(), depth.end(),
            [](VkImageView view)
            {
                return !view;
            }))
    {
        error = "invalid FSR mask targets";
        return false;
    }
    m_device = device;
    m_get = get;
    m_extent = extent;
    m_pool = &pool;
    m_owners.initialize(pool.nvrhi_device());
    const auto fail = [&](pcstr reason)
    {
        error = reason;
        destroy();
        return false;
    };
    m_geometry.pipeline_cache = cache;
    m_geometry.scene_color = VK_FORMAT_R8_UNORM;
    m_geometry.scene_depth = m_composition ? VK_FORMAT_UNDEFINED : depth_format;
    m_geometry.deferred_pipelines = std::move(pipelines);
    m_geometry.create_pipeline_layout = MASK_PROC(CreatePipelineLayout);
    m_geometry.destroy_pipeline_layout = MASK_PROC(DestroyPipelineLayout);
    m_geometry.create_graphics_pipelines = MASK_PROC(CreateGraphicsPipelines);
    m_geometry.destroy_pipeline = MASK_PROC(DestroyPipeline);
    m_viewport = MASK_PROC(CmdSetViewport);
    m_scissor = MASK_PROC(CmdSetScissor);
    m_begin = MASK_PROC(CmdBeginRenderPass);
    m_end = MASK_PROC(CmdEndRenderPass);
    m_bind_pipeline = MASK_PROC(CmdBindPipeline);
    m_bind_sets = MASK_PROC(CmdBindDescriptorSets);
    m_vertices = MASK_PROC(CmdBindVertexBuffers);
    m_indices = MASK_PROC(CmdBindIndexBuffer);
    m_push = MASK_PROC(CmdPushConstants);
    m_indexed = MASK_PROC(CmdDrawIndexed);
    m_indirect_draw = MASK_PROC(CmdDrawIndirect);
    if (!m_begin ||
        !m_end ||
        !m_bind_pipeline ||
        !m_bind_sets ||
        !m_vertices ||
        !m_indices ||
        !m_push ||
        !m_indexed ||
        !m_indirect_draw ||
        !MASK_PROC(CreateRenderPass) ||
        !MASK_PROC(DestroyRenderPass) ||
        !MASK_PROC(CreateFramebuffer) ||
        !MASK_PROC(DestroyFramebuffer) ||
        !MASK_PROC(CreateImageView) ||
        !MASK_PROC(DestroyImageView) ||
        !m_geometry.create_pipeline_layout ||
        !m_geometry.destroy_pipeline_layout ||
        !m_geometry.create_graphics_pipelines ||
        !m_geometry.destroy_pipeline ||
        !m_viewport ||
        !m_scissor)
        return fail("missing FSR mask procedures");

    constexpr auto color_layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    constexpr auto depth_layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
    const VkAttachmentDescription attachments[]{
        { 0, VK_FORMAT_R8_UNORM, VK_SAMPLE_COUNT_1_BIT, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE, VK_ATTACHMENT_LOAD_OP_DONT_CARE,
         VK_ATTACHMENT_STORE_OP_DONT_CARE, color_layout, color_layout },
        { 0,       depth_format, VK_SAMPLE_COUNT_1_BIT,  VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE, VK_ATTACHMENT_LOAD_OP_DONT_CARE,
         VK_ATTACHMENT_STORE_OP_DONT_CARE, depth_layout, depth_layout }
    };
    const VkAttachmentReference color{ 0, color_layout }, depth_ref{ 1, depth_layout };
    VkSubpassDescription subpass{};
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.colorAttachmentCount = 1;
    subpass.pColorAttachments = &color;
    // Water uses the same sampled depth as its color pass. It can alias
    // resolved depth, so never attach that image while sampling it.
    subpass.pDepthStencilAttachment = m_composition ? nullptr : &depth_ref;
    VkRenderPassCreateInfo render{ VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO };
    render.attachmentCount = m_composition ? 1 : 2;
    render.pAttachments = attachments;
    render.subpassCount = 1;
    render.pSubpasses = &subpass;
    if (m_owners.create(MASK_PROC(CreateRenderPass), device, render, &m_pass) != VK_SUCCESS)
        return fail("FSR mask render pass unavailable");

    const VkDescriptorSetLayout sets[]{ material, m_composition ? water : particles };
    const VkPushConstantRange range{ VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 128 };
    VkPipelineLayoutCreateInfo layout{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
    layout.setLayoutCount = sets[1] ? 2 : 1;
    layout.pSetLayouts = sets;
    layout.pushConstantRangeCount = 1;
    layout.pPushConstantRanges = &range;
    if (rhi_commands::createLayout(m_geometry, device, layout, &m_layout) != VK_SUCCESS)
        return fail("FSR mask pipeline layout unavailable");

    using namespace object_velocity_shaders;
    const ShaderModuleDispatch shaders{ MASK_PROC(CreateShaderModule), MASK_PROC(DestroyShaderModule) };
    ShaderModule vertex, fragment;
    if (!vertex.initialize(device, shaders, m_composition ? FsrSurfaceVertex : FsrParticleVertex,
            m_composition ? sizeof(FsrSurfaceVertex) : sizeof(FsrParticleVertex), error) ||
        !fragment.initialize(device, shaders, m_composition ? FsrSurfaceFragment : FsrParticleFragment,
            m_composition ? sizeof(FsrSurfaceFragment) : sizeof(FsrParticleFragment), error))
    {
        destroy();
        return false;
    }
    VkPipelineShaderStageCreateInfo stages[]{
        { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,   VK_SHADER_STAGE_VERTEX_BIT,   vertex.handle(), "main" },
        { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fragment.handle(), "main" }
    };
    const VkVertexInputBindingDescription binding{ 0, uint32_t(m_composition ? sizeof(LevelVertex) : sizeof(ParticleSpriteVertex)), VK_VERTEX_INPUT_RATE_VERTEX };
    const VkVertexInputAttributeDescription attributes[]{
        { 0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(ParticleSpriteVertex, position) },
        { 1, 0,    VK_FORMAT_R32G32_SFLOAT, offsetof(ParticleSpriteVertex,       uv) },
        { 2, 0,   VK_FORMAT_R8G8B8A8_UNORM, offsetof(ParticleSpriteVertex,    baked) }
    };
    VkPipelineVertexInputStateCreateInfo inputs{ VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
    inputs.vertexBindingDescriptionCount = 1;
    inputs.pVertexBindingDescriptions = &binding;
    inputs.vertexAttributeDescriptionCount = m_composition ? 1 : 3;
    inputs.pVertexAttributeDescriptions = attributes;
    VkPipelineInputAssemblyStateCreateInfo assembly{ VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO };
    assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    const VkDynamicState states[]{ VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
    VkPipelineDynamicStateCreateInfo dynamic{ VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO };
    dynamic.dynamicStateCount = 2;
    dynamic.pDynamicStates = states;
    VkPipelineViewportStateCreateInfo view{ VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO };
    view.viewportCount = view.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo raster{ VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO };
    raster.lineWidth = 1.f;
    VkPipelineMultisampleStateCreateInfo samples{ VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO };
    samples.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo test{ VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO };
    test.depthTestEnable = !m_composition;
    test.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
    VkPipelineColorBlendAttachmentState coverage{};
    coverage.blendEnable = VK_TRUE;
    coverage.colorBlendOp = coverage.alphaBlendOp = VK_BLEND_OP_MAX;
    coverage.colorWriteMask = VK_COLOR_COMPONENT_R_BIT;
    VkPipelineColorBlendStateCreateInfo blend{ VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO };
    blend.attachmentCount = 1;
    blend.pAttachments = &coverage;
    VkGraphicsPipelineCreateInfo pipeline{ VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO };
    pipeline.stageCount = 2;
    pipeline.pStages = stages;
    pipeline.pVertexInputState = &inputs;
    pipeline.pInputAssemblyState = &assembly;
    pipeline.pViewportState = &view;
    pipeline.pRasterizationState = &raster;
    pipeline.pMultisampleState = &samples;
    pipeline.pDepthStencilState = &test;
    pipeline.pColorBlendState = &blend;
    pipeline.layout = m_layout;
    pipeline.renderPass = m_pass;
    pipeline.pDynamicState = &dynamic;
    if (rhi_commands::createDeferred(m_geometry, device, pipeline, m_sprite) != VK_SUCCESS)
        return fail("FSR sprite mask pipeline unavailable");
    if (particle_vertex)
    {
        inputs.vertexAttributeDescriptionCount = inputs.vertexBindingDescriptionCount = 0;
        stages[0].module = particle_vertex;
        if (rhi_commands::createDeferred(m_geometry, device, pipeline, m_indirect) != VK_SUCCESS)
            return fail("FSR indirect particle mask pipeline unavailable");
    }

    VkImageCreateInfo image{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
    image.imageType = VK_IMAGE_TYPE_2D;
    image.format = VK_FORMAT_R8_UNORM;
    image.extent = { extent.width, extent.height, 1 };
    image.arrayLayers = image.mipLevels = 1;
    image.samples = VK_SAMPLE_COUNT_1_BIT;
    image.usage = FSR_MASK_USAGE;
    sharing.apply(image);
    m_targets.resize(depth.size());
    for (size_t i = 0; i < m_targets.size(); ++i)
    {
        auto& target = m_targets[i];
        if (!pool.acquire(image, target.image, error))
        {
            destroy();
            return false;
        }
        VkImageViewCreateInfo info{ VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
        info.image = target.image;
        info.viewType = VK_IMAGE_VIEW_TYPE_2D;
        info.format = image.format;
        info.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        if (MASK_PROC(CreateImageView)(device, &info, nullptr, &target.view) != VK_SUCCESS)
            return fail("FSR mask image view unavailable");
        const VkImageView views[]{ target.view, depth[i] };
        VkFramebufferCreateInfo fb{ VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO };
        fb.renderPass = m_pass;
        fb.attachmentCount = render.attachmentCount;
        fb.pAttachments = views;
        fb.width = extent.width;
        fb.height = extent.height;
        fb.layers = 1;
        if (m_owners.create(MASK_PROC(CreateFramebuffer), device, fb, &target.framebuffer) != VK_SUCCESS)
            return fail("FSR mask framebuffer unavailable");
    }
    return true;
}

bool FsrMaskPass::record(VkCommandBuffer command, uint32_t index, const FsrMaskSources& sources) const
{
    if (!command || index >= m_targets.size())
        return false;
    const VkClearValue clear{};
    VkRenderPassBeginInfo info{ VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO };
    info.renderPass = m_pass;
    info.framebuffer = m_targets[index].framebuffer;
    info.renderArea.extent = m_extent;
    info.clearValueCount = 1;
    info.pClearValues = &clear;
    rhi_commands::beginPass(m_begin, command, &info, VK_SUBPASS_CONTENTS_INLINE, 1, &m_owners);
    const VkViewport viewport{ 0, 0, float(m_extent.width), float(m_extent.height), 0, 1 };
    rhi_commands::rasterRegion(m_viewport, m_scissor, command, &viewport, &info.renderArea);
    VkPipeline bound{};
    for (const auto& draw : m_composition ? sources.surfaces() : sources.particles())
    {
        const auto pipeline = draw.indirect ? m_indirect : m_sprite;
        if (!pipeline ||
            !draw.material ||
            ((m_composition || draw.indirect) && !draw.auxiliary) ||
            (!draw.indirect && (!draw.vertices || !draw.indices || !draw.count)))
            continue;
        if (pipeline != bound)
            rhi_commands::pipeline(m_bind_pipeline, command, VK_PIPELINE_BIND_POINT_GRAPHICS, bound = pipeline, m_geometry.deferred_pipelines.get());
        const VkDescriptorSet sets[]{ draw.material, draw.auxiliary };
        rhi_commands::sets(m_bind_sets, command, VK_PIPELINE_BIND_POINT_GRAPHICS, m_layout, 0, draw.auxiliary ? 2 : 1, sets, 0, nullptr);
        rhi_commands::constantRange(m_push, command, m_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(draw.constants),
            draw.constants.data());
        if (draw.indirect)
            rhi_commands::indirect(m_indirect_draw, command, draw.indirect, draw.indirect_offset, 1, sizeof(VkDrawIndirectCommand));
        else
        {
            const VkDeviceSize offset = 0;
            rhi_commands::vertices(m_vertices, command, 0, 1, &draw.vertices, &offset);
            rhi_commands::indices(m_indices, command, draw.indices, 0, draw.index_type);
            rhi_commands::indexed(m_indexed, command, draw.count, 1, draw.first, draw.base, 0);
        }
    }
    rhi_commands::endPass(m_end, command);
    return true;
}

#undef MASK_PROC
} // namespace xray::render::vulkan
