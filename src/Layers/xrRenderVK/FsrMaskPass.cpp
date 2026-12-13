#include "FsrMaskPass.h"
#include "LevelModels.h"
#include "ObjectVelocityShaders.h"
#include "ShaderModule.h"

namespace xray::render::vulkan
{
#define MASK_PROC(name) reinterpret_cast<PFN_vk##name>(get_(device_, "vk" #name))

void FsrMaskPass::destroy()
{
    if (!device_)
        return;
    for (const auto& target : targets_)
    {
        if (target.framebuffer) MASK_PROC(DestroyFramebuffer)(device_, target.framebuffer, nullptr);
        if (target.view) MASK_PROC(DestroyImageView)(device_, target.view, nullptr);
        if (target.image) pool_->release(target.image);
    }
    targets_.clear();
    if (indirect_) MASK_PROC(DestroyPipeline)(device_, indirect_, nullptr);
    if (sprite_) MASK_PROC(DestroyPipeline)(device_, sprite_, nullptr);
    if (layout_) MASK_PROC(DestroyPipelineLayout)(device_, layout_, nullptr);
    if (pass_) MASK_PROC(DestroyRenderPass)(device_, pass_, nullptr);
    indirect_ = sprite_ = {};
    layout_ = {};
    pass_ = {};
    device_ = {};
    pool_ = nullptr;
}

bool FsrMaskPass::initialize(VkDevice device, PFN_vkGetDeviceProcAddr get, VkExtent2D extent,
    FrameImagePool& pool, const FrameImageSharing& sharing, VkFormat depth_format,
    const std::vector<VkImageView>& depth, VkDescriptorSetLayout material, VkPipelineCache cache,
    std::string& error, VkDescriptorSetLayout particles, VkShaderModule particle_vertex,
    VkDescriptorSetLayout water)
{
    destroy();
    composition_ = water != VK_NULL_HANDLE;
    if ((composition_ && particles) || !device || !get || !extent.width || !extent.height || !pool.initialized() || !material ||
        depth.empty() || !depth_format || !!particles != !!particle_vertex ||
        std::any_of(depth.begin(), depth.end(), [](VkImageView view) { return !view; }))
    {
        error = "invalid FSR mask targets";
        return false;
    }
    device_ = device;
    get_ = get;
    extent_ = extent;
    pool_ = &pool;
    const auto fail = [&](const char* reason) {
        error = reason;
        destroy();
        return false;
    };
    begin_ = MASK_PROC(CmdBeginRenderPass);
    end_ = MASK_PROC(CmdEndRenderPass);
    bind_pipeline_ = MASK_PROC(CmdBindPipeline);
    bind_sets_ = MASK_PROC(CmdBindDescriptorSets);
    vertices_ = MASK_PROC(CmdBindVertexBuffers);
    indices_ = MASK_PROC(CmdBindIndexBuffer);
    push_ = MASK_PROC(CmdPushConstants);
    indexed_ = MASK_PROC(CmdDrawIndexed);
    indirect_draw_ = MASK_PROC(CmdDrawIndirect);
    if (!begin_ || !end_ || !bind_pipeline_ || !bind_sets_ || !vertices_ || !indices_ || !push_ ||
        !indexed_ || !indirect_draw_ || !MASK_PROC(CreateRenderPass) || !MASK_PROC(DestroyRenderPass) ||
        !MASK_PROC(CreateFramebuffer) || !MASK_PROC(DestroyFramebuffer) || !MASK_PROC(CreateImageView) ||
        !MASK_PROC(DestroyImageView) || !MASK_PROC(CreatePipelineLayout) || !MASK_PROC(DestroyPipelineLayout) ||
        !MASK_PROC(CreateGraphicsPipelines) || !MASK_PROC(DestroyPipeline))
        return fail("missing FSR mask procedures");

    constexpr auto color_layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    constexpr auto depth_layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
    const VkAttachmentDescription attachments[]{
        {0, VK_FORMAT_R8_UNORM, VK_SAMPLE_COUNT_1_BIT, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE,
            VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE, color_layout, color_layout},
        {0, depth_format, VK_SAMPLE_COUNT_1_BIT, VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE,
            VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE, depth_layout, depth_layout}};
    const VkAttachmentReference color{0, color_layout}, depth_ref{1, depth_layout};
    VkSubpassDescription subpass{};
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.colorAttachmentCount = 1;
    subpass.pColorAttachments = &color;
    // Water uses the same sampled depth as its color pass. It can alias
    // resolved depth, so never attach that image while sampling it.
    subpass.pDepthStencilAttachment = composition_ ? nullptr : &depth_ref;
    VkRenderPassCreateInfo render{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
    render.attachmentCount = composition_ ? 1 : 2;
    render.pAttachments = attachments;
    render.subpassCount = 1;
    render.pSubpasses = &subpass;
    if (MASK_PROC(CreateRenderPass)(device, &render, nullptr, &pass_) != VK_SUCCESS)
        return fail("FSR mask render pass unavailable");

    const VkDescriptorSetLayout sets[]{material, composition_ ? water : particles};
    const VkPushConstantRange range{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 128};
    VkPipelineLayoutCreateInfo layout{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    layout.setLayoutCount = sets[1] ? 2 : 1;
    layout.pSetLayouts = sets;
    layout.pushConstantRangeCount = 1;
    layout.pPushConstantRanges = &range;
    if (MASK_PROC(CreatePipelineLayout)(device, &layout, nullptr, &layout_) != VK_SUCCESS)
        return fail("FSR mask pipeline layout unavailable");

    using namespace object_velocity_shaders;
    const ShaderModuleDispatch shaders{MASK_PROC(CreateShaderModule), MASK_PROC(DestroyShaderModule)};
    ShaderModule vertex, fragment;
    if (!vertex.initialize(device, shaders, composition_ ? FsrSurfaceVertex : FsrParticleVertex,
            composition_ ? sizeof(FsrSurfaceVertex) : sizeof(FsrParticleVertex), error) ||
        !fragment.initialize(device, shaders, composition_ ? FsrSurfaceFragment : FsrParticleFragment,
            composition_ ? sizeof(FsrSurfaceFragment) : sizeof(FsrParticleFragment), error))
    {
        destroy();
        return false;
    }
    VkPipelineShaderStageCreateInfo stages[]{
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vertex.handle(), "main"},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fragment.handle(), "main"}};
    const VkVertexInputBindingDescription binding{0,
        uint32_t(composition_ ? sizeof(LevelVertex) : sizeof(ParticleSpriteVertex)), VK_VERTEX_INPUT_RATE_VERTEX};
    const VkVertexInputAttributeDescription attributes[]{
        {0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(ParticleSpriteVertex, position)},
        {1, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(ParticleSpriteVertex, uv)},
        {2, 0, VK_FORMAT_R8G8B8A8_UNORM, offsetof(ParticleSpriteVertex, baked)}};
    VkPipelineVertexInputStateCreateInfo inputs{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    inputs.vertexBindingDescriptionCount = 1;
    inputs.pVertexBindingDescriptions = &binding;
    inputs.vertexAttributeDescriptionCount = composition_ ? 1 : 3;
    inputs.pVertexAttributeDescriptions = attributes;
    VkPipelineInputAssemblyStateCreateInfo assembly{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    const VkViewport viewport{0, 0, float(extent.width), float(extent.height), 0, 1};
    const VkRect2D rect{{}, extent};
    VkPipelineViewportStateCreateInfo view{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    view.viewportCount = view.scissorCount = 1;
    view.pViewports = &viewport;
    view.pScissors = &rect;
    VkPipelineRasterizationStateCreateInfo raster{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    raster.lineWidth = 1.f;
    VkPipelineMultisampleStateCreateInfo samples{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    samples.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo test{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    test.depthTestEnable = !composition_;
    test.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
    VkPipelineColorBlendAttachmentState coverage{};
    coverage.blendEnable = VK_TRUE;
    coverage.colorBlendOp = coverage.alphaBlendOp = VK_BLEND_OP_MAX;
    coverage.colorWriteMask = VK_COLOR_COMPONENT_R_BIT;
    VkPipelineColorBlendStateCreateInfo blend{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    blend.attachmentCount = 1;
    blend.pAttachments = &coverage;
    VkGraphicsPipelineCreateInfo pipeline{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    pipeline.stageCount = 2;
    pipeline.pStages = stages;
    pipeline.pVertexInputState = &inputs;
    pipeline.pInputAssemblyState = &assembly;
    pipeline.pViewportState = &view;
    pipeline.pRasterizationState = &raster;
    pipeline.pMultisampleState = &samples;
    pipeline.pDepthStencilState = &test;
    pipeline.pColorBlendState = &blend;
    pipeline.layout = layout_;
    pipeline.renderPass = pass_;
    const auto create = MASK_PROC(CreateGraphicsPipelines);
    if (create(device, cache, 1, &pipeline, nullptr, &sprite_) != VK_SUCCESS)
        return fail("FSR sprite mask pipeline unavailable");
    if (particle_vertex)
    {
        inputs.vertexAttributeDescriptionCount = inputs.vertexBindingDescriptionCount = 0;
        stages[0].module = particle_vertex;
        if (create(device, cache, 1, &pipeline, nullptr, &indirect_) != VK_SUCCESS)
            return fail("FSR indirect particle mask pipeline unavailable");
    }

    VkImageCreateInfo image{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    image.imageType = VK_IMAGE_TYPE_2D;
    image.format = VK_FORMAT_R8_UNORM;
    image.extent = {extent.width, extent.height, 1};
    image.arrayLayers = image.mipLevels = 1;
    image.samples = VK_SAMPLE_COUNT_1_BIT;
    image.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    sharing.apply(image);
    targets_.resize(depth.size());
    for (size_t i = 0; i < targets_.size(); ++i)
    {
        auto& target = targets_[i];
        if (!pool.acquire(image, target.image, error))
        {
            destroy();
            return false;
        }
        VkImageViewCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        info.image = target.image;
        info.viewType = VK_IMAGE_VIEW_TYPE_2D;
        info.format = image.format;
        info.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        if (MASK_PROC(CreateImageView)(device, &info, nullptr, &target.view) != VK_SUCCESS)
            return fail("FSR mask image view unavailable");
        const VkImageView views[]{target.view, depth[i]};
        VkFramebufferCreateInfo fb{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
        fb.renderPass = pass_;
        fb.attachmentCount = render.attachmentCount;
        fb.pAttachments = views;
        fb.width = extent.width;
        fb.height = extent.height;
        fb.layers = 1;
        if (MASK_PROC(CreateFramebuffer)(device, &fb, nullptr, &target.framebuffer) != VK_SUCCESS)
            return fail("FSR mask framebuffer unavailable");
    }
    return true;
}

bool FsrMaskPass::record(VkCommandBuffer command, uint32_t index, const FsrMaskSources& sources) const
{
    if (!command || index >= targets_.size())
        return false;
    const VkClearValue clear{};
    VkRenderPassBeginInfo info{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
    info.renderPass = pass_;
    info.framebuffer = targets_[index].framebuffer;
    info.renderArea.extent = extent_;
    info.clearValueCount = 1;
    info.pClearValues = &clear;
    begin_(command, &info, VK_SUBPASS_CONTENTS_INLINE);
    VkPipeline bound{};
    for (const auto& draw : composition_ ? sources.surfaces() : sources.particles())
    {
        const auto pipeline = draw.indirect ? indirect_ : sprite_;
        if (!pipeline || !draw.material || ((composition_ || draw.indirect) && !draw.auxiliary) ||
            (!draw.indirect && (!draw.vertices || !draw.indices || !draw.count)))
            continue;
        if (pipeline != bound)
            bind_pipeline_(command, VK_PIPELINE_BIND_POINT_GRAPHICS, bound = pipeline);
        const VkDescriptorSet sets[]{draw.material, draw.auxiliary};
        bind_sets_(command, VK_PIPELINE_BIND_POINT_GRAPHICS, layout_, 0, draw.auxiliary ? 2 : 1, sets, 0, nullptr);
        push_(command, layout_, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0,
            sizeof(draw.constants), draw.constants.data());
        if (draw.indirect)
            indirect_draw_(command, draw.indirect, draw.indirect_offset, 1, sizeof(VkDrawIndirectCommand));
        else
        {
            const VkDeviceSize offset = 0;
            vertices_(command, 0, 1, &draw.vertices, &offset);
            indices_(command, draw.indices, 0, draw.index_type);
            indexed_(command, draw.count, 1, draw.first, draw.base, 0);
        }
    }
    end_(command);
    return true;
}
#undef MASK_PROC
}
