#include "ScreenCopyPass.h"
#include "xrCommon/xr_string.h"
#include "NvrhiCommands.h"
#include "NvrhiDeferred.h"
#include "xrCommon/xr_allocator.h"

namespace xray::render::vulkan
{
void ScreenCopyPass::set_hdr_calibration(float paper_white, float peak, float black, int pattern)
{
    m_constants.grade[0] = paper_white;
    m_constants.grade[1] = peak;
    m_constants.grade[2] = black;
    m_constants.grade[3] = static_cast<float>(pattern);
}

namespace
{
bool screen_copy_complete(const ScreenCopyDispatch& vk)
{
    return vk.create_descriptor_set_layout &&
        vk.destroy_descriptor_set_layout &&
        vk.create_descriptor_pool &&
        vk.destroy_descriptor_pool &&
        vk.allocate_descriptor_sets &&
        vk.update_descriptor_sets &&
        vk.create_pipeline_layout &&
        vk.destroy_pipeline_layout &&
        vk.create_graphics_pipelines &&
        vk.destroy_pipeline &&
        vk.cmd_bind_pipeline &&
        vk.cmd_bind_descriptor_sets &&
        vk.cmd_set_viewport &&
        vk.cmd_set_scissor &&
        vk.cmd_draw;
}

template <typename T>
T load_screen_copy_device_proc(VkDevice device, PFN_vkGetDeviceProcAddr get_proc, pcstr name)
{
    return reinterpret_cast<T>(get_proc(device, name));
}
} // namespace

bool load_screen_copy_dispatch(VkDevice device, PFN_vkGetDeviceProcAddr get_device_proc, ScreenCopyDispatch& dispatch, xr_string& error)
{
    dispatch = {};
    if (!device || !get_device_proc)
    {
        error = "Vulkan screen-copy dispatch requires a valid device";
        return false;
    }

#define XRAY_LOAD_DEVICE(member, name) dispatch.member = load_screen_copy_device_proc<decltype(dispatch.member)>(device, get_device_proc, name)
    XRAY_LOAD_DEVICE(create_descriptor_set_layout, "vkCreateDescriptorSetLayout");
    XRAY_LOAD_DEVICE(destroy_descriptor_set_layout, "vkDestroyDescriptorSetLayout");
    XRAY_LOAD_DEVICE(create_descriptor_pool, "vkCreateDescriptorPool");
    XRAY_LOAD_DEVICE(destroy_descriptor_pool, "vkDestroyDescriptorPool");
    XRAY_LOAD_DEVICE(allocate_descriptor_sets, "vkAllocateDescriptorSets");
    XRAY_LOAD_DEVICE(update_descriptor_sets, "vkUpdateDescriptorSets");
    XRAY_LOAD_DEVICE(create_pipeline_layout, "vkCreatePipelineLayout");
    XRAY_LOAD_DEVICE(destroy_pipeline_layout, "vkDestroyPipelineLayout");
    XRAY_LOAD_DEVICE(create_graphics_pipelines, "vkCreateGraphicsPipelines");
    XRAY_LOAD_DEVICE(destroy_pipeline, "vkDestroyPipeline");
    XRAY_LOAD_DEVICE(cmd_bind_pipeline, "vkCmdBindPipeline");
    XRAY_LOAD_DEVICE(cmd_bind_descriptor_sets, "vkCmdBindDescriptorSets");
    XRAY_LOAD_DEVICE(cmd_set_viewport, "vkCmdSetViewport");
    XRAY_LOAD_DEVICE(cmd_set_scissor, "vkCmdSetScissor");
    XRAY_LOAD_DEVICE(cmd_draw, "vkCmdDraw");
    XRAY_LOAD_DEVICE(cmd_push_constants, "vkCmdPushConstants");
#undef XRAY_LOAD_DEVICE

    if (!screen_copy_complete(dispatch))
    {
        dispatch = {};
        error = "required Vulkan screen-copy procedures are unavailable";
        return false;
    }
    error.clear();
    return true;
}

struct ScreenCopyPage
{
    VkDevice device{};
    nvrhi::IDevice* rhi{};
    FrameBindings sets;
    static constexpr VkDescriptorSetLayoutBinding BINDINGS[] = {
        { 0,          VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1,                              VK_SHADER_STAGE_FRAGMENT_BIT, nullptr },
        { 1,                VK_DESCRIPTOR_TYPE_SAMPLER, 1,                              VK_SHADER_STAGE_FRAGMENT_BIT, nullptr },
        { 2,          VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1,                              VK_SHADER_STAGE_FRAGMENT_BIT, nullptr },
        { 3,          VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1,                              VK_SHADER_STAGE_FRAGMENT_BIT, nullptr },
        { 4,          VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1,                              VK_SHADER_STAGE_FRAGMENT_BIT, nullptr },
        { 5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr },
        { 6, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,                              VK_SHADER_STAGE_FRAGMENT_BIT, nullptr },
        { 7,          VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1,                              VK_SHADER_STAGE_FRAGMENT_BIT, nullptr },
        { 8,          VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1,                              VK_SHADER_STAGE_FRAGMENT_BIT, nullptr }
    };

    void write(const ScenePassDispatch& api, FrameBinding slot, uint32_t first, std::initializer_list<VkDescriptorImageInfo> images)
    {
        sets.writeImages(api, slot, first, images, BINDINGS);
    }

    size_t next{};
};

size_t ScreenCopyDispatch::remaining() const
{
    return page ? page->sets.size() - page->next : 0;
}

bool ScreenCopyDispatch::reserve(VkDevice device, uint32_t count, xr_string& error)
{
    VkDescriptorSetLayoutCreateInfo descriptor_layout_info{};
    descriptor_layout_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    descriptor_layout_info.bindingCount = std::size(ScreenCopyPage::BINDINGS);
    descriptor_layout_info.pBindings = ScreenCopyPage::BINDINGS;
    auto allocation = std::allocate_shared<ScreenCopyPage>(xr_allocator<ScreenCopyPage>{});
    allocation->device = device;
    allocation->rhi = rhi_commands::deferredDevice(*this);
    if (!allocation->sets.initialize(allocation->rhi, device, nullptr, descriptor_layout_info, count, 0, this))
    {
        error = "screen-copy descriptor allocation failed";
        return false;
    }
    page = std::move(allocation);
    error.clear();
    return true;
}

ScreenCopyPass::~ScreenCopyPass()
{
    destroy();
}

bool ScreenCopyPass::initialize(VkDevice device, VkRenderPass render_pass, VkImageView source_view, VkSampler sampler, VkShaderModule vertex_shader,
    VkShaderModule fragment_shader, const ScreenCopyDispatch& dispatch, xr_string& error, bool additive, bool specialize_reconstruction)
{
    destroy();
    if (!device || !render_pass || !source_view || !sampler || !vertex_shader || !fragment_shader || !screen_copy_complete(dispatch))
    {
        error = "Vulkan screen-copy pass requires shaders, a source image, a render pass and procedures";
        return false;
    }

    m_device = device;
    m_render_pass = render_pass;
    m_vk = dispatch;
    m_source_view = source_view;

    auto allocation = dispatch;
    if (!allocation.remaining() && !allocation.reserve(device, 1, error))
    {
        destroy();
        return false;
    }
    m_page = allocation.page;
    if (m_page->device != device || m_page->rhi != rhi_commands::deferredDevice(dispatch))
    {
        error = "screen-copy descriptor page belongs to a different device";
        destroy();
        return false;
    }
    const auto binding = m_page->sets.binding(m_page->next++);
    m_descriptor_set = binding.set;
    m_owner = binding.owner;
    const auto descriptor_layout = m_page->sets.pipelineLayoutBinding();

    const VkDescriptorImageInfo source{ VK_NULL_HANDLE, source_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    const VkDescriptorImageInfo combined{ sampler, source_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    m_page->write(m_vk, binding, 0,
        {
            source, { sampler, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED },
             source, source, source, combined, combined, source, source
    });

    VkPipelineLayoutCreateInfo pipeline_layout_info{};
    pipeline_layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pipeline_layout_info.setLayoutCount = 1;
    pipeline_layout_info.pSetLayouts = &descriptor_layout;
    const VkPushConstantRange constants{ VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(PostProcessConstants) };
    pipeline_layout_info.pushConstantRangeCount = 1;
    pipeline_layout_info.pPushConstantRanges = &constants;
    if (rhi_commands::createLayout(m_vk, m_device, pipeline_layout_info, &m_pipeline_layout, m_page->sets.ownedLayout()) != VK_SUCCESS)
    {
        error = "vkCreatePipelineLayout failed for screen-copy pass";
        destroy();
        return false;
    }

    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vertex_shader;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fragment_shader;
    stages[1].pName = "main";

    VkPipelineVertexInputStateCreateInfo vertex_input{};
    vertex_input.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    VkPipelineInputAssemblyStateCreateInfo input_assembly{};
    input_assembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    input_assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkPipelineViewportStateCreateInfo viewport_state{};
    viewport_state.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    viewport_state.viewportCount = 1;
    viewport_state.scissorCount = 1;

    VkPipelineRasterizationStateCreateInfo rasterization{};
    rasterization.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rasterization.polygonMode = VK_POLYGON_MODE_FILL;
    rasterization.cullMode = VK_CULL_MODE_NONE;
    rasterization.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rasterization.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo multisample{};
    multisample.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineColorBlendAttachmentState color_attachment{};
    color_attachment.blendEnable = additive ? VK_TRUE : VK_FALSE;
    color_attachment.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
    color_attachment.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
    color_attachment.colorBlendOp = VK_BLEND_OP_ADD;
    color_attachment.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    color_attachment.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    color_attachment.alphaBlendOp = VK_BLEND_OP_ADD;
    color_attachment.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    VkPipelineColorBlendStateCreateInfo color_blend{};
    color_blend.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    color_blend.attachmentCount = 1;
    color_blend.pAttachments = &color_attachment;

    const VkDynamicState dynamic_states[] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
    VkPipelineDynamicStateCreateInfo dynamic_state{};
    dynamic_state.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dynamic_state.dynamicStateCount = static_cast<uint32_t>(sizeof(dynamic_states) / sizeof(dynamic_states[0]));
    dynamic_state.pDynamicStates = dynamic_states;

    VkGraphicsPipelineCreateInfo pipeline_info{};
    pipeline_info.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    pipeline_info.stageCount = static_cast<uint32_t>(sizeof(stages) / sizeof(stages[0]));
    pipeline_info.pStages = stages;
    pipeline_info.pVertexInputState = &vertex_input;
    pipeline_info.pInputAssemblyState = &input_assembly;
    pipeline_info.pViewportState = &viewport_state;
    pipeline_info.pRasterizationState = &rasterization;
    const VkPipelineDepthStencilStateCreateInfo no_depth{ VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO };
    pipeline_info.pDepthStencilState = &no_depth;
    pipeline_info.pMultisampleState = &multisample;
    pipeline_info.pColorBlendState = &color_blend;
    pipeline_info.pDynamicState = &dynamic_state;
    pipeline_info.layout = m_pipeline_layout;
    pipeline_info.renderPass = render_pass;
    pipeline_info.subpass = 0;
    if (rhi_commands::createDeferred(m_vk, m_device, pipeline_info, m_pipeline) != VK_SUCCESS)
    {
        error = "vkCreateGraphicsPipelines failed for screen-copy pass";
        destroy();
        return false;
    }
    if (specialize_reconstruction)
    {
        const VkBool32 full_reconstruction = VK_FALSE;
        const VkSpecializationMapEntry map{ 0, 0, sizeof(full_reconstruction) };
        const VkSpecializationInfo info{ 1, &map, sizeof(full_reconstruction), &full_reconstruction };
        stages[1].pSpecializationInfo = &info;
        if (rhi_commands::createDeferred(m_vk, m_device, pipeline_info, m_bilinear_pipeline) != VK_SUCCESS)
        {
            error = "vkCreateGraphicsPipelines failed for bilinear screen-copy pass";
            destroy();
            return false;
        }
        const VkSpecializationMapEntry lean_map[]{
            { 0,                0, sizeof(VkBool32) },
            { 1, sizeof(VkBool32), sizeof(VkBool32) }
        };
        const auto create_lean = [&](VkBool32 reconstruct, VkPipeline& target)
        {
            const VkBool32 constants[]{ reconstruct, VK_FALSE };
            const VkSpecializationInfo info{ 2, lean_map, sizeof(constants), constants };
            stages[1].pSpecializationInfo = &info;
            if (rhi_commands::createDeferred(m_vk, m_device, pipeline_info, target) != VK_SUCCESS)
            {
                if (target)
                    rhi_commands::destroyPipeline(m_vk, m_device, target);
                target = VK_NULL_HANDLE;
            }
        };
        create_lean(VK_TRUE, m_lean_pipeline);
        create_lean(VK_FALSE, m_lean_bilinear_pipeline);
    }

    error.clear();
    return true;
}

bool ScreenCopyPass::set_source_view(VkImageView source)
{
    if (!m_descriptor_set || !source || source == m_source_view)
        return false;
    m_page->write(m_vk,
        {
            m_descriptor_set, m_owner
    },
        0, { { VK_NULL_HANDLE, source, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL } });
    m_source_view = source;
    return true;
}

void ScreenCopyPass::set_color_maps(VkImageView first, VkImageView second, VkImageView noise)
{
    if (!m_descriptor_set)
        return;
    if (noise != m_noise_view)
    {
        m_page->write(m_vk, { m_descriptor_set, m_owner }, 8,
            { { VK_NULL_HANDLE, noise ? noise : m_source_view, noise ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL } });
        m_noise_view = noise;
    }
    VkDescriptorImageInfo images[2]{};
    images[0].imageView = first ? first : m_source_view;
    images[1].imageView = second ? second : m_source_view;
    // Game textures stay in GENERAL after upload; the framebuffer source is
    // transitioned to SHADER_READ_ONLY_OPTIMAL by the frame context.
    images[0].imageLayout = first ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    images[1].imageLayout = second ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    m_page->write(m_vk, { m_descriptor_set, m_owner }, 2, { images[0], images[1] });
}

void ScreenCopyPass::set_bloom_view(VkImageView bloom)
{
    if (!m_descriptor_set)
        return;
    m_page->write(m_vk,
        {
            m_descriptor_set, m_owner
    },
        4, { { VK_NULL_HANDLE, bloom ? bloom : m_source_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL } });
}

void ScreenCopyPass::set_exposure_view(VkImageView exposure, VkSampler sampler)
{
    if (!m_descriptor_set || !exposure || !sampler)
        return;
    m_page->write(m_vk,
        {
            m_descriptor_set, m_owner
    },
        5, { { sampler, exposure, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL } });
}

void ScreenCopyPass::set_depth_view(VkImageView depth, VkSampler sampler)
{
    if (!m_descriptor_set || !depth || !sampler)
        return;
    m_page->write(m_vk,
        {
            m_descriptor_set, m_owner
    },
        6, { { sampler, depth, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL } });
}

void ScreenCopyPass::set_motion_view(VkImageView motion)
{
    if (!m_descriptor_set || !motion)
        return;
    m_page->write(m_vk,
        {
            m_descriptor_set, m_owner
    },
        7, { { VK_NULL_HANDLE, motion, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL } });
}

bool ScreenCopyPass::record(const FrameRecordingContext& frame, bool allow_lean) const
{
    if (!frame.command_buffer || frame.render_pass != m_render_pass || !frame.extent.width || !frame.extent.height || !m_pipeline || !m_pipeline_layout || !m_descriptor_set)
        return false;

    const VkViewport viewport{ 0.0f, 0.0f, static_cast<float>(frame.extent.width), static_cast<float>(frame.extent.height), 0.0f, 1.0f };
    const VkRect2D scissor{
        { 0, 0 },
        frame.extent
    };
    const bool bilinear =
        m_bilinear_pipeline && m_constants.color_map[3] == 0.f && m_constants.effect[1] == 0.f && m_constants.effect[2] == 0.f && m_constants.add[3] <= 0.f;
    const VkPipeline lean_pipeline = bilinear ? m_lean_bilinear_pipeline : m_lean_pipeline;
    const float reconstruction = m_constants.color_map[3];
    // Fractional values of the reconstruction mode carry motion blur strength.
    const bool skip_motion = reconstruction == 0.f || reconstruction == 1.f || reconstruction == 2.f || reconstruction == 3.f;
    const bool lean = allow_lean &&
        lean_pipeline &&
        skip_motion &&
        m_constants.add[3] <= 0.f &&
        m_constants.effect[0] <= 0.f &&
        m_constants.color_map[0] <= 0.f &&
        m_constants.noise[0] <= 0.f;
    const VkPipeline pipeline = lean ? lean_pipeline : (bilinear ? m_bilinear_pipeline : m_pipeline);
    rhi_commands::pipeline(m_vk.cmd_bind_pipeline, frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline, m_vk.deferred_pipelines.get());
    rhi_commands::sets(m_vk.cmd_bind_descriptor_sets, frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, m_pipeline_layout, 0, 1, &m_descriptor_set, 0,
        nullptr, &m_owner);
    if (m_vk.cmd_push_constants)
        rhi_commands::constantRange(m_vk.cmd_push_constants, frame.command_buffer, m_pipeline_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
            0, sizeof(m_constants), &m_constants);
    rhi_commands::rasterRegion(m_vk.cmd_set_viewport, m_vk.cmd_set_scissor, frame.command_buffer, &viewport, &scissor);
    rhi_commands::draw(m_vk.cmd_draw, frame.command_buffer, 3, 1, 0, 0);
    return lean;
}

void ScreenCopyPass::record_callback(const FrameRecordingContext& frame, void* user_data)
{
    if (user_data)
        static_cast<ScreenCopyPass*>(user_data)->record(frame);
}

void ScreenCopyPass::destroy()
{
    if (m_device && m_pipeline && m_vk.destroy_pipeline)
        rhi_commands::destroyPipeline(m_vk, m_device, m_pipeline);
    if (m_device && m_bilinear_pipeline && m_vk.destroy_pipeline)
        rhi_commands::destroyPipeline(m_vk, m_device, m_bilinear_pipeline);
    if (m_device && m_lean_pipeline && m_vk.destroy_pipeline)
        rhi_commands::destroyPipeline(m_vk, m_device, m_lean_pipeline);
    if (m_device && m_lean_bilinear_pipeline && m_vk.destroy_pipeline)
        rhi_commands::destroyPipeline(m_vk, m_device, m_lean_bilinear_pipeline);
    if (m_device && m_pipeline_layout && m_vk.destroy_pipeline_layout)
        rhi_commands::destroyLayout(m_vk, m_device, m_pipeline_layout);
    m_owner = nullptr;
    m_page.reset();
    m_device = VK_NULL_HANDLE;
    m_render_pass = VK_NULL_HANDLE;
    m_vk = {};
    m_pipeline = VK_NULL_HANDLE;
    m_bilinear_pipeline = VK_NULL_HANDLE;
    m_lean_pipeline = VK_NULL_HANDLE;
    m_lean_bilinear_pipeline = VK_NULL_HANDLE;
    m_pipeline_layout = VK_NULL_HANDLE;
    m_descriptor_set = VK_NULL_HANDLE;
    m_source_view = VK_NULL_HANDLE;
    m_noise_view = VK_NULL_HANDLE;
}
} // namespace xray::render::vulkan
