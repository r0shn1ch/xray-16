#include "src/Layers/xrRenderVK/GBufferTargets.h"
#include "src/Layers/xrRenderVK/NvrhiSubpass.h"
#include "src/Layers/xrRenderVK/GBufferQueries.h"
#include "tests/vulkan_gbuffer_msaa_shaders.h"
#include "src/Layers/xrRenderVK/GBufferInput.h"
#include "VulkanKernelQueue.h"
#include "src/Layers/xrRenderVK/GBufferInputShaders.h"
#include "src/Layers/xrRenderVK/DeferredShaders.h"
#include "src/Layers/xrRenderVK/SunShadowTargets.h"
#include "xrCommon/xr_vector.h"

#include <vulkan/vulkan.h>

#include <array>
#include "src/Layers/xrRenderVK/OpaqueWorkerPools.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include "xrCommon/xr_string.h"

using namespace xray::render::vulkan;

namespace
{
void check(VkResult result)
{
    if (result != VK_SUCCESS)
        throw std::runtime_error("G-buffer depth GPU result " + std::to_string(result));
}

struct Device
{
    VkInstance instance{};
    VkPhysicalDevice physical{};
    VkDevice device{};
    VkQueue queue{};
    GBufferQueries traffic;
    uint32_t slot{ 1 };
    uint32_t timestamp_bits{};

    void setup_profile(uint32_t family)
    {
        const auto enumerate = reinterpret_cast<PFN_vkEnumeratePhysicalDeviceQueueFamilyPerformanceQueryCountersKHR>(vkGetInstanceProcAddr(instance,
            "vkEnumeratePhysicalDeviceQueueFamilyPerformanceQueryCountersKHR"));
        const auto passes = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyPerformanceQueryPassesKHR>(vkGetInstanceProcAddr(instance,
            "vkGetPhysicalDeviceQueueFamilyPerformanceQueryPassesKHR"));
        const auto counters = GBufferCounters::probe(physical, family, timestamp_bits,
            reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2KHR>(vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceFeatures2")), enumerate, passes);
        if (!counters)
            throw std::runtime_error("No single-pass external byte counters");
        if (!traffic.initialize(device, vkGetDeviceProcAddr, family, counters, 2))
            throw std::runtime_error("GPU profiling unavailable");
    }

    void reset_profile()
    {
        check(vkResetCommandBuffer(command, 0));
        VkCommandBufferBeginInfo begin{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        check(vkBeginCommandBuffer(command, &begin));
        slot ^= 1;
        if (!traffic.reset(command, slot))
            throw std::runtime_error("invalid counter slot");
        check(vkEndCommandBuffer(command));
        VkSubmitInfo submit{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &command;
        check(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE));
        check(vkQueueWaitIdle(queue));
    }

    void report_profile(bool combined, uint32_t readers)
    {
        GBufferQueries::Result result{};
        if (!traffic.read(slot, result))
            throw std::runtime_error("missing profile counters for slot " + std::to_string(slot));
        std::cout << "combined=" << combined << " readers=" << readers << " ticks=" << result.ticks << " read=" << result.read << " write=" << result.written
                  << std::endl;
    }

    VkCommandPool pool{};
    VkCommandBuffer command{};
    VkBuffer readback{};
    VkDeviceMemory readback_memory{};
    VkPhysicalDeviceMemoryProperties memory{};

    ~Device()
    {
        if (device)
        {
            vkDeviceWaitIdle(device);
            if (readback)
                vkDestroyBuffer(device, readback, nullptr);
            if (readback_memory)
                vkFreeMemory(device, readback_memory, nullptr);
            if (pool)
                vkDestroyCommandPool(device, pool, nullptr);
            traffic.destroy();
            vkDestroyDevice(device, nullptr);
        }
        if (instance)
            vkDestroyInstance(instance, nullptr);
    }

    VkDeviceMemory host_memory(VkMemoryRequirements requirements)
    {
        for (uint32_t i = 0; i < memory.memoryTypeCount; ++i)
            if ((requirements.memoryTypeBits & (1u << i)) &&
                (memory.memoryTypes[i].propertyFlags & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) ==
                    (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))
            {
                VkMemoryAllocateInfo info{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
                info.allocationSize = requirements.size;
                info.memoryTypeIndex = i;
                VkDeviceMemory result{};
                check(vkAllocateMemory(device, &info, nullptr, &result));
                return result;
            }
        throw std::runtime_error("G-buffer depth readback memory unavailable");
    }
};

std::array<uint8_t, 16> check_input_lighting(Device& vk, const FrameDispatch& dispatch, bool combined, uint32_t readers, nvrhi::IDevice* rhi = nullptr)
{
    xr_string error;

    struct InputResources
    {
        GBufferPassCache cache;
        VkDevice device{};
        VkRenderPass pass{};
        VkFramebuffer framebuffer{};
        std::array<VkImage, 8> images{};
        std::array<VkImageView, 8> views{};
        std::array<VkDeviceMemory, 8> memory{};
        VkRenderPass separate{};
        VkFramebuffer separate_framebuffer{};
        FrameBindings bindings;
        VkSampler sampler{};
        VkBuffer constants{};
        VkDeviceMemory uniform_memory{};
        VkPipelineLayout layout{};
        VkPipeline pipelines[2]{};
        VkShaderModule shaders[4]{};

        ~InputResources()
        {
            for (auto pipeline : pipelines)
                if (pipeline)
                    vkDestroyPipeline(device, pipeline, nullptr);
            for (auto module : shaders)
                if (module)
                    vkDestroyShaderModule(device, module, nullptr);
            if (layout)
                vkDestroyPipelineLayout(device, layout, nullptr);
            bindings.clear();
            if (sampler)
                vkDestroySampler(device, sampler, nullptr);
            if (constants)
                vkDestroyBuffer(device, constants, nullptr);
            if (uniform_memory)
                vkFreeMemory(device, uniform_memory, nullptr);
            if (separate_framebuffer)
                vkDestroyFramebuffer(device, separate_framebuffer, nullptr);
            if (separate)
                vkDestroyRenderPass(device, separate, nullptr);
            if (framebuffer)
                vkDestroyFramebuffer(device, framebuffer, nullptr);
            for (auto view : views)
                if (view)
                    vkDestroyImageView(device, view, nullptr);
            for (auto image : images)
                if (image)
                    vkDestroyImage(device, image, nullptr);
            for (auto allocation : memory)
                if (allocation)
                    vkFreeMemory(device, allocation, nullptr);
        }
    } resources;

    resources.device = vk.device;
    const VkExtent2D extent = vk.traffic ? VkExtent2D{ 1920, 1080 } : VkExtent2D{ 2, 2 };
    constexpr auto color = VK_FORMAT_R8G8B8A8_UNORM;
    DeferredLight light{};
    light.direction_ambient[1] = -1.f;
    SunShadowUniform shadow{};
    const auto input = GBufferInput::describe(color, VK_SAMPLE_COUNT_1_BIT, GBufferReads::Combine | readers, shadow, light.color);
    const GBufferPassKey base{
        { color, color, color, VK_FORMAT_D32_SFLOAT }
    };
    const auto key = combined ? base.combined(input) : base;
    VkRenderPass sampled_pass{}, hit{};
    if (!resources.cache.acquire(vk.device, dispatch, nullptr, base, nullptr, sampled_pass, error) ||
        !resources.cache.acquire(vk.device, dispatch, nullptr, key, combined ? &input : nullptr, resources.pass, error) ||
        !resources.cache.acquire(vk.device, dispatch, nullptr, key, combined ? &input : nullptr, hit, error))
        throw std::runtime_error(error.c_str());
    if (hit != resources.pass || (sampled_pass == hit) == combined)
        throw std::runtime_error("G-buffer pass cache reused the wrong subpass topology");
    for (uint32_t i = 0; i < 6; ++i)
    {
        const bool is_depth = i == 3;
        VkImageCreateInfo image{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
        image.imageType = VK_IMAGE_TYPE_2D;
        image.format = is_depth ? VK_FORMAT_D32_SFLOAT : VK_FORMAT_R8G8B8A8_UNORM;
        image.extent = { extent.width, extent.height, 1 };
        image.mipLevels = image.arrayLayers = 1;
        image.samples = VK_SAMPLE_COUNT_1_BIT;
        image.tiling = VK_IMAGE_TILING_OPTIMAL;
        image.usage = (is_depth ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) |
            VK_IMAGE_USAGE_SAMPLED_BIT |
            VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            (i < 4 ? VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT : 0);
        check(vkCreateImage(vk.device, &image, nullptr, &resources.images[i]));
        VkMemoryRequirements req{};
        vkGetImageMemoryRequirements(vk.device, resources.images[i], &req);
        uint32_t memory_type = UINT32_MAX;
        for (uint32_t n = 0; n < vk.memory.memoryTypeCount; ++n)
            if ((req.memoryTypeBits & (1u << n)) && (vk.memory.memoryTypes[n].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
            {
                memory_type = n;
                break;
            }
        if (memory_type == UINT32_MAX)
            throw std::runtime_error("input image memory unavailable");
        VkMemoryAllocateInfo allocation{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
        allocation.allocationSize = req.size;
        allocation.memoryTypeIndex = memory_type;
        check(vkAllocateMemory(vk.device, &allocation, nullptr, &resources.memory[i]));
        check(vkBindImageMemory(vk.device, resources.images[i], resources.memory[i], 0));
        VkImageViewCreateInfo view{ VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
        view.image = resources.images[i];
        view.viewType = VK_IMAGE_VIEW_TYPE_2D;
        view.format = image.format;
        view.subresourceRange = { VkImageAspectFlags(is_depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT), 0, 1, 0, 1 };
        check(vkCreateImageView(vk.device, &view, nullptr, &resources.views[i]));
    }
    VkFramebufferCreateInfo framebuffer{ VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO };
    framebuffer.renderPass = resources.pass;
    framebuffer.attachmentCount = combined ? 5 : 4;
    framebuffer.pAttachments = resources.views.data();
    framebuffer.width = extent.width;
    framebuffer.height = extent.height;
    framebuffer.layers = 1;
    check(vkCreateFramebuffer(vk.device, &framebuffer, nullptr, &resources.framebuffer));
    if (!combined)
    {
        VkAttachmentDescription lit{};
        lit.format = color;
        lit.samples = VK_SAMPLE_COUNT_1_BIT;
        lit.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        lit.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        lit.finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        const VkAttachmentReference output{ 0, lit.finalLayout };
        VkSubpassDescription subpass{};
        subpass.colorAttachmentCount = 1;
        subpass.pColorAttachments = &output;
        VkRenderPassCreateInfo info{ VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO };
        info.attachmentCount = info.subpassCount = 1;
        info.pAttachments = &lit;
        info.pSubpasses = &subpass;
        check(vkCreateRenderPass(vk.device, &info, nullptr, &resources.separate));
        framebuffer.renderPass = resources.separate;
        framebuffer.attachmentCount = 1;
        framebuffer.pAttachments = &resources.views[4];
        check(vkCreateFramebuffer(vk.device, &framebuffer, nullptr, &resources.separate_framebuffer));
    }
    if (vk.traffic)
        vk.reset_profile();
    check(vkResetCommandBuffer(vk.command, 0));
    VulkanKernelQueue graphics(rhi);
    VkCommandBufferBeginInfo begin{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    check(graphics.begin(vk.command, begin));
    VkClearValue clear[4]{};
    clear[0].color = {
        { .25f, .5f, .75f, 1.f }
    };
    clear[1].color = {
        { .5f, .5f, 1.f, 1.f }
    };
    clear[3].depthStencil = { .375f, 0 };
    VkRenderPassBeginInfo render{ VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO };
    render.renderPass = resources.pass;
    render.framebuffer = resources.framebuffer;
    render.renderArea.extent = extent;
    render.clearValueCount = 4;
    render.pClearValues = clear;

    VkBufferCreateInfo buffer{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
    buffer.size = sizeof(SunShadowUniform);
    buffer.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
    check(vkCreateBuffer(vk.device, &buffer, nullptr, &resources.constants));
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(vk.device, resources.constants, &req);
    resources.uniform_memory = vk.host_memory(req);
    check(vkBindBufferMemory(vk.device, resources.constants, resources.uniform_memory, 0));
    for (int i = 0; i < 4; ++i)
        shadow.inverse_view_projection[i * 5] = 1.f;
    for (int i = 0; i < 3; ++i)
        shadow.ambient_color[i] = .5f;
    void* data{};
    check(vkMapMemory(vk.device, resources.uniform_memory, 0, sizeof(shadow), 0, &data));
    std::memcpy(data, &shadow, sizeof(shadow));
    vkUnmapMemory(vk.device, resources.uniform_memory);

    const auto bindings = GBufferInput::descriptors();
    VkDescriptorSetLayoutBinding sampled[11]{};
    for (uint32_t i = 0; i < 11; ++i)
        sampled[i] = { i, i == 4 ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr };
    VkDescriptorSetLayoutCreateInfo set_info{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    set_info.bindingCount = combined ? uint32_t(bindings.size()) : 11;
    set_info.pBindings = combined ? bindings.data() : sampled;
    if (!resources.bindings.initialize(rhi, vk.device, vkGetDeviceProcAddr, set_info, 1, 0))
        throw std::runtime_error("input descriptor allocation failed");
    const auto descriptor = resources.bindings.binding(0);
    const auto set = descriptor.set;
    const auto setLayout = resources.bindings.pipelineLayoutBinding();
    if (rhi && !descriptor.owner)
        throw std::runtime_error("input descriptor has no NVRHI owner");
    VkSamplerCreateInfo sampler{ VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
    check(vkCreateSampler(vk.device, &sampler, nullptr, &resources.sampler));
    const VkDescriptorBufferInfo uniform{ resources.constants, 0, sizeof(shadow) };
    if (combined)
        GBufferInput::update(vk.device, vkUpdateDescriptorSets, set, resources.views.data(), uniform,
            { resources.sampler, resources.views[5], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL });
    else
    {
        const uint32_t indices[]{ 0, 1, 3, 5, 0, 2, 5, 5, 3, 1, 5 };
        for (uint32_t i = 0; i < 11; ++i)
        {
            const VkDescriptorImageInfo image{ resources.sampler, resources.views[indices[i]], GBufferInput::layout(indices[i]) };
            VkWriteDescriptorSet w{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
            w.dstSet = set;
            w.dstBinding = i;
            w.descriptorType = sampled[i].descriptorType;
            w.descriptorCount = 1;
            w.pImageInfo = &image;
            w.pBufferInfo = &uniform;
            vkUpdateDescriptorSets(vk.device, 1, &w, 0, nullptr);
        }
    }
    VkPushConstantRange range{ VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(DeferredLight) };
    VkPipelineLayoutCreateInfo layout{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
    layout.setLayoutCount = layout.pushConstantRangeCount = 1;
    layout.pSetLayouts = &setLayout;
    layout.pPushConstantRanges = &range;
    check(vkCreatePipelineLayout(vk.device, &layout, nullptr, &resources.layout));
    const auto shader = [&](uint32_t i, const auto& words)
    {
        VkShaderModuleCreateInfo module{ VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
        module.pCode = words;
        module.codeSize = sizeof(words);
        check(vkCreateShaderModule(vk.device, &module, nullptr, &resources.shaders[i]));
    };
    shader(0, gbuffer_msaa_test_shaders::Vertex);
    shader(1, gbuffer_msaa_test_shaders::Fragment);
    shader(2, deferred_shaders::LightVertex);
    if (combined)
        shader(3, deferred_shaders::InputLightFragment);
    else
        shader(3, deferred_shaders::LightFragment);
    for (uint32_t i = 0; i < 2; ++i)
    {
        VkPipelineShaderStageCreateInfo stages[2]{};
        for (auto& stage : stages)
        {
            stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            stage.pName = "main";
        }
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].module = resources.shaders[i * 2];
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[1].module = resources.shaders[i * 2 + 1];
        VkPipelineVertexInputStateCreateInfo vi{ VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
        VkPipelineInputAssemblyStateCreateInfo ia{ VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO };
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkViewport viewport{ 0, 0, float(extent.width), float(extent.height), 0, 1 };
        VkRect2D scissor{
            { 0, 0 },
            extent
        };
        VkPipelineViewportStateCreateInfo vp{ VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO };
        vp.viewportCount = vp.scissorCount = 1;
        vp.pViewports = &viewport;
        vp.pScissors = &scissor;
        VkPipelineRasterizationStateCreateInfo raster{ VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO };
        raster.polygonMode = VK_POLYGON_MODE_FILL;
        raster.cullMode = VK_CULL_MODE_NONE;
        raster.lineWidth = 1.f;
        VkPipelineMultisampleStateCreateInfo multisample{ VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO };
        multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineDepthStencilStateCreateInfo depth_state{ VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO };
        depth_state.depthTestEnable = depth_state.depthWriteEnable = i == 0;
        depth_state.depthCompareOp = VK_COMPARE_OP_LESS;
        VkPipelineColorBlendAttachmentState colors[3]{};
        for (auto& color : colors)
            color.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        VkPipelineColorBlendStateCreateInfo blend{ VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO };
        blend.attachmentCount = i == 0 ? 3 : 1;
        blend.pAttachments = colors;
        VkGraphicsPipelineCreateInfo pipeline{ VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO };
        pipeline.stageCount = 2;
        pipeline.pStages = stages;
        pipeline.pVertexInputState = &vi;
        pipeline.pInputAssemblyState = &ia;
        pipeline.pViewportState = &vp;
        pipeline.pRasterizationState = &raster;
        pipeline.pMultisampleState = &multisample;
        pipeline.pDepthStencilState = &depth_state;
        pipeline.pColorBlendState = &blend;
        const VkDynamicState states[]{ VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
        VkPipelineDynamicStateCreateInfo dynamic{ VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO };
        dynamic.dynamicStateCount = 2;
        dynamic.pDynamicStates = states;
        if (i && combined)
            pipeline.pDynamicState = &dynamic;
        pipeline.subpass = combined ? i : 0;
        pipeline.layout = resources.layout;
        pipeline.renderPass = i && !combined ? resources.separate : resources.pass;
        check(vkCreateGraphicsPipelines(vk.device, VK_NULL_HANDLE, 1, &pipeline, nullptr, &resources.pipelines[i]));
    }

    VkImageMemoryBarrier barrier{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER };
    barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
    barrier.image = resources.images[5];
    barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(vk.command, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &barrier);
    if (vk.traffic && !vk.traffic.begin(vk.command, vk.slot))
        throw std::runtime_error("cannot begin performance query");
    rhi_commands::beginPass(vkCmdBeginRenderPass, vk.command, &render, VK_SUBPASS_CONTENTS_INLINE, combined ? 2 : 1);
    vkCmdBindPipeline(vk.command, VK_PIPELINE_BIND_POINT_GRAPHICS, resources.pipelines[0]);
    vkCmdDraw(vk.command, 6, 1, 0, 0);
    ScenePassDispatch commands{};
    commands.cmd_bind_pipeline = vkCmdBindPipeline;
    commands.cmd_set_viewport = vkCmdSetViewport;
    commands.cmd_set_scissor = vkCmdSetScissor;
    commands.cmd_bind_descriptor_sets = vkCmdBindDescriptorSets;
    commands.cmd_push_constants = vkCmdPushConstants;
    commands.cmd_draw = vkCmdDraw;
    if (!combined)
    {
        rhi_commands::endPass(vkCmdEndRenderPass, vk.command);
        render.renderPass = resources.separate;
        render.framebuffer = resources.separate_framebuffer;
        render.clearValueCount = 0;
        rhi_commands::beginPass(vkCmdBeginRenderPass, vk.command, &render, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindPipeline(vk.command, VK_PIPELINE_BIND_POINT_GRAPHICS, resources.pipelines[1]);
        vkCmdBindDescriptorSets(vk.command, VK_PIPELINE_BIND_POINT_GRAPHICS, resources.layout, 0, 1, &set, 0, nullptr);
        vkCmdPushConstants(vk.command, resources.layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(light), &light);
        vkCmdDraw(vk.command, 3, 1, 0, 0);
    }
    else if (!GBufferInput::record(commands, vkCmdNextSubpass, vk.command, extent, resources.pipelines[1], resources.layout, descriptor, VK_NULL_HANDLE, &light,
                 sizeof(light)))
        throw std::runtime_error("input attachment recording failed");
    rhi_commands::endPass(vkCmdEndRenderPass, vk.command);
    if (vk.traffic && !vk.traffic.end(vk.command, vk.slot))
        throw std::runtime_error("cannot end performance query");
    barrier.image = resources.images[4];
    barrier.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    barrier.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    vkCmdPipelineBarrier(vk.command, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &barrier);
    VkBufferImageCopy copy{};
    copy.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
    // gbuffer_msaa.vert ends at x = -0.2 NDC. Sample both sides of that edge.
    copy.imageOffset = { int32_t((extent.width * 2 + 2) / 5) - 1, int32_t(extent.height / 2) - 1, 0 };
    copy.imageExtent = { 2, 2, 1 };
    vkCmdCopyImageToBuffer(vk.command, resources.images[4], barrier.newLayout, vk.readback, 1, &copy);
    for (uint32_t i = 0; combined && i < 4; ++i)
    {
        if (!(input.reads.later & (1u << i)))
            continue;
        barrier.image = resources.images[i];
        barrier.oldLayout = GBufferInput::layout(i);
        barrier.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_INPUT_ATTACHMENT_READ_BIT;
        barrier.subresourceRange.aspectMask = i == 3 ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
        vkCmdPipelineBarrier(vk.command, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &barrier);
        copy.bufferOffset = (i + 1) * 16;
        copy.imageSubresource.aspectMask = barrier.subresourceRange.aspectMask;
        vkCmdCopyImageToBuffer(vk.command, barrier.image, barrier.newLayout, vk.readback, 1, &copy);
    }
    VkMemoryBarrier host{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
    host.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    host.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(vk.command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &host, 0, nullptr, 0, nullptr);
    const auto submit = [&]()
    {
        if (vk.traffic)
        {
            check(vkEndCommandBuffer(vk.command));
            VkSubmitInfo info{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
            VkPerformanceQuerySubmitInfoKHR perf{ VK_STRUCTURE_TYPE_PERFORMANCE_QUERY_SUBMIT_INFO_KHR };
            info.pNext = &perf;
            info.commandBufferCount = 1;
            info.pCommandBuffers = &vk.command;
            check(vkQueueSubmit(vk.queue, 1, &info, VK_NULL_HANDLE));
            return;
        }
        const auto counts = graphics.stats();
        if (rhi && (counts.passes != 1 || counts.passEnds != 1 || counts.subpassChanges != 1))
            throw std::runtime_error("NVRHI did not own the complete input attachment pass");
        if (rhi && counts.direct != 1)
            throw std::runtime_error("input lighting was not recorded by NVRHI");
        check(graphics.submit(vk.command, vk.queue, false));
    };
    submit();
    check(vkQueueWaitIdle(vk.queue));
    if (vk.traffic)
        vk.report_profile(combined, readers);
    check(vkMapMemory(vk.device, vk.readback_memory, 0, 80, 0, &data));
    std::array<uint8_t, 16> pixels{};
    std::memcpy(pixels.data(), data, pixels.size());
    std::array<uint8_t, 48> material{};
    float depth[4]{};
    if (combined && (input.reads.later & GBufferReads::Materials))
        std::memcpy(material.data(), static_cast<uint8_t*>(data) + 16, material.size());
    if (combined && (input.reads.later & GBufferReads::Depth))
        std::memcpy(depth, static_cast<uint8_t*>(data) + 64, sizeof(depth));
    vkUnmapMemory(vk.device, vk.readback_memory);
    if (combined && (input.reads.later & GBufferReads::Depth) && (depth[0] != .25f || depth[1] != .375f))
        throw std::runtime_error("late depth reader lost geometry");
    if (combined && (input.reads.later & GBufferReads::Materials) && (material[0] != 255 || material[18] != 255 || material[32] != 255 || material[36] != 0))
        throw std::runtime_error("late material reader lost geometry");
    // Geometry covers the left column. The right column retains the clear
    // albedo and gets only the half-intensity ambient light.
    for (unsigned row : { 0u, 8u })
        if (pixels[row] != 255 ||
            pixels[row + 1] ||
            pixels[row + 2] ||
            std::abs(int(pixels[row + 4]) - 32) > 1 ||
            std::abs(int(pixels[row + 5]) - 64) > 1 ||
            std::abs(int(pixels[row + 6]) - 96) > 1)
            throw std::runtime_error("input attachment lighting mismatch");
    if (combined && !vk.traffic)
    {
        // Exercise the runtime target allocator and its per-frame gate with a
        // synthetic qualifying pair, independently of the profiling run.
        GBufferCombineRequest request{};
        request.input = input;
        request.outputs = { resources.views[4] };
        request.workload = 1;
        request.measurement = {
            vk.device, key, extent, request.workload, { 3, 5 },
                { 2, 4 }
        };
        GBufferTargets targets;
        if (!targets.initialize(vk.physical, vk.device, extent, 1, VK_FORMAT_D32_SFLOAT, vk.memory, dispatch, vkCreateSampler, vkDestroySampler, error, nullptr,
                false, nullptr, nullptr, false, &request))
            throw std::runtime_error(error.c_str());
        const VkImageView views[]{ targets.albedo_view(0), targets.normal_view(0), targets.surface_view(0), targets.depth_view(0) };
        GBufferInput::update(vk.device, vkUpdateDescriptorSets, set, views, uniform,
            { resources.sampler, resources.views[5], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL });
        check(vkResetCommandBuffer(vk.command, 0));
        check(graphics.begin(vk.command, begin));
        FrameRecordingContext frame{ vk.command, VK_NULL_HANDLE, VK_NULL_HANDLE, extent, 0, 0 }, geometry;
        frame.prepass_color_view = resources.views[4];
        if (!targets.begin_combined(frame, geometry, input, request.workload))
            throw std::runtime_error("combined runtime target unavailable");
        auto* target = dispatch.targets.framebuffer(geometry.framebuffer);
        if (rhi)
        {
            auto* pass = dispatch.targets.pass(geometry.render_pass);
            if (!target ||
                !pass ||
                graphics.stats().ownedTargets != 1 ||
                target->GetRefCount() < 2 ||
                target->getNativeObject(nvrhi::ObjectTypes::XRay_VK_Framebuffer).integer != uint64_t(geometry.framebuffer) ||
                pass->getNativeObject(nvrhi::ObjectTypes::XRay_VK_RenderPass).integer != uint64_t(geometry.render_pass))
                throw std::runtime_error("NVRHI did not retain the runtime framebuffer");
            const auto& info = target->getFramebufferInfo();
            if (info.width != extent.width ||
                info.height != extent.height ||
                info.colorFormats.size() != 3 ||
                info.depthFormat != nvrhi::Format::D32 ||
                info.sampleCount != 1)
                throw std::runtime_error("NVRHI geometry attachment metadata mismatch");
        }
        vkCmdBindPipeline(vk.command, VK_PIPELINE_BIND_POINT_GRAPHICS, resources.pipelines[0]);
        vkCmdDraw(vk.command, 6, 1, 0, 0);
        if (!GBufferInput::record(commands, vkCmdNextSubpass, vk.command, extent, resources.pipelines[1], resources.layout, descriptor, VK_NULL_HANDLE, &light,
                sizeof(light)))
            throw std::runtime_error("runtime input attachment recording failed");
        targets.end(vk.command);
        submit();
        check(vkQueueWaitIdle(vk.queue));
        if (rhi)
        {
            if (target->GetRefCount() != 1)
                throw std::runtime_error("retired command list retained the framebuffer");
            // Simulate cancellation before the lighting callback. Closing the
            // list must advance and end the pass before ending the buffer.
            check(graphics.begin(vk.command, begin));
            frame.command_buffer = vk.command;
            if (!targets.begin_combined(frame, geometry, input, request.workload) || graphics.stats().passes != 1 || graphics.stats().subpassChanges != 0)
                throw std::runtime_error("cancelled pass setup failed");
            check(graphics.submit(vk.command, vk.queue, false));
            std::cout << "NVRHI closed an interrupted input attachment pass\n";
        }
    }
    return pixels;
}

VkResult VKAPI_PTR fake_image_format(VkPhysicalDevice, VkFormat format, VkImageType, VkImageTiling, VkImageUsageFlags, VkImageCreateFlags,
    VkImageFormatProperties* out)
{
    *out = {};
    out->sampleCounts = format == VK_FORMAT_R8G8B8A8_UNORM ? VK_SAMPLE_COUNT_2_BIT | VK_SAMPLE_COUNT_4_BIT : VK_SAMPLE_COUNT_2_BIT;
    return VK_SUCCESS;
}

VkResult VKAPI_PTR fake_create_render_pass2(VkDevice, const VkRenderPassCreateInfo2*, const VkAllocationCallbacks*, VkRenderPass*)
{
    return VK_SUCCESS;
}

void test_msaa_policy()
{
    VkPhysicalDeviceProperties properties{};
    properties.limits.framebufferStencilSampleCounts = VK_SAMPLE_COUNT_2_BIT;
    properties.limits.framebufferColorSampleCounts = properties.limits.framebufferDepthSampleCounts = VK_SAMPLE_COUNT_2_BIT | VK_SAMPLE_COUNT_4_BIT;
    VkPhysicalDeviceDepthStencilResolveProperties resolve{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_STENCIL_RESOLVE_PROPERTIES };
    resolve.supportedDepthResolveModes = VK_RESOLVE_MODE_MIN_BIT | VK_RESOLVE_MODE_SAMPLE_ZERO_BIT;
    resolve.supportedStencilResolveModes = VK_RESOLVE_MODE_SAMPLE_ZERO_BIT;
    GBufferMsaaConfig selected;
    xr_string error;
    auto physical = reinterpret_cast<VkPhysicalDevice>(uintptr_t(1));
    if (!negotiate_gbuffer_msaa(physical, properties, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_D32_SFLOAT, VK_SAMPLE_COUNT_4_BIT, fake_image_format, resolve,
            fake_create_render_pass2, selected, error) ||
        selected.samples != VK_SAMPLE_COUNT_2_BIT ||
        selected.depth_resolve != VK_RESOLVE_MODE_MIN_BIT ||
        selected.stencil_resolve != VK_RESOLVE_MODE_NONE)
        throw std::runtime_error(("MSAA sample or depth negotiation mismatch: " + error).c_str());
    if (!negotiate_gbuffer_msaa(physical, properties, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_D24_UNORM_S8_UINT, VK_SAMPLE_COUNT_4_BIT, fake_image_format, resolve,
            fake_create_render_pass2, selected, error) ||
        selected.depth_resolve != VK_RESOLVE_MODE_SAMPLE_ZERO_BIT ||
        selected.stencil_resolve != VK_RESOLVE_MODE_SAMPLE_ZERO_BIT)
        throw std::runtime_error(("MSAA depth/stencil resolve negotiation mismatch: " + error).c_str());
    resolve.independentResolveNone = VK_TRUE;
    if (!negotiate_gbuffer_msaa(physical, properties, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_D24_UNORM_S8_UINT, VK_SAMPLE_COUNT_4_BIT, fake_image_format, resolve,
            fake_create_render_pass2, selected, error) ||
        selected.depth_resolve != VK_RESOLVE_MODE_MIN_BIT ||
        selected.stencil_resolve != VK_RESOLVE_MODE_NONE)
        throw std::runtime_error(("MSAA independent depth resolve negotiation mismatch: " + error).c_str());
    resolve.supportedDepthResolveModes = 0;
    if (negotiate_gbuffer_msaa(physical, properties, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_D32_SFLOAT, VK_SAMPLE_COUNT_4_BIT, fake_image_format, resolve,
            fake_create_render_pass2, selected, error) ||
        selected.samples != VK_SAMPLE_COUNT_1_BIT)
        throw std::runtime_error("MSAA negotiation did not reject missing depth resolve");
}

void test_msaa_resolve(Device& vk, uint32_t instance_version, const FrameDispatch& dispatch)
{
    VkPhysicalDeviceProperties physical{};
    vkGetPhysicalDeviceProperties(vk.physical, &physical);
    if (instance_version < VK_API_VERSION_1_2 || physical.apiVersion < VK_API_VERSION_1_2)
        return;
    auto create = reinterpret_cast<PFN_vkCreateRenderPass2>(vkGetDeviceProcAddr(vk.device, "vkCreateRenderPass2"));
    if (!create)
        return;
    VkPhysicalDeviceDepthStencilResolveProperties resolve{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_STENCIL_RESOLVE_PROPERTIES };
    VkPhysicalDeviceProperties2 properties{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 };
    properties.pNext = &resolve;
    vkGetPhysicalDeviceProperties2(vk.physical, &properties);
    GBufferMsaaConfig config;
    xr_string error;
    if (!negotiate_gbuffer_msaa(vk.physical, physical, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_D32_SFLOAT, VK_SAMPLE_COUNT_4_BIT,
            vkGetPhysicalDeviceImageFormatProperties, resolve, create, config, error))
        return;
    const VkSampleCountFlagBits samples = config.samples;
    const VkResolveModeFlagBits depth_mode = config.depth_resolve;

    struct Resources
    {
        VkDevice device{};
        VkRenderPass pass{};
        VkFramebuffer framebuffer{};
        std::array<VkImage, 8> images{};
        std::array<VkImageView, 8> views{};
        std::array<VkDeviceMemory, 8> memory{};

        ~Resources()
        {
            if (framebuffer)
                vkDestroyFramebuffer(device, framebuffer, nullptr);
            for (auto view : views)
                if (view)
                    vkDestroyImageView(device, view, nullptr);
            for (auto image : images)
                if (image)
                    vkDestroyImage(device, image, nullptr);
            for (auto allocation : memory)
                if (allocation)
                    vkFreeMemory(device, allocation, nullptr);
            if (pass)
                vkDestroyRenderPass(device, pass, nullptr);
        }
    } resources;

    resources.device = vk.device;
    if (!create_msaa_gbuffer_render_pass(vk.device, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_D32_SFLOAT, samples,
            depth_mode, VK_RESOLVE_MODE_NONE, create, resources.pass, error))
        throw std::runtime_error(error.c_str());
    for (uint32_t i = 0; i < 8; ++i)
    {
        const bool is_depth = i % 4 == 3;
        VkImageCreateInfo image{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
        image.imageType = VK_IMAGE_TYPE_2D;
        image.format = is_depth ? VK_FORMAT_D32_SFLOAT : VK_FORMAT_R8G8B8A8_UNORM;
        image.extent = { 1, 1, 1 };
        image.mipLevels = image.arrayLayers = 1;
        image.samples = i < 4 ? samples : VK_SAMPLE_COUNT_1_BIT;
        image.tiling = VK_IMAGE_TILING_OPTIMAL;
        image.usage = (is_depth ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) |
            VK_IMAGE_USAGE_SAMPLED_BIT |
            (i >= 4 ? VK_IMAGE_USAGE_TRANSFER_SRC_BIT : 0);
        check(vkCreateImage(vk.device, &image, nullptr, &resources.images[i]));
        VkMemoryRequirements req{};
        vkGetImageMemoryRequirements(vk.device, resources.images[i], &req);
        uint32_t memory_type = UINT32_MAX;
        for (uint32_t n = 0; n < vk.memory.memoryTypeCount; ++n)
            if ((req.memoryTypeBits & (1u << n)) && (vk.memory.memoryTypes[n].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
            {
                memory_type = n;
                break;
            }
        if (memory_type == UINT32_MAX)
            throw std::runtime_error("MSAA image memory unavailable");
        VkMemoryAllocateInfo allocation{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
        allocation.allocationSize = req.size;
        allocation.memoryTypeIndex = memory_type;
        check(vkAllocateMemory(vk.device, &allocation, nullptr, &resources.memory[i]));
        check(vkBindImageMemory(vk.device, resources.images[i], resources.memory[i], 0));
        VkImageViewCreateInfo view{ VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
        view.image = resources.images[i];
        view.viewType = VK_IMAGE_VIEW_TYPE_2D;
        view.format = image.format;
        view.subresourceRange = { VkImageAspectFlags(is_depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT), 0, 1, 0, 1 };
        check(vkCreateImageView(vk.device, &view, nullptr, &resources.views[i]));
    }
    VkFramebufferCreateInfo framebuffer{ VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO };
    framebuffer.renderPass = resources.pass;
    framebuffer.attachmentCount = 8;
    framebuffer.pAttachments = resources.views.data();
    framebuffer.width = framebuffer.height = framebuffer.layers = 1;
    check(vkCreateFramebuffer(vk.device, &framebuffer, nullptr, &resources.framebuffer));
    check(vkResetCommandBuffer(vk.command, 0));
    VkCommandBufferBeginInfo begin{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    check(vkBeginCommandBuffer(vk.command, &begin));
    VkClearValue clear[4]{};
    clear[0].color = {
        { .25f, .5f, .75f, 1.f }
    };
    clear[3].depthStencil = { .375f, 0 };
    VkRenderPassBeginInfo render{ VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO };
    render.renderPass = resources.pass;
    render.framebuffer = resources.framebuffer;
    render.renderArea.extent = { 1, 1 };
    render.clearValueCount = 4;
    render.pClearValues = clear;
    vkCmdBeginRenderPass(vk.command, &render, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdEndRenderPass(vk.command);
    VkImageMemoryBarrier barriers[2]{};
    for (uint32_t i = 0; i < 2; ++i)
    {
        auto& barrier = barriers[i];
        barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        barrier.srcAccessMask = i ? VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT : VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        barrier.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.image = resources.images[i ? 7 : 4];
        barrier.subresourceRange = { VkImageAspectFlags(i ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT), 0, 1, 0, 1 };
    }
    vkCmdPipelineBarrier(vk.command,
        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 2, barriers);
    VkBufferImageCopy copy{};
    copy.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
    copy.imageExtent = { 1, 1, 1 };
    vkCmdCopyImageToBuffer(vk.command, resources.images[4], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, vk.readback, 1, &copy);
    copy.bufferOffset = 4;
    copy.imageSubresource.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
    vkCmdCopyImageToBuffer(vk.command, resources.images[7], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, vk.readback, 1, &copy);
    VkMemoryBarrier host{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
    host.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    host.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(vk.command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &host, 0, nullptr, 0, nullptr);
    check(vkEndCommandBuffer(vk.command));
    VkSubmitInfo submit{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &vk.command;
    check(vkQueueSubmit(vk.queue, 1, &submit, VK_NULL_HANDLE));
    check(vkQueueWaitIdle(vk.queue));
    void* data{};
    check(vkMapMemory(vk.device, vk.readback_memory, 0, 8, 0, &data));
    const auto* bytes = static_cast<const uint8_t*>(data);
    float resolved{};
    std::memcpy(&resolved, bytes + 4, sizeof(resolved));
    const bool correct =
        std::abs(int(bytes[0]) - 64) <= 1 && std::abs(int(bytes[1]) - 128) <= 1 && std::abs(int(bytes[2]) - 191) <= 1 && std::abs(resolved - .375f) < 1e-5f;
    vkUnmapMemory(vk.device, vk.readback_memory);
    if (!correct)
        throw std::runtime_error("multisample color/depth resolve mismatch");
    if (physical.limits.standardSampleLocations)
    {
        struct PipelineResources
        {
            VkDevice device{};
            VkShaderModule vertex{}, fragment{};
            VkPipelineLayout layout{};
            VkPipeline pipeline{};

            ~PipelineResources()
            {
                if (pipeline)
                    vkDestroyPipeline(device, pipeline, nullptr);
                if (layout)
                    vkDestroyPipelineLayout(device, layout, nullptr);
                if (vertex)
                    vkDestroyShaderModule(device, vertex, nullptr);
                if (fragment)
                    vkDestroyShaderModule(device, fragment, nullptr);
            }
        } graphics;

        graphics.device = vk.device;
        VkShaderModuleCreateInfo module{ VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
        module.pCode = gbuffer_msaa_test_shaders::Vertex;
        module.codeSize = sizeof(gbuffer_msaa_test_shaders::Vertex);
        check(vkCreateShaderModule(vk.device, &module, nullptr, &graphics.vertex));
        module.pCode = gbuffer_msaa_test_shaders::Fragment;
        module.codeSize = sizeof(gbuffer_msaa_test_shaders::Fragment);
        check(vkCreateShaderModule(vk.device, &module, nullptr, &graphics.fragment));
        VkPipelineLayoutCreateInfo layout{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
        check(vkCreatePipelineLayout(vk.device, &layout, nullptr, &graphics.layout));
        VkPipelineShaderStageCreateInfo stages[2]{};
        for (auto& stage : stages)
        {
            stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            stage.pName = "main";
        }
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].module = graphics.vertex;
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[1].module = graphics.fragment;
        VkPipelineVertexInputStateCreateInfo vi{ VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
        VkPipelineInputAssemblyStateCreateInfo ia{ VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO };
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkViewport viewport{ 0, 0, 1, 1, 0, 1 };
        VkRect2D scissor{
            { 0, 0 },
            { 1, 1 }
        };
        VkPipelineViewportStateCreateInfo vp{ VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO };
        vp.viewportCount = vp.scissorCount = 1;
        vp.pViewports = &viewport;
        vp.pScissors = &scissor;
        VkPipelineRasterizationStateCreateInfo raster{ VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO };
        raster.polygonMode = VK_POLYGON_MODE_FILL;
        raster.cullMode = VK_CULL_MODE_NONE;
        raster.lineWidth = 1.f;
        VkPipelineMultisampleStateCreateInfo multisample{ VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO };
        multisample.rasterizationSamples = samples;
        VkPipelineDepthStencilStateCreateInfo depth_state{ VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO };
        depth_state.depthTestEnable = depth_state.depthWriteEnable = VK_TRUE;
        depth_state.depthCompareOp = VK_COMPARE_OP_LESS;
        VkPipelineColorBlendAttachmentState colors[3]{};
        for (auto& color : colors)
            color.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        VkPipelineColorBlendStateCreateInfo blend{ VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO };
        blend.attachmentCount = 3;
        blend.pAttachments = colors;
        VkGraphicsPipelineCreateInfo pipeline{ VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO };
        pipeline.stageCount = 2;
        pipeline.pStages = stages;
        pipeline.pVertexInputState = &vi;
        pipeline.pInputAssemblyState = &ia;
        pipeline.pViewportState = &vp;
        pipeline.pRasterizationState = &raster;
        pipeline.pMultisampleState = &multisample;
        pipeline.pDepthStencilState = &depth_state;
        pipeline.pColorBlendState = &blend;
        pipeline.layout = graphics.layout;
        pipeline.renderPass = resources.pass;
        check(vkCreateGraphicsPipelines(vk.device, VK_NULL_HANDLE, 1, &pipeline, nullptr, &graphics.pipeline));
        check(vkResetCommandBuffer(vk.command, 0));
        check(vkBeginCommandBuffer(vk.command, &begin));
        clear[0].color = {
            { 0, 0, 0, 0 }
        };
        clear[3].depthStencil = { 1.f, 0 };
        vkCmdBeginRenderPass(vk.command, &render, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindPipeline(vk.command, VK_PIPELINE_BIND_POINT_GRAPHICS, graphics.pipeline);
        vkCmdDraw(vk.command, 6, 1, 0, 0);
        vkCmdEndRenderPass(vk.command);
        vkCmdPipelineBarrier(vk.command,
            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 2, barriers);
        copy.bufferOffset = 0;
        copy.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        vkCmdCopyImageToBuffer(vk.command, resources.images[4], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, vk.readback, 1, &copy);
        copy.bufferOffset = 4;
        copy.imageSubresource.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
        vkCmdCopyImageToBuffer(vk.command, resources.images[7], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, vk.readback, 1, &copy);
        vkCmdPipelineBarrier(vk.command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &host, 0, nullptr, 0, nullptr);
        check(vkEndCommandBuffer(vk.command));
        check(vkQueueSubmit(vk.queue, 1, &submit, VK_NULL_HANDLE));
        check(vkQueueWaitIdle(vk.queue));
        check(vkMapMemory(vk.device, vk.readback_memory, 0, 8, 0, &data));
        bytes = static_cast<const uint8_t*>(data);
        std::memcpy(&resolved, bytes + 4, sizeof(resolved));
        const bool partial = bytes[0] > 0 && bytes[0] < 255 && (depth_mode != VK_RESOLVE_MODE_MIN_BIT || std::abs(resolved - .25f) < 1e-5f);
        vkUnmapMemory(vk.device, vk.readback_memory);
        if (!partial)
            throw std::runtime_error("MSAA geometry coverage or depth resolve mismatch");
    }
    GBufferTargets targets;
    for (bool forward : { false, true })
    {
        const auto initialize = [&](bool readback)
        {
            if (forward)
                return targets.initialize_forward_depth(vk.physical, vk.device, { 2, 2 }, 1, VK_FORMAT_D32_SFLOAT, vk.memory, dispatch, vkCreateSampler,
                    vkDestroySampler, error, nullptr, readback, &config, nullptr);
            return targets.initialize(vk.physical, vk.device, { 2, 2 }, 1, VK_FORMAT_D32_SFLOAT, vk.memory, dispatch, vkCreateSampler, vkDestroySampler, error,
                nullptr, readback, &config);
        };
        if (!initialize(true))
            throw std::runtime_error(error.c_str());
        if (targets.samples() != samples)
            throw std::runtime_error("G-buffer multisample count mismatch");
        check(vkResetCommandBuffer(vk.command, 0));
        check(vkBeginCommandBuffer(vk.command, &begin));
        FrameRecordingContext frame{
            vk.command, VK_NULL_HANDLE, VK_NULL_HANDLE, { 2, 2 },
               0, 0
        },
            geometry;
        if (!targets.begin(frame, geometry))
            throw std::runtime_error("multisample G-buffer did not begin");
        if (dispatch.compute_device)
        {
            auto* target = dispatch.targets.framebuffer(geometry.framebuffer);
            if (!target || target->getFramebufferInfo().sampleCount != uint32_t(samples))
                throw std::runtime_error("NVRHI multisample metadata mismatch");
        }
        VkClearAttachment clear_depth{};
        clear_depth.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
        clear_depth.clearValue.depthStencil = { .625f, 0 };
        VkClearRect rectangle{};
        rectangle.rect.extent = { 1, 2 };
        rectangle.layerCount = 1;
        vkCmdClearAttachments(vk.command, 1, &clear_depth, 1, &rectangle);
        targets.end(vk.command);
        if (targets.depth_copy_needed(frame.image_index, false) || targets.sampled_depth_image(0) != targets.depth_image(0))
            throw std::runtime_error("multisample depth resolve is not directly sampleable");
        VkImageMemoryBarrier read{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER };
        read.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        read.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        read.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        read.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        read.srcQueueFamilyIndex = read.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        read.image = targets.sampled_depth_image(0);
        read.subresourceRange = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 };
        vkCmdPipelineBarrier(vk.command, VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
            0, 0, nullptr, 0, nullptr, 1, &read);
        VkBufferImageCopy depth_copy{};
        depth_copy.imageSubresource = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1 };
        depth_copy.imageExtent = { 2, 2, 1 };
        vkCmdCopyImageToBuffer(vk.command, targets.sampled_depth_image(0), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, vk.readback, 1, &depth_copy);
        vkCmdPipelineBarrier(vk.command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &host, 0, nullptr, 0, nullptr);
        check(vkEndCommandBuffer(vk.command));
        check(vkQueueSubmit(vk.queue, 1, &submit, VK_NULL_HANDLE));
        check(vkQueueWaitIdle(vk.queue));
        check(vkMapMemory(vk.device, vk.readback_memory, 0, 4 * sizeof(float), 0, &data));
        const auto* depths = static_cast<const float*>(data);
        bool correct_depth = true;
        for (uint32_t i = 0; i < 4; ++i)
            correct_depth &= std::abs(depths[i] - (i % 2 ? 1.f : .625f)) < 1e-5f;
        vkUnmapMemory(vk.device, vk.readback_memory);
        if (!correct_depth)
            throw std::runtime_error("multisample G-buffer depth preservation mismatch");
        targets.destroy();
        if (!initialize(false))
            throw std::runtime_error(("multisample scene depth targets: " + error).c_str());
        if (targets.scene_depth_image(0) == targets.graph_attachment_image(0, forward ? 0 : 3))
            throw std::runtime_error("scene depth aliases sampled G-buffer depth");
        check(vkResetCommandBuffer(vk.command, 0));
        check(vkBeginCommandBuffer(vk.command, &begin));
        frame.graphics_queue_flags = VK_QUEUE_GRAPHICS_BIT;
        if (!targets.begin(frame, geometry))
            throw std::runtime_error("multisample scene depth prepass failed to begin");
        targets.end(vk.command);
        if (!targets.copy_scene_depth(frame))
            throw std::runtime_error("multisample scene depth copy failed");
        check(vkEndCommandBuffer(vk.command));
        check(vkQueueSubmit(vk.queue, 1, &submit, VK_NULL_HANDLE));
        check(vkQueueWaitIdle(vk.queue));
        targets.destroy();
    }
    std::cout << physical.deviceName << ": multisampled G-buffer color and depth resolve passed\n";
}
} // namespace

int main(int argc, char** argv)
try
{
    test_msaa_policy();
    Device vk;
    VulkanKernelQueue graphics;
    VkApplicationInfo application{ VK_STRUCTURE_TYPE_APPLICATION_INFO };
    uint32_t loader_version = VK_API_VERSION_1_0;
    auto enumerate_version = reinterpret_cast<PFN_vkEnumerateInstanceVersion>(vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkEnumerateInstanceVersion"));
    if (enumerate_version)
        check(enumerate_version(&loader_version));
    application.apiVersion = std::min(loader_version, uint32_t(VK_API_VERSION_1_2));
    VkInstanceCreateInfo instance_info{ VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
    instance_info.pApplicationInfo = &application;
    check(vkCreateInstance(&instance_info, nullptr, &vk.instance));
    uint32_t count{};
    check(vkEnumeratePhysicalDevices(vk.instance, &count, nullptr));
    if (!count)
        return 77;
    xr_vector<VkPhysicalDevice> devices(count);
    check(vkEnumeratePhysicalDevices(vk.instance, &count, devices.data()));
    const int selected = argc > 1 ? std::stoi(argv[1]) : -1;
    uint32_t family = UINT32_MAX;
    for (size_t index = 0; index < devices.size(); ++index)
    {
        if (selected >= 0 && size_t(selected) != index)
            continue;
        VkFormatProperties color{}, depth{};
        vkGetPhysicalDeviceFormatProperties(devices[index], VK_FORMAT_R8G8B8A8_UNORM, &color);
        vkGetPhysicalDeviceFormatProperties(devices[index], VK_FORMAT_D32_SFLOAT, &depth);
        const VkFormatFeatureFlags color_needed = VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
        const VkFormatFeatureFlags depth_needed = VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
        if ((color.optimalTilingFeatures & color_needed) != color_needed || (depth.optimalTilingFeatures & depth_needed) != depth_needed)
            continue;
        uint32_t families{};
        vkGetPhysicalDeviceQueueFamilyProperties(devices[index], &families, nullptr);
        xr_vector<VkQueueFamilyProperties> queues(families);
        vkGetPhysicalDeviceQueueFamilyProperties(devices[index], &families, queues.data());
        for (uint32_t i = 0; i < families; ++i)
            if (queues[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)
            {
                vk.physical = devices[index];
                family = i;
                vk.timestamp_bits = queues[i].timestampValidBits;
                break;
            }
        if (vk.physical)
            break;
    }
    if (!vk.physical)
        return 77;
    float priority = 1.f;
    VkDeviceQueueCreateInfo queue_info{ VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO };
    queue_info.queueFamilyIndex = family;
    queue_info.queueCount = 1;
    queue_info.pQueuePriorities = &priority;
    VkDeviceCreateInfo device_info{ VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO };
    device_info.queueCreateInfoCount = 1;
    device_info.pQueueCreateInfos = &queue_info;
    const bool profile = argc > 2 && !std::strcmp(argv[2], "--profile");
    if (!profile && !graphics.configure(vk.physical, device_info))
        return 77;
    const char* extension = VK_KHR_PERFORMANCE_QUERY_EXTENSION_NAME;
    VkPhysicalDevicePerformanceQueryFeaturesKHR features{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PERFORMANCE_QUERY_FEATURES_KHR };
    if (profile)
    {
        features.performanceCounterQueryPools = VK_TRUE;
        device_info.enabledExtensionCount = 1;
        device_info.ppEnabledExtensionNames = &extension;
        device_info.pNext = &features;
    }
    check(vkCreateDevice(vk.physical, &device_info, nullptr, &vk.device));
    if (profile)
        vk.setup_profile(family);
    vkGetDeviceQueue(vk.device, family, 0, &vk.queue);
    vkGetPhysicalDeviceMemoryProperties(vk.physical, &vk.memory);
    VkCommandPoolCreateInfo pool_info{ VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
    pool_info.queueFamilyIndex = family;
    pool_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    check(vkCreateCommandPool(vk.device, &pool_info, nullptr, &vk.pool));
    VkCommandBufferAllocateInfo command_info{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
    command_info.commandPool = vk.pool;
    command_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    command_info.commandBufferCount = 1;
    check(vkAllocateCommandBuffers(vk.device, &command_info, &vk.command));
    {
        const OpaquePoolDispatch dispatch{ vkCreateCommandPool, vkDestroyCommandPool, vkResetCommandPool, vkAllocateCommandBuffers, vkCreateDescriptorPool,
            vkDestroyDescriptorPool, vkResetDescriptorPool, vkAllocateDescriptorSets };
        VkDescriptorSetLayoutBinding binding{ 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT };
        VkDescriptorSetLayoutCreateInfo info{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
        info.bindingCount = 1;
        info.pBindings = &binding;
        VkDescriptorSetLayout layout{};
        check(vkCreateDescriptorSetLayout(vk.device, &info, nullptr, &layout));
        OpaqueFramePools pools;
        for (uint32_t count : { 1u, 2u, 1u })
        {
            pools.retire(vk.device, family, dispatch);
            if (!pools.prepare(2))
                throw std::runtime_error("worker preparation failed");
            VkCommandBuffer secondary[2]{};
            VkCommandBufferInheritanceInfo inheritance{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO };
            VkCommandBufferBeginInfo begin{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
            begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            begin.pInheritanceInfo = &inheritance;
            for (uint32_t i = 0; i < 2; ++i)
            {
                auto* worker = pools.claim(i);
                VkDescriptorPoolSize size{ binding.descriptorType, count };
                VkDescriptorSetLayout layouts[]{ layout, layout };
                VkDescriptorSet sets[2]{};
                if (!worker || !worker->temporary_sets(&size, 1, layouts, count, sets) || worker->temporary_sets(&size, 1, layouts, count, sets))
                    throw std::runtime_error("invalid worker descriptor allocation");
                secondary[i] = worker->command();
                check(vkBeginCommandBuffer(secondary[i], &begin));
                check(vkEndCommandBuffer(secondary[i]));
            }
            pools.seal();
            begin.pInheritanceInfo = nullptr;
            check(vkBeginCommandBuffer(vk.command, &begin));
            vkCmdExecuteCommands(vk.command, 2, secondary);
            check(vkEndCommandBuffer(vk.command));
            VkSubmitInfo submit{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
            submit.commandBufferCount = 1;
            submit.pCommandBuffers = &vk.command;
            check(vkQueueSubmit(vk.queue, 1, &submit, VK_NULL_HANDLE));
            check(vkQueueWaitIdle(vk.queue));
            check(vkResetCommandBuffer(vk.command, 0));
        }
        pools.destroy();
        vkDestroyDescriptorSetLayout(vk.device, layout, nullptr);
    }
    VkBufferCreateInfo buffer_info{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
    buffer_info.size = 5 * 4 * sizeof(float);
    buffer_info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    check(vkCreateBuffer(vk.device, &buffer_info, nullptr, &vk.readback));
    VkMemoryRequirements requirements{};
    vkGetBufferMemoryRequirements(vk.device, vk.readback, &requirements);
    vk.readback_memory = vk.host_memory(requirements);
    check(vkBindBufferMemory(vk.device, vk.readback, vk.readback_memory, 0));

    FrameDispatch dispatch{};
    dispatch.get_format_properties = vkGetPhysicalDeviceFormatProperties;
    dispatch.create_image = vkCreateImage;
    dispatch.destroy_image = vkDestroyImage;
    dispatch.get_image_memory_requirements = vkGetImageMemoryRequirements;
    dispatch.allocate_memory = vkAllocateMemory;
    dispatch.free_memory = vkFreeMemory;
    dispatch.bind_image_memory = vkBindImageMemory;
    dispatch.create_image_view = vkCreateImageView;
    dispatch.destroy_image_view = vkDestroyImageView;
    dispatch.create_framebuffer = vkCreateFramebuffer;
    dispatch.destroy_framebuffer = vkDestroyFramebuffer;
    dispatch.create_render_pass = vkCreateRenderPass;
    dispatch.destroy_render_pass = vkDestroyRenderPass;
    dispatch.cmd_begin_render_pass = vkCmdBeginRenderPass;
    dispatch.cmd_end_render_pass = vkCmdEndRenderPass;
    dispatch.cmd_pipeline_barrier = vkCmdPipelineBarrier;
    dispatch.cmd_copy_image = vkCmdCopyImage;
    auto* rhi = profile ? nullptr : graphics.initialize(vk.instance, vk.physical, vk.device, vk.queue, family);
    const auto reference = check_input_lighting(vk, dispatch, false, 0);
    dispatch.targets.initialize(rhi);
    dispatch.compute_device = rhi;
    const auto checkRetired = [&]
    {
        if (dispatch.targets.framebufferCount() || dispatch.targets.passCount())
            throw std::runtime_error("NVRHI still owns destroyed G-buffer targets");
    };
    for (uint32_t readers : { 0u, uint32_t(GBufferReads::Water), uint32_t(GBufferReads::LocalLights) })
        if (check_input_lighting(vk, dispatch, true, readers, rhi) != reference)
            throw std::runtime_error("input attachments changed sampled lighting");
    if (profile)
    {
        // Alternate order after warm-up to expose first-use and clock bias.
        for (unsigned pair = 0; pair < 10; ++pair)
            for (bool combined : { bool(pair & 1), !bool(pair & 1) })
                if (check_input_lighting(vk, dispatch, combined, 0) != reference)
                    throw std::runtime_error("profiled lighting differs from reference");
    }
    FrameImagePool image_pool;
    if (!image_pool.initialize(vk.device, vk.memory,
            { vkCreateImage, vkDestroyImage, vkGetImageMemoryRequirements, vkAllocateMemory, vkFreeMemory, vkBindImageMemory }))
        throw std::runtime_error("G-buffer image pool initialization failed");
    GBufferTargets targets;
    xr_string error;
    const auto rebuild = [&]
    {
        if (!targets.initialize(vk.physical, vk.device, { 2, 2 }, 1, VK_FORMAT_D32_SFLOAT, vk.memory, dispatch, vkCreateSampler, vkDestroySampler, error,
                &image_pool, true))
            throw std::runtime_error(error.c_str());
    };
    rebuild();
    const auto verify_depth = [&](float depth)
    {
        check(vkResetCommandBuffer(vk.command, 0));
        VkCommandBufferBeginInfo begin{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        check(vkBeginCommandBuffer(vk.command, &begin));
        FrameRecordingContext frame{
            vk.command, VK_NULL_HANDLE, VK_NULL_HANDLE, { 2, 2 },
               0, 0
        };
        FrameRecordingContext geometry;
        if (!targets.begin(frame, geometry))
            throw std::runtime_error("G-buffer render pass did not begin");
        VkClearAttachment clear{};
        clear.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
        clear.clearValue.depthStencil = { depth, 0 };
        VkClearRect rect{};
        rect.rect.extent = { 1, 2 };
        rect.layerCount = 1;
        vkCmdClearAttachments(vk.command, 1, &clear, 1, &rect);
        targets.end(vk.command);
        if (!targets.copy_depth(frame))
            throw std::runtime_error("G-buffer depth graph copy failed");
        VkImageMemoryBarrier read{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER };
        read.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        read.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        read.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        read.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        read.srcQueueFamilyIndex = read.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        read.image = targets.sampled_depth_image(0);
        read.subresourceRange = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 };
        vkCmdPipelineBarrier(vk.command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &read);
        VkBufferImageCopy copy{};
        copy.imageSubresource = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1 };
        copy.imageExtent = { 2, 2, 1 };
        vkCmdCopyImageToBuffer(vk.command, targets.sampled_depth_image(0), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, vk.readback, 1, &copy);
        check(vkEndCommandBuffer(vk.command));
        VkSubmitInfo submit{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &vk.command;
        check(vkQueueSubmit(vk.queue, 1, &submit, VK_NULL_HANDLE));
        check(vkQueueWaitIdle(vk.queue));
        void* mapped{};
        check(vkMapMemory(vk.device, vk.readback_memory, 0, 4 * sizeof(float), 0, &mapped));
        const auto* values = static_cast<const float*>(mapped);
        for (uint32_t pixel = 0; pixel < 4; ++pixel)
        {
            const float expected = pixel % 2 == 0 ? depth : 1.f;
            if (std::abs(values[pixel] - expected) > 1e-5f)
                throw std::runtime_error("G-buffer depth copy mismatch at pixel " + std::to_string(pixel) + ": got " + std::to_string(values[pixel]));
        }
        vkUnmapMemory(vk.device, vk.readback_memory);
    };
    for (float depth : { 0.25f, 0.75f })
        verify_depth(depth);
    const VkImage reused = targets.sampled_depth_image(0);
    targets.destroy();
    checkRetired();
    rebuild();
    if (targets.sampled_depth_image(0) != reused)
        throw std::runtime_error("G-buffer depth image was not reused after GPU-idle rebuild");
    targets.destroy();
    if (!targets.initialize_forward_depth(vk.physical, vk.device, { 2, 2 }, 1, VK_FORMAT_D32_SFLOAT, vk.memory, dispatch, vkCreateSampler, vkDestroySampler,
            error, &image_pool, true))
        throw std::runtime_error(error.c_str());
    if (targets.normal_image(0) || targets.surface_image(0) || targets.albedo_image(0))
        throw std::runtime_error("Forward+ allocated a material attachment");
    for (float depth : { 0.375f, 0.875f })
        verify_depth(depth);
    targets.destroy();
    std::cout << "Forward+ depth-only readback passed\n";
    image_pool.reset();
    checkRetired();
    test_msaa_resolve(vk, application.apiVersion, dispatch);
    checkRetired();
    return 0;
}
catch (const std::exception& e)
{
    std::cerr << e.what() << std::endl;
    return 1;
}
