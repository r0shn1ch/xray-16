#include "LightGrid.h"
#include "xrCommon/xr_string.h"
#include "NvrhiCommands.h"
#include "LightGridShaders.h"
#include "DeferredShaders.h"
#include "NvrhiDeferred.h"
#include "FrameImageGraph.h"
#include "xrCommon/xr_vector.h"
#include <cstring>
#include <algorithm>

namespace xray::render::vulkan
{
namespace
{
struct alignas(16) PointRecord
{
    float position[4], color[4];
    int32_t rectangle[4];
};

struct alignas(16) LightData
{
    float inverse[16];
    uint32_t shape[4];
    LightGridDepth depth;
    PointRecord points[LOCAL_LIGHT_CAPACITY];
};

static_assert(offsetof(LightData, points) == 112 && sizeof(PointRecord) == 48);
} // namespace

bool LightGrid::initialize(VkDevice device, PFN_vkGetDeviceProcAddr get, VkRenderPass pass, VkDescriptorSetLayout gbuffer,
    const VkPhysicalDeviceMemoryProperties& memory, const BufferResourceDispatch& buffers, const ScenePassDispatch& graphics,
    const ShaderModuleDispatch& shaders, PFN_vkCmdPipelineBarrier barrier, xr_string& error, VkRenderPass color_lighting_pass, bool profile)
{
    destroy();
    m_device = device;
    m_vk = graphics;
    if (m_vk.scene_device)
        m_vk.deferred_pipelines = rhi_commands::makeDeferredPipelines(*m_vk.scene_device);
    m_memory = memory;
    m_buffers = buffers;
    m_barrier = barrier;
    const auto fail = [&](pcstr reason)
    {
        error = reason;
        destroy();
        return false;
    };
    if (!m_barrier)
        return fail("light grid compute procedures unavailable");
    const VkDescriptorSetLayoutBinding bindings[]{
        { 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr },
        { 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr },
        { 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,                               VK_SHADER_STAGE_FRAGMENT_BIT, nullptr }
    };
    VkDescriptorSetLayoutCreateInfo si{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    si.bindingCount = profile ? 3 : 2;
    si.pBindings = bindings;
    if (!m_sets.initialize(m_vk.scene_device, m_device, get, si, uint32_t(m_images.size()), 0))
        return fail("light grid descriptor allocation failed");
    const VkDescriptorSetLayout layouts[]{ gbuffer, m_sets.pipelineLayoutBinding() };
    VkPipelineLayoutCreateInfo li{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
    li.setLayoutCount = 2;
    li.pSetLayouts = layouts;
    if (rhi_commands::createLayout(m_vk, m_device, li, &m_layout, m_sets.ownedLayout()) != VK_SUCCESS)
        return fail("light grid pipeline layout failed");
    ShaderModule vertex, fragment;
    if (!vertex.initialize(device, shaders, deferred_shaders::LightVertex, sizeof(deferred_shaders::LightVertex), error) ||
        !fragment.initialize(device, shaders, light_grid_shaders::Shade, sizeof(light_grid_shaders::Shade), error))
    {
        destroy();
        return false;
    }
    if (!m_cull.initialize(m_vk.scene_device, m_device, get, m_vk.pipeline_cache, m_sets, 0, light_grid_shaders::Cull, sizeof(light_grid_shaders::Cull), error,
            gbuffer))
    {
        const xr_string reason = "light grid compute pipeline: " + error;
        error = reason;
        destroy();
        return false;
    }
    VkPipelineShaderStageCreateInfo stages[]{
        { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,   VK_SHADER_STAGE_VERTEX_BIT,   vertex.handle(), "main", nullptr },
        { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fragment.handle(), "main", nullptr }
    };
    VkPipelineVertexInputStateCreateInfo vi{ VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
    VkPipelineInputAssemblyStateCreateInfo ia{ VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO };
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo vp{ VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO };
    vp.viewportCount = vp.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo rs{ VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO };
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.lineWidth = 1;
    VkPipelineMultisampleStateCreateInfo ms{ VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO };
    ms.rasterizationSamples = graphics.gbuffer_samples;
    VkPipelineColorBlendAttachmentState attachment{};
    attachment.blendEnable = VK_TRUE;
    attachment.srcColorBlendFactor = attachment.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
    attachment.srcAlphaBlendFactor = attachment.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    attachment.colorBlendOp = attachment.alphaBlendOp = VK_BLEND_OP_ADD;
    attachment.colorWriteMask = 15;
    VkPipelineColorBlendStateCreateInfo blend{ VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO };
    blend.attachmentCount = 1;
    blend.pAttachments = &attachment;
    const VkDynamicState states[]{ VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
    VkPipelineDynamicStateCreateInfo dynamic{ VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO };
    dynamic.dynamicStateCount = 2;
    dynamic.pDynamicStates = states;
    VkGraphicsPipelineCreateInfo gp{ VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO };
    gp.stageCount = 2;
    gp.pStages = stages;
    gp.pVertexInputState = &vi;
    gp.pInputAssemblyState = &ia;
    gp.pViewportState = &vp;
    gp.pRasterizationState = &rs;
    gp.pMultisampleState = &ms;
    gp.pColorBlendState = &blend;
    gp.pDynamicState = &dynamic;
    VkPipelineDepthStencilStateCreateInfo depth{ VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO };
    gp.pDepthStencilState = &depth;
    gp.layout = m_layout;
    gp.renderPass = pass;
    if (rhi_commands::createDeferred(m_vk, m_device, gp, m_shade) != VK_SUCCESS)
        return fail("light grid shade pipeline failed");
    if (color_lighting_pass)
    {
        gp.renderPass = color_lighting_pass;
        if (rhi_commands::createDeferred(m_vk, m_device, gp, m_color_shade) != VK_SUCCESS)
            return fail("color-only light grid shade pipeline failed");
    }
    ShaderModule diagnostic;
    if (profile && diagnostic.initialize(device, shaders, light_grid_shaders::Profile, sizeof(light_grid_shaders::Profile), error))
    {
        stages[1].module = diagnostic.handle();
        gp.renderPass = pass;
        if (rhi_commands::createDeferred(m_vk, m_device, gp, m_profile) != VK_SUCCESS)
            m_profile = VK_NULL_HANDLE;
        if (color_lighting_pass)
        {
            gp.renderPass = color_lighting_pass;
            if (rhi_commands::createDeferred(m_vk, m_device, gp, m_color_profile) != VK_SUCCESS)
                m_color_profile = VK_NULL_HANDLE;
        }
    }
    error.clear();
    return true;
}

bool LightGrid::read_counters(uint32_t slot, uint32_t index, Counters& counters, xr_string& error)
{
    if (index >= m_images.size() || m_images[index].profile_slot != slot || slot == UINT32_MAX)
        return false;
    auto& image = m_images[index];
    image.profile_slot = UINT32_MAX;
    return image.counters.read(0, &counters, sizeof(counters), error);
}

bool LightGrid::prepare(const FrameRecordingContext& frame, const xr_vector<LocalLightUniform>& lights, const xr_vector<VkRect2D>& scissors, xr_string& error,
    bool sample, LightGridDepth depth, uint32_t max_storage_range)
{
    if (frame.image_index >= m_images.size() || lights.size() != scissors.size())
    {
        error = "invalid light grid input";
        return false;
    }
    auto& image = m_images[frame.image_index];
    image.profile_slot = UINT32_MAX;
    image.count = 0;
    image.mask = 0;
    if (!m_device)
        return true;
    LightData data{};
    const uint32_t tiles_x = (frame.extent.width + TILE_SIZE - 1) / TILE_SIZE, tiles_y = (frame.extent.height + TILE_SIZE - 1) / TILE_SIZE;
    for (size_t i = 0; i < lights.size() && i < LOCAL_LIGHT_CAPACITY; ++i)
    {
        const auto& light = lights[i];
        if (light.color_type[3] >= .5f || light.shadow_params[2] >= .5f || light.shadow_params[3] >= .5f || light.debug_mode[0] > .5f || light.debug_mode[1] > 0.f)
            continue;
        auto& point = data.points[image.count++];
        std::copy_n(light.position_range, 4, point.position);
        std::copy_n(light.color_type, 4, point.color);
        const auto& rect = scissors[i];
        point.rectangle[0] = rect.offset.x;
        point.rectangle[1] = rect.offset.y;
        point.rectangle[2] = rect.offset.x + rect.extent.width;
        point.rectangle[3] = rect.offset.y + rect.extent.height;
        image.mask |= uint64_t{ 1 } << i;
    }
    if (image.count < 2)
    {
        image.count = 0;
        image.mask = 0;
        return true;
    }
    std::copy_n(lights[0].inverse_view_projection, 16, data.inverse);
    data.shape[0] = frame.extent.width;
    data.shape[1] = frame.extent.height;
    data.shape[2] = tiles_x;
    data.shape[3] = image.count;
    const VkDeviceSize cells = VkDeviceSize(tiles_x) * tiles_y;
    const VkDeviceSize planar_bytes = cells * 2 * sizeof(uint32_t);
    if (sizeof(data) > max_storage_range || planar_bytes > max_storage_range)
    {
        discard_frame(frame.image_index);
        error = "light grid exceeds maxStorageBufferRange";
        return false;
    }
    if (depth.layers() > 1)
    {
        // Estimate coverage from CPU scissors, without a GPU readback. Keep
        // the planar path for sparse screens and depth-coincident lights.
        std::array<uint64_t, 4> coverage{};
        uint64_t total = 0;
        for (uint32_t i = 0; i < image.count; ++i)
        {
            const auto& point = data.points[i];
            const auto& rect = point.rectangle;
            const auto& p = point.position;
            const auto& plane = depth.plane;
            const float center = p[0] * plane[0] + p[1] * plane[1] + p[2] * plane[2] + plane[3];
            const float radius = std::abs(p[3]);
            const auto area = uint64_t(rect[2] - rect[0]) * uint64_t(rect[3] - rect[1]);
            total += area;
            for (auto z = depth.layer(center - radius); z <= depth.layer(center + radius); ++z)
                coverage[z] += area;
        }
        const uint64_t busiest = *std::max_element(coverage.begin(), coverage.end());
        const uint64_t pixels = uint64_t(frame.extent.width) * frame.extent.height;
        if (!depth.worthwhile(image.count, planar_bytes, max_storage_range, total - busiest, pixels))
            depth = {};
    }
    data.depth = depth;
    VkDeviceSize tile_bytes = planar_bytes * depth.layers();
    constexpr uint32_t group_size = XRAY_VK_LIGHT_GRID_GROUP_SIZE;
    const uint32_t groups_x = (tiles_x + group_size - 1) / group_size;
    const uint32_t groups_y = (tiles_y + group_size - 1) / group_size;
    bool changed = false;
    if (!image.lights.handle())
    {
        if (!image.lights.initialize(m_device, sizeof(data), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, m_memory, m_buffers, error))
            return false;
        changed = true;
    }
    if (image.tiles.size() < tile_bytes)
    {
        const auto allocate_tiles = [&]
        {
            return image.tiles.initialize(m_device, tile_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, m_memory, m_buffers,
                error, true, VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT);
        };
        if (!allocate_tiles())
        {
            if (data.depth.layers() == 1)
                return false;
            data.depth = {};
            tile_bytes = planar_bytes;
            if (!allocate_tiles())
                return false;
            error.clear();
        }
        image.tiles_ready = false;
        changed = true;
    }
    if (changed)
    {
        m_sets.write(m_vk, frame.image_index,
            {
                { 0,      VkDescriptorBufferInfo{ image.lights.handle(), 0, sizeof(data) }, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER },
                { 1, VkDescriptorBufferInfo{ image.tiles.handle(), 0, image.tiles.size() }, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER }
        });
    }
    if (sample && (frame.lighting_without_depth ? m_color_profile : m_profile))
    {
        xr_string diagnostic_error;
        const Counters zero{};
        if ((image.counters.handle() ||
                image.counters.initialize(m_device, sizeof(zero), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, m_memory, m_buffers, diagnostic_error)) &&
            image.counters.write(0, &zero, sizeof(zero), diagnostic_error))
        {
            if (!image.counters_bound)
            {
                m_sets.write(m_vk, frame.image_index,
                    {
                        { 2, VkDescriptorBufferInfo{ image.counters.handle(), 0, sizeof(zero) }, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER }
                });
                image.counters_bound = true;
            }
            image.profile_slot = frame.frame_index;
        }
    }
    if (!image.lights.write(0, &data, sizeof(data), error))
        return false;
    image.extent = frame.extent;
    const bool use_async_compute = frame.compute_command_buffer != VK_NULL_HANDLE && frame.compute_submission_pass != FrameSubmissionGraph::INVALID_PASS;
    const VkCommandBuffer cull_command = use_async_compute ? frame.compute_command_buffer : frame.command_buffer;
    const FrameSubmissionGraph::Queue cull_queue = use_async_compute ? FrameSubmissionGraph::Queue::Compute : frame.command_queue;
    const VkQueueFlags cull_queue_flags = use_async_compute ? frame.compute_queue_flags : frame.command_queue_flags;
    FrameImageGraph graph(cull_queue);
    FrameImageGraph::BufferResource light_data, tiles, written_tiles;
    if (!graph.import_buffer(image.lights.handle(), 0, sizeof(data), BufferUse::HostWrite, light_data, error) ||
        !graph.import_buffer(image.tiles.handle(), 0, tile_bytes, image.tiles_ready ? BufferUse::FragmentRead : BufferUse::Undefined, tiles, error,
            FrameSubmissionGraph::Queue::Graphics, image.tiles_ready ? frame.previous_graphics_submission : 0, image.tiles.sharing_mode(),
            image.tiles.sharing_queue_families()))
        return false;
    const auto cull = graph.add_command_pass("cull point lights", cull_queue,
        [&](VkCommandBuffer recording_command)
        {
            m_cull.record(recording_command, m_sets.binding(frame.image_index), nullptr, groups_x, groups_y);
        });
    const auto shade = graph.add_pass("make light tiles visible to fragment shader", FrameSubmissionGraph::Queue::Graphics, {});
    if (!graph.read_buffer(cull, light_data, BufferUse::ComputeRead, error) ||
        !graph.write_buffer(cull, tiles, BufferUse::ComputeWrite, written_tiles, error) ||
        !graph.read_buffer(shade, written_tiles, BufferUse::FragmentRead, error))
        return false;
    ImageStateTracker image_states;
    if (use_async_compute && frame.submission_graph && frame.request_submission_command_buffer)
    {
        xr_vector<FrameImageGraph::QueueGroup> groups;
        xr_vector<FrameSubmissionGraph::Pass> submission_for_pass;
        if (!graph.generate_submission_groups(
                *frame.submission_graph,
                [&frame](FrameSubmissionGraph::Queue queue)
                {
                    if (queue == FrameSubmissionGraph::Queue::Compute)
                        return frame.compute_queue_family;
                    if (queue == FrameSubmissionGraph::Queue::Graphics)
                        return frame.graphics_queue_family;
                    return frame.copy_queue_family;
                },
                groups, submission_for_pass, error))
            return false;

        FrameImageGraph::ExecutionState execution;
        if (!graph.begin_execution(execution, error))
            return false;
        for (const FrameImageGraph::QueueGroup& group : groups)
        {
            const FrameSubmissionGraph::Pass submission = group.submission;
            VkCommandBuffer group_command = VK_NULL_HANDLE;
            if (submission == FrameSubmissionGraph::INVALID_PASS || !frame.request_submission_command_buffer(submission, group.queue, group_command, error))
                return false;
            const VkQueueFlags group_queue_flags = group.queue == FrameSubmissionGraph::Queue::Compute ? frame.compute_queue_flags :
                group.queue == FrameSubmissionGraph::Queue::Copy                                       ? frame.copy_queue_flags :
                                                                                                         frame.command_queue_flags;
            if (!graph.execute_group(group, group_command, image_states, execution, { m_barrier }, error, group_queue_flags, frame.semaphore_handoff))
                return false;
        }
    }
    else if (!graph.execute(cull_command, image_states, { m_barrier }, error, cull_queue_flags, use_async_compute && frame.semaphore_handoff, cull_queue))
        return false;
    image.tiles_ready = true;
    return true;
}

bool LightGrid::record(const FrameRecordingContext& frame, VkDescriptorSet gbuffer) const
{
    if (!count(frame.image_index))
        return true;
    const auto& image = m_images[frame.image_index];
    if (image.extent.width != frame.extent.width || image.extent.height != frame.extent.height)
        return false;
    const VkPipeline diagnostic = frame.lighting_without_depth ? m_color_profile : m_profile;
    const VkPipeline pipeline = image.profile_slot == frame.frame_index && diagnostic ? diagnostic : (frame.lighting_without_depth ? m_color_shade : m_shade);
    if (!pipeline)
        return false;
    if (frame.lighting_readback && pipeline == diagnostic)
        *frame.lighting_readback = image.counters.handle();
    rhi_commands::pipeline(m_vk.cmd_bind_pipeline, frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline, m_vk.deferred_pipelines.get());
    const VkViewport viewport{ 0, 0, float(frame.extent.width), float(frame.extent.height), 0, 1 };
    const VkRect2D scissor{
        { 0, 0 },
        frame.extent
    };
    rhi_commands::rasterRegion(m_vk.cmd_set_viewport, m_vk.cmd_set_scissor, frame.command_buffer, &viewport, &scissor);
    const auto grid = m_sets.binding(frame.image_index);
    const VkDescriptorSet sets[]{ gbuffer, grid.set };
    nvrhi::IBindingSet* owners[]{ nullptr, grid.owner };
    rhi_commands::sets(m_vk.cmd_bind_descriptor_sets, frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, m_layout, 0, 2, sets, 0, nullptr, owners);
    rhi_commands::draw(m_vk.cmd_draw, frame.command_buffer, 3, 1, 0, 0);
    return true;
}

bool LightGrid::contains(uint32_t image, uint32_t light) const
{
    return image < m_images.size() && light < LOCAL_LIGHT_CAPACITY && (m_images[image].mask & (uint64_t{ 1 } << light));
}

uint32_t LightGrid::count(uint32_t image) const
{
    return image < m_images.size() ? m_images[image].count : 0;
}

void LightGrid::destroy()
{
    if (!m_device)
        return;
    for (auto& image : m_images)
    {
        image.lights.destroy();
        image.tiles.destroy();
        image.counters.destroy();
        image = {};
    }
    if (m_profile)
        rhi_commands::destroyPipeline(m_vk, m_device, m_profile);
    if (m_color_profile)
        rhi_commands::destroyPipeline(m_vk, m_device, m_color_profile);
    m_profile = m_color_profile = VK_NULL_HANDLE;
    if (m_shade)
        rhi_commands::destroyPipeline(m_vk, m_device, m_shade);
    if (m_color_shade)
        rhi_commands::destroyPipeline(m_vk, m_device, m_color_shade);
    m_cull.destroy();
    if (m_layout)
        rhi_commands::destroyLayout(m_vk, m_device, m_layout);
    m_sets.clear();
    m_device = VK_NULL_HANDLE;
    m_vk.deferred_pipelines.reset();
    m_shade = m_color_shade = VK_NULL_HANDLE;
    m_layout = VK_NULL_HANDLE;
}
} // namespace xray::render::vulkan
