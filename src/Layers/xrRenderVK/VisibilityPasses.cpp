#include "xrEngine/stdafx.h"
#include "xrCommon/xr_string.h"
#include "VisibilityPasses.h"
#include "FrameImageGraph.h"
#include "GpuLevel.h"
#include "LevelModels.h"
#include "xrCommon/xr_vector.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace xray::render::vulkan
{
static_assert(sizeof(LevelVertex) == 64 && offsetof(LevelVertex, normal) == 12 && offsetof(LevelVertex, uv) == 24);

bool VisibilityPasses::initialize(VkDevice device, PFN_vkGetDeviceProcAddr get, const VkPhysicalDeviceLimits& limits, uint32_t slots, uint32_t batch_count,
    VkPipelineCache cache, const BindlessTextureTable& materials, const Source& source, xr_string& error, nvrhi::IDevice* rhi)
{
    m_slots = 0;
    if (!device ||
        !get ||
        !slots ||
        !batch_count ||
        batch_count > 512 / slots ||
        !materials.layout() ||
        !limits.maxComputeWorkGroupCount[0] ||
        !limits.maxComputeWorkGroupCount[1])
    {
        error = "invalid visibility compute limits";
        return false;
    }
    m_clear = reinterpret_cast<PFN_vkCmdClearColorImage>(get(device, "vkCmdClearColorImage"));
    m_barrier = reinterpret_cast<PFN_vkCmdPipelineBarrier>(get(device, "vkCmdPipelineBarrier"));
    m_device = device;
    m_create_view = reinterpret_cast<PFN_vkCreateImageView>(get(device, "vkCreateImageView"));
    m_destroy_view = reinterpret_cast<PFN_vkDestroyImageView>(get(device, "vkDestroyImageView"));
    if (!m_clear || !m_barrier || !m_create_view || !m_destroy_view)
    {
        error = "visibility image commands unavailable";
        return false;
    }
    const auto load = [&](StorageComputePass& pass, pcstr path, uint32_t set_count, uint32_t push_size, const xr_vector<StorageComputePass::Binding>& bindings,
                          VkDescriptorSetLayout external)
    {
        xr_vector<uint8_t> bytes;
        if (!source(path, bytes, error))
            return false;
        if (bytes.size() < 20 || bytes.size() % sizeof(uint32_t))
        {
            error = xr_string("invalid visibility shader: ") + path;
            return false;
        }
        xr_vector<uint32_t> words(bytes.size() / sizeof(uint32_t));
        std::memcpy(words.data(), bytes.data(), bytes.size());
        return pass.initialize(device, get, set_count, bindings, push_size, limits.maxStorageBufferRange, limits.maxUniformBufferRange, cache, words.data(),
            bytes.size(), error, external, rhi);
    };
    constexpr auto buffer = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    constexpr auto sampled = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    constexpr auto image = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    const uint32_t batch_slots = slots * batch_count;
    if (!load(m_raster, "vk/visibility_software_raster_alpha.cs.spv", batch_slots * 2, sizeof(visibility::SoftwareRasterParameters),
            {
                { 0,                                   image },
                { 1,                                  buffer },
                { 2,                                  buffer },
                { 3,                                  buffer },
                { 4,                                   image },
                { 5,                                  buffer },
                { 6, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER }
    },
            materials.layout()) ||
        !load(m_filter, "vk/visibility_forward.cs.spv", slots * 2, sizeof(uint32_t), { { 0, sampled }, { 1, buffer }, { 2, buffer } }, VK_NULL_HANDLE) ||
        !load(m_resolve, materials.cube_capacity() ? "vk/visibility_material_resolve_cube.cs.spv" : "vk/visibility_material_resolve.cs.spv", batch_slots,
            sizeof(visibility::MaterialResolveParameters),
            { { 0, sampled }, { 1, buffer }, { 2, buffer }, { 3, buffer }, { 5, image }, { 6, image }, { 7, image } }, materials.layout()))
    {
        m_raster.destroy();
        m_resolve.destroy();
        m_filter.destroy();
        return false;
    }
    m_max_dispatch = { std::min(limits.maxComputeWorkGroupCount[0], 65535u), std::min(limits.maxComputeWorkGroupCount[1], 65535u) };
    m_slots = slots;
    m_batch_count = batch_count;
    m_material_layout = materials.layout();
    return true;
}

bool VisibilityPasses::record(const FrameRecordingContext& frame, const GpuLevel& level, const Targets& targets, const visibility::Camera& camera,
    const float (&eye_and_steep)[4], const BindlessTextureTable& materials, const BufferResource& draw_mask, VkBufferView draw_mask_view, FrameImagePool& pool,
    framegraph::ResourceRetirement& retirement, xr_string& error) const
{
    const auto& batches = level.visibility_draw_ranges();
    VkDescriptorBufferInfo entries{};
    bool entries_host_written = false;
    if (!level.visibility_draw_entries(frame.frame_index, entries, entries_host_written, error))
        return false;
    const auto commands = level.visibility_camera_commands(frame.frame_index);
    const auto finite = [](float value)
    {
        return std::isfinite(value);
    };
    if (frame.frame_index >= m_slots ||
        frame.frame_index >= 32 ||
        batches.size() != m_batch_count ||
        !entries.buffer ||
        !commands.buffer ||
        !targets.extent.width ||
        !targets.extent.height ||
        targets.extent.width != frame.extent.width ||
        targets.extent.height != frame.extent.height ||
        !targets.id_sampler ||
        materials.layout() != m_material_layout ||
        !std::all_of(camera.view_projection, camera.view_projection + 16, finite) ||
        !std::all_of(eye_and_steep, eye_and_steep + 4, finite) ||
        !finite(camera.viewport.origin[0]) ||
        !finite(camera.viewport.origin[1]) ||
        !finite(camera.viewport.extent[0]) ||
        !finite(camera.viewport.extent[1]) ||
        camera.viewport.extent[0] <= 0.f ||
        camera.viewport.extent[1] <= 0.f)
    {
        error = "invalid visibility frame inputs";
        return false;
    }
    const auto draw_capacity = std::
        min<VkDeviceSize>({ commands.range / sizeof(VkDrawIndexedIndirectCommand), entries.range / sizeof(visibility::DrawEntry), visibility::ENTRY_COUNT_LIMIT });
    const auto dispatch_capacity = uint64_t(m_max_dispatch.width) * m_max_dispatch.height;
    const auto mask_capacity = draw_mask.size() / sizeof(uint32_t);
    for (const auto& batch : batches)
    {
        const uint64_t end = uint64_t(batch.first_draw) + batch.draw_count;
        if (!draw_mask_view || end > draw_capacity || batch.draw_count > dispatch_capacity || (batch.draw_count && (end + 31) / 32 > mask_capacity))
        {
            error = "visibility batch exceeds draw, mask, or dispatch capacity";
            return false;
        }
    }
    xr_vector<Geometry> geometry(batches.size());
    for (size_t i = 0; i < batches.size(); ++i)
    {
        auto& buffers = geometry[i];
        buffers.entries = entries;
        if (!level.visibility_geometry(batches[i].geometry_batch, buffers.vertices, buffers.indices))
        {
            error = "visibility geometry batch unavailable";
            return false;
        }
    }

    FrameImageGraph graph;
    ImageStateTracker states;
    using GraphBuffer = FrameImageGraph::BufferResource;
    GraphBuffer draw_entries, draw_commands, mask;
    const auto import_buffer = [&](const VkDescriptorBufferInfo& buffer, BufferUse use, GraphBuffer& resource)
    {
        return graph.import_buffer(buffer.buffer, buffer.offset, buffer.range, use, resource, error);
    };
    if (!import_buffer(entries, entries_host_written ? BufferUse::HostWrite : BufferUse::ComputeRead, draw_entries) ||
        !import_buffer(commands, BufferUse::IndirectAndComputeRead, draw_commands) ||
        !import_buffer({ draw_mask.handle(), 0, draw_mask.size() }, BufferUse::HostWrite, mask))
        return false;
    xr_vector<GraphBuffer> geometry_resources{ draw_entries };
    for (const auto& batch : geometry)
        for (const auto& buffer : { batch.vertices, batch.indices })
        {
            GraphBuffer resource;
            if (!import_buffer(buffer, BufferUse::ComputeRead, resource))
                return false;
            if (std::none_of(geometry_resources.begin(), geometry_resources.end(),
                    [resource](GraphBuffer existing)
                    {
                        return existing.index == resource.index;
                    }))
                geometry_resources.push_back(resource);
        }
    const auto read_geometry = [&](FrameImageGraph::Pass pass)
    {
        for (const auto resource : geometry_resources)
            if (!graph.read_buffer(pass, resource, BufferUse::ComputeRead, error))
                return false;
        return true;
    };
    constexpr VkImageSubresourceRange full_color{ VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
    FrameImageGraph::Resource ids, depth, base, normals, surface;
    VkImageCreateInfo id_info{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
    id_info.imageType = VK_IMAGE_TYPE_2D;
    id_info.format = VK_FORMAT_R32_UINT;
    id_info.extent = { targets.extent.width, targets.extent.height, 1 };
    id_info.mipLevels = id_info.arrayLayers = 1;
    id_info.samples = VK_SAMPLE_COUNT_1_BIT;
    id_info.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    const auto import = [&](const Target& target, FrameImageGraph::Resource& resource)
    {
        return target.view &&
            states.register_image(target.image, full_color, ImageUse::Undefined, error) &&
            graph.import_image(target.image, full_color, resource, error);
    };
    const bool direct = targets.filtered.buffer != VK_NULL_HANDLE;
    GraphBuffer filtered;
    if (direct &&
        (targets.filtered.range != commands.range ||
            (commands.range / sizeof(VkDrawIndexedIndirectCommand) + 63) / 64 > m_max_dispatch.width ||
            (targets.extent.width + 7) / 8 > m_max_dispatch.width ||
            (targets.extent.height + 7) / 8 > m_max_dispatch.height ||
            !import_buffer(targets.filtered, BufferUse::Undefined, filtered)))
        return false;
    // The full ID image is cleared before the first raster dispatch.
    if (!graph.declare_image(id_info, VK_IMAGE_ASPECT_COLOR_BIT, ids, error) ||
        !graph.allow_reuse(ids) ||
        !import(targets.depth, depth) ||
        (!direct && (!import(targets.base_color, base) || !import(targets.normals, normals) || !import(targets.surface, surface))))
        return false;

    const auto clear_pass = graph.add_command_pass("visibility buffer clear",
        [&](VkCommandBuffer command)
        {
            const VkClearColorValue zero{};
            VkClearColorValue far_depth{};
            far_depth.uint32[0] = 0x3f800000u;
            m_clear(command, graph.image_handle(ids), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1, &full_color);
            for (const auto target : { targets.base_color, targets.normals, targets.surface })
                if (target.image)
                    m_clear(command, target.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1, &full_color);
            m_clear(command, targets.depth.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &far_depth, 1, &full_color);
        });
    const auto clear_resource = [&](FrameImageGraph::Resource& resource)
    {
        return graph.write(clear_pass, resource, ImageUse::TransferDestination, resource, error);
    };
    if (!clear_resource(ids) || !clear_resource(depth) || (!direct && (!clear_resource(base) || !clear_resource(normals) || !clear_resource(surface))))
        return false;

    for (const auto phase : { RasterPhase::Depth, RasterPhase::Id })
    {
        const auto raster_pass = graph.add_checked_command_pass(phase == RasterPhase::Depth ? "visibility raster depth" : "visibility raster IDs",
            [&, phase](VkCommandBuffer command, xr_string& reason)
            {
                for (uint32_t batch = 0; batch < batches.size(); ++batch)
                {
                    const auto& range = batches[batch];
                    visibility::SoftwareRasterParameters params{ camera, range.first_draw, range.draw_count, 0, range.geometry_batch,
                        static_cast<uint32_t>(level.visibility_textures().size()) };
                    std::copy_n(eye_and_steep, 4, params.eye_and_steep);
                    if (!rasterize(command, frame.frame_index, batch, phase, geometry[batch], commands, draw_mask_view, materials, params,
                            graph.image_view(ids), targets.depth.view, reason))
                        return false;
                }
                return true;
            });
        if (!read_geometry(raster_pass) ||
            !graph.read_buffer(raster_pass, draw_commands, BufferUse::ComputeRead, error) ||
            !graph.read_buffer(raster_pass, mask, BufferUse::ComputeRead, error) ||
            !graph.read_write(raster_pass, ids, ids, error) ||
            !graph.read_write(raster_pass, depth, depth, error))
            return false;
    }

    if (direct)
    {
        for (uint32_t phase = 0; phase < 2; ++phase)
        {
            const auto pass = graph.add_checked_command_pass(phase ? "visibility enable draws" : "visibility copy draws",
                [&, phase](VkCommandBuffer cmd, xr_string& reason)
                {
                    const uint32_t initialize = 1 - phase;
                    const uint32_t count = static_cast<uint32_t>(commands.range / sizeof(VkDrawIndexedIndirectCommand));
                    return m_filter.record_mixed(cmd, frame.frame_index * 2 + phase,
                        {
                            commands, targets.filtered
                    },
                        { { targets.id_sampler, graph.image_view(ids), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL } }, &initialize,
                        phase ? (targets.extent.width + 7) / 8 : (count + 63) / 64, phase ? (targets.extent.height + 7) / 8 : 1, reason, VK_NULL_HANDLE,
                        VK_NULL_HANDLE, VK_NULL_HANDLE, 0, StorageComputePass::OutputBarrier::Caller);
                });
            if (!graph.read(pass, ids, ImageUse::ComputeSampled, error) || !graph.read_buffer(pass, draw_commands, BufferUse::ComputeRead, error))
                return false;
            if (phase == 0)
            {
                if (!graph.write_buffer(pass, filtered, BufferUse::ComputeWrite, filtered, error))
                    return false;
            }
            else if (!graph.read_write_buffer(pass, filtered, BufferUse::ComputeReadWrite, filtered, error))
                return false;
        }
        const auto ready = graph.add_pass("visibility indirect draws ready", [] {});
        if (!graph.read_buffer(ready, filtered, BufferUse::IndirectRead, error))
            return false;
    }
    else
    {
        const auto resolve_pass = graph.add_checked_command_pass("visibility material resolve",
            [&](VkCommandBuffer command, xr_string& reason)
            {
                const VkDescriptorImageInfo id_texture{ targets.id_sampler, graph.image_view(ids), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
                for (uint32_t batch = 0; batch < batches.size(); ++batch)
                {
                    const auto& range = batches[batch];
                    visibility::MaterialResolveParameters params{ camera, range.first_draw, range.draw_count,
                        static_cast<uint32_t>(level.visibility_textures().size()), range.geometry_batch };
                    std::copy_n(eye_and_steep, 4, params.eye_and_steep);
                    if (!resolve(command, frame.frame_index, batch, geometry[batch], id_texture, materials, targets.base_color.view, targets.normals.view,
                            targets.surface.view, targets.extent, params, reason))
                        return false;
                }
                return true;
            });
        if (!read_geometry(resolve_pass) ||
            !graph.read(resolve_pass, ids, ImageUse::ComputeSampled, error) ||
            !graph.read_write(resolve_pass, base, base, error) ||
            !graph.read_write(resolve_pass, normals, normals, error) ||
            !graph.read_write(resolve_pass, surface, surface, error))
            return false;
        const auto export_pass = graph.add_pass("visibility outputs ready", [] {});
        for (const auto resource : { depth, base, normals, surface })
            if (!graph.read(export_pass, resource, ImageUse::SampledGraphicsCompute, error))
                return false;
    }
    if (!graph.materialize_2d_image_views(pool, m_device, m_create_view, m_destroy_view, error))
        return false;
    const bool recorded = graph.execute(frame.command_buffer, states, { m_barrier }, error, frame.command_queue_flags, frame.semaphore_handoff,
        FrameSubmissionGraph::Queue::Graphics);
    // A failed pass can still leave commands referencing the ID image.
    graph.retire_allocations(retirement, 1u << frame.frame_index);
    return recorded;
}

bool VisibilityPasses::rasterize(VkCommandBuffer command, uint32_t slot, uint32_t batch, RasterPhase phase, const Geometry& geometry,
    const VkDescriptorBufferInfo& draw_commands, VkBufferView draw_mask, const BindlessTextureTable& materials, visibility::SoftwareRasterParameters parameters,
    VkImageView ids, VkImageView depth, xr_string& error) const
{
    const auto capacity = std::min<VkDeviceSize>({ draw_commands.range / sizeof(VkDrawIndexedIndirectCommand),
        geometry.entries.range / sizeof(visibility::DrawEntry), visibility::ENTRY_COUNT_LIMIT });
    if (slot >= m_slots ||
        batch >= m_batch_count ||
        materials.layout() != m_material_layout ||
        !materials.set() ||
        parameters.material_count > materials.capacity() ||
        parameters.first_draw > capacity ||
        parameters.draw_count > capacity - parameters.first_draw)
    {
        error = "invalid visibility draw range";
        return false;
    }
    if (!parameters.draw_count)
    {
        error.clear();
        return true;
    }
    const uint32_t work_groups = parameters.draw_count;
    const uint32_t groups_x = std::min(work_groups, m_max_dispatch.width);
    const uint32_t groups_y = (work_groups - 1) / groups_x + 1;
    if (groups_y > m_max_dispatch.height)
    {
        error = "visibility raster dispatch exceeds device limits";
        return false;
    }
    const xr_vector<VkDescriptorBufferInfo> buffers{ geometry.entries, geometry.indices, geometry.vertices, draw_commands };
    const xr_vector<VkDescriptorImageInfo> images{
        { VK_NULL_HANDLE,   ids, VK_IMAGE_LAYOUT_GENERAL },
        { VK_NULL_HANDLE, depth, VK_IMAGE_LAYOUT_GENERAL }
    };
    parameters.write_ids = phase == RasterPhase::Id ? 1u : 0u;
    const uint32_t descriptor_index = (slot * m_batch_count + batch) * 2 + parameters.write_ids;
    return m_raster.record_mixed(command, descriptor_index, buffers, images, &parameters, groups_x, groups_y, error, materials.binding(), draw_mask);
}

bool VisibilityPasses::resolve(VkCommandBuffer command, uint32_t slot, uint32_t batch, const Geometry& geometry, const VkDescriptorImageInfo& ids,
    const BindlessTextureTable& materials, VkImageView base_color, VkImageView normals, VkImageView surface, VkExtent2D extent,
    visibility::MaterialResolveParameters parameters, xr_string& error) const
{
    if (!extent.width || !extent.height)
    {
        error = "invalid visibility resolve extent";
        return false;
    }
    const uint32_t groups_x = (extent.width - 1) / 8 + 1;
    const uint32_t groups_y = (extent.height - 1) / 8 + 1;
    if (slot >= m_slots || batch >= m_batch_count || groups_x > m_max_dispatch.width || groups_y > m_max_dispatch.height)
    {
        error = "visibility resolve dispatch exceeds device limits";
        return false;
    }
    if (materials.layout() != m_material_layout || !materials.set() || parameters.material_count > materials.capacity())
    {
        error = "invalid visibility material table";
        return false;
    }
    return m_resolve.record_mixed(command, slot * m_batch_count + batch,
        {
            geometry.entries, geometry.indices, geometry.vertices
    },
        { ids, { VK_NULL_HANDLE, base_color, VK_IMAGE_LAYOUT_GENERAL }, { VK_NULL_HANDLE, normals, VK_IMAGE_LAYOUT_GENERAL },
            { VK_NULL_HANDLE, surface, VK_IMAGE_LAYOUT_GENERAL } },
        &parameters, groups_x, groups_y, error, materials.binding());
}
} // namespace xray::render::vulkan
