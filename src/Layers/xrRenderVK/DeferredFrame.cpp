#include "xrEngine/stdafx.h"
#include "xrCommon/xr_string.h"
#include "DeferredFrame.h"
#include "OpaqueSecondary.h"
#include "xrCore/Threading/ParallelFor.hpp"
#include "FrameImageGraph.h"
#include "ShadowStability.h"
#include "LevelVisibility.h"
#include "ReceiverBounds.h"
#include "VulkanSettings.h"
#include "xrCommon/xr_vector.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include "xrEngine/device.h"

namespace xray::render::vulkan
{
namespace
{
using OpaqueClock = std::chrono::steady_clock;

double elapsed_us(OpaqueClock::time_point start)
{
    return std::chrono::duration<double, std::micro>(OpaqueClock::now() - start).count();
}

bool record_opaque_packets(DeferredPass& pass, ScenePassDispatch& vk, GBufferTargets& targets, const FrameRecordingContext& frame,
    FrameRecordingContext& geometry, const std::function<void()>& produce, bool& secondary, OpaqueCost& cost)
{
    geometry = frame;
    geometry.render_pass = targets.render_pass();
    geometry.framebuffer = targets.framebuffer(frame.image_index);
    if (!geometry.render_pass || !geometry.framebuffer)
        return false;
    xr_vector<OpaquePacket> packets;
    pass.invalidate_geometry_cache();
    OpaqueCapture capture(vk, 0);
    capture.collect(geometry, packets);
    produce();
    pass.invalidate_geometry_cache();
    packets.push_back(capture.finish());
    geometry.opaque_boundary = nullptr;
    geometry.opaque_marker = nullptr;

    OpaqueSecondary batch(packets, geometry);
    for (const auto& packet : packets)
        if (packet.draws())
            cost.packet(packet.command_count());
    const auto count = TaskScheduler && cost.jobs > 1 ? batch.prepare() : 0u;
    if (count)
    {
        auto& task = xr_parallel_for(TaskRange<uint32_t>(0, count, 1), false,
            [&batch](const TaskRange<uint32_t>& range)
            {
                for (auto index = range.begin(); index < range.end(); ++index)
                    batch.record(index);
            });
        const auto wait = OpaqueClock::now();
        TaskScheduler->Wait(task);
        cost.wait = elapsed_us(wait);
    }
    const auto assembly = OpaqueClock::now();
    secondary = batch.ready();
    // Decide the subpass contents only after all jobs have joined. Failed
    // allocations or recording errors can still use the same frozen draws.
    if (!targets.begin(frame, geometry, true, secondary))
        return false;
    if (secondary)
        batch.execute(frame.command_buffer);
    else
        for (const auto& packet : packets)
            packet.replay(frame.command_buffer);
    cost.assembly = elapsed_us(assembly);
    return true;
}

FrameRecordingContext::ShadowLodView local_shadow_lod_view(const LocalLightUniform& light, uint32_t face)
{
    const auto& matrix = light.shadow_matrices[face];
    const float vertical_scale = std::hypot(matrix[1], matrix[5], matrix[9]);
    constexpr float radians_to_degrees = 57.29577951308232f;
    const float fov = 2.f * std::atan2(1.f, vertical_scale) * radians_to_degrees;
    return {
        { light.position_range[0], light.position_range[1], light.position_range[2] },
        fov
    };
}
} // namespace

void DeferredFrame::geometry(const FrameRecordingContext& frame, void* user_data)
{
    using SampledPass = FrameRecordingContext::SampledPass;
    auto& context = *static_cast<DeferredFrame*>(user_data);
    context.m_gbuffer_input_producer_pass = frame.graphics_prepass_pass;
    context.m_depth_input_producer_pass = frame.graphics_prepass_pass;
    context.m_pass->notify_frame_ready(frame.frame_index, frame.image_index);
    if (context.m_hud_depth && context.m_hud && context.m_render_world && !frame.pass_begin_probe)
        context.m_hud_depth(frame, context.m_hud_data);
    const bool draw_sun_shadows = context.m_render_world &&
        context.m_shadow_uniform.options[2] >= 0.f &&
        (context.m_light.color[0] > 1e-4f || context.m_light.color[1] > 1e-4f || context.m_light.color[2] > 1e-4f);
    const bool draw_rain_shadows = context.m_render_world && context.m_shadow_uniform.rain_params[0] > 1e-4f;
    FrameRecordingContext compute_frame = frame;
    if (frame.compute_command_buffer)
    {
        compute_frame.command_buffer = frame.compute_command_buffer;
        compute_frame.compute_command_buffer = VK_NULL_HANDLE;
        compute_frame.command_queue_flags = frame.compute_queue_flags;
        compute_frame.semaphore_handoff = frame.semaphore_handoff;
    }
    if (context.m_render_world && context.m_compute)
    {
        xr_string error;
        compute_frame.mark_checkpoint(SampledPass::PreGeometryParticles, 0);
        if (!context.m_compute(compute_frame, context.m_compute_data, error))
        {
            Msg("! [renderer-vulkan] pre-geometry compute failed: %s", error.c_str());
            context.m_recorded = false;
            return;
        }
        compute_frame.mark_checkpoint(SampledPass::PreGeometryParticles, 1);
    }
    if (context.m_render_world && context.m_light_grid && !context.m_targets->depth_only())
    {
        compute_frame.mark_checkpoint(SampledPass::LightGridPrepare, 0);
        context.m_light_grid(compute_frame, context.m_light_grid_data);
        compute_frame.mark_checkpoint(SampledPass::LightGridPrepare, 1);
    }
    const bool update_sun_map = context.m_shadows && context.m_shadows->needs_pass(frame.image_index, draw_sun_shadows);
    const bool update_rain_map = context.m_rain_shadows && context.m_rain_shadows->needs_pass(frame.image_index, draw_rain_shadows);
    const float* receiver_projection = update_sun_map && draw_sun_shadows ? context.m_mvp : nullptr;
    const uint32_t sun_size = context.m_shadows ? context.m_shadows->size() : 0;
    const SunShadowReceivers receivers(receiver_projection, context.m_shadow_uniform.sun_view_projection, sun_size);
    if (context.m_render_world)
    {
        float camera_mvp[16];
        std::memcpy(camera_mvp, context.m_mvp, sizeof(camera_mvp));
        xr_string error;
        // This slot's fence has completed. Upload transparent detail instances
        // before either motion or color can submit commands consuming them.
        if (!context.m_level->prepare_transparent_details(frame, camera_mvp, context.m_pass->detail_wind_amplitude()))
        {
            Msg("! [renderer-vulkan] transparent detail preparation failed");
            context.m_recorded = false;
            return;
        }
        frame.mark_pass(SampledPass::DetailPreparation, 0);
        if (!context.m_level->record_detail_cull(frame, camera_mvp, error, context.m_pass->detail_wind_amplitude()) && Device.dwFrame % 300 == 0)
            Msg("! [renderer-vulkan] GPU details use CPU preparation: %s", error.c_str());
        if (g_detail_shadow_radius > 0 &&
            !context.m_level->prepare_detail_shadows(frame, context.m_pass->detail_wind_amplitude(), receiver_projection ? &receivers : nullptr,
                context.m_local_shadows ? context.m_local_lights : nullptr, error))
        {
            Msg("! [renderer-vulkan] detail shadow preparation failed: %s", error.c_str());
            context.m_recorded = false;
            return;
        }
        if (!context.m_level->record_detail_interaction(frame, error))
        {
            Msg("! [renderer-vulkan] GPU detail interaction failed: %s", error.c_str());
            context.m_level->disable_detail_interaction();
            context.m_recorded = false;
            return;
        }
        frame.mark_pass(SampledPass::DetailPreparation, 1);
    }
    if (context.m_render_world && context.m_level->has_cluster_visibility())
    {
        float camera_mvp[16];
        std::memcpy(camera_mvp, context.m_mvp, sizeof(camera_mvp));
        xr_string error;
        // The sun-shadow draw below consumes the generated indirect commands
        // in this graphics prepass. Record culling on the same queue so its
        // compute-to-indirect barrier orders the producer before that draw;
        // the independent light-grid and particle work remains asynchronous.
        const bool hiz_history_valid = context.m_hiz_dynamic_mask_enabled &&
            context.m_hiz &&
            context.m_hiz->previous_view_is_dynamic_safe() &&
            context.m_motion &&
            context.m_motion->current_view_valid() &&
            context.m_motion->history_valid();
        if (!context.m_level->record_cluster_visibility(frame, camera_mvp, receiver_projection ? &context.m_shadow_uniform.sun_view_projection : nullptr, error,
                hiz_history_valid ? context.m_motion->previous_view_projection() : nullptr, hiz_history_valid ? context.m_hiz->previous_image() : VK_NULL_HANDLE,
                hiz_history_valid ? context.m_hiz->previous_view() : VK_NULL_HANDLE, hiz_history_valid ? context.m_hiz->sampler() : VK_NULL_HANDLE,
                hiz_history_valid ? &context.m_hiz->sharing() : nullptr, hiz_history_valid ? context.m_hiz->levels() : 0, hiz_history_valid))
        {
            Msg("! [renderer-vulkan] GPU visibility compute failed: %s", error.c_str());
            context.m_recorded = false;
            return;
        }
        if (context.m_visibility)
            context.m_visibility(frame, *context.m_level, camera_mvp, context.m_visibility_data);
    }
    auto& dynamic_shadow_faces = context.m_dynamic_shadow_faces;
    dynamic_shadow_faces = {};
    std::optional<VkRect2D> caster_scissor;
    if (receiver_projection && !frame.viewport_offset.x && !frame.viewport_offset.y)
    {
        const auto bounds = receivers.raster_bounds(context.m_shadow_uniform.sun_view_projection, sun_size);
        const uint32_t width = bounds[2] - bounds[0], height = bounds[3] - bounds[1];
        if (width && height && (width < sun_size || height < sun_size))
            caster_scissor = VkRect2D{
                { int32_t(bounds[0]), int32_t(bounds[1]) },
                {              width,             height }
            };
        if (vulkan_diagnostic_sample(Device.dwFrame))
            Msg("[renderer-vulkan] shadow.scissor frame=%u area=%ux%u full=%u", Device.dwFrame, width, height, sun_size);
    }
    const auto sun_region = context.m_shadows ? context.m_shadows->region(frame.image_index, caster_scissor) : SunShadowTargets::Region{};
    std::optional<VkRect2D> rain_scissor;
    std::optional<SunShadowReceivers> rain_receivers;
    const uint32_t rain_size = context.m_rain_shadows ? context.m_rain_shadows->size() : 0;
    if (update_rain_map && draw_rain_shadows && !frame.viewport_offset.x && !frame.viewport_offset.y)
    {
        const auto& projection = context.m_shadow_uniform.rain_view_projection;
        const auto wetness =
            rain_shadow_raster_bounds(context.m_shadow_uniform.inverse_view_projection, projection, rain_size, context.m_shadow_uniform.rain_params[2]);
        // A scissor alone still submits every caster inside its enclosing
        // rectangle. Keep the extruded frustum for mesh and model culling.
        rain_receivers.emplace(context.m_mvp, projection, rain_size);
        rain_receivers->limit_vertical_rain(context.m_shadow_uniform.inverse_view_projection, projection, rain_size, context.m_shadow_uniform.rain_params[2],
            context.m_shadow_uniform.rain_receiver_offset);
        const auto visible = rain_receivers->raster_bounds(projection, rain_size);
        const uint32_t left = std::max(wetness[0], visible[0]), top = std::max(wetness[1], visible[1]);
        const uint32_t right = std::min(wetness[2], visible[2]), bottom = std::min(wetness[3], visible[3]);
        if (right > left && bottom > top && (right - left < rain_size || bottom - top < rain_size))
            rain_scissor = VkRect2D{
                { int32_t(left), int32_t(top) },
                {  right - left, bottom - top }
            };
    }
    const auto rain_region = context.m_rain_shadows ? context.m_rain_shadows->region(frame.image_index, rain_scissor) : SunShadowTargets::Region{};
    const ImageUse sun_initial = sun_region.preserve_contents ? ImageUse::DepthStencilReadOnly : ImageUse::Undefined;
    const ImageUse rain_initial = rain_region.preserve_contents ? ImageUse::DepthStencilReadOnly : ImageUse::Undefined;
    for (auto* map : { context.m_shadows, context.m_rain_shadows })
    {
        xr_string error;
        if (map && !map->update_uniform(frame.image_index, context.m_shadow_uniform, error))
        {
            Msg("! [renderer-vulkan] shadow uniform update failed: %s", error.c_str());
            context.m_recorded = false;
            return;
        }
    }
    if (vulkan_diagnostic_sample(Device.dwFrame))
    {
        const auto mode = [](const SunShadowTargets* target, bool update, bool draw)
        {
            if (!target)
                return "none";
            if (!update)
                return "reuse";
            return draw ? "draw" : "clear";
        };
        Msg("[renderer-vulkan] shadow-mode.maps frame=%u sun=%s rain=%s", Device.dwFrame, mode(context.m_shadows, update_sun_map, draw_sun_shadows),
            mode(context.m_rain_shadows, update_rain_map, draw_rain_shadows));
        if (update_sun_map)
            Msg("[renderer-vulkan] shadow.clear-area frame=%u area=%ux%u preserve=%d", Device.dwFrame, sun_region.clear_area.extent.width,
                sun_region.clear_area.extent.height, sun_region.preserve_contents);
    }
    const auto record_shadow_map = [&context](SunShadowTargets& map, const FrameRecordingContext& commands, const SunShadowTargets::Region& region,
                                       const float (&projection)[16], bool draw, SampledPass sample, const SunShadowReceivers* coverage)
    {
        if (draw)
            commands.mark_pass(sample, 0);
        FrameRecordingContext shadow_frame;
        xr_string error;
        if (!map.begin(commands, region, shadow_frame, error))
        {
            Msg("! [renderer-vulkan] shadow map begin failed: %s", error.c_str());
            return false;
        }
        bool recorded = true;
        if (draw)
        {
            recorded = context.m_level->record_sun_shadow(shadow_frame, *context.m_pass, projection, true, true, false, coverage);
            if (recorded && sample == SampledPass::SunShadow && g_detail_shadow_radius > 0)
                recorded = context.m_level->record_detail_shadows(shadow_frame, *context.m_pass, projection);
            if (context.m_shadow_models)
                context.m_shadow_models(shadow_frame, projection, coverage, context.m_shadow_models_data);
        }
        map.end(shadow_frame, draw);
        if (draw)
            commands.mark_pass(sample, 1);
        return recorded;
    };
    const auto record_shadow_maps = [&](const FrameRecordingContext& commands)
    {
        return (!update_sun_map ||
                   record_shadow_map(*context.m_shadows, commands, sun_region, context.m_shadow_uniform.sun_view_projection, draw_sun_shadows,
                       SampledPass::SunShadow, receiver_projection ? &receivers : nullptr)) &&
            (!update_rain_map ||
                record_shadow_map(*context.m_rain_shadows, commands, rain_region, context.m_shadow_uniform.rain_view_projection, draw_rain_shadows,
                    SampledPass::RainShadow, rain_receivers ? &*rain_receivers : nullptr));
    };
    // The local atlas for static geometry is reused across frames. Draw the
    // dynamic faces into a separate cleared attachment on the graphics queue.
    // Unshadowed draws may bind both atlases, so initialize their layouts
    // once. Subsequent light-only frames can reuse the read-only images.
    const bool local_shadow_graph = context.m_local_shadows &&
        context.m_render_world &&
        context.m_local_lights &&
        (context.m_targets->depth_only() || !context.m_local_lights->empty()) &&
        (!context.m_local_shadows->layers_initialized(frame.image_index) ||
            !context.m_local_shadows->cache_layers_initialized() ||
            std::any_of(context.m_local_lights->begin(), context.m_local_lights->end(),
                [](const LocalLightUniform& light)
                {
                    return light.shadow_params[2] > .5f;
                }));
    if (context.m_recorded && (update_sun_map || update_rain_map || local_shadow_graph))
    {
        FrameImageGraph graph(FrameSubmissionGraph::Queue::Graphics);
        const VkImageSubresourceRange shadow_range{ VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 };
        FrameImageGraph::Resource sun_shadow{};
        FrameImageGraph::Resource rain_shadow{};
        FrameImageGraph::Resource local_current_array{};
        FrameImageGraph::Resource local_cache_array{};
        const VkImageSubresourceRange local_shadow_range{ local_shadow_graph ? context.m_local_shadows->image_aspects() :
                                                                               VkImageAspectFlags(VK_IMAGE_ASPECT_DEPTH_BIT),
            0, 1, 0, 1 };
        const ImageUse local_current_initial =
            local_shadow_graph && context.m_local_shadows->layers_initialized(frame.image_index) ? ImageUse::DepthStencilReadOnly : ImageUse::Undefined;
        const ImageUse local_cache_initial =
            local_shadow_graph && context.m_local_shadows->cache_layers_initialized() ? ImageUse::DepthStencilReadOnly : ImageUse::Undefined;
        xr_string error;
        bool graph_ready = true;
        if (update_sun_map)
            graph_ready = graph.import_image(context.m_shadows->image(frame.image_index), shadow_range, sun_shadow, error, FrameSubmissionGraph::Queue::Graphics,
                0, VK_SHARING_MODE_EXCLUSIVE, {}, sun_initial);
        if (graph_ready && update_rain_map)
            graph_ready = graph.import_image(context.m_rain_shadows->image(frame.image_index), shadow_range, rain_shadow, error,
                FrameSubmissionGraph::Queue::Graphics, 0, VK_SHARING_MODE_EXCLUSIVE, {}, rain_initial);
        if (graph_ready && local_shadow_graph)
            graph_ready = graph.import_image(context.m_local_shadows->image(frame.image_index), local_shadow_range, local_current_array, error,
                FrameSubmissionGraph::Queue::Graphics, 0, VK_SHARING_MODE_EXCLUSIVE, {}, local_current_initial);

        if (graph_ready && local_shadow_graph)
            graph_ready = graph.import_image(context.m_local_shadows->cache_image(), local_shadow_range, local_cache_array, error,
                FrameSubmissionGraph::Queue::Graphics, 0, VK_SHARING_MODE_EXCLUSIVE, {}, local_cache_initial);

        if (graph_ready && (update_sun_map || update_rain_map))
        {
            const auto shadow_pass = graph.add_checked_command_pass("scene shadow maps", FrameSubmissionGraph::Queue::Graphics,
                [&frame, &record_shadow_maps](VkCommandBuffer command, xr_string& error)
                {
                    FrameRecordingContext shadow_commands = frame;
                    shadow_commands.command_buffer = command;
                    shadow_commands.compute_command_buffer = VK_NULL_HANDLE;
                    shadow_commands.command_queue = FrameSubmissionGraph::Queue::Graphics;
                    shadow_commands.command_queue_flags = frame.graphics_queue_flags;
                    if (record_shadow_maps(shadow_commands))
                        return true;
                    error = "sun or rain shadow recording failed";
                    return false;
                });
            FrameImageGraph::Resource rendered{};
            if (update_sun_map)
                graph_ready = graph.write_render_pass(shadow_pass, sun_shadow, ImageUse::DepthStencilAttachment, ImageUse::DepthStencilReadOnly, rendered,
                    error, sun_initial);
            if (graph_ready && update_rain_map)
                graph_ready = graph.write_render_pass(shadow_pass, rain_shadow, ImageUse::DepthStencilAttachment, ImageUse::DepthStencilReadOnly, rendered,
                    error, rain_initial);
        }
        const auto graph_commands = [&frame](VkCommandBuffer command)
        {
            FrameRecordingContext commands = frame;
            commands.command_buffer = command;
            commands.compute_command_buffer = VK_NULL_HANDLE;
            commands.command_queue = FrameSubmissionGraph::Queue::Graphics;
            commands.command_queue_flags = frame.graphics_queue_flags;
            return commands;
        };
        const bool initialize_local_current = local_shadow_graph && !context.m_local_shadows->layers_initialized(frame.image_index);
        const bool initialize_local_cache = local_shadow_graph && !context.m_local_shadows->cache_layers_initialized();
        if (graph_ready && (initialize_local_current || initialize_local_cache))
        {
            const auto initialize_pass = graph.add_checked_command_pass("initialize local shadow arrays", FrameSubmissionGraph::Queue::Graphics,
                [&frame, &context](VkCommandBuffer command, xr_string& pass_error)
                {
                    FrameRecordingContext commands = frame;
                    commands.command_buffer = command;
                    commands.compute_command_buffer = VK_NULL_HANDLE;
                    commands.command_queue = FrameSubmissionGraph::Queue::Graphics;
                    commands.command_queue_flags = frame.graphics_queue_flags;
                    if (context.m_local_shadows->initialize_layers(commands, true))
                        return true;
                    pass_error = "local shadow array initialization failed";
                    return false;
                });
            if (initialize_local_current)
                graph_ready = graph.write_render_pass(initialize_pass, local_current_array, ImageUse::DepthStencilAttachment, ImageUse::DepthStencilReadOnly,
                    local_current_array, error);
            if (graph_ready && initialize_local_cache)
                graph_ready = graph.write_render_pass(initialize_pass, local_cache_array, ImageUse::DepthStencilAttachment, ImageUse::DepthStencilReadOnly,
                    local_cache_array, error);
        }
        size_t local_raster_faces = 0, local_raster_faces_recorded = 0;
        const auto record_local_static_face = [&context, &graph_commands, &local_raster_faces, &local_raster_faces_recorded](VkCommandBuffer command,
                                                  uint32_t slot, uint32_t face, const std::array<float, 16>& matrix,
                                                  const FrameRecordingContext::ShadowLodView& lod_view, xr_string& pass_error)
        {
            FrameRecordingContext commands = graph_commands(command);
            if (!local_raster_faces_recorded)
                commands.mark_pass(SampledPass::LocalShadowRaster, 0);
            commands.shadow_lod_view = lod_view;
            float shadow_matrix[16];
            std::memcpy(shadow_matrix, matrix.data(), sizeof(shadow_matrix));
            const bool gpu_cluster_visibility = context.m_level->has_cluster_visibility();
            FrameRecordingContext visibility = commands;
            visibility.extent = context.m_local_shadows->face_extent(slot, face);
            if (gpu_cluster_visibility && !context.m_level->record_cluster_shadow_visibility(visibility, shadow_matrix, pass_error))
            {
                Msg("! [renderer-vulkan] Local shadow GPU visibility failed: %s", pass_error.c_str());
                return false;
            }
            FrameRecordingContext shadow_frame;
            if (!context.m_local_shadows->begin_face(commands, slot, face, shadow_frame, true, true))
            {
                pass_error = "local shadow face render pass could not begin";
                return false;
            }
            const bool recorded = context.m_level->record_sun_shadow(shadow_frame, *context.m_pass, shadow_matrix, true, true, gpu_cluster_visibility);
            context.m_local_shadows->end(command);
            if (!recorded)
            {
                pass_error = "local shadow geometry recording failed";
                return false;
            }
            context.m_local_shadows->remember_face(slot, face, matrix.data());
            if (++local_raster_faces_recorded == local_raster_faces)
                commands.mark_pass(SampledPass::LocalShadowRaster, 1);
            return true;
        };
        std::array<const LocalLightUniform*, LOCAL_SHADOW_SLOTS> shadow_lights{};
        LocalShadowTargets::FaceMasks dirty_cache_faces{};
        std::array<VkRect2D, LOCAL_SHADOW_SLOTS * LOCAL_SHADOW_FACES> receiver_rects{};
        const bool batch_static_cache = local_shadow_graph && context.m_local_shadows->cache_render_pass();
        bool has_dynamic_faces = false;
        if (graph_ready && local_shadow_graph)
        {
            float camera_projection[16];
            std::memcpy(camera_projection, context.m_mvp, sizeof(camera_projection));
            const LevelSphereFrustum scene_frustum(camera_projection);
            for (const auto& light : *context.m_local_lights)
            {
                if (light.shadow_params[2] <= .5f)
                    continue;
                const uint32_t slot = uint32_t(light.shadow_params[0]) / LOCAL_SHADOW_FACES;
                if (slot >= shadow_lights.size() || shadow_lights[slot])
                {
                    error = "local shadow light selected a duplicate or invalid atlas slot";
                    graph_ready = false;
                    break;
                }
                shadow_lights[slot] = &light;
                const uint32_t face_count = light.color_type[3] >= .5f ? 1 : LOCAL_SHADOW_FACES;
                for (uint32_t face = 0; face < face_count; ++face)
                {
                    if (face_count == LOCAL_SHADOW_FACES && !light.volumetric() && !context.m_ray)
                    {
                        const float range = light.position_range[3];
                        const uint32_t axis = face / 2;
                        float center[]{ light.position_range[0], light.position_range[1], light.position_range[2] };
                        const float side = .73f * range;
                        float extent[]{ side, side, side };
                        center[axis] += (face & 1 ? -.5f : .5f) * range;
                        // The major cube axis encloses a hemisphere wedge.
                        // Leave room at the seam for the filtered footprint.
                        extent[axis] = .52f * range;
                        if (!scene_frustum.visible_box(center, extent))
                            continue;
                    }
                    const auto size = context.m_local_shadows->face_extent(slot, face);
                    auto& receiver = receiver_rects[slot * LOCAL_SHADOW_FACES + face];
                    receiver = { {}, size };
                    if (face_count == LOCAL_SHADOW_FACES && !light.volumetric() && !context.m_ray)
                        receiver = point_shadow_receivers(camera_projection, light.shadow_matrices[face], light.position_range, size);
                    if (!receiver.extent.width || !receiver.extent.height)
                        continue;
                    std::array<float, 16> matrix{};
                    std::memcpy(matrix.data(), light.shadow_matrices[face], sizeof(matrix));
                    const bool details = g_detail_shadow_radius > 0 && context.m_level->has_detail_shadow_face(frame.frame_index, slot * LOCAL_SHADOW_FACES + face);
                    if (details ||
                        (context.m_shadow_models &&
                            (!context.m_has_shadow_models || context.m_has_shadow_models(light.shadow_matrices[face], receiver, size, context.m_shadow_models_data))))
                    {
                        dynamic_shadow_faces[slot] |= 1u << face;
                        has_dynamic_faces = true;
                    }
                    if (context.m_local_shadows->cached_face(slot, face, matrix.data()))
                        continue;
                    dirty_cache_faces[slot] |= 1u << face;
                    ++local_raster_faces;
                    if (batch_static_cache)
                        continue;
                    const auto lod_view = local_shadow_lod_view(light, face);
                    const auto static_pass = graph.add_checked_command_pass("render cached local shadow face", FrameSubmissionGraph::Queue::Graphics,
                        [&record_local_static_face, matrix, lod_view, slot, face](VkCommandBuffer command, xr_string& pass_error)
                        {
                            return record_local_static_face(command, slot, face, matrix, lod_view, pass_error);
                        });
                    if (!graph.write_render_pass(static_pass, local_cache_array, ImageUse::DepthStencilAttachment, ImageUse::DepthStencilReadOnly,
                            local_cache_array, error))
                    {
                        graph_ready = false;
                        break;
                    }
                }
                if (!graph_ready)
                    break;
            }
        }
        const bool clustered = batch_static_cache && context.m_level->has_cluster_visibility();
        const size_t batch_size = clustered ? context.m_level->cluster_shadow_capacity(frame.frame_index) : local_raster_faces;
        size_t remaining = local_raster_faces;
        while (graph_ready && batch_static_cache && remaining)
        {
            LocalShadowTargets::FaceMasks faces{};
            size_t count = 0;
            for (uint32_t slot = 0; slot < dirty_cache_faces.size() && count < batch_size; ++slot)
            {
                while (dirty_cache_faces[slot] && count < batch_size)
                {
                    const unsigned mask = dirty_cache_faces[slot];
                    faces[slot] |= mask & (0u - mask);
                    dirty_cache_faces[slot] &= mask - 1;
                    ++count;
                }
            }
            if (!count)
            {
                error = "local shadow cache has no available command ranges";
                graph_ready = false;
                break;
            }
            const bool first = remaining == local_raster_faces;
            remaining -= count;
            const auto static_pass = graph.add_checked_command_pass("render dirty local shadow tiles", FrameSubmissionGraph::Queue::Graphics,
                [&context, &graph_commands, &shadow_lights, faces, clustered, first, last = !remaining](VkCommandBuffer command, xr_string& pass_error)
                {
                    const auto commands = graph_commands(command);
                    if (first)
                        commands.mark_pass(SampledPass::LocalShadowRaster, 0);
                    FrameRecordingContext atlas;
                    auto& shadows = *context.m_local_shadows;
                    if (clustered)
                    {
                        auto visibility = commands;
                        uint32_t view = 1;
                        for (uint32_t slot = 0; slot < faces.size(); ++slot)
                        {
                            for (uint32_t face = 0; face < LOCAL_SHADOW_FACES; ++face)
                            {
                                if (!(faces[slot] & (1u << face)))
                                    continue;
                                const auto& light = *shadow_lights[slot];
                                visibility.shadow_command_view = view++;
                                visibility.shadow_lod_view = local_shadow_lod_view(light, face);
                                visibility.extent = shadows.face_extent(slot, face);
                                if (!context.m_level->record_cluster_shadow_visibility(visibility, light.shadow_matrices[face], pass_error))
                                    return false;
                            }
                        }
                    }
                    uint32_t view = 1;
                    if (!shadows.begin_cached_faces(commands, faces, atlas))
                    {
                        pass_error = "local shadow cache render pass could not begin";
                        return false;
                    }
                    bool recorded = true;
                    for (uint32_t slot = 0; recorded && slot < shadow_lights.size(); ++slot)
                    {
                        for (uint32_t face = 0; recorded && face < LOCAL_SHADOW_FACES; ++face)
                        {
                            if (!(faces[slot] & (1u << face)))
                                continue;
                            FrameRecordingContext tile;
                            const auto& light = *shadow_lights[slot];
                            const auto& matrix = light.shadow_matrices[face];
                            recorded = shadows.clear_cached_face(atlas, slot, face, tile);
                            if (clustered)
                                tile.shadow_command_view = view++;
                            tile.shadow_lod_view = local_shadow_lod_view(light, face);
                            if (recorded)
                                recorded = context.m_level->record_sun_shadow(tile, *context.m_pass, matrix, true, true, clustered);
                            if (recorded)
                                shadows.remember_face(slot, face, matrix);
                        }
                    }
                    shadows.end(command);
                    if (last)
                        commands.mark_pass(SampledPass::LocalShadowRaster, 1);
                    if (!recorded)
                        pass_error = "local shadow cache tile recording failed";
                    return recorded;
                });
            graph_ready = graph.write_render_pass(static_pass, local_cache_array, ImageUse::DepthStencilAttachment, ImageUse::DepthStencilReadOnly,
                local_cache_array, error);
        }
        if (graph_ready && has_dynamic_faces)
        {
            const auto dynamic_pass = graph.add_checked_command_pass("render dynamic local shadow atlas", FrameSubmissionGraph::Queue::Graphics,
                [&context, &graph_commands, &shadow_lights, &dynamic_shadow_faces, &receiver_rects](VkCommandBuffer command, xr_string& pass_error)
                {
                    const auto commands = graph_commands(command);
                    commands.mark_pass(SampledPass::LocalShadowOverlay, 0);
                    FrameRecordingContext atlas;
                    if (!context.m_local_shadows->begin_dynamic_faces(commands, dynamic_shadow_faces, atlas))
                    {
                        pass_error = "dynamic local shadow atlas could not begin";
                        return false;
                    }
                    bool recorded = true;
                    for (uint32_t slot = 0; recorded && slot < shadow_lights.size(); ++slot)
                    {
                        const auto* light = shadow_lights[slot];
                        if (!light)
                            continue;
                        for (uint32_t face = 0; face < LOCAL_SHADOW_FACES; ++face)
                        {
                            if (!(dynamic_shadow_faces[slot] & (1u << face)))
                                continue;
                            FrameRecordingContext shadow_frame;
                            if (!context.m_local_shadows->dynamic_face(atlas, slot, face, shadow_frame))
                            {
                                recorded = false;
                                break;
                            }
                            // The static cache must cover the whole face for future views.
                            // Dynamic tiles are cleared and regenerated for this camera.
                            auto rect = receiver_rects[slot * LOCAL_SHADOW_FACES + face];
                            rect.offset.x += shadow_frame.viewport_offset.x;
                            rect.offset.y += shadow_frame.viewport_offset.y;
                            shadow_frame.geometry_scissor = rect;
                            shadow_frame.shadow_lod_view = local_shadow_lod_view(*light, face);
                            if (context.m_shadow_models)
                                context.m_shadow_models(shadow_frame, light->shadow_matrices[face], nullptr, context.m_shadow_models_data);
                            if (g_detail_shadow_radius > 0 &&
                                !context.m_level
                                    ->record_detail_shadows(shadow_frame, *context.m_pass, light->shadow_matrices[face], slot * LOCAL_SHADOW_FACES + face))
                            {
                                recorded = false;
                                break;
                            }
                        }
                    }
                    context.m_local_shadows->end(command);
                    commands.mark_pass(SampledPass::LocalShadowOverlay, 1);
                    if (!recorded)
                        pass_error = "dynamic local shadow atlas has an unallocated face";
                    return recorded;
                });
            graph_ready = graph.write_render_pass(dynamic_pass, local_current_array, ImageUse::DepthStencilAttachment, ImageUse::DepthStencilReadOnly,
                local_current_array, error);
        }
        ImageStateTracker execution_states;
        if (graph_ready && update_sun_map)
            graph_ready = execution_states.register_image(context.m_shadows->image(frame.image_index), shadow_range, sun_initial, error);
        if (graph_ready && update_rain_map)
            graph_ready = execution_states.register_image(context.m_rain_shadows->image(frame.image_index), shadow_range, rain_initial, error);
        if (graph_ready && local_shadow_graph)
            graph_ready = execution_states.register_image(context.m_local_shadows->image(frame.image_index), local_shadow_range, local_current_initial, error);
        if (graph_ready && local_shadow_graph)
            graph_ready = execution_states.register_image(context.m_local_shadows->cache_image(), local_shadow_range, local_cache_initial, error);
        if (context.m_render_world)
            frame.mark_pass(SampledPass::ShadowMaps, 0);
        if (!graph_ready ||
            !graph.execute(frame.command_buffer, execution_states, { frame.cmd_pipeline_barrier }, error, frame.graphics_queue_flags, frame.semaphore_handoff,
                FrameSubmissionGraph::Queue::Graphics))
        {
            Msg("! [renderer-vulkan] shadow graph recording failed: %s", error.c_str());
            context.m_recorded = false;
        }
        if (context.m_render_world && context.m_recorded)
            frame.mark_pass(SampledPass::ShadowMaps, 1);
    }
    float transform[16];
    std::memcpy(transform, context.m_mvp, sizeof(transform));
    FrameImageGraph geometry_graph(FrameSubmissionGraph::Queue::Graphics);
    ImageStateTracker geometry_states;
    std::array<FrameImageGraph::Resource, 8> geometry_attachments{};
    const uint32_t attachment_count = context.m_targets->graph_attachment_count();
    const FrameImageSharing& geometry_sharing = context.m_targets->image_sharing();
    xr_string geometry_error;
    bool geometry_graph_ready = attachment_count > 0 && attachment_count <= geometry_attachments.size();
    if (!geometry_graph_ready)
        geometry_error = "G-buffer attachment count is invalid";
    for (uint32_t attachment = 0; geometry_graph_ready && attachment < attachment_count; ++attachment)
    {
        const VkImage image = context.m_targets->graph_attachment_image(frame.image_index, attachment);
        const VkImageSubresourceRange range{ context.m_targets->graph_attachment_aspect(attachment), 0, 1, 0, 1 };
        if (image == VK_NULL_HANDLE || !range.aspectMask)
        {
            geometry_error = "G-buffer render-pass attachment is unavailable";
            geometry_graph_ready = false;
            break;
        }
        geometry_graph_ready = geometry_graph.import_image(image, range, geometry_attachments[attachment], geometry_error,
                                   FrameSubmissionGraph::Queue::Graphics, 0, geometry_sharing.mode, geometry_sharing.queue_families, ImageUse::Undefined) &&
            geometry_states.register_image(image, range, ImageUse::Undefined, geometry_error);
    }
    GBufferScenePlan plan{};
    if (!context.m_targets->depth_only() &&
        frame.prepass_color_view &&
        context.m_render_world &&
        context.m_water &&
        !context.m_visibility_gbuffer &&
        !frame.submission_graph &&
        !frame.pass_begin_probe)
    {
        using Reads = GBufferReads;
        uint32_t consumers = Reads::Combine | Reads::Water;
        if (context.m_local_lighting)
            consumers |= Reads::LocalLights;
        if (context.m_light_grid)
            consumers |= Reads::LightGrid;
        if (context.m_transparent)
            consumers |= Reads::Transparent;
        if (context.m_hiz_dynamic_mask_enabled)
            consumers |= Reads::HierarchicalDepth;
        if (context.m_camera_motion_enabled || context.m_object_velocity)
            consumers |= Reads::Motion;
        if (context.m_ray)
            consumers |= Reads::RayVisibility;
        if (context.m_vsm)
            consumers |= Reads::VirtualShadows;
        plan = GBufferScenePlan::describe(context.m_frame->scene_format(), context.m_targets->samples(), context.m_level->revision(), consumers,
            context.m_shadow_uniform, context.m_light, context.m_weather_set ? &context.m_weather : nullptr);
    }
    if (frame.prepass_color_view && vulkan_diagnostic_sample(Device.dwFrame))
        Msg("[renderer-vulkan] gbuffer.plan eligible=%d visibility=%d hiz=%d motion=%d ray=%d vsm=%d ao=%g sun=%g indirect=%g", int(plan.workload != 0),
            int(context.m_visibility_gbuffer != nullptr), int(context.m_hiz_dynamic_mask_enabled), int(context.m_camera_motion_enabled),
            int(context.m_ray != nullptr), int(context.m_vsm != nullptr), context.m_shadow_uniform.options[3], context.m_light.color[0],
            context.m_shadow_uniform.hemi_color[3]);
    const auto geometry_pass = geometry_graph.add_checked_command_pass("G-buffer geometry", FrameSubmissionGraph::Queue::Graphics,
        [&context, &frame, &transform, plan, targets = context.m_targets](VkCommandBuffer command, xr_string& pass_error)
        {
            FrameRecordingContext recording_frame = frame;
            recording_frame.command_buffer = command;
            recording_frame.command_queue = FrameSubmissionGraph::Queue::Graphics;
            recording_frame.command_queue_flags = frame.graphics_queue_flags;
            if (context.m_render_world)
                recording_frame.mark_pass(SampledPass::GBuffer, 0);
            FrameRecordingContext geometry_frame;
            if (plan.workload && context.m_pass->input_geometry_ready(targets->trial_pass(plan), frame.image_index))
            {
                GBufferPassMeasurement decision{};
                frame.gbuffer_query_started = targets->profile(recording_frame, plan, transform, decision);
                if (decision.device)
                    Msg("[renderer-vulkan] gbuffer.decision pairs=%u sampled-ticks=%llu combined-ticks=%llu "
                        "sampled-bytes=%llu combined-bytes=%llu selected=%s",
                        GBufferTrial::PAIRS, static_cast<unsigned long long>(decision.sampled.gpu_ticks),
                        static_cast<unsigned long long>(decision.combined.gpu_ticks), static_cast<unsigned long long>(decision.sampled.external_bytes),
                        static_cast<unsigned long long>(decision.combined.external_bytes),
                        targets->combined_pass(plan.input, plan.workload) ? "combined" : "sampled");
                if (frame.gbuffer_query_started)
                    Msg("[renderer-vulkan] gbuffer.profile frame=%u workload=%llu variant=%s", Device.dwFrame, static_cast<unsigned long long>(plan.workload),
                        targets->combined_pass(plan.input, plan.workload) ? "combined" : "sampled");
            }
            const bool combined = plan.workload &&
                context.m_pass->input_geometry_ready(targets->combined_pass(plan.input, plan.workload), frame.image_index) &&
                targets->begin_combined(recording_frame, geometry_frame, plan.input, plan.workload, true);
            bool recorded = true;
            const auto first_draw = context.m_pass->draw_calls();
            const auto first_triangle = context.m_pass->triangles();
            bool secondary = false;
            const bool draw_world = context.m_render_world && !frame.probe_mode(PassBeginProbeMode::GBufferClearOnly);
            const auto produce_geometry = [&]
            {
                const auto record_packet = [&](auto&& produce)
                {
                    if (geometry_frame.opaque_boundary)
                    {
                        context.m_pass->invalidate_geometry_cache();
                        geometry_frame.opaque_boundary();
                    }
                    produce();
                };
                {
                    if (context.m_level_visuals)
                        context.m_level_visuals(geometry_frame, context.m_level_data);
                    else
                    {
                        geometry_frame.mark_pass(SampledPass::GBufferLevel, 0);
                        recorded = context.m_level->record(geometry_frame, *context.m_pass, transform, GeometryPhase::OpaqueAndAlphaTest);
                        geometry_frame.mark_pass(SampledPass::GBufferLevel, 1);
                    }
                }
                if (context.m_visibility_gbuffer && !targets->depth_only())
                {
                    geometry_frame.mark_pass(SampledPass::GBufferVisibilityResolve, 0);
                    record_packet(
                        [&]
                        {
                            context.m_visibility_gbuffer(geometry_frame, context.m_visibility_data);
                        });
                    geometry_frame.mark_pass(SampledPass::GBufferVisibilityResolve, 1);
                }
                if (context.m_models && !frame.probe_mode(PassBeginProbeMode::GBufferNoModels))
                {
                    geometry_frame.mark_pass(SampledPass::GBufferModels, 0);
                    record_packet(
                        [&]
                        {
                            context.m_models(geometry_frame, context.m_models_data);
                        });
                    geometry_frame.mark_pass(SampledPass::GBufferModels, 1);
                }
            };
            auto& policy = context.m_pass->m_opaque_policy;
            const bool automatic = !combined && draw_world && !frame.pass_begin_probe && !frame.gbuffer_query_started && frame.opaque_pools && TaskScheduler;
            const bool attempt = automatic && policy.choose(context.m_level->revision(), TaskScheduler->GetWorkersCount());
            OpaqueCost cost{};
            const auto recording_start = automatic ? OpaqueClock::now() : OpaqueClock::time_point{};
            if (attempt)
            {
                if (!record_opaque_packets(*context.m_pass, context.m_pass->m_vk, *targets, recording_frame, geometry_frame, produce_geometry, secondary, cost))
                {
                    pass_error = "G-buffer packet render pass could not begin";
                    return false;
                }
            }
            else
            {
                if (!combined && !targets->begin(recording_frame, geometry_frame, context.m_render_world))
                {
                    pass_error = "G-buffer geometry render pass could not begin";
                    return false;
                }
                if (draw_world)
                    produce_geometry();
            }
            if (automatic && recorded)
            {
                cost.total = elapsed_us(recording_start);
                const auto draws = context.m_pass->draw_calls() - first_draw;
                policy.observe(draws, attempt, secondary, cost);
            }
            if (frame.pass_begin_probe)
            {
                frame.pass_begin_probe->geometry_draws = context.m_pass->draw_calls() - first_draw;
                frame.pass_begin_probe->geometry_triangles = context.m_pass->triangles() - first_triangle;
            }
            if (context.m_render_world && !secondary)
                geometry_frame.mark_pass(SampledPass::GBufferStore, 0);
            const auto start = frame.pass_begin_probe ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            if (combined)
            {
                // Finish the second subpass even on a failed geometry draw so
                // the command buffer can be discarded in a valid state.
                recorded &= context.m_pass->record_input_lighting(geometry_frame, context.m_light, context.m_weather_set,
                    context.m_weather_set ? &context.m_weather : nullptr);
            }
            targets->end(command);
            frame.prepass_color_written = combined && recorded;
            if (frame.pass_begin_probe)
                frame.pass_begin_probe->gbuffer_end_cpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
            if (context.m_render_world)
            {
                recording_frame.mark_pass(SampledPass::GBufferStore, 1);
                recording_frame.mark_pass(SampledPass::GBuffer, 1);
            }
            if (!recorded)
            {
                pass_error = "G-buffer level geometry recording failed";
                return false;
            }
            return true;
        });
    for (uint32_t attachment = 0; geometry_graph_ready && attachment < attachment_count; ++attachment)
    {
        const VkImageAspectFlags aspect = context.m_targets->graph_attachment_aspect(attachment);
        const bool depth_attachment = (aspect & VK_IMAGE_ASPECT_DEPTH_BIT) != 0;
        const ImageUse attachment_use = depth_attachment ? ImageUse::DepthStencilAttachment : ImageUse::ColorAttachment;
        const bool sampled_resolve = depth_attachment &&
            context.m_targets->graph_attachment_image(frame.image_index, attachment) == context.m_targets->sampled_depth_image(frame.image_index);
        const ImageUse final_use = depth_attachment && !sampled_resolve ? ImageUse::DepthStencilReadOnly : ImageUse::SampledGraphicsCompute;
        FrameImageGraph::Resource written;
        // The G-buffer pass discards the old contents and owns the initial
        // layout transitions, including those for the MSAA resolve targets.
        geometry_graph_ready = geometry_graph.write_render_pass(geometry_pass, geometry_attachments[attachment], attachment_use, final_use, written,
            geometry_error, ImageUse::Undefined);
    }
    if (geometry_graph_ready)
        geometry_graph_ready = geometry_graph.execute(frame.command_buffer, geometry_states, { frame.cmd_pipeline_barrier }, geometry_error,
            frame.graphics_queue_flags, frame.semaphore_handoff, FrameSubmissionGraph::Queue::Graphics);
    if (!geometry_graph_ready)
    {
        Msg("! [renderer-vulkan] G-buffer graph recording failed: %s", geometry_error.c_str());
        context.m_recorded = false;
        return;
    }
    if (!context.m_targets->copy_scene_depth(frame))
    {
        Msg("! [renderer-vulkan] G-buffer scene depth copy failed");
        context.m_recorded = false;
        return;
    }
    FrameRecordingContext geometry_consumers = frame;
    FrameSubmissionGraph::Pass ray_visibility_submission_pass = frame.graphics_prepass_pass;
    geometry_consumers.ray_visibility_submission_pass = &ray_visibility_submission_pass;
    record_motion(context, frame, geometry_consumers, true);
    // Cluster visibility only consumes the pyramid with a valid dynamic mask.
    if (context.m_recorded && context.m_hiz_dynamic_mask_enabled)
    {
        context.m_recorded &= context.m_hiz->record(geometry_consumers, true, true, context.m_hiz_exclusions);
        if (context.m_recorded && vulkan_diagnostic_sample(Device.dwFrame))
            Msg("[renderer-vulkan] hiz.reduction frame=%u mips=%u dispatches=%u", Device.dwFrame, context.m_hiz->levels(), context.m_hiz->recorded_dispatches());
    }
    if (context.m_recorded && context.m_render_world && context.m_ray)
        context.m_recorded &= context.m_ray(geometry_consumers, *context.m_level, context.m_shadow_uniform, context.m_light, context.m_ray_data);
    if (context.m_recorded && context.m_render_world && context.m_vsm)
    {
        const bool generated = frame.submission_graph &&
            frame.request_submission_command_buffer &&
            frame.graphics_prepass_pass != FrameSubmissionGraph::INVALID_PASS &&
            frame.graphics_queue_family != VK_QUEUE_FAMILY_IGNORED;
        if (generated)
        {
            FrameImageGraph graph(FrameSubmissionGraph::Queue::Graphics);
            const VkImageSubresourceRange depth_range{ VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 };
            const FrameImageSharing& sharing = context.m_targets->image_sharing();
            const ImageUse sampled_depth_initial_use =
                (geometry_consumers.graphics_queue_flags & VK_QUEUE_COMPUTE_BIT) ? ImageUse::SampledGraphicsCompute : ImageUse::Sampled;
            FrameImageGraph::Resource sampled_depth;
            xr_string error;
            if (!graph.import_image(context.m_targets->sampled_depth_image(frame.image_index), depth_range, sampled_depth, error,
                    FrameSubmissionGraph::Queue::Graphics, 0, sharing.mode, sharing.queue_families, sampled_depth_initial_use, context.m_depth_input_producer_pass))
            {
                Msg("! [renderer-vulkan] VSM depth import failed: %s", error.c_str());
                context.m_recorded = false;
            }
            const auto vsm_pass = graph.add_checked_command_pass("virtual shadow maps", FrameSubmissionGraph::Queue::Graphics,
                [&context, &geometry_consumers](VkCommandBuffer command, xr_string& pass_error)
                {
                    FrameRecordingContext recorded_frame = geometry_consumers;
                    recorded_frame.command_buffer = command;
                    recorded_frame.compute_command_buffer = VK_NULL_HANDLE;
                    recorded_frame.command_queue = FrameSubmissionGraph::Queue::Graphics;
                    recorded_frame.command_queue_flags = geometry_consumers.graphics_queue_flags;
                    if (!context.m_vsm(recorded_frame, context.m_vsm_data))
                    {
                        pass_error = "VSM request and page-render pass failed";
                        return false;
                    }
                    return true;
                });
            if (context.m_recorded && !graph.read(vsm_pass, sampled_depth, ImageUse::SampledGraphicsCompute, error))
            {
                Msg("! [renderer-vulkan] VSM depth dependency setup failed: %s", error.c_str());
                context.m_recorded = false;
            }
            xr_vector<FrameImageGraph::QueueGroup> groups;
            xr_vector<FrameSubmissionGraph::Pass> submission_for_pass;
            const auto queue_family = [&frame](FrameSubmissionGraph::Queue queue)
            {
                return queue == FrameSubmissionGraph::Queue::Graphics ? frame.graphics_queue_family : FrameSubmissionGraph::INVALID_QUEUE_FAMILY;
            };
            ImageStateTracker execution_states;
            FrameImageGraph::ExecutionState execution;
            if (context.m_recorded &&
                (!execution_states.register_image(context.m_targets->sampled_depth_image(frame.image_index), depth_range, sampled_depth_initial_use, error) ||
                    !graph.generate_submission_groups(*frame.submission_graph, queue_family, groups, submission_for_pass, error) ||
                    !graph.begin_execution(execution, error)))
            {
                Msg("! [renderer-vulkan] VSM graph scheduling failed: %s", error.c_str());
                context.m_recorded = false;
            }
            for (const FrameImageGraph::QueueGroup& group : groups)
            {
                if (!context.m_recorded)
                    break;
                if (group.queue != FrameSubmissionGraph::Queue::Graphics)
                {
                    Msg("! [renderer-vulkan] VSM group has an invalid queue class");
                    context.m_recorded = false;
                    break;
                }
                VkCommandBuffer command = VK_NULL_HANDLE;
                if (!frame.request_submission_command_buffer(group.submission, group.queue, command, error))
                {
                    Msg("! [renderer-vulkan] VSM group command buffer unavailable: %s", error.c_str());
                    context.m_recorded = false;
                    break;
                }
                if (!graph.execute_group(group, command, execution_states, execution, { frame.cmd_pipeline_barrier }, error, frame.graphics_queue_flags,
                        frame.semaphore_handoff))
                {
                    Msg("! [renderer-vulkan] VSM group recording failed: %s", error.c_str());
                    context.m_recorded = false;
                    break;
                }
            }
        }
        else
            context.m_recorded &= context.m_vsm(geometry_consumers, context.m_vsm_data);
    }
    // Direct light uploads consume the completed shadow selection and optional screen visibility.
    if (context.m_recorded && context.m_render_world && context.m_light_grid && context.m_targets->depth_only())
    {
        frame.mark_checkpoint(SampledPass::LightGridPrepare, 0);
        context.m_light_grid(frame, context.m_light_grid_data);
        frame.mark_checkpoint(SampledPass::LightGridPrepare, 1);
    }
}

void DeferredFrame::record_motion(DeferredFrame& context, const FrameRecordingContext& frame, FrameRecordingContext& geometry_consumers, bool gbuffer_depth)
{
    using SampledPass = FrameRecordingContext::SampledPass;
    if (context.m_recorded && context.m_camera_motion_enabled)
    {
        FrameImageGraph graph(FrameSubmissionGraph::Queue::Graphics);
        xr_string error;
        const VkImageSubresourceRange depth_range{ VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 };
        const FrameImageSharing& sharing = context.m_targets->image_sharing();
        const VkImage depth = context.m_targets->depth_image(frame.image_index);
        const VkImage sampled = context.m_targets->sampled_depth_image(frame.image_index);
        const bool copy_depth = gbuffer_depth && context.m_targets->depth_copy_needed(frame.image_index, false);
        const ImageUse initial_use = copy_depth ? ImageUse::Undefined : ImageUse::SampledGraphicsCompute;
        const ImageUse sampled_depth_use = (frame.graphics_queue_flags & VK_QUEUE_COMPUTE_BIT) ? ImageUse::SampledGraphicsCompute : ImageUse::Sampled;
        FrameImageGraph::Resource sampled_depth;
        if (!graph.import_image(sampled, depth_range, sampled_depth, error, FrameSubmissionGraph::Queue::Graphics, 0, sharing.mode, sharing.queue_families,
                initial_use))
        {
            Msg("! [renderer-vulkan] depth-copy graph import failed: %s", error.c_str());
            context.m_recorded = false;
        }
        std::optional<FrameImageGraph::Pass> depth_ready_pass;
        if (context.m_recorded && copy_depth)
        {
            FrameImageGraph::Resource geometry_depth;
            const auto depth_copy_pass = graph.add_checked_command_pass("G-buffer depth copy", FrameSubmissionGraph::Queue::Graphics,
                [&context, &frame](VkCommandBuffer command, xr_string& pass_error)
                {
                    if (context.m_render_world)
                        frame.mark_pass(SampledPass::DepthCopy, 0, command);
                    if (!context.m_targets->record_depth_copy(command, frame.image_index))
                    {
                        pass_error = "G-buffer depth copy recording failed";
                        return false;
                    }
                    if (context.m_render_world)
                        frame.mark_pass(SampledPass::DepthCopy, 1, command);
                    return true;
                });
            depth_ready_pass = graph.add_pass("G-buffer depth ready", FrameSubmissionGraph::Queue::Graphics, [] {});
            if (!graph.import_image(depth, depth_range, geometry_depth, error, FrameSubmissionGraph::Queue::Graphics, 0, sharing.mode, sharing.queue_families,
                    ImageUse::DepthStencilProduced) ||
                !graph.read(depth_copy_pass, geometry_depth, ImageUse::TransferSource, error) ||
                !graph.write(depth_copy_pass, sampled_depth, ImageUse::TransferDestination, sampled_depth, error) ||
                !graph.read(*depth_ready_pass, geometry_depth, ImageUse::DepthStencilReadOnly, error) ||
                !graph.read(*depth_ready_pass, sampled_depth, sampled_depth_use, error))
            {
                Msg("! [renderer-vulkan] depth-copy graph setup failed: %s", error.c_str());
                context.m_recorded = false;
            }
        }
        const auto register_depth_images = [&](ImageStateTracker& states)
        {
            return states.register_image(sampled, depth_range, initial_use, error) &&
                (!copy_depth || states.register_image(depth, depth_range, ImageUse::DepthStencilProduced, error));
        };
        const auto motion_pass = graph.add_checked_command_pass("camera motion vectors", FrameSubmissionGraph::Queue::Graphics,
            [&context, &frame](VkCommandBuffer command, xr_string& pass_error)
            {
                FrameRecordingContext recorded_frame = frame;
                recorded_frame.command_buffer = command;
                recorded_frame.compute_command_buffer = VK_NULL_HANDLE;
                recorded_frame.command_queue = FrameSubmissionGraph::Queue::Graphics;
                recorded_frame.command_queue_flags = frame.graphics_queue_flags;
                if (context.m_render_world)
                    recorded_frame.mark_pass(SampledPass::CameraMotion, 0);
                if (!context.m_motion->record(recorded_frame, &pass_error))
                {
                    if (pass_error.empty())
                        pass_error = "camera motion-vector pass failed";
                    return false;
                }
                if (context.m_render_world)
                    recorded_frame.mark_pass(SampledPass::CameraMotion, 1);
                return true;
            });
        if (context.m_recorded &&
            (!graph.read(motion_pass, sampled_depth, sampled_depth_use, error) || (depth_ready_pass && !graph.depends_on(motion_pass, *depth_ready_pass, error))))
        {
            Msg("! [renderer-vulkan] motion graph depth dependency failed: %s", error.c_str());
            context.m_recorded = false;
        }
        FrameImageGraph::Pass object_velocity_pass = ~0u;
        if (context.m_render_world && context.m_object_velocity)
        {
            object_velocity_pass = graph.add_checked_command_pass("object velocity overlay", FrameSubmissionGraph::Queue::Graphics,
                [&context, &frame](VkCommandBuffer command, xr_string& pass_error)
                {
                    FrameRecordingContext recorded_frame = frame;
                    recorded_frame.command_buffer = command;
                    recorded_frame.compute_command_buffer = VK_NULL_HANDLE;
                    recorded_frame.command_queue = FrameSubmissionGraph::Queue::Graphics;
                    recorded_frame.command_queue_flags = frame.graphics_queue_flags;
                    recorded_frame.mark_pass(SampledPass::ObjectMotion, 0);
                    if (!context.m_object_velocity(recorded_frame, context.m_object_velocity_data, pass_error))
                        return false;
                    recorded_frame.mark_pass(SampledPass::ObjectMotion, 1);
                    return true;
                });
            if (!graph.depends_on(object_velocity_pass, motion_pass, error))
            {
                Msg("! [renderer-vulkan] motion graph dependency failed: %s", error.c_str());
                context.m_recorded = false;
            }
        }

        const bool generated = frame.submission_graph &&
            frame.request_submission_command_buffer &&
            frame.graphics_prepass_pass != FrameSubmissionGraph::INVALID_PASS &&
            frame.graphics_queue_family != VK_QUEUE_FAMILY_IGNORED;
        if (context.m_recorded && generated)
        {
            xr_vector<FrameImageGraph::QueueGroup> groups;
            xr_vector<FrameSubmissionGraph::Pass> submission_for_pass;
            const auto queue_family = [&frame](FrameSubmissionGraph::Queue queue)
            {
                return queue == FrameSubmissionGraph::Queue::Graphics ? frame.graphics_queue_family : FrameSubmissionGraph::INVALID_QUEUE_FAMILY;
            };
            ImageStateTracker execution_states;
            FrameImageGraph::ExecutionState execution;
            if (!register_depth_images(execution_states))
            {
                Msg("! [renderer-vulkan] depth-copy state tracking failed: %s", error.c_str());
                context.m_recorded = false;
            }
            if (!graph.generate_submission_groups(*frame.submission_graph, queue_family, groups, submission_for_pass, error) ||
                !graph.begin_execution(execution, error))
            {
                Msg("! [renderer-vulkan] motion graph scheduling failed: %s", error.c_str());
                context.m_recorded = false;
            }
            for (const FrameImageGraph::QueueGroup& group : groups)
            {
                if (!context.m_recorded)
                    break;
                if (group.queue != FrameSubmissionGraph::Queue::Graphics ||
                    !frame.submission_graph->depends_on(group.submission, frame.graphics_prepass_pass, error))
                {
                    Msg("! [renderer-vulkan] motion group has an invalid graphics dependency: %s", error.c_str());
                    context.m_recorded = false;
                    break;
                }
                VkCommandBuffer command = VK_NULL_HANDLE;
                if (!frame.request_submission_command_buffer(group.submission, group.queue, command, error))
                {
                    Msg("! [renderer-vulkan] motion group command buffer unavailable: %s", error.c_str());
                    context.m_recorded = false;
                    break;
                }
                if (!graph.execute_group(group, command, execution_states, execution, { frame.cmd_pipeline_barrier }, error, frame.graphics_queue_flags,
                        frame.semaphore_handoff))
                {
                    Msg("! [renderer-vulkan] motion group recording failed: %s", error.c_str());
                    context.m_recorded = false;
                    break;
                }
                context.m_depth_input_producer_pass = group.submission;
                geometry_consumers.geometry_motion_submission_pass = group.submission;
            }
        }
        else if (context.m_recorded)
        {
            ImageStateTracker execution_states;
            if (!register_depth_images(execution_states))
            {
                Msg("! [renderer-vulkan] depth-copy state tracking failed: %s", error.c_str());
                context.m_recorded = false;
            }
            if (!graph.execute(frame.command_buffer, execution_states, { frame.cmd_pipeline_barrier }, error, frame.command_queue_flags,
                    frame.semaphore_handoff, frame.command_queue))
            {
                Msg("! [renderer-vulkan] motion graph recording failed: %s", error.c_str());
                context.m_recorded = false;
            }
        }
    }
    else if (context.m_recorded)
    {
        const bool geometry_depth_is_clear = !context.m_render_world;
        if (gbuffer_depth && context.m_targets->depth_copy_needed(frame.image_index, geometry_depth_is_clear))
        {
            frame.mark_pass(SampledPass::DepthCopy, 0);
            context.m_recorded = context.m_targets->copy_depth(frame, geometry_depth_is_clear);
            if (context.m_recorded)
                frame.mark_pass(SampledPass::DepthCopy, 1);
        }
        if (context.m_recorded && context.m_motion && context.m_motion->ready())
        {
            xr_string error;
            if (!context.m_motion->prepare_unused_image(frame, error))
            {
                Msg("! [renderer-vulkan] motion-vector image layout failed: %s", error.c_str());
                context.m_recorded = false;
            }
        }
    }
}

void DeferredFrame::lighting(const FrameRecordingContext& frame, void* user_data)
{
    auto& context = *static_cast<DeferredFrame*>(user_data);
    if (!context.m_recorded)
        return;
    const bool clear_only =
        frame.lighting_without_depth && frame.probe_mode(PassBeginProbeMode::LightingClearOnly) && frame.pass_begin_probe->lighting_color_clear;
    const bool omit_combine =
        frame.lighting_without_depth && frame.probe_mode(PassBeginProbeMode::LightingNoCombine) && frame.pass_begin_probe->lighting_color_clear;
    if (clear_only)
        return;
    frame.forward_points_written = false;
    // Local lights and forward overlays still consume the loaded scene color.
    if (context.m_render_world && !omit_combine && !frame.prepass_color_written)
    {
        constexpr auto sampled_pass = FrameRecordingContext::SampledPass::LightingCombine;
        frame.mark_pass(sampled_pass, 0);
        context.m_recorded &= context.m_pass->record_lighting(frame,
            context.m_targets->depth_only() ? VK_NULL_HANDLE : context.m_targets->multisampled_lighting_set(frame.image_index), context.m_light,
            context.m_weather_set, context.m_weather_set ? &context.m_weather : nullptr, context.m_shadow_uniform.options[1] <= .5f);
        if (context.m_targets->depth_only() && context.m_recorded && !frame.probe_mode(PassBeginProbeMode::GBufferClearOnly))
        {
            // Reuse visibility, skinning, detail culling and material selection
            // from the prepass. Each timestamp query may only be written once.
            auto color = frame;
            color.pass_timestamps = {};
            context.m_pass->invalidate_geometry_cache();
            if (context.m_level_visuals)
                context.m_level_visuals(color, context.m_level_data);
            else
            {
                float transform[16];
                std::memcpy(transform, context.m_mvp, sizeof(transform));
                context.m_recorded &= context.m_level->record(color, *context.m_pass, transform, GeometryPhase::OpaqueAndAlphaTest);
            }
            if (context.m_models && !frame.probe_mode(PassBeginProbeMode::GBufferNoModels))
                context.m_models(color, context.m_models_data);
            context.m_pass->invalidate_geometry_cache();
        }
        frame.mark_pass(sampled_pass, 1);
    }
    if (context.m_render_world && context.m_local_lighting && context.m_shadow_uniform.options[1] < 2.5f && !frame.probe_mode(PassBeginProbeMode::LightingNoLocal))
        context.m_local_lighting(frame, context.m_dynamic_shadow_faces, context.m_local_data);
    if (!context.m_water)
        overlay(frame, user_data);
}

bool DeferredFrame::lighting_inputs(uint32_t image_index, const FrameSampledImageSink& sink, void* user_data, xr_string& error)
{
    const auto& context = *static_cast<DeferredFrame*>(user_data);
    if (!context.m_targets)
    {
        error = "deferred lighting has no G-buffer targets";
        return false;
    }
    const FrameImageSharing& sharing = context.m_targets->image_sharing();
    for (uint32_t attachment = 0; attachment < context.m_targets->graph_attachment_count(); ++attachment)
    {
        if (!context.m_targets->lighting_samples_attachment(attachment))
            continue;
        const VkImageAspectFlags aspect = context.m_targets->graph_attachment_aspect(attachment);
        const VkImage image = context.m_targets->graph_attachment_image(image_index, attachment);
        if (!image)
        {
            error = "deferred lighting G-buffer attachment is unavailable";
            return false;
        }
        const ImageUse producer_use = aspect == VK_IMAGE_ASPECT_DEPTH_BIT ? ImageUse::DepthStencilProduced : ImageUse::SampledGraphicsCompute;
        if (!sink(
                {
                    image, { aspect, 0, 1, 0, 1 },
                     aspect == VK_IMAGE_ASPECT_DEPTH_BIT ? ImageUse::DepthStencilReadOnly : ImageUse::SampledGraphicsCompute,
                    sharing, context.m_gbuffer_input_producer_pass, producer_use
        },
                error))
            return false;
    }
    const VkImage depth = context.m_targets->sampled_depth_image(image_index);
    if (!depth)
    {
        error = "deferred lighting sampled depth is unavailable";
        return false;
    }
    if (!sink(
            {
                depth, { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 },
                 ImageUse::SampledGraphicsCompute, sharing, context.m_depth_input_producer_pass,
                ImageUse::SampledGraphicsCompute
    },
            error))
        return false;
    const VkImageSubresourceRange shadow_range{ VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 };
    if (context.m_shadows &&
        !sink({ context.m_shadows->image(image_index), shadow_range, ImageUse::DepthStencilReadOnly, {}, context.m_gbuffer_input_producer_pass,
                  ImageUse::DepthStencilReadOnly },
            error))
        return false;
    if (context.m_rain_shadows &&
        !sink({ context.m_rain_shadows->image(image_index), shadow_range, ImageUse::DepthStencilReadOnly, {}, context.m_gbuffer_input_producer_pass,
                  ImageUse::DepthStencilReadOnly },
            error))
        return false;
    if (context.m_render_world && context.m_local_shadows && context.m_local_lights && (context.m_targets->depth_only() || !context.m_local_lights->empty()))
    {
        const VkImageSubresourceRange local_range{ context.m_local_shadows->image_aspects(), 0, 1, 0, 1 };
        if (!sink({ context.m_local_shadows->image(image_index), local_range, ImageUse::DepthStencilReadOnly, {}, context.m_gbuffer_input_producer_pass,
                      ImageUse::DepthStencilReadOnly },
                error))
            return false;
    }
    error.clear();
    return true;
}

bool DeferredFrame::capture(VkCommandBuffer command, VkImage image, uint32_t index, void* user_data, xr_string& error)
{
    auto& context = *static_cast<DeferredFrame*>(user_data);
    if (!context.m_water->write_uniform(index, context.m_water_uniform, error))
    {
        context.m_recorded = false;
        return false;
    }
    if (!context.m_water->capture(command, image, index))
    {
        context.m_recorded = false;
        error = "water scene image capture failed";
        return false;
    }
    error.clear();
    return true;
}

void DeferredFrame::overlay(const FrameRecordingContext& frame, void* user_data)
{
    auto& context = *static_cast<DeferredFrame*>(user_data);
    using SampledPass = FrameRecordingContext::SampledPass;
    const auto sampled_pass = context.m_water ? SampledPass::WaterOverlay : SampledPass::LightingInlineForward;
    frame.mark_pass(sampled_pass, 0);
    const float debug_mode = context.m_shadow_uniform.options[1];
    // Only the full-screen base view shows forward particles and the HUD.
    // Their screen-space coordinates do not map into the repeated G-buffer
    // panels and would contaminate the shadow, lightmap and albedo views.
    const bool isolated_gbuffer = debug_mode > 0.5f && (debug_mode < 1.5f || debug_mode > 2.5f);
    if (context.m_render_world && !isolated_gbuffer)
    {
        auto overlay_frame = frame;
        if (context.m_transparent)
            context.m_transparent(overlay_frame, context.m_transparent_data);
        else if (!context.m_level_visuals)
        {
            float transform[16];
            std::memcpy(transform, context.m_mvp, sizeof(transform));
            context.m_recorded &= context.m_level->record(overlay_frame, *context.m_pass, transform, GeometryPhase::Transparent);
        }
    }
    if (!(context.m_distortion && context.m_water && context.m_render_world))
        foreground(frame, user_data);
    frame.mark_pass(sampled_pass, 1);
}

bool DeferredFrame::capture_distortion(VkCommandBuffer command, VkImage image, uint32_t index, void* user_data, xr_string& error)
{
    auto& context = *static_cast<DeferredFrame*>(user_data);
    const float mode = context.m_shadow_uniform.options[1];
    if (mode > .5f && (mode < 1.5f || mode > 2.5f))
    {
        error.clear();
        return true;
    }
    if (!context.m_water->capture(command, image, index))
    {
        context.m_recorded = false;
        error = "water refraction image capture failed";
        return false;
    }
    const VkFramebuffer target = context.m_water->distortion_framebuffer(index);
    context.m_frame->record_distortion_mask(command, index, context.m_distortion, context.m_distortion_data, target);
    if (target)
        context.m_water->finish_distortion_field(command, index);
    else if (!context.m_water->capture_distortion(command, image, index))
    {
        context.m_recorded = false;
        error = "water distortion image capture failed";
        return false;
    }
    error.clear();
    return true;
}

bool DeferredFrame::validate_recording(void* user_data, xr_string& error)
{
    auto& context = *static_cast<DeferredFrame*>(user_data);
    if (!context.m_recorded)
    {
        error = "Vulkan deferred level command recording failed";
        return false;
    }
    return !context.m_external_validation || context.m_external_validation(context.m_external_validation_data, error);
}

void DeferredFrame::distortion_overlay(const FrameRecordingContext& frame, void* user_data)
{
    auto& context = *static_cast<DeferredFrame*>(user_data);
    const float debug_mode = context.m_shadow_uniform.options[1];
    const bool isolated_gbuffer = debug_mode > .5f && (debug_mode < 1.5f || debug_mode > 2.5f);
    if (!isolated_gbuffer)
        context.m_recorded &= context.m_pass->composite_distortion(frame, context.m_water->distortion_framebuffer(frame.image_index) != VK_NULL_HANDLE);
    foreground(frame, user_data);
}

void DeferredFrame::foreground(const FrameRecordingContext& frame, void* user_data)
{
    auto& context = *static_cast<DeferredFrame*>(user_data);
    const float debug_mode = context.m_shadow_uniform.options[1];
    const bool isolated_gbuffer = debug_mode > .5f && (debug_mode < 1.5f || debug_mode > 2.5f);
    // Rain belongs in front of scene refraction but still tests world depth.
    if (context.m_render_world && !isolated_gbuffer && context.m_rain)
    {
        using SampledPass = FrameRecordingContext::SampledPass;
        frame.mark_pass(SampledPass::RainForeground, 0);
        context.m_rain(frame, context.m_rain_data);
        frame.mark_pass(SampledPass::RainForeground, 1);
    }
    // First-person models need the world's lighting and weather descriptors.
    // Loading screens and menus only submit the 2D interface.
    if (context.m_render_world && context.m_hud && !isolated_gbuffer)
    {
        context.m_frame->clear_depth(frame.command_buffer);
        context.m_hud(frame, context.m_hud_data);
    }
    if (context.m_ui)
        context.m_ui(frame, context.m_ui_data);
}

bool DeferredFrame::render(FrameContext& frame, GBufferTargets& targets, const GpuLevel& level, DeferredPass& pass, const float (&mvp)[16],
    const DeferredLight& light, FrameStatus& status, xr_string& error, FrameRecorder ui, void* ui_data, FrameRecorder hud, void* hud_data,
    FrameRecorder models, void* models_data, FrameRecorder transparent, void* transparent_data, FrameRecorder level_visuals, void* level_data,
    bool render_world, bool clear_target, VkDescriptorSet weather_set, const WeatherLighting* weather, FrameReadbackRecorder readback, void* readback_data,
    FrameRecorder compositor, void* compositor_data, SunShadowTargets* shadows, const SunShadowUniform* shadow_uniform, LocalShadowTargets* local_shadows,
    const xr_vector<LocalLightUniform>* local_lights, LocalLightRecorder local_lighting, void* local_data, WaterTargets* water, SunShadowTargets* rain_shadows,
    const WaterSceneUniform* water_uniform, FrameInterpassRecorder final_capture, void* final_capture_data, FrameRecorder final_overlay,
    void* final_overlay_data, FrameInterpassRecorder display_capture, void* display_capture_data, FrameRecorder display_grade, void* display_grade_data,
    FrameRecordValidation validate_recording, void* validation_data)
{
    m_targets = &targets;
    m_shadows = shadows;
    if (shadow_uniform)
        m_shadow_uniform = *shadow_uniform;
    m_local_shadows = local_shadows;
    m_local_lights = local_lights;
    m_local_lighting = local_lighting;
    m_local_data = local_data;
    m_water = water;
    m_rain_shadows = rain_shadows;
    if (water_uniform)
        m_water_uniform = *water_uniform;
    m_frame = &frame;
    m_level = &level;
    m_pass = &pass;
    m_mvp = mvp;
    m_light = light;
    m_weather_set = weather_set;
    if (weather)
        m_weather = *weather;
    // Native 2D UI follows scene postprocessing; the 3D HUD stays in foreground.
    const bool native_ui = frame.presentation_render_pass() != VK_NULL_HANDLE;
    m_ui = native_ui ? nullptr : ui;
    m_ui_data = ui_data;
    m_hud = hud;
    m_hud_data = hud_data;
    m_models = models;
    m_models_data = models_data;
    m_transparent = transparent;
    m_transparent_data = transparent_data;
    m_level_visuals = level_visuals;
    m_level_data = level_data;
    m_render_world = render_world;
    m_recorded = true;
    m_external_validation = validate_recording;
    m_external_validation_data = validation_data;
    m_compositor = compositor;
    m_compositor_data = compositor_data;
    const VkClearColorValue clear{
        { 0, 0, 0, 1 }
    };
    const bool refract_world = m_distortion && m_water && m_render_world;
    const bool request_async_compute =
        render_world && (m_compute || (m_light_grid && !m_targets->depth_only() && (m_ray || m_vsm || !frame.prefer_inline_spatial_compute())));
    const auto capture_scene = m_water ? capture : nullptr;
    const bool rendered = frame.render_frame(clear, status, error, lighting, this, readback, readback_data, geometry, this, clear_target, m_compositor,
        m_compositor_data, capture_scene, this, capture_scene ? overlay : nullptr, this, native_ui ? nullptr : final_capture, final_capture_data,
        native_ui ? nullptr : final_overlay, final_overlay_data, refract_world ? capture_distortion : nullptr, this, refract_world ? distortion_overlay : nullptr,
        this, native_ui ? ui : nullptr, ui_data, native_ui ? final_capture : nullptr, final_capture_data, native_ui ? final_overlay : nullptr,
        final_overlay_data, display_capture, display_capture_data, display_grade, display_grade_data, request_async_compute, DeferredFrame::validate_recording,
        this, DeferredFrame::lighting_inputs, this, !m_targets->depth_only() && m_render_world && m_water && g_skip_unused_lighting_depth_io);
    if (!rendered || !m_recorded)
    {
        targets.invalidate_sampled_depth();
        for (auto* map : { m_shadows, m_rain_shadows })
            if (map)
                map->invalidate_contents();
        if (rendered)
            error = "Vulkan deferred level command recording failed";
        return false;
    }
    error.clear();
    return true;
}
} // namespace xray::render::vulkan
