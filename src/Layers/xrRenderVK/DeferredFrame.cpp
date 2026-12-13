#include "xrEngine/stdafx.h"
#include "DeferredFrame.h"
#include "OpaqueSecondary.h"
#include "xrCore/Threading/ParallelFor.hpp"
#include <cstdlib>
#include "FrameImageGraph.h"
#include "ShadowStability.h"
#include "LevelVisibility.h"
#include "ReceiverBounds.h"
#include "VulkanSettings.h"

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
enum class OpaqueMode { Direct, Automatic, Forced };

OpaqueMode read_opaque_mode()
{
    const char* value = std::getenv("XRAY_VK_OPAQUE_PACKETS");
    if (value && std::strcmp(value, "1") == 0) return OpaqueMode::Forced;
    if (value && std::strcmp(value, "0") == 0) return OpaqueMode::Direct;
    return OpaqueMode::Automatic;
}

OpaqueMode opaque_mode()
{
    static const auto mode = read_opaque_mode();
    return mode;
}

using OpaqueClock = std::chrono::steady_clock;
double elapsed_us(OpaqueClock::time_point start)
{
    return std::chrono::duration<double, std::micro>(OpaqueClock::now() - start).count();
}

bool record_opaque_packets(DeferredPass& pass, ScenePassDispatch& vk, GBufferTargets& targets,
    const FrameRecordingContext& frame, FrameRecordingContext& geometry,
    const std::function<void()>& produce, bool& secondary, OpaqueCost& cost, bool forced)
{
    geometry = frame;
    geometry.render_pass = targets.render_pass();
    geometry.framebuffer = targets.framebuffer(frame.image_index);
    if (!geometry.render_pass || !geometry.framebuffer) return false;
    std::vector<OpaquePacket> packets;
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
        if (packet.draws()) cost.packet(packet.command_count());
    const auto count = TaskScheduler && (forced || cost.jobs > 1) ? batch.prepare() : 0u;
    if (count)
    {
        auto& task = xr_parallel_for(TaskRange<uint32_t>(0, count, 1), false, [&batch](const TaskRange<uint32_t>& range) {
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
    if (!targets.begin(frame, geometry, true, secondary)) return false;
    if (secondary)
        batch.execute(frame.command_buffer);
    else
        for (const auto& packet : packets) packet.replay(frame.command_buffer);
    cost.assembly = elapsed_us(assembly);
    if (forced && vulkan_diagnostic_sample(Device.dwFrame))
    {
        Msg("[renderer-vulkan] opaque.secondary jobs=%u executed=%d", count, int(secondary));
        for (const auto& packet : packets)
            Msg("[renderer-vulkan] opaque.packet order=%u draws=%u", packet.order(), packet.draws());
    }
    return true;
}

FrameRecordingContext::ShadowLodView local_shadow_lod_view(const LocalLightUniform& light, uint32_t face)
{
    const auto& matrix = light.shadow_matrices[face];
    const float vertical_scale = std::hypot(matrix[1], matrix[5], matrix[9]);
    constexpr float radians_to_degrees = 57.29577951308232f;
    const float fov = 2.f * std::atan2(1.f, vertical_scale) * radians_to_degrees;
    return {{light.position_range[0], light.position_range[1], light.position_range[2]}, fov};
}
}

void DeferredFrame::geometry(const FrameRecordingContext &frame, void *user_data)
{
    using SampledPass = FrameRecordingContext::SampledPass;
    auto &context = *static_cast<DeferredFrame *>(user_data);
    context.gbuffer_input_producer_pass_ = frame.graphics_prepass_pass;
    context.depth_input_producer_pass_ = frame.graphics_prepass_pass;
    context.pass_->notify_frame_ready(frame.frame_index, frame.image_index);
    if (context.hud_depth_ && context.hud_ && context.render_world_ && !frame.pass_begin_probe)
        context.hud_depth_(frame, context.hud_data_);
    const bool draw_sun_shadows = context.render_world_ && context.shadow_uniform_.options[2] >= 0.f &&
        (context.light_.color[0] > 1e-4f || context.light_.color[1] > 1e-4f || context.light_.color[2] > 1e-4f);
    const bool draw_rain_shadows = context.render_world_ && context.shadow_uniform_.rain_params[0] > 1e-4f;
    // Publish a single cut before the first consumer. Never replace pages
    // between reflection, shadow, main and motion-vector passes.
    const auto publish_pages = [&](const float* mirror) {
        if (!context.level_ || !context.level_->streams_cluster_pages() || !context.render_world_) return;
        std::vector<ClusterPageView> views;
        views.emplace_back(context.mvp_, frame.extent.width, frame.extent.height);
        if (mirror)
        {
            const auto extent = context.water_->reflection_extent();
            views.emplace_back(mirror, extent.width, extent.height);
        }
        if (draw_sun_shadows && context.shadows_)
        {
            const auto size = context.shadows_->size();
            views.emplace_back(context.shadow_uniform_.sun_view_projection, size, size);
        }
        if (draw_rain_shadows && context.rain_shadows_)
        {
            const auto size = context.rain_shadows_->size();
            views.emplace_back(context.shadow_uniform_.rain_view_projection, size, size);
        }
        if (context.local_shadows_ && context.local_lights_)
            for (const auto& light : *context.local_lights_)
            {
                if (light.shadow_params[2] <= .5f) continue;
                const auto slot = uint32_t(light.shadow_params[0]) / LocalShadowFaces;
                if (slot >= LocalShadowSlots) continue;
                const uint32_t faces = light.color_type[3] >= .5f ? 1 : LocalShadowFaces;
                for (uint32_t face = 0; face < faces; ++face)
                {
                    const auto size = context.local_shadows_->face_extent(slot, face);
                    views.emplace_back(light.shadow_matrices[face], size.width, size.height);
                }
            }
        context.level_->update_cluster_pages(frame.frame_index, views);
    };
    if (context.water_ && context.water_->reflection_pass())
    {
        auto& water = *context.water_;
        auto& scene = context.water_uniform_;
        const auto revision = context.level_->revision();
        const auto& visibility = water.prepare_visibility(frame, context.level_->reflection_surface_count(), revision);
        const auto plane = context.level_->reflection_plane(scene.view_projection, scene.camera_position,
            visibility, water.previous_plane(revision));
        using Update = WaterTargets::ReflectionUpdate;
        float reflection_projection[16]{};
        context.pass_->set_water_reflection_lighting(context.shadow_uniform_.ambient_color,
            context.shadow_uniform_.hemi_color, context.light_);
        const auto& light = context.pass_->water_reflection_lighting();
        if (!plane)
            water.no_reflection_plane();
        const auto update = plane ? water.reflection_view(scene, plane->height, revision,
            plane->visible, light, reflection_projection) : Update::Reuse;
        publish_pages(update == Update::Full || update == Update::Background ? reflection_projection : nullptr);
        if (update != Update::Reuse)
        {
            frame.mark_pass(SampledPass::WaterReflection, 0);
            FrameRecordingContext reflection;
            water.begin_reflection(frame, reflection, update);
            context.level_->bound_reflection(reflection, reflection_projection, plane->height);
            if (update != Update::Models)
            {
                const float eye[]{scene.camera_position[0], 2.f * plane->height - scene.camera_position[1],
                    scene.camera_position[2]};
                const bool recorded = context.level_->record_reflection(reflection, *context.pass_,
                    reflection_projection, eye);
                if (!recorded)
                {
                    water.end_reflection(reflection, scene, reflection_projection, plane->height, revision, light);
                    water.invalidate_reflection();
                    context.recorded_ = false;
                    return;
                }
            }
            if (update == Update::Background)
            {
                water.end_reflection(reflection, scene, reflection_projection, plane->height, revision, light);
                const auto scissor = reflection.geometry_scissor;
                water.begin_reflection(frame, reflection, Update::Models);
                reflection.geometry_scissor = scissor;
            }
            if (context.shadow_models_)
                context.shadow_models_(reflection, reflection_projection, nullptr, context.shadow_models_data_);
            water.end_reflection(reflection, scene, reflection_projection, plane->height, revision, light);
            frame.mark_pass(SampledPass::WaterReflection, 1);
        }
        water.initialize_reflection_sample(frame);
        if (plane)
            water.use_reflection(scene, plane->height, revision);
    }
    else
        publish_pages(nullptr);
    FrameRecordingContext compute_frame = frame;
    if (frame.compute_command_buffer)
    {
        compute_frame.command_buffer = frame.compute_command_buffer;
        compute_frame.compute_command_buffer = VK_NULL_HANDLE;
        compute_frame.command_queue_flags = frame.compute_queue_flags;
        compute_frame.semaphore_handoff = frame.semaphore_handoff;
    }
    if (context.render_world_ && context.compute_)
    {
        std::string error;
        compute_frame.mark_checkpoint(SampledPass::PreGeometryParticles, 0);
        if (!context.compute_(compute_frame, context.compute_data_, error))
        {
            Msg("! [renderer-vulkan] pre-geometry compute failed: %s", error.c_str());
            context.recorded_ = false;
            return;
        }
        compute_frame.mark_checkpoint(SampledPass::PreGeometryParticles, 1);
    }
    if (context.render_world_ && context.light_grid_)
    {
        compute_frame.mark_checkpoint(SampledPass::LightGridPrepare, 0);
        context.light_grid_(compute_frame, context.light_grid_data_);
        compute_frame.mark_checkpoint(SampledPass::LightGridPrepare, 1);
    }
    const bool update_sun_map = context.shadows_ && context.shadows_->needs_pass(frame.image_index, draw_sun_shadows);
    const bool update_rain_map = context.rain_shadows_ &&
        context.rain_shadows_->needs_pass(frame.image_index, draw_rain_shadows);
    const float* receiver_projection = update_sun_map && draw_sun_shadows ? context.mvp_ : nullptr;
    const uint32_t sun_size = context.shadows_ ? context.shadows_->size() : 0;
    const SunShadowReceivers receivers(receiver_projection, context.shadow_uniform_.sun_view_projection, sun_size);
    if (context.render_world_)
    {
        float camera_mvp[16];
        std::memcpy(camera_mvp, context.mvp_, sizeof(camera_mvp));
        std::string error;
        // This slot's fence has completed. Upload transparent detail instances
        // before either motion or color can submit commands consuming them.
        if (!context.level_->prepare_transparent_details(frame, camera_mvp, context.pass_->detail_wind_amplitude()))
        {
            Msg("! [renderer-vulkan] transparent detail preparation failed");
            context.recorded_ = false;
            return;
        }
        frame.mark_pass(SampledPass::DetailPreparation, 0);
        if (!context.level_->record_detail_cull(frame, camera_mvp, error, context.pass_->detail_wind_amplitude()) &&
            Device.dwFrame % 300 == 0)
            Msg("! [renderer-vulkan] GPU details use CPU preparation: %s", error.c_str());
        if (detail_shadow_radius > 0 && !context.level_->prepare_detail_shadows(frame,
                context.pass_->detail_wind_amplitude(), receiver_projection ? &receivers : nullptr,
                context.local_shadows_ ? context.local_lights_ : nullptr, error))
        {
            Msg("! [renderer-vulkan] detail shadow preparation failed: %s", error.c_str());
            context.recorded_ = false;
            return;
        }
        if (!context.level_->record_detail_interaction(frame, error))
        {
            Msg("! [renderer-vulkan] GPU detail interaction failed: %s", error.c_str());
            context.level_->disable_detail_interaction();
            context.recorded_ = false;
            return;
        }
        frame.mark_pass(SampledPass::DetailPreparation, 1);
    }
    if (context.render_world_ && context.level_->has_cluster_visibility())
    {
        float camera_mvp[16];
        std::memcpy(camera_mvp, context.mvp_, sizeof(camera_mvp));
        std::string error;
        // The sun-shadow draw below consumes the generated indirect commands
        // in this graphics prepass. Record culling on the same queue so its
        // compute-to-indirect barrier orders the producer before that draw;
        // the independent light-grid and particle work remains asynchronous.
        const bool hiz_history_valid = context.hiz_dynamic_mask_enabled_ && context.hiz_ &&
            context.hiz_->previous_view_is_dynamic_safe() && context.motion_ &&
            context.motion_->current_view_valid() && context.motion_->history_valid();
        const uint32_t shadow_size = context.shadows_ ? context.shadows_->size() : SunShadowTargets::Size;
        if (!context.level_->record_cluster_visibility(frame, camera_mvp,
                context.shadow_uniform_.sun_view_projection, shadow_size, error,
                hiz_history_valid ? context.motion_->previous_view_projection() : nullptr,
                hiz_history_valid ? context.hiz_->previous_image() : VK_NULL_HANDLE,
                hiz_history_valid ? context.hiz_->previous_view() : VK_NULL_HANDLE,
                hiz_history_valid ? context.hiz_->sampler() : VK_NULL_HANDLE,
                hiz_history_valid ? &context.hiz_->sharing() : nullptr,
                hiz_history_valid ? context.hiz_->levels() : 0, hiz_history_valid))
        {
            Msg("! [renderer-vulkan] Cluster DAG visibility compute failed: %s", error.c_str());
            context.recorded_ = false;
            return;
        }
        if (context.visibility_)
            context.visibility_(frame, *context.level_, camera_mvp, context.visibility_data_);
    }
    const auto has_local_shadow_inputs = [&context] {
        return context.local_shadows_ && context.render_world_ && context.local_lights_ &&
            !context.local_lights_->empty();
    };
    LocalShadowTargets::FaceMasks dynamic_shadow_faces{};
    const auto prepare_local_shadow_lights = [&context, &has_local_shadow_inputs, &dynamic_shadow_faces](uint32_t image) {
        if (!has_local_shadow_inputs())
            return true;
        std::string error;
        if (!context.local_shadows_->reserve_lights(image, context.local_lights_->size(), error))
        {
            Msg("! [renderer-vulkan] local light storage: %s", error.c_str());
            return false;
        }
        for (uint32_t i = 0; i < context.local_lights_->size(); ++i)
        {
            if (!context.local_shadows_->write_light(image, i, (*context.local_lights_)[i], dynamic_shadow_faces, error))
            {
                Msg("! [renderer-vulkan] local light uniform write failed: %s", error.c_str());
                return false;
            }
        }
        return true;
    };
    std::optional<VkRect2D> caster_scissor;
    if (receiver_projection && !frame.viewport_offset.x && !frame.viewport_offset.y)
    {
        const auto bounds = receivers.raster_bounds(context.shadow_uniform_.sun_view_projection, sun_size);
        const uint32_t width = bounds[2] - bounds[0], height = bounds[3] - bounds[1];
        if (width && height && (width < sun_size || height < sun_size))
            caster_scissor = VkRect2D{{int32_t(bounds[0]), int32_t(bounds[1])}, {width, height}};
        if (Device.dwFrame % 300 == 0)
            Msg("[renderer-vulkan] shadow.scissor frame=%u area=%ux%u full=%u", Device.dwFrame, width, height, sun_size);
    }
    const auto sun_region = context.shadows_ ? context.shadows_->region(frame.image_index, caster_scissor) :
        SunShadowTargets::Region{};
    std::optional<VkRect2D> rain_scissor;
    const uint32_t rain_size = context.rain_shadows_ ? context.rain_shadows_->size() : 0;
    if (update_rain_map && draw_rain_shadows && !frame.viewport_offset.x && !frame.viewport_offset.y)
    {
        const auto& projection = context.shadow_uniform_.rain_view_projection;
        const auto wetness = rain_shadow_raster_bounds(context.shadow_uniform_.inverse_view_projection,
            projection, rain_size, context.shadow_uniform_.rain_params[2]);
        const SunShadowReceivers rain_receivers(context.mvp_, projection, rain_size);
        const auto visible = rain_receivers.raster_bounds(projection, rain_size);
        const uint32_t left = std::max(wetness[0], visible[0]), top = std::max(wetness[1], visible[1]);
        const uint32_t right = std::min(wetness[2], visible[2]), bottom = std::min(wetness[3], visible[3]);
        if (right > left && bottom > top && (right - left < rain_size || bottom - top < rain_size))
            rain_scissor = VkRect2D{{int32_t(left), int32_t(top)}, {right - left, bottom - top}};
    }
    const auto rain_region = context.rain_shadows_ ? context.rain_shadows_->region(frame.image_index, rain_scissor) :
        SunShadowTargets::Region{};
    const ImageUse sun_initial = sun_region.preserve_contents ? ImageUse::DepthStencilReadOnly : ImageUse::Undefined;
    const ImageUse rain_initial = rain_region.preserve_contents ? ImageUse::DepthStencilReadOnly : ImageUse::Undefined;
    for (auto* map : {context.shadows_, context.rain_shadows_})
    {
        std::string error;
        if (map && !map->update_uniform(frame.image_index, context.shadow_uniform_, error))
        {
            Msg("! [renderer-vulkan] shadow uniform update failed: %s", error.c_str());
            context.recorded_ = false;
            return;
        }
    }
    if (vulkan_diagnostic_sample(Device.dwFrame))
    {
        const auto mode = [](const SunShadowTargets* target, bool update, bool draw) {
            if (!target) return "none";
            if (!update) return "reuse";
            return draw ? "draw" : "clear";
        };
        Msg("[renderer-vulkan] shadow-mode.maps frame=%u sun=%s rain=%s", Device.dwFrame,
            mode(context.shadows_, update_sun_map, draw_sun_shadows),
            mode(context.rain_shadows_, update_rain_map, draw_rain_shadows));
        if (update_sun_map)
            Msg("[renderer-vulkan] shadow.clear-area frame=%u area=%ux%u preserve=%d", Device.dwFrame,
                sun_region.clear_area.extent.width, sun_region.clear_area.extent.height, sun_region.preserve_contents);
    }
    const auto record_shadow_map = [&context](SunShadowTargets& map, const FrameRecordingContext& commands,
        const SunShadowTargets::Region& region, const float (&projection)[16], bool draw, SampledPass sample,
        const SunShadowReceivers* coverage) {
        if (draw)
            commands.mark_pass(sample, 0);
        FrameRecordingContext shadow_frame;
        std::string error;
        if (!map.begin(commands, region, shadow_frame, error))
        {
            Msg("! [renderer-vulkan] shadow map begin failed: %s", error.c_str());
            return false;
        }
        bool recorded = true;
        if (draw)
        {
            recorded = context.level_->record_sun_shadow(shadow_frame, *context.pass_, projection,
                true, true, false, coverage);
            if (recorded && sample == SampledPass::SunShadow && detail_shadow_radius > 0)
                recorded = context.level_->record_detail_shadows(shadow_frame, *context.pass_, projection);
            if (context.shadow_models_)
                context.shadow_models_(shadow_frame, projection, coverage, context.shadow_models_data_);
        }
        map.end(shadow_frame, draw);
        if (draw)
            commands.mark_pass(sample, 1);
        return recorded;
    };
    const auto record_shadow_maps = [&](const FrameRecordingContext& commands) {
        return (!update_sun_map || record_shadow_map(*context.shadows_, commands, sun_region,
                    context.shadow_uniform_.sun_view_projection, draw_sun_shadows, SampledPass::SunShadow,
                    receiver_projection ? &receivers : nullptr)) &&
            (!update_rain_map || record_shadow_map(*context.rain_shadows_, commands, rain_region,
                    context.shadow_uniform_.rain_view_projection, draw_rain_shadows, SampledPass::RainShadow, nullptr));
    };
    // The local atlas for static geometry is reused across frames. Draw the
    // dynamic faces into a separate cleared attachment on the graphics queue.
    if (context.recorded_ &&
        (update_sun_map || update_rain_map || has_local_shadow_inputs()))
    {
        FrameImageGraph graph(FrameSubmissionGraph::Queue::Graphics);
        const VkImageSubresourceRange shadow_range{VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
        FrameImageGraph::Resource sun_shadow{};
        FrameImageGraph::Resource rain_shadow{};
        FrameImageGraph::Resource local_current_array{};
        FrameImageGraph::Resource local_cache_array{};
        const bool local_shadow_graph = has_local_shadow_inputs();
        const VkImageSubresourceRange local_shadow_range{
            local_shadow_graph ? context.local_shadows_->image_aspects() : VkImageAspectFlags(VK_IMAGE_ASPECT_DEPTH_BIT),
            0, 1, 0, 1};
        const ImageUse local_current_initial = local_shadow_graph &&
            context.local_shadows_->layers_initialized(frame.image_index) ?
                ImageUse::DepthStencilReadOnly : ImageUse::Undefined;
        const ImageUse local_cache_initial = local_shadow_graph && context.local_shadows_->cache_layers_initialized() ?
            ImageUse::DepthStencilReadOnly : ImageUse::Undefined;
        std::string error;
        bool graph_ready = true;
        if (update_sun_map)
            graph_ready = graph.import_image(context.shadows_->image(frame.image_index), shadow_range,
                sun_shadow, error, FrameSubmissionGraph::Queue::Graphics, 0,
                VK_SHARING_MODE_EXCLUSIVE, {}, sun_initial);
        if (graph_ready && update_rain_map)
            graph_ready = graph.import_image(context.rain_shadows_->image(frame.image_index), shadow_range,
                rain_shadow, error, FrameSubmissionGraph::Queue::Graphics, 0,
                VK_SHARING_MODE_EXCLUSIVE, {}, rain_initial);
        if (graph_ready && local_shadow_graph)
            graph_ready = graph.import_image(context.local_shadows_->image(frame.image_index), local_shadow_range,
                local_current_array, error, FrameSubmissionGraph::Queue::Graphics, 0,
                VK_SHARING_MODE_EXCLUSIVE, {}, local_current_initial);

        if (graph_ready && local_shadow_graph)
            graph_ready = graph.import_image(context.local_shadows_->cache_image(), local_shadow_range,
                local_cache_array, error, FrameSubmissionGraph::Queue::Graphics, 0,
                VK_SHARING_MODE_EXCLUSIVE, {}, local_cache_initial);

        if (graph_ready && (update_sun_map || update_rain_map))
        {
            const auto shadow_pass = graph.add_checked_command_pass("scene shadow maps",
                FrameSubmissionGraph::Queue::Graphics,
                [&frame, &record_shadow_maps](VkCommandBuffer command, std::string& error) {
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
                graph_ready = graph.write_render_pass(shadow_pass, sun_shadow,
                    ImageUse::DepthStencilAttachment, ImageUse::DepthStencilReadOnly, rendered, error,
                    sun_initial);
            if (graph_ready && update_rain_map)
                graph_ready = graph.write_render_pass(shadow_pass, rain_shadow,
                    ImageUse::DepthStencilAttachment, ImageUse::DepthStencilReadOnly, rendered, error,
                    rain_initial);
        }
        const auto graph_commands = [&frame](VkCommandBuffer command) {
            FrameRecordingContext commands = frame;
            commands.command_buffer = command;
            commands.compute_command_buffer = VK_NULL_HANDLE;
            commands.command_queue = FrameSubmissionGraph::Queue::Graphics;
            commands.command_queue_flags = frame.graphics_queue_flags;
            return commands;
        };
        const bool initialize_local_current = local_shadow_graph &&
            !context.local_shadows_->layers_initialized(frame.image_index);
        const bool initialize_local_cache = local_shadow_graph &&
            !context.local_shadows_->cache_layers_initialized();
        if (graph_ready && (initialize_local_current || initialize_local_cache))
        {
            const auto initialize_pass = graph.add_checked_command_pass("initialize local shadow arrays",
                FrameSubmissionGraph::Queue::Graphics,
                [&frame, &context](VkCommandBuffer command, std::string& pass_error) {
                    FrameRecordingContext commands = frame;
                    commands.command_buffer = command;
                    commands.compute_command_buffer = VK_NULL_HANDLE;
                    commands.command_queue = FrameSubmissionGraph::Queue::Graphics;
                    commands.command_queue_flags = frame.graphics_queue_flags;
                    if (context.local_shadows_->initialize_layers(commands, true))
                        return true;
                    pass_error = "local shadow array initialization failed";
                    return false;
                });
            if (initialize_local_current)
                graph_ready = graph.write_render_pass(initialize_pass, local_current_array,
                    ImageUse::DepthStencilAttachment, ImageUse::DepthStencilReadOnly, local_current_array, error);
            if (graph_ready && initialize_local_cache)
                graph_ready = graph.write_render_pass(initialize_pass, local_cache_array,
                    ImageUse::DepthStencilAttachment, ImageUse::DepthStencilReadOnly, local_cache_array, error);
        }
        size_t local_raster_faces = 0, local_raster_faces_recorded = 0;
        const auto record_local_static_face = [&context, &graph_commands, &local_raster_faces,
                                               &local_raster_faces_recorded](
            VkCommandBuffer command, uint32_t slot, uint32_t face, const std::array<float, 16>& matrix,
            const FrameRecordingContext::ShadowLodView& lod_view,
            std::string& pass_error) {
            FrameRecordingContext commands = graph_commands(command);
            if (!local_raster_faces_recorded)
                commands.mark_pass(SampledPass::LocalShadowRaster, 0);
            commands.shadow_lod_view = lod_view;
            float shadow_matrix[16];
            std::memcpy(shadow_matrix, matrix.data(), sizeof(shadow_matrix));
            const bool gpu_cluster_visibility = context.level_->has_cluster_visibility();
            FrameRecordingContext visibility = commands;
            visibility.extent = context.local_shadows_->face_extent(slot, face);
            if (gpu_cluster_visibility && !context.level_->record_cluster_shadow_visibility(
                    visibility, shadow_matrix, pass_error))
            {
                Msg("! [renderer-vulkan] Local shadow Cluster DAG visibility failed: %s", pass_error.c_str());
                return false;
            }
            FrameRecordingContext shadow_frame;
            if (!context.local_shadows_->begin_face(commands, slot, face, shadow_frame, true, true))
            {
                pass_error = "local shadow face render pass could not begin";
                return false;
            }
            const bool recorded = context.level_->record_sun_shadow(shadow_frame, *context.pass_,
                shadow_matrix, true, true, gpu_cluster_visibility);
            context.local_shadows_->end(command);
            if (!recorded)
            {
                pass_error = "local shadow geometry recording failed";
                return false;
            }
            context.local_shadows_->remember_face(slot, face, matrix.data());
            if (++local_raster_faces_recorded == local_raster_faces)
                commands.mark_pass(SampledPass::LocalShadowRaster, 1);
            return true;
        };
        std::array<const LocalLightUniform*, LocalShadowSlots> shadow_lights{};
        LocalShadowTargets::FaceMasks dirty_cache_faces{};
        std::array<VkRect2D, LocalShadowSlots * LocalShadowFaces> receiver_rects{};
        const bool batch_static_cache = local_shadow_graph && context.local_shadows_->cache_render_pass();
        bool has_dynamic_faces = false;
        if (graph_ready && local_shadow_graph)
        {
            float camera_projection[16];
            std::memcpy(camera_projection, context.mvp_, sizeof(camera_projection));
            const LevelSphereFrustum scene_frustum(camera_projection);
            for (const auto& light : *context.local_lights_)
            {
                if (light.shadow_params[2] <= .5f)
                    continue;
                const uint32_t slot = uint32_t(light.shadow_params[0]) / LocalShadowFaces;
                if (slot >= shadow_lights.size() || shadow_lights[slot])
                {
                    error = "local shadow light selected a duplicate or invalid atlas slot";
                    graph_ready = false;
                    break;
                }
                shadow_lights[slot] = &light;
                const uint32_t face_count = light.color_type[3] >= .5f ? 1 : LocalShadowFaces;
                for (uint32_t face = 0; face < face_count; ++face)
                {
                    if (face_count == LocalShadowFaces && !light.volumetric() && !context.ray_)
                    {
                        const float range = light.position_range[3];
                        const uint32_t axis = face / 2;
                        float center[]{light.position_range[0], light.position_range[1], light.position_range[2]};
                        const float side = .73f * range;
                        float extent[]{side, side, side};
                        center[axis] += (face & 1 ? -.5f : .5f) * range;
                        // The major cube axis encloses a hemisphere wedge.
                        // Leave room at the seam for the filtered footprint.
                        extent[axis] = .52f * range;
                        if (!scene_frustum.visible_box(center, extent))
                            continue;
                    }
                    const auto size = context.local_shadows_->face_extent(slot, face);
                    auto& receiver = receiver_rects[slot * LocalShadowFaces + face];
                    receiver = {{}, size};
                    if (face_count == LocalShadowFaces && !light.volumetric() && !context.ray_)
                        receiver = point_shadow_receivers(camera_projection, light.shadow_matrices[face],
                            light.position_range, size);
                    if (!receiver.extent.width || !receiver.extent.height)
                        continue;
                    std::array<float, 16> matrix{};
                    std::memcpy(matrix.data(), light.shadow_matrices[face], sizeof(matrix));
                    const bool details = detail_shadow_radius > 0 && context.level_->has_detail_shadow_face(
                        frame.frame_index, slot * LocalShadowFaces + face);
                    if (details || (context.shadow_models_ && (!context.has_shadow_models_ ||
                            context.has_shadow_models_(light.shadow_matrices[face], receiver, size, context.shadow_models_data_))))
                    {
                        dynamic_shadow_faces[slot] |= 1u << face;
                        has_dynamic_faces = true;
                    }
                    if (context.local_shadows_->cached_face(slot, face, matrix.data()))
                        continue;
                    dirty_cache_faces[slot] |= 1u << face;
                    ++local_raster_faces;
                    if (batch_static_cache)
                        continue;
                    const auto lod_view = local_shadow_lod_view(light, face);
                    const auto static_pass = graph.add_checked_command_pass("render cached local shadow face",
                        FrameSubmissionGraph::Queue::Graphics,
                        [&record_local_static_face, matrix, lod_view, slot, face](VkCommandBuffer command,
                            std::string& pass_error) {
                            return record_local_static_face(command, slot, face, matrix, lod_view, pass_error);
                        });
                    if (!graph.write_render_pass(static_pass, local_cache_array, ImageUse::DepthStencilAttachment,
                            ImageUse::DepthStencilReadOnly, local_cache_array, error))
                    {
                        graph_ready = false;
                        break;
                    }
                }
                if (!graph_ready)
                    break;
            }
        }
        const bool clustered = batch_static_cache && context.level_->has_cluster_visibility();
        const size_t batch_size = clustered ? context.level_->cluster_shadow_capacity(frame.frame_index) :
            local_raster_faces;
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
            const auto static_pass = graph.add_checked_command_pass("render dirty local shadow tiles",
                FrameSubmissionGraph::Queue::Graphics,
                [&context, &graph_commands, &shadow_lights, faces, clustered, first, last = !remaining](
                    VkCommandBuffer command, std::string& pass_error) {
                    const auto commands = graph_commands(command);
                    if (first)
                        commands.mark_pass(SampledPass::LocalShadowRaster, 0);
                    FrameRecordingContext atlas;
                    auto& shadows = *context.local_shadows_;
                    if (clustered)
                    {
                        auto visibility = commands;
                        uint32_t view = 1;
                        for (uint32_t slot = 0; slot < faces.size(); ++slot)
                        {
                            for (uint32_t face = 0; face < LocalShadowFaces; ++face)
                            {
                                if (!(faces[slot] & (1u << face)))
                                    continue;
                                const auto& light = *shadow_lights[slot];
                                visibility.shadow_command_view = view++;
                                visibility.shadow_lod_view = local_shadow_lod_view(light, face);
                                visibility.extent = shadows.face_extent(slot, face);
                                if (!context.level_->record_cluster_shadow_visibility(
                                        visibility, light.shadow_matrices[face], pass_error))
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
                        for (uint32_t face = 0; recorded && face < LocalShadowFaces; ++face)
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
                                recorded = context.level_->record_sun_shadow(tile, *context.pass_, matrix, true, true, clustered);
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
            graph_ready = graph.write_render_pass(static_pass, local_cache_array, ImageUse::DepthStencilAttachment,
                ImageUse::DepthStencilReadOnly, local_cache_array, error);
        }
        if (graph_ready && has_dynamic_faces)
        {
            const auto dynamic_pass = graph.add_checked_command_pass("render dynamic local shadow atlas",
                FrameSubmissionGraph::Queue::Graphics,
                [&context, &graph_commands, &shadow_lights, &dynamic_shadow_faces, &receiver_rects](VkCommandBuffer command,
                    std::string& pass_error) {
                    const auto commands = graph_commands(command);
                    commands.mark_pass(SampledPass::LocalShadowOverlay, 0);
                    FrameRecordingContext atlas;
                    if (!context.local_shadows_->begin_dynamic_faces(commands, dynamic_shadow_faces, atlas))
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
                        for (uint32_t face = 0; face < LocalShadowFaces; ++face)
                        {
                            if (!(dynamic_shadow_faces[slot] & (1u << face)))
                                continue;
                            FrameRecordingContext shadow_frame;
                            if (!context.local_shadows_->dynamic_face(atlas, slot, face, shadow_frame))
                            {
                                recorded = false;
                                break;
                            }
                            // The static cache must cover the whole face for future views.
                            // Dynamic tiles are cleared and regenerated for this camera.
                            auto rect = receiver_rects[slot * LocalShadowFaces + face];
                            rect.offset.x += shadow_frame.viewport_offset.x;
                            rect.offset.y += shadow_frame.viewport_offset.y;
                            shadow_frame.geometry_scissor = rect;
                            shadow_frame.shadow_lod_view = local_shadow_lod_view(*light, face);
                            if (context.shadow_models_)
                                context.shadow_models_(shadow_frame, light->shadow_matrices[face], nullptr,
                                    context.shadow_models_data_);
                            if (detail_shadow_radius > 0 && !context.level_->record_detail_shadows(shadow_frame,
                                    *context.pass_, light->shadow_matrices[face], slot * LocalShadowFaces + face))
                            {
                                recorded = false;
                                break;
                            }
                        }
                    }
                    context.local_shadows_->end(command);
                    commands.mark_pass(SampledPass::LocalShadowOverlay, 1);
                    if (!recorded)
                        pass_error = "dynamic local shadow atlas has an unallocated face";
                    return recorded;
                });
            graph_ready = graph.write_render_pass(dynamic_pass, local_current_array,
                ImageUse::DepthStencilAttachment, ImageUse::DepthStencilReadOnly, local_current_array, error);
        }
        ImageStateTracker execution_states;
        if (graph_ready && update_sun_map)
            graph_ready = execution_states.register_image(context.shadows_->image(frame.image_index),
                shadow_range, sun_initial, error);
        if (graph_ready && update_rain_map)
            graph_ready = execution_states.register_image(context.rain_shadows_->image(frame.image_index),
                shadow_range, rain_initial, error);
        if (graph_ready && local_shadow_graph)
            graph_ready = execution_states.register_image(context.local_shadows_->image(frame.image_index),
                local_shadow_range, local_current_initial, error);
        if (graph_ready && local_shadow_graph)
            graph_ready = execution_states.register_image(context.local_shadows_->cache_image(),
                local_shadow_range, local_cache_initial, error);
        if (context.render_world_)
            frame.mark_pass(SampledPass::ShadowMaps, 0);
        if (!graph_ready || !graph.execute(frame.command_buffer, execution_states,
                {frame.cmd_pipeline_barrier}, error, frame.graphics_queue_flags,
                frame.semaphore_handoff, FrameSubmissionGraph::Queue::Graphics))
        {
            Msg("! [renderer-vulkan] shadow graph recording failed: %s", error.c_str());
            context.recorded_ = false;
        }
        if (context.render_world_ && context.recorded_)
            frame.mark_pass(SampledPass::ShadowMaps, 1);
    }
    if (context.recorded_ && !prepare_local_shadow_lights(frame.image_index))
        context.recorded_ = false;
    float transform[16];
    std::memcpy(transform, context.mvp_, sizeof(transform));
    FrameImageGraph geometry_graph(FrameSubmissionGraph::Queue::Graphics);
    ImageStateTracker geometry_states;
    std::array<FrameImageGraph::Resource, 8> geometry_attachments{};
    const uint32_t attachment_count = context.targets_->graph_attachment_count();
    const FrameImageSharing& geometry_sharing = context.targets_->image_sharing();
    std::string geometry_error;
    bool geometry_graph_ready = attachment_count > 0 && attachment_count <= geometry_attachments.size();
    if (!geometry_graph_ready)
        geometry_error = "G-buffer attachment count is invalid";
    for (uint32_t attachment = 0; geometry_graph_ready && attachment < attachment_count; ++attachment)
    {
        const VkImage image = context.targets_->graph_attachment_image(frame.image_index, attachment);
        const VkImageSubresourceRange range{
            context.targets_->graph_attachment_aspect(attachment), 0, 1, 0, 1};
        if (image == VK_NULL_HANDLE || !range.aspectMask)
        {
            geometry_error = "G-buffer render-pass attachment is unavailable";
            geometry_graph_ready = false;
            break;
        }
        geometry_graph_ready = geometry_graph.import_image(image, range,
                geometry_attachments[attachment], geometry_error,
                FrameSubmissionGraph::Queue::Graphics, 0, geometry_sharing.mode,
                geometry_sharing.queue_families, ImageUse::Undefined) &&
            geometry_states.register_image(image, range, ImageUse::Undefined, geometry_error);
    }
    GBufferScenePlan plan{};
    if (frame.prepass_color_view && context.render_world_ && context.water_ &&
        !context.visibility_gbuffer_ && !frame.submission_graph && !frame.pass_begin_probe)
    {
        using Reads = GBufferReads;
        uint32_t consumers = Reads::Combine | Reads::Water;
        if (context.local_lighting_) consumers |= Reads::LocalLights;
        if (context.light_grid_) consumers |= Reads::LightGrid;
        if (context.transparent_) consumers |= Reads::Transparent;
        if (context.hiz_dynamic_mask_enabled_) consumers |= Reads::HierarchicalDepth;
        if (context.camera_motion_enabled_ || context.object_velocity_) consumers |= Reads::Motion;
        if (context.ray_) consumers |= Reads::RayVisibility;
        if (context.vsm_) consumers |= Reads::VirtualShadows;
        plan = GBufferScenePlan::describe(context.frame_->scene_format(), context.targets_->samples(),
            context.level_->revision(), consumers, context.shadow_uniform_, context.light_,
            context.weather_set_ ? &context.weather_ : nullptr);
    }
    if (frame.prepass_color_view && vulkan_diagnostic_sample(Device.dwFrame))
        Msg("[renderer-vulkan] gbuffer.plan eligible=%d visibility=%d hiz=%d motion=%d ray=%d vsm=%d ao=%g sun=%g indirect=%g",
            int(plan.workload != 0), int(context.visibility_gbuffer_ != nullptr), int(context.hiz_dynamic_mask_enabled_),
            int(context.camera_motion_enabled_), int(context.ray_ != nullptr), int(context.vsm_ != nullptr),
            context.shadow_uniform_.options[3], context.light_.color[0], context.shadow_uniform_.hemi_color[3]);
    const auto geometry_pass = geometry_graph.add_checked_command_pass("G-buffer geometry",
        FrameSubmissionGraph::Queue::Graphics,
        [&context, &frame, &transform, plan, targets = context.targets_](
            VkCommandBuffer command, std::string& pass_error) {
            FrameRecordingContext recording_frame = frame;
            recording_frame.command_buffer = command;
            recording_frame.command_queue = FrameSubmissionGraph::Queue::Graphics;
            recording_frame.command_queue_flags = frame.graphics_queue_flags;
            if (context.render_world_)
                recording_frame.mark_pass(SampledPass::GBuffer, 0);
            FrameRecordingContext geometry_frame;
            if (plan.workload && context.pass_->input_geometry_ready(targets->trial_pass(plan), frame.image_index))
            {
                GBufferPassMeasurement decision{};
                frame.gbuffer_query_started = targets->profile(recording_frame, plan, transform, decision);
                if (decision.device)
                    Msg("[renderer-vulkan] gbuffer.decision pairs=%u sampled-ticks=%llu combined-ticks=%llu "
                        "sampled-bytes=%llu combined-bytes=%llu selected=%s", GBufferTrial::Pairs,
                        static_cast<unsigned long long>(decision.sampled.gpu_ticks),
                        static_cast<unsigned long long>(decision.combined.gpu_ticks),
                        static_cast<unsigned long long>(decision.sampled.external_bytes),
                        static_cast<unsigned long long>(decision.combined.external_bytes),
                        targets->combined_pass(plan.input, plan.workload) ? "combined" : "sampled");
                if (frame.gbuffer_query_started)
                    Msg("[renderer-vulkan] gbuffer.profile frame=%u workload=%llu variant=%s", Device.dwFrame,
                        static_cast<unsigned long long>(plan.workload),
                        targets->combined_pass(plan.input, plan.workload) ? "combined" : "sampled");
            }
            const bool combined = plan.workload && context.pass_->input_geometry_ready(
                targets->combined_pass(plan.input, plan.workload), frame.image_index) &&
                targets->begin_combined(recording_frame, geometry_frame, plan.input, plan.workload, true);
            bool recorded = true;
            const auto first_draw = context.pass_->draw_calls();
            const auto first_triangle = context.pass_->triangles();
            bool secondary = false;
            const bool draw_world = context.render_world_ && !frame.probe_mode(PassBeginProbeMode::GBufferClearOnly);
            const auto produce_geometry = [&] {
                const auto record_packet = [&](auto&& produce) {
                    if (geometry_frame.opaque_boundary)
                    {
                        context.pass_->invalidate_geometry_cache();
                        geometry_frame.opaque_boundary();
                    }
                    produce();
                };
                {
                    if (context.level_visuals_)
                        context.level_visuals_(geometry_frame, context.level_data_);
                    else
                    {
                        geometry_frame.mark_pass(SampledPass::GBufferLevel, 0);
                        recorded = context.level_->record(geometry_frame, *context.pass_, transform,
                            GeometryPhase::OpaqueAndAlphaTest);
                        geometry_frame.mark_pass(SampledPass::GBufferLevel, 1);
                    }
                }
                if (context.visibility_gbuffer_)
                {
                    geometry_frame.mark_pass(SampledPass::GBufferVisibilityResolve, 0);
                    record_packet([&] { context.visibility_gbuffer_(geometry_frame, context.visibility_data_); });
                    geometry_frame.mark_pass(SampledPass::GBufferVisibilityResolve, 1);
                }
                if (context.models_ && !frame.probe_mode(PassBeginProbeMode::GBufferNoModels))
                {
                    geometry_frame.mark_pass(SampledPass::GBufferModels, 0);
                    record_packet([&] { context.models_(geometry_frame, context.models_data_); });
                    geometry_frame.mark_pass(SampledPass::GBufferModels, 1);
                }
            };
            const auto mode = opaque_mode();
            auto& policy = context.pass_->opaque_policy_;
            const bool eligible = !combined && draw_world && !frame.pass_begin_probe &&
                !frame.gbuffer_query_started && frame.opaque_pools && TaskScheduler && mode != OpaqueMode::Direct;
            const bool automatic = eligible && mode == OpaqueMode::Automatic;
            const bool attempt = eligible && (!automatic ||
                policy.choose(context.level_->revision(), TaskScheduler->GetWorkersCount()));
            OpaqueCost cost{};
            const auto recording_start = automatic ? OpaqueClock::now() : OpaqueClock::time_point{};
            if (attempt)
            {
                if (!record_opaque_packets(*context.pass_, context.pass_->vk_, *targets,
                        recording_frame, geometry_frame, produce_geometry, secondary, cost, !automatic))
                {
                    pass_error = "G-buffer packet render pass could not begin";
                    return false;
                }
            }
            else
            {
                if (!combined && !targets->begin(recording_frame, geometry_frame, context.render_world_))
                {
                    pass_error = "G-buffer geometry render pass could not begin";
                    return false;
                }
                if (draw_world) produce_geometry();
            }
            if (automatic && recorded)
            {
                cost.total = elapsed_us(recording_start);
                const auto draws = context.pass_->draw_calls() - first_draw;
                const bool calibrated = policy.calibrated();
                policy.observe(draws, attempt, secondary, cost);
                if ((!calibrated && policy.calibrated()) || vulkan_diagnostic_sample(Device.dwFrame))
                    Msg("[renderer-vulkan] opaque.auto draws=%u attempted=%d secondary=%d jobs=%u "
                        "commands=%llu largest=%llu total-us=%.2f wait-us=%.2f assembly-us=%.2f calibrated=%d",
                        draws, int(attempt), int(secondary), cost.jobs,
                        static_cast<unsigned long long>(cost.commands), static_cast<unsigned long long>(cost.largest),
                        cost.total, cost.wait, cost.assembly, int(policy.calibrated()));
            }
            if (frame.pass_begin_probe)
            {
                frame.pass_begin_probe->geometry_draws = context.pass_->draw_calls() - first_draw;
                frame.pass_begin_probe->geometry_triangles = context.pass_->triangles() - first_triangle;
            }
            if (context.render_world_ && !secondary)
                geometry_frame.mark_pass(SampledPass::GBufferStore, 0);
            const auto start = frame.pass_begin_probe ? std::chrono::steady_clock::now() :
                std::chrono::steady_clock::time_point{};
            if (combined)
            {
                // Finish the second subpass even on a failed geometry draw so
                // the command buffer can be discarded in a valid state.
                recorded &= context.pass_->record_input_lighting(geometry_frame, context.light_,
                    context.weather_set_, context.weather_set_ ? &context.weather_ : nullptr);
            }
            targets->end(command);
            frame.prepass_color_written = combined && recorded;
            if (frame.pass_begin_probe)
                frame.pass_begin_probe->gbuffer_end_cpu_ms =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
            if (context.render_world_)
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
        const VkImageAspectFlags aspect = context.targets_->graph_attachment_aspect(attachment);
        const bool depth_attachment = (aspect & VK_IMAGE_ASPECT_DEPTH_BIT) != 0;
        const ImageUse attachment_use = depth_attachment ? ImageUse::DepthStencilAttachment :
            ImageUse::ColorAttachment;
        const bool sampled_resolve = depth_attachment &&
            context.targets_->graph_attachment_image(frame.image_index, attachment) ==
                context.targets_->sampled_depth_image(frame.image_index);
        const ImageUse final_use = depth_attachment && !sampled_resolve ? ImageUse::DepthStencilReadOnly :
            ImageUse::SampledGraphicsCompute;
        FrameImageGraph::Resource written;
        // The G-buffer pass discards the old contents and owns the initial
        // layout transitions, including those for the MSAA resolve targets.
        geometry_graph_ready = geometry_graph.write_render_pass(geometry_pass,
            geometry_attachments[attachment], attachment_use, final_use, written, geometry_error, ImageUse::Undefined);
    }
    if (geometry_graph_ready)
        geometry_graph_ready = geometry_graph.execute(frame.command_buffer, geometry_states,
            {frame.cmd_pipeline_barrier}, geometry_error, frame.graphics_queue_flags,
            frame.semaphore_handoff, FrameSubmissionGraph::Queue::Graphics);
    if (!geometry_graph_ready)
    {
        Msg("! [renderer-vulkan] G-buffer graph recording failed: %s", geometry_error.c_str());
        context.recorded_ = false;
        return;
    }
    if (!context.targets_->copy_scene_depth(frame))
    {
        Msg("! [renderer-vulkan] G-buffer scene depth copy failed");
        context.recorded_ = false;
        return;
    }
    FrameRecordingContext geometry_consumers = frame;
    FrameSubmissionGraph::Pass ray_visibility_submission_pass = frame.graphics_prepass_pass;
    geometry_consumers.ray_visibility_submission_pass = &ray_visibility_submission_pass;
    record_motion(context, frame, geometry_consumers, true);
    // Cluster visibility only consumes the pyramid with a valid dynamic mask.
    if (context.recorded_ && context.hiz_dynamic_mask_enabled_)
    {
        context.recorded_ &= context.hiz_->record(geometry_consumers, true, hiz_pair_reduction,
            context.hiz_exclusions_);
        if (context.recorded_ && vulkan_diagnostic_sample(Device.dwFrame))
            Msg("[renderer-vulkan] hiz.reduction frame=%u mips=%u dispatches=%u",
                Device.dwFrame, context.hiz_->levels(), context.hiz_->recorded_dispatches());
    }
    if (context.recorded_ && context.render_world_ && context.ray_)
        context.recorded_ &= context.ray_(geometry_consumers, *context.level_, context.shadow_uniform_, context.light_,
            context.ray_data_);
    if (context.recorded_ && context.render_world_ && context.vsm_)
    {
        const bool generated = frame.submission_graph && frame.request_submission_command_buffer &&
            frame.graphics_prepass_pass != FrameSubmissionGraph::InvalidPass &&
            frame.graphics_queue_family != VK_QUEUE_FAMILY_IGNORED;
        if (generated)
        {
            FrameImageGraph graph(FrameSubmissionGraph::Queue::Graphics);
            const VkImageSubresourceRange depth_range{VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
            const FrameImageSharing& sharing = context.targets_->image_sharing();
            const ImageUse sampled_depth_initial_use =
                (geometry_consumers.graphics_queue_flags & VK_QUEUE_COMPUTE_BIT) ?
                    ImageUse::SampledGraphicsCompute : ImageUse::Sampled;
            FrameImageGraph::Resource sampled_depth;
            std::string error;
            if (!graph.import_image(context.targets_->sampled_depth_image(frame.image_index), depth_range,
                    sampled_depth, error, FrameSubmissionGraph::Queue::Graphics, 0,
                    sharing.mode, sharing.queue_families, sampled_depth_initial_use,
                    context.depth_input_producer_pass_))
            {
                Msg("! [renderer-vulkan] VSM depth import failed: %s", error.c_str());
                context.recorded_ = false;
            }
            const auto vsm_pass = graph.add_checked_command_pass("virtual shadow maps",
                FrameSubmissionGraph::Queue::Graphics,
                [&context, &geometry_consumers](VkCommandBuffer command, std::string& pass_error) {
                    FrameRecordingContext recorded_frame = geometry_consumers;
                    recorded_frame.command_buffer = command;
                    recorded_frame.compute_command_buffer = VK_NULL_HANDLE;
                    recorded_frame.command_queue = FrameSubmissionGraph::Queue::Graphics;
                    recorded_frame.command_queue_flags = geometry_consumers.graphics_queue_flags;
                    if (!context.vsm_(recorded_frame, context.vsm_data_))
                    {
                        pass_error = "VSM request and page-render pass failed";
                        return false;
                    }
                    return true;
                });
            if (context.recorded_ && !graph.read(vsm_pass, sampled_depth,
                    ImageUse::SampledGraphicsCompute, error))
            {
                Msg("! [renderer-vulkan] VSM depth dependency setup failed: %s", error.c_str());
                context.recorded_ = false;
            }
            std::vector<FrameImageGraph::QueueGroup> groups;
            std::vector<FrameSubmissionGraph::Pass> submission_for_pass;
            const auto queue_family = [&frame](FrameSubmissionGraph::Queue queue) {
                return queue == FrameSubmissionGraph::Queue::Graphics ? frame.graphics_queue_family :
                    FrameSubmissionGraph::InvalidQueueFamily;
            };
            ImageStateTracker execution_states;
            FrameImageGraph::ExecutionState execution;
            if (context.recorded_ &&
                (!execution_states.register_image(context.targets_->sampled_depth_image(frame.image_index),
                        depth_range, sampled_depth_initial_use, error) ||
                    !graph.generate_submission_groups(*frame.submission_graph, queue_family,
                        groups, submission_for_pass, error) || !graph.begin_execution(execution, error)))
            {
                Msg("! [renderer-vulkan] VSM graph scheduling failed: %s", error.c_str());
                context.recorded_ = false;
            }
            for (const FrameImageGraph::QueueGroup& group : groups)
            {
                if (!context.recorded_)
                    break;
                if (group.queue != FrameSubmissionGraph::Queue::Graphics)
                {
                    Msg("! [renderer-vulkan] VSM group has an invalid queue class");
                    context.recorded_ = false;
                    break;
                }
                VkCommandBuffer command = VK_NULL_HANDLE;
                if (!frame.request_submission_command_buffer(group.submission, group.queue, command, error))
                {
                    Msg("! [renderer-vulkan] VSM group command buffer unavailable: %s", error.c_str());
                    context.recorded_ = false;
                    break;
                }
                if (!graph.execute_group(group, command, execution_states, execution,
                        {frame.cmd_pipeline_barrier}, error,
                        frame.graphics_queue_flags, frame.semaphore_handoff))
                {
                    Msg("! [renderer-vulkan] VSM group recording failed: %s", error.c_str());
                    context.recorded_ = false;
                    break;
                }
            }
        }
        else
            context.recorded_ &= context.vsm_(geometry_consumers, context.vsm_data_);
    }
}

void DeferredFrame::record_motion(DeferredFrame& context, const FrameRecordingContext& frame,
    FrameRecordingContext& geometry_consumers, bool gbuffer_depth)
{
    using SampledPass = FrameRecordingContext::SampledPass;
    if (context.recorded_ && context.camera_motion_enabled_)
    {
        FrameImageGraph graph(FrameSubmissionGraph::Queue::Graphics);
        std::string error;
        const VkImageSubresourceRange depth_range{VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
        const FrameImageSharing& sharing = context.targets_->image_sharing();
        const VkImage depth = context.targets_->depth_image(frame.image_index);
        const VkImage sampled = context.targets_->sampled_depth_image(frame.image_index);
        const bool copy_depth = gbuffer_depth && context.targets_->depth_copy_needed(frame.image_index, false);
        const ImageUse initial_use = copy_depth ? ImageUse::Undefined : ImageUse::SampledGraphicsCompute;
        const ImageUse sampled_depth_use = (frame.graphics_queue_flags & VK_QUEUE_COMPUTE_BIT)
            ? ImageUse::SampledGraphicsCompute : ImageUse::Sampled;
        FrameImageGraph::Resource sampled_depth;
        if (!graph.import_image(sampled, depth_range, sampled_depth, error, FrameSubmissionGraph::Queue::Graphics,
                0, sharing.mode, sharing.queue_families, initial_use))
        {
            Msg("! [renderer-vulkan] depth-copy graph import failed: %s", error.c_str());
            context.recorded_ = false;
        }
        std::optional<FrameImageGraph::Pass> depth_ready_pass;
        if (context.recorded_ && copy_depth)
        {
            FrameImageGraph::Resource geometry_depth;
            const auto depth_copy_pass = graph.add_checked_command_pass("G-buffer depth copy",
                FrameSubmissionGraph::Queue::Graphics,
                [&context, &frame](VkCommandBuffer command, std::string& pass_error) {
                    if (context.render_world_)
                        frame.mark_pass(SampledPass::DepthCopy, 0, command);
                    if (!context.targets_->record_depth_copy(command, frame.image_index))
                    {
                        pass_error = "G-buffer depth copy recording failed";
                        return false;
                    }
                    if (context.render_world_)
                        frame.mark_pass(SampledPass::DepthCopy, 1, command);
                    return true;
                });
            depth_ready_pass = graph.add_pass("G-buffer depth ready", FrameSubmissionGraph::Queue::Graphics, [] {});
            if (!graph.import_image(depth, depth_range, geometry_depth, error, FrameSubmissionGraph::Queue::Graphics,
                    0, sharing.mode, sharing.queue_families, ImageUse::DepthStencilProduced) ||
                !graph.read(depth_copy_pass, geometry_depth, ImageUse::TransferSource, error) ||
                !graph.write(depth_copy_pass, sampled_depth, ImageUse::TransferDestination, sampled_depth, error) ||
                !graph.read(*depth_ready_pass, geometry_depth, ImageUse::DepthStencilReadOnly, error) ||
                !graph.read(*depth_ready_pass, sampled_depth, sampled_depth_use, error))
            {
                Msg("! [renderer-vulkan] depth-copy graph setup failed: %s", error.c_str());
                context.recorded_ = false;
            }
        }
        const auto register_depth_images = [&](ImageStateTracker& states) {
            return states.register_image(sampled, depth_range, initial_use, error) &&
                (!copy_depth || states.register_image(depth, depth_range, ImageUse::DepthStencilProduced, error));
        };
        const auto motion_pass = graph.add_checked_command_pass("camera motion vectors",
            FrameSubmissionGraph::Queue::Graphics,
            [&context, &frame](VkCommandBuffer command, std::string& pass_error) {
                FrameRecordingContext recorded_frame = frame;
                recorded_frame.command_buffer = command;
                recorded_frame.compute_command_buffer = VK_NULL_HANDLE;
                recorded_frame.command_queue = FrameSubmissionGraph::Queue::Graphics;
                recorded_frame.command_queue_flags = frame.graphics_queue_flags;
                if (context.render_world_)
                    recorded_frame.mark_pass(SampledPass::CameraMotion, 0);
                if (!context.motion_->record(recorded_frame, &pass_error))
                {
                    if (pass_error.empty()) pass_error = "camera motion-vector pass failed";
                    return false;
                }
                if (context.render_world_)
                    recorded_frame.mark_pass(SampledPass::CameraMotion, 1);
                return true;
            });
        if (context.recorded_ &&
            (!graph.read(motion_pass, sampled_depth, sampled_depth_use, error) ||
                (depth_ready_pass && !graph.depends_on(motion_pass, *depth_ready_pass, error))))
        {
            Msg("! [renderer-vulkan] motion graph depth dependency failed: %s", error.c_str());
            context.recorded_ = false;
        }
        FrameImageGraph::Pass object_velocity_pass = ~0u;
        if (context.render_world_ && context.object_velocity_)
        {
            object_velocity_pass = graph.add_checked_command_pass("object velocity overlay",
                FrameSubmissionGraph::Queue::Graphics,
                [&context, &frame](VkCommandBuffer command, std::string& pass_error) {
                    FrameRecordingContext recorded_frame = frame;
                    recorded_frame.command_buffer = command;
                    recorded_frame.compute_command_buffer = VK_NULL_HANDLE;
                    recorded_frame.command_queue = FrameSubmissionGraph::Queue::Graphics;
                    recorded_frame.command_queue_flags = frame.graphics_queue_flags;
                    recorded_frame.mark_pass(SampledPass::ObjectMotion, 0);
                    if (!context.object_velocity_(recorded_frame, context.object_velocity_data_, pass_error))
                        return false;
                    recorded_frame.mark_pass(SampledPass::ObjectMotion, 1);
                    return true;
                });
            if (!graph.depends_on(object_velocity_pass, motion_pass, error))
            {
                Msg("! [renderer-vulkan] motion graph dependency failed: %s", error.c_str());
                context.recorded_ = false;
            }
        }

        const bool generated = frame.submission_graph && frame.request_submission_command_buffer &&
            frame.graphics_prepass_pass != FrameSubmissionGraph::InvalidPass &&
            frame.graphics_queue_family != VK_QUEUE_FAMILY_IGNORED;
        if (context.recorded_ && generated)
        {
            std::vector<FrameImageGraph::QueueGroup> groups;
            std::vector<FrameSubmissionGraph::Pass> submission_for_pass;
            const auto queue_family = [&frame](FrameSubmissionGraph::Queue queue) {
                return queue == FrameSubmissionGraph::Queue::Graphics ? frame.graphics_queue_family :
                    FrameSubmissionGraph::InvalidQueueFamily;
            };
            ImageStateTracker execution_states;
            FrameImageGraph::ExecutionState execution;
            if (!register_depth_images(execution_states))
            {
                Msg("! [renderer-vulkan] depth-copy state tracking failed: %s", error.c_str());
                context.recorded_ = false;
            }
            if (!graph.generate_submission_groups(*frame.submission_graph, queue_family,
                    groups, submission_for_pass, error) || !graph.begin_execution(execution, error))
            {
                Msg("! [renderer-vulkan] motion graph scheduling failed: %s", error.c_str());
                context.recorded_ = false;
            }
            for (const FrameImageGraph::QueueGroup& group : groups)
            {
                if (!context.recorded_)
                    break;
                if (group.queue != FrameSubmissionGraph::Queue::Graphics ||
                    !frame.submission_graph->depends_on(group.submission,
                        frame.graphics_prepass_pass, error))
                {
                    Msg("! [renderer-vulkan] motion group has an invalid graphics dependency: %s",
                        error.c_str());
                    context.recorded_ = false;
                    break;
                }
                VkCommandBuffer command = VK_NULL_HANDLE;
                if (!frame.request_submission_command_buffer(group.submission, group.queue, command, error))
                {
                    Msg("! [renderer-vulkan] motion group command buffer unavailable: %s", error.c_str());
                    context.recorded_ = false;
                    break;
                }
                if (!graph.execute_group(group, command, execution_states, execution,
                        {frame.cmd_pipeline_barrier}, error,
                        frame.graphics_queue_flags, frame.semaphore_handoff))
                {
                    Msg("! [renderer-vulkan] motion group recording failed: %s", error.c_str());
                    context.recorded_ = false;
                    break;
                }
                context.depth_input_producer_pass_ = group.submission;
                geometry_consumers.geometry_motion_submission_pass = group.submission;
            }
        }
        else if (context.recorded_)
        {
            ImageStateTracker execution_states;
            if (!register_depth_images(execution_states))
            {
                Msg("! [renderer-vulkan] depth-copy state tracking failed: %s", error.c_str());
                context.recorded_ = false;
            }
            if (!graph.execute(frame.command_buffer, execution_states,
                    {frame.cmd_pipeline_barrier}, error,
                    frame.command_queue_flags, frame.semaphore_handoff, frame.command_queue))
            {
                Msg("! [renderer-vulkan] motion graph recording failed: %s", error.c_str());
                context.recorded_ = false;
            }
        }
    }
    else if (context.recorded_)
    {
        const bool geometry_depth_is_clear = !context.render_world_;
        if (gbuffer_depth && context.targets_->depth_copy_needed(frame.image_index, geometry_depth_is_clear))
        {
            frame.mark_pass(SampledPass::DepthCopy, 0);
            context.recorded_ = context.targets_->copy_depth(frame, geometry_depth_is_clear);
            if (context.recorded_)
                frame.mark_pass(SampledPass::DepthCopy, 1);
        }
        if (context.recorded_ && context.motion_ && context.motion_->ready())
        {
            std::string error;
            if (!context.motion_->prepare_unused_image(frame, error))
            {
                Msg("! [renderer-vulkan] motion-vector image layout failed: %s", error.c_str());
                context.recorded_ = false;
            }
        }
    }
}

void DeferredFrame::lighting(const FrameRecordingContext &frame, void *user_data)
{
    auto &context = *static_cast<DeferredFrame *>(user_data);
    if (!context.recorded_)
        return;
    const bool clear_only = frame.lighting_without_depth &&
        frame.probe_mode(PassBeginProbeMode::LightingClearOnly) && frame.pass_begin_probe->lighting_color_clear;
    const bool omit_combine = frame.lighting_without_depth &&
        frame.probe_mode(PassBeginProbeMode::LightingNoCombine) && frame.pass_begin_probe->lighting_color_clear;
    if (clear_only)
        return;
    // Local lights and forward overlays still consume the loaded scene color.
    if (context.render_world_ && !omit_combine && !frame.prepass_color_written)
    {
        constexpr auto sampled_pass = FrameRecordingContext::SampledPass::LightingCombine;
        frame.mark_pass(sampled_pass, 0);
        context.recorded_ &= context.pass_->record_lighting(frame,
            context.targets_->multisampled_lighting_set(frame.image_index), context.light_,
            context.weather_set_, context.weather_set_ ? &context.weather_ : nullptr,
            context.shadow_uniform_.options[1] <= .5f);
        frame.mark_pass(sampled_pass, 1);
    }
    if (context.render_world_ && context.local_lighting_ && context.shadow_uniform_.options[1] < 2.5f &&
        !frame.probe_mode(PassBeginProbeMode::LightingNoLocal))
        context.local_lighting_(frame, context.local_data_);
    if (!context.water_)
        overlay(frame, user_data);
}

bool DeferredFrame::lighting_inputs(uint32_t image_index, const FrameSampledImageSink& sink,
    void* user_data, std::string& error)
{
    const auto& context = *static_cast<DeferredFrame*>(user_data);
    if (!context.targets_)
    {
        error = "deferred lighting has no G-buffer targets";
        return false;
    }
    const FrameImageSharing& sharing = context.targets_->image_sharing();
    for (uint32_t attachment = 0; attachment < context.targets_->graph_attachment_count(); ++attachment)
    {
        if (!context.targets_->lighting_samples_attachment(attachment))
            continue;
        const VkImageAspectFlags aspect = context.targets_->graph_attachment_aspect(attachment);
        const VkImage image = context.targets_->graph_attachment_image(image_index, attachment);
        if (!image)
        {
            error = "deferred lighting G-buffer attachment is unavailable";
            return false;
        }
        const ImageUse producer_use = aspect == VK_IMAGE_ASPECT_DEPTH_BIT ?
            ImageUse::DepthStencilProduced : ImageUse::SampledGraphicsCompute;
        if (!sink({image, {aspect, 0, 1, 0, 1},
                aspect == VK_IMAGE_ASPECT_DEPTH_BIT ? ImageUse::DepthStencilReadOnly :
                    ImageUse::SampledGraphicsCompute, sharing,
                context.gbuffer_input_producer_pass_, producer_use}, error))
            return false;
    }
    const VkImage depth = context.targets_->sampled_depth_image(image_index);
    if (!depth)
    {
        error = "deferred lighting sampled depth is unavailable";
        return false;
    }
    if (!sink({depth, {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1},
            ImageUse::SampledGraphicsCompute, sharing,
            context.depth_input_producer_pass_, ImageUse::SampledGraphicsCompute}, error))
        return false;
    const VkImageSubresourceRange shadow_range{VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
    if (context.shadows_ && !sink({context.shadows_->image(image_index), shadow_range,
            ImageUse::DepthStencilReadOnly, {}, context.gbuffer_input_producer_pass_,
            ImageUse::DepthStencilReadOnly}, error))
        return false;
    if (context.rain_shadows_ && !sink({context.rain_shadows_->image(image_index), shadow_range,
            ImageUse::DepthStencilReadOnly, {}, context.gbuffer_input_producer_pass_,
            ImageUse::DepthStencilReadOnly}, error))
        return false;
    if (context.render_world_ && context.local_shadows_ && context.local_lights_ &&
        !context.local_lights_->empty())
    {
        const VkImageSubresourceRange local_range{context.local_shadows_->image_aspects(),
            0, 1, 0, 1};
        if (!sink({context.local_shadows_->image(image_index), local_range,
                ImageUse::DepthStencilReadOnly, {}, context.gbuffer_input_producer_pass_,
                ImageUse::DepthStencilReadOnly}, error))
            return false;
    }
    error.clear();
    return true;
}

bool DeferredFrame::capture(VkCommandBuffer command, VkImage image, uint32_t index, void *user_data,
    std::string& error)
{
    auto &context = *static_cast<DeferredFrame *>(user_data);
    if (!context.water_->write_uniform(index, context.water_uniform_, error))
    {
        context.recorded_ = false;
        return false;
    }
    if (!context.water_->capture(command, image, index))
    {
        context.recorded_ = false;
        error = "water scene image capture failed";
        return false;
    }
    error.clear();
    return true;
}

void DeferredFrame::overlay(const FrameRecordingContext &frame, void *user_data)
{
    auto &context = *static_cast<DeferredFrame *>(user_data);
    using SampledPass = FrameRecordingContext::SampledPass;
    const auto sampled_pass = context.water_ ? SampledPass::WaterOverlay : SampledPass::LightingInlineForward;
    frame.mark_pass(sampled_pass, 0);
    const float debug_mode = context.shadow_uniform_.options[1];
    // Only the full-screen base view shows forward particles and the HUD.
    // Their screen-space coordinates do not map into the repeated G-buffer
    // panels and would contaminate the shadow, lightmap and albedo views.
    const bool isolated_gbuffer = debug_mode > 0.5f && (debug_mode < 1.5f || debug_mode > 2.5f);
    if (context.render_world_ && !isolated_gbuffer)
    {
        auto overlay_frame = frame;
        overlay_frame.water_visibility = context.water_ ? context.water_->visibility() : nullptr;
        if (context.transparent_)
            context.transparent_(overlay_frame, context.transparent_data_);
        else if (!context.level_visuals_)
        {
            float transform[16];
            std::memcpy(transform, context.mvp_, sizeof(transform));
            context.recorded_ &= context.level_->record(overlay_frame, *context.pass_, transform, GeometryPhase::Transparent);
        }
    }
    if (!(context.distortion_ && context.water_ && context.render_world_))
        foreground(frame, user_data);
    frame.mark_pass(sampled_pass, 1);
}

bool DeferredFrame::capture_distortion(VkCommandBuffer command, VkImage image, uint32_t index,
    void *user_data, std::string& error)
{
    auto &context = *static_cast<DeferredFrame *>(user_data);
    const float mode = context.shadow_uniform_.options[1];
    if (mode > .5f && (mode < 1.5f || mode > 2.5f))
    {
        error.clear();
        return true;
    }
    if (!context.water_->capture(command, image, index))
    {
        context.recorded_ = false;
        error = "water refraction image capture failed";
        return false;
    }
    const VkFramebuffer target = context.water_->distortion_framebuffer(index);
    context.frame_->record_distortion_mask(command, index, context.distortion_, context.distortion_data_, target);
    if (target)
        context.water_->finish_distortion_field(command, index);
    else if (!context.water_->capture_distortion(command, image, index))
    {
        context.recorded_ = false;
        error = "water distortion image capture failed";
        return false;
    }
    error.clear();
    return true;
}

bool DeferredFrame::validate_recording(void *user_data, std::string& error)
{
    auto& context = *static_cast<DeferredFrame*>(user_data);
    if (!context.recorded_)
    {
        error = "Vulkan deferred level command recording failed";
        return false;
    }
    return !context.external_validation_ ||
        context.external_validation_(context.external_validation_data_, error);
}

void DeferredFrame::distortion_overlay(const FrameRecordingContext &frame, void *user_data)
{
    auto &context = *static_cast<DeferredFrame *>(user_data);
    const float debug_mode = context.shadow_uniform_.options[1];
    const bool isolated_gbuffer = debug_mode > .5f && (debug_mode < 1.5f || debug_mode > 2.5f);
    if (!isolated_gbuffer)
        context.recorded_ &= context.pass_->composite_distortion(frame,
            context.water_->distortion_framebuffer(frame.image_index) != VK_NULL_HANDLE);
    foreground(frame, user_data);
}

void DeferredFrame::foreground(const FrameRecordingContext &frame, void *user_data)
{
    auto &context = *static_cast<DeferredFrame *>(user_data);
    const float debug_mode = context.shadow_uniform_.options[1];
    const bool isolated_gbuffer = debug_mode > .5f && (debug_mode < 1.5f || debug_mode > 2.5f);
    // Rain belongs in front of scene refraction but still tests world depth.
    if (context.render_world_ && !isolated_gbuffer && context.rain_)
    {
        using SampledPass = FrameRecordingContext::SampledPass;
        frame.mark_pass(SampledPass::RainForeground, 0);
        context.rain_(frame, context.rain_data_);
        frame.mark_pass(SampledPass::RainForeground, 1);
    }
    // The HUD uses its own depth hierarchy and is never hidden by world geometry.
    context.frame_->clear_depth(frame.command_buffer);
    if (context.hud_ && !isolated_gbuffer)
        context.hud_(frame, context.hud_data_);
    if (context.ui_)
        context.ui_(frame, context.ui_data_);
}

bool DeferredFrame::render(FrameContext &frame, GBufferTargets &targets, const GpuLevel &level,
                           DeferredPass &pass, const float (&mvp)[16], const DeferredLight &light,
                           FrameStatus &status, std::string &error, FrameRecorder ui, void *ui_data, FrameRecorder hud,
                           void *hud_data, FrameRecorder models, void *models_data, FrameRecorder transparent,
                           void *transparent_data, FrameRecorder level_visuals, void *level_data, bool render_world,
                           bool clear_target, VkDescriptorSet weather_set, const WeatherLighting *weather,
                           FrameReadbackRecorder readback, void *readback_data, FrameRecorder compositor,
                           void *compositor_data, SunShadowTargets *shadows, const SunShadowUniform *shadow_uniform,
                           LocalShadowTargets *local_shadows, const std::vector<LocalLightUniform> *local_lights,
                           FrameRecorder local_lighting, void *local_data, WaterTargets *water,
                           SunShadowTargets *rain_shadows, const WaterSceneUniform *water_uniform,
                           FrameInterpassRecorder final_capture,
                           void *final_capture_data, FrameRecorder final_overlay, void *final_overlay_data,
                           FrameInterpassRecorder display_capture, void *display_capture_data,
                           FrameRecorder display_grade, void *display_grade_data,
                           FrameRecordValidation validate_recording, void *validation_data)
{
    targets_ = &targets;
    shadows_ = shadows;
    if (shadow_uniform)
        shadow_uniform_ = *shadow_uniform;
    local_shadows_ = local_shadows;
    local_lights_ = local_lights;
    local_lighting_ = local_lighting;
    local_data_ = local_data;
    water_ = water;
    rain_shadows_ = rain_shadows;
    if (water_uniform)
        water_uniform_ = *water_uniform;
    frame_ = &frame;
    level_ = &level;
    pass_ = &pass;
    mvp_ = mvp;
    light_ = light;
    weather_set_ = weather_set;
    if (weather)
        weather_ = *weather;
    // Native 2D UI follows scene postprocessing; the 3D HUD stays in foreground.
    const bool native_ui = frame.presentation_render_pass() != VK_NULL_HANDLE;
    ui_ = native_ui ? nullptr : ui;
    ui_data_ = ui_data;
    hud_ = hud;
    hud_data_ = hud_data;
    models_ = models;
    models_data_ = models_data;
    transparent_ = transparent;
    transparent_data_ = transparent_data;
    level_visuals_ = level_visuals;
    level_data_ = level_data;
    render_world_ = render_world;
    recorded_ = true;
    external_validation_ = validate_recording;
    external_validation_data_ = validation_data;
    compositor_ = compositor;
    compositor_data_ = compositor_data;
    const VkClearColorValue clear{{0, 0, 0, 1}};
    const bool refract_world = distortion_ && water_ && render_world_;
    const bool request_async_compute = render_world && (compute_ ||
        (light_grid_ && (ray_ || vsm_ || !frame.prefer_inline_spatial_compute())));
    const auto capture_scene = water_ ? capture : nullptr;
    const bool rendered = frame.render_frame(clear, status, error, lighting, this, readback, readback_data,
                            geometry, this, clear_target,
                            compositor_, compositor_data_, capture_scene, this, capture_scene ? overlay : nullptr,
                            this, native_ui ? nullptr : final_capture, final_capture_data,
                            native_ui ? nullptr : final_overlay, final_overlay_data,
                            refract_world ? capture_distortion : nullptr, this,
                            refract_world ? distortion_overlay : nullptr, this,
                            native_ui ? ui : nullptr, ui_data,
                            native_ui ? final_capture : nullptr, final_capture_data,
                            native_ui ? final_overlay : nullptr, final_overlay_data,
                            display_capture, display_capture_data, display_grade, display_grade_data,
                            request_async_compute,
                            DeferredFrame::validate_recording, this, DeferredFrame::lighting_inputs, this,
                            render_world_ && water_ && skip_unused_lighting_depth_io);
    if (!rendered || !recorded_)
    {
        targets.invalidate_sampled_depth();
        for (auto* map : {shadows_, rain_shadows_})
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
