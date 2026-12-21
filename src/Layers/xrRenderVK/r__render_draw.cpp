#include "xrEngine/stdafx.h"
#include "GameDrawConstants.hpp"
#include "xrCommon/xr_to_string.h"
#include "CommandBarriers.h"
#include "VulkanGameDevice.h"
#include "ShadowStability.h"
#include "ParticleVisual.h"
#include "VulkanRainRender.h"
#include "VulkanThunderboltRender.h"
#include "SceneShaders.h"
#include "ShaderModule.h"
#include "PostProcessShaders.h"
#include "TransparentDrawOrder.h"
#include "LevelVisibility.h"
#include "SlidingWindows.h"
#include "VulkanGameLightingMath.h"
#include "VulkanSettings.h"
#include "Include/xrRender/Kinematics.h"
#include "Include/xrRender/RenderVisual.h"
#include "xrCDB/Frustum.h"
#include "xrEngine/x_ray.h"
#include "xrCommon/xr_smart_pointers.h"

#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstring>
#if defined(XR_PLATFORM_ANDROID)
#    include <SDL_syswm.h>
#    include <android/native_window.h>
#endif

namespace xray::render::vulkan
{
namespace
{
struct PassCpuSample
{
    pcstr name;
    const DeferredPass* pass;

    static bool enabled()
    {
        static const bool profile = std::strstr(Core.Params, "-vk-profile-passes") != nullptr;
        return profile && Device.dwFrame % 300 == 0;
    }

    const bool sampled = enabled();
    const uint32_t first_draw = sampled ? pass->draw_calls() : 0;
    using Clock = std::chrono::steady_clock;
    const Clock::time_point start = sampled ? Clock::now() : Clock::time_point{};

    ~PassCpuSample()
    {
        if (sampled)
            Msg("[renderer-vulkan] pass.cpu frame=%u pass=%s ms=%.3f draws=%u", Device.dwFrame, name,
                std::chrono::duration<double, std::milli>(Clock::now() - start).count(), pass->draw_calls() - first_draw);
    }
};
} // namespace

bool VulkanGameDevice::gpu_particle_draw_available(const FrameRecordingContext& frame) const
{
    return m_gpu_particle_graphics &&
        !m_gpu_particle_graphics_failed &&
        !m_gpu_particle_failed &&
        m_gpu_particles &&
        frame.frame_index < m_gpu_particle_recorded.size() &&
        m_gpu_particle_recorded[frame.frame_index];
}

bool VulkanGameDevice::record_particle_draw(const FrameRecordingContext& frame, const ParticleDraw& draw, GeometryPhase phase, bool hud, int priority,
    ParticleForwardUpload* upload)
{
    auto* effect = draw.visual->getType() == 8 ? static_cast<VulkanParticleEffect*>(draw.visual) : nullptr;
    if (effect && !upload && record_gpu_particle_effect(frame, *effect, draw, phase))
        return true;

    float mvp[16];
    std::copy(draw.mvp.begin(), draw.mvp.end(), mvp);
    if (effect)
        return effect->record(frame, m_deferred, mvp, draw.right, draw.up, hud, m_model_error, phase, false, upload);

    auto& group = *static_cast<VulkanParticleGroup*>(draw.visual);
    if (upload || !gpu_particle_draw_available(frame))
        return group.record(frame, m_deferred, mvp, draw.right, draw.up, hud, m_model_error, phase, priority, {}, {}, upload);
    return group.record(
        frame, m_deferred, mvp, draw.right, draw.up, hud, m_model_error, phase, priority,
        [&](VulkanParticleEffect& effect)
        {
            return record_gpu_particle_effect(frame, effect, draw, phase);
        },
        [&](VulkanParticleEffect& root, VulkanParticleEffect& child)
        {
            return record_gpu_particle_effect(frame, child, draw, phase, &root);
        });
}

bool VulkanGameDevice::record_gpu_particle_effect(const FrameRecordingContext& frame, VulkanParticleEffect& effect, const ParticleDraw& draw,
    GeometryPhase phase, VulkanParticleEffect* root_effect)
{
    VulkanParticleEffect& root_visual = root_effect ? *root_effect : effect;
    if (!gpu_particle_draw_available(frame) || !root_visual.gpu_draw_compatible())
        return false;
    const auto* programs = root_visual.gpu_draw_programs();
    uint32_t root{};
    if (!programs || programs->empty() || !root_visual.gpu_visible_index(root))
        return false;
    uint32_t program = programs->front();
    if (root_effect)
    {
        const auto& names = m_gpu_particles->programs().names();
        const auto effect_name = effect.Name();
        pcstr name = effect_name.c_str();
        const auto found = std::find_if(programs->begin(), programs->end(),
            [&](uint32_t id)
            {
                return name && id < names.size() && names[id] == name;
            });
        if (found == programs->end())
            return false;
        program = *found;
    }
    const auto* material = m_gpu_particle_materials.get(program);
    if (!material || !material->resolved || !material->set)
        return false;
    if (material->distortion ? (draw.hud ? phase != GeometryPhase::Transparent && phase != GeometryPhase::Hud : phase != GeometryPhase::Distortion) :
                               phase == GeometryPhase::Distortion || !particle_records_in_phase(draw.hud, material->screen, material->blend, phase))
        return true;
    uint32_t bucket{};
    const uint32_t variant = material->distortion ? 2u : material->screen ? 1u : 0u;
    if (!m_gpu_particles->draw_bucket(frame.frame_index, root, program, material->blend, variant, draw.hud, bucket, root_effect != nullptr))
        return false;
    xr_string fragment, error;
    bool gbuffer{};
    GameDrawConstants constants{};
    const bool soften = g_soft_particles && !draw.hud && !material->screen && !material->distortion && material->blend != 0;
    if (!m_gpu_particle_materials.fragment(program, draw.hud, fragment, gbuffer, error, soften) ||
        !m_gpu_particle_materials.constants(program, Device.fTimeGlobal, &Device.mView.m[0][0], m_deferred, constants, error))
        return false;
    GpuParticleDrawParams camera{};
    camera.camera_top = { draw.up.x, draw.up.y, draw.up.z, 0.f };
    camera.camera_right = { draw.right.x, draw.right.y, draw.right.z, 0.f };
    camera.camera_direction = { Device.vCameraDirection.x, Device.vCameraDirection.y, Device.vCameraDirection.z, 0.f };
    camera.eye_position = { Device.vCameraPosition.x, Device.vCameraPosition.y, Device.vCameraPosition.z, 1.f };
    camera.screen = { 1.f / frame.extent.width, 1.f / frame.extent.height, 0.f, 0.f };
    camera.bucket = bucket;
    VkDescriptorSetLayout scene_layout{};
    VkDescriptorSet scene{};
    if (soften)
    {
        const auto& projection = m_deferred.particle_projection();
        std::copy(projection.begin(), projection.end(), constants.begin() + 20);
    }
    if (soften || (draw.hud && material->distortion))
    {
        scene_layout = m_deferred.water_scene_layout();
        scene = m_deferred.water_scene_set(frame.image_index);
    }
    ParticleTarget target = ParticleTarget::Default;
    VkDescriptorBufferInfo lighting{};
    if (gbuffer && m_targets.depth_only())
    {
        const bool direct = m_deferred.direct_color_pass(frame);
        target = direct ? ParticleTarget::Direct : ParticleTarget::Depth;
        fragment.insert(fragment.rfind(".ps"), direct ? "_direct" : "_depth");
        if (direct)
        {
            scene_layout = m_deferred.forward_environment_layout();
            scene = m_deferred.forward_environment();
            lighting = { m_forward_buffers[frame.image_index].handle(), 0, sizeof(ForwardLightUniform) };
        }
    }
    if (scene_layout && !scene)
        return false;
    if (!draw.hud && effect.gpu_water_contact())
    {
        const auto& plane = effect.gpu_water_plane();
        camera.water_origin = { plane.c.x, plane.c.y, plane.c.z, 1.f };
        camera.water_normal = { plane.k.x, plane.k.y, plane.k.z, 0.f };
    }
    m_deferred.require_material(material->set);
    const auto draw_material = gbuffer ? m_deferred.particle_gbuffer_set(material->set) : material->set;
    if (!draw_material)
        return false;
    // The particle pipeline changes bindings behind DeferredPass's cache.
    m_deferred.invalidate_geometry_cache();
    if (!m_gpu_particle_graphics
            ->record(frame, m_gpu_particles->buffers(), draw_material, fragment, material->distortion ? 1u : static_cast<uint32_t>(material->blend),
                draw.hud && !material->distortion, gbuffer, camera, constants.data(), draw.mvp.data(), error, scene_layout, scene, target, lighting))
    {
        Msg("! [renderer-vulkan] GPU particle graphics disabled: %s", error.c_str());
        m_gpu_particle_graphics_failed = true;
        return false;
    }
    if (!gbuffer && !draw.hud)
        frame.note_fsr_source(material->distortion ? FsrMaskSource::Distortion : FsrMaskSource::Particle);
    if (gbuffer && !draw.hud && target != ParticleTarget::Direct)
    {
        m_hiz_exclusions.pending_particles.push_back({ &draw, bucket });
        effect.invalidate_dynamic_occluder_history(frame.frame_index);
    }
    return true;
}

bool VulkanGameDevice::record_gpu_particle_motion(const FrameRecordingContext& frame, VulkanParticleEffect& effect, const ParticleDraw& draw,
    const float* current_mvp, const float* previous_mvp, bool transparent, VulkanParticleEffect* root_effect)
{
    VulkanParticleEffect& root_visual = root_effect ? *root_effect : effect;
    if (!m_gpu_particle_graphics ||
        m_gpu_particle_graphics_failed ||
        m_gpu_particle_failed ||
        !m_gpu_particles ||
        frame.frame_index >= m_gpu_particle_recorded.size() ||
        !m_gpu_particle_recorded[frame.frame_index] ||
        !root_visual.gpu_draw_compatible())
        return false;
    const auto* programs = root_visual.gpu_draw_programs();
    uint32_t root{};
    if (!programs || programs->empty() || !root_visual.gpu_visible_index(root))
        return false;
    uint32_t program = programs->front();
    const bool child = root_effect != nullptr;
    if (child)
    {
        const auto& names = m_gpu_particles->programs().names();
        const auto effect_name = effect.Name();
        pcstr name = effect_name.c_str();
        const auto found = std::find_if(programs->begin(), programs->end(),
            [&](uint32_t id)
            {
                return name && id < names.size() && names[id] == name;
            });
        if (found == programs->end())
            return false;
        program = *found;
    }
    const auto* material = m_gpu_particle_materials.get(program);
    if (!material || !material->resolved || !material->set)
        return false;
    const bool gpu_transparent = material->distortion || material->screen || material->blend != 0;
    if (gpu_transparent != transparent)
        return true;
    const uint32_t variant = material->distortion ? 2u : material->screen ? 1u : 0u;
    uint32_t bucket{};
    if (!m_gpu_particles->draw_bucket(frame.frame_index, root, program, material->blend, variant, false, bucket, child))
        return false;

    GpuParticleDrawParams camera{};
    camera.camera_top = { draw.up.x, draw.up.y, draw.up.z, 0.f };
    camera.camera_right = { draw.right.x, draw.right.y, draw.right.z, 0.f };
    camera.camera_direction = { Device.vCameraDirection.x, Device.vCameraDirection.y, Device.vCameraDirection.z, 0.f };
    camera.eye_position = { Device.vCameraPosition.x, Device.vCameraPosition.y, Device.vCameraPosition.z, 1.f };
    camera.screen = { 1.f / frame.extent.width, 1.f / frame.extent.height, 0.f, 0.f };
    camera.bucket = bucket;
    camera.padding[0] = gpu_transparent ? 1.f : 0.f;
    if (effect.gpu_water_contact())
    {
        const auto& plane = effect.gpu_water_plane();
        camera.water_origin = { plane.c.x, plane.c.y, plane.c.z, 1.f };
        camera.water_normal = { plane.k.x, plane.k.y, plane.k.z, 0.f };
    }
    GameDrawConstants constants{};
    xr_string error;
    if (!m_gpu_particle_materials.constants(program, Device.fTimeGlobal, &Device.mView.m[0][0], m_deferred, constants, error))
        return false;
    if (gpu_transparent)
        constants[16] = 0.01f;
    m_deferred.require_material(material->set);
    m_object_velocity.invalidate_bindings();
    if (!m_gpu_particle_graphics
            ->record_velocity(frame, m_gpu_particles->buffers(), material->set, camera, constants.data(), current_mvp, previous_mvp, gpu_transparent, error))
    {
        Msg("! [renderer-vulkan] GPU particle motion vectors skipped: %s", error.c_str());
        return true;
    }
    if (!gpu_transparent && !draw.hud)
        m_hiz_exclusions.cover_particle(&draw, bucket);
    return true;
}

void VulkanGameDevice::record_distortion(const FrameRecordingContext& input, void* user)
{
    auto& owner = *static_cast<VulkanGameDevice*>(user);
    auto frame = input;
    frame.fsr_mask_sources = owner.m_fsr3_upscaler.mask_sources();
    auto command_batch = owner.m_deferred.geometry_batch();
    auto& sorted = owner.m_distortion_draws;
    sorted.clear();
    for (const auto& draw : owner.m_particle_draws)
        if (!draw.hud &&
            (draw.visual->getType() == 8 ? static_cast<VulkanParticleEffect*>(draw.visual)->has_active_distortion() :
                                           static_cast<VulkanParticleGroup*>(draw.visual)->has_distortion()))
            sorted.push_back(&draw);
    std::stable_sort(sorted.begin(), sorted.end(),
        [](const ParticleDraw* a, const ParticleDraw* b)
        {
            return a->sort_distance > b->sort_distance;
        });
    for (const auto* entry : sorted)
    {
        const auto& draw = *entry;
        owner.m_models_recorded &= owner.record_particle_draw(frame, draw, GeometryPhase::Distortion, false);
    }
}

bool VulkanGameDevice::capture_ui(VkCommandBuffer command, VkImage image, uint32_t index, void* user, xr_string& error)
{
    auto& owner = *static_cast<VulkanGameDevice*>(user);
    auto& snapshot = owner.m_window.frame().presentation_render_pass() != VK_NULL_HANDLE ? owner.m_ui_snapshot_targets : owner.m_water_targets;
    if (!snapshot.capture(command, image, index))
    {
        owner.m_ui_recorded = false;
        error = "UI image capture failed";
        return false;
    }
    error.clear();
    return true;
}

void VulkanGameDevice::record_ui_distortion(const FrameRecordingContext& frame, void* user)
{
    auto& owner = *static_cast<VulkanGameDevice*>(user);
    owner.m_ui_recorded &= owner.m_ui.record(frame, owner.m_ui_error, true, owner.m_ui_scene_sets.at(frame.image_index));
}

void VulkanGameDevice::record_ui(const FrameRecordingContext& frame, void* user)
{
    auto& owner = *static_cast<VulkanGameDevice*>(user);
    owner.m_ui_recorded &= owner.m_ui.record(frame, owner.m_ui_error, false, VK_NULL_HANDLE,
        frame.image_index < owner.m_ui_depth_sets.size() ? owner.m_ui_depth_sets[frame.image_index] : VK_NULL_HANDLE);
    if (!owner.m_ui_recorded)
        Msg("! [renderer-vulkan] ui.record failed image=%u frame=%u overlay=%d draws=%u reason=%s", frame.image_index, frame.frame_index,
            frame.render_pass == owner.m_window.frame().overlay_render_pass() ? 1 : 0, owner.m_last_ui_draw_calls, owner.m_ui_error.c_str());
}

void VulkanGameDevice::record_spatial_fxaa(const FrameRecordingContext& frame, void* user)
{
    auto& owner = *static_cast<VulkanGameDevice*>(user);
    auto& filter = *owner.m_spatial_fxaa_passes[frame.image_index];
    filter.set_source_view(frame.postprocess_input);
    filter.record(frame);
}

void VulkanGameDevice::record_postprocess(const FrameRecordingContext& frame, void* user)
{
    auto& owner = *static_cast<VulkanGameDevice*>(user);
    if (frame.render_pass == owner.m_window.frame().bloom_render_pass())
    {
        auto& bright = *owner.m_bloom_bright_passes[frame.image_index];
        bright.set_source_view(frame.postprocess_input);
        bright.record(frame);
    }
    else if (frame.render_pass == owner.m_window.frame().bloom_upsample_render_pass())
        owner.m_bloom_upsample_passes[frame.image_index][frame.mip_level]->record(frame);
    else
    {
        bool lean = false;
        if (owner.m_fsr3_upscaler.active() && frame.image_index < owner.m_fsr3_upscale_passes.size())
            owner.m_fsr3_upscale_passes[frame.image_index]->record(frame);
        else if (owner.m_temporal_upscale && owner.m_temporal.active())
            owner.m_temporal_upscale_passes[frame.image_index][owner.m_temporal.output_slot()]->record(frame);
        else if (owner.m_window.frame().spatial_fxaa_grades_scene())
            owner.m_spatial_fxaa_present_passes[frame.image_index]->record(frame);
        else if (owner.m_window.frame().spatial_fxaa_active())
            lean = owner.m_spatial_fxaa_composite_passes[frame.image_index]->record(frame, true);
        else
        {
            auto& pass = *owner.m_postprocess_passes[frame.image_index];
            if (pass.set_source_view(frame.postprocess_input))
                pass.set_color_maps(owner.m_color_map_views[0], owner.m_color_map_views[1], owner.m_color_map_views[2]);
            lean = pass.record(frame, true);
        }
        if (lean && vulkan_diagnostic_sample(Device.dwFrame))
            Msg("[renderer-vulkan] composite.lean frame=%u", Device.dwFrame);
        if (owner.m_sun_shafts_active && !owner.m_window.frame().spatial_fxaa_active())
            owner.m_sun_shaft_passes[frame.image_index]->record(frame);
    }
}

void VulkanGameDevice::record_display_grade(const FrameRecordingContext& frame, void* user)
{
    auto& owner = *static_cast<VulkanGameDevice*>(user);
    owner.m_display_grade_passes[frame.image_index]->record(frame);
}

void VulkanGameDevice::record_level_visuals(const FrameRecordingContext& frame, void* user)
{
    using SampledPass = FrameRecordingContext::SampledPass;
    frame.mark_pass(SampledPass::GBufferLevel, 0);
    auto& owner = *static_cast<VulkanGameDevice*>(user);
    PassCpuSample timing{ "opaque-level", &owner.m_deferred };
    GeometryCommandCache::IndirectBuffer indirect{};
    const auto& physical = owner.m_window.physical();
    // Both command streams execute after CPU recording. Their material pages
    // and indirect arguments may differ when a draw falls back from bindless.
    const auto slot = frame.frame_index + (owner.m_deferred.direct_color_pass(frame) ? FrameContext::FRAMES_IN_FLIGHT : 0u);
    if (physical.features.multiDrawIndirect && physical.properties.limits.maxDrawIndirectCount > 1 && frame.frame_index < FrameContext::FRAMES_IN_FLIGHT)
    {
        // The frame slot's submission has retired before this callback. Coherent
        // writes are visible to the next submission's indirect draw reads.
        auto& buffer = owner.m_level_indirect_buffers[slot];
        if (!buffer.handle() && !owner.m_level_indirect_allocation_failed)
        {
            constexpr VkDeviceSize capacity = 4096 * sizeof(VkDrawIndexedIndirectCommand);
            xr_string error;
            if (!buffer.initialize(owner.m_window.device(), capacity, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, physical.memory, owner.m_buffer_upload.buffer, error))
            {
                owner.m_level_indirect_allocation_failed = true;
                Msg("! [renderer-vulkan] opaque level indirect storage: %s", error.c_str());
            }
        }
        if (buffer.mapped_data())
            indirect = { buffer.handle(), static_cast<VkDrawIndexedIndirectCommand*>(buffer.mapped_data()),
                static_cast<size_t>(buffer.size() / sizeof(VkDrawIndexedIndirectCommand)) };
    }
    DeferredPass::LevelBindlessFrame bindless{};
    if (indirect.handle && !owner.m_level_bindless_failed)
    {
        xr_string error;
        if (!owner.prepare_level_bindless(slot, bindless, error))
        {
            owner.m_level_bindless_failed = true;
            Msg("! [renderer-vulkan] opaque bindless level unavailable: %s", error.c_str());
        }
    }
    if (bindless.gpu_records && frame.image_index < owner.m_forward_buffers.size())
        bindless.lighting = owner.m_deferred.direct_level_lighting(frame, owner.m_forward_buffers[frame.image_index].handle());
    const bool sample_bindless = bindless.gpu_records && vulkan_diagnostic_sample(Device.dwFrame);
    bindless.profile = sample_bindless && vulkan_detailed_diagnostics();
    DeferredPass::LevelBindlessScope materials(owner.m_deferred, bindless.gpu_records ? &bindless : nullptr);
    auto command_batch = owner.m_deferred.geometry_batch(indirect);
    const bool visibility_ready = frame.frame_index < owner.m_visibility_selection.size() &&
        owner.m_visibility_selection[frame.frame_index].ready() &&
        owner.m_visibility_targets[frame.frame_index].extent.width == frame.extent.width &&
        owner.m_visibility_targets[frame.frame_index].extent.height == frame.extent.height;
    float scene_mvp[16];
    std::copy(owner.m_scene_mvp.begin(), owner.m_scene_mvp.end(), scene_mvp);
    auto& draws = owner.m_forward_level_draws;
    if (owner.m_deferred.direct_color_pass(frame))
    {
        if (!owner.m_level_recorded)
            return;
        if (!owner.m_current_level->record_forward_color(frame, owner.m_deferred, draws))
        {
            owner.m_level_recorded = false;
            owner.m_level_error = "Vulkan Forward+ level color recording failed";
            return;
        }
    }
    else
    {
        draws.entries.clear();
        draws.filtered = visibility_ready ? owner.m_visibility_targets[frame.frame_index].filtered.buffer : VK_NULL_HANDLE;
        auto* capture = owner.m_targets.depth_only() ? &draws : nullptr;
        const LevelSphereFrustum scene_frustum(scene_mvp);
        const auto first_draw = owner.m_deferred.draw_calls();
        auto split_at = owner.m_deferred.opaque_split();
        for (const auto& draw : owner.m_level_draws)
        {
            if (frame.opaque_boundary && split_at && owner.m_deferred.draw_calls() - first_draw >= split_at)
            {
                split_at = 0;
                owner.m_deferred.invalidate_geometry_cache();
                frame.opaque_boundary();
            }
            if (draw.hud)
                continue;
            float mvp[16];
            std::copy(draw.mvp.begin(), draw.mvp.end(), mvp);
            const bool scene_static = !draw.instance && draw.mvp == owner.m_scene_mvp;
            std::optional<LevelSphereFrustum> portal_frustum;
            if (scene_static && (!visibility_ready || capture) && draw.portal_opening)
            {
                auto opening = *draw.portal_opening;
                // Keep edge pixels and temporal subpixel jitter inside the cull volume.
                const float x = 4.f / float(frame.extent.width), y = 4.f / float(frame.extent.height);
                opening[0] = std::max(-1.f, opening[0] - x);
                opening[1] = std::max(-1.f, opening[1] - y);
                opening[2] = std::min(1.f, opening[2] + x);
                opening[3] = std::min(1.f, opening[3] + y);
                portal_frustum.emplace(mvp, &opening);
            }
            const LevelSphereFrustum* frustum = portal_frustum ? &*portal_frustum : scene_static ? &scene_frustum : nullptr;
            if (!owner.m_current_level->record_visual(draw.index, frame, owner.m_deferred, mvp, GeometryPhase::OpaqueAndAlphaTest, draw.lod, !draw.instance,
                    false, -1, visibility_ready && scene_static ? &owner.m_visibility_selection[frame.frame_index] : nullptr, frustum, capture))
            {
                owner.m_level_recorded = false;
                owner.m_level_error = "Vulkan opaque level visual " + xr_to_string(draw.index) + " failed (lod=" + xr_string(std::to_string(draw.lod)) + ")";
                return;
            }
        }
    }
    const auto finish_begin = bindless.profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const uint32_t merged_draws = command_batch.finish_indirect();
    const auto upload_begin = bindless.profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    materials.finish();
    frame.mark_pass(SampledPass::GBufferLevel, 1);
    if (bindless.profile)
    {
        const double finish_ms = std::chrono::duration<double, std::milli>(upload_begin - finish_begin).count();
        const double upload_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - upload_begin).count();
        Msg("[renderer-vulkan] opaque.level-bindless frame=%u draws=%u saved-commands=%u unsupported-vertex=%u"
            " unsupported-fragment=%u missing-material=%u rebuilt-table=%d indirect=%d table-binds=%u"
            " select-ms=%.4f material-ms=%.4f state-ms=%.4f draw-ms=%.4f finish-ms=%.4f"
            " bind-ms=%.4f pipeline-ms=%.4f pipeline-binds=%u viewport-ms=%.4f vertex-ms=%.4f"
            " index-ms=%.4f auxiliary-ms=%.4f push-ms=%.4f images=%u image-capacity=%u upload-ms=%.4f upload-bytes=%u"
            " stable-records=%d record-count=%zu",
            Device.dwFrame, bindless.completed_draws + bindless.count, merged_draws, bindless.unsupported_vertex, bindless.unsupported_fragment,
            bindless.missing_material, int(bindless.rebuilt_texture_table), g_level_bindless_indirect, bindless.table_binds, bindless.selection_ms,
            bindless.material_ms, bindless.state_ms + bindless.auxiliary_ms + bindless.push_ms, bindless.draw_ms, finish_ms, bindless.state_ms,
            bindless.bindings.pipeline_ms, bindless.bindings.pipelines, bindless.bindings.viewport_ms, bindless.bindings.vertex_ms, bindless.bindings.index_ms,
            bindless.auxiliary_ms, bindless.push_ms, bindless.textures->interned_images(), bindless.textures->capacity(), upload_ms, bindless.uploaded_bytes,
            int(bindless.record_use != nullptr), bindless.uploaded_records->size());
    }
    else if (sample_bindless)
    {
        Msg("[renderer-vulkan] opaque.level-bindless frame=%u draws=%u saved-commands=%u unsupported-vertex=%u"
            " unsupported-fragment=%u missing-material=%u rebuilt-table=%d indirect=%d table-binds=%u"
            " images=%u image-capacity=%u upload-bytes=%u stable-records=%d record-count=%zu",
            Device.dwFrame, bindless.completed_draws + bindless.count, merged_draws, bindless.unsupported_vertex, bindless.unsupported_fragment,
            bindless.missing_material, int(bindless.rebuilt_texture_table), g_level_bindless_indirect, bindless.table_binds, bindless.textures->interned_images(),
            bindless.textures->capacity(), bindless.uploaded_bytes, int(bindless.record_use != nullptr), bindless.uploaded_records->size());
    }
    if (indirect.handle && vulkan_diagnostic_sample(Device.dwFrame))
        Msg("[renderer-vulkan] opaque.level-indirect frame=%u saved-commands=%u", Device.dwFrame, merged_draws);
    if (frame.probe_mode(PassBeginProbeMode::GBufferNoDetails))
        return;
    if (frame.opaque_boundary)
    {
        owner.m_deferred.invalidate_geometry_cache();
        frame.opaque_boundary();
    }
    frame.mark_pass(SampledPass::GBufferDetails, 0);
    if (!owner.m_current_level->record_details(frame, owner.m_deferred, scene_mvp))
    {
        owner.m_level_recorded = false;
        owner.m_level_error = "Vulkan level detail recording failed";
    }
    frame.mark_pass(SampledPass::GBufferDetails, 1);
}

void VulkanGameDevice::record_transparent(const FrameRecordingContext& input, void* user)
{
    auto& owner = *static_cast<VulkanGameDevice*>(user);
    auto frame = input;
    frame.fsr_mask_sources = owner.m_fsr3_upscaler.mask_sources();
    PassCpuSample timing{ "transparent", &owner.m_deferred };
    auto command_batch = owner.m_deferred.geometry_batch();
    if (frame.image_index >= owner.m_forward_buffers.size() ||
        (!owner.m_targets.depth_only() &&
            !frame.forward_points_written &&
            !owner.m_forward_buffers[frame.image_index].write(0, &owner.m_forward_lighting, sizeof(owner.m_forward_lighting), owner.m_model_error)))
    {
        owner.m_models_recorded = false;
        return;
    }
    // R2 draws secondary priority ordinary geometry after combine and before
    // the sorted forward list. This pass replaces color and writes depth.
    if (owner.m_current_level)
        for (const auto& level : owner.m_level_draws)
        {
            if (level.hud || !owner.m_current_level->has_secondary_priority(level.index))
                continue;
            float mvp[16];
            std::copy(level.mvp.begin(), level.mvp.end(), mvp);
            if (!owner.m_current_level
                    ->record_visual(level.index, frame, owner.m_deferred, mvp, GeometryPhase::Transparent, level.lod, level.instance == nullptr, true))
            {
                owner.m_level_recorded = false;
                owner.m_level_error = "Vulkan secondary-priority level visual " + xr_to_string(level.index) + " failed";
                return;
            }
        }
    for (auto& model : owner.m_model_draws)
    {
        if (model.hud || !model.model->has_secondary_priority())
            continue;
        float mvp[16];
        owner.m_deferred.set_model_hemi_negative(model.hemi_negative.data());
        std::copy(model.mvp.begin(), model.mvp.end(), mvp);
        const bool ok = model.skeleton ? model.model->record_animated(frame, owner.m_deferred, mvp, *model.skeleton, owner.m_model_error,
                                             GeometryPhase::SecondaryOpaque, model.lod, model.normal_rows.data()) :
                                         model.model->record(frame, owner.m_deferred, mvp, nullptr, 0, owner.m_model_error, GeometryPhase::SecondaryOpaque,
                                             model.lod, nullptr, model.normal_rows.data());
        if (!ok)
        {
            owner.m_models_recorded = false;
            return;
        }
    }
    auto& draws = owner.m_transparent_draws;
    draws.clear();
    for (size_t i = 0; i < owner.m_level_draws.size(); ++i)
        if (!owner.m_level_draws[i].hud && owner.m_current_level)
            for (uint8_t priority = 1; priority <= 3; ++priority)
                if (owner.m_current_level->has_transparent_priority(owner.m_level_draws[i].index, priority))
                    draws.push_back({ owner.m_level_draws[i].sort_distance, false, i, false, false, priority });
    for (size_t i = 0; i < owner.m_model_draws.size(); ++i)
        if (!owner.m_model_draws[i].hud)
            for (uint8_t priority = 1; priority <= 3; ++priority)
                if (owner.m_model_draws[i].model->has_transparent_priority(priority))
                    draws.push_back({ owner.m_model_draws[i].sort_distance, true, i, false, false, priority });
    for (size_t i = 0; i < owner.m_particle_draws.size(); ++i)
    {
        const auto& particle = owner.m_particle_draws[i];
        if (particle.hud)
            continue;
        if (particle.visual->getType() == 8)
            draws.push_back({ particle.sort_distance, false, i, true, false, static_cast<VulkanParticleEffect*>(particle.visual)->priority() });
        else
        {
            const auto* group = static_cast<VulkanParticleGroup*>(particle.visual);
            for (uint8_t priority = 1; priority <= 3; ++priority)
                if (group->has_priority(priority))
                    draws.push_back({ particle.sort_distance, false, i, true, false, priority });
        }
    }
    if (owner.m_current_level)
    {
        if (!owner.m_current_level->append_transparent_details(frame.frame_index, draws))
        {
            owner.m_level_recorded = false;
            owner.m_level_error = "Vulkan transparent level detail preparation failed";
            return;
        }
    }
    sort_transparent_draws(draws);
    ParticleForwardUpload* particle_upload = nullptr;
    if (!owner.m_object_motion_vectors_needed && !owner.gpu_particle_draw_available(frame) && frame.frame_index < owner.m_particle_forward_uploads.size())
    {
        particle_upload = &owner.m_particle_forward_uploads[frame.frame_index];
        particle_upload->begin();
        for (const auto& draw : draws)
        {
            if (!draw.particle)
                continue;
            if (!owner.record_particle_draw(frame, owner.m_particle_draws[draw.index], GeometryPhase::Transparent, false, draw.priority, particle_upload))
            {
                owner.m_models_recorded = false;
                return;
            }
            particle_upload->finish_draw();
        }
        if (!particle_upload->finish_upload(owner.m_window.device(), owner.m_window.physical().memory, owner.m_buffer_upload.buffer, owner.m_model_error))
        {
            owner.m_models_recorded = false;
            return;
        }
    }
    size_t particle_draw = 0;
    for (const TransparentDrawRef& draw : draws)
    {
        float mvp[16];
        if (draw.detail)
        {
            std::copy(owner.m_scene_mvp.begin(), owner.m_scene_mvp.end(), mvp);
            if (!owner.m_current_level->record_transparent_detail(draw.index, frame, owner.m_deferred, mvp))
            {
                owner.m_level_recorded = false;
                owner.m_level_error = "Vulkan transparent level detail recording failed";
                return;
            }
        }
        else if (draw.particle)
        {
            using SampledPass = FrameRecordingContext::SampledPass;
            auto& particle = owner.m_particle_draws[draw.index];
            frame.mark_checkpoint(SampledPass::TransparentParticles, 0);
            const bool recorded = particle_upload ? particle_upload->record(frame, owner.m_deferred, particle_draw++) :
                                                    owner.record_particle_draw(frame, particle, GeometryPhase::Transparent, false, draw.priority);
            frame.mark_checkpoint(SampledPass::TransparentParticles, 1);
            if (!recorded)
            {
                owner.m_models_recorded = false;
                return;
            }
        }
        else if (draw.model)
        {
            ModelDraw& model = owner.m_model_draws[draw.index];
            owner.m_deferred.set_model_hemi_negative(model.hemi_negative.data());
            std::copy(model.mvp.begin(), model.mvp.end(), mvp);
            if (model.skeleton ? !model.model->record_animated(frame, owner.m_deferred, mvp, *model.skeleton, owner.m_model_error, GeometryPhase::Transparent,
                                     model.lod, model.normal_rows.data(), draw.priority, model.opacity) :
                                 !model.model->record(frame, owner.m_deferred, mvp, nullptr, 0, owner.m_model_error, GeometryPhase::Transparent, model.lod,
                                     nullptr, model.normal_rows.data(), draw.priority, model.opacity))
            {
                owner.m_models_recorded = false;
                return;
            }
        }
        else
        {
            const LevelDraw& level = owner.m_level_draws[draw.index];
            std::copy(level.mvp.begin(), level.mvp.end(), mvp);
            if (!owner.m_current_level->record_visual(level.index, frame, owner.m_deferred, mvp, GeometryPhase::Transparent, level.lod, level.instance == nullptr,
                    false, draw.priority))
            {
                owner.m_level_recorded = false;
                owner.m_level_error = "Vulkan transparent level visual " + xr_to_string(level.index) + " failed (lod=" + xr_string(std::to_string(level.lod)) + ")";
                return;
            }
        }
    }
    if (owner.m_smoke_compute &&
        owner.m_smoke_noise &&
        !owner.m_smoke_failed &&
        frame.frame_index < owner.m_smoke_recorded.size() &&
        owner.m_smoke_recorded[frame.frame_index])
    {
        xr_string error;
        if (!owner.m_smoke_draw)
        {
            auto pass = xr_make_unique<SmokeTrailDrawPass>();
            const auto& physical = owner.m_window.physical();
            if (pass->initialize(owner.m_window.device(), owner.m_window.device_proc(), physical.properties.limits, physical.memory, owner.m_buffer_upload.buffer,
                    frame.render_pass, owner.m_deferred.scene_dispatch(), FrameContext::FRAMES_IN_FLIGHT, read_engine_shader, error, false, owner.m_targets.samples()))
                owner.m_smoke_draw = std::move(pass);
        }
        owner.m_deferred.invalidate_geometry_cache();
        if (!owner.m_smoke_draw ||
            !owner.m_smoke_draw->record(frame, *owner.m_smoke_compute, owner.m_smoke_noise->view(), owner.m_smoke_noise->sampler(),
                owner.m_smoke_frames[frame.frame_index].draw, owner.m_scene_mvp.data(), error))
        {
            owner.m_smoke_failed = true;
            Msg("! [renderer-vulkan] smoke trail drawing disabled: %s", error.c_str());
        }
    }
    if (owner.m_trail_enabled && !owner.m_trail_failed && owner.m_trail_texture)
    {
        owner.m_trail_manager.advance(Device.dwFrame, Device.fTimeDelta);
        auto groups = owner.m_trail_manager.groups();
        if (!groups.empty())
        {
            xr_string error;
            if (!owner.m_trail_draw)
            {
                auto pass = xr_make_unique<SmokeTrailDrawPass>();
                const auto& physical = owner.m_window.physical();
                if (pass->initialize(owner.m_window.device(), owner.m_window.device_proc(), physical.properties.limits, physical.memory,
                        owner.m_buffer_upload.buffer, frame.render_pass, owner.m_deferred.scene_dispatch(), FrameContext::FRAMES_IN_FLIGHT, read_engine_shader,
                        error, true, owner.m_targets.samples()))
                    owner.m_trail_draw = std::move(pass);
            }
            SmokeTrailDrawParams params{};
            params.subdivisions = 12;
            params.texcoord_factor = 1.f;
            params.smoothing = 1;
            params.edge_policy = 1;
            params.tail_fade = 1;
            params.use_gpu_state = 0;
            params.camera_x = Device.vCameraPosition.x;
            params.camera_y = Device.vCameraPosition.y;
            params.camera_z = Device.vCameraPosition.z;
            params.camera_facing = 1;
            owner.m_deferred.invalidate_geometry_cache();
            if (!owner.m_trail_draw ||
                !owner.m_trail_draw->record_trail(frame, groups, params, owner.m_scene_mvp.data(), owner.m_trail_texture, owner.m_textures.sampler(), error))
            {
                owner.m_trail_failed = true;
                Msg("! [renderer-vulkan] projectile trails disabled: %s", error.c_str());
            }
        }
    }
    for (VulkanThunderboltRender* bolt : owner.m_thunderbolt_draws)
        if (bolt && !bolt->record(frame, owner.m_model_error))
        {
            owner.m_models_recorded = false;
            return;
        }
    // World-space IUIRender effects belong before the HUD clears depth and
    // paints the weapon. Overlay UI is recorded separately after the HUD.
    owner.m_ui_recorded &= owner.m_ui.record(frame, owner.m_ui_error, false, VK_NULL_HANDLE,
        frame.image_index < owner.m_ui_depth_sets.size() ? owner.m_ui_depth_sets[frame.image_index] : VK_NULL_HANDLE, true);
}

void VulkanGameDevice::record_rain(const FrameRecordingContext& frame, void* user)
{
    auto& owner = *static_cast<VulkanGameDevice*>(user);
    auto command_batch = owner.m_deferred.geometry_batch();
    owner.record_fog_volumes(frame);
    for (VulkanRainRender* rain : owner.m_rain_draws)
        if (rain && !rain->record(frame, owner.m_model_error))
        {
            owner.m_models_recorded = false;
            return;
        }
}

void VulkanGameDevice::prepare_light_grid(const FrameRecordingContext& frame, void* user)
{
    auto& owner = *static_cast<VulkanGameDevice*>(user);
    const auto& lights = owner.m_forward_lighting;
    if (owner.m_targets.depth_only())
    {
        const auto image = frame.image_index;
        owner.m_light_grid.discard_frame(image);
        const VkDescriptorImageInfo sun{ owner.m_sun_shadows.sampler(), owner.m_sun_shadows.view(image), VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL };
        const VkDescriptorImageInfo depth{ owner.m_targets.sampler(), owner.m_targets.sampled_depth_view(image), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
        if (image >= owner.m_forward_buffers.size() || image >= owner.m_forward_extra_buffers.size())
        {
            owner.m_local_lights_recorded = false;
            return;
        }
        // A valid descriptor is required even if no overflow block is accessed.
        VkDescriptorBufferInfo extra{ owner.m_forward_buffers[image].handle(), 0, sizeof(lights) };
        if (!owner.m_forward_extra.empty())
        {
            auto& buffer = owner.m_forward_extra_buffers[image];
            const auto& physical = owner.m_window.physical();
            const VkDeviceSize size = owner.m_forward_extra.size() * sizeof(ForwardLightBlock);
            if (size > physical.properties.limits.maxStorageBufferRange ||
                (buffer.size() < size &&
                    !buffer.initialize(owner.m_window.device(), size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, physical.memory, owner.m_buffer_upload.buffer,
                        owner.m_model_error)) ||
                !buffer.write(0, owner.m_forward_extra.data(), size, owner.m_model_error))
            {
                Msg("! [renderer-vulkan] Forward+ light buffer upload failed: %s", owner.m_model_error.c_str());
                owner.m_local_lights_recorded = false;
                return;
            }
            extra = { buffer.handle(), 0, buffer.size() };
        }
        static_assert(LOCAL_SHADOW_FACES == 6);
        if (lights.receiver_effects & XRAY_VK_FORWARD_LOCAL_SHADOW)
        {
            ForwardShadowUniform shadows;
            size_t used = 0;
            for (const auto& local : owner.m_local_uniforms)
            {
                if (local.shadow_params[2] <= .5f)
                    continue;
                const auto index = uint32_t(local.shadow_params[0]) / LOCAL_SHADOW_FACES;
                if (index >= LOCAL_SHADOW_SLOTS)
                    continue;
                auto& slot = shadows.slots[index];
                if (!owner.m_local_shadows.light_tiles(local, slot.tiles, owner.m_frame.dynamic_shadow_faces()))
                    continue;
                std::memcpy(slot.matrices, local.shadow_matrices, sizeof(slot.matrices));
                std::memcpy(slot.parameters, local.shadow_params, sizeof(slot.parameters));
                used = std::max(used, (index + 1) * sizeof(slot));
            }
            if (!used || !owner.m_forward_buffers[image].write(FORWARD_SHADOW_OFFSET, &shadows, used, owner.m_model_error))
            {
                owner.m_local_lights_recorded = false;
                return;
            }
        }
        const VkDescriptorImageInfo dynamic_atlas{ owner.m_local_shadows.sampler(), owner.m_local_shadows.view(image),
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL };
        const VkDescriptorImageInfo static_atlas{ owner.m_local_shadows.sampler(), owner.m_local_shadows.cache_view(),
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL };
        const VkDescriptorBufferInfo shadows{ owner.m_forward_buffers[image].handle(), FORWARD_SHADOW_OFFSET, sizeof(ForwardShadowUniform) };
        const VkDescriptorImageInfo projection = owner.m_forward_projection_view ?
            VkDescriptorImageInfo{ owner.m_textures.sampler(), owner.m_forward_projection_view, VK_IMAGE_LAYOUT_GENERAL } :
            static_atlas;
        const VkDescriptorImageInfo visibility = owner.m_forward_visibility_view ?
            VkDescriptorImageInfo{ owner.m_targets.sampler(), owner.m_forward_visibility_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL } :
            depth;
        const VkDescriptorImageInfo indirect = owner.m_forward_indirect_view ?
            VkDescriptorImageInfo{ owner.m_targets.sampler(), owner.m_forward_indirect_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL } :
            depth;
        owner.m_forward_lighting.rain_offset[2] = owner.m_forward_indirect_view ? g_rtgi_strength : 0.f;
        owner.m_forward_lighting.rain_offset[3] = owner.m_forward_visibility_view ? 1.f : 0.f;
        if (!owner.m_deferred.prepare_direct_weather(frame, owner.m_rain_shadows.view(image), owner.m_rain_shadows.sampler(), sun, depth, extra, dynamic_atlas,
                static_atlas, shadows, projection, visibility, indirect) ||
            !owner.m_forward_buffers[image].write(0, &lights, sizeof(lights), owner.m_model_error))
            owner.m_local_lights_recorded = false;
        return;
    }
    const uint64_t mask = lights.opaque_mask();
    const bool tiled = mask && (mask & (mask - 1));
    if (owner.m_deferred.enable_forward_points(tiled && owner.m_weather_set && !frame.pass_begin_probe && frame.image_index < owner.m_forward_buffers.size()))
    {
        if (owner.m_forward_buffers[frame.image_index].write(0, &lights, sizeof(lights), owner.m_model_error))
        {
            owner.m_light_grid.discard_frame(frame.image_index);
            return;
        }
        owner.m_deferred.enable_forward_points(false);
    }
    if (!g_use_light_grid || owner.m_targets.samples() != VK_SAMPLE_COUNT_1_BIT)
    {
        owner.m_light_grid.discard_frame(frame.image_index);
        return;
    }
    LightGridDepth depth{};
    const auto& projection = Device.mProject;
    if (projection._34 == 1.f && projection._44 == 0.f && projection._33 > 1.f && projection._43 < 0.f)
    {
        const auto& eye = Device.vCameraPosition;
        const auto& forward = Device.vCameraDirection;
        depth = LightGridDepth::make({ eye.x, eye.y, eye.z }, { forward.x, forward.y, forward.z }, -projection._43 / projection._33,
            -projection._43 / (projection._33 - 1.f));
    }
    if (!owner.m_light_grid.prepare(frame, owner.m_local_uniforms, owner.m_local_scissors, owner.m_model_error,
            vulkan_detailed_diagnostics() && vulkan_diagnostic_sample(Device.dwFrame), depth, owner.m_window.physical().properties.limits.maxStorageBufferRange))
    {
        owner.m_light_grid.discard_frame(frame.image_index);
        if (Device.dwFrame % 300 == 0)
            Msg("! [renderer-vulkan] light grid frame fallback: %s", owner.m_model_error.c_str());
    }
}

void VulkanGameDevice::record_local_lights(const FrameRecordingContext& frame, const LocalShadowTargets::FaceMasks& dynamic_faces, void* user)
{
    auto& owner = *static_cast<VulkanGameDevice*>(user);
    const bool direct = owner.m_targets.depth_only();
    if (direct &&
        std::none_of(owner.m_local_uniforms.begin(), owner.m_local_uniforms.end(),
            [](const auto& light)
            {
                return light.volumetric();
            }))
        return;
    PassCpuSample timing{ "local-lights", &owner.m_deferred };
    if (frame.image_index >= owner.m_local_sets.size())
    {
        owner.m_local_lights_recorded = false;
        return;
    }
    if (owner.m_local_bound_projections.size() != owner.m_local_sets.size())
        owner.m_local_bound_projections.resize(owner.m_local_sets.size());
    const bool use_grid_for_frame = !direct && g_use_light_grid && owner.m_targets.samples() == VK_SAMPLE_COUNT_1_BIT;
    if (!owner.m_local_lights_recorded)
        return;
    if (use_grid_for_frame && owner.m_light_grid.count(frame.image_index))
    {
        constexpr auto sampled_pass = FrameRecordingContext::SampledPass::LightGridShade;
        frame.mark_pass(sampled_pass, 0);
        if (!owner.m_light_grid.record(frame, owner.m_targets.lighting_set(frame.image_index)))
        {
            owner.m_local_lights_recorded = false;
            return;
        }
        frame.mark_pass(sampled_pass, 1);
        owner.m_deferred.account_light_grid_draw();
    }
    if (vulkan_diagnostic_sample(Device.dwFrame))
        Msg("[renderer-vulkan] light.grid frame=%u point-lights=%u total=%zu", Device.dwFrame, owner.m_light_grid.count(frame.image_index),
            owner.m_local_uniforms.size());
    // Only the recorded lighting pipeline determines which sources still
    // need per-light uniforms. A failed tiled setup must retain every light.
    if (!direct && frame.forward_points_written && owner.m_forward_lighting.covers_opaque(owner.m_local_uniforms.size()))
        return;
    if (!owner.m_local_shadows.reserve_lights(frame.image_index, owner.m_local_uniforms.size(), owner.m_model_error))
    {
        Msg("! [renderer-vulkan] local light storage: %s", owner.m_model_error.c_str());
        owner.m_local_lights_recorded = false;
        return;
    }
    auto& sets = owner.m_local_sets[frame.image_index];
    auto& projections = owner.m_local_bound_projections[frame.image_index];
    owner.m_local_descriptor_buffers.resize(owner.m_local_sets.size());
    auto& descriptor_buffer = owner.m_local_descriptor_buffers[frame.image_index];
    const auto uniform_buffer = owner.m_local_shadows.uniform(frame.image_index);
    if (descriptor_buffer != uniform_buffer)
    {
        for (auto& set : sets)
            owner.m_deferred.release_gbuffer(set);
        sets.clear();
        projections.clear();
        descriptor_buffer = uniform_buffer;
    }
    if (sets.size() < owner.m_local_uniforms.size())
        sets.resize(owner.m_local_uniforms.size());
    projections.resize(sets.size());
    constexpr auto sampled_pass = FrameRecordingContext::SampledPass::IndividualLights;
    frame.mark_pass(sampled_pass, 0);
    for (uint32_t i = 0; i < owner.m_local_uniforms.size(); ++i)
    {
        if (direct && !owner.m_local_uniforms[i].volumetric())
            continue;
        if (!direct && frame.forward_points_written && i < FORWARD_LIGHT_CAPACITY && (owner.m_forward_lighting.opaque_points[i / 32] & (1u << (i % 32))))
            continue;
        if (use_grid_for_frame && owner.m_light_grid.contains(frame.image_index, i))
            continue;
        if (!owner.m_local_shadows.write_light(frame.image_index, i, owner.m_local_uniforms[i], dynamic_faces, owner.m_model_error))
        {
            Msg("! [renderer-vulkan] local light uniform write failed: %s", owner.m_model_error.c_str());
            owner.m_local_lights_recorded = false;
            return;
        }
        VkDescriptorSet& set = owner.m_local_sets[frame.image_index][i];
        auto& bound = owner.m_local_bound_projections[frame.image_index][i];
        if (!set)
            bound = VK_NULL_HANDLE;
        if (!set &&
            !owner.m_deferred.local_light_set(owner.m_local_shadows.view(frame.image_index), owner.m_local_shadows.cache_view(), owner.m_local_shadows.sampler(),
                owner.m_local_shadows.uniform(frame.image_index), VkDeviceSize(i) * owner.m_local_shadows.uniform_stride(), sizeof(LocalLightUniform), set,
                owner.m_model_error, owner.m_local_projection_views[i]))
        {
            owner.m_local_lights_recorded = false;
            return;
        }
        if (bound != owner.m_local_projection_views[i])
        {
            owner.m_deferred.update_light_projection(set, owner.m_local_projection_views[i], owner.m_textures.sampler());
            bound = owner.m_local_projection_views[i];
        }
        VkRect2D scissor = owner.m_local_scissors[i];
        if (owner.m_local_uniforms[i].debug_mode[0] == 1.f)
        {
            // Project each light's scissor into the upper-left base panel.
            // Round the far edge up so edge pixels cannot lose their light.
            const uint32_t right = uint32_t(scissor.offset.x) + scissor.extent.width;
            const uint32_t bottom = uint32_t(scissor.offset.y) + scissor.extent.height;
            scissor.offset.x /= 2;
            scissor.offset.y /= 2;
            scissor.extent.width = (right + 1) / 2 - uint32_t(scissor.offset.x);
            scissor.extent.height = (bottom + 1) / 2 - uint32_t(scissor.offset.y);
        }
        if (!owner.m_deferred.record_local_light(frame, direct ? VK_NULL_HANDLE : owner.m_targets.multisampled_lighting_set(frame.image_index), set, scissor,
                direct ? owner.m_forward_lighting.fog_plane : nullptr))
        {
            owner.m_local_lights_recorded = false;
            return;
        }
    }
    frame.mark_pass(sampled_pass, 1);
}

void VulkanGameDevice::record_hud_depth(const FrameRecordingContext& frame, void* user)
{
    auto& owner = *static_cast<VulkanGameDevice*>(user);
    if (!owner.m_hud_projection)
        return;
    auto& depth = owner.m_hud_depth;
    FrameRecordingContext shadow;
    xr_string issue;
    if (!depth.begin(frame, depth.region(frame.image_index, std::nullopt), shadow, issue))
        return;
    shadow.viewport_offset = {};
    Fmatrix light;
    std::memcpy(&light, owner.m_hud_projection->world_to_light.data(), sizeof(light));
    size_t previous = SIZE_MAX;
    bool complete = true;
    {
        const auto batch = owner.m_deferred.geometry_batch();
        for (const auto& receiver : owner.m_hud_draws.receivers)
        {
            if (receiver.model == previous)
                continue;
            previous = receiver.model;
            auto& draw = owner.m_model_draws[receiver.model];
            Fmatrix world, combined;
            std::memcpy(&world, draw.world.data(), sizeof(world));
            combined.mul(light, world);
            float matrix[16];
            std::memcpy(matrix, &combined, sizeof(matrix));
            if (!draw.model->record_shadow(shadow, owner.m_deferred, matrix, draw.skeleton, issue, draw.lod, true))
            {
                complete = false;
                break;
            }
        }
    }
    depth.end(shadow, true);
    owner.m_hud_depth_ready = complete;
}

void VulkanGameDevice::record_hud(const FrameRecordingContext& frame, void* user)
{
    auto& owner = *static_cast<VulkanGameDevice*>(user);
    for (const auto& draw : owner.m_hud_draws.draws)
    {
        float mvp[16];
        if (draw.kind == HudDrawList::Kind::Particle)
        {
            auto& particle = owner.m_particle_draws[draw.index];
            if (!owner.record_particle_draw(frame, particle, GeometryPhase::Transparent, true))
            {
                owner.m_models_recorded = false;
                return;
            }
        }
        else if (draw.kind == HudDrawList::Kind::Model)
        {
            ModelDraw& model = owner.m_model_draws[draw.index];
            const bool receive = owner.m_hud_depth_ready && owner.m_hud_projection && model.first_person_geometry && model.opacity > 0.f;
            owner.m_deferred.set_hud_receiver(receive ? owner.m_hud_projection->clip_to_light.data() : nullptr);
            owner.m_deferred.set_model_hemi_negative(model.hemi_negative.data());
            std::copy(model.mvp.begin(), model.mvp.end(), mvp);
            const bool recorded = model.skeleton ? model.model->record_animated(frame, owner.m_deferred, mvp, *model.skeleton, owner.m_model_error,
                                                       GeometryPhase::Hud, model.lod, model.normal_rows.data()) :
                                                   model.model->record(frame, owner.m_deferred, mvp, nullptr, 0, owner.m_model_error, GeometryPhase::Hud,
                                                       model.lod, nullptr, model.normal_rows.data());
            owner.m_deferred.set_hud_receiver(nullptr);
            if (!recorded)
            {
                owner.m_models_recorded = false;
                return;
            }
        }
        else
        {
            const LevelDraw& level = owner.m_level_draws[draw.index];
            std::copy(level.mvp.begin(), level.mvp.end(), mvp);
            if (!owner.m_current_level->record_hud_visual(level.index, frame, owner.m_deferred, mvp, level.lod))
            {
                owner.m_level_recorded = false;
                owner.m_level_error = "Vulkan HUD level visual " + xr_to_string(level.index) + " failed (lod=" + xr_string(std::to_string(level.lod)) + ")";
                return;
            }
        }
    }
}

Fsphere VulkanGameDevice::ModelDraw::shadow_bounds() const
{
    Fsphere sphere{};
    if (skeleton)
    {
        skeleton->CalculateBones();
        sphere = skeleton->dcast_RenderVisual()->getVisData().sphere;
    }
    else if (has_shadow_sphere)
    {
        sphere.P.set(shadow_sphere[0], shadow_sphere[1], shadow_sphere[2]);
        sphere.R = shadow_sphere[3];
    }
    Fmatrix transform;
    std::memcpy(&transform, world.data(), sizeof(transform));
    Fsphere bounds{};
    transform.transform_tiny(bounds.P, sphere.P);
    // Bound the squared maximum scale, including a sheared basis.
    const float ij = std::abs(transform.i.dotproduct(transform.j));
    const float ik = std::abs(transform.i.dotproduct(transform.k));
    const float jk = std::abs(transform.j.dotproduct(transform.k));
    bounds.R = sphere.R *
        std::sqrt(std::max({ transform.i.square_magnitude() + ij + ik, transform.j.square_magnitude() + ij + jk, transform.k.square_magnitude() + ik + jk }));
    return bounds;
}

void VulkanGameDevice::prepare_hud_shadow_projection()
{
    const bool point_shadows = effective_local_shadow_budget(g_point_shadow_budget) > 0;
    const bool spot_shadows = effective_local_shadow_budget(g_spot_shadow_budget) > 0;
    if (m_light_snapshots.empty() || (!point_shadows && !spot_shadows))
        return;
    Fsphere combined{};
    size_t count = 0;
    size_t previous = SIZE_MAX;
    for (const auto& receiver : m_hud_draws.receivers)
    {
        if (previous == receiver.model)
            continue;
        previous = receiver.model;
        const auto& draw = m_model_draws[receiver.model];
        m_hud_history.observe(count++, { draw.model, draw.instance, draw.skeleton });
        const auto bounds = draw.shadow_bounds();
        if (!(bounds.R > 0.f) || !std::isfinite(bounds.R))
            return;
        if (combined.R == 0.f)
        {
            combined = bounds;
            continue;
        }
        Fvector delta;
        delta.sub(bounds.P, combined.P);
        const float distance = delta.magnitude();
        if (distance + bounds.R <= combined.R)
            continue;
        if (distance + combined.R <= bounds.R)
            combined = bounds;
        else
        {
            const float radius = .5f * (combined.R + bounds.R + distance);
            combined.P.mad(delta, (radius - combined.R) / distance);
            combined.R = radius;
        }
    }
    m_hud_history.finish(count);
    const auto& camera = m_model_draws[m_hud_draws.receivers.front().model];
    for (const auto& light : m_light_snapshots)
    {
        if (light.type == VulkanLightType::Point ? !point_shadows : !spot_shadows)
            continue;
        HudShadowProjection candidate;
        if (candidate.fit(light, { combined.P.x, combined.P.y, combined.P.z }, combined.R, m_hud_history.source == light.id ? &m_hud_history.up : nullptr) &&
            (!m_hud_projection || candidate.preferred_to(*m_hud_projection, m_hud_history.source)) &&
            candidate.map_camera(camera.mvp, camera.world))
            m_hud_projection = candidate;
    }
}

void VulkanGameDevice::prepare_shadow_caster_bounds()
{
    if (m_shadow_caster_bounds.size() == m_shadow_model_draws.size())
        return;
    // Skinning bounds and transforms are the same in every shadow view of
    // this frame, including the test for an empty dynamic atlas tile.
    m_shadow_caster_bounds.clear();
    m_shadow_caster_bounds.reserve(m_shadow_model_draws.size());
    for (const auto& draw : m_shadow_model_draws)
        m_shadow_caster_bounds.push_back(draw.shadow_bounds());
}

bool VulkanGameDevice::has_shadow_models(const float (&vp)[16], VkRect2D rect, VkExtent2D size, void* user)
{
    auto& owner = *static_cast<VulkanGameDevice*>(user);
    owner.prepare_shadow_caster_bounds();
    FrameRecordingContext tile;
    tile.extent = size;
    tile.geometry_scissor = rect;
    const auto opening = tile.geometry_clip_bounds();
    const LevelSphereFrustum frustum(vp, opening ? &*opening : nullptr);
    for (size_t i = 0; i < owner.m_shadow_model_draws.size(); ++i)
    {
        const auto& sphere = owner.m_shadow_caster_bounds[i];
        if (!owner.m_shadow_model_draws[i].hud && frustum.visible(sphere.P.x, sphere.P.y, sphere.P.z, sphere.R))
            return true;
    }
    return false;
}

void VulkanGameDevice::record_shadow_models(const FrameRecordingContext& frame, const float (&vp)[16], const SunShadowReceivers* receivers, void* user)
{
    auto& owner = *static_cast<VulkanGameDevice*>(user);
    const auto command_batch = owner.m_deferred.geometry_batch();
    PassCpuSample timing{ owner.m_deferred.is_sun_shadow_pass(frame.render_pass) ? "sun-shadow-models" :
            receivers                                                           ? "rain-shadow-models" :
                                                                                  "shadow-models",
        &owner.m_deferred };
    Fmatrix light;
    std::memcpy(&light, vp, sizeof(light));
    const auto opening = frame.geometry_clip_bounds();
    const LevelSphereFrustum frustum(vp, opening ? &*opening : nullptr);
    owner.prepare_shadow_caster_bounds();
    const float shadow_scale = orthographic_shadow_scale(vp, frame.extent.width, frame.extent.height);
    for (size_t i = 0; i < owner.m_shadow_model_draws.size(); ++i)
    {
        auto& draw = owner.m_shadow_model_draws[i];
        const auto& sphere = owner.m_shadow_caster_bounds[i];
        if (draw.hud ||
            !frustum.visible(sphere.P.x, sphere.P.y, sphere.P.z, sphere.R) ||
            (receivers && !receivers->visible(sphere.P.x, sphere.P.y, sphere.P.z, sphere.R)))
            continue;
        float lod = draw.lod;
        if (sphere.R > 0.f && std::isfinite(sphere.R))
        {
            if (shadow_scale > 0.f)
                lod = sun_caster_lod(sphere.R, shadow_scale);
            else if (frame.shadow_lod_view)
            {
                const auto& origin = frame.shadow_lod_view->origin;
                Fvector light_position;
                light_position.set(origin[0], origin[1], origin[2]);
                lod = lod_for_distance(sphere.R, sphere.P.distance_to_sqr(light_position));
            }
        }
        Fmatrix world, mvp;
        std::memcpy(&world, draw.world.data(), sizeof(world));
        mvp.mul(light, world);
        float transform[16];
        std::memcpy(transform, &mvp, sizeof(mvp));
        if (!draw.model->record_shadow(frame, owner.m_deferred, transform, draw.skeleton, owner.m_model_error, lod))
        {
            owner.m_models_recorded = false;
            return;
        }
    }
}

bool VulkanGameDevice::record_vsm_shadow_models(const FrameRecordingContext& frame, const float* vp, const VsmPageJob&, void* user, xr_string& error)
{
    if (!user || !vp)
    {
        error = "VSM model page needs a device and a light projection";
        return false;
    }
    auto& owner = *static_cast<VulkanGameDevice*>(user);
    if (!owner.m_models_recorded)
    {
        error = owner.m_model_error;
        return false;
    }
    float matrix[16];
    std::copy_n(vp, 16, matrix);
    record_shadow_models(frame, matrix, nullptr, user);
    if (!owner.m_models_recorded)
    {
        error = owner.m_model_error;
        return false;
    }
    error.clear();
    return true;
}

void VulkanGameDevice::record_models(const FrameRecordingContext& frame, void* user)
{
    auto& owner = *static_cast<VulkanGameDevice*>(user);
    PassCpuSample timing{ "opaque-models", &owner.m_deferred };
    auto command_batch = owner.m_deferred.geometry_batch();
    const uint64_t prior_lod_savings = owner.m_deferred.skinned_lod_saved_triangles();
    auto* draws = owner.m_targets.depth_only() ? &owner.m_forward_model_draws : nullptr;
    const bool replay = owner.m_deferred.direct_color_pass(frame);
    size_t model = 0;
    if (draws)
    {
        draws->begin = draws->end = 0;
        if (!replay)
        {
            draws->parts.clear();
            draws->ends.clear();
        }
    }
    for (auto& draw : owner.m_model_draws)
    {
        if (draw.hud)
            continue;
        if (draws && replay)
        {
            if (model >= draws->ends.size())
            {
                owner.m_model_error = "Missing Forward+ model depth selection";
                owner.m_models_recorded = false;
                return;
            }
            draws->begin = draws->end;
            draws->end = draws->ends[model++];
            if (draws->begin == draws->end)
                continue;
        }
        owner.m_deferred.set_model_hemi_negative(draw.hemi_negative.data());
        float mvp[16];
        std::copy(draw.mvp.begin(), draw.mvp.end(), mvp);
        if (draw.skeleton ? !draw.model->record_animated(frame, owner.m_deferred, mvp, *draw.skeleton, owner.m_model_error, GeometryPhase::OpaqueAndAlphaTest,
                                draw.lod, draw.normal_rows.data(), -1, 1.f, draws) :
                            !draw.model->record(frame, owner.m_deferred, mvp, nullptr, 0, owner.m_model_error, GeometryPhase::OpaqueAndAlphaTest, draw.lod,
                                nullptr, draw.normal_rows.data(), -1, 1.f, draws))
        {
            owner.m_models_recorded = false;
            return;
        }
        if (draws && !replay)
            draws->ends.push_back(draws->parts.size());
    }
    const uint64_t lod_savings = owner.m_deferred.skinned_lod_saved_triangles() - prior_lod_savings;
    if (lod_savings && vulkan_diagnostic_sample(Device.dwFrame))
        Msg("[renderer-vulkan] model.skinned-lod.draw frame=%u saved-triangles=%llu", Device.dwFrame, static_cast<unsigned long long>(lod_savings));
    // R2's PARTICLE SET is a cutout G-buffer draw. Particle groups can mix
    // this mode with forward effects; each child filters itself by phase.
    for (auto& particle : owner.m_particle_draws)
    {
        if (particle.hud)
            continue;
        if (!owner.record_particle_draw(frame, particle, GeometryPhase::OpaqueAndAlphaTest, false))
        {
            owner.m_models_recorded = false;
            return;
        }
    }
}

bool VulkanGameDevice::record_object_velocity(const FrameRecordingContext& frame, void* user, xr_string& error)
{
    auto& owner = *static_cast<VulkanGameDevice*>(user);
    const bool gpu_draw_active = owner.m_gpu_particle_graphics &&
        !owner.m_gpu_particle_graphics_failed &&
        !owner.m_gpu_particle_failed &&
        frame.frame_index < owner.m_gpu_particle_recorded.size() &&
        owner.m_gpu_particle_recorded[frame.frame_index];
    if (!owner.m_object_velocity.begin(frame))
    {
        owner.m_models_recorded = false;
        owner.m_model_error = "object velocity render pass could not begin";
        error = owner.m_model_error;
        return false;
    }
    // Forward particles and transparent details only need velocity when a
    // temporal effect consumes it. Hi-Z reads depth copied before forward draws.
    if (owner.m_object_motion_vectors_needed && frame.frame_index < owner.m_particle_forward_uploads.size())
    {
        auto& upload = owner.m_particle_forward_uploads[frame.frame_index];
        upload.begin();
        for (const ParticleDraw& draw : owner.m_particle_draws)
        {
            if (draw.hud)
                continue;
            float particle_mvp[16];
            std::copy(draw.mvp.begin(), draw.mvp.end(), particle_mvp);
            bool ok = false;
            if (draw.visual->getType() == 8)
                ok = static_cast<VulkanParticleEffect*>(draw.visual)
                         ->prepare_motion_geometry(frame, owner.m_deferred, particle_mvp, draw.right, draw.up, false, gpu_draw_active, owner.m_model_error,
                             &upload);
            else if (draw.visual->getType() == 9)
                ok = static_cast<VulkanParticleGroup*>(draw.visual)
                         ->prepare_motion_geometry(frame, owner.m_deferred, particle_mvp, draw.right, draw.up, false, gpu_draw_active, owner.m_model_error,
                             &upload);
            if (!ok)
            {
                owner.m_models_recorded = false;
                owner.m_model_error = "Vulkan transparent particle motion geometry preparation failed";
                break;
            }
        }
        if (owner.m_models_recorded &&
            !upload.finish_upload(owner.m_window.device(), owner.m_window.physical().memory, owner.m_buffer_upload.buffer, owner.m_model_error))
            owner.m_models_recorded = false;
    }
    {
        const auto batch = owner.m_object_velocity.geometry_batch();
        for (const ModelDraw& draw : owner.m_model_draws)
        {
            if (draw.hud)
                continue;
            const bool previous_valid = owner.m_motion.history_valid() && draw.has_previous_mvp;
            const float* previous_mvp = previous_valid ? draw.previous_mvp.data() : draw.mvp.data();
            if (!draw.model->record_object_velocity(frame, owner.m_object_velocity, draw.mvp.data(), previous_mvp, draw.skeleton, draw.lod, owner.m_model_error,
                    previous_valid))
            {
                owner.m_models_recorded = false;
                break;
            }
        }
    }
    if (owner.m_models_recorded && owner.m_scene_visibility && owner.m_current_level)
    {
        auto geometry = owner.m_object_velocity.geometry_batch();
        float scene_mvp[16];
        std::copy(owner.m_scene_mvp.begin(), owner.m_scene_mvp.end(), scene_mvp);
        const LevelSphereFrustum scene_frustum(scene_mvp);
        for (const LevelDraw& draw : owner.m_level_draws)
        {
            if (draw.hud)
                continue;
            float current[16], previous[16];
            std::copy(draw.mvp.begin(), draw.mvp.end(), current);
            const bool previous_valid = owner.m_motion.history_valid() && draw.has_previous_mvp;
            const bool scene_static = !draw.instance && draw.mvp == owner.m_scene_mvp;
            std::copy(previous_valid ? draw.previous_mvp.begin() : draw.mvp.begin(), previous_valid ? draw.previous_mvp.end() : draw.mvp.end(), previous);
            if (!owner.m_current_level->record_object_velocity_visual(draw.index, frame, owner.m_object_velocity, current, previous, draw.lod,
                    draw.instance != nullptr, scene_static ? &scene_frustum : nullptr))
            {
                owner.m_level_recorded = false;
                owner.m_level_error = "Vulkan level visual object velocity failed (index=" + xr_to_string(draw.index) + ")";
                break;
            }
        }
    }
    if (owner.m_models_recorded)
    {
        const bool particle_history_valid = owner.m_motion.history_valid();
        for (const ParticleDraw& draw : owner.m_particle_draws)
        {
            if (draw.hud)
                continue;
            float particle_mvp[16];
            std::copy(draw.mvp.begin(), draw.mvp.end(), particle_mvp);
            float previous_particle_mvp[16];
            std::copy_n(particle_history_valid ? owner.m_motion.previous_view_projection() : particle_mvp, 16, previous_particle_mvp);
            bool ok = false;
            if (draw.visual->getType() == 8)
                ok = static_cast<VulkanParticleEffect*>(draw.visual)
                         ->record_dynamic_occluder_mask(frame, owner.m_object_velocity, particle_mvp, previous_particle_mvp, particle_history_valid, false,
                             owner.m_hiz_exclusions);
            else if (draw.visual->getType() == 9)
                ok = static_cast<VulkanParticleGroup*>(draw.visual)
                         ->record_dynamic_occluder_mask(frame, owner.m_object_velocity, particle_mvp, previous_particle_mvp, particle_history_valid, false,
                             owner.m_hiz_exclusions);
            if (!ok)
            {
                owner.m_hiz_dynamic_mask_recorded = false;
                owner.m_frame.set_hiz_dynamic_mask_enabled(false);
                owner.m_hiz.reset_history();
                Msg("! [renderer-vulkan] PAPI particle depth mask unavailable; Hi-Z culling disabled for this frame");
                break;
            }
        }
    }
    if (owner.m_models_recorded)
    {
        const bool particle_history_valid = owner.m_motion.history_valid();
        for (const ParticleDraw& draw : owner.m_particle_draws)
        {
            if (draw.hud)
                continue;
            float current_mvp[16], previous_mvp[16];
            std::copy(draw.mvp.begin(), draw.mvp.end(), current_mvp);
            std::copy_n(particle_history_valid ? owner.m_motion.previous_view_projection() : current_mvp, 16, previous_mvp);
            if (draw.visual->getType() == 8)
                owner.record_gpu_particle_motion(frame, *static_cast<VulkanParticleEffect*>(draw.visual), draw, current_mvp, previous_mvp, false);
            else if (draw.visual->getType() == 9)
                static_cast<VulkanParticleGroup*>(draw.visual)
                    ->record_particle_motion(
                        frame, owner.m_object_velocity, current_mvp, previous_mvp, particle_history_valid, false, gpu_draw_active, false, -1,
                        [&](VulkanParticleEffect& effect)
                        {
                            return owner.record_gpu_particle_motion(frame, effect, draw, current_mvp, previous_mvp, false);
                        },
                        [&](VulkanParticleEffect& root, VulkanParticleEffect& child)
                        {
                            return owner.record_gpu_particle_motion(frame, child, draw, current_mvp, previous_mvp, false, &root);
                        });
        }
    }
    if (owner.m_hiz_dynamic_mask_recorded && (!owner.m_hiz_exclusions.pending_particles.empty() || owner.m_hiz_exclusions.unknown))
    {
        owner.m_hiz_dynamic_mask_recorded = false;
        owner.m_frame.set_hiz_dynamic_mask_enabled(false);
    }
    if (owner.m_models_recorded && owner.m_level_recorded && owner.m_current_level)
    {
        const bool have_previous_view = owner.m_motion.history_valid();
        float current[16], previous[16];
        std::copy(owner.m_scene_mvp.begin(), owner.m_scene_mvp.end(), current);
        std::copy_n(have_previous_view ? owner.m_motion.previous_view_projection() : current, 16, previous);
        if (!owner.m_current_level->record_tree_velocity(frame, owner.m_object_velocity, current, previous, owner.m_current_tree_wind,
                have_previous_view ? owner.m_previous_tree_wind : owner.m_current_tree_wind))
        {
            owner.m_level_recorded = false;
            owner.m_level_error = "Vulkan tree wind velocity recording failed";
        }
        if (owner.m_level_recorded &&
            !owner.m_current_level->record_detail_velocity(frame, owner.m_object_velocity, current, previous, owner.m_current_detail_wind,
                have_previous_view ? owner.m_previous_detail_wind : owner.m_current_detail_wind))
        {
            owner.m_level_recorded = false;
            owner.m_level_error = "Vulkan detail wind velocity recording failed";
        }
    }
    if (owner.m_object_motion_vectors_needed && owner.m_models_recorded && owner.m_level_recorded)
    {
        const auto batch = owner.m_object_velocity.geometry_batch();
        auto& transparent_motion_draws = owner.m_transparent_motion_draws;
        transparent_motion_draws.clear();
        for (size_t i = 0; i < owner.m_particle_draws.size(); ++i)
        {
            const ParticleDraw& particle = owner.m_particle_draws[i];
            if (particle.hud)
                continue;
            if (particle.visual->getType() == 8)
                transparent_motion_draws
                    .push_back({ particle.sort_distance, false, i, true, false, static_cast<VulkanParticleEffect*>(particle.visual)->priority() });
            else if (particle.visual->getType() == 9)
            {
                const auto* group = static_cast<VulkanParticleGroup*>(particle.visual);
                for (uint8_t priority = 1; priority <= 3; ++priority)
                    if (group->has_priority(priority))
                        transparent_motion_draws.push_back({ particle.sort_distance, false, i, true, false, priority });
            }
        }
        if (owner.m_current_level && !owner.m_current_level->append_transparent_details(frame.frame_index, transparent_motion_draws))
        {
            owner.m_level_recorded = false;
            owner.m_level_error = "Vulkan transparent detail motion metadata is unavailable";
        }
        sort_transparent_draws(transparent_motion_draws);
        const bool particle_history_valid = owner.m_motion.history_valid();
        for (const TransparentDrawRef& item : transparent_motion_draws)
        {
            if (item.detail)
            {
                float current[16], previous[16];
                std::copy(owner.m_scene_mvp.begin(), owner.m_scene_mvp.end(), current);
                std::copy_n(particle_history_valid ? owner.m_motion.previous_view_projection() : current, 16, previous);
                if (!owner.m_current_level->record_transparent_detail_velocity(item.index, frame, owner.m_object_velocity, current, previous,
                        owner.m_current_detail_wind, particle_history_valid ? owner.m_previous_detail_wind : owner.m_current_detail_wind))
                {
                    owner.m_level_recorded = false;
                    owner.m_level_error = "Vulkan transparent detail velocity recording failed";
                    break;
                }
                continue;
            }
            const ParticleDraw& particle = owner.m_particle_draws[item.index];
            float current_particle_mvp[16];
            std::copy(particle.mvp.begin(), particle.mvp.end(), current_particle_mvp);
            float previous_mvp[16];
            std::copy_n(particle_history_valid ? owner.m_motion.previous_view_projection() : current_particle_mvp, 16, previous_mvp);
            bool ok = true;
            if (particle.visual->getType() == 8)
            {
                auto& effect = *static_cast<VulkanParticleEffect*>(particle.visual);
                const bool gpu_handled = owner.record_gpu_particle_motion(frame, effect, particle, current_particle_mvp, previous_mvp, true);
                ok = gpu_handled ||
                    effect.record_particle_motion(frame, owner.m_object_velocity, current_particle_mvp, previous_mvp, particle_history_valid, false, false);
            }
            else
                ok = static_cast<VulkanParticleGroup*>(particle.visual)
                         ->record_particle_motion(
                             frame, owner.m_object_velocity, current_particle_mvp, previous_mvp, particle_history_valid, false, gpu_draw_active, true,
                             item.priority,
                             [&](VulkanParticleEffect& effect)
                             {
                                 return owner.record_gpu_particle_motion(frame, effect, particle, current_particle_mvp, previous_mvp, true);
                             },
                             [&](VulkanParticleEffect& root, VulkanParticleEffect& child)
                             {
                                 return owner.record_gpu_particle_motion(frame, child, particle, current_particle_mvp, previous_mvp, true, &root);
                             });
            if (!ok)
            {
                owner.m_models_recorded = false;
                owner.m_model_error = "Vulkan transparent particle object velocity recording failed";
                break;
            }
        }
    }
    owner.m_object_velocity.end(frame);
    if (!owner.m_models_recorded)
    {
        error = owner.m_model_error.empty() ? "object velocity model recording failed" : owner.m_model_error;
        return false;
    }
    if (!owner.m_level_recorded)
    {
        error = owner.m_level_error.empty() ? "object velocity level recording failed" : owner.m_level_error;
        return false;
    }
    error.clear();
    return true;
}

void VulkanGameDevice::record_readback(VkCommandBuffer command, VkImage image, VkExtent2D extent, void* user)
{
    auto& owner = *static_cast<VulkanGameDevice*>(user);
    VkBufferImageCopy region{};
    region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    region.imageSubresource.layerCount = 1;
    region.imageExtent = { extent.width, extent.height, 1 };
    rhi_commands::readback(owner.m_frame_dispatch.cmd_copy_image_to_buffer, command, image, owner.m_window.frame().format(), owner.m_screenshot_buffer.handle(),
        owner.m_screenshot_buffer.size(), region);
    VkBufferMemoryBarrier barrier{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER };
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.buffer = owner.m_screenshot_buffer.handle();
    barrier.size = VK_WHOLE_SIZE;
    rhi_commands::barriers(owner.m_frame_dispatch.cmd_pipeline_barrier, command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 0, nullptr, 1,
        &barrier, 0, nullptr);
}
} // namespace xray::render::vulkan
