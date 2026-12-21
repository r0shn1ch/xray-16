#include "xrEngine/stdafx.h"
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

#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstring>
#if defined(XR_PLATFORM_ANDROID)
#include <SDL_syswm.h>
#include <android/native_window.h>
#endif

namespace xray::render::vulkan
{
namespace
{
// Attribute CPU recording time to actual render passes in the normal device
// log. Aggregate CPU p95 also includes acquisition/fence waits.
struct PassCpuSample
{
    const char *name;
    const DeferredPass* pass{};
    uint32_t draws{};
    bool sampled{Device.dwFrame % 300 == 0};
    std::chrono::steady_clock::time_point begin{
        sampled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{}};
    std::chrono::steady_clock::time_point section_begin{begin};
    struct Section
    {
        const char* name;
        double ms;
        uint32_t draws;
    };
    std::array<Section, 8> sections;
    size_t section_count{};
    uint32_t section_draws{draws};
    void checkpoint(const char* section)
    {
        if (!sampled || section_count == sections.size())
            return;
        const auto now = std::chrono::steady_clock::now();
        const auto current_draws = pass ? pass->draw_calls() : 0;
        sections[section_count++] = {section, std::chrono::duration<double, std::milli>(now - section_begin).count(),
            current_draws - section_draws};
        section_begin = now;
        section_draws = current_draws;
    }
    ~PassCpuSample()
    {
        if (!sampled)
            return;
        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - begin).count();
        if (pass)
            Msg("[renderer-vulkan] pass.cpu frame=%u pass=%s ms=%.3f draws=%u", Device.dwFrame, name,
                ms, pass->draw_calls() - draws);
        else
            Msg("[renderer-vulkan] pass.cpu frame=%u pass=%s ms=%.3f", Device.dwFrame, name, ms);
        for (size_t i = 0; i < section_count; ++i)
        {
            const auto& section = sections[i];
            if (pass)
                Msg("[renderer-vulkan] pass.cpu frame=%u pass=%s ms=%.3f draws=%u", Device.dwFrame,
                    section.name, section.ms, section.draws);
            else
                Msg("[renderer-vulkan] pass.cpu frame=%u pass=%s ms=%.3f", Device.dwFrame,
                    section.name, section.ms);
        }
    }
};

} // namespace

bool VulkanGameDevice::gpu_particle_draw_available(const FrameRecordingContext& frame) const
{
    return gpu_particle_graphics_ && !gpu_particle_graphics_failed_ && !gpu_particle_failed_ && gpu_particles_ &&
        frame.frame_index < gpu_particle_recorded_.size() && gpu_particle_recorded_[frame.frame_index];
}

bool VulkanGameDevice::record_particle_draw(const FrameRecordingContext& frame, const ParticleDraw& draw,
    GeometryPhase phase, bool hud, int priority, ParticleForwardUpload* upload)
{
    auto* effect = draw.visual->getType() == 8 ? static_cast<VulkanParticleEffect*>(draw.visual) : nullptr;
    if (effect && !upload && record_gpu_particle_effect(frame, *effect, draw, phase))
        return true;

    float mvp[16];
    std::copy(draw.mvp.begin(), draw.mvp.end(), mvp);
    if (effect)
        return effect->record(frame, deferred_, mvp, draw.right, draw.up, hud, model_error_, phase, false, upload);

    auto& group = *static_cast<VulkanParticleGroup*>(draw.visual);
    if (upload || !gpu_particle_draw_available(frame))
        return group.record(frame, deferred_, mvp, draw.right, draw.up, hud, model_error_, phase, priority, {}, {}, upload);
    return group.record(frame, deferred_, mvp, draw.right, draw.up, hud, model_error_, phase, priority,
        [&](VulkanParticleEffect& effect) { return record_gpu_particle_effect(frame, effect, draw, phase); },
        [&](VulkanParticleEffect& root, VulkanParticleEffect& child) {
            return record_gpu_particle_effect(frame, child, draw, phase, &root);
        });
}

bool VulkanGameDevice::record_gpu_particle_effect(const FrameRecordingContext& frame, VulkanParticleEffect& effect,
    const ParticleDraw& draw, GeometryPhase phase, VulkanParticleEffect* root_effect)
{
    VulkanParticleEffect& root_visual = root_effect ? *root_effect : effect;
    if (!gpu_particle_draw_available(frame) || !root_visual.gpu_draw_compatible()) return false;
    const auto* programs = root_visual.gpu_draw_programs();
    uint32_t root{};
    if (!programs || programs->empty() || !root_visual.gpu_visible_index(root)) return false;
    uint32_t program = programs->front();
    if (root_effect)
    {
        const auto& names = gpu_particles_->programs().names();
        const auto effect_name = effect.Name();
        const char* name = effect_name.c_str();
        const auto found = std::find_if(programs->begin(), programs->end(), [&](uint32_t id) {
            return name && id < names.size() && names[id] == name;
        });
        if (found == programs->end()) return false;
        program = *found;
    }
    const auto* material = gpu_particle_materials_.get(program);
    if (!material || !material->resolved || !material->set) return false;
    if (material->distortion ? (draw.hud ? phase != GeometryPhase::Transparent && phase != GeometryPhase::Hud :
        phase != GeometryPhase::Distortion) :
        phase == GeometryPhase::Distortion || !particle_records_in_phase(draw.hud, material->screen, material->blend, phase))
        return true;
    uint32_t bucket{};
    const uint32_t variant = material->distortion ? 2u : material->screen ? 1u : 0u;
    if (!gpu_particles_->draw_bucket(frame.frame_index, root, program, material->blend, variant, draw.hud, bucket,
            root_effect != nullptr))
        return false;
    std::string fragment, error; bool gbuffer{};
    std::array<float, 64> constants{};
    const bool soften = soft_particles && !draw.hud && !material->screen && !material->distortion && material->blend != 0;
    if (!gpu_particle_materials_.fragment(program, draw.hud, fragment, gbuffer, error, soften) ||
        !gpu_particle_materials_.constants(program, Device.fTimeGlobal, &Device.mView.m[0][0], deferred_, constants, error))
        return false;
    GpuParticleDrawParams camera{};
    camera.camera_top = {draw.up.x, draw.up.y, draw.up.z, 0.f};
    camera.camera_right = {draw.right.x, draw.right.y, draw.right.z, 0.f};
    camera.camera_direction = {Device.vCameraDirection.x, Device.vCameraDirection.y, Device.vCameraDirection.z, 0.f};
    camera.eye_position = {Device.vCameraPosition.x, Device.vCameraPosition.y, Device.vCameraPosition.z, 1.f};
    camera.screen = {1.f / frame.extent.width, 1.f / frame.extent.height, 0.f, 0.f};
    camera.bucket = bucket;
    VkDescriptorSetLayout scene_layout{};
    VkDescriptorSet scene{};
    if (soften)
    {
        const auto& projection = deferred_.particle_projection();
        std::copy(projection.begin(), projection.end(), constants.begin() + 20);
    }
    if (soften || (draw.hud && material->distortion))
    {
        scene_layout = deferred_.water_scene_layout();
        scene = deferred_.water_scene_set(frame.image_index);
    }
    ParticleTarget target = ParticleTarget::Default;
    VkDescriptorBufferInfo lighting{};
    if (gbuffer && targets_.depth_only())
    {
        const bool direct = deferred_.direct_color_pass(frame);
        target = direct ? ParticleTarget::Direct : ParticleTarget::Depth;
        fragment.insert(fragment.rfind(".ps"), direct ? "_direct" : "_depth");
        if (direct)
        {
            scene_layout = deferred_.forward_environment_layout();
            scene = deferred_.forward_environment();
            lighting = {forward_buffers_[frame.image_index].handle(), 0, sizeof(ForwardLightUniform)};
        }
    }
    if (scene_layout && !scene) return false;
    if (!draw.hud && effect.gpu_water_contact())
    {
        const auto& plane = effect.gpu_water_plane();
        camera.water_origin = {plane.c.x, plane.c.y, plane.c.z, 1.f};
        camera.water_normal = {plane.k.x, plane.k.y, plane.k.z, 0.f};
    }
    deferred_.require_material(material->set);
    const auto draw_material = gbuffer ? deferred_.particle_gbuffer_set(material->set) : material->set;
    if (!draw_material)
        return false;
    // The particle pipeline changes bindings behind DeferredPass's cache.
    deferred_.invalidate_geometry_cache();
    if (!gpu_particle_graphics_->record(frame, gpu_particles_->buffers(), draw_material, fragment,
            material->distortion ? 1u : static_cast<uint32_t>(material->blend), draw.hud && !material->distortion, gbuffer,
            camera, constants.data(), draw.mvp.data(), error, scene_layout, scene, target, lighting))
    {
        Msg("! [renderer-vulkan] GPU particle graphics disabled: %s", error.c_str());
        gpu_particle_graphics_failed_ = true;
        return false;
    }
    if (!gbuffer && !draw.hud)
        frame.note_fsr_source(material->distortion ? FsrMaskSource::Distortion : FsrMaskSource::Particle);
    if (gbuffer && !draw.hud && target != ParticleTarget::Direct)
    {
        hiz_exclusions_.pending_particles.push_back({&draw, bucket});
        effect.invalidate_dynamic_occluder_history(frame.frame_index);
    }
    return true;
}

bool VulkanGameDevice::record_gpu_particle_motion(const FrameRecordingContext& frame, VulkanParticleEffect& effect,
    const ParticleDraw& draw, const float* current_mvp, const float* previous_mvp, bool transparent,
    VulkanParticleEffect* root_effect)
{
    VulkanParticleEffect& root_visual = root_effect ? *root_effect : effect;
    if (!gpu_particle_graphics_ || gpu_particle_graphics_failed_ || gpu_particle_failed_ || !gpu_particles_ ||
        frame.frame_index >= gpu_particle_recorded_.size() || !gpu_particle_recorded_[frame.frame_index] ||
        !root_visual.gpu_draw_compatible()) return false;
    const auto* programs = root_visual.gpu_draw_programs();
    uint32_t root{};
    if (!programs || programs->empty() || !root_visual.gpu_visible_index(root)) return false;
    uint32_t program = programs->front();
    const bool child = root_effect != nullptr;
    if (child)
    {
        const auto& names = gpu_particles_->programs().names();
        const auto effect_name = effect.Name();
        const char* name = effect_name.c_str();
        const auto found = std::find_if(programs->begin(), programs->end(), [&](uint32_t id) {
            return name && id < names.size() && names[id] == name;
        });
        if (found == programs->end()) return false;
        program = *found;
    }
    const auto* material = gpu_particle_materials_.get(program);
    if (!material || !material->resolved || !material->set) return false;
    const bool gpu_transparent = material->distortion || material->screen || material->blend != 0;
    if (gpu_transparent != transparent) return true;
    const uint32_t variant = material->distortion ? 2u : material->screen ? 1u : 0u;
    uint32_t bucket{};
    if (!gpu_particles_->draw_bucket(frame.frame_index, root, program, material->blend, variant, false,
            bucket, child)) return false;

    GpuParticleDrawParams camera{};
    camera.camera_top = {draw.up.x, draw.up.y, draw.up.z, 0.f};
    camera.camera_right = {draw.right.x, draw.right.y, draw.right.z, 0.f};
    camera.camera_direction = {Device.vCameraDirection.x, Device.vCameraDirection.y,
        Device.vCameraDirection.z, 0.f};
    camera.eye_position = {Device.vCameraPosition.x, Device.vCameraPosition.y, Device.vCameraPosition.z, 1.f};
    camera.screen = {1.f / frame.extent.width, 1.f / frame.extent.height, 0.f, 0.f};
    camera.bucket = bucket;
    camera.padding[0] = gpu_transparent ? 1.f : 0.f;
    if (effect.gpu_water_contact())
    {
        const auto& plane = effect.gpu_water_plane();
        camera.water_origin = {plane.c.x, plane.c.y, plane.c.z, 1.f};
        camera.water_normal = {plane.k.x, plane.k.y, plane.k.z, 0.f};
    }
    std::array<float, 64> constants{};
    std::string error;
    if (!gpu_particle_materials_.constants(program, Device.fTimeGlobal, &Device.mView.m[0][0], deferred_,
            constants, error)) return false;
    if (gpu_transparent) constants[16] = 0.01f;
    deferred_.require_material(material->set);
    object_velocity_.invalidate_bindings();
    if (!gpu_particle_graphics_->record_velocity(frame, gpu_particles_->buffers(), material->set, camera,
            constants.data(), current_mvp, previous_mvp, gpu_transparent, error))
    {
        Msg("! [renderer-vulkan] GPU particle motion vectors skipped: %s", error.c_str());
        return true;
    }
    if (!gpu_transparent && !draw.hud)
        hiz_exclusions_.cover_particle(&draw, bucket);
    return true;
}

void VulkanGameDevice::record_distortion(const FrameRecordingContext &input, void *user)
{
    auto &owner = *static_cast<VulkanGameDevice *>(user);
    auto frame = input;
    frame.fsr_mask_sources = owner.fsr3_upscaler_.mask_sources();
    auto command_batch = owner.deferred_.geometry_batch();
    std::vector<const ParticleDraw *> sorted;
    for (const auto &draw : owner.particle_draws_)
        if (!draw.hud && (draw.visual->getType() == 8
                ? static_cast<VulkanParticleEffect *>(draw.visual)->has_active_distortion()
                : static_cast<VulkanParticleGroup *>(draw.visual)->has_distortion()))
            sorted.push_back(&draw);
    std::stable_sort(sorted.begin(), sorted.end(), [](const ParticleDraw *a, const ParticleDraw *b) {
        return a->sort_distance > b->sort_distance;
    });
    for (const auto *entry : sorted)
    {
        const auto &draw = *entry;
        owner.models_recorded_ &= owner.record_particle_draw(frame, draw, GeometryPhase::Distortion, false);
    }
}

bool VulkanGameDevice::capture_ui(VkCommandBuffer command, VkImage image, uint32_t index, void *user,
    std::string& error)
{
    auto &owner = *static_cast<VulkanGameDevice *>(user);
    auto &snapshot = owner.window_.frame().presentation_render_pass() != VK_NULL_HANDLE
        ? owner.ui_snapshot_targets_ : owner.water_targets_;
    if (!snapshot.capture(command, image, index))
    {
        owner.ui_recorded_ = false;
        error = "UI image capture failed";
        return false;
    }
    error.clear();
    return true;
}

void VulkanGameDevice::record_ui_distortion(const FrameRecordingContext &frame, void *user)
{
    auto &owner = *static_cast<VulkanGameDevice *>(user);
    owner.ui_recorded_ &= owner.ui_.record(frame, owner.ui_error_, true, owner.ui_scene_sets_.at(frame.image_index));
}

void VulkanGameDevice::record_ui(const FrameRecordingContext &frame, void *user)
{
    auto &owner = *static_cast<VulkanGameDevice *>(user);
    owner.ui_recorded_ &= owner.ui_.record(
        frame, owner.ui_error_, false, VK_NULL_HANDLE,
        frame.image_index < owner.ui_depth_sets_.size() ? owner.ui_depth_sets_[frame.image_index] : VK_NULL_HANDLE);
    if (!owner.ui_recorded_)
        Msg("! [renderer-vulkan] ui.record failed image=%u frame=%u overlay=%d draws=%u reason=%s", frame.image_index,
            frame.frame_index, frame.render_pass == owner.window_.frame().overlay_render_pass() ? 1 : 0,
            owner.last_ui_draw_calls_, owner.ui_error_.c_str());
}

void VulkanGameDevice::record_spatial_fxaa(const FrameRecordingContext& frame, void* user)
{
    auto& owner = *static_cast<VulkanGameDevice*>(user);
    auto& filter = *owner.spatial_fxaa_passes_[frame.image_index];
    filter.set_source_view(frame.postprocess_input);
    filter.record(frame);
}

void VulkanGameDevice::record_postprocess(const FrameRecordingContext &frame, void *user)
{
    auto &owner = *static_cast<VulkanGameDevice *>(user);
    if (frame.render_pass == owner.window_.frame().bloom_render_pass())
    {
        auto& bright = *owner.bloom_bright_passes_[frame.image_index];
        bright.set_source_view(frame.postprocess_input);
        bright.record(frame);
    }
    else if (frame.render_pass == owner.window_.frame().bloom_upsample_render_pass())
        owner.bloom_upsample_passes_[frame.image_index][frame.mip_level]->record(frame);
    else
    {
        bool lean = false;
        if (owner.fsr3_upscaler_.active() && frame.image_index < owner.fsr3_upscale_passes_.size())
            owner.fsr3_upscale_passes_[frame.image_index]->record(frame);
        else if (owner.temporal_upscale_ && owner.temporal_.active())
            owner.temporal_upscale_passes_[frame.image_index][owner.temporal_.output_slot()]->record(frame);
        else if (owner.window_.frame().spatial_fxaa_grades_scene())
            owner.spatial_fxaa_present_passes_[frame.image_index]->record(frame);
        else if (owner.window_.frame().spatial_fxaa_active())
            lean = owner.spatial_fxaa_composite_passes_[frame.image_index]->record(frame, true);
        else
        {
            auto& pass = *owner.postprocess_passes_[frame.image_index];
            if (pass.set_source_view(frame.postprocess_input))
                pass.set_color_maps(owner.color_map_views_[0], owner.color_map_views_[1]);
            lean = pass.record(frame, true);
        }
        if (lean && Device.dwFrame % 60 == 0)
            Msg("[renderer-vulkan] composite.lean frame=%u", Device.dwFrame);
        if (owner.sun_shafts_active_ && !owner.window_.frame().spatial_fxaa_active())
            owner.sun_shaft_passes_[frame.image_index]->record(frame);
    }
}

void VulkanGameDevice::record_display_grade(const FrameRecordingContext &frame, void *user)
{
    auto &owner = *static_cast<VulkanGameDevice *>(user);
    owner.display_grade_passes_[frame.image_index]->record(frame);
}

void VulkanGameDevice::record_level_visuals(const FrameRecordingContext &frame, void *user)
{
    using SampledPass = FrameRecordingContext::SampledPass;
    frame.mark_pass(SampledPass::GBufferLevel, 0);
    auto &owner = *static_cast<VulkanGameDevice *>(user);
    PassCpuSample timing{"opaque-level", &owner.deferred_, owner.deferred_.draw_calls()};
    GeometryCommandCache::IndirectBuffer indirect{};
    const auto& physical = owner.window_.physical();
    // Both command streams execute after CPU recording. Their material pages
    // and indirect arguments may differ when a draw falls back from bindless.
    const auto slot = frame.frame_index +
        (owner.deferred_.direct_color_pass(frame) ? FrameContext::FramesInFlight : 0u);
    if (physical.features.multiDrawIndirect &&
        physical.properties.limits.maxDrawIndirectCount > 1 && frame.frame_index < FrameContext::FramesInFlight)
    {
        // The frame slot's submission has retired before this callback. Coherent
        // writes are visible to the next submission's indirect draw reads.
        auto& buffer = owner.level_indirect_buffers_[slot];
        if (!buffer.handle() && !owner.level_indirect_allocation_failed_)
        {
            constexpr VkDeviceSize capacity = 4096 * sizeof(VkDrawIndexedIndirectCommand);
            std::string error;
            if (!buffer.initialize(owner.window_.device(), capacity, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                    physical.memory, owner.buffer_upload_.buffer, error))
            {
                owner.level_indirect_allocation_failed_ = true;
                Msg("! [renderer-vulkan] opaque level indirect storage: %s", error.c_str());
            }
        }
        if (buffer.mapped_data())
            indirect = {buffer.handle(), static_cast<VkDrawIndexedIndirectCommand*>(buffer.mapped_data()),
                static_cast<size_t>(buffer.size() / sizeof(VkDrawIndexedIndirectCommand))};
    }
    DeferredPass::LevelBindlessFrame bindless{};
    if (indirect.handle && !owner.level_bindless_failed_)
    {
        std::string error;
        if (!owner.prepare_level_bindless(slot, bindless, error))
        {
            owner.level_bindless_failed_ = true;
            Msg("! [renderer-vulkan] opaque bindless level unavailable: %s", error.c_str());
        }
    }
    if (bindless.gpu_records && frame.image_index < owner.forward_buffers_.size())
        bindless.lighting = owner.deferred_.direct_level_lighting(frame, owner.forward_buffers_[frame.image_index].handle());
    const bool sample_bindless = bindless.gpu_records && vulkan_diagnostic_sample(Device.dwFrame);
    bindless.profile = sample_bindless && vulkan_detailed_diagnostics();
    DeferredPass::LevelBindlessScope materials(owner.deferred_, bindless.gpu_records ? &bindless : nullptr);
    auto command_batch = owner.deferred_.geometry_batch(indirect);
    const bool visibility_ready = frame.frame_index < owner.visibility_selection_.size() &&
        owner.visibility_selection_[frame.frame_index].ready() &&
        owner.visibility_targets_[frame.frame_index].extent.width == frame.extent.width &&
        owner.visibility_targets_[frame.frame_index].extent.height == frame.extent.height;
    float scene_mvp[16];
    std::copy(owner.scene_mvp_.begin(), owner.scene_mvp_.end(), scene_mvp);
    auto& draws = owner.forward_level_draws_;
    if (owner.deferred_.direct_color_pass(frame))
    {
        if (!owner.level_recorded_)
            return;
        if (!owner.current_level_->record_forward_color(frame, owner.deferred_, draws))
        {
            owner.level_recorded_ = false;
            owner.level_error_ = "Vulkan Forward+ level color recording failed";
            return;
        }
    }
    else
    {
        draws.entries.clear();
        draws.filtered = visibility_ready ? owner.visibility_targets_[frame.frame_index].filtered.buffer : VK_NULL_HANDLE;
        auto* capture = owner.targets_.depth_only() ? &draws : nullptr;
        const LevelSphereFrustum scene_frustum(scene_mvp);
        const auto first_draw = owner.deferred_.draw_calls();
        auto split_at = owner.deferred_.opaque_split();
        for (const auto &draw : owner.level_draws_)
        {
            if (frame.opaque_boundary && split_at && owner.deferred_.draw_calls() - first_draw >= split_at)
            {
                split_at = 0;
                owner.deferred_.invalidate_geometry_cache();
                frame.opaque_boundary();
            }
            if (draw.hud)
                continue;
            float mvp[16];
            std::copy(draw.mvp.begin(), draw.mvp.end(), mvp);
            const bool scene_static = !draw.instance && draw.mvp == owner.scene_mvp_;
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
            const LevelSphereFrustum* frustum = portal_frustum ? &*portal_frustum :
                scene_static ? &scene_frustum : nullptr;
            if (!owner.current_level_->record_visual(draw.index, frame, owner.deferred_, mvp,
                    GeometryPhase::OpaqueAndAlphaTest, draw.lod, !draw.instance, false, -1,
                    visibility_ready && scene_static ? &owner.visibility_selection_[frame.frame_index] : nullptr, frustum, capture))
            {
                owner.level_recorded_ = false;
                owner.level_error_ = "Vulkan opaque level visual " + std::to_string(draw.index) +
                                     " failed (lod=" + std::to_string(draw.lod) + ")";
                return;
            }
        }
    }
    const auto finish_begin = bindless.profile ? std::chrono::steady_clock::now() :
        std::chrono::steady_clock::time_point{};
    const uint32_t merged_draws = command_batch.finish_indirect();
    const auto upload_begin = bindless.profile ? std::chrono::steady_clock::now() :
        std::chrono::steady_clock::time_point{};
    materials.finish();
    frame.mark_pass(SampledPass::GBufferLevel, 1);
    timing.checkpoint("opaque-level-geometry");
    if (bindless.profile)
    {
        const double finish_ms = std::chrono::duration<double, std::milli>(
            upload_begin - finish_begin).count();
        const double upload_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - upload_begin).count();
        Msg("[renderer-vulkan] opaque.level-bindless frame=%u draws=%u saved-commands=%u unsupported-vertex=%u"
            " unsupported-fragment=%u missing-material=%u rebuilt-table=%d indirect=%d table-binds=%u"
            " select-ms=%.4f material-ms=%.4f state-ms=%.4f draw-ms=%.4f finish-ms=%.4f"
            " bind-ms=%.4f pipeline-ms=%.4f pipeline-binds=%u viewport-ms=%.4f vertex-ms=%.4f"
            " index-ms=%.4f auxiliary-ms=%.4f push-ms=%.4f images=%u image-capacity=%u upload-ms=%.4f upload-bytes=%u"
            " stable-records=%d record-count=%zu",
            Device.dwFrame, bindless.completed_draws + bindless.count, merged_draws,
            bindless.unsupported_vertex, bindless.unsupported_fragment, bindless.missing_material,
            int(bindless.rebuilt_texture_table), level_bindless_indirect, bindless.table_binds, bindless.selection_ms,
            bindless.material_ms, bindless.state_ms + bindless.auxiliary_ms + bindless.push_ms,
            bindless.draw_ms, finish_ms, bindless.state_ms, bindless.bindings.pipeline_ms,
            bindless.bindings.pipelines, bindless.bindings.viewport_ms, bindless.bindings.vertex_ms,
            bindless.bindings.index_ms, bindless.auxiliary_ms, bindless.push_ms,
            bindless.textures->interned_images(), bindless.textures->capacity(), upload_ms, bindless.uploaded_bytes,
            int(bindless.record_use != nullptr), bindless.uploaded_records->size());
    }
    else if (sample_bindless)
    {
        Msg("[renderer-vulkan] opaque.level-bindless frame=%u draws=%u saved-commands=%u unsupported-vertex=%u"
            " unsupported-fragment=%u missing-material=%u rebuilt-table=%d indirect=%d table-binds=%u"
            " images=%u image-capacity=%u upload-bytes=%u stable-records=%d record-count=%zu",
            Device.dwFrame, bindless.completed_draws + bindless.count, merged_draws,
            bindless.unsupported_vertex, bindless.unsupported_fragment, bindless.missing_material,
            int(bindless.rebuilt_texture_table), level_bindless_indirect, bindless.table_binds,
            bindless.textures->interned_images(), bindless.textures->capacity(), bindless.uploaded_bytes,
            int(bindless.record_use != nullptr), bindless.uploaded_records->size());
    }
    if (indirect.handle && vulkan_diagnostic_sample(Device.dwFrame))
        Msg("[renderer-vulkan] opaque.level-indirect frame=%u saved-commands=%u", Device.dwFrame, merged_draws);
    if (frame.probe_mode(PassBeginProbeMode::GBufferNoDetails))
        return;
    if (frame.opaque_boundary)
    {
        owner.deferred_.invalidate_geometry_cache();
        frame.opaque_boundary();
    }
    frame.mark_pass(SampledPass::GBufferDetails, 0);
    if (!owner.current_level_->record_details(frame, owner.deferred_, scene_mvp))
    {
        owner.level_recorded_ = false;
        owner.level_error_ = "Vulkan level detail recording failed";
    }
    frame.mark_pass(SampledPass::GBufferDetails, 1);
    timing.checkpoint("opaque-level-details");
}

void VulkanGameDevice::record_transparent(const FrameRecordingContext &input, void *user)
{
    auto &owner = *static_cast<VulkanGameDevice *>(user);
    auto frame = input;
    frame.fsr_mask_sources = owner.fsr3_upscaler_.mask_sources();
    PassCpuSample timing{"transparent", &owner.deferred_, owner.deferred_.draw_calls()};
    auto command_batch = owner.deferred_.geometry_batch();
    if (frame.image_index >= owner.forward_buffers_.size() ||
        (!owner.targets_.depth_only() && !frame.forward_points_written && !owner.forward_buffers_[frame.image_index].write(0,
            &owner.forward_lighting_, sizeof(owner.forward_lighting_), owner.model_error_)))
    {
        owner.models_recorded_ = false;
        return;
    }
    // R2 draws secondary priority ordinary geometry after combine and before
    // the sorted forward list. This pass replaces color and writes depth.
    if (owner.current_level_)
        for (const auto &level : owner.level_draws_)
        {
            if (level.hud || !owner.current_level_->has_secondary_priority(level.index))
                continue;
            float mvp[16];
            std::copy(level.mvp.begin(), level.mvp.end(), mvp);
            if (!owner.current_level_->record_visual(level.index, frame, owner.deferred_, mvp,
                                                     GeometryPhase::Transparent, level.lod, level.instance == nullptr,
                                                     true))
            {
                owner.level_recorded_ = false;
                owner.level_error_ =
                    "Vulkan secondary-priority level visual " + std::to_string(level.index) + " failed";
                return;
            }
        }
    for (auto &model : owner.model_draws_)
    {
        if (model.hud || !model.model->has_secondary_priority())
            continue;
        float mvp[16];
        owner.deferred_.set_model_hemi_negative(model.hemi_negative.data());
        std::copy(model.mvp.begin(), model.mvp.end(), mvp);
        const bool ok =
            model.skeleton
                ? model.model->record_animated(frame, owner.deferred_, mvp, *model.skeleton, owner.model_error_,
                                               GeometryPhase::SecondaryOpaque, model.lod, model.normal_rows.data())
                : model.model->record(frame, owner.deferred_, mvp, nullptr, 0, owner.model_error_,
                                      GeometryPhase::SecondaryOpaque, model.lod, nullptr, model.normal_rows.data());
        if (!ok)
        {
            owner.models_recorded_ = false;
            return;
        }
    }
    std::vector<TransparentDrawRef> draws;
    for (size_t i = 0; i < owner.level_draws_.size(); ++i)
        if (!owner.level_draws_[i].hud && owner.current_level_)
            for (uint8_t priority = 1; priority <= 3; ++priority)
                if (owner.current_level_->has_transparent_priority(owner.level_draws_[i].index, priority))
                    draws.push_back({owner.level_draws_[i].sort_distance, false, i, false, false, priority});
    for (size_t i = 0; i < owner.model_draws_.size(); ++i)
        if (!owner.model_draws_[i].hud)
            for (uint8_t priority = 1; priority <= 3; ++priority)
                if (owner.model_draws_[i].model->has_transparent_priority(priority))
                    draws.push_back({owner.model_draws_[i].sort_distance, true, i, false, false, priority});
    for (size_t i = 0; i < owner.particle_draws_.size(); ++i)
    {
        const auto &particle = owner.particle_draws_[i];
        if (particle.hud)
            continue;
        if (particle.visual->getType() == 8)
            draws.push_back({particle.sort_distance, false, i, true, false,
                             static_cast<VulkanParticleEffect *>(particle.visual)->priority()});
        else
        {
            const auto *group = static_cast<VulkanParticleGroup *>(particle.visual);
            for (uint8_t priority = 1; priority <= 3; ++priority)
                if (group->has_priority(priority))
                    draws.push_back({particle.sort_distance, false, i, true, false, priority});
        }
    }
    if (owner.current_level_)
    {
        if (!owner.current_level_->append_transparent_details(frame.frame_index, draws))
        {
            owner.level_recorded_ = false;
            owner.level_error_ = "Vulkan transparent level detail preparation failed";
            return;
        }
    }
    sort_transparent_draws(draws);
    ParticleForwardUpload* particle_upload = nullptr;
    if (!owner.object_motion_vectors_needed_ && !owner.gpu_particle_draw_available(frame) &&
        frame.frame_index < owner.particle_forward_uploads_.size())
    {
        particle_upload = &owner.particle_forward_uploads_[frame.frame_index];
        particle_upload->begin();
        for (const auto& draw : draws)
        {
            if (!draw.particle)
                continue;
            if (!owner.record_particle_draw(frame, owner.particle_draws_[draw.index], GeometryPhase::Transparent,
                    false, draw.priority, particle_upload))
            {
                owner.models_recorded_ = false;
                return;
            }
            particle_upload->finish_draw();
        }
        if (!particle_upload->finish_upload(owner.window_.device(), owner.window_.physical().memory,
                owner.buffer_upload_.buffer, owner.model_error_))
        {
            owner.models_recorded_ = false;
            return;
        }
    }
    size_t particle_draw = 0;
    for (const TransparentDrawRef &draw : draws)
    {
        float mvp[16];
        if (draw.detail)
        {
            std::copy(owner.scene_mvp_.begin(), owner.scene_mvp_.end(), mvp);
            if (!owner.current_level_->record_transparent_detail(draw.index, frame, owner.deferred_, mvp))
            {
                owner.level_recorded_ = false;
                owner.level_error_ = "Vulkan transparent level detail recording failed";
                return;
            }
        }
        else if (draw.particle)
        {
            using SampledPass = FrameRecordingContext::SampledPass;
            auto &particle = owner.particle_draws_[draw.index];
            frame.mark_checkpoint(SampledPass::TransparentParticles, 0);
            const bool recorded = particle_upload ? particle_upload->record(frame, owner.deferred_, particle_draw++) :
                owner.record_particle_draw(frame, particle, GeometryPhase::Transparent, false, draw.priority);
            frame.mark_checkpoint(SampledPass::TransparentParticles, 1);
            if (!recorded)
            {
                owner.models_recorded_ = false;
                return;
            }
        }
        else if (draw.model)
        {
            ModelDraw &model = owner.model_draws_[draw.index];
            owner.deferred_.set_model_hemi_negative(model.hemi_negative.data());
            std::copy(model.mvp.begin(), model.mvp.end(), mvp);
            if (model.skeleton ? !model.model->record_animated(frame, owner.deferred_, mvp, *model.skeleton,
                                                               owner.model_error_, GeometryPhase::Transparent,
                                                               model.lod, model.normal_rows.data(), draw.priority,
                                                               model.opacity)
                               : !model.model->record(frame, owner.deferred_, mvp, nullptr, 0, owner.model_error_,
                                                      GeometryPhase::Transparent, model.lod, nullptr,
                                                      model.normal_rows.data(), draw.priority, model.opacity))
            {
                owner.models_recorded_ = false;
                return;
            }
        }
        else
        {
            const LevelDraw &level = owner.level_draws_[draw.index];
            std::copy(level.mvp.begin(), level.mvp.end(), mvp);
            if (!owner.current_level_->record_visual(level.index, frame, owner.deferred_, mvp,
                                                     GeometryPhase::Transparent, level.lod, level.instance == nullptr,
                                                     false, draw.priority))
            {
                owner.level_recorded_ = false;
                owner.level_error_ = "Vulkan transparent level visual " + std::to_string(level.index) +
                                     " failed (lod=" + std::to_string(level.lod) + ")";
                return;
            }
        }
    }
    if (owner.smoke_compute_ && owner.smoke_noise_ && !owner.smoke_failed_ &&
        frame.frame_index < owner.smoke_recorded_.size() && owner.smoke_recorded_[frame.frame_index])
    {
        std::string error;
        if (!owner.smoke_draw_)
        {
            auto pass = std::make_unique<SmokeTrailDrawPass>();
            const auto& physical = owner.window_.physical();
            if (pass->initialize(owner.window_.device(), owner.window_.device_proc(), physical.properties.limits,
                    physical.memory, owner.buffer_upload_.buffer, frame.render_pass, owner.deferred_.scene_dispatch(),
                    FrameContext::FramesInFlight, read_engine_shader, error, false,
                    owner.targets_.samples()))
                owner.smoke_draw_ = std::move(pass);
        }
        owner.deferred_.invalidate_geometry_cache();
        if (!owner.smoke_draw_ || !owner.smoke_draw_->record(frame, *owner.smoke_compute_, owner.smoke_noise_->view(),
                owner.smoke_noise_->sampler(), owner.smoke_frames_[frame.frame_index].draw, owner.scene_mvp_.data(), error))
        {
            owner.smoke_failed_ = true;
            Msg("! [renderer-vulkan] smoke trail drawing disabled: %s", error.c_str());
        }
    }
    if (owner.trail_enabled_ && !owner.trail_failed_ && owner.trail_texture_)
    {
        owner.trail_manager_.advance(Device.dwFrame, Device.fTimeDelta);
        auto groups = owner.trail_manager_.groups();
        if (!groups.empty())
        {
            std::string error;
            if (!owner.trail_draw_)
            {
                auto pass = std::make_unique<SmokeTrailDrawPass>();
                const auto& physical = owner.window_.physical();
                if (pass->initialize(owner.window_.device(), owner.window_.device_proc(), physical.properties.limits,
                        physical.memory, owner.buffer_upload_.buffer, frame.render_pass, owner.deferred_.scene_dispatch(),
                        FrameContext::FramesInFlight, read_engine_shader, error, true,
                        owner.targets_.samples()))
                    owner.trail_draw_ = std::move(pass);
            }
            SmokeTrailDrawParams params{};
            params.subdivisions = 12; params.texcoord_factor = 1.f; params.smoothing = 1;
            params.edge_policy = 1; params.tail_fade = 1; params.use_gpu_state = 0;
            params.camera_x = Device.vCameraPosition.x; params.camera_y = Device.vCameraPosition.y;
            params.camera_z = Device.vCameraPosition.z; params.camera_facing = 1;
            owner.deferred_.invalidate_geometry_cache();
            if (!owner.trail_draw_ || !owner.trail_draw_->record_trail(frame, groups, params, owner.scene_mvp_.data(),
                    owner.trail_texture_, owner.textures_.sampler(), error))
            {
                owner.trail_failed_ = true;
                Msg("! [renderer-vulkan] projectile trails disabled: %s", error.c_str());
            }
        }
    }
    for (VulkanThunderboltRender *bolt : owner.thunderbolt_draws_)
        if (bolt && !bolt->record(frame, owner.model_error_))
        {
            owner.models_recorded_ = false;
            return;
        }
    // World-space IUIRender effects belong before the HUD clears depth and
    // paints the weapon. Overlay UI is recorded separately after the HUD.
    owner.ui_recorded_ &= owner.ui_.record(
        frame, owner.ui_error_, false, VK_NULL_HANDLE,
        frame.image_index < owner.ui_depth_sets_.size() ? owner.ui_depth_sets_[frame.image_index] : VK_NULL_HANDLE,
        true);
}

void VulkanGameDevice::record_rain(const FrameRecordingContext &frame, void *user)
{
    auto &owner = *static_cast<VulkanGameDevice *>(user);
    auto command_batch = owner.deferred_.geometry_batch();
    owner.record_fog_volumes(frame);
    for (VulkanRainRender *rain : owner.rain_draws_)
        if (rain && !rain->record(frame, owner.model_error_))
        {
            owner.models_recorded_ = false;
            return;
        }
}

void VulkanGameDevice::prepare_light_grid(const FrameRecordingContext &frame, void *user)
{
    auto &owner = *static_cast<VulkanGameDevice *>(user);
    const auto& lights = owner.forward_lighting_;
    if (owner.targets_.depth_only())
    {
        const auto image = frame.image_index;
        owner.light_grid_.discard_frame(image);
        const VkDescriptorImageInfo sun{owner.sun_shadows_.sampler(), owner.sun_shadows_.view(image),
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
        const VkDescriptorImageInfo depth{owner.targets_.sampler(), owner.targets_.sampled_depth_view(image),
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        if (image >= owner.forward_buffers_.size() || image >= owner.forward_extra_buffers_.size())
        {
            owner.local_lights_recorded_ = false;
            return;
        }
        // A valid descriptor is required even if no overflow block is accessed.
        VkDescriptorBufferInfo extra{owner.forward_buffers_[image].handle(), 0, sizeof(lights)};
        if (!owner.forward_extra_.empty())
        {
            auto& buffer = owner.forward_extra_buffers_[image];
            const auto& physical = owner.window_.physical();
            const VkDeviceSize size = owner.forward_extra_.size() * sizeof(ForwardLightBlock);
            if (size > physical.properties.limits.maxStorageBufferRange ||
                (buffer.size() < size && !buffer.initialize(owner.window_.device(), size,
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, physical.memory, owner.buffer_upload_.buffer, owner.model_error_)) ||
                !buffer.write(0, owner.forward_extra_.data(), size, owner.model_error_))
            {
                Msg("! [renderer-vulkan] Forward+ light buffer upload failed: %s", owner.model_error_.c_str());
                owner.local_lights_recorded_ = false;
                return;
            }
            extra = {buffer.handle(), 0, buffer.size()};
        }
        static_assert(LocalShadowSlots == XRAY_VK_FORWARD_SHADOW_SLOTS && LocalShadowFaces == 6);
        if (lights.receiver_effects & XRAY_VK_FORWARD_LOCAL_SHADOW)
        {
            ForwardShadowUniform shadows;
            size_t used = 0;
            for (const auto& local : owner.local_uniforms_)
            {
                if (local.shadow_params[2] <= .5f) continue;
                const auto index = uint32_t(local.shadow_params[0]) / LocalShadowFaces;
                if (index >= LocalShadowSlots) continue;
                auto& slot = shadows.slots[index];
                if (!owner.local_shadows_.light_tiles(local, slot.tiles, owner.frame_.dynamic_shadow_faces()))
                    continue;
                std::memcpy(slot.matrices, local.shadow_matrices, sizeof(slot.matrices));
                std::memcpy(slot.parameters, local.shadow_params, sizeof(slot.parameters));
                used = std::max(used, (index + 1) * sizeof(slot));
            }
            if (!used || !owner.forward_buffers_[image].write(ForwardShadowOffset, &shadows, used, owner.model_error_))
            {
                owner.local_lights_recorded_ = false;
                return;
            }
        }
        const VkDescriptorImageInfo dynamic_atlas{owner.local_shadows_.sampler(), owner.local_shadows_.view(image),
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
        const VkDescriptorImageInfo static_atlas{owner.local_shadows_.sampler(), owner.local_shadows_.cache_view(),
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
        const VkDescriptorBufferInfo shadows{owner.forward_buffers_[image].handle(), ForwardShadowOffset,
            sizeof(ForwardShadowUniform)};
        const VkDescriptorImageInfo projection = owner.forward_projection_view_ ?
            VkDescriptorImageInfo{owner.textures_.sampler(), owner.forward_projection_view_, VK_IMAGE_LAYOUT_GENERAL} :
            static_atlas;
        const VkDescriptorImageInfo visibility = owner.forward_visibility_view_ ?
            VkDescriptorImageInfo{owner.targets_.sampler(), owner.forward_visibility_view_,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL} : depth;
        const VkDescriptorImageInfo indirect = owner.forward_indirect_view_ ?
            VkDescriptorImageInfo{owner.targets_.sampler(), owner.forward_indirect_view_,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL} : depth;
        owner.forward_lighting_.rain_offset[2] = owner.forward_indirect_view_ ? rtgi_strength : 0.f;
        owner.forward_lighting_.rain_offset[3] = owner.forward_visibility_view_ ? 1.f : 0.f;
        if (!owner.deferred_.prepare_direct_weather(frame, owner.rain_shadows_.view(image),
                owner.rain_shadows_.sampler(), sun, depth, extra, dynamic_atlas, static_atlas, shadows, projection, visibility, indirect) ||
            !owner.forward_buffers_[image].write(0, &lights, sizeof(lights), owner.model_error_))
            owner.local_lights_recorded_ = false;
        return;
    }
    const uint64_t mask = lights.opaque_mask();
    const bool tiled = mask && (mask & (mask - 1));
    if (owner.deferred_.enable_forward_points(tiled && owner.weather_set_ &&
            !frame.pass_begin_probe &&
            frame.image_index < owner.forward_buffers_.size()))
    {
        if (owner.forward_buffers_[frame.image_index].write(0, &lights, sizeof(lights), owner.model_error_))
        {
            owner.light_grid_.discard_frame(frame.image_index);
            return;
        }
        owner.deferred_.enable_forward_points(false);
    }
    if (!use_light_grid || owner.targets_.samples() != VK_SAMPLE_COUNT_1_BIT)
    {
        owner.light_grid_.discard_frame(frame.image_index);
        return;
    }
    LightGridDepth depth{};
    const auto& projection = Device.mProject;
    if (projection._34 == 1.f && projection._44 == 0.f && projection._33 > 1.f && projection._43 < 0.f)
    {
        const auto& eye = Device.vCameraPosition;
        const auto& forward = Device.vCameraDirection;
        depth = LightGridDepth::make({eye.x, eye.y, eye.z}, {forward.x, forward.y, forward.z},
            -projection._43 / projection._33, -projection._43 / (projection._33 - 1.f));
    }
    if (!owner.light_grid_.prepare(frame, owner.local_uniforms_, owner.local_scissors_, owner.model_error_,
            vulkan_detailed_diagnostics() && vulkan_diagnostic_sample(Device.dwFrame), depth,
            owner.window_.physical().properties.limits.maxStorageBufferRange))
    {
        owner.light_grid_.discard_frame(frame.image_index);
        if (Device.dwFrame % 300 == 0)
            Msg("! [renderer-vulkan] light grid frame fallback: %s", owner.model_error_.c_str());
    }
}

void VulkanGameDevice::record_local_lights(const FrameRecordingContext &frame,
    const LocalShadowTargets::FaceMasks& dynamic_faces, void *user)
{
    auto &owner = *static_cast<VulkanGameDevice *>(user);
    const bool direct = owner.targets_.depth_only();
    if (direct && std::none_of(owner.local_uniforms_.begin(), owner.local_uniforms_.end(),
            [](const auto& light) { return light.volumetric(); }))
        return;
    PassCpuSample timing{"local-lights", &owner.deferred_, owner.deferred_.draw_calls()};
    if (frame.image_index >= owner.local_sets_.size())
    {
        owner.local_lights_recorded_ = false;
        return;
    }
    if (owner.local_bound_projections_.size() != owner.local_sets_.size())
        owner.local_bound_projections_.resize(owner.local_sets_.size());
    const bool use_grid_for_frame = !direct && use_light_grid && owner.targets_.samples() == VK_SAMPLE_COUNT_1_BIT;
    if (!owner.local_lights_recorded_)
        return;
    if (use_grid_for_frame && owner.light_grid_.count(frame.image_index))
    {
        constexpr auto sampled_pass = FrameRecordingContext::SampledPass::LightGridShade;
        frame.mark_pass(sampled_pass, 0);
        if (!owner.light_grid_.record(frame, owner.targets_.lighting_set(frame.image_index)))
        {
            owner.local_lights_recorded_ = false;
            return;
        }
        frame.mark_pass(sampled_pass, 1);
        owner.deferred_.account_light_grid_draw();
    }
    if (Device.dwFrame % 300 == 0)
        Msg("[renderer-vulkan] light.grid frame=%u point-lights=%u total=%zu", Device.dwFrame,
            owner.light_grid_.count(frame.image_index), owner.local_uniforms_.size());
    // Only the recorded lighting pipeline determines which sources still
    // need per-light uniforms. A failed tiled setup must retain every light.
    if (!direct && frame.forward_points_written && owner.forward_lighting_.covers_opaque(owner.local_uniforms_.size()))
        return;
    if (!owner.local_shadows_.reserve_lights(frame.image_index, owner.local_uniforms_.size(), owner.model_error_))
    {
        Msg("! [renderer-vulkan] local light storage: %s", owner.model_error_.c_str());
        owner.local_lights_recorded_ = false;
        return;
    }
    auto &sets = owner.local_sets_[frame.image_index];
    auto &projections = owner.local_bound_projections_[frame.image_index];
    owner.local_descriptor_buffers_.resize(owner.local_sets_.size());
    auto &descriptor_buffer = owner.local_descriptor_buffers_[frame.image_index];
    const auto uniform_buffer = owner.local_shadows_.uniform(frame.image_index);
    if (descriptor_buffer != uniform_buffer)
    {
        for (auto &set : sets)
            owner.deferred_.release_gbuffer(set);
        sets.clear();
        projections.clear();
        descriptor_buffer = uniform_buffer;
    }
    if (sets.size() < owner.local_uniforms_.size())
        sets.resize(owner.local_uniforms_.size());
    projections.resize(sets.size());
    constexpr auto sampled_pass = FrameRecordingContext::SampledPass::IndividualLights;
    frame.mark_pass(sampled_pass, 0);
    for (uint32_t i = 0; i < owner.local_uniforms_.size(); ++i)
    {
        if (direct && !owner.local_uniforms_[i].volumetric())
            continue;
        if (!direct && frame.forward_points_written && i < ForwardLightCapacity &&
            (owner.forward_lighting_.opaque_points[i / 32] & (1u << (i % 32))))
            continue;
        if (use_grid_for_frame && owner.light_grid_.contains(frame.image_index, i))
            continue;
        if (!owner.local_shadows_.write_light(frame.image_index, i, owner.local_uniforms_[i],
                dynamic_faces, owner.model_error_))
        {
            Msg("! [renderer-vulkan] local light uniform write failed: %s", owner.model_error_.c_str());
            owner.local_lights_recorded_ = false;
            return;
        }
        VkDescriptorSet &set = owner.local_sets_[frame.image_index][i];
        auto &bound = owner.local_bound_projections_[frame.image_index][i];
        if (!set)
            bound = VK_NULL_HANDLE;
        if (!set && !owner.deferred_.local_light_set(
                        owner.local_shadows_.view(frame.image_index), owner.local_shadows_.cache_view(),
                        owner.local_shadows_.sampler(),
                        owner.local_shadows_.uniform(frame.image_index),
                        VkDeviceSize(i) * owner.local_shadows_.uniform_stride(), sizeof(LocalLightUniform), set,
                        owner.model_error_, owner.local_projection_views_[i]))
        {
            owner.local_lights_recorded_ = false;
            return;
        }
        if (bound != owner.local_projection_views_[i])
        {
            owner.deferred_.update_light_projection(set, owner.local_projection_views_[i], owner.textures_.sampler());
            bound = owner.local_projection_views_[i];
        }
        VkRect2D scissor = owner.local_scissors_[i];
        if (owner.local_uniforms_[i].debug_mode[0] == 1.f)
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
        if (!owner.deferred_.record_local_light(frame,
                direct ? VK_NULL_HANDLE : owner.targets_.multisampled_lighting_set(frame.image_index),
                set, scissor, direct ? owner.forward_lighting_.fog_plane : nullptr))
        {
            owner.local_lights_recorded_ = false;
            return;
        }
    }
    frame.mark_pass(sampled_pass, 1);
}

void VulkanGameDevice::record_hud_depth(const FrameRecordingContext& frame, void* user)
{
    auto& owner = *static_cast<VulkanGameDevice*>(user);
    if (!owner.hud_projection_) return;
    auto& depth = owner.hud_depth_;
    FrameRecordingContext shadow;
    std::string issue;
    if (!depth.begin(frame, depth.region(frame.image_index, std::nullopt), shadow, issue)) return;
    shadow.viewport_offset = {};
    Fmatrix light;
    std::memcpy(&light, owner.hud_projection_->world_to_light.data(), sizeof(light));
    size_t previous = SIZE_MAX;
    bool complete = true;
    {
        const auto batch = owner.deferred_.geometry_batch();
        for (const auto& receiver : owner.hud_draws_.receivers)
        {
            if (receiver.model == previous) continue;
            previous = receiver.model;
            auto& draw = owner.model_draws_[receiver.model];
            Fmatrix world, combined;
            std::memcpy(&world, draw.world.data(), sizeof(world));
            combined.mul(light, world);
            float matrix[16];
            std::memcpy(matrix, &combined, sizeof(matrix));
            if (!draw.model->record_shadow(shadow, owner.deferred_, matrix, draw.skeleton,
                    issue, draw.lod, true))
            {
                complete = false;
                break;
            }
        }
    }
    depth.end(shadow, true);
    owner.hud_depth_ready_ = complete;
}

void VulkanGameDevice::record_hud(const FrameRecordingContext &frame, void *user)
{
    auto &owner = *static_cast<VulkanGameDevice *>(user);
    for (const auto& draw : owner.hud_draws_.draws)
    {
        float mvp[16];
        if (draw.kind == HudDrawList::Kind::Particle)
        {
            auto &particle = owner.particle_draws_[draw.index];
            if (!owner.record_particle_draw(frame, particle, GeometryPhase::Transparent, true))
            {
                owner.models_recorded_ = false;
                return;
            }
        }
        else if (draw.kind == HudDrawList::Kind::Model)
        {
            ModelDraw &model = owner.model_draws_[draw.index];
            const bool receive = owner.hud_depth_ready_ && owner.hud_projection_ &&
                model.first_person_geometry && model.opacity > 0.f;
            owner.deferred_.set_hud_receiver(receive ? owner.hud_projection_->clip_to_light.data() : nullptr);
            owner.deferred_.set_model_hemi_negative(model.hemi_negative.data());
            std::copy(model.mvp.begin(), model.mvp.end(), mvp);
            const bool recorded =
                model.skeleton
                    ? model.model->record_animated(frame, owner.deferred_, mvp, *model.skeleton, owner.model_error_,
                                                   GeometryPhase::Hud, model.lod, model.normal_rows.data())
                    : model.model->record(frame, owner.deferred_, mvp, nullptr, 0, owner.model_error_,
                                          GeometryPhase::Hud, model.lod, nullptr, model.normal_rows.data());
            owner.deferred_.set_hud_receiver(nullptr);
            if (!recorded)
            {
                owner.models_recorded_ = false;
                return;
            }
        }
        else
        {
            const LevelDraw &level = owner.level_draws_[draw.index];
            std::copy(level.mvp.begin(), level.mvp.end(), mvp);
            if (!owner.current_level_->record_hud_visual(level.index, frame, owner.deferred_, mvp, level.lod))
            {
                owner.level_recorded_ = false;
                owner.level_error_ = "Vulkan HUD level visual " + std::to_string(level.index) +
                                     " failed (lod=" + std::to_string(level.lod) + ")";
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
    bounds.R = sphere.R * std::sqrt(std::max({transform.i.square_magnitude() + ij + ik,
        transform.j.square_magnitude() + ij + jk, transform.k.square_magnitude() + ik + jk}));
    return bounds;
}

void VulkanGameDevice::prepare_hud_shadow_projection()
{
    if (light_snapshots_.empty()) return;
    Fsphere combined{};
    size_t count = 0;
    size_t previous = SIZE_MAX;
    for (const auto& receiver : hud_draws_.receivers)
    {
        if (previous == receiver.model) continue;
        previous = receiver.model;
        const auto& draw = model_draws_[receiver.model];
        hud_history_.observe(count++, {draw.model, draw.instance, draw.skeleton});
        const auto bounds = draw.shadow_bounds();
        if (!(bounds.R > 0.f) || !std::isfinite(bounds.R)) return;
        if (combined.R == 0.f)
        {
            combined = bounds;
            continue;
        }
        Fvector delta;
        delta.sub(bounds.P, combined.P);
        const float distance = delta.magnitude();
        if (distance + bounds.R <= combined.R) continue;
        if (distance + combined.R <= bounds.R)
            combined = bounds;
        else
        {
            const float radius = .5f * (combined.R + bounds.R + distance);
            combined.P.mad(delta, (radius - combined.R) / distance);
            combined.R = radius;
        }
    }
    hud_history_.finish(count);
    const auto& camera = model_draws_[hud_draws_.receivers.front().model];
    for (const auto& light : light_snapshots_)
    {
        HudShadowProjection candidate;
        if (candidate.fit(light, {combined.P.x, combined.P.y, combined.P.z}, combined.R,
                hud_history_.source == light.id ? &hud_history_.up : nullptr) &&
            (!hud_projection_ || candidate.preferred_to(*hud_projection_, hud_history_.source)) &&
            candidate.map_camera(camera.mvp, camera.world))
            hud_projection_ = candidate;
    }
}

void VulkanGameDevice::prepare_shadow_caster_bounds()
{
    if (shadow_caster_bounds_.size() == shadow_model_draws_.size())
        return;
    // Skinning bounds and transforms are the same in every shadow view of
    // this frame, including the test for an empty dynamic atlas tile.
    shadow_caster_bounds_.clear();
    shadow_caster_bounds_.reserve(shadow_model_draws_.size());
    for (const auto& draw : shadow_model_draws_)
        shadow_caster_bounds_.push_back(draw.shadow_bounds());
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
    for (size_t i = 0; i < owner.shadow_model_draws_.size(); ++i)
    {
        const auto& sphere = owner.shadow_caster_bounds_[i];
        if (!owner.shadow_model_draws_[i].hud && frustum.visible(sphere.P.x, sphere.P.y, sphere.P.z, sphere.R))
            return true;
    }
    return false;
}

void VulkanGameDevice::record_shadow_models(const FrameRecordingContext &frame, const float (&vp)[16],
                                            const SunShadowReceivers* receivers, void *user)
{
    auto &owner = *static_cast<VulkanGameDevice *>(user);
    const auto command_batch = owner.deferred_.geometry_batch();
    PassCpuSample timing{owner.deferred_.is_sun_shadow_pass(frame.render_pass) ? "sun-shadow-models" :
        receivers ? "rain-shadow-models" : "shadow-models", &owner.deferred_,
        owner.deferred_.draw_calls()};
    Fmatrix light;
    std::memcpy(&light, vp, sizeof(light));
    const auto opening = frame.geometry_clip_bounds();
    const LevelSphereFrustum frustum(vp, opening ? &*opening : nullptr);
    owner.prepare_shadow_caster_bounds();
    const float shadow_scale = orthographic_shadow_scale(vp, frame.extent.width, frame.extent.height);
    for (size_t i = 0; i < owner.shadow_model_draws_.size(); ++i)
    {
        auto& draw = owner.shadow_model_draws_[i];
        const auto& sphere = owner.shadow_caster_bounds_[i];
        if (draw.hud || !frustum.visible(sphere.P.x, sphere.P.y, sphere.P.z, sphere.R) ||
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
        if (!draw.model->record_shadow(frame, owner.deferred_, transform, draw.skeleton, owner.model_error_,
                lod))
        {
            owner.models_recorded_ = false;
            return;
        }
    }
}

bool VulkanGameDevice::record_vsm_shadow_models(const FrameRecordingContext &frame, const float *vp,
                                                const VsmPageJob &, void *user, std::string &error)
{
    if (!user || !vp)
    {
        error = "VSM model page needs a device and a light projection";
        return false;
    }
    auto &owner = *static_cast<VulkanGameDevice *>(user);
    if (!owner.models_recorded_)
    {
        error = owner.model_error_;
        return false;
    }
    float matrix[16];
    std::copy_n(vp, 16, matrix);
    record_shadow_models(frame, matrix, nullptr, user);
    if (!owner.models_recorded_)
    {
        error = owner.model_error_;
        return false;
    }
    error.clear();
    return true;
}

void VulkanGameDevice::record_models(const FrameRecordingContext &frame, void *user)
{
    auto &owner = *static_cast<VulkanGameDevice *>(user);
    PassCpuSample timing{"opaque-models", &owner.deferred_, owner.deferred_.draw_calls()};
    auto command_batch = owner.deferred_.geometry_batch();
    const uint64_t prior_lod_savings = owner.deferred_.skinned_lod_saved_triangles();
    auto* draws = owner.targets_.depth_only() ? &owner.forward_model_draws_ : nullptr;
    const bool replay = owner.deferred_.direct_color_pass(frame);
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
    for (auto &draw : owner.model_draws_)
    {
        if (draw.hud)
            continue;
        if (draws && replay)
        {
            if (model >= draws->ends.size())
            {
                owner.model_error_ = "Missing Forward+ model depth selection";
                owner.models_recorded_ = false;
                return;
            }
            draws->begin = draws->end;
            draws->end = draws->ends[model++];
            if (draws->begin == draws->end)
                continue;
        }
        owner.deferred_.set_model_hemi_negative(draw.hemi_negative.data());
        float mvp[16];
        std::copy(draw.mvp.begin(), draw.mvp.end(), mvp);
        if (draw.skeleton
                ? !draw.model->record_animated(frame, owner.deferred_, mvp, *draw.skeleton, owner.model_error_,
                                               GeometryPhase::OpaqueAndAlphaTest, draw.lod, draw.normal_rows.data(),
                                               -1, 1.f, draws)
                : !draw.model->record(frame, owner.deferred_, mvp, nullptr, 0, owner.model_error_,
                                      GeometryPhase::OpaqueAndAlphaTest, draw.lod, nullptr, draw.normal_rows.data(),
                                      -1, 1.f, draws))
        {
            owner.models_recorded_ = false;
            return;
        }
        if (draws && !replay)
            draws->ends.push_back(draws->parts.size());
    }
    const uint64_t lod_savings = owner.deferred_.skinned_lod_saved_triangles() - prior_lod_savings;
    if (lod_savings && vulkan_diagnostic_sample(Device.dwFrame))
        Msg("[renderer-vulkan] model.skinned-lod.draw frame=%u saved-triangles=%llu",
            Device.dwFrame, static_cast<unsigned long long>(lod_savings));
    // R2's PARTICLE SET is a cutout G-buffer draw. Particle groups can mix
    // this mode with forward effects; each child filters itself by phase.
    for (auto &particle : owner.particle_draws_)
    {
        if (particle.hud)
            continue;
        if (!owner.record_particle_draw(frame, particle, GeometryPhase::OpaqueAndAlphaTest, false))
        {
            owner.models_recorded_ = false;
            return;
        }
    }
}

bool VulkanGameDevice::record_object_velocity(const FrameRecordingContext &frame, void *user,
    std::string& error)
{
    auto &owner = *static_cast<VulkanGameDevice *>(user);
    PassCpuSample timing{"object-velocity"};
    const bool gpu_draw_active = owner.gpu_particle_graphics_ && !owner.gpu_particle_graphics_failed_ &&
        !owner.gpu_particle_failed_ && frame.frame_index < owner.gpu_particle_recorded_.size() &&
        owner.gpu_particle_recorded_[frame.frame_index];
    if (!owner.object_velocity_.begin(frame))
    {
        owner.models_recorded_ = false;
        owner.model_error_ = "object velocity render pass could not begin";
        error = owner.model_error_;
        return false;
    }
    timing.checkpoint("velocity-begin");
    // Forward particles and transparent details only need velocity when a
    // temporal effect consumes it. Hi-Z reads depth copied before forward draws.
    if (owner.object_motion_vectors_needed_ && frame.frame_index < owner.particle_forward_uploads_.size())
    {
        auto& upload = owner.particle_forward_uploads_[frame.frame_index];
        upload.begin();
        for (const ParticleDraw& draw : owner.particle_draws_)
        {
            if (draw.hud) continue;
            float particle_mvp[16];
            std::copy(draw.mvp.begin(), draw.mvp.end(), particle_mvp);
            bool ok = false;
            if (draw.visual->getType() == 8)
                ok = static_cast<VulkanParticleEffect *>(draw.visual)->prepare_motion_geometry(frame, owner.deferred_,
                    particle_mvp, draw.right, draw.up, false, gpu_draw_active, owner.model_error_, &upload);
            else if (draw.visual->getType() == 9)
                ok = static_cast<VulkanParticleGroup *>(draw.visual)->prepare_motion_geometry(frame, owner.deferred_,
                    particle_mvp, draw.right, draw.up, false, gpu_draw_active, owner.model_error_, &upload);
            if (!ok)
            {
                owner.models_recorded_ = false;
                owner.model_error_ = "Vulkan transparent particle motion geometry preparation failed";
                break;
            }
        }
        if (owner.models_recorded_ && !upload.finish_upload(owner.window_.device(), owner.window_.physical().memory,
                owner.buffer_upload_.buffer, owner.model_error_))
            owner.models_recorded_ = false;
    }
    timing.checkpoint("velocity-particle-prepare");
    {
        const auto batch = owner.object_velocity_.geometry_batch();
        for (const ModelDraw& draw : owner.model_draws_)
        {
            if (draw.hud)
                continue;
            const bool previous_valid = owner.motion_.history_valid() && draw.has_previous_mvp;
            const float* previous_mvp = previous_valid ? draw.previous_mvp.data() : draw.mvp.data();
            if (!draw.model->record_object_velocity(frame, owner.object_velocity_, draw.mvp.data(),
                    previous_mvp, draw.skeleton, draw.lod, owner.model_error_, previous_valid))
            {
                owner.models_recorded_ = false;
                break;
            }
        }
    }
    timing.checkpoint("velocity-models");
    if (owner.models_recorded_ && owner.scene_visibility_ && owner.current_level_)
    {
        auto geometry = owner.object_velocity_.geometry_batch();
        float scene_mvp[16];
        std::copy(owner.scene_mvp_.begin(), owner.scene_mvp_.end(), scene_mvp);
        const LevelSphereFrustum scene_frustum(scene_mvp);
        for (const LevelDraw& draw : owner.level_draws_)
        {
            if (draw.hud)
                continue;
            float current[16], previous[16];
            std::copy(draw.mvp.begin(), draw.mvp.end(), current);
            const bool previous_valid = owner.motion_.history_valid() && draw.has_previous_mvp;
            const bool scene_static = !draw.instance && draw.mvp == owner.scene_mvp_;
            std::copy(previous_valid ? draw.previous_mvp.begin() : draw.mvp.begin(),
                previous_valid ? draw.previous_mvp.end() : draw.mvp.end(), previous);
            if (!owner.current_level_->record_object_velocity_visual(draw.index, frame,
                    owner.object_velocity_, current, previous, draw.lod, draw.instance != nullptr,
                    scene_static ? &scene_frustum : nullptr))
            {
                owner.level_recorded_ = false;
                owner.level_error_ = "Vulkan level visual object velocity failed (index=" +
                    std::to_string(draw.index) + ")";
                break;
            }
        }
    }
    timing.checkpoint("velocity-level");
    if (owner.models_recorded_)
    {
        const bool particle_history_valid = owner.motion_.history_valid();
        for (const ParticleDraw& draw : owner.particle_draws_)
        {
            if (draw.hud) continue;
            float particle_mvp[16];
            std::copy(draw.mvp.begin(), draw.mvp.end(), particle_mvp);
            float previous_particle_mvp[16];
            std::copy_n(particle_history_valid ? owner.motion_.previous_view_projection() : particle_mvp,
                16, previous_particle_mvp);
            bool ok = false;
            if (draw.visual->getType() == 8)
                ok = static_cast<VulkanParticleEffect *>(draw.visual)->record_dynamic_occluder_mask(
                    frame, owner.object_velocity_, particle_mvp, previous_particle_mvp, particle_history_valid, false,
                    owner.hiz_exclusions_);
            else if (draw.visual->getType() == 9)
                ok = static_cast<VulkanParticleGroup *>(draw.visual)->record_dynamic_occluder_mask(
                    frame, owner.object_velocity_, particle_mvp, previous_particle_mvp, particle_history_valid, false,
                    owner.hiz_exclusions_);
            if (!ok)
            {
                owner.hiz_dynamic_mask_recorded_ = false;
                owner.frame_.set_hiz_dynamic_mask_enabled(false);
                owner.hiz_.reset_history();
                Msg("! [renderer-vulkan] PAPI particle depth mask unavailable; Hi-Z culling disabled for this frame");
                break;
            }
        }
    }
    timing.checkpoint("velocity-particle-mask");
    if (owner.models_recorded_)
    {
        const bool particle_history_valid = owner.motion_.history_valid();
        for (const ParticleDraw& draw : owner.particle_draws_)
        {
            if (draw.hud) continue;
            float current_mvp[16], previous_mvp[16];
            std::copy(draw.mvp.begin(), draw.mvp.end(), current_mvp);
            std::copy_n(particle_history_valid ? owner.motion_.previous_view_projection() : current_mvp,
                16, previous_mvp);
            if (draw.visual->getType() == 8)
                owner.record_gpu_particle_motion(frame, *static_cast<VulkanParticleEffect *>(draw.visual), draw,
                    current_mvp, previous_mvp, false);
            else if (draw.visual->getType() == 9)
                static_cast<VulkanParticleGroup *>(draw.visual)->record_particle_motion(frame, owner.object_velocity_,
                    current_mvp, previous_mvp, particle_history_valid, false, gpu_draw_active, false, -1,
                    [&](VulkanParticleEffect& effect) {
                        return owner.record_gpu_particle_motion(frame, effect, draw, current_mvp, previous_mvp, false);
                    }, [&](VulkanParticleEffect& root, VulkanParticleEffect& child) {
                        return owner.record_gpu_particle_motion(frame, child, draw, current_mvp, previous_mvp,
                            false, &root);
                    });
        }
    }
    if (owner.hiz_dynamic_mask_recorded_ && (!owner.hiz_exclusions_.pending_particles.empty() ||
        owner.hiz_exclusions_.unknown))
    {
        owner.hiz_dynamic_mask_recorded_ = false;
        owner.frame_.set_hiz_dynamic_mask_enabled(false);
    }
    timing.checkpoint("velocity-particle-opaque");
    if (owner.models_recorded_ && owner.level_recorded_ && owner.current_level_)
    {
        const bool have_previous_view = owner.motion_.history_valid();
        float current[16], previous[16];
        std::copy(owner.scene_mvp_.begin(), owner.scene_mvp_.end(), current);
        std::copy_n(have_previous_view ? owner.motion_.previous_view_projection() : current, 16, previous);
        if (!owner.current_level_->record_tree_velocity(frame, owner.object_velocity_, current, previous,
                owner.current_tree_wind_, have_previous_view ? owner.previous_tree_wind_ : owner.current_tree_wind_))
        {
            owner.level_recorded_ = false;
            owner.level_error_ = "Vulkan tree wind velocity recording failed";
        }
        if (owner.level_recorded_ && !owner.current_level_->record_detail_velocity(frame, owner.object_velocity_,
                current, previous, owner.current_detail_wind_,
                have_previous_view ? owner.previous_detail_wind_ : owner.current_detail_wind_))
        {
            owner.level_recorded_ = false;
            owner.level_error_ = "Vulkan detail wind velocity recording failed";
        }
    }
    timing.checkpoint("velocity-trees-details");
    if (owner.object_motion_vectors_needed_ && owner.models_recorded_ && owner.level_recorded_)
    {
        const auto batch = owner.object_velocity_.geometry_batch();
        std::vector<TransparentDrawRef> transparent_motion_draws;
        for (size_t i = 0; i < owner.particle_draws_.size(); ++i)
        {
            const ParticleDraw& particle = owner.particle_draws_[i];
            if (particle.hud) continue;
            if (particle.visual->getType() == 8)
                transparent_motion_draws.push_back({particle.sort_distance, false, i, true, false,
                    static_cast<VulkanParticleEffect *>(particle.visual)->priority()});
            else if (particle.visual->getType() == 9)
            {
                const auto *group = static_cast<VulkanParticleGroup *>(particle.visual);
                for (uint8_t priority = 1; priority <= 3; ++priority)
                    if (group->has_priority(priority))
                        transparent_motion_draws.push_back({particle.sort_distance, false, i, true, false, priority});
            }
        }
        if (owner.current_level_ && !owner.current_level_->append_transparent_details(frame.frame_index, transparent_motion_draws))
        {
            owner.level_recorded_ = false;
            owner.level_error_ = "Vulkan transparent detail motion metadata is unavailable";
        }
        sort_transparent_draws(transparent_motion_draws);
        const bool particle_history_valid = owner.motion_.history_valid();
        for (const TransparentDrawRef& item : transparent_motion_draws)
        {
            if (item.detail)
            {
                float current[16], previous[16];
                std::copy(owner.scene_mvp_.begin(), owner.scene_mvp_.end(), current);
                std::copy_n(particle_history_valid ? owner.motion_.previous_view_projection() : current, 16, previous);
                if (!owner.current_level_->record_transparent_detail_velocity(item.index, frame, owner.object_velocity_,
                        current, previous, owner.current_detail_wind_,
                        particle_history_valid ? owner.previous_detail_wind_ : owner.current_detail_wind_))
                {
                    owner.level_recorded_ = false;
                    owner.level_error_ = "Vulkan transparent detail velocity recording failed";
                    break;
                }
                continue;
            }
            const ParticleDraw& particle = owner.particle_draws_[item.index];
            float current_particle_mvp[16];
            std::copy(particle.mvp.begin(), particle.mvp.end(), current_particle_mvp);
            float previous_mvp[16];
            std::copy_n(particle_history_valid ? owner.motion_.previous_view_projection() : current_particle_mvp,
                16, previous_mvp);
            bool ok = true;
            if (particle.visual->getType() == 8)
            {
                auto& effect = *static_cast<VulkanParticleEffect *>(particle.visual);
                const bool gpu_handled = owner.record_gpu_particle_motion(frame, effect, particle,
                    current_particle_mvp, previous_mvp, true);
                ok = gpu_handled || effect.record_particle_motion(frame, owner.object_velocity_,
                    current_particle_mvp, previous_mvp, particle_history_valid, false, false);
            }
            else
                ok = static_cast<VulkanParticleGroup *>(particle.visual)->record_particle_motion(frame,
                    owner.object_velocity_, current_particle_mvp, previous_mvp, particle_history_valid, false,
                    gpu_draw_active, true, item.priority,
                    [&](VulkanParticleEffect& effect) {
                        return owner.record_gpu_particle_motion(frame, effect, particle, current_particle_mvp,
                            previous_mvp, true);
                    }, [&](VulkanParticleEffect& root, VulkanParticleEffect& child) {
                        return owner.record_gpu_particle_motion(frame, child, particle, current_particle_mvp,
                            previous_mvp, true, &root);
                    });
            if (!ok)
            {
                owner.models_recorded_ = false;
                owner.model_error_ = "Vulkan transparent particle object velocity recording failed";
                break;
            }
        }
    }
    owner.object_velocity_.end(frame);
    timing.checkpoint("velocity-transparent");
    if (!owner.models_recorded_)
    {
        error = owner.model_error_.empty() ? "object velocity model recording failed" : owner.model_error_;
        return false;
    }
    if (!owner.level_recorded_)
    {
        error = owner.level_error_.empty() ? "object velocity level recording failed" : owner.level_error_;
        return false;
    }
    error.clear();
    return true;
}

void VulkanGameDevice::record_readback(VkCommandBuffer command, VkImage image, VkExtent2D extent, void *user)
{
    auto &owner = *static_cast<VulkanGameDevice *>(user);
    VkBufferImageCopy region{};
    region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    region.imageSubresource.layerCount = 1;
    region.imageExtent = {extent.width, extent.height, 1};
    rhi_commands::readback(owner.frame_dispatch_.cmd_copy_image_to_buffer, command, image,
        owner.window_.frame().format(), owner.screenshot_buffer_.handle(), owner.screenshot_buffer_.size(), region);
    VkBufferMemoryBarrier barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.buffer = owner.screenshot_buffer_.handle();
    barrier.size = VK_WHOLE_SIZE;
    rhi_commands::barriers(owner.frame_dispatch_.cmd_pipeline_barrier, command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0,
                                               0, nullptr, 1, &barrier, 0, nullptr);
}
} // namespace xray::render::vulkan
