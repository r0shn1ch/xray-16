#include "xrEngine/stdafx.h"
#include "CommandBarriers.h"
#include "VulkanGameDevice.h"
#include "UploadCommands.h"
#include "NvrhiDeferred.h"
#include "NvrhiCommands.h"
#include "DepthOfField.h"
#include "DeferredShaders.h"
#include "LevelBindlessLimits.h"
#include "WeatherTextures.h"
#include "VertexInputLocations.h"
#include "xrEngine/AndroidRenderSize.h"
#include "ShadowStability.h"
#include "ParticleVisual.h"
#include "VulkanRainRender.h"
#include "VulkanThunderboltRender.h"
#include "SceneShaders.h"
#include "ShaderAssetFingerprint.h"
#include "EmbeddedShaderFingerprint.h"
#include "ShaderModule.h"
#include "PostProcessShaders.h"
#include "WaterShaders.h"
#include "TransparentDrawOrder.h"
#include "VulkanGameLightingMath.h"
#include "VulkanSettings.h"
#include "TemporalJitter.h"
#include "xrEngine/x_ray.h"
#include "xrEngine/IGame_Persistent.h"
#include "xrEngine/IGame_Level.h"
#include "xrEngine/XR_IOConsole.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <chrono>
#include <cstdlib>
#include <cstring>
#if defined(XR_PLATFORM_ANDROID)
#include <SDL_syswm.h>
#include <android/native_window.h>
#endif

namespace xray::render::vulkan
{
namespace
{
struct SceneModules
{
    ShaderModule scene_vertex, scene_fragment, ui_vertex, ui_fragment;

    bool load(VkDevice device, const ShaderModuleDispatch& shaders, nvrhi::IDevice* rhi, std::string& error)
    {
        if (rhi) return true; // ScenePass owns its NVRHI shaders across rebuilds.
        const auto init = [&](ShaderModule& module, const auto& code) {
            return module.initialize(device, shaders, code, sizeof(code), error);
        };
        return init(scene_vertex, scene_shaders::SceneVertex) && init(scene_fragment, scene_shaders::SceneFragment) &&
            init(ui_vertex, scene_shaders::UiVertex) && init(ui_fragment, scene_shaders::UiFragment);
    }
};
}

bool vulkan_detailed_diagnostics()
{
#ifdef XRAY_VK_CAPTURE_DIAGNOSTICS
    return true;
#else
    return false;
#endif
}

namespace
{
#ifdef XRAY_VK_PASS_BEGIN_PROBE
constexpr bool pass_begin_probe_enabled = true;
#else
constexpr bool pass_begin_probe_enabled = false;
#endif
constexpr uint32_t pass_begin_probe_interval = 30;
constexpr std::array pass_begin_probe_modes{PassBeginProbeMode::Drain, PassBeginProbeMode::ExplicitGBufferClear,
    PassBeginProbeMode::LightingColorClear, PassBeginProbeMode::LightingDepth, PassBeginProbeMode::GBufferClearOnly,
    PassBeginProbeMode::GBufferNoDetails, PassBeginProbeMode::GBufferNoModels, PassBeginProbeMode::LightingNoLocal,
    PassBeginProbeMode::LightingNoCombine, PassBeginProbeMode::LightingClearOnly, PassBeginProbeMode::LightingNoAo};
constexpr const char* pass_begin_probe_name[]{"off", "reference", "drain", "gbuffer-explicit-clear",
    "lighting-color-clear", "lighting-depth", "gbuffer-clear-only", "gbuffer-no-details", "gbuffer-no-models",
    "lighting-no-local", "lighting-no-combine", "lighting-clear-only", "lighting-no-ao", "gbuffer-simple-materials"};

PassBeginProbeMode pass_begin_probe_mode(uint32_t frame)
{
    const auto test = pass_begin_probe_modes[(frame / pass_begin_probe_interval) % pass_begin_probe_modes.size()];
    if (frame % pass_begin_probe_interval == 1)
        return test;
    if (test == PassBeginProbeMode::LightingNoCombine || test == PassBeginProbeMode::LightingClearOnly)
        return PassBeginProbeMode::LightingColorClear;
    return PassBeginProbeMode::Reference;
}
}

bool shader_asset_fingerprint(uint64_t &result, std::string &error)
{
    FS_FileSet files;
    // Android indexes bundled engine shaders under an overlay directory.
    // file_list on $game_shaders$ only walks the game's physical directory,
    // which can be empty even though r_open resolves shaders from the overlay.
    if (FS.path_exist("$game_shaders$"))
    {
        const FS_Path *shader_path = FS.get_path("$game_shaders$");
        if (shader_path && shader_path->m_Overlay)
            FS.file_list(files, shader_path->m_Overlay, FS_ListFiles);
        FS.file_list(files, "$game_shaders$", FS_ListFiles);
    }
    PipelineCacheFingerprint fingerprint(xrCore::GetBuildCommit());
    append_embedded_shader_fingerprint(fingerprint);
    size_t bytes_hashed = 0;
    size_t count = 0;
    const auto is_shader_asset = [](std::string_view name)
    {
        const size_t dot = name.find_last_of('.');
        if (dot == std::string_view::npos) return false;
        std::string extension(name.substr(dot));
        std::transform(extension.begin(), extension.end(), extension.begin(),
            [](unsigned char value) { return static_cast<char>(std::tolower(value)); });
        return extension == ".spv" || extension == ".vs" || extension == ".hs" ||
            extension == ".ds" || extension == ".gs" || extension == ".ps" ||
            extension == ".cs" || extension == ".h" || extension == ".hlsli" ||
            extension == ".inc" || extension == ".inl" || extension == ".s";
    };
    for (const auto &file : files)
    {
        const std::string_view name(file.name.c_str());
        if (!is_shader_asset(name))
            continue;
        if (++count > 4096)
        {
            error = "too many game shader assets for pipeline cache validation";
            return false;
        }
        IReader *reader = FS.r_open("$game_shaders$", file.name.c_str());
        if (!reader)
        {
            error = "could not hash game shader asset: " + std::string(name);
            return false;
        }
        const size_t size = reader->length();
        if (size > PipelineCache::MaximumBytes - bytes_hashed)
        {
            FS.r_close(reader);
            error = "precompiled game shaders exceed pipeline cache validation limit";
            return false;
        }
        fingerprint.append(name, reader->pointer(), size);
        bytes_hashed += size;
        FS.r_close(reader);
    }
    result = fingerprint.value();
    error.clear();
    return true;
}

namespace
{

template <typename T> T proc(VkDevice device, PFN_vkGetDeviceProcAddr get, const char *name)
{
    return reinterpret_cast<T>(get(device, name));
}

VkExtent2D scaled_scene_extent(VkExtent2D display_extent, uint32_t upscaler, uint32_t percent)
{
    if (!display_extent.width || !display_extent.height || percent == 100 || (!percent && upscaler == 0))
        return display_extent;
    const double scale = percent ? double(std::clamp(percent, 50u, 100u)) / 100.0 : upscaler == 1 ? .75 : 2.0 / 3.0;
    const auto scaled = [scale](uint32_t value)
    {
        if (value < 2) return value;
        uint32_t result = static_cast<uint32_t>(std::floor(value * scale));
        result = std::max(2u, result & ~1u);
        return std::min(value, result);
    };
    return {scaled(display_extent.width), scaled(display_extent.height)};
}

#if defined(XR_PLATFORM_WINDOWS)
VkExtent2D windows_scene_extent(VkExtent2D display_extent)
{
    const uint32_t upscaler = effective_spatial_upscaler();
    if (render_scale_percent == 100 || (render_scale_percent == 0 && upscaler != 3))
        return {};
    return scaled_scene_extent(display_extent, upscaler, render_scale_percent);
}
#endif

uint32_t rain_shadow_target_size(const VkPhysicalDeviceLimits& limits)
{
    const uint32_t device_limit = std::max(limits.maxImageDimension2D, 64u);
    const uint32_t requested = static_cast<uint32_t>(std::clamp(dynamic_wet_surfaces_resolution, 64, 2048));
    return std::min(requested, device_limit);
}

float wet_surface_rain_density()
{
    return dynamic_wet_surfaces && g_pGamePersistent ?
        std::clamp(g_pGamePersistent->Environment().CurrentEnv.rain_density, 0.f, 1.f) : 0.f;
}

#if defined(XR_PLATFORM_ANDROID)
VkExtent2D android_scene_extent(VkExtent2D display_extent)
{
    if (render_scale_percent && android_render_size_is_auto(Core.Params))
        return scaled_scene_extent(display_extent, effective_spatial_upscaler(), render_scale_percent);
    unsigned width = 0;
    unsigned height = 0;
    if (android_render_size(Core.Params, width, height))
        return {std::min(width, display_extent.width), std::min(height, display_extent.height)};
    if (const auto percent = android_render_scale_percent(Core.Params))
        return {android_scaled_dimension(display_extent.width, percent),
                android_scaled_dimension(display_extent.height, percent)};
    return scaled_scene_extent(display_extent, effective_spatial_upscaler(), render_scale_percent);
}

ANativeWindow* reset_android_buffer_extent(SDL_Window *window, std::string &error)
{
    SDL_SysWMinfo info{};
    SDL_VERSION(&info.version);
    if (!window || !SDL_GetWindowWMInfo(window, &info) || info.subsystem != SDL_SYSWM_ANDROID ||
        !info.info.android.window)
    {
        error = "Android Vulkan window has no native surface";
        return nullptr;
    }
    auto* native = info.info.android.window;
    if (ANativeWindow_setBuffersGeometry(native, 0, 0, 0) != 0)
    {
        error = "could not set Android Vulkan buffer resolution";
        return nullptr;
    }
    return native;
}

bool android_presentation_extent(SDL_Window *window, VkExtent2D &extent, std::string &error)
{
    auto* native = reset_android_buffer_extent(window, error);
    if (!native)
        return false;
    const int width = ANativeWindow_getWidth(native);
    const int height = ANativeWindow_getHeight(native);
    if (width <= 0 || height <= 0)
    {
        error = "Android Vulkan surface has an invalid native resolution";
        return false;
    }
    extent = {static_cast<uint32_t>(width), static_cast<uint32_t>(height)};
    return true;
}
#endif

} // namespace

void VulkanGameDevice::collect_retired(uint32_t slot)
{
    textures_.set_retirement_safe(true);
    retired_.complete(slot);
    if (ray_device_.valid) model_ray_scenes_.complete(slot);
    textures_.set_retirement_safe(false);
}
bool VulkanGameDevice::wait_idle()
{
    if (window_.device() && !window_.frame().device_lost() && !window_.frame().wait_idle() &&
        !window_.frame().device_lost())
        return false;
    if (!window_.frame().device_lost())
        for (uint32_t slot = 0; slot < gpu_particle_pending_.size(); ++slot)
        {
            std::string ignored;
            gpu_particles_completed(slot, 0, this, ignored);
        }
    textures_.set_retirement_safe(true);
    retired_.drain();
    if (ray_device_.valid)
        for (uint32_t slot = 0; slot < LevelRayScene::FrameSlots; ++slot) model_ray_scenes_.complete(slot);
    textures_.set_retirement_safe(false);
    return true;
}

bool VulkanGameDevice::record_pre_geometry(const FrameRecordingContext& frame, void* user, std::string& error)
{
    auto& owner = *static_cast<VulkanGameDevice*>(user);
    FrameRecordingContext compute_frame = frame;
    compute_frame.graphics_queue_flags = frame.command_queue_flags;
    if (frame.compute_command_buffer)
    {
        compute_frame.command_buffer = frame.compute_command_buffer;
        compute_frame.command_queue_flags = frame.compute_queue_flags;
        compute_frame.command_queue = FrameSubmissionGraph::Queue::Compute;
    }
    if (owner.smoke_compute_ && owner.smoke_noise_ && !owner.smoke_failed_)
    {
        if (frame.frame_index >= owner.smoke_frames_.size()) { error = "invalid smoke trail frame slot"; return false; }
        auto prepared = owner.smoke_controller_.prepare(Device.dwFrame, Device.fTimeDelta, Device.fTimeGlobal);
        if (!owner.smoke_noise_->record(compute_frame.command_buffer, frame.frame_index,
                Device.fTimeGlobal, 4.f, !owner.smoke_initialized_, error,
                compute_frame.command_queue_flags, frame.semaphore_handoff,
                compute_frame.submission_graph, compute_frame.compute_submission_pass,
                compute_frame.graphics_continuation_pass, compute_frame.previous_graphics_submission,
                compute_frame.command_queue, frame.command_queue_flags,
                compute_frame.request_submission_command_buffer,
                owner.frame_buffer_pool_.initialized() ? &owner.frame_buffer_pool_ : nullptr, &owner.retired_) ||
            !owner.smoke_compute_->record(compute_frame.command_buffer, frame.frame_index, prepared.emit, prepared.simulation,
                prepared.compact, !owner.smoke_initialized_, error, compute_frame.command_queue_flags,
                compute_frame.semaphore_handoff,
                compute_frame.submission_graph, compute_frame.compute_submission_pass,
                compute_frame.graphics_continuation_pass, compute_frame.previous_graphics_submission,
                compute_frame.graphics_queue_family, compute_frame.compute_queue_family,
                compute_frame.copy_queue_family, compute_frame.command_queue,
                frame.command_queue_flags, compute_frame.request_submission_command_buffer))
        {
            owner.smoke_failed_ = true;
            Msg("! [renderer-vulkan] smoke trail compute disabled: %s", error.c_str());
            return false; // The caller discards this partially recorded command buffer.
        }
        owner.smoke_frames_[frame.frame_index] = prepared;
        owner.smoke_recorded_[frame.frame_index] = true;
    }
    return record_gpu_particles(compute_frame, user, error);
}

bool VulkanGameDevice::record_gpu_particles(const FrameRecordingContext& frame, void* user, std::string& error)
{
    auto& owner = *static_cast<VulkanGameDevice*>(user);
    if (!owner.gpu_particles_ || owner.gpu_particle_failed_ || owner.gpu_particles_->programs().programs().empty())
        return true;
    std::vector<uint32_t> visible;
    for (const auto& draw : owner.particle_draws_)
    {
        if (draw.visual->getType() == 8)
            static_cast<VulkanParticleEffect*>(draw.visual)->append_gpu_visible(visible);
        else if (draw.visual->getType() == 9)
            static_cast<VulkanParticleGroup*>(draw.visual)->append_gpu_visible(visible);
    }
    const auto& programs = owner.gpu_particles_->programs().programs();
    const bool needs_collision = std::any_of(programs.begin(), programs.end(),
        [](const fg::GpuPapiProgram& program) { return (program.flags & (1u << 16)) != 0; });
    const bool needs_dynamic = std::any_of(programs.begin(), programs.end(),
        [](const fg::GpuPapiProgram& program) { return (program.flags & ((1u << 16) | (1u << 19))) == ((1u << 16) | (1u << 19)); });
    bool collision_changed = false;
    if (needs_collision && !owner.gpu_collision_.update(collision_changed, error))
    {
        Msg("! [renderer-vulkan] GPU particle level collision unavailable: %s", error.c_str());
        owner.disable_gpu_particles(); error.clear(); return true;
    }
    if (collision_changed) owner.gpu_collision_uploaded_ = false;
    bool dynamic_changed = false;
    if (!owner.gpu_collision_.update_dynamic(needs_dynamic, dynamic_changed, error))
    {
        Msg("! [renderer-vulkan] GPU particle object collision unavailable: %s", error.c_str());
        owner.disable_gpu_particles(); error.clear(); return true;
    }
    if (dynamic_changed) owner.gpu_collision_uploaded_ = false;
    const GpuParticleCollisionInput empty_collision{};
    const auto& collision = needs_collision ? owner.gpu_collision_.data() : empty_collision;
    const uint64_t collision_bytes = 48u + uint64_t(collision.nodes.size()) * sizeof(GpuParticleCollisionNode) +
        (uint64_t(collision.static_triangles.size()) + collision.dynamic_triangles.size()) * sizeof(GpuParticleCollisionTriangle) +
        uint64_t(collision.shapes.size()) * sizeof(GpuParticleCollisionShape) +
        uint64_t(collision.objects.size()) * sizeof(GpuParticleCollisionObject) +
        uint64_t(collision.blocks.size()) * sizeof(GpuParticleCollisionNode);
    const bool resize_collision = owner.gpu_particles_->collision_resize_needed(collision_bytes);
    const bool resize_draw = owner.gpu_particles_->draw_resize_needed(static_cast<uint32_t>(visible.size()));
    if (resize_collision || resize_draw)
    {
        if (!owner.window_.frame().wait_idle())
        { error = "GPU particle collision resize could not wait for the device"; owner.disable_gpu_particles(); return false; }
        for (uint32_t i = 0; i < owner.gpu_particle_pending_.size(); ++i)
            gpu_particles_completed(i, 0, &owner, error);
        if (owner.gpu_particle_failed_) { error.clear(); return true; }
        const auto& physical = owner.window_.physical();
        if ((resize_collision && !owner.gpu_particles_->reserve_collision(owner.window_.device(), owner.window_.device_proc(),
                physical.properties.limits, physical.memory, owner.buffer_upload_.buffer, collision_bytes, error)) ||
            (resize_draw && !owner.gpu_particles_->reserve_draw_buckets(owner.window_.device(), physical.properties.limits,
                physical.memory, owner.buffer_upload_.buffer, static_cast<uint32_t>(visible.size()), error)))
        {
            Msg("! [renderer-vulkan] GPU particle collision resize: %s", error.c_str());
            owner.disable_gpu_particles(); error.clear(); return true;
        }
        if (resize_collision) owner.gpu_collision_uploaded_ = false;
    }
    const float conservative_planes[24]{};
    const bool upload_collision = !owner.gpu_collision_uploaded_;
    if (!owner.gpu_particles_->record(frame.frame_index, frame.command_buffer, visible,
            upload_collision ? &collision : nullptr, conservative_planes, error,
            frame.command_queue_flags, frame.semaphore_handoff, frame.submission_graph,
            frame.compute_submission_pass, frame.graphics_prepass_pass,
            frame.graphics_continuation_pass,
            frame.previous_graphics_submission, frame.asynchronous_copy_available,
            frame.graphics_queue_family, frame.compute_queue_family, frame.copy_queue_family,
            frame.command_queue, frame.graphics_queue_flags,
            frame.request_submission_command_buffer, frame.resolve_nvrhi_command_list))
    {
        Msg("! [renderer-vulkan] GPU particle simulation disabled: %s", error.c_str());
        owner.disable_gpu_particles(); error.clear(); return true;
    }
    if (owner.gpu_particle_graphics_ && !owner.gpu_particle_graphics_failed_ &&
        !owner.gpu_particle_graphics_->begin_frame(frame.frame_index, error))
    {
        Msg("! [renderer-vulkan] GPU particle graphics disabled: %s", error.c_str());
        owner.gpu_particle_graphics_failed_ = true; error.clear();
    }
    owner.gpu_particle_recorded_[frame.frame_index] = true;
    owner.gpu_collision_recorded_[frame.frame_index] = upload_collision;
    error.clear(); return true;
}
void VulkanGameDevice::gpu_particles_submitted(uint32_t slot, uint32_t, void* user)
{
    auto& owner = *static_cast<VulkanGameDevice*>(user);
    if (owner.current_level_)
    {
        owner.current_level_->commit_detail_interaction();
        owner.current_level_->commit_detail_generation(slot);
    }
    if (slot < owner.sky_probe_recorded_.size())
    {
        if (owner.sky_probe_recorded_[slot])
        {
            owner.sky_probe_next_ += owner.sky_probe_recorded_[slot];
            owner.sky_probe_submitted_end_[slot] = owner.sky_probe_next_;
        }
        owner.sky_probe_recorded_[slot] = 0;
    }
    if (slot < owner.smoke_recorded_.size() && owner.smoke_recorded_[slot])
    {
        owner.smoke_controller_.commit(owner.smoke_frames_[slot]);
        owner.smoke_initialized_ = true;
        owner.smoke_recorded_[slot] = false;
    }
    if (!owner.gpu_particles_ || slot >= owner.gpu_particle_recorded_.size() || !owner.gpu_particle_recorded_[slot]) return;
    std::string error;
    if (owner.gpu_particles_->submitted(slot, error))
    {
        owner.gpu_particle_pending_[slot] = true;
        if (owner.gpu_collision_recorded_[slot]) owner.gpu_collision_uploaded_ = true;
    }
    else { owner.disable_gpu_particles(); Msg("! [renderer-vulkan] GPU particle submission: %s", error.c_str()); }
    owner.gpu_particle_recorded_[slot] = false;
    owner.gpu_collision_recorded_[slot] = false;
}
void VulkanGameDevice::disable_gpu_particles()
{
    gpu_particle_failed_ = true;
    if (gpu_particle_emitters_)
        gpu_particle_emitters_->disable();
}

VkResult VulkanGameDevice::prepare_frame_resources(void* user)
{
    auto& owner = *static_cast<VulkanGameDevice*>(user);
    if (!owner.textures_.pending_upload_count())
        return VK_SUCCESS;
    using Clock = std::chrono::steady_clock;
    const auto begin = owner.sample_upload_wait_ ? Clock::now() : Clock::time_point{};
    const auto result = owner.textures_.prepare_reads(owner.window_.compute_queue());
    if (owner.sample_upload_wait_)
        owner.upload_wait_ms_ += std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
    return result;
}

bool VulkanGameDevice::gpu_particles_completed(uint32_t slot, uint32_t image, void* user, std::string& error)
{
    auto& owner = *static_cast<VulkanGameDevice*>(user);
    if (vulkan_detailed_diagnostics())
    {
        LightGrid::Counters counts{};
        std::string ignored;
        if (owner.light_grid_.read_counters(slot, image, counts, ignored))
            Msg("[renderer-vulkan] light.grid occupied=%u entries=%u pixel-tests=%u contributing=%u",
                counts.occupied, counts.entries, counts.tested, counts.contributing);
    }
    if (slot < owner.sky_probe_submitted_end_.size())
    {
        owner.sky_probe_completed_end_ = std::max(owner.sky_probe_completed_end_,
            std::exchange(owner.sky_probe_submitted_end_[slot], 0u));
        const uint32_t end = owner.sky_probe_completed_end_;
        const size_t first = owner.sky_probe_cpu_.size();
        // Bake slices run on the same graphics queue in submission order.
        // A completed slice makes its prefix available, even if a callback
        // for an earlier slot has not been delivered yet.
        if (end > first)
        {
            owner.sky_probe_cpu_.resize(end);
            if (!owner.sky_probe_results_.read(first * sizeof(SkyProbeVisibility),
                    owner.sky_probe_cpu_.data() + first, (end - first) * sizeof(SkyProbeVisibility), error))
            {
                owner.sky_probe_cpu_.resize(first);
                Msg("! [renderer-vulkan] sky probe readback: %s", error.c_str());
                error.clear();
            }
        }
    }
    if (!owner.gpu_particles_ || slot >= owner.gpu_particle_pending_.size() || !owner.gpu_particle_pending_[slot])
        return true;
    GpuParticleReadback::Result result;
    if (!owner.gpu_particles_->complete(slot, result, error) ||
        !owner.gpu_particle_emitters_->apply(result.statuses, error))
    {
        Msg("! [renderer-vulkan] GPU particle readback disabled: %s", error.c_str());
        owner.disable_gpu_particles(); error.clear();
    }
    else if (owner.gpu_particle_diagnostics_.should_report(result.errors, Device.dwTimeGlobal))
        Msg("! [renderer-vulkan] GPU particle simulation flags=0x%x (1=particles, 2=emitters, 4=action state, 8=invalid data, 16=invalid rate)",
            result.errors);
    owner.gpu_particle_pending_[slot] = false;
    return true;
}

bool VulkanGameDevice::reset_required() const
{
#if defined(XRAY_HAS_FSR3)
    // The FSR swapchain is selected at creation, not when a console
    // variable changes. Compare against the last attempt to avoid a reset
    // loop when the platform cannot supply an interpolation swapchain.
    if (frame_generation_requested() != generation_requested_)
        return true;
#endif
    return reset_required_;
}

bool VulkanGameDevice::initialize(SDL_Window *window, VkExtent2D extent, std::string &error)
{
    destroy();
    const bool launcher_generation = mobile_vulkan_quality.frame_generation == 1;
#if !defined(XRAY_HAS_FSR3)
    if (launcher_generation)
        mobile_vulkan_quality.frame_generation = 0;
#endif
    generation_requested_ = frame_generation_requested();
    fsr3_upscaler_.request_frame_generation(generation_requested_);
    VkExtent2D scene_extent{};
    FrameSceneExtentResolver scene_extent_resolver = nullptr;
    FrameVSyncPreference vsync_preference = []() -> bool { return psDeviceFlags.test(rsVSync); };
#if defined(XR_PLATFORM_ANDROID)
    if (!extent.width || !extent.height)
        return false;
    scaled_android_window_ = window;
    if (!android_presentation_extent(window, extent, error))
        return false;
    scene_extent = android_scene_extent(extent);
    if (android_render_scale_percent(Core.Params))
        scene_extent_resolver = android_scene_extent;
#elif defined(XR_PLATFORM_WINDOWS)
    scene_extent = windows_scene_extent(extent);
    scene_extent_resolver = windows_scene_extent;
#endif
    readback_enabled_ = window_.initialize(window, extent, true, error, true, true, true, scene_extent,
#if defined(XRAY_HAS_FSR3)
        Fsr3Upscaler::swapchain_create_callback, Fsr3Upscaler::swapchain_destroyed_callback,
        &fsr3_upscaler_, scene_extent_resolver, vsync_preference);
#else
        nullptr, nullptr, nullptr, scene_extent_resolver, vsync_preference);
#endif
    if (!readback_enabled_)
    {
        destroy();
        return false;
    }
    if (window_.ray_tracing_enabled())
    {
        const auto& physical = window_.physical();
        ray_device_.dispatch = load_acceleration_structure_dispatch(window_.device(), window_.device_proc(),
            window_.api_version() >= VK_API_VERSION_1_2);
        auto get = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
            window_.instance_proc()(window_.instance(), "vkGetPhysicalDeviceProperties2"));
        if (!get)
            get = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
                window_.instance_proc()(window_.instance(), "vkGetPhysicalDeviceProperties2KHR"));
        if (get)
        {
            VkPhysicalDeviceProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
            props.pNext = &ray_device_.acceleration;
            if (window_.bindless_textures_enabled()) ray_device_.acceleration.pNext = &ray_device_.indexing;
            get(physical.handle, &props);
            ray_device_.acceleration.pNext = nullptr;
            ray_device_.valid = true;
        }
    }
#if defined(XRAY_HAS_FSR3)
    frame_generation_available = window_.frame_generation_queues().enabled && !window_.frame().display_output_pass() ? 1 : 0;
    if (frame_generation_requested() && !fsr3_upscaler_.frame_generation_active())
    {
        frame_generation_available = 0;
        if (launcher_generation)
            mobile_vulkan_quality.frame_generation = 0;
        else
            frame_generation = 0;
        generation_requested_ = false;
        Msg("! [renderer-vulkan] FSR frame generation requested but unavailable; check swapchain and queue support");
    }
#else
    frame_generation_available = 0;
#endif
    const VkDevice device = window_.device();
    const auto get = window_.device_proc();
    const auto &physical = window_.physical();
    ScenePassDispatch scene_dispatch;
    auto &frame = window_.frame();
    frame.set_frame_generation_ui(Fsr3Upscaler::frame_generation_ui_active_callback,
        Fsr3Upscaler::register_frame_generation_ui_callback, &fsr3_upscaler_);
#if defined(XR_PLATFORM_ANDROID)
    if (mobile_vulkan_quality.frame_generation >= 0)
        Msg("[android] FSR 3 frame generation requested=%u swapchain-active=%u upscaler=%u",
            unsigned(launcher_generation), unsigned(fsr3_upscaler_.frame_generation_active()), effective_spatial_upscaler());
    Msg("[renderer-vulkan] resolution scene=%ux%u presentation=%ux%u", frame.extent().width,
        frame.extent().height, frame.presentation_extent().width, frame.presentation_extent().height);
#endif
    Msg("[renderer-vulkan] device.gpu name='%s' driver=0x%x api=%u.%u push-constant-limit=%u",
        physical.properties.deviceName, physical.properties.driverVersion,
        VK_VERSION_MAJOR(physical.properties.apiVersion), VK_VERSION_MINOR(physical.properties.apiVersion),
        physical.properties.limits.maxPushConstantsSize);
    if (!load_frame_dispatch(window_.instance(), window_.instance_proc(), device, get, frame_dispatch_, error))
        goto failed;

    frame_dispatch_.compute_device = window_.nvrhi_device();
    frame_dispatch_.targets = window_.frame().targetOwners();
#define LOAD_TEXTURE(field, name) texture_dispatch_.field = proc<decltype(texture_dispatch_.field)>(device, get, name)
    LOAD_TEXTURE(create_buffer, "vkCreateBuffer");
    LOAD_TEXTURE(destroy_buffer, "vkDestroyBuffer");
    LOAD_TEXTURE(get_buffer_memory_requirements, "vkGetBufferMemoryRequirements");
    LOAD_TEXTURE(create_image, "vkCreateImage");
    LOAD_TEXTURE(destroy_image, "vkDestroyImage");
    LOAD_TEXTURE(get_image_memory_requirements, "vkGetImageMemoryRequirements");
    LOAD_TEXTURE(allocate_memory, "vkAllocateMemory");
    LOAD_TEXTURE(free_memory, "vkFreeMemory");
    LOAD_TEXTURE(bind_buffer_memory, "vkBindBufferMemory");
    LOAD_TEXTURE(bind_image_memory, "vkBindImageMemory");
    LOAD_TEXTURE(map_memory, "vkMapMemory");
    LOAD_TEXTURE(unmap_memory, "vkUnmapMemory");
    LOAD_TEXTURE(create_image_view, "vkCreateImageView");
    LOAD_TEXTURE(destroy_image_view, "vkDestroyImageView");
    LOAD_TEXTURE(allocate_command_buffers, "vkAllocateCommandBuffers");
    LOAD_TEXTURE(free_command_buffers, "vkFreeCommandBuffers");
    LOAD_TEXTURE(reset_command_buffer, "vkResetCommandBuffer");
    LOAD_TEXTURE(begin_command_buffer, "vkBeginCommandBuffer");
    LOAD_TEXTURE(end_command_buffer, "vkEndCommandBuffer");
    LOAD_TEXTURE(cmd_pipeline_barrier, "vkCmdPipelineBarrier");
    LOAD_TEXTURE(cmd_copy_buffer_to_image, "vkCmdCopyBufferToImage");
    LOAD_TEXTURE(queue_submit, "vkQueueSubmit");
    LOAD_TEXTURE(create_fence, "vkCreateFence");
    LOAD_TEXTURE(destroy_fence, "vkDestroyFence");
    LOAD_TEXTURE(get_fence_status, "vkGetFenceStatus");
    LOAD_TEXTURE(reset_fences, "vkResetFences");
    LOAD_TEXTURE(wait_for_fences, "vkWaitForFences");
#undef LOAD_TEXTURE
    texture_dispatch_.nvrhi_device = window_.nvrhi_device();
    texture_dispatch_.timeline = upload_timeline(window_.nvrhi_device(), device, get);
    buffer_upload_.timeline = texture_dispatch_.timeline;
    texture_dispatch_.fence_after_copy = physical.properties.vendorID == 0x5143; // Qualcomm

    buffer_upload_.buffer = {texture_dispatch_.create_buffer,
                             texture_dispatch_.destroy_buffer,
                             texture_dispatch_.get_buffer_memory_requirements,
                             texture_dispatch_.allocate_memory,
                             texture_dispatch_.free_memory,
                             texture_dispatch_.bind_buffer_memory,
                             texture_dispatch_.map_memory,
                             texture_dispatch_.unmap_memory};
    buffer_upload_.buffer.nvrhi_device = window_.nvrhi_device();
    buffer_upload_.buffer.buffer_device_address_enabled = window_.buffer_device_address_enabled();
    buffer_upload_.buffer.nvrhi_synchronization2_enabled = window_.nvrhi_synchronization2_enabled();
    buffer_upload_.buffer.graphics_queue_family = physical.graphics_present_family;
    buffer_upload_.buffer.compute_queue_family = physical.compute_queue_family;
    buffer_upload_.buffer.transfer_queue_family = physical.transfer_queue_family;
#if defined(XR_PLATFORM_ANDROID)
    buffer_upload_.buffer.preferred_host_memory_properties = VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
#if !defined(__x86_64__)
    buffer_upload_.buffer.preferred_host_memory_properties |= VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
#endif
#endif
    buffer_upload_.allocate_command_buffers = texture_dispatch_.allocate_command_buffers;
    buffer_upload_.free_command_buffers = texture_dispatch_.free_command_buffers;
    buffer_upload_.begin_command_buffer = texture_dispatch_.begin_command_buffer;
    buffer_upload_.end_command_buffer = texture_dispatch_.end_command_buffer;
    buffer_upload_.cmd_copy_buffer = proc<PFN_vkCmdCopyBuffer>(device, get, "vkCmdCopyBuffer");
    buffer_upload_.cmd_pipeline_barrier = texture_dispatch_.cmd_pipeline_barrier;
    buffer_upload_.queue_submit = texture_dispatch_.queue_submit;
    buffer_upload_.create_fence = texture_dispatch_.create_fence;
    buffer_upload_.destroy_fence = texture_dispatch_.destroy_fence;
    buffer_upload_.get_fence_status = texture_dispatch_.get_fence_status;
    buffer_upload_.wait_for_fences = texture_dispatch_.wait_for_fences;

    if (!frame_buffer_pool_.initialize(device, physical.memory, buffer_upload_.buffer))
    {
        error = "Vulkan frame buffer pool initialization failed";
        goto failed;
    }

    {
        const auto create_sampler = proc<PFN_vkCreateSampler>(device, get, "vkCreateSampler");
        const auto destroy_sampler = proc<PFN_vkDestroySampler>(device, get, "vkDestroySampler");
        create_sampler_ = create_sampler;
        destroy_sampler_ = destroy_sampler;
        if (!load_scene_pass_dispatch(device, get, scene_dispatch, error) || !create_sampler || !destroy_sampler ||
            !buffer_upload_.cmd_copy_buffer)
        {
            if (error.empty())
                error = "Vulkan game procedures are incomplete";
            goto failed;
        }
        if (physical.features.tessellationShader)
            scene_dispatch.game_stage_flags |= VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT |
                VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT;
        const auto& limits = physical.properties.limits;
        scene_dispatch.buffered_draws = limits.maxPushConstantsSize < 256;
        scene_dispatch.independent_blend = physical.features.independentBlend;
        scene_dispatch.compact_materials = physical.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
        scene_dispatch.sampler_limit = std::min({limits.maxPerStageDescriptorSamplers,
            limits.maxPerStageDescriptorSampledImages, limits.maxDescriptorSetSamplers,
            limits.maxDescriptorSetSampledImages});
        Msg("[renderer-vulkan] draw.constants mode=%s samplers=%u independent-blend=%d",
            scene_dispatch.buffered_draws ? "uniform" : "push", scene_dispatch.sampler_limit,
            int(scene_dispatch.independent_blend));
        scene_dispatch.max_draw_indirect_count = std::max(physical.properties.limits.maxDrawIndirectCount, 1u);
        scene_dispatch.cmd_draw_indexed_indirect_count = window_.draw_indexed_indirect_count();
        scene_dispatch.multi_draw_indirect = physical.features.multiDrawIndirect;
        scene_dispatch.draw_indirect_first_instance = physical.features.drawIndirectFirstInstance;
        if (physical.features.geometryShader)
            scene_dispatch.game_stage_flags |= VK_SHADER_STAGE_GEOMETRY_BIT;
        std::vector<uint8_t> cached;
        uint64_t shader_fingerprint = 0;
        std::string fingerprint_error;
        const bool fingerprint_valid = shader_asset_fingerprint(shader_fingerprint, fingerprint_error);
        if (!fingerprint_valid)
            Msg("! [renderer-vulkan] pipeline cache reuse disabled: %s", fingerprint_error.c_str());
        string_path cache_path;
        if (fingerprint_valid && FS.path_exist("$app_data_root$") &&
            FS.exist(cache_path, "$app_data_root$", "vulkan-pipelines.cache"))
            if (IReader *reader = FS.r_open(cache_path))
            {
                if (reader->length() <= PipelineCache::MaximumDiskBytes)
                    cached.assign(static_cast<const uint8_t *>(reader->pointer()),
                                  static_cast<const uint8_t *>(reader->pointer()) + reader->length());
                FS.r_close(reader);
            }
        if (pipeline_cache_.initialize(device, get, physical.properties, cached, shader_fingerprint))
        {
            scene_dispatch.pipeline_cache = pipeline_cache_.handle();
            Msg("[renderer-vulkan] pipeline.cache loaded-bytes=%zu", pipeline_cache_.loaded_bytes());
        }
        if (!initialize_gbuffer_targets(error))
            goto failed;
        scene_dispatch.gbuffer_samples = targets_.samples();
        {
            std::vector<VkImage> sampled_depth;
            for (uint32_t i = 0; i < frame.image_count(); ++i)
                sampled_depth.push_back(targets_.sampled_depth_image(i));
            if (!frame.attach_postprocess_depth(sampled_depth, error))
                goto failed;
        }
        FrameImagePool* image_pool = frame.image_pool().initialized() ? &frame.image_pool() : nullptr;
        if (!initialize_sun_shadow_targets(error))
            goto failed;
        if (!rain_shadows_.initialize(device, frame.depth_format(), static_cast<uint32_t>(frame.image_count()),
                                      physical.memory, frame_dispatch_, buffer_upload_.buffer, create_sampler,
                                      destroy_sampler, error, image_pool,
                                      rain_shadow_target_size(physical.properties.limits),
                                      proc<PFN_vkGetRenderAreaGranularity>(device, get, "vkGetRenderAreaGranularity")))
            goto failed;
        if (!local_shadows_.initialize(device, frame.depth_format(), static_cast<uint32_t>(frame.image_count()),
                                       physical.memory, frame_dispatch_, buffer_upload_.buffer, create_sampler,
                                       destroy_sampler, error,
                                       physical.properties.limits.minUniformBufferOffsetAlignment, image_pool))
            goto failed;
        local_sets_.resize(frame.image_count());
        {
            std::vector<VkImageView> depth_views;
            std::vector<VkImage> depth_images;
            for (uint32_t i = 0; i < frame.image_count(); ++i)
            {
                depth_views.push_back(targets_.scene_depth_view(i));
                depth_images.push_back(targets_.scene_depth_image(i));
            }
            if (!window_.frame().attach_scene_depth(depth_views, depth_images, error) ||
                !window_.frame().enable_interpass(error) ||
                !water_targets_.initialize(physical.handle, device, frame.scene_format(), frame.extent(),
                    static_cast<uint32_t>(frame.image_count()), physical.memory, frame_dispatch_,
                    buffer_upload_.buffer, error, false, image_pool, frame.distortion_render_pass(), depth_views))
                goto failed;
        }
        const ShaderModuleDispatch shaders{proc<PFN_vkCreateShaderModule>(device, get, "vkCreateShaderModule"),
                                           proc<PFN_vkDestroyShaderModule>(device, get, "vkDestroyShaderModule")};
        if (physical.graphics_queue_flags & VK_QUEUE_COMPUTE_BIT)
        {
            std::vector<VkImageView> depth_views;
            std::vector<VkImage> depth_images;
            for (uint32_t i = 0; i < frame.image_count(); ++i)
            {
                depth_views.push_back(targets_.sampled_depth_view(i));
                depth_images.push_back(targets_.sampled_depth_image(i));
            }
            if (!motion_.initialize(physical.handle, device, get, frame.extent(), depth_views, depth_images, physical.memory,
                    frame_dispatch_, pipeline_cache_.handle(),
                    physical.features.shaderStorageImageExtendedFormats, error, &frame.image_pool(), true,
                    &targets_.image_sharing()))
            {
                Msg("! [renderer-vulkan] motion vectors unavailable: %s", error.c_str());
                error.clear();
            }
            if (motion_.ready())
            {
                std::vector<VkImageView> motion_views;
                std::vector<VkImage> motion_images;
                for (uint32_t i = 0; i < frame.image_count(); ++i)
                {
                    motion_views.push_back(motion_.view(i));
                    motion_images.push_back(motion_.image(i));
                }
                if (!hiz_.initialize(physical.handle, device, get, frame.extent(), depth_views, depth_images,
                        motion_views, motion_images, physical.memory, frame_dispatch_, pipeline_cache_.handle(),
                        error, &frame.image_pool(), &targets_.image_sharing()))
                {
                    Msg("! [renderer-vulkan] Hi-Z unavailable: %s", error.c_str());
                    error.clear();
                }
            }
        }
        frame_.set_hiz_pyramid(&hiz_);
        frame_.set_motion_vectors(&motion_);
        auto game_shaders = shaders;
        game_shaders.api_version = window_.api_version();
        game_shaders.draw_uniform_set = scene_dispatch.buffered_draws ? 1u : 0u;
        configure_engine_shader_resources(device, game_shaders, shader_resources_,
            physical.features.geometryShader, physical.features.tessellationShader);
        deferred_.set_forward_only(targets_.depth_only());
        DeferredShaderFactory deferred_factory;
        const VkRenderPass auxiliary_shadow_pass = sun_shadows_.format() == rain_shadows_.format() ?
            VK_NULL_HANDLE : rain_shadows_.render_pass();
        scene_dispatch.scene_device = window_.nvrhi_device();
        scene_dispatch.scene_color = frame.scene_format();
        scene_dispatch.presentation_color = frame.format();
        scene_dispatch.scene_depth = frame.depth_format();
        scene_dispatch.shadow_depth = sun_shadows_.format();
        scene_dispatch.auxiliary_shadow_depth = rain_shadows_.format();
        scene_dispatch.auxiliary_shadow_pass = auxiliary_shadow_pass;
        if (!deferred_factory.create(device, shaders, scene_dispatch, targets_.render_pass(), frame.render_pass(),
                                     deferred_, shader_resources_, error, sun_shadows_.render_pass(),
                                     local_shadows_.render_pass(), auxiliary_shadow_pass, frame.lighting_color_render_pass()) ||
            !targets_.bind_lighting(deferred_, error))
            goto failed;
        deferred_.configure_draw_uniforms(physical.memory, buffer_upload_.buffer);
        // enable_interpass() creates a second, compatible render pass. Register it
        // on first startup as well as on swapchain recreation: transparent
        // geometry and UI are recorded there when the level uses water.
        deferred_.rebind_compatible_render_passes(targets_.render_pass(), frame.render_pass(),
                                                  sun_shadows_.render_pass(), local_shadows_.render_pass(),
                                                  frame.overlay_render_pass(), rain_shadows_.render_pass());
        deferred_.set_local_shadow_graph_pass(local_shadows_.graph_render_pass(), local_shadows_.cache_render_pass());
        if (motion_.color_attachment_ready())
        {
            std::vector<VkImageView> velocity_views, geometry_depth_views;
            for (uint32_t i = 0; i < frame.image_count(); ++i)
            {
                velocity_views.push_back(motion_.view(i));
                geometry_depth_views.push_back(targets_.depth_view(i));
            }
            if (!object_velocity_.initialize(device, get, frame.extent(), frame.depth_format(),
                    velocity_views, geometry_depth_views, pipeline_cache_.handle(), error,
                    deferred_.material_layout(), deferred_.storage_layout(),
                    physical.features.multiDrawIndirect
                        ? std::max(physical.properties.limits.maxDrawIndirectCount, 1u) : 1u,
                    deferred_.draw_uniforms(), frame.supports_store_none(), deferred_.scene_dispatch().deferred_pipelines,
                    physical.properties.vendorID, targets_.samples() != VK_SAMPLE_COUNT_1_BIT))
            {
                Msg("! [renderer-vulkan] object velocity unavailable: %s", error.c_str());
                error.clear();
            }
        }
        if (!targets_.depth_only() && (physical.graphics_queue_flags & VK_QUEUE_COMPUTE_BIT) &&
            !light_grid_.initialize(device, get, frame.render_pass(), deferred_.gbuffer_layout(), physical.memory,
                                    buffer_upload_.buffer, scene_dispatch, shaders,
                                    frame_dispatch_.cmd_pipeline_barrier, error, frame.lighting_color_render_pass(),
                    vulkan_detailed_diagnostics() && physical.features.fragmentStoresAndAtomics))
        {
            Msg("! [renderer-vulkan] light grid unavailable; using individual lights: %s", error.c_str());
            error.clear();
        }
        targets_.bind_sun_shadow(deferred_, sun_shadows_);
        targets_.bind_rain_shadow(deferred_, rain_shadows_);
        targets_.prepare_combined_lighting(window_.frame(), deferred_, shader_resources_, window_.device_proc(),
            sun_shadows_, rain_shadows_);
        if (Core.Params && strstr(Core.Params, "-vk-vsm") &&
            (physical.graphics_queue_flags & VK_QUEUE_COMPUTE_BIT) && !prepare_vsm_frames(error))
        {
            Msg("! [renderer-vulkan] VSM resources unavailable: %s", error.c_str());
            error.clear();
        }
        if (!create_forward_targets(error))
            goto failed;
        SceneModules modules;
        if (!modules.load(device, shaders, window_.nvrhi_device(), error) ||
            !ui_pass_.initialize(device, frame.render_pass(), modules.scene_vertex.handle(), modules.scene_fragment.handle(), modules.ui_vertex.handle(), modules.ui_fragment.handle(),
                                 scene_dispatch, error, true, frame.presentation_render_pass()) ||
            !textures_.initialize(device, window_.queue(), frame.command_pool(), physical.memory, physical.features.textureCompressionBC,
                physical.features, physical.properties,
                float(effective_texture_anisotropy()),
                texture_dispatch_,
                                  create_sampler, destroy_sampler, frame_dispatch_.device_wait_idle, error))
            goto failed;
        Msg("[renderer-vulkan] texture.compression bc=%d etc2=%d astc=%d",
            physical.features.textureCompressionBC ? 1 : 0,
            physical.features.textureCompressionETC2 ? 1 : 0,
            physical.features.textureCompressionASTC_LDR ? 1 : 0);
        if (!create_water_sets(error))
            goto failed;
        ui_pass_.rebind_render_pass(frame.render_pass(), frame.overlay_render_pass(), frame.presentation_render_pass(),
            frame.composite_render_pass());
        if (!create_ui_scene_sets(error) || !create_postprocess(error))
            goto failed;
        Msg("[renderer-vulkan] device.passes ready water-overlay=%d images=%zu",
            frame.overlay_render_pass() != VK_NULL_HANDLE, frame.image_count());
    }
    deferred_.set_game_pipeline_request(
        [this](const std::string &vs, const std::string &ps, SurfaceMode mode, bool hud, bool skinned,
               const std::vector<std::string> &defines,
               const VkSpecializationInfo *vertex_specialization,
               const VkSpecializationInfo *hull_specialization,
               const VkSpecializationInfo *domain_specialization,
               const VkSpecializationInfo *geometry_specialization,
               const VkSpecializationInfo *pixel_specialization,
               uint64_t &variant_hash, std::string &reason) {
            return request_shader_pair(vs, ps, mode, hud, skinned, reason, defines, &variant_hash,
                vertex_specialization, hull_specialization, domain_specialization,
                geometry_specialization, pixel_specialization);
        });
    ui_.configure(
        device, physical.memory, buffer_upload_.buffer, ui_pass_,
        {[this](VkDescriptorSet set) { return textures_.retain_ui(set, ui_pass_); },
         [this](VkDescriptorSet set) { retired_.defer([this, set] { textures_.release_ui(set, ui_pass_); }); }});
    textures_.track_material_reads(deferred_);
    object_velocity_.set_material_reader([this](VkDescriptorSet material) { deferred_.require_material(material); });
    deferred_.set_frame_ready([this](uint32_t slot) { collect_retired(slot); });
    if (mobile_vulkan_quality.particle_draw_percent == 100 &&
        Core.Params && strstr(Core.Params, "-vk-gpu-particles-draw") &&
        (physical.graphics_queue_flags & VK_QUEUE_COMPUTE_BIT) && deferred_.prepare_particle_gbuffer())
    {
        auto runtime = std::make_unique<GpuParticleRuntime>();
        constexpr uint32_t root_slots = 512;
        constexpr uint32_t child_slots = 1024;
        const GpuParticleBuffers::Capacity capacity{32768, root_slots + child_slots,
            8192, 512, 8192, 8192, root_slots, 514, 48};
        if (runtime->initialize(device, get, physical.properties.limits, physical.memory, buffer_upload_.buffer,
                capacity, FrameContext::FramesInFlight, 8 * 1024 * 1024, pipeline_cache_.handle(),
                read_engine_shader, error,
                frame_buffer_pool_.initialized() ? &frame_buffer_pool_ : nullptr))
        {
            gpu_particle_emitters_ = std::make_unique<GpuParticleEmitters>(runtime->programs(), runtime->commands(), capacity.roots);
            Msg("* [renderer-vulkan] GPU particle simulation backend=%s storage=%s",
                buffer_upload_.buffer.nvrhi_synchronization2_enabled && runtime->buffers().supports_nvrhi() ?
                    "NVRHI" : "Vulkan",
                runtime->buffers().get(GpuParticleBuffers::Particles).sharing_mode() == VK_SHARING_MODE_CONCURRENT ?
                    "concurrent" : "exclusive");
            gpu_particles_ = std::move(runtime);
            auto graphics = std::make_unique<GpuParticleGraphics>();
            if (graphics->initialize(device, get, physical.properties.limits, physical.memory, buffer_upload_.buffer,
                    deferred_.material_layout(), deferred_.scene_dispatch(), FrameContext::FramesInFlight, 512,
                    read_engine_shader, error, targets_.samples(), object_velocity_.render_pass(),
                    deferred_.particle_gbuffer_layout()))
                gpu_particle_graphics_ = std::move(graphics);
            else
            {
                Msg("! [renderer-vulkan] GPU particle graphics unavailable: %s", error.c_str());
                error.clear();
            }
        }
        else
        {
            Msg("! [renderer-vulkan] GPU particle simulation unavailable: %s", error.c_str());
            error.clear();
        }
    }
    trail_enabled_ = Core.Params && strstr(Core.Params, "-vk-trails");
    if (Core.Params && strstr(Core.Params, "-vk-smoke-trails") && (physical.graphics_queue_flags & VK_QUEUE_COMPUTE_BIT))
    {
        auto compute = std::make_unique<SmokeTrailCompute>();
        auto noise = std::make_unique<SmokeTrailNoise>();
        if (compute->initialize(device, get, physical.properties.limits, physical.memory, buffer_upload_.buffer,
                FrameContext::FramesInFlight, pipeline_cache_.handle(), read_engine_shader, error,
                frame_buffer_pool_.initialized() ? &frame_buffer_pool_ : nullptr) &&
            noise->initialize(device, get, physical.properties.limits, physical.memory, buffer_upload_.buffer,
                32, FrameContext::FramesInFlight, pipeline_cache_.handle(), read_engine_shader, error,
                physical.graphics_present_family, physical.compute_queue_family,
                &window_.frame().image_pool()))
        {
            smoke_compute_ = std::move(compute); smoke_noise_ = std::move(noise);
            Msg("[renderer-vulkan] experimental GPU smoke trails enabled");
        }
        else { Msg("! [renderer-vulkan] GPU smoke trails unavailable: %s", error.c_str()); error.clear(); }
    }
    if (gpu_particles_ || smoke_compute_)
        frame_.set_compute_recorder(record_pre_geometry, this);
    // Sky-probe slices also advance and become readable through this observer.
    window_.frame().set_frame_observer(gpu_particles_submitted, gpu_particles_completed, this, prepare_frame_resources);
    error.clear();
    return true;
failed:
    Msg("! [renderer-vulkan] device.initialize failed: %s", error.c_str());
    if (fsr3_upscaler_.frame_generation_active())
    {
        Msg("! [renderer-vulkan] retrying startup without FSR frame generation");
        if (launcher_generation)
            mobile_vulkan_quality.frame_generation = 0;
        else
            frame_generation = 0;
        return initialize(window, extent, error);
    }
    destroy();
    return false;
}

bool VulkanGameDevice::prepare_level_bindless(uint32_t slot, DeferredPass::LevelBindlessFrame& frame,
    std::string& error, uint32_t page)
{
    const auto device = window_.device();
    const auto get = window_.device_proc();
    const auto& physical = window_.physical();
    constexpr uint32_t max_records = 8192;
    constexpr VkDeviceSize record_bytes = sizeof(DeferredPass::LevelBindlessMaterial) * max_records;
    if (slot >= level_bindless_storage_.size() || !supports_level_batch(physical.properties.limits,
            physical.features, window_.bindless_textures_enabled(), record_bytes))
    {
        error = "device cannot record level bindless draws";
        return false;
    }

    if (!level_bindless_page_limit_)
    {
        const auto properties2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
            window_.instance_proc()(window_.instance(), "vkGetPhysicalDeviceProperties2"));
        if (!properties2)
        {
            error = "descriptor indexing limits unavailable";
            return false;
        }
        VkPhysicalDeviceDescriptorIndexingProperties limits{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_PROPERTIES};
        VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        properties.pNext = &limits;
        properties2(physical.handle, &properties);
        const auto slots = FrameContext::FramesInFlight * (targets_.depth_only() ? 2u : 1u);
        const auto capacity = level_bindless_limits(limits, deferred_.shared_material_descriptors(),
            slots, targets_.depth_only());
        if (targets_.depth_only() && !supports_packed_level(physical.properties.limits, limits, capacity,
                deferred_.shared_material_descriptors(), true))
        {
            error = "Forward+ level lighting exceeds descriptor limits";
            return false;
        }
        level_bindless_sampler_capacity_ = capacity.samplers;
        level_bindless_image_capacity_ = capacity.images;
        if (!level_bindless_image_capacity_)
        {
            error = "descriptor indexing limits cannot hold level images";
            return false;
        }
        level_bindless_page_limit_ = limits.maxUpdateAfterBindDescriptorsInAllPools /
            slots / (capacity.images + capacity.samplers);
    }
    auto& pages = level_bindless_storage_[slot];
    if (page >= level_bindless_page_limit_ || page > pages.size())
        return false;
    if (page == pages.size())
        pages.emplace_back(std::make_unique<LevelBindlessStorage>());
    auto& storage = *pages[page];
    if (!storage.set)
    {
        storage.uploaded_records.reserve(max_records);
        if (!storage.records.handle() && !storage.records.initialize(device, record_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                physical.memory, buffer_upload_.buffer, error))
            return false;
        if (!deferred_.storage_descriptor(storage.records.handle(), record_bytes, storage.set, error))
            return false;
    }
    const auto revision = deferred_.level_material_change();
    const bool rebuild_table = !storage.textures.set() ||
        (storage.material_revision != revision && deferred_.level_bindless_slots_changed(storage.texture_slots));
    if (rebuild_table)
    {
        if (!storage.textures.initialize_separate(device, get, level_bindless_image_capacity_,
                level_bindless_sampler_capacity_, error, window_.nvrhi_device()))
            return false;
        storage.texture_slots.clear();
        if (storage.stable_records)
            storage.uploaded_records.clear();
    }
    const bool stable_records = level_bindless_stable_records != 0;
    if (storage.stable_records != stable_records)
    {
        storage.texture_slots.clear();
        storage.uploaded_records.clear();
        storage.stable_records = stable_records;
    }
    storage.material_revision = revision;
    if (!deferred_.level_bindless_ready(deferred_.storage_layout(), storage.textures.capacity(),
            storage.textures.sampler_capacity(), targets_.depth_only()))
    {
        GameShaderResource* vertex{};
        if (!shader_resources_.shader("vk\\level_bindless.vs", GameShaderStage::Vertex, "main", 0, vertex, error))
            return false;
        GameShaderResource* wind{};
        std::string wind_error;
        if (!shader_resources_.shader("vk\\level_bindless_tree_w.vs", GameShaderStage::Vertex, "main", 0, wind, wind_error))
            wind = nullptr;
        DeferredPass::LevelVertices linked{};
        std::array<VkShaderModule, 16> fragments{};
        for (size_t i = 0; i < fragments.size(); ++i)
        {
            GameShaderResource* fragment{};
            const auto& variant = DeferredPass::level_bindless_variants[i];
            if (targets_.depth_only() && !variant.alpha_test) continue;
            std::string name = variant.bindless;
            if (targets_.depth_only()) name.insert(name.rfind(".ps"), "_depth");
            if (!shader_resources_.shader(name, GameShaderStage::Pixel, "main", 0, fragment, error))
                return false;
            fragments[i] = fragment->module.handle();
            if (!shader_resources_.linked_vertex(vertex, fragment, 0, linked.rigid[i], error) ||
                (wind && !shader_resources_.linked_vertex(wind, fragment, 0, linked.wind[i], error)))
                return false;
        }
        if (!deferred_.initialize_level_bindless(storage.textures.layout(), deferred_.storage_layout(),
                vertex->module.handle(), fragments, error, vertex_inputs::declared(vertex->reflection),
                storage.textures.capacity(), storage.textures.sampler_capacity(),
                wind ? wind->module.handle() : VK_NULL_HANDLE, wind ? vertex_inputs::declared(wind->reflection) : 0, targets_.depth_only(), linked))
            return false;
    }
    if (targets_.depth_only() && deferred_.needs_direct_level())
    {
        GameShaderResource* vertex{};
        if (!shader_resources_.shader("vk\\level_bindless.vs", GameShaderStage::Vertex, "main", 0, vertex, error))
            return false;
        GameShaderResource* wind{};
        std::string wind_error;
        if (!shader_resources_.shader("vk\\level_bindless_tree_w.vs", GameShaderStage::Vertex, "main", 0, wind, wind_error))
            wind = nullptr;
        DeferredPass::LevelVertices linked{};
        std::array<VkShaderModule, 16> fragments{};
        std::string shader_error, pipeline_error;
        for (size_t i = 0; i < fragments.size(); ++i)
        {
            std::string name = DeferredPass::level_bindless_variants[i].bindless;
            name.insert(name.rfind(".ps"), "_direct");
            GameShaderResource* fragment{};
            if (!shader_resources_.shader(name, GameShaderStage::Pixel, "main", 0, fragment, shader_error))
                break;
            fragments[i] = fragment->module.handle();
            if (!shader_resources_.linked_vertex(vertex, fragment, 0, linked.rigid[i], error) ||
                (wind && !shader_resources_.linked_vertex(wind, fragment, 0, linked.wind[i], error)))
                return false;
        }
        if (!deferred_.initialize_direct_level(storage.textures.layout(), fragments, pipeline_error, linked))
        {
            error = shader_error.empty() ? pipeline_error : shader_error;
            return false;
        }
    }
    if (level_bindless_cpu_records_.empty())
        level_bindless_cpu_records_.resize(max_records);
    if (!page)
    {
        frame = {};
        frame.next_page = [this, slot](DeferredPass::LevelBindlessFrame& current) {
            std::string page_error;
            return prepare_level_bindless(slot, current, page_error, current.page + 1);
        };
    }
    frame.textures = &storage.textures;
    frame.records = storage.set;
    frame.cpu_records = level_bindless_cpu_records_.data();
    frame.gpu_records = storage.records.mapped_data();
    frame.uploaded_records = &storage.uploaded_records;
    frame.texture_slots = &storage.texture_slots;
    frame.capacity = max_records;
    frame.record_use = nullptr;
    if (stable_records)
    {
        level_bindless_record_use_.assign(max_records, DeferredPass::LevelBindlessRecordUse::Unused);
        frame.record_use = level_bindless_record_use_.data();
    }
    frame.rebuilt_texture_table |= rebuild_table;
    return true;
}

void VulkanGameDevice::release_level_bindless()
{
    deferred_.release_level_bindless();
    for (auto& pages : level_bindless_storage_)
    {
        for (auto& storage : pages)
            deferred_.release_storage_descriptor(storage->set);
        pages.clear();
    }
    level_bindless_page_limit_ = 0;
    level_bindless_failed_ = false;
    level_bindless_cpu_records_.clear();
    level_bindless_record_use_.clear();
}

bool VulkanGameDevice::reload_game_shaders(std::string &error)
{
    const VkDevice device = window_.device();
    if (!device || !wait_idle())
    {
        error = "Vulkan shader reload needs an idle gameplay device";
        return false;
    }
    const auto get = window_.device_proc();
    const ShaderModuleDispatch shaders{proc<PFN_vkCreateShaderModule>(device, get, "vkCreateShaderModule"),
                                       proc<PFN_vkDestroyShaderModule>(device, get, "vkDestroyShaderModule")};
    DeferredShaderFactory factory;
    shader_resources_.clear();
    release_level_bindless();
    if (gpu_particle_graphics_)
    {
        gpu_particle_graphics_->clear_pipelines();
        gpu_particle_graphics_failed_ = false;
    }
    return factory.reload_game_pipelines(device, shaders, deferred_, shader_resources_, error);
}

bool VulkanGameDevice::create_ui_scene_sets(std::string &error)
{
    const auto &frame = window_.frame();
    const bool native_ui = frame.presentation_render_pass() != VK_NULL_HANDLE;
    if (native_ui && !ui_snapshot_targets_.initialize(window_.physical().handle, window_.device(),
            frame.composite_format(), frame.presentation_extent(), static_cast<uint32_t>(frame.image_count()),
            window_.physical().memory, frame_dispatch_, buffer_upload_.buffer, error, true))
        return false;
    ui_scene_sets_.resize(window_.frame().image_count());
    ui_depth_sets_.resize(window_.frame().image_count());
    for (uint32_t i = 0; i < ui_scene_sets_.size(); ++i)
        if (!ui_pass_.create_ui_texture_set(
                native_ui ? ui_snapshot_targets_.refraction(i) : water_targets_.refraction(i),
                targets_.sampler(), ui_scene_sets_[i],
                error, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) ||
            !ui_pass_.create_ui_texture_set(targets_.sampled_depth_view(i), targets_.sampler(), ui_depth_sets_[i],
                                            error, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL))
            return false;
    return true;
}

void VulkanGameDevice::release_ui_scene_sets()
{
    window_.frame().set_display_output_recorder(nullptr, nullptr);
    display_output_passes_.clear();
    display_grade_passes_.clear();
    for (auto &set : ui_scene_sets_)
        ui_pass_.release_ui_texture_set(set);
    ui_scene_sets_.clear();
    for (auto &set : ui_depth_sets_)
        ui_pass_.release_ui_texture_set(set);
    ui_depth_sets_.clear();
    ui_snapshot_targets_.destroy();
}

bool VulkanGameDevice::create_forward_targets(std::string &error)
{
    release_forward_targets();
    const auto &frame = window_.frame();
    forward_buffers_.resize(frame.image_count());
    const VkDeviceSize bytes = targets_.depth_only() ? ForwardShadowOffset + sizeof(ForwardShadowUniform) :
        sizeof(ForwardLightUniform);
    if (targets_.depth_only()) forward_extra_buffers_.resize(frame.image_count());
    for (uint32_t i = 0; i < frame.image_count(); ++i)
        if (!forward_buffers_[i].initialize(window_.device(), bytes,
                                            VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
                                                (targets_.depth_only() ? VK_BUFFER_USAGE_STORAGE_BUFFER_BIT : 0u),
                                            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                            window_.physical().memory, buffer_upload_.buffer, error) ||
            !deferred_.forward_set(i, forward_buffers_[i].handle(), error))
        {
            release_forward_targets();
            return false;
        }
    return true;
}

bool VulkanGameDevice::create_water_sets(std::string& error)
{
    const auto& frame = window_.frame();
    for (uint32_t i = 0; i < frame.image_count(); ++i)
        if (!deferred_.water_set(i, water_targets_.refraction(i), water_targets_.distortion_field(i),
                targets_.sampled_depth_view(i), textures_.sampler(), targets_.sampler(),
                water_targets_.uniform(i), error))
            return false;
    error.clear();
    return true;
}

void VulkanGameDevice::release_forward_targets()
{
    deferred_.release_forward_sets();
    forward_extra_buffers_.clear();
    forward_buffers_.clear();
}

bool VulkanGameDevice::create_postprocess(std::string &error)
{
    postprocess_passes_.clear();
    spatial_fxaa_passes_.clear();
    spatial_fxaa_composite_passes_.clear();
    spatial_fxaa_present_passes_.clear();
    temporal_upscale_passes_.clear();
    fsr3_upscale_passes_.clear();
    fsr3_upscaler_.reset_for_reinitialize();
    temporal_upscale_ = false;
    sun_shaft_passes_.clear();
    bloom_bright_passes_.clear();
    bloom_upsample_passes_.clear();
    display_grade_passes_.clear();
    exposure_.destroy();
    temporal_.destroy();
    auto &frame = window_.frame();
    frame.set_display_output_recorder(nullptr, nullptr);
    display_output_passes_.clear();
    const auto device = window_.device();
    const auto get = window_.device_proc();
    const auto &physical = window_.physical();
    if ((physical.graphics_queue_flags & VK_QUEUE_COMPUTE_BIT) && frame.postprocess_mip_levels() > 1)
    {
        std::vector<VkImageView> scene_views;
        for (size_t i = 0; i < frame.image_count(); ++i)
            scene_views.push_back(frame.postprocess_base_view(i));
        if (!exposure_.initialize(physical.handle, device, get, scene_views, physical.memory,
                frame_dispatch_, pipeline_cache_.handle(), error, &frame.image_pool(), frame.image_sharing()))
        {
            Msg("! [renderer-vulkan] temporal exposure unavailable: %s", error.c_str());
            error.clear();
        }
        else if (!frame.attach_temporal_exposure(exposure_.image(),
                TemporalExposure::record_callback, TemporalExposure::history_valid_callback,
                &exposure_, error))
            return false;
    }
#if defined(XRAY_HAS_FSR3)
    if (fsr3_upscaler_.frame_generation_active() &&
        (effective_spatial_upscaler() != 3 || !motion_.ready()))
    {
        error = "FSR frame generation requires the FSR 3.1 upscaler and motion vectors";
        return false;
    }
    if (effective_spatial_upscaler() == 3 && motion_.ready())
    {
        std::vector<VkImage> color_images, depth_images, motion_images;
        for (uint32_t i = 0; i < frame.image_count(); ++i)
        {
            color_images.push_back(frame.postprocess_image(i));
            depth_images.push_back(targets_.sampled_depth_image(i));
            motion_images.push_back(motion_.image(i));
        }
        if (fsr3_upscaler_.initialize(window_.instance(), window_.instance_proc(),
                physical.handle, device, get, window_.api_version(),
                frame_dispatch_.get_format_properties, frame.extent(), frame.presentation_extent(),
                frame.scene_format(), frame.scene_format(), frame.depth_format(), motion_.format(),
                frame.postprocess_mip_levels(), color_images, depth_images, motion_images,
                frame.image_pool(), error, frame.image_sharing()))
        {
            std::vector<VkImage> output_images;
            for (uint32_t i = 0; i < frame.image_count(); ++i)
                output_images.push_back(fsr3_upscaler_.output_image(i));
            if (!frame.attach_fsr3_upscale(output_images, motion_images,
                    Fsr3Upscaler::record_callback, Fsr3Upscaler::active_callback,
                    &fsr3_upscaler_, error))
            {
                if (fsr3_upscaler_.frame_generation_active())
                    return false;
                Msg("! [renderer-vulkan] FSR3 frame graph unavailable; using temporal fallback: %s",
                    error.c_str());
                fsr3_upscaler_.destroy();
                error.clear();
            }
            else
                Msg("[renderer-vulkan] fsr3.upscaler.ready render=%ux%u display=%ux%u",
                    frame.extent().width, frame.extent().height,
                    frame.presentation_extent().width, frame.presentation_extent().height);
        }
        else
        {
            if (fsr3_upscaler_.frame_generation_active())
                return false;
            Msg("! [renderer-vulkan] FSR3 unavailable; using temporal fallback: %s", error.c_str());
            error.clear();
        }
    }
#endif
    if (motion_.ready() && frame.postprocess_mip_levels() > 1)
    {
        std::vector<VkImageView> scene_views, motion_views, depth_views;
        std::vector<VkImage> motion_images;
        for (uint32_t i = 0; i < frame.image_count(); ++i)
        {
            scene_views.push_back(frame.temporal_scene_view(i));
            motion_views.push_back(motion_.view(i));
            depth_views.push_back(targets_.sampled_depth_view(i));
            motion_images.push_back(motion_.image(i));
        }
        const VkExtent2D scene_extent = frame.extent(), output_extent = frame.presentation_extent();
        const bool upscale = ((effective_spatial_upscaler() == 2 ||
            (effective_spatial_upscaler() == 3 && !fsr3_upscaler_.ready()) ||
            (Core.Params && strstr(Core.Params, "-vk-temporal-upscale")))) &&
            (scene_extent.width < output_extent.width || scene_extent.height < output_extent.height);
        VkExtent2D history_extent = upscale ? output_extent : scene_extent;
        bool ready = temporal_.initialize(physical.handle, device, get, history_extent, scene_views,
                motion_views, depth_views, physical.memory, frame_dispatch_, pipeline_cache_.handle(),
                error, &frame.image_pool(), motion_.format() == VK_FORMAT_R16G16B16A16_SFLOAT, false,
                upscale, frame.image_sharing());
        if (!ready && upscale)
        {
            Msg("! [renderer-vulkan] temporal upscaling unavailable, trying scene-resolution TAA: %s", error.c_str());
            history_extent = scene_extent;
            ready = temporal_.initialize(physical.handle, device, get, history_extent, scene_views,
                motion_views, depth_views, physical.memory, frame_dispatch_, pipeline_cache_.handle(),
                error, &frame.image_pool(), motion_.format() == VK_FORMAT_R16G16B16A16_SFLOAT,
                false, false, frame.image_sharing());
        }
        temporal_upscale_ = ready && upscale && history_extent.width == output_extent.width && history_extent.height == output_extent.height;
        if (!ready)
        {
            Msg("! [renderer-vulkan] temporal resolve unavailable: %s", error.c_str());
            error.clear();
        }
        else if (!frame.attach_temporal_resolve({temporal_.image(0), temporal_.image(1)},
                motion_images, TemporalResolve::record_callback, TemporalResolve::active_callback,
                TemporalResolve::output_slot_callback, &temporal_, error, history_extent))
            return false;
        else if (frame.temporal_scene_view(0) != frame.postprocess_base_view(0))
            Msg("[renderer-vulkan] temporal resolve samples the scene color target directly");
    }
    if (motion_.ready())
    {
        std::vector<VkImage> motion_images;
        for (uint32_t i = 0; i < frame.image_count(); ++i)
            motion_images.push_back(motion_.image(i));
        if (!frame.attach_postprocess_motion(motion_images, error))
            return false;
    }
    ScreenCopyDispatch dispatch;
    ShaderModuleDispatch modules{proc<PFN_vkCreateShaderModule>(device, get, "vkCreateShaderModule"),
                                 proc<PFN_vkDestroyShaderModule>(device, get, "vkDestroyShaderModule")};
    ShaderModule vertex, composite_vertex, fragment, bright_fragment, upsample_fragment, sun_shaft_fragment;
    if (!load_screen_copy_dispatch(device, get, dispatch, error) || !dispatch.cmd_push_constants ||
        !vertex.initialize(device, modules, postprocess_shaders::Vertex, sizeof(postprocess_shaders::Vertex), error) ||
        !composite_vertex.initialize(device, modules, postprocess_shaders::CompositeVertex,
            sizeof(postprocess_shaders::CompositeVertex), error) ||
        !fragment.initialize(device, modules, postprocess_shaders::Fragment, sizeof(postprocess_shaders::Fragment),
                             error) ||
        !bright_fragment.initialize(device, modules, postprocess_shaders::BrightFragment,
            sizeof(postprocess_shaders::BrightFragment), error) ||
        !upsample_fragment.initialize(device, modules, postprocess_shaders::UpsampleFragment,
            sizeof(postprocess_shaders::UpsampleFragment), error) ||
        !sun_shaft_fragment.initialize(device, modules, postprocess_shaders::SunShaftsFragment,
            sizeof(postprocess_shaders::SunShaftsFragment), error))
    {
        if (error.empty())
            error = "Vulkan postprocess requires push constants";
        return false;
    }
    ShaderModule display_fragment;
    if (frame.display_output_pass())
    {
        if (frame.hdr10_active())
        {
            std::vector<uint8_t> bytes;
            if (!read_engine_shader("vk/hdr10_output.ps.spv", bytes, error) ||
                !display_fragment.initialize_bytes(device, modules, bytes.data(), bytes.size(), error))
                return false;
        }
        else
        {
            Msg("[renderer-vulkan] presentation SDR via offscreen color (surface has no transfer source)");
            if (!display_fragment.initialize(device, modules, postprocess_shaders::SpatialPresentFragment,
                    sizeof(postprocess_shaders::SpatialPresentFragment), error))
                return false;
        }
    }
    dispatch.pipeline_cache = pipeline_cache_.handle();
    dispatch.scene_color = frame.composite_format();
    if (auto* rhi = window_.nvrhi_device())
        dispatch.deferred_pipelines = rhi_commands::makeDeferredPipelines(*rhi);
    // Composite, shafts and bright pass, then one set per bloom upsample
    // and one per optional reconstruction or output pass.
    const uint32_t sets_per_image = 3u + (frame.bloom_mip_levels() ? frame.bloom_mip_levels() - 1 : 0) +
        (fsr3_upscaler_.ready() ? 1u : 0u) + (temporal_upscale_ ? 2u : 0u) +
        (frame.presentation_render_pass() ? 1u : 0u) + (display_fragment.handle() ? 1u : 0u);
    if (!dispatch.reserve(device, uint32_t(frame.image_count()) * sets_per_image, error))
        return false;
    auto bloom_dispatch = dispatch;
    bloom_dispatch.scene_color = frame.bloom_format();
    auto output_dispatch = dispatch;
    output_dispatch.scene_color = frame.format();
    for (size_t i = 0; i < frame.image_count(); ++i)
    {
        auto pass = std::make_unique<ScreenCopyPass>();
        if (!pass->initialize(device, frame.composite_render_pass(), frame.postprocess_view(i), textures_.clamp_sampler(),
                              composite_vertex.handle(), fragment.handle(), dispatch, error, false, true))
        {
            postprocess_passes_.clear();
            return false;
        }
        pass->set_color_maps(color_map_views_[0], color_map_views_[1]);
        pass->set_bloom_view(frame.bloom_view(i));
        pass->set_depth_view(targets_.sampled_depth_view(i), targets_.sampler());
        if (motion_.ready()) pass->set_motion_view(motion_.view(static_cast<uint32_t>(i)));
        if (exposure_.ready())
            pass->set_exposure_view(exposure_.view(), exposure_.sampler());
        postprocess_passes_.push_back(std::move(pass));
        if (fsr3_upscaler_.ready())
        {
            auto fsr3_pass = std::make_unique<ScreenCopyPass>();
            if (!fsr3_pass->initialize(device, frame.composite_render_pass(),
                    fsr3_upscaler_.output_view(static_cast<uint32_t>(i)), textures_.clamp_sampler(),
                    composite_vertex.handle(), fragment.handle(), dispatch, error))
                return false;
            fsr3_pass->set_color_maps(color_map_views_[0], color_map_views_[1]);
            fsr3_pass->set_bloom_view(frame.bloom_view(i));
            fsr3_pass->set_depth_view(targets_.sampled_depth_view(static_cast<uint32_t>(i)), targets_.sampler());
            if (motion_.ready()) fsr3_pass->set_motion_view(motion_.view(static_cast<uint32_t>(i)));
            if (exposure_.ready()) fsr3_pass->set_exposure_view(exposure_.view(), exposure_.sampler());
            fsr3_upscale_passes_.push_back(std::move(fsr3_pass));
        }
        if (temporal_upscale_)
        {
            temporal_upscale_passes_.emplace_back();
            for (uint32_t slot = 0; slot < 2; ++slot)
            {
                auto highres = std::make_unique<ScreenCopyPass>();
                if (!highres->initialize(device, frame.composite_render_pass(), temporal_.view(slot), textures_.clamp_sampler(),
                        composite_vertex.handle(), fragment.handle(), dispatch, error)) return false;
                highres->set_color_maps(color_map_views_[0], color_map_views_[1]);
                highres->set_bloom_view(frame.bloom_view(i));
                highres->set_depth_view(targets_.sampled_depth_view(i), targets_.sampler());
                if (motion_.ready()) highres->set_motion_view(motion_.view(static_cast<uint32_t>(i)));
                if (exposure_.ready()) highres->set_exposure_view(exposure_.view(), exposure_.sampler());
                temporal_upscale_passes_.back()[slot] = std::move(highres);
            }
        }
        auto sun_shafts = std::make_unique<ScreenCopyPass>();
        if (!sun_shafts->initialize(device, frame.composite_render_pass(), frame.postprocess_view(i),
                textures_.sampler(), vertex.handle(), sun_shaft_fragment.handle(), dispatch, error, true))
            return false;
        sun_shafts->set_depth_view(targets_.sampled_depth_view(i), targets_.sampler());
        sun_shaft_passes_.push_back(std::move(sun_shafts));
        auto bright = std::make_unique<ScreenCopyPass>();
        if (!bright->initialize(device, frame.bloom_render_pass(), frame.postprocess_base_view(i),
                textures_.sampler(), vertex.handle(), bright_fragment.handle(), bloom_dispatch, error))
        {
            postprocess_passes_.clear();
            bloom_bright_passes_.clear();
            return false;
        }
        bloom_bright_passes_.push_back(std::move(bright));
        bloom_upsample_passes_.emplace_back();
        for (uint32_t mip = 0; mip + 1 < frame.bloom_mip_levels(); ++mip)
        {
            auto upsample = std::make_unique<ScreenCopyPass>();
            if (!upsample->initialize(device, frame.bloom_upsample_render_pass(),
                    frame.bloom_level_view(i, mip + 1), textures_.sampler(), vertex.handle(),
                    upsample_fragment.handle(), bloom_dispatch, error, true))
                return false;
            bloom_upsample_passes_.back().push_back(std::move(upsample));
        }
        if (frame.presentation_render_pass())
        {
            auto display = std::make_unique<ScreenCopyPass>();
            if (!display->initialize(device, frame.presentation_render_pass(), ui_snapshot_targets_.refraction(i),
                    textures_.clamp_sampler(), composite_vertex.handle(), fragment.handle(), dispatch, error))
                return false;
            display->set_bloom_view(frame.bloom_view(i));
            display_grade_passes_.push_back(std::move(display));
        }
        if (display_fragment.handle())
        {
            auto output = std::make_unique<ScreenCopyPass>();
            if (!output->initialize(device, frame.display_output_pass(), frame.composite_view(static_cast<uint32_t>(i)),
                    textures_.clamp_sampler(), vertex.handle(), display_fragment.handle(), output_dispatch, error))
                return false;
            display_output_passes_.push_back(std::move(output));
        }
    }
    if (!display_output_passes_.empty())
        frame.set_display_output_recorder(record_display_output, this);
#if defined(__ANDROID__)
    const auto scene_extent = frame.extent(), output_extent = frame.presentation_extent();
    // Balance the extra color write and read against the number of display
    // pixels that would otherwise run the FXAA filter.
    if (uint64_t{scene_extent.width} * scene_extent.height <=
        uint64_t{output_extent.width} * output_extent.height / 2)
    {
        std::string fxaa_error;
        ShaderModule fxaa, present;
        if (fxaa.initialize(device, modules, postprocess_shaders::SpatialFxaaFragment,
                sizeof(postprocess_shaders::SpatialFxaaFragment), fxaa_error) &&
            present.initialize(device, modules, postprocess_shaders::SpatialPresentFragment,
                sizeof(postprocess_shaders::SpatialPresentFragment), fxaa_error) &&
            frame.create_spatial_fxaa_targets(fxaa_error) &&
            dispatch.reserve(device, uint32_t(frame.image_count()) * 3u, fxaa_error))
        {
            bloom_dispatch.page = dispatch.page;
            for (uint32_t i = 0; i < frame.image_count(); ++i)
            {
                auto filter = std::make_unique<ScreenCopyPass>();
                auto composite = std::make_unique<ScreenCopyPass>();
                auto output = std::make_unique<ScreenCopyPass>();
                if (!filter->initialize(device, frame.bloom_render_pass(), frame.postprocess_base_view(i),
                        textures_.clamp_sampler(), composite_vertex.handle(), fxaa.handle(), bloom_dispatch, fxaa_error) ||
                    !composite->initialize(device, frame.composite_render_pass(), frame.spatial_fxaa_view(i),
                        textures_.clamp_sampler(), composite_vertex.handle(), fragment.handle(), dispatch, fxaa_error, false, true) ||
                    !output->initialize(device, frame.composite_render_pass(), frame.spatial_fxaa_view(i),
                        textures_.clamp_sampler(), vertex.handle(), present.handle(), dispatch, fxaa_error))
                    break;
                filter->set_depth_view(targets_.sampled_depth_view(i), targets_.sampler());
                filter->set_bloom_view(frame.bloom_view(i));
                filter->set_exposure_view(exposure_.ready() ? exposure_.view() : frame.bloom_view(i),
                    exposure_.ready() ? exposure_.sampler() : textures_.clamp_sampler());
                composite->set_color_maps(color_map_views_[0], color_map_views_[1]);
                composite->set_bloom_view(frame.bloom_view(i));
                composite->set_depth_view(targets_.sampled_depth_view(i), targets_.sampler());
                if (motion_.ready()) composite->set_motion_view(motion_.view(i));
                if (exposure_.ready()) composite->set_exposure_view(exposure_.view(), exposure_.sampler());
                spatial_fxaa_passes_.push_back(std::move(filter));
                spatial_fxaa_composite_passes_.push_back(std::move(composite));
                spatial_fxaa_present_passes_.push_back(std::move(output));
            }
            if (spatial_fxaa_composite_passes_.size() != frame.image_count())
            {
                spatial_fxaa_composite_passes_.clear();
                spatial_fxaa_present_passes_.clear();
                spatial_fxaa_passes_.clear();
                frame.destroy_spatial_fxaa_targets();
            }
        }
        if (!fxaa_error.empty())
            Msg("! [renderer-vulkan] scene-resolution FXAA unavailable: %s", fxaa_error.c_str());
    }
#endif
    return true;
}

void VulkanGameDevice::record_display_output(const FrameRecordingContext& frame, void* user)
{
    auto& self = *static_cast<VulkanGameDevice*>(user);
    auto& pass = *self.display_output_passes_[frame.image_index];
    if (!self.window_.frame().hdr10_active())
    {
        pass.record(frame);
        return;
    }
    const float peak = std::clamp(std::isfinite(hdr_peak_nits) ? hdr_peak_nits : 1000.f, 80.f, 10000.f);
    const float white = std::clamp(std::isfinite(hdr_paper_white_nits) ? hdr_paper_white_nits : 203.f, 80.f, peak);
    const float black = std::clamp(std::isfinite(hdr_black_nits) ? hdr_black_nits : 0.f, 0.f, white - 1.f);
    self.window_.frame().update_hdr_metadata(white, peak, black);
    const bool menu_active = g_pGamePersistent && g_pGamePersistent->m_pMainMenu &&
        g_pGamePersistent->m_pMainMenu->IsActive();
    // Keep controls visible while showing a compact calibration strip.
    const bool calibration_controls_visible = menu_active || (Console && Console->bVisible);
    const int pattern = hdr_calibration_pattern == 0 ? 0 : calibration_controls_visible ? 2 : 1;
    pass.set_hdr_calibration(white, peak, black, pattern);
    pass.record(frame);
}

void VulkanGameDevice::set_postprocess(const PostProcessConstants &params, std::string first, std::string second)
{
    postprocess_params_ = params;
    postprocess_params_.grade[3] = tonemap_enabled ? tonemap_amount : 0.f;
    postprocess_params_.color_map[2] = tonemap_middlegray;
    color_map_names_[0] = std::move(first);
    color_map_names_[1] = std::move(second);
}

bool VulkanGameDevice::refresh_color_maps(std::string &error)
{
    if (color_map_names_[0] == active_map_names_[0] && color_map_names_[1] == active_map_names_[1])
        return true;
    // Descriptor writes and texture eviction must wait for previous submissions.
    if (!wait_idle())
    {
        error = "could not wait for previous frames before changing postprocess color maps";
        return false;
    }

    VkImageView replacements[2]{};
    for (size_t i = 0; i < 2; ++i)
        if (!color_map_names_[i].empty() && !textures_.environment(color_map_names_[i], replacements[i], error))
        {
            for (auto view : replacements)
                if (view)
                    textures_.release_environment(view);
            return false;
        }
    if (!textures_.finish_uploads())
    {
        for (auto view : replacements)
            if (view)
                textures_.release_environment(view);
        error = "could not upload Vulkan postprocess color maps";
        return false;
    }
    for (auto &pass : postprocess_passes_)
        pass->set_color_maps(replacements[0], replacements[1]);
    for (auto &pass : spatial_fxaa_composite_passes_)
        pass->set_color_maps(replacements[0], replacements[1]);
    for (auto& pair : temporal_upscale_passes_)
        for (auto& pass : pair) pass->set_color_maps(replacements[0], replacements[1]);
    for (auto& pass : fsr3_upscale_passes_)
        pass->set_color_maps(replacements[0], replacements[1]);
    for (auto view : color_map_views_)
        if (view)
            textures_.release_environment(view);
    std::copy_n(replacements, 2, color_map_views_);
    std::copy_n(color_map_names_, 2, active_map_names_);
    return true;
}

void VulkanGameDevice::detach_color_maps_for_asset_reload()
{
    for (auto &pass : postprocess_passes_)
        pass->set_color_maps(VK_NULL_HANDLE, VK_NULL_HANDLE);
    for (auto &pass : spatial_fxaa_composite_passes_)
        pass->set_color_maps(VK_NULL_HANDLE, VK_NULL_HANDLE);
    for (auto &pair : temporal_upscale_passes_)
        for (auto &pass : pair)
            pass->set_color_maps(VK_NULL_HANDLE, VK_NULL_HANDLE);
    for (auto &pass : fsr3_upscale_passes_)
        pass->set_color_maps(VK_NULL_HANDLE, VK_NULL_HANDLE);
    for (auto view : color_map_views_)
        if (view)
            textures_.release_environment(view);
    color_map_views_[0] = color_map_views_[1] = VK_NULL_HANDLE;
    active_map_names_[0].clear();
    active_map_names_[1].clear();
}

bool VulkanGameDevice::refresh_color_maps_after_asset_reload(std::string &error)
{
    return refresh_color_maps(error);
}

bool VulkanGameDevice::update_rain_shadow_resolution(std::string& error)
{
    if (!window_.device() || !window_.frame().image_count())
    {
        error = "rain shadow resize requires an initialized Vulkan frame";
        return false;
    }
    const auto& physical = window_.physical();
    const uint32_t requested = rain_shadow_target_size(physical.properties.limits);
    if (requested == rain_shadows_.size())
    {
        error.clear();
        return true;
    }
    if (!wait_idle())
    {
        error = "could not wait for Vulkan frames before rain shadow resize";
        return false;
    }
    FrameImagePool* image_pool = window_.frame().image_pool().initialized() ?
        &window_.frame().image_pool() : nullptr;
    SunShadowTargets replacement;
    if (!replacement.initialize(window_.device(), window_.frame().depth_format(),
            static_cast<uint32_t>(window_.frame().image_count()), physical.memory, frame_dispatch_,
            buffer_upload_.buffer, create_sampler_, destroy_sampler_, error, image_pool, requested,
            proc<PFN_vkGetRenderAreaGranularity>(window_.device(), window_.device_proc(), "vkGetRenderAreaGranularity")))
    {
        Msg("! [renderer-vulkan] rain shadow resolution %u unavailable; retaining %u: %s",
            requested, rain_shadows_.size(), error.c_str());
        dynamic_wet_surfaces_resolution = static_cast<int>(rain_shadows_.size());
        error.clear();
        return true;
    }
    rain_shadows_.swap(replacement);
    deferred_.set_rain_shadow_pass(rain_shadows_.render_pass());
    targets_.bind_rain_shadow(deferred_, rain_shadows_);
    targets_.prepare_combined_lighting(window_.frame(), deferred_, shader_resources_, window_.device_proc(),
        sun_shadows_, rain_shadows_);
    Msg("[renderer-vulkan] rain shadow resolution=%u", rain_shadows_.size());
    error.clear();
    return true;
}

bool VulkanGameDevice::needs_model_shadow_casters() const
{
    // VSM and ray queries also consume the off-camera model list.
    return sun_shadow_draws_enabled(Core.Params) ||
        effective_local_shadow_budget(point_shadow_budget) > 0 ||
        effective_local_shadow_budget(spot_shadow_budget) > 0 ||
        vsm_frames_.count() || ray_queries_ || wet_surface_rain_density() > 1e-4f;
}

void VulkanGameDevice::queue_model(GpuModel &model, IKinematics *skeleton, const float (&mvp)[16], bool hud,
                                   float sort_distance, const void *instance, float lod, const Fmatrix *world,
                                   const float *hemi_faces, bool shadow_only, const Fsphere *shadow_bounds,
                                   float opacity, bool casts_shadow, bool first_person_geometry)
{
    ModelDraw draw;
    draw.model = &model;
    if (shadow_bounds && std::isfinite(shadow_bounds->P.x) && std::isfinite(shadow_bounds->P.y) &&
        std::isfinite(shadow_bounds->P.z) && std::isfinite(shadow_bounds->R) && shadow_bounds->R > 0.f)
    {
        draw.shadow_sphere = {shadow_bounds->P.x, shadow_bounds->P.y, shadow_bounds->P.z, shadow_bounds->R};
        draw.has_shadow_sphere = true;
    }
    draw.instance = instance;
    draw.skeleton = skeleton;
    std::copy_n(mvp, 16, draw.mvp.data());
    if (!hud && temporal_jitter_active_)
        apply_temporal_jitter(draw.mvp.data(), temporal_jitter_ndc_);
    const Fmatrix &rotation = world ? *world : Fidentity;
    std::memcpy(draw.world.data(), &rotation, sizeof(rotation));
    if (!hud && !shadow_only)
        draw.has_previous_mvp = object_motion_.stage(
            {ObjectMotionHistory::Kind::Model, instance, &model, 0},
            draw.mvp, draw.previous_mvp, &draw.world, &draw.moved);
    draw.normal_rows = {rotation.i.x, rotation.j.x, rotation.k.x, -1.f,         rotation.i.y, rotation.j.y,
                        rotation.k.y, 0.f,          rotation.i.z, rotation.j.z, rotation.k.z, 0.f};
    if (hemi_faces && std::all_of(hemi_faces, hemi_faces + 6, [](float value) { return std::isfinite(value); }))
    {
        draw.normal_rows[3] = std::clamp(hemi_faces[VulkanShaderHemiFaceOrder[0]], 0.f, 1.f);
        draw.normal_rows[7] = std::clamp(hemi_faces[VulkanShaderHemiFaceOrder[1]], 0.f, 1.f);
        draw.normal_rows[11] = std::clamp(hemi_faces[VulkanShaderHemiFaceOrder[2]], 0.f, 1.f);
        for (unsigned face = 0; face < 3; ++face)
            draw.hemi_negative[face] = std::clamp(hemi_faces[VulkanShaderHemiFaceOrder[face + 3]], 0.f, 1.f);
    }
    draw.sort_distance = std::isfinite(sort_distance) ? std::max(sort_distance, 0.f) : 0.f;
    draw.lod = lod;
    draw.opacity = std::clamp(opacity, 0.f, 1.f);
    draw.hud = hud;
    draw.first_person_geometry = hud && first_person_geometry;
    if (!shadow_only)
        model_draws_.push_back(draw);
    if (!hud && casts_shadow)
    {
        const auto range = shadow_draw_lookup_.equal_range(draw.model);
        for (auto it = range.first; it != range.second; ++it)
        {
            const auto &other = shadow_model_draws_[it->second];
            if (other.skeleton == draw.skeleton && other.world == draw.world)
                return;
        }
        shadow_draw_lookup_.emplace(draw.model, shadow_model_draws_.size());
        shadow_model_draws_.push_back(draw);
    }
}

void VulkanGameDevice::queue_particle(IRenderVisual *visual, const float (&mvp)[16], const Fvector &right,
                                      const Fvector &up, bool hud, float distance)
{
    ParticleDraw draw;
    draw.visual = visual;
    std::copy_n(mvp, 16, draw.mvp.data());
    if (!hud && temporal_jitter_active_)
        apply_temporal_jitter(draw.mvp.data(), temporal_jitter_ndc_);
    draw.right = right;
    draw.up = up;
    draw.hud = hud;
    draw.sort_distance = std::isfinite(distance) ? std::max(distance, 0.f) : 0.f;
    particle_draws_.push_back(draw);
}

void VulkanGameDevice::discard_model_draws(const void *instance)
{
    object_motion_.forget_instance(instance);
    particle_draws_.erase(std::remove_if(particle_draws_.begin(), particle_draws_.end(),
                                         [instance](const ParticleDraw &draw) { return draw.visual == instance; }),
                          particle_draws_.end());
    model_draws_.erase(std::remove_if(model_draws_.begin(), model_draws_.end(),
                                      [instance](const ModelDraw &draw) { return draw.instance == instance; }),
                       model_draws_.end());
    shadow_model_draws_.erase(std::remove_if(shadow_model_draws_.begin(), shadow_model_draws_.end(),
                                             [instance](const ModelDraw &draw) { return draw.instance == instance; }),
                              shadow_model_draws_.end());
    shadow_caster_bounds_.clear();
    shadow_draw_lookup_.clear();
    for (size_t i = 0; i < shadow_model_draws_.size(); ++i)
        shadow_draw_lookup_.emplace(shadow_model_draws_[i].model, i);
    const size_t previous_level_count = level_draws_.size();
    level_draws_.erase(std::remove_if(level_draws_.begin(), level_draws_.end(),
                                      [instance](const LevelDraw &draw) { return draw.instance == instance; }),
                       level_draws_.end());
    if (level_draws_.size() == previous_level_count)
        return;
    // Erasure shifts vector indices. Rebuild before another submission can
    // consult the deduplication table in this same frame.
    level_draw_lookup_.clear();
    for (size_t index = 0; index < level_draws_.size(); ++index)
        level_draw_lookup_.emplace(level_draws_[index].index, index);
}

void VulkanGameDevice::queue_level_visual(uint32_t index, const float (&mvp)[16], bool hud, float sort_distance,
                                          const void *instance, float lod, const Fmatrix* world,
                                          const std::array<float, 4>* portal_opening)
{
    constexpr std::array<float, 4> full_screen{-1.f, -1.f, 1.f, 1.f};
    if (portal_opening && *portal_opening == full_screen)
        portal_opening = nullptr;
    std::array<float, 16> render_mvp{};
    std::copy_n(mvp, 16, render_mvp.begin());
    if (!hud && temporal_jitter_active_)
        apply_temporal_jitter(render_mvp.data(), temporal_jitter_ndc_);
    const auto existing = level_draw_lookup_.equal_range(index);
    for (auto it = existing.first; it != existing.second; ++it)
    {
        LevelDraw &draw = level_draws_[it->second];
        if (draw.hud == hud && draw.instance == instance && draw.mvp == render_mvp)
        {
            // An unrestricted submission of the same root needs all of it.
            if (!portal_opening)
                draw.portal_opening.reset();
            else if (draw.portal_opening)
            {
                auto& current = *draw.portal_opening;
                current = {std::min(current[0], (*portal_opening)[0]), std::min(current[1], (*portal_opening)[1]),
                    std::max(current[2], (*portal_opening)[2]), std::max(current[3], (*portal_opening)[3])};
            }
            return;
        }
    }

    LevelDraw draw;
    draw.index = index;
    draw.instance = instance;
    draw.mvp = render_mvp;
    if (portal_opening)
        draw.portal_opening = *portal_opening;
    if (!hud)
    {
        ObjectMotionHistory::Matrix world_matrix{};
        if (world) std::memcpy(world_matrix.data(), world, sizeof(world_matrix));
        draw.has_previous_mvp = object_motion_.stage(
            {ObjectMotionHistory::Kind::LevelVisual, instance, nullptr, index},
            draw.mvp, draw.previous_mvp, &world_matrix, &draw.moved);
    }
    draw.sort_distance = std::isfinite(sort_distance) ? std::max(sort_distance, 0.f) : 0.f;
    draw.lod = lod;
    draw.hud = hud;
    level_draws_.push_back(draw);
    level_draw_lookup_.emplace(index, level_draws_.size() - 1);
}

void VulkanGameDevice::reset_temporal_sampling()
{
    temporal_.reset_history();
    fsr3_upscaler_.reset_history();
    temporal_sample_index_ = 0;
    history_.publish(HistorySource::Taa, 0);
    history_.publish(HistorySource::Fsr, 0);
}

void VulkanGameDevice::begin_frame()
{
    shadow_caster_bounds_.clear();
    if (frame_buffer_pool_.initialized())
        frame_buffer_pool_.tick();
    object_motion_.begin_frame();
    const VkExtent2D extent = window_.frame().extent();
    float jitter_x = 0.f, jitter_y = 0.f;
    const bool fsr3_selected = effective_spatial_upscaler() == 3 && extent.width && extent.height &&
        fsr3_upscaler_.matches_render_extent(extent) &&
        fsr3_upscaler_.jitter_offset(temporal_jitter_uses_fsr_ ? temporal_sample_index_ : 0u, jitter_x, jitter_y) &&
        std::isfinite(jitter_x) && std::isfinite(jitter_y);
    if (temporal_jitter_uses_fsr_ != fsr3_selected)
    {
        reset_temporal_sampling();
        temporal_jitter_uses_fsr_ = fsr3_selected;
    }
    temporal_jitter_active_ = fsr3_selected ||
        ((effective_antialiasing() == 2 || effective_spatial_upscaler() == 2 || effective_spatial_upscaler() == 3) && temporal_.ready());
    temporal_jitter_ndc_ = {};
    if (fsr3_selected)
    {
        temporal_jitter_ndc_ = {2.f * jitter_x / float(extent.width),
            -2.f * jitter_y / float(extent.height)};
        fsr3_upscaler_.set_jitter(jitter_x, jitter_y);
    }
    else if (temporal_jitter_active_)
        temporal_jitter_ndc_ = temporal_jitter_ndc(temporal_sample_index_, window_.frame().extent());
    temporal_.set_jitter(temporal_jitter_ndc_[0] * .5f, -temporal_jitter_ndc_[1] * .5f);
    discard_scene_draws();
    light_snapshots_.clear();
    ui_.reset_frame();
    weather_set_ = VK_NULL_HANDLE;
}

VkDescriptorSet VulkanGameDevice::glow_texture(const std::string &name)
{
    if (name.empty())
        return VK_NULL_HANDLE;
    const auto found = glow_textures_.find(name);
    if (found != glow_textures_.end())
        return found->second;
    VkDescriptorSet set = VK_NULL_HANDLE;
    std::string error;
    if (!textures_.ui(name, ui_pass_, set, error))
    {
        Msg("! [renderer-vulkan] glow texture '%s': %s", name.c_str(), error.c_str());
        return VK_NULL_HANDLE;
    }
    glow_textures_.emplace(name, set);
    return set;
}

void VulkanGameDevice::release_trail_texture()
{
    if (trail_texture_) textures_.release_environment(trail_texture_);
    trail_texture_ = VK_NULL_HANDLE;
}

VkImageView VulkanGameDevice::light_projection(const std::string &name)
{
    if (failed_light_projections_.count(name))
        return light_projection("");
    auto found = light_projections_.find(name);
    if (found != light_projections_.end())
        return found->second;
    VkImageView view{};
    std::string error;
    if (!textures_.projection_texture(name, view, error))
    {
        Msg("! [renderer-vulkan] spot texture '%s': %s", name.c_str(), error.c_str());
        failed_light_projections_.insert(name);
        return light_projection("");
    }
    light_projections_.emplace(name, view);
    return view;
}

void VulkanGameDevice::release_level_glows()
{
    for (const auto &entry : light_projections_)
        if (!entry.first.empty() && entry.second)
            textures_.release_environment(entry.second);
    local_shadows_.invalidate_cache();
    local_shadow_slot_lights_.fill(0);
    release_forward_scratch();
    light_projections_.clear();
    indirect_projections_.clear();
    failed_light_projections_.clear();
    local_projection_views_.clear();
    local_bound_projections_.clear();

    if (glow_textures_.empty())
        return;
    R_ASSERT2(wait_idle(), "Vulkan glow descriptors require idle GPU frames");
    for (const auto &[name, set] : glow_textures_)
        textures_.release_ui(set, ui_pass_);
    glow_textures_.clear();
}

void VulkanGameDevice::retire_weather(VkDescriptorSet set, const WeatherTextures& textures)
{
    // The device outlives retired actions. The originating environment may
    // already be gone when the last frame referencing this pair finishes.
    textures.retire(retired_, set, [this](VkDescriptorSet old, const auto& views)
    {
        deferred_.release_gbuffer(old);
        for (auto view : views)
            textures_.release_environment(view);
    });
}

void VulkanGameDevice::queue_weather(VkDescriptorSet set, const WeatherLighting &lighting, const float (&fog_color)[3],
                                     float fog_near, float fog_far)
{
    weather_set_ = set;
    weather_lighting_ = lighting;
    std::copy_n(fog_color, 3, forward_lighting_.fog_color_start);
    forward_lighting_.fog_color_start[3] = fog_near;
    forward_lighting_.fog_end_camera[0] = fog_far;
}

void VulkanGameDevice::queue_rain(VulkanRainRender &rain)
{
    rain_draws_.push_back(&rain);
}

void VulkanGameDevice::queue_thunderbolt(VulkanThunderboltRender &bolt)
{
    thunderbolt_draws_.push_back(&bolt);
}

void VulkanGameDevice::discard_rain(const VulkanRainRender *rain)
{
    rain_draws_.erase(std::remove(rain_draws_.begin(), rain_draws_.end(), rain), rain_draws_.end());
}

void VulkanGameDevice::discard_thunderbolt(const VulkanThunderboltRender *bolt)
{
    thunderbolt_draws_.erase(std::remove(thunderbolt_draws_.begin(), thunderbolt_draws_.end(), bolt),
                             thunderbolt_draws_.end());
}

bool VulkanGameDevice::take_screenshot(std::vector<uint8_t> &pixels, VkExtent2D &extent, VkFormat &format)
{
    if (!screenshot_ready_)
        return false;
    screenshot_ready_ = false;
    extent = screenshot_extent_;
    format = window_.frame().format();
    pixels.resize(size_t(extent.width) * extent.height * 4);
    std::string error;
    if (!screenshot_buffer_.read(0, pixels.data(), pixels.size(), error))
    {
        Msg("! [renderer-vulkan] screenshot: %s", error.c_str());
        return false;
    }
    return true;
}

void VulkanGameDevice::discard_scene_draws()
{
    model_draws_.clear();
    shadow_model_draws_.clear();
    shadow_draw_lookup_.clear();
    particle_draws_.clear();
    rain_draws_.clear();
    thunderbolt_draws_.clear();
    level_draws_.clear();
    level_draw_lookup_.clear();
    current_level_ = nullptr;
}

bool VulkanGameDevice::validate_frame_recording(void *user, std::string& error)
{
    const auto& owner = *static_cast<VulkanGameDevice*>(user);
    if (!owner.level_recorded_)
        error = owner.level_error_.empty() ? "Vulkan level visual recording failed" : owner.level_error_;
    else if (!owner.models_recorded_)
        error = owner.model_error_.empty() ? "Vulkan model/shadow recording failed" : owner.model_error_;
    else if (!owner.local_lights_recorded_)
        error = owner.model_error_.empty() ? "Vulkan local light recording failed" : owner.model_error_;
    else if (!owner.ui_recorded_)
        error = owner.ui_error_.empty() ? "Vulkan UI recording failed" : owner.ui_error_;
    else
        return true;
    return false;
}

bool VulkanGameDevice::render(const GpuLevel &level, const float (&mvp)[16], const DeferredLight &light,
                              FrameStatus &status, std::string &error, bool render_world, bool clear_target,
                              const DeferredEnvironment *environment)
{
    window_.frame().set_checkpoint_frame(Device.dwFrame);
    if (!textures_.publish_visible_mips(window_.frame(), deferred_, [this](VkImageView previous, VkImageView next) {
            for (auto& pages : level_bindless_storage_)
                for (auto& page : pages)
                    if (page->textures.set() && !page->textures.replace_view(previous, next))
                    {
                        page->textures.destroy();
                        page->texture_slots.clear();
                        page->uploaded_records.clear();
                    }
        }, error))
        return false;
    // A prior frame can abort before its visibility output is consumed.
    for (auto& selection : visibility_selection_) selection.reset();
    float render_mvp[16];
    std::copy_n(mvp, 16, render_mvp);
    if (render_world && temporal_jitter_active_)
        apply_temporal_jitter(render_mvp, temporal_jitter_ndc_);
    ui_recorded_ = true;
    models_recorded_ = true;
    local_lights_recorded_ = true;
    level_recorded_ = true;
    level_error_.clear();
    current_level_ = &level;
    std::copy_n(render_mvp, 16, scene_mvp_.begin());
    ui_error_.clear();
    model_error_.clear();
    if (!update_rain_shadow_resolution(error))
        return false;
    if (!refresh_color_maps(error))
        return false;
    auto frame_postprocess = postprocess_params_;
    const bool native_ui = window_.frame().presentation_render_pass() != VK_NULL_HANDLE;
    bool grade_display = false;
    if (native_ui)
    {
        PostProcessConstants display;
        display.bloom[0] = 0.f;
        for (size_t i = 0; i < 3; ++i)
        {
            display.grade[i] = frame_postprocess.grade[i];
            grade_display |= display.grade[i] != 1.f;
            frame_postprocess.grade[i] = 1.f;
        }
        for (auto &pass : display_grade_passes_)
            pass->set_constants(display);
    }
    // Resolve the saved console value each frame. Menus and loading screens
    // bypass AA, and changing AA needs neither vid_restart nor a new pipeline.
    const bool fsr3_active = render_world && temporal_jitter_uses_fsr_ &&
        effective_spatial_upscaler() == 3 && fsr3_upscaler_.matches_render_extent(window_.frame().extent());
    fsr3_upscaler_.set_active(fsr3_active);
    temporal_.set_active(render_world && temporal_jitter_active_ && !fsr3_active);
    frame_postprocess.color_map[3] = render_world && !temporal_jitter_active_ &&
        (effective_antialiasing() != 0 || effective_spatial_upscaler() == 2 || effective_spatial_upscaler() == 3) ? 1.f : 0.f;
    const VkExtent2D scene_size = window_.frame().extent();
    const VkExtent2D output_size = window_.frame().presentation_extent();
    const bool spatial_fallback = effective_spatial_upscaler() == 3 && !fsr3_active;
    if (render_world && (effective_spatial_upscaler() == 1 || spatial_fallback) &&
        !(temporal_upscale_ && temporal_.active()) &&
        (scene_size.width < output_size.width || scene_size.height < output_size.height))
        frame_postprocess.color_map[3] += 2.f;
    if (render_world && motion_.ready())
        frame_postprocess.color_map[3] += 0.5f * std::clamp(motion_blur_strength, 0.f, 1.f);
    const float bloom_delta = std::isfinite(Device.fTimeDelta) ? std::clamp(Device.fTimeDelta, 0.f, 1.f) : 0.f;
    const float legacy_bloom_target = std::clamp(legacy_bloom_speed * bloom_delta, 0.f, 4.f);
    legacy_bloom_factor_ = 0.9f * legacy_bloom_factor_ + 0.1f * legacy_bloom_target;
    frame_postprocess.bloom[0] = render_world ? bloom_intensity * legacy_bloom_factor_ : 0.f;
    // The legacy RGB-sum cutoff is relative to its stock value in the HDR bloom prefilter.
    frame_postprocess.bloom[1] = std::clamp(bloom_threshold +
        (legacy_bloom_threshold - default_legacy_bloom_threshold), 0.f, 4.f);
    frame_postprocess.bloom[2] = bloom_mip;
    frame_postprocess.bloom[3] = bloom_fast ? -bloom_knee : bloom_knee;
    DofFrame dof_frame;
    const bool dof_active = render_world && dof_strength > 0.f && (!dof_kernel.specified || dof_kernel.value > 0.f);
    if (dof_active)
    {
        Fmatrix projection;
        std::memcpy(&projection, render_mvp, sizeof(projection));
        const auto project_distance = [&](float distance)
        {
            Fvector point;
            point.mad(Device.vCameraPosition, Device.vCameraDirection, std::max(distance, .2f));
            Fvector4 projected;
            projection.transform(projected, point);
            return std::clamp(projected.z, 0.f, 1.f);
        };
        Fvector3 gameplay_dof{0.f, 0.f, 0.f};
        const bool override_focus = g_pGamePersistent && g_pGamePersistent->GetDofOverride(gameplay_dof);
        dof_frame = resolve_dof(dof_focus, override_focus, gameplay_dof.x, gameplay_dof.y, gameplay_dof.z,
            dof_kernel.specified, dof_kernel.value, dof_sky.specified, dof_sky.value, project_distance);
        frame_postprocess.tint[3] = dof_frame.focus;
    }
    frame_postprocess.add[3] = dof_active ? dof_strength : 0.f;
    sun_shafts_active_ = false;
    PostProcessConstants shafts{};
    shafts.tint[2] = 0.f;
    constexpr float minimum_sun_shafts_intensity = 0.0001f;
    const float environment_sun_shafts_intensity = g_pGamePersistent ?
        std::clamp(g_pGamePersistent->Environment().CurrentEnv.m_fSunShaftsIntensity, 0.f, 1.f) : 0.f;
    const float sun_shaft_intensity = std::clamp(effective_sun_shafts_strength(), 0.f, 1.f) *
        environment_sun_shafts_intensity;
    if (render_world && sun_shaft_intensity >= minimum_sun_shafts_intensity &&
        std::max({light.color[0], light.color[1], light.color[2]}) > 0.001f)
    {
        Fvector sun_direction;
        sun_direction.set(-light.direction_ambient[0], -light.direction_ambient[1],
            -light.direction_ambient[2]);
        sun_direction.normalize_safe();
        Fvector sun_point;
        sun_point.mad(Device.vCameraPosition, sun_direction, 100.f);
        Fmatrix projection;
        std::memcpy(&projection, render_mvp, sizeof(projection));
        const float clip_w = sun_point.x * projection._14 + sun_point.y * projection._24 +
            sun_point.z * projection._34 + projection._44;
        if (clip_w > 0.001f)
        {
            Fvector4 projected;
            projection.transform(projected, sun_point);
            shafts.tint[0] = 0.5f * (projected.x + 1.f);
            shafts.tint[1] = 0.5f * (1.f - projected.y);
            shafts.tint[2] = sun_shaft_intensity;
            const uint32_t shaft_quality = std::min<uint32_t>(quality_preset,
                static_cast<uint32_t>(std::size(PresetSunShaftSamples) - 1));
            shafts.effect[0] = static_cast<float>(sun_shaft_samples_override() ?
                sun_shaft_samples_override() : PresetSunShaftSamples[shaft_quality]);
            for (int channel = 0; channel < 3; ++channel)
                shafts.add[channel] = std::clamp(light.color[channel], 0.f, 2.f);
            sun_shafts_active_ = shafts.tint[0] >= -.5f && shafts.tint[0] <= 1.5f &&
                shafts.tint[1] >= -.5f && shafts.tint[1] <= 1.5f;
            for (auto& pass : sun_shaft_passes_)
                pass->set_constants(shafts);
        }
    }
    const bool temporal_exposure = exposure_.ready() && render_world && tonemap_enabled && tonemap_amount > 0.f;
    // Negative values carry the luminance floor for the fallback path.
    frame_postprocess.gray_weights[3] = temporal_exposure ? 1.f : -tonemap_low_luminance;
    window_.frame().set_postprocess_effects(temporal_exposure, frame_postprocess.bloom[0] > 0.f);
    window_.frame().set_scene_average_fallback(
        frame_postprocess.grade[3] > 0.f && frame_postprocess.gray_weights[3] <= .5f);
    window_.frame().set_direct_composite(!sun_shafts_active_);
    exposure_.set_parameters(tonemap_middlegray, tonemap_low_luminance,
        Device.fTimeDelta, tonemap_adaptation_speed, tonemap_amount);
    // The final compositor only uses bloom intensity. Its remaining bloom
    // slots carry the gameplay DOF range; the actual bloom passes keep their parameters.
    auto final_postprocess = frame_postprocess;
    std::copy_n(dof_frame.range, 3, final_postprocess.bloom + 1);
    for (auto &pass : postprocess_passes_)
        pass->set_constants(final_postprocess);
    const bool spatial_fxaa = !spatial_fxaa_passes_.empty() && effective_spatial_upscaler() == 0 && effective_antialiasing() == 1 &&
        final_postprocess.color_map[3] == 1.f && final_postprocess.add[3] == 0.f &&
        final_postprocess.effect[0] <= 0.f && final_postprocess.effect[1] == 0.f && final_postprocess.effect[2] == 0.f &&
        (final_postprocess.grade[3] <= 0.f || final_postprocess.gray_weights[3] > .5f);
    const bool spatial_grade = spatial_fxaa && window_.frame().spatial_fxaa_has_float_color() &&
        !window_.frame().hdr10_active() && final_postprocess.noise[0] <= 0.f && final_postprocess.color_map[0] <= 0.f;
    window_.frame().set_spatial_fxaa(spatial_fxaa ? record_spatial_fxaa : nullptr, this, spatial_grade);
    if (spatial_fxaa)
    {
        auto filtered = final_postprocess;
        filtered.color_map[3] = 0.f;
        if (!sun_shafts_active_)
            shafts.tint[2] = 0.f;
        if (spatial_grade)
        {
            // Scene grading uses the inactive DOF and legacy blur/duality slots for
            // the shafts and the unused color-map weight to select this variant.
            filtered.color_map[0] = -1.f;
            filtered.add[3] = shafts.effect[0];
            std::copy_n(shafts.tint, 3, filtered.effect);
            std::copy_n(shafts.add, 3, filtered.bloom + 1);
            for (auto& pass : spatial_fxaa_passes_)
                pass->set_constants(filtered);
        }
        else
        {
            if (sun_shafts_active_)
            {
                // The compositor reads the shaft intensity from alpha.
                filtered.add[3] = -1.f;
                std::copy_n(shafts.add, 3, filtered.bloom + 1);
            }
            for (auto& pass : spatial_fxaa_passes_)
                pass->set_constants(shafts);
            for (auto& pass : spatial_fxaa_composite_passes_)
                pass->set_constants(filtered);
        }
    }
    for (auto& pair : temporal_upscale_passes_)
        for (auto& pass : pair) pass->set_constants(final_postprocess);
    for (auto& pass : fsr3_upscale_passes_)
        pass->set_constants(final_postprocess);
    for (auto &pass : bloom_bright_passes_)
        pass->set_constants(frame_postprocess);
    for (auto &image_passes : bloom_upsample_passes_)
        for (auto &pass : image_passes)
            pass->set_constants(frame_postprocess);
    std::copy_n(light.direction_ambient, 3, weather_lighting_.sun_direction);
    std::copy_n(light.color, 3, weather_lighting_.sun_color_blend);
    last_ui_draw_calls_ = ui_.draw_calls();
    last_ui_triangles_ = ui_.triangles();
    if (vulkan_detailed_diagnostics() && Device.dwPrecacheFrame &&
        (Device.dwPrecacheFrame == Device.dwPrecacheTotal || Device.dwPrecacheFrame % 10 == 0))
        Msg("[renderer-vulkan] frame.begin precache=%u world=%d clear=%d water=%d ui-draws=%u level-draws=%zu "
            "model-draws=%zu particles=%zu ambient=%.3f sun=(%.3f,%.3f,%.3f)",
            Device.dwPrecacheFrame, render_world ? 1 : 0, clear_target ? 1 : 0, level.has_water() ? 1 : 0,
            last_ui_draw_calls_, level_draws_.size(), model_draws_.size(), particle_draws_.size(),
            light.direction_ambient[3], light.color[0], light.color[1], light.color[2]);
    screenshot_ready_ = false;
    if (screenshot_requested_ && readback_enabled_)
    {
        screenshot_extent_ = window_.frame().presentation_extent();
        const VkDeviceSize bytes = VkDeviceSize(screenshot_extent_.width) * screenshot_extent_.height * 4;
        if (screenshot_buffer_.size() < bytes)
        {
            if (!wait_idle() || !screenshot_buffer_.initialize(
                                    window_.device(), bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                    window_.physical().memory, buffer_upload_.buffer, error))
                return false;
        }
    }
    SunShadowUniform sun_uniform{};
    sun_uniform.fog_plane[3] = 1.f;
    if (render_world && environment)
    {
        const float fog_near = environment->fog_near;
        const float fog_far = environment->fog_far;
        if (std::isfinite(fog_near) && std::isfinite(fog_far) && fog_far > fog_near + 0.01f)
        {
            const Fmatrix &matrix = Device.mFullTransform;
            float plane[4]{-(matrix._14 + matrix._13), -(matrix._24 + matrix._23),
                           -(matrix._34 + matrix._33), -(matrix._44 + matrix._43)};
            const float normal_length = std::sqrt(plane[0] * plane[0] + plane[1] * plane[1] + plane[2] * plane[2]);
            if (std::isfinite(normal_length) && normal_length > 1e-6f)
            {
                const float inverse_range = 1.f / (fog_far - fog_near);
                const float plane_scale = -1.f / normal_length;
                for (float &coefficient : plane)
                    coefficient *= plane_scale;
                sun_uniform.fog_plane[0] = -plane[0] * inverse_range;
                sun_uniform.fog_plane[1] = -plane[1] * inverse_range;
                sun_uniform.fog_plane[2] = -plane[2] * inverse_range;
                sun_uniform.fog_plane[3] = 1.f - (plane[3] - fog_near) * inverse_range;
                for (unsigned channel = 0; channel < 3; ++channel)
                    sun_uniform.fog_color[channel] = std::isfinite(environment->fog_color[channel])
                        ? environment->fog_color[channel] : 0.f;
            }
        }
    }
    std::copy_n(sun_uniform.fog_plane, 4, forward_lighting_.fog_plane);
    std::copy_n(sun_uniform.fog_color, 3, forward_lighting_.fog_color_start);
    TreeWindParameters tree_wind{};
    if (g_pGamePersistent)
    {
        const auto& env = g_pGamePersistent->Environment().CurrentEnv;
        constexpr float inverse_turn = 1.f / 6.283185307179586f;
        if (std::isfinite(env.m_fTreeRotation) && std::abs(env.m_fTreeRotation) > 1e-5f &&
            std::isfinite(env.m_fTreeAmplitude) && std::isfinite(env.m_fTreeSpeed) &&
            std::isfinite(env.m_fTreeWave.x) && std::isfinite(env.m_fTreeWave.y) &&
            std::isfinite(env.m_fTreeWave.z) && std::isfinite(Device.fTimeGlobal))
        {
            const float rotation = 6.283185307179586f * Device.fTimeGlobal / env.m_fTreeRotation;
            tree_wind.direction[0] = std::sin(rotation) * env.m_fTreeAmplitude;
            tree_wind.direction[1] = std::cos(rotation) * env.m_fTreeAmplitude;
            tree_wind.wave[0] = env.m_fTreeWave.x * inverse_turn;
            tree_wind.wave[1] = env.m_fTreeWave.y * inverse_turn;
            tree_wind.wave[2] = env.m_fTreeWave.z * inverse_turn;
            tree_wind.wave[3] = Device.fTimeGlobal * env.m_fTreeSpeed * inverse_turn;
        }
    }
    deferred_.set_tree_wind(tree_wind);
    current_tree_wind_ = tree_wind;
    if (!detail_wind_animation_.configured && pSettings && pSettings->section_exist("details"))
    {
        const auto load = [](const char* prefix, DetailWindSettings& settings) {
            const auto value = [prefix](const char* suffix) {
                const std::string key = std::string(prefix) + suffix;
                return pSettings->line_exist("details", key.c_str()) ? pSettings->r_float("details", key.c_str()) : 0.f;
            };
            settings.rotation[0] = value("rot1"); settings.rotation[1] = value("rot2");
            settings.amplitude[0] = value("amp1"); settings.amplitude[1] = value("amp2");
            settings.speed = value("speed");
        };
        load("swing_normal_", detail_wind_animation_.normal);
        load("swing_fast_", detail_wind_animation_.fast);
        detail_wind_animation_.configured = true;
    }
    current_detail_wind_ = detail_wind_animation_.advance(Device.fTimeGlobal,
        g_pGamePersistent ? g_pGamePersistent->Environment().wind_strength_factor : 0.f);
    deferred_.set_detail_wind(current_detail_wind_);
    const uint32_t probe_offset = Device.dwFrame % pass_begin_probe_interval;
#ifdef XRAY_VK_GBUFFER_MATERIAL_PROBE
    const bool native_extent = scene_size.width == output_size.width && scene_size.height == output_size.height;
    const auto probe_mode = render_world && native_extent && probe_offset < 3 ?
        (probe_offset == 1 ? PassBeginProbeMode::GBufferSimpleMaterials : PassBeginProbeMode::Reference) :
        PassBeginProbeMode::Off;
#else
    const auto probe_mode = pass_begin_probe_enabled && render_world && probe_offset < 3 ?
        pass_begin_probe_mode(Device.dwFrame) : PassBeginProbeMode::Off;
#endif
    sun_uniform.options[3] = render_world && probe_mode != PassBeginProbeMode::LightingNoAo ?
        effective_ao_strength() : 0.f;
    const uint32_t ao_quality = std::min<uint32_t>(quality_preset,
        static_cast<uint32_t>(std::size(PresetAODirections) - 1));
    sun_uniform.ao_settings[0] = static_cast<float>(ao_directions_override() ?
        ao_directions_override() : PresetAODirections[ao_quality]);
    sun_uniform.ao_settings[1] = static_cast<float>(ao_mode);
    sun_uniform.ao_settings[2] = static_cast<float>(sun_quality) - 1.f;
    if (sun_uniform.options[3] > 0.f)
    {
        const auto ao_scene_extent = window_.frame().extent();
        const float scale_x = float(ao_scene_extent.width) / std::max(1u, output_size.width);
        const float scale_y = float(ao_scene_extent.height) / std::max(1u, output_size.height);
        sun_uniform.ao_tap_offsets = ambient_occlusion_taps(scale_x, scale_y);
    }
    if (render_world && Core.Params)
    {
        // The old argument remains accepted for existing custom launchers.
        const char *mode = strstr(Core.Params, "-vk-light-debug=");
        if (mode)
        {
            const char *value = mode + sizeof("-vk-light-debug=") - 1;
            char *end = nullptr;
            const long parsed = std::strtol(value, &end, 10);
            if (end != value && parsed >= 1 && parsed <= 9 &&
                (*end == '\0' || std::isspace(static_cast<unsigned char>(*end))))
                sun_uniform.options[1] = static_cast<float>(parsed);
        }
        else if (strstr(Core.Params, "-vk-light-diagnostic"))
            sun_uniform.options[1] = 1.f;
    }
    for (int channel = 0; channel < 3; ++channel)
    {
        const auto valid = [](float value) { return std::isfinite(value) ? std::max(value, 0.f) : 0.f; };
        const float ambient =
            environment ? valid(environment->ambient_color[channel]) : valid(light.direction_ambient[3]);
        // R2 passes twice the weather ambient to hmodel.
        sun_uniform.ambient_color[channel] = std::max(ambient * 2.f * ambient_scale, .001f);
        sun_uniform.hemi_color[channel] = environment ? valid(environment->hemi_color[channel]) : valid(light.grade[3]);
        sun_uniform.hemi_color[channel] *= hemisphere_scale;
    }
    deferred_.set_light_panels(sun_uniform.options[1] == 1.f || sun_uniform.options[1] == 6.f);
    if (sun_uniform.options[1] > .5f && (Device.dwFrame < 3 || Device.dwFrame % 300 == 0))
        Msg("[renderer-vulkan] lighting.diagnostic frame=%u mode=%u "
            "panels=1:base,sun,baked,albedo;6:env,hemi-one,sun-one,both;7:old-flat "
            "shadow-size=%u bias=%.4f "
            "forward=single-base-only quad=opaque-only",
            Device.dwFrame, unsigned(sun_uniform.options[1]), sun_shadows_.size(), sun_uniform.options[0]);
    if (render_world && vulkan_diagnostic_sample(Device.dwFrame))
        Msg("[renderer-vulkan] lighting.rgb frame=%u ambient=(%.4f,%.4f,%.4f) hemi=(%.4f,%.4f,%.4f) "
            "sun=(%.4f,%.4f,%.4f) combine=%s diagnostic=%.0f",
            Device.dwFrame, sun_uniform.ambient_color[0], sun_uniform.ambient_color[1], sun_uniform.ambient_color[2],
            sun_uniform.hemi_color[0], sun_uniform.hemi_color[1], sun_uniform.hemi_color[2], light.color[0],
            light.color[1], light.color[2], weather_set_ ? "weather" : "plain", sun_uniform.options[1]);
    waves_.update(water_waves_enabled && render_world && current_level_ && !current_level_->water_surface().empty(),
        Device.vCameraPosition.x, Device.vCameraPosition.z, Device.fTimeDelta, Device.Paused(),
        current_level_ ? &current_level_->water_surface() : nullptr);
    waves_.pack(water_targets_.wave_upload_, Device.vCameraPosition.y);
    if (render_world && vulkan_diagnostic_sample(Device.dwFrame))
        Msg("[renderer-vulkan] water.waves enabled=%u active=%u layers=%u", water_waves_enabled,
            unsigned(waves_.enabled()), unsigned(water_targets_.wave_upload_.count));
    deferred_.set_particle_projection(Device.mProject._33, soft_particles ? Device.mProject._43 : 0.f);
    WaterSceneUniform water_uniform{};
    forward_visibility_view_ = forward_indirect_view_ = VK_NULL_HANDLE;
    bool vsm_ready = false;
    {
        Fmatrix camera, inverse, sun_view, sun_projection, sun_vp;
        std::memcpy(&camera, render_mvp, sizeof(camera));
        inverse.invert_44(camera);
        std::memcpy(sun_uniform.inverse_view_projection, &inverse, sizeof(inverse));
        std::memcpy(water_uniform.inverse_view_projection, &inverse, sizeof(inverse));
        std::memcpy(forward_lighting_.inverse_view_projection, &inverse, sizeof(inverse));
        std::copy_n(sun_uniform.fog_plane, 4, water_uniform.fog_plane);
        std::copy_n(sun_uniform.fog_color, 3, water_uniform.fog_color);
        if (!(weather_lighting_.shared_textures & WeatherLighting::SharedEnvironment))
            water_uniform.environment_blend = std::clamp(weather_lighting_.sun_color_blend[3], 0.f, 1.f);
        forward_lighting_.fog_end_camera[1] = Device.vCameraPosition.x;
        forward_lighting_.fog_end_camera[2] = Device.vCameraPosition.y;
        forward_lighting_.fog_end_camera[3] = Device.vCameraPosition.z;
        water_uniform.camera_position[0] = Device.vCameraPosition.x;
        water_uniform.camera_position[1] = Device.vCameraPosition.y;
        water_uniform.camera_position[2] = Device.vCameraPosition.z;
        water_uniform.camera_position[3] = 1.f;
        Fvector direction;
        direction.set(light.direction_ambient[0], light.direction_ambient[1], light.direction_ambient[2]);
        if (direction.square_magnitude() < 0.0001f)
            direction.set(0.f, -1.f, 0.f);
        direction.normalize_safe();
        Fvector up;
        up.set(0.f, 0.f, 1.f);
        if (direction.y < 1.f - EPS)
        {
            // Transport north from the downward direction without switching
            // axes as the sun approaches zenith.
            Fvector axis;
            axis.set(direction.x, direction.y - 1.f, direction.z);
            up.mad(axis, -direction.z / (1.f - direction.y));
        }
        Fvector origin;
        origin.mad(Device.vCameraPosition, direction, -140.f);
        sun_view.build_camera_dir(origin, direction, up);
        if (render_world && vsm_frames_.count())
        {
            const float light_direction[3]{direction.x, direction.y, direction.z};
            float stable_direction[3]{};
            if (!stabilize_vsm_direction(light_direction, stable_direction))
                std::copy_n(light_direction, 3, stable_direction);
            Fvector stable_sun, stable_up, light_origin;
            stable_sun.set(stable_direction[0], stable_direction[1], stable_direction[2]);
            stable_up.set(0.f, 1.f, 0.f);
            if (std::abs(stable_sun.y) > .95f) stable_up.set(0.f, 0.f, 1.f);
            light_origin.set(0.f, 0.f, 0.f);
            Fmatrix stable_light;
            stable_light.build_camera_dir(light_origin, stable_sun, stable_up);
            float light_matrix[16];
            std::memcpy(light_matrix, &stable_light, sizeof(light_matrix));
            const float camera_world[3]{Device.vCameraPosition.x, Device.vCameraPosition.y, Device.vCameraPosition.z};
            const float camera_depth = light_matrix[2] * camera_world[0] + light_matrix[6] * camera_world[1] +
                light_matrix[10] * camera_world[2];
            const float near_depth = std::floor(camera_depth / 64.f) * 64.f - 256.f;
            std::string vsm_error;
            const auto& atlas = vsm_frames_.static_atlas;
            const uint32_t axis = atlas.columns();
            vsm_ready = build_vsm_clipmap(sun_uniform.inverse_view_projection, light_matrix, camera_world,
                axis, axis ? atlas.rows() / axis : 0, 32.f, near_depth, near_depth + 512.f, vsm_clipmap_, vsm_error);
            if (!vsm_ready && Device.dwFrame % 300 == 0)
                Msg("! [renderer-vulkan] VSM clipmap unavailable: %s", vsm_error.c_str());
        }
        const float shadow_span = sun_shadow_span(quality_preset);
        sun_projection.build_projection_ortho(shadow_span, shadow_span, SunShadowNearPlane, SunShadowFarPlane);
        sun_uniform.options[2] = sun_shadow_draws_enabled(Core.Params) ? .08f : -1.f;
#if defined(XR_PLATFORM_ANDROID)
        if (vulkan_diagnostic_sample(Device.dwFrame))
            Msg("[renderer-vulkan] shadow.range frame=%u preset=%u span=%.1fm texel=%.4fm receiver-bias=%.3fm",
                Device.dwFrame, quality_preset, shadow_span, shadow_span / sun_shadows_.size(), SunShadowReceiverOffset);
#endif
        sun_vp.mul(sun_projection, sun_view);
        const uint32_t depth_levels = sun_shadows_.format() == VK_FORMAT_D16_UNORM ? UINT16_MAX : 0u;
        stabilize_shadow_projection(reinterpret_cast<float *>(&sun_vp), sun_shadows_.size(), depth_levels);
        std::memcpy(sun_uniform.sun_view_projection, &sun_vp, sizeof(sun_vp));

        // Rain falls vertically. A world-aligned orthographic map plus texel
        // snapping keeps its roof edges stationary as the camera pans.
        const float rain_falloff_near = std::clamp(dynamic_wet_surfaces_near, 5.f, 70.f);
        const float rain_falloff_far = std::max(std::clamp(dynamic_wet_surfaces_far, 20.f, 100.f),
            rain_falloff_near + 0.01f);
        constexpr float rain_camera_height = 150.f;
        constexpr float rain_depth = 300.f;
        const float vertical_tangent = std::tan(deg2rad(std::clamp(Device.fFOV, 20.f, 140.f)) * .5f);
        const float horizontal_tangent = vertical_tangent * std::max(Device.fASPECT, .1f);
        const float requested_span = rain_falloff_far *
            (1.f + vertical_tangent * vertical_tangent + horizontal_tangent * horizontal_tangent);
        const float rain_span = rain_shadow_span(requested_span, rain_falloff_far, rain_shadows_.size());
        Fvector rain_direction, rain_up, rain_origin;
        rain_direction.set(0.f, -1.f, 0.f);
        rain_up.set(0.f, 0.f, 1.f);
        rain_origin.set(Device.vCameraPosition.x, Device.vCameraPosition.y + rain_camera_height,
            Device.vCameraPosition.z);
        Fmatrix rain_view, rain_projection, rain_vp;
        rain_view.build_camera_dir(rain_origin, rain_direction, rain_up);
        rain_projection.build_projection_ortho(rain_span, rain_span, .1f, rain_depth);
        rain_vp.mul(rain_projection, rain_view);
        stabilize_shadow_projection(reinterpret_cast<float *>(&rain_vp), rain_shadows_.size());
        std::memcpy(sun_uniform.rain_view_projection, &rain_vp, sizeof(rain_vp));
        const float rain_texel_scale = rain_vp.i.magnitude() * float(rain_shadows_.size());
        sun_uniform.rain_receiver_offset = std::max(.035f, 2.5f / std::max(rain_texel_scale, .0001f));
        sun_uniform.rain_params[0] = render_world ? wet_surface_rain_density() : 0.f;
        sun_uniform.rain_params[1] = rain_falloff_near;
        sun_uniform.rain_params[2] = rain_falloff_far;
        sun_uniform.rain_params[3] = std::fmod(std::max(Device.fTimeGlobal, 0.f), 4096.f);
    }
    const bool sun_visible = light.color[0] > 1e-4f || light.color[1] > 1e-4f || light.color[2] > 1e-4f;
    const bool indirect_active = render_world && rtgi_strength > 0.f && indirect_surfaces_ && indirect_frames_.output_view(0);
    const bool ray_active = render_world && (sun_visible || indirect_active) && ray_queries_ && ray_queries_->ready() &&
        level.ray_scene_address() && ray_frames_.count() == window_.frame().image_count();
    vsm_ray_visibility_ = ray_active && sun_visible;
    sun_uniform.ambient_color[3] = ray_active && sun_visible ? 1.f : 0.f;
    sun_uniform.hemi_color[3] = ray_active && indirect_active ? rtgi_strength : 0.f;
    indirect_recorded_image_ = UINT32_MAX;
    frame_.set_ray_recorder(ray_active ? record_ray_visibility : nullptr, this);
    frame_.set_vsm_recorder(vsm_ready ? record_vsm_requests : nullptr, this);
    render_lights(render_mvp, render_world, light, sun_uniform);
    indirect_projections_.clear();
    if (indirect_active && indirect_frames_.projection_capacity())
        for (const auto& candidate : light_candidates_)
        {
            const auto& source = *candidate.light;
            if (!source.indirect || source.type != VulkanLightType::Spot || source.texture.empty()) continue;
            const auto found = std::find_if(indirect_projections_.begin(), indirect_projections_.end(),
                [&](const auto& item) { return item.first == source.texture; });
            if (found != indirect_projections_.end()) continue;
            if (indirect_projections_.size() >= indirect_frames_.projection_capacity())
            {
                if (Device.dwFrame % 300 == 0)
                    Msg("! [renderer-vulkan] indirect spotlight texture limit reached; excess lights use untextured GI");
                break;
            }
            indirect_projections_.emplace_back(source.texture, light_projection(source.texture));
        }
    const auto& history_frame = window_.frame();
    ViewHistoryKey history_key{&level, surface_generation_, history_frame.extent(),
        history_frame.presentation_extent(), history_frame.scene_format(), history_frame.depth_format(), motion_.format()};
    std::memcpy(history_key.projection.data(), &Device.mProject, sizeof(history_key.projection));
    const bool retain_scene = !render_world && history_.retain_scene(history_key, Device.Paused(), clear_target);
    if (!retain_scene)
        motion_.set_view(render_mvp, sun_uniform.inverse_view_projection);
    if (!retain_scene && history_.begin(history_key, !render_world || !motion_.history_valid()))
    {
        hud_history_.finish(0);
        motion_.reset_history();
        hiz_.reset_history();
        reset_temporal_sampling();
    }
    if (!history_.begin_indirect(level.revision(), ray_active && indirect_active ? level.ray_scene_address() : 0,
            history_frame.submission_serial(), indirect_temporal_.ready()))
    {
        indirect_temporal_.reset_history();
        indirect_frames_.reset_reservoir_history();
    }
    deferred_.set_forward_weather(render_world ? weather_set_ : VK_NULL_HANDLE);
    if (render_world && vulkan_diagnostic_sample(Device.dwFrame))
        Msg("[renderer-vulkan] shadow.casters visible-models=%zu caster-models=%zu", model_draws_.size(),
            shadow_model_draws_.size());
    frame_.set_shadow_recorder(record_shadow_models, has_shadow_models, this);
    frame_.set_light_grid_recorder((targets_.depth_only() || effective_local_lights()) ? prepare_light_grid : nullptr, this);
    bool particle_refraction = false;
    bool world_refraction = false;
    for (const auto &particle : particle_draws_)
    {
        const bool active = particle.visual->getType() == 8
            ? static_cast<VulkanParticleEffect *>(particle.visual)->has_active_distortion()
            : static_cast<VulkanParticleGroup *>(particle.visual)->has_distortion();
        particle_refraction |= active;
        world_refraction |= active && !particle.hud;
        if (world_refraction)
            break;
    }
    frame_.set_distortion_recorder(render_world && world_refraction ? record_distortion : nullptr, this);
    bool render_volumes = render_world && volumetric_smoke && !fog_volumes_.empty() && !fog_pipeline_failed_;
    if (render_volumes)
    {
        if (!deferred_.volume_pipeline_ready())
        {
            const auto device = window_.device();
            const auto get = window_.device_proc();
            const ShaderModuleDispatch modules{proc<PFN_vkCreateShaderModule>(device, get, "vkCreateShaderModule"),
                proc<PFN_vkDestroyShaderModule>(device, get, "vkDestroyShaderModule")};
            ShaderModule vertex, fragment;
            using namespace deferred_shaders;
            if (!vertex.initialize(device, modules, LightVertex, sizeof(LightVertex), error) ||
                !fragment.initialize(device, modules, FogVolumeFragment, sizeof(FogVolumeFragment), error) ||
                !deferred_.initialize_volume_pipeline(vertex.handle(), fragment.handle(), error))
            {
                Msg("! [renderer-vulkan] fog.volumes disabled: %s", error.c_str());
                error.clear();
                fog_pipeline_failed_ = true;
                render_volumes = false;
            }
            else
                Msg("[renderer-vulkan] fog.volumes pipeline ready");
        }
        std::copy_n(render_mvp, 16, fog_mvp_);
        for (unsigned i = 0; i < 3; ++i)
            fog_illumination_[i] = sun_uniform.hemi_color[i] + sun_uniform.ambient_color[i];
    }
    frame_.set_rain_recorder(render_volumes || !rain_draws_.empty() ? record_rain : nullptr, this);
    // Resolve GPU program materials before finishing this frame's texture uploads.
    // The compute recorder runs later and uploads the resulting program table.
    if (gpu_particles_ && !gpu_particle_failed_ && gpu_particle_catalog_ &&
        !gpu_particle_materials_.sync(gpu_particles_->programs(), *gpu_particle_catalog_, textures_, deferred_, error))
    {
        Msg("! [renderer-vulkan] GPU particle materials unavailable: %s", error.c_str());
        disable_gpu_particles();
        error.clear();
    }
    if (trail_enabled_ && !trail_failed_ && !trail_texture_ && pSettings)
    {
        const char* name = pSettings->line_exist("bullet_manager", "tracer_texture")
            ? pSettings->r_string("bullet_manager", "tracer_texture") : "fx\\fx_tracer_weapons";
        if (!textures_.projection_texture(name, trail_texture_, error))
        {
            Msg("! [renderer-vulkan] trail texture '%s' unavailable: %s", name, error.c_str());
            trail_failed_ = true; error.clear();
        }
    }
    // All gameplay texture requests for this frame have now been gathered.
    const bool sample_cpu = probe_mode != PassBeginProbeMode::Off || vulkan_diagnostic_sample(Device.dwFrame);
    const size_t pending_uploads = sample_cpu ? textures_.pending_upload_count() : 0;
    sample_upload_wait_ = sample_cpu;
    upload_wait_ms_ = 0.;
    HiZFrameStatus hiz_status;
    hiz_status.invalid_projection = !motion_.current_view_valid();
    hiz_.begin_view(level.revision(), !hiz_status.invalid_projection && render_world);
    // Invalidate only the previous pyramid. The current frame can still
    // rebuild it, even after a missing mask or an intervening UI submission.
    if (!history_.hiz_matches(window_.frame().submission_serial()))
        hiz_.reset_history();
    hiz_status.eligible = render_world && scene_visibility_ && level.has_cluster_visibility() && hiz_.ready();
    hiz_status.missing_history = !hiz_.history_valid() || !motion_.history_valid();
    hiz_status.unsafe_history = hiz_.history_valid() && !hiz_.previous_view_is_dynamic_safe();
    hiz_status.unsupported_format = hiz_.unsupported_format() ||
        (motion_.ready() && motion_.format() != VK_FORMAT_R16G16B16A16_SFLOAT);
    hiz_status.missing_velocity = !motion_.ready() || !object_velocity_.ready() || !object_velocity_.lod_ready();
    const bool diagnose_mask = sample_cpu && render_world && scene_visibility_ && level.has_cluster_visibility();
    if (diagnose_mask)
    {
        const bool gpu_particle_draw_active = gpu_particle_graphics_ && !gpu_particle_graphics_failed_;
        hiz_status.particle_depth = std::any_of(particle_draws_.begin(), particle_draws_.end(),
            [gpu_particle_draw_active](const ParticleDraw& draw) {
                if (draw.hud) return false;
                if (draw.visual->getType() == 8)
                    return !static_cast<VulkanParticleEffect *>(draw.visual)->supports_dynamic_occluder_mask(
                        false, gpu_particle_draw_active);
                return draw.visual->getType() == 9 &&
                    !static_cast<VulkanParticleGroup *>(draw.visual)->supports_dynamic_occluder_mask(
                        false, gpu_particle_draw_active);
            });
    }
    // The velocity pass checks actual GPU particle coverage before reduction.
    // Unknown bounds still reject the whole frame.
    hiz_status.bounded = true;
    const auto depth_extent = window_.frame().extent();
    hiz_exclusions_.reset(depth_extent.width, depth_extent.height);
    if (hiz_status.can_build() || diagnose_mask)
        for (const LevelDraw& draw : level_draws_)
            if (!draw.hud && !level.supports_dynamic_occluder_mask(draw.index))
            {
                hiz_status.incomplete_geometry = true;
                level.collect_hiz_exclusions(draw.index, draw.mvp.data(),
                    draw.has_previous_mvp ? draw.previous_mvp.data() : nullptr,
                    deferred_.tree_wind_amplitude(), hiz_exclusions_);
                if (hiz_exclusions_.unknown)
                    break;
            }
    hiz_status.bounded = !hiz_exclusions_.unknown;
    const bool hiz_dynamic_mask_enabled = hiz_status.can_build() && hiz_status.bounded;
    hiz_dynamic_mask_recorded_ = hiz_dynamic_mask_enabled;
    frame_.set_hiz_dynamic_mask_enabled(hiz_dynamic_mask_enabled, &hiz_exclusions_);
    object_motion_vectors_needed_ = render_world && (temporal_.active() || fsr3_upscaler_.active() ||
        motion_blur_strength > 0.f || (ray_active && indirect_active));
    const bool camera_motion_needed = motion_.ready() &&
        (object_motion_vectors_needed_ || hiz_dynamic_mask_enabled);
    const bool object_motion_needed = object_velocity_.ready() &&
        (object_motion_vectors_needed_ || hiz_dynamic_mask_enabled);
    frame_.set_camera_motion_enabled(camera_motion_needed);
    frame_.set_object_velocity_recorder(object_motion_needed ? record_object_velocity : nullptr, this);
    if (fsr3_upscaler_.ready())
    {
        float near_plane = VIEWPORT_NEAR;
        float far_plane = g_pGamePersistent ? g_pGamePersistent->Environment().CurrentEnv.far_plane : 500.f;
        float vertical_fov = deg2rad(Device.fFOV);
        const auto& projection = Device.mProject;
        if (projection._34 == 1.f && projection._44 == 0.f &&
            std::isfinite(projection._33) && std::isfinite(projection._43) &&
            projection._33 > 1.f && projection._43 < 0.f)
        {
            near_plane = -projection._43 / projection._33;
            far_plane = -projection._43 / (projection._33 - 1.f);
            if (std::isfinite(projection._22) && projection._22 > 0.f)
                vertical_fov = 2.f * std::atan(1.f / projection._22);
        }
        fsr3_upscaler_.set_frame(Device.dwFrame, Device.fTimeDelta * 1000.f,
            near_plane, far_plane, vertical_fov);
    }
    const auto discard_frame_history = [&] {
        history_.invalidate();
        level.discard_detail_interaction();
        // Shadow faces can be marked cached while recording the frame.
        local_shadows_.invalidate_cache();
        hiz_.reset_history();
        object_motion_.reset();
        hud_history_.finish(0);
        motion_.reset_history();
        indirect_temporal_.reset_history();
        indirect_frames_.reset_reservoir_history();
        exposure_.reset_history();
        reset_temporal_sampling();
    };
    if (sample_cpu)
        window_.frame().sample_gpu_passes(Device.dwFrame, probe_mode);
    const bool ui_distortion = ui_.has_distortion();
    if (fsr3_upscaler_.needs_mask_setup())
    {
        auto& context = window_.frame();
        std::vector<VkImageView> depth;
        for (uint32_t i = 0; i < context.image_count(); ++i)
            depth.push_back(targets_.depth_view(i));
        std::string mask_error;
        if (!fsr3_upscaler_.setup_masks(context, depth, deferred_.material_layout(), deferred_.water_scene_layout(),
                gpu_particle_graphics_ ? gpu_particle_graphics_->particle_layout() : VK_NULL_HANDLE,
                pipeline_cache_.handle(), mask_error, deferred_.scene_dispatch().deferred_pipelines))
            Msg("! [renderer-vulkan] FSR masks disabled for this surface: %s", mask_error.c_str());
    }
    hud_draws_.clear();
    for (size_t i = 0; i < level_draws_.size(); ++i)
        hud_draws_.add(HudDrawList::Kind::Level, i, level_draws_[i].sort_distance, level_draws_[i].hud);
    for (size_t i = 0; i < model_draws_.size(); ++i)
        hud_draws_.add_model(i, model_draws_[i]);
    for (size_t i = 0; i < particle_draws_.size(); ++i)
        hud_draws_.add(HudDrawList::Kind::Particle, i, particle_draws_[i].sort_distance, particle_draws_[i].hud);
    hud_draws_.sort();
    hud_projection_.reset();
    if (render_world && effective_local_lights() && !hud_draws_.receivers.empty())
        prepare_hud_shadow_projection();
    hud_depth_ready_ = false;
    std::string hud_issue;
    if (hud_projection_ && !initialize_hud_shadow(hud_issue))
    {
        Msg("! [renderer-vulkan] HUD shadow unavailable: %s", hud_issue.c_str());
        hud_projection_.reset();
    }
    if (hud_projection_)
    {
        hud_history_.source = hud_projection_->light_id;
        hud_history_.up = hud_projection_->up_axis;
    }
    else
        hud_history_.finish(0);
    frame_.set_hud_depth_recorder(hud_projection_ ? record_hud_depth : nullptr);
    fsr3_upscaler_.begin_mask_sources();
    const auto before_submission = window_.frame().submission_serial();
    recorded_ray_slot_ = UINT32_MAX;
    if (!frame_.render(window_.frame(), targets_, level, deferred_, render_mvp, light, status, error, record_ui, this,
                       record_hud, this, record_models, this, record_transparent, this,
                       scene_visibility_ ? record_level_visuals : nullptr, this, render_world, clear_target,
                       render_world ? weather_set_ : VK_NULL_HANDLE, &weather_lighting_,
                       screenshot_requested_ && readback_enabled_ ? record_readback : nullptr, this, record_postprocess,
                       this, &sun_shadows_, &sun_uniform, &local_shadows_, &local_uniforms_,
                       effective_local_lights() ? record_local_lights : nullptr, this,
                       render_world && (level.has_water() || particle_refraction) ? &water_targets_ : nullptr,
                       &rain_shadows_, &water_uniform, ui_distortion ? capture_ui : nullptr, this,
                       ui_distortion ? record_ui_distortion : nullptr, this,
                       grade_display ? capture_ui : nullptr, this,
                       grade_display ? record_display_grade : nullptr, this,
                       validate_frame_recording, this))
    {
        if (recorded_ray_slot_ != UINT32_MAX) model_ray_scenes_.invalidate(recorded_ray_slot_);
        discard_frame_history();
        level.discard_detail_generation();
        smoke_recorded_ = {};
        sky_probe_recorded_ = {};
        if (gpu_particles_)
            for (uint32_t slot = 0; slot < gpu_particle_recorded_.size(); ++slot)
                if (gpu_particle_recorded_[slot])
                {
                    std::string ignored;
                    gpu_particles_->cancel(slot, ignored);
                    gpu_particle_recorded_[slot] = false;
                    gpu_collision_recorded_[slot] = false;
                }
        if (!window_.frame().device_lost())
            reset_required_ = true;
        model_draws_.clear();
        shadow_model_draws_.clear();
        shadow_draw_lookup_.clear();
        particle_draws_.clear();
        level_draws_.clear();
        level_draw_lookup_.clear();
        current_level_ = nullptr;
        ui_.reset_frame();
        return false;
    }
    const auto submitted = window_.frame().submission_serial();
    const bool publish_frame = status == FrameStatus::Presented && submitted != before_submission;
    if (recorded_ray_slot_ != UINT32_MAX && submitted == before_submission)
        model_ray_scenes_.invalidate(recorded_ray_slot_);
    if (publish_frame && render_world)
    {
        hiz_.commit_history(hiz_dynamic_mask_recorded_);
        textures_.prefetch_visible_mips(Device.dwFrame, window_.physical());
    }
    else
    {
        level.discard_detail_interaction();
        hiz_.reset_history();
    }
    if (publish_frame && render_world && indirect_recorded_image_ != UINT32_MAX)
    {
        indirect_frames_.mark_output_recorded(indirect_recorded_image_);
        indirect_frames_.commit_reservoir_history();
        if (indirect_temporal_.ready()) indirect_temporal_.commit_standalone();
    }
    else
    {
        indirect_temporal_.reset_history();
        indirect_frames_.reset_reservoir_history();
    }
    if (sample_cpu)
    {
        if (render_world) textures_.report_mip_demand(Device.dwFrame);
        const auto &timing = window_.frame().cpu_timing();
        const auto scene = window_.frame().extent();
        const auto& eye = Device.vCameraPosition;
        const auto& direction = Device.vCameraDirection;
        const float rain_density = render_world && g_pGamePersistent ?
            g_pGamePersistent->Environment().CurrentEnv.rain_density : 0.f;
        Msg("[renderer-vulkan] frame.context frame=%u world=%u preset=%u scene=%ux%u output=%ux%u "
            "camera=(%.3f,%.3f,%.3f) look=(%.4f,%.4f,%.4f) ao=%.2f ao-directions=%.0f "
            "wetness=%.3f water=%u grass=%d lights=%zu rain-density=%.3f",
            Device.dwFrame, unsigned(render_world), quality_preset, scene.width, scene.height,
            output_size.width, output_size.height, eye.x, eye.y, eye.z, direction.x, direction.y, direction.z,
            sun_uniform.options[3], sun_uniform.ao_settings[0], sun_uniform.rain_params[0],
            unsigned(level.has_water()), effective_detail_radius(), local_uniforms_.size(), rain_density);
        if (diagnose_mask)
            Msg("[renderer-vulkan] hiz.frame frame=%u cull=%u built=%u unavailable=%u missing-history=%u "
                "unsafe-history=%u unsupported-format=%u missing-velocity=%u incomplete-geometry=%u "
                "particle-depth=%u particle-record-failed=%u excluded-rects=%zu unknown-bounds=%u invalid-projection=%u",
                Device.dwFrame, unsigned(hiz_status.can_cull()), unsigned(hiz_dynamic_mask_recorded_),
                unsigned(!hiz_status.eligible), unsigned(hiz_status.missing_history), unsigned(hiz_status.unsafe_history),
                unsigned(hiz_status.unsupported_format), unsigned(hiz_status.missing_velocity),
                unsigned(hiz_status.incomplete_geometry), unsigned(hiz_status.particle_depth),
                unsigned(hiz_dynamic_mask_enabled && !hiz_dynamic_mask_recorded_),
                hiz_exclusions_.rectangles.size(), unsigned(hiz_exclusions_.unknown), unsigned(hiz_status.invalid_projection));
        const auto* masks = fsr3_upscaler_.mask_sources();
        Msg("[renderer-vulkan] frame.cpu frame=%u fence=%.3f acquire=%.3f record=%.3f submit=%.3f present=%.3f "
            "slot-wait=%.3f image-wait=%.3f maintenance=%.3f uploads=%zu upload-wait=%.3f "
            "object-motion=%d motion-vectors=%d hiz-mask=%d aa=%u upscaler=%u shafts=%s camera-motion=%d scene-grade=%d "
            "completion=%s async-compute=%u combined-ui=%u ui-distortion=%u display-grade=%u lighting-depth-io-skipped=%u "
            "composite-direct=%u host-cached-buffers=%llu fsr3-generation-ready=%u fsr3-presents=%llu "
            "fsr-reactive-draws=%zu fsr-composition-draws=%zu",
            Device.dwFrame, timing.fence_ms, timing.acquire_ms, timing.record_ms, timing.submit_ms, timing.present_ms,
            timing.fence_ms - timing.image_fence_ms, timing.image_fence_ms, timing.maintenance_ms,
            pending_uploads, upload_wait_ms_, int(object_motion_needed), int(object_motion_vectors_needed_),
            int(hiz_dynamic_mask_recorded_), effective_antialiasing(), effective_spatial_upscaler(),
            sun_shafts_active_ ? (spatial_fxaa ? "scene" : "output") : "off", int(camera_motion_needed), int(spatial_grade),
            window_.frame().uses_completion_timeline() ? "timeline" : "fence", unsigned(timing.asynchronous_compute),
            unsigned(timing.combined_presentation_ui), unsigned(ui_distortion), unsigned(grade_display),
            unsigned(timing.lighting_depth_io_skipped), unsigned(timing.composite_reads_scene),
            static_cast<unsigned long long>(BufferResource::preferred_cached_allocations()),
            unsigned(fsr3_upscaler_.frame_generation_ready()),
            static_cast<unsigned long long>(fsr3_upscaler_.frame_generation_present_count()),
            masks ? masks->particles().size() : size_t{}, masks ? masks->surfaces().size() : size_t{});
        if (timing.pass_begin_probe.mode != PassBeginProbeMode::Off)
        {
            const auto& probe = timing.pass_begin_probe;
            Msg("[renderer-vulkan] pass.begin-probe frame=%u mode=%s group=%u offset=%u samples=%u depth-format=%u "
                "gbuffer-explicit-clear=%u lighting-color-clear=%u lighting-depth-control=%u lighting-depth-io-skipped=%u "
                "gbuffer-begin-cpu-ms=%.4f lighting-begin-cpu-ms=%.4f gbuffer-end-cpu-ms=%.4f lighting-end-cpu-ms=%.4f "
                "geometry-draws=%llu geometry-triangles=%llu material-draws=%u",
                Device.dwFrame, pass_begin_probe_name[static_cast<size_t>(probe.mode)],
                Device.dwFrame / pass_begin_probe_interval, probe_offset,
                unsigned(window_.frame().scene_samples()), unsigned(window_.frame().depth_format()),
                unsigned(probe.gbuffer_explicit_clear), unsigned(probe.lighting_color_clear), unsigned(probe.lighting_depth_control),
                unsigned(timing.lighting_depth_io_skipped), probe.gbuffer_begin_cpu_ms, probe.lighting_begin_cpu_ms,
                probe.gbuffer_end_cpu_ms, probe.lighting_end_cpu_ms,
                static_cast<unsigned long long>(probe.geometry_draws),
                static_cast<unsigned long long>(probe.geometry_triangles), probe.material_draws);
        }
        if (vulkan_detailed_diagnostics())
        {
            const auto& recording = timing.recording;
            Msg("[renderer-vulkan] frame.record frame=%u world=%u setup=%.3f prepass=%.3f lighting=%.3f "
                "forward=%.3f postprocess=%.3f display=%.3f close=%.3f", Device.dwFrame, unsigned(render_world),
                recording.setup_ms, recording.prepass_ms, recording.lighting_ms, recording.forward_ms,
                recording.postprocess_ms, recording.display_ms, recording.close_ms);
        }
    }
    if (const auto sampled_frame = window_.frame().sampled_gpu_timing_frame())
    {
        const auto& gpu = *window_.frame().gpu_timing();
        Msg("[renderer-vulkan] frame.gpu frame=%u prepass=%.3f lighting=%.3f forward=%.3f postprocess=%.3f display=%.3f",
            *sampled_frame, gpu.prepass_ms, gpu.lighting_ms, gpu.forward_ms, gpu.postprocess_ms, gpu.display_ms);
    }
    const auto& pass_timings = window_.frame().gpu_pass_timings();
    for (size_t pass = 0; pass < pass_timings.size(); ++pass)
    {
        const auto& timing = pass_timings[pass];
        if (!timing)
            continue;
        if (timing->stage_ms)
            Msg("[renderer-vulkan] pass.gpu frame=%u pass=%s ms=%.6f %s=%.3f",
                timing->frame, FrameRecordingContext::PassNames[pass], timing->elapsed_ms, timing->stage, *timing->stage_ms);
        else if (timing->compute_queue)
            Msg("[renderer-vulkan] pass.gpu frame=%u pass=%s ms=%.6f %s=unavailable queue=compute",
                timing->frame, FrameRecordingContext::PassNames[pass], timing->elapsed_ms, timing->stage);
        else
            Msg("[renderer-vulkan] pass.gpu frame=%u pass=%s ms=%.6f %s=unavailable",
                timing->frame, FrameRecordingContext::PassNames[pass], timing->elapsed_ms, timing->stage);
    }
    if (!publish_frame)
    {
        // Acquire can skip recording entirely. A failed presentation may
        // instead leave submitted GPU work whose resources are still leased.
        if (submitted == before_submission)
            level.discard_detail_generation();
        reset_required_ = true;
        discard_frame_history();
    }
    else
    {
        if (render_world)
        {
            motion_.commit_view();
            previous_tree_wind_ = current_tree_wind_;
            previous_detail_wind_ = current_detail_wind_;
            object_motion_.commit_frame();
        }
        else if (retain_scene)
            object_motion_.discard_frame();
        else
        {
            hud_history_.finish(0);
            motion_.reset_history();
            object_motion_.reset();
        }
        if (temporal_exposure)
            exposure_.commit_frame();
        else
            exposure_.reset_history();
        if (render_world && temporal_jitter_active_)
        {
            if (temporal_.active())
                temporal_.commit_frame();
            if (fsr3_upscaler_.active())
                fsr3_upscaler_.commit_frame();
            ++temporal_sample_index_;
        }
        else
        {
            reset_temporal_sampling();
        }
        // Graphics joins the scene and postprocess groups before final
        // submission. The next compute prepass waits on that joined value.
        const auto publish = [&](HistorySource source, bool written)
        {
            history_.publish(source, render_world && written ? submitted : 0);
        };
        if (!retain_scene)
        {
            publish(HistorySource::Camera, motion_.history_valid());
            publish(HistorySource::Objects, object_motion_needed && motion_.history_valid());
        }
        publish(HistorySource::HiZ, hiz_.history_valid());
        publish(HistorySource::MotionMask, hiz_.previous_view_is_dynamic_safe());
        publish(HistorySource::Taa, temporal_.active() && temporal_.history_valid());
        publish(HistorySource::Fsr, fsr3_upscaler_.active() && fsr3_upscaler_.history_valid());
        publish(HistorySource::Exposure, exposure_.history_valid());
        publish(HistorySource::Indirect, indirect_temporal_.history_valid());
        publish(HistorySource::Reservoir, indirect_recorded_image_ != UINT32_MAX);
        if (screenshot_requested_ && readback_enabled_)
            screenshot_ready_ = wait_idle();
    }
    if (status == FrameStatus::Presented)
    {
        local_shadows_.commit_cache();
        screenshot_requested_ = false;
    }
    if (Device.dwPrecacheFrame == 1)
        save_pipeline_cache();
    model_draws_.clear();
    shadow_model_draws_.clear();
    shadow_draw_lookup_.clear();
    particle_draws_.clear();
    level_draws_.clear();
    level_draw_lookup_.clear();
    current_level_ = nullptr;
    ui_.reset_frame();
    return true;
}

void VulkanGameDevice::record_sky_probe_slice(const FrameRecordingContext& frame, const LevelRayScene& scene)
{
    if (!sky_probe_textures_ || sky_probe_failed_ || !g_pGameLevel ||
        frame.frame_index >= sky_probe_recorded_.size() || sky_probe_recorded_[frame.frame_index])
        return;
    std::string error;
    if (!sky_probe_bake_)
    {
        const Fbox& bounds = g_pGameLevel->ObjectSpace.GetBoundingVolume();
        const auto& physical = window_.physical();
        auto pass = std::make_unique<SkyProbeBakePass>();
        if (!sky_probe_layout_.initialize({bounds.vMin.x, bounds.vMin.y, bounds.vMin.z},
                {bounds.vMax.x, bounds.vMax.y, bounds.vMax.z}, 4.f, 65536) ||
            !pass->initialize(window_.device(), window_.device_proc(), physical.properties.limits,
                physical.memory, buffer_upload_.buffer, FrameContext::FramesInFlight,
                pipeline_cache_.handle(), *sky_probe_textures_, read_engine_shader, error) ||
            !sky_probe_results_.initialize(window_.device(),
                VkDeviceSize(sky_probe_layout_.count) * sizeof(SkyProbeVisibility),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                physical.memory, buffer_upload_.buffer, error))
        {
            sky_probe_failed_ = true;
            Msg("! [renderer-vulkan] sky probe initialization: %s", error.empty() ? "invalid level bounds" : error.c_str());
            return;
        }
        sky_probe_bake_ = std::move(pass);
    }
    const uint32_t count = std::min(SkyProbeBakePass::ProbesPerSlice, sky_probe_layout_.count - sky_probe_next_);
    if (!count)
        return;
    if (!sky_probe_bake_->record(frame.command_buffer, frame.frame_index, scene, sky_probe_layout_,
            sky_probe_results_, sky_probe_next_, count, 500.f, error))
    {
        sky_probe_failed_ = true;
        Msg("! [renderer-vulkan] sky probe recording: %s", error.c_str());
        return;
    }
    VkMemoryBarrier host_read{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    host_read.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    host_read.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    rhi_commands::barriers(frame_dispatch_.cmd_pipeline_barrier, frame.command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &host_read, 0, nullptr, 0, nullptr);
    sky_probe_recorded_[frame.frame_index] = count;
}

bool VulkanGameDevice::record_ray_visibility(const FrameRecordingContext& frame, const GpuLevel& level,
    const SunShadowUniform& shadow, const DeferredLight& light, void* user)
{
    auto& device = *static_cast<VulkanGameDevice*>(user);
    if (!device.ray_queries_ || frame.image_index >= device.ray_frames_.count()) return false;
    const float direction[]{-light.direction_ambient[0], -light.direction_ambient[1],
        -light.direction_ambient[2], 500.f};
    const uint64_t pixels = uint64_t(frame.extent.width) * frame.extent.height;
    std::string error;
    auto& rays = device.ray_frames_.rays(frame.image_index);
    auto& hits = device.ray_frames_.hits(frame.image_index);
    static_assert(FrameContext::FramesInFlight == LevelRayScene::FrameSlots);
    const LevelRayScene* ray_scene = &level.ray_scene();
    std::vector<TextureMatrixSet> model_matrices;
    if (device.model_ray_preparer_ && frame.frame_index < LevelRayScene::FrameSlots)
    {
        auto batches = level.ray_geometry_batches();
        for (size_t i = 0; i < batches.size(); ++i)
            if (!batches[i].geometries.empty()) batches[i].external_blas = level.ray_scene().batch_blas_address(i);
        std::vector<const ModelDraw*> draws;
        for (const auto& draw : device.shadow_model_draws_)
            if (!draw.hud && draw.model && draw.model->ray_geometry_enabled()) draws.push_back(&draw);
        std::sort(draws.begin(), draws.end(), [](const ModelDraw* a, const ModelDraw* b) {
            if (a->model != b->model) return std::less<GpuModel*>{}(a->model, b->model);
            if (a->instance != b->instance) return std::less<const void*>{}(a->instance, b->instance);
            return a->world < b->world;
        });
        bool refit_tlas = false;
        ModelRayKey key;
        ModelRayRecording recording;
        for (const auto* draw : draws)
        {
            VkTransformMatrixKHR world{};
            for (unsigned row = 0; row < 3; ++row)
                for (unsigned column = 0; column < 4; ++column)
                    world.matrix[row][column] = draw->world[column * 4 + row];
            if (!draw->model->capture_ray_key(draw->skeleton, frame.frame_index, key)) continue;
            std::string issue;
            if (!recording.append(key, world, batches, model_matrices, refit_tlas,
                    [&](RayGeometryBatch& batch, std::vector<TextureMatrixSet>& matrices, bool& updated) {
                        return device.model_ray_preparer_(*draw->model, draw->skeleton, key,
                            frame.command_buffer, world, batch, matrices, updated, issue);
                    }) && Device.dwFrame % 300 == 0)
                Msg("! [renderer-vulkan] model ray preparation skipped: %s", issue.c_str());
        }
        if (!model_matrices.empty())
        {
            uint64_t revision = 1469598103934665603ull;
            const auto mix = [&](uint64_t value) { revision = (revision ^ value) * 1099511628211ull; };
            for (const auto& batch : batches)
            {
                mix(batch.external_blas); mix(batch.geometries.size());
                for (size_t i = 0; i < batch.geometries.size(); ++i)
                {
                    const auto& triangles = batch.geometries[i].geometry.triangles;
                    mix(triangles.vertexData.deviceAddress); mix(triangles.indexData.deviceAddress);
                    mix(triangles.vertexStride); mix(triangles.maxVertex); mix(batch.geometries[i].flags);
                    uint32_t cutoff_bits{};
                    std::memcpy(&cutoff_bits, &batch.alpha_cutoffs[i], sizeof(cutoff_bits));
                    mix(cutoff_bits);
                    mix(batch.primitive_counts[i]); mix(batch.material_ids[i]); mix(batch.texture_slots[i]);
                    mix(batch.diffuse_texture_slots[i]); mix(batch.pbr_texture_slots[i]);
                    mix(batch.metallic_texture_slots[i]); mix(batch.roughness_texture_slots[i]);
                    mix(batch.ao_texture_slots[i]);
                    mix(batch.normal_texture_slots[i]); mix(batch.normal_aux_texture_slots[i]);
                    if (i < batch.terrain_texture_slots.size())
                        for (uint32_t slot : batch.terrain_texture_slots[i]) mix(slot);
                    if (i < batch.terrain_scales.size())
                    {
                        uint32_t scale_bits{};
                        std::memcpy(&scale_bits, &batch.terrain_scales[i], sizeof(scale_bits));
                        mix(scale_bits);
                    }
                    if (i < batch.parallax_heights.size())
                    {
                        uint32_t height_bits{};
                        std::memcpy(&height_bits, &batch.parallax_heights[i], sizeof(height_bits));
                        mix(height_bits);
                    }
                    if (!batch.material_flags.empty()) mix(batch.material_flags[i]);
                }
            }
            const auto& window = device.window_;
            const auto& ray = device.ray_device_;
            if (ray.valid)
            {
                std::vector<PendingBufferUpload> pending;
                device.recorded_ray_slot_ = frame.frame_index;
                if (device.model_ray_scenes_.prepare(frame.frame_index, revision, frame.command_buffer,
                        window.device(), window.queue(), window.frame().command_pool(), window.physical().memory,
                        device.buffer_upload_, pending, batches, ray.dispatch, ray.acceleration, error, refit_tlas))
                    ray_scene = device.model_ray_scenes_.scene(frame.frame_index);
                else if (Device.dwFrame % 300 == 0)
                    Msg("! [renderer-vulkan] model ray scene unavailable: %s", error.c_str());
            }
        }
    }
    std::vector<RayTextureTransform> transforms;
    transforms.reserve(level.ray_scene().hit_geometry_count());
    for (const auto& batch : level.ray_texture_matrices())
        for (const auto& matrix : batch)
        {
            RayTextureTransform transform;
            if (matrix.enabled[0])
            {
                const auto rows = matrix.values[0].evaluate(Device.fTimeGlobal,
                    reinterpret_cast<const float*>(&Device.mView));
                std::copy(rows[0].begin(), rows[0].end(), transform.row0);
                std::copy(rows[1].begin(), rows[1].end(), transform.row1);
            }
            if (matrix.enabled[1])
            {
                const auto rows = matrix.values[1].evaluate(Device.fTimeGlobal,
                    reinterpret_cast<const float*>(&Device.mView));
                std::copy(rows[0].begin(), rows[0].end(), transform.detail_row0);
                std::copy(rows[1].begin(), rows[1].end(), transform.detail_row1);
            }
            transforms.push_back(transform);
        }
    if (ray_scene != &level.ray_scene() && device.sky_probe_textures_ &&
        !device.sky_probe_failed_ && !level.ray_scene().write_texture_transforms(frame.frame_index, transforms, error))
    {
        device.sky_probe_failed_ = true;
        Msg("! [renderer-vulkan] sky probe texture transforms: %s", error.c_str());
    }
    if (ray_scene != &level.ray_scene())
        for (const auto& matrix : model_matrices)
        {
            RayTextureTransform transform;
            if (matrix.enabled[0])
            {
                const auto rows = matrix.values[0].evaluate(Device.fTimeGlobal,
                    reinterpret_cast<const float*>(&Device.mView));
                std::copy(rows[0].begin(), rows[0].end(), transform.row0);
                std::copy(rows[1].begin(), rows[1].end(), transform.row1);
            }
            if (matrix.enabled[1])
            {
                const auto rows = matrix.values[1].evaluate(Device.fTimeGlobal,
                    reinterpret_cast<const float*>(&Device.mView));
                std::copy(rows[0].begin(), rows[0].end(), transform.detail_row0);
                std::copy(rows[1].begin(), rows[1].end(), transform.detail_row1);
            }
            transforms.push_back(transform);
        }
    if (!ray_scene->write_texture_transforms(frame.frame_index, transforms, error) ||
        !device.ray_frames_.generator().record(frame, shadow.inverse_view_projection, direction) ||
        !device.ray_queries_->record(frame.command_buffer, frame.frame_index, *ray_scene, rays, hits,
            static_cast<uint32_t>(pixels), error) ||
        !device.ray_frames_.visibility().record(frame, device.ray_frames_.layout(frame.image_index)))
    {
        Msg("! [renderer-vulkan] RT visibility recording failed: %s", error.c_str());
        return false;
    }
    device.record_sky_probe_slice(frame, level.ray_scene());
    device.ray_frames_.mark_recorded(frame.image_index);
    const VkImageView visibility = device.ray_frames_.view(frame.image_index);
    if (device.targets_.depth_only())
        device.forward_visibility_view_ = device.vsm_ray_visibility_ ? visibility : VK_NULL_HANDLE;
    else
        device.deferred_.bind_ray_visibility(device.targets_.lighting_set(frame.image_index),
            visibility, device.targets_.sampler());
    if (shadow.hemi_color[3] > 0.f && device.indirect_surfaces_ &&
        device.indirect_frames_.output_view(frame.image_index))
    {
        std::vector<IndirectLocalLight> indirect_lights;
        indirect_lights.reserve(std::min<size_t>(device.light_candidates_.size(), LocalLightCapacity));
        for (const auto& candidate : device.light_candidates_)
        {
            const auto& source = *candidate.light;
            if (!source.indirect || indirect_lights.size() >= LocalLightCapacity) continue;
            IndirectLocalLight local{};
            for (unsigned axis = 0; axis < 3; ++axis)
            {
                local.position_range[axis] = source.position[axis];
                local.direction_cone[axis] = source.direction[axis];
                local.color_type[axis] = std::isfinite(source.color[axis]) ? std::max(source.color[axis], 0.f) : 0.f;
            }
            local.position_range[3] = std::clamp(source.range, .2f, 1000.f);
            local.direction_cone[3] = std::cos(std::clamp(source.cone, .15f, 3.f) * .5f);
            local.color_type[3] = (source.type == VulkanLightType::Spot ? IndirectLocalLightSpotFlag : 0.f) +
                (source.shadow ? IndirectLocalLightShadowFlag : 0.f);
            std::copy(source.right.begin(), source.right.end(), local.spot_right);
            local.spot_right[3] = std::tan(std::clamp(source.cone, .15f, 3.f) * .5f);
            if (source.type == VulkanLightType::Spot && !source.texture.empty())
            {
                const auto found = std::find_if(device.indirect_projections_.begin(), device.indirect_projections_.end(),
                    [&](const auto& item) { return item.first == source.texture; });
                if (found != device.indirect_projections_.end())
                    local.projection_slot = static_cast<uint32_t>(found - device.indirect_projections_.begin());
            }
            indirect_lights.push_back(local);
        }
        std::vector<VkImageView> projection_views;
        for (const auto& projection : device.indirect_projections_) projection_views.push_back(projection.second);
        const VkImageView motion_view = device.motion_.ready() ? device.motion_.view(frame.image_index) :
            device.targets_.depth_only() ? device.targets_.sampled_depth_view(frame.image_index) :
            device.targets_.normal_view(frame.image_index);
        const bool motion_history_valid = device.motion_.ready() && device.motion_.history_valid();
        std::function<bool(const FrameRecordingContext&)> temporal_resolve;
        if (device.indirect_temporal_.ready())
            temporal_resolve = [&device](const FrameRecordingContext& recorded) {
                return device.indirect_temporal_.record_standalone(recorded);
            };
        if (!device.indirect_frames_.record(frame, *ray_scene, *device.indirect_surfaces_,
                shadow.inverse_view_projection, 100.f, Device.dwFrame, direction, shadow.hemi_color,
                light.color, indirect_lights, error, projection_views, device.textures_.sampler(),
                motion_view, motion_history_valid, motion_history_valid,
                device.motion_.ready() ? device.motion_.image(frame.image_index) : VK_NULL_HANDLE,
                device.motion_.format() == VK_FORMAT_R16G16B16A16_SFLOAT, temporal_resolve))
        {
            Msg("! [renderer-vulkan] indirect ray recording failed: %s", error.c_str());
            return false;
        }
        VkImageView indirect_view = device.indirect_frames_.output_view(frame.image_index);
        if (device.indirect_temporal_.ready())
            indirect_view = device.indirect_temporal_.view(device.indirect_temporal_.output_slot());
        if (device.targets_.depth_only())
            device.forward_indirect_view_ = indirect_view;
        else
            device.deferred_.bind_indirect_light(device.targets_.lighting_set(frame.image_index),
                indirect_view, device.targets_.sampler());
        device.indirect_recorded_image_ = frame.image_index;
    }
    return true;
}

bool VulkanGameDevice::prepare_ray_frames(std::string& error)
{
    auto& frame = window_.frame();
    const auto& physical = window_.physical();
    std::vector<VkImageView> depth, normal;
    for (uint32_t i = 0; i < frame.image_count(); ++i)
    {
        depth.push_back(targets_.sampled_depth_view(i));
        normal.push_back(targets_.depth_only() ? depth.back() : targets_.normal_view(i));
    }
    return ray_frames_.initialize(physical.handle, window_.device(), window_.device_proc(), frame.extent(),
        depth, normal, targets_.sampler(), physical.properties, physical.memory, buffer_upload_.buffer,
        frame_dispatch_, frame.image_pool(), pipeline_cache_.handle(), error, targets_.depth_only());
}

bool VulkanGameDevice::prepare_vsm_frames(std::string& error)
{
    auto& frame = window_.frame();
    const auto& physical = window_.physical();
    std::vector<VkImageView> depth;
    for (uint32_t i = 0; i < frame.image_count(); ++i)
        depth.push_back(targets_.sampled_depth_view(i));
    // Bound physical atlas memory on Android as well as on desktop.
    if (!vsm_frames_.initialize(physical.handle, window_.device(), window_.device_proc(), frame.extent(),
            depth, targets_.sampler(), frame.depth_format(), 8, 3, 64, 8, 8, physical.properties,
            physical.memory, buffer_upload_.buffer, frame_dispatch_, frame.image_pool(), pipeline_cache_.handle(), error))
        return false;
    deferred_.set_vsm_shadow_pass(vsm_frames_.static_atlas.render_pass(), vsm_frames_.dynamic_atlas.render_pass());
    frame.set_frame_completed_callback(vsm_frame_completed, this);
    vsm_cache_initialized_ = false;
    return true;
}

bool VulkanGameDevice::vsm_frame_completed(uint32_t frame, uint32_t image, void* user, std::string& error)
{
    auto& owner = *static_cast<VulkanGameDevice*>(user);
    if (owner.vsm_work_state_ != VsmWorkState::Waiting || frame != owner.vsm_pending_frame_ ||
        image != owner.vsm_pending_image_) return true;
    auto& resources = owner.vsm_frames_;
    auto& source = resources.image(image);
    if (!read_vsm_dynamic_jobs(source.dynamic_counts, source.dynamic_pages, owner.vsm_pending_cache_.axis,
            owner.vsm_pending_cache_.levels, static_cast<uint32_t>(resources.dynamic_atlas.page_count()),
            owner.vsm_dynamic_jobs_, error)) return false;
    resources.static_atlas.mark_initialized();
    resources.dynamic_atlas.mark_initialized();
    owner.vsm_caster_pending_ = false;
    owner.vsm_caster_waited_ = false;
    if (owner.vsm_pending_caster_scene_)
    {
        auto& worker = owner.vsm_caster_job_;
        if (worker.valid() && worker.wait_for(std::chrono::seconds(0)) == std::future_status::ready)
            worker = {};
        if (!worker.valid())
        {
            std::vector<VsmPageJob> jobs;
            const auto& params = owner.vsm_pending_cache_;
            const auto slots = static_cast<uint32_t>(resources.static_atlas.page_count());
            if (!read_vsm_static_jobs(source.static_work, params.axis, params.levels, params.budget, slots, jobs, error))
                return false;
            if (std::any_of(jobs.begin(), jobs.end(), [](const auto& job) { return job.level != 0; }))
            {
                owner.vsm_caster_wind_ = owner.deferred_.tree_wind_amplitude();
                try
                {
                    worker = std::async(std::launch::async,
                        [scene = owner.vsm_pending_caster_scene_, projection = owner.vsm_pending_clipmap_.projection,
                            jobs = std::move(jobs), slots, wind = owner.vsm_caster_wind_] {
                            return prepare_vsm_far_casters(*scene, projection, jobs, slots, wind);
                        });
                    owner.vsm_caster_pending_ = true;
                }
                catch (const std::system_error& failure)
                {
                    Msg("! [renderer-vulkan] VSM caster worker unavailable: %s", failure.what());
                }
            }
        }
    }
    owner.vsm_work_state_ = VsmWorkState::Ready;
    return true;
}

bool VulkanGameDevice::record_vsm_dynamic_page(const FrameRecordingContext& frame, const float* vp,
    const VsmPageJob& job, void* user, std::string& error)
{
    auto& owner = *static_cast<VulkanGameDevice*>(user);
    VsmLevelPageContext trees{owner.current_level_, &owner.deferred_, false, true};
    return record_vsm_level_page(frame, vp, job, &trees, error) &&
        record_vsm_shadow_models(frame, vp, job, user, error);
}

static bool nearby_vsm_clipmap(const VsmClipmap& cached, const VsmClipmap& current)
{
    const auto& old_projection = cached.projection;
    const auto& new_projection = current.projection;
    if (old_projection.axis != new_projection.axis || old_projection.levels != new_projection.levels ||
        old_projection.near_depth != new_projection.near_depth || old_projection.far_depth != new_projection.far_depth ||
        std::memcmp(old_projection.light_view, new_projection.light_view, sizeof(old_projection.light_view)) != 0)
        return false;
    for (unsigned axis = 0; axis < 2; ++axis)
        if (std::abs(int64_t(cached.cache.base[0][axis]) - current.cache.base[0][axis]) > 1)
            return false;
    return true;
}

bool VulkanGameDevice::record_vsm_requests(const FrameRecordingContext& frame, void* user)
{
    auto& owner = *static_cast<VulkanGameDevice*>(user);
    if (frame.image_index >= owner.vsm_frames_.count()) return false;
    auto& resources = owner.vsm_frames_;
    auto& image = resources.image(frame.image_index);
    std::string error;
    std::optional<VsmPreparedCasters> prepared;
    bool hold_publication = false;
    if (owner.vsm_work_state_ == VsmWorkState::Ready && owner.vsm_caster_pending_)
    {
        auto& worker = owner.vsm_caster_job_;
        if (worker.wait_for(std::chrono::seconds(0)) == std::future_status::ready)
        {
            try
            {
                prepared = worker.get();
            }
            catch (const std::exception& failure)
            {
                Msg("! [renderer-vulkan] VSM caster preparation failed: %s", failure.what());
            }
        }
        else if (!owner.vsm_caster_waited_ && owner.vsm_visible_valid_ &&
            owner.current_level_ == owner.vsm_pending_level_ && owner.current_level_ == owner.vsm_visible_level_ &&
            nearby_vsm_clipmap(owner.vsm_visible_clipmap_, owner.vsm_clipmap_) &&
            nearby_vsm_clipmap(owner.vsm_pending_clipmap_, owner.vsm_clipmap_))
        {
            // Keep the resident table for one additional frame. A late worker
            // cannot defer nearby dynamic shadow updates indefinitely.
            owner.vsm_caster_waited_ = hold_publication = true;
            ++owner.vsm_caster_measurements_.held;
        }
        if (!hold_publication)
            owner.vsm_caster_pending_ = false;
    }
    if (owner.vsm_work_state_ == VsmWorkState::Ready && !hold_publication)
    {
        auto& previous = resources.image(owner.vsm_pending_image_);
        if (owner.current_level_ == owner.vsm_pending_level_)
        {
            VsmLevelPageContext level{owner.current_level_, &owner.deferred_, true, false};
            auto& metrics = owner.vsm_caster_measurements_;
            if (prepared && !frame.geometry_scissor && owner.vsm_caster_wind_ == owner.deferred_.tree_wind_amplitude() &&
                owner.vsm_pending_caster_scene_ == owner.current_level_->vsm_caster_scene())
            {
                level.prepared = &*prepared;
                metrics.prepared_pages += prepared->pages;
                metrics.casters += prepared->casters;
                metrics.worker_ms += prepared->milliseconds;
            }
            const auto record_start = std::chrono::steady_clock::now();
            const auto draws = owner.deferred_.draw_calls();
            const auto triangles = owner.deferred_.triangles();
            const bool static_recorded = resources.cache.render_and_publish(resources.static_atlas, frame,
                    owner.vsm_pending_clipmap_.projection, owner.vsm_pending_cache_, previous.needed,
                    previous.static_table, resources.static_slots, previous.static_work,
                    record_vsm_level_page, &level, error, prepare_vsm_level_page);
            metrics.record_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - record_start).count();
            metrics.draws += owner.deferred_.draw_calls() - draws;
            metrics.triangles += owner.deferred_.triangles() - triangles;
            if (!static_recorded ||
                !record_vsm_pages(resources.dynamic_atlas, frame, owner.vsm_pending_clipmap_.projection,
                    owner.vsm_dynamic_jobs_, record_vsm_dynamic_page, &owner, error))
            {
                Msg("! [renderer-vulkan] VSM page rendering failed: %s", error.c_str());
                return false;
            }
            VkMemoryBarrier before{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            before.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            before.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
            rhi_commands::barriers(owner.frame_dispatch_.cmd_pipeline_barrier, frame.command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &before, 0, nullptr, 0, nullptr);
            rhi_commands::copyBuffer(owner.buffer_upload_.cmd_copy_buffer, frame.command_buffer,
                previous.static_table.handle(), resources.visible_static_table.handle(), resources.visible_static_table.size());
            rhi_commands::copyBuffer(owner.buffer_upload_.cmd_copy_buffer, frame.command_buffer,
                previous.dynamic_table.handle(), resources.visible_dynamic_table.handle(), resources.visible_dynamic_table.size());
            VkMemoryBarrier after{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            after.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            after.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            rhi_commands::barriers(owner.frame_dispatch_.cmd_pipeline_barrier, frame.command_buffer, VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &after, 0, nullptr, 0, nullptr);
            owner.vsm_visible_clipmap_ = owner.vsm_pending_clipmap_;
            owner.vsm_visible_level_ = owner.current_level_;
            owner.vsm_visible_valid_ = true;
            ++metrics.publications;
        }
        else owner.vsm_visible_valid_ = false;
        owner.vsm_work_state_ = VsmWorkState::Idle;
        owner.vsm_dynamic_jobs_.clear();
        owner.vsm_pending_caster_scene_.reset();
    }
    if (vulkan_diagnostic_sample(Device.dwFrame))
    {
        const auto& m = owner.vsm_caster_measurements_;
        Msg("[renderer-vulkan] vsm.casters frame=%u publications=%llu held=%llu prepared-pages=%llu "
            "casters=%llu draws=%llu triangles=%llu worker-ms=%.3f record-ms=%.3f", Device.dwFrame,
            static_cast<unsigned long long>(m.publications), static_cast<unsigned long long>(m.held),
            static_cast<unsigned long long>(m.prepared_pages), static_cast<unsigned long long>(m.casters),
            static_cast<unsigned long long>(m.draws), static_cast<unsigned long long>(m.triangles),
            m.worker_ms, m.record_ms);
    }
    if (owner.vsm_visible_valid_ && owner.current_level_ == owner.vsm_visible_level_)
    {
        auto resolve = owner.vsm_visible_clipmap_.resolve;
        std::copy_n(owner.vsm_clipmap_.resolve.inverse_view_projection, 16, resolve.inverse_view_projection);
        resolve.page_size = resources.static_atlas.page_size();
        resolve.static_columns = resources.static_atlas.columns();
        resolve.dynamic_columns = resources.dynamic_atlas.columns();
        resolve.static_slots = static_cast<uint32_t>(resources.static_atlas.page_count());
        resolve.dynamic_slots = static_cast<uint32_t>(resources.dynamic_atlas.page_count());
        resolve.dynamic_enabled = 1; resolve.bias = .0015f;
        const bool ray = owner.vsm_ray_visibility_;
        if (!resources.resolve.record(frame, resolve, image.output_layout, error, UINT32_MAX,
                &resources.visible_static_table, &resources.visible_dynamic_table,
                ray ? owner.ray_frames_.view(frame.image_index) : VK_NULL_HANDLE,
                ray ? owner.targets_.sampler() : VK_NULL_HANDLE) ||
            !owner.sun_shadows_.set_visibility_enabled(frame.image_index, true, error))
        {
            Msg("! [renderer-vulkan] VSM visibility resolve failed: %s", error.c_str());
            return false;
        }
        image.output_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        if (owner.targets_.depth_only())
            owner.forward_visibility_view_ = image.output_view;
        else
            owner.deferred_.bind_ray_visibility(owner.targets_.lighting_set(frame.image_index), image.output_view,
                owner.targets_.sampler());
    }
    if (owner.vsm_work_state_ != VsmWorkState::Idle) return true;
    auto params = owner.vsm_clipmap_.cache;
    params.frame = Device.dwFrame; params.refresh_interval = 120; params.budget = 24;
    const auto& previous = owner.vsm_previous_clipmap_.projection;
    const auto& current = owner.vsm_clipmap_.projection;
    auto demand = owner.vsm_clipmap_.demand;
    demand.page_size = resources.static_atlas.page_size();
    params.force_dirty = !owner.vsm_previous_valid_ || owner.current_level_ != owner.vsm_previous_level_ ||
        std::memcmp(previous.light_view, current.light_view, sizeof(current.light_view)) != 0 ||
        previous.near_depth != current.near_depth || previous.far_depth != current.far_depth;
    if ((!owner.vsm_cache_initialized_ &&
            (!resources.static_atlas.initialize_layout(frame.command_buffer, error) ||
             !resources.dynamic_atlas.initialize_layout(frame.command_buffer, error) ||
             !resources.cache.reset(frame.command_buffer, resources.static_slots, error))) ||
        !resources.demand.record(frame, demand, error) ||
        !resources.cache.prepare(frame.command_buffer, frame.frame_index, params, image.needed, image.static_table,
            resources.static_slots, image.static_work, error) ||
        !resources.allocator.record(frame.command_buffer, frame.frame_index, params.axis, params.levels,
            static_cast<uint32_t>(resources.dynamic_atlas.page_count()), image.needed, image.dynamic_table,
            image.dynamic_pages, image.dynamic_counts, error))
    {
        Msg("! [renderer-vulkan] VSM page preparation failed: %s", error.c_str());
        return false;
    }
    owner.vsm_cache_initialized_ = true;
    owner.vsm_pending_frame_ = frame.frame_index;
    owner.vsm_pending_image_ = frame.image_index;
    owner.vsm_pending_level_ = owner.current_level_;
    if (owner.current_level_ && !owner.current_level_->has_cluster_visibility())
        owner.vsm_pending_caster_scene_ = owner.current_level_->vsm_caster_scene();
    owner.vsm_pending_clipmap_ = owner.vsm_clipmap_;
    owner.vsm_pending_cache_ = params;
    owner.vsm_previous_clipmap_ = owner.vsm_clipmap_;
    owner.vsm_previous_level_ = owner.current_level_;
    owner.vsm_previous_valid_ = true;
    owner.vsm_work_state_ = VsmWorkState::Waiting;
    return true;
}

void VulkanGameDevice::release_vsm_frames()
{
    frame_.set_vsm_recorder(nullptr, nullptr);
    window_.frame().set_frame_completed_callback(nullptr, nullptr);
    deferred_.set_vsm_shadow_pass(VK_NULL_HANDLE);
    vsm_frames_.destroy();
    vsm_cache_initialized_ = false;
    vsm_work_state_ = VsmWorkState::Idle;
    vsm_previous_valid_ = false;
    vsm_visible_valid_ = false;
    vsm_visible_level_ = nullptr;
    vsm_pending_level_ = vsm_previous_level_ = nullptr;
    vsm_dynamic_jobs_.clear();
    vsm_pending_caster_scene_.reset();
    vsm_caster_job_ = {};
    vsm_caster_pending_ = vsm_caster_waited_ = false;
    vsm_caster_measurements_ = {};
}

bool VulkanGameDevice::prepare_indirect_frames(RaySurfacePass& surfaces,
    BindlessTextureTable& alpha_textures, std::string& error)
{
    release_indirect_frames();
    auto& frame = window_.frame();
    const auto& physical = window_.physical();
    if (!physical.features.shaderStorageImageExtendedFormats)
    { error = "indirect output requires extended storage image formats"; return false; }
    std::vector<VkImageView> depth, normal, albedo, surface;
    std::vector<VkImage> depth_images, normal_images, albedo_images, surface_images;
    for (uint32_t i = 0; i < frame.image_count(); ++i)
    {
        depth.push_back(targets_.sampled_depth_view(i));
        normal.push_back(targets_.depth_only() ? depth.back() : targets_.normal_view(i));
        depth_images.push_back(targets_.sampled_depth_image(i));
        normal_images.push_back(targets_.depth_only() ? depth_images.back() : targets_.normal_image(i));
        if (targets_.depth_only()) continue;
        albedo.push_back(targets_.albedo_view(i));
        surface.push_back(targets_.surface_view(i));
        albedo_images.push_back(targets_.albedo_image(i));
        surface_images.push_back(targets_.surface_image(i));
    }
    const VkExtent2D full = frame.extent();
    VkExtent2D extent{full.width / 2 + full.width % 2, full.height / 2 + full.height % 2};
#if defined(XR_PLATFORM_ANDROID)
    // Bound per-swapchain-image ray working sets on mobile before allocating.
    constexpr uint64_t indirect_budget = 64ull * 1024 * 1024;
    const uint64_t reservoir_history_bytes = sizeof(RestirGIReservoir) * 2;
    const uint64_t history_bytes_per_swap_image =
        (reservoir_history_bytes + frame.image_count() - 1) / frame.image_count();
    const uint64_t bytes_per_pixel = sizeof(RayQueryInput) * 3 + sizeof(RayQueryHit) * 3 +
        sizeof(RaySurface) + sizeof(float) * 8 + 8 + history_bytes_per_swap_image;
    while ((extent.width > 1 || extent.height > 1) &&
        uint64_t(extent.width) * extent.height * frame.image_count() * bytes_per_pixel > indirect_budget)
    {
        extent.width = extent.width / 2 + extent.width % 2;
        extent.height = extent.height / 2 + extent.height % 2;
    }
#endif
    bool prepared = false;
    while (extent.width && extent.height)
    {
        if (indirect_frames_.initialize(window_.device(), window_.device_proc(), extent, depth, normal,
                targets_.sampler(), physical.properties, physical.memory, buffer_upload_.buffer,
                alpha_textures, pipeline_cache_.handle(), error, depth_images, normal_images,
                albedo, surface, albedo_images, surface_images, &targets_.image_sharing(), targets_.depth_only()))
        {
            if (indirect_frames_.prepare_output(physical.handle, window_.device(), window_.device_proc(),
                    frame_dispatch_, frame.image_pool(), pipeline_cache_.handle(), error))
                prepared = true;
            else
                indirect_frames_.destroy();
            break;
        }
        indirect_frames_.destroy();
        if (extent.width == 1 && extent.height == 1) break;
        extent.width = extent.width / 2 + extent.width % 2;
        extent.height = extent.height / 2 + extent.height % 2;
    }
    if (!prepared) return false;
    if (!indirect_frames_.projection_capacity())
        Msg("! [renderer-vulkan] indirect spotlight textures unavailable; using untextured GI");
    if (motion_.ready())
    {
        std::vector<VkImageView> scene_views, motion_views;
        for (uint32_t i = 0; i < frame.image_count(); ++i)
        {
            scene_views.push_back(indirect_frames_.output_view(i));
            motion_views.push_back(motion_.view(i));
        }
        std::string temporal_error;
        if (indirect_temporal_.initialize(physical.handle, window_.device(), window_.device_proc(), extent,
                scene_views, motion_views, depth, physical.memory, frame_dispatch_, pipeline_cache_.handle(),
                temporal_error, &frame.image_pool(), motion_.format() == VK_FORMAT_R16G16B16A16_SFLOAT, true))
            indirect_temporal_.set_active(true);
        else
            Msg("! [renderer-vulkan] indirect temporal resolve unavailable: %s", temporal_error.c_str());
    }
    indirect_surfaces_ = &surfaces;
    indirect_alpha_textures_ = &alpha_textures;
    rtgi_available = 1;
    error.clear();
    return true;
}

void VulkanGameDevice::release_indirect_frames()
{
    for (uint32_t i = 0; i < ray_frames_.count(); ++i)
        deferred_.bind_indirect_light(targets_.lighting_set(i), targets_.sampled_depth_view(i), targets_.sampler());
    indirect_temporal_.destroy();
    indirect_frames_.destroy();
    indirect_surfaces_ = nullptr;
    indirect_alpha_textures_ = nullptr;
    indirect_recorded_image_ = UINT32_MAX;
    rtgi_available = 0;
}

void VulkanGameDevice::release_ray_frames()
{
    release_screen_ray_frames();
    sky_probe_textures_ = nullptr;
    sky_probe_bake_.reset();
    sky_probe_results_.destroy();
    sky_probe_layout_ = {};
    sky_probe_next_ = 0;
    sky_probe_completed_end_ = 0;
    sky_probe_submitted_end_ = {};
    sky_probe_cpu_.clear();
    sky_probe_failed_ = false;
    sky_probe_recorded_ = {};
}

void VulkanGameDevice::release_screen_ray_frames()
{
    release_indirect_frames();
    model_ray_scenes_.destroy();
    ray_queries_ = nullptr;
    frame_.set_ray_recorder(nullptr, nullptr);
    // Callers wait for the GPU before release. Restore valid descriptors before
    // destroying the visibility views, including when a level is unloaded.
    for (uint32_t i = 0; i < ray_frames_.count(); ++i)
        deferred_.bind_ray_visibility(targets_.lighting_set(i), targets_.sampled_depth_view(i), targets_.sampler());
    ray_frames_.destroy();
}

GBufferMsaaConfig VulkanGameDevice::negotiate_requested_msaa()
{
    if (gbuffer_msaa_samples != 2 && gbuffer_msaa_samples != 4 && gbuffer_msaa_samples != 8)
        return {};
    const auto& physical = window_.physical();
    const auto& frame = window_.frame();
    GBufferMsaaConfig negotiated{};
    std::string error;
    const auto requested = static_cast<VkSampleCountFlagBits>(gbuffer_msaa_samples);
    if (window_.gbuffer_msaa_resolve_available() &&
        negotiate_gbuffer_msaa(physical.handle, physical.properties, VK_FORMAT_R8G8B8A8_UNORM,
            frame.depth_format(), requested, window_.image_format_properties(),
            window_.depth_stencil_resolve_properties(), window_.create_render_pass2(), negotiated, error,
            frame.scene_format()))
        return negotiated;
    Msg("! [renderer-vulkan] requested %ux G-buffer MSAA unavailable; using single-sample rendering: %s",
        gbuffer_msaa_samples, error.empty() ? "render-pass depth resolve unsupported" : error.c_str());
    return {};
}

bool VulkanGameDevice::initialize_hud_shadow(std::string& error)
{
    if (hud_depth_.render_pass()) return true;
    const auto device = window_.device();
    const auto get = window_.device_proc();
    const ShaderModuleDispatch modules{proc<PFN_vkCreateShaderModule>(device, get, "vkCreateShaderModule"),
        proc<PFN_vkDestroyShaderModule>(device, get, "vkDestroyShaderModule")};
    const auto load = [&](const char* name, ShaderModule& shader) {
        std::vector<uint8_t> bytes;
        return read_engine_shader(name, bytes, error) &&
            shader.initialize_bytes(device, modules, bytes.data(), bytes.size(), error);
    };
    ShaderModule rigid, skin, fragment;
    if (!load("vk/hud_shadow.vs.spv", rigid) || !load("vk/hud_shadow_skin.vs.spv", skin) ||
        !load("vk/hud_shadow.ps.spv", fragment))
        return false;
    auto& frame = window_.frame();
    const uint32_t size = std::min(frame.extent().height, SunShadowTargets::Size);
    if (!hud_depth_.initialize(device, frame.depth_format(), uint32_t(frame.image_count()),
            window_.physical().memory, frame_dispatch_, buffer_upload_.buffer, create_sampler_, destroy_sampler_,
            error, frame.image_pool().initialized() ? &frame.image_pool() : nullptr, size))
        return false;
    std::vector<VkImageView> views;
    for (uint32_t image = 0; image < frame.image_count(); ++image)
        views.push_back(hud_depth_.view(image));
    if (deferred_.prepare_hud_shadow(hud_depth_.render_pass(), hud_depth_.sampler(), views,
            rigid.handle(), skin.handle(), fragment.handle(), error))
        return true;
    hud_depth_.destroy();
    return false;
}

bool VulkanGameDevice::initialize_sun_shadow_targets(std::string& error)
{
    auto& frame = window_.frame();
    const auto& physical = window_.physical();
    FrameImagePool* pool = frame.image_pool().initialized() ? &frame.image_pool() : nullptr;
    const VkFormat previous_format = sun_shadows_.format();
    VkFormat format = previous_format != VK_FORMAT_UNDEFINED ? previous_format : frame.depth_format();
    uint32_t size = SunShadowTargets::Size;
#if defined(XR_PLATFORM_ANDROID)
    constexpr uint32_t preset_size = 1536;
#else
    const uint32_t preset_size = quality_preset >= DefaultVulkanQuality ? 2048u : size;
#endif
    const uint32_t preferred_size = sun_map_size ? sun_map_size : preset_size;
    const auto& limits = physical.properties.limits;
    if (std::min({limits.maxImageDimension2D, limits.maxFramebufferWidth, limits.maxFramebufferHeight}) >= preferred_size)
        size = preferred_size;
#if defined(XR_PLATFORM_ANDROID)
    const auto query = window_.image_format_properties();
    VkImageFormatProperties properties{};
    constexpr auto usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    if (previous_format == VK_FORMAT_UNDEFINED && query &&
        query(physical.handle, VK_FORMAT_D16_UNORM, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL,
            usage, 0, &properties) == VK_SUCCESS &&
        properties.maxExtent.width >= size && properties.maxExtent.height >= size &&
        (properties.sampleCounts & VK_SAMPLE_COUNT_1_BIT))
    {
        // The primary map is orthographic over 319 m. D16 depth steps are
        // about 5 mm here, well below the receiver bias and a shadow texel.
        format = VK_FORMAT_D16_UNORM;
    }
#endif
    const auto initialize = [&](VkFormat depth, uint32_t extent)
    {
        const auto get_granularity = proc<PFN_vkGetRenderAreaGranularity>(window_.device(),
            window_.device_proc(), "vkGetRenderAreaGranularity");
        return sun_shadows_.initialize(window_.device(), depth, static_cast<uint32_t>(frame.image_count()),
            physical.memory, frame_dispatch_, buffer_upload_.buffer, create_sampler_, destroy_sampler_, error, pool, extent,
            get_granularity);
    };
    const auto try_format = [&](VkFormat depth)
    {
        if (initialize(depth, size))
            return true;
        if (size == SunShadowTargets::Size)
            return false;
        Msg("! [renderer-vulkan] %u sun shadow map unavailable, retrying at %u: %s",
            size, SunShadowTargets::Size, error.c_str());
        return initialize(depth, SunShadowTargets::Size);
    };
    if (!try_format(format))
    {
        // Once pipelines exist, a resize must retain their attachment format.
        if (previous_format != VK_FORMAT_UNDEFINED || format == frame.depth_format())
            return false;
        Msg("! [renderer-vulkan] compact sun shadow depth unavailable: %s", error.c_str());
        if (!try_format(frame.depth_format()))
            return false;
    }
    Msg("[renderer-vulkan] shadow.primary format=%d scene-format=%d size=%u",
        int(sun_shadows_.format()), int(frame.depth_format()), sun_shadows_.size());
    return true;
}

bool VulkanGameDevice::initialize_gbuffer_targets(std::string& error, const GBufferMsaaConfig* preselected)
{
    gbuffer_msaa_request_ = gbuffer_msaa_samples;
    const auto& physical = window_.physical();
    auto& frame = window_.frame();
    const auto negotiated = gbuffer_msaa_configured_ ? gbuffer_msaa_config_ :
        preselected ? *preselected : negotiate_requested_msaa();
    const auto* msaa = negotiated.samples != VK_SAMPLE_COUNT_1_BIT ? &negotiated : nullptr;
    const VkSampleCountFlagBits requested_scene_samples = msaa ? msaa->samples : VK_SAMPLE_COUNT_1_BIT;
    const VkExtent2D presentation_extent = frame.presentation_extent();
    if (frame.scene_samples() != requested_scene_samples &&
        !window_.recreate_frame(presentation_extent, requested_scene_samples, error))
    {
        if (!msaa || frame.device_lost() || frame.surface_lost())
            return false;
        Msg("! [renderer-vulkan] %ux MSAA scene creation failed; retrying single-sample: %s",
            gbuffer_msaa_samples, error.c_str());
        msaa = nullptr;
        if (!window_.recreate_frame(presentation_extent, VK_SAMPLE_COUNT_1_BIT, error))
            return false;
    }

    const FrameImageSharing sharing = frame_image_sharing(physical.graphics_present_family,
        physical.compute_queue_family);
    const auto initialize = [&](const GBufferMsaaConfig* config)
    {
        if (use_forward_plus)
            return targets_.initialize_forward_depth(physical.handle, window_.device(), frame.extent(),
                static_cast<uint32_t>(frame.image_count()), frame.depth_format(), physical.memory,
                frame_dispatch_, create_sampler_, destroy_sampler_, error, &frame.image_pool(), false, config, &sharing);
        GBufferCombineRequest trial{};
        if (!config && !pass_begin_probe_enabled && physical.gbuffer_counters && skip_unused_lighting_depth_io)
        {
            trial.queries = frame.prepare_gbuffer_queries(window_.device_proc(), physical.gbuffer_counters);
            if (trial.queries)
            {
                constexpr auto color = VK_FORMAT_R8G8B8A8_UNORM;
                const GBufferPassKey base{{color, color, color, frame.depth_format()}};
                const uint32_t readers = GBufferReads::Combine | GBufferReads::Water |
                    (effective_local_lights() ? GBufferReads::LocalLights : 0u);
                trial.input = {frame.scene_format(), VK_SAMPLE_COUNT_1_BIT, GBufferReads::for_consumers(readers)};
                trial.measurement = {window_.device(), base.combined(trial.input), frame.extent()};
                trial.outputs = frame.scene_color_views();
            }
        }
        return targets_.initialize(physical.handle, window_.device(), frame.extent(),
            static_cast<uint32_t>(frame.image_count()), frame.depth_format(), physical.memory,
            frame_dispatch_, create_sampler_, destroy_sampler_, error, &frame.image_pool(), false, config,
            &sharing, pass_begin_probe_enabled, trial.queries ? &trial : nullptr);
    };
    if (!initialize(msaa))
    {
        if (!msaa || frame.device_lost() || frame.surface_lost())
            return false;
        Msg("! [renderer-vulkan] %ux G-buffer MSAA target creation failed; retrying single-sample: %s",
            gbuffer_msaa_samples, error.c_str());
        error.clear();
        msaa = nullptr;
        if (frame.scene_samples() != VK_SAMPLE_COUNT_1_BIT &&
            !window_.recreate_frame(frame.presentation_extent(), VK_SAMPLE_COUNT_1_BIT, error))
            return false;
        if (!initialize(nullptr))
            return false;
    }
    if (physical.gbuffer_counters)
        Msg("[renderer-vulkan] gbuffer.profile setup views=%u msaa=%d probe=%d",
            unsigned(frame.scene_color_views().size()), int(msaa != nullptr), int(pass_begin_probe_enabled));
    gbuffer_msaa_config_ = msaa ? negotiated : GBufferMsaaConfig{};
    gbuffer_msaa_configured_ = true;
    Msg("[renderer-vulkan] gbuffer.samples=%u", static_cast<uint32_t>(targets_.samples()));
    error.clear();
    return true;
}

bool VulkanGameDevice::recreate_swapchain(VkExtent2D extent, std::string &error, bool recreate_surface)
{
    if (!window_.device() || !extent.width || !extent.height)
    {
        error = "Vulkan swapchain reset requires a live device and nonzero drawable extent";
        return false;
    }
    if (!wait_idle())
    {
        error = "could not wait for Vulkan device before renderer reset";
        return false;
    }

    // Discard requests recorded against the previous surface, even if the
    // replacement needs a retry. The environment still owns its last good set.
    ++surface_generation_;
    history_.invalidate();
    weather_set_ = VK_NULL_HANDLE;
    deferred_.set_forward_weather(VK_NULL_HANDLE);
    const auto previous_samples = targets_.samples();
    if (gbuffer_msaa_request_ != gbuffer_msaa_samples)
        gbuffer_msaa_configured_ = false;
    if (gpu_particle_graphics_) gpu_particle_graphics_->clear_pipelines();
    smoke_draw_.reset();
    trail_draw_.reset();
    bool replace_surface = recreate_surface || window_.frame().surface_lost();
    if (replace_surface)
    {
        gbuffer_msaa_configured_ = false;
        if (!window_.frame().request_scene_samples(VK_SAMPLE_COUNT_1_BIT, error))
            return false;
    }
    // The existing frame supplies the attachment formats for a same-surface reset.
    // A replacement surface is negotiated after SDL has created it.
    const bool preselect_msaa = !replace_surface && !gbuffer_msaa_configured_;
    auto selected_msaa = preselect_msaa ? negotiate_requested_msaa() : GBufferMsaaConfig{};
#if defined(XR_PLATFORM_ANDROID)
    if (!android_presentation_extent(scaled_android_window_, extent, error))
        return false;
    const VkExtent2D scene_extent = android_scene_extent(extent);
#elif defined(XR_PLATFORM_WINDOWS)
    const VkExtent2D scene_extent = windows_scene_extent(extent);
#else
    const VkExtent2D scene_extent = extent;
#endif
    auto& old_frame = window_.frame();
    const auto forecast = old_frame.image_pool().forecast_resize(old_frame.extent(), scene_extent,
        old_frame.presentation_extent(), extent, preselect_msaa ? selected_msaa.samples : previous_samples);
    const auto budget = window_.physical().memory_budget();
    if (!forecast.fits(budget))
    {
        old_frame.image_pool().trim(forecast, budget);
        frame_buffer_pool_.trim();
    }
    release_visibility_gbuffer();
    for (auto& target : visibility_targets_)
        release_visibility_targets(target);
    const bool had_ray_frames = ray_frames_.count() != 0 || ray_queries_ != nullptr;
    const bool had_vsm_frames = vsm_frames_.count() != 0;
    RayQueryBatch* previous_ray_queries = ray_queries_;
    RaySurfacePass* previous_indirect_surfaces = indirect_surfaces_;
    BindlessTextureTable* previous_indirect_alpha = indirect_alpha_textures_;
    targets_.release_lighting(deferred_);
    release_vsm_frames();
    release_screen_ray_frames();
    deferred_.release_water_sets();
    release_ui_scene_sets();
    for (auto &image : local_sets_)
        for (auto &set : image)
            deferred_.release_gbuffer(set);
    local_sets_.clear();
    local_descriptor_buffers_.clear();
    local_bound_projections_.clear();
    release_forward_targets();
    postprocess_passes_.clear();
    spatial_fxaa_passes_.clear();
    spatial_fxaa_composite_passes_.clear();
    spatial_fxaa_present_passes_.clear();
    temporal_upscale_passes_.clear(); temporal_upscale_ = false;
    fsr3_upscale_passes_.clear();
    sun_shaft_passes_.clear();
    bloom_bright_passes_.clear();
    bloom_upsample_passes_.clear();
    frame_generation_available = 0;
    fsr3_upscaler_.release_swapchain_views();
    if (!window_.frame().release_swapchain())
    {
        error = "could not release Vulkan framebuffers before scene depth";
        return false;
    }
    exposure_.destroy();
    temporal_.destroy();
    fsr3_upscaler_.reset_for_reinitialize();
    generation_requested_ = frame_generation_requested();
    fsr3_upscaler_.request_frame_generation(generation_requested_);
    reset_temporal_sampling();
    temporal_jitter_active_ = false;
    hiz_.destroy();
    object_velocity_.destroy();
    motion_.destroy();
    water_targets_.destroy();
    targets_.destroy();
    deferred_.release_hud_shadow();
    hud_depth_.destroy();
    rain_shadows_.destroy();
    // The budget may change while views and framebuffers are retired.
    // Recheck before allocating replacement images. Live leases stay intact.
    old_frame.image_pool().trim(forecast, window_.physical().memory_budget());
#if defined(XR_PLATFORM_ANDROID) || defined(XR_PLATFORM_WINDOWS)
    const auto recreate = [&] { return replace_surface ? window_.recreate_surface(extent, scene_extent, error) :
        window_.recreate_frame(extent, scene_extent, error); };
#else
    const auto recreate = [&] { return replace_surface ? window_.recreate_surface(extent, error) :
        window_.recreate_frame(extent, error); };
#endif
    const auto recreate_with_surface_recovery = [&]
    {
        if (recreate())
            return true;
        if (replace_surface || !window_.frame().surface_lost() || window_.frame().device_lost())
            return false;
        Msg("! [renderer-vulkan] surface lost during swapchain reset; creating a replacement");
        replace_surface = true;
        gbuffer_msaa_configured_ = false;
        return window_.frame().request_scene_samples(VK_SAMPLE_COUNT_1_BIT, error) && recreate();
    };
    if (preselect_msaa && !window_.frame().request_scene_samples(selected_msaa.samples, error))
        return false;
    bool msaa_fallback = false;
    if (!recreate_with_surface_recovery())
    {
        if (window_.frame().scene_samples() == VK_SAMPLE_COUNT_1_BIT ||
            window_.frame().device_lost() || window_.frame().surface_lost())
            return false;
        Msg("! [renderer-vulkan] %ux MSAA scene creation failed; retrying single-sample: %s",
            gbuffer_msaa_samples, error.c_str());
        selected_msaa = {};
        if (!window_.frame().request_scene_samples(selected_msaa.samples, error) || !recreate_with_surface_recovery())
            return false;
        gbuffer_msaa_configured_ = false;
        msaa_fallback = true;
    }

    auto &frame = window_.frame();
    const auto &physical = window_.physical();
    if (!initialize_gbuffer_targets(error, msaa_fallback || (preselect_msaa && !replace_surface) ? &selected_msaa : nullptr))
        return false;
    frame.set_frame_generation_ui(Fsr3Upscaler::frame_generation_ui_active_callback,
        Fsr3Upscaler::register_frame_generation_ui_callback, &fsr3_upscaler_);
    FrameImagePool* image_pool = frame.image_pool().initialized() ? &frame.image_pool() : nullptr;
    frame.set_frame_observer(gpu_particles_submitted, gpu_particles_completed, this, prepare_frame_resources);
#if defined(XR_PLATFORM_ANDROID)
    Msg("[renderer-vulkan] resolution reset scene=%ux%u presentation=%ux%u", frame.extent().width,
        frame.extent().height, frame.presentation_extent().width, frame.presentation_extent().height);
#endif
    if (gpu_particle_graphics_)
    {
        gpu_particle_graphics_->rebind_gbuffer_samples(targets_.samples());
        gpu_particle_graphics_failed_ = false;
    }
    if (had_ray_frames && !prepare_ray_frames(error))
    {
        Msg("! [renderer-vulkan] RT frame resources unavailable after resize: %s", error.c_str());
        error.clear();
    }
    else if (had_ray_frames)
        ray_queries_ = previous_ray_queries;
    {
        std::vector<VkImage> sampled_depth;
        for (uint32_t i = 0; i < frame.image_count(); ++i)
            sampled_depth.push_back(targets_.sampled_depth_image(i));
        if (!frame.attach_postprocess_depth(sampled_depth, error))
            return false;
    }
    if (physical.graphics_queue_flags & VK_QUEUE_COMPUTE_BIT)
    {
        std::vector<VkImageView> depth_views;
        std::vector<VkImage> depth_images;
        for (uint32_t i = 0; i < frame.image_count(); ++i)
        {
            depth_views.push_back(targets_.sampled_depth_view(i));
            depth_images.push_back(targets_.sampled_depth_image(i));
        }
        if (!motion_.initialize(physical.handle, window_.device(), window_.device_proc(), frame.extent(),
                depth_views, depth_images, physical.memory, frame_dispatch_, pipeline_cache_.handle(),
                physical.features.shaderStorageImageExtendedFormats, error, &frame.image_pool(), true,
                &targets_.image_sharing()))
        {
            Msg("! [renderer-vulkan] motion vectors unavailable after resize: %s", error.c_str());
            error.clear();
        }
        if (motion_.ready())
        {
            std::vector<VkImageView> motion_views;
            std::vector<VkImage> motion_images;
            for (uint32_t i = 0; i < frame.image_count(); ++i)
            {
                motion_views.push_back(motion_.view(i));
                motion_images.push_back(motion_.image(i));
            }
            if (!hiz_.initialize(physical.handle, window_.device(), window_.device_proc(), frame.extent(),
                    depth_views, depth_images, motion_views, motion_images, physical.memory, frame_dispatch_,
                    pipeline_cache_.handle(), error, &frame.image_pool(), &targets_.image_sharing()))
            {
                Msg("! [renderer-vulkan] Hi-Z unavailable after resize: %s", error.c_str());
                error.clear();
            }
        }
    }
    if (ray_queries_ && previous_indirect_surfaces && previous_indirect_alpha &&
        !prepare_indirect_frames(*previous_indirect_surfaces, *previous_indirect_alpha, error))
    {
        Msg("! [renderer-vulkan] indirect frame resources unavailable after resize: %s", error.c_str());
        error.clear();
    }
    if (!initialize_sun_shadow_targets(error))
        return false;
    if (!rain_shadows_.initialize(window_.device(), frame.depth_format(), static_cast<uint32_t>(frame.image_count()),
                                  physical.memory, frame_dispatch_, buffer_upload_.buffer, create_sampler_,
                                  destroy_sampler_, error, image_pool,
                                  rain_shadow_target_size(physical.properties.limits),
                                  proc<PFN_vkGetRenderAreaGranularity>(window_.device(), window_.device_proc(),
                                      "vkGetRenderAreaGranularity")))
        return false;
    local_shadows_.destroy();
    if (!local_shadows_.initialize(window_.device(), frame.depth_format(), static_cast<uint32_t>(frame.image_count()),
                                   physical.memory, frame_dispatch_, buffer_upload_.buffer, create_sampler_,
                                    destroy_sampler_, error, physical.properties.limits.minUniformBufferOffsetAlignment,
                                    image_pool))
        return false;
    local_sets_.resize(frame.image_count());
    {
        std::vector<VkImageView> depth_views;
        std::vector<VkImage> depth_images;
        for (uint32_t i = 0; i < frame.image_count(); ++i)
        {
            depth_views.push_back(targets_.scene_depth_view(i));
            depth_images.push_back(targets_.scene_depth_image(i));
        }
        if (!frame.attach_scene_depth(depth_views, depth_images, error) || !frame.enable_interpass(error) ||
            !water_targets_.initialize(physical.handle, window_.device(), frame.scene_format(), frame.extent(),
                static_cast<uint32_t>(frame.image_count()), physical.memory, frame_dispatch_,
                buffer_upload_.buffer, error, false, image_pool, frame.distortion_render_pass(), depth_views))
            return false;
    }
    // A previous optional pipeline failure belongs to the old surface.
    level_bindless_failed_ = false;
    deferred_.rebind_compatible_render_passes(targets_.render_pass(), frame.render_pass(), sun_shadows_.render_pass(),
                                              local_shadows_.render_pass(), frame.overlay_render_pass(),
                                              rain_shadows_.render_pass());
    deferred_.set_local_shadow_graph_pass(local_shadows_.graph_render_pass(), local_shadows_.cache_render_pass());
    const bool switch_path = deferred_.forward_only() != targets_.depth_only();
    if (switch_path)
    {
        release_level_bindless();
        // The old frame slots have retired. Keep level data available for a
        // switch back, but release masks and projection layers owned by this path.
        release_visibility_scratch();
        if (!targets_.depth_only())
            release_forward_scratch();
        deferred_.set_forward_only(targets_.depth_only());
    }
    if (switch_path || previous_samples != targets_.samples())
    {
        const auto device = window_.device();
        const auto get = window_.device_proc();
        const ShaderModuleDispatch shaders{
            proc<PFN_vkCreateShaderModule>(device, get, "vkCreateShaderModule"),
            proc<PFN_vkDestroyShaderModule>(device, get, "vkDestroyShaderModule")};
        DeferredShaderFactory factory;
        if (!factory.rebuild_scene(device, shaders, targets_.samples(), targets_.render_pass(), frame.render_pass(),
                deferred_, shader_resources_, error, local_shadows_.render_pass(), frame.lighting_color_render_pass()))
            return false;
        SceneModules modules;
        if (!modules.load(device, shaders, window_.nvrhi_device(), error) ||
            !ui_pass_.rebuild_scene_pipelines(frame.render_pass(), modules.scene_vertex.handle(), modules.scene_fragment.handle(),
                modules.ui_vertex.handle(), modules.ui_fragment.handle(), targets_.samples(), true, error))
            return false;
        light_grid_.destroy();
        if (!targets_.depth_only() && (physical.graphics_queue_flags & VK_QUEUE_COMPUTE_BIT))
        {
            ScenePassDispatch dispatch;
            if (!load_scene_pass_dispatch(device, get, dispatch, error))
                return false;
            dispatch.gbuffer_samples = targets_.samples();
            dispatch.pipeline_cache = pipeline_cache_.handle();
            if (!light_grid_.initialize(device, get, frame.render_pass(), deferred_.gbuffer_layout(), physical.memory,
                    buffer_upload_.buffer, dispatch, shaders, frame_dispatch_.cmd_pipeline_barrier, error, frame.lighting_color_render_pass(),
                    vulkan_detailed_diagnostics() && physical.features.fragmentStoresAndAtomics))
            {
                Msg("! [renderer-vulkan] light grid unavailable after MSAA change: %s", error.c_str());
                error.clear();
            }
        }
    }
    if (motion_.color_attachment_ready())
    {
        std::vector<VkImageView> velocity_views, geometry_depth_views;
        for (uint32_t i = 0; i < frame.image_count(); ++i)
        {
            velocity_views.push_back(motion_.view(i));
            geometry_depth_views.push_back(targets_.depth_view(i));
        }
        if (!object_velocity_.initialize(window_.device(), window_.device_proc(), frame.extent(),
                frame.depth_format(), velocity_views, geometry_depth_views,
                pipeline_cache_.handle(), error, deferred_.material_layout(), deferred_.storage_layout(),
                physical.features.multiDrawIndirect
                    ? std::max(physical.properties.limits.maxDrawIndirectCount, 1u) : 1u,
                    deferred_.draw_uniforms(), frame.supports_store_none(), deferred_.scene_dispatch().deferred_pipelines,
                    physical.properties.vendorID, targets_.samples() != VK_SAMPLE_COUNT_1_BIT))
        {
            Msg("! [renderer-vulkan] object velocity unavailable after resize: %s", error.c_str());
            error.clear();
        }
    }
    ui_pass_.rebind_render_pass(frame.render_pass(), frame.overlay_render_pass(), frame.presentation_render_pass(),
        frame.composite_render_pass());
    if (!create_ui_scene_sets(error))
        return false;
    if (!targets_.bind_lighting(deferred_, error))
        return false;
    targets_.bind_sun_shadow(deferred_, sun_shadows_);
    targets_.bind_rain_shadow(deferred_, rain_shadows_);
    targets_.prepare_combined_lighting(window_.frame(), deferred_, shader_resources_, window_.device_proc(),
        sun_shadows_, rain_shadows_);
    const bool resume_vsm = switch_path && Core.Params && strstr(Core.Params, "-vk-vsm") &&
        (physical.graphics_queue_flags & VK_QUEUE_COMPUTE_BIT);
    if ((had_vsm_frames || resume_vsm) && !prepare_vsm_frames(error))
    {
        Msg("! [renderer-vulkan] VSM resources unavailable after resize: %s", error.c_str());
        error.clear();
    }
    if (!create_water_sets(error))
        return false;
    if (!create_forward_targets(error))
        return false;
    if (!create_postprocess(error))
        return false;

#if defined(XRAY_HAS_FSR3)
    const bool generation_requested = frame_generation_requested();
    frame_generation_available = window_.frame_generation_queues().enabled && !frame.display_output_pass() &&
        (!generation_requested || fsr3_upscaler_.frame_generation_active()) ? 1 : 0;
#endif
    reset_required_ = false;
    error.clear();
    return true;
}

void VulkanGameDevice::set_level_visibility(const VisibilityPasses* passes, const BindlessTextureTable* materials)
{
    visibility_passes_ = passes;
    visibility_materials_ = materials;
    frame_.set_visibility_recorder(passes && materials ? record_level_visibility : nullptr, this);
    frame_.set_visibility_gbuffer_recorder(passes && materials ? draw_level_visibility : nullptr);
    if (!passes)
        release_visibility_scratch();
}

void VulkanGameDevice::release_forward_scratch()
{
    textures_.release_environment(forward_projection_view_);
    forward_projection_view_ = VK_NULL_HANDLE;
    forward_projection_names_.clear();
    forward_projection_layers_.clear();
    forward_level_draws_ = {};
    forward_model_draws_ = {};
    std::vector<ForwardLightBlock>{}.swap(forward_extra_);
}

void VulkanGameDevice::release_visibility_scratch()
{
    release_visibility_gbuffer();
    for (size_t slot = 0; slot < visibility_draw_masks_.size(); ++slot)
    {
        if (visibility_mask_views_[slot])
            destroy_visibility_mask_view_(window_.device(), visibility_mask_views_[slot], nullptr);
        visibility_mask_views_[slot] = VK_NULL_HANDLE;
        visibility_draw_masks_[slot].destroy();
        visibility_filtered_[slot].destroy();
    }
    for (auto& target : visibility_targets_)
        release_visibility_targets(target);
    if (visibility_sampler_)
        destroy_sampler_(window_.device(), visibility_sampler_, nullptr);
    visibility_sampler_ = VK_NULL_HANDLE;
}

void VulkanGameDevice::release_visibility_targets(VisibilityPasses::Targets& targets)
{
    for (auto* target : {&targets.depth, &targets.base_color, &targets.normals, &targets.surface})
    {
        if (target->view)
            frame_dispatch_.destroy_image_view(window_.device(), target->view, nullptr);
        if (target->image)
            window_.frame().image_pool().release(target->image);
    }
    targets = {};
}

bool VulkanGameDevice::ensure_visibility_targets(uint32_t slot, VkExtent2D extent, std::string& error)
{
    auto& targets = visibility_targets_[slot];
    if (targets.extent.width == extent.width && targets.extent.height == extent.height && targets.depth.view)
        return true;
    const auto device = window_.device();
    const auto physical = window_.physical().handle;
    auto& pool = window_.frame().image_pool();
    release_visibility_targets(targets);
    constexpr auto features = VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
    const auto supports = [&](VkFormat format, VkFormatFeatureFlags required) {
        VkFormatProperties properties{};
        frame_dispatch_.get_format_properties(physical, format, &properties);
        return (properties.optimalTilingFeatures & required) == required;
    };
    if (!supports(VK_FORMAT_R32_UINT, features | VK_FORMAT_FEATURE_STORAGE_IMAGE_ATOMIC_BIT) ||
        (!targets_.depth_only() && !supports(VK_FORMAT_R16G16B16A16_SFLOAT, features)))
    {
        error = "visibility image formats unavailable";
        return false;
    }
    if (!visibility_sampler_)
    {
        VkSamplerCreateInfo sampler{};
        sampler.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        sampler.minFilter = sampler.magFilter = VK_FILTER_NEAREST;
        sampler.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sampler.addressModeU = sampler.addressModeV = sampler.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        if (create_sampler_(device, &sampler, nullptr, &visibility_sampler_) != VK_SUCCESS)
        {
            visibility_sampler_ = VK_NULL_HANDLE;
            error = "visibility sampler creation failed";
            return false;
        }
    }
    const auto create = [&](VisibilityPasses::Target& target, VkFormat format) {
        VkImageCreateInfo image{};
        image.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        image.imageType = VK_IMAGE_TYPE_2D;
        image.format = format;
        image.extent = {extent.width, extent.height, 1};
        image.mipLevels = image.arrayLayers = 1;
        image.samples = VK_SAMPLE_COUNT_1_BIT;
        image.tiling = VK_IMAGE_TILING_OPTIMAL;
        image.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        image.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (!pool.acquire(image, target.image, error))
            return false;
        VkImageViewCreateInfo view{};
        view.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        view.image = target.image;
        view.viewType = VK_IMAGE_VIEW_TYPE_2D;
        view.format = format;
        view.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        if (frame_dispatch_.create_image_view(device, &view, nullptr, &target.view) == VK_SUCCESS)
            return true;
        target.view = VK_NULL_HANDLE;
        error = "visibility image view creation failed";
        return false;
    };
    if (!create(targets.depth, VK_FORMAT_R32_UINT) ||
        (!targets_.depth_only() && (!create(targets.base_color, VK_FORMAT_R16G16B16A16_SFLOAT) || !create(targets.normals, VK_FORMAT_R16G16B16A16_SFLOAT) ||
        !create(targets.surface, VK_FORMAT_R16G16B16A16_SFLOAT))))
    {
        release_visibility_targets(targets);
        return false;
    }
    targets.extent = extent;
    targets.id_sampler = visibility_sampler_;
    // These views and their sampler stay fixed until the slot is resized or
    // destroyed. The visibility pipeline is initialized before target creation.
    const auto sampled = [&](VkImageView view) {
        return VkDescriptorImageInfo{targets.id_sampler, view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    };
    visibility_descriptors_.write(visibility_graphics_, slot, {
        {0, sampled(targets.depth.view)}, {1, sampled(targets.base_color.view)},
        {2, sampled(targets.normals.view)}, {3, sampled(targets.surface.view)}});
    return true;
}

void VulkanGameDevice::record_level_visibility(const FrameRecordingContext& frame, const GpuLevel& level,
    const float (&mvp)[16], void* user)
{
    auto& self = *static_cast<VulkanGameDevice*>(user);
    if (frame.frame_index >= self.visibility_targets_.size())
        return;
    auto& selection = self.visibility_selection_[frame.frame_index];
    selection.reset();
    if (!std::equal(self.scene_mvp_.begin(), self.scene_mvp_.end(), mvp) || !self.scene_visibility_ || self.targets_.samples() != VK_SAMPLE_COUNT_1_BIT || !frame.extent.width || !frame.extent.height ||
        frame.viewport_offset.x || frame.viewport_offset.y)
        return;
    std::string error;
    const auto commands = level.visibility_camera_commands(frame.frame_index);
    const auto draw_count = commands.range / sizeof(VkDrawIndexedIndirectCommand);
    const auto words = (draw_count + 31) / 32;
    const auto& physical = self.window_.physical();
    if (!words || draw_count > UINT32_MAX || words > physical.properties.limits.maxTexelBufferElements)
        return;
    selection.reset(static_cast<uint32_t>(draw_count));
    const auto& selected = selection.words();
    for (const auto& draw : self.level_draws_)
        if (!draw.hud && !draw.instance && std::equal(draw.mvp.begin(), draw.mvp.end(), mvp))
            level.mark_visibility_draws(draw.index, selection);
    if (std::none_of(selected.begin(), selected.end(), [](uint32_t word) { return word != 0; }))
        return;
    auto& mask = self.visibility_draw_masks_[frame.frame_index];
    auto& mask_view = self.visibility_mask_views_[frame.frame_index];
    const auto bytes = selected.size() * sizeof(uint32_t);
    if (mask_view && mask.size() != bytes)
    {
        self.destroy_visibility_mask_view_(self.window_.device(), mask_view, nullptr);
        mask_view = VK_NULL_HANDLE;
        mask.destroy();
    }
    if (!mask_view)
    {
        const auto device = self.window_.device();
        const auto get = self.window_.device_proc();
        const auto create_view = proc<PFN_vkCreateBufferView>(device, get, "vkCreateBufferView");
        self.destroy_visibility_mask_view_ = proc<PFN_vkDestroyBufferView>(device, get, "vkDestroyBufferView");
        VkFormatProperties format{};
        self.frame_dispatch_.get_format_properties(physical.handle, VK_FORMAT_R32_UINT, &format);
        if (!create_view || !self.destroy_visibility_mask_view_ ||
            !(format.bufferFeatures & VK_FORMAT_FEATURE_UNIFORM_TEXEL_BUFFER_BIT) ||
            !mask.initialize(device, bytes, VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, physical.memory, self.buffer_upload_.buffer, error))
            return;
        VkBufferViewCreateInfo view{};
        view.sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO;
        view.buffer = mask.handle();
        view.format = VK_FORMAT_R32_UINT;
        view.range = bytes;
        if (create_view(device, &view, nullptr, &mask_view) != VK_SUCCESS)
        {
            mask_view = VK_NULL_HANDLE;
            mask.destroy();
            return;
        }
    }
    if (!mask.write(0, selected.data(), bytes, error))
    {
        Msg("! [renderer-vulkan] visibility draw mask unavailable: %s", error.c_str());
        return;
    }
    visibility::Camera camera{};
    std::memcpy(camera.view_projection, mvp, sizeof(mvp));
    camera.viewport.extent[0] = static_cast<float>(frame.extent.width);
    camera.viewport.extent[1] = static_cast<float>(frame.extent.height);
    const float eye_and_steep[]{Device.vCameraPosition.x, Device.vCameraPosition.y, Device.vCameraPosition.z,
        (steep_parallax ? 1.f : 0.f) + (detail_bump ? 0.f : 2.f)};
    if (!self.targets_.depth_only() && !self.initialize_visibility_gbuffer(error))
    {
        Msg("! [renderer-vulkan] visibility G-buffer pipeline unavailable: %s", error.c_str());
        self.frame_.set_visibility_recorder(nullptr, nullptr);
        self.frame_.set_visibility_gbuffer_recorder(nullptr);
        return;
    }
    if (!self.ensure_visibility_targets(frame.frame_index, frame.extent, error)) return;
    if (self.targets_.depth_only())
    {
        auto& filtered = self.visibility_filtered_[frame.frame_index];
        if (filtered.size() != commands.range) filtered.destroy();
        if (!filtered.handle() && !filtered.initialize(self.window_.device(), commands.range,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, physical.memory, self.buffer_upload_.buffer, error))
            return;
        self.visibility_targets_[frame.frame_index].filtered = {filtered.handle(), 0, commands.range};
    }
    if (!self.visibility_passes_->record(frame, level, self.visibility_targets_[frame.frame_index], camera, eye_and_steep,
            *self.visibility_materials_, mask, mask_view, self.window_.frame().image_pool(), self.retired_, error))
    {
        Msg("! [renderer-vulkan] using conventional geometry for this frame: %s", error.c_str());
        return;
    }
    selection.publish();
}

bool VulkanGameDevice::initialize_visibility_gbuffer(std::string& error)
{
    if (visibility_gbuffer_pipeline_)
        return true;
    const auto device = window_.device();
    const auto get = window_.device_proc();
    auto& vk = visibility_graphics_;
    vk = deferred_.scene_dispatch();
    const auto fail = [&](const char* message) {
        if (error.empty())
            error = message;
        release_visibility_gbuffer();
        return false;
    };
    std::array<VkDescriptorSetLayoutBinding, 4> bindings{};
    for (uint32_t i = 0; i < bindings.size(); ++i)
        bindings[i] = {i, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo layout{};
    layout.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    layout.bindingCount = static_cast<uint32_t>(bindings.size());
    layout.pBindings = bindings.data();
    if (!visibility_descriptors_.initialize(rhi_commands::deferredDevice(vk), device, get, layout,
            FrameContext::FramesInFlight, 0))
        return fail("visibility G-buffer descriptor allocation failed");
    const auto descriptor_layout = visibility_descriptors_.pipelineLayoutBinding();
    VkPipelineLayoutCreateInfo pipeline_layout{};
    pipeline_layout.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pipeline_layout.setLayoutCount = 1;
    pipeline_layout.pSetLayouts = &descriptor_layout;
    if (rhi_commands::createLayout(vk, device, pipeline_layout, &visibility_gbuffer_layout_,
            visibility_descriptors_.ownedLayout()) != VK_SUCCESS)
        return fail("visibility G-buffer pipeline layout creation failed");

    const ShaderModuleDispatch modules{proc<PFN_vkCreateShaderModule>(device, get, "vkCreateShaderModule"),
        proc<PFN_vkDestroyShaderModule>(device, get, "vkDestroyShaderModule")};
    const auto load = [&](const char* name, ShaderModule& shader) {
        std::vector<uint8_t> bytes;
        return read_engine_shader(name, bytes, error) &&
            shader.initialize_bytes(device, modules, bytes.data(), bytes.size(), error);
    };
    ShaderModule vertex, fragment;
    if (!load("vk/visibility_gbuffer.vs.spv", vertex) || !load("vk/visibility_gbuffer.ps.spv", fragment) ||
        !deferred_.create_visibility_gbuffer_pipeline(targets_.render_pass(), visibility_gbuffer_layout_,
            vertex.handle(), fragment.handle(), visibility_gbuffer_pipeline_, error))
        return fail("visibility G-buffer pipeline creation failed");
    return true;
}

void VulkanGameDevice::draw_level_visibility(const FrameRecordingContext& frame, void* user)
{
    auto& self = *static_cast<VulkanGameDevice*>(user);
    if (frame.frame_index >= self.visibility_selection_.size() || !self.visibility_selection_[frame.frame_index].ready())
        return;
    self.visibility_selection_[frame.frame_index].reset();
    const auto& targets = self.visibility_targets_[frame.frame_index];
    if (targets.extent.width != frame.extent.width || targets.extent.height != frame.extent.height)
        return;

    const auto set = self.visibility_descriptors_.binding(frame.frame_index);
    self.deferred_.draw_visibility_gbuffer(frame, self.visibility_gbuffer_pipeline_, self.visibility_gbuffer_layout_, set);
}

void VulkanGameDevice::release_visibility_gbuffer()
{
    const auto device = window_.device();
    const auto& vk = visibility_graphics_;
    if (visibility_gbuffer_pipeline_)
        rhi_commands::destroyPipeline(vk, device, visibility_gbuffer_pipeline_);
    if (visibility_gbuffer_layout_)
        rhi_commands::destroyLayout(vk, device, visibility_gbuffer_layout_);
    visibility_descriptors_.clear();
    visibility_gbuffer_pipeline_ = VK_NULL_HANDLE;
    visibility_gbuffer_layout_ = VK_NULL_HANDLE;
    visibility_graphics_ = {};
    for (auto& selection : visibility_selection_) selection.reset();
}

bool VulkanGameDevice::prepare_for_reset(std::string &error)
{
    if (!window_.device())
    {
        error = "Vulkan renderer reset requires a live device";
        return false;
    }
    if (!wait_idle())
    {
        error = "could not wait for Vulkan device before renderer reset";
        return false;
    }

    // A reset starts between frames. Drop commands accumulated for a frame
    // that will no longer be submitted, while keeping device-owned UI buffers.
    model_draws_.clear();
    shadow_model_draws_.clear();
    shadow_draw_lookup_.clear();
    particle_draws_.clear();
    level_draws_.clear();
    level_draw_lookup_.clear();
    current_level_ = nullptr;
    hud_history_.finish(0);
    motion_.reset_history();
    object_motion_.reset();
    exposure_.reset_history();
    reset_temporal_sampling();
    ui_.setup_states();
    error.clear();
    return true;
}

void VulkanGameDevice::save_pipeline_cache()
{
    if (!pipeline_cache_.handle() || !FS.path_exist("$app_data_root$"))
        return;
    uint64_t shader_fingerprint = 0;
    std::string fingerprint_error;
    if (!shader_asset_fingerprint(shader_fingerprint, fingerprint_error))
    {
        Msg("! [renderer-vulkan] pipeline cache save skipped: %s", fingerprint_error.c_str());
        return;
    }
    const auto bytes = pipeline_cache_.snapshot(shader_fingerprint);
    if (bytes.empty())
        return;
    string_path destination;
    FS.update_path(destination, "$app_data_root$", "vulkan-pipelines.cache");
    if (IWriter *writer = FS.w_open(destination))
    {
        writer->w(bytes.data(), bytes.size());
        FS.w_close(writer);
        if (FS.file_length(destination) == static_cast<int>(bytes.size()))
            Msg("[renderer-vulkan] pipeline.cache saved-bytes=%zu", bytes.size());
        else
            Msg("! [renderer-vulkan] pipeline cache write verification failed: %s", destination);
    }
}

void VulkanGameDevice::destroy()
{
    detail_wind_animation_ = {};
    current_detail_wind_ = previous_detail_wind_ = {};
    frame_generation_available = 0;
    if (window_.device())
        R_ASSERT2(wait_idle(), "Vulkan shutdown requires completed frames");
    set_level_visibility(nullptr, nullptr);
    frame_.set_compute_recorder(nullptr, nullptr);
    window_.frame().set_frame_observer(nullptr, nullptr, nullptr);
    smoke_draw_.reset(); smoke_noise_.reset(); smoke_compute_.reset();
    trail_draw_.reset(); release_trail_texture(); trail_manager_.clear(); trail_enabled_ = trail_failed_ = false;
    smoke_controller_.reset(); smoke_recorded_ = {}; smoke_initialized_ = smoke_failed_ = false;
    fog_pipeline_failed_ = false;
    gpu_particle_graphics_.reset(); gpu_particle_graphics_failed_ = false;
    gpu_particle_materials_.clear(textures_, deferred_);
    gpu_particle_catalog_.reset();
    gpu_particle_emitters_.reset();
    gpu_particles_.reset();
    particle_forward_uploads_ = {};
    frame_buffer_pool_.reset();
    gpu_particle_recorded_ = {}; gpu_particle_pending_ = {}; gpu_particle_failed_ = false;
    gpu_particle_diagnostics_.reset();
    gpu_collision_recorded_ = {}; gpu_collision_uploaded_ = false; gpu_collision_.clear();
    save_pipeline_cache();
    ui_.DestroyUIGeom();
    R_ASSERT2(wait_idle(), "Vulkan UI shutdown requires completed descriptor leases");
    screenshot_buffer_.destroy();
    screenshot_requested_ = screenshot_ready_ = readback_enabled_ = false;
    model_draws_.clear();
    shadow_model_draws_.clear();
    shadow_draw_lookup_.clear();
    particle_draws_.clear();
    level_draws_.clear();
    level_draw_lookup_.clear();
    current_level_ = nullptr;
    scene_visibility_ = false;
    postprocess_passes_.clear();
    spatial_fxaa_passes_.clear();
    spatial_fxaa_composite_passes_.clear();
    spatial_fxaa_present_passes_.clear();
    temporal_upscale_passes_.clear(); temporal_upscale_ = false;
    fsr3_upscale_passes_.clear();
    sun_shaft_passes_.clear();
    bloom_bright_passes_.clear();
    bloom_upsample_passes_.clear();
    for (auto view : color_map_views_)
        if (view)
            textures_.release_environment(view);
    color_map_views_[0] = color_map_views_[1] = VK_NULL_HANDLE;
    active_map_names_[0].clear();
    active_map_names_[1].clear();
    targets_.release_lighting(deferred_);
    release_vsm_frames();
    release_ray_frames();
    light_grid_.destroy();
    deferred_.release_water_sets();
    release_ui_scene_sets();
    release_forward_targets();
    release_level_glows();
    textures_.destroy();
    fsr3_upscaler_.release_swapchain_views();
    if (window_.device())
        window_.frame().release_swapchain();
    exposure_.destroy();
    temporal_.destroy();
    fsr3_upscaler_.destroy();
    reset_temporal_sampling();
    temporal_jitter_active_ = false;
    hiz_.destroy();
    object_velocity_.destroy();
    motion_.destroy();
    water_targets_.destroy();
    targets_.destroy();
    gbuffer_msaa_config_ = {};
    gbuffer_msaa_configured_ = false;
    for (auto &image : local_sets_)
        for (auto &set : image)
            deferred_.release_gbuffer(set);
    local_sets_.clear();
    local_descriptor_buffers_.clear();
    local_bound_projections_.clear();
    local_shadows_.destroy();
    deferred_.release_hud_shadow();
    hud_depth_.destroy();
    rain_shadows_.destroy();
    sun_shadows_.destroy();
    for (auto& buffer : level_indirect_buffers_)
        buffer.destroy();
    level_indirect_allocation_failed_ = false;
    release_level_bindless();
    ui_pass_.destroy();
    deferred_.destroy();
    pipeline_cache_.destroy();
    shader_resources_.destroy();
    ray_device_ = {};
    frame_dispatch_.targets = {};
    if (texture_dispatch_.timeline.lists)
        texture_dispatch_.timeline.lists->take();
    window_.destroy();
#if defined(XR_PLATFORM_ANDROID)
    if (scaled_android_window_)
    {
        std::string ignored;
        if (!reset_android_buffer_extent(scaled_android_window_, ignored))
            Msg("! [renderer-vulkan] restore Android buffer geometry: %s", ignored.c_str());
        scaled_android_window_ = nullptr;
    }
#endif
    frame_dispatch_ = {};
    texture_dispatch_ = {};
    buffer_upload_ = {};
    create_sampler_ = nullptr;
    destroy_sampler_ = nullptr;
    reset_required_ = false;
}
} // namespace xray::render::vulkan
