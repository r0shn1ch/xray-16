#include "xrEngine/stdafx.h"
#include "GameDrawConstants.hpp"
#include "xrCommon/xr_string.h"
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
#include "xrCommon/xr_vector.h"
#include "xrCommon/xr_smart_pointers.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <chrono>
#include <cstdlib>
#include <cstring>
#if defined(XR_PLATFORM_ANDROID)
#    include <SDL_syswm.h>
#    include <android/native_window.h>
#endif

namespace xray::render::vulkan
{
namespace
{
struct SceneModules
{
    ShaderModule scene_vertex, scene_fragment, ui_vertex, ui_fragment;

    bool load(VkDevice device, const ShaderModuleDispatch& shaders, nvrhi::IDevice* rhi, xr_string& error)
    {
        if (rhi)
            return true; // ScenePass owns its NVRHI shaders across rebuilds.
        const auto init = [&](ShaderModule& module, const auto& code)
        {
            return module.initialize(device, shaders, code, sizeof(code), error);
        };
        return init(scene_vertex, scene_shaders::SceneVertex) &&
            init(scene_fragment, scene_shaders::SceneFragment) &&
            init(ui_vertex, scene_shaders::UiVertex) &&
            init(ui_fragment, scene_shaders::UiFragment);
    }
};
} // namespace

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
constexpr bool PASS_BEGIN_PROBE_ENABLED = true;
#else
constexpr bool PASS_BEGIN_PROBE_ENABLED = false;
#endif
constexpr uint32_t PASS_BEGIN_PROBE_INTERVAL = 30;
constexpr std::array PASS_BEGIN_PROBE_MODES{ PassBeginProbeMode::Drain, PassBeginProbeMode::ExplicitGBufferClear, PassBeginProbeMode::LightingColorClear,
    PassBeginProbeMode::LightingDepth, PassBeginProbeMode::GBufferClearOnly, PassBeginProbeMode::GBufferNoDetails, PassBeginProbeMode::GBufferNoModels,
    PassBeginProbeMode::LightingNoLocal, PassBeginProbeMode::LightingNoCombine, PassBeginProbeMode::LightingClearOnly, PassBeginProbeMode::LightingNoAo };
constexpr pcstr PASS_BEGIN_PROBE_NAME[]{ "off", "reference", "drain", "gbuffer-explicit-clear", "lighting-color-clear", "lighting-depth", "gbuffer-clear-only",
    "gbuffer-no-details", "gbuffer-no-models", "lighting-no-local", "lighting-no-combine", "lighting-clear-only", "lighting-no-ao", "gbuffer-simple-materials" };

PassBeginProbeMode pass_begin_probe_mode(uint32_t frame)
{
    const auto test = PASS_BEGIN_PROBE_MODES[(frame / PASS_BEGIN_PROBE_INTERVAL) % PASS_BEGIN_PROBE_MODES.size()];
    if (frame % PASS_BEGIN_PROBE_INTERVAL == 1)
        return test;
    if (test == PassBeginProbeMode::LightingNoCombine || test == PassBeginProbeMode::LightingClearOnly)
        return PassBeginProbeMode::LightingColorClear;
    return PassBeginProbeMode::Reference;
}
} // namespace

bool shader_asset_fingerprint(uint64_t& result, xr_string& error)
{
    FS_FileSet files;
    // Android indexes bundled engine shaders under an overlay directory.
    // file_list on $game_shaders$ only walks the game's physical directory,
    // which can be empty even though r_open resolves shaders from the overlay.
    if (FS.path_exist("$game_shaders$"))
    {
        const FS_Path* shader_path = FS.get_path("$game_shaders$");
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
        if (dot == std::string_view::npos)
            return false;
        xr_string extension(name.substr(dot));
        std::transform(extension.begin(), extension.end(), extension.begin(),
            [](unsigned char value)
            {
                return static_cast<char>(std::tolower(value));
            });
        return extension == ".spv" ||
            extension == ".vs" ||
            extension == ".hs" ||
            extension == ".ds" ||
            extension == ".gs" ||
            extension == ".ps" ||
            extension == ".cs" ||
            extension == ".h" ||
            extension == ".hlsli" ||
            extension == ".inc" ||
            extension == ".inl" ||
            extension == ".s";
    };
    for (const auto& file : files)
    {
        const std::string_view name(file.name.c_str());
        if (!is_shader_asset(name))
            continue;
        if (++count > 4096)
        {
            error = "too many game shader assets for pipeline cache validation";
            return false;
        }
        IReader* reader = FS.r_open("$game_shaders$", file.name.c_str());
        if (!reader)
        {
            error = "could not hash game shader asset: " + xr_string(name);
            return false;
        }
        const size_t size = reader->length();
        if (size > PipelineCache::MAXIMUM_BYTES - bytes_hashed)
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
template <typename T>
T proc(VkDevice device, PFN_vkGetDeviceProcAddr get, pcstr name)
{
    return reinterpret_cast<T>(get(device, name));
}

#if defined(XR_PLATFORM_WINDOWS) || defined(XR_PLATFORM_ANDROID)
VkExtent2D scaled_scene_extent(VkExtent2D display_extent, uint32_t upscaler, uint32_t percent)
{
    if (!display_extent.width || !display_extent.height || percent == 100 || (!percent && upscaler == 0))
        return display_extent;
    const double scale = percent ? double(std::clamp(percent, 50u, 100u)) / 100.0 : upscaler == 1 ? .75 : 2.0 / 3.0;
    const auto scaled = [scale](uint32_t value)
    {
        if (value < 2)
            return value;
        uint32_t result = static_cast<uint32_t>(std::floor(value * scale));
        result = std::max(2u, result & ~1u);
        return std::min(value, result);
    };
    return { scaled(display_extent.width), scaled(display_extent.height) };
}
#endif

#if defined(XR_PLATFORM_WINDOWS)
VkExtent2D windows_scene_extent(VkExtent2D display_extent)
{
    const uint32_t upscaler = effective_spatial_upscaler();
    if (g_render_scale_percent == 100 || (g_render_scale_percent == 0 && upscaler != 3))
        return {};
    return scaled_scene_extent(display_extent, upscaler, g_render_scale_percent);
}
#endif

uint32_t rain_shadow_target_size(const VkPhysicalDeviceLimits& limits)
{
    const uint32_t device_limit = std::max(limits.maxImageDimension2D, 64u);
    const uint32_t requested = static_cast<uint32_t>(std::clamp(g_dynamic_wet_surfaces_resolution, 64, 2048));
    return std::min(requested, device_limit);
}

float wet_surface_rain_density()
{
    return g_dynamic_wet_surfaces && g_pGamePersistent ? std::clamp(g_pGamePersistent->Environment().CurrentEnv.rain_density, 0.f, 1.f) : 0.f;
}

#if defined(XR_PLATFORM_ANDROID)
VkExtent2D android_scene_extent(VkExtent2D display_extent)
{
    if (g_render_scale_percent && android_render_size_is_auto(Core.Params))
        return scaled_scene_extent(display_extent, effective_spatial_upscaler(), g_render_scale_percent);
    unsigned width = 0;
    unsigned height = 0;
    if (android_render_size(Core.Params, width, height))
        return { std::min(width, display_extent.width), std::min(height, display_extent.height) };
    if (const auto percent = android_render_scale_percent(Core.Params))
        return { android_scaled_dimension(display_extent.width, percent), android_scaled_dimension(display_extent.height, percent) };
    return scaled_scene_extent(display_extent, effective_spatial_upscaler(), g_render_scale_percent);
}

ANativeWindow* reset_android_buffer_extent(SDL_Window* window, xr_string& error)
{
    SDL_SysWMinfo info{};
    SDL_VERSION(&info.version);
    if (!window || !SDL_GetWindowWMInfo(window, &info) || info.subsystem != SDL_SYSWM_ANDROID || !info.info.android.window)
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

bool android_presentation_extent(SDL_Window* window, VkExtent2D& extent, xr_string& error)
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
    extent = { static_cast<uint32_t>(width), static_cast<uint32_t>(height) };
    return true;
}
#endif
} // namespace

void VulkanGameDevice::collect_retired(uint32_t slot)
{
    m_textures.set_retirement_safe(true);
    m_retired.complete(slot);
    if (m_ray_device.valid)
        m_model_ray_scenes.complete(slot);
    m_textures.set_retirement_safe(false);
}

bool VulkanGameDevice::wait_idle()
{
    if (m_window.device() && !m_window.frame().device_lost() && !m_window.frame().wait_idle() && !m_window.frame().device_lost())
        return false;
    if (!m_window.frame().device_lost())
        for (uint32_t slot = 0; slot < m_gpu_particle_pending.size(); ++slot)
        {
            xr_string ignored;
            gpu_particles_completed(slot, 0, this, ignored);
        }
    m_textures.set_retirement_safe(true);
    m_retired.drain();
    if (m_ray_device.valid)
        for (uint32_t slot = 0; slot < LevelRayScene::FRAME_SLOTS; ++slot)
            m_model_ray_scenes.complete(slot);
    m_textures.set_retirement_safe(false);
    return true;
}

bool VulkanGameDevice::record_pre_geometry(const FrameRecordingContext& frame, void* user, xr_string& error)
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
    if (owner.m_smoke_compute && owner.m_smoke_noise && !owner.m_smoke_failed)
    {
        if (frame.frame_index >= owner.m_smoke_frames.size())
        {
            error = "invalid smoke trail frame slot";
            return false;
        }
        auto prepared = owner.m_smoke_controller.prepare(Device.dwFrame, Device.fTimeDelta, Device.fTimeGlobal);
        if (!owner.m_smoke_noise->record(compute_frame.command_buffer, frame.frame_index, Device.fTimeGlobal, 4.f, !owner.m_smoke_initialized, error,
                compute_frame.command_queue_flags, frame.semaphore_handoff, compute_frame.submission_graph, compute_frame.compute_submission_pass,
                compute_frame.graphics_continuation_pass, compute_frame.previous_graphics_submission, compute_frame.command_queue, frame.command_queue_flags,
                compute_frame.request_submission_command_buffer, owner.m_frame_buffer_pool.initialized() ? &owner.m_frame_buffer_pool : nullptr, &owner.m_retired) ||
            !owner.m_smoke_compute->record(compute_frame.command_buffer, frame.frame_index, prepared.emit, prepared.simulation, prepared.compact,
                !owner.m_smoke_initialized, error, compute_frame.command_queue_flags, compute_frame.semaphore_handoff, compute_frame.submission_graph,
                compute_frame.compute_submission_pass, compute_frame.graphics_continuation_pass, compute_frame.previous_graphics_submission,
                compute_frame.graphics_queue_family, compute_frame.compute_queue_family, compute_frame.copy_queue_family, compute_frame.command_queue,
                frame.command_queue_flags, compute_frame.request_submission_command_buffer))
        {
            owner.m_smoke_failed = true;
            Msg("! [renderer-vulkan] smoke trail compute disabled: %s", error.c_str());
            return false; // The caller discards this partially recorded command buffer.
        }
        owner.m_smoke_frames[frame.frame_index] = prepared;
        owner.m_smoke_recorded[frame.frame_index] = true;
    }
    return record_gpu_particles(compute_frame, user, error);
}

bool VulkanGameDevice::record_gpu_particles(const FrameRecordingContext& frame, void* user, xr_string& error)
{
    auto& owner = *static_cast<VulkanGameDevice*>(user);
    if (!owner.m_gpu_particles || owner.m_gpu_particle_failed || owner.m_gpu_particles->programs().programs().empty())
        return true;
    xr_vector<uint32_t> visible;
    for (const auto& draw : owner.m_particle_draws)
    {
        if (draw.visual->getType() == 8)
            static_cast<VulkanParticleEffect*>(draw.visual)->append_gpu_visible(visible);
        else if (draw.visual->getType() == 9)
            static_cast<VulkanParticleGroup*>(draw.visual)->append_gpu_visible(visible);
    }
    const auto& programs = owner.m_gpu_particles->programs().programs();
    const bool needs_collision = std::any_of(programs.begin(), programs.end(),
        [](const fg::GpuPapiProgram& program)
        {
            return (program.flags & (1u << 16)) != 0;
        });
    const bool needs_dynamic = std::any_of(programs.begin(), programs.end(),
        [](const fg::GpuPapiProgram& program)
        {
            return (program.flags & ((1u << 16) | (1u << 19))) == ((1u << 16) | (1u << 19));
        });
    bool collision_changed = false;
    if (needs_collision && !owner.m_gpu_collision.update(collision_changed, error))
    {
        Msg("! [renderer-vulkan] GPU particle level collision unavailable: %s", error.c_str());
        owner.disable_gpu_particles();
        error.clear();
        return true;
    }
    if (collision_changed)
        owner.m_gpu_collision_uploaded = false;
    bool dynamic_changed = false;
    if (!owner.m_gpu_collision.update_dynamic(needs_dynamic, dynamic_changed, error))
    {
        Msg("! [renderer-vulkan] GPU particle object collision unavailable: %s", error.c_str());
        owner.disable_gpu_particles();
        error.clear();
        return true;
    }
    if (dynamic_changed)
        owner.m_gpu_collision_uploaded = false;
    const GpuParticleCollisionInput empty_collision{};
    const auto& collision = needs_collision ? owner.m_gpu_collision.data() : empty_collision;
    const uint64_t collision_bytes = 48u +
        uint64_t(collision.nodes.size()) * sizeof(GpuParticleCollisionNode) +
        (uint64_t(collision.static_triangles.size()) + collision.dynamic_triangles.size()) * sizeof(GpuParticleCollisionTriangle) +
        uint64_t(collision.shapes.size()) * sizeof(GpuParticleCollisionShape) +
        uint64_t(collision.objects.size()) * sizeof(GpuParticleCollisionObject) +
        uint64_t(collision.blocks.size()) * sizeof(GpuParticleCollisionNode);
    const bool resize_collision = owner.m_gpu_particles->collision_resize_needed(collision_bytes);
    const bool resize_draw = owner.m_gpu_particles->draw_resize_needed(static_cast<uint32_t>(visible.size()));
    if (resize_collision || resize_draw)
    {
        if (!owner.m_window.frame().wait_idle())
        {
            error = "GPU particle collision resize could not wait for the device";
            owner.disable_gpu_particles();
            return false;
        }
        for (uint32_t i = 0; i < owner.m_gpu_particle_pending.size(); ++i)
            gpu_particles_completed(i, 0, &owner, error);
        if (owner.m_gpu_particle_failed)
        {
            error.clear();
            return true;
        }
        const auto& physical = owner.m_window.physical();
        if ((resize_collision &&
                !owner.m_gpu_particles->reserve_collision(owner.m_window.device(), owner.m_window.device_proc(), physical.properties.limits, physical.memory,
                    owner.m_buffer_upload.buffer, collision_bytes, error)) ||
            (resize_draw &&
                !owner.m_gpu_particles->reserve_draw_buckets(owner.m_window.device(), physical.properties.limits, physical.memory, owner.m_buffer_upload.buffer,
                    static_cast<uint32_t>(visible.size()), error)))
        {
            Msg("! [renderer-vulkan] GPU particle collision resize: %s", error.c_str());
            owner.disable_gpu_particles();
            error.clear();
            return true;
        }
        if (resize_collision)
            owner.m_gpu_collision_uploaded = false;
    }
    const float conservative_planes[24]{};
    const bool upload_collision = !owner.m_gpu_collision_uploaded;
    if (!owner.m_gpu_particles->record(frame.frame_index, frame.command_buffer, visible, upload_collision ? &collision : nullptr, conservative_planes, error,
            frame.command_queue_flags, frame.semaphore_handoff, frame.submission_graph, frame.compute_submission_pass, frame.graphics_prepass_pass,
            frame.graphics_continuation_pass, frame.previous_graphics_submission, frame.asynchronous_copy_available, frame.graphics_queue_family,
            frame.compute_queue_family, frame.copy_queue_family, frame.command_queue, frame.graphics_queue_flags, frame.request_submission_command_buffer,
            frame.resolve_nvrhi_command_list))
    {
        Msg("! [renderer-vulkan] GPU particle simulation disabled: %s", error.c_str());
        owner.disable_gpu_particles();
        error.clear();
        return true;
    }
    if (owner.m_gpu_particle_graphics && !owner.m_gpu_particle_graphics_failed && !owner.m_gpu_particle_graphics->begin_frame(frame.frame_index, error))
    {
        Msg("! [renderer-vulkan] GPU particle graphics disabled: %s", error.c_str());
        owner.m_gpu_particle_graphics_failed = true;
        error.clear();
    }
    owner.m_gpu_particle_recorded[frame.frame_index] = true;
    owner.m_gpu_collision_recorded[frame.frame_index] = upload_collision;
    error.clear();
    return true;
}

void VulkanGameDevice::gpu_particles_submitted(uint32_t slot, uint32_t, void* user)
{
    auto& owner = *static_cast<VulkanGameDevice*>(user);
    if (owner.m_current_level)
    {
        owner.m_current_level->commit_detail_interaction();
        owner.m_current_level->commit_detail_generation(slot);
    }
    if (slot < owner.m_sky_probe_recorded.size())
    {
        if (owner.m_sky_probe_recorded[slot])
        {
            owner.m_sky_probe_next += owner.m_sky_probe_recorded[slot];
            owner.m_sky_probe_submitted_end[slot] = owner.m_sky_probe_next;
        }
        owner.m_sky_probe_recorded[slot] = 0;
    }
    if (slot < owner.m_smoke_recorded.size() && owner.m_smoke_recorded[slot])
    {
        owner.m_smoke_controller.commit(owner.m_smoke_frames[slot]);
        owner.m_smoke_initialized = true;
        owner.m_smoke_recorded[slot] = false;
    }
    if (!owner.m_gpu_particles || slot >= owner.m_gpu_particle_recorded.size() || !owner.m_gpu_particle_recorded[slot])
        return;
    xr_string error;
    if (owner.m_gpu_particles->submitted(slot, error))
    {
        owner.m_gpu_particle_pending[slot] = true;
        if (owner.m_gpu_collision_recorded[slot])
            owner.m_gpu_collision_uploaded = true;
    }
    else
    {
        owner.disable_gpu_particles();
        Msg("! [renderer-vulkan] GPU particle submission: %s", error.c_str());
    }
    owner.m_gpu_particle_recorded[slot] = false;
    owner.m_gpu_collision_recorded[slot] = false;
}

void VulkanGameDevice::disable_gpu_particles()
{
    m_gpu_particle_failed = true;
    if (m_gpu_particle_emitters)
        m_gpu_particle_emitters->disable();
}

VkResult VulkanGameDevice::prepare_frame_resources(void* user)
{
    auto& owner = *static_cast<VulkanGameDevice*>(user);
    if (!owner.m_textures.pending_upload_count())
        return VK_SUCCESS;
    using Clock = std::chrono::steady_clock;
    const auto begin = owner.m_sample_upload_wait ? Clock::now() : Clock::time_point{};
    const auto result = owner.m_textures.prepare_reads(owner.m_window.compute_queue());
    if (owner.m_sample_upload_wait)
        owner.m_upload_wait_ms += std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
    return result;
}

bool VulkanGameDevice::gpu_particles_completed(uint32_t slot, uint32_t image, void* user, xr_string& error)
{
    auto& owner = *static_cast<VulkanGameDevice*>(user);
    if (vulkan_detailed_diagnostics())
    {
        LightGrid::Counters counts{};
        xr_string ignored;
        if (owner.m_light_grid.read_counters(slot, image, counts, ignored))
            Msg("[renderer-vulkan] light.grid occupied=%u entries=%u pixel-tests=%u contributing=%u", counts.occupied, counts.entries, counts.tested,
                counts.contributing);
    }
    if (slot < owner.m_sky_probe_submitted_end.size())
    {
        owner.m_sky_probe_completed_end = std::max(owner.m_sky_probe_completed_end, std::exchange(owner.m_sky_probe_submitted_end[slot], 0u));
        const uint32_t end = owner.m_sky_probe_completed_end;
        const size_t first = owner.m_sky_probe_cpu.size();
        // Bake slices run on the same graphics queue in submission order.
        // A completed slice makes its prefix available, even if a callback
        // for an earlier slot has not been delivered yet.
        if (end > first)
        {
            owner.m_sky_probe_cpu.resize(end);
            if (!owner.m_sky_probe_results
                    .read(first * sizeof(SkyProbeVisibility), owner.m_sky_probe_cpu.data() + first, (end - first) * sizeof(SkyProbeVisibility), error))
            {
                owner.m_sky_probe_cpu.resize(first);
                Msg("! [renderer-vulkan] sky probe readback: %s", error.c_str());
                error.clear();
            }
        }
    }
    if (!owner.m_gpu_particles || slot >= owner.m_gpu_particle_pending.size() || !owner.m_gpu_particle_pending[slot])
        return true;
    GpuParticleReadback::Result result;
    if (!owner.m_gpu_particles->complete(slot, result, error) || !owner.m_gpu_particle_emitters->apply(result.statuses, error))
    {
        Msg("! [renderer-vulkan] GPU particle readback disabled: %s", error.c_str());
        owner.disable_gpu_particles();
        error.clear();
    }
    else if (owner.m_gpu_particle_diagnostics.should_report(result.errors, Device.dwTimeGlobal))
        Msg("! [renderer-vulkan] GPU particle simulation flags=0x%x (1=particles, 2=emitters, 4=action state, 8=invalid data, 16=invalid rate)", result.errors);
    owner.m_gpu_particle_pending[slot] = false;
    return true;
}

bool VulkanGameDevice::reset_required() const
{
#if defined(XRAY_HAS_FSR3)
    // The FSR swapchain is selected at creation, not when a console
    // variable changes. Compare against the last attempt to avoid a reset
    // loop when the platform cannot supply an interpolation swapchain.
    if (frame_generation_requested() != m_generation_requested)
        return true;
#endif
    return m_reset_required;
}

bool VulkanGameDevice::initialize(SDL_Window* window, VkExtent2D extent, xr_string& error)
{
    destroy();
    const bool launcher_generation = g_mobile_vulkan_quality.frame_generation == 1;
#if !defined(XRAY_HAS_FSR3)
    if (launcher_generation)
        g_mobile_vulkan_quality.frame_generation = 0;
#endif
    m_generation_requested = frame_generation_requested();
    m_fsr3_upscaler.request_frame_generation(m_generation_requested);
    VkExtent2D scene_extent{};
    FrameSceneExtentResolver scene_extent_resolver = nullptr;
    FrameVSyncPreference vsync_preference = []() -> bool
    {
        return psDeviceFlags.test(rsVSync);
    };
#if defined(XR_PLATFORM_ANDROID)
    if (!extent.width || !extent.height)
        return false;
    m_scaled_android_window = window;
    if (!android_presentation_extent(window, extent, error))
        return false;
    scene_extent = android_scene_extent(extent);
    if (android_render_scale_percent(Core.Params))
        scene_extent_resolver = android_scene_extent;
#elif defined(XR_PLATFORM_WINDOWS)
    scene_extent = windows_scene_extent(extent);
    scene_extent_resolver = windows_scene_extent;
#endif
    m_readback_enabled = m_window.initialize(window, extent, true, error, true, true, true, scene_extent,
#if defined(XRAY_HAS_FSR3)
        Fsr3Upscaler::swapchain_create_callback, Fsr3Upscaler::swapchain_destroyed_callback, &m_fsr3_upscaler, scene_extent_resolver, vsync_preference);
#else
        nullptr, nullptr, nullptr, scene_extent_resolver, vsync_preference);
#endif
    if (!m_readback_enabled)
    {
        destroy();
        return false;
    }
    if (m_window.ray_tracing_enabled())
    {
        const auto& physical = m_window.physical();
        m_ray_device.dispatch = load_acceleration_structure_dispatch(m_window.device(), m_window.device_proc(), m_window.api_version() >= VK_API_VERSION_1_2);
        auto get = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(m_window.instance_proc()(m_window.instance(), "vkGetPhysicalDeviceProperties2"));
        if (!get)
            get = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(m_window.instance_proc()(m_window.instance(), "vkGetPhysicalDeviceProperties2KHR"));
        if (get)
        {
            VkPhysicalDeviceProperties2 props{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 };
            props.pNext = &m_ray_device.acceleration;
            if (m_window.bindless_textures_enabled())
                m_ray_device.acceleration.pNext = &m_ray_device.indexing;
            get(physical.handle, &props);
            m_ray_device.acceleration.pNext = nullptr;
            m_ray_device.valid = true;
        }
    }
#if defined(XRAY_HAS_FSR3)
    g_frame_generation_available = m_window.frame_generation_queues().enabled && !m_window.frame().display_output_pass() ? 1 : 0;
    if (frame_generation_requested() && !m_fsr3_upscaler.frame_generation_active())
    {
        g_frame_generation_available = 0;
        if (launcher_generation)
            g_mobile_vulkan_quality.frame_generation = 0;
        else
            g_frame_generation = 0;
        m_generation_requested = false;
        Msg("! [renderer-vulkan] FSR frame generation requested but unavailable; check swapchain and queue support");
    }
#else
    g_frame_generation_available = 0;
#endif
    const VkDevice device = m_window.device();
    const auto get = m_window.device_proc();
    const auto& physical = m_window.physical();
    ScenePassDispatch scene_dispatch;
    auto& frame = m_window.frame();
    frame.set_frame_generation_ui(Fsr3Upscaler::frame_generation_ui_active_callback, Fsr3Upscaler::register_frame_generation_ui_callback, &m_fsr3_upscaler);
#if defined(XR_PLATFORM_ANDROID)
    if (g_mobile_vulkan_quality.frame_generation >= 0)
        Msg("[android] FSR 3 frame generation requested=%u swapchain-active=%u upscaler=%u", unsigned(launcher_generation),
            unsigned(m_fsr3_upscaler.frame_generation_active()), effective_spatial_upscaler());
    Msg("[renderer-vulkan] resolution scene=%ux%u presentation=%ux%u", frame.extent().width, frame.extent().height, frame.presentation_extent().width,
        frame.presentation_extent().height);
#endif
    Msg("[renderer-vulkan] device.gpu name='%s' driver=0x%x api=%u.%u push-constant-limit=%u", physical.properties.deviceName, physical.properties.driverVersion,
        VK_VERSION_MAJOR(physical.properties.apiVersion), VK_VERSION_MINOR(physical.properties.apiVersion), physical.properties.limits.maxPushConstantsSize);
    if (!load_frame_dispatch(m_window.instance(), m_window.instance_proc(), device, get, m_frame_dispatch, error))
        goto failed;

    m_frame_dispatch.compute_device = m_window.nvrhi_device();
    m_frame_dispatch.targets = m_window.frame().targetOwners();
#define LOAD_TEXTURE(field, name) m_texture_dispatch.field = proc<decltype(m_texture_dispatch.field)>(device, get, name)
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
    m_texture_dispatch.nvrhi_device = m_window.nvrhi_device();
    m_texture_dispatch.timeline = upload_timeline(m_window.nvrhi_device(), device, get);
    m_buffer_upload.timeline = m_texture_dispatch.timeline;
    m_texture_dispatch.fence_after_copy = physical.properties.vendorID == 0x5143; // Qualcomm

    m_buffer_upload.buffer = { m_texture_dispatch.create_buffer, m_texture_dispatch.destroy_buffer, m_texture_dispatch.get_buffer_memory_requirements,
        m_texture_dispatch.allocate_memory, m_texture_dispatch.free_memory, m_texture_dispatch.bind_buffer_memory, m_texture_dispatch.map_memory,
        m_texture_dispatch.unmap_memory };
    m_buffer_upload.buffer.nvrhi_device = m_window.nvrhi_device();
    m_buffer_upload.buffer.buffer_device_address_enabled = m_window.buffer_device_address_enabled();
    m_buffer_upload.buffer.nvrhi_synchronization2_enabled = m_window.nvrhi_synchronization2_enabled();
    m_buffer_upload.buffer.graphics_queue_family = physical.graphics_present_family;
    m_buffer_upload.buffer.compute_queue_family = physical.compute_queue_family;
    m_buffer_upload.buffer.transfer_queue_family = physical.transfer_queue_family;
#if defined(XR_PLATFORM_ANDROID)
    m_buffer_upload.buffer.preferred_host_memory_properties = VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
#    if !defined(__x86_64__)
    m_buffer_upload.buffer.preferred_host_memory_properties |= VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
#    endif
#endif
    m_buffer_upload.allocate_command_buffers = m_texture_dispatch.allocate_command_buffers;
    m_buffer_upload.free_command_buffers = m_texture_dispatch.free_command_buffers;
    m_buffer_upload.begin_command_buffer = m_texture_dispatch.begin_command_buffer;
    m_buffer_upload.end_command_buffer = m_texture_dispatch.end_command_buffer;
    m_buffer_upload.cmd_copy_buffer = proc<PFN_vkCmdCopyBuffer>(device, get, "vkCmdCopyBuffer");
    m_buffer_upload.cmd_pipeline_barrier = m_texture_dispatch.cmd_pipeline_barrier;
    m_buffer_upload.queue_submit = m_texture_dispatch.queue_submit;
    m_buffer_upload.create_fence = m_texture_dispatch.create_fence;
    m_buffer_upload.destroy_fence = m_texture_dispatch.destroy_fence;
    m_buffer_upload.get_fence_status = m_texture_dispatch.get_fence_status;
    m_buffer_upload.wait_for_fences = m_texture_dispatch.wait_for_fences;

    if (!m_frame_buffer_pool.initialize(device, physical.memory, m_buffer_upload.buffer))
    {
        error = "Vulkan frame buffer pool initialization failed";
        goto failed;
    }

    {
        const auto create_sampler = proc<PFN_vkCreateSampler>(device, get, "vkCreateSampler");
        const auto destroy_sampler = proc<PFN_vkDestroySampler>(device, get, "vkDestroySampler");
        m_create_sampler = create_sampler;
        m_destroy_sampler = destroy_sampler;
        if (!load_scene_pass_dispatch(device, get, scene_dispatch, error) || !create_sampler || !destroy_sampler || !m_buffer_upload.cmd_copy_buffer)
        {
            if (error.empty())
                error = "Vulkan game procedures are incomplete";
            goto failed;
        }
        if (physical.features.tessellationShader)
            scene_dispatch.game_stage_flags |= VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT | VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT;
        const auto& limits = physical.properties.limits;
        scene_dispatch.buffered_draws = limits.maxPushConstantsSize < sizeof(GameDrawConstants);
        scene_dispatch.independent_blend = physical.features.independentBlend;
        scene_dispatch.compact_materials = physical.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
        scene_dispatch.sampler_limit = std::min({ limits.maxPerStageDescriptorSamplers, limits.maxPerStageDescriptorSampledImages,
            limits.maxDescriptorSetSamplers, limits.maxDescriptorSetSampledImages });
        Msg("[renderer-vulkan] draw.constants mode=%s samplers=%u independent-blend=%d", scene_dispatch.buffered_draws ? "uniform" : "push",
            scene_dispatch.sampler_limit, int(scene_dispatch.independent_blend));
        scene_dispatch.max_draw_indirect_count = std::max(physical.properties.limits.maxDrawIndirectCount, 1u);
        scene_dispatch.cmd_draw_indexed_indirect_count = m_window.draw_indexed_indirect_count();
        scene_dispatch.multi_draw_indirect = physical.features.multiDrawIndirect;
        scene_dispatch.draw_indirect_first_instance = physical.features.drawIndirectFirstInstance;
        if (physical.features.geometryShader)
            scene_dispatch.game_stage_flags |= VK_SHADER_STAGE_GEOMETRY_BIT;
        xr_vector<uint8_t> cached;
        uint64_t shader_fingerprint = 0;
        xr_string fingerprint_error;
        const bool fingerprint_valid = shader_asset_fingerprint(shader_fingerprint, fingerprint_error);
        if (!fingerprint_valid)
            Msg("! [renderer-vulkan] pipeline cache reuse disabled: %s", fingerprint_error.c_str());
        string_path cache_path;
        if (fingerprint_valid && FS.path_exist("$app_data_root$") && FS.exist(cache_path, "$app_data_root$", "vulkan-pipelines.cache"))
            if (IReader* reader = FS.r_open(cache_path))
            {
                if (reader->length() <= PipelineCache::MAXIMUM_DISK_BYTES)
                    cached.assign(static_cast<const uint8_t*>(reader->pointer()), static_cast<const uint8_t*>(reader->pointer()) + reader->length());
                FS.r_close(reader);
            }
        if (m_pipeline_cache.initialize(device, get, physical.properties, cached, shader_fingerprint))
        {
            scene_dispatch.pipeline_cache = m_pipeline_cache.handle();
            Msg("[renderer-vulkan] pipeline.cache loaded-bytes=%zu", m_pipeline_cache.loaded_bytes());
        }
        if (!initialize_gbuffer_targets(error))
            goto failed;
        scene_dispatch.gbuffer_samples = m_targets.samples();
        {
            xr_vector<VkImage> sampled_depth;
            for (uint32_t i = 0; i < frame.image_count(); ++i)
                sampled_depth.push_back(m_targets.sampled_depth_image(i));
            if (!frame.attach_postprocess_depth(sampled_depth, error))
                goto failed;
        }
        FrameImagePool* image_pool = frame.image_pool().initialized() ? &frame.image_pool() : nullptr;
        if (!initialize_sun_shadow_targets(error))
            goto failed;
        if (!m_rain_shadows.initialize(device, frame.depth_format(), static_cast<uint32_t>(frame.image_count()), physical.memory, m_frame_dispatch,
                m_buffer_upload.buffer, create_sampler, destroy_sampler, error, image_pool, rain_shadow_target_size(physical.properties.limits),
                proc<PFN_vkGetRenderAreaGranularity>(device, get, "vkGetRenderAreaGranularity")))
            goto failed;
        if (!m_local_shadows.initialize(device, frame.depth_format(), static_cast<uint32_t>(frame.image_count()), physical.memory, m_frame_dispatch,
                m_buffer_upload.buffer, create_sampler, destroy_sampler, error, physical.properties.limits.minUniformBufferOffsetAlignment, image_pool))
            goto failed;
        m_local_sets.resize(frame.image_count());
        {
            xr_vector<VkImageView> depth_views;
            xr_vector<VkImage> depth_images;
            for (uint32_t i = 0; i < frame.image_count(); ++i)
            {
                depth_views.push_back(m_targets.scene_depth_view(i));
                depth_images.push_back(m_targets.scene_depth_image(i));
            }
            if (!m_window.frame().attach_scene_depth(depth_views, depth_images, error) ||
                !m_window.frame().enable_interpass(error) ||
                !m_water_targets.initialize(physical.handle, device, frame.scene_format(), frame.extent(), static_cast<uint32_t>(frame.image_count()),
                    physical.memory, m_frame_dispatch, m_buffer_upload.buffer, error, false, image_pool, frame.distortion_render_pass(), depth_views))
                goto failed;
        }
        const ShaderModuleDispatch shaders{ proc<PFN_vkCreateShaderModule>(device, get, "vkCreateShaderModule"),
            proc<PFN_vkDestroyShaderModule>(device, get, "vkDestroyShaderModule") };
        if (physical.graphics_queue_flags & VK_QUEUE_COMPUTE_BIT)
        {
            xr_vector<VkImageView> depth_views;
            xr_vector<VkImage> depth_images;
            for (uint32_t i = 0; i < frame.image_count(); ++i)
            {
                depth_views.push_back(m_targets.sampled_depth_view(i));
                depth_images.push_back(m_targets.sampled_depth_image(i));
            }
            if (!m_motion.initialize(physical.handle, device, get, frame.extent(), depth_views, depth_images, physical.memory, m_frame_dispatch,
                    m_pipeline_cache.handle(), physical.features.shaderStorageImageExtendedFormats, error, &frame.image_pool(), true, &m_targets.image_sharing()))
            {
                Msg("! [renderer-vulkan] motion vectors unavailable: %s", error.c_str());
                error.clear();
            }
            if (m_motion.ready())
            {
                xr_vector<VkImageView> motion_views;
                xr_vector<VkImage> motion_images;
                for (uint32_t i = 0; i < frame.image_count(); ++i)
                {
                    motion_views.push_back(m_motion.view(i));
                    motion_images.push_back(m_motion.image(i));
                }
                if (!m_hiz.initialize(physical.handle, device, get, frame.extent(), depth_views, depth_images, motion_views, motion_images, physical.memory,
                        m_frame_dispatch, m_pipeline_cache.handle(), error, &frame.image_pool(), &m_targets.image_sharing()))
                {
                    Msg("! [renderer-vulkan] Hi-Z unavailable: %s", error.c_str());
                    error.clear();
                }
            }
        }
        m_frame.set_hiz_pyramid(&m_hiz);
        m_frame.set_motion_vectors(&m_motion);
        auto game_shaders = shaders;
        game_shaders.api_version = m_window.api_version();
        game_shaders.draw_uniform_set = scene_dispatch.buffered_draws ? 1u : 0u;
        configure_engine_shader_resources(device, game_shaders, m_shader_resources, physical.features.geometryShader, physical.features.tessellationShader);
        m_deferred.set_forward_only(m_targets.depth_only());
        DeferredShaderFactory deferred_factory;
        const VkRenderPass auxiliary_shadow_pass = m_sun_shadows.format() == m_rain_shadows.format() ? VK_NULL_HANDLE : m_rain_shadows.render_pass();
        scene_dispatch.scene_device = m_window.nvrhi_device();
        scene_dispatch.scene_color = frame.scene_format();
        scene_dispatch.presentation_color = frame.format();
        scene_dispatch.scene_depth = frame.depth_format();
        scene_dispatch.shadow_depth = m_sun_shadows.format();
        scene_dispatch.auxiliary_shadow_depth = m_rain_shadows.format();
        scene_dispatch.auxiliary_shadow_pass = auxiliary_shadow_pass;
        if (!deferred_factory.create(device, shaders, scene_dispatch, m_targets.render_pass(), frame.render_pass(), m_deferred, m_shader_resources, error,
                m_sun_shadows.render_pass(), m_local_shadows.render_pass(), auxiliary_shadow_pass, frame.lighting_color_render_pass()) ||
            !m_targets.bind_lighting(m_deferred, error))
            goto failed;
        m_deferred.configure_draw_uniforms(physical.memory, m_buffer_upload.buffer);
        // enable_interpass() creates a second, compatible render pass. Register it
        // on first startup as well as on swapchain recreation: transparent
        // geometry and UI are recorded there when the level uses water.
        m_deferred.rebind_compatible_render_passes(m_targets.render_pass(), frame.render_pass(), m_sun_shadows.render_pass(), m_local_shadows.render_pass(),
            frame.overlay_render_pass(), m_rain_shadows.render_pass());
        m_deferred.set_local_shadow_graph_pass(m_local_shadows.graph_render_pass(), m_local_shadows.cache_render_pass());
        if (m_motion.color_attachment_ready())
        {
            xr_vector<VkImageView> velocity_views, geometry_depth_views;
            for (uint32_t i = 0; i < frame.image_count(); ++i)
            {
                velocity_views.push_back(m_motion.view(i));
                geometry_depth_views.push_back(m_targets.depth_view(i));
            }
            if (!m_object_velocity.initialize(device, get, frame.extent(), frame.depth_format(), velocity_views, geometry_depth_views, m_pipeline_cache.handle(),
                    error, m_deferred.material_layout(), m_deferred.storage_layout(),
                    physical.features.multiDrawIndirect ? std::max(physical.properties.limits.maxDrawIndirectCount, 1u) : 1u, m_deferred.draw_uniforms(),
                    frame.supports_store_none(), m_deferred.scene_dispatch().deferred_pipelines, physical.properties.vendorID,
                    m_targets.samples() != VK_SAMPLE_COUNT_1_BIT))
            {
                Msg("! [renderer-vulkan] object velocity unavailable: %s", error.c_str());
                error.clear();
            }
        }
        if (!m_targets.depth_only() &&
            (physical.graphics_queue_flags & VK_QUEUE_COMPUTE_BIT) &&
            !m_light_grid.initialize(device, get, frame.render_pass(), m_deferred.gbuffer_layout(), physical.memory, m_buffer_upload.buffer, scene_dispatch,
                shaders, m_frame_dispatch.cmd_pipeline_barrier, error, frame.lighting_color_render_pass(),
                vulkan_detailed_diagnostics() && physical.features.fragmentStoresAndAtomics))
        {
            Msg("! [renderer-vulkan] light grid unavailable; using individual lights: %s", error.c_str());
            error.clear();
        }
        m_targets.bind_sun_shadow(m_deferred, m_sun_shadows);
        m_targets.bind_rain_shadow(m_deferred, m_rain_shadows);
        m_targets.prepare_combined_lighting(m_window.frame(), m_deferred, m_shader_resources, m_window.device_proc(), m_sun_shadows, m_rain_shadows);
        if (Core.Params && strstr(Core.Params, "-vk-vsm") && (physical.graphics_queue_flags & VK_QUEUE_COMPUTE_BIT) && !prepare_vsm_frames(error))
        {
            Msg("! [renderer-vulkan] VSM resources unavailable: %s", error.c_str());
            error.clear();
        }
        if (!create_forward_targets(error))
            goto failed;
        SceneModules modules;
        if (!modules.load(device, shaders, m_window.nvrhi_device(), error) ||
            !m_ui_pass.initialize(device, frame.render_pass(), modules.scene_vertex.handle(), modules.scene_fragment.handle(), modules.ui_vertex.handle(),
                modules.ui_fragment.handle(), scene_dispatch, error, true, frame.presentation_render_pass()) ||
            !m_textures.initialize(device, m_window.queue(), frame.command_pool(), physical.memory, physical.features.textureCompressionBC, physical.features,
                physical.properties, float(effective_texture_anisotropy()), m_texture_dispatch, create_sampler, destroy_sampler,
                m_frame_dispatch.device_wait_idle, error))
            goto failed;
        Msg("[renderer-vulkan] texture.compression bc=%d etc2=%d astc=%d", physical.features.textureCompressionBC ? 1 : 0,
            physical.features.textureCompressionETC2 ? 1 : 0, physical.features.textureCompressionASTC_LDR ? 1 : 0);
        if (!create_water_sets(error))
            goto failed;
        m_ui_pass.rebind_render_pass(frame.render_pass(), frame.overlay_render_pass(), frame.presentation_render_pass(), frame.composite_render_pass());
        if (!create_ui_scene_sets(error) || !create_postprocess(error))
            goto failed;
        Msg("[renderer-vulkan] device.passes ready water-overlay=%d images=%zu", frame.overlay_render_pass() != VK_NULL_HANDLE, frame.image_count());
    }
    m_deferred.set_game_pipeline_request(
        [this](const xr_string& vs, const xr_string& ps, SurfaceMode mode, bool hud, bool skinned, const xr_vector<xr_string>& defines,
            const VkSpecializationInfo* vertex_specialization, const VkSpecializationInfo* hull_specialization, const VkSpecializationInfo* domain_specialization,
            const VkSpecializationInfo* geometry_specialization, const VkSpecializationInfo* pixel_specialization, uint64_t& variant_hash, xr_string& reason)
        {
            // A streamed mesh can reuse an active built-in pipeline without
            // reopening the shader sources and all their includes. Custom
            // variants and explicit shader reloads still use the resource path.
            if (defines.empty() && !vertex_specialization && !hull_specialization && !domain_specialization &&
                !geometry_specialization && !pixel_specialization && m_deferred.has_game_pipeline(vs, ps) &&
                GameShaderResources::has_manifest_variant(vs, GameShaderStage::Vertex, "main") &&
                GameShaderResources::has_manifest_variant(ps, GameShaderStage::Pixel, "main"))
            {
                variant_hash = 0;
                return m_deferred.require_game_pipeline(vs, ps, mode, hud, skinned, reason);
            }
            return request_shader_pair(vs, ps, mode, hud, skinned, reason, defines, &variant_hash, vertex_specialization, hull_specialization,
                domain_specialization, geometry_specialization, pixel_specialization);
        });
    m_ui.configure(device, physical.memory, m_buffer_upload.buffer, m_ui_pass,
        { [this](VkDescriptorSet set)
            {
                return m_textures.retain_ui(set, m_ui_pass);
            },
            [this](VkDescriptorSet set)
            {
                m_retired.defer(
                    [this, set]
                    {
                        m_textures.release_ui(set, m_ui_pass);
                    });
            } });
    m_textures.track_material_reads(m_deferred);
    m_object_velocity.set_material_reader(
        [this](VkDescriptorSet material)
        {
            m_deferred.require_material(material);
        });
    m_deferred.set_frame_ready(
        [this](uint32_t slot)
        {
            collect_retired(slot);
        });
    if (g_mobile_vulkan_quality.particle_draw_percent == 100 &&
        Core.Params &&
        strstr(Core.Params, "-vk-gpu-particles-draw") &&
        (physical.graphics_queue_flags & VK_QUEUE_COMPUTE_BIT) &&
        m_deferred.prepare_particle_gbuffer())
    {
        auto runtime = xr_make_unique<GpuParticleRuntime>();
        constexpr uint32_t root_slots = 512;
        constexpr uint32_t child_slots = 1024;
        const GpuParticleBuffers::Capacity capacity{ 32768, root_slots + child_slots, 8192, 512, 8192, 8192, root_slots, 514, 48 };
        if (runtime->initialize(device, get, physical.properties.limits, physical.memory, m_buffer_upload.buffer, capacity, FrameContext::FRAMES_IN_FLIGHT,
                8 * 1024 * 1024, m_pipeline_cache.handle(), read_engine_shader, error, m_frame_buffer_pool.initialized() ? &m_frame_buffer_pool : nullptr))
        {
            m_gpu_particle_emitters = xr_make_unique<GpuParticleEmitters>(runtime->programs(), runtime->commands(), capacity.roots);
            Msg("* [renderer-vulkan] GPU particle simulation backend=%s storage=%s",
                m_buffer_upload.buffer.nvrhi_synchronization2_enabled && runtime->buffers().supports_nvrhi() ? "NVRHI" : "Vulkan",
                runtime->buffers().get(GpuParticleBuffers::Particles).sharing_mode() == VK_SHARING_MODE_CONCURRENT ? "concurrent" : "exclusive");
            m_gpu_particles = std::move(runtime);
            auto graphics = xr_make_unique<GpuParticleGraphics>();
            if (graphics->initialize(device, get, physical.properties.limits, physical.memory, m_buffer_upload.buffer, m_deferred.material_layout(),
                    m_deferred.scene_dispatch(), FrameContext::FRAMES_IN_FLIGHT, 512, read_engine_shader, error, m_targets.samples(),
                    m_object_velocity.render_pass(), m_deferred.particle_gbuffer_layout()))
                m_gpu_particle_graphics = std::move(graphics);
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
    m_trail_enabled = Core.Params && strstr(Core.Params, "-vk-trails");
    if (Core.Params && strstr(Core.Params, "-vk-smoke-trails") && (physical.graphics_queue_flags & VK_QUEUE_COMPUTE_BIT))
    {
        auto compute = xr_make_unique<SmokeTrailCompute>();
        auto noise = xr_make_unique<SmokeTrailNoise>();
        if (compute->initialize(device, get, physical.properties.limits, physical.memory, m_buffer_upload.buffer, FrameContext::FRAMES_IN_FLIGHT,
                m_pipeline_cache.handle(), read_engine_shader, error, m_frame_buffer_pool.initialized() ? &m_frame_buffer_pool : nullptr) &&
            noise->initialize(device, get, physical.properties.limits, physical.memory, m_buffer_upload.buffer, 32, FrameContext::FRAMES_IN_FLIGHT,
                m_pipeline_cache.handle(), read_engine_shader, error, physical.graphics_present_family, physical.compute_queue_family,
                &m_window.frame().image_pool()))
        {
            m_smoke_compute = std::move(compute);
            m_smoke_noise = std::move(noise);
            Msg("[renderer-vulkan] experimental GPU smoke trails enabled");
        }
        else
        {
            Msg("! [renderer-vulkan] GPU smoke trails unavailable: %s", error.c_str());
            error.clear();
        }
    }
    if (m_gpu_particles || m_smoke_compute)
        m_frame.set_compute_recorder(record_pre_geometry, this);
    // Sky-probe slices also advance and become readable through this observer.
    m_window.frame().set_frame_observer(gpu_particles_submitted, gpu_particles_completed, this, prepare_frame_resources);
    error.clear();
    return true;
failed:
    Msg("! [renderer-vulkan] device.initialize failed: %s", error.c_str());
    if (m_fsr3_upscaler.frame_generation_active())
    {
        Msg("! [renderer-vulkan] retrying startup without FSR frame generation");
        if (launcher_generation)
            g_mobile_vulkan_quality.frame_generation = 0;
        else
            g_frame_generation = 0;
        return initialize(window, extent, error);
    }
    destroy();
    return false;
}

bool VulkanGameDevice::supports_level_bindless() const
{
    const auto& physical = m_window.physical();
    return supports_level_batch(physical.properties.limits, physical.features, m_window.bindless_textures_enabled(),
        sizeof(DeferredPass::LevelBindlessMaterial) * level_bindless_records);
}

void VulkanGameDevice::prepare_level_pipelines()
{
    if (!m_scene_visibility || !supports_level_bindless())
        return;

    // Level loading owns an idle device. Compile the registered materials here
    // so the precache snapshot also covers the first playable frame.
    DeferredPass::LevelBindlessFrame frame{};
    xr_string error;
    m_level_bindless_failed = !prepare_level_bindless(0, frame, error, 0, true);
    if (m_level_bindless_failed)
        Msg("! [renderer-vulkan] opaque bindless level unavailable: %s", error.c_str());
}

bool VulkanGameDevice::prepare_level_bindless(uint32_t slot, DeferredPass::LevelBindlessFrame& frame, xr_string& error, uint32_t page, bool loading)
{
    const auto device = m_window.device();
    const auto get = m_window.device_proc();
    const auto& physical = m_window.physical();
    constexpr uint32_t max_records = level_bindless_records;
    constexpr VkDeviceSize record_bytes = sizeof(DeferredPass::LevelBindlessMaterial) * max_records;
    if (slot >= m_level_bindless_storage.size())
    {
        error = "level bindless frame slot out of range";
        return false;
    }

    if (!m_level_bindless_page_limit)
    {
        const auto properties2 =
            reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(m_window.instance_proc()(m_window.instance(), "vkGetPhysicalDeviceProperties2"));
        if (!properties2)
        {
            error = "descriptor indexing limits unavailable";
            return false;
        }
        VkPhysicalDeviceDescriptorIndexingProperties limits{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_PROPERTIES };
        VkPhysicalDeviceProperties2 properties{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 };
        properties.pNext = &limits;
        properties2(physical.handle, &properties);
        const auto slots = FrameContext::FRAMES_IN_FLIGHT * (m_targets.depth_only() ? 2u : 1u);
        const auto capacity = level_bindless_limits(limits, m_deferred.shared_material_descriptors(), slots, m_targets.depth_only());
        if (m_targets.depth_only() && !supports_packed_level(physical.properties.limits, limits, capacity, m_deferred.shared_material_descriptors(), true))
        {
            error = "Forward+ level lighting exceeds descriptor limits";
            return false;
        }
        m_level_bindless_sampler_capacity = capacity.samplers;
        m_level_bindless_image_capacity = capacity.images;
        if (!m_level_bindless_image_capacity)
        {
            error = "descriptor indexing limits cannot hold level images";
            return false;
        }
        m_level_bindless_page_limit = limits.maxUpdateAfterBindDescriptorsInAllPools / slots / (capacity.images + capacity.samplers);
    }
    auto& pages = m_level_bindless_storage[slot];
    if (page >= m_level_bindless_page_limit || page > pages.size())
        return false;
    if (page == pages.size())
        pages.emplace_back(xr_make_unique<LevelBindlessStorage>());
    auto& storage = *pages[page];
    if (!storage.set)
    {
        storage.uploaded_records.reserve(max_records);
        if (!storage.records.handle() &&
            !storage.records.initialize(device, record_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, physical.memory, m_buffer_upload.buffer, error))
            return false;
        if (!m_deferred.storage_descriptor(storage.records.handle(), record_bytes, storage.set, error))
            return false;
    }
    const auto revision = m_deferred.level_material_change();
    const bool rebuild_table =
        !storage.textures.set() || (storage.material_revision != revision && m_deferred.level_bindless_slots_changed(storage.texture_slots));
    if (rebuild_table)
    {
        if (!storage.textures.initialize_separate(device, get, m_level_bindless_image_capacity, m_level_bindless_sampler_capacity, error, m_window.nvrhi_device()))
            return false;
        storage.texture_slots.clear();
        if (storage.stable_records)
            storage.uploaded_records.clear();
    }
    const bool stable_records = g_level_bindless_stable_records != 0;
    if (storage.stable_records != stable_records)
    {
        storage.texture_slots.clear();
        storage.uploaded_records.clear();
        storage.stable_records = stable_records;
    }
    storage.material_revision = revision;
    if (!m_deferred.level_bindless_ready(m_deferred.storage_layout(), storage.textures.capacity(), storage.textures.sampler_capacity(), m_targets.depth_only()))
    {
        GameShaderResource* vertex{};
        if (!m_shader_resources.shader("vk\\level_bindless.vs", GameShaderStage::Vertex, "main", 0, vertex, error))
            return false;
        GameShaderResource* wind{};
        xr_string wind_error;
        if (!m_shader_resources.shader("vk\\level_bindless_tree_w.vs", GameShaderStage::Vertex, "main", 0, wind, wind_error))
            wind = nullptr;
        DeferredPass::LevelVertices linked{};
        std::array<VkShaderModule, 16> fragments{};
        for (size_t i = 0; i < fragments.size(); ++i)
        {
            GameShaderResource* fragment{};
            const auto& variant = DeferredPass::LEVEL_BINDLESS_VARIANTS[i];
            if (m_targets.depth_only() && !variant.alpha_test)
                continue;
            xr_string name = variant.bindless;
            if (m_targets.depth_only())
                name.insert(name.rfind(".ps"), "_depth");
            if (!m_shader_resources.shader(name, GameShaderStage::Pixel, "main", 0, fragment, error))
                return false;
            fragments[i] = fragment->module.handle();
            if (!m_shader_resources.linked_vertex(vertex, fragment, 0, linked.rigid[i], error) ||
                (wind && !m_shader_resources.linked_vertex(wind, fragment, 0, linked.wind[i], error)))
                return false;
        }
        if (!m_deferred.initialize_level_bindless(storage.textures.layout(), m_deferred.storage_layout(), vertex->module.handle(), fragments, error,
                vertex_inputs::declared(vertex->reflection), storage.textures.capacity(), storage.textures.sampler_capacity(),
                wind ? wind->module.handle() : VK_NULL_HANDLE, wind ? vertex_inputs::declared(wind->reflection) : 0, m_targets.depth_only(), linked))
            return false;
    }
    if (m_targets.depth_only() && (loading || m_deferred.needs_direct_level()))
    {
        const auto variants = m_deferred.missing_direct_variants();
        GameShaderResource* vertex{};
        if (!m_shader_resources.shader("vk\\level_bindless.vs", GameShaderStage::Vertex, "main", 0, vertex, error))
            return false;
        GameShaderResource* wind{};
        xr_string wind_error;
        if (!m_shader_resources.shader("vk\\level_bindless_tree_w.vs", GameShaderStage::Vertex, "main", 0, wind, wind_error))
            wind = nullptr;
        DeferredPass::LevelVertices linked{};
        std::array<VkShaderModule, 16> fragments{};
        for (size_t i = 0; i < fragments.size(); ++i)
        {
            if (!variants.rigid[i] && !variants.wind[i])
                continue;
            xr_string name = DeferredPass::LEVEL_BINDLESS_VARIANTS[i].bindless;
            name.insert(name.rfind(".ps"), "_direct");
            GameShaderResource* fragment{};
            if (!m_shader_resources.shader(name, GameShaderStage::Pixel, "main", 0, fragment, error))
                return false;
            fragments[i] = fragment->module.handle();
            if ((variants.rigid[i] && !m_shader_resources.linked_vertex(vertex, fragment, 0, linked.rigid[i], error)) ||
                (variants.wind[i] && wind && !m_shader_resources.linked_vertex(wind, fragment, 0, linked.wind[i], error)))
                return false;
        }
        if (!m_deferred.initialize_direct_level(storage.textures.layout(), fragments, error, variants, linked))
            return false;
    }
    if (loading)
        return true;
    if (m_level_bindless_cpu_records.empty())
        m_level_bindless_cpu_records.resize(max_records);
    if (!page)
    {
        frame = {};
        frame.next_page = [this, slot](DeferredPass::LevelBindlessFrame& current)
        {
            xr_string page_error;
            return prepare_level_bindless(slot, current, page_error, current.page + 1);
        };
    }
    frame.textures = &storage.textures;
    frame.records = storage.set;
    frame.cpu_records = m_level_bindless_cpu_records.data();
    frame.gpu_records = storage.records.mapped_data();
    frame.uploaded_records = &storage.uploaded_records;
    frame.texture_slots = &storage.texture_slots;
    frame.capacity = max_records;
    frame.record_use = nullptr;
    if (stable_records)
    {
        m_level_bindless_record_use.assign(max_records, DeferredPass::LevelBindlessRecordUse::Unused);
        frame.record_use = m_level_bindless_record_use.data();
    }
    frame.rebuilt_texture_table |= rebuild_table;
    return true;
}

void VulkanGameDevice::release_level_bindless()
{
    m_deferred.release_level_bindless();
    for (auto& pages : m_level_bindless_storage)
    {
        for (auto& storage : pages)
            m_deferred.release_storage_descriptor(storage->set);
        pages.clear();
    }
    m_level_bindless_page_limit = 0;
    m_level_bindless_failed = false;
    m_level_bindless_cpu_records.clear();
    m_level_bindless_record_use.clear();
}

bool VulkanGameDevice::reload_game_shaders(xr_string& error)
{
    const VkDevice device = m_window.device();
    if (!device || !wait_idle())
    {
        error = "Vulkan shader reload needs an idle gameplay device";
        return false;
    }
    const auto get = m_window.device_proc();
    const ShaderModuleDispatch shaders{ proc<PFN_vkCreateShaderModule>(device, get, "vkCreateShaderModule"),
        proc<PFN_vkDestroyShaderModule>(device, get, "vkDestroyShaderModule") };
    DeferredShaderFactory factory;
    m_shader_resources.clear();
    release_level_bindless();
    if (m_gpu_particle_graphics)
    {
        m_gpu_particle_graphics->clear_pipelines();
        m_gpu_particle_graphics_failed = false;
    }
    return factory.reload_game_pipelines(device, shaders, m_deferred, m_shader_resources, error);
}

bool VulkanGameDevice::create_ui_scene_sets(xr_string& error)
{
    const auto& frame = m_window.frame();
    const bool native_ui = frame.presentation_render_pass() != VK_NULL_HANDLE;
    if (native_ui &&
        !m_ui_snapshot_targets.initialize(m_window.physical().handle, m_window.device(), frame.composite_format(), frame.presentation_extent(),
            static_cast<uint32_t>(frame.image_count()), m_window.physical().memory, m_frame_dispatch, m_buffer_upload.buffer, error, true))
        return false;
    m_ui_scene_sets.resize(m_window.frame().image_count());
    m_ui_depth_sets.resize(m_window.frame().image_count());
    for (uint32_t i = 0; i < m_ui_scene_sets.size(); ++i)
        if (!m_ui_pass.create_ui_texture_set(native_ui ? m_ui_snapshot_targets.refraction(i) : m_water_targets.refraction(i), m_targets.sampler(),
                m_ui_scene_sets[i], error, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) ||
            !m_ui_pass
                .create_ui_texture_set(m_targets.sampled_depth_view(i), m_targets.sampler(), m_ui_depth_sets[i], error, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL))
            return false;
    return true;
}

void VulkanGameDevice::release_ui_scene_sets()
{
    m_window.frame().set_display_output_recorder(nullptr, nullptr);
    m_display_output_passes.clear();
    m_display_grade_passes.clear();
    for (auto& set : m_ui_scene_sets)
        m_ui_pass.release_ui_texture_set(set);
    m_ui_scene_sets.clear();
    for (auto& set : m_ui_depth_sets)
        m_ui_pass.release_ui_texture_set(set);
    m_ui_depth_sets.clear();
    m_ui_snapshot_targets.destroy();
}

bool VulkanGameDevice::create_forward_targets(xr_string& error)
{
    release_forward_targets();
    const auto& frame = m_window.frame();
    m_forward_buffers.resize(frame.image_count());
    const VkDeviceSize bytes = m_targets.depth_only() ? FORWARD_SHADOW_OFFSET + sizeof(ForwardShadowUniform) : sizeof(ForwardLightUniform);
    if (m_targets.depth_only())
        m_forward_extra_buffers.resize(frame.image_count());
    for (uint32_t i = 0; i < frame.image_count(); ++i)
        if (!m_forward_buffers[i]
                .initialize(m_window.device(), bytes, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
                    (m_targets.depth_only() ? VK_BUFFER_USAGE_STORAGE_BUFFER_BIT : VkBufferUsageFlagBits{}),
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, m_window.physical().memory, m_buffer_upload.buffer, error) ||
            !m_deferred.forward_set(i, m_forward_buffers[i].handle(), error))
        {
            release_forward_targets();
            return false;
        }
    return true;
}

bool VulkanGameDevice::create_water_sets(xr_string& error)
{
    const auto& frame = m_window.frame();
    for (uint32_t i = 0; i < frame.image_count(); ++i)
        if (!m_deferred.water_set(i, m_water_targets.refraction(i), m_water_targets.distortion_field(i), m_targets.sampled_depth_view(i), m_textures.sampler(),
                m_targets.sampler(), m_water_targets.uniform(i), error))
            return false;
    error.clear();
    return true;
}

void VulkanGameDevice::release_forward_targets()
{
    m_deferred.release_forward_sets();
    m_forward_extra_buffers.clear();
    m_forward_buffers.clear();
}

bool VulkanGameDevice::create_postprocess(xr_string& error)
{
    m_postprocess_passes.clear();
    m_spatial_fxaa_passes.clear();
    m_spatial_fxaa_composite_passes.clear();
    m_spatial_fxaa_present_passes.clear();
    m_temporal_upscale_passes.clear();
    m_fsr3_upscale_passes.clear();
    m_fsr3_upscaler.reset_for_reinitialize();
    m_temporal_upscale = false;
    m_sun_shaft_passes.clear();
    m_bloom_bright_passes.clear();
    m_bloom_upsample_passes.clear();
    m_display_grade_passes.clear();
    m_exposure.destroy();
    m_temporal.destroy();
    auto& frame = m_window.frame();
    frame.set_display_output_recorder(nullptr, nullptr);
    m_display_output_passes.clear();
    const auto device = m_window.device();
    const auto get = m_window.device_proc();
    const auto& physical = m_window.physical();
    if ((physical.graphics_queue_flags & VK_QUEUE_COMPUTE_BIT) && frame.postprocess_mip_levels() > 1)
    {
        xr_vector<VkImageView> scene_views;
        for (size_t i = 0; i < frame.image_count(); ++i)
            scene_views.push_back(frame.postprocess_base_view(i));
        if (!m_exposure.initialize(physical.handle, device, get, scene_views, physical.memory, m_frame_dispatch, m_pipeline_cache.handle(), error,
                &frame.image_pool(), frame.image_sharing()))
        {
            Msg("! [renderer-vulkan] temporal exposure unavailable: %s", error.c_str());
            error.clear();
        }
        else if (!frame.attach_temporal_exposure(m_exposure.image(), TemporalExposure::record_callback, TemporalExposure::history_valid_callback, &m_exposure,
                     error))
            return false;
    }
#if defined(XRAY_HAS_FSR3) || defined(XRAY_HAS_BETTER_FSR3)
    if (m_fsr3_upscaler.frame_generation_active() && (effective_spatial_upscaler() != 3 || !m_motion.ready()))
    {
        error = "FSR frame generation requires the FSR 3.1 upscaler and motion vectors";
        return false;
    }
    if (effective_spatial_upscaler() == 3 && m_motion.ready())
    {
        xr_vector<VkImage> color_images, depth_images, motion_images;
        for (uint32_t i = 0; i < frame.image_count(); ++i)
        {
            color_images.push_back(frame.postprocess_image(i));
            depth_images.push_back(m_targets.sampled_depth_image(i));
            motion_images.push_back(m_motion.image(i));
        }
        if (m_fsr3_upscaler.initialize(m_window.instance(), m_window.instance_proc(), physical.handle, device, get, m_window.api_version(),
                m_frame_dispatch.get_format_properties, frame.extent(), frame.presentation_extent(), frame.scene_format(), frame.scene_format(),
                frame.depth_format(), m_motion.format(), frame.postprocess_mip_levels(), color_images, depth_images, motion_images, frame.image_pool(), error,
                frame.image_sharing()))
        {
            xr_vector<VkImage> output_images;
            for (uint32_t i = 0; i < frame.image_count(); ++i)
                output_images.push_back(m_fsr3_upscaler.output_image(i));
            if (!frame.attach_fsr3_upscale(output_images, motion_images, Fsr3Upscaler::record_callback, Fsr3Upscaler::active_callback, &m_fsr3_upscaler, error))
            {
                if (m_fsr3_upscaler.frame_generation_active())
                    return false;
                Msg("! [renderer-vulkan] FSR3 frame graph unavailable; using temporal fallback: %s", error.c_str());
                m_fsr3_upscaler.destroy();
                error.clear();
            }
            else
                Msg("[renderer-vulkan] fsr3.upscaler.ready render=%ux%u display=%ux%u", frame.extent().width, frame.extent().height,
                    frame.presentation_extent().width, frame.presentation_extent().height);
        }
        else
        {
            if (m_fsr3_upscaler.frame_generation_active())
                return false;
            Msg("! [renderer-vulkan] FSR3 unavailable; using temporal fallback: %s", error.c_str());
            error.clear();
        }
    }
#endif
    if (m_motion.ready() && frame.postprocess_mip_levels() > 1)
    {
        xr_vector<VkImageView> scene_views, motion_views, depth_views;
        xr_vector<VkImage> motion_images;
        for (uint32_t i = 0; i < frame.image_count(); ++i)
        {
            scene_views.push_back(frame.temporal_scene_view(i));
            motion_views.push_back(m_motion.view(i));
            depth_views.push_back(m_targets.sampled_depth_view(i));
            motion_images.push_back(m_motion.image(i));
        }
        const VkExtent2D scene_extent = frame.extent(), output_extent = frame.presentation_extent();
        const bool upscale = ((effective_spatial_upscaler() == 2 ||
                                 (effective_spatial_upscaler() == 3 && !m_fsr3_upscaler.ready()) ||
                                 (Core.Params && strstr(Core.Params, "-vk-temporal-upscale")))) &&
            (scene_extent.width < output_extent.width || scene_extent.height < output_extent.height);
        VkExtent2D history_extent = upscale ? output_extent : scene_extent;
        bool ready = m_temporal.initialize(physical.handle, device, get, history_extent, scene_views, motion_views, depth_views, physical.memory, m_frame_dispatch,
            m_pipeline_cache.handle(), error, &frame.image_pool(), m_motion.format() == VK_FORMAT_R16G16B16A16_SFLOAT, false, upscale, frame.image_sharing());
        if (!ready && upscale)
        {
            Msg("! [renderer-vulkan] temporal upscaling unavailable, trying scene-resolution TAA: %s", error.c_str());
            history_extent = scene_extent;
            ready = m_temporal.initialize(physical.handle, device, get, history_extent, scene_views, motion_views, depth_views, physical.memory, m_frame_dispatch,
                m_pipeline_cache.handle(), error, &frame.image_pool(), m_motion.format() == VK_FORMAT_R16G16B16A16_SFLOAT, false, false, frame.image_sharing());
        }
        m_temporal_upscale = ready && upscale && history_extent.width == output_extent.width && history_extent.height == output_extent.height;
        if (!ready)
        {
            Msg("! [renderer-vulkan] temporal resolve unavailable: %s", error.c_str());
            error.clear();
        }
        else if (!frame.attach_temporal_resolve({ m_temporal.image(0), m_temporal.image(1) }, motion_images, TemporalResolve::record_callback,
                     TemporalResolve::active_callback, TemporalResolve::output_slot_callback, &m_temporal, error, history_extent))
            return false;
        else if (frame.temporal_scene_view(0) != frame.postprocess_base_view(0))
            Msg("[renderer-vulkan] temporal resolve samples the scene color target directly");
    }
    if (m_motion.ready())
    {
        xr_vector<VkImage> motion_images;
        for (uint32_t i = 0; i < frame.image_count(); ++i)
            motion_images.push_back(m_motion.image(i));
        if (!frame.attach_postprocess_motion(motion_images, error))
            return false;
    }
    ScreenCopyDispatch dispatch;
    ShaderModuleDispatch modules{ proc<PFN_vkCreateShaderModule>(device, get, "vkCreateShaderModule"),
        proc<PFN_vkDestroyShaderModule>(device, get, "vkDestroyShaderModule") };
    ShaderModule vertex, composite_vertex, fragment, bright_fragment, upsample_fragment, sun_shaft_fragment;
    if (!load_screen_copy_dispatch(device, get, dispatch, error) ||
        !dispatch.cmd_push_constants ||
        !vertex.initialize(device, modules, postprocess_shaders::Vertex, sizeof(postprocess_shaders::Vertex), error) ||
        !composite_vertex.initialize(device, modules, postprocess_shaders::CompositeVertex, sizeof(postprocess_shaders::CompositeVertex), error) ||
        !fragment.initialize(device, modules, postprocess_shaders::Fragment, sizeof(postprocess_shaders::Fragment), error) ||
        !bright_fragment.initialize(device, modules, postprocess_shaders::BrightFragment, sizeof(postprocess_shaders::BrightFragment), error) ||
        !upsample_fragment.initialize(device, modules, postprocess_shaders::UpsampleFragment, sizeof(postprocess_shaders::UpsampleFragment), error) ||
        !sun_shaft_fragment.initialize(device, modules, postprocess_shaders::SunShaftsFragment, sizeof(postprocess_shaders::SunShaftsFragment), error))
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
            xr_vector<uint8_t> bytes;
            if (!read_engine_shader("vk/hdr10_output.ps.spv", bytes, error) ||
                !display_fragment.initialize_bytes(device, modules, bytes.data(), bytes.size(), error))
                return false;
        }
        else
        {
            Msg("[renderer-vulkan] presentation SDR via offscreen color (surface has no transfer source)");
            if (!display_fragment
                    .initialize(device, modules, postprocess_shaders::SpatialPresentFragment, sizeof(postprocess_shaders::SpatialPresentFragment), error))
                return false;
        }
    }
    dispatch.pipeline_cache = m_pipeline_cache.handle();
    dispatch.scene_color = frame.composite_format();
    if (auto* rhi = m_window.nvrhi_device())
        dispatch.deferred_pipelines = rhi_commands::makeDeferredPipelines(*rhi);
    // Composite, shafts and bright pass, then one set per bloom upsample
    // and one per optional reconstruction or output pass.
    const uint32_t sets_per_image = 3u +
        (frame.bloom_mip_levels() ? frame.bloom_mip_levels() - 1 : 0) +
        (m_fsr3_upscaler.ready() ? 1u : 0u) +
        (m_temporal_upscale ? 2u : 0u) +
        (frame.presentation_render_pass() ? 1u : 0u) +
        (display_fragment.handle() ? 1u : 0u);
    if (!dispatch.reserve(device, uint32_t(frame.image_count()) * sets_per_image, error))
        return false;
    auto bloom_dispatch = dispatch;
    bloom_dispatch.scene_color = frame.bloom_format();
    auto output_dispatch = dispatch;
    output_dispatch.scene_color = frame.format();
    for (size_t i = 0; i < frame.image_count(); ++i)
    {
        auto pass = xr_make_unique<ScreenCopyPass>();
        if (!pass->initialize(device, frame.composite_render_pass(), frame.postprocess_view(i), m_textures.clamp_sampler(), composite_vertex.handle(),
                fragment.handle(), dispatch, error, false, true))
        {
            m_postprocess_passes.clear();
            return false;
        }
        pass->set_color_maps(m_color_map_views[0], m_color_map_views[1], m_color_map_views[2]);
        pass->set_bloom_view(frame.bloom_view(i));
        pass->set_depth_view(m_targets.sampled_depth_view(i), m_targets.sampler());
        if (m_motion.ready())
            pass->set_motion_view(m_motion.view(static_cast<uint32_t>(i)));
        if (m_exposure.ready())
            pass->set_exposure_view(m_exposure.view(), m_exposure.sampler());
        m_postprocess_passes.push_back(std::move(pass));
        if (m_fsr3_upscaler.ready())
        {
            auto fsr3_pass = xr_make_unique<ScreenCopyPass>();
            if (!fsr3_pass->initialize(device, frame.composite_render_pass(), m_fsr3_upscaler.output_view(static_cast<uint32_t>(i)), m_textures.clamp_sampler(),
                    composite_vertex.handle(), fragment.handle(), dispatch, error))
                return false;
            fsr3_pass->set_color_maps(m_color_map_views[0], m_color_map_views[1], m_color_map_views[2]);
            fsr3_pass->set_bloom_view(frame.bloom_view(i));
            fsr3_pass->set_depth_view(m_targets.sampled_depth_view(static_cast<uint32_t>(i)), m_targets.sampler());
            if (m_motion.ready())
                fsr3_pass->set_motion_view(m_motion.view(static_cast<uint32_t>(i)));
            if (m_exposure.ready())
                fsr3_pass->set_exposure_view(m_exposure.view(), m_exposure.sampler());
            m_fsr3_upscale_passes.push_back(std::move(fsr3_pass));
        }
        if (m_temporal_upscale)
        {
            m_temporal_upscale_passes.emplace_back();
            for (uint32_t slot = 0; slot < 2; ++slot)
            {
                auto highres = xr_make_unique<ScreenCopyPass>();
                if (!highres->initialize(device, frame.composite_render_pass(), m_temporal.view(slot), m_textures.clamp_sampler(), composite_vertex.handle(),
                        fragment.handle(), dispatch, error))
                    return false;
                highres->set_color_maps(m_color_map_views[0], m_color_map_views[1], m_color_map_views[2]);
                highres->set_bloom_view(frame.bloom_view(i));
                highres->set_depth_view(m_targets.sampled_depth_view(i), m_targets.sampler());
                if (m_motion.ready())
                    highres->set_motion_view(m_motion.view(static_cast<uint32_t>(i)));
                if (m_exposure.ready())
                    highres->set_exposure_view(m_exposure.view(), m_exposure.sampler());
                m_temporal_upscale_passes.back()[slot] = std::move(highres);
            }
        }
        auto sun_shafts = xr_make_unique<ScreenCopyPass>();
        if (!sun_shafts->initialize(device, frame.composite_render_pass(), frame.postprocess_view(i), m_textures.sampler(), vertex.handle(),
                sun_shaft_fragment.handle(), dispatch, error, true))
            return false;
        sun_shafts->set_depth_view(m_targets.sampled_depth_view(i), m_targets.sampler());
        m_sun_shaft_passes.push_back(std::move(sun_shafts));
        auto bright = xr_make_unique<ScreenCopyPass>();
        if (!bright->initialize(device, frame.bloom_render_pass(), frame.postprocess_base_view(i), m_textures.sampler(), vertex.handle(),
                bright_fragment.handle(), bloom_dispatch, error))
        {
            m_postprocess_passes.clear();
            m_bloom_bright_passes.clear();
            return false;
        }
        m_bloom_bright_passes.push_back(std::move(bright));
        m_bloom_upsample_passes.emplace_back();
        for (uint32_t mip = 0; mip + 1 < frame.bloom_mip_levels(); ++mip)
        {
            auto upsample = xr_make_unique<ScreenCopyPass>();
            if (!upsample->initialize(device, frame.bloom_upsample_render_pass(), frame.bloom_level_view(i, mip + 1), m_textures.sampler(), vertex.handle(),
                    upsample_fragment.handle(), bloom_dispatch, error, true))
                return false;
            m_bloom_upsample_passes.back().push_back(std::move(upsample));
        }
        if (frame.presentation_render_pass())
        {
            auto display = xr_make_unique<ScreenCopyPass>();
            if (!display->initialize(device, frame.presentation_render_pass(), m_ui_snapshot_targets.refraction(i), m_textures.clamp_sampler(),
                    composite_vertex.handle(), fragment.handle(), dispatch, error))
                return false;
            display->set_bloom_view(frame.bloom_view(i));
            m_display_grade_passes.push_back(std::move(display));
        }
        if (display_fragment.handle())
        {
            auto output = xr_make_unique<ScreenCopyPass>();
            if (!output->initialize(device, frame.display_output_pass(), frame.composite_view(static_cast<uint32_t>(i)), m_textures.clamp_sampler(),
                    vertex.handle(), display_fragment.handle(), output_dispatch, error))
                return false;
            m_display_output_passes.push_back(std::move(output));
        }
    }
    if (!m_display_output_passes.empty())
        frame.set_display_output_recorder(record_display_output, this);
#if defined(__ANDROID__)
    const auto scene_extent = frame.extent(), output_extent = frame.presentation_extent();
    // Balance the extra color write and read against the number of display
    // pixels that would otherwise run FXAA and depth of field.
    if (uint64_t{ scene_extent.width } * scene_extent.height <= uint64_t{ output_extent.width } * output_extent.height / 2)
    {
        xr_string fxaa_error;
        ShaderModule fxaa, present;
        if (fxaa.initialize(device, modules, postprocess_shaders::SpatialFxaaFragment, sizeof(postprocess_shaders::SpatialFxaaFragment), fxaa_error) &&
            present.initialize(device, modules, postprocess_shaders::SpatialPresentFragment, sizeof(postprocess_shaders::SpatialPresentFragment), fxaa_error) &&
            frame.create_spatial_fxaa_targets(fxaa_error) &&
            dispatch.reserve(device, uint32_t(frame.image_count()) * 3u, fxaa_error))
        {
            bloom_dispatch.page = dispatch.page;
            for (uint32_t i = 0; i < frame.image_count(); ++i)
            {
                auto filter = xr_make_unique<ScreenCopyPass>();
                auto composite = xr_make_unique<ScreenCopyPass>();
                auto output = xr_make_unique<ScreenCopyPass>();
                if (!filter->initialize(device, frame.bloom_render_pass(), frame.postprocess_base_view(i), m_textures.clamp_sampler(), composite_vertex.handle(),
                        fxaa.handle(), bloom_dispatch, fxaa_error) ||
                    !composite->initialize(device, frame.composite_render_pass(), frame.spatial_fxaa_view(i), m_textures.clamp_sampler(),
                        composite_vertex.handle(), fragment.handle(), dispatch, fxaa_error, false, true) ||
                    !output->initialize(device, frame.composite_render_pass(), frame.spatial_fxaa_view(i), m_textures.clamp_sampler(), vertex.handle(),
                        present.handle(), dispatch, fxaa_error))
                    break;
                filter->set_depth_view(m_targets.sampled_depth_view(i), m_targets.sampler());
                filter->set_bloom_view(frame.bloom_view(i));
                filter->set_exposure_view(m_exposure.ready() ? m_exposure.view() : frame.bloom_view(i),
                    m_exposure.ready() ? m_exposure.sampler() : m_textures.clamp_sampler());
                composite->set_color_maps(m_color_map_views[0], m_color_map_views[1], m_color_map_views[2]);
                composite->set_bloom_view(frame.bloom_view(i));
                composite->set_depth_view(m_targets.sampled_depth_view(i), m_targets.sampler());
                if (m_motion.ready())
                    composite->set_motion_view(m_motion.view(i));
                if (m_exposure.ready())
                    composite->set_exposure_view(m_exposure.view(), m_exposure.sampler());
                m_spatial_fxaa_passes.push_back(std::move(filter));
                m_spatial_fxaa_composite_passes.push_back(std::move(composite));
                m_spatial_fxaa_present_passes.push_back(std::move(output));
            }
            if (m_spatial_fxaa_composite_passes.size() != frame.image_count())
            {
                m_spatial_fxaa_composite_passes.clear();
                m_spatial_fxaa_present_passes.clear();
                m_spatial_fxaa_passes.clear();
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
    auto& pass = *self.m_display_output_passes[frame.image_index];
    if (!self.m_window.frame().hdr10_active())
    {
        pass.record(frame);
        return;
    }
    const float peak = std::clamp(std::isfinite(g_hdr_peak_nits) ? g_hdr_peak_nits : 1000.f, 80.f, 10000.f);
    const float white = std::clamp(std::isfinite(g_hdr_paper_white_nits) ? g_hdr_paper_white_nits : 203.f, 80.f, peak);
    const float black = std::clamp(std::isfinite(g_hdr_black_nits) ? g_hdr_black_nits : 0.f, 0.f, white - 1.f);
    self.m_window.frame().update_hdr_metadata(white, peak, black);
    const bool menu_active = g_pGamePersistent && g_pGamePersistent->m_pMainMenu && g_pGamePersistent->m_pMainMenu->IsActive();
    // Keep controls visible while showing a compact calibration strip.
    const bool calibration_controls_visible = menu_active || (Console && Console->bVisible);
    const int pattern = g_hdr_calibration_pattern == 0 ? 0 : calibration_controls_visible ? 2 : 1;
    pass.set_hdr_calibration(white, peak, black, pattern);
    pass.record(frame);
}

void VulkanGameDevice::set_postprocess(const PostProcessConstants& params, xr_string first, xr_string second)
{
    m_postprocess_params = params;
    m_postprocess_params.grade[3] = g_tonemap_enabled ? g_tonemap_amount : 0.f;
    m_postprocess_params.color_map[2] = g_tonemap_middlegray;
    m_color_map_names[0] = std::move(first);
    m_color_map_names[1] = std::move(second);
}

bool VulkanGameDevice::refresh_color_maps(xr_string& error)
{
    if (std::equal(std::begin(m_color_map_names), std::end(m_color_map_names), m_active_map_names))
        return true;
    // Descriptor writes and texture eviction must wait for previous submissions.
    if (!wait_idle())
    {
        error = "could not wait for previous frames before changing postprocess color maps";
        return false;
    }

    decltype(m_color_map_views) replacements{};
    for (size_t i = 0; i < std::size(replacements); ++i)
    {
        if (i == 2)
        {
            string_path path;
            if (!FS.exist(path, "$game_textures$", m_color_map_names[i].c_str(), ".dds"))
                continue;
        }
        if (!m_color_map_names[i].empty() && !m_textures.environment(m_color_map_names[i], replacements[i], error))
        {
            for (auto view : replacements)
                if (view)
                    m_textures.release_environment(view);
            return false;
        }
    }
    if (!m_textures.finish_uploads())
    {
        for (auto view : replacements)
            if (view)
                m_textures.release_environment(view);
        error = "could not upload Vulkan postprocess color maps";
        return false;
    }
    for (auto& pass : m_postprocess_passes)
        pass->set_color_maps(replacements[0], replacements[1], replacements[2]);
    for (auto& pass : m_spatial_fxaa_composite_passes)
        pass->set_color_maps(replacements[0], replacements[1], replacements[2]);
    for (auto& pair : m_temporal_upscale_passes)
        for (auto& pass : pair)
            pass->set_color_maps(replacements[0], replacements[1], replacements[2]);
    for (auto& pass : m_fsr3_upscale_passes)
        pass->set_color_maps(replacements[0], replacements[1], replacements[2]);
    for (auto view : m_color_map_views)
        if (view)
            m_textures.release_environment(view);
    std::copy_n(replacements, std::size(replacements), m_color_map_views);
    std::copy_n(m_color_map_names, std::size(m_color_map_names), m_active_map_names);
    return true;
}

void VulkanGameDevice::detach_color_maps_for_asset_reload()
{
    for (auto& pass : m_postprocess_passes)
        pass->set_color_maps(VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE);
    for (auto& pass : m_spatial_fxaa_composite_passes)
        pass->set_color_maps(VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE);
    for (auto& pair : m_temporal_upscale_passes)
        for (auto& pass : pair)
            pass->set_color_maps(VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE);
    for (auto& pass : m_fsr3_upscale_passes)
        pass->set_color_maps(VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE);
    for (auto view : m_color_map_views)
        if (view)
            m_textures.release_environment(view);
    std::fill_n(m_color_map_views, std::size(m_color_map_views), VK_NULL_HANDLE);
    for (auto& name : m_active_map_names)
        name.clear();
}

bool VulkanGameDevice::refresh_color_maps_after_asset_reload(xr_string& error)
{
    return refresh_color_maps(error);
}

bool VulkanGameDevice::update_rain_shadow_resolution(xr_string& error)
{
    if (!m_window.device() || !m_window.frame().image_count())
    {
        error = "rain shadow resize requires an initialized Vulkan frame";
        return false;
    }
    const auto& physical = m_window.physical();
    const uint32_t requested = rain_shadow_target_size(physical.properties.limits);
    if (requested == m_rain_shadows.size())
    {
        error.clear();
        return true;
    }
    if (!wait_idle())
    {
        error = "could not wait for Vulkan frames before rain shadow resize";
        return false;
    }
    FrameImagePool* image_pool = m_window.frame().image_pool().initialized() ? &m_window.frame().image_pool() : nullptr;
    SunShadowTargets replacement;
    if (!replacement.initialize(m_window.device(), m_window.frame().depth_format(), static_cast<uint32_t>(m_window.frame().image_count()), physical.memory,
            m_frame_dispatch, m_buffer_upload.buffer, m_create_sampler, m_destroy_sampler, error, image_pool, requested,
            proc<PFN_vkGetRenderAreaGranularity>(m_window.device(), m_window.device_proc(), "vkGetRenderAreaGranularity")))
    {
        Msg("! [renderer-vulkan] rain shadow resolution %u unavailable; retaining %u: %s", requested, m_rain_shadows.size(), error.c_str());
        g_dynamic_wet_surfaces_resolution = static_cast<int>(m_rain_shadows.size());
        error.clear();
        return true;
    }
    m_rain_shadows.swap(replacement);
    m_deferred.set_rain_shadow_pass(m_rain_shadows.render_pass());
    m_targets.bind_rain_shadow(m_deferred, m_rain_shadows);
    m_targets.prepare_combined_lighting(m_window.frame(), m_deferred, m_shader_resources, m_window.device_proc(), m_sun_shadows, m_rain_shadows);
    Msg("[renderer-vulkan] rain shadow resolution=%u", m_rain_shadows.size());
    error.clear();
    return true;
}

bool VulkanGameDevice::needs_model_shadow_casters() const
{
    // VSM and ray queries also consume the off-camera model list.
    return sun_shadow_draws_enabled(Core.Params) ||
        effective_local_shadow_budget(g_point_shadow_budget) > 0 ||
        effective_local_shadow_budget(g_spot_shadow_budget) > 0 ||
        m_vsm_frames.count() ||
        m_ray_queries ||
        wet_surface_rain_density() > 1e-4f;
}

void VulkanGameDevice::queue_model(GpuModel& model, IKinematics* skeleton, const float (&mvp)[16], bool hud, float sort_distance, const void* instance, float lod,
    const Fmatrix* world, const float* hemi_faces, bool shadow_only, const Fsphere* shadow_bounds, float opacity, bool casts_shadow, bool first_person_geometry)
{
    ModelDraw draw;
    draw.model = &model;
    if (shadow_bounds &&
        std::isfinite(shadow_bounds->P.x) &&
        std::isfinite(shadow_bounds->P.y) &&
        std::isfinite(shadow_bounds->P.z) &&
        std::isfinite(shadow_bounds->R) &&
        shadow_bounds->R > 0.f)
    {
        draw.shadow_sphere = { shadow_bounds->P.x, shadow_bounds->P.y, shadow_bounds->P.z, shadow_bounds->R };
        draw.has_shadow_sphere = true;
    }
    draw.instance = instance;
    draw.skeleton = skeleton;
    std::copy_n(mvp, 16, draw.mvp.data());
    if (!hud && m_temporal_jitter_active)
        apply_temporal_jitter(draw.mvp.data(), m_temporal_jitter_ndc);
    const Fmatrix& rotation = world ? *world : Fidentity;
    std::memcpy(draw.world.data(), &rotation, sizeof(rotation));
    if (!hud && !shadow_only)
        draw.has_previous_mvp = m_object_motion
                                    .stage({ ObjectMotionHistory::Kind::Model, instance, &model, 0 }, draw.mvp, draw.previous_mvp, &draw.world, &draw.moved);
    draw.normal_rows = { rotation.i.x, rotation.j.x, rotation.k.x, -1.f, rotation.i.y, rotation.j.y, rotation.k.y, 0.f, rotation.i.z, rotation.j.z,
        rotation.k.z, 0.f };
    if (hemi_faces &&
        std::all_of(hemi_faces, hemi_faces + 6,
            [](float value)
            {
                return std::isfinite(value);
            }))
    {
        draw.normal_rows[3] = std::clamp(hemi_faces[VULKAN_SHADER_HEMI_FACE_ORDER[0]], 0.f, 1.f);
        draw.normal_rows[7] = std::clamp(hemi_faces[VULKAN_SHADER_HEMI_FACE_ORDER[1]], 0.f, 1.f);
        draw.normal_rows[11] = std::clamp(hemi_faces[VULKAN_SHADER_HEMI_FACE_ORDER[2]], 0.f, 1.f);
        for (unsigned face = 0; face < 3; ++face)
            draw.hemi_negative[face] = std::clamp(hemi_faces[VULKAN_SHADER_HEMI_FACE_ORDER[face + 3]], 0.f, 1.f);
    }
    draw.sort_distance = std::isfinite(sort_distance) ? std::max(sort_distance, 0.f) : 0.f;
    draw.lod = lod;
    draw.opacity = std::clamp(opacity, 0.f, 1.f);
    draw.hud = hud;
    draw.first_person_geometry = hud && first_person_geometry;
    if (!shadow_only)
        m_model_draws.push_back(draw);
    if (!hud && casts_shadow)
    {
        const auto range = m_shadow_draw_lookup.equal_range(draw.model);
        for (auto it = range.first; it != range.second; ++it)
        {
            const auto& other = m_shadow_model_draws[it->second];
            if (other.skeleton == draw.skeleton && other.world == draw.world)
                return;
        }
        m_shadow_draw_lookup.emplace(draw.model, m_shadow_model_draws.size());
        m_shadow_model_draws.push_back(draw);
    }
}

void VulkanGameDevice::queue_particle(IRenderVisual* visual, const float (&mvp)[16], const Fvector& right, const Fvector& up, bool hud, float distance)
{
    ParticleDraw draw;
    draw.visual = visual;
    std::copy_n(mvp, 16, draw.mvp.data());
    if (!hud && m_temporal_jitter_active)
        apply_temporal_jitter(draw.mvp.data(), m_temporal_jitter_ndc);
    draw.right = right;
    draw.up = up;
    draw.hud = hud;
    draw.sort_distance = std::isfinite(distance) ? std::max(distance, 0.f) : 0.f;
    m_particle_draws.push_back(draw);
}

void VulkanGameDevice::discard_model_draws(const void* instance)
{
    m_object_motion.forget_instance(instance);
    m_particle_draws.erase(std::remove_if(m_particle_draws.begin(), m_particle_draws.end(),
                              [instance](const ParticleDraw& draw)
                              {
                                  return draw.visual == instance;
                              }),
        m_particle_draws.end());
    m_model_draws.erase(std::remove_if(m_model_draws.begin(), m_model_draws.end(),
                           [instance](const ModelDraw& draw)
                           {
                               return draw.instance == instance;
                           }),
        m_model_draws.end());
    m_shadow_model_draws.erase(std::remove_if(m_shadow_model_draws.begin(), m_shadow_model_draws.end(),
                                  [instance](const ModelDraw& draw)
                                  {
                                      return draw.instance == instance;
                                  }),
        m_shadow_model_draws.end());
    m_shadow_caster_bounds.clear();
    m_shadow_draw_lookup.clear();
    for (size_t i = 0; i < m_shadow_model_draws.size(); ++i)
        m_shadow_draw_lookup.emplace(m_shadow_model_draws[i].model, i);
    const size_t previous_level_count = m_level_draws.size();
    m_level_draws.erase(std::remove_if(m_level_draws.begin(), m_level_draws.end(),
                           [instance](const LevelDraw& draw)
                           {
                               return draw.instance == instance;
                           }),
        m_level_draws.end());
    if (m_level_draws.size() == previous_level_count)
        return;
    // Erasure shifts vector indices. Rebuild before another submission can
    // consult the deduplication table in this same frame.
    m_level_draw_lookup.clear();
    for (size_t index = 0; index < m_level_draws.size(); ++index)
        m_level_draw_lookup.emplace(m_level_draws[index].index, index);
}

void VulkanGameDevice::queue_level_visual(uint32_t index, const float (&mvp)[16], bool hud, float sort_distance, const void* instance, float lod,
    const Fmatrix* world, const std::array<float, 4>* portal_opening)
{
    constexpr std::array<float, 4> full_screen{ -1.f, -1.f, 1.f, 1.f };
    if (portal_opening && *portal_opening == full_screen)
        portal_opening = nullptr;
    std::array<float, 16> render_mvp{};
    std::copy_n(mvp, 16, render_mvp.begin());
    if (!hud && m_temporal_jitter_active)
        apply_temporal_jitter(render_mvp.data(), m_temporal_jitter_ndc);
    const auto existing = m_level_draw_lookup.equal_range(index);
    for (auto it = existing.first; it != existing.second; ++it)
    {
        LevelDraw& draw = m_level_draws[it->second];
        if (draw.hud == hud && draw.instance == instance && draw.mvp == render_mvp)
        {
            // An unrestricted submission of the same root needs all of it.
            if (!portal_opening)
                draw.portal_opening.reset();
            else if (draw.portal_opening)
            {
                auto& current = *draw.portal_opening;
                current = { std::min(current[0], (*portal_opening)[0]), std::min(current[1], (*portal_opening)[1]), std::max(current[2], (*portal_opening)[2]),
                    std::max(current[3], (*portal_opening)[3]) };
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
        if (world)
            std::memcpy(world_matrix.data(), world, sizeof(world_matrix));
        draw.has_previous_mvp =
            m_object_motion.stage({ ObjectMotionHistory::Kind::LevelVisual, instance, nullptr, index }, draw.mvp, draw.previous_mvp, &world_matrix, &draw.moved);
    }
    draw.sort_distance = std::isfinite(sort_distance) ? std::max(sort_distance, 0.f) : 0.f;
    draw.lod = lod;
    draw.hud = hud;
    m_level_draws.push_back(draw);
    m_level_draw_lookup.emplace(index, m_level_draws.size() - 1);
}

void VulkanGameDevice::reset_temporal_sampling()
{
    m_temporal.reset_history();
    m_fsr3_upscaler.reset_history();
    m_temporal_sample_index = 0;
    m_history.publish(HistorySource::Taa, 0);
    m_history.publish(HistorySource::Fsr, 0);
}

void VulkanGameDevice::begin_frame()
{
    m_shadow_caster_bounds.clear();
    if (m_frame_buffer_pool.initialized())
        m_frame_buffer_pool.tick();
    m_object_motion.begin_frame();
    const VkExtent2D extent = m_window.frame().extent();
    float jitter_x = 0.f, jitter_y = 0.f;
    const bool fsr3_selected = effective_spatial_upscaler() == 3 &&
        extent.width &&
        extent.height &&
        m_fsr3_upscaler.matches_render_extent(extent) &&
        m_fsr3_upscaler.jitter_offset(m_temporal_jitter_uses_fsr ? m_temporal_sample_index : 0u, jitter_x, jitter_y) &&
        std::isfinite(jitter_x) &&
        std::isfinite(jitter_y);
    if (m_temporal_jitter_uses_fsr != fsr3_selected)
    {
        reset_temporal_sampling();
        m_temporal_jitter_uses_fsr = fsr3_selected;
    }
    m_temporal_jitter_active =
        fsr3_selected || ((effective_antialiasing() == 2 || effective_spatial_upscaler() == 2 || effective_spatial_upscaler() == 3) && m_temporal.ready());
    m_temporal_jitter_ndc = {};
    if (fsr3_selected)
    {
        m_temporal_jitter_ndc = { 2.f * jitter_x / float(extent.width), -2.f * jitter_y / float(extent.height) };
        m_fsr3_upscaler.set_jitter(jitter_x, jitter_y);
    }
    else if (m_temporal_jitter_active)
        m_temporal_jitter_ndc = temporal_jitter_ndc(m_temporal_sample_index, m_window.frame().extent());
    m_temporal.set_jitter(m_temporal_jitter_ndc[0] * .5f, -m_temporal_jitter_ndc[1] * .5f);
    discard_scene_draws();
    m_light_snapshots.clear();
    m_ui.reset_frame();
    m_weather_set = VK_NULL_HANDLE;
}

VkDescriptorSet VulkanGameDevice::glow_texture(const xr_string& name)
{
    if (name.empty())
        return VK_NULL_HANDLE;
    const auto found = m_glow_textures.find(name);
    if (found != m_glow_textures.end())
        return found->second;
    VkDescriptorSet set = VK_NULL_HANDLE;
    xr_string error;
    if (!m_textures.ui(name, m_ui_pass, set, error))
    {
        Msg("! [renderer-vulkan] glow texture '%s': %s", name.c_str(), error.c_str());
        return VK_NULL_HANDLE;
    }
    m_glow_textures.emplace(name, set);
    return set;
}

void VulkanGameDevice::release_trail_texture()
{
    if (m_trail_texture)
        m_textures.release_environment(m_trail_texture);
    m_trail_texture = VK_NULL_HANDLE;
}

VkImageView VulkanGameDevice::light_projection(const xr_string& name)
{
    if (m_failed_light_projections.count(name))
        return light_projection("");
    auto found = m_light_projections.find(name);
    if (found != m_light_projections.end())
        return found->second;
    VkImageView view{};
    xr_string error;
    if (!m_textures.projection_texture(name, view, error))
    {
        Msg("! [renderer-vulkan] spot texture '%s': %s", name.c_str(), error.c_str());
        m_failed_light_projections.insert(name);
        return light_projection("");
    }
    m_light_projections.emplace(name, view);
    return view;
}

void VulkanGameDevice::release_level_glows()
{
    for (const auto& entry : m_light_projections)
        if (!entry.first.empty() && entry.second)
            m_textures.release_environment(entry.second);
    m_local_shadows.invalidate_cache();
    m_local_shadow_slot_lights.fill(0);
    release_forward_scratch();
    m_light_projections.clear();
    m_indirect_projections.clear();
    m_failed_light_projections.clear();
    m_local_projection_views.clear();
    m_local_bound_projections.clear();

    if (m_glow_textures.empty())
        return;
    R_ASSERT2(wait_idle(), "Vulkan glow descriptors require idle GPU frames");
    for (const auto& [name, set] : m_glow_textures)
        m_textures.release_ui(set, m_ui_pass);
    m_glow_textures.clear();
}

void VulkanGameDevice::retire_weather(VkDescriptorSet set, const WeatherTextures& textures)
{
    // The device outlives retired actions. The originating environment may
    // already be gone when the last frame referencing this pair finishes.
    textures.retire(m_retired, set,
        [this](VkDescriptorSet old, const auto& views)
        {
            m_deferred.release_gbuffer(old);
            for (auto view : views)
                m_textures.release_environment(view);
        });
}

void VulkanGameDevice::queue_weather(VkDescriptorSet set, const WeatherLighting& lighting, const float (&fog_color)[3], float fog_near, float fog_far)
{
    m_weather_set = set;
    m_weather_lighting = lighting;
    std::copy_n(fog_color, 3, m_forward_lighting.fog_color_start);
    m_forward_lighting.fog_color_start[3] = fog_near;
    m_forward_lighting.fog_end_camera[0] = fog_far;
}

void VulkanGameDevice::queue_rain(VulkanRainRender& rain)
{
    m_rain_draws.push_back(&rain);
}

void VulkanGameDevice::queue_thunderbolt(VulkanThunderboltRender& bolt)
{
    m_thunderbolt_draws.push_back(&bolt);
}

void VulkanGameDevice::discard_rain(const VulkanRainRender* rain)
{
    m_rain_draws.erase(std::remove(m_rain_draws.begin(), m_rain_draws.end(), rain), m_rain_draws.end());
}

void VulkanGameDevice::discard_thunderbolt(const VulkanThunderboltRender* bolt)
{
    m_thunderbolt_draws.erase(std::remove(m_thunderbolt_draws.begin(), m_thunderbolt_draws.end(), bolt), m_thunderbolt_draws.end());
}

bool VulkanGameDevice::take_screenshot(xr_vector<uint8_t>& pixels, VkExtent2D& extent, VkFormat& format)
{
    if (!m_screenshot_ready)
        return false;
    m_screenshot_ready = false;
    extent = m_screenshot_extent;
    format = m_window.frame().format();
    pixels.resize(size_t(extent.width) * extent.height * 4);
    xr_string error;
    if (!m_screenshot_buffer.read(0, pixels.data(), pixels.size(), error))
    {
        Msg("! [renderer-vulkan] screenshot: %s", error.c_str());
        return false;
    }
    return true;
}

void VulkanGameDevice::discard_scene_draws()
{
    m_model_draws.clear();
    m_shadow_model_draws.clear();
    m_shadow_draw_lookup.clear();
    m_particle_draws.clear();
    m_rain_draws.clear();
    m_thunderbolt_draws.clear();
    m_level_draws.clear();
    m_level_draw_lookup.clear();
    m_current_level = nullptr;
}

bool VulkanGameDevice::validate_frame_recording(void* user, xr_string& error)
{
    const auto& owner = *static_cast<VulkanGameDevice*>(user);
    if (!owner.m_level_recorded)
        error = owner.m_level_error.empty() ? "Vulkan level visual recording failed" : owner.m_level_error;
    else if (!owner.m_models_recorded)
        error = owner.m_model_error.empty() ? "Vulkan model/shadow recording failed" : owner.m_model_error;
    else if (!owner.m_local_lights_recorded)
        error = owner.m_model_error.empty() ? "Vulkan local light recording failed" : owner.m_model_error;
    else if (!owner.m_ui_recorded)
        error = owner.m_ui_error.empty() ? "Vulkan UI recording failed" : owner.m_ui_error;
    else
        return true;
    return false;
}

bool VulkanGameDevice::render(const GpuLevel& level, const float (&mvp)[16], const DeferredLight& light, FrameStatus& status, xr_string& error,
    bool render_world, bool clear_target, const DeferredEnvironment* environment)
{
    m_window.frame().set_checkpoint_frame(Device.dwFrame);
    if (!m_textures.publish_visible_mips(
            m_window.frame(), m_deferred,
            [this](VkImageView previous, VkImageView next)
            {
                for (auto& pages : m_level_bindless_storage)
                    for (auto& page : pages)
                        if (page->textures.set() && !page->textures.replace_view(previous, next))
                        {
                            page->textures.destroy();
                            page->texture_slots.clear();
                            page->uploaded_records.clear();
                        }
            },
            error))
        return false;
    // A prior frame can abort before its visibility output is consumed.
    for (auto& selection : m_visibility_selection)
        selection.reset();
    float render_mvp[16];
    std::copy_n(mvp, 16, render_mvp);
    if (render_world && m_temporal_jitter_active)
        apply_temporal_jitter(render_mvp, m_temporal_jitter_ndc);
    m_ui_recorded = true;
    m_models_recorded = true;
    m_local_lights_recorded = true;
    m_level_recorded = true;
    m_level_error.clear();
    m_current_level = &level;
    std::copy_n(render_mvp, 16, m_scene_mvp.begin());
    m_ui_error.clear();
    m_model_error.clear();
    if (!update_rain_shadow_resolution(error))
        return false;
    if (!refresh_color_maps(error))
        return false;
    auto frame_postprocess = m_postprocess_params;
    const bool native_ui = m_window.frame().presentation_render_pass() != VK_NULL_HANDLE;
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
        for (auto& pass : m_display_grade_passes)
            pass->set_constants(display);
    }
    // Resolve the saved console value each frame. Menus and loading screens
    // bypass AA, and changing AA needs neither vid_restart nor a new pipeline.
    const bool fsr3_active =
        render_world && m_temporal_jitter_uses_fsr && effective_spatial_upscaler() == 3 && m_fsr3_upscaler.matches_render_extent(m_window.frame().extent());
    m_fsr3_upscaler.set_active(fsr3_active);
    m_temporal.set_active(render_world && m_temporal_jitter_active && !fsr3_active);
    frame_postprocess.color_map[3] =
        render_world && !m_temporal_jitter_active && (effective_antialiasing() != 0 || effective_spatial_upscaler() == 2 || effective_spatial_upscaler() == 3) ?
        1.f :
        0.f;
    const VkExtent2D scene_size = m_window.frame().extent();
    const VkExtent2D output_size = m_window.frame().presentation_extent();
    const bool spatial_fallback = effective_spatial_upscaler() == 3 && !fsr3_active;
    if (render_world &&
        (effective_spatial_upscaler() == 1 || spatial_fallback) &&
        !(m_temporal_upscale && m_temporal.active()) &&
        (scene_size.width < output_size.width || scene_size.height < output_size.height))
        frame_postprocess.color_map[3] += 2.f;
    if (render_world && m_motion.ready())
        frame_postprocess.color_map[3] += 0.5f * std::clamp(g_motion_blur_strength, 0.f, 1.f);
    const float bloom_delta = std::isfinite(Device.fTimeDelta) ? std::clamp(Device.fTimeDelta, 0.f, 1.f) : 0.f;
    const float legacy_bloom_target = std::clamp(g_legacy_bloom_speed * bloom_delta, 0.f, 4.f);
    m_legacy_bloom_factor = 0.9f * m_legacy_bloom_factor + 0.1f * legacy_bloom_target;
    frame_postprocess.bloom[0] = render_world ? g_bloom_intensity * m_legacy_bloom_factor : 0.f;
    // The legacy RGB-sum cutoff is relative to its stock value in the HDR bloom prefilter.
    frame_postprocess.bloom[1] = std::clamp(g_bloom_threshold + (g_legacy_bloom_threshold - DEFAULT_LEGACY_BLOOM_THRESHOLD), 0.f, 4.f);
    frame_postprocess.bloom[2] = g_bloom_mip;
    frame_postprocess.bloom[3] = g_bloom_fast ? -g_bloom_knee : g_bloom_knee;
    DofFrame dof_frame;
    const bool dof_active = render_world && g_dof_strength > 0.f && (!g_dof_kernel.specified || g_dof_kernel.value > 0.f);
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
        Fvector3 gameplay_dof{ 0.f, 0.f, 0.f };
        const bool override_focus = g_pGamePersistent && g_pGamePersistent->GetDofOverride(gameplay_dof);
        dof_frame = resolve_dof(g_dof_focus, override_focus, gameplay_dof.x, gameplay_dof.y, gameplay_dof.z, g_dof_kernel.specified, g_dof_kernel.value,
            g_dof_sky.specified, g_dof_sky.value, project_distance);
        frame_postprocess.tint[3] = dof_frame.focus;
    }
    frame_postprocess.add[3] = dof_active ? g_dof_strength : 0.f;
    m_sun_shafts_active = false;
    PostProcessConstants shafts{};
    shafts.tint[2] = 0.f;
    constexpr float minimum_sun_shafts_intensity = 0.0001f;
    const float environment_sun_shafts_intensity =
        g_pGamePersistent ? std::clamp(g_pGamePersistent->Environment().CurrentEnv.m_fSunShaftsIntensity, 0.f, 1.f) : 0.f;
    const float sun_shaft_intensity = std::clamp(effective_sun_shafts_strength(), 0.f, 1.f) * environment_sun_shafts_intensity;
    m_weather_lighting.shaft_intensity = 0.f;
    m_weather_lighting.shaft_samples = 0;
    const uint32_t shaft_quality = std::min<uint32_t>(g_quality_preset, std::size(PRESET_SUN_SHAFT_SAMPLES) - 1);
    const uint32_t shaft_samples = sun_shaft_samples_override() ? sun_shaft_samples_override() : PRESET_SUN_SHAFT_SAMPLES[shaft_quality];
    const bool shafts_enabled = render_world && sun_shaft_intensity >= minimum_sun_shafts_intensity && std::max({ light.color[0], light.color[1], light.color[2] }) > 0.001f;
    if (shafts_enabled && m_weather_set && !m_targets.depth_only() && sun_shadow_draws_enabled(Core.Params))
    {
        // Deferred lighting can integrate visibility along the actual camera ray.
        m_weather_lighting.shaft_intensity = sun_shaft_intensity;
        m_weather_lighting.shaft_samples = shaft_samples;
    }
    else if (shafts_enabled)
    {
        Fvector sun_direction;
        sun_direction.set(-light.direction_ambient[0], -light.direction_ambient[1], -light.direction_ambient[2]);
        sun_direction.normalize_safe();
        Fvector sun_point;
        sun_point.mad(Device.vCameraPosition, sun_direction, 100.f);
        Fmatrix projection;
        std::memcpy(&projection, render_mvp, sizeof(projection));
        const float clip_w = sun_point.x * projection._14 + sun_point.y * projection._24 + sun_point.z * projection._34 + projection._44;
        if (clip_w > 0.001f)
        {
            Fvector4 projected;
            projection.transform(projected, sun_point);
            shafts.tint[0] = 0.5f * (projected.x + 1.f);
            shafts.tint[1] = 0.5f * (1.f - projected.y);
            shafts.tint[2] = sun_shaft_intensity;
            shafts.effect[0] = static_cast<float>(shaft_samples);
            for (int channel = 0; channel < 3; ++channel)
                shafts.add[channel] = std::clamp(light.color[channel], 0.f, 2.f);
            m_sun_shafts_active = shafts.tint[0] >= -.5f && shafts.tint[0] <= 1.5f && shafts.tint[1] >= -.5f && shafts.tint[1] <= 1.5f;
            for (auto& pass : m_sun_shaft_passes)
                pass->set_constants(shafts);
        }
    }
    const bool temporal_exposure = m_exposure.ready() && render_world && g_tonemap_enabled && g_tonemap_amount > 0.f;
    // Negative values carry the luminance floor for the fallback path.
    frame_postprocess.gray_weights[3] = temporal_exposure ? 1.f : -g_tonemap_low_luminance;
    m_window.frame().set_postprocess_effects(temporal_exposure, frame_postprocess.bloom[0] > 0.f);
    m_window.frame().set_scene_average_fallback(frame_postprocess.grade[3] > 0.f && frame_postprocess.gray_weights[3] <= .5f);
    m_window.frame().set_direct_composite(!m_sun_shafts_active);
    m_exposure.set_parameters(g_tonemap_middlegray, g_tonemap_low_luminance, Device.fTimeDelta, g_tonemap_adaptation_speed, g_tonemap_amount);
    // The final compositor only uses bloom intensity. Its remaining bloom
    // slots carry the gameplay DOF range; the actual bloom passes keep their parameters.
    auto final_postprocess = frame_postprocess;
    std::copy_n(dof_frame.range, 3, final_postprocess.bloom + 1);
    for (auto& pass : m_postprocess_passes)
        pass->set_constants(final_postprocess);
    const bool spatial_fxaa = !m_spatial_fxaa_passes.empty() &&
        effective_spatial_upscaler() == 0 &&
        effective_antialiasing() <= 1 &&
        (final_postprocess.color_map[3] == 1.f || (dof_active && final_postprocess.color_map[3] == 0.f)) &&
        final_postprocess.effect[0] <= 0.f &&
        final_postprocess.effect[1] == 0.f &&
        final_postprocess.effect[2] == 0.f &&
        (final_postprocess.grade[3] <= 0.f || final_postprocess.gray_weights[3] > .5f);
    const bool spatial_grade = spatial_fxaa &&
        m_window.frame().spatial_fxaa_has_float_color() &&
        !m_window.frame().hdr10_active() &&
        final_postprocess.noise[0] <= 0.f &&
        final_postprocess.color_map[0] <= 0.f;
    m_window.frame().set_spatial_fxaa(spatial_fxaa ? record_spatial_fxaa : nullptr, this, spatial_grade);
    if (spatial_fxaa)
    {
        // Spatial filtering precedes the output-resolution noise and color maps.
        // Reuse their push constant slots for the sun and the display pixel size.
        auto scene = final_postprocess;
        scene.color_map[0] = spatial_grade ? 1.f : 0.f;
        scene.color_map[1] = 1.f / output_size.width;
        scene.color_map[2] = 1.f / output_size.height;
        std::copy_n(shafts.tint, 3, scene.effect);
        if (!m_sun_shafts_active)
            scene.effect[2] = 0.f;
        std::copy_n(shafts.add, 3, scene.noise);
        scene.noise[3] = shafts.effect[0];
        for (auto& pass : m_spatial_fxaa_passes)
            pass->set_constants(scene);
        if (!spatial_grade)
        {
            auto filtered = final_postprocess;
            filtered.color_map[3] = 0.f;
            // The compositor reads the shaft intensity from alpha.
            filtered.add[3] = m_sun_shafts_active ? -1.f : 0.f;
            std::copy_n(shafts.add, 3, filtered.bloom + 1);
            for (auto& pass : m_spatial_fxaa_composite_passes)
                pass->set_constants(filtered);
        }
    }
    for (auto& pair : m_temporal_upscale_passes)
        for (auto& pass : pair)
            pass->set_constants(final_postprocess);
    for (auto& pass : m_fsr3_upscale_passes)
        pass->set_constants(final_postprocess);
    for (auto& pass : m_bloom_bright_passes)
        pass->set_constants(frame_postprocess);
    for (auto& image_passes : m_bloom_upsample_passes)
        for (auto& pass : image_passes)
            pass->set_constants(frame_postprocess);
    std::copy_n(light.direction_ambient, 3, m_weather_lighting.sun_direction);
    std::copy_n(light.color, 3, m_weather_lighting.sun_color_blend);
    m_last_ui_draw_calls = m_ui.draw_calls();
    m_last_ui_triangles = m_ui.triangles();
    if (vulkan_detailed_diagnostics() && Device.dwPrecacheFrame && (Device.dwPrecacheFrame == Device.dwPrecacheTotal || Device.dwPrecacheFrame % 10 == 0))
        Msg("[renderer-vulkan] frame.begin precache=%u world=%d clear=%d water=%d ui-draws=%u level-draws=%zu "
            "model-draws=%zu particles=%zu ambient=%.3f sun=(%.3f,%.3f,%.3f)",
            Device.dwPrecacheFrame, render_world ? 1 : 0, clear_target ? 1 : 0, level.has_water() ? 1 : 0, m_last_ui_draw_calls, m_level_draws.size(),
            m_model_draws.size(), m_particle_draws.size(), light.direction_ambient[3], light.color[0], light.color[1], light.color[2]);
    m_screenshot_ready = false;
    if (m_screenshot_requested && m_readback_enabled)
    {
        m_screenshot_extent = m_window.frame().presentation_extent();
        const VkDeviceSize bytes = VkDeviceSize(m_screenshot_extent.width) * m_screenshot_extent.height * 4;
        if (m_screenshot_buffer.size() < bytes)
        {
            if (!wait_idle() ||
                !m_screenshot_buffer.initialize(m_window.device(), bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, m_window.physical().memory, m_buffer_upload.buffer, error))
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
            const Fmatrix& matrix = Device.mFullTransform;
            float plane[4]{ -(matrix._14 + matrix._13), -(matrix._24 + matrix._23), -(matrix._34 + matrix._33), -(matrix._44 + matrix._43) };
            const float normal_length = std::sqrt(plane[0] * plane[0] + plane[1] * plane[1] + plane[2] * plane[2]);
            if (std::isfinite(normal_length) && normal_length > 1e-6f)
            {
                const float inverse_range = 1.f / (fog_far - fog_near);
                const float plane_scale = -1.f / normal_length;
                for (float& coefficient : plane)
                    coefficient *= plane_scale;
                sun_uniform.fog_plane[0] = -plane[0] * inverse_range;
                sun_uniform.fog_plane[1] = -plane[1] * inverse_range;
                sun_uniform.fog_plane[2] = -plane[2] * inverse_range;
                sun_uniform.fog_plane[3] = 1.f - (plane[3] - fog_near) * inverse_range;
                for (unsigned channel = 0; channel < 3; ++channel)
                    sun_uniform.fog_color[channel] = std::isfinite(environment->fog_color[channel]) ? environment->fog_color[channel] : 0.f;
            }
        }
    }
    std::copy_n(sun_uniform.fog_plane, 4, m_forward_lighting.fog_plane);
    std::copy_n(sun_uniform.fog_color, 3, m_forward_lighting.fog_color_start);
    TreeWindParameters tree_wind{};
    if (g_pGamePersistent)
    {
        const auto& env = g_pGamePersistent->Environment().CurrentEnv;
        constexpr float inverse_turn = 1.f / 6.283185307179586f;
        if (std::isfinite(env.m_fTreeRotation) &&
            std::abs(env.m_fTreeRotation) > 1e-5f &&
            std::isfinite(env.m_fTreeAmplitude) &&
            std::isfinite(env.m_fTreeSpeed) &&
            std::isfinite(env.m_fTreeWave.x) &&
            std::isfinite(env.m_fTreeWave.y) &&
            std::isfinite(env.m_fTreeWave.z) &&
            std::isfinite(Device.fTimeGlobal))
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
    m_deferred.set_tree_wind(tree_wind);
    m_current_tree_wind = tree_wind;
    if (!m_detail_wind_animation.configured && pSettings && pSettings->section_exist("details"))
    {
        const auto load = [](pcstr prefix, DetailWindSettings& settings)
        {
            const auto value = [prefix](pcstr suffix)
            {
                const xr_string key = xr_string(prefix) + suffix;
                return pSettings->line_exist("details", key.c_str()) ? pSettings->r_float("details", key.c_str()) : 0.f;
            };
            settings.rotation[0] = value("rot1");
            settings.rotation[1] = value("rot2");
            settings.amplitude[0] = value("amp1");
            settings.amplitude[1] = value("amp2");
            settings.speed = value("speed");
        };
        load("swing_normal_", m_detail_wind_animation.normal);
        load("swing_fast_", m_detail_wind_animation.fast);
        m_detail_wind_animation.configured = true;
    }
    m_current_detail_wind = m_detail_wind_animation.advance(Device.fTimeGlobal, g_pGamePersistent ? g_pGamePersistent->Environment().wind_strength_factor : 0.f);
    m_deferred.set_detail_wind(m_current_detail_wind);
    const uint32_t probe_offset = Device.dwFrame % PASS_BEGIN_PROBE_INTERVAL;
#ifdef XRAY_VK_GBUFFER_MATERIAL_PROBE
    const bool native_extent = scene_size.width == output_size.width && scene_size.height == output_size.height;
    const auto probe_mode = render_world && native_extent && probe_offset < 3 ?
        (probe_offset == 1 ? PassBeginProbeMode::GBufferSimpleMaterials : PassBeginProbeMode::Reference) :
        PassBeginProbeMode::Off;
#else
    const auto probe_mode = PASS_BEGIN_PROBE_ENABLED && render_world && probe_offset < 3 ? pass_begin_probe_mode(Device.dwFrame) : PassBeginProbeMode::Off;
#endif
    sun_uniform.options[3] = render_world && probe_mode != PassBeginProbeMode::LightingNoAo ? effective_ao_strength() : 0.f;
    const uint32_t ao_quality = std::min<uint32_t>(g_quality_preset, static_cast<uint32_t>(std::size(PRESET_AO_DIRECTIONS) - 1));
    sun_uniform.ao_settings[0] = static_cast<float>(ao_directions_override() ? ao_directions_override() : PRESET_AO_DIRECTIONS[ao_quality]);
    sun_uniform.ao_settings[1] = static_cast<float>(g_ao_mode);
    sun_uniform.ao_settings[2] = static_cast<float>(g_sun_quality) - 1.f;
    if (sun_uniform.options[3] > 0.f)
    {
        const auto ao_scene_extent = m_window.frame().extent();
        const float scale_x = float(ao_scene_extent.width) / std::max(1u, output_size.width);
        const float scale_y = float(ao_scene_extent.height) / std::max(1u, output_size.height);
        sun_uniform.ao_tap_offsets = ambient_occlusion_taps(scale_x, scale_y);
    }
    if (render_world && Core.Params)
    {
        // The old argument remains accepted for existing custom launchers.
        pcstr mode = strstr(Core.Params, "-vk-light-debug=");
        if (mode)
        {
            pcstr value = mode + sizeof("-vk-light-debug=") - 1;
            char* end = nullptr;
            const long parsed = std::strtol(value, &end, 10);
            if (end != value && parsed >= 1 && parsed <= 9 && (*end == '\0' || std::isspace(static_cast<unsigned char>(*end))))
                sun_uniform.options[1] = static_cast<float>(parsed);
        }
        else if (strstr(Core.Params, "-vk-light-diagnostic"))
            sun_uniform.options[1] = 1.f;
    }
    for (int channel = 0; channel < 3; ++channel)
    {
        const auto valid = [](float value)
        {
            return std::isfinite(value) ? std::max(value, 0.f) : 0.f;
        };
        const float ambient = environment ? valid(environment->ambient_color[channel]) : valid(light.direction_ambient[3]);
        // R2 passes twice the weather ambient to hmodel.
        sun_uniform.ambient_color[channel] = std::max(ambient * 2.f * g_ambient_scale, .001f);
        sun_uniform.hemi_color[channel] = environment ? valid(environment->hemi_color[channel]) : valid(light.grade[3]);
        sun_uniform.hemi_color[channel] *= g_hemisphere_scale;
    }
    m_deferred.set_light_panels(sun_uniform.options[1] == 1.f || sun_uniform.options[1] == 6.f);
    if (sun_uniform.options[1] > .5f && (Device.dwFrame < 3 || Device.dwFrame % 300 == 0))
        Msg("[renderer-vulkan] lighting.diagnostic frame=%u mode=%u "
            "panels=1:base,sun,baked,albedo;6:env,hemi-one,sun-one,both;7:old-flat "
            "shadow-size=%u bias=%.4f "
            "forward=single-base-only quad=opaque-only",
            Device.dwFrame, unsigned(sun_uniform.options[1]), m_sun_shadows.size(), sun_uniform.options[0]);
    if (render_world && vulkan_diagnostic_sample(Device.dwFrame))
        Msg("[renderer-vulkan] lighting.rgb frame=%u ambient=(%.4f,%.4f,%.4f) hemi=(%.4f,%.4f,%.4f) "
            "sun=(%.4f,%.4f,%.4f) combine=%s diagnostic=%.0f",
            Device.dwFrame, sun_uniform.ambient_color[0], sun_uniform.ambient_color[1], sun_uniform.ambient_color[2], sun_uniform.hemi_color[0],
            sun_uniform.hemi_color[1], sun_uniform.hemi_color[2], light.color[0], light.color[1], light.color[2], m_weather_set ? "weather" : "plain",
            sun_uniform.options[1]);
    m_waves.update(g_water_waves_enabled && render_world && m_current_level && !m_current_level->water_surface().empty(), Device.vCameraPosition.x,
        Device.vCameraPosition.z, Device.fTimeDelta, Device.Paused(), m_current_level ? &m_current_level->water_surface() : nullptr);
    m_waves.pack(m_water_targets.m_wave_upload, Device.vCameraPosition.y);
    if (render_world && vulkan_diagnostic_sample(Device.dwFrame))
        Msg("[renderer-vulkan] water.waves enabled=%u active=%u layers=%u", g_water_waves_enabled, unsigned(m_waves.enabled()),
            unsigned(m_water_targets.m_wave_upload.count));
    m_deferred.set_particle_projection(Device.mProject._33, g_soft_particles ? Device.mProject._43 : 0.f);
    WaterSceneUniform water_uniform{};
    m_forward_visibility_view = m_forward_indirect_view = VK_NULL_HANDLE;
    bool vsm_ready = false;
    {
        Fmatrix camera, inverse, sun_view, sun_projection, sun_vp;
        std::memcpy(&camera, render_mvp, sizeof(camera));
        inverse.invert_44(camera);
        std::memcpy(sun_uniform.inverse_view_projection, &inverse, sizeof(inverse));
        std::memcpy(water_uniform.inverse_view_projection, &inverse, sizeof(inverse));
        std::memcpy(m_forward_lighting.inverse_view_projection, &inverse, sizeof(inverse));
        std::copy_n(sun_uniform.fog_plane, 4, water_uniform.fog_plane);
        std::copy_n(sun_uniform.fog_color, 3, water_uniform.fog_color);
        if (!(m_weather_lighting.shared_textures & WeatherLighting::SharedEnvironment))
            water_uniform.environment_blend = std::clamp(m_weather_lighting.sun_color_blend[3], 0.f, 1.f);
        m_forward_lighting.fog_end_camera[1] = Device.vCameraPosition.x;
        m_forward_lighting.fog_end_camera[2] = Device.vCameraPosition.y;
        m_forward_lighting.fog_end_camera[3] = Device.vCameraPosition.z;
        water_uniform.camera_position[0] = Device.vCameraPosition.x;
        water_uniform.camera_position[1] = Device.vCameraPosition.y;
        water_uniform.camera_position[2] = Device.vCameraPosition.z;
        water_uniform.camera_position[3] = 1.f;
        Fvector direction;
        direction.set(light.direction_ambient[0], light.direction_ambient[1], light.direction_ambient[2]);
        if (direction.square_magnitude() < 0.0001f)
            direction.set(0.f, -1.f, 0.f);
        direction.normalize_safe();
        const auto raster = m_sun_grid.raster_direction({ direction.x, direction.y, direction.z }, m_sun_shadows.size());
        direction.set(raster[0], raster[1], raster[2]);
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
        if (render_world && m_vsm_frames.count())
        {
            const float light_direction[3]{ direction.x, direction.y, direction.z };
            float stable_direction[3]{};
            if (!stabilize_vsm_direction(light_direction, stable_direction))
                std::copy_n(light_direction, 3, stable_direction);
            Fvector stable_sun, stable_up, light_origin;
            stable_sun.set(stable_direction[0], stable_direction[1], stable_direction[2]);
            stable_up.set(0.f, 1.f, 0.f);
            if (std::abs(stable_sun.y) > .95f)
                stable_up.set(0.f, 0.f, 1.f);
            light_origin.set(0.f, 0.f, 0.f);
            Fmatrix stable_light;
            stable_light.build_camera_dir(light_origin, stable_sun, stable_up);
            float light_matrix[16];
            std::memcpy(light_matrix, &stable_light, sizeof(light_matrix));
            const float camera_world[3]{ Device.vCameraPosition.x, Device.vCameraPosition.y, Device.vCameraPosition.z };
            const float camera_depth = light_matrix[2] * camera_world[0] + light_matrix[6] * camera_world[1] + light_matrix[10] * camera_world[2];
            const float near_depth = std::floor(camera_depth / 64.f) * 64.f - 256.f;
            xr_string vsm_error;
            const auto& atlas = m_vsm_frames.static_atlas;
            const uint32_t axis = atlas.columns();
            vsm_ready = build_vsm_clipmap(sun_uniform.inverse_view_projection, light_matrix, camera_world, axis, axis ? atlas.rows() / axis : 0, 32.f,
                near_depth, near_depth + 512.f, m_vsm_clipmap, vsm_error);
            if (!vsm_ready && Device.dwFrame % 300 == 0)
                Msg("! [renderer-vulkan] VSM clipmap unavailable: %s", vsm_error.c_str());
        }
        const float shadow_span = sun_shadow_span(g_quality_preset);
        sun_projection.build_projection_ortho(shadow_span, shadow_span, SUN_SHADOW_NEAR_PLANE, SUN_SHADOW_FAR_PLANE);
        sun_uniform.options[2] = sun_shadow_draws_enabled(Core.Params) ? .08f : -1.f;
#if defined(XR_PLATFORM_ANDROID)
        if (vulkan_diagnostic_sample(Device.dwFrame))
            Msg("[renderer-vulkan] shadow.range frame=%u preset=%u span=%.1fm texel=%.4fm receiver-bias=%.3fm", Device.dwFrame, g_quality_preset, shadow_span,
                shadow_span / m_sun_shadows.size(), SUN_SHADOW_RECEIVER_OFFSET);
#endif
        sun_vp.mul(sun_projection, sun_view);
        const uint32_t depth_levels = m_sun_shadows.format() == VK_FORMAT_D16_UNORM ? UINT16_MAX : 0u;
        const float shadow_camera[]{ Device.vCameraPosition.x, Device.vCameraPosition.y, Device.vCameraPosition.z };
        m_sun_grid.stabilize(reinterpret_cast<float*>(&sun_vp), m_sun_shadows.size(), depth_levels, shadow_camera);
        std::memcpy(sun_uniform.sun_view_projection, &sun_vp, sizeof(sun_vp));

        // Rain falls vertically. A world-aligned orthographic map plus texel
        // snapping keeps its roof edges stationary as the camera pans.
        const float rain_falloff_near = std::clamp(g_dynamic_wet_surfaces_near, 5.f, 70.f);
        const float rain_falloff_far = std::max(std::clamp(g_dynamic_wet_surfaces_far, 20.f, 100.f), rain_falloff_near + 0.01f);
        constexpr float rain_camera_height = 150.f;
        constexpr float rain_depth = 300.f;
        const float vertical_tangent = std::tan(deg2rad(std::clamp(Device.fFOV, 20.f, 140.f)) * .5f);
        const float horizontal_tangent = vertical_tangent * std::max(Device.fASPECT, .1f);
        const float requested_span = rain_falloff_far * (1.f + vertical_tangent * vertical_tangent + horizontal_tangent * horizontal_tangent);
        const float rain_span = rain_shadow_span(requested_span, rain_falloff_far, m_rain_shadows.size());
        Fvector rain_direction, rain_up, rain_origin;
        rain_direction.set(0.f, -1.f, 0.f);
        rain_up.set(0.f, 0.f, 1.f);
        rain_origin.set(Device.vCameraPosition.x, Device.vCameraPosition.y + rain_camera_height, Device.vCameraPosition.z);
        Fmatrix rain_view, rain_projection, rain_vp;
        rain_view.build_camera_dir(rain_origin, rain_direction, rain_up);
        rain_projection.build_projection_ortho(rain_span, rain_span, .1f, rain_depth);
        rain_vp.mul(rain_projection, rain_view);
        stabilize_shadow_projection(reinterpret_cast<float*>(&rain_vp), m_rain_shadows.size());
        std::memcpy(sun_uniform.rain_view_projection, &rain_vp, sizeof(rain_vp));
        const float rain_texel_scale = rain_vp.i.magnitude() * float(m_rain_shadows.size());
        sun_uniform.rain_receiver_offset = std::max(.035f, 2.5f / std::max(rain_texel_scale, .0001f));
        sun_uniform.rain_params[0] = render_world ? wet_surface_rain_density() : 0.f;
        sun_uniform.rain_params[1] = rain_falloff_near;
        sun_uniform.rain_params[2] = rain_falloff_far;
        sun_uniform.rain_params[3] = std::fmod(std::max(Device.fTimeGlobal, 0.f), 4096.f);
    }
    const bool sun_visible = light.color[0] > 1e-4f || light.color[1] > 1e-4f || light.color[2] > 1e-4f;
    const bool ray_shadows = sun_visible && sun_shadow_draws_enabled(Core.Params) && (g_ray_shadows_enabled || m_window.force_ray_tracing());
    const bool indirect_active = render_world && (g_rtgi_enabled || m_window.force_ray_tracing()) &&
        g_rtgi_strength > 0.f && m_indirect_surfaces && m_indirect_frames.output_view(0);
    const bool ray_active = render_world &&
        (ray_shadows || indirect_active) &&
        m_ray_queries &&
        m_ray_queries->ready() &&
        level.ray_scene_address() &&
        m_ray_frames.count() == m_window.frame().image_count();
    m_vsm_ray_visibility = ray_active && ray_shadows;
    sun_uniform.ambient_color[3] = ray_active && ray_shadows ? 1.f : 0.f;
    sun_uniform.hemi_color[3] = ray_active && indirect_active ? g_rtgi_strength : 0.f;
    m_indirect_recorded_image = UINT32_MAX;
    m_frame.set_ray_recorder(ray_active ? record_ray_visibility : nullptr, this);
    m_frame.set_vsm_recorder(vsm_ready ? record_vsm_requests : nullptr, this);
    render_lights(render_mvp, render_world, light, sun_uniform);
    m_indirect_projections.clear();
    if (indirect_active && m_indirect_frames.projection_capacity())
        for (const auto& candidate : m_light_candidates)
        {
            const auto& source = *candidate.light;
            if (!source.indirect || source.type != VulkanLightType::Spot || source.texture.empty())
                continue;
            const auto found = std::find_if(m_indirect_projections.begin(), m_indirect_projections.end(),
                [&](const auto& item)
                {
                    return item.first == source.texture;
                });
            if (found != m_indirect_projections.end())
                continue;
            if (m_indirect_projections.size() >= m_indirect_frames.projection_capacity())
            {
                if (Device.dwFrame % 300 == 0)
                    Msg("! [renderer-vulkan] indirect spotlight texture limit reached; excess lights use untextured GI");
                break;
            }
            m_indirect_projections.emplace_back(source.texture, light_projection(source.texture));
        }
    const auto& history_frame = m_window.frame();
    ViewHistoryKey history_key{ &level, m_surface_generation, history_frame.extent(), history_frame.presentation_extent(), history_frame.scene_format(),
        history_frame.depth_format(), m_motion.format() };
    std::memcpy(history_key.projection.data(), &Device.mProject, sizeof(history_key.projection));
    const bool retain_scene = !render_world && m_history.retain_scene(history_key, Device.Paused(), clear_target);
    if (!retain_scene)
        m_motion.set_view(render_mvp, sun_uniform.inverse_view_projection);
    if (!retain_scene && m_history.begin(history_key, !render_world || !m_motion.history_valid()))
    {
        m_hud_history.finish(0);
        m_motion.reset_history();
        m_hiz.reset_history();
        reset_temporal_sampling();
    }
    if (!m_history.begin_indirect(level.revision(), ray_active && indirect_active ? level.ray_scene_address() : 0, history_frame.submission_serial(),
            m_indirect_temporal.ready()))
    {
        m_indirect_temporal.reset_history();
        m_indirect_frames.reset_reservoir_history();
    }
    m_deferred.set_forward_weather(render_world ? m_weather_set : VK_NULL_HANDLE);
    if (render_world && vulkan_diagnostic_sample(Device.dwFrame))
        Msg("[renderer-vulkan] shadow.casters visible-models=%zu caster-models=%zu", m_model_draws.size(), m_shadow_model_draws.size());
    m_frame.set_shadow_recorder(record_shadow_models, has_shadow_models, this);
    m_frame.set_light_grid_recorder((m_targets.depth_only() || effective_local_lights()) ? prepare_light_grid : nullptr, this);
    bool particle_refraction = false;
    bool world_refraction = false;
    for (const auto& particle : m_particle_draws)
    {
        const bool active = particle.visual->getType() == 8 ? static_cast<VulkanParticleEffect*>(particle.visual)->has_active_distortion() :
                                                              static_cast<VulkanParticleGroup*>(particle.visual)->has_distortion();
        particle_refraction |= active;
        world_refraction |= active && !particle.hud;
        if (world_refraction)
            break;
    }
    m_frame.set_distortion_recorder(render_world && world_refraction ? record_distortion : nullptr, this);
    bool render_volumes = render_world && g_volumetric_smoke && !m_fog_volumes.empty() && !m_fog_pipeline_failed;
    if (render_volumes)
    {
        if (!m_deferred.volume_pipeline_ready())
        {
            const auto device = m_window.device();
            const auto get = m_window.device_proc();
            const ShaderModuleDispatch modules{ proc<PFN_vkCreateShaderModule>(device, get, "vkCreateShaderModule"),
                proc<PFN_vkDestroyShaderModule>(device, get, "vkDestroyShaderModule") };
            ShaderModule vertex, fragment;
            using namespace deferred_shaders;
            if (!vertex.initialize(device, modules, LightVertex, sizeof(LightVertex), error) ||
                !fragment.initialize(device, modules, FogVolumeFragment, sizeof(FogVolumeFragment), error) ||
                !m_deferred.initialize_volume_pipeline(vertex.handle(), fragment.handle(), error))
            {
                Msg("! [renderer-vulkan] fog.volumes disabled: %s", error.c_str());
                error.clear();
                m_fog_pipeline_failed = true;
                render_volumes = false;
            }
            else
                Msg("[renderer-vulkan] fog.volumes pipeline ready");
        }
        std::copy_n(render_mvp, 16, m_fog_mvp);
        for (unsigned i = 0; i < 3; ++i)
            m_fog_illumination[i] = sun_uniform.hemi_color[i] + sun_uniform.ambient_color[i];
    }
    m_frame.set_rain_recorder(render_volumes || !m_rain_draws.empty() ? record_rain : nullptr, this);
    // Resolve GPU program materials before finishing this frame's texture uploads.
    // The compute recorder runs later and uploads the resulting program table.
    if (m_gpu_particles &&
        !m_gpu_particle_failed &&
        m_gpu_particle_catalog &&
        !m_gpu_particle_materials.sync(m_gpu_particles->programs(), *m_gpu_particle_catalog, m_textures, m_deferred, error))
    {
        Msg("! [renderer-vulkan] GPU particle materials unavailable: %s", error.c_str());
        disable_gpu_particles();
        error.clear();
    }
    if (m_trail_enabled && !m_trail_failed && !m_trail_texture && pSettings)
    {
        pcstr name =
            pSettings->line_exist("bullet_manager", "tracer_texture") ? pSettings->r_string("bullet_manager", "tracer_texture") : "fx\\fx_tracer_weapons";
        if (!m_textures.projection_texture(name, m_trail_texture, error))
        {
            Msg("! [renderer-vulkan] trail texture '%s' unavailable: %s", name, error.c_str());
            m_trail_failed = true;
            error.clear();
        }
    }
    // All gameplay texture requests for this frame have now been gathered.
    const bool sample_cpu = probe_mode != PassBeginProbeMode::Off || vulkan_diagnostic_sample(Device.dwFrame);
    const size_t pending_uploads = sample_cpu ? m_textures.pending_upload_count() : 0;
    m_sample_upload_wait = sample_cpu;
    m_upload_wait_ms = 0.;
    HiZFrameStatus hiz_status;
    hiz_status.invalid_projection = !m_motion.current_view_valid();
    m_hiz.begin_view(level.revision(), !hiz_status.invalid_projection && render_world);
    // Invalidate only the previous pyramid. The current frame can still
    // rebuild it, even after a missing mask or an intervening UI submission.
    if (!m_history.hiz_matches(m_window.frame().submission_serial()))
        m_hiz.reset_history();
    hiz_status.eligible = render_world && m_scene_visibility && level.has_cluster_visibility() && m_hiz.ready();
    hiz_status.missing_history = !m_hiz.history_valid() || !m_motion.history_valid();
    hiz_status.unsafe_history = m_hiz.history_valid() && !m_hiz.previous_view_is_dynamic_safe();
    hiz_status.unsupported_format = m_hiz.unsupported_format() || (m_motion.ready() && m_motion.format() != VK_FORMAT_R16G16B16A16_SFLOAT);
    hiz_status.missing_velocity = !m_motion.ready() || !m_object_velocity.ready() || !m_object_velocity.lod_ready();
    const bool diagnose_mask = sample_cpu && render_world && m_scene_visibility && level.has_cluster_visibility();
    if (diagnose_mask)
    {
        const bool gpu_particle_draw_active = m_gpu_particle_graphics && !m_gpu_particle_graphics_failed;
        hiz_status.particle_depth = std::any_of(m_particle_draws.begin(), m_particle_draws.end(),
            [gpu_particle_draw_active](const ParticleDraw& draw)
            {
                if (draw.hud)
                    return false;
                if (draw.visual->getType() == 8)
                    return !static_cast<VulkanParticleEffect*>(draw.visual)->supports_dynamic_occluder_mask(false, gpu_particle_draw_active);
                return draw.visual->getType() == 9 &&
                    !static_cast<VulkanParticleGroup*>(draw.visual)->supports_dynamic_occluder_mask(false, gpu_particle_draw_active);
            });
    }
    // The velocity pass checks actual GPU particle coverage before reduction.
    // Unknown bounds still reject the whole frame.
    hiz_status.bounded = true;
    const auto depth_extent = m_window.frame().extent();
    m_hiz_exclusions.reset(depth_extent.width, depth_extent.height);
    if (hiz_status.can_build() || diagnose_mask)
        for (const LevelDraw& draw : m_level_draws)
            if (!draw.hud && !level.supports_dynamic_occluder_mask(draw.index))
            {
                hiz_status.incomplete_geometry = true;
                level.collect_hiz_exclusions(draw.index, draw.mvp.data(), draw.has_previous_mvp ? draw.previous_mvp.data() : nullptr,
                    m_deferred.tree_wind_amplitude(), m_hiz_exclusions);
                if (m_hiz_exclusions.unknown)
                    break;
            }
    hiz_status.bounded = !m_hiz_exclusions.unknown;
    const bool hiz_dynamic_mask_enabled = hiz_status.can_build() && hiz_status.bounded;
    m_hiz_dynamic_mask_recorded = hiz_dynamic_mask_enabled;
    m_frame.set_hiz_dynamic_mask_enabled(hiz_dynamic_mask_enabled, &m_hiz_exclusions);
    m_object_motion_vectors_needed =
        render_world && (m_temporal.active() || m_fsr3_upscaler.active() || g_motion_blur_strength > 0.f || (ray_active && indirect_active));
    const bool camera_motion_needed = m_motion.ready() && (m_object_motion_vectors_needed || hiz_dynamic_mask_enabled);
    const bool object_motion_needed = m_object_velocity.ready() && (m_object_motion_vectors_needed || hiz_dynamic_mask_enabled);
    m_frame.set_camera_motion_enabled(camera_motion_needed);
    m_frame.set_object_velocity_recorder(object_motion_needed ? record_object_velocity : nullptr, this);
    if (m_fsr3_upscaler.ready())
    {
        float near_plane = VIEWPORT_NEAR;
        float far_plane = g_pGamePersistent ? g_pGamePersistent->Environment().CurrentEnv.far_plane : 500.f;
        float vertical_fov = deg2rad(Device.fFOV);
        const auto& projection = Device.mProject;
        if (projection._34 == 1.f &&
            projection._44 == 0.f &&
            std::isfinite(projection._33) &&
            std::isfinite(projection._43) &&
            projection._33 > 1.f &&
            projection._43 < 0.f)
        {
            near_plane = -projection._43 / projection._33;
            far_plane = -projection._43 / (projection._33 - 1.f);
            if (std::isfinite(projection._22) && projection._22 > 0.f)
                vertical_fov = 2.f * std::atan(1.f / projection._22);
        }
        m_fsr3_upscaler.set_frame(Device.dwFrame, Device.fTimeDelta * 1000.f, near_plane, far_plane, vertical_fov);
    }
    const auto discard_frame_history = [&]
    {
        m_history.invalidate();
        level.discard_detail_interaction();
        // Shadow faces can be marked cached while recording the frame.
        m_local_shadows.invalidate_cache();
        m_hiz.reset_history();
        m_object_motion.reset();
        m_hud_history.finish(0);
        m_motion.reset_history();
        m_indirect_temporal.reset_history();
        m_indirect_frames.reset_reservoir_history();
        m_exposure.reset_history();
        reset_temporal_sampling();
    };
    if (sample_cpu)
        m_window.frame().sample_gpu_passes(Device.dwFrame, probe_mode);
    const bool ui_distortion = m_ui.has_distortion();
    if (m_fsr3_upscaler.needs_mask_setup())
    {
        auto& context = m_window.frame();
        xr_vector<VkImageView> depth;
        for (uint32_t i = 0; i < context.image_count(); ++i)
            depth.push_back(m_targets.depth_view(i));
        xr_string mask_error;
        if (!m_fsr3_upscaler.setup_masks(context, depth, m_deferred.material_layout(), m_deferred.water_scene_layout(),
                m_gpu_particle_graphics ? m_gpu_particle_graphics->particle_layout() : VK_NULL_HANDLE, m_pipeline_cache.handle(), mask_error,
                m_deferred.scene_dispatch().deferred_pipelines))
            Msg("! [renderer-vulkan] FSR masks disabled for this surface: %s", mask_error.c_str());
    }
    m_hud_draws.clear();
    for (size_t i = 0; i < m_level_draws.size(); ++i)
        m_hud_draws.add(HudDrawList::Kind::Level, i, m_level_draws[i].sort_distance, m_level_draws[i].hud);
    for (size_t i = 0; i < m_model_draws.size(); ++i)
        m_hud_draws.add_model(i, m_model_draws[i]);
    for (size_t i = 0; i < m_particle_draws.size(); ++i)
        m_hud_draws.add(HudDrawList::Kind::Particle, i, m_particle_draws[i].sort_distance, m_particle_draws[i].hud);
    m_hud_draws.sort();
    m_hud_projection.reset();
    if (render_world && effective_local_lights() && !m_hud_draws.receivers.empty())
        prepare_hud_shadow_projection();
    m_hud_depth_ready = false;
    xr_string hud_issue;
    if (m_hud_projection && !initialize_hud_shadow(hud_issue))
    {
        Msg("! [renderer-vulkan] HUD shadow unavailable: %s", hud_issue.c_str());
        m_hud_projection.reset();
    }
    if (m_hud_projection)
    {
        m_hud_history.source = m_hud_projection->light_id;
        m_hud_history.up = m_hud_projection->up_axis;
    }
    else
        m_hud_history.finish(0);
    m_frame.set_hud_depth_recorder(m_hud_projection ? record_hud_depth : nullptr);
    m_fsr3_upscaler.begin_mask_sources();
    const auto before_submission = m_window.frame().submission_serial();
    m_recorded_ray_slot = UINT32_MAX;
    if (!m_frame.render(m_window.frame(), m_targets, level, m_deferred, render_mvp, light, status, error, record_ui, this, record_hud, this, record_models, this,
            record_transparent, this, m_scene_visibility ? record_level_visuals : nullptr, this, render_world, clear_target,
            render_world ? m_weather_set : VK_NULL_HANDLE, &m_weather_lighting, m_screenshot_requested && m_readback_enabled ? record_readback : nullptr, this,
            record_postprocess, this, &m_sun_shadows, &sun_uniform, &m_local_shadows, &m_local_uniforms, effective_local_lights() ? record_local_lights : nullptr,
            this, render_world && (level.has_water() || particle_refraction) ? &m_water_targets : nullptr, &m_rain_shadows, &water_uniform,
            ui_distortion ? capture_ui : nullptr, this, ui_distortion ? record_ui_distortion : nullptr, this, grade_display ? capture_ui : nullptr, this,
            grade_display ? record_display_grade : nullptr, this, validate_frame_recording, this))
    {
        if (m_recorded_ray_slot != UINT32_MAX)
            m_model_ray_scenes.invalidate(m_recorded_ray_slot);
        discard_frame_history();
        level.discard_detail_generation();
        m_smoke_recorded = {};
        m_sky_probe_recorded = {};
        if (m_gpu_particles)
            for (uint32_t slot = 0; slot < m_gpu_particle_recorded.size(); ++slot)
                if (m_gpu_particle_recorded[slot])
                {
                    xr_string ignored;
                    m_gpu_particles->cancel(slot, ignored);
                    m_gpu_particle_recorded[slot] = false;
                    m_gpu_collision_recorded[slot] = false;
                }
        if (!m_window.frame().device_lost())
            m_reset_required = true;
        m_model_draws.clear();
        m_shadow_model_draws.clear();
        m_shadow_draw_lookup.clear();
        m_particle_draws.clear();
        m_level_draws.clear();
        m_level_draw_lookup.clear();
        m_current_level = nullptr;
        m_ui.reset_frame();
        return false;
    }
    const auto submitted = m_window.frame().submission_serial();
    const bool publish_frame = status == FrameStatus::Presented && submitted != before_submission;
    if (m_recorded_ray_slot != UINT32_MAX && submitted == before_submission)
        m_model_ray_scenes.invalidate(m_recorded_ray_slot);
    if (publish_frame && render_world)
    {
        m_hiz.commit_history(m_hiz_dynamic_mask_recorded);
        m_textures.prefetch_visible_mips(Device.dwFrame, m_window.physical());
    }
    else
    {
        level.discard_detail_interaction();
        m_hiz.reset_history();
    }
    if (publish_frame && render_world && m_indirect_recorded_image != UINT32_MAX)
    {
        m_indirect_frames.mark_output_recorded(m_indirect_recorded_image);
        m_indirect_frames.commit_reservoir_history();
        if (m_indirect_temporal.ready())
            m_indirect_temporal.commit_standalone();
    }
    else
    {
        m_indirect_temporal.reset_history();
        m_indirect_frames.reset_reservoir_history();
    }
    if (sample_cpu)
    {
        if (render_world)
            m_textures.report_mip_demand(Device.dwFrame);
        const auto& timing = m_window.frame().cpu_timing();
        const auto scene = m_window.frame().extent();
        const auto& eye = Device.vCameraPosition;
        const auto& direction = Device.vCameraDirection;
        const float rain_density = render_world && g_pGamePersistent ? g_pGamePersistent->Environment().CurrentEnv.rain_density : 0.f;
        Msg("[renderer-vulkan] frame.context frame=%u world=%u preset=%u scene=%ux%u output=%ux%u "
            "camera=(%.3f,%.3f,%.3f) look=(%.4f,%.4f,%.4f) ao=%.2f ao-directions=%.0f "
            "wetness=%.3f water=%u grass=%d lights=%zu rain-density=%.3f",
            Device.dwFrame, unsigned(render_world), g_quality_preset, scene.width, scene.height, output_size.width, output_size.height, eye.x, eye.y, eye.z,
            direction.x, direction.y, direction.z, sun_uniform.options[3], sun_uniform.ao_settings[0], sun_uniform.rain_params[0], unsigned(level.has_water()),
            effective_detail_radius(), m_local_uniforms.size(), rain_density);
        if (diagnose_mask)
            Msg("[renderer-vulkan] hiz.frame frame=%u cull=%u built=%u unavailable=%u missing-history=%u "
                "unsafe-history=%u unsupported-format=%u missing-velocity=%u incomplete-geometry=%u "
                "particle-depth=%u particle-record-failed=%u excluded-rects=%zu unknown-bounds=%u invalid-projection=%u",
                Device.dwFrame, unsigned(hiz_status.can_cull()), unsigned(m_hiz_dynamic_mask_recorded), unsigned(!hiz_status.eligible),
                unsigned(hiz_status.missing_history), unsigned(hiz_status.unsafe_history), unsigned(hiz_status.unsupported_format),
                unsigned(hiz_status.missing_velocity), unsigned(hiz_status.incomplete_geometry), unsigned(hiz_status.particle_depth),
                unsigned(hiz_dynamic_mask_enabled && !m_hiz_dynamic_mask_recorded), m_hiz_exclusions.rectangles.size(), unsigned(m_hiz_exclusions.unknown),
                unsigned(hiz_status.invalid_projection));
        const auto* masks = m_fsr3_upscaler.mask_sources();
        Msg("[renderer-vulkan] frame.cpu frame=%u fence=%.3f acquire=%.3f record=%.3f submit=%.3f present=%.3f "
            "slot-wait=%.3f image-wait=%.3f maintenance=%.3f uploads=%zu upload-wait=%.3f "
            "object-motion=%d motion-vectors=%d hiz-mask=%d aa=%u upscaler=%u shafts=%s camera-motion=%d scene-grade=%d "
            "completion=%s async-compute=%u combined-ui=%u ui-distortion=%u display-grade=%u lighting-depth-io-skipped=%u "
            "composite-direct=%u host-cached-buffers=%llu fsr3-generation-ready=%u fsr3-presents=%llu "
            "fsr-reactive-draws=%zu fsr-composition-draws=%zu",
            Device.dwFrame, timing.fence_ms, timing.acquire_ms, timing.record_ms, timing.submit_ms, timing.present_ms, timing.fence_ms - timing.image_fence_ms,
            timing.image_fence_ms, timing.maintenance_ms, pending_uploads, m_upload_wait_ms, int(object_motion_needed), int(m_object_motion_vectors_needed),
            int(m_hiz_dynamic_mask_recorded), effective_antialiasing(), effective_spatial_upscaler(),
            m_sun_shafts_active ? (spatial_fxaa ? "scene" : "output") : "off", int(camera_motion_needed), int(spatial_grade),
            m_window.frame().uses_completion_timeline() ? "timeline" : "fence", unsigned(timing.asynchronous_compute), unsigned(timing.combined_presentation_ui),
            unsigned(ui_distortion), unsigned(grade_display), unsigned(timing.lighting_depth_io_skipped), unsigned(timing.composite_reads_scene),
            static_cast<unsigned long long>(BufferResource::preferred_cached_allocations()), unsigned(m_fsr3_upscaler.frame_generation_ready()),
            static_cast<unsigned long long>(m_fsr3_upscaler.frame_generation_present_count()), masks ? masks->particles().size() : size_t{},
            masks ? masks->surfaces().size() : size_t{});
        if (timing.pass_begin_probe.mode != PassBeginProbeMode::Off)
        {
            const auto& probe = timing.pass_begin_probe;
            Msg("[renderer-vulkan] pass.begin-probe frame=%u mode=%s group=%u offset=%u samples=%u depth-format=%u "
                "gbuffer-explicit-clear=%u lighting-color-clear=%u lighting-depth-control=%u lighting-depth-io-skipped=%u "
                "gbuffer-begin-cpu-ms=%.4f lighting-begin-cpu-ms=%.4f gbuffer-end-cpu-ms=%.4f lighting-end-cpu-ms=%.4f "
                "geometry-draws=%llu geometry-triangles=%llu material-draws=%u",
                Device.dwFrame, PASS_BEGIN_PROBE_NAME[static_cast<size_t>(probe.mode)], Device.dwFrame / PASS_BEGIN_PROBE_INTERVAL, probe_offset,
                unsigned(m_window.frame().scene_samples()), unsigned(m_window.frame().depth_format()), unsigned(probe.gbuffer_explicit_clear),
                unsigned(probe.lighting_color_clear), unsigned(probe.lighting_depth_control), unsigned(timing.lighting_depth_io_skipped),
                probe.gbuffer_begin_cpu_ms, probe.lighting_begin_cpu_ms, probe.gbuffer_end_cpu_ms, probe.lighting_end_cpu_ms,
                static_cast<unsigned long long>(probe.geometry_draws), static_cast<unsigned long long>(probe.geometry_triangles), probe.material_draws);
        }
        if (vulkan_detailed_diagnostics())
        {
            const auto& recording = timing.recording;
            Msg("[renderer-vulkan] frame.record frame=%u world=%u setup=%.3f prepass=%.3f lighting=%.3f "
                "forward=%.3f postprocess=%.3f display=%.3f close=%.3f",
                Device.dwFrame, unsigned(render_world), recording.setup_ms, recording.prepass_ms, recording.lighting_ms, recording.forward_ms,
                recording.postprocess_ms, recording.display_ms, recording.close_ms);
        }
    }
    if (const auto sampled_frame = m_window.frame().sampled_gpu_timing_frame())
    {
        const auto& gpu = *m_window.frame().gpu_timing();
        Msg("[renderer-vulkan] frame.gpu frame=%u prepass=%.3f lighting=%.3f forward=%.3f postprocess=%.3f display=%.3f", *sampled_frame, gpu.prepass_ms,
            gpu.lighting_ms, gpu.forward_ms, gpu.postprocess_ms, gpu.display_ms);
    }
    const auto& pass_timings = m_window.frame().gpu_pass_timings();
    for (size_t pass = 0; pass < pass_timings.size(); ++pass)
    {
        const auto& timing = pass_timings[pass];
        if (!timing)
            continue;
        if (timing->stage_ms)
            Msg("[renderer-vulkan] pass.gpu frame=%u pass=%s ms=%.6f %s=%.3f", timing->frame, FrameRecordingContext::PASS_NAMES[pass], timing->elapsed_ms,
                timing->stage, *timing->stage_ms);
        else if (timing->compute_queue)
            Msg("[renderer-vulkan] pass.gpu frame=%u pass=%s ms=%.6f %s=unavailable queue=compute", timing->frame, FrameRecordingContext::PASS_NAMES[pass],
                timing->elapsed_ms, timing->stage);
        else
            Msg("[renderer-vulkan] pass.gpu frame=%u pass=%s ms=%.6f %s=unavailable", timing->frame, FrameRecordingContext::PASS_NAMES[pass], timing->elapsed_ms,
                timing->stage);
    }
    if (!publish_frame)
    {
        // Acquire can skip recording entirely. A failed presentation may
        // instead leave submitted GPU work whose resources are still leased.
        if (submitted == before_submission)
            level.discard_detail_generation();
        m_reset_required = true;
        discard_frame_history();
    }
    else
    {
        if (render_world)
        {
            m_motion.commit_view();
            m_previous_tree_wind = m_current_tree_wind;
            m_previous_detail_wind = m_current_detail_wind;
            m_object_motion.commit_frame();
        }
        else if (retain_scene)
            m_object_motion.discard_frame();
        else
        {
            m_hud_history.finish(0);
            m_motion.reset_history();
            m_object_motion.reset();
        }
        if (temporal_exposure)
            m_exposure.commit_frame();
        else
            m_exposure.reset_history();
        if (render_world && m_temporal_jitter_active)
        {
            if (m_temporal.active())
                m_temporal.commit_frame();
            if (m_fsr3_upscaler.active())
                m_fsr3_upscaler.commit_frame();
            ++m_temporal_sample_index;
        }
        else
        {
            reset_temporal_sampling();
        }
        // Graphics joins the scene and postprocess groups before final
        // submission. The next compute prepass waits on that joined value.
        const auto publish = [&](HistorySource source, bool written)
        {
            m_history.publish(source, render_world && written ? submitted : 0);
        };
        if (!retain_scene)
        {
            publish(HistorySource::Camera, m_motion.history_valid());
            publish(HistorySource::Objects, object_motion_needed && m_motion.history_valid());
        }
        publish(HistorySource::HiZ, m_hiz.history_valid());
        publish(HistorySource::MotionMask, m_hiz.previous_view_is_dynamic_safe());
        publish(HistorySource::Taa, m_temporal.active() && m_temporal.history_valid());
        publish(HistorySource::Fsr, m_fsr3_upscaler.active() && m_fsr3_upscaler.history_valid());
        publish(HistorySource::Exposure, m_exposure.history_valid());
        publish(HistorySource::Indirect, m_indirect_temporal.history_valid());
        publish(HistorySource::Reservoir, m_indirect_recorded_image != UINT32_MAX);
        if (m_screenshot_requested && m_readback_enabled)
            m_screenshot_ready = wait_idle();
    }
    if (status == FrameStatus::Presented)
    {
        m_local_shadows.commit_cache();
        m_screenshot_requested = false;
    }
    if (Device.dwPrecacheFrame == 1)
        save_pipeline_cache();
    m_model_draws.clear();
    m_shadow_model_draws.clear();
    m_shadow_draw_lookup.clear();
    m_particle_draws.clear();
    m_level_draws.clear();
    m_level_draw_lookup.clear();
    m_current_level = nullptr;
    m_ui.reset_frame();
    return true;
}

void VulkanGameDevice::record_sky_probe_slice(const FrameRecordingContext& frame, const LevelRayScene& scene)
{
    if (!m_sky_probe_textures || m_sky_probe_failed || !g_pGameLevel || frame.frame_index >= m_sky_probe_recorded.size() || m_sky_probe_recorded[frame.frame_index])
        return;
    xr_string error;
    if (!m_sky_probe_bake)
    {
        const Fbox& bounds = g_pGameLevel->ObjectSpace.GetBoundingVolume();
        const auto& physical = m_window.physical();
        auto pass = xr_make_unique<SkyProbeBakePass>();
        if (!m_sky_probe_layout.initialize({ bounds.vMin.x, bounds.vMin.y, bounds.vMin.z }, { bounds.vMax.x, bounds.vMax.y, bounds.vMax.z }, 4.f, 65536) ||
            !pass->initialize(m_window.device(), m_window.device_proc(), physical.properties.limits, physical.memory, m_buffer_upload.buffer,
                FrameContext::FRAMES_IN_FLIGHT, m_pipeline_cache.handle(), *m_sky_probe_textures, read_engine_shader, error) ||
            !m_sky_probe_results
                .initialize(m_window.device(), VkDeviceSize(m_sky_probe_layout.count) * sizeof(SkyProbeVisibility), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, physical.memory, m_buffer_upload.buffer, error))
        {
            m_sky_probe_failed = true;
            Msg("! [renderer-vulkan] sky probe initialization: %s", error.empty() ? "invalid level bounds" : error.c_str());
            return;
        }
        m_sky_probe_bake = std::move(pass);
    }
    const uint32_t count = std::min(SkyProbeBakePass::PROBES_PER_SLICE, m_sky_probe_layout.count - m_sky_probe_next);
    if (!count)
        return;
    if (!m_sky_probe_bake->record(frame.command_buffer, frame.frame_index, scene, m_sky_probe_layout, m_sky_probe_results, m_sky_probe_next, count, 500.f, error))
    {
        m_sky_probe_failed = true;
        Msg("! [renderer-vulkan] sky probe recording: %s", error.c_str());
        return;
    }
    VkMemoryBarrier host_read{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
    host_read.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    host_read.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    rhi_commands::barriers(m_frame_dispatch.cmd_pipeline_barrier, frame.command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1,
        &host_read, 0, nullptr, 0, nullptr);
    m_sky_probe_recorded[frame.frame_index] = count;
}

bool VulkanGameDevice::record_ray_visibility(const FrameRecordingContext& frame, const GpuLevel& level, const SunShadowUniform& shadow,
    const DeferredLight& light, void* user)
{
    auto& device = *static_cast<VulkanGameDevice*>(user);
    if (!device.m_ray_queries || frame.image_index >= device.m_ray_frames.count())
        return false;
    const float direction[]{ -light.direction_ambient[0], -light.direction_ambient[1], -light.direction_ambient[2], 500.f };
    const uint64_t pixels = uint64_t(frame.extent.width) * frame.extent.height;
    xr_string error;
    auto& rays = device.m_ray_frames.rays(frame.image_index);
    auto& hits = device.m_ray_frames.hits(frame.image_index);
    static_assert(FrameContext::FRAMES_IN_FLIGHT == LevelRayScene::FRAME_SLOTS);
    const LevelRayScene* ray_scene = &level.ray_scene();
    xr_vector<TextureMatrixSet> model_matrices;
    if (device.m_model_ray_preparer && frame.frame_index < LevelRayScene::FRAME_SLOTS)
    {
        auto batches = level.ray_geometry_batches();
        for (size_t i = 0; i < batches.size(); ++i)
            if (!batches[i].geometries.empty())
                batches[i].external_blas = level.ray_scene().batch_blas_address(i);
        xr_vector<const ModelDraw*> draws;
        for (const auto& draw : device.m_shadow_model_draws)
            if (!draw.hud && draw.model && draw.model->ray_geometry_enabled())
                draws.push_back(&draw);
        std::sort(draws.begin(), draws.end(),
            [](const ModelDraw* a, const ModelDraw* b)
            {
                if (a->model != b->model)
                    return std::less<GpuModel*>{}(a->model, b->model);
                if (a->instance != b->instance)
                    return std::less<const void*>{}(a->instance, b->instance);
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
            if (!draw->model->capture_ray_key(draw->skeleton, frame.frame_index, key))
                continue;
            xr_string issue;
            if (!recording.append(key, world, batches, model_matrices, refit_tlas,
                    [&](RayGeometryBatch& batch, xr_vector<TextureMatrixSet>& matrices, bool& updated)
                    {
                        return device.m_model_ray_preparer(*draw->model, draw->skeleton, key, frame.command_buffer, world, batch, matrices, updated, issue);
                    }) &&
                Device.dwFrame % 300 == 0)
                Msg("! [renderer-vulkan] model ray preparation skipped: %s", issue.c_str());
        }
        if (!model_matrices.empty())
        {
            uint64_t revision = 1469598103934665603ull;
            const auto mix = [&](uint64_t value)
            {
                revision = (revision ^ value) * 1099511628211ull;
            };
            for (const auto& batch : batches)
            {
                mix(batch.external_blas);
                mix(batch.geometries.size());
                for (size_t i = 0; i < batch.geometries.size(); ++i)
                {
                    const auto& triangles = batch.geometries[i].geometry.triangles;
                    mix(triangles.vertexData.deviceAddress);
                    mix(triangles.indexData.deviceAddress);
                    mix(triangles.vertexStride);
                    mix(triangles.maxVertex);
                    mix(batch.geometries[i].flags);
                    uint32_t cutoff_bits{};
                    std::memcpy(&cutoff_bits, &batch.alpha_cutoffs[i], sizeof(cutoff_bits));
                    mix(cutoff_bits);
                    mix(batch.primitive_counts[i]);
                    mix(batch.material_ids[i]);
                    mix(batch.texture_slots[i]);
                    mix(batch.diffuse_texture_slots[i]);
                    mix(batch.pbr_texture_slots[i]);
                    mix(batch.metallic_texture_slots[i]);
                    mix(batch.roughness_texture_slots[i]);
                    mix(batch.ao_texture_slots[i]);
                    mix(batch.normal_texture_slots[i]);
                    mix(batch.normal_aux_texture_slots[i]);
                    if (i < batch.terrain_texture_slots.size())
                        for (uint32_t slot : batch.terrain_texture_slots[i])
                            mix(slot);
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
                    if (!batch.material_flags.empty())
                        mix(batch.material_flags[i]);
                }
            }
            const auto& window = device.m_window;
            const auto& ray = device.m_ray_device;
            if (ray.valid)
            {
                xr_vector<PendingBufferUpload> pending;
                device.m_recorded_ray_slot = frame.frame_index;
                if (device.m_model_ray_scenes
                        .prepare(frame.frame_index, revision, frame.command_buffer, window.device(), window.queue(), window.frame().command_pool(),
                            window.physical().memory, device.m_buffer_upload, pending, batches, ray.dispatch, ray.acceleration, error, refit_tlas))
                    ray_scene = device.m_model_ray_scenes.scene(frame.frame_index);
                else if (Device.dwFrame % 300 == 0)
                    Msg("! [renderer-vulkan] model ray scene unavailable: %s", error.c_str());
            }
        }
    }
    xr_vector<RayTextureTransform> transforms;
    transforms.reserve(level.ray_scene().hit_geometry_count());
    for (const auto& batch : level.ray_texture_matrices())
        for (const auto& matrix : batch)
        {
            RayTextureTransform transform;
            if (matrix.enabled[0])
            {
                const auto rows = matrix.values[0].evaluate(Device.fTimeGlobal, reinterpret_cast<const float*>(&Device.mView));
                std::copy(rows[0].begin(), rows[0].end(), transform.row0);
                std::copy(rows[1].begin(), rows[1].end(), transform.row1);
            }
            if (matrix.enabled[1])
            {
                const auto rows = matrix.values[1].evaluate(Device.fTimeGlobal, reinterpret_cast<const float*>(&Device.mView));
                std::copy(rows[0].begin(), rows[0].end(), transform.detail_row0);
                std::copy(rows[1].begin(), rows[1].end(), transform.detail_row1);
            }
            transforms.push_back(transform);
        }
    if (ray_scene != &level.ray_scene() &&
        device.m_sky_probe_textures &&
        !device.m_sky_probe_failed &&
        !level.ray_scene().write_texture_transforms(frame.frame_index, transforms, error))
    {
        device.m_sky_probe_failed = true;
        Msg("! [renderer-vulkan] sky probe texture transforms: %s", error.c_str());
    }
    if (ray_scene != &level.ray_scene())
        for (const auto& matrix : model_matrices)
        {
            RayTextureTransform transform;
            if (matrix.enabled[0])
            {
                const auto rows = matrix.values[0].evaluate(Device.fTimeGlobal, reinterpret_cast<const float*>(&Device.mView));
                std::copy(rows[0].begin(), rows[0].end(), transform.row0);
                std::copy(rows[1].begin(), rows[1].end(), transform.row1);
            }
            if (matrix.enabled[1])
            {
                const auto rows = matrix.values[1].evaluate(Device.fTimeGlobal, reinterpret_cast<const float*>(&Device.mView));
                std::copy(rows[0].begin(), rows[0].end(), transform.detail_row0);
                std::copy(rows[1].begin(), rows[1].end(), transform.detail_row1);
            }
            transforms.push_back(transform);
        }
    if (!ray_scene->write_texture_transforms(frame.frame_index, transforms, error) ||
        !device.m_ray_frames.generator().record(frame, shadow.inverse_view_projection, direction) ||
        !device.m_ray_queries->record(frame.command_buffer, frame.frame_index, *ray_scene, rays, hits, static_cast<uint32_t>(pixels), error) ||
        !device.m_ray_frames.visibility().record(frame, device.m_ray_frames.layout(frame.image_index)))
    {
        Msg("! [renderer-vulkan] RT visibility recording failed: %s", error.c_str());
        return false;
    }
    device.record_sky_probe_slice(frame, level.ray_scene());
    device.m_ray_frames.mark_recorded(frame.image_index);
    const VkImageView visibility = device.m_ray_frames.view(frame.image_index);
    if (device.m_targets.depth_only())
        device.m_forward_visibility_view = device.m_vsm_ray_visibility ? visibility : VK_NULL_HANDLE;
    else
        device.m_deferred.bind_ray_visibility(device.m_targets.lighting_set(frame.image_index), visibility, device.m_targets.sampler());
    if (shadow.hemi_color[3] > 0.f && device.m_indirect_surfaces && device.m_indirect_frames.output_view(frame.image_index))
    {
        xr_vector<IndirectLocalLight> indirect_lights;
        indirect_lights.reserve(std::min<size_t>(device.m_light_candidates.size(), LOCAL_LIGHT_CAPACITY));
        for (const auto& candidate : device.m_light_candidates)
        {
            const auto& source = *candidate.light;
            if (!source.indirect || indirect_lights.size() >= LOCAL_LIGHT_CAPACITY)
                continue;
            IndirectLocalLight local{};
            for (unsigned axis = 0; axis < 3; ++axis)
            {
                local.position_range[axis] = source.position[axis];
                local.direction_cone[axis] = source.direction[axis];
                local.color_type[axis] = std::isfinite(source.color[axis]) ? std::max(source.color[axis], 0.f) : 0.f;
            }
            local.position_range[3] = std::clamp(source.range, .2f, 1000.f);
            local.direction_cone[3] = std::cos(std::clamp(source.cone, .15f, 3.f) * .5f);
            local.color_type[3] =
                (source.type == VulkanLightType::Spot ? INDIRECT_LOCAL_LIGHT_SPOT_FLAG : 0.f) + (source.shadow ? INDIRECT_LOCAL_LIGHT_SHADOW_FLAG : 0.f);
            std::copy(source.right.begin(), source.right.end(), local.spot_right);
            local.spot_right[3] = std::tan(std::clamp(source.cone, .15f, 3.f) * .5f);
            if (source.type == VulkanLightType::Spot && !source.texture.empty())
            {
                const auto found = std::find_if(device.m_indirect_projections.begin(), device.m_indirect_projections.end(),
                    [&](const auto& item)
                    {
                        return item.first == source.texture;
                    });
                if (found != device.m_indirect_projections.end())
                    local.projection_slot = static_cast<uint32_t>(found - device.m_indirect_projections.begin());
            }
            indirect_lights.push_back(local);
        }
        xr_vector<VkImageView> projection_views;
        for (const auto& projection : device.m_indirect_projections)
            projection_views.push_back(projection.second);
        const VkImageView motion_view = device.m_motion.ready() ? device.m_motion.view(frame.image_index) :
            device.m_targets.depth_only()                       ? device.m_targets.sampled_depth_view(frame.image_index) :
                                                                 device.m_targets.normal_view(frame.image_index);
        const bool motion_history_valid = device.m_motion.ready() && device.m_motion.history_valid();
        std::function<bool(const FrameRecordingContext&)> temporal_resolve;
        if (device.m_indirect_temporal.ready())
            temporal_resolve = [&device](const FrameRecordingContext& recorded)
            {
                return device.m_indirect_temporal.record_standalone(recorded);
            };
        if (!device.m_indirect_frames.record(frame, *ray_scene, *device.m_indirect_surfaces, shadow.inverse_view_projection, 100.f, Device.dwFrame, direction,
                shadow.hemi_color, light.color, indirect_lights, error, projection_views, device.m_textures.sampler(), motion_view, motion_history_valid,
                motion_history_valid, device.m_motion.ready() ? device.m_motion.image(frame.image_index) : VK_NULL_HANDLE,
                device.m_motion.format() == VK_FORMAT_R16G16B16A16_SFLOAT, temporal_resolve))
        {
            Msg("! [renderer-vulkan] indirect ray recording failed: %s", error.c_str());
            return false;
        }
        VkImageView indirect_view = device.m_indirect_frames.output_view(frame.image_index);
        if (device.m_indirect_temporal.ready())
            indirect_view = device.m_indirect_temporal.view(device.m_indirect_temporal.output_slot());
        if (device.m_targets.depth_only())
            device.m_forward_indirect_view = indirect_view;
        else
            device.m_deferred.bind_indirect_light(device.m_targets.lighting_set(frame.image_index), indirect_view, device.m_targets.sampler());
        device.m_indirect_recorded_image = frame.image_index;
    }
    return true;
}

bool VulkanGameDevice::prepare_ray_frames(xr_string& error)
{
    auto& frame = m_window.frame();
    const auto& physical = m_window.physical();
    xr_vector<VkImageView> depth, normal;
    for (uint32_t i = 0; i < frame.image_count(); ++i)
    {
        depth.push_back(m_targets.sampled_depth_view(i));
        normal.push_back(m_targets.depth_only() ? depth.back() : m_targets.normal_view(i));
    }
    return m_ray_frames.initialize(physical.handle, m_window.device(), m_window.device_proc(), frame.extent(), depth, normal, m_targets.sampler(),
        physical.properties, physical.memory, m_buffer_upload.buffer, m_frame_dispatch, frame.image_pool(), m_pipeline_cache.handle(), error, m_targets.depth_only());
}

bool VulkanGameDevice::prepare_vsm_frames(xr_string& error)
{
    auto& frame = m_window.frame();
    const auto& physical = m_window.physical();
    xr_vector<VkImageView> depth;
    for (uint32_t i = 0; i < frame.image_count(); ++i)
        depth.push_back(m_targets.sampled_depth_view(i));
    // Bound physical atlas memory on Android as well as on desktop.
    if (!m_vsm_frames.initialize(physical.handle, m_window.device(), m_window.device_proc(), frame.extent(), depth, m_targets.sampler(), frame.depth_format(), 8, 3,
            64, 8, 8, physical.properties, physical.memory, m_buffer_upload.buffer, m_frame_dispatch, frame.image_pool(), m_pipeline_cache.handle(), error))
        return false;
    m_deferred.set_vsm_shadow_pass(m_vsm_frames.static_atlas.render_pass(), m_vsm_frames.dynamic_atlas.render_pass());
    frame.set_frame_completed_callback(vsm_frame_completed, this);
    m_vsm_cache_initialized = false;
    return true;
}

bool VulkanGameDevice::vsm_frame_completed(uint32_t frame, uint32_t image, void* user, xr_string& error)
{
    auto& owner = *static_cast<VulkanGameDevice*>(user);
    if (owner.m_vsm_work_state != VsmWorkState::Waiting || frame != owner.m_vsm_pending_frame || image != owner.m_vsm_pending_image)
        return true;
    auto& resources = owner.m_vsm_frames;
    auto& source = resources.image(image);
    if (!read_vsm_dynamic_jobs(source.dynamic_counts, source.dynamic_pages, owner.m_vsm_pending_cache.axis, owner.m_vsm_pending_cache.levels,
            static_cast<uint32_t>(resources.dynamic_atlas.page_count()), owner.m_vsm_dynamic_jobs, error))
        return false;
    resources.static_atlas.mark_initialized();
    resources.dynamic_atlas.mark_initialized();
    owner.m_vsm_caster_pending = false;
    owner.m_vsm_caster_waited = false;
    if (owner.m_vsm_pending_caster_scene)
    {
        auto& worker = owner.m_vsm_caster_job;
        if (worker.valid() && worker.wait_for(std::chrono::seconds(0)) == std::future_status::ready)
            worker = {};
        if (!worker.valid())
        {
            xr_vector<VsmPageJob> jobs;
            const auto& params = owner.m_vsm_pending_cache;
            const auto slots = static_cast<uint32_t>(resources.static_atlas.page_count());
            if (!read_vsm_static_jobs(source.static_work, params.axis, params.levels, params.budget, slots, jobs, error))
                return false;
            if (std::any_of(jobs.begin(), jobs.end(),
                    [](const auto& job)
                    {
                        return job.level != 0;
                    }))
            {
                owner.m_vsm_caster_wind = owner.m_deferred.tree_wind_amplitude();
                try
                {
                    worker = std::async(std::launch::async,
                        [scene = owner.m_vsm_pending_caster_scene, projection = owner.m_vsm_pending_clipmap.projection, jobs = std::move(jobs), slots,
                            wind = owner.m_vsm_caster_wind]
                        {
                            return prepare_vsm_far_casters(*scene, projection, jobs, slots, wind);
                        });
                    owner.m_vsm_caster_pending = true;
                }
                catch (const std::system_error& failure)
                {
                    Msg("! [renderer-vulkan] VSM caster worker unavailable: %s", failure.what());
                }
            }
        }
    }
    owner.m_vsm_work_state = VsmWorkState::Ready;
    return true;
}

bool VulkanGameDevice::record_vsm_dynamic_page(const FrameRecordingContext& frame, const float* vp, const VsmPageJob& job, void* user, xr_string& error)
{
    auto& owner = *static_cast<VulkanGameDevice*>(user);
    VsmLevelPageContext trees{ owner.m_current_level, &owner.m_deferred, false, true };
    return record_vsm_level_page(frame, vp, job, &trees, error) && record_vsm_shadow_models(frame, vp, job, user, error);
}

static bool nearby_vsm_clipmap(const VsmClipmap& cached, const VsmClipmap& current)
{
    const auto& old_projection = cached.projection;
    const auto& new_projection = current.projection;
    if (old_projection.axis != new_projection.axis ||
        old_projection.levels != new_projection.levels ||
        old_projection.near_depth != new_projection.near_depth ||
        old_projection.far_depth != new_projection.far_depth ||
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
    if (frame.image_index >= owner.m_vsm_frames.count())
        return false;
    auto& resources = owner.m_vsm_frames;
    auto& image = resources.image(frame.image_index);
    xr_string error;
    std::optional<VsmPreparedCasters> prepared;
    bool hold_publication = false;
    if (owner.m_vsm_work_state == VsmWorkState::Ready && owner.m_vsm_caster_pending)
    {
        auto& worker = owner.m_vsm_caster_job;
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
        else if (!owner.m_vsm_caster_waited &&
            owner.m_vsm_visible_valid &&
            owner.m_current_level == owner.m_vsm_pending_level &&
            owner.m_current_level == owner.m_vsm_visible_level &&
            nearby_vsm_clipmap(owner.m_vsm_visible_clipmap, owner.m_vsm_clipmap) &&
            nearby_vsm_clipmap(owner.m_vsm_pending_clipmap, owner.m_vsm_clipmap))
        {
            // Keep the resident table for one additional frame. A late worker
            // cannot defer nearby dynamic shadow updates indefinitely.
            owner.m_vsm_caster_waited = hold_publication = true;
            ++owner.m_vsm_caster_measurements.held;
        }
        if (!hold_publication)
            owner.m_vsm_caster_pending = false;
    }
    if (owner.m_vsm_work_state == VsmWorkState::Ready && !hold_publication)
    {
        auto& previous = resources.image(owner.m_vsm_pending_image);
        if (owner.m_current_level == owner.m_vsm_pending_level)
        {
            VsmLevelPageContext level{ owner.m_current_level, &owner.m_deferred, true, false };
            auto& metrics = owner.m_vsm_caster_measurements;
            if (prepared &&
                !frame.geometry_scissor &&
                owner.m_vsm_caster_wind == owner.m_deferred.tree_wind_amplitude() &&
                owner.m_vsm_pending_caster_scene == owner.m_current_level->vsm_caster_scene())
            {
                level.prepared = &*prepared;
                metrics.prepared_pages += prepared->pages;
                metrics.casters += prepared->casters;
                metrics.worker_ms += prepared->milliseconds;
            }
            const auto record_start = std::chrono::steady_clock::now();
            const auto draws = owner.m_deferred.draw_calls();
            const auto triangles = owner.m_deferred.triangles();
            const bool static_recorded = resources.cache.render_and_publish(resources.static_atlas, frame, owner.m_vsm_pending_clipmap.projection,
                owner.m_vsm_pending_cache, previous.needed, previous.static_table, resources.static_slots, previous.static_work, record_vsm_level_page, &level,
                error, prepare_vsm_level_page);
            metrics.record_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - record_start).count();
            metrics.draws += owner.m_deferred.draw_calls() - draws;
            metrics.triangles += owner.m_deferred.triangles() - triangles;
            if (!static_recorded ||
                !record_vsm_pages(resources.dynamic_atlas, frame, owner.m_vsm_pending_clipmap.projection, owner.m_vsm_dynamic_jobs, record_vsm_dynamic_page,
                    &owner, error))
            {
                Msg("! [renderer-vulkan] VSM page rendering failed: %s", error.c_str());
                return false;
            }
            VkMemoryBarrier before{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
            before.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            before.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
            rhi_commands::barriers(owner.m_frame_dispatch.cmd_pipeline_barrier, frame.command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &before, 0, nullptr, 0, nullptr);
            rhi_commands::copyBuffer(owner.m_buffer_upload.cmd_copy_buffer, frame.command_buffer, previous.static_table.handle(),
                resources.visible_static_table.handle(), resources.visible_static_table.size());
            rhi_commands::copyBuffer(owner.m_buffer_upload.cmd_copy_buffer, frame.command_buffer, previous.dynamic_table.handle(),
                resources.visible_dynamic_table.handle(), resources.visible_dynamic_table.size());
            VkMemoryBarrier after{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
            after.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            after.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            rhi_commands::barriers(owner.m_frame_dispatch.cmd_pipeline_barrier, frame.command_buffer, VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &after, 0, nullptr, 0, nullptr);
            owner.m_vsm_visible_clipmap = owner.m_vsm_pending_clipmap;
            owner.m_vsm_visible_level = owner.m_current_level;
            owner.m_vsm_visible_valid = true;
            ++metrics.publications;
        }
        else
            owner.m_vsm_visible_valid = false;
        owner.m_vsm_work_state = VsmWorkState::Idle;
        owner.m_vsm_dynamic_jobs.clear();
        owner.m_vsm_pending_caster_scene.reset();
    }
    if (vulkan_diagnostic_sample(Device.dwFrame))
    {
        const auto& m = owner.m_vsm_caster_measurements;
        Msg("[renderer-vulkan] vsm.casters frame=%u publications=%llu held=%llu prepared-pages=%llu "
            "casters=%llu draws=%llu triangles=%llu worker-ms=%.3f record-ms=%.3f",
            Device.dwFrame, static_cast<unsigned long long>(m.publications), static_cast<unsigned long long>(m.held),
            static_cast<unsigned long long>(m.prepared_pages), static_cast<unsigned long long>(m.casters), static_cast<unsigned long long>(m.draws),
            static_cast<unsigned long long>(m.triangles), m.worker_ms, m.record_ms);
    }
    if (owner.m_vsm_visible_valid && owner.m_current_level == owner.m_vsm_visible_level)
    {
        auto resolve = owner.m_vsm_visible_clipmap.resolve;
        std::copy_n(owner.m_vsm_clipmap.resolve.inverse_view_projection, 16, resolve.inverse_view_projection);
        resolve.page_size = resources.static_atlas.page_size();
        resolve.static_columns = resources.static_atlas.columns();
        resolve.dynamic_columns = resources.dynamic_atlas.columns();
        resolve.static_slots = static_cast<uint32_t>(resources.static_atlas.page_count());
        resolve.dynamic_slots = static_cast<uint32_t>(resources.dynamic_atlas.page_count());
        resolve.dynamic_enabled = 1;
        resolve.bias = .0015f;
        const bool ray = owner.m_vsm_ray_visibility;
        if (!resources.resolve.record(frame, resolve, image.output_layout, error, UINT32_MAX, &resources.visible_static_table, &resources.visible_dynamic_table,
                ray ? owner.m_ray_frames.view(frame.image_index) : VK_NULL_HANDLE, ray ? owner.m_targets.sampler() : VK_NULL_HANDLE) ||
            !owner.m_sun_shadows.set_visibility_enabled(frame.image_index, true, error))
        {
            Msg("! [renderer-vulkan] VSM visibility resolve failed: %s", error.c_str());
            return false;
        }
        image.output_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        if (owner.m_targets.depth_only())
            owner.m_forward_visibility_view = image.output_view;
        else
            owner.m_deferred.bind_ray_visibility(owner.m_targets.lighting_set(frame.image_index), image.output_view, owner.m_targets.sampler());
    }
    if (owner.m_vsm_work_state != VsmWorkState::Idle)
        return true;
    auto params = owner.m_vsm_clipmap.cache;
    params.frame = Device.dwFrame;
    params.refresh_interval = 120;
    params.budget = 24;
    const auto& previous = owner.m_vsm_previous_clipmap.projection;
    const auto& current = owner.m_vsm_clipmap.projection;
    auto demand = owner.m_vsm_clipmap.demand;
    demand.page_size = resources.static_atlas.page_size();
    params.force_dirty = !owner.m_vsm_previous_valid ||
        owner.m_current_level != owner.m_vsm_previous_level ||
        std::memcmp(previous.light_view, current.light_view, sizeof(current.light_view)) != 0 ||
        previous.near_depth != current.near_depth ||
        previous.far_depth != current.far_depth;
    if ((!owner.m_vsm_cache_initialized &&
            (!resources.static_atlas.initialize_layout(frame.command_buffer, error) ||
                !resources.dynamic_atlas.initialize_layout(frame.command_buffer, error) ||
                !resources.cache.reset(frame.command_buffer, resources.static_slots, error))) ||
        !resources.demand.record(frame, demand, error) ||
        !resources.cache
            .prepare(frame.command_buffer, frame.frame_index, params, image.needed, image.static_table, resources.static_slots, image.static_work, error) ||
        !resources.allocator.record(frame.command_buffer, frame.frame_index, params.axis, params.levels,
            static_cast<uint32_t>(resources.dynamic_atlas.page_count()), image.needed, image.dynamic_table, image.dynamic_pages, image.dynamic_counts, error))
    {
        Msg("! [renderer-vulkan] VSM page preparation failed: %s", error.c_str());
        return false;
    }
    owner.m_vsm_cache_initialized = true;
    owner.m_vsm_pending_frame = frame.frame_index;
    owner.m_vsm_pending_image = frame.image_index;
    owner.m_vsm_pending_level = owner.m_current_level;
    if (owner.m_current_level && !owner.m_current_level->has_cluster_visibility())
        owner.m_vsm_pending_caster_scene = owner.m_current_level->vsm_caster_scene();
    owner.m_vsm_pending_clipmap = owner.m_vsm_clipmap;
    owner.m_vsm_pending_cache = params;
    owner.m_vsm_previous_clipmap = owner.m_vsm_clipmap;
    owner.m_vsm_previous_level = owner.m_current_level;
    owner.m_vsm_previous_valid = true;
    owner.m_vsm_work_state = VsmWorkState::Waiting;
    return true;
}

void VulkanGameDevice::release_vsm_frames()
{
    m_frame.set_vsm_recorder(nullptr, nullptr);
    m_window.frame().set_frame_completed_callback(nullptr, nullptr);
    m_deferred.set_vsm_shadow_pass(VK_NULL_HANDLE);
    m_vsm_frames.destroy();
    m_vsm_cache_initialized = false;
    m_vsm_work_state = VsmWorkState::Idle;
    m_vsm_previous_valid = false;
    m_vsm_visible_valid = false;
    m_vsm_visible_level = nullptr;
    m_vsm_pending_level = m_vsm_previous_level = nullptr;
    m_vsm_dynamic_jobs.clear();
    m_vsm_pending_caster_scene.reset();
    m_vsm_caster_job = {};
    m_vsm_caster_pending = m_vsm_caster_waited = false;
    m_vsm_caster_measurements = {};
}

bool VulkanGameDevice::prepare_indirect_frames(RaySurfacePass& surfaces, BindlessTextureTable& alpha_textures, xr_string& error)
{
    release_indirect_frames();
    auto& frame = m_window.frame();
    const auto& physical = m_window.physical();
    if (!physical.features.shaderStorageImageExtendedFormats)
    {
        error = "indirect output requires extended storage image formats";
        return false;
    }
    xr_vector<VkImageView> depth, normal, albedo, surface;
    xr_vector<VkImage> depth_images, normal_images, albedo_images, surface_images;
    for (uint32_t i = 0; i < frame.image_count(); ++i)
    {
        depth.push_back(m_targets.sampled_depth_view(i));
        normal.push_back(m_targets.depth_only() ? depth.back() : m_targets.normal_view(i));
        depth_images.push_back(m_targets.sampled_depth_image(i));
        normal_images.push_back(m_targets.depth_only() ? depth_images.back() : m_targets.normal_image(i));
        if (m_targets.depth_only())
            continue;
        albedo.push_back(m_targets.albedo_view(i));
        surface.push_back(m_targets.surface_view(i));
        albedo_images.push_back(m_targets.albedo_image(i));
        surface_images.push_back(m_targets.surface_image(i));
    }
    const VkExtent2D full = frame.extent();
    VkExtent2D extent{ full.width / 2 + full.width % 2, full.height / 2 + full.height % 2 };
#if defined(XR_PLATFORM_ANDROID)
    // Bound per-swapchain-image ray working sets on mobile before allocating.
    constexpr uint64_t indirect_budget = 64ull * 1024 * 1024;
    const uint64_t reservoir_history_bytes = sizeof(RestirGIReservoir) * 2;
    const uint64_t history_bytes_per_swap_image = (reservoir_history_bytes + frame.image_count() - 1) / frame.image_count();
    const uint64_t bytes_per_pixel =
        sizeof(RayQueryInput) * 3 + sizeof(RayQueryHit) * 3 + sizeof(RaySurface) + sizeof(float) * 8 + 8 + history_bytes_per_swap_image;
    while ((extent.width > 1 || extent.height > 1) && uint64_t(extent.width) * extent.height * frame.image_count() * bytes_per_pixel > indirect_budget)
    {
        extent.width = extent.width / 2 + extent.width % 2;
        extent.height = extent.height / 2 + extent.height % 2;
    }
#endif
    bool prepared = false;
    while (extent.width && extent.height)
    {
        if (m_indirect_frames.initialize(m_window.device(), m_window.device_proc(), extent, depth, normal, m_targets.sampler(), physical.properties,
                physical.memory, m_buffer_upload.buffer, alpha_textures, surfaces, m_ray_device.indexing, m_pipeline_cache.handle(), error, depth_images,
                normal_images, albedo, surface, albedo_images, surface_images, &m_targets.image_sharing(), m_targets.depth_only()))
        {
            if (m_indirect_frames.prepare_output(physical.handle, m_window.device(), m_window.device_proc(), m_frame_dispatch, frame.image_pool(),
                    m_pipeline_cache.handle(), error))
                prepared = true;
            else
                m_indirect_frames.destroy();
            break;
        }
        m_indirect_frames.destroy();
        if (extent.width == 1 && extent.height == 1)
            break;
        extent.width = extent.width / 2 + extent.width % 2;
        extent.height = extent.height / 2 + extent.height % 2;
    }
    if (!prepared)
        return false;
    if (!m_indirect_frames.projection_capacity())
        Msg("! [renderer-vulkan] indirect spotlight textures unavailable; using untextured GI");
    if (m_motion.ready())
    {
        xr_vector<VkImageView> scene_views, motion_views;
        for (uint32_t i = 0; i < frame.image_count(); ++i)
        {
            scene_views.push_back(m_indirect_frames.output_view(i));
            motion_views.push_back(m_motion.view(i));
        }
        xr_string temporal_error;
        if (m_indirect_temporal.initialize(physical.handle, m_window.device(), m_window.device_proc(), extent, scene_views, motion_views, depth, physical.memory,
                m_frame_dispatch, m_pipeline_cache.handle(), temporal_error, &frame.image_pool(), m_motion.format() == VK_FORMAT_R16G16B16A16_SFLOAT, true))
            m_indirect_temporal.set_active(true);
        else
            Msg("! [renderer-vulkan] indirect temporal resolve unavailable: %s", temporal_error.c_str());
    }
    m_indirect_surfaces = &surfaces;
    m_indirect_alpha_textures = &alpha_textures;
    g_rtgi_available = 1;
    error.clear();
    return true;
}

void VulkanGameDevice::release_indirect_frames()
{
    for (uint32_t i = 0; i < m_ray_frames.count(); ++i)
        m_deferred.bind_indirect_light(m_targets.lighting_set(i), m_targets.sampled_depth_view(i), m_targets.sampler());
    m_indirect_temporal.destroy();
    m_indirect_frames.destroy();
    m_indirect_surfaces = nullptr;
    m_indirect_alpha_textures = nullptr;
    m_indirect_recorded_image = UINT32_MAX;
    g_rtgi_available = 0;
}

void VulkanGameDevice::release_ray_frames()
{
    release_screen_ray_frames();
    m_sky_probe_textures = nullptr;
    m_sky_probe_bake.reset();
    m_sky_probe_results.destroy();
    m_sky_probe_layout = {};
    m_sky_probe_next = 0;
    m_sky_probe_completed_end = 0;
    m_sky_probe_submitted_end = {};
    m_sky_probe_cpu.clear();
    m_sky_probe_failed = false;
    m_sky_probe_recorded = {};
}

void VulkanGameDevice::release_screen_ray_frames()
{
    release_indirect_frames();
    m_model_ray_scenes.destroy();
    m_ray_queries = nullptr;
    m_frame.set_ray_recorder(nullptr, nullptr);
    // Callers wait for the GPU before release. Restore valid descriptors before
    // destroying the visibility views, including when a level is unloaded.
    for (uint32_t i = 0; i < m_ray_frames.count(); ++i)
        m_deferred.bind_ray_visibility(m_targets.lighting_set(i), m_targets.sampled_depth_view(i), m_targets.sampler());
    m_ray_frames.destroy();
}

GBufferMsaaConfig VulkanGameDevice::negotiate_requested_msaa()
{
    if (g_gbuffer_msaa_samples != 2 && g_gbuffer_msaa_samples != 4 && g_gbuffer_msaa_samples != 8)
        return {};
    const auto& physical = m_window.physical();
    const auto& frame = m_window.frame();
    GBufferMsaaConfig negotiated{};
    xr_string error;
    const auto requested = static_cast<VkSampleCountFlagBits>(g_gbuffer_msaa_samples);
    if (m_window.gbuffer_msaa_resolve_available() &&
        negotiate_gbuffer_msaa(physical.handle, physical.properties, VK_FORMAT_R8G8B8A8_UNORM, frame.depth_format(), requested, m_window.image_format_properties(),
            m_window.depth_stencil_resolve_properties(), m_window.create_render_pass2(), negotiated, error, frame.scene_format()))
        return negotiated;
    Msg("! [renderer-vulkan] requested %ux G-buffer MSAA unavailable; using single-sample rendering: %s", g_gbuffer_msaa_samples,
        error.empty() ? "render-pass depth resolve unsupported" : error.c_str());
    return {};
}

bool VulkanGameDevice::initialize_hud_shadow(xr_string& error)
{
    if (m_hud_depth.render_pass())
        return true;
    const auto device = m_window.device();
    const auto get = m_window.device_proc();
    const ShaderModuleDispatch modules{ proc<PFN_vkCreateShaderModule>(device, get, "vkCreateShaderModule"),
        proc<PFN_vkDestroyShaderModule>(device, get, "vkDestroyShaderModule") };
    const auto load = [&](pcstr name, ShaderModule& shader)
    {
        xr_vector<uint8_t> bytes;
        return read_engine_shader(name, bytes, error) && shader.initialize_bytes(device, modules, bytes.data(), bytes.size(), error);
    };
    ShaderModule rigid, skin, fragment;
    if (!load("vk/hud_shadow.vs.spv", rigid) || !load("vk/hud_shadow_skin.vs.spv", skin) || !load("vk/hud_shadow.ps.spv", fragment))
        return false;
    auto& frame = m_window.frame();
    const uint32_t size = std::min(frame.extent().height, SunShadowTargets::SIZE);
    if (!m_hud_depth.initialize(device, frame.depth_format(), uint32_t(frame.image_count()), m_window.physical().memory, m_frame_dispatch, m_buffer_upload.buffer,
            m_create_sampler, m_destroy_sampler, error, frame.image_pool().initialized() ? &frame.image_pool() : nullptr, size))
        return false;
    xr_vector<VkImageView> views;
    for (uint32_t image = 0; image < frame.image_count(); ++image)
        views.push_back(m_hud_depth.view(image));
    if (m_deferred.prepare_hud_shadow(m_hud_depth.render_pass(), m_hud_depth.sampler(), views, rigid.handle(), skin.handle(), fragment.handle(), error))
        return true;
    m_hud_depth.destroy();
    return false;
}

bool VulkanGameDevice::initialize_sun_shadow_targets(xr_string& error)
{
    auto& frame = m_window.frame();
    const auto& physical = m_window.physical();
    FrameImagePool* pool = frame.image_pool().initialized() ? &frame.image_pool() : nullptr;
    const VkFormat previous_format = m_sun_shadows.format();
    VkFormat format = previous_format != VK_FORMAT_UNDEFINED ? previous_format : frame.depth_format();
    uint32_t size = SunShadowTargets::SIZE;
#if defined(XR_PLATFORM_ANDROID)
    constexpr uint32_t preset_size = 1536;
#else
    // Scale the desktop map with the coverage of the selected preset.
    // Keep the default footprint near four centimetres per shadow texel.
    const uint32_t preset_size = g_quality_preset > DEFAULT_VULKAN_QUALITY ? 4096u :
        g_quality_preset == DEFAULT_VULKAN_QUALITY ? 3072u : size;
#endif
    const uint32_t preferred_size = g_sun_map_size ? g_sun_map_size : preset_size;
    const auto& limits = physical.properties.limits;
    if (std::min({ limits.maxImageDimension2D, limits.maxFramebufferWidth, limits.maxFramebufferHeight }) >= preferred_size)
        size = preferred_size;
#if defined(XR_PLATFORM_ANDROID)
    const auto query = m_window.image_format_properties();
    VkImageFormatProperties properties{};
    constexpr auto usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    if (previous_format == VK_FORMAT_UNDEFINED &&
        query &&
        query(physical.handle, VK_FORMAT_D16_UNORM, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL, usage, 0, &properties) == VK_SUCCESS &&
        properties.maxExtent.width >= size &&
        properties.maxExtent.height >= size &&
        (properties.sampleCounts & VK_SAMPLE_COUNT_1_BIT))
    {
        // The primary map is orthographic over 319 m. D16 depth steps are
        // about 5 mm here, well below the receiver bias and a shadow texel.
        format = VK_FORMAT_D16_UNORM;
    }
#endif
    const auto initialize = [&](VkFormat depth, uint32_t extent)
    {
        const auto get_granularity = proc<PFN_vkGetRenderAreaGranularity>(m_window.device(), m_window.device_proc(), "vkGetRenderAreaGranularity");
        return m_sun_shadows.initialize(m_window.device(), depth, static_cast<uint32_t>(frame.image_count()), physical.memory, m_frame_dispatch,
            m_buffer_upload.buffer, m_create_sampler, m_destroy_sampler, error, pool, extent, get_granularity);
    };
    const auto try_format = [&](VkFormat depth)
    {
        if (initialize(depth, size))
            return true;
        if (size == SunShadowTargets::SIZE)
            return false;
        Msg("! [renderer-vulkan] %u sun shadow map unavailable, retrying at %u: %s", size, SunShadowTargets::SIZE, error.c_str());
        return initialize(depth, SunShadowTargets::SIZE);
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
    Msg("[renderer-vulkan] shadow.primary format=%d scene-format=%d size=%u", int(m_sun_shadows.format()), int(frame.depth_format()), m_sun_shadows.size());
    return true;
}

bool VulkanGameDevice::initialize_gbuffer_targets(xr_string& error, const GBufferMsaaConfig* preselected)
{
    m_gbuffer_msaa_request = g_gbuffer_msaa_samples;
    const auto& physical = m_window.physical();
    auto& frame = m_window.frame();
    const auto negotiated = m_gbuffer_msaa_configured ? m_gbuffer_msaa_config : preselected ? *preselected : negotiate_requested_msaa();
    const auto* msaa = negotiated.samples != VK_SAMPLE_COUNT_1_BIT ? &negotiated : nullptr;
    const VkSampleCountFlagBits requested_scene_samples = msaa ? msaa->samples : VK_SAMPLE_COUNT_1_BIT;
    const VkExtent2D presentation_extent = frame.presentation_extent();
    if (frame.scene_samples() != requested_scene_samples && !m_window.recreate_frame(presentation_extent, requested_scene_samples, error))
    {
        if (!msaa || frame.device_lost() || frame.surface_lost())
            return false;
        Msg("! [renderer-vulkan] %ux MSAA scene creation failed; retrying single-sample: %s", g_gbuffer_msaa_samples, error.c_str());
        msaa = nullptr;
        if (!m_window.recreate_frame(presentation_extent, VK_SAMPLE_COUNT_1_BIT, error))
            return false;
    }

    const FrameImageSharing sharing = frame_image_sharing(physical.graphics_present_family, physical.compute_queue_family);
    const auto initialize = [&](const GBufferMsaaConfig* config)
    {
        if (g_use_forward_plus)
            return m_targets.initialize_forward_depth(physical.handle, m_window.device(), frame.extent(), static_cast<uint32_t>(frame.image_count()),
                frame.depth_format(), physical.memory, m_frame_dispatch, m_create_sampler, m_destroy_sampler, error, &frame.image_pool(), false, config, &sharing);
        GBufferCombineRequest trial{};
        if (!config && !PASS_BEGIN_PROBE_ENABLED && physical.gbuffer_counters && g_skip_unused_lighting_depth_io)
        {
            trial.queries = frame.prepare_gbuffer_queries(m_window.device_proc(), physical.gbuffer_counters);
            if (trial.queries)
            {
                constexpr auto color = VK_FORMAT_R8G8B8A8_UNORM;
                const GBufferPassKey base{
                    { color, color, color, frame.depth_format() }
                };
                const uint32_t readers = GBufferReads::Combine | GBufferReads::Water | (effective_local_lights() ? GBufferReads::LocalLights : 0u);
                trial.input = { frame.scene_format(), VK_SAMPLE_COUNT_1_BIT, GBufferReads::for_consumers(readers) };
                trial.measurement = { m_window.device(), base.combined(trial.input), frame.extent() };
                trial.outputs = frame.scene_color_views();
            }
        }
        return m_targets.initialize(physical.handle, m_window.device(), frame.extent(), static_cast<uint32_t>(frame.image_count()), frame.depth_format(),
            physical.memory, m_frame_dispatch, m_create_sampler, m_destroy_sampler, error, &frame.image_pool(), false, config, &sharing, PASS_BEGIN_PROBE_ENABLED,
            trial.queries ? &trial : nullptr);
    };
    if (!initialize(msaa))
    {
        if (!msaa || frame.device_lost() || frame.surface_lost())
            return false;
        Msg("! [renderer-vulkan] %ux G-buffer MSAA target creation failed; retrying single-sample: %s", g_gbuffer_msaa_samples, error.c_str());
        error.clear();
        msaa = nullptr;
        if (frame.scene_samples() != VK_SAMPLE_COUNT_1_BIT && !m_window.recreate_frame(frame.presentation_extent(), VK_SAMPLE_COUNT_1_BIT, error))
            return false;
        if (!initialize(nullptr))
            return false;
    }
    if (physical.gbuffer_counters)
        Msg("[renderer-vulkan] gbuffer.profile setup views=%u msaa=%d probe=%d", unsigned(frame.scene_color_views().size()), int(msaa != nullptr),
            int(PASS_BEGIN_PROBE_ENABLED));
    m_gbuffer_msaa_config = msaa ? negotiated : GBufferMsaaConfig{};
    m_gbuffer_msaa_configured = true;
    Msg("[renderer-vulkan] gbuffer.samples=%u", static_cast<uint32_t>(m_targets.samples()));
    error.clear();
    return true;
}

bool VulkanGameDevice::recreate_swapchain(VkExtent2D extent, xr_string& error, bool recreate_surface)
{
    if (!m_window.device() || !extent.width || !extent.height)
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
    ++m_surface_generation;
    m_history.invalidate();
    m_weather_set = VK_NULL_HANDLE;
    m_deferred.set_forward_weather(VK_NULL_HANDLE);
    const auto previous_samples = m_targets.samples();
    if (m_gbuffer_msaa_request != g_gbuffer_msaa_samples)
        m_gbuffer_msaa_configured = false;
    if (m_gpu_particle_graphics)
        m_gpu_particle_graphics->clear_pipelines();
    m_smoke_draw.reset();
    m_trail_draw.reset();
    bool replace_surface = recreate_surface || m_window.frame().surface_lost();
    if (replace_surface)
    {
        m_gbuffer_msaa_configured = false;
        if (!m_window.frame().request_scene_samples(VK_SAMPLE_COUNT_1_BIT, error))
            return false;
    }
    // The existing frame supplies the attachment formats for a same-surface reset.
    // A replacement surface is negotiated after SDL has created it.
    const bool preselect_msaa = !replace_surface && !m_gbuffer_msaa_configured;
    auto selected_msaa = preselect_msaa ? negotiate_requested_msaa() : GBufferMsaaConfig{};
#if defined(XR_PLATFORM_ANDROID)
    if (!android_presentation_extent(m_scaled_android_window, extent, error))
        return false;
    const VkExtent2D scene_extent = android_scene_extent(extent);
#elif defined(XR_PLATFORM_WINDOWS)
    const VkExtent2D scene_extent = windows_scene_extent(extent);
#else
    const VkExtent2D scene_extent = extent;
#endif
    auto& old_frame = m_window.frame();
    const auto forecast = old_frame.image_pool().forecast_resize(old_frame.extent(), scene_extent, old_frame.presentation_extent(), extent,
        preselect_msaa ? selected_msaa.samples : previous_samples);
    const auto budget = m_window.physical().memory_budget();
    if (!forecast.fits(budget))
    {
        old_frame.image_pool().trim(forecast, budget);
        m_frame_buffer_pool.trim();
    }
    release_visibility_gbuffer();
    for (auto& target : m_visibility_targets)
        release_visibility_targets(target);
    const bool had_ray_frames = m_ray_frames.count() != 0 || m_ray_queries != nullptr;
    const bool had_vsm_frames = m_vsm_frames.count() != 0;
    RayQueryBatch* previous_ray_queries = m_ray_queries;
    RaySurfacePass* previous_indirect_surfaces = m_indirect_surfaces;
    BindlessTextureTable* previous_indirect_alpha = m_indirect_alpha_textures;
    m_targets.release_lighting(m_deferred);
    release_vsm_frames();
    release_screen_ray_frames();
    m_deferred.release_water_sets();
    release_ui_scene_sets();
    for (auto& image : m_local_sets)
        for (auto& set : image)
            m_deferred.release_gbuffer(set);
    m_local_sets.clear();
    m_local_descriptor_buffers.clear();
    m_local_bound_projections.clear();
    release_forward_targets();
    m_postprocess_passes.clear();
    m_spatial_fxaa_passes.clear();
    m_spatial_fxaa_composite_passes.clear();
    m_spatial_fxaa_present_passes.clear();
    m_temporal_upscale_passes.clear();
    m_temporal_upscale = false;
    m_fsr3_upscale_passes.clear();
    m_sun_shaft_passes.clear();
    m_bloom_bright_passes.clear();
    m_bloom_upsample_passes.clear();
    g_frame_generation_available = 0;
    m_fsr3_upscaler.release_swapchain_views();
    if (!m_window.frame().release_swapchain())
    {
        error = "could not release Vulkan framebuffers before scene depth";
        return false;
    }
    m_exposure.destroy();
    m_temporal.destroy();
    m_fsr3_upscaler.reset_for_reinitialize();
    m_generation_requested = frame_generation_requested();
    m_fsr3_upscaler.request_frame_generation(m_generation_requested);
    reset_temporal_sampling();
    m_temporal_jitter_active = false;
    m_hiz.destroy();
    m_object_velocity.destroy();
    m_motion.destroy();
    m_water_targets.destroy();
    m_targets.destroy();
    m_deferred.release_hud_shadow();
    m_hud_depth.destroy();
    m_rain_shadows.destroy();
    // The budget may change while views and framebuffers are retired.
    // Recheck before allocating replacement images. Live leases stay intact.
    old_frame.image_pool().trim(forecast, m_window.physical().memory_budget());
#if defined(XR_PLATFORM_ANDROID) || defined(XR_PLATFORM_WINDOWS)
    const auto recreate = [&]
    {
        return replace_surface ? m_window.recreate_surface(extent, scene_extent, error) : m_window.recreate_frame(extent, scene_extent, error);
    };
#else
    const auto recreate = [&]
    {
        return replace_surface ? m_window.recreate_surface(extent, error) : m_window.recreate_frame(extent, error);
    };
#endif
    const auto recreate_with_surface_recovery = [&]
    {
        if (recreate())
            return true;
        if (replace_surface || !m_window.frame().surface_lost() || m_window.frame().device_lost())
            return false;
        Msg("! [renderer-vulkan] surface lost during swapchain reset; creating a replacement");
        replace_surface = true;
        m_gbuffer_msaa_configured = false;
        return m_window.frame().request_scene_samples(VK_SAMPLE_COUNT_1_BIT, error) && recreate();
    };
    if (preselect_msaa && !m_window.frame().request_scene_samples(selected_msaa.samples, error))
        return false;
    bool msaa_fallback = false;
    if (!recreate_with_surface_recovery())
    {
        if (m_window.frame().scene_samples() == VK_SAMPLE_COUNT_1_BIT || m_window.frame().device_lost() || m_window.frame().surface_lost())
            return false;
        Msg("! [renderer-vulkan] %ux MSAA scene creation failed; retrying single-sample: %s", g_gbuffer_msaa_samples, error.c_str());
        selected_msaa = {};
        if (!m_window.frame().request_scene_samples(selected_msaa.samples, error) || !recreate_with_surface_recovery())
            return false;
        m_gbuffer_msaa_configured = false;
        msaa_fallback = true;
    }

    auto& frame = m_window.frame();
    const auto& physical = m_window.physical();
    if (!initialize_gbuffer_targets(error, msaa_fallback || (preselect_msaa && !replace_surface) ? &selected_msaa : nullptr))
        return false;
    frame.set_frame_generation_ui(Fsr3Upscaler::frame_generation_ui_active_callback, Fsr3Upscaler::register_frame_generation_ui_callback, &m_fsr3_upscaler);
    FrameImagePool* image_pool = frame.image_pool().initialized() ? &frame.image_pool() : nullptr;
    frame.set_frame_observer(gpu_particles_submitted, gpu_particles_completed, this, prepare_frame_resources);
#if defined(XR_PLATFORM_ANDROID)
    Msg("[renderer-vulkan] resolution reset scene=%ux%u presentation=%ux%u", frame.extent().width, frame.extent().height, frame.presentation_extent().width,
        frame.presentation_extent().height);
#endif
    if (m_gpu_particle_graphics)
    {
        m_gpu_particle_graphics->rebind_gbuffer_samples(m_targets.samples());
        m_gpu_particle_graphics_failed = false;
    }
    if (had_ray_frames && !prepare_ray_frames(error))
    {
        Msg("! [renderer-vulkan] RT frame resources unavailable after resize: %s", error.c_str());
        error.clear();
    }
    else if (had_ray_frames)
        m_ray_queries = previous_ray_queries;
    {
        xr_vector<VkImage> sampled_depth;
        for (uint32_t i = 0; i < frame.image_count(); ++i)
            sampled_depth.push_back(m_targets.sampled_depth_image(i));
        if (!frame.attach_postprocess_depth(sampled_depth, error))
            return false;
    }
    if (physical.graphics_queue_flags & VK_QUEUE_COMPUTE_BIT)
    {
        xr_vector<VkImageView> depth_views;
        xr_vector<VkImage> depth_images;
        for (uint32_t i = 0; i < frame.image_count(); ++i)
        {
            depth_views.push_back(m_targets.sampled_depth_view(i));
            depth_images.push_back(m_targets.sampled_depth_image(i));
        }
        if (!m_motion.initialize(physical.handle, m_window.device(), m_window.device_proc(), frame.extent(), depth_views, depth_images, physical.memory,
                m_frame_dispatch, m_pipeline_cache.handle(), physical.features.shaderStorageImageExtendedFormats, error, &frame.image_pool(), true,
                &m_targets.image_sharing()))
        {
            Msg("! [renderer-vulkan] motion vectors unavailable after resize: %s", error.c_str());
            error.clear();
        }
        if (m_motion.ready())
        {
            xr_vector<VkImageView> motion_views;
            xr_vector<VkImage> motion_images;
            for (uint32_t i = 0; i < frame.image_count(); ++i)
            {
                motion_views.push_back(m_motion.view(i));
                motion_images.push_back(m_motion.image(i));
            }
            if (!m_hiz.initialize(physical.handle, m_window.device(), m_window.device_proc(), frame.extent(), depth_views, depth_images, motion_views,
                    motion_images, physical.memory, m_frame_dispatch, m_pipeline_cache.handle(), error, &frame.image_pool(), &m_targets.image_sharing()))
            {
                Msg("! [renderer-vulkan] Hi-Z unavailable after resize: %s", error.c_str());
                error.clear();
            }
        }
    }
    if (m_ray_queries &&
        previous_indirect_surfaces &&
        previous_indirect_alpha &&
        !prepare_indirect_frames(*previous_indirect_surfaces, *previous_indirect_alpha, error))
    {
        Msg("! [renderer-vulkan] indirect frame resources unavailable after resize: %s", error.c_str());
        error.clear();
    }
    if (!initialize_sun_shadow_targets(error))
        return false;
    if (!m_rain_shadows.initialize(m_window.device(), frame.depth_format(), static_cast<uint32_t>(frame.image_count()), physical.memory, m_frame_dispatch,
            m_buffer_upload.buffer, m_create_sampler, m_destroy_sampler, error, image_pool, rain_shadow_target_size(physical.properties.limits),
            proc<PFN_vkGetRenderAreaGranularity>(m_window.device(), m_window.device_proc(), "vkGetRenderAreaGranularity")))
        return false;
    m_local_shadows.destroy();
    if (!m_local_shadows.initialize(m_window.device(), frame.depth_format(), static_cast<uint32_t>(frame.image_count()), physical.memory, m_frame_dispatch,
            m_buffer_upload.buffer, m_create_sampler, m_destroy_sampler, error, physical.properties.limits.minUniformBufferOffsetAlignment, image_pool))
        return false;
    m_local_sets.resize(frame.image_count());
    {
        xr_vector<VkImageView> depth_views;
        xr_vector<VkImage> depth_images;
        for (uint32_t i = 0; i < frame.image_count(); ++i)
        {
            depth_views.push_back(m_targets.scene_depth_view(i));
            depth_images.push_back(m_targets.scene_depth_image(i));
        }
        if (!frame.attach_scene_depth(depth_views, depth_images, error) ||
            !frame.enable_interpass(error) ||
            !m_water_targets.initialize(physical.handle, m_window.device(), frame.scene_format(), frame.extent(), static_cast<uint32_t>(frame.image_count()),
                physical.memory, m_frame_dispatch, m_buffer_upload.buffer, error, false, image_pool, frame.distortion_render_pass(), depth_views))
            return false;
    }
    // A previous optional pipeline failure belongs to the old surface.
    m_level_bindless_failed = false;
    m_deferred.rebind_compatible_render_passes(m_targets.render_pass(), frame.render_pass(), m_sun_shadows.render_pass(), m_local_shadows.render_pass(),
        frame.overlay_render_pass(), m_rain_shadows.render_pass());
    m_deferred.set_local_shadow_graph_pass(m_local_shadows.graph_render_pass(), m_local_shadows.cache_render_pass());
    const bool switch_path = m_deferred.forward_only() != m_targets.depth_only();
    if (switch_path)
    {
        release_level_bindless();
        // The old frame slots have retired. Keep level data available for a
        // switch back, but release masks and projection layers owned by this path.
        release_visibility_scratch();
        if (!m_targets.depth_only())
            release_forward_scratch();
        m_deferred.set_forward_only(m_targets.depth_only());
    }
    if (switch_path || previous_samples != m_targets.samples())
    {
        const auto device = m_window.device();
        const auto get = m_window.device_proc();
        const ShaderModuleDispatch shaders{ proc<PFN_vkCreateShaderModule>(device, get, "vkCreateShaderModule"),
            proc<PFN_vkDestroyShaderModule>(device, get, "vkDestroyShaderModule") };
        DeferredShaderFactory factory;
        if (!factory.rebuild_scene(device, shaders, m_targets.samples(), m_targets.render_pass(), frame.render_pass(), m_deferred, m_shader_resources, error,
                m_local_shadows.render_pass(), frame.lighting_color_render_pass()))
            return false;
        SceneModules modules;
        if (!modules.load(device, shaders, m_window.nvrhi_device(), error) ||
            !m_ui_pass.rebuild_scene_pipelines(frame.render_pass(), modules.scene_vertex.handle(), modules.scene_fragment.handle(), modules.ui_vertex.handle(),
                modules.ui_fragment.handle(), m_targets.samples(), true, error))
            return false;
        m_light_grid.destroy();
        if (!m_targets.depth_only() && (physical.graphics_queue_flags & VK_QUEUE_COMPUTE_BIT))
        {
            ScenePassDispatch dispatch;
            if (!load_scene_pass_dispatch(device, get, dispatch, error))
                return false;
            dispatch.gbuffer_samples = m_targets.samples();
            dispatch.pipeline_cache = m_pipeline_cache.handle();
            if (!m_light_grid.initialize(device, get, frame.render_pass(), m_deferred.gbuffer_layout(), physical.memory, m_buffer_upload.buffer, dispatch, shaders,
                    m_frame_dispatch.cmd_pipeline_barrier, error, frame.lighting_color_render_pass(),
                    vulkan_detailed_diagnostics() && physical.features.fragmentStoresAndAtomics))
            {
                Msg("! [renderer-vulkan] light grid unavailable after MSAA change: %s", error.c_str());
                error.clear();
            }
        }
    }
    if (m_motion.color_attachment_ready())
    {
        xr_vector<VkImageView> velocity_views, geometry_depth_views;
        for (uint32_t i = 0; i < frame.image_count(); ++i)
        {
            velocity_views.push_back(m_motion.view(i));
            geometry_depth_views.push_back(m_targets.depth_view(i));
        }
        if (!m_object_velocity.initialize(m_window.device(), m_window.device_proc(), frame.extent(), frame.depth_format(), velocity_views, geometry_depth_views,
                m_pipeline_cache.handle(), error, m_deferred.material_layout(), m_deferred.storage_layout(),
                physical.features.multiDrawIndirect ? std::max(physical.properties.limits.maxDrawIndirectCount, 1u) : 1u, m_deferred.draw_uniforms(),
                frame.supports_store_none(), m_deferred.scene_dispatch().deferred_pipelines, physical.properties.vendorID,
                m_targets.samples() != VK_SAMPLE_COUNT_1_BIT))
        {
            Msg("! [renderer-vulkan] object velocity unavailable after resize: %s", error.c_str());
            error.clear();
        }
    }
    m_ui_pass.rebind_render_pass(frame.render_pass(), frame.overlay_render_pass(), frame.presentation_render_pass(), frame.composite_render_pass());
    if (!create_ui_scene_sets(error))
        return false;
    if (!m_targets.bind_lighting(m_deferred, error))
        return false;
    m_targets.bind_sun_shadow(m_deferred, m_sun_shadows);
    m_targets.bind_rain_shadow(m_deferred, m_rain_shadows);
    m_targets.prepare_combined_lighting(m_window.frame(), m_deferred, m_shader_resources, m_window.device_proc(), m_sun_shadows, m_rain_shadows);
    const bool resume_vsm = switch_path && Core.Params && strstr(Core.Params, "-vk-vsm") && (physical.graphics_queue_flags & VK_QUEUE_COMPUTE_BIT);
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
    g_frame_generation_available =
        m_window.frame_generation_queues().enabled && !frame.display_output_pass() && (!generation_requested || m_fsr3_upscaler.frame_generation_active()) ? 1 : 0;
#endif
    m_reset_required = false;
    error.clear();
    return true;
}

void VulkanGameDevice::set_level_visibility(const VisibilityPasses* passes, const BindlessTextureTable* materials)
{
    m_visibility_passes = passes;
    m_visibility_materials = materials;
    m_frame.set_visibility_recorder(passes && materials ? record_level_visibility : nullptr, this);
    m_frame.set_visibility_gbuffer_recorder(passes && materials ? draw_level_visibility : nullptr);
    if (!passes)
        release_visibility_scratch();
}

void VulkanGameDevice::release_forward_scratch()
{
    m_textures.release_environment(m_forward_projection_view);
    m_forward_projection_view = VK_NULL_HANDLE;
    m_forward_projection_names.clear();
    m_forward_projection_layers.clear();
    m_forward_level_draws = {};
    m_forward_model_draws = {};
    xr_vector<ForwardLightBlock>{}.swap(m_forward_extra);
}

void VulkanGameDevice::release_visibility_scratch()
{
    release_visibility_gbuffer();
    for (size_t slot = 0; slot < m_visibility_draw_masks.size(); ++slot)
    {
        if (m_visibility_mask_views[slot])
            m_destroy_visibility_mask_view(m_window.device(), m_visibility_mask_views[slot], nullptr);
        m_visibility_mask_views[slot] = VK_NULL_HANDLE;
        m_visibility_draw_masks[slot].destroy();
        m_visibility_filtered[slot].destroy();
    }
    for (auto& target : m_visibility_targets)
        release_visibility_targets(target);
    if (m_visibility_sampler)
        m_destroy_sampler(m_window.device(), m_visibility_sampler, nullptr);
    m_visibility_sampler = VK_NULL_HANDLE;
}

void VulkanGameDevice::release_visibility_targets(VisibilityPasses::Targets& targets)
{
    for (auto* target : { &targets.depth, &targets.base_color, &targets.normals, &targets.surface })
    {
        if (target->view)
            m_frame_dispatch.destroy_image_view(m_window.device(), target->view, nullptr);
        if (target->image)
            m_window.frame().image_pool().release(target->image);
    }
    targets = {};
}

bool VulkanGameDevice::ensure_visibility_targets(uint32_t slot, VkExtent2D extent, xr_string& error)
{
    auto& targets = m_visibility_targets[slot];
    if (targets.extent.width == extent.width && targets.extent.height == extent.height && targets.depth.view)
        return true;
    const auto device = m_window.device();
    const auto physical = m_window.physical().handle;
    auto& pool = m_window.frame().image_pool();
    release_visibility_targets(targets);
    constexpr auto features = VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
    const auto supports = [&](VkFormat format, VkFormatFeatureFlags required)
    {
        VkFormatProperties properties{};
        m_frame_dispatch.get_format_properties(physical, format, &properties);
        return (properties.optimalTilingFeatures & required) == required;
    };
    if (!supports(VK_FORMAT_R32_UINT, features | VK_FORMAT_FEATURE_STORAGE_IMAGE_ATOMIC_BIT) ||
        (!m_targets.depth_only() && !supports(VK_FORMAT_R16G16B16A16_SFLOAT, features)))
    {
        error = "visibility image formats unavailable";
        return false;
    }
    if (!m_visibility_sampler)
    {
        VkSamplerCreateInfo sampler{};
        sampler.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        sampler.minFilter = sampler.magFilter = VK_FILTER_NEAREST;
        sampler.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sampler.addressModeU = sampler.addressModeV = sampler.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        if (m_create_sampler(device, &sampler, nullptr, &m_visibility_sampler) != VK_SUCCESS)
        {
            m_visibility_sampler = VK_NULL_HANDLE;
            error = "visibility sampler creation failed";
            return false;
        }
    }
    const auto create = [&](VisibilityPasses::Target& target, VkFormat format)
    {
        VkImageCreateInfo image{};
        image.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        image.imageType = VK_IMAGE_TYPE_2D;
        image.format = format;
        image.extent = { extent.width, extent.height, 1 };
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
        view.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        if (m_frame_dispatch.create_image_view(device, &view, nullptr, &target.view) == VK_SUCCESS)
            return true;
        target.view = VK_NULL_HANDLE;
        error = "visibility image view creation failed";
        return false;
    };
    if (!create(targets.depth, VK_FORMAT_R32_UINT) ||
        (!m_targets.depth_only() &&
            (!create(targets.base_color, VK_FORMAT_R16G16B16A16_SFLOAT) ||
                !create(targets.normals, VK_FORMAT_R16G16B16A16_SFLOAT) ||
                !create(targets.surface, VK_FORMAT_R16G16B16A16_SFLOAT))))
    {
        release_visibility_targets(targets);
        return false;
    }
    targets.extent = extent;
    targets.id_sampler = m_visibility_sampler;
    // These views and their sampler stay fixed until the slot is resized or
    // destroyed. The visibility pipeline is initialized before target creation.
    const auto sampled = [&](VkImageView view)
    {
        return VkDescriptorImageInfo{ targets.id_sampler, view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    };
    m_visibility_descriptors.write(m_visibility_graphics, slot,
        {
            { 0,      sampled(targets.depth.view) },
            { 1, sampled(targets.base_color.view) },
            { 2,    sampled(targets.normals.view) },
            { 3,    sampled(targets.surface.view) }
    });
    return true;
}

void VulkanGameDevice::record_level_visibility(const FrameRecordingContext& frame, const GpuLevel& level, const float (&mvp)[16], void* user)
{
    auto& self = *static_cast<VulkanGameDevice*>(user);
    if (frame.frame_index >= self.m_visibility_targets.size())
        return;
    auto& selection = self.m_visibility_selection[frame.frame_index];
    selection.reset();
    if (!std::equal(self.m_scene_mvp.begin(), self.m_scene_mvp.end(), mvp) ||
        !self.m_scene_visibility ||
        self.m_targets.samples() != VK_SAMPLE_COUNT_1_BIT ||
        !frame.extent.width ||
        !frame.extent.height ||
        frame.viewport_offset.x ||
        frame.viewport_offset.y)
        return;
    xr_string error;
    const auto commands = level.visibility_camera_commands(frame.frame_index);
    const auto draw_count = commands.range / sizeof(VkDrawIndexedIndirectCommand);
    const auto words = (draw_count + 31) / 32;
    const auto& physical = self.m_window.physical();
    if (!words || draw_count > UINT32_MAX || words > physical.properties.limits.maxTexelBufferElements)
        return;
    selection.reset(static_cast<uint32_t>(draw_count));
    const auto& selected = selection.words();
    for (const auto& draw : self.m_level_draws)
        if (!draw.hud && !draw.instance && std::equal(draw.mvp.begin(), draw.mvp.end(), mvp))
            level.mark_visibility_draws(draw.index, selection);
    if (std::none_of(selected.begin(), selected.end(),
            [](uint32_t word)
            {
                return word != 0;
            }))
        return;
    auto& mask = self.m_visibility_draw_masks[frame.frame_index];
    auto& mask_view = self.m_visibility_mask_views[frame.frame_index];
    const auto bytes = selected.size() * sizeof(uint32_t);
    if (mask_view && mask.size() != bytes)
    {
        self.m_destroy_visibility_mask_view(self.m_window.device(), mask_view, nullptr);
        mask_view = VK_NULL_HANDLE;
        mask.destroy();
    }
    if (!mask_view)
    {
        const auto device = self.m_window.device();
        const auto get = self.m_window.device_proc();
        const auto create_view = proc<PFN_vkCreateBufferView>(device, get, "vkCreateBufferView");
        self.m_destroy_visibility_mask_view = proc<PFN_vkDestroyBufferView>(device, get, "vkDestroyBufferView");
        VkFormatProperties format{};
        self.m_frame_dispatch.get_format_properties(physical.handle, VK_FORMAT_R32_UINT, &format);
        if (!create_view ||
            !self.m_destroy_visibility_mask_view ||
            !(format.bufferFeatures & VK_FORMAT_FEATURE_UNIFORM_TEXEL_BUFFER_BIT) ||
            !mask.initialize(device, bytes, VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, physical.memory,
                self.m_buffer_upload.buffer, error))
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
    const float eye_and_steep[]{ Device.vCameraPosition.x, Device.vCameraPosition.y, Device.vCameraPosition.z,
        (g_steep_parallax ? 1.f : 0.f) + (g_detail_bump ? 0.f : 2.f) };
    if (!self.m_targets.depth_only() && !self.initialize_visibility_gbuffer(error))
    {
        Msg("! [renderer-vulkan] visibility G-buffer pipeline unavailable: %s", error.c_str());
        self.m_frame.set_visibility_recorder(nullptr, nullptr);
        self.m_frame.set_visibility_gbuffer_recorder(nullptr);
        return;
    }
    if (!self.ensure_visibility_targets(frame.frame_index, frame.extent, error))
        return;
    if (self.m_targets.depth_only())
    {
        auto& filtered = self.m_visibility_filtered[frame.frame_index];
        if (filtered.size() != commands.range)
            filtered.destroy();
        if (!filtered.handle() &&
            !filtered.initialize(self.m_window.device(), commands.range, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, physical.memory, self.m_buffer_upload.buffer, error))
            return;
        self.m_visibility_targets[frame.frame_index].filtered = { filtered.handle(), 0, commands.range };
    }
    if (!self.m_visibility_passes->record(frame, level, self.m_visibility_targets[frame.frame_index], camera, eye_and_steep, *self.m_visibility_materials, mask,
            mask_view, self.m_window.frame().image_pool(), self.m_retired, error))
    {
        Msg("! [renderer-vulkan] using conventional geometry for this frame: %s", error.c_str());
        return;
    }
    selection.publish();
}

bool VulkanGameDevice::initialize_visibility_gbuffer(xr_string& error)
{
    if (m_visibility_gbuffer_pipeline)
        return true;
    const auto device = m_window.device();
    const auto get = m_window.device_proc();
    auto& vk = m_visibility_graphics;
    vk = m_deferred.scene_dispatch();
    const auto fail = [&](pcstr message)
    {
        if (error.empty())
            error = message;
        release_visibility_gbuffer();
        return false;
    };
    std::array<VkDescriptorSetLayoutBinding, 4> bindings{};
    for (uint32_t i = 0; i < bindings.size(); ++i)
        bindings[i] = { i, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr };
    VkDescriptorSetLayoutCreateInfo layout{};
    layout.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    layout.bindingCount = static_cast<uint32_t>(bindings.size());
    layout.pBindings = bindings.data();
    if (!m_visibility_descriptors.initialize(rhi_commands::deferredDevice(vk), device, get, layout, FrameContext::FRAMES_IN_FLIGHT, 0))
        return fail("visibility G-buffer descriptor allocation failed");
    const auto descriptor_layout = m_visibility_descriptors.pipelineLayoutBinding();
    VkPipelineLayoutCreateInfo pipeline_layout{};
    pipeline_layout.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pipeline_layout.setLayoutCount = 1;
    pipeline_layout.pSetLayouts = &descriptor_layout;
    if (rhi_commands::createLayout(vk, device, pipeline_layout, &m_visibility_gbuffer_layout, m_visibility_descriptors.ownedLayout()) != VK_SUCCESS)
        return fail("visibility G-buffer pipeline layout creation failed");

    const ShaderModuleDispatch modules{ proc<PFN_vkCreateShaderModule>(device, get, "vkCreateShaderModule"),
        proc<PFN_vkDestroyShaderModule>(device, get, "vkDestroyShaderModule") };
    const auto load = [&](pcstr name, ShaderModule& shader)
    {
        xr_vector<uint8_t> bytes;
        return read_engine_shader(name, bytes, error) && shader.initialize_bytes(device, modules, bytes.data(), bytes.size(), error);
    };
    ShaderModule vertex, fragment;
    if (!load("vk/visibility_gbuffer.vs.spv", vertex) ||
        !load("vk/visibility_gbuffer.ps.spv", fragment) ||
        !m_deferred.create_visibility_gbuffer_pipeline(m_targets.render_pass(), m_visibility_gbuffer_layout, vertex.handle(), fragment.handle(),
            m_visibility_gbuffer_pipeline, error))
        return fail("visibility G-buffer pipeline creation failed");
    return true;
}

void VulkanGameDevice::draw_level_visibility(const FrameRecordingContext& frame, void* user)
{
    auto& self = *static_cast<VulkanGameDevice*>(user);
    if (frame.frame_index >= self.m_visibility_selection.size() || !self.m_visibility_selection[frame.frame_index].ready())
        return;
    self.m_visibility_selection[frame.frame_index].reset();
    const auto& targets = self.m_visibility_targets[frame.frame_index];
    if (targets.extent.width != frame.extent.width || targets.extent.height != frame.extent.height)
        return;

    const auto set = self.m_visibility_descriptors.binding(frame.frame_index);
    self.m_deferred.draw_visibility_gbuffer(frame, self.m_visibility_gbuffer_pipeline, self.m_visibility_gbuffer_layout, set);
}

void VulkanGameDevice::release_visibility_gbuffer()
{
    const auto device = m_window.device();
    const auto& vk = m_visibility_graphics;
    if (m_visibility_gbuffer_pipeline)
        rhi_commands::destroyPipeline(vk, device, m_visibility_gbuffer_pipeline);
    if (m_visibility_gbuffer_layout)
        rhi_commands::destroyLayout(vk, device, m_visibility_gbuffer_layout);
    m_visibility_descriptors.clear();
    m_visibility_gbuffer_pipeline = VK_NULL_HANDLE;
    m_visibility_gbuffer_layout = VK_NULL_HANDLE;
    m_visibility_graphics = {};
    for (auto& selection : m_visibility_selection)
        selection.reset();
}

bool VulkanGameDevice::prepare_for_reset(xr_string& error)
{
    if (!m_window.device())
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
    m_model_draws.clear();
    m_shadow_model_draws.clear();
    m_shadow_draw_lookup.clear();
    m_particle_draws.clear();
    m_level_draws.clear();
    m_level_draw_lookup.clear();
    m_current_level = nullptr;
    m_hud_history.finish(0);
    m_motion.reset_history();
    m_object_motion.reset();
    m_exposure.reset_history();
    reset_temporal_sampling();
    m_ui.setup_states();
    error.clear();
    return true;
}

void VulkanGameDevice::save_pipeline_cache()
{
    if (!m_pipeline_cache.handle() || !FS.path_exist("$app_data_root$"))
        return;
    uint64_t shader_fingerprint = 0;
    xr_string fingerprint_error;
    if (!shader_asset_fingerprint(shader_fingerprint, fingerprint_error))
    {
        Msg("! [renderer-vulkan] pipeline cache save skipped: %s", fingerprint_error.c_str());
        return;
    }
    const auto bytes = m_pipeline_cache.snapshot(shader_fingerprint);
    if (bytes.empty())
        return;
    string_path destination;
    FS.update_path(destination, "$app_data_root$", "vulkan-pipelines.cache");
    if (IWriter* writer = FS.w_open(destination))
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
    m_detail_wind_animation = {};
    m_current_detail_wind = m_previous_detail_wind = {};
    g_frame_generation_available = 0;
    if (m_window.device())
        R_ASSERT2(wait_idle(), "Vulkan shutdown requires completed frames");
    set_level_visibility(nullptr, nullptr);
    m_frame.set_compute_recorder(nullptr, nullptr);
    m_window.frame().set_frame_observer(nullptr, nullptr, nullptr);
    m_smoke_draw.reset();
    m_smoke_noise.reset();
    m_smoke_compute.reset();
    m_trail_draw.reset();
    release_trail_texture();
    m_trail_manager.clear();
    m_trail_enabled = m_trail_failed = false;
    m_smoke_controller.reset();
    m_smoke_recorded = {};
    m_smoke_initialized = m_smoke_failed = false;
    m_fog_pipeline_failed = false;
    m_gpu_particle_graphics.reset();
    m_gpu_particle_graphics_failed = false;
    m_gpu_particle_materials.clear(m_textures, m_deferred);
    m_gpu_particle_catalog.reset();
    m_gpu_particle_emitters.reset();
    m_gpu_particles.reset();
    m_particle_forward_uploads = {};
    m_frame_buffer_pool.reset();
    m_gpu_particle_recorded = {};
    m_gpu_particle_pending = {};
    m_gpu_particle_failed = false;
    m_gpu_particle_diagnostics.reset();
    m_gpu_collision_recorded = {};
    m_gpu_collision_uploaded = false;
    m_gpu_collision.clear();
    save_pipeline_cache();
    m_ui.DestroyUIGeom();
    R_ASSERT2(wait_idle(), "Vulkan UI shutdown requires completed descriptor leases");
    m_screenshot_buffer.destroy();
    m_screenshot_requested = m_screenshot_ready = m_readback_enabled = false;
    m_model_draws.clear();
    m_shadow_model_draws.clear();
    m_shadow_draw_lookup.clear();
    m_particle_draws.clear();
    m_level_draws.clear();
    m_level_draw_lookup.clear();
    m_current_level = nullptr;
    m_scene_visibility = false;
    m_postprocess_passes.clear();
    m_spatial_fxaa_passes.clear();
    m_spatial_fxaa_composite_passes.clear();
    m_spatial_fxaa_present_passes.clear();
    m_temporal_upscale_passes.clear();
    m_temporal_upscale = false;
    m_fsr3_upscale_passes.clear();
    m_sun_shaft_passes.clear();
    m_bloom_bright_passes.clear();
    m_bloom_upsample_passes.clear();
    for (auto view : m_color_map_views)
        if (view)
            m_textures.release_environment(view);
    std::fill_n(m_color_map_views, std::size(m_color_map_views), VK_NULL_HANDLE);
    for (auto& name : m_active_map_names)
        name.clear();
    m_targets.release_lighting(m_deferred);
    release_vsm_frames();
    release_ray_frames();
    m_light_grid.destroy();
    m_deferred.release_water_sets();
    release_ui_scene_sets();
    release_forward_targets();
    release_level_glows();
    m_textures.destroy();
    m_fsr3_upscaler.release_swapchain_views();
    if (m_window.device())
        m_window.frame().release_swapchain();
    m_exposure.destroy();
    m_temporal.destroy();
    m_fsr3_upscaler.destroy();
    reset_temporal_sampling();
    m_temporal_jitter_active = false;
    m_hiz.destroy();
    m_object_velocity.destroy();
    m_motion.destroy();
    m_water_targets.destroy();
    m_targets.destroy();
    m_gbuffer_msaa_config = {};
    m_gbuffer_msaa_configured = false;
    for (auto& image : m_local_sets)
        for (auto& set : image)
            m_deferred.release_gbuffer(set);
    m_local_sets.clear();
    m_local_descriptor_buffers.clear();
    m_local_bound_projections.clear();
    m_local_shadows.destroy();
    m_deferred.release_hud_shadow();
    m_hud_depth.destroy();
    m_rain_shadows.destroy();
    m_sun_shadows.destroy();
    for (auto& buffer : m_level_indirect_buffers)
        buffer.destroy();
    m_level_indirect_allocation_failed = false;
    release_level_bindless();
    m_ui_pass.destroy();
    m_deferred.destroy();
    m_pipeline_cache.destroy();
    m_shader_resources.destroy();
    m_ray_device = {};
    m_frame_dispatch.targets = {};
    if (m_texture_dispatch.timeline.lists)
        m_texture_dispatch.timeline.lists->take();
    m_window.destroy();
#if defined(XR_PLATFORM_ANDROID)
    if (m_scaled_android_window)
    {
        xr_string ignored;
        if (!reset_android_buffer_extent(m_scaled_android_window, ignored))
            Msg("! [renderer-vulkan] restore Android buffer geometry: %s", ignored.c_str());
        m_scaled_android_window = nullptr;
    }
#endif
    m_frame_dispatch = {};
    m_texture_dispatch = {};
    m_buffer_upload = {};
    m_create_sampler = nullptr;
    m_destroy_sampler = nullptr;
    m_reset_required = false;
}
} // namespace xray::render::vulkan
