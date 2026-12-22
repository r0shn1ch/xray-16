#pragma once

#include <cstdint>
#include "RenderPolicy.h"
#include "Include/xrRender/QualityPresets.hpp"
#include "SlidingWindows.h"
#include "xrCommon/xr_string.h"
#include "xrCommon/xr_sstream.h"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace xray::render::vulkan
{
bool vulkan_detailed_diagnostics();
inline int g_use_light_grid = 1;
inline int g_use_forward_plus = 0;

inline bool vulkan_diagnostic_sample(uint32_t frame)
{
    return vulkan_detailed_diagnostics() && frame % 60u == 0;
}

// Values exposed through the game's renderer console. The Vulkan renderer
// reads these every frame, so the UI and saved user config share one state.
#if defined(XR_PLATFORM_ANDROID)
inline constexpr unsigned DEFAULT_VULKAN_QUALITY = 1;
#else
inline constexpr unsigned DEFAULT_VULKAN_QUALITY = 2;
#endif
inline constexpr int PRESET_ANISOTROPY[]{ 1, 1, 4, 8, 16 };
inline constexpr uint32_t PRESET_SUN_SHAFT_SAMPLES[]{ 8, 12, 16, 24, 32 };
inline constexpr uint32_t PRESET_AO_DIRECTIONS[]{ 4, 8, 8, 12, 16 };
inline constexpr float PRESET_DETAIL_SPACING[]{ 1.f, .75f, .5f, .375f, .25f };
static_assert(std::size(QualityPresets) == RENDER_QUALITIES.size() + 1);
static_assert(std::size(PRESET_ANISOTROPY) == RENDER_QUALITIES.size());
static_assert(std::size(PRESET_DETAIL_SPACING) == RENDER_QUALITIES.size());
static_assert(std::size(PRESET_AO_DIRECTIONS) == RENDER_QUALITIES.size());
static_assert(std::size(PRESET_SUN_SHAFT_SAMPLES) == RENDER_QUALITIES.size());
inline constexpr int MAX_DETAIL_RADIUS = RENDER_QUALITIES.back().detail_distance;
inline constexpr int MAX_TEXTURE_ANISOTROPY = 16;
inline uint32_t g_quality_preset = DEFAULT_VULKAN_QUALITY;
inline int g_detail_shadow_radius = 0;
inline int g_detail_radius = RENDER_QUALITIES[DEFAULT_VULKAN_QUALITY].detail_distance;
inline float g_detail_spacing = PRESET_DETAIL_SPACING[DEFAULT_VULKAN_QUALITY];
inline int g_tessellation_enabled = 0;
inline int g_legacy_level_lights = 0;
inline int g_detail_update_cells = RENDER_QUALITIES[DEFAULT_VULKAN_QUALITY].detail_updates;
inline int g_texture_anisotropy = PRESET_ANISOTROPY[DEFAULT_VULKAN_QUALITY];
inline float g_texture_mip_bias = 0.f;
inline float g_detail_prepare_ms = 2.f;
inline float g_ssa_discard = 3.5f;
inline float g_geometry_lod_scale = DEFAULT_GEOMETRY_LOD;
inline float g_skeleton_lod_threshold = 64.f;
inline int g_steep_parallax = 0;
inline int g_soft_water = 1;
inline int g_soft_particles = 1;
inline int g_volumetric_smoke = 1;
inline int g_detail_bump = 1;
inline int g_dynamic_wet_surfaces = 1;
inline float g_dynamic_wet_surfaces_near = 5.f;
inline float g_dynamic_wet_surfaces_far = 20.f;
inline int g_dynamic_wet_surfaces_resolution = 256;
inline float g_light_fade = .5f;
inline float g_local_shadow_quality = 1.f;
inline int g_point_shadow_budget = RENDER_QUALITIES[DEFAULT_VULKAN_QUALITY].point_shadows;
inline int g_spot_shadow_budget = RENDER_QUALITIES[DEFAULT_VULKAN_QUALITY].spot_shadows;
inline uint32_t g_water_waves_enabled = 0;
inline int g_ros_ray_budget = 128;
inline float g_hemi_sky_scale = .08f;
inline float g_hemi_light_scale = .2f, g_hemi_light_flow = .1f, g_hemi_smooth = 1.f;
inline float g_ambient_scale = 1.f;
inline float g_hemisphere_scale = 1.f;
inline float g_sun_scale = 1.f;
inline int g_sun_enabled = 1;
inline uint32_t g_sun_shadows_enabled = 1;

struct MobileVulkanQuality
{
    int sun_shadows = -1;
    int local_shadows = -1;
    bool disable_local_lights = false;
    int grass_radius = -1;
    int particle_draw_percent = 100;
    bool disable_ao = false;
    int antialiasing = -1;
    int anisotropy = -1;
    int volumetric_lights = -1;
    int frame_generation = -1;
};

inline MobileVulkanQuality g_mobile_vulkan_quality;

inline MobileVulkanQuality parse_mobile_vulkan_quality(const char* parameters)
{
    MobileVulkanQuality quality;
    xr_istringstream input(parameters ? parameters : "");
    xr_string option, value;
    while (input >> option)
    {
        if (option.rfind("-android-vk-", 0) != 0 || !(input >> value))
            continue;
        int number = 0;
        const char* end = value.data() + value.size();
        const auto result = std::from_chars(value.data(), end, number);
        if (result.ec != std::errc{} || result.ptr != end || number < 0)
            continue;
        if (option == "-android-vk-sun-shadows" && number <= 1)
            quality.sun_shadows = number;
        else if (option == "-android-vk-local-shadows" && number <= 2)
            quality.local_shadows = number;
        else if (option == "-android-vk-local-lights" && number == 0)
            quality.disable_local_lights = true;
        else if (option == "-android-vk-grass" && number <= MAX_DETAIL_RADIUS)
            quality.grass_radius = number;
        else if (option == "-android-vk-particles" && number <= 100)
            quality.particle_draw_percent = number;
        else if (option == "-android-vk-occlusion" && number == 0)
            quality.disable_ao = true;
        else if (option == "-android-vk-antialiasing" && number <= 1)
            quality.antialiasing = number;
        else if (option == "-android-vk-anisotropy" && number >= 1 && number <= MAX_TEXTURE_ANISOTROPY)
            quality.anisotropy = number;
        else if (option == "-android-vk-volumetric" && number <= 1)
            quality.volumetric_lights = number;
        else if (option == "-android-vk-frame-generation" && number <= 1)
            quality.frame_generation = number;
    }
    return quality;
}

inline bool sun_shadow_draws_enabled(const char* command_line)
{
    const auto setting = g_mobile_vulkan_quality.sun_shadows;
    return g_sun_enabled && (setting < 0 ? g_sun_shadows_enabled : setting != 0) && (!command_line || !std::strstr(command_line, "-vk-no-sun-shadows"));
}

inline int g_tonemap_enabled = 1;
inline int g_level_bindless_indirect = 1;
inline int g_level_bindless_stable_records = 1;
inline float g_tonemap_middlegray = 1.f;
inline float g_tonemap_amount = .7f;
inline float g_tonemap_adaptation_speed = 1.5f;
inline float g_tonemap_low_luminance = .0001f;
inline float g_wallmark_ttl = 50.f;
inline float g_bloom_intensity = 0.f;
inline int g_hdr10_enabled = 0;
inline int g_hdr10_output_available = 0;
inline float g_hdr_paper_white_nits = 203.f;
inline float g_hdr_peak_nits = 1000.f;
inline float g_hdr_black_nits = 0.f;
inline int g_hdr_calibration_pattern = 0;
inline float g_bloom_threshold = .72f;
inline float g_bloom_mip = 4.f;
inline float g_bloom_knee = .12f;
inline int g_bloom_fast = 0;
inline constexpr float DEFAULT_LEGACY_BLOOM_THRESHOLD = .00001f;
inline float g_legacy_bloom_threshold = DEFAULT_LEGACY_BLOOM_THRESHOLD;
inline float g_legacy_bloom_kernel_g = 3.f;
inline float g_legacy_bloom_kernel_b = .7f;
inline float g_legacy_bloom_kernel_scale = .7f;
inline float g_legacy_bloom_speed = 100.f;
inline float g_ao_strength = 0.75f;
inline int g_skip_unused_lighting_depth_io = 1;
// Quality ids match the original menu. Auto follows the current preset.
inline constexpr uint32_t AUTO_QUALITY = 5;
inline uint32_t g_ao_quality_id = AUTO_QUALITY;
inline uint32_t g_ao_mode = 1;
inline uint32_t g_sun_quality = 1;
inline uint32_t g_sun_map_size = 0;

inline uint32_t ao_directions_override()
{
    return g_ao_quality_id == AUTO_QUALITY ? 0u : g_ao_quality_id * 4u;
}

inline int g_dof_enabled = 0;
inline float g_dof_strength = 0.f;
inline float g_dof_focus = 2.5f;

struct OptionalDofValue
{
    float value;
    bool specified{};
};

inline OptionalDofValue g_dof_kernel{ 5.f }, g_dof_sky{ 30.f };
inline float g_motion_blur_strength = 0.f;
inline float g_sun_shafts_strength = 1.f;
inline uint32_t g_shaft_quality_id = AUTO_QUALITY;

inline uint32_t sun_shaft_samples_override()
{
    return g_shaft_quality_id == AUTO_QUALITY ? 0u : g_shaft_quality_id * 8u;
}

inline float effective_sun_shafts_strength()
{
    return g_shaft_quality_id ? g_sun_shafts_strength : 0.f;
}

inline int g_volumetric_lights_enabled = 1;

inline int effective_detail_radius()
{
    const int setting = g_mobile_vulkan_quality.grass_radius;
    return setting < 0 ? g_detail_radius : setting;
}

inline int effective_local_shadow_budget(int preset_budget)
{
    const int setting = g_mobile_vulkan_quality.local_shadows;
    return setting < 0 ? preset_budget : setting;
}

inline float effective_ao_strength()
{
    return g_mobile_vulkan_quality.disable_ao || !g_ao_mode || !g_ao_quality_id ? 0.f : g_ao_strength;
}

inline bool effective_local_lights()
{
    return !g_mobile_vulkan_quality.disable_local_lights;
}

inline int effective_texture_anisotropy()
{
    const int setting = g_mobile_vulkan_quality.anisotropy;
    return setting < 0 ? g_texture_anisotropy : setting;
}

inline int effective_volumetric_lights()
{
    const int setting = g_mobile_vulkan_quality.volumetric_lights;
    return setting < 0 ? g_volumetric_lights_enabled : setting;
}

inline int g_ray_shadows_enabled = 0;
// Older profiles always stored a nonzero intensity, even with ray tracing off.
inline int g_rtgi_enabled = 0;
inline float g_rtgi_strength = 1.f;
inline int g_rtgi_available = 0;
// Requested G-buffer MSAA sample count (0 disables MSAA). This setting is
// latched when the Vulkan game device is created.
inline uint32_t g_gbuffer_msaa_samples = 1;
// Independent of desktop MSAA: off, FXAA, or temporal color resolve.
inline uint32_t g_antialiasing = 0;

inline uint32_t effective_antialiasing()
{
    const int setting = g_mobile_vulkan_quality.antialiasing;
    return setting < 0 ? g_antialiasing : uint32_t(setting);
}

// Scene reconstruction at presentation resolution: bilinear, cubic or temporal.
inline uint32_t g_spatial_upscaler = 0;
inline uint32_t g_render_scale_percent = 0;
// Optional FSR 3 frame interpolation (requires the FSR upscaler and dedicated Vulkan queues).
inline uint32_t g_frame_generation = 0;
// Read-only menu capability: the build and selected Vulkan device expose the required queue roles.
inline int g_frame_generation_available = 0;

inline uint32_t effective_spatial_upscaler()
{
    return g_mobile_vulkan_quality.frame_generation == 1 ? 3u : g_spatial_upscaler;
}

inline bool frame_generation_requested()
{
    const int setting = g_mobile_vulkan_quality.frame_generation;
    return (setting < 0 ? g_frame_generation != 0 : setting == 1) && effective_spatial_upscaler() == 3;
}

// The console, options preview and command-line fallback share a single set
// of defaults. Game-specific legacy settings come from rspec_*.ltx.
template <typename Apply>
inline void visit_vulkan_quality(unsigned preset, const Apply& apply)
{
    preset = std::min<unsigned>(preset, RENDER_QUALITIES.size() - 1);
    const auto& quality = render_quality(preset);
    const bool advanced = preset >= 2;
    apply("r_vk_sun_shadows", g_sun_shadows_enabled, preset != 0);
    apply("r2_sun_shafts", g_shaft_quality_id, advanced ? preset - 1 : 0);
    apply("r_vk_sun_shafts_strength", g_sun_shafts_strength, 1.f);
    apply("r2_sun_quality", g_sun_quality, preset / 2);
    apply("r2_smap_size", g_sun_map_size, 0);
    apply("r2_ls_squality", g_local_shadow_quality, advanced ? 1.f : (preset ? .75f : .5f));
    apply("r2_slight_fade", g_light_fade, .5f);
    apply("r_vk_detail_shadow_radius", g_detail_shadow_radius, 0);
    apply("r3_dynamic_wet_surfaces", g_dynamic_wet_surfaces, preset != 0);
    apply("r2_volumetric_lights", g_volumetric_lights_enabled, advanced);
    apply("r2_detail_bump", g_detail_bump, advanced);
    apply("r2_steep_parallax", g_steep_parallax, advanced);
    apply("r2_soft_particles", g_soft_particles, advanced);
    apply("r2_soft_water", g_soft_water, advanced);
    apply("r3_volumetric_smoke", g_volumetric_smoke, preset >= 3);
    apply("r2_dof_enable", g_dof_enabled, advanced);
    apply("r2_ssao_mode", g_ao_mode, 1);
    apply("r2_ssao", g_ao_quality_id, advanced ? preset - 1 : 0);
    apply("r_vk_aa", g_antialiasing, 0);
    apply("r3_msaa", g_gbuffer_msaa_samples, 1);
    apply("r4_enable_tessellation", g_tessellation_enabled, 0);
    apply("r_vk_water_waves", g_water_waves_enabled, 0);
    apply("r_vk_bloom_intensity", g_bloom_intensity, 0.f);
    apply("r_vk_motion_blur", g_motion_blur_strength, 0.f);
    apply("r_vk_upscaler", g_spatial_upscaler, 0);
    apply("r_vk_frame_generation", g_frame_generation, 0);
    apply("r_vk_hdr10", g_hdr10_enabled, 0);
    apply("r_vk_ray_shadows", g_ray_shadows_enabled, 0);
    apply("r_vk_rtgi", g_rtgi_enabled, 0);
    apply("r_vk_rtgi_strength", g_rtgi_strength, 1.f);
    apply("r__detail_radius", g_detail_radius, quality.detail_distance);
    apply("r__detail_density", g_detail_spacing, PRESET_DETAIL_SPACING[preset]);
    apply("r_vk_detail_update_cells", g_detail_update_cells, quality.detail_updates);
    apply("r_vk_point_shadows", g_point_shadow_budget, quality.point_shadows);
    apply("r_vk_spot_shadows", g_spot_shadow_budget, quality.spot_shadows);
    apply("r__tf_aniso", g_texture_anisotropy, PRESET_ANISOTROPY[preset]);
    apply("r__geometry_lod", g_geometry_lod_scale, std::max(.5f, preset * .25f));
    apply("r__wallmark_ttl", g_wallmark_ttl, 20.f + 10.f * preset);
}

inline void set_vulkan_quality(unsigned preset)
{
    g_quality_preset = std::min<unsigned>(preset, RENDER_QUALITIES.size() - 1);
    visit_vulkan_quality(g_quality_preset, [](const char*, auto& setting, auto value) { setting = value; });
    g_dof_strength = g_dof_enabled ? 1.f : 0.f;
    g_ao_strength = g_ao_quality_id ? .75f : 0.f;
}

// Interpret explicit command-line overrides as defaults. The saved user
// config and subsequent changes in the game own these settings.
inline void apply_vulkan_launch_settings(const char* parameters)
{
    if (!parameters)
        return;
    xr_istringstream input(parameters);
    xr_string token, value;
    while (input >> token)
    {
        if (token == "-android-mobile-preset" && input >> value)
        {
            const int preset = get_token_id(QualityPresets, value.c_str());
            if (preset >= 0)
                set_vulkan_quality(static_cast<unsigned>(preset));
        }
        else if ((token == "-vk-detail-distance" || token == "-vk-anisotropy") && input >> value)
        {
            char* end = nullptr;
            const long distance = std::strtol(value.c_str(), &end, 10);
            if (end != value.c_str() && !*end)
            {
                if (token == "-vk-detail-distance")
                    g_detail_radius = int(std::clamp<long>(distance, 0, MAX_DETAIL_RADIUS));
                else
                    g_texture_anisotropy = int(std::clamp<long>(distance, 1, MAX_TEXTURE_ANISOTROPY));
            }
        }
        else if (token == "-vk-msaa" && input >> value)
        {
            char* end = nullptr;
            const long samples = std::strtol(value.c_str(), &end, 10);
            if (end != value.c_str() && !*end && (samples == 0 || samples == 1 || samples == 2 || samples == 4 || samples == 8))
                g_gbuffer_msaa_samples = samples == 0 ? 1u : static_cast<uint32_t>(samples);
        }
        else if (token == "-vk-ambient-scale" || token == "-vk-hemi-scale" || token == "-vk-sun-scale")
        {
            if (!(input >> value))
                break;
            char* end = nullptr;
            const float scale = std::strtof(value.c_str(), &end);
            if (end != value.c_str() && !*end && std::isfinite(scale))
                (token == "-vk-ambient-scale" ? g_ambient_scale : token == "-vk-hemi-scale" ? g_hemisphere_scale : g_sun_scale) = std::clamp(scale, 0.f, 3.f);
        }
        else if (token == "-vk-no-tonemap")
            g_tonemap_enabled = 0;
    }
}
} // namespace xray::render::vulkan
