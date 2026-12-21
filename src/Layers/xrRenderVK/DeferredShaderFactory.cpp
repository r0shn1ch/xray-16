#include "xrEngine/stdafx.h"
#include "xrCommon/xr_to_string.h"
#include "DeferredShaderFactory.h"
#include "DeferredShaders.h"
#include "DeferredAlphaTestShaders.h"
#include "WeatherShaders.h"
#include "ShadowShaders.h"
#include "LocalLightShaders.h"
#include "WaterShaders.h"
#include "DistortionShaders.h"
#include "VulkanGameShaders.h"
#include "xrCommon/xr_vector.h"
#include <algorithm>

namespace xray::render::vulkan
{
namespace
{
bool read_shader_file(pcstr path, xr_vector<uint8_t>& bytes)
{
    IReader* reader = FS.r_open(path);
    if (!reader)
        return false;
    const auto* begin = static_cast<const uint8_t*>(reader->pointer());
    bytes.clear();
    if (reader->length())
        bytes.assign(begin, begin + reader->length());
    FS.r_close(reader);
    return true;
}
} // namespace

bool read_engine_shader(const xr_string& name, xr_vector<uint8_t>& bytes, xr_string& error)
{
    xr_string relative = name;
    std::replace(relative.begin(), relative.end(), '/', '\\');
    string_path path;
    if (!FS.exist(path, "$game_shaders$", relative.c_str()))
    {
        error = "missing game shader resource: " + name;
        return false;
    }
    if (!read_shader_file(path, bytes))
    {
        error = "could not open game shader resource: " + name;
        return false;
    }
    error.clear();
    return true;
}

void configure_engine_shader_resources(VkDevice device, const ShaderModuleDispatch& dispatch, GameShaderResources& resources, bool geometry_supported,
    bool tessellation_supported)
{
    GameShaderResources::Source bundled_source;
#if defined(XR_PLATFORM_ANDROID)
    const FS_Path* shader_path = FS.get_path("$game_shaders$");
    if (shader_path && shader_path->m_Overlay)
    {
        const xr_string overlay_root = shader_path->m_Overlay;
        bundled_source = [overlay_root](const xr_string& name, xr_vector<uint8_t>& bytes, xr_string& reason)
        {
            xr_string relative = name;
            std::replace(relative.begin(), relative.end(), '/', '\\');
            if (relative.empty() ||
                relative.front() == '\\' ||
                relative.find(':') != xr_string::npos ||
                relative.find("..") != xr_string::npos ||
                relative.find('\0') != xr_string::npos)
            {
                reason = "invalid bundled shader path: " + name;
                return false;
            }
            string_path path;
            strconcat(sizeof(path), path, overlay_root.c_str(), relative.c_str());
            if (!read_shader_file(path, bytes))
            {
                reason = "could not open bundled game shader resource: " + name;
                return false;
            }
            reason.clear();
            return true;
        };
    }
#endif
    resources.configure(device, dispatch, read_engine_shader, geometry_supported, tessellation_supported, std::move(bundled_source));
}

bool DeferredShaderFactory::create(VkDevice device, const ShaderModuleDispatch& shader_dispatch, const ScenePassDispatch& pass_dispatch,
    VkRenderPass geometry_pass, VkRenderPass light_pass, DeferredPass& pass, GameShaderResources& resources, xr_string& error, VkRenderPass shadow_pass,
    VkRenderPass local_shadow_pass, VkRenderPass auxiliary_shadow_pass, VkRenderPass color_lighting_pass)
{
    return build(device, shader_dispatch, &pass_dispatch, pass_dispatch.gbuffer_samples, geometry_pass, light_pass, pass, resources, error, shadow_pass,
        local_shadow_pass, auxiliary_shadow_pass, color_lighting_pass);
}

bool DeferredShaderFactory::rebuild_scene(VkDevice device, const ShaderModuleDispatch& shader_dispatch, VkSampleCountFlagBits samples,
    VkRenderPass geometry_pass, VkRenderPass light_pass, DeferredPass& pass, GameShaderResources& resources, xr_string& error, VkRenderPass local_shadow_pass,
    VkRenderPass color_lighting_pass)
{
    return build(device, shader_dispatch, nullptr, samples, geometry_pass, light_pass, pass, resources, error, VK_NULL_HANDLE, local_shadow_pass,
        VK_NULL_HANDLE, color_lighting_pass);
}

bool DeferredShaderFactory::build(VkDevice device, const ShaderModuleDispatch& shader_dispatch, const ScenePassDispatch* initial_dispatch,
    VkSampleCountFlagBits samples, VkRenderPass geometry_pass, VkRenderPass light_pass, DeferredPass& pass, GameShaderResources& resources, xr_string& error,
    VkRenderPass shadow_pass, VkRenderPass local_shadow_pass, VkRenderPass auxiliary_shadow_pass, VkRenderPass color_lighting_pass)
{
    ShaderModule vertex, fragment, alpha_test_fragment, transparent_fragment, light_vertex, light_fragment, weather_fragment;
    ShaderModule multisampled_light_fragment, multisampled_weather_fragment;
    ShaderModule shadow_vertex, shadow_opaque, shadow_cutout, shadow_skin, shadow_detail, detail_cutout;
    ShaderModule local_light, multisampled_local_light, water, water_environment;
    auto geometry = shader_dispatch;
    if (initial_dispatch ? initial_dispatch->buffered_draws : pass.draw_uniforms() != nullptr)
        geometry.draw_uniform_set = 1;
    // The basic vertex is also used by water, with its own set 1. Its
    // transform fits the native 64-byte range on every device.
    if (!vertex.initialize(device, shader_dispatch, deferred_shaders::GBufferVertex, sizeof(deferred_shaders::GBufferVertex), error) ||
        !fragment.initialize(device, geometry, deferred_shaders::GBufferFragment, sizeof(deferred_shaders::GBufferFragment), error) ||
        !alpha_test_fragment.initialize(device, geometry, deferred_shaders::GBufferAlphaTestFragment, sizeof(deferred_shaders::GBufferAlphaTestFragment), error) ||
        !transparent_fragment.initialize(device, geometry, game_shaders::TransparentFragment, sizeof(game_shaders::TransparentFragment), error) ||
        !light_vertex.initialize(device, shader_dispatch, deferred_shaders::LightVertex, sizeof(deferred_shaders::LightVertex), error) ||
        !light_fragment.initialize(device, shader_dispatch, deferred_shaders::LightFragment, sizeof(deferred_shaders::LightFragment), error) ||
        !multisampled_light_fragment.initialize(device, shader_dispatch, deferred_shaders::LightFragmentMsaa, sizeof(deferred_shaders::LightFragmentMsaa), error) ||
        !weather_fragment.initialize(device, shader_dispatch, pass.forward_only() ? weather_shaders::ForwardSky : weather_shaders::Fragment,
            pass.forward_only() ? sizeof(weather_shaders::ForwardSky) : sizeof(weather_shaders::Fragment), error) ||
        !multisampled_weather_fragment.initialize(device, shader_dispatch, weather_shaders::FragmentMsaa, sizeof(weather_shaders::FragmentMsaa), error) ||
        (shadow_pass &&
            (!shadow_vertex.initialize(device, shader_dispatch, shadow_shaders::Vertex, sizeof(shadow_shaders::Vertex), error) ||
                !shadow_opaque.initialize(device, shader_dispatch, shadow_shaders::Opaque, sizeof(shadow_shaders::Opaque), error) ||
                !shadow_cutout.initialize(device, shader_dispatch, shadow_shaders::Cutout, sizeof(shadow_shaders::Cutout), error))) ||
        (shadow_pass && !detail_cutout.initialize(device, shader_dispatch, shadow_shaders::DetailCutout, sizeof(shadow_shaders::DetailCutout), error)) ||
        (shadow_pass && !shadow_detail.initialize(device, shader_dispatch, shadow_shaders::DetailVertex, sizeof(shadow_shaders::DetailVertex), error)) ||
        (shadow_pass && !shadow_skin.initialize(device, shader_dispatch, shadow_shaders::SkinVertex, sizeof(shadow_shaders::SkinVertex), error)) ||
        (local_shadow_pass &&
            !local_light.initialize(device, shader_dispatch, pass.forward_only() ? local_light_shaders::ForwardVolume : local_light_shaders::Fragment,
                pass.forward_only() ? sizeof(local_light_shaders::ForwardVolume) : sizeof(local_light_shaders::Fragment), error)) ||
        (!pass.forward_only() &&
            local_shadow_pass &&
            !multisampled_local_light.initialize(device, shader_dispatch, local_light_shaders::FragmentMsaa, sizeof(local_light_shaders::FragmentMsaa), error)) ||
        !water.initialize(device, shader_dispatch, water_shaders::Fragment, sizeof(water_shaders::Fragment), error) ||
        !water_environment.initialize(device, shader_dispatch, water_shaders::EnvironmentFragment, sizeof(water_shaders::EnvironmentFragment), error))
        return false;
    if (initial_dispatch)
    {
        if (!pass.initialize(device, geometry_pass, light_pass, vertex.handle(), fragment.handle(), alpha_test_fragment.handle(), transparent_fragment.handle(),
                light_vertex.handle(), light_fragment.handle(), weather_fragment.handle(), *initial_dispatch, error, shadow_pass, shadow_vertex.handle(),
                shadow_opaque.handle(), shadow_cutout.handle(), local_shadow_pass, local_light.handle(), water.handle(), shadow_skin.handle(),
                multisampled_light_fragment.handle(), multisampled_weather_fragment.handle(), multisampled_local_light.handle(), auxiliary_shadow_pass,
                color_lighting_pass, water_environment.handle(), shadow_detail.handle(), detail_cutout.handle()))
            return false;
    }
    else if (!pass.rebuild_scene_pipelines(geometry_pass, light_pass, samples, vertex.handle(), fragment.handle(), alpha_test_fragment.handle(),
                 transparent_fragment.handle(), light_vertex.handle(), light_fragment.handle(), weather_fragment.handle(), local_light.handle(), water.handle(),
                 multisampled_light_fragment.handle(), multisampled_weather_fragment.handle(), multisampled_local_light.handle(), error, color_lighting_pass,
                 water_environment.handle()))
        return false;
    if (!pass.forward_only())
    {
        ShaderModule points;
        xr_string failure;
        const bool msaa = samples != VK_SAMPLE_COUNT_1_BIT;
        const auto* code = msaa ? weather_shaders::FragmentTilesMsaa : weather_shaders::FragmentTiles;
        const auto bytes = msaa ? sizeof(weather_shaders::FragmentTilesMsaa) : sizeof(weather_shaders::FragmentTiles);
        if (!points.initialize(device, shader_dispatch, code, bytes, failure) ||
            !pass.initialize_forward_points(light_vertex.handle(), points.handle(), color_lighting_pass, msaa, failure))
            Msg("! [renderer-vulkan] forward points unavailable: %s", failure.c_str());
    }
    ShaderModule rain_vertex, rain_fragment;
    if (!rain_vertex.initialize(device, shader_dispatch, deferred_shaders::RainVertex, sizeof(deferred_shaders::RainVertex), error) ||
        !rain_fragment.initialize(device, shader_dispatch, deferred_shaders::RainFragment, sizeof(deferred_shaders::RainFragment), error) ||
        !pass.initialize_rain_pipeline(rain_vertex.handle(), rain_fragment.handle(), error))
        return false;
    ShaderModule distortion_vertex, distortion_fragment, distortion_composite;
    if (!distortion_vertex.initialize(device, shader_dispatch, distortion_shaders::Vertex, sizeof(distortion_shaders::Vertex), error) ||
        !distortion_fragment.initialize(device, shader_dispatch, distortion_shaders::Fragment, sizeof(distortion_shaders::Fragment), error) ||
        !distortion_composite.initialize(device, shader_dispatch, distortion_shaders::Composite, sizeof(distortion_shaders::Composite), error) ||
        !pass.initialize_distortion(distortion_vertex.handle(), distortion_fragment.handle(), light_vertex.handle(), distortion_composite.handle(), error))
        return false;
    return initial_dispatch ? reload_game_pipelines(device, shader_dispatch, pass, resources, error) : resources.rebuild_pipelines(pass, error);
}

bool DeferredShaderFactory::reload_game_pipelines(VkDevice device, const ShaderModuleDispatch& shader_dispatch, DeferredPass& pass,
    GameShaderResources& resources, xr_string& error)
{
    pass.begin_game_pipeline_reload();

    // Startup and on-demand legacy SVS/SPS pairs use the same device-owned
    // resource cache and VFS resolver as IRender::shader_compile.
    (void)device;
    (void)shader_dispatch;

    struct Pair
    {
        pcstr vertex;
        pcstr fragment;
        SurfaceMode mode;
    };

    constexpr Pair pairs[]{
        {          "level_opaque",          "level_opaque",      SurfaceMode::Opaque },
        {         "object_opaque",         "object_opaque",      SurfaceMode::Opaque },
        {        "level_lightmap",        "level_lightmap",      SurfaceMode::Opaque },
        { "level_lightmap_cutout", "level_lightmap_cutout",   SurfaceMode::AlphaTest },
        {          "level_cutout",          "level_cutout",   SurfaceMode::AlphaTest },
        {         "object_cutout",         "object_cutout",   SurfaceMode::AlphaTest },
        {        "object_blended",        "object_blended", SurfaceMode::Transparent },
        {   "object_double_sided",   "object_double_sided",      SurfaceMode::Opaque },
        {           "tree_opaque",          "level_opaque",      SurfaceMode::Opaque },
        {    "progressive_opaque",          "level_opaque",      SurfaceMode::Opaque }
    };
    for (const auto& pair : pairs)
    {
        const xr_string vertex_name = xr_string("vk\\") + pair.vertex + ".vs";
        const xr_string fragment_name = xr_string("vk\\") + pair.fragment + ".ps";
        if (!resources.pipeline(pass, vertex_name, fragment_name, pair.mode, false, false, error))
        {
            pass.abort_game_pipeline_reload();
            return false;
        }
    }
    for (pcstr mode : { "set", "blended", "additive", "alpha_add", "multiply", "multiply_2x" })
        for (bool hud : { false, true })
        {
            const xr_string vertex_name = "vk\\level_opaque.vs";
            const xr_string fragment_name = xr_string("vk\\particle_") + (hud ? "hud_" : "world_") + mode + ".ps";
            if (!resources.pipeline(pass, vertex_name, fragment_name, hud ? SurfaceMode::Opaque : SurfaceMode::Transparent, hud, false, error))
            {
                pass.abort_game_pipeline_reload();
                return false;
            }
        }

    struct SkinnedFragment
    {
        pcstr name;
        SurfaceMode mode;
    };

    constexpr SkinnedFragment skinned_fragments[]{
        {   "object_opaque",      SurfaceMode::Opaque },
        {   "object_cutout",   SurfaceMode::AlphaTest },
        { "skinned_blended", SurfaceMode::Transparent }
    };
    for (unsigned weights = 1; weights <= 4; ++weights)
    {
        const xr_string vertex_name = "vk\\skinned_" + xr_to_string(weights) + ".vs";
        for (const auto& variant : skinned_fragments)
        {
            const xr_string fragment_name = xr_string("vk\\") + variant.name + ".ps";
            if (!resources.pipeline(pass, vertex_name, fragment_name, variant.mode, false, true, error))
            {
                pass.abort_game_pipeline_reload();
                return false;
            }
        }
    }
    for (unsigned weights = 1; weights <= 4; ++weights)
    {
        const xr_string vertex_name = "vk\\hud_skinned_" + xr_to_string(weights) + ".vs";
        if (!resources.pipeline(pass, vertex_name, "vk\\hud_blended.ps", SurfaceMode::Opaque, true, true, error) ||
            !resources.pipeline(pass, vertex_name, "vk\\skinned_priority_opaque.ps", SurfaceMode::Opaque, true, true, error))
        {
            pass.abort_game_pipeline_reload();
            return false;
        }
    }
    if (!resources.pipeline(pass, "vk\\object_blended.vs", "vk\\hud_model_set_set.ps", SurfaceMode::Opaque, true, false, error))
    {
        pass.abort_game_pipeline_reload();
        return false;
    }
    pass.commit_game_pipeline_reload();
    error.clear();
    return true;
}
} // namespace xray::render::vulkan
