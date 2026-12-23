#include "GBufferTargets.h"
#include "xrCommon/xr_string.h"
#include "SunShadowTargets.h"
#include "GameShaderResources.h"
#include "DeferredShaders.h"
#include "DeferredAlphaTestShaders.h"
#include "GBufferInputShaders.h"
#include "xrCommon/xr_vector.h"

namespace xray::render::vulkan
{
bool GBufferTargets::bind_lighting(DeferredPass& deferred, xr_string& error)
{
    if (m_depth_only)
        return true;
    if (!m_device || !m_sampler || m_targets.empty())
    {
        error = "G-buffer targets are not initialized";
        return false;
    }
    for (auto& target : m_targets)
    {
        const VkImageView sampled_depth = m_samples == VK_SAMPLE_COUNT_1_BIT ? target.sampled_depth.view : target.depth.view;
        if (!target.lighting && !deferred.gbuffer(target.albedo.view, target.normal.view, sampled_depth, target.surface.view, m_sampler, target.lighting, error))
            return false;
        if (m_samples != VK_SAMPLE_COUNT_1_BIT &&
            !target.multisampled_lighting &&
            !deferred.gbuffer_multisampled(target.multisampled[0].view, target.multisampled[1].view, target.multisampled[MULTISAMPLED_DEPTH_ATTACHMENT].view,
                target.multisampled[2].view, sampled_depth, target.normal.view, m_sampler, target.multisampled_lighting, error))
            return false;
        if (target.multisampled_lighting)
            deferred.pair_gbuffer_sets(target.lighting, target.multisampled_lighting);
    }
    error.clear();
    return true;
}

void GBufferTargets::bind_sun_shadow(DeferredPass& deferred, const SunShadowTargets& shadow)
{
    if (m_depth_only)
        return;
    for (uint32_t i = 0; i < m_targets.size(); ++i)
    {
        deferred.bind_sun_shadow(m_targets[i].lighting, shadow.view(i), shadow.sampler(), shadow.uniform(i));
    }
}

void GBufferTargets::bind_rain_shadow(DeferredPass& deferred, const SunShadowTargets& shadow)
{
    if (m_depth_only)
        return;
    for (uint32_t i = 0; i < m_targets.size(); ++i)
    {
        deferred.bind_rain_shadow(m_targets[i].lighting, shadow.view(i), shadow.sampler());
    }
}

void GBufferTargets::prepare_combined_lighting(FrameContext& frame, DeferredPass& pass, GameShaderResources& resources, PFN_vkGetDeviceProcAddr get,
    const SunShadowTargets& sun, const SunShadowTargets& rain)
{
    if (!m_combined_pass)
        return;
    pass.release_input_lighting();
    if (!get || !frame.prepare_prepass_color() || frame.scene_color_views().size() != m_targets.size())
        return;
    xr_vector<DeferredPass::InputLightingResources> bindings(m_targets.size());
    for (uint32_t i = 0; i < m_targets.size(); ++i)
    {
        const auto& target = m_targets[i];
        if (target.combined_output != frame.scene_color_views()[i])
            return;
        bindings[i].views = { target.albedo.view, target.normal.view, target.surface.view, target.depth.view };
        bindings[i].uniform = { sun.uniform(i), 0, sizeof(SunShadowUniform) };
        bindings[i].rain = { rain.sampler(), rain.view(i), VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL };
    }
    const auto next = reinterpret_cast<PFN_vkCmdNextSubpass>(get(m_device, "vkCmdNextSubpass"));
    const ShaderModuleDispatch shaders{ reinterpret_cast<PFN_vkCreateShaderModule>(get(m_device, "vkCreateShaderModule")),
        reinterpret_cast<PFN_vkDestroyShaderModule>(get(m_device, "vkDestroyShaderModule")) };
    auto geometry = shaders;
    geometry.draw_uniform_set = pass.draw_uniforms() ? 1u : 0u;
    ShaderModule vertex, opaque, cutout, screen, plain, weather;
    xr_string error;
    using namespace deferred_shaders;
    if (!vertex.initialize(m_device, shaders, GBufferVertex, sizeof(GBufferVertex), error) ||
        !opaque.initialize(m_device, geometry, GBufferFragment, sizeof(GBufferFragment), error) ||
        !cutout.initialize(m_device, geometry, GBufferAlphaTestFragment, sizeof(GBufferAlphaTestFragment), error) ||
        !screen.initialize(m_device, shaders, LightVertex, sizeof(LightVertex), error) ||
        !plain.initialize(m_device, shaders, InputLightFragment, sizeof(InputLightFragment), error) ||
        !weather.initialize(m_device, shaders, InputWeatherFragment, sizeof(InputWeatherFragment), error) ||
        !pass.prepare_input_lighting(m_combined_pass, next, screen.handle(), plain.handle(), weather.handle(), bindings, error) ||
        !pass.prepare_input_geometry(vertex.handle(), opaque.handle(), cutout.handle(), error) ||
        !resources.rebuild_pipelines(pass, error) ||
        !pass.input_geometry_ready(m_combined_pass, 0))
        pass.release_input_lighting();
}

void GBufferTargets::release_lighting(DeferredPass& deferred)
{
    deferred.release_input_lighting();
    for (auto& target : m_targets)
    {
        deferred.release_gbuffer(target.lighting);
        target.lighting = target.multisampled_lighting = VK_NULL_HANDLE;
    }
}
} // namespace xray::render::vulkan
