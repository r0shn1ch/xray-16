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
    if (depth_only_)
        return true;
    if (!device_ || !sampler_ || targets_.empty())
    {
        error = "G-buffer targets are not initialized";
        return false;
    }
    for (auto& target : targets_)
    {
        const VkImageView sampled_depth = samples_ == VK_SAMPLE_COUNT_1_BIT ? target.sampled_depth.view : target.depth.view;
        if (!target.lighting && !deferred.gbuffer(target.albedo.view, target.normal.view, sampled_depth, target.surface.view, sampler_, target.lighting, error))
            return false;
        if (samples_ != VK_SAMPLE_COUNT_1_BIT &&
            !target.multisampled_lighting &&
            !deferred.gbuffer_multisampled(target.multisampled[0].view, target.multisampled[1].view, target.multisampled[MultisampledDepthAttachment].view,
                target.multisampled[2].view, sampled_depth, target.normal.view, sampler_, target.multisampled_lighting, error))
            return false;
        if (target.multisampled_lighting)
            deferred.pair_gbuffer_sets(target.lighting, target.multisampled_lighting);
    }
    error.clear();
    return true;
}

void GBufferTargets::bind_sun_shadow(DeferredPass& deferred, const SunShadowTargets& shadow)
{
    if (depth_only_)
        return;
    for (uint32_t i = 0; i < targets_.size(); ++i)
    {
        deferred.bind_sun_shadow(targets_[i].lighting, shadow.view(i), shadow.sampler(), shadow.uniform(i));
    }
}

void GBufferTargets::bind_rain_shadow(DeferredPass& deferred, const SunShadowTargets& shadow)
{
    if (depth_only_)
        return;
    for (uint32_t i = 0; i < targets_.size(); ++i)
    {
        deferred.bind_rain_shadow(targets_[i].lighting, shadow.view(i), shadow.sampler());
    }
}

void GBufferTargets::prepare_combined_lighting(FrameContext& frame, DeferredPass& pass, GameShaderResources& resources, PFN_vkGetDeviceProcAddr get,
    const SunShadowTargets& sun, const SunShadowTargets& rain)
{
    if (!combined_pass_)
        return;
    pass.release_input_lighting();
    if (!get || !frame.prepare_prepass_color() || frame.scene_color_views().size() != targets_.size())
        return;
    xr_vector<DeferredPass::InputLightingResources> bindings(targets_.size());
    for (uint32_t i = 0; i < targets_.size(); ++i)
    {
        const auto& target = targets_[i];
        if (target.combined_output != frame.scene_color_views()[i])
            return;
        bindings[i].views = { target.albedo.view, target.normal.view, target.surface.view, target.depth.view };
        bindings[i].uniform = { sun.uniform(i), 0, sizeof(SunShadowUniform) };
        bindings[i].rain = { rain.sampler(), rain.view(i), VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL };
    }
    const auto next = reinterpret_cast<PFN_vkCmdNextSubpass>(get(device_, "vkCmdNextSubpass"));
    const ShaderModuleDispatch shaders{ reinterpret_cast<PFN_vkCreateShaderModule>(get(device_, "vkCreateShaderModule")),
        reinterpret_cast<PFN_vkDestroyShaderModule>(get(device_, "vkDestroyShaderModule")) };
    auto geometry = shaders;
    geometry.draw_uniform_set = pass.draw_uniforms() ? 1u : 0u;
    ShaderModule vertex, opaque, cutout, screen, plain, weather;
    xr_string error;
    using namespace deferred_shaders;
    if (!vertex.initialize(device_, shaders, GBufferVertex, sizeof(GBufferVertex), error) ||
        !opaque.initialize(device_, geometry, GBufferFragment, sizeof(GBufferFragment), error) ||
        !cutout.initialize(device_, geometry, GBufferAlphaTestFragment, sizeof(GBufferAlphaTestFragment), error) ||
        !screen.initialize(device_, shaders, LightVertex, sizeof(LightVertex), error) ||
        !plain.initialize(device_, shaders, InputLightFragment, sizeof(InputLightFragment), error) ||
        !weather.initialize(device_, shaders, InputWeatherFragment, sizeof(InputWeatherFragment), error) ||
        !pass.prepare_input_lighting(combined_pass_, next, screen.handle(), plain.handle(), weather.handle(), bindings, error) ||
        !pass.prepare_input_geometry(vertex.handle(), opaque.handle(), cutout.handle(), error) ||
        !resources.rebuild_pipelines(pass, error) ||
        !pass.input_geometry_ready(combined_pass_, 0))
        pass.release_input_lighting();
}

void GBufferTargets::release_lighting(DeferredPass& deferred)
{
    deferred.release_input_lighting();
    for (auto& target : targets_)
    {
        deferred.release_gbuffer(target.lighting);
        target.lighting = target.multisampled_lighting = VK_NULL_HANDLE;
    }
}
} // namespace xray::render::vulkan
