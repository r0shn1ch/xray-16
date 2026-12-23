#include "xrEngine/stdafx.h"
#include "VulkanGameLighting.h"
#include "VulkanGameDevice.h"
#include "LevelLights.h"
#include "VulkanSettings.h"
#include "xrEngine/IGame_Level.h"
#include "xrEngine/device.h"
#include "xrCDB/xr_area.h"
#include "Include/xrRender/RenderVisual.h"
#include "xrEngine/vis_common.h"

#include <algorithm>
#include <cmath>
#include <atomic>

namespace xray::render::vulkan
{
namespace
{
void copy3(const Fvector &source, std::array<float, 3> &destination)
{
    destination = {source.x, source.y, source.z};
}
} // namespace

VulkanLight::VulkanLight()
{
    static std::atomic<uint64_t> next{1};
    m_state.id = next.fetch_add(1);
    m_state.indirect = true;
}

void VulkanLight::set_volumetric_quality(float value)
{
    m_state.volumetric_quality = std::isfinite(value) ? std::max(value, 0.f) : 0.f;
}

void VulkanLight::set_volumetric_intensity(float value)
{
    m_state.volumetric_intensity = std::isfinite(value) ? std::max(value, 0.f) : 0.f;
}

void VulkanLight::set_volumetric_distance(float value)
{
    m_state.volumetric_distance = std::isfinite(value) ? std::max(value, 0.f) : 0.f;
}

void VulkanLight::set_type(LT type)
{
    switch (type)
    {
    case DIRECT:
        m_state.type = VulkanLightType::Direct;
        break;
    case SPOT:
        m_state.type = VulkanLightType::Spot;
        break;
    case OMNIPART:
        m_state.type = VulkanLightType::OmniPart;
        break;
    case REFLECTED:
        m_state.type = VulkanLightType::Reflected;
        break;
    case POINT:
    default:
        m_state.type = VulkanLightType::Point;
        break;
    }
}

void VulkanLight::set_position(const Fvector &value)
{
    copy3(value, m_state.position);
}

void VulkanLight::set_cone(float angle)
{
    m_state.cone = std::isfinite(angle) ? std::clamp(angle, 0.f, 3.14159265f) : 0.785398163f;
}

void VulkanLight::set_range(float range)
{
    m_state.range = std::isfinite(range) ? std::max(range, 0.f) : 0.f;
}

void VulkanLight::set_rotation(const Fvector &direction, const Fvector &right)
{
    copy3(direction, m_state.direction);
    copy3(right, m_right);
    m_state.right = m_right;
    const float length =
        std::sqrt(m_state.direction[0] * m_state.direction[0] + m_state.direction[1] * m_state.direction[1] +
                  m_state.direction[2] * m_state.direction[2]);
    if (std::isfinite(length) && length > 1e-6f)
        for (float &value : m_state.direction)
            value /= length;
    else
        m_state.direction = {0.f, -1.f, 0.f};
}

void VulkanLight::set_color(const Fcolor &color)
{
    m_state.color = {color.r, color.g, color.b};
}

void VulkanLight::set_color(float r, float g, float b)
{
    m_state.color = {r, g, b};
}

void VulkanGlow::set_position(const Fvector &value)
{
    copy3(value, m_position);
}

void VulkanGlow::set_direction(const Fvector &value)
{
    copy3(value, m_direction);
}

void VulkanGlow::set_color(const Fcolor &color)
{
    m_color = {color.r, color.g, color.b, color.a};
}

void VulkanGlow::set_color(float r, float g, float b)
{
    m_color = {r, g, b, 1.f};
}

void VulkanObjectSpecific::update(const float *ambient, const float *hemi, const float *sun,
                                  const VulkanHemiLightGrid &lights, const VulkanHemiLightGrid *baked,
                                  unsigned *ray_budget, const VulkanGameDevice* game_device,
                                  uint64_t static_revision, unsigned* reused_rays)
{
    std::array<float, 3> position{};
    if (m_parent)
    {
        const RenderData &data = m_parent->GetRenderData();
        Fvector origin = data.xform.c;
        if (data.visual)
        {
            const Fvector &local_center = data.visual->getVisData().sphere.P;
            data.xform.transform_tiny(origin, local_center);
            origin.y += .3f * data.visual->getVisData().sphere.R;
        }
        position = {origin.x, origin.y, origin.z};
    }

    const float dx = position[0] - m_last_position[0];
    const float dy = position[1] - m_last_position[1];
    const float dz = position[2] - m_last_position[2];
    const uint32_t frame = Device.dwFrame;
    if (m_lighting_initialized && int32_t(frame - m_next_update) < 0 && dx*dx + dy*dy + dz*dz < .15f*.15f)
        return;
    const uint32_t elapsed = std::clamp(frame - m_last_update, 1u, 16u);
    m_last_update = frame;
    m_last_position = position;
    m_next_update = frame + 4 + uint32_t((reinterpret_cast<uintptr_t>(this) >> 4) % 5);
    m_lighting_sources.clear();
    lights.append(position, m_lighting_sources);
    if (baked)
        baked->append(position, m_lighting_sources);
    m_visibility.set_static_revision(static_revision);
    m_visibility.position(position);
    unsigned work = ray_budget ? std::min(*ray_budget, 3u) : 0;
    const unsigned before = work;
    const auto trace = [](const auto &from, const auto &to) {
        if (!g_pGameLevel)
            return false;
        Fvector origin, direction;
        origin.set(from[0], from[1], from[2]);
        direction.set(to[0] - from[0], to[1] - from[1], to[2] - from[2]);
        const float distance = direction.magnitude();
        if (distance < EPS_L)
            return false;
        direction.div(distance);
        collide::rq_result hit;
        return g_pGameLevel->ObjectSpace.RayPick(origin, direction, std::max(distance - .05f, 0.f), collide::rqtStatic,
                                                 hit, nullptr);
    };
    std::array<float, 6> probe_faces{};
    const bool has_probe = (m_mode & VulkanTraceHemi) && game_device &&
        game_device->sample_sky(position, probe_faces);
    const bool trace_occlusion = ray_budget && g_ros_ray_budget > 0;
    if ((m_mode & VulkanTraceHemi) && !has_probe)
        m_visibility.sky(work, trace, reused_rays);
    for (auto &light : m_lighting_sources)
    {
        float distance = 0;
        for (unsigned i = 0; i < 3; ++i)
            distance += (light.position[i] - position[i]) * (light.position[i] - position[i]);
        if (trace_occlusion && distance < light.range * light.range)
            light.visibility = m_visibility.light(light.id, light.position, Device.dwFrame, work, trace, reused_rays);
    }
    if (ray_budget)
        *ray_budget -= before - work;
    std::array<float, 6> sky_faces{};
    if (has_probe)
    {
        // Preserve the legacy hemisphere's unoccluded face response.
        for (unsigned face = 0; face < sky_faces.size(); ++face)
            sky_faces[face] = std::clamp(SKY_FACE_WEIGHTS[face] *
                probe_faces[2 * (face % 3) + face / 3] * g_hemi_sky_scale, 1.f / 255.f, 1.f);
    }
    else if (trace_occlusion)
        sky_faces = m_visibility.faces(g_hemi_sky_scale);
    else if (ray_budget)
        for (unsigned face = 0; face < sky_faces.size(); ++face)
            sky_faces[face] = std::clamp(.5f * SKY_FACE_WEIGHTS[face] * g_hemi_sky_scale, 1.f / 255.f, 1.f);
    const VulkanObjectLighting lighting =
        evaluate_object_lighting(position, ambient, hemi, sun, m_mode, m_lighting_sources,
                                 (has_probe || ray_budget) ? &sky_faces : nullptr, g_hemi_light_scale, g_hemi_light_flow);
    const float blend = m_lighting_initialized ? std::clamp(Device.fTimeDelta * elapsed * g_hemi_smooth, 0.f, 1.f) : 1.f;
    m_luminocity = lighting.luminocity;
    m_hemi_luminocity += blend * (lighting.hemi_luminocity - m_hemi_luminocity);
    for (unsigned i = 0; i < 6; ++i)
        m_hemi_cube[i] += blend * (lighting.hemi_cube[i] - m_hemi_cube[i]);
    m_lighting_initialized = true;
}
} // namespace xray::render::vulkan
