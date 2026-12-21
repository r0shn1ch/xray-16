#include "xrEngine/stdafx.h"
#include "xrCommon/xr_string.h"
#include "VulkanEnvironmentRender.h"
#include "VulkanSettings.h"
#include "EngineParticleSource.h"
#include "VulkanGameDevice.h"
#include "xrEngine/Environment.h"
#include "xrEngine/device.h"
#include "FogParameters.h"
#include "xrCommon/xr_smart_pointers.h"

#include <array>
#include <cmath>
#include <cstring>

// The Vulkan backend has no legacy particle renderer. The game-facing
// library interface nevertheless requires CPGDef storage and stable names.
namespace xray::render::RENDER_NAMESPACE::PS
{
CPGDef::CPGDef() : m_fTimeLimit(0.f)
{
    m_Flags.zero();
}

CPGDef::~CPGDef()
{
    for (auto* effect : m_Effects)
        xr_delete(effect);
}
} // namespace xray::render::RENDER_NAMESPACE::PS

namespace xray::render::vulkan
{
VulkanEnvironmentRender::Library::~Library() = default;

particles_systems::PS::CPGDef const* const* VulkanEnvironmentRender::Library::particles_group_begin() const
{
    return m_pointers.empty() ? nullptr : m_pointers.data();
}

particles_systems::PS::CPGDef const* const* VulkanEnvironmentRender::Library::particles_group_end() const
{
    return m_pointers.empty() ? nullptr : m_pointers.data() + m_pointers.size();
}

void VulkanEnvironmentRender::Library::particles_group_next(particles_systems::PS::CPGDef const* const*& iterator) const
{
    // An iterator retained across a catalog reload is no longer part of this
    // array. Relational pointer comparisons against it are undefined; accept
    // only an address that is an element of the current catalog.
    for (size_t index = 0; index < m_pointers.size(); ++index)
        if (iterator == m_pointers.data() + index)
        {
            iterator = m_pointers.data() + index + 1;
            return;
        }
}

shared_str const& VulkanEnvironmentRender::Library::particles_group_id(particles_systems::PS::CPGDef const& group) const
{
    return group.m_Name;
}

void VulkanEnvironmentRender::Library::particles_group_ids(xr_vector<shared_str>& ids) const
{
    ids.insert(ids.end(), m_ids.begin(), m_ids.end());
}

void VulkanEnvironmentRender::Library::load()
{
    clear();
    string_path path;
    FS.update_path(path, _game_data_, "particles.xr");
    IReader* source = FS.r_open(path);
    if (!source)
    {
        Msg("! [renderer-vulkan] particle library not found: %s", path);
        return;
    }
    const auto bytes = particle_library_bytes(*source);
    FS.r_close(source);
    xr_string error;
    if (!parse_particle_catalog({ bytes.data(), bytes.size() }, m_catalog, error))
    {
        Msg("! [renderer-vulkan] environment particle library: %s", error.c_str());
        return;
    }
    if (!error.empty())
        Msg("! [renderer-vulkan] environment particle library: %s", error.c_str());
    assign(std::move(m_catalog));
}

void VulkanEnvironmentRender::Library::assign(ParticleCatalog catalog)
{
    clear();
    m_catalog = std::move(catalog);
    m_definitions.reserve(m_catalog.groups.size());
    m_pointers.reserve(m_catalog.groups.size());
    for (const auto& group : m_catalog.groups)
    {
        auto def = xr_make_unique<particles_systems::PS::CPGDef>();
        def->m_Name = group.name.c_str();
        def->m_Flags.assign(group.flags);
        def->m_fTimeLimit = group.time_limit;
        for (const auto& item : group.effects)
        {
            auto* effect = xr_new<particles_systems::PS::CPGDef::SEffect>();
            effect->m_Flags.assign(item.flags);
            effect->m_EffectName = item.effect.c_str();
            effect->m_OnPlayChildName = item.on_play.c_str();
            effect->m_OnBirthChildName = item.on_birth.c_str();
            effect->m_OnDeadChildName = item.on_dead.c_str();
            effect->m_Time0 = item.begin;
            effect->m_Time1 = item.end;
            def->m_Effects.push_back(effect);
        }
        m_ids.push_back(def->m_Name);
        m_pointers.push_back(def.get());
        m_definitions.push_back(std::move(def));
    }
}

void VulkanEnvironmentRender::Library::clear()
{
    m_catalog = {};
    m_pointers.clear();
    m_definitions.clear();
    m_ids.clear();
}

void VulkanEnvironmentRender::Copy(IEnvironmentRender& source)
{
    if (&source == this)
        return;
    const auto& other = static_cast<VulkanEnvironmentRender&>(source);
    Clear();
    m_requested = other.m_requested;
}

void VulkanEnvironmentRender::OnDeviceCreate()
{
    m_particles.load();
}

void VulkanEnvironmentRender::OnDeviceDestroy()
{
    Clear();
    m_particles.clear();
}

void VulkanEnvironmentRender::release_weather()
{
    if (m_weather_set)
    {
        R_ASSERT2(m_device.wait_idle(), "weather descriptor release requires idle GPU frames");
        m_device.deferred().release_gbuffer(m_weather_set);
        for (auto view : m_weather.views)
            m_device.textures().release_environment(view);
    }
}

void VulkanEnvironmentRender::Clear()
{
    release_weather();
    m_requested = {};
    m_weather = {};
    m_weather_error_reported = false;
}

void VulkanEnvironmentRender::lerp(CEnvDescriptorMixer& current, IEnvDescriptorRender* a, IEnvDescriptorRender* b)
{
    const auto* first = static_cast<const VulkanEnvDescriptorRender*>(a);
    const auto* second = static_cast<const VulkanEnvDescriptorRender*>(b);
    if (!m_requested.select({ first ? first->sky() : VK_NULL_HANDLE, second ? second->sky() : VK_NULL_HANDLE, first ? first->clouds() : VK_NULL_HANDLE,
                               second ? second->clouds() : VK_NULL_HANDLE, first ? first->sky_environment() : VK_NULL_HANDLE,
                               second ? second->sky_environment() : VK_NULL_HANDLE },
            current.weight, m_device.surface_generation()))
        return;

    m_weather_error_reported = false;
}

bool VulkanEnvironmentRender::prepare_weather(const std::array<VkImageView, 6>& views)
{
    xr_string error;
    std::array<ShaderImageShape, 6> shapes{};
    const auto status = m_device.textures().prepare_weather(views, shapes, error);
    if (status == VK_NOT_READY)
        return false;
    VkDescriptorSet next{};
    if (status != VK_SUCCESS ||
        !m_device.deferred().weather_set(views[0], views[1], views[2], views[3], views[4], views[5], m_device.textures().sampler(), next, shapes, error))
    {
        if (status == VK_SUCCESS)
            for (auto view : views)
                m_device.textures().release_environment(view);
        if (!m_weather_error_reported)
            Msg("! [renderer-vulkan] weather: %s", error.c_str());
        m_weather_error_reported = true;
        return false;
    }
    m_device.retire_weather(m_weather_set, m_weather);
    m_weather_set = next;
    m_lighting.shared_textures = 0;
    if (views[0] == views[1])
        m_lighting.shared_textures |= WeatherLighting::SharedSky;
    if (views[2] == views[3])
        m_lighting.shared_textures |= WeatherLighting::SharedClouds;
    if (views[4] == views[5])
        m_lighting.shared_textures |= WeatherLighting::SharedEnvironment;
    return true;
}

void VulkanEnvironmentRender::RenderSky(CEnvironment& env)
{
    m_weather.activate(m_requested, m_device.surface_generation(),
        [this](const auto& views)
        {
            return prepare_weather(views);
        });
    if (!m_weather_set)
        return;
    Fmatrix inverse;
    // The full view-projection contains perspective; Fmatrix::invert only
    // handles affine 4x3 transforms and corrupts reconstructed sky rays.
    inverse.invert_44(Device.mFullTransform);
    const auto ray = [&inverse](float x, float y)
    {
        Fvector4 near_clip, far_clip, near_world, far_world;
        near_clip.set(x, y, 0.f, 1.f);
        far_clip.set(x, y, 1.f, 1.f);
        inverse.transform(near_world, near_clip);
        inverse.transform(far_world, far_clip);
        Fvector result;
        result.set(far_world.x / far_world.w - near_world.x / near_world.w, far_world.y / far_world.w - near_world.y / near_world.w,
            far_world.z / far_world.w - near_world.z / near_world.w);
        return result;
    };
    // Framebuffer UV starts at the upper edge; the engine's clip-space Y points up.
    const Fvector base = ray(-1.f, 1.f);
    const Fvector dx = ray(1.f, 1.f);
    const Fvector dy = ray(-1.f, -1.f);
    m_lighting.ray_base[0] = base.x;
    m_lighting.ray_base[1] = base.y;
    m_lighting.ray_base[2] = base.z;
    m_lighting.ray_dx[0] = dx.x - base.x;
    m_lighting.ray_dx[1] = dx.y - base.y;
    m_lighting.ray_dx[2] = dx.z - base.z;
    m_lighting.ray_dy[0] = dy.x - base.x;
    m_lighting.ray_dy[1] = dy.y - base.y;
    m_lighting.ray_dy[2] = dy.z - base.z;
    const auto& current = env.CurrentEnv;
    const float fog_color[]{ current.fog_color.x, current.fog_color.y, current.fog_color.z };
    set_weather_fog(m_lighting.ray_base, m_lighting.ray_dx, m_lighting.ray_dy, fog_color, current.fog_near, current.fog_far, current.far_plane);
    m_lighting.sun_color_blend[3] = m_weather.blend;
    m_lighting.sky_color[0] = current.sky_color.x;
    m_lighting.sky_color[1] = current.sky_color.y;
    m_lighting.sky_color[2] = current.sky_color.z;
    m_lighting.sky_color[3] = current.sky_rotation;
    m_lighting.clouds_color[0] = current.clouds_color.x;
    m_lighting.clouds_color[1] = current.clouds_color.y;
    m_lighting.clouds_color[2] = current.clouds_color.z;
    m_lighting.clouds_color[3] = current.clouds_color.w;
    // The legacy cloud vertex shader scrolls two planar XZ projections over
    // the hemisphere. Pack rotation and elapsed seconds in one component.
    const float cloud_time = std::fmod(std::max(0.f, Device.fTimeGlobal), 256.f);
    const float cloud_rotation = std::fmod(current.clouds_rotation, PI_MUL_2) + (current.clouds_rotation < 0.f ? PI_MUL_2 : 0.f);
    m_lighting.cloud_params = pack_fog_pair(cloud_time, cloud_rotation);
    if (vulkan_diagnostic_sample(Device.dwFrame))
        Msg("[renderer-vulkan] weather.frame frame=%u sky=(%.3f,%.3f,%.3f) cloud-alpha=%.3f cloud-planar=1 cloud-angle=%.3f shared-textures=%u sky-a=%d "
            "sky-b=%d",
            Device.dwFrame, m_lighting.sky_color[0], m_lighting.sky_color[1], m_lighting.sky_color[2], current.clouds_color.w, cloud_rotation,
            m_lighting.shared_textures, m_weather.views[0] != VK_NULL_HANDLE, m_weather.views[1] != VK_NULL_HANDLE);
    m_device.queue_weather(m_weather_set, m_lighting, fog_color, current.fog_near, current.fog_far);
}

void VulkanEnvironmentRender::RenderClouds(CEnvironment& env)
{
    if (!m_weather_set)
        return;
    m_lighting.clouds_color[3] = env.CurrentEnv.clouds_color.w;
    const auto& current = env.CurrentEnv;
    const float fog_color[]{ current.fog_color.x, current.fog_color.y, current.fog_color.z };
    m_device.queue_weather(m_weather_set, m_lighting, fog_color, current.fog_near, current.fog_far);
}
} // namespace xray::render::vulkan
