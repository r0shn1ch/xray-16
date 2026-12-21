#include "xrEngine/stdafx.h"
#include "xrCommon/xr_string.h"
#include "VulkanLensFlareRender.h"
#include "VulkanGameDevice.h"
#include "xrEngine/xr_efflensflare.h"
#include "xrEngine/IGame_Persistent.h"
#include "xrEngine/Environment.h"
#include "xrEngine/device.h"

#include <algorithm>

namespace xray::render::vulkan
{
void VulkanLensFlareRender::Copy(ILensFlareRender& source)
{
    // CLensFlare owns the flare descriptors. The renderer stores only the
    // device; individual VulkanFlareRender::Copy calls reacquire texture leases.
    const auto& other = static_cast<VulkanLensFlareRender&>(source);
    R_ASSERT2(&other.m_device == &m_device, "lens flare renderer belongs to another Vulkan device");
}

void VulkanLensFlareRender::OnDeviceCreate()
{
    // Flare texture leases are created by VulkanFlareRender::CreateShader.
}

void VulkanLensFlareRender::OnDeviceDestroy()
{
    // Flare texture leases are released by VulkanFlareRender::DestroyShader.
}

void VulkanFlareRender::Copy(IFlareRender& source)
{
    if (&source == this) return;
    const auto& other = static_cast<VulkanFlareRender&>(source);
    const xr_string name = other.m_texture_name;
    DestroyShader();
    CreateShader(nullptr, name.c_str());
}

void VulkanFlareRender::CreateShader(LPCSTR, LPCSTR texture)
{
    DestroyShader();
    if (!texture || !*texture) return;
    m_texture_name = texture;
    xr_string error;
    if (!m_device.textures().ui(m_texture_name, m_device.ui_pass(), m_texture_set, error))
        Msg("! [renderer-vulkan] flare texture '%s': %s", texture, error.c_str());
}

void VulkanFlareRender::DestroyShader()
{
    if (m_texture_set)
        m_device.textures().release_ui(m_texture_set, m_device.ui_pass());
    m_texture_set = VK_NULL_HANDLE;
    m_texture_name.clear();
}

void VulkanLensFlareRender::draw(const Fvector& center, const Fvector& axis_x,
    const Fvector& axis_y, float radius, float opacity, const Fcolor& tint,
    VkDescriptorSet texture, bool source)
{
    if (!texture || radius <= 0.f || opacity <= EPS_L) return;
    Fcolor color = tint;
    color.a *= std::clamp(opacity, 0.f, 1.f);
    const u32 packed = color.get();
    Fvector x, y;
    x.mul(axis_x, radius);
    y.mul(axis_y, radius);
    Fvector corners[4];
    corners[0].add(center, x).sub(y);
    corners[1].add(center, x).add(y);
    corners[2].sub(center, x).sub(y);
    corners[3].sub(center, x).add(y);
    auto& ui = m_device.ui();
    // Only the disc is depth tested. The gradient and lens ghosts use
    // the visibility computed by CLensFlare and must not darken the sky.
    ui.SetGlow(texture, source);
    ui.CacheSetXformWorld(Fidentity);
    ui.CacheSetCullMode(IUIRender::cmNONE);
    ui.StartPrimitive(4, IUIRender::ptTriStrip, IUIRender::pttLIT);
    constexpr float uv[4][2]{{0, 0}, {0, 1}, {1, 0}, {1, 1}};
    for (size_t i = 0; i < 4; ++i)
        ui.PushPoint(corners[i].x, corners[i].y, corners[i].z, packed, uv[i][0], uv[i][1]);
    ui.FlushPrimitive();
}

void VulkanLensFlareRender::Render(CLensFlare& owner, BOOL sun, BOOL flares, BOOL gradient)
{
    if (!owner.m_Current || !g_pGamePersistent) return;
    const float distance = g_pGamePersistent->Environment().CurrentEnv.far_plane * .75f;
    const auto descriptor = [](CLensFlareDescriptor::SFlare& flare)
    {
        auto* resource = dynamic_cast<VulkanFlareRender*>(&*flare.m_pRender);
        return resource ? resource->descriptor() : VK_NULL_HANDLE;
    };
    if (sun && owner.m_Current->m_Flags.is(CLensFlareDescriptor::flSource))
    {
        auto& source = owner.m_Current->m_Source;
        const Fcolor tint = source.ignore_color ? Fcolor().set(1.f, 1.f, 1.f, 1.f) : owner.LightColor;
        draw(owner.vecLight, owner.vecX, owner.vecY, source.fRadius * distance,
            owner.m_StateBlend, tint, descriptor(source), true);
    }
    if (owner.fBlend > EPS_L && flares &&
        owner.m_Current->m_Flags.is(CLensFlareDescriptor::flFlare))
    {
        Fvector direction, perpendicular;
        direction.normalize(owner.vecAxis);
        perpendicular.crossproduct(direction, owner.vecDir).normalize_safe();
        for (auto& flare : owner.m_Current->m_Flares)
        {
            Fvector position;
            position.mad(owner.vecCenter, owner.vecAxis, flare.fPosition);
            draw(position, direction, perpendicular, flare.fRadius * distance,
                flare.fOpacity * owner.fBlend * owner.m_StateBlend,
                owner.LightColor, descriptor(flare));
        }
    }
    if (owner.fBlend > EPS_L && gradient && owner.fGradientValue > EPS_L &&
        owner.m_Current->m_Flags.is(CLensFlareDescriptor::flGradient))
    {
        auto& flare = owner.m_Current->m_Gradient;
        draw(owner.vecLight, owner.vecX, owner.vecY,
            flare.fRadius * owner.fGradientValue * distance,
            owner.fGradientValue * owner.m_StateBlend, owner.LightColor, descriptor(flare));
    }
}
}
