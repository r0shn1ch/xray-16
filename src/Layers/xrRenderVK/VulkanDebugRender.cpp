#include "xrEngine/stdafx.h"
#include "xrCommon/xr_string.h"
#include "VulkanDebugRender.h"

#ifdef DEBUG
#include "VulkanGameDevice.h"
#include "VulkanUIShader.h"
#include "Include/xrRender/DrawUtils.h"

namespace xray::render::vulkan
{
VulkanDebugRender::~VulkanDebugRender()
{
    OnDeviceDestroy();
}

void VulkanDebugRender::OnDeviceDestroy()
{
    for (unsigned i = 0; i < m_shaders.size(); ++i)
        DestroyDebugShader(static_cast<dbgShaderHandle>(i));
}

void VulkanDebugRender::add_lines(const Fvector* vertices, const u32& count,
    const u16* pairs, const u32& pair_count, const u32& color)
{
    if (!vertices || !pairs) return;
    m_lines.reserve(m_lines.size() + pair_count);
    for (u32 i = 0; i < pair_count; ++i)
    {
        if (pairs[2 * i] >= count || pairs[2 * i + 1] >= count) continue;
        Line line;
        m_world.transform_tiny(line.a, vertices[pairs[2 * i]]);
        m_world.transform_tiny(line.b, vertices[pairs[2 * i + 1]]);
        line.color = color;
        m_lines.push_back(line);
    }
}

void VulkanDebugRender::Render()
{
    if (GEnv.DU)
        for (const Line& line : m_lines) GEnv.DU->DrawLine(line.a, line.b, line.color);
    m_lines.clear();
}

void VulkanDebugRender::NextSceneMode()
{
    m_scene_mode = (m_scene_mode + 1) % 3;
    m_cull = m_scene_mode == 0 ? cmNONE : m_scene_mode == 1 ? cmCW : cmCCW;
}

void VulkanDebugRender::SetShader(const debug_shader& shader)
{
    auto* vk_shader = dynamic_cast<VulkanUIShader*>(&*shader);
    m_selected = vk_shader ? vk_shader->current_descriptor(Device.dwTimeContinual) : VK_NULL_HANDLE;
}

void VulkanDebugRender::SetDebugShader(dbgShaderHandle handle)
{
    R_ASSERT2(handle < dbgShaderCount, "invalid debug shader handle");
    if (!m_shaders[handle])
    {
        xr_string error;
        if (!m_device.textures().ui("ui\\ui_pop_up_active_back", m_device.ui_pass(),
                m_shaders[handle], error))
            Msg("! [renderer-vulkan] debug texture: %s", error.c_str());
    }
    m_selected = m_shaders[handle];
}

void VulkanDebugRender::DestroyDebugShader(dbgShaderHandle handle)
{
    R_ASSERT2(handle < dbgShaderCount, "invalid debug shader handle");
    if (m_selected == m_shaders[handle]) m_selected = VK_NULL_HANDLE;
    if (m_shaders[handle])
        m_device.textures().release_ui(m_shaders[handle], m_device.ui_pass());
    m_shaders[handle] = VK_NULL_HANDLE;
}

void VulkanDebugRender::dbg_DrawTRI(Fmatrix& transform, Fvector& a,
    Fvector& b, Fvector& c, u32 color)
{
    if (!m_selected)
    {
        if (!GEnv.DU) return;
        Fvector points[3];
        transform.transform_tiny(points[0], a);
        transform.transform_tiny(points[1], b);
        transform.transform_tiny(points[2], c);
        GEnv.DU->DrawFace(points[0], points[1], points[2], color, color, TRUE, FALSE);
        return;
    }
    auto& ui = m_device.ui();
    ui.SetTextureDescriptor(m_selected);
    ui.CacheSetXformWorld(transform);
    ui.CacheSetCullMode(static_cast<IUIRender::CullMode>(m_cull));
    ui.StartPrimitive(3, IUIRender::ptTriList, IUIRender::pttLIT);
    ui.PushPoint(a.x, a.y, a.z, color, 0.f, 0.f);
    ui.PushPoint(b.x, b.y, b.z, color, 1.f, 0.f);
    ui.PushPoint(c.x, c.y, c.z, color, 0.f, 1.f);
    ui.FlushPrimitive();
}

void VulkanObjectSpaceRender::Copy(IObjectSpaceRender& source)
{
    if (&source != this)
        m_spheres = static_cast<VulkanObjectSpaceRender&>(source).m_spheres;
}
void VulkanObjectSpaceRender::SetShader()
{
    // dbg_draw_frustum calls this before emitting lines through IDrawUtils.
    // The Vulkan draw utility owns its pipeline; ensure that route is live.
    R_ASSERT2(GEnv.DU, "Vulkan object-space debug drawing requires IDrawUtils");
}
void VulkanObjectSpaceRender::dbgAddSphere(const Fsphere& sphere, u32 color)
{ m_spheres.emplace_back(sphere, color); }
void VulkanObjectSpaceRender::dbgRender()
{
    if (GEnv.DU)
        for (const auto& [sphere, color] : m_spheres)
            GEnv.DU->DrawSphere(Fidentity, sphere, color, color, FALSE, TRUE);
    m_spheres.clear();
}
}
#endif
