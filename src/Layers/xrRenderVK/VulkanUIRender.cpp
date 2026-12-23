#include "xrEngine/stdafx.h"
#include "xrCommon/xr_string.h"
#include "VulkanUIRender.h"
#include "VulkanUIShader.h"
#include "LevelPassGraph.h"
#include "xrEngine/device.h"
#include "imgui.h"
#include "xrCommon/xr_smart_pointers.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace xray::render::vulkan
{
void VulkanUIRender::configure(VkDevice device, const VkPhysicalDeviceMemoryProperties& memory, const BufferResourceDispatch& dispatch, const ScenePass& pass,
    UiDescriptorLeases leases)
{
    DestroyUIGeom();
    m_device = device;
    m_memory = memory;
    m_dispatch = dispatch;
    m_pass = &pass;
    R_ASSERT2(bool(leases.retain) == bool(leases.release), "Vulkan UI descriptor lease callbacks are incomplete");
    m_leases = std::move(leases);
}

void VulkanUIRender::reset_frame()
{
    ++m_revision;
    R_ASSERT2(m_primitive == ptNone, "Vulkan UI primitive was not flushed");
    // CPU batches can outlive their shader/video producer in the same frame.
    // The factory's final release waits for submitted frames before retirement.
    if (m_leases.release)
        for (const auto& batch : m_batches)
            m_leases.release(batch.texture);
    m_distortion = false;
    m_has_world_view_projection = false;
    m_vertices.clear();
    m_world_positions.clear();
    m_visible.clear();
    m_indices.clear();
    m_batches.clear();
}

void VulkanUIRender::setup_states()
{
    R_ASSERT2(m_primitive == ptNone, "Vulkan UI state reset with an unfinished primitive");
    reset_frame();
    m_texture = VK_NULL_HANDLE;
    m_shader = nullptr;
    m_world_depth_override = false;
    m_scissor = {};
    m_has_scissor = false;
    m_alpha_ref = 0;
    m_blend_mode = 1;
    m_material_alpha_ref = 0;
    m_cull = cmNONE;
    m_world.identity();
    m_has_world_view_projection = false;
}

bool VulkanUIRender::ensure(BufferResource& buffer, VkDeviceSize bytes, VkBufferUsageFlags usage, xr_string& error)
{
    if (buffer.size() >= bytes)
        return true;
    const VkDeviceSize capacity = std::max<VkDeviceSize>(bytes, buffer.size() ? buffer.size() * 2 : 4096);
    return buffer.initialize(m_device, capacity, usage, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, m_memory, m_dispatch, error);
}

bool VulkanUIRender::has_distortion() const
{
    return std::any_of(m_batches.begin(), m_batches.end(),
        [](const Batch& batch)
        {
            return batch.distortion;
        });
}

bool VulkanUIRender::record(const FrameRecordingContext& frame, xr_string& error, bool distortion, VkDescriptorSet scene, VkDescriptorSet world_depth,
    bool world_only)
{
    if (m_primitive != ptNone || !m_pass || !m_device || frame.frame_index >= m_frames.size())
    {
        error = "Vulkan UI frame is not initialized or has an unfinished primitive";
        return false;
    }
    if (distortion && !scene)
    {
        error = "UI distortion requires a captured menu image";
        return false;
    }
    if (m_indices.empty() ||
        std::none_of(m_batches.begin(), m_batches.end(),
            [=](const Batch& batch)
            {
                return batch.distortion == distortion && batch.world_depth == world_only;
            }))
        return true;
    FrameBuffers& buffers = m_frames[frame.frame_index];
    const VkDeviceSize vertex_bytes = m_vertices.size() * sizeof(UiVertex);
    const VkDeviceSize index_bytes = m_indices.size() * sizeof(u32);
    if (buffers.revision != m_revision)
    {
        if (!ensure(buffers.vertices, vertex_bytes, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, error) ||
            !ensure(buffers.indices, index_bytes, VK_BUFFER_USAGE_INDEX_BUFFER_BIT, error) ||
            !buffers.vertices.write(0, m_vertices.data(), vertex_bytes, error) ||
            !buffers.indices.write(0, m_indices.data(), index_bytes, error))
            return false;
        buffers.revision = m_revision;
    }
    for (const Batch& batch : m_batches)
    {
        if (batch.distortion != distortion || batch.world_depth != world_only)
            continue;
        if (batch.world_depth && !world_depth)
        {
            error = "world UI primitive requires captured scene depth";
            return false;
        }
        VkDescriptorSet texture = batch.texture;
        if (batch.video)
        {
            batch.video->update(Device.dwTimeContinual, frame.frame_index);
            texture = batch.video->descriptor(frame.frame_index);
            if (!texture)
            {
                error = "Vulkan UI video has no descriptor for the active frame slot";
                return false;
            }
        }
        RenderPassGraph graph;
        if (!build_render_pass_graph({ RenderConsumer::Ui, SurfaceMode::Transparent, false, false, false, false, 0, batch.blend_mode }, graph, error))
            return false;
        if (graph.passes[0].target != LevelPassTarget::Ui ||
            !m_pass->record_ui(frame, buffers.vertices.handle(), buffers.indices.handle(), VK_INDEX_TYPE_UINT32, batch.count, texture,
                batch.has_scissor ? &batch.scissor : nullptr, 0, VkDeviceSize(batch.first_index) * sizeof(u32), batch.alpha_ref,
                { Device.dwWidth, Device.dwHeight }, batch.distortion ? 1 : batch.blend_mode,
                batch.distortion      ? scene :
                    batch.world_depth ? world_depth :
                                        VK_NULL_HANDLE,
                batch.world_depth))
        {
            error = "Vulkan UI draw command recording failed";
            return false;
        }
    }
    error.clear();
    return true;
}

void VulkanUIRender::CreateUIGeom()
{
    setup_states();
}

void VulkanUIRender::DestroyUIGeom()
{
    // The device owner waits for idle before destroying or reconfiguring UI.
    for (auto& buffers : m_frames)
    {
        buffers.vertices.destroy();
        buffers.indices.destroy();
    }
    m_primitive = ptNone;
    reset_frame();
    m_texture = VK_NULL_HANDLE;
    m_shader = nullptr;
    m_has_scissor = false;
    m_alpha_ref = 0;
    m_blend_mode = 1;
    m_material_alpha_ref = 0;
    m_cull = cmNONE;
}

void VulkanUIRender::SetShader(IUIShader& shader)
{
    auto* vk_shader = dynamic_cast<VulkanUIShader*>(&shader);
    if (vk_shader && !vk_shader->inited())
        Msg("! [renderer-vulkan] UI shader unavailable texture='%s'", vk_shader->texture_name().c_str());
    R_ASSERT2(vk_shader && vk_shader->inited(), "Vulkan UI requires a loaded Vulkan texture shader");
    m_shader = vk_shader;
    m_world_depth_override = false;
    m_texture = vk_shader->current_descriptor(Device.dwTimeContinual);
    m_blend_mode = vk_shader->blend_mode();
    m_material_alpha_ref = vk_shader->alpha_ref();
}

void VulkanUIRender::SetTextureDescriptor(VkDescriptorSet descriptor)
{
    R_ASSERT2(descriptor, "Vulkan UI requires a valid texture descriptor");
    m_shader = nullptr;
    m_world_depth_override = false;
    m_texture = descriptor;
    m_blend_mode = 1;
    m_material_alpha_ref = 0;
}

void VulkanUIRender::SetAlphaRef(int aref)
{
    m_alpha_ref = std::clamp(aref, 0, 255);
}

void VulkanUIRender::SetGlow(VkDescriptorSet descriptor, bool world_depth)
{
    SetTextureDescriptor(descriptor);
    m_world_depth_override = world_depth;
    m_blend_mode = 5;
    m_alpha_ref = 0;
    m_material_alpha_ref = 0;
}

void VulkanUIRender::SetScissor(Irect* rect)
{
    m_has_scissor = rect != nullptr;
    if (rect)
    {
        const int x = std::max(rect->x1, 0), y = std::max(rect->y1, 0);
        m_scissor = {
            { x, y },
            { static_cast<u32>(std::max(rect->x2 - x, 0)), static_cast<u32>(std::max(rect->y2 - y, 0)) }
        };
    }
}

void VulkanUIRender::StartPrimitive(u32 max_vertices, ePrimitiveType type, ePointType point_type)
{
    R_ASSERT2(m_primitive == ptNone &&
            max_vertices &&
            (type == ptTriList || type == ptTriStrip || type == ptLineStrip || type == ptLineList) &&
            (point_type == pttTL || point_type == pttLIT),
        "invalid Vulkan UI primitive");
    R_ASSERT2(m_vertices.size() <= UINT32_MAX - max_vertices, "Vulkan UI vertex limit exceeded");
    m_primitive = type;
    m_point_type = point_type;
    m_first_vertex = static_cast<u32>(m_vertices.size());
    m_limit = max_vertices;
    m_vertices.reserve(m_vertices.size() + max_vertices);
}

void VulkanUIRender::PushPoint(float x, float y, float z, u32 color, float u, float v)
{
    R_ASSERT2(m_primitive != ptNone && m_vertices.size() - m_first_vertex < m_limit, "Vulkan UI primitive exceeds its reserved vertex count");
    // D3D's packed ARGB bytes are BGRA in memory; Vulkan's R8G8B8A8
    // vertex input expects RGBA bytes.
    const u32 rgba = (color & 0xff00ff00u) | ((color >> 16) & 0xffu) | ((color & 0xffu) << 16);
    R_ASSERT2(m_world_positions.size() == m_vertices.size(), "Vulkan UI position buffers diverged");
    Fvector position;
    position.set(x, y, z);
    m_world_positions.push_back(position);
    m_visible.push_back(1);
    m_vertices.push_back({
        { x, y },
        { u, v },
        rgba
    });
    ++m_revision;
}

void VulkanUIRender::add_line(u32 a, u32 b)
{
    if (!m_visible[a] || !m_visible[b])
        return;
    UiVertex va = m_vertices[a], vb = m_vertices[b];
    const bool world = m_world_depth_override || (m_shader && m_shader->world_depth());
    if (world)
    {
        if (va.clip_w <= 1e-6f || vb.clip_w <= 1e-6f)
            return;
        for (auto* v : { &va, &vb })
        {
            v->position[0] = (v->position[0] / v->clip_w + 1.f) * .5f * Device.dwWidth;
            v->position[1] = (1.f - v->position[1] / v->clip_w) * .5f * Device.dwHeight;
        }
    }
    const float dx = vb.position[0] - va.position[0], dy = vb.position[1] - va.position[1];
    const float length = std::sqrt(dx * dx + dy * dy);
    if (length < 0.0001f)
        return;
    const float nx = -dy / (2 * length), ny = dx / (2 * length);
    const u32 base = static_cast<u32>(m_vertices.size());
    UiVertex a0 = va, a1 = va, b0 = vb, b1 = vb;
    a0.position[0] += nx;
    a0.position[1] += ny;
    a1.position[0] -= nx;
    a1.position[1] -= ny;
    b0.position[0] += nx;
    b0.position[1] += ny;
    b1.position[0] -= nx;
    b1.position[1] -= ny;
    if (world)
        for (auto* v : { &a0, &a1, &b0, &b1 })
        {
            v->position[0] = (v->position[0] / Device.dwWidth * 2.f - 1.f) * v->clip_w;
            v->position[1] = (1.f - v->position[1] / Device.dwHeight * 2.f) * v->clip_w;
        }
    m_vertices.insert(m_vertices.end(), { a0, a1, b0, b1 });
    m_indices.insert(m_indices.end(), { base, base + 1, base + 2, base + 2, base + 1, base + 3 });
}

void VulkanUIRender::add_triangle(u32 a, u32 b, u32 c)
{
    if (!m_visible[a] || !m_visible[b] || !m_visible[c])
        return;
    std::array<float, 2> p{ m_vertices[a].position[0], m_vertices[a].position[1] };
    std::array<float, 2> q{ m_vertices[b].position[0], m_vertices[b].position[1] };
    std::array<float, 2> r{ m_vertices[c].position[0], m_vertices[c].position[1] };
    const bool world = m_world_depth_override || (m_shader && m_shader->world_depth());
    const bool crosses_camera = world && (m_vertices[a].clip_w <= 0 || m_vertices[b].clip_w <= 0 || m_vertices[c].clip_w <= 0);
    if (world && !crosses_camera)
        for (auto item : {
                 std::pair{ &p, a },
                 std::pair{ &q, b },
                 std::pair{ &r, c }
        })
        {
            (*item.first)[0] /= m_vertices[item.second].clip_w;
            (*item.first)[1] /= -m_vertices[item.second].clip_w;
        }
    const float signed_area = (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]);
    // Engine UI coordinates increase downwards: positive signed area is CW.
    if (!crosses_camera && ((m_cull == cmCW && signed_area > 0) || (m_cull == cmCCW && signed_area < 0)))
        return;
    m_indices.insert(m_indices.end(), { a, b, c });
}

void VulkanUIRender::FlushPrimitive()
{
    ++m_revision;
    R_ASSERT2(m_primitive != ptNone && m_texture, "Vulkan UI primitive has no texture");
    const u32 count = static_cast<u32>(m_vertices.size()) - m_first_vertex;
    const bool world_depth = m_world_depth_override || (m_shader && m_shader->world_depth());
    R_ASSERT2(!world_depth || (m_point_type == pttLIT && !m_distortion), "depth-tested UI materials require world-space primitives");
    if (m_point_type == pttLIT)
        for (u32 i = m_first_vertex; i < m_first_vertex + count; ++i)
        {
            Fvector position;
            m_world.transform_tiny(position, m_world_positions[i]);
            // The Fvector overload divides by W. Keep clip coordinates until
            // the GPU or the screen-space path below performs that division.
            Fvector4 clip, point;
            point.set(position.x, position.y, position.z, 1.f);
            (m_has_world_view_projection ? m_world_view_projection : Device.mFullTransform).transform(clip, point);
            if (world_depth)
            {
                // Keep homogeneous coordinates: the GPU clips crossing
                // triangles at the near plane and interpolates UVs correctly.
                m_vertices[i].position[0] = clip.x;
                m_vertices[i].position[1] = clip.y;
                m_vertices[i].depth = clip.z;
                m_vertices[i].clip_w = clip.w;
                m_visible[i] = std::isfinite(clip.x) && std::isfinite(clip.y) && std::isfinite(clip.z) && std::isfinite(clip.w);
                continue;
            }
            if (std::isfinite(clip.w) && std::abs(clip.w) > 1.e-6f)
            {
                if (clip.w <= 0.f)
                {
                    m_visible[i] = 0;
                    continue;
                }
                m_vertices[i].position[0] = (clip.x / clip.w + 1.f) * .5f * Device.dwWidth;
                m_vertices[i].position[1] = (1.f - clip.y / clip.w) * .5f * Device.dwHeight;
            }
            else
                m_visible[i] = 0;
        }
    const u32 first_index = static_cast<u32>(m_indices.size());
    if (m_primitive == ptTriList)
        for (u32 i = 0; i + 2 < count; i += 3)
            add_triangle(m_first_vertex + i, m_first_vertex + i + 1, m_first_vertex + i + 2);
    else if (m_primitive == ptTriStrip)
        for (u32 i = 0; i + 2 < count; ++i)
            if (i & 1)
                add_triangle(m_first_vertex + i + 1, m_first_vertex + i, m_first_vertex + i + 2);
            else
                add_triangle(m_first_vertex + i, m_first_vertex + i + 1, m_first_vertex + i + 2);
    else if (m_primitive == ptLineStrip)
        for (u32 i = 0; i + 1 < count; ++i)
            add_line(m_first_vertex + i, m_first_vertex + i + 1);
    else
        for (u32 i = 0; i + 1 < count; i += 2)
            add_line(m_first_vertex + i, m_first_vertex + i + 1);
    if (m_indices.size() != first_index)
    {
        R_ASSERT2(!m_leases.retain || m_leases.retain(m_texture), "Vulkan UI batch references an unleased texture");
        const bool alpha_test = m_blend_mode == 1 || m_blend_mode == 5 || m_blend_mode == 7 || m_blend_mode == 8 || m_blend_mode == 9;
        m_batches.push_back({ first_index, static_cast<u32>(m_indices.size()) - first_index, m_texture,
            m_shader ? m_shader->video() : xr_shared_ptr<VulkanVideoTexture>{}, m_scissor, m_has_scissor,
            alpha_test ? float(std::max(m_alpha_ref, m_blend_mode == 7 ? 0 : m_material_alpha_ref)) / 255.0f : 0.f, m_blend_mode, m_distortion, world_depth });
    }
    m_primitive = ptNone;
    m_world_positions.resize(m_vertices.size());
    m_visible.resize(m_vertices.size(), 1);
    m_point_type = pttNone;
}

void VulkanUIRender::append_imgui(ImDrawData* data)
{
    if (!data || !data->Valid || data->DisplaySize.x <= 0 || data->DisplaySize.y <= 0)
        return;
    ++m_revision;
    R_ASSERT2(m_primitive == ptNone, "ImGui cannot interrupt an unfinished UI primitive");
    const ImVec2 origin = data->DisplayPos;
    const ImVec2 scale = data->FramebufferScale;
    for (int list_index = 0; list_index < data->CmdListsCount; ++list_index)
    {
        const ImDrawList* list = data->CmdLists[list_index];
        const size_t first_vertex = m_vertices.size();
        m_vertices.reserve(first_vertex + list->VtxBuffer.Size);
        for (const ImDrawVert& vertex : list->VtxBuffer)
            m_vertices.push_back({
                { (vertex.pos.x - origin.x) * scale.x, (vertex.pos.y - origin.y) * scale.y },
                {                         vertex.uv.x,                         vertex.uv.y },
                vertex.col
            });
        m_world_positions.resize(m_vertices.size());
        m_visible.resize(m_vertices.size(), 1);
        for (const ImDrawCmd& command : list->CmdBuffer)
        {
            if (command.UserCallback)
            {
                if (command.UserCallback != ImDrawCallback_ResetRenderState)
                    command.UserCallback(list, &command);
                continue;
            }
            const float x1 = (command.ClipRect.x - origin.x) * scale.x;
            const float y1 = (command.ClipRect.y - origin.y) * scale.y;
            const float x2 = (command.ClipRect.z - origin.x) * scale.x;
            const float y2 = (command.ClipRect.w - origin.y) * scale.y;
            const s32 x = std::max(0, static_cast<s32>(std::floor(x1)));
            const s32 y = std::max(0, static_cast<s32>(std::floor(y1)));
            const s32 right = std::min<s32>(Device.dwWidth, static_cast<s32>(std::ceil(x2)));
            const s32 bottom = std::min<s32>(Device.dwHeight, static_cast<s32>(std::ceil(y2)));
            if (right <= x || bottom <= y || !command.ElemCount)
                continue;
            VkDescriptorSet descriptor{};
            const ImTextureID id = command.GetTexID();
            static_assert(sizeof(descriptor) <= sizeof(id));
            std::memcpy(&descriptor, &id, sizeof(descriptor));
            if (!descriptor)
                continue;
            const u32 begin = static_cast<u32>(m_indices.size());
            for (unsigned i = 0; i < command.ElemCount; ++i)
            {
                const size_t index = size_t(command.IdxOffset) + i;
                R_ASSERT2(index < size_t(list->IdxBuffer.Size), "invalid ImGui index offset");
                const size_t vertex = first_vertex + command.VtxOffset + list->IdxBuffer[index];
                R_ASSERT2(vertex < first_vertex + size_t(list->VtxBuffer.Size), "invalid ImGui vertex offset");
                m_indices.push_back(static_cast<u32>(vertex));
            }
            R_ASSERT2(!m_leases.retain || m_leases.retain(descriptor), "Vulkan ImGui references an unleased texture");
            m_batches.push_back({
                begin, command.ElemCount, descriptor, {},
                   { { x, y }, { static_cast<u32>(right - x), static_cast<u32>(bottom - y) } },
                   true, 0.f, 1
            });
        }
    }
}

LPCSTR VulkanUIRender::UpdateShaderName(LPCSTR texture, LPCSTR shader)
{
    string_path path;
    if (texture && FS.exist(path, "$game_textures$", texture, ".ogm"))
        return "hud\\movie";
    if (texture && FS.exist(path, "$game_textures$", texture, ".ogv"))
        return "hud\\movie";
#if defined(XR_PLATFORM_WINDOWS)
    if (texture && FS.exist(path, "$game_textures$", texture, ".avi"))
        return "hud\\movie";
#endif
    return shader;
}

void VulkanUIRender::set_world_view_projection(const Fmatrix* projection)
{
    m_has_world_view_projection = projection != nullptr;
    if (projection)
        m_world_view_projection = *projection;
}

void VulkanUIRender::CacheSetXformWorld(const Fmatrix& matrix)
{
    m_world = matrix;
}

void VulkanUIRender::CacheSetCullMode(CullMode mode)
{
    m_cull = mode;
}
} // namespace xray::render::vulkan
