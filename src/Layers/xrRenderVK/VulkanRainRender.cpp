#include "xrEngine/stdafx.h"
#include "xrCommon/xr_string.h"
#include "VulkanRainRender.h"
#include "LevelVisibility.h"
#include "VulkanGameDevice.h"
#include "xrEngine/Rain.h"
#include "xrEngine/Environment.h"
#include "xrEngine/IGame_Persistent.h"
#include "xrEngine/device.h"
#include "xrCommon/xr_vector.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iterator>
#include <limits>

namespace xray::render::vulkan
{
namespace
{
constexpr u32 MAXIMUM_STREAKS = 2500;
constexpr u32 STREAK_VERTICES = MAXIMUM_STREAKS * 4;
constexpr u32 STREAK_INDICES = MAXIMUM_STREAKS * 6;
constexpr size_t INDICES16_VERTEX_CAPACITY = size_t(std::numeric_limits<u16>::max()) + 1;
static_assert(STREAK_VERTICES <= INDICES16_VERTEX_CAPACITY);
// Match the engine's FVF::LIT texture coordinates. U runs along the drop.
constexpr RainTexcoord STREAK_TEXCOORDS[]{
    { 0, 1 },
    { 0, 0 },
    { 1, 1 },
    { 1, 0 }
};
} // namespace

VulkanRainRender::~VulkanRainRender()
{
    m_device.discard_rain(this);
    R_ASSERT2(m_device.wait_idle(), "Vulkan rain buffers require idle GPU frames on destruction");
    if (m_material)
        m_device.textures().release_material(m_material, m_device.deferred());
    if (m_splash_material)
        m_device.textures().release_material(m_splash_material, m_device.deferred());
}

void VulkanRainRender::Copy(IRainRender&)
{
    // The rain simulation belongs to CEffect_Rain. Each renderer instance
    // keeps independent frame buffers and acquires its own texture lease.
    m_vertices.clear();
    m_streak_count = m_impact_count = 0;
}

void VulkanRainRender::quad(const Fvector& a, const Fvector& b, const Fvector& right, float width)
{
    const Fvector corners[4]{ Fvector().mad(a, right, -width), Fvector().mad(a, right, width), Fvector().mad(b, right, -width), Fvector().mad(b, right, width) };
    for (const auto& corner : corners)
        m_vertices.push_back({
            { corner.x, corner.y, corner.z }
        });
    ++m_streak_count;
}

void VulkanRainRender::load_splash()
{
    m_splash_loaded = true;
    IReader* reader = FS.r_open("$game_meshes$", "dm" DELIMITER "rain.dm");
    DetailPrototype mesh;
    const bool decoded = reader && decode_detail_prototype({ static_cast<const u8*>(reader->pointer()), reader->length() }, mesh);
    if (reader)
        FS.r_close(reader);
    if (!decoded)
    {
        Msg("! [renderer-vulkan] missing or invalid rain impact mesh dm/rain.dm");
        return;
    }
    xr_string error;
    if (!m_device.textures().material(mesh.texture, m_device.deferred(), m_splash_material, error))
    {
        Msg("! [renderer-vulkan] rain impact texture: %s", error.c_str());
        return;
    }
    m_device.textures().pin_material(m_splash_material);
    Fbox bounds;
    bounds.invalidate();
    for (const auto& vertex : mesh.vertices)
        bounds.modify(Fvector().set(vertex.position[0], vertex.position[1], vertex.position[2]));
    bounds.getsphere(m_drop_bounds.P, m_drop_bounds.R);
    m_splash = std::move(mesh);
}

void VulkanRainRender::Render(CEffect_Rain& owner)
{
    if (!g_pGamePersistent)
        return;
    const auto& weather = g_pGamePersistent->Environment().CurrentEnv;
    const float density = weather.rain_density;
    m_vertices.clear();
    m_streak_count = m_impact_count = 0;
    if (!(density > EPS_L))
        return;
    const u32 color = color_rgba_f(weather.rain_color.x, weather.rain_color.y, weather.rain_color.z, .5f * (1.f + density));
    m_tint[0] = color_get_R(color) / 255.f;
    m_tint[1] = color_get_G(color) / 255.f;
    m_tint[2] = color_get_B(color) / 255.f;
    m_tint[3] = color_get_A(color) / 255.f;
    if (!m_material)
    {
        xr_string error;
        if (!m_device.textures().material("fx\\fx_rain", m_device.deferred(), m_material, error))
        {
            Msg("! [renderer-vulkan] rain texture: %s", error.c_str());
            return;
        }
        m_device.textures().pin_material(m_material);
    }
    if (!m_splash_loaded)
        load_splash();

    constexpr float radius = 12.5f;
    constexpr float source_height = 40.f;
    constexpr float streak_half_width = .3f;
    const float streak_length = 5.f * (.5f + .5f * density);
    const float half_streak_length = .5f * streak_length;
    const size_t count = static_cast<size_t>(std::clamp(1250.f * (1.f + density), 0.f, float(MAXIMUM_STREAKS)));
    const Fvector birth_axis = CEffect_Rain::BirthAxis();
    if (owner.items.capacity() < count)
        owner.items.reserve(MAXIMUM_STREAKS);
    while (owner.items.size() < count)
    {
        CEffect_Rain::Item item{};
        owner.Born(item, radius, birth_axis);
        owner.items.push_back(item);
    }
    const Fvector eye = Device.vCameraPosition;
    // Drop expiry uses dwTimeGlobal. Use the same clock for travel so a
    // frame below 10 FPS cannot expire a drop before it reaches the view.
    const float rain_delta = Device.fTimeDelta > 0.f ? float(Device.dwTimeDelta) * .001f : 0.f;
    const u32 now = Device.dwTimeGlobal;
    const auto* previous_impacts = owner.particle_active;
    std::memcpy(m_mvp, &Device.mFullTransform, sizeof(m_mvp));
    const LevelSphereFrustum frustum(m_mvp);
    for (size_t i = 0; i < count; ++i)
    {
        auto& item = owner.items[i];
        if (item.dwTime_Life <= now)
        {
            if (item.dwTime_Life && item.dwTime_Hit == item.dwTime_Life)
            {
                if (item.hit_water && m_device.waves().enabled())
                    m_device.waves().contact(item.Phit.x, item.Phit.y, item.Phit.z, density * 0.08f);
                owner.Hit(item.Phit, float(now - item.dwTime_Hit) * .001f);
            }
            owner.Born(item, radius, birth_axis);
        }
        const float step = item.fSpeed * rain_delta;
        // End the streak at its own roof or ground collision, even if the
        // current timestep would carry its head through the surface.
        if (item.dwTime_Hit == item.dwTime_Life && item.D.dotproduct(Fvector().sub(item.Phit, item.P)) <= step)
            item.P = item.Phit;
        else
            item.P.mad(item.D, step);
        if (item.P.y < eye.y - 10.f || item.P.distance_to_sqr(eye) > (source_height + radius) * (source_height + radius))
        {
            item.invalidate();
            continue;
        }
        // Scene depth occludes rain behind geometry. A roof over the camera
        // must still allow rain through a view of the outdoors.
        // The bound includes both ends and the width, even when the head is offscreen.
        Fvector center;
        center.mad(item.P, item.D, -half_streak_length);
        if (!frustum.visible(center.x, center.y, center.z, half_streak_length + streak_half_width))
            continue;
        Fvector tail;
        tail.mad(item.P, item.D, -streak_length);
        Fvector view, right;
        // The classic renderer keeps the cross-product length so a
        // streak viewed end-on narrows instead of remaining a full-width card.
        view.sub(center, eye).normalize_safe();
        right.crossproduct(view, item.D);
        if (right.square_magnitude() < EPS_L)
            continue;
        quad(tail, item.P, right, streak_half_width);
    }

    auto* particle = owner.particle_active;
    bool advance_time = false;
    while (particle)
    {
        auto* next = particle->next;
        // New impacts were inserted at the head and already include their age.
        advance_time |= particle == previous_impacts;
        if (advance_time)
            particle->time -= rain_delta;
        if (particle->time <= 0.f)
            owner.p_free(particle);
        else if (m_splash_material)
        {
            const float scale = particle->time / .3f;
            Fvector center = m_drop_bounds.P;
            center.mul(scale);
            particle->mXForm.transform_tiny(center);
            if (frustum.visible(center.x, center.y, center.z, m_drop_bounds.R * scale))
            {
                Fmatrix transform = particle->mXForm;
                transform.i.mul(scale);
                transform.j.mul(scale);
                transform.k.mul(scale);
                for (const auto& vertex : m_splash.vertices)
                {
                    Fvector position;
                    transform.transform_tiny(position, Fvector().set(vertex.position[0], vertex.position[1], vertex.position[2]));
                    m_vertices.push_back({
                        { position.x, position.y, position.z }
                    });
                }
                ++m_impact_count;
            }
        }
        particle = next;
    }
    if (m_vertices.empty())
        return;
    m_device.queue_rain(*this);
}

bool VulkanRainRender::ensure(BufferResource& resource, size_t bytes, VkBufferUsageFlags usage, xr_string& error)
{
    if (resource.size() >= bytes)
        return true;
    const VkDeviceSize capacity = std::max<VkDeviceSize>(bytes, resource.size() ? resource.size() * 2 : 4096);
    return resource.initialize(m_device.window().device(), capacity, usage, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, m_device.window().physical().memory,
        m_device.buffer_upload().buffer, error);
}

bool VulkanRainRender::prepare_geometry(FrameBuffers& buffers, xr_string& error)
{
    if (buffers.indices.handle() && buffers.texcoords.handle() && buffers.impact_capacity >= m_impact_count)
        return true;

    // Both draw ranges have fixed index and UV patterns. Build both before
    // replacing the cached buffers so a failed growth leaves the old pair usable.
    const size_t impact_capacity = std::max<size_t>(m_impact_count, buffers.impact_capacity * 2);
    const auto impact_vertices = static_cast<u32>(m_splash.vertices.size());
    const bool wide = impact_vertices && impact_capacity > INDICES16_VERTEX_CAPACITY / impact_vertices;
    BufferResource index_buffer;
    const auto upload = [&](auto index_sample)
    {
        using Index = decltype(index_sample);
        xr_vector<Index> indices;
        indices.reserve(STREAK_INDICES + impact_capacity * m_splash.indices.size());
        for (u32 base = 0; base < STREAK_VERTICES; base += 4)
            indices.insert(indices.end(), { Index(base), Index(base + 1), Index(base + 2), Index(base + 2), Index(base + 1), Index(base + 3) });
        for (size_t impact = 0; impact < impact_capacity; ++impact)
            for (const u32 index : m_splash.indices)
                indices.push_back(Index(impact * impact_vertices + index));

        const size_t bytes = indices.size() * sizeof(Index);
        return ensure(index_buffer, bytes, VK_BUFFER_USAGE_INDEX_BUFFER_BIT, error) && index_buffer.write(0, indices.data(), bytes, error);
    };
    if (!(wide ? upload(u32{}) : upload(u16{})))
        return false;
    xr_vector<RainTexcoord> texcoords;
    texcoords.reserve(STREAK_VERTICES + impact_capacity * impact_vertices);
    for (u32 i = 0; i < MAXIMUM_STREAKS; ++i)
        texcoords.insert(texcoords.end(), std::begin(STREAK_TEXCOORDS), std::end(STREAK_TEXCOORDS));
    for (size_t impact = 0; impact < impact_capacity; ++impact)
        for (const auto& vertex : m_splash.vertices)
            texcoords.push_back({ vertex.uv[0], vertex.uv[1] });
    BufferResource texcoord_buffer;
    const size_t texcoord_bytes = texcoords.size() * sizeof(RainTexcoord);
    if (!ensure(texcoord_buffer, texcoord_bytes, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, error) || !texcoord_buffer.write(0, texcoords.data(), texcoord_bytes, error))
        return false;
    buffers.indices = std::move(index_buffer);
    buffers.texcoords = std::move(texcoord_buffer);
    buffers.impact_capacity = impact_capacity;
    buffers.index_type = wide ? VK_INDEX_TYPE_UINT32 : VK_INDEX_TYPE_UINT16;
    return true;
}

bool VulkanRainRender::record(const FrameRecordingContext& frame, xr_string& error)
{
    if (m_vertices.empty())
        return true;
    auto& buffers = m_frames[frame.frame_index % m_frames.size()];
    const VkDeviceSize vertex_bytes = m_vertices.size() * sizeof(RainVertex);
    if (!(ensure(buffers.vertices, vertex_bytes, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, error) &&
            prepare_geometry(buffers, error) &&
            buffers.vertices.write(0, m_vertices.data(), vertex_bytes, error)))
        return false;

    const auto vertices = buffers.vertices.handle();
    const auto texcoords = buffers.texcoords.handle();
    const IndexBufferBinding indices{ buffers.indices.handle(), buffers.index_type };
    auto& pass = m_device.deferred();
    if (m_streak_count && !pass.record_rain(frame, vertices, m_tint, texcoords, indices, m_streak_count * 6, m_mvp, m_material))
        return false;
    const auto impact_indices = static_cast<u32>(m_impact_count * m_splash.indices.size());
    // The dynamic buffer packs impacts after visible streaks. Offset the UV
    // binding to land after the fixed-capacity streak UV region with the same base vertex.
    const u32 impact_base = m_streak_count * 4;
    const VkDeviceSize impact_texcoord_offset = VkDeviceSize(STREAK_VERTICES - impact_base) * sizeof(RainTexcoord);
    return !impact_indices ||
        pass.record_rain(frame, vertices, m_tint, texcoords, indices, impact_indices, m_mvp, m_splash_material, STREAK_INDICES, static_cast<s32>(impact_base),
            impact_texcoord_offset);
}
} // namespace xray::render::vulkan
