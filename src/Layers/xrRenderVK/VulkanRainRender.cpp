#include "xrEngine/stdafx.h"
#include "VulkanRainRender.h"
#include "LevelVisibility.h"
#include "VulkanGameDevice.h"
#include "VulkanSettings.h"
#include "xrEngine/Rain.h"
#include "xrEngine/Environment.h"
#include "xrEngine/IGame_Persistent.h"
#include "xrEngine/device.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iterator>
#include <limits>

namespace xray::render::vulkan
{
namespace
{
constexpr uint32_t MaximumStreaks = 2500;
constexpr uint32_t StreakVertices = MaximumStreaks * 4;
constexpr uint32_t StreakIndices = MaximumStreaks * 6;
constexpr size_t Indices16VertexCapacity = size_t(std::numeric_limits<uint16_t>::max()) + 1;
static_assert(StreakVertices <= Indices16VertexCapacity);
// Match the engine's FVF::LIT texture coordinates. U runs along the drop.
constexpr RainTexcoord StreakTexcoords[]{{0, 1}, {0, 0}, {1, 1}, {1, 0}};
}

VulkanRainRender::~VulkanRainRender()
{
    device_.discard_rain(this);
    R_ASSERT2(device_.wait_idle(), "Vulkan rain buffers require idle GPU frames on destruction");
    if (material_) device_.textures().release_material(material_, device_.deferred());
    if (splash_material_) device_.textures().release_material(splash_material_, device_.deferred());
}

void VulkanRainRender::Copy(IRainRender&)
{
    // The rain simulation belongs to CEffect_Rain. Each renderer instance
    // keeps independent frame buffers and acquires its own texture lease.
    vertices_.clear();
    streak_count_ = impact_count_ = 0;
}

void VulkanRainRender::quad(const Fvector& a, const Fvector& b, const Fvector& right,
    float width)
{
    const Fvector corners[4]{
        Fvector().mad(a, right, -width), Fvector().mad(a, right, width),
        Fvector().mad(b, right, -width), Fvector().mad(b, right, width)};
    for (const auto& corner : corners)
        vertices_.push_back({{corner.x, corner.y, corner.z}});
    ++streak_count_;
}

void VulkanRainRender::load_splash()
{
    splash_loaded_ = true;
    IReader* reader = FS.r_open("$game_meshes$", "dm" DELIMITER "rain.dm");
    DetailPrototype mesh;
    const bool decoded = reader && decode_detail_prototype(
        {static_cast<const uint8_t*>(reader->pointer()), reader->length()}, mesh);
    if (reader) FS.r_close(reader);
    if (!decoded)
    {
        Msg("! [renderer-vulkan] missing or invalid rain impact mesh dm/rain.dm");
        return;
    }
    std::string error;
    if (!device_.textures().material(mesh.texture, device_.deferred(), splash_material_, error))
    {
        Msg("! [renderer-vulkan] rain impact texture: %s", error.c_str());
        return;
    }
    Fbox bounds;
    bounds.invalidate();
    for (const auto& vertex : mesh.vertices)
        bounds.modify(Fvector().set(vertex.position[0], vertex.position[1], vertex.position[2]));
    bounds.getsphere(drop_bounds_.P, drop_bounds_.R);
    splash_ = std::move(mesh);
    Msg("[renderer-vulkan] rain.impact mesh=dm/rain.dm texture=%s vertices=%zu indices=%zu",
        splash_.texture.c_str(), splash_.vertices.size(), splash_.indices.size());
}

void VulkanRainRender::Render(CEffect_Rain& owner)
{
    if (!g_pGamePersistent) return;
    const float density = g_pGamePersistent->Environment().CurrentEnv.rain_density;
    vertices_.clear();
    streak_count_ = impact_count_ = 0;
    if (!(density > EPS_L)) return;
    if (!material_)
    {
        std::string error;
        if (!device_.textures().material("fx\\fx_rain", device_.deferred(), material_, error))
        {
            Msg("! [renderer-vulkan] rain texture: %s", error.c_str());
            return;
        }
    }
    if (!splash_loaded_) load_splash();

    constexpr float radius = 12.5f;
    constexpr float source_height = 40.f;
    constexpr float streak_half_width = .3f;
    const float streak_length = 5.f * (.5f + .5f * density);
    const float half_streak_length = .5f * streak_length;
    const size_t count = static_cast<size_t>(std::clamp(
        1250.f * (1.f + density), 0.f, float(MaximumStreaks)));
    using Clock = std::chrono::steady_clock;
    const bool sample = vulkan_diagnostic_sample(Device.dwFrame);
    const auto start = sample ? Clock::now() : Clock::time_point{};
    const Fvector birth_axis = CEffect_Rain::BirthAxis();
    if (owner.items.capacity() < count)
        owner.items.reserve(MaximumStreaks);
    size_t births = count > owner.items.size() ? count - owner.items.size() : 0;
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
    std::memcpy(mvp_, &Device.mFullTransform, sizeof(mvp_));
    const LevelSphereFrustum frustum(mvp_);
    size_t near_eye = 0, culled_streaks = 0;
    for (size_t i = 0; i < count; ++i)
    {
        auto& item = owner.items[i];
        if (item.dwTime_Life <= now)
        {
            if (item.dwTime_Life && item.dwTime_Hit == item.dwTime_Life)
                owner.Hit(item.Phit, float(now - item.dwTime_Hit) * .001f);
            owner.Born(item, radius, birth_axis);
            if (sample)
                ++births;
        }
        const float step = item.fSpeed * rain_delta;
        // End the streak at its own roof or ground collision, even if the
        // current timestep would carry its head through the surface.
        if (item.dwTime_Hit == item.dwTime_Life &&
            item.D.dotproduct(Fvector().sub(item.Phit, item.P)) <= step)
            item.P = item.Phit;
        else
            item.P.mad(item.D, step);
        if (item.P.y < eye.y - 10.f ||
            item.P.distance_to_sqr(eye) > (source_height + radius) * (source_height + radius))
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
        {
            ++culled_streaks;
            continue;
        }
        Fvector tail;
        tail.mad(item.P, item.D, -streak_length);
        Fvector view, right;
        view.sub(item.P, eye).normalize_safe();
        right.crossproduct(view, item.D).normalize_safe();
        if (right.square_magnitude() < EPS_L) continue;
        quad(tail, item.P, right, streak_half_width);
        if (sample && item.P.y < eye.y + 6.f)
            ++near_eye;
    }

    const auto streak_end = sample ? Clock::now() : Clock::time_point{};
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
        else if (splash_material_)
        {
            const float scale = particle->time / .3f;
            Fvector center = drop_bounds_.P;
            center.mul(scale);
            particle->mXForm.transform_tiny(center);
            if (frustum.visible(center.x, center.y, center.z, drop_bounds_.R * scale))
            {
                Fmatrix transform = particle->mXForm;
                transform.i.mul(scale);
                transform.j.mul(scale);
                transform.k.mul(scale);
                for (const auto& vertex : splash_.vertices)
                {
                    Fvector position;
                    transform.transform_tiny(position,
                        Fvector().set(vertex.position[0], vertex.position[1], vertex.position[2]));
                    vertices_.push_back({{position.x, position.y, position.z}});
                }
                ++impact_count_;
            }
        }
        particle = next;
    }
    if (sample)
    {
        const auto end = Clock::now();
        Msg("[renderer-vulkan] rain.particles density=%.3f camera-y=%.3f streaks=%zu splashes=%zu "
            "near-eye=%zu step-ms=%.0f culled-streaks=%zu vertex-bytes=%zu frame=%u",
            density, Device.vCameraDirection.y, size_t(streak_count_), size_t(impact_count_),
            near_eye, rain_delta * 1000.f, culled_streaks, vertices_.size() * sizeof(RainVertex), Device.dwFrame);
        Msg("[renderer-vulkan] rain.cpu frame=%u births=%zu streaks=%.3f impacts=%.3f",
            Device.dwFrame, births, std::chrono::duration<double, std::milli>(streak_end - start).count(),
            std::chrono::duration<double, std::milli>(end - streak_end).count());
    }
    if (vertices_.empty()) return;
    device_.queue_rain(*this);
}

bool VulkanRainRender::ensure(BufferResource& resource, size_t bytes,
    VkBufferUsageFlags usage, std::string& error)
{
    if (resource.size() >= bytes) return true;
    const VkDeviceSize capacity = std::max<VkDeviceSize>(bytes, resource.size() ? resource.size() * 2 : 4096);
    if (vulkan_detailed_diagnostics())
        Msg("[renderer-vulkan] rain.buffer grow frame=%u type=%s old=%llu requested=%zu capacity=%llu",
            Device.dwFrame, usage == VK_BUFFER_USAGE_VERTEX_BUFFER_BIT ? "vertex" : "index",
            static_cast<unsigned long long>(resource.size()), bytes, static_cast<unsigned long long>(capacity));
    return resource.initialize(device_.window().device(), capacity, usage,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, device_.window().physical().memory,
        device_.buffer_upload().buffer, error);
}

bool VulkanRainRender::prepare_geometry(FrameBuffers& buffers, std::string& error)
{
    if (buffers.indices.handle() && buffers.texcoords.handle() && buffers.impact_capacity >= impact_count_)
        return true;

    // Both draw ranges have fixed index and UV patterns. Build both before
    // replacing the cached buffers so a failed growth leaves the old pair usable.
    const size_t impact_capacity = std::max<size_t>(impact_count_, buffers.impact_capacity * 2);
    const auto impact_vertices = static_cast<uint32_t>(splash_.vertices.size());
    const bool wide = impact_vertices && impact_capacity > Indices16VertexCapacity / impact_vertices;
    BufferResource index_buffer;
    const auto upload = [&](auto index_sample) {
        using Index = decltype(index_sample);
        std::vector<Index> indices;
        indices.reserve(StreakIndices + impact_capacity * splash_.indices.size());
        for (uint32_t base = 0; base < StreakVertices; base += 4)
            indices.insert(indices.end(), {Index(base), Index(base + 1), Index(base + 2),
                Index(base + 2), Index(base + 1), Index(base + 3)});
        for (size_t impact = 0; impact < impact_capacity; ++impact)
            for (const uint32_t index : splash_.indices)
                indices.push_back(Index(impact * impact_vertices + index));

        const size_t bytes = indices.size() * sizeof(Index);
        if (!ensure(index_buffer, bytes, VK_BUFFER_USAGE_INDEX_BUFFER_BIT, error) ||
            !index_buffer.write(0, indices.data(), bytes, error))
            return false;
        if (vulkan_detailed_diagnostics())
            Msg("[renderer-vulkan] rain.indices upload frame=%u bytes=%zu impact-capacity=%zu index-bits=%zu",
                Device.dwFrame, bytes, impact_capacity, sizeof(Index) * 8);
        return true;
    };
    if (!(wide ? upload(uint32_t{}) : upload(uint16_t{})))
        return false;
    std::vector<RainTexcoord> texcoords;
    texcoords.reserve(StreakVertices + impact_capacity * impact_vertices);
    for (uint32_t i = 0; i < MaximumStreaks; ++i)
        texcoords.insert(texcoords.end(), std::begin(StreakTexcoords), std::end(StreakTexcoords));
    for (size_t impact = 0; impact < impact_capacity; ++impact)
        for (const auto& vertex : splash_.vertices)
            texcoords.push_back({vertex.uv[0], vertex.uv[1]});
    BufferResource texcoord_buffer;
    const size_t texcoord_bytes = texcoords.size() * sizeof(RainTexcoord);
    if (!ensure(texcoord_buffer, texcoord_bytes, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, error) ||
        !texcoord_buffer.write(0, texcoords.data(), texcoord_bytes, error))
        return false;
    if (vulkan_detailed_diagnostics())
        Msg("[renderer-vulkan] rain.texcoords upload frame=%u bytes=%zu impact-capacity=%zu",
            Device.dwFrame, texcoord_bytes, impact_capacity);
    buffers.indices = std::move(index_buffer);
    buffers.texcoords = std::move(texcoord_buffer);
    buffers.impact_capacity = impact_capacity;
    buffers.index_type = wide ? VK_INDEX_TYPE_UINT32 : VK_INDEX_TYPE_UINT16;
    return true;
}

bool VulkanRainRender::record(const FrameRecordingContext& frame, std::string& error)
{
    if (vertices_.empty()) return true;
    if (!vertex_attributes_.handle())
    {
        // Both rain draws have one instance and use the same fixed shading attributes.
        constexpr RainVertexAttributes attributes;
        BufferResource buffer;
        if (!ensure(buffer, sizeof(attributes), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, error) ||
            !buffer.write(0, &attributes, sizeof(attributes), error))
            return false;
        vertex_attributes_ = std::move(buffer);
    }
    auto& buffers = frames_[frame.frame_index % frames_.size()];
    const VkDeviceSize vertex_bytes = vertices_.size() * sizeof(RainVertex);
    if (!(ensure(buffers.vertices, vertex_bytes,
            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, error) &&
        prepare_geometry(buffers, error) &&
        buffers.vertices.write(0, vertices_.data(), vertex_bytes, error)))
        return false;

    const auto vertices = buffers.vertices.handle();
    const auto attributes = vertex_attributes_.handle();
    const auto texcoords = buffers.texcoords.handle();
    const IndexBufferBinding indices{buffers.indices.handle(), buffers.index_type};
    auto& pass = device_.deferred();
    if (streak_count_ && !pass.record_rain(frame, vertices, attributes, texcoords, indices, streak_count_ * 6,
            mvp_, material_))
        return false;
    const auto impact_indices = static_cast<uint32_t>(impact_count_ * splash_.indices.size());
    // The dynamic buffer packs impacts after visible streaks. Offset the UV
    // binding to land after the fixed-capacity streak UV region with the same base vertex.
    const uint32_t impact_base = streak_count_ * 4;
    const VkDeviceSize impact_texcoord_offset = VkDeviceSize(StreakVertices - impact_base) * sizeof(RainTexcoord);
    return !impact_indices || pass.record_rain(frame, vertices, attributes, texcoords, indices, impact_indices,
        mvp_, splash_material_, StreakIndices, static_cast<int32_t>(impact_base), impact_texcoord_offset);
}
}
