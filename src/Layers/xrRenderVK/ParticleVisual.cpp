#include "xrEngine/stdafx.h"
#include "xrCommon/xr_string.h"
#include "ParticleVisual.h"
#include "HiZExclusions.h"
#include "ParticleSprite.h"
#include "Include/xrRender/WaterContactEffect.h"
#include "LevelPassGraph.h"
#include "GpuParticleEmitters.h"
#include "ObjectVelocityPass.h"
#include "VulkanSettings.h"
#include "xrCommon/xr_vector.h"
#include "xrCommon/xr_smart_pointers.h"

#include "xrParticles/psystem.h"
#include "xrEngine/device.h"
#include "xrEngine/IGame_Persistent.h"
#include "xrEngine/Environment.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <limits>
#include <new>

namespace xray::render::vulkan
{
namespace
{
constexpr u32 STEP_MS = 33;
constexpr float STEP_SECONDS = .033f;
constexpr u32 ENABLED = 1u << 2;
constexpr u32 DEFERRED_STOP = 1u;

bool create_particle_indices(BufferResource& buffer, size_t quads, VkDevice device, const VkPhysicalDeviceMemoryProperties& memory,
    const BufferResourceDispatch& dispatch, xr_string& error)
{
    BufferResource replacement;
    if (!replacement.initialize(device, quads * 6 * sizeof(u32), VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, memory, dispatch, error))
        return false;
    xr_vector<u32> indices(quads * 6);
    constexpr u32 corners[]{ 0, 1, 2, 0, 2, 3 };
    for (size_t quad = 0; quad < quads; ++quad)
        for (size_t corner = 0; corner < 6; ++corner)
            indices[quad * 6 + corner] = u32(quad * 4) + corners[corner];
    if (!replacement.write(0, indices.data(), indices.size() * sizeof(u32), error))
        return false;
    buffer = std::move(replacement);
    return true;
}

void bounds(vis_data& vis, const Fvector& position)
{
    vis.box.set(position, position);
    vis.box.grow(EPS_L);
    vis.box.getsphere(vis.sphere.P, vis.sphere.R);
}

std::array<float, 3> water_plane_normal(const Fmatrix& plane)
{
    return particle_water_plane_normal({
        { plane.i.x, plane.i.y, plane.i.z },
        { plane.j.x, plane.j.y, plane.j.z },
        { plane.k.x, plane.k.y, plane.k.z }
    });
}
} // namespace

void VulkanParticleEffect::on_birth(void* owner, u32, PAPI::Particle& particle, u32 index)
{
    auto& effect = *static_cast<VulkanParticleEffect*>(owner);
    const auto& def = *effect.m_def;
    if (index >= effect.m_particle_ids.size())
        effect.m_particle_ids.resize(size_t(index) + 1);
    if (!effect.m_next_particle_id)
        ++effect.m_next_particle_id;
    effect.m_particle_ids[index] = effect.m_next_particle_id++;
    if (def.flags & (1u << 12))
        particle.frame = static_cast<u16>(Random.randI(def.frame_count) * 255);
    if ((def.flags & (1u << 11)) && (def.flags & (1u << 13)) && Random.randI(2))
        particle.flags.set(PAPI::Particle::ANIMATE_CCW, TRUE);
    if (effect.m_events)
        effect.m_events(true, particle, index);
}

void VulkanParticleEffect::on_dead(void* owner, u32, PAPI::Particle& particle, u32 index)
{
    auto& effect = *static_cast<VulkanParticleEffect*>(owner);
    if (effect.m_effect >= 0)
    {
        const u32 count = PAPI::ParticleManager()->GetParticlesCount(effect.m_effect);
        if (count && index < count && index < effect.m_particle_ids.size())
        {
            const size_t last = size_t(count) - 1;
            if (index != last && last < effect.m_particle_ids.size())
                effect.m_particle_ids[index] = effect.m_particle_ids[last];
            if (last < effect.m_particle_ids.size())
                effect.m_particle_ids[last] = 0;
        }
    }
    if (effect.m_events)
        effect.m_events(false, particle, index);
}

void VulkanParticleEffect::set_events(std::function<void(bool, PAPI::Particle&, u32)> events)
{
    m_events = std::move(events);
}

void VulkanParticleEffect::particles(PAPI::Particle*& data, u32& count) const
{
    data = nullptr;
    count = 0;
    if (m_effect >= 0)
        PAPI::ParticleManager()->GetParticles(m_effect, data, count);
}

Fvector VulkanParticleEffect::particle_world_position(const PAPI::Particle& particle) const
{
    Fvector center;
    m_transform.transform_tiny(center, particle.pos);
    return center;
}

VulkanParticleEffect::VulkanParticleEffect(xr_shared_ptr<const ParticleCatalog> catalog, const ParticleEffectDef& def)
    : m_catalog(std::move(catalog)), m_def(&def)
{
    m_water_plane.identity();
    m_transform.identity();
    m_gpu_parent.identity();
    m_initial_position.set(0, 0, 0);
    bounds(m_visibility, m_initial_position);
    auto* manager = PAPI::ParticleManager();
    m_effect = manager->CreateEffect(def.max_particles);
    m_actions = manager->CreateActionList();
    if (m_effect >= 0 && m_actions >= 0)
    {
        IReader reader(const_cast<u8*>(def.actions.data()), def.actions.size());
        manager->LoadActions(m_actions, reader);
        manager->SetMaxParticles(m_effect, def.max_particles);
        manager->SetCallback(m_effect, on_birth, on_dead, this, 0);
    }
}

VulkanParticleEffect::~VulkanParticleEffect()
{
    detach_gpu_emitter();
    release_gpu();
    auto* manager = PAPI::ParticleManager();
    if (m_effect >= 0)
        manager->DestroyEffect(m_effect);
    if (m_actions >= 0)
        manager->DestroyActionList(m_actions);
}

bool VulkanParticleEffect::attach_gpu_emitter(GpuParticleEmitters& emitters, xr_string& error)
{
    if (m_gpu_emitters || m_playing || ParticlesCount())
    {
        error = "GPU emitter must be attached before the particle effect starts";
        return false;
    }
    u64 handle{};
    if (!emitters.create(*m_def, handle, error))
        return false;
    if (m_gpu_parent_valid && !emitters.set_parent(handle, m_gpu_parent, m_gpu_parent_velocity, m_gpu_parent_local, error))
    {
        xr_string ignored;
        emitters.destroy(handle, ignored);
        return false;
    }
    if (m_hud && !emitters.set_hud(handle, true, error))
    {
        xr_string ignored;
        emitters.destroy(handle, ignored);
        return false;
    }
    m_gpu_emitters = &emitters;
    m_gpu_emitter = handle;
    error.clear();
    return true;
}

void VulkanParticleEffect::detach_gpu_emitter()
{
    if (m_gpu_emitters && m_gpu_emitters->draw_programs(m_gpu_emitter))
    {
        xr_string error;
        if (!m_gpu_emitters->destroy(m_gpu_emitter, error))
            Msg("! [renderer-vulkan] GPU particle emitter '%s' release: %s", m_def->name.c_str(), error.c_str());
    }
    m_gpu_emitters = nullptr;
    m_gpu_emitter = 0;
}

bool VulkanParticleEffect::gpu_visible_index(u32& index) const
{
    return m_gpu_emitters && m_gpu_emitters->visible_index(m_gpu_emitter, index);
}

const xr_vector<u32>* VulkanParticleEffect::gpu_draw_programs() const
{
    return m_gpu_emitters ? m_gpu_emitters->draw_programs(m_gpu_emitter) : nullptr;
}

bool VulkanParticleEffect::gpu_draw_compatible() const
{
    u32 root_index{};
    return gpu_visible_index(root_index);
}

bool VulkanParticleEffect::needs_dynamic_occluder_mask(bool hud, bool gpu_draw_active) const
{
    // Screen-set programs are recorded in the forward transparent phase, after
    // this frame's Hi-Z pyramid has been built. Their depth writes therefore
    // cannot become occluders in that pyramid.
    const bool depth_writing_world = !hud && !m_screen_set && m_material && !m_distortion && m_blend_mode == 0;
    if (!depth_writing_world || g_mobile_vulkan_quality.particle_draw_percent == 0)
        return false;
    if (gpu_draw_active && gpu_draw_compatible())
        return true;
    return m_effect >= 0 && PAPI::ParticleManager()->GetParticlesCount(m_effect) != 0;
}

bool VulkanParticleEffect::supports_dynamic_occluder_mask(bool hud, bool gpu_draw_active) const
{
    return !needs_dynamic_occluder_mask(hud, gpu_draw_active) || (!gpu_draw_active || !gpu_draw_compatible());
}

void VulkanParticleEffect::invalidate_dynamic_occluder_history(u32 frame_index)
{
    if (frame_index >= m_buffers.size())
        return;
    auto& buffers = m_buffers[frame_index];
    buffers.dynamic_occluder_ready = false;
    buffers.gpu_depth = true;
    buffers.dynamic_occluder_index_count = 0;
    buffers.particle_motion_ready = false;
    buffers.particle_motion_index_count = 0;
    buffers.prepared_for_color = false;
    buffers.particle_frame = Device.dwFrame;
    buffers.rendered_particle_ids.clear();
    buffers.largest_rendered_id = 0;
    buffers.particle_indices.clear();
}

const ParticleSpriteVertex* VulkanParticleEffect::Buffers::vertex_data() const
{
    return shared_vertices ? shared_vertices : scratch.data();
}

const ParticleSpriteVertex* VulkanParticleEffect::Buffers::history_quad(u64 id, size_t index) const
{
    if (!id || id > largest_rendered_id)
        return nullptr;
    if (index < rendered_particle_ids.size() && rendered_particle_ids[index] == id)
        return vertex_data() + index * 4;
    if (particle_indices.empty())
    {
        particle_indices.reserve(rendered_particle_ids.size());
        for (u32 i = 0; i < rendered_particle_ids.size(); ++i)
            if (rendered_particle_ids[i])
                particle_indices.emplace_back(rendered_particle_ids[i], i);
        std::sort(particle_indices.begin(), particle_indices.end());
    }
    const auto found = std::lower_bound(particle_indices.begin(), particle_indices.end(), id,
        [](const auto& entry, u64 sought)
        {
            return entry.first < sought;
        });
    return found != particle_indices.end() && found->first == id ? vertex_data() + size_t(found->second) * 4 : nullptr;
}

void VulkanParticleEffect::Buffers::build_previous_vertices(const Buffers* previous)
{
    previous_scratch.resize(rendered_particle_ids.size() * 4);
    for (size_t particle = 0; particle < rendered_particle_ids.size(); ++particle)
    {
        const u64 id = rendered_particle_ids[particle];
        const ParticleSpriteVertex* matching_quad = previous ? previous->history_quad(id, particle) : nullptr;
        for (size_t corner = 0; corner < 4; ++corner)
        {
            const size_t index = particle * 4 + corner;
            ParticleHistoryVertex& vertex = previous_scratch[index];
            const auto& source = matching_quad ? matching_quad[corner] : vertex_data()[index];
            std::copy_n(source.position, 3, vertex.position);
            vertex.history_valid = matching_quad ? 1.f : -1.f;
        }
    }
}

bool VulkanParticleEffect::record_dynamic_occluder_mask(const FrameRecordingContext& frame, const ObjectVelocityPass& pass, const float (&mvp)[16],
    const float (&previous_mvp)[16], bool history_valid, bool hud, HiZExclusions& exclusions)
{
    if (!needs_dynamic_occluder_mask(hud, false))
        return true;
    if (frame.frame_index >= m_buffers.size())
        return false;
    Buffers& buffers = m_buffers[frame.frame_index];
    if (buffers.particle_frame != Device.dwFrame)
        return false;
    if (buffers.gpu_depth)
        return true;
    if (!buffers.dynamic_occluder_ready || !buffers.dynamic_occluder_index_count)
        return false;
    const auto bound_sprites = [&]
    {
        exclusions.include_billboards(buffers.vertex_data(), buffers.rendered_particle_ids.size() * 4, mvp);
        return !exclusions.unknown;
    };
    if (!buffers.vertices.handle() || !buffers.previous_vertices.handle() || !buffers.indices.handle())
        return bound_sprites();
    const Buffers* previous = history_valid ? &m_buffers[frame.frame_index ^ 1u] : nullptr;
    if (previous && previous->particle_frame + 1 != Device.dwFrame)
        previous = nullptr;
    buffers.build_previous_vertices(previous);
    const auto& previous_vertices = buffers.previous_scratch;
    xr_string error;
    if (!buffers.previous_vertices.write(0, previous_vertices.data(), previous_vertices.size() * sizeof(ParticleHistoryVertex), error))
        return bound_sprites();
    float base_rows[8]{ 1.f, 0.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f };
    if (m_matrices.enabled[0])
    {
        const auto matrix = m_matrices.values[0].evaluate(Device.fTimeGlobal, reinterpret_cast<const float*>(&Device.mView));
        for (size_t row = 0; row < 2; ++row)
            std::copy(matrix[row].begin(), matrix[row].end(), base_rows + row * 4);
    }
    return pass.draw_particle_velocity(frame, buffers.vertices.handle(), buffers.previous_vertices.handle(), buffers.indices.handle(),
               buffers.dynamic_occluder_index_count, mvp, previous_mvp, m_material, float(m_alpha_ref) / 255.f, base_rows) ||
        bound_sprites();
}

bool VulkanParticleEffect::prepare_motion_geometry(const FrameRecordingContext& frame, const DeferredPass& pass, const float (&mvp)[16], const Fvector& right,
    const Fvector& up, bool hud, bool gpu_draw_active, xr_string& error, ParticleForwardUpload* upload)
{
    if (hud || g_mobile_vulkan_quality.particle_draw_percent == 0 || (!gpu_draw_active && !m_material) || (gpu_draw_active && gpu_draw_compatible()))
        return true;
    if (!m_screen_set && !m_distortion && m_blend_mode == 0)
        return true;
    const GeometryPhase phase = m_distortion ? GeometryPhase::Distortion : GeometryPhase::Transparent;
    return record(frame, pass, mvp, right, up, hud, error, phase, true, m_distortion ? nullptr : upload);
}

bool VulkanParticleEffect::record_particle_motion(const FrameRecordingContext& frame, const ObjectVelocityPass& pass, const float (&mvp)[16],
    const float (&previous_mvp)[16], bool history_valid, bool hud, bool gpu_draw_active)
{
    if (hud ||
        g_mobile_vulkan_quality.particle_draw_percent == 0 ||
        !m_material ||
        (!m_screen_set && !m_distortion && m_blend_mode == 0) ||
        (gpu_draw_active && gpu_draw_compatible()) ||
        m_effect < 0 ||
        PAPI::ParticleManager()->GetParticlesCount(m_effect) == 0)
        return true;
    if (frame.frame_index >= m_buffers.size())
        return false;
    Buffers& buffers = m_buffers[frame.frame_index];
    if (!buffers.particle_motion_ready || buffers.particle_frame != Device.dwFrame || !buffers.particle_motion_index_count)
        return false;
    const auto& slice = buffers.motion;
    const auto vertices = slice.indices ? slice.vertices : buffers.vertices.handle();
    const auto history = slice.indices ? slice.history : buffers.previous_vertices.handle();
    const auto indices = slice.indices ? slice.indices->handle() : buffers.indices.handle();
    if (!vertices || !history || !indices)
        return false;
    const Buffers* previous = history_valid ? &m_buffers[frame.frame_index ^ 1u] : nullptr;
    if (previous && (!previous->particle_motion_ready || previous->particle_frame + 1 != Device.dwFrame))
        previous = nullptr;
    buffers.build_previous_vertices(previous);
    const auto& previous_vertices = buffers.previous_scratch;
    const size_t bytes = previous_vertices.size() * sizeof(ParticleHistoryVertex);
    if (slice.indices)
        std::memcpy(slice.history_data, previous_vertices.data(), bytes);
    else
    {
        xr_string error;
        if (!buffers.previous_vertices.write(0, previous_vertices.data(), bytes, error))
            return false;
    }
    float base_rows[8]{ 1.f, 0.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f };
    if (m_matrices.enabled[0])
    {
        const auto matrix = m_matrices.values[0].evaluate(Device.fTimeGlobal, reinterpret_cast<const float*>(&Device.mView));
        for (size_t row = 0; row < 2; ++row)
            std::copy(matrix[row].begin(), matrix[row].end(), base_rows + row * 4);
    }
    return pass.draw_particle_velocity(frame, vertices, history, indices, buffers.particle_motion_index_count, mvp, previous_mvp, m_material, 0.01f, base_rows,
        true, slice.base);
}

void VulkanParticleEffect::append_gpu_visible(xr_vector<u32>& roots) const
{
    u32 index{};
    if (gpu_visible_index(index) && std::find(roots.begin(), roots.end(), index) == roots.end())
        roots.push_back(index);
}

void VulkanParticleEffect::gpu_emitter_failed(const xr_string& error)
{
    Msg("! [renderer-vulkan] GPU particle emitter '%s': %s", m_def->name.c_str(), error.c_str());
    detach_gpu_emitter();
}

void VulkanParticleEffect::SetHudMode(BOOL value)
{
    m_hud = value;
    if (m_gpu_emitters)
    {
        xr_string error;
        if (!m_gpu_emitters->set_hud(m_gpu_emitter, value != FALSE, error))
            gpu_emitter_failed(error);
    }
}

bool VulkanParticleEffect::initialize(VkDevice device, const VkPhysicalDeviceMemoryProperties& memory, const BufferResourceDispatch& dispatch,
    GameTextureFactory& textures, DeferredPass& pass, xr_string& error)
{
    if (m_effect < 0 || m_actions < 0)
    {
        error = "particle simulator could not allocate effect/actions";
        return false;
    }
    m_device = device;
    m_memory = memory;
    m_dispatch = dispatch;
    m_textures = &textures;
    m_pass = &pass;
    if ((m_def->flags & 1u) == 0)
        return true; // Non-sprite actions still simulate.
    SurfaceMode surface{};
    MaterialDefinition definition;
    if (!textures.surface_mode(m_def->shader, m_def->texture, surface, error, &m_alpha_ref, &m_blend_mode, true, false, false, false, nullptr, nullptr, &definition))
    {
        error = "particle '" + m_def->name + "': " + error;
        release_gpu();
        return false;
    }
    m_priority = definition.priority;
    m_matrices = definition.matrices;
    m_screen_set = particle_uses_screen_program(m_def->shader, definition.class_name);
    // This game's Lua special pass overrides its serialized S_SET additive
    // state (gl/particles_xdistort.s). Keep its offset map out of color ADD.
    m_distortion = m_def->shader == "particles\\xdistort";
    m_water_contact = m_distortion && is_water_contact_effect(m_def->name);
    for (bool hud : { false, true })
    {
        if (m_distortion)
            break;
        RenderPassGraph graph;
        const bool deferred_set = !hud && !m_screen_set && m_blend_mode == 0;
        const SurfaceMode mode = hud ? SurfaceMode::Opaque : deferred_set ? SurfaceMode::AlphaTest : SurfaceMode::Transparent;
        RenderPassSelection selection{ RenderConsumer::Particle, deferred_set ? SurfaceMode::AlphaTest : SurfaceMode::Transparent, hud, false, false, false, 0,
            m_blend_mode, 0, false, -1, m_screen_set };
        selection.particle_depth = pass.water_scene_layout() != VK_NULL_HANDLE;
        const bool built = build_render_pass_graph(selection, graph, error);
        auto& node = graph.passes[0];
        if (!built ||
            (!pass.require_game_pipeline(node.vertex.c_str(), node.fragment.c_str(), mode, hud, false, error) &&
                !pass.request_game_pipeline(node.vertex, node.fragment, mode, hud, false, error)))
        {
            error = "particle '" + m_def->name + "' pass=" + (hud ? "HUD" : "world") + ": " + error;
            release_gpu();
            return false;
        }
        m_shaders[hud] = { std::move(node.vertex), std::move(node.fragment) };
    }
    if (!textures.material(m_def->texture, pass, m_material, error,
            (definition.class_name == "S_SET   " || definition.class_name == "PARTICLE") && definition.pass.clamp))
    {
        release_gpu();
        return false;
    }
    textures.pin_material(m_material);
    m_material_name = m_def->texture;
    return true;
}

void VulkanParticleEffect::release_gpu()
{
    for (auto& buffers : m_buffers)
    {
        buffers.prepared_for_color = false;
        buffers.particle_motion_ready = false;
        buffers.shared_vertices = nullptr;
        buffers.motion = {};
        buffers.previous_vertices.destroy();
        buffers.vertices.destroy();
        buffers.indices.destroy();
        buffers.capacity = 0;
    }
    if (m_material && m_textures && m_pass)
        m_textures->release_material(m_material, *m_pass);
    m_material = VK_NULL_HANDLE;
    m_shaders = {};
    m_transparent_pipeline = {};
    m_textures = nullptr;
    m_pass = nullptr;
    m_device = VK_NULL_HANDLE;
}

void VulkanParticleEffect::UpdateParent(const Fmatrix& m, const Fvector& velocity, BOOL transform)
{
    m_gpu_parent = m;
    m_gpu_parent_velocity = velocity;
    m_gpu_parent_local = transform != FALSE;
    m_gpu_parent_valid = true;
    if (m_gpu_emitters)
    {
        xr_string error;
        if (!m_gpu_emitters->set_parent(m_gpu_emitter, m, velocity, transform != FALSE, error))
            gpu_emitter_failed(error);
    }
    set_water_plane(m);
    if (transform)
        m_initial_position.set(0.f, 0.f, 0.f);
    else
        m_initial_position.set(m.c);
    if (transform)
        m_transform.set(m);
    else
    {
        m_transform.identity();
        if (m_actions >= 0)
            PAPI::ParticleManager()->Transform(m_actions, m, velocity);
    }
}

void VulkanParticleEffect::project_water_center(Fvector& center) const
{
    const auto& origin = m_water_plane.c;
    const auto normal = water_plane_normal(m_water_plane);
    const auto projected = project_particle_to_water({ center.x, center.y, center.z }, { origin.x, origin.y, origin.z }, normal);
    center.set(projected[0], projected[1], projected[2]);
}

void VulkanParticleEffect::Play()
{
    if (m_effect < 0 || m_actions < 0)
        return;
    ++m_geometry_revision;
    m_elapsed = 0.f;
    m_remainder = 0;
    m_deferred = false;
    m_playing = true;
    PAPI::ParticleManager()->PlayEffect(m_effect, m_actions);
    if (m_gpu_emitters)
    {
        xr_string error;
        if (!m_gpu_emitters->play(m_gpu_emitter, error))
            gpu_emitter_failed(error);
    }
}

void VulkanParticleEffect::Stop(BOOL deferred)
{
    if (m_effect < 0 || m_actions < 0)
        return;
    ++m_geometry_revision;
    PAPI::ParticleManager()->StopEffect(m_effect, m_actions, deferred != FALSE);
    if (m_gpu_emitters)
    {
        xr_string error;
        if (!m_gpu_emitters->stop(m_gpu_emitter, deferred != FALSE, error))
            gpu_emitter_failed(error);
    }
    m_deferred = deferred != FALSE;
    if (!m_deferred)
        m_playing = false;
}

u32 VulkanParticleEffect::ParticlesCount()
{
    return m_effect < 0 ? 0 : PAPI::ParticleManager()->GetParticlesCount(m_effect);
}

void VulkanParticleEffect::OnFrame(u32 dt)
{
    if (!m_playing)
    {
        bounds(m_visibility, m_initial_position);
        return;
    }
    m_remainder = std::min<u32>(m_remainder + std::min<u32>(dt, 1000), 1000);
    const u32 steps = std::min<u32>(m_remainder / STEP_MS, 3);
    m_remainder %= STEP_MS;
    if (steps)
        ++m_geometry_revision;
    for (u32 i = 0; i < steps; ++i)
    {
        if (m_def->time_limit >= 0.f && !m_deferred && (m_elapsed += STEP_SECONDS) > m_def->time_limit)
            Stop(TRUE);
        PAPI::ParticleManager()->Update(m_effect, m_actions, STEP_SECONDS);
        if (m_gpu_emitters)
        {
            xr_string error;
            if (!m_gpu_emitters->tick(m_gpu_emitter, STEP_MS, error))
                gpu_emitter_failed(error);
        }
        if (m_def->flags & (1u << 11))
        {
            PAPI::Particle* particles = nullptr;
            u32 count = 0;
            PAPI::ParticleManager()->GetParticles(m_effect, particles, count);
            for (u32 index = 0; index < count; ++index)
            {
                float frame =
                    particles[index].frame / 255.f + (particles[index].flags.is(PAPI::Particle::ANIMATE_CCW) ? -1.f : 1.f) * m_def->frame_rate * STEP_SECONDS;
                frame = std::fmod(frame, float(m_def->frame_count));
                if (frame < 0.f)
                    frame += m_def->frame_count;
                particles[index].frame = static_cast<u16>(frame * 255.f);
            }
        }
    }
    PAPI::Particle* particles = nullptr;
    u32 count = 0;
    PAPI::ParticleManager()->GetParticles(m_effect, particles, count);
    if (m_deferred && count == 0 && (!m_gpu_emitters || !m_gpu_emitters->draining(m_gpu_emitter)))
    {
        m_deferred = false;
        m_playing = false;
    }
    if (!count || !particles)
    {
        bounds(m_visibility, m_initial_position);
        return;
    }
    m_visibility.box.invalidate();
    float radius = 0.f;
    for (u32 i = 0; i < count; ++i)
    {
        Fvector position;
        // UpdateSpatial applies the parent transform to the visibility sphere.
        position.set(particles[i].pos);
        if (m_water_contact && !m_gpu_parent_local)
            project_water_center(position);
        m_visibility.box.modify(position);
        radius = std::max(radius, std::max(particles[i].size.x, particles[i].size.y));
    }
    m_visibility.box.grow(radius);
    m_visibility.box.getsphere(m_visibility.sphere.P, m_visibility.sphere.R);
}

bool VulkanParticleEffect::record(const FrameRecordingContext& frame, const DeferredPass& pass, const float (&mvp)[16], const Fvector& right, const Fvector& up,
    bool hud, xr_string& error, GeometryPhase phase, bool prepare_only, ParticleForwardUpload* upload)
{
    const int draw_percent = hud ? 100 : g_mobile_vulkan_quality.particle_draw_percent;
    if (!m_material || !m_device || draw_percent == 0)
        return true;
    // Refraction samples a snapshot of the completed transparent world.
    // Skipped phases must preserve geometry prepared for the matching color pass.
    if (m_distortion ? (hud ? phase != GeometryPhase::Transparent && phase != GeometryPhase::Hud : phase != GeometryPhase::Distortion) :
                      phase == GeometryPhase::Distortion)
        return true;
    if (!m_distortion && !particle_records_in_phase(hud, m_screen_set, m_blend_mode, phase))
        return true;
    const bool deferred_set = !hud && !m_screen_set && m_blend_mode == 0;
    if (frame.frame_index < m_buffers.size())
    {
        auto& buffers = m_buffers[frame.frame_index];
        const auto same_axis = [](const Fvector& a, const Fvector& b)
        {
            return a.x == b.x && a.y == b.y && a.z == b.z;
        };
        // The velocity pass has already uploaded the billboard vertices for this view.
        if (!upload &&
            !prepare_only &&
            !hud &&
            buffers.prepared_for_color &&
            buffers.particle_motion_ready &&
            buffers.particle_frame == Device.dwFrame &&
            buffers.prepared_revision == m_geometry_revision &&
            buffers.prepared_phase == phase &&
            same_axis(buffers.prepared_right, right) &&
            same_axis(buffers.prepared_up, up))
            return record_prepared(frame, pass, mvp, buffers, hud, phase);
        buffers.prepared_for_color = false;
        buffers.dynamic_occluder_ready = false;
        buffers.gpu_depth = false;
        buffers.dynamic_occluder_index_count = 0;
        buffers.particle_motion_ready = false;
        buffers.particle_motion_index_count = 0;
    }
    PAPI::Particle* particles = nullptr;
    u32 count = 0;
    PAPI::ParticleManager()->GetParticles(m_effect, particles, count);
    if (!count)
        return true;
    if (!particles || frame.frame_index >= m_buffers.size() || count > m_def->max_particles)
    {
        error = "invalid particle frame/count";
        return false;
    }
    // Limit billboards and motion geometry together. Effect simulation and
    // particle callbacks keep their original counts and timing.
    if (draw_percent < 100)
        count = (count * draw_percent + 99) / 100;
    auto& buffers = m_buffers[frame.frame_index];
    if (!upload && count > buffers.capacity)
    {
        // FrameContext waited for this frame slot's fence before invoking the recorder.
        const size_t capacity = std::min<size_t>(m_def->max_particles, std::max<size_t>(count, buffers.capacity ? buffers.capacity * 2 : 16));
        BufferResource vertices, previous_vertices, indices;
        if (!vertices.initialize(m_device, capacity * 4 * sizeof(ParticleSpriteVertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, m_memory, m_dispatch, error) ||
            !previous_vertices.initialize(m_device, capacity * 4 * sizeof(ParticleHistoryVertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, m_memory, m_dispatch, error) ||
            !create_particle_indices(indices, capacity, m_device, m_memory, m_dispatch, error))
            return false;
        buffers.vertices = std::move(vertices);
        buffers.previous_vertices = std::move(previous_vertices);
        buffers.indices = std::move(indices);
        buffers.capacity = capacity;
        buffers.scratch.resize(capacity * 4);
    }
    buffers.particle_frame = 0;
    buffers.particle_indices.clear();
    auto* vertices = buffers.scratch.data();
    buffers.shared_vertices = nullptr;
    buffers.motion = {};
    if (upload)
    {
        vertices = prepare_only ? upload->append_motion(m_device, m_memory, m_dispatch, count, buffers.motion, error) : upload->append(*this, mvp, count, error);
        if (!vertices)
            return false;
        buffers.shared_vertices = vertices;
    }
    Fvector lighting{ 1.f, 1.f, 1.f };
    if (m_weather_lighting && !hud && !deferred_set && !m_distortion && g_pGamePersistent)
    {
        const auto& env = g_pGamePersistent->Environment().CurrentEnv;
        lighting.mul(env.ambient, 2.f * g_ambient_scale);
        lighting.mad(Fvector{ env.hemi_color.x, env.hemi_color.y, env.hemi_color.z }, g_hemisphere_scale);
        lighting.mad(env.sun_color, g_sun_scale * std::max(-env.sun_dir.y, 0.f));
        lighting.clamp(Fvector{ 0.f, 0.f, 0.f }, Fvector{ 1.f, 1.f, 1.f });
    }
    const bool align_to_water = m_water_contact && !hud;
    const bool align_to_velocity = !align_to_water && (m_def->flags & (1u << 15));
    const bool scale_with_velocity = m_def->flags & (1u << 18);
    const auto water_basis = align_to_water ? particle_face_basis(water_plane_normal(m_water_plane)) : ParticleSpriteBasis{};
    const float du = m_def->frame_size[0], dv = m_def->frame_size[1];
    for (u32 i = 0; i < count; ++i)
    {
        const auto& p = particles[i];
        Fvector center = particle_world_position(p);
        float sx = p.size.x * .5f, sy = p.size.y * .5f;
        Fvector sprite_right = right, sprite_up = up;
        const Fvector velocity{ p.vel.x, p.vel.y, p.vel.z };
        const float speed = align_to_velocity || scale_with_velocity ? velocity.magnitude() : 0.f;
        if (scale_with_velocity)
        {
            sx += speed * m_def->velocity_scale[0];
            sy += speed * m_def->velocity_scale[1];
        }
        if (align_to_water)
        {
            project_water_center(center);
            sprite_right.set(water_basis.right[0], water_basis.right[1], water_basis.right[2]);
            sprite_up.set(water_basis.up[0], water_basis.up[1], water_basis.up[2]);
        }
        else if (align_to_velocity)
        {
            if (speed < EPS_S && (m_def->flags & (1u << 20)))
            {
                Fmatrix basis;
                basis.setXYZ(m_def->align_rotation[0], m_def->align_rotation[1], m_def->align_rotation[2]);
                basis.mulA_43(m_transform);
                sprite_right = basis.i;
                sprite_up = basis.k;
            }
            else if (speed >= EPS_S && (m_def->flags & (1u << 21)))
            {
                const auto basis = particle_face_basis({ velocity.x / speed, velocity.y / speed, velocity.z / speed });
                const Fvector local_right{ basis.right[0], basis.right[1], basis.right[2] };
                const Fvector local_up{ basis.up[0], basis.up[1], basis.up[2] };
                m_transform.transform_dir(sprite_right, local_right);
                m_transform.transform_dir(sprite_up, local_up);
            }
            else
            {
                Fvector direction, transformed;
                if (speed >= EPS_S)
                    direction.div(velocity, speed);
                else
                    direction.setHP(-m_def->align_rotation[1], -m_def->align_rotation[0]);
                m_transform.transform_dir(transformed, direction);
                sprite_up = transformed;
                sprite_right.crossproduct(sprite_up, Device.vCameraDirection).normalize_safe();
            }
        }
        const auto [u0, v0] = particle_sprite_uv_origin(p.frame, m_def->frame_count, m_def->frame_columns, m_def->frame_size);
        const float sine = std::sin(p.rot.x), cosine = std::cos(p.rot.x);
        // FVF::LIT sends the simulation's ARGB tint to the particle shader.
        std::array<u8, 4> tint{ u8(p.color >> 16), u8(p.color >> 8), u8(p.color), u8(p.color >> 24) };
        if (m_weather_lighting)
        {
            for (size_t channel = 0; channel < 3; ++channel)
                tint[channel] = u8(tint[channel] * lighting[channel] + .5f);
            if (!hud && !m_screen_set && !m_distortion && m_blend_mode == 1)
            {
                Fvector relative;
                relative.sub(center, Device.vCameraPosition);
                const float depth = relative.dotproduct(Device.vCameraDirection);
                const float fade = weather_particle_opacity(depth, 2.f * std::max(sx, sy), VIEWPORT_NEAR);
                tint[3] = u8(tint[3] * fade + .5f);
            }
        }

        for (u32 corner = 0; corner < 4; ++corner)
        {
            const auto sprite = particle_sprite_corner(corner, sx, sy, sine, cosine);
            auto& v = vertices[i * 4 + corner];
            const float rotated_x = sprite.right, rotated_y = sprite.up;
            v.position[0] = center.x + sprite_right.x * rotated_x + sprite_up.x * rotated_y;
            v.position[1] = center.y + sprite_right.y * rotated_x + sprite_up.y * rotated_y;
            v.position[2] = center.z + sprite_right.z * rotated_x + sprite_up.z * rotated_y;
            v.uv[0] = u0 + sprite.u * du;
            v.uv[1] = v0 + sprite.v * dv;
            std::copy(tint.begin(), tint.end(), v.baked);
        }
    }
    if (!upload && !buffers.vertices.write(0, vertices, size_t(count) * 4 * sizeof(ParticleSpriteVertex), error))
        return false;
    buffers.rendered_particle_ids.resize(count);
    buffers.largest_rendered_id = 0;
    for (u32 i = 0; i < count; ++i)
    {
        const u64 id = i < m_particle_ids.size() ? m_particle_ids[i] : 0;
        buffers.rendered_particle_ids[i] = id;
        buffers.largest_rendered_id = std::max(buffers.largest_rendered_id, id);
    }
    buffers.particle_frame = Device.dwFrame;
    if (deferred_set)
    {
        buffers.dynamic_occluder_ready = true;
        buffers.dynamic_occluder_index_count = count * 6;
    }
    buffers.particle_motion_ready = true;
    buffers.particle_motion_index_count = count * 6;
    if (prepare_only)
    {
        buffers.prepared_for_color = !hud;
        buffers.prepared_revision = m_geometry_revision;
        buffers.prepared_phase = phase;
        buffers.prepared_right = right;
        buffers.prepared_up = up;
        return true;
    }
    return upload || record_prepared(frame, pass, mvp, buffers, hud, phase);
}

bool VulkanParticleEffect::record_prepared(const FrameRecordingContext& frame, const DeferredPass& pass, const float (&mvp)[16], const Buffers& buffers,
    bool hud, GeometryPhase phase) const
{
    const u32 indices = buffers.particle_motion_index_count;
    if (buffers.motion.indices)
        return record_forward(frame, pass, mvp, buffers.motion.vertices, buffers.motion.indices->handle(), indices, buffers.motion.base);
    if (m_distortion)
    {
        const bool recorded =
            pass.record_distortion(frame, buffers.vertices.handle(), buffers.indices.handle(), indices, mvp, m_material, phase == GeometryPhase::Distortion);
        if (recorded && !hud && phase == GeometryPhase::Distortion && frame.fsr_mask_sources)
        {
            frame.note_fsr_source(FsrMaskSource::Distortion);
            if (frame.fsr_mask_sources->capturing())
            {
                FsrMaskDraw draw(mvp, m_material);
                draw.vertices = buffers.vertices.handle();
                draw.indices = buffers.indices.handle();
                draw.count = indices;
                frame.fsr_mask_sources->particle(draw);
            }
        }
        return recorded;
    }
    const bool deferred_set = !hud && !m_screen_set && m_blend_mode == 0;
    const auto& shaders = m_shaders[hud];
    pcstr vertex = shaders.vertex.c_str();
    pcstr fragment = shaders.fragment.c_str();
    return deferred_set ? pass.record_geometry(frame, buffers.vertices.handle(), buffers.indices.handle(), indices, mvp, m_material, SurfaceMode::AlphaTest, 0,
                              vertex, fragment, float(m_alpha_ref) / 255.f, nullptr, 1.f, nullptr, nullptr, 0, &m_matrices) :
        hud             ? pass.record_hud(frame, buffers.vertices.handle(), buffers.indices.handle(), indices, mvp, m_material, 0, vertex, fragment,
                              float(m_alpha_ref) / 255.f, nullptr, 0, &m_matrices) :
                          record_forward(frame, pass, mvp, buffers.vertices.handle(), buffers.indices.handle(), indices, 0);
}

bool VulkanParticleEffect::record_forward(const FrameRecordingContext& frame, const DeferredPass& pass, const float (&mvp)[16], VkBuffer vertices,
    VkBuffer indices, u32 index_count, s32 vertex_base) const
{
    const auto& shaders = m_shaders[false];
    const bool recorded = pass.record_transparent(frame, vertices, indices, index_count, mvp, m_material, 0, shaders.vertex.c_str(), shaders.fragment.c_str(),
        nullptr, float(m_alpha_ref) / 255.f, nullptr, 1.f, vertex_base, &m_matrices, 0, VK_NULL_HANDLE, 0, &m_transparent_pipeline);
    if (recorded && index_count && frame.fsr_mask_sources)
    {
        frame.note_fsr_source(FsrMaskSource::Particle);
        if (frame.fsr_mask_sources->capturing())
        {
            FsrMaskDraw draw(mvp, m_material);
            draw.vertices = vertices;
            draw.indices = indices;
            draw.count = index_count;
            draw.base = vertex_base;
            if (m_matrices.enabled[0])
            {
                const auto matrix = m_matrices.values[0].evaluate(Device.fTimeGlobal, reinterpret_cast<const float*>(&Device.mView));
                for (size_t row = 0; row < 2; ++row)
                    std::copy_n(matrix[row].begin(), 4, draw.constants.begin() + 16 + row * 4);
            }
            frame.fsr_mask_sources->particle(draw);
        }
    }
    return recorded;
}

void ParticleForwardUpload::begin()
{
    m_page_index = 0;
    m_motion_count = 0;
    if (!m_pages.empty())
        m_pages.front().used = 0;
    m_max_quads = 0;
    m_packets.clear();
    m_draw_ends.clear();
}

ParticleSpriteVertex* ParticleForwardUpload::append(const VulkanParticleEffect& effect, const float (&mvp)[16], u32 count, xr_string& error)
{
    auto* vertices = allocate(effect.m_device, effect.m_memory, effect.m_dispatch, count, nullptr, error);
    if (!vertices)
        return nullptr;
    const auto& page = m_pages[m_page_index];
    auto& packet = m_packets.emplace_back();
    packet.effect = &effect;
    std::copy(std::begin(mvp), std::end(mvp), packet.mvp);
    packet.vertices = page.buffer.handle();
    packet.quads = count;
    packet.vertex_base = static_cast<s32>(page.used - size_t(count) * 4);
    return vertices;
}

ParticleSpriteVertex* ParticleForwardUpload::append_motion(VkDevice device, const VkPhysicalDeviceMemoryProperties& memory,
    const BufferResourceDispatch& dispatch, u32 count, MotionSlice& slice, xr_string& error)
{
    slice = {};
    return allocate(device, memory, dispatch, count, &slice, error);
}

ParticleSpriteVertex* ParticleForwardUpload::allocate(VkDevice device, const VkPhysicalDeviceMemoryProperties& memory, const BufferResourceDispatch& dispatch,
    u32 count, MotionSlice* slice, xr_string& error)
{
    if (!count || count > INT32_MAX / 4 || count > UINT32_MAX / 6 || size_t(count) > SIZE_MAX / (4 * sizeof(ParticleSpriteVertex)))
    {
        error = "invalid particle upload size";
        return nullptr;
    }
    const size_t vertex_count = size_t(count) * 4;
    if (!m_pages.empty() && m_pages[m_page_index].used && vertex_count > m_pages[m_page_index].capacity() - m_pages[m_page_index].used)
    {
        ++m_page_index;
        if (m_page_index < m_pages.size())
            m_pages[m_page_index].used = 0;
    }
    if (m_page_index == m_pages.size())
        m_pages.emplace_back();
    auto& page = m_pages[m_page_index];
    if (vertex_count > page.capacity())
    {
        // A page is replaced only before it has any geometry in this frame
        // slot. The frame fence has retired its previous commands.
        constexpr size_t default_page_vertices = 16384;
        const size_t capacity = std::max(vertex_count, default_page_vertices);
        VertexPage replacement;
        constexpr auto host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        const auto allocate_vertices = [&](VkMemoryPropertyFlags flags)
        {
            return replacement.buffer
                .initialize(device, capacity * sizeof(ParticleSpriteVertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, flags, memory, dispatch, error);
        };
        // Small CPU stores are expensive through an uncached mapping. Keep
        // the original bulk upload on devices without cached vertex memory.
        if (allocate_vertices(host | VK_MEMORY_PROPERTY_HOST_CACHED_BIT))
            replacement.mapped = ::new (replacement.buffer.mapped_data()) ParticleSpriteVertex[capacity];
        else
        {
            if (!allocate_vertices(host))
                return nullptr;
            replacement.scratch.resize(capacity);
        }
        page = std::move(replacement);
    }
    if (slice)
    {
        if (!page.history.handle() &&
            !page.history.initialize(device, page.capacity() * sizeof(ParticleHistoryVertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, memory, dispatch, error))
            return nullptr;
        auto* data = static_cast<unsigned char*>(page.history.mapped_data()) + page.used * sizeof(ParticleHistoryVertex);
        ++m_motion_count;
        *slice = { page.buffer.handle(), page.history.handle(), &m_indices, static_cast<s32>(page.used), data };
    }
    auto* vertices = page.data() + page.used;
    page.used += vertex_count;
    m_max_quads = std::max(m_max_quads, count);
    return vertices;
}

bool ParticleForwardUpload::finish_upload(VkDevice device, const VkPhysicalDeviceMemoryProperties& memory, const BufferResourceDispatch& dispatch,
    xr_string& error)
{
    for (size_t i = 0; i < pages_used(); ++i)
    {
        auto& page = m_pages[i];
        if (!page.mapped && !page.buffer.write(0, page.scratch.data(), page.used * sizeof(ParticleSpriteVertex), error))
            return false;
    }
    return m_max_quads * 6 * sizeof(u32) <= m_indices.size() ||
        create_particle_indices(m_indices, std::max<size_t>(m_max_quads, m_indices.size() / (3 * sizeof(u32))), device, memory, dispatch, error);
}

bool ParticleForwardUpload::record(const FrameRecordingContext& frame, const DeferredPass& pass, size_t draw) const
{
    const size_t end = m_draw_ends[draw];
    for (size_t i = draw ? m_draw_ends[draw - 1] : 0; i < end; ++i)
    {
        const auto& packet = m_packets[i];
        if (!packet.effect->record_forward(frame, pass, packet.mvp, packet.vertices, m_indices.handle(), packet.quads * 6, packet.vertex_base))
            return false;
    }
    return true;
}

VulkanParticleGroup::VulkanParticleGroup(xr_shared_ptr<const ParticleCatalog> catalog, const ParticleGroupDef& def) : m_catalog(std::move(catalog)), m_def(&def)
{
    m_initial_position.set(0, 0, 0);
    m_parent.identity();
    bounds(m_visibility, m_initial_position);
    for (const auto& item : def.effects)
        m_effects.push_back(xr_make_unique<VulkanParticleEffect>(m_catalog, *m_catalog->effect(item.effect)));
    m_entry_phases.resize(m_effects.size(), ParticleGroupEntryPhase::Waiting);
    m_related.resize(m_effects.size());
    for (size_t i = 0; i < m_effects.size(); ++i)
        m_effects[i]->set_events(
            [this, i](bool birth, PAPI::Particle& particle, u32 index)
            {
                on_particle(i, birth, particle, index);
            });
}

VulkanParticleGroup::~VulkanParticleGroup()
{
    detach_gpu_emitters();
    for (auto& effect : m_effects)
        effect->set_events({});
}

void VulkanParticleGroup::visit_effects(const std::function<void(const VulkanParticleEffect&)>& visit) const
{
    for (const auto& effect : m_effects)
        visit(*effect);
    for (const auto& child : m_triggered)
        visit(*child.effect);
}

bool VulkanParticleGroup::attach_gpu_emitters(GpuParticleEmitters& emitters, xr_string& error)
{
    if (m_playing || !m_triggered.empty())
    {
        error = "GPU emitters must be attached before the group starts";
        return false;
    }
    for (const auto& effect : m_effects)
        if (effect->gpu_emitter_handle())
        {
            error = "particle group already has GPU emitters";
            return false;
        }
    // Avoid creating and immediately retiring part of a group when the
    // remaining slots cannot cover it. The complete group stays on the CPU.
    if (!emitters.can_allocate(m_effects.size()))
    {
        error = "GPU particle root emitter capacity exhausted";
        return false;
    }

    struct Children
    {
        u32 birth{ GPU_PAPI_INVALID }, play{ GPU_PAPI_INVALID }, death{ GPU_PAPI_INVALID };
    };

    xr_vector<Children> children(m_def->effects.size());
    for (size_t i = 0; i < m_def->effects.size(); ++i)
    {
        const auto& item = m_def->effects[i];
        const auto resolve = [&](u32 bit, const xr_string& name, u32& result)
        {
            if (!(item.flags & bit))
                return true;
            const auto* child = m_catalog->effect(name);
            if (!child)
            {
                error = "missing GPU particle group child: " + name;
                return false;
            }
            if ((bit == 32u || bit == 64u) && !(child->flags & (1u << 14)))
            {
                error = "unlimited GPU particle group child: " + name;
                return false;
            }
            return emitters.register_program(*child, result, error);
        };
        if (!resolve(32u, item.on_birth, children[i].birth) || !resolve(2u, item.on_play, children[i].play) || !resolve(64u, item.on_dead, children[i].death))
            return false;
    }
    for (size_t i = 0; i < m_effects.size(); ++i)
    {
        if (!m_effects[i]->attach_gpu_emitter(emitters, error) ||
            !emitters.children(m_effects[i]->gpu_emitter_handle(), children[i].birth, children[i].play, children[i].death, m_def->effects[i].flags, error))
        {
            detach_gpu_emitters();
            return false;
        }
    }
    error.clear();
    return true;
}

void VulkanParticleGroup::detach_gpu_emitters()
{
    for (auto& effect : m_effects)
        effect->detach_gpu_emitter();
}

void VulkanParticleGroup::append_gpu_visible(xr_vector<u32>& roots) const
{
    for (const auto& effect : m_effects)
        effect->append_gpu_visible(roots);
}

bool VulkanParticleGroup::initialize(VkDevice device, const VkPhysicalDeviceMemoryProperties& memory, const BufferResourceDispatch& dispatch,
    GameTextureFactory& textures, DeferredPass& pass, xr_string& error)
{
    m_device = device;
    m_memory = memory;
    m_dispatch = dispatch;
    m_textures = &textures;
    m_pass = &pass;
    for (auto& effect : m_effects)
        if (!effect->initialize(device, memory, dispatch, textures, pass, error))
        {
            OnDeviceDestroy();
            return false;
        }
    return true;
}

void VulkanParticleGroup::OnDeviceDestroy()
{
    detach_gpu_emitters();
    // Triggered children may have been created after initialize(). Release
    // them before the catalog/pass leases are detached; a later initialize()
    // must start with only the definition's persistent effects.
    for (auto& item : m_triggered)
        item.effect->set_events({});
    m_triggered.clear();
    m_pending.clear();
    for (auto& roots : m_related)
        roots.clear();
    for (auto& effect : m_effects)
        effect->OnDeviceDestroy();
    m_textures = nullptr;
    m_pass = nullptr;
    m_device = VK_NULL_HANDLE;
}

void VulkanParticleGroup::UpdateParent(const Fmatrix& m, const Fvector& velocity, BOOL transform)
{
    if (transform)
        m_initial_position.set(0.f, 0.f, 0.f);
    else
        m_initial_position.set(m.c);
    m_parent.set(m);
    m_transform_parent = transform != FALSE;
    for (auto& effect : m_effects)
        effect->UpdateParent(m, velocity, transform);
}

void VulkanParticleGroup::Play()
{
    m_time = 0.f;
    m_deferred = false;
    m_playing = true;
    std::fill(m_entry_phases.begin(), m_entry_phases.end(), ParticleGroupEntryPhase::Waiting);
    for (auto& effect : m_effects)
        effect->Stop(FALSE);
    for (auto& item : m_triggered)
        item.effect->Stop(FALSE);
    m_pending.clear();
    for (auto& child : m_triggered)
        child.related = false;
    for (auto& roots : m_related)
        roots.clear();
}

void VulkanParticleGroup::Stop(BOOL deferred)
{
    m_deferred = deferred != FALSE;
    if (!m_deferred)
        m_playing = false;
    for (auto& effect : m_effects)
        effect->Stop(deferred);
    for (auto& item : m_triggered)
        item.effect->Stop(deferred);
    if (!deferred)
    {
        m_pending.clear();
        for (auto& child : m_triggered)
            child.related = false;
        for (auto& roots : m_related)
            roots.clear();
    }
}

void VulkanParticleGroup::OnFrame(u32 dt)
{
    if (!m_playing)
    {
        bounds(m_visibility, m_initial_position);
        return;
    }
    const float next = m_time + dt / 1000.f;
    for (size_t i = 0; i < m_effects.size(); ++i)
    {
        auto& effect = *m_effects[i];
        const auto& item = m_def->effects[i];
        if ((item.flags & ENABLED) && !m_deferred)
        {
            auto& phase = m_entry_phases[i];
            const auto next_phase = advance_particle_group_entry(phase, next, item.begin, item.end);
            if (phase != next_phase)
            {
                phase = next_phase;
                if (phase == ParticleGroupEntryPhase::Emitting)
                    effect.Play();
                else if (effect.IsPlaying())
                    effect.Stop(item.flags & DEFERRED_STOP);
            }
        }
        effect.OnFrame(dt);
    }
    for (const auto& event : m_pending)
    {
        auto& roots = m_related[event.root];
        if (event.kind == Pending::Kind::RelatedDeath)
        {
            if (event.particle_index < roots.size())
            {
                const size_t child = roots[event.particle_index];
                if (child < m_triggered.size())
                {
                    m_triggered[child].effect->Stop(TRUE);
                    m_triggered[child].related = false;
                }
                roots[event.particle_index] = roots.back();
                roots.pop_back();
            }
        }
        else
        {
            const bool is_related = event.kind == Pending::Kind::RelatedBirth;
            const size_t child = spawn(event.name, event.position, event.velocity, is_related, event.root);
            if (is_related)
                roots.push_back(child);
        }
    }
    m_pending.clear();
    for (size_t root = 0; root < m_effects.size(); ++root)
    {
        PAPI::Particle* particles = nullptr;
        u32 count = 0;
        m_effects[root]->particles(particles, count);
        for (size_t i = 0; particles && i < count && i < m_related[root].size(); ++i)
        {
            const size_t child_index = m_related[root][i];
            if (child_index >= m_triggered.size())
                continue;
            auto& child = *m_triggered[child_index].effect;
            Fvector position, velocity;
            if (m_transform_parent)
                m_parent.transform_tiny(position, particles[i].pos);
            else
                position.set(particles[i].pos);
            velocity.sub(particles[i].pos, particles[i].posB);
            velocity.div(STEP_SECONDS);
            if (m_transform_parent)
                m_parent.transform_dir(velocity);
            Fmatrix frame = m_transform_parent ? m_parent : Fidentity;
            frame.c.set(position);
            child.UpdateParent(frame, velocity, FALSE);
            // The related particle can move above the liquid. Its simulation
            // frame must not replace the original impact plane for refraction.
            child.set_water_plane(m_parent);
            if (!m_deferred && !child.IsPlaying() && (m_def->effects[root].flags & (1u << 4)))
                child.Play();
        }
    }
    for (auto& child : m_triggered)
        if (child.effect->IsPlaying())
            child.effect->OnFrame(dt);
    m_time = next;
    if (!m_deferred && m_def->time_limit > 0.f && m_time > m_def->time_limit)
        Stop(TRUE);
    if (m_deferred)
    {
        // A newly started child can be active before its first fixed simulation
        // step creates particles. Keep advancing the group until it drains.
        bool active = false;
        visit_effects(
            [&](const VulkanParticleEffect& effect)
            {
                active = active || effect.simulation_active();
            });
        if (!active)
        {
            m_playing = false;
            m_deferred = false;
        }
    }
    m_visibility.box.invalidate();
    for (const auto& effect : m_effects)
    {
        m_visibility.box.modify(effect->getVisData().box.vMin);
        m_visibility.box.modify(effect->getVisData().box.vMax);
    }
    // Triggered children simulate in world space even for a local group.
    Fmatrix inverse;
    if (m_transform_parent && !m_triggered.empty())
        inverse.invert(m_parent);
    for (const auto& child : m_triggered)
    {
        Fbox box = child.effect->getVisData().box;
        if (m_transform_parent)
            box.xform(inverse);
        m_visibility.box.modify(box.vMin);
        m_visibility.box.modify(box.vMax);
    }
    if (m_effects.empty() && m_triggered.empty())
        bounds(m_visibility, m_initial_position);
    else
        m_visibility.box.getsphere(m_visibility.sphere.P, m_visibility.sphere.R);
}

u32 VulkanParticleGroup::ParticlesCount()
{
    u32 count = 0;
    for (auto& effect : m_effects)
        count += effect->ParticlesCount();
    for (auto& child : m_triggered)
        count += child.effect->ParticlesCount();
    return count;
}

void VulkanParticleGroup::SetHudMode(BOOL value)
{
    m_hud = value != FALSE;
    for (auto& effect : m_effects)
        effect->SetHudMode(value);
    for (auto& child : m_triggered)
        child.effect->SetHudMode(value);
}

bool VulkanParticleGroup::record(const FrameRecordingContext& frame, const DeferredPass& pass, const float (&mvp)[16], const Fvector& right, const Fvector& up,
    bool hud, xr_string& error, GeometryPhase phase, int priority_filter, const std::function<bool(VulkanParticleEffect&)>& gpu_record,
    const std::function<bool(VulkanParticleEffect&, VulkanParticleEffect&)>& gpu_child_record, ParticleForwardUpload* upload)
{
    for (auto& effect : m_effects)
        if ((priority_filter < 0 || effect->priority() == priority_filter) &&
            !(gpu_record && gpu_record(*effect)) &&
            !effect->record(frame, pass, mvp, right, up, hud, error, phase, false, upload))
            return false;

    struct DrawnChild
    {
        size_t root;
        xr_string name;
        bool handled;
    };

    xr_vector<DrawnChild> drawn;
    for (auto& child : m_triggered)
    {
        if (priority_filter >= 0 && child.effect->priority() != priority_filter)
            continue;
        bool handled = false;
        if (gpu_child_record && child.root < m_effects.size())
        {
            auto found = std::find_if(drawn.begin(), drawn.end(),
                [&](const DrawnChild& item)
                {
                    return item.root == child.root && item.name == child.name;
                });
            if (found == drawn.end())
            {
                handled = gpu_child_record(*m_effects[child.root], *child.effect);
                drawn.push_back({ child.root, child.name, handled });
            }
            else
            {
                handled = found->handled;
                if (handled && phase == GeometryPhase::OpaqueAndAlphaTest && !hud)
                    child.effect->invalidate_dynamic_occluder_history(frame.frame_index);
            }
        }
        if (!handled && !child.effect->record(frame, pass, mvp, right, up, hud, error, phase, false, upload))
            return false;
    }
    return true;
}

bool VulkanParticleGroup::prepare_motion_geometry(const FrameRecordingContext& frame, const DeferredPass& pass, const float (&mvp)[16], const Fvector& right,
    const Fvector& up, bool hud, bool gpu_draw_active, xr_string& error, ParticleForwardUpload* upload)
{
    if (hud)
        return true;
    for (auto& effect : m_effects)
        if (!effect->prepare_motion_geometry(frame, pass, mvp, right, up, hud, gpu_draw_active, error, upload))
            return false;
    for (auto& child : m_triggered)
    {
        const bool gpu_child = gpu_draw_active && child.root < m_effects.size() && m_effects[child.root]->gpu_draw_compatible();
        if (!gpu_child && !child.effect->prepare_motion_geometry(frame, pass, mvp, right, up, hud, gpu_draw_active, error, upload))
            return false;
    }
    return true;
}

bool VulkanParticleGroup::record_particle_motion(const FrameRecordingContext& frame, const ObjectVelocityPass& pass, const float (&mvp)[16],
    const float (&previous_mvp)[16], bool history_valid, bool hud, bool gpu_draw_active, bool transparent_only, int priority_filter,
    const std::function<bool(VulkanParticleEffect&)>& gpu_record, const std::function<bool(VulkanParticleEffect&, VulkanParticleEffect&)>& gpu_child_record)
{
    if (hud)
        return true;
    for (const auto& effect : m_effects)
        if (priority_filter < 0 || effect->priority() == priority_filter)
        {
            const bool gpu_handled = gpu_record && gpu_record(*effect);
            if (!gpu_handled &&
                transparent_only &&
                !effect->record_particle_motion(frame, pass, mvp, previous_mvp, history_valid, hud, gpu_record ? false : gpu_draw_active))
                return false;
        }

    struct DrawnChild
    {
        size_t root;
        xr_string name;
        bool handled;
    };

    xr_vector<DrawnChild> drawn;
    for (const auto& child : m_triggered)
    {
        if (priority_filter >= 0 && child.effect->priority() != priority_filter)
            continue;
        const bool gpu_child = gpu_draw_active && child.root < m_effects.size() && m_effects[child.root]->gpu_draw_compatible();
        bool gpu_handled = false;
        if (gpu_child_record && child.root < m_effects.size())
        {
            auto found = std::find_if(drawn.begin(), drawn.end(),
                [&](const DrawnChild& item)
                {
                    return item.root == child.root && item.name == child.name;
                });
            if (found == drawn.end())
            {
                gpu_handled = gpu_child_record(*m_effects[child.root], *child.effect);
                drawn.push_back({ child.root, child.name, gpu_handled });
            }
            else
                gpu_handled = found->handled;
        }
        if (!gpu_handled &&
            transparent_only &&
            !child.effect->record_particle_motion(frame, pass, mvp, previous_mvp, history_valid, hud,
                gpu_child_record ? false :
                    gpu_child    ? true :
                                   gpu_draw_active))
            return false;
    }
    return true;
}

bool VulkanParticleGroup::supports_dynamic_occluder_mask(bool hud, bool gpu_draw_active) const
{
    for (const auto& effect : m_effects)
        if (!effect->supports_dynamic_occluder_mask(hud, gpu_draw_active))
            return false;
    for (const auto& child : m_triggered)
        if (!child.effect->supports_dynamic_occluder_mask(hud, gpu_draw_active))
            return false;
    return true;
}

bool VulkanParticleGroup::record_dynamic_occluder_mask(const FrameRecordingContext& frame, const ObjectVelocityPass& pass, const float (&mvp)[16],
    const float (&previous_mvp)[16], bool history_valid, bool hud, HiZExclusions& exclusions)
{
    for (const auto& effect : m_effects)
        if (!effect->record_dynamic_occluder_mask(frame, pass, mvp, previous_mvp, history_valid, hud, exclusions))
            return false;
    for (const auto& child : m_triggered)
        if (!child.effect->record_dynamic_occluder_mask(frame, pass, mvp, previous_mvp, history_valid, hud, exclusions))
            return false;
    return true;
}

void VulkanParticleGroup::invalidate_dynamic_occluder_history(u32 frame_index)
{
    for (auto& effect : m_effects)
        effect->invalidate_dynamic_occluder_history(frame_index);
    for (auto& child : m_triggered)
        child.effect->invalidate_dynamic_occluder_history(frame_index);
}

bool VulkanParticleEffect::has_active_distortion() const
{
    return m_distortion && m_material && m_effect >= 0 && PAPI::ParticleManager()->GetParticlesCount(m_effect) != 0;
}

bool VulkanParticleGroup::has_distortion() const
{
    for (const auto& effect : m_effects)
        if (effect->has_active_distortion())
            return true;
    for (const auto& child : m_triggered)
        if (child.effect->has_active_distortion())
            return true;
    return false;
}

bool VulkanParticleGroup::has_priority(u8 priority) const
{
    for (const auto& effect : m_effects)
        if (effect->priority() == priority)
            return true;
    for (const auto& child : m_triggered)
        if (child.effect->priority() == priority)
            return true;
    return false;
}

void VulkanParticleGroup::on_particle(size_t index, bool birth, PAPI::Particle& particle, u32 particle_index)
{
    const auto& item = m_def->effects[index];
    Fvector position;
    if (m_transform_parent)
        m_parent.transform_tiny(position, particle.pos);
    else
        position.set(particle.pos);
    Fvector velocity;
    velocity.sub(particle.pos, particle.posB);
    velocity.div(STEP_SECONDS);
    if (m_transform_parent)
        m_parent.transform_dir(velocity);
    if (birth && (item.flags & (1u << 5)) && !item.on_birth.empty())
        m_pending.push_back({ item.on_birth, position, velocity, index, particle_index, Pending::Kind::Free });
    if ((item.flags & (1u << 1)) && !item.on_play.empty())
        m_pending.push_back({ item.on_play, position, velocity, index, particle_index, birth ? Pending::Kind::RelatedBirth : Pending::Kind::RelatedDeath });
    if (!birth && (item.flags & (1u << 6)) && !item.on_dead.empty())
        m_pending.push_back({ item.on_dead, position, velocity, index, particle_index, Pending::Kind::Free });
}

size_t VulkanParticleGroup::spawn(const xr_string& name, const Fvector& position, const Fvector& velocity, bool related, size_t root)
{
    const auto* def = m_catalog->effect(name);
    if (!def)
        return SIZE_MAX;
    VulkanParticleEffect* effect = nullptr;
    size_t child_index = 0;
    for (; child_index < m_triggered.size(); ++child_index)
        if (auto& child = m_triggered[child_index]; child.name == name && !child.related && !child.effect->IsPlaying() && !child.effect->ParticlesCount())
        {
            effect = child.effect.get();
            child.related = related;
            child.root = root;
            break;
        }
    if (!effect)
    {
        auto child = xr_make_unique<VulkanParticleEffect>(m_catalog, *def);
        if (m_device)
        {
            xr_string error;
            if (!child->initialize(m_device, m_memory, m_dispatch, *m_textures, *m_pass, error))
            {
                Msg("! [renderer-vulkan] particle child '%s': %s", name.c_str(), error.c_str());
                return SIZE_MAX;
            }
        }
        effect = child.get();
        child_index = m_triggered.size();
        m_triggered.push_back({ name, std::move(child), related, root });
    }
    // Child actions inherit the emitter frame, as in ParticleGroup::StartFreeChild.
    // Translation alone loses the surface orientation of water impact emitters.
    Fmatrix parent = m_transform_parent ? m_parent : Fidentity;
    parent.c.set(position);
    effect->SetHudMode(m_hud);
    effect->UpdateParent(parent, velocity, FALSE);
    effect->set_water_plane(m_parent);
    effect->Play();
    return child_index;
}
} // namespace xray::render::vulkan
