#include "xrEngine/stdafx.h"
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

#include <algorithm>
#include <cctype>
#include <cmath>
#include <limits>
#include <new>

namespace xray::render::vulkan
{
namespace
{
constexpr u32 step_ms = 33;
constexpr float step_seconds = .033f;
constexpr u32 enabled = 1u << 2;
constexpr u32 deferred_stop = 1u;

bool create_particle_indices(BufferResource& buffer, size_t quads, VkDevice device, const VkPhysicalDeviceMemoryProperties& memory,
    const BufferResourceDispatch& dispatch, std::string& error)
{
    BufferResource replacement;
    if (!replacement.initialize(device, quads * 6 * sizeof(uint32_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, memory, dispatch, error))
        return false;
    xr_vector<uint32_t> indices(quads * 6);
    constexpr uint32_t corners[]{ 0, 1, 2, 0, 2, 3 };
    for (size_t quad = 0; quad < quads; ++quad)
        for (size_t corner = 0; corner < 6; ++corner)
            indices[quad * 6 + corner] = uint32_t(quad * 4) + corners[corner];
    if (!replacement.write(0, indices.data(), indices.size() * sizeof(uint32_t), error))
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
    const auto& def = *effect.def_;
    if (index >= effect.particle_ids_.size())
        effect.particle_ids_.resize(size_t(index) + 1);
    if (!effect.next_particle_id_)
        ++effect.next_particle_id_;
    effect.particle_ids_[index] = effect.next_particle_id_++;
    if (def.flags & (1u << 12))
        particle.frame = static_cast<u16>(Random.randI(def.frame_count) * 255);
    if ((def.flags & (1u << 11)) && (def.flags & (1u << 13)) && Random.randI(2))
        particle.flags.set(PAPI::Particle::ANIMATE_CCW, TRUE);
    if (effect.events_)
        effect.events_(true, particle, index);
}

void VulkanParticleEffect::on_dead(void* owner, u32, PAPI::Particle& particle, u32 index)
{
    auto& effect = *static_cast<VulkanParticleEffect*>(owner);
    if (effect.effect_ >= 0)
    {
        const u32 count = PAPI::ParticleManager()->GetParticlesCount(effect.effect_);
        if (count && index < count && index < effect.particle_ids_.size())
        {
            const size_t last = size_t(count) - 1;
            if (index != last && last < effect.particle_ids_.size())
                effect.particle_ids_[index] = effect.particle_ids_[last];
            if (last < effect.particle_ids_.size())
                effect.particle_ids_[last] = 0;
        }
    }
    if (effect.events_)
        effect.events_(false, particle, index);
}

void VulkanParticleEffect::set_events(std::function<void(bool, PAPI::Particle&, u32)> events)
{
    events_ = std::move(events);
}

void VulkanParticleEffect::particles(PAPI::Particle*& data, u32& count) const
{
    data = nullptr;
    count = 0;
    if (effect_ >= 0)
        PAPI::ParticleManager()->GetParticles(effect_, data, count);
}

Fvector VulkanParticleEffect::particle_world_position(const PAPI::Particle& particle) const
{
    Fvector center;
    transform_.transform_tiny(center, particle.pos);
    return center;
}

VulkanParticleEffect::VulkanParticleEffect(xr_shared_ptr<const ParticleCatalog> catalog, const ParticleEffectDef& def)
    : catalog_(std::move(catalog)), def_(&def)
{
    water_plane_.identity();
    transform_.identity();
    gpu_parent_.identity();
    initial_position_.set(0, 0, 0);
    bounds(visibility_, initial_position_);
    auto* manager = PAPI::ParticleManager();
    effect_ = manager->CreateEffect(def.max_particles);
    actions_ = manager->CreateActionList();
    if (effect_ >= 0 && actions_ >= 0)
    {
        IReader reader(const_cast<uint8_t*>(def.actions.data()), def.actions.size());
        manager->LoadActions(actions_, reader);
        manager->SetMaxParticles(effect_, def.max_particles);
        manager->SetCallback(effect_, on_birth, on_dead, this, 0);
    }
}

VulkanParticleEffect::~VulkanParticleEffect()
{
    detach_gpu_emitter();
    release_gpu();
    auto* manager = PAPI::ParticleManager();
    if (effect_ >= 0)
        manager->DestroyEffect(effect_);
    if (actions_ >= 0)
        manager->DestroyActionList(actions_);
}

bool VulkanParticleEffect::attach_gpu_emitter(GpuParticleEmitters& emitters, std::string& error)
{
    if (gpu_emitters_ || playing_ || ParticlesCount())
    {
        error = "GPU emitter must be attached before the particle effect starts";
        return false;
    }
    uint64_t handle{};
    if (!emitters.create(*def_, handle, error))
        return false;
    if (gpu_parent_valid_ && !emitters.set_parent(handle, gpu_parent_, gpu_parent_velocity_, gpu_parent_local_, error))
    {
        std::string ignored;
        emitters.destroy(handle, ignored);
        return false;
    }
    if (hud_ && !emitters.set_hud(handle, true, error))
    {
        std::string ignored;
        emitters.destroy(handle, ignored);
        return false;
    }
    gpu_emitters_ = &emitters;
    gpu_emitter_ = handle;
    error.clear();
    return true;
}

void VulkanParticleEffect::detach_gpu_emitter()
{
    if (gpu_emitters_ && gpu_emitters_->draw_programs(gpu_emitter_))
    {
        std::string error;
        if (!gpu_emitters_->destroy(gpu_emitter_, error))
            Msg("! [renderer-vulkan] GPU particle emitter '%s' release: %s", def_->name.c_str(), error.c_str());
    }
    gpu_emitters_ = nullptr;
    gpu_emitter_ = 0;
}

bool VulkanParticleEffect::gpu_visible_index(uint32_t& index) const
{
    return gpu_emitters_ && gpu_emitters_->visible_index(gpu_emitter_, index);
}

const xr_vector<uint32_t>* VulkanParticleEffect::gpu_draw_programs() const
{
    return gpu_emitters_ ? gpu_emitters_->draw_programs(gpu_emitter_) : nullptr;
}

bool VulkanParticleEffect::gpu_draw_compatible() const
{
    uint32_t root_index{};
    return gpu_visible_index(root_index);
}

bool VulkanParticleEffect::needs_dynamic_occluder_mask(bool hud, bool gpu_draw_active) const
{
    // Screen-set programs are recorded in the forward transparent phase, after
    // this frame's Hi-Z pyramid has been built. Their depth writes therefore
    // cannot become occluders in that pyramid.
    const bool depth_writing_world = !hud && !screen_set_ && material_ && !distortion_ && blend_mode_ == 0;
    if (!depth_writing_world || mobile_vulkan_quality.particle_draw_percent == 0)
        return false;
    if (gpu_draw_active && gpu_draw_compatible())
        return true;
    return effect_ >= 0 && PAPI::ParticleManager()->GetParticlesCount(effect_) != 0;
}

bool VulkanParticleEffect::supports_dynamic_occluder_mask(bool hud, bool gpu_draw_active) const
{
    return !needs_dynamic_occluder_mask(hud, gpu_draw_active) || (!gpu_draw_active || !gpu_draw_compatible());
}

void VulkanParticleEffect::invalidate_dynamic_occluder_history(uint32_t frame_index)
{
    if (frame_index >= buffers_.size())
        return;
    auto& buffers = buffers_[frame_index];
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

const ParticleSpriteVertex* VulkanParticleEffect::Buffers::history_quad(uint64_t id, size_t index) const
{
    if (!id || id > largest_rendered_id)
        return nullptr;
    if (index < rendered_particle_ids.size() && rendered_particle_ids[index] == id)
        return vertex_data() + index * 4;
    if (particle_indices.empty())
    {
        particle_indices.reserve(rendered_particle_ids.size());
        for (uint32_t i = 0; i < rendered_particle_ids.size(); ++i)
            if (rendered_particle_ids[i])
                particle_indices.emplace_back(rendered_particle_ids[i], i);
        std::sort(particle_indices.begin(), particle_indices.end());
    }
    const auto found = std::lower_bound(particle_indices.begin(), particle_indices.end(), id,
        [](const auto& entry, uint64_t sought)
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
        const uint64_t id = rendered_particle_ids[particle];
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
    if (frame.frame_index >= buffers_.size())
        return false;
    Buffers& buffers = buffers_[frame.frame_index];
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
    const Buffers* previous = history_valid ? &buffers_[frame.frame_index ^ 1u] : nullptr;
    if (previous && previous->particle_frame + 1 != Device.dwFrame)
        previous = nullptr;
    buffers.build_previous_vertices(previous);
    const auto& previous_vertices = buffers.previous_scratch;
    std::string error;
    if (!buffers.previous_vertices.write(0, previous_vertices.data(), previous_vertices.size() * sizeof(ParticleHistoryVertex), error))
        return bound_sprites();
    float base_rows[8]{ 1.f, 0.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f };
    if (matrices_.enabled[0])
    {
        const auto matrix = matrices_.values[0].evaluate(Device.fTimeGlobal, reinterpret_cast<const float*>(&Device.mView));
        for (size_t row = 0; row < 2; ++row)
            std::copy(matrix[row].begin(), matrix[row].end(), base_rows + row * 4);
    }
    return pass.draw_particle_velocity(frame, buffers.vertices.handle(), buffers.previous_vertices.handle(), buffers.indices.handle(),
               buffers.dynamic_occluder_index_count, mvp, previous_mvp, material_, float(alpha_ref_) / 255.f, base_rows) ||
        bound_sprites();
}

bool VulkanParticleEffect::prepare_motion_geometry(const FrameRecordingContext& frame, const DeferredPass& pass, const float (&mvp)[16], const Fvector& right,
    const Fvector& up, bool hud, bool gpu_draw_active, std::string& error, ParticleForwardUpload* upload)
{
    if (hud || mobile_vulkan_quality.particle_draw_percent == 0 || (!gpu_draw_active && !material_) || (gpu_draw_active && gpu_draw_compatible()))
        return true;
    if (!screen_set_ && !distortion_ && blend_mode_ == 0)
        return true;
    const GeometryPhase phase = distortion_ ? GeometryPhase::Distortion : GeometryPhase::Transparent;
    return record(frame, pass, mvp, right, up, hud, error, phase, true, distortion_ ? nullptr : upload);
}

bool VulkanParticleEffect::record_particle_motion(const FrameRecordingContext& frame, const ObjectVelocityPass& pass, const float (&mvp)[16],
    const float (&previous_mvp)[16], bool history_valid, bool hud, bool gpu_draw_active)
{
    if (hud ||
        mobile_vulkan_quality.particle_draw_percent == 0 ||
        !material_ ||
        (!screen_set_ && !distortion_ && blend_mode_ == 0) ||
        (gpu_draw_active && gpu_draw_compatible()) ||
        effect_ < 0 ||
        PAPI::ParticleManager()->GetParticlesCount(effect_) == 0)
        return true;
    if (frame.frame_index >= buffers_.size())
        return false;
    Buffers& buffers = buffers_[frame.frame_index];
    if (!buffers.particle_motion_ready || buffers.particle_frame != Device.dwFrame || !buffers.particle_motion_index_count)
        return false;
    const auto& slice = buffers.motion;
    const auto vertices = slice.indices ? slice.vertices : buffers.vertices.handle();
    const auto history = slice.indices ? slice.history : buffers.previous_vertices.handle();
    const auto indices = slice.indices ? slice.indices->handle() : buffers.indices.handle();
    if (!vertices || !history || !indices)
        return false;
    const Buffers* previous = history_valid ? &buffers_[frame.frame_index ^ 1u] : nullptr;
    if (previous && (!previous->particle_motion_ready || previous->particle_frame + 1 != Device.dwFrame))
        previous = nullptr;
    buffers.build_previous_vertices(previous);
    const auto& previous_vertices = buffers.previous_scratch;
    const size_t bytes = previous_vertices.size() * sizeof(ParticleHistoryVertex);
    if (slice.indices)
        std::memcpy(slice.history_data, previous_vertices.data(), bytes);
    else
    {
        std::string error;
        if (!buffers.previous_vertices.write(0, previous_vertices.data(), bytes, error))
            return false;
    }
    float base_rows[8]{ 1.f, 0.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f };
    if (matrices_.enabled[0])
    {
        const auto matrix = matrices_.values[0].evaluate(Device.fTimeGlobal, reinterpret_cast<const float*>(&Device.mView));
        for (size_t row = 0; row < 2; ++row)
            std::copy(matrix[row].begin(), matrix[row].end(), base_rows + row * 4);
    }
    return pass.draw_particle_velocity(frame, vertices, history, indices, buffers.particle_motion_index_count, mvp, previous_mvp, material_, 0.01f, base_rows,
        true, slice.base);
}

void VulkanParticleEffect::append_gpu_visible(xr_vector<uint32_t>& roots) const
{
    uint32_t index{};
    if (gpu_visible_index(index) && std::find(roots.begin(), roots.end(), index) == roots.end())
        roots.push_back(index);
}

void VulkanParticleEffect::gpu_emitter_failed(const std::string& error)
{
    Msg("! [renderer-vulkan] GPU particle emitter '%s': %s", def_->name.c_str(), error.c_str());
    detach_gpu_emitter();
}

void VulkanParticleEffect::SetHudMode(BOOL value)
{
    hud_ = value;
    if (gpu_emitters_)
    {
        std::string error;
        if (!gpu_emitters_->set_hud(gpu_emitter_, value != FALSE, error))
            gpu_emitter_failed(error);
    }
}

bool VulkanParticleEffect::initialize(VkDevice device, const VkPhysicalDeviceMemoryProperties& memory, const BufferResourceDispatch& dispatch,
    GameTextureFactory& textures, DeferredPass& pass, std::string& error)
{
    if (effect_ < 0 || actions_ < 0)
    {
        error = "particle simulator could not allocate effect/actions";
        return false;
    }
    device_ = device;
    memory_ = memory;
    dispatch_ = dispatch;
    textures_ = &textures;
    pass_ = &pass;
    if ((def_->flags & 1u) == 0)
        return true; // Non-sprite actions still simulate.
    SurfaceMode surface{};
    MaterialDefinition definition;
    if (!textures.surface_mode(def_->shader, def_->texture, surface, error, &alpha_ref_, &blend_mode_, true, false, false, false, nullptr, nullptr, &definition))
    {
        error = "particle '" + def_->name + "': " + error;
        release_gpu();
        return false;
    }
    priority_ = definition.priority;
    matrices_ = definition.matrices;
    screen_set_ = particle_uses_screen_program(def_->shader, definition.class_name);
    // This game's Lua special pass overrides its serialized S_SET additive
    // state (gl/particles_xdistort.s). Keep its offset map out of color ADD.
    distortion_ = def_->shader == "particles\\xdistort";
    water_contact_ = distortion_ && is_water_contact_effect(def_->name);
    for (bool hud : { false, true })
    {
        if (distortion_)
            break;
        RenderPassGraph graph;
        const bool deferred_set = !hud && !screen_set_ && blend_mode_ == 0;
        const SurfaceMode mode = hud ? SurfaceMode::Opaque : deferred_set ? SurfaceMode::AlphaTest : SurfaceMode::Transparent;
        RenderPassSelection selection{ RenderConsumer::Particle, deferred_set ? SurfaceMode::AlphaTest : SurfaceMode::Transparent, hud, false, false, false, 0,
            blend_mode_, 0, false, -1, screen_set_ };
        selection.particle_depth = pass.water_scene_layout() != VK_NULL_HANDLE;
        const bool built = build_render_pass_graph(selection, graph, error);
        auto& node = graph.passes[0];
        if (!built ||
            (!pass.require_game_pipeline(node.vertex.c_str(), node.fragment.c_str(), mode, hud, false, error) &&
                !pass.request_game_pipeline(node.vertex, node.fragment, mode, hud, false, error)))
        {
            error = "particle '" + def_->name + "' pass=" + (hud ? "HUD" : "world") + ": " + error;
            release_gpu();
            return false;
        }
        shaders_[hud] = { std::move(node.vertex), std::move(node.fragment) };
    }
    if (!textures.material(def_->texture, pass, material_, error,
            (definition.class_name == "S_SET   " || definition.class_name == "PARTICLE") && definition.pass.clamp))
    {
        release_gpu();
        return false;
    }
    textures.pin_material(material_);
    material_name_ = def_->texture;
    return true;
}

void VulkanParticleEffect::release_gpu()
{
    for (auto& buffers : buffers_)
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
    if (material_ && textures_ && pass_)
        textures_->release_material(material_, *pass_);
    material_ = VK_NULL_HANDLE;
    shaders_ = {};
    transparent_pipeline_ = {};
    textures_ = nullptr;
    pass_ = nullptr;
    device_ = VK_NULL_HANDLE;
}

void VulkanParticleEffect::UpdateParent(const Fmatrix& m, const Fvector& velocity, BOOL transform)
{
    gpu_parent_ = m;
    gpu_parent_velocity_ = velocity;
    gpu_parent_local_ = transform != FALSE;
    gpu_parent_valid_ = true;
    if (gpu_emitters_)
    {
        std::string error;
        if (!gpu_emitters_->set_parent(gpu_emitter_, m, velocity, transform != FALSE, error))
            gpu_emitter_failed(error);
    }
    set_water_plane(m);
    if (transform)
        initial_position_.set(0.f, 0.f, 0.f);
    else
        initial_position_.set(m.c);
    if (transform)
        transform_.set(m);
    else
    {
        transform_.identity();
        if (actions_ >= 0)
            PAPI::ParticleManager()->Transform(actions_, m, velocity);
    }
}

void VulkanParticleEffect::project_water_center(Fvector& center) const
{
    const auto& origin = water_plane_.c;
    const auto normal = water_plane_normal(water_plane_);
    const auto projected = project_particle_to_water({ center.x, center.y, center.z }, { origin.x, origin.y, origin.z }, normal);
    center.set(projected[0], projected[1], projected[2]);
}

void VulkanParticleEffect::Play()
{
    if (effect_ < 0 || actions_ < 0)
        return;
    ++geometry_revision_;
    elapsed_ = 0.f;
    remainder_ = 0;
    deferred_ = false;
    playing_ = true;
    PAPI::ParticleManager()->PlayEffect(effect_, actions_);
    if (gpu_emitters_)
    {
        std::string error;
        if (!gpu_emitters_->play(gpu_emitter_, error))
            gpu_emitter_failed(error);
    }
}

void VulkanParticleEffect::Stop(BOOL deferred)
{
    if (effect_ < 0 || actions_ < 0)
        return;
    ++geometry_revision_;
    PAPI::ParticleManager()->StopEffect(effect_, actions_, deferred != FALSE);
    if (gpu_emitters_)
    {
        std::string error;
        if (!gpu_emitters_->stop(gpu_emitter_, deferred != FALSE, error))
            gpu_emitter_failed(error);
    }
    deferred_ = deferred != FALSE;
    if (!deferred_)
        playing_ = false;
}

u32 VulkanParticleEffect::ParticlesCount()
{
    return effect_ < 0 ? 0 : PAPI::ParticleManager()->GetParticlesCount(effect_);
}

void VulkanParticleEffect::OnFrame(u32 dt)
{
    if (!playing_)
    {
        bounds(visibility_, initial_position_);
        return;
    }
    remainder_ = std::min<u32>(remainder_ + std::min<u32>(dt, 1000), 1000);
    const u32 steps = std::min<u32>(remainder_ / step_ms, 3);
    remainder_ %= step_ms;
    if (steps)
        ++geometry_revision_;
    for (u32 i = 0; i < steps; ++i)
    {
        if (def_->time_limit >= 0.f && !deferred_ && (elapsed_ += step_seconds) > def_->time_limit)
            Stop(TRUE);
        PAPI::ParticleManager()->Update(effect_, actions_, step_seconds);
        if (gpu_emitters_)
        {
            std::string error;
            if (!gpu_emitters_->tick(gpu_emitter_, step_ms, error))
                gpu_emitter_failed(error);
        }
        if (def_->flags & (1u << 11))
        {
            PAPI::Particle* particles = nullptr;
            u32 count = 0;
            PAPI::ParticleManager()->GetParticles(effect_, particles, count);
            for (u32 index = 0; index < count; ++index)
            {
                float frame =
                    particles[index].frame / 255.f + (particles[index].flags.is(PAPI::Particle::ANIMATE_CCW) ? -1.f : 1.f) * def_->frame_rate * step_seconds;
                frame = std::fmod(frame, float(def_->frame_count));
                if (frame < 0.f)
                    frame += def_->frame_count;
                particles[index].frame = static_cast<u16>(frame * 255.f);
            }
        }
    }
    PAPI::Particle* particles = nullptr;
    u32 count = 0;
    PAPI::ParticleManager()->GetParticles(effect_, particles, count);
    if (deferred_ && count == 0 && (!gpu_emitters_ || !gpu_emitters_->draining(gpu_emitter_)))
    {
        deferred_ = false;
        playing_ = false;
    }
    if (!count || !particles)
    {
        bounds(visibility_, initial_position_);
        return;
    }
    visibility_.box.invalidate();
    float radius = 0.f;
    for (u32 i = 0; i < count; ++i)
    {
        Fvector position;
        // UpdateSpatial applies the parent transform to the visibility sphere.
        position.set(particles[i].pos);
        if (water_contact_ && !gpu_parent_local_)
            project_water_center(position);
        visibility_.box.modify(position);
        radius = std::max(radius, std::max(particles[i].size.x, particles[i].size.y));
    }
    visibility_.box.grow(radius);
    visibility_.box.getsphere(visibility_.sphere.P, visibility_.sphere.R);
}

bool VulkanParticleEffect::record(const FrameRecordingContext& frame, const DeferredPass& pass, const float (&mvp)[16], const Fvector& right, const Fvector& up,
    bool hud, std::string& error, GeometryPhase phase, bool prepare_only, ParticleForwardUpload* upload)
{
    const int draw_percent = hud ? 100 : mobile_vulkan_quality.particle_draw_percent;
    if (!material_ || !device_ || draw_percent == 0)
        return true;
    // Refraction samples a snapshot of the completed transparent world.
    // Skipped phases must preserve geometry prepared for the matching color pass.
    if (distortion_ ? (hud ? phase != GeometryPhase::Transparent && phase != GeometryPhase::Hud : phase != GeometryPhase::Distortion) :
                      phase == GeometryPhase::Distortion)
        return true;
    if (!distortion_ && !particle_records_in_phase(hud, screen_set_, blend_mode_, phase))
        return true;
    const bool deferred_set = !hud && !screen_set_ && blend_mode_ == 0;
    if (frame.frame_index < buffers_.size())
    {
        auto& buffers = buffers_[frame.frame_index];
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
            buffers.prepared_revision == geometry_revision_ &&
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
    PAPI::ParticleManager()->GetParticles(effect_, particles, count);
    if (!count)
        return true;
    if (!particles || frame.frame_index >= buffers_.size() || count > def_->max_particles)
    {
        error = "invalid particle frame/count";
        return false;
    }
    // Limit billboards and motion geometry together. Effect simulation and
    // particle callbacks keep their original counts and timing.
    if (draw_percent < 100)
        count = (count * draw_percent + 99) / 100;
    auto& buffers = buffers_[frame.frame_index];
    if (!upload && count > buffers.capacity)
    {
        // FrameContext waited for this frame slot's fence before invoking the recorder.
        const size_t capacity = std::min<size_t>(def_->max_particles, std::max<size_t>(count, buffers.capacity ? buffers.capacity * 2 : 16));
        BufferResource vertices, previous_vertices, indices;
        if (!vertices.initialize(device_, capacity * 4 * sizeof(ParticleSpriteVertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, memory_, dispatch_, error) ||
            !previous_vertices.initialize(device_, capacity * 4 * sizeof(ParticleHistoryVertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, memory_, dispatch_, error) ||
            !create_particle_indices(indices, capacity, device_, memory_, dispatch_, error))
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
        vertices = prepare_only ? upload->append_motion(device_, memory_, dispatch_, count, buffers.motion, error) : upload->append(*this, mvp, count, error);
        if (!vertices)
            return false;
        buffers.shared_vertices = vertices;
    }
    const bool align_to_water = water_contact_ && !hud;
    const bool align_to_velocity = !align_to_water && (def_->flags & (1u << 15));
    const bool scale_with_velocity = def_->flags & (1u << 18);
    const auto water_basis = align_to_water ? particle_face_basis(water_plane_normal(water_plane_)) : ParticleSpriteBasis{};
    const float du = def_->frame_size[0], dv = def_->frame_size[1];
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
            sx += speed * def_->velocity_scale[0];
            sy += speed * def_->velocity_scale[1];
        }
        if (align_to_water)
        {
            project_water_center(center);
            sprite_right.set(water_basis.right[0], water_basis.right[1], water_basis.right[2]);
            sprite_up.set(water_basis.up[0], water_basis.up[1], water_basis.up[2]);
        }
        else if (align_to_velocity)
        {
            if (speed < EPS_S && (def_->flags & (1u << 20)))
            {
                Fmatrix basis;
                basis.setXYZ(def_->align_rotation[0], def_->align_rotation[1], def_->align_rotation[2]);
                basis.mulA_43(transform_);
                sprite_right = basis.i;
                sprite_up = basis.k;
            }
            else if (speed >= EPS_S && (def_->flags & (1u << 21)))
            {
                const auto basis = particle_face_basis({ velocity.x / speed, velocity.y / speed, velocity.z / speed });
                const Fvector local_right{ basis.right[0], basis.right[1], basis.right[2] };
                const Fvector local_up{ basis.up[0], basis.up[1], basis.up[2] };
                transform_.transform_dir(sprite_right, local_right);
                transform_.transform_dir(sprite_up, local_up);
            }
            else
            {
                Fvector direction, transformed;
                if (speed >= EPS_S)
                    direction.div(velocity, speed);
                else
                    direction.setHP(-def_->align_rotation[1], -def_->align_rotation[0]);
                transform_.transform_dir(transformed, direction);
                sprite_up = transformed;
                sprite_right.crossproduct(sprite_up, Device.vCameraDirection).normalize_safe();
            }
        }
        const auto [u0, v0] = particle_sprite_uv_origin(p.frame, def_->frame_count, def_->frame_columns, def_->frame_size);
        const float sine = std::sin(p.rot.x), cosine = std::cos(p.rot.x);
        // FVF::LIT sends the simulation's ARGB tint to the particle shader.
        const std::array<uint8_t, 4> tint{ uint8_t(p.color >> 16), uint8_t(p.color >> 8), uint8_t(p.color), uint8_t(p.color >> 24) };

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
        const uint64_t id = i < particle_ids_.size() ? particle_ids_[i] : 0;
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
        buffers.prepared_revision = geometry_revision_;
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
    const uint32_t indices = buffers.particle_motion_index_count;
    if (buffers.motion.indices)
        return record_forward(frame, pass, mvp, buffers.motion.vertices, buffers.motion.indices->handle(), indices, buffers.motion.base);
    if (distortion_)
    {
        const bool recorded =
            pass.record_distortion(frame, buffers.vertices.handle(), buffers.indices.handle(), indices, mvp, material_, phase == GeometryPhase::Distortion);
        if (recorded && !hud && phase == GeometryPhase::Distortion && frame.fsr_mask_sources)
        {
            frame.note_fsr_source(FsrMaskSource::Distortion);
            if (frame.fsr_mask_sources->capturing())
            {
                FsrMaskDraw draw(mvp, material_);
                draw.vertices = buffers.vertices.handle();
                draw.indices = buffers.indices.handle();
                draw.count = indices;
                frame.fsr_mask_sources->particle(draw);
            }
        }
        return recorded;
    }
    const bool deferred_set = !hud && !screen_set_ && blend_mode_ == 0;
    const auto& shaders = shaders_[hud];
    const char* vertex = shaders.vertex.c_str();
    const char* fragment = shaders.fragment.c_str();
    return deferred_set ? pass.record_geometry(frame, buffers.vertices.handle(), buffers.indices.handle(), indices, mvp, material_, SurfaceMode::AlphaTest, 0,
                              vertex, fragment, float(alpha_ref_) / 255.f, nullptr, 1.f, nullptr, nullptr, 0, &matrices_) :
        hud             ? pass.record_hud(frame, buffers.vertices.handle(), buffers.indices.handle(), indices, mvp, material_, 0, vertex, fragment,
                              float(alpha_ref_) / 255.f, nullptr, 0, &matrices_) :
                          record_forward(frame, pass, mvp, buffers.vertices.handle(), buffers.indices.handle(), indices, 0);
}

bool VulkanParticleEffect::record_forward(const FrameRecordingContext& frame, const DeferredPass& pass, const float (&mvp)[16], VkBuffer vertices,
    VkBuffer indices, uint32_t index_count, int32_t vertex_base) const
{
    const auto& shaders = shaders_[false];
    const bool recorded = pass.record_transparent(frame, vertices, indices, index_count, mvp, material_, 0, shaders.vertex.c_str(), shaders.fragment.c_str(),
        nullptr, float(alpha_ref_) / 255.f, nullptr, 1.f, vertex_base, &matrices_, 0, VK_NULL_HANDLE, 0, &transparent_pipeline_);
    if (recorded && index_count && frame.fsr_mask_sources)
    {
        frame.note_fsr_source(FsrMaskSource::Particle);
        if (frame.fsr_mask_sources->capturing())
        {
            FsrMaskDraw draw(mvp, material_);
            draw.vertices = vertices;
            draw.indices = indices;
            draw.count = index_count;
            draw.base = vertex_base;
            if (matrices_.enabled[0])
            {
                const auto matrix = matrices_.values[0].evaluate(Device.fTimeGlobal, reinterpret_cast<const float*>(&Device.mView));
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
    page_index_ = 0;
    motion_count_ = 0;
    if (!pages_.empty())
        pages_.front().used = 0;
    max_quads_ = 0;
    packets_.clear();
    draw_ends_.clear();
}

ParticleSpriteVertex* ParticleForwardUpload::append(const VulkanParticleEffect& effect, const float (&mvp)[16], uint32_t count, std::string& error)
{
    auto* vertices = allocate(effect.device_, effect.memory_, effect.dispatch_, count, nullptr, error);
    if (!vertices)
        return nullptr;
    const auto& page = pages_[page_index_];
    auto& packet = packets_.emplace_back();
    packet.effect = &effect;
    std::copy(std::begin(mvp), std::end(mvp), packet.mvp);
    packet.vertices = page.buffer.handle();
    packet.quads = count;
    packet.vertex_base = static_cast<int32_t>(page.used - size_t(count) * 4);
    return vertices;
}

ParticleSpriteVertex* ParticleForwardUpload::append_motion(VkDevice device, const VkPhysicalDeviceMemoryProperties& memory,
    const BufferResourceDispatch& dispatch, uint32_t count, MotionSlice& slice, std::string& error)
{
    slice = {};
    return allocate(device, memory, dispatch, count, &slice, error);
}

ParticleSpriteVertex* ParticleForwardUpload::allocate(VkDevice device, const VkPhysicalDeviceMemoryProperties& memory, const BufferResourceDispatch& dispatch,
    uint32_t count, MotionSlice* slice, std::string& error)
{
    if (!count || count > INT32_MAX / 4 || count > UINT32_MAX / 6 || count > SIZE_MAX / (4 * sizeof(ParticleSpriteVertex)))
    {
        error = "invalid particle upload size";
        return nullptr;
    }
    const size_t vertex_count = size_t(count) * 4;
    if (!pages_.empty() && pages_[page_index_].used && vertex_count > pages_[page_index_].capacity() - pages_[page_index_].used)
    {
        ++page_index_;
        if (page_index_ < pages_.size())
            pages_[page_index_].used = 0;
    }
    if (page_index_ == pages_.size())
        pages_.emplace_back();
    auto& page = pages_[page_index_];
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
        ++motion_count_;
        *slice = { page.buffer.handle(), page.history.handle(), &indices_, static_cast<int32_t>(page.used), data };
    }
    auto* vertices = page.data() + page.used;
    page.used += vertex_count;
    max_quads_ = std::max(max_quads_, count);
    return vertices;
}

bool ParticleForwardUpload::finish_upload(VkDevice device, const VkPhysicalDeviceMemoryProperties& memory, const BufferResourceDispatch& dispatch,
    std::string& error)
{
    for (size_t i = 0; i < pages_used(); ++i)
    {
        auto& page = pages_[i];
        if (!page.mapped && !page.buffer.write(0, page.scratch.data(), page.used * sizeof(ParticleSpriteVertex), error))
            return false;
    }
    return max_quads_ * 6 * sizeof(uint32_t) <= indices_.size() ||
        create_particle_indices(indices_, std::max<size_t>(max_quads_, indices_.size() / (3 * sizeof(uint32_t))), device, memory, dispatch, error);
}

bool ParticleForwardUpload::record(const FrameRecordingContext& frame, const DeferredPass& pass, size_t draw) const
{
    const size_t end = draw_ends_[draw];
    for (size_t i = draw ? draw_ends_[draw - 1] : 0; i < end; ++i)
    {
        const auto& packet = packets_[i];
        if (!packet.effect->record_forward(frame, pass, packet.mvp, packet.vertices, indices_.handle(), packet.quads * 6, packet.vertex_base))
            return false;
    }
    return true;
}

VulkanParticleGroup::VulkanParticleGroup(xr_shared_ptr<const ParticleCatalog> catalog, const ParticleGroupDef& def) : catalog_(std::move(catalog)), def_(&def)
{
    initial_position_.set(0, 0, 0);
    parent_.identity();
    bounds(visibility_, initial_position_);
    for (const auto& item : def.effects)
        effects_.push_back(xr_make_unique<VulkanParticleEffect>(catalog_, *catalog_->effect(item.effect)));
    entry_phases_.resize(effects_.size(), ParticleGroupEntryPhase::Waiting);
    related_.resize(effects_.size());
    for (size_t i = 0; i < effects_.size(); ++i)
        effects_[i]->set_events(
            [this, i](bool birth, PAPI::Particle& particle, u32 index)
            {
                on_particle(i, birth, particle, index);
            });
}

VulkanParticleGroup::~VulkanParticleGroup()
{
    detach_gpu_emitters();
    for (auto& effect : effects_)
        effect->set_events({});
}

void VulkanParticleGroup::visit_effects(const std::function<void(const VulkanParticleEffect&)>& visit) const
{
    for (const auto& effect : effects_)
        visit(*effect);
    for (const auto& child : triggered_)
        visit(*child.effect);
}

bool VulkanParticleGroup::attach_gpu_emitters(GpuParticleEmitters& emitters, std::string& error)
{
    if (playing_ || !triggered_.empty())
    {
        error = "GPU emitters must be attached before the group starts";
        return false;
    }
    for (const auto& effect : effects_)
        if (effect->gpu_emitter_handle())
        {
            error = "particle group already has GPU emitters";
            return false;
        }
    // Avoid creating and immediately retiring part of a group when the
    // remaining slots cannot cover it. The complete group stays on the CPU.
    if (!emitters.can_allocate(effects_.size()))
    {
        error = "GPU particle root emitter capacity exhausted";
        return false;
    }

    struct Children
    {
        uint32_t birth{ GPU_PAPI_INVALID }, play{ GPU_PAPI_INVALID }, death{ GPU_PAPI_INVALID };
    };

    xr_vector<Children> children(def_->effects.size());
    for (size_t i = 0; i < def_->effects.size(); ++i)
    {
        const auto& item = def_->effects[i];
        const auto resolve = [&](uint32_t bit, const std::string& name, uint32_t& result)
        {
            if (!(item.flags & bit))
                return true;
            const auto* child = catalog_->effect(name);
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
    for (size_t i = 0; i < effects_.size(); ++i)
    {
        if (!effects_[i]->attach_gpu_emitter(emitters, error) ||
            !emitters.children(effects_[i]->gpu_emitter_handle(), children[i].birth, children[i].play, children[i].death, def_->effects[i].flags, error))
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
    for (auto& effect : effects_)
        effect->detach_gpu_emitter();
}

void VulkanParticleGroup::append_gpu_visible(xr_vector<uint32_t>& roots) const
{
    for (const auto& effect : effects_)
        effect->append_gpu_visible(roots);
}

bool VulkanParticleGroup::initialize(VkDevice device, const VkPhysicalDeviceMemoryProperties& memory, const BufferResourceDispatch& dispatch,
    GameTextureFactory& textures, DeferredPass& pass, std::string& error)
{
    device_ = device;
    memory_ = memory;
    dispatch_ = dispatch;
    textures_ = &textures;
    pass_ = &pass;
    for (auto& effect : effects_)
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
    for (auto& item : triggered_)
        item.effect->set_events({});
    triggered_.clear();
    pending_.clear();
    for (auto& roots : related_)
        roots.clear();
    for (auto& effect : effects_)
        effect->OnDeviceDestroy();
    textures_ = nullptr;
    pass_ = nullptr;
    device_ = VK_NULL_HANDLE;
}

void VulkanParticleGroup::UpdateParent(const Fmatrix& m, const Fvector& velocity, BOOL transform)
{
    if (transform)
        initial_position_.set(0.f, 0.f, 0.f);
    else
        initial_position_.set(m.c);
    parent_.set(m);
    transform_parent_ = transform != FALSE;
    for (auto& effect : effects_)
        effect->UpdateParent(m, velocity, transform);
}

void VulkanParticleGroup::Play()
{
    time_ = 0.f;
    deferred_ = false;
    playing_ = true;
    std::fill(entry_phases_.begin(), entry_phases_.end(), ParticleGroupEntryPhase::Waiting);
    for (auto& effect : effects_)
        effect->Stop(FALSE);
    for (auto& item : triggered_)
        item.effect->Stop(FALSE);
    pending_.clear();
    for (auto& child : triggered_)
        child.related = false;
    for (auto& roots : related_)
        roots.clear();
}

void VulkanParticleGroup::Stop(BOOL deferred)
{
    deferred_ = deferred != FALSE;
    if (!deferred_)
        playing_ = false;
    for (auto& effect : effects_)
        effect->Stop(deferred);
    for (auto& item : triggered_)
        item.effect->Stop(deferred);
    if (!deferred)
    {
        pending_.clear();
        for (auto& child : triggered_)
            child.related = false;
        for (auto& roots : related_)
            roots.clear();
    }
}

void VulkanParticleGroup::OnFrame(u32 dt)
{
    if (!playing_)
    {
        bounds(visibility_, initial_position_);
        return;
    }
    const float next = time_ + dt / 1000.f;
    for (size_t i = 0; i < effects_.size(); ++i)
    {
        auto& effect = *effects_[i];
        const auto& item = def_->effects[i];
        if ((item.flags & enabled) && !deferred_)
        {
            auto& phase = entry_phases_[i];
            const auto next_phase = advance_particle_group_entry(phase, next, item.begin, item.end);
            if (phase != next_phase)
            {
                phase = next_phase;
                if (phase == ParticleGroupEntryPhase::Emitting)
                    effect.Play();
                else if (effect.IsPlaying())
                    effect.Stop(item.flags & deferred_stop);
            }
        }
        effect.OnFrame(dt);
    }
    for (const auto& event : pending_)
    {
        auto& roots = related_[event.root];
        if (event.kind == Pending::Kind::RelatedDeath)
        {
            if (event.particle_index < roots.size())
            {
                const size_t child = roots[event.particle_index];
                if (child < triggered_.size())
                {
                    triggered_[child].effect->Stop(TRUE);
                    triggered_[child].related = false;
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
    pending_.clear();
    for (size_t root = 0; root < effects_.size(); ++root)
    {
        PAPI::Particle* particles = nullptr;
        u32 count = 0;
        effects_[root]->particles(particles, count);
        for (size_t i = 0; particles && i < count && i < related_[root].size(); ++i)
        {
            const size_t child_index = related_[root][i];
            if (child_index >= triggered_.size())
                continue;
            auto& child = *triggered_[child_index].effect;
            Fvector position, velocity;
            if (transform_parent_)
                parent_.transform_tiny(position, particles[i].pos);
            else
                position.set(particles[i].pos);
            velocity.sub(particles[i].pos, particles[i].posB);
            velocity.div(step_seconds);
            if (transform_parent_)
                parent_.transform_dir(velocity);
            Fmatrix frame = transform_parent_ ? parent_ : Fidentity;
            frame.c.set(position);
            child.UpdateParent(frame, velocity, FALSE);
            // The related particle can move above the liquid. Its simulation
            // frame must not replace the original impact plane for refraction.
            child.set_water_plane(parent_);
            if (!deferred_ && !child.IsPlaying() && (def_->effects[root].flags & (1u << 4)))
                child.Play();
        }
    }
    for (auto& child : triggered_)
        if (child.effect->IsPlaying())
            child.effect->OnFrame(dt);
    time_ = next;
    if (!deferred_ && def_->time_limit > 0.f && time_ > def_->time_limit)
        Stop(TRUE);
    if (deferred_)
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
            playing_ = false;
            deferred_ = false;
        }
    }
    visibility_.box.invalidate();
    for (const auto& effect : effects_)
    {
        visibility_.box.modify(effect->getVisData().box.vMin);
        visibility_.box.modify(effect->getVisData().box.vMax);
    }
    // Triggered children simulate in world space even for a local group.
    Fmatrix inverse;
    if (transform_parent_ && !triggered_.empty())
        inverse.invert(parent_);
    for (const auto& child : triggered_)
    {
        Fbox box = child.effect->getVisData().box;
        if (transform_parent_)
            box.xform(inverse);
        visibility_.box.modify(box.vMin);
        visibility_.box.modify(box.vMax);
    }
    if (effects_.empty() && triggered_.empty())
        bounds(visibility_, initial_position_);
    else
        visibility_.box.getsphere(visibility_.sphere.P, visibility_.sphere.R);
}

u32 VulkanParticleGroup::ParticlesCount()
{
    u32 count = 0;
    for (auto& effect : effects_)
        count += effect->ParticlesCount();
    for (auto& child : triggered_)
        count += child.effect->ParticlesCount();
    return count;
}

void VulkanParticleGroup::SetHudMode(BOOL value)
{
    hud_ = value != FALSE;
    for (auto& effect : effects_)
        effect->SetHudMode(value);
    for (auto& child : triggered_)
        child.effect->SetHudMode(value);
}

bool VulkanParticleGroup::record(const FrameRecordingContext& frame, const DeferredPass& pass, const float (&mvp)[16], const Fvector& right, const Fvector& up,
    bool hud, std::string& error, GeometryPhase phase, int priority_filter, const std::function<bool(VulkanParticleEffect&)>& gpu_record,
    const std::function<bool(VulkanParticleEffect&, VulkanParticleEffect&)>& gpu_child_record, ParticleForwardUpload* upload)
{
    for (auto& effect : effects_)
        if ((priority_filter < 0 || effect->priority() == priority_filter) &&
            !(gpu_record && gpu_record(*effect)) &&
            !effect->record(frame, pass, mvp, right, up, hud, error, phase, false, upload))
            return false;

    struct DrawnChild
    {
        size_t root;
        std::string name;
        bool handled;
    };

    xr_vector<DrawnChild> drawn;
    for (auto& child : triggered_)
    {
        if (priority_filter >= 0 && child.effect->priority() != priority_filter)
            continue;
        bool handled = false;
        if (gpu_child_record && child.root < effects_.size())
        {
            auto found = std::find_if(drawn.begin(), drawn.end(),
                [&](const DrawnChild& item)
                {
                    return item.root == child.root && item.name == child.name;
                });
            if (found == drawn.end())
            {
                handled = gpu_child_record(*effects_[child.root], *child.effect);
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
    const Fvector& up, bool hud, bool gpu_draw_active, std::string& error, ParticleForwardUpload* upload)
{
    if (hud)
        return true;
    for (auto& effect : effects_)
        if (!effect->prepare_motion_geometry(frame, pass, mvp, right, up, hud, gpu_draw_active, error, upload))
            return false;
    for (auto& child : triggered_)
    {
        const bool gpu_child = gpu_draw_active && child.root < effects_.size() && effects_[child.root]->gpu_draw_compatible();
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
    for (const auto& effect : effects_)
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
        std::string name;
        bool handled;
    };

    xr_vector<DrawnChild> drawn;
    for (const auto& child : triggered_)
    {
        if (priority_filter >= 0 && child.effect->priority() != priority_filter)
            continue;
        const bool gpu_child = gpu_draw_active && child.root < effects_.size() && effects_[child.root]->gpu_draw_compatible();
        bool gpu_handled = false;
        if (gpu_child_record && child.root < effects_.size())
        {
            auto found = std::find_if(drawn.begin(), drawn.end(),
                [&](const DrawnChild& item)
                {
                    return item.root == child.root && item.name == child.name;
                });
            if (found == drawn.end())
            {
                gpu_handled = gpu_child_record(*effects_[child.root], *child.effect);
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
    for (const auto& effect : effects_)
        if (!effect->supports_dynamic_occluder_mask(hud, gpu_draw_active))
            return false;
    for (const auto& child : triggered_)
        if (!child.effect->supports_dynamic_occluder_mask(hud, gpu_draw_active))
            return false;
    return true;
}

bool VulkanParticleGroup::record_dynamic_occluder_mask(const FrameRecordingContext& frame, const ObjectVelocityPass& pass, const float (&mvp)[16],
    const float (&previous_mvp)[16], bool history_valid, bool hud, HiZExclusions& exclusions)
{
    for (const auto& effect : effects_)
        if (!effect->record_dynamic_occluder_mask(frame, pass, mvp, previous_mvp, history_valid, hud, exclusions))
            return false;
    for (const auto& child : triggered_)
        if (!child.effect->record_dynamic_occluder_mask(frame, pass, mvp, previous_mvp, history_valid, hud, exclusions))
            return false;
    return true;
}

void VulkanParticleGroup::invalidate_dynamic_occluder_history(uint32_t frame_index)
{
    for (auto& effect : effects_)
        effect->invalidate_dynamic_occluder_history(frame_index);
    for (auto& child : triggered_)
        child.effect->invalidate_dynamic_occluder_history(frame_index);
}

bool VulkanParticleEffect::has_active_distortion() const
{
    return distortion_ && material_ && effect_ >= 0 && PAPI::ParticleManager()->GetParticlesCount(effect_) != 0;
}

bool VulkanParticleGroup::has_distortion() const
{
    for (const auto& effect : effects_)
        if (effect->has_active_distortion())
            return true;
    for (const auto& child : triggered_)
        if (child.effect->has_active_distortion())
            return true;
    return false;
}

bool VulkanParticleGroup::has_priority(uint8_t priority) const
{
    for (const auto& effect : effects_)
        if (effect->priority() == priority)
            return true;
    for (const auto& child : triggered_)
        if (child.effect->priority() == priority)
            return true;
    return false;
}

void VulkanParticleGroup::on_particle(size_t index, bool birth, PAPI::Particle& particle, u32 particle_index)
{
    const auto& item = def_->effects[index];
    Fvector position;
    if (transform_parent_)
        parent_.transform_tiny(position, particle.pos);
    else
        position.set(particle.pos);
    Fvector velocity;
    velocity.sub(particle.pos, particle.posB);
    velocity.div(step_seconds);
    if (transform_parent_)
        parent_.transform_dir(velocity);
    if (birth && (item.flags & (1u << 5)) && !item.on_birth.empty())
        pending_.push_back({ item.on_birth, position, velocity, index, particle_index, Pending::Kind::Free });
    if ((item.flags & (1u << 1)) && !item.on_play.empty())
        pending_.push_back({ item.on_play, position, velocity, index, particle_index, birth ? Pending::Kind::RelatedBirth : Pending::Kind::RelatedDeath });
    if (!birth && (item.flags & (1u << 6)) && !item.on_dead.empty())
        pending_.push_back({ item.on_dead, position, velocity, index, particle_index, Pending::Kind::Free });
}

size_t VulkanParticleGroup::spawn(const std::string& name, const Fvector& position, const Fvector& velocity, bool related, size_t root)
{
    const auto* def = catalog_->effect(name);
    if (!def)
        return SIZE_MAX;
    VulkanParticleEffect* effect = nullptr;
    size_t child_index = 0;
    for (; child_index < triggered_.size(); ++child_index)
        if (auto& child = triggered_[child_index]; child.name == name && !child.related && !child.effect->IsPlaying() && !child.effect->ParticlesCount())
        {
            effect = child.effect.get();
            child.related = related;
            child.root = root;
            break;
        }
    if (!effect)
    {
        auto child = xr_make_unique<VulkanParticleEffect>(catalog_, *def);
        if (device_)
        {
            std::string error;
            if (!child->initialize(device_, memory_, dispatch_, *textures_, *pass_, error))
            {
                Msg("! [renderer-vulkan] particle child '%s': %s", name.c_str(), error.c_str());
                return SIZE_MAX;
            }
        }
        effect = child.get();
        child_index = triggered_.size();
        triggered_.push_back({ name, std::move(child), related, root });
    }
    // Child actions inherit the emitter frame, as in ParticleGroup::StartFreeChild.
    // Translation alone loses the surface orientation of water impact emitters.
    Fmatrix parent = transform_parent_ ? parent_ : Fidentity;
    parent.c.set(position);
    effect->SetHudMode(hud_);
    effect->UpdateParent(parent, velocity, FALSE);
    effect->set_water_plane(parent_);
    effect->Play();
    return child_index;
}
} // namespace xray::render::vulkan
