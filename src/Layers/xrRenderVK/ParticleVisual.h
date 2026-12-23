#pragma once

#include "ParticleCatalog.h"
#include "xrCommon/xr_string.h"
#include "ParticleGroupTiming.h"
#include "BufferResource.h"
#include "DeferredPass.h"
#include "GameTextureFactory.h"
#include "Include/xrRender/ParticleCustom.h"
#include "Include/xrRender/RenderVisual.h"
#include "xrEngine/vis_common.h"
#include "xrCommon/xr_vector.h"
#include "xrCommon/xr_smart_pointers.h"

#include <array>
#include <functional>
#include <memory>
#include <utility>

namespace PAPI
{
struct Particle;
}

namespace xray::render::vulkan
{
struct HiZExclusions;
class GpuParticleEmitters;
class ObjectVelocityPass;
class VulkanParticleEffect;

// One instance per fenced frame slot. Mapped vertex pages stay alive while
// the color draws or the next frame's motion history may refer to them.
class ParticleForwardUpload
{
public:
    // Geometry and history use the same vertex base. The index allocation
    // is finalized after all emitters have supplied their quad counts.
    struct MotionSlice
    {
        VkBuffer vertices{}, history{};
        const BufferResource* indices{};
        s32 base{};
        void* history_data{};
    };

    void begin();
    ParticleSpriteVertex* append_motion(VkDevice device, const VkPhysicalDeviceMemoryProperties& memory, const BufferResourceDispatch& dispatch, u32 count,
        MotionSlice& slice, xr_string& error);
    ParticleSpriteVertex* append(const VulkanParticleEffect& effect, const float (&mvp)[16], u32 count, xr_string& error);

    void finish_draw()
    {
        m_draw_ends.push_back(m_packets.size());
    }

    bool finish_upload(VkDevice device, const VkPhysicalDeviceMemoryProperties& memory, const BufferResourceDispatch& dispatch, xr_string& error);
    bool record(const FrameRecordingContext& frame, const DeferredPass& pass, size_t draw) const;

    size_t motion_count() const
    {
        return m_motion_count;
    }

    size_t pages_used() const
    {
        return m_max_quads ? m_page_index + 1 : 0;
    }

private:
    ParticleSpriteVertex* allocate(VkDevice device, const VkPhysicalDeviceMemoryProperties& memory, const BufferResourceDispatch& dispatch, u32 count,
        MotionSlice* slice, xr_string& error);

    struct Packet
    {
        const VulkanParticleEffect* effect{};
        float mvp[16];
        VkBuffer vertices{};
        u32 quads{};
        s32 vertex_base{};
    };

    struct VertexPage
    {
        BufferResource buffer, history;
        xr_vector<ParticleSpriteVertex> scratch;
        ParticleSpriteVertex* mapped{};
        size_t used{};

        size_t capacity() const
        {
            return buffer.size() / sizeof(ParticleSpriteVertex);
        }

        ParticleSpriteVertex* data()
        {
            return mapped ? mapped : scratch.data();
        }
    };

    xr_vector<VertexPage> m_pages;
    xr_vector<Packet> m_packets;
    xr_vector<size_t> m_draw_ends;
    BufferResource m_indices;
    size_t m_page_index{}, m_motion_count{};
    u32 m_max_quads{};
};

// particles_xadd.s replaces the serialized S_SET program with particle.ps.
inline bool particle_uses_screen_program(const xr_string& shader, const xr_string& cls)
{
    return cls == "S_SET   " && shader != "particles\\xadd";
}

inline bool particle_records_in_phase(bool hud, bool screen_set, int blend_mode, GeometryPhase phase)
{
    const bool deferred_set = !hud && !screen_set && blend_mode == 0;
    return (phase == GeometryPhase::OpaqueAndAlphaTest) == deferred_set;
}

class VulkanParticleEffect final : public IRenderVisual,
                                   public IParticleCustom
{
public:
    VulkanParticleEffect(xr_shared_ptr<const ParticleCatalog> catalog, const ParticleEffectDef& def);
    ~VulkanParticleEffect() override;
    void enable_weather_lighting() { m_weather_lighting = true; }
    VulkanParticleEffect(const VulkanParticleEffect&) = delete;
    bool initialize(VkDevice device, const VkPhysicalDeviceMemoryProperties& memory, const BufferResourceDispatch& dispatch, GameTextureFactory& textures,
        DeferredPass& pass, xr_string& error);
    bool record(const FrameRecordingContext& frame, const DeferredPass& pass, const float (&mvp)[16], const Fvector& right, const Fvector& up, bool hud,
        xr_string& error, GeometryPhase phase = GeometryPhase::Transparent, bool prepare_only = false, ParticleForwardUpload* upload = nullptr);
    bool prepare_motion_geometry(const FrameRecordingContext& frame, const DeferredPass& pass, const float (&mvp)[16], const Fvector& right, const Fvector& up,
        bool hud, bool gpu_draw_active, xr_string& error, ParticleForwardUpload* upload = nullptr);
    bool record_particle_motion(const FrameRecordingContext& frame, const ObjectVelocityPass& pass, const float (&mvp)[16], const float (&previous_mvp)[16],
        bool history_valid, bool hud, bool gpu_draw_active);
    bool needs_dynamic_occluder_mask(bool hud, bool gpu_draw_active) const;
    bool supports_dynamic_occluder_mask(bool hud, bool gpu_draw_active) const;
    void invalidate_dynamic_occluder_history(u32 frame_index);
    bool record_dynamic_occluder_mask(const FrameRecordingContext& frame, const ObjectVelocityPass& pass, const float (&mvp)[16],
        const float (&previous_mvp)[16], bool history_valid, bool hud, HiZExclusions& exclusions);
    void release_gpu(); // The owner waits for all submitted frames first.

    u8 priority() const
    {
        return m_priority;
    }

    bool has_active_distortion() const;
    void set_events(std::function<void(bool, PAPI::Particle&, u32)> events);
    void particles(PAPI::Particle*& data, u32& count) const;

    const ParticleEffectDef& definition() const
    {
        return *m_def;
    }

    Fvector particle_world_position(const PAPI::Particle& particle) const;

    int particle_handle() const
    {
        return m_effect;
    }

    // Attach before Play; CPU simulation remains active until GPU rendering
    // and event handling are wired into the game frame.
    bool attach_gpu_emitter(GpuParticleEmitters& emitters, xr_string& error);
    void detach_gpu_emitter();

    u64 gpu_emitter_handle() const
    {
        return m_gpu_emitter;
    }

    bool gpu_visible_index(u32& index) const;
    const xr_vector<u32>* gpu_draw_programs() const;
    bool gpu_draw_compatible() const;

    bool gpu_water_contact() const
    {
        return m_water_contact;
    }

    const Fmatrix& gpu_water_plane() const
    {
        return m_water_plane;
    }

    void append_gpu_visible(xr_vector<u32>& roots) const;

    u32 getType() const override
    {
        return 8;
    }

    vis_data& getVisData() override
    {
        return m_visibility;
    }

    IParticleCustom* dcast_ParticleCustom() override
    {
        return this;
    }

    void OnDeviceCreate() override {}

    void OnDeviceDestroy() override
    {
        detach_gpu_emitter();
        release_gpu();
    }

    void set_water_plane(const Fmatrix& plane)
    {
        m_water_plane.set(plane);
        ++m_geometry_revision;
    }

    void UpdateParent(const Fmatrix& m, const Fvector& velocity, BOOL transform) override;
    void OnFrame(u32 dt) override;
    void Play() override;
    void Stop(BOOL deferred = TRUE) override;

    BOOL IsPlaying() override
    {
        return m_playing;
    }

    bool simulation_active() const
    {
        return m_playing;
    }

    u32 ParticlesCount() override;

    float GetTimeLimit() override
    {
        return m_def->time_limit;
    }

    const shared_str Name() override
    {
        return m_def->name.c_str();
    }

    void SetHudMode(BOOL value) override;

    BOOL GetHudMode() override
    {
        return m_hud;
    }
#ifdef DEBUG
    shared_str getDebugName() override
    {
        return m_def->name.c_str();
    }
#endif

private:
    friend class ParticleForwardUpload;
    static void on_birth(void* owner, u32, PAPI::Particle& particle, u32);
    static void on_dead(void* owner, u32, PAPI::Particle& particle, u32);
    xr_shared_ptr<const ParticleCatalog> m_catalog;
    const ParticleEffectDef* m_def{};
    vis_data m_visibility;
    Fmatrix m_water_plane;
    bool m_water_contact{};
    void project_water_center(Fvector& center) const;
    Fvector m_initial_position;
    Fmatrix m_transform;
    Fmatrix m_gpu_parent;
    Fvector m_gpu_parent_velocity{};
    bool m_gpu_parent_valid{}, m_gpu_parent_local{};
    GpuParticleEmitters* m_gpu_emitters{};
    u64 m_gpu_emitter{};
    void gpu_emitter_failed(const xr_string& error);
    bool m_playing{}, m_deferred{}, m_hud{};
    float m_elapsed{};
    u32 m_remainder{};
    int m_effect{ -1 }, m_actions{ -1 };
    VkDevice m_device{};
    VkPhysicalDeviceMemoryProperties m_memory{};
    BufferResourceDispatch m_dispatch{};
    GameTextureFactory* m_textures{};
    DeferredPass* m_pass{};
    VkDescriptorSet m_material{};
    xr_string m_material_name;

    struct ShaderPair
    {
        xr_string vertex, fragment;
    };

    std::array<ShaderPair, 2> m_shaders;
    mutable DeferredPass::GeometryPipelineRef m_transparent_pipeline;
    int m_blend_mode{ -1 };
    int m_alpha_ref{ 128 };
    bool m_screen_set{}, m_distortion{}, m_weather_lighting{};
    u8 m_priority{ 1 };
    TextureMatrixSet m_matrices;
    std::function<void(bool, PAPI::Particle&, u32)> m_events;

    struct Buffers
    {
        BufferResource vertices, indices;
        BufferResource previous_vertices;
        size_t capacity{};
        u32 dynamic_occluder_index_count{};
        u32 particle_frame{};
        bool dynamic_occluder_ready{};
        bool gpu_depth{};
        bool particle_motion_ready{};
        u32 particle_motion_index_count{};
        bool prepared_for_color{};
        u64 prepared_revision{};
        GeometryPhase prepared_phase{};
        Fvector prepared_right{}, prepared_up{};
        xr_vector<ParticleSpriteVertex> scratch;
        const ParticleSpriteVertex* shared_vertices{};
        ParticleForwardUpload::MotionSlice motion;
        xr_vector<ParticleHistoryVertex> previous_scratch;
        xr_vector<u64> rendered_particle_ids;
        u64 largest_rendered_id{};
        // Build the lookup only when a surviving particle changes index.
        mutable xr_vector<std::pair<u64, u32>> particle_indices;
        const ParticleSpriteVertex* vertex_data() const;
        const ParticleSpriteVertex* history_quad(u64 id, size_t index) const;
        void build_previous_vertices(const Buffers* previous);
    };

    bool record_prepared(const FrameRecordingContext& frame, const DeferredPass& pass, const float (&mvp)[16], const Buffers& buffers, bool hud,
        GeometryPhase phase) const;
    bool record_forward(const FrameRecordingContext& frame, const DeferredPass& pass, const float (&mvp)[16], VkBuffer vertices, VkBuffer indices,
        u32 index_count, s32 vertex_base) const;
    std::array<Buffers, FrameContext::FRAMES_IN_FLIGHT> m_buffers;
    u64 m_geometry_revision{};
    xr_vector<u64> m_particle_ids;
    u64 m_next_particle_id{ 1 };
};

class VulkanParticleGroup final : public IRenderVisual,
                                  public IParticleCustom
{
public:
    VulkanParticleGroup(xr_shared_ptr<const ParticleCatalog> catalog, const ParticleGroupDef& def);
    ~VulkanParticleGroup() override;
    bool initialize(VkDevice device, const VkPhysicalDeviceMemoryProperties& memory, const BufferResourceDispatch& dispatch, GameTextureFactory& textures,
        DeferredPass& pass, xr_string& error);
    bool attach_gpu_emitters(GpuParticleEmitters& emitters, xr_string& error);
    void detach_gpu_emitters();
    void append_gpu_visible(xr_vector<u32>& roots) const;

    const auto& effects() const
    {
        return m_effects;
    }

    void visit_effects(const std::function<void(const VulkanParticleEffect&)>& visit) const;
    bool has_priority(u8 priority) const;
    bool has_distortion() const;

    size_t triggered_count() const
    {
        return m_triggered.size();
    }

    size_t related_count(size_t root) const
    {
        return root < m_related.size() ? m_related[root].size() : 0;
    }

    bool record(const FrameRecordingContext& frame, const DeferredPass& pass, const float (&mvp)[16], const Fvector& right, const Fvector& up, bool hud,
        xr_string& error, GeometryPhase phase = GeometryPhase::Transparent, int priority_filter = -1,
        const std::function<bool(VulkanParticleEffect&)>& gpu_record = {},
        const std::function<bool(VulkanParticleEffect&, VulkanParticleEffect&)>& gpu_child_record = {}, ParticleForwardUpload* upload = nullptr);
    bool prepare_motion_geometry(const FrameRecordingContext& frame, const DeferredPass& pass, const float (&mvp)[16], const Fvector& right, const Fvector& up,
        bool hud, bool gpu_draw_active, xr_string& error, ParticleForwardUpload* upload = nullptr);
    bool record_particle_motion(const FrameRecordingContext& frame, const ObjectVelocityPass& pass, const float (&mvp)[16], const float (&previous_mvp)[16],
        bool history_valid, bool hud, bool gpu_draw_active, bool transparent_only, int priority_filter = -1,
        const std::function<bool(VulkanParticleEffect&)>& gpu_record = {},
        const std::function<bool(VulkanParticleEffect&, VulkanParticleEffect&)>& gpu_child_record = {});
    bool supports_dynamic_occluder_mask(bool hud, bool gpu_draw_active) const;
    bool record_dynamic_occluder_mask(const FrameRecordingContext& frame, const ObjectVelocityPass& pass, const float (&mvp)[16],
        const float (&previous_mvp)[16], bool history_valid, bool hud, HiZExclusions& exclusions);
    void invalidate_dynamic_occluder_history(u32 frame_index);

    u32 getType() const override
    {
        return 9;
    }

    vis_data& getVisData() override
    {
        return m_visibility;
    }

    IRenderVisual* getSubModel(u8 index) override
    {
        return index < m_effects.size() ? m_effects[index].get() : nullptr;
    }

    IParticleCustom* dcast_ParticleCustom() override
    {
        return this;
    }

    void OnDeviceCreate() override {}

    void OnDeviceDestroy() override;
    void UpdateParent(const Fmatrix& m, const Fvector& velocity, BOOL transform) override;
    void OnFrame(u32 dt) override;
    void Play() override;
    void Stop(BOOL deferred = TRUE) override;

    BOOL IsPlaying() override
    {
        return m_playing;
    }

    u32 ParticlesCount() override;

    float GetTimeLimit() override
    {
        return m_def->time_limit;
    }

    const shared_str Name() override
    {
        return m_def->name.c_str();
    }

    void SetHudMode(BOOL value) override;

    BOOL GetHudMode() override
    {
        return m_hud;
    }
#ifdef DEBUG
    shared_str getDebugName() override
    {
        return m_def->name.c_str();
    }
#endif

private:
    size_t spawn(const xr_string& name, const Fvector& position, const Fvector& velocity, bool related, size_t root);
    void on_particle(size_t index, bool birth, PAPI::Particle& particle, u32 particle_index);
    xr_shared_ptr<const ParticleCatalog> m_catalog;
    const ParticleGroupDef* m_def{};
    xr_vector<xr_unique_ptr<VulkanParticleEffect>> m_effects;
    xr_vector<ParticleGroupEntryPhase> m_entry_phases;

    struct Triggered
    {
        xr_string name;
        xr_unique_ptr<VulkanParticleEffect> effect;
        bool related{};
        size_t root{};
    };

    struct Pending
    {
        xr_string name;
        Fvector position, velocity;
        size_t root{};
        u32 particle_index{};
        enum class Kind
        {
            Free,
            RelatedBirth,
            RelatedDeath
        } kind{ Kind::Free };
    };

    xr_vector<Triggered> m_triggered;
    xr_vector<Pending> m_pending;
    xr_vector<xr_vector<size_t>> m_related;
    Fmatrix m_parent;
    bool m_transform_parent{};
    VkDevice m_device{};
    VkPhysicalDeviceMemoryProperties m_memory{};
    BufferResourceDispatch m_dispatch{};
    GameTextureFactory* m_textures{};
    DeferredPass* m_pass{};
    vis_data m_visibility;
    Fvector m_initial_position;
    float m_time{};
    bool m_playing{}, m_deferred{}, m_hud{};
};
} // namespace xray::render::vulkan
