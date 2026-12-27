#pragma once

#include "VisibilityPasses.h"
#include "xrCommon/xr_string.h"
#include "HudDrawList.h"
#include "TransparentDrawOrder.h"
#include "xrCommon/xr_vector.h"
#include "HudShadowProjection.h"
#include "ShadowStability.h"
#include "VisibilitySelection.h"
#include "BindlessTextureTable.h"
#include "xrCommon/xr_unordered_set.h"
#include "xrCommon/xr_smart_pointers.h"

#include "DeferredFrame.h"
#include "FogVolumes.h"
#include "DeferredShaderFactory.h"
#include "GameTextureFactory.h"
#include "GpuModel.h"
#include "LightGrid.h"
#include "HiZPyramid.h"
#include "HiZExclusions.h"
#include "MotionVectors.h"
#include "ViewHistory.h"
#include "RayFrameResources.h"
#include "VsmFrameResources.h"
#include "VsmClipmap.h"
#include "IndirectRayFrames.h"
#include "ObjectMotionHistory.h"
#include "ObjectVelocityPass.h"
#include "ParticleVisual.h"
#include "TemporalExposure.h"
#include "TemporalResolve.h"
#include "Fsr3Upscaler.h"
#include "LocalShadowTargets.h"
#include "PipelineCache.h"
#include "RenderPolicy.h"
#include "ScreenCopyPass.h"
#include "VulkanFontRender.h"
#include "VulkanUIRender.h"
#include "VulkanUIShader.h"
#include "VulkanWindowDevice.h"
#include "WaterTargets.h"
#include "WaterWaves.h"
#include "GpuParticleRuntime.h"
#include "GpuParticleDiagnostics.h"
#include "FrameBufferPool.h"
#include "GpuParticleEmitters.h"
#include "GpuParticleLevelCollision.h"
#include "GpuParticleMaterials.h"
#include "GpuParticleGraphics.h"
#include "SmokeTrailController.h"
#include "SmokeTrailNoise.h"
#include "TrailManager.h"

#include <array>
#include "SkyProbeBakePass.h"
#include "ResourceRetirement.h"
#include <memory>
#include <future>
#include "xrCommon/xr_unordered_map.h"
#include <functional>

namespace xray::render::vulkan
{
class VulkanParticleEffect;
class VulkanParticleGroup;
class VulkanRainRender;
class VulkanThunderboltRender;
struct VsmPageJob;

// Owns the Vulkan gameplay frame resources. Destruction waits for submitted
// work before releasing descriptors, pipelines, images and the device.
class VulkanGameDevice
{
public:
    bool initialize(SDL_Window* window, VkExtent2D extent, xr_string& error);

    WaterWaves& waves()
    {
        return m_waves;
    }

    void begin_frame();

    FrameMemoryUsage frame_memory()
    {
        auto usage = m_window.frame().image_pool().usage();
        usage.idle_buffers = m_frame_buffer_pool.idle_bytes();
        return usage;
    }

    uint64_t surface_generation() const
    {
        return m_surface_generation;
    }

    void retire_weather(VkDescriptorSet set, const struct WeatherTextures& textures);
    void queue_weather(VkDescriptorSet set, const WeatherLighting& lighting, const float (&fog_color)[3], float fog_near, float fog_far);

    void queue_lights(const xr_vector<VulkanLightSnapshot>& lights)
    {
        m_light_snapshots = lights;
    }

    VkDescriptorSet glow_texture(const xr_string& name);
    void release_level_glows();
    VkImageView light_projection(const xr_string& name);
    void queue_rain(VulkanRainRender& rain);

    void set_fog_volumes(xr_vector<FogVolume> volumes)
    {
        m_fog_volumes = std::move(volumes);
    }

    void queue_thunderbolt(VulkanThunderboltRender& bolt);
    void discard_rain(const VulkanRainRender* rain);
    void discard_thunderbolt(const VulkanThunderboltRender* bolt);

    void request_screenshot()
    {
        m_screenshot_requested = !m_window.frame().hdr10_active();
    }

    bool take_screenshot(xr_vector<uint8_t>& pixels, VkExtent2D& extent, VkFormat& format);
    void set_postprocess(const PostProcessConstants& params, xr_string first, xr_string second);
    void detach_color_maps_for_asset_reload();
    bool refresh_color_maps_after_asset_reload(xr_string& error);
    bool render(const GpuLevel& level, const float (&mvp)[16], const DeferredLight& light, FrameStatus& status, xr_string& error, bool render_world = true,
        bool clear_target = false, const DeferredEnvironment* environment = nullptr);
    bool recreate_swapchain(VkExtent2D extent, xr_string& error, bool recreate_surface = false);
    bool prepare_for_reset(xr_string& error);
    void set_level_visibility(const VisibilityPasses* passes, const BindlessTextureTable* materials);
    bool reload_game_shaders(xr_string& error);
    bool wait_idle();

    GpuParticleEmitters* gpu_particle_emitters() const
    {
        return m_gpu_particle_failed ? nullptr : m_gpu_particle_emitters.get();
    }

    void update_smoke_trail(const Fvector& position, const Fvector& direction, float dt, uint32_t frame)
    {
        if (m_smoke_compute)
            m_smoke_controller.update(&position.x, &direction.x, dt, frame);
    }

    bool update_projectile_trail(uint64_t id, const Fvector& start, const Fvector& end, float width, uint32_t frame, float dt, uint32_t color)
    {
        return m_trail_enabled && !m_trail_failed && m_trail_manager.observe(id, &start.x, &end.x, width, frame, dt, color);
    }

    void release_trail_texture();

    void set_gpu_particle_catalog(xr_shared_ptr<const ParticleCatalog> catalog)
    {
        m_gpu_particle_catalog = std::move(catalog);
    }

    bool prepare_ray_frames(xr_string& error);
    bool prepare_vsm_frames(xr_string& error);

    bool enable_level_detail_interaction(GpuLevel& level, xr_string& error)
    {
        return level.enable_detail_interaction(m_window.physical().handle, m_window.device_proc(), m_window.physical().properties.limits, m_frame_dispatch, error);
    }

    void release_vsm_frames();
    bool prepare_indirect_frames(RaySurfacePass& surfaces, BindlessTextureTable& alpha_textures, xr_string& error);
    void release_indirect_frames();
    void release_ray_frames();

    bool sample_sky(const std::array<float, 3>& position, std::array<float, 6>& faces) const
    {
        return sample_sky_probes(m_sky_probe_layout, m_sky_probe_cpu, position, faces);
    }

    void set_ray_queries(RayQueryBatch* queries, const BindlessTextureTable* sky_probe_textures)
    {
        m_ray_queries = queries;
        m_sky_probe_textures = sky_probe_textures;
    }

    using ModelRayPreparer = std::function<bool(GpuModel&, IKinematics*, const ModelRayKey&, VkCommandBuffer, const VkTransformMatrixKHR&, RayGeometryBatch&,
        xr_vector<TextureMatrixSet>&, bool&, xr_string&)>;

    void set_model_ray_preparer(ModelRayPreparer prepare)
    {
        m_model_ray_preparer = std::move(prepare);
    }

    template <class T>
    void retire(xr_unique_ptr<T> resource)
    {
        m_retired.retire(std::move(resource));
    }

    void collect_retired(uint32_t slot);

    bool needs_model_shadow_casters() const;
    void queue_model(GpuModel& model, IKinematics* skeleton, const float (&mvp)[16], bool hud = false, float sort_distance = 0.f,
        const void* instance = nullptr, float lod = 1.f, const Fmatrix* world = nullptr, const float* hemi_faces = nullptr, bool shadow_only = false,
        const Fsphere* shadow_bounds = nullptr, float opacity = 1.f, bool casts_shadow = false, bool first_person_geometry = false);
    void queue_level_visual(uint32_t index, const float (&mvp)[16], bool hud = false, float sort_distance = 0.f, const void* instance = nullptr,
        float lod = 1.f, const Fmatrix* world = nullptr, const std::array<float, 4>* portal_opening = nullptr);
    void queue_particle(IRenderVisual* visual, const float (&mvp)[16], const Fvector& right, const Fvector& up, bool hud, float distance);
    void discard_scene_draws();
    void discard_model_draws(const void* instance);

    void use_scene_visibility(bool enabled)
    {
        m_scene_visibility = enabled;
    }

    void destroy();
    void prepare_level_pipelines();
    void save_pipeline_cache();
    bool reset_required() const;

    bool device_lost() const
    {
        return m_window.frame().device_lost();
    }

    bool surface_lost() const
    {
        return m_window.frame().surface_lost();
    }

    void clear_reset_required()
    {
        m_reset_required = false;
    }

    void request_reset()
    {
        if (m_window.device())
            m_reset_required = true;
    }

    ~VulkanGameDevice()
    {
        destroy();
    }

    VulkanUIRender& ui()
    {
        return m_ui;
    }

    uint32_t last_ui_draw_calls() const
    {
        return m_last_ui_draw_calls;
    }

    uint32_t last_ui_triangles() const
    {
        return m_last_ui_triangles;
    }

    xr_unique_ptr<VulkanUIShader> create_ui_shader()
    {
        return xr_make_unique<VulkanUIShader>(m_textures, m_ui_pass);
    }

    xr_unique_ptr<VulkanFontRender> create_font_render()
    {
        return xr_make_unique<VulkanFontRender>(*this);
    }

    GameTextureFactory& textures()
    {
        return m_textures;
    }

    DeferredPass& deferred()
    {
        return m_deferred;
    }

    GameShaderResources& shader_resources()
    {
        return m_shader_resources;
    }

    bool request_shader_pair(const xr_string& svs, const xr_string& sps, SurfaceMode mode, bool hud, bool skinned, xr_string& error,
        const xr_vector<xr_string>& defines = {}, uint64_t* variant_hash = nullptr, const VkSpecializationInfo* vertex_specialization = nullptr,
        const VkSpecializationInfo* hull_specialization = nullptr, const VkSpecializationInfo* domain_specialization = nullptr,
        const VkSpecializationInfo* geometry_specialization = nullptr, const VkSpecializationInfo* pixel_specialization = nullptr)
    {
        return m_shader_resources.pipeline(m_deferred, svs, sps, mode, hud, skinned, error, {}, {}, {}, vertex_specialization, hull_specialization,
            domain_specialization, geometry_specialization, pixel_specialization, defines, variant_hash);
    }

    ScenePass& ui_pass()
    {
        return m_ui_pass;
    }

    struct RayDeviceData
    {
        AccelerationStructureDispatch dispatch{};
        VkPhysicalDeviceAccelerationStructurePropertiesKHR acceleration{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR };
        VkPhysicalDeviceDescriptorIndexingProperties indexing{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_PROPERTIES };
        bool valid{};
    };

    const RayDeviceData& ray_device() const
    {
        return m_ray_device;
    }

    VulkanWindowDevice& window()
    {
        return m_window;
    }

    const BufferUploadDispatch& buffer_upload() const
    {
        return m_buffer_upload;
    }

    PFN_vkDeviceWaitIdle device_wait_idle_proc() const
    {
        return m_frame_dispatch.device_wait_idle;
    }

private:
    void release_screen_ray_frames();
    void render_lights(const float (&mvp)[16], bool render_world, const DeferredLight& light, const SunShadowUniform& sun_uniform);
    static bool validate_frame_recording(void* user, xr_string& error);
    static bool has_shadow_models(const float (&vp)[16], VkRect2D rect, VkExtent2D size, void* user);
    void prepare_shadow_caster_bounds();
    void prepare_hud_shadow_projection();
    bool initialize_hud_shadow(xr_string& error);
    static void record_hud_depth(const FrameRecordingContext& frame, void* user);
    SunShadowTargets m_hud_depth;
    bool m_hud_depth_ready{};
    static void record_ui(const FrameRecordingContext& frame, void* user);
    static bool capture_ui(VkCommandBuffer command, VkImage image, uint32_t index, void* user, xr_string& error);
    static void record_ui_distortion(const FrameRecordingContext& frame, void* user);
    bool create_ui_scene_sets(xr_string& error);
    void release_ui_scene_sets();
    static void record_hud(const FrameRecordingContext& frame, void* user);
    static void record_shadow_models(const FrameRecordingContext& frame, const float (&vp)[16], const SunShadowReceivers* receivers, void* user);
    static bool record_vsm_shadow_models(const FrameRecordingContext& frame, const float* vp, const VsmPageJob& job, void* user, xr_string& error);
    static void record_models(const FrameRecordingContext& frame, void* user);
    static void record_transparent(const FrameRecordingContext& frame, void* user);
    static void record_rain(const FrameRecordingContext& frame, void* user);
    static void record_distortion(const FrameRecordingContext& frame, void* user);
    static void prepare_light_grid(const FrameRecordingContext& frame, void* user);
    static void record_local_lights(const FrameRecordingContext& frame, const LocalShadowTargets::FaceMasks& dynamic_faces, void* user);
    static void record_level_visuals(const FrameRecordingContext& frame, void* user);
    static bool record_object_velocity(const FrameRecordingContext& frame, void* user, xr_string& error);
    static void record_readback(VkCommandBuffer command, VkImage image, VkExtent2D extent, void* user);
    static void record_postprocess(const FrameRecordingContext& frame, void* user);
    static void record_spatial_fxaa(const FrameRecordingContext& frame, void* user);
    static void record_display_grade(const FrameRecordingContext& frame, void* user);
    static void record_display_output(const FrameRecordingContext& frame, void* user);
    bool create_postprocess(xr_string& error);
    bool refresh_color_maps(xr_string& error);
    bool update_rain_shadow_resolution(xr_string& error);
    bool create_forward_targets(xr_string& error);
    bool create_water_sets(xr_string& error);
    GBufferMsaaConfig negotiate_requested_msaa();
    bool initialize_gbuffer_targets(xr_string& error, const GBufferMsaaConfig* preselected = nullptr);
    bool initialize_sun_shadow_targets(xr_string& error);
    void release_forward_targets();

    struct LevelDraw
    {
        uint32_t index{};
        std::array<float, 16> mvp{};
        std::array<float, 16> previous_mvp{};
        std::optional<std::array<float, 4>> portal_opening;
        bool has_previous_mvp{};
        bool moved{};
        float sort_distance{};
        float lod{ 1.f };
        bool hud{};
        const void* instance{};
    };

    struct ModelDraw
    {
        GpuModel* model{};
        const void* instance{};
        IKinematics* skeleton{};
        std::array<float, 16> mvp{};
        std::array<float, 16> previous_mvp{};
        bool has_previous_mvp{};
        bool moved{};
        std::array<float, 12> normal_rows{};
        std::array<float, 16> world{};
        std::array<float, 3> hemi_negative{};
        std::array<float, 4> shadow_sphere{};
        bool has_shadow_sphere{};
        float sort_distance{};
        float lod{ 1.f };
        float opacity{ 1.f };
        bool hud{};
        bool first_person_geometry{};
        Fsphere shadow_bounds() const;
    };

    struct ParticleDraw
    {
        IRenderVisual* visual{};
        std::array<float, 16> mvp{};
        Fvector right{}, up{};
        float sort_distance{};
        bool hud{};
    };

    bool gpu_particle_draw_available(const FrameRecordingContext& frame) const;
    bool record_particle_draw(const FrameRecordingContext& frame, const ParticleDraw& draw, GeometryPhase phase, bool hud, int priority = -1,
        ParticleForwardUpload* upload = nullptr);
    bool record_gpu_particle_effect(const FrameRecordingContext& frame, VulkanParticleEffect& effect, const ParticleDraw& draw, GeometryPhase phase,
        VulkanParticleEffect* root_effect = nullptr);
    bool record_gpu_particle_motion(const FrameRecordingContext& frame, VulkanParticleEffect& effect, const ParticleDraw& draw, const float* current_mvp,
        const float* previous_mvp, bool transparent, VulkanParticleEffect* root_effect = nullptr);
    VulkanWindowDevice m_window;
    FrameBufferPool m_frame_buffer_pool;
    xr_unique_ptr<GpuParticleRuntime> m_gpu_particles;
    xr_unique_ptr<GpuParticleEmitters> m_gpu_particle_emitters;
    xr_shared_ptr<const ParticleCatalog> m_gpu_particle_catalog;
    GpuParticleMaterials m_gpu_particle_materials;
    xr_unique_ptr<GpuParticleGraphics> m_gpu_particle_graphics;
    bool m_gpu_particle_graphics_failed{};
    xr_unique_ptr<SmokeTrailCompute> m_smoke_compute;
    xr_unique_ptr<SmokeTrailNoise> m_smoke_noise;
    xr_unique_ptr<SmokeTrailDrawPass> m_smoke_draw;
    xr_unique_ptr<SmokeTrailDrawPass> m_trail_draw;
    TrailManager m_trail_manager;
    VkImageView m_trail_texture{};
    bool m_trail_enabled{}, m_trail_failed{};
    SmokeTrailController m_smoke_controller;
    std::array<SmokeTrailController::Frame, FrameContext::FRAMES_IN_FLIGHT> m_smoke_frames{};
    std::array<bool, FrameContext::FRAMES_IN_FLIGHT> m_smoke_recorded{};
    bool m_smoke_initialized{}, m_smoke_failed{};
    std::array<bool, FrameContext::FRAMES_IN_FLIGHT> m_gpu_particle_recorded{}, m_gpu_particle_pending{};
    GpuParticleDiagnostics m_gpu_particle_diagnostics;
    std::array<bool, FrameContext::FRAMES_IN_FLIGHT> m_gpu_collision_recorded{};
    GpuParticleLevelCollision m_gpu_collision;
    bool m_gpu_collision_uploaded{};
    void disable_gpu_particles();
    bool m_gpu_particle_failed{};
    static bool record_gpu_particles(const FrameRecordingContext& frame, void* user, xr_string& error);
    static bool record_pre_geometry(const FrameRecordingContext& frame, void* user, xr_string& error);
    static void gpu_particles_submitted(uint32_t slot, uint32_t image, void* user);
    static VkResult prepare_frame_resources(void* user);
    double m_upload_wait_ms{};
    bool m_sample_upload_wait{};
    static bool gpu_particles_completed(uint32_t slot, uint32_t image, void* user, xr_string& error);
#if defined(XR_PLATFORM_ANDROID)
    SDL_Window* m_scaled_android_window{};
#endif
    FrameDispatch m_frame_dispatch{};
    TextureUploadDispatch m_texture_dispatch{};
    BufferUploadDispatch m_buffer_upload{};
    GBufferTargets m_targets;
    GBufferMsaaConfig m_gbuffer_msaa_config{};
    bool m_gbuffer_msaa_configured{};
    uint32_t m_gbuffer_msaa_request{ 1 };
    RayFrameResources m_ray_frames;
    VsmFrameResources m_vsm_frames;
    TreeWindParameters m_current_tree_wind{}, m_previous_tree_wind{};
    DetailWindAnimation m_detail_wind_animation{};
    DetailWindParameters m_current_detail_wind{}, m_previous_detail_wind{};
    VsmClipmap m_vsm_clipmap{};
    bool m_vsm_cache_initialized{};
    enum class VsmWorkState
    {
        Idle,
        Waiting,
        Ready
    };
    VsmWorkState m_vsm_work_state{ VsmWorkState::Idle };
    VsmClipmap m_vsm_pending_clipmap{}, m_vsm_previous_clipmap{};
    VsmClipmap m_vsm_visible_clipmap{};
    VsmStaticCacheParameters m_vsm_pending_cache{};
    uint32_t m_vsm_pending_frame{}, m_vsm_pending_image{};
    const GpuLevel* m_vsm_pending_level{};
    const GpuLevel* m_vsm_previous_level{};
    const GpuLevel* m_vsm_visible_level{};
    bool m_vsm_previous_valid{};
    bool m_vsm_visible_valid{};
    bool m_vsm_ray_visibility{};
    VkImageView m_forward_visibility_view{}, m_forward_indirect_view{};
    xr_vector<VsmPageJob> m_vsm_dynamic_jobs;
    xr_shared_ptr<const VsmCasterScene> m_vsm_pending_caster_scene;
    std::future<VsmPreparedCasters> m_vsm_caster_job;
    float m_vsm_caster_wind{};
    bool m_vsm_caster_pending{}, m_vsm_caster_waited{};

    struct VsmCasterMeasurements
    {
        uint64_t publications{}, held{}, prepared_pages{}, casters{}, draws{}, triangles{};
        double worker_ms{}, record_ms{};
    } m_vsm_caster_measurements;

    static bool vsm_frame_completed(uint32_t frame, uint32_t image, void* user, xr_string& error);
    static bool record_vsm_requests(const FrameRecordingContext& frame, void* user);
    static bool record_vsm_dynamic_page(const FrameRecordingContext& frame, const float* vp, const VsmPageJob& job, void* user, xr_string& error);
    IndirectRayFrames m_indirect_frames;
    TemporalResolve m_indirect_temporal;
    RaySurfacePass* m_indirect_surfaces{};
    BindlessTextureTable* m_indirect_alpha_textures{};
    uint32_t m_indirect_recorded_image{ UINT32_MAX };
    RayQueryBatch* m_ray_queries{};
    const BindlessTextureTable* m_sky_probe_textures{};
    xr_unique_ptr<SkyProbeBakePass> m_sky_probe_bake;
    framegraph::SkyProbeLayout m_sky_probe_layout;
    BufferResource m_sky_probe_results;
    uint32_t m_sky_probe_next{};
    uint32_t m_sky_probe_completed_end{};
    std::array<uint32_t, FrameContext::FRAMES_IN_FLIGHT> m_sky_probe_submitted_end{};
    xr_vector<SkyProbeVisibility> m_sky_probe_cpu;
    bool m_sky_probe_failed{};
    std::array<uint32_t, FrameContext::FRAMES_IN_FLIGHT> m_sky_probe_recorded{};
    void record_sky_probe_slice(const FrameRecordingContext& frame, const LevelRayScene& scene);
    RayDeviceData m_ray_device;
    FrameRayScenes m_model_ray_scenes;
    uint32_t m_recorded_ray_slot{ UINT32_MAX };
    ModelRayPreparer m_model_ray_preparer;
    static bool record_ray_visibility(const FrameRecordingContext& frame, const GpuLevel& level, const SunShadowUniform& shadow, const DeferredLight& light,
        void* user);
    HiZPyramid m_hiz;
    HiZExclusions m_hiz_exclusions;
    ViewHistory m_history;
    MotionVectors m_motion;
    ObjectMotionHistory m_object_motion;
    ObjectVelocityPass m_object_velocity;
    TemporalExposure m_exposure;
    TemporalResolve m_temporal;
    Fsr3Upscaler m_fsr3_upscaler;
    std::array<float, 2> m_temporal_jitter_ndc{};
    void reset_temporal_sampling();
    uint32_t m_temporal_sample_index{};
    bool m_temporal_jitter_active{};
    bool m_temporal_jitter_uses_fsr{};
    WaterWaves m_waves;
    WaterTargets m_water_targets;
    WaterTargets m_ui_snapshot_targets;
    SunShadowTargets m_sun_shadows;
    SunShadowGrid m_sun_grid;
    SunShadowTargets m_rain_shadows;
    LocalShadowTargets m_local_shadows;
    LightGrid m_light_grid;
    xr_vector<xr_vector<VkDescriptorSet>> m_local_sets;
    xr_vector<VkBuffer> m_local_descriptor_buffers;
    xr_vector<VulkanLightSnapshot> m_light_snapshots;

    struct LightCandidate
    {
        const VulkanLightSnapshot* light;
        float distance;
        VkRect2D scissor;
        bool volumetric;
        bool shadow_visible{};
        int shadow_rank{ -1 };
    };

    xr_vector<LightCandidate> m_light_candidates;
    xr_vector<std::pair<LocalShadowPriority, LightCandidate*>> m_shadow_candidates;
    std::array<uint64_t, LOCAL_SHADOW_SLOTS> m_local_shadow_slot_lights{};

    ResourceRetirement m_retired{ FrameContext::FRAMES_IN_FLIGHT };
    VkImageView m_forward_projection_view{};
    xr_vector<xr_string> m_forward_projection_names;
    xr_unordered_map<VkImageView, uint32_t> m_forward_projection_layers;
    xr_unordered_set<xr_string> m_failed_light_projections;
    xr_unordered_map<xr_string, VkImageView> m_light_projections;
    xr_vector<std::pair<xr_string, VkImageView>> m_indirect_projections;
    xr_vector<VkImageView> m_local_projection_views;
    xr_vector<xr_vector<VkImageView>> m_local_bound_projections;
    xr_vector<LocalLightUniform> m_local_uniforms;
    xr_vector<VkRect2D> m_local_scissors;
    xr_vector<BufferResource> m_forward_buffers, m_forward_extra_buffers;
    xr_vector<ForwardLightBlock> m_forward_extra;
    std::array<BufferResource, FrameContext::FRAMES_IN_FLIGHT * 2> m_level_indirect_buffers;
    bool m_level_indirect_allocation_failed{};

    struct LevelBindlessStorage
    {
        BindlessTextureTable textures;
        BufferResource records;
        xr_vector<DeferredPass::LevelBindlessMaterial> uploaded_records;
        DeferredPass::LevelBindlessSlots texture_slots;
        VkDescriptorSet set{};
        uint64_t material_revision{};
        bool stable_records{};
    };

    using LevelPages = xr_vector<xr_unique_ptr<LevelBindlessStorage>>;
    std::array<LevelPages, FrameContext::FRAMES_IN_FLIGHT * 2> m_level_bindless_storage;
    xr_vector<DeferredPass::LevelBindlessMaterial> m_level_bindless_cpu_records;
    xr_vector<DeferredPass::LevelBindlessRecordUse> m_level_bindless_record_use;
    uint32_t m_level_bindless_page_limit{};
    uint32_t m_level_bindless_image_capacity{}, m_level_bindless_sampler_capacity{};
    bool m_level_bindless_failed{};
    static constexpr uint32_t level_bindless_records = 8192;
    bool supports_level_bindless() const;
    bool prepare_level_bindless(uint32_t slot, DeferredPass::LevelBindlessFrame& frame, xr_string& error, uint32_t page = 0, bool loading = false);
    void release_level_bindless();
    ForwardLightUniform m_forward_lighting{};
    bool m_local_lights_recorded{ true };
    DeferredPass m_deferred;
    GameShaderResources m_shader_resources;
    ScenePass m_ui_pass;
    xr_vector<VkDescriptorSet> m_ui_scene_sets;
    xr_vector<VkDescriptorSet> m_ui_depth_sets;
    GameTextureFactory m_textures;
    xr_unordered_map<xr_string, VkDescriptorSet> m_glow_textures;
    VulkanUIRender m_ui;
    DeferredFrame m_frame;
    static void record_level_visibility(const FrameRecordingContext&, const GpuLevel&, const float (&)[16], void*);
    static void draw_level_visibility(const FrameRecordingContext&, void*);
    bool initialize_visibility_gbuffer(xr_string& error);
    void release_visibility_gbuffer();
    void release_visibility_scratch();
    void release_forward_scratch();
    bool ensure_visibility_targets(uint32_t slot, VkExtent2D extent, xr_string& error);
    void release_visibility_targets(VisibilityPasses::Targets& targets);
    const VisibilityPasses* m_visibility_passes{};
    const BindlessTextureTable* m_visibility_materials{};
    std::array<VisibilityPasses::Targets, FrameContext::FRAMES_IN_FLIGHT> m_visibility_targets{};
    VkSampler m_visibility_sampler{};
    ScenePassDispatch m_visibility_graphics{};
    VkPipeline m_visibility_gbuffer_pipeline{};
    VkPipelineLayout m_visibility_gbuffer_layout{};
    FrameBindings m_visibility_descriptors;
    std::array<VisibilitySelection, FrameContext::FRAMES_IN_FLIGHT> m_visibility_selection{};
    std::array<BufferResource, FrameContext::FRAMES_IN_FLIGHT> m_visibility_draw_masks, m_visibility_filtered;
    std::array<VkBufferView, FrameContext::FRAMES_IN_FLIGHT> m_visibility_mask_views{};
    PFN_vkDestroyBufferView m_destroy_visibility_mask_view{};
    xr_vector<xr_unique_ptr<ScreenCopyPass>> m_postprocess_passes;
    xr_vector<xr_unique_ptr<ScreenCopyPass>> m_spatial_fxaa_passes;
    xr_vector<xr_unique_ptr<ScreenCopyPass>> m_spatial_fxaa_composite_passes;
    xr_vector<xr_unique_ptr<ScreenCopyPass>> m_spatial_fxaa_present_passes;
    xr_vector<std::array<xr_unique_ptr<ScreenCopyPass>, 2>> m_temporal_upscale_passes;
    xr_vector<xr_unique_ptr<ScreenCopyPass>> m_fsr3_upscale_passes;
    bool m_temporal_upscale{};
    xr_vector<xr_unique_ptr<ScreenCopyPass>> m_sun_shaft_passes;
    bool m_sun_shafts_active{};
    xr_vector<xr_unique_ptr<ScreenCopyPass>> m_bloom_bright_passes;
    xr_vector<xr_vector<xr_unique_ptr<ScreenCopyPass>>> m_bloom_upsample_passes;
    float m_legacy_bloom_factor{ 0.5f };
    xr_vector<xr_unique_ptr<ScreenCopyPass>> m_display_grade_passes;
    xr_vector<xr_unique_ptr<ScreenCopyPass>> m_display_output_passes;
    PostProcessConstants m_postprocess_params{};
    // Two grading LUTs and the noise texture from the game's postprocess shader.
    xr_string m_color_map_names[3]{ "", "", "fx\\fx_noise2" };
    xr_string m_active_map_names[3];
    VkImageView m_color_map_views[3]{};
    bool m_ui_recorded{ true };
    xr_string m_ui_error;
    PipelineCache m_pipeline_cache;
    HudDrawList m_hud_draws;
    HudShadowHistory m_hud_history;
    std::optional<HudShadowProjection> m_hud_projection;
    xr_vector<ModelDraw> m_model_draws;
    xr_vector<ModelDraw> m_shadow_model_draws;
    xr_vector<Fsphere> m_shadow_caster_bounds;
    xr_unordered_multimap<const GpuModel*, size_t> m_shadow_draw_lookup;
    xr_vector<ParticleDraw> m_particle_draws;
    xr_vector<const ParticleDraw*> m_distortion_draws;
    xr_vector<TransparentDrawRef> m_transparent_draws;
    xr_vector<TransparentDrawRef> m_transparent_motion_draws;
    std::array<ParticleForwardUpload, FrameContext::FRAMES_IN_FLIGHT> m_particle_forward_uploads;
    xr_vector<VulkanRainRender*> m_rain_draws;
    xr_vector<FogVolume> m_fog_volumes;
    bool m_fog_pipeline_failed{};
    float m_fog_mvp[16]{}, m_fog_illumination[3]{};
    void record_fog_volumes(const FrameRecordingContext& frame);
    xr_vector<VulkanThunderboltRender*> m_thunderbolt_draws;
    xr_vector<LevelDraw> m_level_draws;
    GpuLevel::ForwardDraws m_forward_level_draws;
    GpuModel::OpaqueDraws m_forward_model_draws;
    // A visual can be submitted through several sector roots. Look up only
    // submissions for the same visual instead of scanning every draw.
    xr_unordered_multimap<uint32_t, size_t> m_level_draw_lookup;
    const GpuLevel* m_current_level{};
    std::array<float, 16> m_scene_mvp{};
    bool m_scene_visibility{};
    bool m_object_motion_vectors_needed{};
    bool m_hiz_dynamic_mask_recorded{ true };
    bool m_level_recorded{ true };
    xr_string m_level_error;
    bool m_models_recorded{ true };
    xr_string m_model_error;
    PFN_vkCreateSampler m_create_sampler{};
    PFN_vkDestroySampler m_destroy_sampler{};
    bool m_reset_required{};
    bool m_generation_requested{};
    uint64_t m_surface_generation{ 1 };
    VkDescriptorSet m_weather_set{};
    VkImageView m_forward_fallback_environment{};
    WeatherLighting m_weather_lighting{};
    BufferResource m_screenshot_buffer;
    bool m_screenshot_requested{}, m_screenshot_ready{}, m_readback_enabled{};
    uint32_t m_last_ui_draw_calls{}, m_last_ui_triangles{};
    VkExtent2D m_screenshot_extent{};
};
} // namespace xray::render::vulkan
