#pragma once

#include "VisibilityPasses.h"
#include "HudDrawList.h"
#include "TransparentDrawOrder.h"
#include "xrCommon/xr_vector.h"
#include "HudShadowProjection.h"
#include "VisibilitySelection.h"
#include "BindlessTextureTable.h"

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
#include <unordered_set>
#include <memory>
#include <future>
#include "xrCommon/xr_unordered_map.h"
#include <vector>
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
    bool initialize(SDL_Window *window, VkExtent2D extent, std::string &error);
    WaterWaves& waves() { return waves_; }
    void begin_frame();
    FrameMemoryUsage frame_memory()
    {
        auto usage = window_.frame().image_pool().usage();
        usage.idle_buffers = frame_buffer_pool_.idle_bytes();
        return usage;
    }
    uint64_t surface_generation() const { return surface_generation_; }
    void retire_weather(VkDescriptorSet set, const struct WeatherTextures& textures);
    void queue_weather(VkDescriptorSet set, const WeatherLighting &lighting, const float (&fog_color)[3],
                       float fog_near, float fog_far);
    void queue_lights(const std::vector<VulkanLightSnapshot> &lights)
    {
        light_snapshots_ = lights;
    }
    VkDescriptorSet glow_texture(const std::string &name);
    void release_level_glows();
    VkImageView light_projection(const std::string &name);
    void queue_rain(VulkanRainRender &rain);
    void set_fog_volumes(std::vector<FogVolume> volumes) { fog_volumes_ = std::move(volumes); }
    void queue_thunderbolt(VulkanThunderboltRender &bolt);
    void discard_rain(const VulkanRainRender *rain);
    void discard_thunderbolt(const VulkanThunderboltRender *bolt);
    void request_screenshot()
    {
        screenshot_requested_ = !window_.frame().hdr10_active();
    }
    bool take_screenshot(std::vector<uint8_t> &pixels, VkExtent2D &extent, VkFormat &format);
    void set_postprocess(const PostProcessConstants &params, std::string first, std::string second);
    void detach_color_maps_for_asset_reload();
    bool refresh_color_maps_after_asset_reload(std::string &error);
    bool render(const GpuLevel &level, const float (&mvp)[16], const DeferredLight &light, FrameStatus &status,
                std::string &error, bool render_world = true, bool clear_target = false,
                const DeferredEnvironment *environment = nullptr);
    bool recreate_swapchain(VkExtent2D extent, std::string &error, bool recreate_surface = false);
    bool prepare_for_reset(std::string &error);
    void set_level_visibility(const VisibilityPasses* passes, const BindlessTextureTable* materials);
    bool reload_game_shaders(std::string &error);
    bool wait_idle();
    GpuParticleEmitters* gpu_particle_emitters() const { return gpu_particle_failed_ ? nullptr : gpu_particle_emitters_.get(); }
    void update_smoke_trail(const Fvector& position, const Fvector& direction, float dt, uint32_t frame)
    { if (smoke_compute_) smoke_controller_.update(&position.x, &direction.x, dt, frame); }
    bool update_projectile_trail(uint64_t id, const Fvector& start, const Fvector& end, float width, uint32_t frame, float dt, uint32_t color)
    { return trail_enabled_ && !trail_failed_ && trail_manager_.observe(id, &start.x, &end.x, width, frame, dt, color); }
    void release_trail_texture();
    void set_gpu_particle_catalog(std::shared_ptr<const ParticleCatalog> catalog) { gpu_particle_catalog_ = std::move(catalog); }
    bool prepare_ray_frames(std::string& error);
    bool prepare_vsm_frames(std::string& error);
    bool enable_level_detail_interaction(GpuLevel& level, std::string& error)
    {
        return level.enable_detail_interaction(window_.physical().handle, window_.device_proc(),
            window_.physical().properties.limits, frame_dispatch_, error);
    }
    void release_vsm_frames();
    bool prepare_indirect_frames(RaySurfacePass& surfaces, BindlessTextureTable& alpha_textures,
        std::string& error);
    void release_indirect_frames();
    void release_ray_frames();
    bool sample_sky(const std::array<float, 3>& position, std::array<float, 6>& faces) const
    { return sample_sky_probes(sky_probe_layout_, sky_probe_cpu_, position, faces); }
    void set_ray_queries(RayQueryBatch* queries, const BindlessTextureTable* sky_probe_textures)
    {
        ray_queries_ = queries;
        sky_probe_textures_ = sky_probe_textures;
    }
    using ModelRayPreparer = std::function<bool(GpuModel&, IKinematics*, const ModelRayKey&, VkCommandBuffer,
        const VkTransformMatrixKHR&, RayGeometryBatch&, std::vector<TextureMatrixSet>&, bool&, std::string&)>;
    void set_model_ray_preparer(ModelRayPreparer prepare) { model_ray_preparer_ = std::move(prepare); }
    template <class T> void retire(std::unique_ptr<T> resource)
    {
        retired_.retire(std::move(resource));
    }
    void collect_retired(uint32_t slot);

    bool needs_model_shadow_casters() const;
    void queue_model(GpuModel &model, IKinematics *skeleton, const float (&mvp)[16], bool hud = false,
                     float sort_distance = 0.f, const void *instance = nullptr, float lod = 1.f,
                     const Fmatrix *world = nullptr, const float *hemi_faces = nullptr, bool shadow_only = false,
                     const Fsphere *shadow_bounds = nullptr, float opacity = 1.f, bool casts_shadow = false,
                     bool first_person_geometry = false);
    void queue_level_visual(uint32_t index, const float (&mvp)[16], bool hud = false, float sort_distance = 0.f,
                            const void *instance = nullptr, float lod = 1.f, const Fmatrix* world = nullptr,
                            const std::array<float, 4>* portal_opening = nullptr);
    void queue_particle(IRenderVisual *visual, const float (&mvp)[16], const Fvector &right, const Fvector &up,
                        bool hud, float distance);
    void discard_scene_draws();
    void discard_model_draws(const void *instance);
    void use_scene_visibility(bool enabled)
    {
        scene_visibility_ = enabled;
    }
    void destroy();
    void save_pipeline_cache();
    bool reset_required() const;
    bool device_lost() const
    {
        return window_.frame().device_lost();
    }
    bool surface_lost() const
    {
        return window_.frame().surface_lost();
    }
    void clear_reset_required()
    {
        reset_required_ = false;
    }
    void request_reset()
    {
        if (window_.device())
            reset_required_ = true;
    }
    ~VulkanGameDevice()
    {
        destroy();
    }

    VulkanUIRender &ui()
    {
        return ui_;
    }
    uint32_t last_ui_draw_calls() const
    {
        return last_ui_draw_calls_;
    }
    uint32_t last_ui_triangles() const
    {
        return last_ui_triangles_;
    }
    std::unique_ptr<VulkanUIShader> create_ui_shader()
    {
        return std::make_unique<VulkanUIShader>(textures_, ui_pass_);
    }
    std::unique_ptr<VulkanFontRender> create_font_render()
    {
        return std::make_unique<VulkanFontRender>(*this);
    }
    GameTextureFactory &textures()
    {
        return textures_;
    }
    DeferredPass &deferred()
    {
        return deferred_;
    }
    GameShaderResources &shader_resources()
    {
        return shader_resources_;
    }
    bool request_shader_pair(const std::string &svs, const std::string &sps, SurfaceMode mode, bool hud, bool skinned,
                             std::string &error, const std::vector<std::string> &defines = {},
                             uint64_t *variant_hash = nullptr,
                             const VkSpecializationInfo *vertex_specialization = nullptr,
                             const VkSpecializationInfo *hull_specialization = nullptr,
                             const VkSpecializationInfo *domain_specialization = nullptr,
                             const VkSpecializationInfo *geometry_specialization = nullptr,
                             const VkSpecializationInfo *pixel_specialization = nullptr)
    {
        return shader_resources_.pipeline(deferred_, svs, sps, mode, hud, skinned, error,
            {}, {}, {}, vertex_specialization, hull_specialization, domain_specialization,
            geometry_specialization, pixel_specialization, defines, variant_hash);
    }
    ScenePass &ui_pass()
    {
        return ui_pass_;
    }
    struct RayDeviceData
    {
        AccelerationStructureDispatch dispatch{};
        VkPhysicalDeviceAccelerationStructurePropertiesKHR acceleration{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR};
        VkPhysicalDeviceDescriptorIndexingProperties indexing{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_PROPERTIES};
        bool valid{};
    };
    const RayDeviceData& ray_device() const { return ray_device_; }
    VulkanWindowDevice &window()
    {
        return window_;
    }
    const BufferUploadDispatch &buffer_upload() const
    {
        return buffer_upload_;
    }
    PFN_vkDeviceWaitIdle device_wait_idle_proc() const
    {
        return frame_dispatch_.device_wait_idle;
    }

  private:
    void release_screen_ray_frames();
    void render_lights(const float (&mvp)[16], bool render_world, const DeferredLight &light,
                       const SunShadowUniform &sun_uniform);
    static bool validate_frame_recording(void *user, std::string& error);
    static bool has_shadow_models(const float (&vp)[16], VkRect2D rect, VkExtent2D size, void* user);
    void prepare_shadow_caster_bounds();
    void prepare_hud_shadow_projection();
    bool initialize_hud_shadow(std::string& error);
    static void record_hud_depth(const FrameRecordingContext& frame, void* user);
    SunShadowTargets hud_depth_;
    bool hud_depth_ready_{};
    static void record_ui(const FrameRecordingContext &frame, void *user);
    static bool capture_ui(VkCommandBuffer command, VkImage image, uint32_t index, void *user,
        std::string& error);
    static void record_ui_distortion(const FrameRecordingContext &frame, void *user);
    bool create_ui_scene_sets(std::string &error);
    void release_ui_scene_sets();
    static void record_hud(const FrameRecordingContext &frame, void *user);
    static void record_shadow_models(const FrameRecordingContext &frame, const float (&vp)[16],
                                     const SunShadowReceivers* receivers, void *user);
    static bool record_vsm_shadow_models(const FrameRecordingContext &frame, const float *vp,
                                         const VsmPageJob &job, void *user, std::string &error);
    static void record_models(const FrameRecordingContext &frame, void *user);
    static void record_transparent(const FrameRecordingContext &frame, void *user);
    static void record_rain(const FrameRecordingContext &frame, void *user);
    static void record_distortion(const FrameRecordingContext &frame, void *user);
    static void prepare_light_grid(const FrameRecordingContext &frame, void *user);
    static void record_local_lights(const FrameRecordingContext &frame,
        const LocalShadowTargets::FaceMasks& dynamic_faces, void *user);
    static void record_level_visuals(const FrameRecordingContext &frame, void *user);
    static bool record_object_velocity(const FrameRecordingContext &frame, void *user, std::string& error);
    static void record_readback(VkCommandBuffer command, VkImage image, VkExtent2D extent, void *user);
    static void record_postprocess(const FrameRecordingContext &frame, void *user);
    static void record_spatial_fxaa(const FrameRecordingContext& frame, void* user);
    static void record_display_grade(const FrameRecordingContext &frame, void *user);
    static void record_display_output(const FrameRecordingContext& frame, void* user);
    bool create_postprocess(std::string &error);
    bool refresh_color_maps(std::string &error);
    bool update_rain_shadow_resolution(std::string &error);
    bool create_forward_targets(std::string &error);
    bool create_water_sets(std::string& error);
    GBufferMsaaConfig negotiate_requested_msaa();
    bool initialize_gbuffer_targets(std::string& error, const GBufferMsaaConfig* preselected = nullptr);
    bool initialize_sun_shadow_targets(std::string& error);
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
        float lod{1.f};
        bool hud{};
        const void *instance{};
    };
    struct ModelDraw
    {
        GpuModel *model{};
        const void *instance{};
        IKinematics *skeleton{};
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
        float lod{1.f};
        float opacity{1.f};
        bool hud{};
        bool first_person_geometry{};
        Fsphere shadow_bounds() const;
    };
    struct ParticleDraw
    {
        IRenderVisual *visual{};
        std::array<float, 16> mvp{};
        Fvector right{}, up{};
        float sort_distance{};
        bool hud{};
    };
    bool gpu_particle_draw_available(const FrameRecordingContext& frame) const;
    bool record_particle_draw(const FrameRecordingContext& frame, const ParticleDraw& draw, GeometryPhase phase,
        bool hud, int priority = -1, ParticleForwardUpload* upload = nullptr);
    bool record_gpu_particle_effect(const FrameRecordingContext& frame, VulkanParticleEffect& effect,
        const ParticleDraw& draw, GeometryPhase phase, VulkanParticleEffect* root_effect = nullptr);
    bool record_gpu_particle_motion(const FrameRecordingContext& frame, VulkanParticleEffect& effect,
        const ParticleDraw& draw, const float* current_mvp, const float* previous_mvp,
        bool transparent, VulkanParticleEffect* root_effect = nullptr);
    VulkanWindowDevice window_;
    FrameBufferPool frame_buffer_pool_;
    std::unique_ptr<GpuParticleRuntime> gpu_particles_;
    std::unique_ptr<GpuParticleEmitters> gpu_particle_emitters_;
    std::shared_ptr<const ParticleCatalog> gpu_particle_catalog_;
    GpuParticleMaterials gpu_particle_materials_;
    std::unique_ptr<GpuParticleGraphics> gpu_particle_graphics_;
    bool gpu_particle_graphics_failed_{};
    std::unique_ptr<SmokeTrailCompute> smoke_compute_;
    std::unique_ptr<SmokeTrailNoise> smoke_noise_;
    std::unique_ptr<SmokeTrailDrawPass> smoke_draw_;
    std::unique_ptr<SmokeTrailDrawPass> trail_draw_;
    TrailManager trail_manager_;
    VkImageView trail_texture_{};
    bool trail_enabled_{}, trail_failed_{};
    SmokeTrailController smoke_controller_;
    std::array<SmokeTrailController::Frame, FrameContext::FramesInFlight> smoke_frames_{};
    std::array<bool, FrameContext::FramesInFlight> smoke_recorded_{};
    bool smoke_initialized_{}, smoke_failed_{};
    std::array<bool, FrameContext::FramesInFlight> gpu_particle_recorded_{}, gpu_particle_pending_{};
    GpuParticleDiagnostics gpu_particle_diagnostics_;
    std::array<bool, FrameContext::FramesInFlight> gpu_collision_recorded_{};
    GpuParticleLevelCollision gpu_collision_;
    bool gpu_collision_uploaded_{};
    void disable_gpu_particles();
    bool gpu_particle_failed_{};
    static bool record_gpu_particles(const FrameRecordingContext& frame, void* user, std::string& error);
    static bool record_pre_geometry(const FrameRecordingContext& frame, void* user, std::string& error);
    static void gpu_particles_submitted(uint32_t slot, uint32_t image, void* user);
    static VkResult prepare_frame_resources(void* user);
    double upload_wait_ms_{};
    bool sample_upload_wait_{};
    static bool gpu_particles_completed(uint32_t slot, uint32_t image, void* user, std::string& error);
#if defined(XR_PLATFORM_ANDROID)
    SDL_Window *scaled_android_window_{};
#endif
    FrameDispatch frame_dispatch_{};
    TextureUploadDispatch texture_dispatch_{};
    BufferUploadDispatch buffer_upload_{};
    GBufferTargets targets_;
    GBufferMsaaConfig gbuffer_msaa_config_{};
    bool gbuffer_msaa_configured_{};
    uint32_t gbuffer_msaa_request_{1};
    RayFrameResources ray_frames_;
    VsmFrameResources vsm_frames_;
    TreeWindParameters current_tree_wind_{}, previous_tree_wind_{};
    DetailWindAnimation detail_wind_animation_{};
    DetailWindParameters current_detail_wind_{}, previous_detail_wind_{};
    VsmClipmap vsm_clipmap_{};
    bool vsm_cache_initialized_{};
    enum class VsmWorkState { Idle, Waiting, Ready };
    VsmWorkState vsm_work_state_{VsmWorkState::Idle};
    VsmClipmap vsm_pending_clipmap_{}, vsm_previous_clipmap_{};
    VsmClipmap vsm_visible_clipmap_{};
    VsmStaticCacheParameters vsm_pending_cache_{};
    uint32_t vsm_pending_frame_{}, vsm_pending_image_{};
    const GpuLevel* vsm_pending_level_{};
    const GpuLevel* vsm_previous_level_{};
    const GpuLevel* vsm_visible_level_{};
    bool vsm_previous_valid_{};
    bool vsm_visible_valid_{};
    bool vsm_ray_visibility_{};
    VkImageView forward_visibility_view_{}, forward_indirect_view_{};
    std::vector<VsmPageJob> vsm_dynamic_jobs_;
    std::shared_ptr<const VsmCasterScene> vsm_pending_caster_scene_;
    std::future<VsmPreparedCasters> vsm_caster_job_;
    float vsm_caster_wind_{};
    bool vsm_caster_pending_{}, vsm_caster_waited_{};
    struct VsmCasterMeasurements
    {
        uint64_t publications{}, held{}, prepared_pages{}, casters{}, draws{}, triangles{};
        double worker_ms{}, record_ms{};
    } vsm_caster_measurements_;
    static bool vsm_frame_completed(uint32_t frame, uint32_t image, void* user, std::string& error);
    static bool record_vsm_requests(const FrameRecordingContext& frame, void* user);
    static bool record_vsm_dynamic_page(const FrameRecordingContext& frame, const float* vp,
        const VsmPageJob& job, void* user, std::string& error);
    IndirectRayFrames indirect_frames_;
    TemporalResolve indirect_temporal_;
    RaySurfacePass* indirect_surfaces_{};
    BindlessTextureTable* indirect_alpha_textures_{};
    uint32_t indirect_recorded_image_{UINT32_MAX};
    RayQueryBatch* ray_queries_{};
    const BindlessTextureTable* sky_probe_textures_{};
    std::unique_ptr<SkyProbeBakePass> sky_probe_bake_;
    framegraph::SkyProbeLayout sky_probe_layout_;
    BufferResource sky_probe_results_;
    uint32_t sky_probe_next_{};
    uint32_t sky_probe_completed_end_{};
    std::array<uint32_t, FrameContext::FramesInFlight> sky_probe_submitted_end_{};
    std::vector<SkyProbeVisibility> sky_probe_cpu_;
    bool sky_probe_failed_{};
    std::array<uint32_t, FrameContext::FramesInFlight> sky_probe_recorded_{};
    void record_sky_probe_slice(const FrameRecordingContext& frame, const LevelRayScene& scene);
    RayDeviceData ray_device_;
    FrameRayScenes model_ray_scenes_;
    uint32_t recorded_ray_slot_{UINT32_MAX};
    ModelRayPreparer model_ray_preparer_;
    static bool record_ray_visibility(const FrameRecordingContext& frame, const GpuLevel& level,
        const SunShadowUniform& shadow, const DeferredLight& light, void* user);
    HiZPyramid hiz_;
    HiZExclusions hiz_exclusions_;
    ViewHistory history_;
    MotionVectors motion_;
    ObjectMotionHistory object_motion_;
    ObjectVelocityPass object_velocity_;
    TemporalExposure exposure_;
    TemporalResolve temporal_;
    Fsr3Upscaler fsr3_upscaler_;
    std::array<float, 2> temporal_jitter_ndc_{};
    void reset_temporal_sampling();
    uint32_t temporal_sample_index_{};
    bool temporal_jitter_active_{};
    bool temporal_jitter_uses_fsr_{};
    WaterWaves waves_;
    WaterTargets water_targets_;
    WaterTargets ui_snapshot_targets_;
    SunShadowTargets sun_shadows_;
    SunShadowTargets rain_shadows_;
    LocalShadowTargets local_shadows_;
    LightGrid light_grid_;
    std::vector<std::vector<VkDescriptorSet>> local_sets_;
    std::vector<VkBuffer> local_descriptor_buffers_;
    std::vector<VulkanLightSnapshot> light_snapshots_;
    struct LightCandidate
    {
        const VulkanLightSnapshot *light;
        float distance;
        VkRect2D scissor;
        bool volumetric;
        bool shadow_visible{};
        int shadow_rank{-1};
    };
    std::vector<LightCandidate> light_candidates_;
    std::vector<std::pair<LocalShadowPriority, LightCandidate*>> shadow_candidates_;
    std::array<uint64_t, LocalShadowSlots> local_shadow_slot_lights_{};

    ResourceRetirement retired_{FrameContext::FramesInFlight};
    VkImageView forward_projection_view_{};
    std::vector<std::string> forward_projection_names_;
    xr_unordered_map<VkImageView, uint32_t> forward_projection_layers_;
    std::unordered_set<std::string> failed_light_projections_;
    xr_unordered_map<std::string, VkImageView> light_projections_;
    std::vector<std::pair<std::string, VkImageView>> indirect_projections_;
    std::vector<VkImageView> local_projection_views_;
    std::vector<std::vector<VkImageView>> local_bound_projections_;
    std::vector<LocalLightUniform> local_uniforms_;
    std::vector<VkRect2D> local_scissors_;
    std::vector<BufferResource> forward_buffers_, forward_extra_buffers_;
    std::vector<ForwardLightBlock> forward_extra_;
    std::array<BufferResource, FrameContext::FramesInFlight * 2> level_indirect_buffers_;
    bool level_indirect_allocation_failed_{};
    struct LevelBindlessStorage
    {
        BindlessTextureTable textures;
        BufferResource records;
        std::vector<DeferredPass::LevelBindlessMaterial> uploaded_records;
        DeferredPass::LevelBindlessSlots texture_slots;
        VkDescriptorSet set{};
        uint64_t material_revision{};
        bool stable_records{};
    };
    using LevelPages = std::vector<std::unique_ptr<LevelBindlessStorage>>;
    std::array<LevelPages, FrameContext::FramesInFlight * 2> level_bindless_storage_;
    std::vector<DeferredPass::LevelBindlessMaterial> level_bindless_cpu_records_;
    std::vector<DeferredPass::LevelBindlessRecordUse> level_bindless_record_use_;
    uint32_t level_bindless_page_limit_{};
    uint32_t level_bindless_image_capacity_{}, level_bindless_sampler_capacity_{};
    bool level_bindless_failed_{};
    bool prepare_level_bindless(uint32_t slot, DeferredPass::LevelBindlessFrame& frame, std::string& error,
        uint32_t page = 0);
    void release_level_bindless();
    ForwardLightUniform forward_lighting_{};
    bool local_lights_recorded_{true};
    DeferredPass deferred_;
    GameShaderResources shader_resources_;
    ScenePass ui_pass_;
    std::vector<VkDescriptorSet> ui_scene_sets_;
    std::vector<VkDescriptorSet> ui_depth_sets_;
    GameTextureFactory textures_;
    xr_unordered_map<std::string, VkDescriptorSet> glow_textures_;
    VulkanUIRender ui_;
    DeferredFrame frame_;
    static void record_level_visibility(const FrameRecordingContext&, const GpuLevel&, const float (&)[16], void*);
    static void draw_level_visibility(const FrameRecordingContext&, void*);
    bool initialize_visibility_gbuffer(std::string& error);
    void release_visibility_gbuffer();
    void release_visibility_scratch();
    void release_forward_scratch();
    bool ensure_visibility_targets(uint32_t slot, VkExtent2D extent, std::string& error);
    void release_visibility_targets(VisibilityPasses::Targets& targets);
    const VisibilityPasses* visibility_passes_{};
    const BindlessTextureTable* visibility_materials_{};
    std::array<VisibilityPasses::Targets, FrameContext::FramesInFlight> visibility_targets_{};
    VkSampler visibility_sampler_{};
    ScenePassDispatch visibility_graphics_{};
    VkPipeline visibility_gbuffer_pipeline_{};
    VkPipelineLayout visibility_gbuffer_layout_{};
    FrameBindings visibility_descriptors_;
    std::array<VisibilitySelection, FrameContext::FramesInFlight> visibility_selection_{};
    std::array<BufferResource, FrameContext::FramesInFlight> visibility_draw_masks_, visibility_filtered_;
    std::array<VkBufferView, FrameContext::FramesInFlight> visibility_mask_views_{};
    PFN_vkDestroyBufferView destroy_visibility_mask_view_{};
    std::vector<std::unique_ptr<ScreenCopyPass>> postprocess_passes_;
    std::vector<std::unique_ptr<ScreenCopyPass>> spatial_fxaa_passes_;
    std::vector<std::unique_ptr<ScreenCopyPass>> spatial_fxaa_composite_passes_;
    std::vector<std::unique_ptr<ScreenCopyPass>> spatial_fxaa_present_passes_;
    std::vector<std::array<std::unique_ptr<ScreenCopyPass>, 2>> temporal_upscale_passes_;
    std::vector<std::unique_ptr<ScreenCopyPass>> fsr3_upscale_passes_;
    bool temporal_upscale_{};
    std::vector<std::unique_ptr<ScreenCopyPass>> sun_shaft_passes_;
    bool sun_shafts_active_{};
    std::vector<std::unique_ptr<ScreenCopyPass>> bloom_bright_passes_;
    std::vector<std::vector<std::unique_ptr<ScreenCopyPass>>> bloom_upsample_passes_;
    float legacy_bloom_factor_{0.5f};
    std::vector<std::unique_ptr<ScreenCopyPass>> display_grade_passes_;
    std::vector<std::unique_ptr<ScreenCopyPass>> display_output_passes_;
    PostProcessConstants postprocess_params_{};
    std::string color_map_names_[2];
    std::string active_map_names_[2];
    VkImageView color_map_views_[2]{};
    bool ui_recorded_{true};
    std::string ui_error_;
    PipelineCache pipeline_cache_;
    HudDrawList hud_draws_;
    HudShadowHistory hud_history_;
    std::optional<HudShadowProjection> hud_projection_;
    xr_vector<ModelDraw> model_draws_;
    xr_vector<ModelDraw> shadow_model_draws_;
    std::vector<Fsphere> shadow_caster_bounds_;
    std::unordered_multimap<const GpuModel *, size_t> shadow_draw_lookup_;
    xr_vector<ParticleDraw> particle_draws_;
    xr_vector<const ParticleDraw*> distortionDraws_;
    xr_vector<TransparentDrawRef> transparentDraws_;
    xr_vector<TransparentDrawRef> transparentMotionDraws_;
    std::array<ParticleForwardUpload, FrameContext::FramesInFlight> particle_forward_uploads_;
    std::vector<VulkanRainRender *> rain_draws_;
    std::vector<FogVolume> fog_volumes_;
    bool fog_pipeline_failed_{};
    float fog_mvp_[16]{}, fog_illumination_[3]{};
    void record_fog_volumes(const FrameRecordingContext& frame);
    std::vector<VulkanThunderboltRender *> thunderbolt_draws_;
    xr_vector<LevelDraw> level_draws_;
    GpuLevel::ForwardDraws forward_level_draws_;
    GpuModel::OpaqueDraws forward_model_draws_;
    // A visual can be submitted through several sector roots. Look up only
    // submissions for the same visual instead of scanning every draw.
    std::unordered_multimap<uint32_t, size_t> level_draw_lookup_;
    const GpuLevel *current_level_{};
    std::array<float, 16> scene_mvp_{};
    bool scene_visibility_{};
    bool object_motion_vectors_needed_{};
    bool hiz_dynamic_mask_recorded_{true};
    bool level_recorded_{true};
    std::string level_error_;
    bool models_recorded_{true};
    std::string model_error_;
    PFN_vkCreateSampler create_sampler_{};
    PFN_vkDestroySampler destroy_sampler_{};
    bool reset_required_{};
    bool generation_requested_{};
    uint64_t surface_generation_{1};
    VkDescriptorSet weather_set_{};
    VkImageView forward_fallback_environment_{};
    WeatherLighting weather_lighting_{};
    BufferResource screenshot_buffer_;
    bool screenshot_requested_{}, screenshot_ready_{}, readback_enabled_{};
    uint32_t last_ui_draw_calls_{}, last_ui_triangles_{};
    VkExtent2D screenshot_extent_{};
};
} // namespace xray::render::vulkan
