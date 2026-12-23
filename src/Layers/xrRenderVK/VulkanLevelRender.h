#pragma once
#include "ModelRayKey.h"
#include "xrCommon/xr_string.h"
#include "xrCommon/xr_smart_pointers.h"

#include "GpuLevel.h"
#include "BindlessTextureTable.h"
#include "VisibilityPasses.h"
#include "RayQueryBatch.h"
#include "RaySurface.h"
#include "ShaderModule.h"
#include "VulkanCameraState.h"
#include "VulkanDeviceResourceState.h"
#include "VulkanFramePhaseState.h"
#include "VulkanGameLighting.h"
#include "Light_DB.h"
#include "VulkanRenderContextState.h"
#include "VulkanSurfaceLifecycle.h"
#include "VulkanFrameMetrics.h"
#include "VulkanFrameBenchmark.h"
#include "ScreenCopyPass.h"
#include "ResourceIssueCounter.h"
#include "xrEngine/Render.h"
#include "xrCommon/xr_unordered_map.h"
#include "xrEngine/pure.h"
#include "xrCommon/xr_vector.h"

#include <chrono>
#include <memory>

namespace xray::render::vulkan
{
struct VulkanMotionSet;
class VulkanGameDevice;
class VulkanWindowDevice;
class VulkanFontRender;
class VulkanUIShader;
class VulkanModelVisual;
class GpuModel;
struct RayModelGeometry;
struct RayModelTextureSlots;
class VulkanParticleEffect;
class VulkanParticleGroup;
class GpuParticleEmitters;
struct ParticleCatalog;

// IRender adapter for the Vulkan device, level geometry and model resources.
class VulkanLevelRender : public IRender,
                          public pureAppDeactivate
{
public:
    VulkanLevelRender();
    explicit VulkanLevelRender(VulkanGameDevice& device);
    ~VulkanLevelRender() override;
    void bind_level_device(VulkanGameDevice& resources);
    // The manager must outlive attached visuals; detach before its teardown.
    void set_gpu_particle_emitters(GpuParticleEmitters* emitters);
    xr_unique_ptr<VulkanUIShader> create_ui_shader();
    xr_unique_ptr<VulkanFontRender> create_font_render();
    void bind_level_device(VkDevice device, VkQueue queue, VkCommandPool pool, const VkPhysicalDeviceMemoryProperties& memory,
        const BufferUploadDispatch& upload, GameTextureFactory& textures, DeferredPass& pass, PFN_vkDeviceWaitIdle wait_idle);
    void level_Load(IReader* reader) override;
    void level_Unload() override;
    void reset_begin() override;
    void reset_end() override;
    IRenderVisual* getVisual(int index) override;
    HRESULT shader_compile(pcstr name, IReader* source, pcstr entry, pcstr target, u32 flags, void*& result) override;
    IRenderVisual* model_Create(pcstr name, IReader* data = nullptr) override;
    IRenderVisual* model_CreateChild(pcstr name, IReader* data) override;
    IRenderVisual* model_Duplicate(IRenderVisual* visual) override;
    IRenderVisual* model_CreateParticles(pcstr name) override;
    void model_Delete(IRenderVisual*& visual, bool discard = false) override;
    void models_Clear(bool complete) override;
    void Create(SDL_Window* window, u32& width, u32& height, float& half_width, float& half_height) override;
    void Destroy() override;
    bool start_benchmark(u32 frames);
    VkExtent2D scene_extent() const;
    void interrupt_benchmark(pcstr reason);
    void request_graphics_settings_reset();

    void OnAppDeactivate() override
    {
        interrupt_benchmark("application deactivated");
    }

    void Reset(SDL_Window* window, u32& width, u32& height, float& half_width, float& half_height) override;
    void SetupStates() override;
    void OnDeviceCreate(pcstr shader_archive) override;
    void OnDeviceDestroy(bool keep_textures) override;
    void Begin() override;
    void Calculate() override;
    void Render() override;
    void UpdateSmokeTrail(const Fvector& position, const Fvector& direction, float dt, bool hud) override;
    bool UpdateProjectileTrail(u64 id, const Fvector& start, const Fvector& end, float width, u32 frame, float dt, u32 color) override;
    void RenderMenu() override;
    void Clear() override;
    void End() override;
    void ClearTarget() override;
    void OnCameraUpdated() override;
    void SetCacheXform(Fmatrix& view, Fmatrix& project) override;
    RenderContext GetCurrentContext() const override;
    void MakeContextCurrent(RenderContext context) override;
    void add_Visual(u32 context_id, IRenderable* root, IRenderVisual* visual, Fmatrix& world) override;
    void queue_visual(IRenderable* root, IRenderVisual* visual, Fmatrix& world, bool shadow_only);
    IRender_ObjectSpecific* ros_create(IRenderable* parent) override;
    void ros_destroy(IRender_ObjectSpecific*& object) override;
    IRender_Light* light_create() override;
    void light_destroy(IRender_Light* light) override;
    IRender_Glow* glow_create() override;
    void glow_destroy(IRender_Glow* glow) override;
    void add_StaticWallmark(const wm_shader& shader, const Fvector& point, float size, CDB::TRI* triangle, Fvector* vertices) override;
    void add_StaticWallmark(IWallMarkArray* array, const Fvector& point, float size, CDB::TRI* triangle, Fvector* vertices) override;
    void add_SkeletonWallmark(const Fmatrix* transform, IKinematics* skeleton, IWallMarkArray* array, const Fvector& start, const Fvector& direction,
        float size) override;
    void clear_static_wallmarks() override;
    DeviceState GetDeviceState() override;
    void OnAppLifecycleChanged(bool active) override;

    GenerationLevel GetGeneration() const override
    {
        return GENERATION_R2;
    }

    BackendAPI GetBackendAPI() const override
    {
        return BackendAPI::Vulkan;
    }

    bool is_sun_static() override
    {
        return false;
    }

    u32 get_dx_level() override
    {
        return 110;
    }

    void create() override;
    void destroy() override;
    void DumpStatistics(IGameFont& font, IPerformanceAlert* alert) override;
    bool WantsWaterContacts() const override;
    void WaterContact(const Fvector&, float) override;

    pcstr getShaderPath() override
    {
        return "vk\\";
    }

    xrImTextureData GetImGuiTextureId(pcstr texture_name) override;

    void model_Logging(bool enabled) override
    {
        m_model_logging = enabled;
    }

    void models_Prefetch() override;
    bool occ_visible(vis_data& visual) override;
    bool occ_visible(Fbox& bounds) override;
    bool occ_visible(sPoly& polygon) override;
    void BeforeWorldRender() override;
    void AfterWorldRender() override;
    void Screenshot(ScreenshotMode mode = SM_NORMAL, pcstr name = nullptr) override;

    bool ScreenshotPending() const override
    {
        return m_screenshot != nullptr;
    }

    void SetPostProcessParams(const SPPInfo& ppi) override;
    void setGamma(float value) override;
    void setBrightness(float value) override;
    void setContrast(float value) override;
    void updateGamma() override;
    void ObtainRequiredWindowFlags(u32& flags) override;
    void overdrawBegin() override;
    void overdrawEnd() override;
    void DeferredLoad(bool enabled) override;
    void ResourcesDeferredUpload() override;
    void ResourcesDeferredUnload() override;
    void ResourcesGetMemoryUsage(u32& m_base, u32& c_base, u32& m_lmaps, u32& c_lmaps) override;
    void ResourcesDestroyNecessaryTextures() override;
    void ResourcesStoreNecessaryTextures() override;
    void ResourcesDumpMemoryUsage() override;

    bool HWSupportsShaderYUV2RGB() override
    {
        return false;
    }

    bool GetForceGPU_REF() override
    {
        return false;
    }

    u32 GetCacheStatCalls() override
    {
        return m_frame_draw_calls;
    }

    u32 GetCacheStatPolys() override
    {
        return m_frame_triangles;
    }

    void OnAssetsChanged() override;

protected:
    GpuLevel& gpu_level()
    {
        return m_level;
    }

    const GpuLevel& gpu_level() const
    {
        return m_level;
    }

private:
    void refresh_engine_shader_defines();
    void release_ray_materials();
    void release_ray_diffuse_materials();
    bool prepare_visibility_materials(const VulkanWindowDevice& window, xr_string& error);
    void release_visibility_views();
    bool refresh_visibility_views(xr_string& error);
    bool rebind_visibility_samplers(xr_string& error);
    void release_visibility_materials();
    bool acquire_model_ray_materials(const xr_vector<RayModelGeometry>& geometry, xr_vector<RayModelTextureSlots>& slots, xr_string& error);
    bool prepare_model_ray_batch(GpuModel& model, IKinematics* skeleton, const ModelRayKey& key, VkCommandBuffer command, const VkTransformMatrixKHR& transform,
        RayGeometryBatch& batch, xr_vector<TextureMatrixSet>& matrices, bool& recorded_update, xr_string& error);
    void flush_render_failures();
    void flush_resource_failures();
    void retire_model_uploads();
    xr_unique_ptr<VulkanModelVisual> create_model_tree(const VisualRecord& record, const xr_string& inherited_texture, const xr_string& cache_name,
        xr_string& error, bool skeletal_child = false, unsigned skeleton_lod_depth = 0, ModelGeometry* decoded_skinned_mesh = nullptr);
    xr_unique_ptr<VulkanModelVisual> load_model_base(pcstr name, IReader* data, const xr_string& cache_name, xr_string& error, bool skeletal_child = false);
    VulkanModelVisual* get_model_base(pcstr name, IReader* data, const xr_string& cache_name, xr_string& error, bool skeletal_child = false);
    void destroy_all_models();
    u64 model_geometry_bytes();
    void create_wallmark(ModelGeometry&& geometry, const Fvector& center, IKinematics* skeleton = nullptr, const Fmatrix* transform = nullptr);
    Fmatrix current_view_projection() const;
    void update_view_frustum();
    GpuLevel m_level;
    BindlessTextureTable m_ray_materials;
    RayQueryBatch m_ray_queries;
    BindlessTextureTable m_ray_diffuse_materials;
    BindlessTextureTable m_visibility_materials;
    xr_unique_ptr<VisibilityPasses> m_visibility_passes;
    xr_vector<VkImageView> m_visibility_material_views;
    xr_vector<VkImageView> m_visibility_cube_views;
    RaySurfacePass m_ray_surfaces;
    xr_vector<VkImageView> m_ray_material_views;
    xr_vector<VkImageView> m_ray_diffuse_material_views;
    xr_vector<xr_string> m_ray_material_names, m_ray_diffuse_material_names;
    xr_vector<u8> m_ray_diffuse_material_linear;
    xr_string m_last_render_error;
    u32 m_repeated_render_errors{};
    ResourceIssueCounter m_resource_failures;
    xr_unordered_map<IRenderVisual*, xr_unique_ptr<VulkanModelVisual>> m_models;
    xr_unordered_map<IRenderVisual*, xr_unique_ptr<VulkanParticleEffect>> m_particle_effects;
    xr_unordered_map<IRenderVisual*, xr_unique_ptr<VulkanParticleGroup>> m_particle_groups;
    xr_shared_ptr<const ParticleCatalog> m_particle_catalog;
    GpuParticleEmitters* m_gpu_particle_emitters{};
    xr_unordered_multimap<xr_string, xr_unique_ptr<VulkanModelVisual>> m_model_pool;
    xr_unordered_map<xr_string, xr_unique_ptr<VulkanModelVisual>> m_model_bases;
    xr_unordered_map<xr_string, std::weak_ptr<VulkanMotionSet>> m_motion_sets;
    xr_vector<const GpuModel*> m_geometry_models;
    bool m_geometry_models_dirty = true;
    xr_unordered_map<xr_string, std::weak_ptr<GpuModel>> m_model_gpu_cache;
    xr_vector<std::weak_ptr<GpuModel>> m_pending_model_uploads;
    VulkanCameraState m_camera_state;
    VulkanRenderContextState m_context_state;
    VkDevice m_device{};
    VkQueue m_queue{};
    VkCommandPool m_pool{};
    VkPhysicalDeviceMemoryProperties m_memory{};
    BufferUploadDispatch m_upload{};
    GameTextureFactory* m_textures{};
    DeferredPass* m_pass{};
    PFN_vkDeviceWaitIdle m_wait_idle{};
    VulkanGameDevice* m_game_device{};
    SDL_Window* m_window{};
    VulkanSurfaceLifecycle m_surface_state;
    xr_unique_ptr<VulkanGameDevice> m_owned_game_device;
    VulkanGameDevice* m_external_game_device{};
    xr_vector<VulkanLight*> m_lights;
    xr_unordered_map<IRenderVisual*, std::pair<const VulkanModelVisual*, const void*>> m_model_visual_index;
    CLight_DB m_light_database;
    VulkanHemiLightGrid m_object_scene_lights;
    xr_vector<VulkanGlow*> m_glows;
    IRender_Sector::sector_id_t m_last_camera_sector{ IRender_Sector::INVALID_SECTOR_ID };
    // World glows use screen-space UI quads. Cache static-geometry visibility
    // briefly so they do not shine through walls without a ray test per frame.
    xr_unordered_map<const VulkanGlow*, std::pair<u32, bool>> m_glow_visibility;
    xr_vector<VulkanObjectSpecific*> m_object_specifics;

    struct Wallmark
    {
        xr_unique_ptr<GpuModel> model;
        IKinematics* skeleton{};
        const Fmatrix* transform{};
        Fvector center{};
        u16 bone{ UINT16_MAX };
        float remaining_ttl{}, lifetime{}, radius{};
        xr_string texture;
    };

    xr_vector<Wallmark> m_wallmarks;
    VulkanDeviceResourceState m_device_resource_state;
    bool m_reset_in_progress{};
    bool m_device_loss_reported{};
    VulkanFrameMetrics m_metrics;
    VulkanFrameBenchmark m_benchmark;
    VulkanFrameBenchmark::ScenePreparation m_scene_preparation;
    xr_string m_benchmark_context;
    void save_benchmark();
    std::chrono::steady_clock::time_point m_last_metric_frame{};
    VulkanFramePhaseState m_frame_phase;
    bool m_clear_target_pending{};
    bool m_frame_clear_target{};
    bool m_deferred_load{}, m_model_logging{};
    bool m_assets_dirty{};
    u32 m_frame_draw_calls{}, m_frame_triangles{};
    float m_gamma{ 1.f }, m_brightness{ 1.f }, m_contrast{ 1.f }, m_gray{};
    PostProcessConstants m_postprocess{};
    xr_string m_color_map_a, m_color_map_b;

    struct ImGuiTexture
    {
        VkDescriptorSet descriptor{};
        VkExtent2D extent{};
    };

    xr_unordered_map<xr_string, ImGuiTexture> m_imgui_textures;

    struct ScreenshotRequest
    {
        ScreenshotMode mode;
        xr_string name;
    };

    xr_unique_ptr<ScreenshotRequest> m_screenshot;
    void save_screenshot();
};
} // namespace xray::render::vulkan
