#pragma once

#include "FrameContext.h"
#include "FrameBindings.h"
#include "FogVolumes.h"
#include "OpaquePolicy.h"
#include "BufferResource.h"
#include "LevelModels.h"
#include "ScenePass.h"
#include "ForwardLighting.h"
#include "GeometryCommandCache.h"
#include "MaterialDescriptorPools.h"
#include "ShaderPairCache.h"
#include "ShaderReflection.h"
#include "DetailWind.h"
#include <string>
#include <string_view>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <functional>
#include <array>
#include <cmath>
#include <vector>

namespace xray::render::vulkan
{
struct TextureMatrixSet;
class BindlessTextureTable;
struct TreeWindParameters { float wave[4]{}, direction[2]{}; };
struct DeferredLight
{
    float direction_ambient[4];
    float color[4];
    float grade[4]{1.f, 1.f, 1.f, 0.f}; // gamma, brightness, contrast, hemisphere intensity
};

struct WeatherLighting
{
    enum SharedTexture : uint32_t
    {
        SharedSky = 1u,
        SharedClouds = 2u,
        SharedEnvironment = 4u,
    };

    float ray_base[4]{}, ray_dx[4]{}, ray_dy[4]{};
    float sun_direction[4]{}, sun_color_blend[4]{};
    uint32_t shared_textures{};
    float cloud_params{}, reserved[2]{};
    float sky_color[4]{};
    float clouds_color[4]{};
};
static_assert(sizeof(WeatherLighting) == 128);

struct DeferredEnvironment
{
    float sun_direction[3]{0.f, -1.f, 0.f};
    float sun_color[3]{1.f, 1.f, 1.f};
    float ambient_color[3]{};
    float hemi_color[3]{};
    float fog_color[3]{};
    float fog_near{};
    float fog_far{500.f};
};

// Per-draw surface contract. The fragment push constants occupy bytes 80..111;
// vertex normal rows use the same offsets in the independent vertex stage.
struct SurfaceParameters
{
    // external_normal packs the surface map flags below.
    float bump_mode{}, detail_normal{}, external_normal{}, material{1.f};
    float material_weight{}, bump_height{.05f}, emissive{}, terrain_bump{};
};

inline constexpr uint32_t SurfaceMapExternalNormal = 1u << 0;
inline constexpr uint32_t SurfaceMapPackedPbr = 1u << 1;
inline constexpr uint32_t SurfaceMapMetallic = 1u << 2;
inline constexpr uint32_t SurfaceMapRoughness = 1u << 3;
inline constexpr uint32_t SurfaceMapAo = 1u << 4;
inline constexpr uint32_t SurfaceMapParallax = 1u << 5;
inline constexpr uint32_t SurfaceMapSteepParallax = 1u << 6;
inline constexpr uint32_t SurfaceMapPbrMask = SurfaceMapPackedPbr | SurfaceMapMetallic |
    SurfaceMapRoughness | SurfaceMapAo;
inline constexpr uint32_t SurfaceMaterialBaseTextureCount = 7;
inline constexpr uint32_t SurfaceMaterialTextureCount = 41;
inline constexpr uint32_t SurfaceMaterialExtraTextureCount =
    SurfaceMaterialTextureCount - SurfaceMaterialBaseTextureCount;

enum class GeometryPhase
{
    OpaqueAndAlphaTest,
    SecondaryOpaque,
    Transparent,
    Hud,
    Distortion
};

DeferredLight make_environment_deferred_light(const DeferredEnvironment &environment);

struct GBufferInput;
// Framebuffer attachment order: albedo, normal, surface, depth, optional lighting output. Color images must
// support color attachment and sampling; depth must support attachment and
// sampling because the render pass preserves it in a read-only layout.
bool create_gbuffer_render_pass(VkDevice device, VkFormat albedo_format, VkFormat normal_format,
                                VkFormat surface_format, VkFormat depth_format, const FrameDispatch &vk,
                                VkRenderPass &result, std::string &error,
                                VkAttachmentLoadOp load_op = VK_ATTACHMENT_LOAD_OP_CLEAR,
                                const GBufferInput* input = nullptr, bool depth_only = false);

// Attachment order: multisampled albedo, normal, surface, depth followed by
// single-sample resolved albedo, normal, surface and depth. The caller checks
// image-format sample counts and depth/stencil resolve modes on the device.
bool create_msaa_gbuffer_render_pass(VkDevice device, VkFormat albedo_format, VkFormat normal_format,
    VkFormat surface_format, VkFormat depth_format, VkSampleCountFlagBits samples,
    VkResolveModeFlagBits depth_resolve, VkResolveModeFlagBits stencil_resolve,
    PFN_vkCreateRenderPass2 create_render_pass, VkRenderPass& result, std::string& error,
    const rhi_commands::Targets& owners = {}, bool depth_only = false);

// Geometry pass expects two color attachments (RGBA albedo, encoded normal)
// and depth. Transparent geometry blends into the lit swapchain color, using
// the opaque scene depth; HUD follows with a fresh depth buffer.
// Attachments, render-pass transitions and per-frame synchronization belong to
// the caller.
struct PendingTextureUpload;
class DeferredPass
{
    friend class DeferredFrame;
    struct GamePipeline;

  public:
    struct LevelBindlessMaterial
    {
        SurfaceParameters surface;
        std::array<float, 4> alpha_and_scale;
        std::array<std::array<float, 4>, 4> texture_rows;
        std::array<uint32_t, 16> texture_slots;
    };
    static_assert(sizeof(LevelBindlessMaterial) == 176);
    struct LevelBindlessVariant
    {
        const char* original;
        const char* bindless;
        bool alpha_test;
    };
    static const std::array<LevelBindlessVariant, 16> level_bindless_variants;
    struct LevelBindlessSlot
    {
        struct Record
        {
            const TextureMatrixSet* matrices;
            float alpha, scale;
            uint32_t index;
        };
        std::array<uint32_t, 16> indices;
        uint64_t revision;
        std::vector<Record> records;
    };
    using LevelBindlessSlots = std::unordered_map<VkDescriptorSet, LevelBindlessSlot>;
    enum class LevelBindlessRecordUse : uint8_t { Unused, Retained, Dirty };
    struct LevelBindlessFrame
    {
        BindlessTextureTable* textures{};
        VkDescriptorSet records{};
        LevelBindlessMaterial* cpu_records{};
        void* gpu_records{};
        std::vector<LevelBindlessMaterial>* uploaded_records{};
        LevelBindlessSlots* texture_slots{};
        uint32_t capacity{}, count{};
        uint32_t unsupported_vertex{}, unsupported_fragment{}, missing_material{};
        uint32_t table_binds{};
        VkDescriptorSet lighting{};
        uint32_t uploaded_bytes{};
        LevelBindlessRecordUse* record_use{};
        bool rebuilt_texture_table{};
        bool profile{};
        double selection_ms{}, material_ms{}, state_ms{}, draw_ms{};
        double auxiliary_ms{}, push_ms{};
        GeometryCommandCache::BindingTimings bindings;
        uint32_t page{}, completed_draws{};
        bool allocation_failed{};
        std::function<bool(LevelBindlessFrame&)> next_page;
        void upload_page();
        bool advance_page();
        std::optional<uint32_t> store_record(LevelBindlessSlot& material, const LevelBindlessMaterial& record,
            const TextureMatrixSet* matrices, float alpha, float scale);
    };
    class LevelBindlessScope
    {
    public:
        LevelBindlessScope(DeferredPass& pass, LevelBindlessFrame* frame) : pass_(pass)
        {
            pass_.level_bindless_frame_ = frame;
        }
        ~LevelBindlessScope() { finish(); }
        void finish();
        LevelBindlessScope(const LevelBindlessScope&) = delete;
        LevelBindlessScope& operator=(const LevelBindlessScope&) = delete;
    private:
        DeferredPass& pass_;
    };
    struct LevelVertices
    {
        std::array<VkShaderModule, 16> rigid, wind;
    };
    bool initialize_level_bindless(VkDescriptorSetLayout textures, VkDescriptorSetLayout records,
        VkShaderModule vertex, const std::array<VkShaderModule, 16>& fragments, std::string& error,
        uint32_t vertex_locations, uint32_t images, uint32_t samplers,
        VkShaderModule wind_vertex = VK_NULL_HANDLE, uint32_t wind_locations = 0, bool depth_only = false,
        const LevelVertices& linked = LevelVertices{});
    bool level_bindless_ready(VkDescriptorSetLayout records, uint32_t images, uint32_t samplers, bool depth_only = false) const;
    bool prepare_direct_weather(const FrameRecordingContext& frame, VkImageView rain, VkSampler sampler,
        VkDescriptorImageInfo sun, VkDescriptorImageInfo depth, VkDescriptorBufferInfo extra,
        VkDescriptorImageInfo dynamic_atlas, VkDescriptorImageInfo static_atlas, VkDescriptorBufferInfo shadows,
        VkDescriptorImageInfo projection, VkDescriptorImageInfo visibility, VkDescriptorImageInfo indirect);
    VkDescriptorSet direct_level_lighting(const FrameRecordingContext& frame, VkBuffer lights);
    bool needs_direct_level() const { return level_pipeline_key_.depth_only && !direct_level_.attempted; }
    bool initialize_direct_level(VkDescriptorSetLayout textures, const std::array<VkShaderModule, 16>& fragments,
        std::string& error, const LevelVertices& linked = LevelVertices{});
    void release_level_bindless();
    uint64_t level_material_change() const { return level_material_change_; }
    bool level_bindless_slots_changed(const LevelBindlessSlots& slots) const;
    // Keep one reference per immutable shader pair and variant. A reload
    // invalidates all references to the previous pipeline registry.
    class GeometryPipelineRef
    {
        friend class DeferredPass;
        uint64_t generation_{};
        const GamePipeline* pipeline_{};
        uint64_t material_generation_{};
        VkDescriptorSet material_{}, draw_material_{};
    };

    const float *model_hemi_negative() const
    {
        return model_hemi_negative_;
    }
    ~DeferredPass()
    {
        destroy();
    }
    DeferredPass(const DeferredPass &) = delete;
    DeferredPass &operator=(const DeferredPass &) = delete;
    DeferredPass() = default;
    GeometryCommandCache::Batch geometry_batch() const
    {
        return GeometryCommandCache::Batch(command_cache_);
    }
    GeometryCommandCache::Batch geometry_batch(GeometryCommandCache::IndirectBuffer indirect) const
    {
        return GeometryCommandCache::Batch(command_cache_, indirect);
    }
    void invalidate_geometry_cache() const { command_cache_.invalidate(); }

    bool initialize(VkDevice device, VkRenderPass geometry_pass, VkRenderPass light_pass,
                    VkShaderModule geometry_vertex, VkShaderModule geometry_fragment,
                    VkShaderModule alpha_test_fragment, VkShaderModule transparent_fragment,
                    VkShaderModule light_vertex, VkShaderModule light_fragment, VkShaderModule weather_fragment,
                    const ScenePassDispatch &dispatch, std::string &error, VkRenderPass shadow_pass = VK_NULL_HANDLE,
                    VkShaderModule shadow_vertex = VK_NULL_HANDLE, VkShaderModule shadow_opaque = VK_NULL_HANDLE,
                    VkShaderModule shadow_cutout = VK_NULL_HANDLE, VkRenderPass local_shadow_pass = VK_NULL_HANDLE,
                    VkShaderModule local_light_fragment = VK_NULL_HANDLE,
                    VkShaderModule water_fragment = VK_NULL_HANDLE, VkShaderModule shadow_skin = VK_NULL_HANDLE,
                    VkShaderModule multisampled_light_fragment = VK_NULL_HANDLE,
                    VkShaderModule multisampled_weather_fragment = VK_NULL_HANDLE,
                    VkShaderModule multisampled_local_light_fragment = VK_NULL_HANDLE,
                    VkRenderPass auxiliary_shadow_pass = VK_NULL_HANDLE,
                    VkRenderPass color_lighting_pass = VK_NULL_HANDLE,
                    VkShaderModule water_environment_fragment = VK_NULL_HANDLE,
                    VkShaderModule shadow_detail = VK_NULL_HANDLE, VkShaderModule detail_cutout = VK_NULL_HANDLE);
    // Requires idle GPU and a rebuild of registered game shader pipelines when samples change.
    bool rebuild_scene_pipelines(VkRenderPass geometry_pass, VkRenderPass light_pass, VkSampleCountFlagBits samples,
        VkShaderModule geometry_vertex, VkShaderModule geometry_fragment, VkShaderModule alpha_test_fragment,
        VkShaderModule transparent_fragment, VkShaderModule light_vertex, VkShaderModule light_fragment,
        VkShaderModule weather_fragment, VkShaderModule local_light_fragment, VkShaderModule water_fragment,
        VkShaderModule multisampled_light_fragment, VkShaderModule multisampled_weather_fragment,
        VkShaderModule multisampled_local_light_fragment, std::string& error,
        VkRenderPass color_lighting_pass = VK_NULL_HANDLE,
        VkShaderModule water_environment_fragment = VK_NULL_HANDLE);
    bool material(VkImageView albedo, VkSampler sampler, VkDescriptorSet &set, std::string &error);
    bool lightmapped_material(VkImageView albedo, VkImageView lightmap, VkSampler sampler, VkDescriptorSet &set,
                              std::string &error, VkSampler lightmap_sampler = VK_NULL_HANDLE);
    bool terrain_material(const std::array<VkImageView, SurfaceMaterialBaseTextureCount> &views, VkSampler sampler,
                          VkDescriptorSet &set,
                          std::string &error, VkSampler lightmap_sampler = VK_NULL_HANDLE);
    bool surface_material(const std::array<VkImageView, SurfaceMaterialTextureCount>& views, VkSampler sampler,
                          VkDescriptorSet& set, std::string& error, VkSampler lightmap_sampler = VK_NULL_HANDLE);
    void set_material_image_shapes(VkDescriptorSet set,
        const std::array<ShaderImageShape, SurfaceMaterialTextureCount>& shapes);
    void set_surface_parameters(VkDescriptorSet set, const SurfaceParameters &parameters)
    {
        surface_parameters_[set] = parameters;
    }
    VkDescriptorSetLayout forward_environment_layout() const { return direct_set_layout_; }
    VkDescriptorSet forward_environment() const { return direct_environment_; }
    void set_light_panels(bool enabled) { light_panels_ = forward_only_ && enabled; }
    bool forward_only() const { return forward_only_; }
    bool direct_color_pass(const FrameRecordingContext& frame) const
    {
        return forward_only_ && lighting_compatible(frame);
    }
    void set_forward_only(bool enabled) { forward_only_ = enabled; }

    struct GamePipelineStages
    {
        VkShaderModule hull{}, domain{}, geometry{}, depth_fragment{}, depth_vertex{};
        std::string hull_name, domain_name, geometry_name;
        uint64_t specialization_hash{}, shader_fingerprint{}, shader_variant_hash{};
        uint32_t vertex_locations{UINT32_MAX};
        const VkSpecializationInfo *vertex_specialization{}, *hull_specialization{},
            *domain_specialization{}, *geometry_specialization{}, *fragment_specialization{};
        std::array<ShaderImageShape, SurfaceMaterialTextureCount> material_image_shapes{};
        std::array<uint32_t, SurfaceMaterialTextureCount> material_descriptor_counts = [] {
            std::array<uint32_t, SurfaceMaterialTextureCount> counts{};
            counts.fill(1);
            return counts;
        }();
        std::array<ShaderImageShape, 6> weather_image_shapes{};
        std::array<uint32_t, 6> weather_descriptor_counts = [] {
            std::array<uint32_t, 6> counts{};
            counts.fill(1);
            return counts;
        }();
        bool direct_transparent{};
    };
    // A named SVS/SPS pair from the game's precompiled Vulkan shader set.
    // Unknown names and incompatible pass state fail before a draw is recorded.
    bool create_game_pipeline(const std::string &vertex_name, const std::string &fragment_name, VkShaderModule vertex,
                              VkShaderModule fragment, SurfaceMode mode, bool hud, std::string &error,
                              bool skinned = false);
    bool create_game_pipeline(const std::string &vertex_name, const std::string &fragment_name, VkShaderModule vertex,
                              VkShaderModule fragment, SurfaceMode mode, bool hud, std::string &error,
                              bool skinned, const GamePipelineStages &stages);
    bool has_game_pipeline(const std::string &vertex_name, const std::string &fragment_name,
        uint64_t variant_hash = 0) const;
    using GamePipelineRequest = std::function<bool(const std::string &, const std::string &, SurfaceMode, bool, bool,
        const std::vector<std::string> &, const VkSpecializationInfo *, const VkSpecializationInfo *,
        const VkSpecializationInfo *, const VkSpecializationInfo *, const VkSpecializationInfo *,
        uint64_t &, std::string &)>;
    using LegacyGamePipelineRequest =
        std::function<bool(const std::string &, const std::string &, SurfaceMode, bool, bool, std::string &)>;
    void set_game_pipeline_request(GamePipelineRequest request)
    {
        game_pipeline_request_ = std::move(request);
    }
    void set_game_pipeline_request(LegacyGamePipelineRequest request)
    {
        game_pipeline_request_ = [request = std::move(request)](const std::string &vertex,
            const std::string &fragment, SurfaceMode mode, bool hud, bool skinned,
            const std::vector<std::string> &defines, const VkSpecializationInfo *vertex_specialization,
            const VkSpecializationInfo *hull_specialization, const VkSpecializationInfo *domain_specialization,
            const VkSpecializationInfo *geometry_specialization, const VkSpecializationInfo *pixel_specialization,
            uint64_t &variant_hash, std::string &error) {
            variant_hash = 0;
            if ((vertex_specialization && vertex_specialization->mapEntryCount) ||
                (hull_specialization && hull_specialization->mapEntryCount) ||
                (domain_specialization && domain_specialization->mapEntryCount) ||
                (geometry_specialization && geometry_specialization->mapEntryCount) ||
                (pixel_specialization && pixel_specialization->mapEntryCount))
            {
                error = "specialized game shaders require a specialization-aware pipeline loader";
                return false;
            }
            if (!defines.empty())
            {
                error = "generated shader defines require a define-aware game pipeline loader";
                return false;
            }
            return request(vertex, fragment, mode, hud, skinned, error);
        };
    }
    bool request_game_pipeline(const std::string &vertex_name, const std::string &fragment_name, SurfaceMode mode,
                               bool hud, bool skinned, std::string &error,
                               const std::vector<std::string> &defines = {}, uint64_t *variant_hash = nullptr,
                               const VkSpecializationInfo *vertex_specialization = nullptr,
                               const VkSpecializationInfo *hull_specialization = nullptr,
                               const VkSpecializationInfo *domain_specialization = nullptr,
                               const VkSpecializationInfo *geometry_specialization = nullptr,
                               const VkSpecializationInfo *pixel_specialization = nullptr) const
    {
        uint64_t local_variant_hash{};
        uint64_t &resolved_variant_hash = variant_hash ? *variant_hash : local_variant_hash;
        resolved_variant_hash = 0;
        if (game_pipeline_request_)
            return game_pipeline_request_(vertex_name, fragment_name, mode, hud, skinned,
                defines, vertex_specialization, hull_specialization, domain_specialization,
                geometry_specialization, pixel_specialization, resolved_variant_hash, error);
        if ((vertex_specialization && vertex_specialization->mapEntryCount) ||
            (hull_specialization && hull_specialization->mapEntryCount) ||
            (domain_specialization && domain_specialization->mapEntryCount) ||
            (geometry_specialization && geometry_specialization->mapEntryCount) ||
            (pixel_specialization && pixel_specialization->mapEntryCount))
        {
            error = "specialized game shaders require a configured game shader pipeline loader";
            return false;
        }
        if (!defines.empty())
        {
            error = "generated shader defines require a configured game shader pipeline loader";
            return false;
        }
        return require_game_pipeline(vertex_name, fragment_name, mode, hud, skinned,
            error, resolved_variant_hash);
    }
    bool require_game_pipeline(const std::string &vertex_name, const std::string &fragment_name, SurfaceMode mode,
                               bool hud, bool skinned, std::string &error, uint64_t variant_hash = 0) const
    {
        return require_game_pipeline(vertex_name.c_str(), fragment_name.c_str(), mode, hud, skinned, error,
            variant_hash);
    }
    bool require_game_pipeline(const char *vertex_name, const char *fragment_name, SurfaceMode mode, bool hud,
                               bool skinned, std::string &error, uint64_t variant_hash = 0) const;
    void begin_game_pipeline_reload();
    void commit_game_pipeline_reload();
    void abort_game_pipeline_reload();
    bool storage_descriptor(VkBuffer buffer, VkDeviceSize bytes, VkDescriptorSet &result, std::string &error);
    void release_storage_descriptor(VkDescriptorSet &set);
    bool record_skinned(const FrameRecordingContext &frame, VkBuffer vertices, VkBuffer indices, uint32_t index_count,
                        const float (&mvp)[16], VkDescriptorSet material_set, VkDescriptorSet pose_set,
                        uint32_t object_pose_index,
                        SurfaceMode mode, bool hud, uint32_t first_index, const char *vertex_name,
                        const char *fragment_name, float alpha_ref = 128.f / 255.f, const float *normal_rows = nullptr,
                        float detail_scale = 1.f, const float *environment_camera = nullptr,
                        const TextureMatrixSet *matrices = nullptr, uint64_t variant_hash = 0) const;
    void replace_material_view(VkImageView previous, VkImageView next);
    void update_material(VkDescriptorSet set, VkImageView view, VkSampler sampler);
    void update_lightmapped_material(VkDescriptorSet set, VkImageView albedo, VkImageView lightmap, VkSampler sampler,
                                     VkSampler lightmap_sampler = VK_NULL_HANDLE);
    void update_surface_material(VkDescriptorSet set,
        const std::array<VkImageView, SurfaceMaterialTextureCount>& views, VkSampler sampler,
        VkSampler lightmap_sampler, VkSampler extra_sampler);
    bool gbuffer(VkImageView albedo, VkImageView normal, VkImageView depth, VkImageView surface, VkSampler sampler,
                 VkDescriptorSet &set, std::string &error);
    bool gbuffer_multisampled(VkImageView albedo, VkImageView normal, VkImageView depth, VkImageView surface,
                              VkImageView resolved_depth, VkImageView resolved_normal, VkSampler sampler,
                              VkDescriptorSet &set, std::string &error);
    void pair_gbuffer_sets(VkDescriptorSet resolved_set, VkDescriptorSet multisampled_set);
    void bind_sun_shadow(VkDescriptorSet set, VkImageView view, VkSampler sampler, VkBuffer uniform);
    void bind_rain_shadow(VkDescriptorSet set, VkImageView view, VkSampler sampler);
    void bind_ray_visibility(VkDescriptorSet set, VkImageView view, VkSampler sampler);
    void bind_indirect_light(VkDescriptorSet set, VkImageView view, VkSampler sampler);
    void track_uploads(std::vector<PendingTextureUpload>* uploads) { uploads_ = uploads; }
    void require_material(VkDescriptorSet material, bool bindless = false) const;
    void set_frame_ready(std::function<void(uint32_t)> callback)
    {
        frame_ready_ = std::move(callback);
    }
    void notify_frame_ready(uint32_t slot, uint32_t image) const
    {
        if (image < draw_images_.size())
            draw_images_[image].used = 0;
        if (frame_ready_)
            frame_ready_(slot);
    }
    bool local_light_set(VkImageView shadow_array, VkImageView static_shadow_array, VkSampler sampler, VkBuffer uniform, VkDeviceSize offset,
                         VkDeviceSize range, VkDescriptorSet &set, std::string &error,
                         VkImageView projection = VK_NULL_HANDLE);
    void update_light_projection(VkDescriptorSet set, VkImageView projection, VkSampler sampler);
    bool water_set(uint32_t image_index, VkImageView refraction, VkImageView distortion_field, VkImageView depth,
                             VkSampler sampler, VkSampler depth_sampler, VkBuffer scene_uniform, std::string &error);
    void release_water_sets();
    bool weather_set(VkImageView sky_a, VkImageView sky_b, VkImageView clouds_a, VkImageView clouds_b,
                     VkImageView environment_a, VkImageView environment_b, VkSampler sampler, VkDescriptorSet &set,
                     const std::array<ShaderImageShape, 6>& image_shapes, std::string &error);
    void release_gbuffer(VkDescriptorSet &set);
    bool forward_set(uint32_t image, VkBuffer buffer, std::string &error);
    void set_forward_weather(VkDescriptorSet set)
    {
        forward_weather_ = set;
    }
    void set_model_hemi_negative(const float *faces)
    {
        for (unsigned i = 0; i < 3; ++i)
            model_hemi_negative_[i] = faces ? faces[i] : 0.f;
    }
    void release_forward_sets();
    VkDescriptorSetLayout gbuffer_layout() const
    {
        return gbuffer_layout_;
    }
    const DrawUniformBinding* draw_uniforms() const { return vk_.buffered_draws ? &draw_binding_ : nullptr; }
    void configure_draw_uniforms(const VkPhysicalDeviceMemoryProperties& memory, const BufferResourceDispatch& buffers);
    uint32_t shared_material_descriptors() const
    {
        uint32_t count = 0;
        for (auto n : base_material_counts_)
            count += n;
        return count;
    }
    bool compact_materials() const { return base_material_counts_.back() == 0; }
    inline static constexpr uint32_t ParticleGbufferBindings[]{0, 2, 7, 8, 9, 10, 15, 16, 17, 18, 19, 36};
    bool prepare_particle_gbuffer();
    VkDescriptorSetLayout particle_gbuffer_layout() const { return particle_gbuffer_.material_layout; }
    VkDescriptorSet particle_gbuffer_set(VkDescriptorSet material) const;
    const ScenePassDispatch& scene_dispatch() const { return vk_; }
    VkDescriptorSetLayout material_layout() const { return material_layout_; }
    void set_particle_projection(float scale, float offset) { particle_projection_ = {scale, offset}; }
    const std::array<float, 2>& particle_projection() const { return particle_projection_; }
    VkDescriptorSetLayout water_scene_layout() const { return water_set_layout_; }
    VkDescriptorSet water_scene_set(uint32_t image) const
    { return image < water_sets_.size() ? water_sets_[image] : VK_NULL_HANDLE; }
    SurfaceParameters material_surface(VkDescriptorSet material) const
    {
        const auto found = surface_parameters_.find(material);
        return found == surface_parameters_.end() ? SurfaceParameters{} : found->second;
    }
    // One read-only storage buffer shared by skinning and indexed level materials.
    VkDescriptorSetLayout storage_layout() const { return storage_layout_; }
    void account_light_grid_draw() const
    {
        ++draw_calls_;
        ++triangles_;
    }
    void rebind_compatible_render_passes(VkRenderPass geometry_pass, VkRenderPass light_pass,
                                         VkRenderPass shadow_pass = VK_NULL_HANDLE,
                                         VkRenderPass local_shadow_pass = VK_NULL_HANDLE,
                                         VkRenderPass overlay_pass = VK_NULL_HANDLE,
                                         VkRenderPass rain_shadow_pass = VK_NULL_HANDLE)
    {
        geometry_pass_ = geometry_pass;
        light_pass_ = light_pass;
        overlay_pass_ = overlay_pass;
        if (shadow_pass)
            shadow_pass_ = shadow_pass;
        if (local_shadow_pass)
            local_shadow_pass_ = local_shadow_pass;
        if (rain_shadow_pass)
            rain_shadow_pass_ = rain_shadow_pass;
    }
    bool prepare_hud_shadow(VkRenderPass depth_pass, VkSampler sampler, const std::vector<VkImageView>& views,
        VkShaderModule rigid, VkShaderModule skin, VkShaderModule fragment, std::string& error);
    void release_hud_shadow();
    void set_hud_receiver(const float* matrix) { hud_receiver_ = matrix; }
    void shade_hud_receiver(const FrameRecordingContext& frame, VkBuffer vertices, VkBuffer indices,
        uint32_t count, uint32_t first, const float* mvp, VkDescriptorSet pose) const;
    void set_rain_shadow_pass(VkRenderPass pass) { rain_shadow_pass_ = pass; }
    void set_local_shadow_graph_pass(VkRenderPass pass, VkRenderPass cache_pass = VK_NULL_HANDLE)
    {
        local_shadow_graph_pass_ = pass;
        local_shadow_cache_pass_ = cache_pass;
    }
    // Caller guarantees compatibility with the depth-only shadow render pass
    // (same depth format and sample count) and clears this before destroying it.
    void set_vsm_shadow_pass(VkRenderPass pass, VkRenderPass dynamic_pass = VK_NULL_HANDLE)
    { vsm_shadow_pass_ = pass; vsm_dynamic_shadow_pass_ = dynamic_pass; }
    void set_tree_wind(const TreeWindParameters& wind)
    {
        tree_wind_ = wind;
        tree_wind_amplitude_ = std::hypot(wind.direction[0], wind.direction[1]);
    }
    void set_detail_wind(const DetailWindParameters& wind)
    {
        detail_wind_ = wind;
        detail_wind_amplitude_ = wind.amplitude();
    }
    float detail_wind_amplitude() const { return detail_wind_amplitude_; }
    float tree_wind_amplitude() const { return tree_wind_amplitude_; }
    bool record_geometry(const FrameRecordingContext &frame, VkBuffer vertices, IndexBufferBinding indices, uint32_t index_count,
                         const float (&mvp)[16], VkDescriptorSet material_set, SurfaceMode mode = SurfaceMode::Opaque,
                         uint32_t first_index = 0, const char *vertex_name = nullptr,
                         const char *fragment_name = nullptr, float alpha_ref = 128.f / 255.f,
                         const float *normal_rows = nullptr, float terrain_scale = 1.f,
                         const float *environment_camera = nullptr, const float *environment_factor = nullptr,
                         int32_t vertex_base = 0, const TextureMatrixSet *matrices = nullptr,
                         VkBuffer instances = VK_NULL_HANDLE, uint32_t instance_count = 1,
                         VkBuffer indirect_commands = VK_NULL_HANDLE, VkDeviceSize indirect_offset = 0,
                         uint32_t indirect_draw_count = 0, uint64_t variant_hash = 0,
                         GeometryPipelineRef* pipeline_ref = nullptr,
                         VkDeviceSize compact_offset = VK_WHOLE_SIZE) const;
    bool record_sun_shadow(const FrameRecordingContext &frame, VkBuffer vertices, IndexBufferBinding indices,
                           uint32_t index_count, const float (&mvp)[16], VkDescriptorSet material, bool alpha_test,
                           uint32_t first_index = 0, float alpha_ref = 128.f / 255.f, int32_t vertex_base = 0,
                           VkDescriptorSet pose = VK_NULL_HANDLE, bool tree_wave = false,
                           const TextureMatrixSet* matrices = nullptr,
                           VkBuffer indirect_commands = VK_NULL_HANDLE, VkDeviceSize indirect_offset = 0,
                           uint32_t indirect_draw_count = 0, uint32_t indirect_triangles = 0,
                           VkBuffer detail_instances = VK_NULL_HANDLE, uint32_t instance_count = 1,
                           uint32_t first_instance = 0) const;
    uint32_t cluster_count_limit() const;
    bool supports_multi_draw_indirect() const { return vk_.multi_draw_indirect; }
    bool is_rain_shadow_pass(VkRenderPass render_pass) const { return render_pass && render_pass == rain_shadow_pass_; }
    bool is_sun_shadow_pass(VkRenderPass render_pass) const { return render_pass && render_pass == shadow_pass_; }
    nvrhi::IDevice* scene_device() const { return vk_.scene_device; }
    VkPipelineCache pipeline_cache() const { return vk_.pipeline_cache; }
    bool create_visibility_gbuffer_pipeline(VkRenderPass render_pass, VkPipelineLayout layout,
        VkShaderModule vertex, VkShaderModule fragment, VkPipeline& pipeline, std::string& error) const;
    void draw_visibility_gbuffer(const FrameRecordingContext& frame, VkPipeline pipeline,
        VkPipelineLayout layout, FrameBinding sources) const;
    bool record_hud(const FrameRecordingContext &frame, VkBuffer vertices, IndexBufferBinding indices, uint32_t index_count,
                    const float (&mvp)[16], VkDescriptorSet material_set, uint32_t first_index = 0,
                    const char *vertex_name = nullptr, const char *fragment_name = nullptr, float alpha_ref = 0.f,
                    const float *normal_rows = nullptr, int32_t vertex_base = 0,
                    const TextureMatrixSet *matrices = nullptr, uint64_t variant_hash = 0) const;
    bool record_transparent(const FrameRecordingContext &frame, VkBuffer vertices, IndexBufferBinding indices,
                            uint32_t index_count, const float (&mvp)[16], VkDescriptorSet material_set,
                            uint32_t first_index = 0, const char *vertex_name = nullptr,
                            const char *fragment_name = nullptr, const char **failure = nullptr, float alpha_ref = 0.f,
                            const float *normal_rows = nullptr, float detail_scale = 1.f, int32_t vertex_base = 0,
                            const TextureMatrixSet *matrices = nullptr, uint64_t variant_hash = 0,
                            VkBuffer instances = VK_NULL_HANDLE, VkDeviceSize instance_offset = 0,
                            GeometryPipelineRef* pipeline_ref = nullptr) const;
    struct InputLightingResources
    {
        std::array<VkImageView, 4> views{};
        VkDescriptorBufferInfo uniform{};
        VkDescriptorImageInfo rain{};
    };
    // Called at scene setup or GPU-idle rebuild. The views and shadow resources
    // must remain valid for the lifetime of the corresponding framebuffers.
    bool prepare_input_lighting(VkRenderPass pass, PFN_vkCmdNextSubpass next, VkShaderModule vertex,
        VkShaderModule plain, VkShaderModule weather, const std::vector<InputLightingResources>& frames,
        std::string& error);
    bool prepare_input_geometry(VkShaderModule vertex, VkShaderModule opaque, VkShaderModule cutout,
        std::string& error);
    bool input_geometry_ready(VkRenderPass pass, uint32_t image) const;
    void release_input_lighting();
    bool input_lighting_ready(VkRenderPass pass, uint32_t image) const;
    bool record_input_lighting(const FrameRecordingContext& frame, const DeferredLight& light,
        VkDescriptorSet weather_set, const WeatherLighting* weather) const;
    bool initialize_forward_points(VkShaderModule vertex, VkShaderModule fragment, VkRenderPass color_pass,
        bool multisampled, std::string& error);
    bool enable_forward_points(bool enabled)
    {
        forward_points_.active = enabled && forward_points_.scene;
        return forward_points_.active;
    }
    bool record_lighting(const FrameRecordingContext &frame, VkDescriptorSet gbuffer_set, const DeferredLight &light,
                         VkDescriptorSet weather_set = VK_NULL_HANDLE, const WeatherLighting *weather = nullptr,
                         bool allow_sunless_variant = false) const;
    bool record_local_light(const FrameRecordingContext &frame, VkDescriptorSet gbuffer_set, VkDescriptorSet local_set,
                            const VkRect2D &scissor, const float* fog_plane = nullptr) const;
    bool volume_pipeline_ready() const { return volume_pipeline_ != VK_NULL_HANDLE; }
    bool initialize_volume_pipeline(VkShaderModule vertex, VkShaderModule fragment, std::string& error);
    bool record_volume(const FrameRecordingContext& frame, VkDescriptorSet gbuffer,
        const FogVolumeDraw& draw, const VkRect2D& scissor) const;
    bool initialize_rain_pipeline(VkShaderModule vertex, VkShaderModule fragment, std::string& error);
    bool record_rain(const FrameRecordingContext& frame, VkBuffer vertices, const float (&tint)[4], VkBuffer texcoords,
        IndexBufferBinding indices, uint32_t index_count, const float (&mvp)[16], VkDescriptorSet material,
        uint32_t first_index = 0, int32_t vertex_offset = 0, VkDeviceSize texcoord_offset = 0) const;
    bool initialize_distortion(VkShaderModule vertex, VkShaderModule fragment, VkShaderModule screen_vertex,
                               VkShaderModule composite, std::string &error);
    bool composite_distortion(const FrameRecordingContext &frame, bool preserve_scene) const;
    bool record_distortion(const FrameRecordingContext &frame, VkBuffer vertices, VkBuffer indices,
                           uint32_t index_count, const float (&mvp)[16], VkDescriptorSet material, bool field = false) const;
    bool record_water(const FrameRecordingContext &frame, VkBuffer vertices, IndexBufferBinding indices, uint32_t index_count,
                      const float (&mvp)[16], VkDescriptorSet material, uint32_t first_index, float time,
                      float opacity = .72f, int32_t vertex_base = 0) const;
    void destroy();
    void reset_draw_statistics()
    {
        draw_calls_ = triangles_ = 0;
        skinned_lod_saved_triangles_ = 0;
    }
    uint32_t opaque_split() const { return opaque_policy_.split(); }
    uint32_t draw_calls() const
    {
        return draw_calls_;
    }
    uint64_t skinned_lod_saved_triangles() const { return skinned_lod_saved_triangles_; }
    void count_skinned_lod_savings(uint32_t triangles) const { skinned_lod_saved_triangles_ += triangles; }
    uint32_t triangles() const
    {
        return triangles_;
    }

  private:
    bool try_level_bindless(const FrameRecordingContext& frame, VkBuffer vertices, IndexBufferBinding indices,
        uint32_t index_count, uint32_t first_index, int32_t vertex_base, const float (&mvp)[16],
        const char* vertex_name, const char* fragment_name, VkDescriptorSet material, float alpha_ref,
        float scale, const TextureMatrixSet* matrices, bool retry = true) const;
    LevelBindlessFrame* level_bindless_frame_{};
    // Texture sets are recreated per page with identical bindings. Their
    // handles can differ while the pipeline layout remains compatible.
    struct LevelPipelineKey
    {
        VkDescriptorSetLayout records{};
        uint32_t images{}, samplers{};
        bool buffered{};
        VkSampleCountFlagBits samples{};
        VkShaderModule vertex{};
        uint32_t locations{};
        std::array<VkShaderModule, 16> fragments{};
        VkShaderModule wind_vertex{};
        uint32_t wind_locations{};
        bool depth_only{};
    };
    LevelPipelineKey level_pipeline_key_{};
    VkPipelineLayout level_bindless_layout_{};
    std::array<VkPipeline, 16> level_bindless_pipelines_{};
    std::array<VkPipeline, 16> level_wind_pipelines_{};
    struct PackedLevel
    {
        VkPipelineLayout layout{};
        VkDescriptorSetLayout lighting_layout{};
        std::array<VkDescriptorSet, FrameContext::FramesInFlight> lighting{};
        std::array<VkPipeline, 16> rigid{}, wind{};
        bool attempted{};
    } direct_level_;
    uint64_t level_material_change_{};
    std::unordered_map<VkDescriptorSet, uint64_t> level_material_revisions_;
    std::function<void(uint32_t)> frame_ready_;
    mutable GeometryCommandCache command_cache_;
    void push_texture_matrices(const FrameRecordingContext &frame, VkPipelineLayout layout,
                               const TextureMatrixSet *matrices, const float *normal_rows = nullptr,
                               bool tree_wave = false, bool detail_wave = false) const;
    TreeWindParameters tree_wind_{};
    DetailWindParameters detail_wind_{};
    float tree_wind_amplitude_{}, detail_wind_amplitude_{};
    struct GamePipeline
    {
        struct MaterialImageRequirement
        {
            size_t binding;
            ShaderImageShape shape;
        };

        VkPipeline handle{}, input_handle{}, direct_handle{};
        VkPipelineLayout layout{};
        VkDescriptorSetLayout material_layout{};
        SurfaceMode mode{};
        bool hud{}, skinned{};
        bool instanced{}, tree_wind{}, geometry_environment{}, skinned_environment{}, forward_alpha_ref{};
        bool particle_depth{}, direct_transparent{};
        std::string hull_name, domain_name, geometry_name;
        uint64_t specialization_hash{}, shader_fingerprint{}, shader_variant_hash{};
        std::vector<MaterialImageRequirement> material_images;
        bool material_image_layout_valid{true};
        std::array<uint32_t, SurfaceMaterialTextureCount> material_descriptor_counts{};
        std::array<ShaderImageShape, 6> weather_image_shapes{};
        std::array<uint32_t, 6> weather_descriptor_counts{};
        VkDescriptorSetLayout weather_layout{};
        bool omit_weather{}, level_table_compatible{};
    };
    GamePipeline particle_gbuffer_{};
    mutable ShaderPairCache<GamePipeline> pipeline_lookup_cache_;
    uint64_t pipeline_generation_{};
    uint64_t material_generation_{};
    void invalidate_game_pipeline_refs();
    const GamePipeline *game_pipeline(const char *vertex_name, const char *fragment_name,
        uint64_t variant_hash = 0) const;
    const GamePipeline* geometry_pipeline(const char* vertex_name, const char* fragment_name,
        uint64_t variant_hash, GeometryPipelineRef* pipeline_ref) const;
    VkDescriptorSet geometry_material(VkDescriptorSet material, const GamePipeline* pair,
        GeometryPipelineRef* pipeline_ref, const char** failure = nullptr) const;
    bool allocate_set(VkDescriptorSetLayout layout, VkDescriptorSet& set, std::string& error);
    bool allocate(VkDescriptorSetLayout layout, VkImageView first, VkImageView second, VkSampler sampler,
                  VkDescriptorSet &set, std::string &error);
    bool material_image_shapes_match(VkDescriptorSet set, const GamePipeline& pipeline) const;
    VkDescriptorSet material_descriptor_set(VkDescriptorSet set, const GamePipeline* pipeline) const;
    bool weather_image_shapes_match(VkDescriptorSet set,
        const std::array<ShaderImageShape, 6>& expected,
        const std::array<uint32_t, 6>& counts) const;
    VkDescriptorSet weather_descriptor_set(VkDescriptorSet set, const GamePipeline* pipeline) const;
    bool write_material_descriptor_set(VkDescriptorSet target,
        const std::array<uint32_t, SurfaceMaterialTextureCount>& counts,
        const std::array<VkDescriptorImageInfo, SurfaceMaterialTextureCount>& images) const;
    bool write_weather_descriptor_set(VkDescriptorSet target, const std::array<uint32_t, 6>& counts,
        const std::array<VkDescriptorImageInfo, 6>& images) const;
    void refresh_material_descriptor_sets(VkDescriptorSet set);
    void release_material_descriptor_sets(VkDescriptorSet set);
    void release_all_material_descriptor_sets();
    void destroy_game_pipeline(GamePipeline& pipeline);
    void push_surface(const FrameRecordingContext &frame, VkPipelineLayout layout, VkDescriptorSet material,
                      uint32_t offset = 80) const;
    VkDevice device_{};
    bool forward_only_{};
    bool light_panels_{};
    VkRenderPass geometry_pass_{}, light_pass_{}, shadow_pass_{}, local_shadow_pass_{},
        local_shadow_graph_pass_{}, local_shadow_cache_pass_{}, vsm_shadow_pass_{},
        vsm_dynamic_shadow_pass_{}, rain_shadow_pass_{}, overlay_pass_{};
    bool lighting_compatible(const FrameRecordingContext &frame) const
    {
        return frame.render_pass == light_pass_ || (overlay_pass_ && frame.render_pass == overlay_pass_);
    }
    struct ShadowPipelines
    {
        VkPipeline opaque{}, cutout{}, wind_opaque{}, wind_cutout{}, detail_cutout{}, skin_opaque{}, skin_cutout{};
    };
    ShadowPipelines shadow_pipelines_, auxiliary_shadow_pipelines_;
    struct HudShadowState
    {
        VkRenderPass depth_pass{};
        std::unique_ptr<FrameBindings> sets;
        VkPipelineLayout layout{};
        VkPipeline rigid{}, skin{};
    } hud_shadow_;
    const float* hud_receiver_{};
    VkPipeline geometry_{}, alpha_test_{}, transparent_{}, hud_{}, lighting_{}, weather_pipeline_{},
        sunless_weather_pipeline_{},
        local_light_pipeline_{}, water_pipeline_{}, water_environment_pipeline_{}, rain_pipeline_{}, volume_pipeline_{}, distortion_pipeline_{}, distortion_composite_{},
        multisampled_lighting_{}, multisampled_weather_pipeline_{}, multisampled_local_light_pipeline_{};
    struct ColorLightingPipelines
    {
        VkPipeline combine{}, weather{}, sunless_weather{}, local_light{};
    } color_lighting_;
    struct ForwardPoints
    {
        VkPipelineLayout layout{};
        VkPipeline scene{}, color{};
        bool active{}, multisampled{};
    } forward_points_;
    void release_forward_points();
    struct InputLighting
    {
        VkRenderPass pass{};
        PFN_vkCmdNextSubpass next{};
        std::unique_ptr<FrameBindings> sets;
        VkPipelineLayout layouts[2]{};
        VkPipeline pipelines[2]{};
        VkPipeline geometry[2]{};
        bool materials_ready{};
    } input_lighting_;
    std::unordered_set<VkDescriptorSet> multisampled_gbuffer_sets_;
    std::unordered_map<VkDescriptorSet, VkDescriptorSet> gbuffer_msaa_pairs_;
    std::unordered_map<std::string, GamePipeline> game_pipelines_;
    std::unordered_map<VkDescriptorSet, SurfaceParameters> surface_parameters_;
    std::unordered_map<std::string, GamePipeline> pending_game_pipelines_;
    bool reloading_game_pipelines_{};
    std::unordered_map<VkDescriptorSet,
        std::array<ShaderImageShape, SurfaceMaterialTextureCount>> material_image_shapes_;
    std::unordered_map<VkDescriptorSet,
        std::array<VkDescriptorImageInfo, SurfaceMaterialTextureCount>> material_image_descriptors_;
    struct MaterialDescriptorVariant
    {
        VkDescriptorSet set{};
        std::array<uint32_t, SurfaceMaterialTextureCount> counts{};
    };
    mutable std::unordered_map<VkDescriptorSet,
        std::unordered_map<VkDescriptorSetLayout, MaterialDescriptorVariant>> material_descriptor_variants_;
    std::unordered_map<VkDescriptorSet, std::array<VkDescriptorImageInfo, 6>> weather_image_descriptors_;
    std::unordered_map<VkDescriptorSet, std::array<ShaderImageShape, 6>> weather_image_shapes_;
    mutable std::unordered_map<VkDescriptorSet,
        std::unordered_map<VkDescriptorSetLayout, VkDescriptorSet>> weather_descriptor_variants_;
    VkPipelineLayout geometry_layout_{}, skinned_layout_{}, light_layout_{}, weather_layout_{}, local_light_layout_{},
        forward_volume_layout_{},
        water_layout_{};
    std::array<uint32_t, SurfaceMaterialTextureCount> base_material_counts_{};
    VkDescriptorSetLayout material_layout_{}, storage_layout_{}, gbuffer_layout_{}, weather_set_layout_{},
        direct_set_layout_{}, local_set_layout_{}, water_set_layout_{}, forward_layout_{};
    std::vector<VkDescriptorSet> water_sets_;
    std::vector<VkDescriptorSet> forward_sets_;
    struct DrawPage { BufferResource buffer; VkDescriptorSet set{}; };
    struct DrawImage
    {
        VkBuffer lights{};
        std::vector<DrawPage> pages;
        size_t used{};
    };
    static constexpr size_t DrawStride = 256; // Multiple of every legal minUniformBufferOffsetAlignment.
    static constexpr size_t DrawsPerPage = 2048;
    DrawUniformBinding draw_binding_;
    VkPhysicalDeviceMemoryProperties draw_memory_{};
    BufferResourceDispatch draw_buffers_{};
    mutable std::vector<DrawImage> draw_images_;
    bool add_draw_page(DrawImage& image, std::string& error);
    std::array<float, 2> particle_projection_{};
    VkDescriptorSet forward_weather_{};
    std::array<VkDescriptorSet, FrameContext::FramesInFlight> direct_weather_{};
    struct DirectResources
    {
        VkDescriptorBufferInfo extra{}, shadows{};
        VkDescriptorImageInfo static_atlas{}, projection{}, visibility{}, indirect{};
    };
    std::array<DirectResources, FrameContext::FramesInFlight> direct_resources_{};
    VkDescriptorSet direct_environment_{};
    float model_hemi_negative_[3]{};
    VkDescriptorPool pool_{};
    bool has_descriptor_pool() const { return vk_.deferred_pipelines || pool_; }
    bool try_allocate_set(VkDescriptorSetLayout layout, VkDescriptorSet& set) const;
    mutable MaterialDescriptorPools material_pools_;
    bool allocate_material_set(VkDescriptorSetLayout layout,
        const std::array<uint32_t, SurfaceMaterialTextureCount>& counts, VkDescriptorSet& set) const;
    void free_set(VkDescriptorSet set) const;
    ScenePassDispatch vk_{};
    std::vector<PendingTextureUpload>* uploads_{};
    VkShaderStageFlags game_stage_flags_{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT};
    GamePipelineRequest game_pipeline_request_;
    OpaquePolicy opaque_policy_{};
    mutable uint32_t draw_calls_{}, triangles_{};
    mutable uint64_t skinned_lod_saved_triangles_{};
};
} // namespace xray::render::vulkan
