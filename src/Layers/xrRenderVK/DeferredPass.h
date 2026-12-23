#pragma once
#include "GameDrawConstants.hpp"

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
#include "xrCommon/xr_vector.h"
#include "xrCommon/xr_unordered_map.h"
#include "xrCommon/xr_unordered_set.h"
#include "xrCommon/xr_smart_pointers.h"
#include "xrCommon/xr_string.h"
#include <string_view>
#include <optional>
#include <functional>
#include <array>
#include <cmath>

namespace xray::render::vulkan
{
struct TextureMatrixSet;
class BindlessTextureTable;

using ForwardSpecializations = std::array<VkPipeline, static_cast<size_t>(ForwardReceiverMode::Full)>;

struct TreeWindParameters
{
    float wave[4]{}, direction[2]{};
};

struct DeferredLight
{
    float direction_ambient[4];
    float color[4];
    float grade[4]{ 1.f, 1.f, 1.f, 0.f }; // gamma, brightness, contrast, hemisphere intensity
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
    float cloud_params{}, shaft_intensity{};
    uint32_t shaft_samples{};
    float sky_color[4]{};
    float clouds_color[4]{};
};

static_assert(sizeof(WeatherLighting) == 128);

struct DeferredEnvironment
{
    float sun_direction[3]{ 0.f, -1.f, 0.f };
    float sun_color[3]{ 1.f, 1.f, 1.f };
    float ambient_color[3]{};
    float hemi_color[3]{};
    float fog_color[3]{};
    float fog_near{};
    float fog_far{ 500.f };
};

// Per-draw surface contract. The fragment push constants occupy bytes 80..111;
// vertex normal rows use the same offsets in the independent vertex stage.
struct SurfaceParameters
{
    // external_normal packs the surface map flags below.
    float bump_mode{}, detail_normal{}, external_normal{}, material{ 1.f };
    float material_weight{}, bump_height{ .05f }, emissive{}, terrain_bump{};
};

inline constexpr uint32_t SURFACE_MAP_EXTERNAL_NORMAL = 1u << 0;
inline constexpr uint32_t SURFACE_MAP_PACKED_PBR = 1u << 1;
inline constexpr uint32_t SURFACE_MAP_METALLIC = 1u << 2;
inline constexpr uint32_t SURFACE_MAP_ROUGHNESS = 1u << 3;
inline constexpr uint32_t SURFACE_MAP_AO = 1u << 4;
inline constexpr uint32_t SURFACE_MAP_PARALLAX = 1u << 5;
inline constexpr uint32_t SURFACE_MAP_STEEP_PARALLAX = 1u << 6;
inline constexpr uint32_t SURFACE_MAP_PBR_MASK = SURFACE_MAP_PACKED_PBR | SURFACE_MAP_METALLIC | SURFACE_MAP_ROUGHNESS | SURFACE_MAP_AO;
inline constexpr uint32_t SURFACE_MATERIAL_BASE_TEXTURE_COUNT = 7;
inline constexpr uint32_t SURFACE_MATERIAL_TEXTURE_COUNT = 41;
inline constexpr uint32_t SURFACE_MATERIAL_EXTRA_TEXTURE_COUNT = SURFACE_MATERIAL_TEXTURE_COUNT - SURFACE_MATERIAL_BASE_TEXTURE_COUNT;

enum class GeometryPhase
{
    OpaqueAndAlphaTest,
    SecondaryOpaque,
    Transparent,
    Hud,
    Distortion
};

DeferredLight make_environment_deferred_light(const DeferredEnvironment& environment);

struct GBufferInput;
// Framebuffer attachment order: albedo, normal, surface, depth, optional lighting output. Color images must
// support color attachment and sampling; depth must support attachment and
// sampling because the render pass preserves it in a read-only layout.
bool create_gbuffer_render_pass(VkDevice device, VkFormat albedo_format, VkFormat normal_format, VkFormat surface_format, VkFormat depth_format,
    const FrameDispatch& vk, VkRenderPass& result, xr_string& error, VkAttachmentLoadOp load_op = VK_ATTACHMENT_LOAD_OP_CLEAR,
    const GBufferInput* input = nullptr, bool depth_only = false);

// Attachment order: multisampled albedo, normal, surface, depth followed by
// single-sample resolved albedo, normal, surface and depth. The caller checks
// image-format sample counts and depth/stencil resolve modes on the device.
bool create_msaa_gbuffer_render_pass(VkDevice device, VkFormat albedo_format, VkFormat normal_format, VkFormat surface_format, VkFormat depth_format,
    VkSampleCountFlagBits samples, VkResolveModeFlagBits depth_resolve, VkResolveModeFlagBits stencil_resolve, PFN_vkCreateRenderPass2 create_render_pass,
    VkRenderPass& result, xr_string& error, const rhi_commands::Targets& owners = {}, bool depth_only = false);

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
        pcstr original;
        pcstr bindless;
        bool alpha_test;
    };

    static const std::array<LevelBindlessVariant, 16> LEVEL_BINDLESS_VARIANTS;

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
        xr_vector<Record> records;
    };

    using LevelBindlessSlots = xr_unordered_map<VkDescriptorSet, LevelBindlessSlot>;
    enum class LevelBindlessRecordUse : uint8_t
    {
        Unused,
        Retained,
        Dirty
    };

    struct LevelBindlessFrame
    {
        BindlessTextureTable* textures{};
        VkDescriptorSet records{};
        LevelBindlessMaterial* cpu_records{};
        void* gpu_records{};
        xr_vector<LevelBindlessMaterial>* uploaded_records{};
        LevelBindlessSlots* texture_slots{};
        uint32_t capacity{}, count{};
        uint32_t unsupported_vertex{}, missing_material{};
        uint32_t table_binds{};
        VkDescriptorSet lighting{};
        uint32_t uploaded_bytes{};
        LevelBindlessRecordUse* record_use{};
        bool rebuilt_texture_table{};
        bool profile{};
        double material_ms{}, state_ms{}, draw_ms{};
        double auxiliary_ms{}, push_ms{};
        GeometryCommandCache::BindingTimings bindings;
        uint32_t page{}, completed_draws{};
        bool allocation_failed{};
        std::function<bool(LevelBindlessFrame&)> next_page;
        void upload_page();
        bool advance_page();
        std::optional<uint32_t> store_record(LevelBindlessSlot& material, const LevelBindlessMaterial& record, const TextureMatrixSet* matrices, float alpha,
            float scale);
    };

    class LevelBindlessScope
    {
    public:
        LevelBindlessScope(DeferredPass& pass, LevelBindlessFrame* frame) : m_pass(pass)
        {
            m_pass.m_level_bindless_frame = frame;
        }

        ~LevelBindlessScope()
        {
            finish();
        }

        void finish();
        LevelBindlessScope(const LevelBindlessScope&) = delete;
        LevelBindlessScope& operator=(const LevelBindlessScope&) = delete;

    private:
        DeferredPass& m_pass;
    };

    struct LevelVertices
    {
        std::array<VkShaderModule, 16> rigid, wind;
    };

    struct LevelVariants
    {
        std::array<bool, LEVEL_BINDLESS_VARIANTS.size()> rigid{}, wind{};
    };

    LevelVariants missing_direct_variants() const;

    bool initialize_level_bindless(VkDescriptorSetLayout textures, VkDescriptorSetLayout records, VkShaderModule vertex,
        const std::array<VkShaderModule, 16>& fragments, xr_string& error, uint32_t vertex_locations, uint32_t images, uint32_t samplers,
        VkShaderModule wind_vertex = VK_NULL_HANDLE, uint32_t wind_locations = 0, bool depth_only = false, const LevelVertices& linked = LevelVertices{});
    bool level_bindless_ready(VkDescriptorSetLayout records, uint32_t images, uint32_t samplers, bool depth_only = false) const;
    bool prepare_direct_weather(const FrameRecordingContext& frame, VkImageView rain, VkSampler sampler, VkDescriptorImageInfo sun, VkDescriptorImageInfo depth,
        VkDescriptorBufferInfo extra, VkDescriptorImageInfo dynamic_atlas, VkDescriptorImageInfo static_atlas, VkDescriptorBufferInfo shadows,
        VkDescriptorImageInfo projection, VkDescriptorImageInfo visibility, VkDescriptorImageInfo indirect, ForwardReceiverMode receiver_mode);
    VkDescriptorSet direct_level_lighting(const FrameRecordingContext& frame, VkBuffer lights);

    bool needs_direct_level() const
    {
        return m_level_pipeline_key.depth_only && !m_direct_level.layout;
    }

    bool initialize_direct_level(VkDescriptorSetLayout textures, const std::array<VkShaderModule, 16>& fragments, xr_string& error,
        const LevelVariants& variants, const LevelVertices& linked = LevelVertices{});
    void release_level_bindless();

    uint64_t level_material_change() const
    {
        return m_level_material_change;
    }

    bool level_bindless_slots_changed(const LevelBindlessSlots& slots) const;

    // Keep one reference per immutable shader pair and variant. A reload
    // invalidates all references to the previous pipeline registry.
    class GeometryPipelineRef
    {
        friend class DeferredPass;
        uint64_t m_generation{};
        const GamePipeline* m_pipeline{};
        uint64_t m_material_generation{};
        VkDescriptorSet m_material{}, m_draw_material{};
    };

    const float* model_hemi_negative() const
    {
        return m_model_hemi_negative;
    }

    ~DeferredPass()
    {
        destroy();
    }

    DeferredPass(const DeferredPass&) = delete;
    DeferredPass& operator=(const DeferredPass&) = delete;
    DeferredPass() = default;

    GeometryCommandCache::Batch geometry_batch() const
    {
        return GeometryCommandCache::Batch(m_command_cache);
    }

    GeometryCommandCache::Batch geometry_batch(GeometryCommandCache::IndirectBuffer indirect) const
    {
        return GeometryCommandCache::Batch(m_command_cache, indirect);
    }

    void invalidate_geometry_cache() const
    {
        m_command_cache.invalidate();
    }

    bool initialize(VkDevice device, VkRenderPass geometry_pass, VkRenderPass light_pass, VkShaderModule geometry_vertex, VkShaderModule geometry_fragment,
        VkShaderModule alpha_test_fragment, VkShaderModule transparent_fragment, VkShaderModule light_vertex, VkShaderModule light_fragment,
        VkShaderModule weather_fragment, const ScenePassDispatch& dispatch, xr_string& error, VkRenderPass shadow_pass = VK_NULL_HANDLE,
        VkShaderModule shadow_vertex = VK_NULL_HANDLE, VkShaderModule shadow_opaque = VK_NULL_HANDLE, VkShaderModule shadow_cutout = VK_NULL_HANDLE,
        VkRenderPass local_shadow_pass = VK_NULL_HANDLE, VkShaderModule local_light_fragment = VK_NULL_HANDLE, VkShaderModule water_fragment = VK_NULL_HANDLE,
        VkShaderModule shadow_skin = VK_NULL_HANDLE, VkShaderModule multisampled_light_fragment = VK_NULL_HANDLE,
        VkShaderModule multisampled_weather_fragment = VK_NULL_HANDLE, VkShaderModule multisampled_local_light_fragment = VK_NULL_HANDLE,
        VkRenderPass auxiliary_shadow_pass = VK_NULL_HANDLE, VkRenderPass color_lighting_pass = VK_NULL_HANDLE,
        VkShaderModule water_environment_fragment = VK_NULL_HANDLE, VkShaderModule shadow_detail = VK_NULL_HANDLE, VkShaderModule detail_cutout = VK_NULL_HANDLE);
    // Requires idle GPU and a rebuild of registered game shader pipelines when samples change.
    bool rebuild_scene_pipelines(VkRenderPass geometry_pass, VkRenderPass light_pass, VkSampleCountFlagBits samples, VkShaderModule geometry_vertex,
        VkShaderModule geometry_fragment, VkShaderModule alpha_test_fragment, VkShaderModule transparent_fragment, VkShaderModule light_vertex,
        VkShaderModule light_fragment, VkShaderModule weather_fragment, VkShaderModule local_light_fragment, VkShaderModule water_fragment,
        VkShaderModule multisampled_light_fragment, VkShaderModule multisampled_weather_fragment, VkShaderModule multisampled_local_light_fragment,
        xr_string& error, VkRenderPass color_lighting_pass = VK_NULL_HANDLE, VkShaderModule water_environment_fragment = VK_NULL_HANDLE);
    bool material(VkImageView albedo, VkSampler sampler, VkDescriptorSet& set, xr_string& error);
    bool lightmapped_material(VkImageView albedo, VkImageView lightmap, VkSampler sampler, VkDescriptorSet& set, xr_string& error,
        VkSampler lightmap_sampler = VK_NULL_HANDLE);
    bool terrain_material(const std::array<VkImageView, SURFACE_MATERIAL_BASE_TEXTURE_COUNT>& views, VkSampler sampler, VkDescriptorSet& set, xr_string& error,
        VkSampler lightmap_sampler = VK_NULL_HANDLE);
    bool surface_material(const std::array<VkImageView, SURFACE_MATERIAL_TEXTURE_COUNT>& views, VkSampler sampler, VkDescriptorSet& set, xr_string& error,
        VkSampler lightmap_sampler = VK_NULL_HANDLE);
    void set_material_image_shapes(VkDescriptorSet set, const std::array<ShaderImageShape, SURFACE_MATERIAL_TEXTURE_COUNT>& shapes);

    void set_surface_parameters(VkDescriptorSet set, const SurfaceParameters& parameters)
    {
        m_surface_parameters[set] = parameters;
    }

    VkDescriptorSetLayout forward_environment_layout() const
    {
        return m_direct_set_layout;
    }

    VkDescriptorSet forward_environment() const
    {
        return m_direct_environment;
    }

    void set_light_panels(bool enabled)
    {
        m_light_panels = m_forward_only && enabled;
    }

    bool forward_only() const
    {
        return m_forward_only;
    }

    bool direct_color_pass(const FrameRecordingContext& frame) const
    {
        return m_forward_only && lighting_compatible(frame);
    }

    void set_forward_only(bool enabled)
    {
        m_forward_only = enabled;
    }

    struct GamePipelineStages
    {
        VkShaderModule hull{}, domain{}, geometry{}, depth_fragment{}, depth_vertex{};
        xr_string hull_name, domain_name, geometry_name;
        uint64_t specialization_hash{}, shader_fingerprint{}, shader_variant_hash{};
        uint32_t vertex_locations{ UINT32_MAX };
        const VkSpecializationInfo *vertex_specialization{}, *hull_specialization{}, *domain_specialization{}, *geometry_specialization{},
            *fragment_specialization{};
        std::array<ShaderImageShape, SURFACE_MATERIAL_TEXTURE_COUNT> material_image_shapes{};
        std::array<uint32_t, SURFACE_MATERIAL_TEXTURE_COUNT> material_descriptor_counts = []
        {
            std::array<uint32_t, SURFACE_MATERIAL_TEXTURE_COUNT> counts{};
            counts.fill(1);
            return counts;
        }();
        std::array<ShaderImageShape, 6> weather_image_shapes{};
        std::array<uint32_t, 6> weather_descriptor_counts = []
        {
            std::array<uint32_t, 6> counts{};
            counts.fill(1);
            return counts;
        }();
        bool direct_transparent{};
    };

    // A named SVS/SPS pair from the game's precompiled Vulkan shader set.
    // Unknown names and incompatible pass state fail before a draw is recorded.
    bool create_game_pipeline(const xr_string& vertex_name, const xr_string& fragment_name, VkShaderModule vertex, VkShaderModule fragment,
        SurfaceMode mode, bool hud, xr_string& error, bool skinned = false);
    bool create_game_pipeline(const xr_string& vertex_name, const xr_string& fragment_name, VkShaderModule vertex, VkShaderModule fragment,
        SurfaceMode mode, bool hud, xr_string& error, bool skinned, const GamePipelineStages& stages);
    bool has_game_pipeline(const xr_string& vertex_name, const xr_string& fragment_name, uint64_t variant_hash = 0) const;
    using GamePipelineRequest =
        std::function<bool(const xr_string&, const xr_string&, SurfaceMode, bool, bool, const xr_vector<xr_string>&, const VkSpecializationInfo*,
            const VkSpecializationInfo*, const VkSpecializationInfo*, const VkSpecializationInfo*, const VkSpecializationInfo*, uint64_t&, xr_string&)>;
    using LegacyGamePipelineRequest = std::function<bool(const xr_string&, const xr_string&, SurfaceMode, bool, bool, xr_string&)>;

    void set_game_pipeline_request(GamePipelineRequest request)
    {
        m_game_pipeline_request = std::move(request);
    }

    void set_game_pipeline_request(LegacyGamePipelineRequest request)
    {
        m_game_pipeline_request = [request = std::move(request)](const xr_string& vertex, const xr_string& fragment, SurfaceMode mode, bool hud,
                                     bool skinned, const xr_vector<xr_string>& defines, const VkSpecializationInfo* vertex_specialization,
                                     const VkSpecializationInfo* hull_specialization, const VkSpecializationInfo* domain_specialization,
                                     const VkSpecializationInfo* geometry_specialization, const VkSpecializationInfo* pixel_specialization,
                                     uint64_t& variant_hash, xr_string& error)
        {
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

    bool request_game_pipeline(const xr_string& vertex_name, const xr_string& fragment_name, SurfaceMode mode, bool hud, bool skinned, xr_string& error,
        const xr_vector<xr_string>& defines = {}, uint64_t* variant_hash = nullptr, const VkSpecializationInfo* vertex_specialization = nullptr,
        const VkSpecializationInfo* hull_specialization = nullptr, const VkSpecializationInfo* domain_specialization = nullptr,
        const VkSpecializationInfo* geometry_specialization = nullptr, const VkSpecializationInfo* pixel_specialization = nullptr) const
    {
        uint64_t local_variant_hash{};
        uint64_t& resolved_variant_hash = variant_hash ? *variant_hash : local_variant_hash;
        resolved_variant_hash = 0;
        if (m_game_pipeline_request)
            return m_game_pipeline_request(vertex_name, fragment_name, mode, hud, skinned, defines, vertex_specialization, hull_specialization,
                domain_specialization, geometry_specialization, pixel_specialization, resolved_variant_hash, error);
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
        return require_game_pipeline(vertex_name, fragment_name, mode, hud, skinned, error, resolved_variant_hash);
    }

    bool require_game_pipeline(const xr_string& vertex_name, const xr_string& fragment_name, SurfaceMode mode, bool hud, bool skinned, xr_string& error,
        uint64_t variant_hash = 0) const
    {
        return require_game_pipeline(vertex_name.c_str(), fragment_name.c_str(), mode, hud, skinned, error, variant_hash);
    }

    bool require_game_pipeline(pcstr vertex_name, pcstr fragment_name, SurfaceMode mode, bool hud, bool skinned, xr_string& error,
        uint64_t variant_hash = 0) const;
    void begin_game_pipeline_reload();
    void commit_game_pipeline_reload();
    void abort_game_pipeline_reload();
    bool storage_descriptor(VkBuffer buffer, VkDeviceSize bytes, VkDescriptorSet& result, xr_string& error);
    void release_storage_descriptor(VkDescriptorSet& set);
    bool record_skinned(const FrameRecordingContext& frame, VkBuffer vertices, VkBuffer indices, uint32_t index_count, const float (&mvp)[16],
        VkDescriptorSet material_set, VkDescriptorSet pose_set, uint32_t object_pose_index, SurfaceMode mode, bool hud, uint32_t first_index, pcstr vertex_name,
        pcstr fragment_name, float alpha_ref = 128.f / 255.f, const float* normal_rows = nullptr, float detail_scale = 1.f,
        const float* environment_camera = nullptr, const TextureMatrixSet* matrices = nullptr, uint64_t variant_hash = 0) const;
    void replace_material_view(VkImageView previous, VkImageView next);
    void update_material(VkDescriptorSet set, VkImageView view, VkSampler sampler);
    void update_lightmapped_material(VkDescriptorSet set, VkImageView albedo, VkImageView lightmap, VkSampler sampler,
        VkSampler lightmap_sampler = VK_NULL_HANDLE);
    void update_surface_material(VkDescriptorSet set, const std::array<VkImageView, SURFACE_MATERIAL_TEXTURE_COUNT>& views, VkSampler sampler,
        VkSampler lightmap_sampler, VkSampler extra_sampler);
    bool gbuffer(VkImageView albedo, VkImageView normal, VkImageView depth, VkImageView surface, VkSampler sampler, VkDescriptorSet& set, xr_string& error);
    bool gbuffer_multisampled(VkImageView albedo, VkImageView normal, VkImageView depth, VkImageView surface, VkImageView resolved_depth,
        VkImageView resolved_normal, VkSampler sampler, VkDescriptorSet& set, xr_string& error);
    void pair_gbuffer_sets(VkDescriptorSet resolved_set, VkDescriptorSet multisampled_set);
    void bind_sun_shadow(VkDescriptorSet set, VkImageView view, VkSampler sampler, VkBuffer uniform);
    void bind_rain_shadow(VkDescriptorSet set, VkImageView view, VkSampler sampler);
    void bind_ray_visibility(VkDescriptorSet set, VkImageView view, VkSampler sampler);
    void bind_indirect_light(VkDescriptorSet set, VkImageView view, VkSampler sampler);

    void track_uploads(xr_vector<PendingTextureUpload>* uploads)
    {
        m_uploads = uploads;
    }

    void require_material(VkDescriptorSet material, bool bindless = false) const;

    void set_frame_ready(std::function<void(uint32_t)> callback)
    {
        m_frame_ready = std::move(callback);
    }

    void notify_frame_ready(uint32_t slot, uint32_t image) const
    {
        if (image < m_draw_images.size())
            m_draw_images[image].used = 0;
        if (m_frame_ready)
            m_frame_ready(slot);
    }

    bool local_light_set(VkImageView shadow_array, VkImageView static_shadow_array, VkSampler sampler, VkBuffer uniform, VkDeviceSize offset,
        VkDeviceSize range, VkDescriptorSet& set, xr_string& error, VkImageView projection = VK_NULL_HANDLE);
    void update_light_projection(VkDescriptorSet set, VkImageView projection, VkSampler sampler);
    bool water_set(uint32_t image_index, VkImageView refraction, VkImageView distortion_field, VkImageView depth, VkSampler sampler, VkSampler depth_sampler,
        VkBuffer scene_uniform, xr_string& error);
    void release_water_sets();
    bool weather_set(VkImageView sky_a, VkImageView sky_b, VkImageView clouds_a, VkImageView clouds_b, VkImageView environment_a, VkImageView environment_b,
        VkSampler sampler, VkDescriptorSet& set, const std::array<ShaderImageShape, 6>& image_shapes, xr_string& error);
    void release_gbuffer(VkDescriptorSet& set);
    bool forward_set(uint32_t image, VkBuffer buffer, xr_string& error);

    void set_forward_weather(VkDescriptorSet set)
    {
        m_forward_weather = set;
    }

    void set_model_hemi_negative(const float* faces)
    {
        for (unsigned i = 0; i < 3; ++i)
            m_model_hemi_negative[i] = faces ? faces[i] : 0.f;
    }

    void release_forward_sets();

    VkDescriptorSetLayout gbuffer_layout() const
    {
        return m_gbuffer_layout;
    }

    const DrawUniformBinding* draw_uniforms() const
    {
        return m_vk.buffered_draws ? &m_draw_binding : nullptr;
    }

    void configure_draw_uniforms(const VkPhysicalDeviceMemoryProperties& memory, const BufferResourceDispatch& buffers);

    uint32_t shared_material_descriptors() const
    {
        uint32_t count = 0;
        for (auto n : m_base_material_counts)
            count += n;
        return count;
    }

    bool compact_materials() const
    {
        return m_base_material_counts.back() == 0;
    }

    inline static constexpr uint32_t PARTICLE_GBUFFER_BINDINGS[]{ 0, 2, 7, 8, 9, 10, 15, 16, 17, 18, 19, 36 };
    bool prepare_particle_gbuffer();

    VkDescriptorSetLayout particle_gbuffer_layout() const
    {
        return m_particle_gbuffer.material_layout;
    }

    VkDescriptorSet particle_gbuffer_set(VkDescriptorSet material) const;

    const ScenePassDispatch& scene_dispatch() const
    {
        return m_vk;
    }

    VkDescriptorSetLayout material_layout() const
    {
        return m_material_layout;
    }

    void set_particle_projection(float scale, float offset)
    {
        m_particle_projection = { scale, offset };
    }

    const std::array<float, 2>& particle_projection() const
    {
        return m_particle_projection;
    }

    VkDescriptorSetLayout water_scene_layout() const
    {
        return m_water_set_layout;
    }

    VkDescriptorSet water_scene_set(uint32_t image) const
    {
        return image < m_water_sets.size() ? m_water_sets[image] : VK_NULL_HANDLE;
    }

    SurfaceParameters material_surface(VkDescriptorSet material) const
    {
        const auto found = m_surface_parameters.find(material);
        return found == m_surface_parameters.end() ? SurfaceParameters{} : found->second;
    }

    // One read-only storage buffer shared by skinning and indexed level materials.
    VkDescriptorSetLayout storage_layout() const
    {
        return m_storage_layout;
    }

    void account_light_grid_draw() const
    {
        ++m_draw_calls;
        ++m_triangles;
    }

    void rebind_compatible_render_passes(VkRenderPass geometry_pass, VkRenderPass light_pass, VkRenderPass shadow_pass = VK_NULL_HANDLE,
        VkRenderPass local_shadow_pass = VK_NULL_HANDLE, VkRenderPass overlay_pass = VK_NULL_HANDLE, VkRenderPass rain_shadow_pass = VK_NULL_HANDLE)
    {
        m_geometry_pass = geometry_pass;
        m_light_pass = light_pass;
        m_overlay_pass = overlay_pass;
        if (shadow_pass)
            m_shadow_pass = shadow_pass;
        if (local_shadow_pass)
            m_local_shadow_pass = local_shadow_pass;
        if (rain_shadow_pass)
            m_rain_shadow_pass = rain_shadow_pass;
    }

    bool prepare_hud_shadow(VkRenderPass depth_pass, VkSampler sampler, const xr_vector<VkImageView>& views, VkShaderModule rigid, VkShaderModule skin,
        VkShaderModule fragment, xr_string& error);
    void release_hud_shadow();

    void set_hud_receiver(const float* matrix)
    {
        m_hud_receiver = matrix;
    }

    void shade_hud_receiver(const FrameRecordingContext& frame, VkBuffer vertices, VkBuffer indices, uint32_t count, uint32_t first, const float* mvp,
        VkDescriptorSet pose) const;

    void set_rain_shadow_pass(VkRenderPass pass)
    {
        m_rain_shadow_pass = pass;
    }

    void set_local_shadow_graph_pass(VkRenderPass pass, VkRenderPass cache_pass = VK_NULL_HANDLE)
    {
        m_local_shadow_graph_pass = pass;
        m_local_shadow_cache_pass = cache_pass;
    }

    // Caller guarantees compatibility with the depth-only shadow render pass
    // (same depth format and sample count) and clears this before destroying it.
    void set_vsm_shadow_pass(VkRenderPass pass, VkRenderPass dynamic_pass = VK_NULL_HANDLE)
    {
        m_vsm_shadow_pass = pass;
        m_vsm_dynamic_shadow_pass = dynamic_pass;
    }

    void set_tree_wind(const TreeWindParameters& wind)
    {
        m_tree_wind = wind;
        m_tree_wind_amplitude = std::hypot(wind.direction[0], wind.direction[1]);
    }

    void set_detail_wind(const DetailWindParameters& wind)
    {
        m_detail_wind = wind;
        m_detail_wind_amplitude = wind.amplitude();
    }

    float detail_wind_amplitude() const
    {
        return m_detail_wind_amplitude;
    }

    float tree_wind_amplitude() const
    {
        return m_tree_wind_amplitude;
    }

    bool record_geometry(const FrameRecordingContext& frame, VkBuffer vertices, IndexBufferBinding indices, uint32_t index_count, const float (&mvp)[16],
        VkDescriptorSet material_set, SurfaceMode mode = SurfaceMode::Opaque, uint32_t first_index = 0, pcstr vertex_name = nullptr,
        pcstr fragment_name = nullptr, float alpha_ref = 128.f / 255.f, const float* normal_rows = nullptr, float terrain_scale = 1.f,
        const float* environment_camera = nullptr, const float* environment_factor = nullptr, int32_t vertex_base = 0,
        const TextureMatrixSet* matrices = nullptr, VkBuffer instances = VK_NULL_HANDLE, uint32_t instance_count = 1,
        VkBuffer indirect_commands = VK_NULL_HANDLE, VkDeviceSize indirect_offset = 0, uint32_t indirect_draw_count = 0, uint64_t variant_hash = 0,
        GeometryPipelineRef* pipeline_ref = nullptr, VkDeviceSize compact_offset = VK_WHOLE_SIZE) const;
    bool record_sun_shadow(const FrameRecordingContext& frame, VkBuffer vertices, IndexBufferBinding indices, uint32_t index_count, const float (&mvp)[16],
        VkDescriptorSet material, bool alpha_test, uint32_t first_index = 0, float alpha_ref = 128.f / 255.f, int32_t vertex_base = 0,
        VkDescriptorSet pose = VK_NULL_HANDLE, bool tree_wave = false, const TextureMatrixSet* matrices = nullptr, VkBuffer indirect_commands = VK_NULL_HANDLE,
        VkDeviceSize indirect_offset = 0, uint32_t indirect_draw_count = 0, uint32_t indirect_triangles = 0, VkBuffer detail_instances = VK_NULL_HANDLE,
        uint32_t instance_count = 1, uint32_t first_instance = 0) const;
    uint32_t cluster_count_limit() const;

    bool supports_multi_draw_indirect() const
    {
        return m_vk.multi_draw_indirect;
    }

    bool is_rain_shadow_pass(VkRenderPass render_pass) const
    {
        return render_pass && render_pass == m_rain_shadow_pass;
    }

    bool is_sun_shadow_pass(VkRenderPass render_pass) const
    {
        return render_pass && render_pass == m_shadow_pass;
    }

    nvrhi::IDevice* scene_device() const
    {
        return m_vk.scene_device;
    }

    VkPipelineCache pipeline_cache() const
    {
        return m_vk.pipeline_cache;
    }

    bool create_visibility_gbuffer_pipeline(VkRenderPass render_pass, VkPipelineLayout layout, VkShaderModule vertex, VkShaderModule fragment,
        VkPipeline& pipeline, xr_string& error) const;
    void draw_visibility_gbuffer(const FrameRecordingContext& frame, VkPipeline pipeline, VkPipelineLayout layout, FrameBinding sources) const;
    bool record_hud(const FrameRecordingContext& frame, VkBuffer vertices, IndexBufferBinding indices, uint32_t index_count, const float (&mvp)[16],
        VkDescriptorSet material_set, uint32_t first_index = 0, pcstr vertex_name = nullptr, pcstr fragment_name = nullptr, float alpha_ref = 0.f,
        const float* normal_rows = nullptr, int32_t vertex_base = 0, const TextureMatrixSet* matrices = nullptr, uint64_t variant_hash = 0) const;
    bool record_transparent(const FrameRecordingContext& frame, VkBuffer vertices, IndexBufferBinding indices, uint32_t index_count, const float (&mvp)[16],
        VkDescriptorSet material_set, uint32_t first_index = 0, pcstr vertex_name = nullptr, pcstr fragment_name = nullptr, pcstr* failure = nullptr,
        float alpha_ref = 0.f, const float* normal_rows = nullptr, float detail_scale = 1.f, int32_t vertex_base = 0, const TextureMatrixSet* matrices = nullptr,
        uint64_t variant_hash = 0, VkBuffer instances = VK_NULL_HANDLE, VkDeviceSize instance_offset = 0, GeometryPipelineRef* pipeline_ref = nullptr) const;

    struct InputLightingResources
    {
        std::array<VkImageView, 4> views{};
        VkDescriptorBufferInfo uniform{};
        VkDescriptorImageInfo rain{};
    };

    // Called at scene setup or GPU-idle rebuild. The views and shadow resources
    // must remain valid for the lifetime of the corresponding framebuffers.
    bool prepare_input_lighting(VkRenderPass pass, PFN_vkCmdNextSubpass next, VkShaderModule vertex, VkShaderModule plain, VkShaderModule weather,
        const xr_vector<InputLightingResources>& frames, xr_string& error);
    bool prepare_input_geometry(VkShaderModule vertex, VkShaderModule opaque, VkShaderModule cutout, xr_string& error);
    bool input_geometry_ready(VkRenderPass pass, uint32_t image) const;
    void release_input_lighting();
    bool input_lighting_ready(VkRenderPass pass, uint32_t image) const;
    bool record_input_lighting(const FrameRecordingContext& frame, const DeferredLight& light, VkDescriptorSet weather_set, const WeatherLighting* weather) const;
    bool initialize_forward_points(VkShaderModule vertex, VkShaderModule fragment, VkRenderPass color_pass, bool multisampled, xr_string& error);

    bool enable_forward_points(bool enabled)
    {
        m_forward_points.active = enabled && m_forward_points.scene;
        return m_forward_points.active;
    }

    bool record_lighting(const FrameRecordingContext& frame, VkDescriptorSet gbuffer_set, const DeferredLight& light,
        VkDescriptorSet weather_set = VK_NULL_HANDLE, const WeatherLighting* weather = nullptr, bool allow_sunless_variant = false) const;
    bool record_local_light(const FrameRecordingContext& frame, VkDescriptorSet gbuffer_set, VkDescriptorSet local_set, const VkRect2D& scissor,
        const float* fog_plane = nullptr) const;

    bool volume_pipeline_ready() const
    {
        return m_volume_pipeline != VK_NULL_HANDLE;
    }

    bool initialize_volume_pipeline(VkShaderModule vertex, VkShaderModule fragment, xr_string& error);
    bool record_volume(const FrameRecordingContext& frame, VkDescriptorSet gbuffer, const FogVolumeDraw& draw, const VkRect2D& scissor) const;
    bool initialize_rain_pipeline(VkShaderModule vertex, VkShaderModule fragment, xr_string& error);
    bool record_rain(const FrameRecordingContext& frame, VkBuffer vertices, const float (&tint)[4], VkBuffer texcoords, IndexBufferBinding indices,
        uint32_t index_count, const float (&mvp)[16], VkDescriptorSet material, uint32_t first_index = 0, int32_t vertex_offset = 0,
        VkDeviceSize texcoord_offset = 0) const;
    bool initialize_distortion(VkShaderModule vertex, VkShaderModule fragment, VkShaderModule screen_vertex, VkShaderModule composite, xr_string& error);
    bool composite_distortion(const FrameRecordingContext& frame, bool preserve_scene) const;
    bool record_distortion(const FrameRecordingContext& frame, VkBuffer vertices, VkBuffer indices, uint32_t index_count, const float (&mvp)[16],
        VkDescriptorSet material, bool field = false) const;
    bool record_water(const FrameRecordingContext& frame, VkBuffer vertices, IndexBufferBinding indices, uint32_t index_count, const float (&mvp)[16],
        VkDescriptorSet material, uint32_t first_index, float time, float opacity = .72f, int32_t vertex_base = 0) const;
    void destroy();

    void reset_draw_statistics()
    {
        m_draw_calls = m_triangles = 0;
        m_skinned_lod_saved_triangles = 0;
    }

    uint32_t opaque_split() const
    {
        return m_opaque_policy.split();
    }

    uint32_t draw_calls() const
    {
        return m_draw_calls;
    }

    uint64_t skinned_lod_saved_triangles() const
    {
        return m_skinned_lod_saved_triangles;
    }

    void count_skinned_lod_savings(uint32_t triangles) const
    {
        m_skinned_lod_saved_triangles += triangles;
    }

    uint32_t triangles() const
    {
        return m_triangles;
    }

private:
    bool try_level_bindless(const FrameRecordingContext& frame, VkBuffer vertices, IndexBufferBinding indices, uint32_t index_count, uint32_t first_index,
        int32_t vertex_base, const float (&mvp)[16], const GamePipeline& game, VkDescriptorSet material, float alpha_ref, float scale,
        const TextureMatrixSet* matrices, bool retry = true) const;
    LevelBindlessFrame* m_level_bindless_frame{};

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

    LevelPipelineKey m_level_pipeline_key{};
    VkPipelineLayout m_level_bindless_layout{};
    std::array<VkPipeline, 16> m_level_bindless_pipelines{};
    std::array<VkPipeline, 16> m_level_wind_pipelines{};

    bool create_direct_level_layout(VkDescriptorSetLayout textures, xr_string& error);
    struct ForwardColor
    {
        VkPipeline full{};
        ForwardSpecializations specialized{};

        VkPipeline select(ForwardReceiverMode mode) const
        {
            if (mode == ForwardReceiverMode::Full)
                return full;
            const VkPipeline variant = specialized[static_cast<size_t>(mode)];
            return variant ? variant : full;
        }
    };
    void destroy_forward_color(const ForwardColor& color);
    ForwardReceiverMode m_receiver_mode{ ForwardReceiverMode::Full };
    struct PackedLevel
    {
        VkPipelineLayout layout{};
        VkDescriptorSetLayout lighting_layout{};
        std::array<VkDescriptorSet, FrameContext::FRAMES_IN_FLIGHT> lighting{};
        std::array<ForwardColor, 16> rigid{}, wind{};
    } m_direct_level;

    uint64_t m_level_material_change{};
    xr_unordered_map<VkDescriptorSet, uint64_t> m_level_material_revisions;
    std::function<void(uint32_t)> m_frame_ready;
    mutable GeometryCommandCache m_command_cache;
    void push_texture_matrices(const FrameRecordingContext& frame, VkPipelineLayout layout, const TextureMatrixSet* matrices,
        const float* normal_rows = nullptr, bool tree_wave = false, bool detail_wave = false) const;
    TreeWindParameters m_tree_wind{};
    DetailWindParameters m_detail_wind{};
    float m_tree_wind_amplitude{}, m_detail_wind_amplitude{};

    struct GamePipeline
    {
        struct MaterialImageRequirement
        {
            size_t binding;
            ShaderImageShape shape;
        };

        VkPipeline handle{}, input_handle{};
        ForwardColor direct;
        VkPipelineLayout layout{};
        VkDescriptorSetLayout material_layout{};
        SurfaceMode mode{};
        bool hud{}, skinned{};
        bool instanced{}, tree_wind{}, billboard{}, geometry_environment{}, skinned_environment{}, forward_alpha_ref{};
        bool skinned_alpha_ref{}, hud_alpha_ref{}, hud_environment{};
        bool particle_depth{}, direct_transparent{};
        xr_string hull_name, domain_name, geometry_name;
        uint64_t specialization_hash{}, shader_fingerprint{}, shader_variant_hash{};
        xr_vector<MaterialImageRequirement> material_images;
        bool material_image_layout_valid{ true };
        std::array<uint32_t, SURFACE_MATERIAL_TEXTURE_COUNT> material_descriptor_counts{};
        std::array<ShaderImageShape, 6> weather_image_shapes{};
        std::array<uint32_t, 6> weather_descriptor_counts{};
        VkDescriptorSetLayout weather_layout{};
        uint32_t level_variant{ UINT32_MAX };
        bool omit_weather{};
    };

    GamePipeline m_particle_gbuffer{};
    mutable ShaderPairCache<GamePipeline> m_pipeline_lookup_cache;
    uint64_t m_pipeline_generation{};
    uint64_t m_material_generation{};
    void invalidate_game_pipeline_refs();
    const GamePipeline* game_pipeline(pcstr vertex_name, pcstr fragment_name, uint64_t variant_hash = 0) const;
    const GamePipeline* geometry_pipeline(pcstr vertex_name, pcstr fragment_name, uint64_t variant_hash, GeometryPipelineRef* pipeline_ref) const;
    VkDescriptorSet geometry_material(VkDescriptorSet material, const GamePipeline* pair, GeometryPipelineRef* pipeline_ref, pcstr* failure = nullptr) const;
    bool allocate_set(VkDescriptorSetLayout layout, VkDescriptorSet& set, xr_string& error);
    bool allocate(VkDescriptorSetLayout layout, VkImageView first, VkImageView second, VkSampler sampler, VkDescriptorSet& set, xr_string& error);
    bool material_image_shapes_match(VkDescriptorSet set, const GamePipeline& pipeline) const;
    VkDescriptorSet material_descriptor_set(VkDescriptorSet set, const GamePipeline* pipeline) const;
    bool weather_image_shapes_match(VkDescriptorSet set, const std::array<ShaderImageShape, 6>& expected, const std::array<uint32_t, 6>& counts) const;
    VkDescriptorSet weather_descriptor_set(VkDescriptorSet set, const GamePipeline* pipeline) const;
    bool write_material_descriptor_set(VkDescriptorSet target, const std::array<uint32_t, SURFACE_MATERIAL_TEXTURE_COUNT>& counts,
        const std::array<VkDescriptorImageInfo, SURFACE_MATERIAL_TEXTURE_COUNT>& images) const;
    bool write_weather_descriptor_set(VkDescriptorSet target, const std::array<uint32_t, 6>& counts, const std::array<VkDescriptorImageInfo, 6>& images) const;
    void refresh_material_descriptor_sets(VkDescriptorSet set);
    void release_material_descriptor_sets(VkDescriptorSet set);
    void release_all_material_descriptor_sets();
    void destroy_game_pipeline(GamePipeline& pipeline);
    void push_surface(const FrameRecordingContext& frame, VkPipelineLayout layout, VkDescriptorSet material, uint32_t offset = 80) const;
    VkDevice m_device{};
    bool m_forward_only{};
    bool m_light_panels{};
    VkRenderPass m_geometry_pass{}, m_light_pass{}, m_shadow_pass{}, m_local_shadow_pass{}, m_local_shadow_graph_pass{}, m_local_shadow_cache_pass{},
        m_vsm_shadow_pass{}, m_vsm_dynamic_shadow_pass{}, m_rain_shadow_pass{}, m_overlay_pass{};

    bool lighting_compatible(const FrameRecordingContext& frame) const
    {
        return frame.render_pass == m_light_pass || (m_overlay_pass && frame.render_pass == m_overlay_pass);
    }

    struct ShadowPipelines
    {
        VkPipeline opaque{}, cutout{}, wind_opaque{}, wind_cutout{}, detail_cutout{}, skin_opaque{}, skin_cutout{};
    };

    ShadowPipelines m_shadow_pipelines, m_auxiliary_shadow_pipelines;

    struct HudShadowState
    {
        VkRenderPass depth_pass{};
        xr_unique_ptr<FrameBindings> sets;
        VkPipelineLayout layout{};
        VkPipeline rigid{}, skin{};
    } m_hud_shadow;

    const float* m_hud_receiver{};
    VkPipeline m_geometry{}, m_alpha_test{}, m_transparent{}, m_hud{}, m_lighting{}, m_weather_pipeline{}, m_sunless_weather_pipeline{}, m_local_light_pipeline{},
        m_water_pipeline{}, m_water_environment_pipeline{}, m_rain_pipeline{}, m_volume_pipeline{}, m_distortion_pipeline{}, m_distortion_composite{},
        m_multisampled_lighting{}, m_multisampled_weather_pipeline{}, m_multisampled_local_light_pipeline{};

    struct ColorLightingPipelines
    {
        VkPipeline combine{}, weather{}, sunless_weather{}, local_light{};
    } m_color_lighting;

    struct ForwardPoints
    {
        VkPipelineLayout layout{};
        VkPipeline scene{}, color{};
        bool active{}, multisampled{};
    } m_forward_points;

    void release_forward_points();

    struct InputLighting
    {
        VkRenderPass pass{};
        PFN_vkCmdNextSubpass next{};
        xr_unique_ptr<FrameBindings> sets;
        VkPipelineLayout layouts[2]{};
        VkPipeline pipelines[2]{};
        VkPipeline geometry[2]{};
        bool materials_ready{};
    } m_input_lighting;

    xr_unordered_set<VkDescriptorSet> m_multisampled_gbuffer_sets;
    xr_unordered_map<VkDescriptorSet, VkDescriptorSet> m_gbuffer_msaa_pairs;
    xr_unordered_map<xr_string, GamePipeline> m_game_pipelines;
    xr_unordered_map<VkDescriptorSet, SurfaceParameters> m_surface_parameters;
    xr_unordered_map<xr_string, GamePipeline> m_pending_game_pipelines;
    bool m_reloading_game_pipelines{};
    xr_unordered_map<VkDescriptorSet, std::array<ShaderImageShape, SURFACE_MATERIAL_TEXTURE_COUNT>> m_material_image_shapes;
    xr_unordered_map<VkDescriptorSet, std::array<VkDescriptorImageInfo, SURFACE_MATERIAL_TEXTURE_COUNT>> m_material_image_descriptors;

    struct MaterialDescriptorVariant
    {
        VkDescriptorSet set{};
        std::array<uint32_t, SURFACE_MATERIAL_TEXTURE_COUNT> counts{};
    };

    mutable xr_unordered_map<VkDescriptorSet, xr_unordered_map<VkDescriptorSetLayout, MaterialDescriptorVariant>> m_material_descriptor_variants;
    xr_unordered_map<VkDescriptorSet, std::array<VkDescriptorImageInfo, 6>> m_weather_image_descriptors;
    xr_unordered_map<VkDescriptorSet, std::array<ShaderImageShape, 6>> m_weather_image_shapes;
    mutable xr_unordered_map<VkDescriptorSet, xr_unordered_map<VkDescriptorSetLayout, VkDescriptorSet>> m_weather_descriptor_variants;
    VkPipelineLayout m_geometry_layout{}, m_skinned_layout{}, m_light_layout{}, m_weather_layout{}, m_local_light_layout{}, m_forward_volume_layout{}, m_water_layout{};
    std::array<uint32_t, SURFACE_MATERIAL_TEXTURE_COUNT> m_base_material_counts{};
    VkDescriptorSetLayout m_material_layout{}, m_storage_layout{}, m_gbuffer_layout{}, m_weather_set_layout{}, m_direct_set_layout{}, m_local_set_layout{},
        m_water_set_layout{}, m_forward_layout{};
    xr_vector<VkDescriptorSet> m_water_sets;
    xr_vector<VkDescriptorSet> m_forward_sets;

    struct DrawPage
    {
        BufferResource buffer;
        VkDescriptorSet set{};
    };

    struct DrawImage
    {
        VkBuffer lights{};
        xr_vector<DrawPage> pages;
        size_t used{};
    };

    static constexpr size_t DRAW_STRIDE = sizeof(GameDrawConstants); // Multiple of every legal minUniformBufferOffsetAlignment.
    static constexpr size_t DRAWS_PER_PAGE = 2048;
    DrawUniformBinding m_draw_binding;
    VkPhysicalDeviceMemoryProperties m_draw_memory{};
    BufferResourceDispatch m_draw_buffers{};
    mutable xr_vector<DrawImage> m_draw_images;
    bool add_draw_page(DrawImage& image, xr_string& error);
    std::array<float, 2> m_particle_projection{};
    VkDescriptorSet m_forward_weather{};
    std::array<VkDescriptorSet, FrameContext::FRAMES_IN_FLIGHT> m_direct_weather{};

    struct DirectResources
    {
        VkDescriptorBufferInfo extra{}, shadows{};
        VkDescriptorImageInfo static_atlas{}, projection{}, visibility{}, indirect{};
    };

    std::array<DirectResources, FrameContext::FRAMES_IN_FLIGHT> m_direct_resources{};
    VkDescriptorSet m_direct_environment{};
    float m_model_hemi_negative[3]{};
    VkDescriptorPool m_pool{};

    bool has_descriptor_pool() const
    {
        return m_vk.deferred_pipelines || m_pool;
    }

    bool try_allocate_set(VkDescriptorSetLayout layout, VkDescriptorSet& set) const;
    mutable MaterialDescriptorPools m_material_pools;
    bool allocate_material_set(VkDescriptorSetLayout layout, const std::array<uint32_t, SURFACE_MATERIAL_TEXTURE_COUNT>& counts, VkDescriptorSet& set) const;
    void free_set(VkDescriptorSet set) const;
    ScenePassDispatch m_vk{};
    xr_vector<PendingTextureUpload>* m_uploads{};
    VkShaderStageFlags m_game_stage_flags{ VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT };
    GamePipelineRequest m_game_pipeline_request;
    OpaquePolicy m_opaque_policy{};
    mutable uint32_t m_draw_calls{}, m_triangles{};
    mutable uint64_t m_skinned_lod_saved_triangles{};
};
} // namespace xray::render::vulkan
