#pragma once

#include "DeferredPass.h"
#include "xrCommon/xr_string.h"
#include "EngineTextureSource.h"
#include "MaterialTextureRequests.h"
#include "DdsDecodeWorker.h"
#include "ShaderMaterialLibrary.h"
#include "ModelTessellation.h"
#include "xrCommon/xr_vector.h"
#include "xrCommon/xr_unordered_map.h"
#include "xrCommon/xr_smart_pointers.h"

#include <functional>

namespace xray::render::vulkan
{
class ScenePass;
struct PhysicalDevice;

// The same engine VFS DDS becomes a sampled material or UI descriptor. The
// caller waits for all in-flight frames before destroying the factory/passes.
class GameTextureFactory
{
public:
    void prefetch_visible_mips(uint32_t frame, const PhysicalDevice& physical);
    bool publish_visible_mips(FrameContext& frames, DeferredPass& pass, const std::function<void(VkImageView, VkImageView)>& update_tables, xr_string& error);
    void report_mip_demand(uint32_t frame) const;
    void pin_material(VkDescriptorSet set);
    void visible_material(VkDescriptorSet set, uint32_t frame, uint32_t pixels, bool fixed = false);

    struct DetailMetadata
    {
        xr_string texture;
        float scale{ 1.f };
        bool diffuse{}, normal{};
        xr_string bump_texture, external_normal_texture;
        xr_string metallic_texture, roughness_texture, ao_texture, parallax_texture, pbr_texture;
        uint32_t bump_mode{ 1 }, material{ 1 };
        float bump_height{ .05f }, material_weight{};
    };

    struct MetadataExtras
    {
        const uint8_t* bump{};
        size_t bump_size{};
        const uint8_t* material{};
        size_t material_size{};
        const uint8_t* external_normal{};
        size_t external_normal_size{};
        const uint8_t* metallic{};
        size_t metallic_size{};
        const uint8_t* roughness{};
        size_t roughness_size{};
        const uint8_t* ao{};
        size_t ao_size{};
        const uint8_t* parallax{};
        size_t parallax_size{};
        const uint8_t* pbr{};
        size_t pbr_size{};
    };

    ~GameTextureFactory()
    {
        destroy();
    }

    GameTextureFactory() = default;
    GameTextureFactory(const GameTextureFactory&) = delete;
    GameTextureFactory& operator=(const GameTextureFactory&) = delete;

    bool initialize(VkDevice device, VkQueue queue, VkCommandPool pool, const VkPhysicalDeviceMemoryProperties& memory, bool bc_supported,
        const VkPhysicalDeviceFeatures& features, const VkPhysicalDeviceProperties& properties, float requested_anisotropy, const TextureUploadDispatch& dispatch,
        PFN_vkCreateSampler create_sampler, PFN_vkDestroySampler destroy_sampler, PFN_vkDeviceWaitIdle wait_idle, xr_string& error);
    void begin_level_requests(const MaterialTextureRequests& requests);
    void end_level_requests();
    bool material(const xr_string& texture_list, DeferredPass& pass, VkDescriptorSet& result, xr_string& error, bool clamp = false,
        bool preserve_resolution = false);
    bool lightmapped_material(const xr_string& diffuse, const xr_string& lightmap, DeferredPass& pass, VkDescriptorSet& result, xr_string& error,
        bool atlas = false);
    void release_lightmapped_material(VkDescriptorSet set, DeferredPass& pass);
    bool terrain_material(const xr_string& diffuse, const xr_string& lightmap, const TerrainMaterialTextures& terrain, DeferredPass& pass,
        VkDescriptorSet& result, xr_string& error);
    bool detail_material(const xr_string& diffuse, const xr_string& lightmap, const xr_string& detail, DeferredPass& pass, VkDescriptorSet& result,
        xr_string& error);
    bool environment_material(const xr_string& diffuse, const xr_string& lightmap, const xr_string& environment, bool cube, DeferredPass& pass,
        VkDescriptorSet& result, xr_string& error);
    bool surface_material(const std::array<xr_string, SURFACE_MATERIAL_TEXTURE_COUNT>& names, const SurfaceParameters& parameters, DeferredPass& pass,
        VkDescriptorSet& result, xr_string& error, bool cube_environment = false, bool clamp = false);
    void release_terrain_material(VkDescriptorSet set, DeferredPass& pass);
    float terrain_detail_scale(const xr_string& diffuse) const;
    bool texture_detail_metadata(const xr_string& diffuse, DetailMetadata& detail, xr_string& error) const;

    void invalidate_metadata()
    {
        m_detail_metadata_cache.clear();
    }

    bool height_field(const xr_string& bump_aux, const HeightField*& result, xr_string& error);

    static bool decode_detail_metadata(const uint8_t* params, size_t params_size, const uint8_t* extension, size_t extension_size, DetailMetadata& detail,
        xr_string& error)
    {
        return decode_detail_metadata(params, params_size, extension, extension_size, detail, error, MetadataExtras{});
    }

    static bool decode_detail_metadata(const uint8_t* params, size_t params_size, const uint8_t* extension, size_t extension_size, DetailMetadata& detail,
        xr_string& error, const MetadataExtras& extras);
    bool ui(const xr_string& texture_name, ScenePass& pass, VkDescriptorSet& result, xr_string& error, VkExtent2D* extent = nullptr, bool clamp = true);
    bool ui_pixels(const uint8_t* rgba, uint32_t width, uint32_t height, ScenePass& pass, VkDescriptorSet& result, xr_string& error, bool clamp = true);
    // Update a persistent dynamic UI image after the frame slot that last used
    // it has completed. Its descriptor and image view remain stable.
    bool update_ui_pixels(VkDescriptorSet set, const uint8_t* rgba, uint32_t width, uint32_t height, xr_string& error);
    // Weather textures are leased independently of material/UI descriptor sets.
    // Cubemaps retain their cube image view for sky sampling.
    bool forward_projection(const xr_vector<xr_string>& names, VkImageView& view, xr_string& error);
    bool projection_texture(const xr_string& name, VkImageView& view, xr_string& error, bool force_linear = false);

    uint64_t asset_generation() const
    {
        return m_asset_generation;
    }

    float sampler_mip_bias() const
    {
        return m_active_mip_bias;
    }

    bool environment(const xr_string& name, VkImageView& view, xr_string& error);
    bool neutral_environment(VkImageView& view, xr_string& error);
    bool image_shape(VkImageView view, ShaderImageShape& shape) const;
    VkResult prepare_weather(const std::array<VkImageView, 6>& views, std::array<ShaderImageShape, 6>& shapes, xr_string& error);
    void release_environment(VkImageView view);

    VkSampler sampler() const
    {
        return m_sampler;
    }

    VkSampler lightmap_sampler() const
    {
        return m_lightmap_sampler;
    }

    VkSampler clamp_sampler() const
    {
        return m_ui_sampler;
    }

    // Release only after the consumer has stopped recording the descriptor.
    // The last release waits for submitted frames before freeing GPU objects.
    void release_material(VkDescriptorSet set, DeferredPass& pass);
    void release_ui(VkDescriptorSet set, ScenePass& pass);
    bool retain_ui(VkDescriptorSet set, ScenePass& pass);
    bool finish_uploads();

    VkResult prepare_reads(VkQueue compute)
    {
        return prepare_texture_reads(m_device, m_pool, m_dispatch, m_pending, m_queue, compute);
    }

    void track_material_reads(DeferredPass& pass)
    {
        pass.track_uploads(&m_pending);
    }

    size_t pending_upload_count() const
    {
        return m_pending.size();
    }

    void retire_completed_uploads();

    void set_retirement_safe(bool value)
    {
        m_retirement_safe = value;
    }

    void retire_unused();
    void invalidate_unused();
    bool texture_quality_changed() const;
    bool reload_assets(xr_string& error, const std::function<void()>& before_rebind = {}, const std::function<void()>& after_rebind = {},
        bool refresh_texture_quality = false);
    bool update_sampler_settings(float requested_anisotropy, float requested_mip_bias, xr_string& error, const std::function<void()>& before_rebind = {},
        const std::function<void()>& after_rebind = {});
    uint64_t resident_bytes() const;

    size_t resident_count() const
    {
        return m_assets.size();
    }

    bool load_blender_library(IReader& file, xr_string& error)
    {
        return m_materials.load(file, error);
    }

    size_t blender_count() const
    {
        return m_materials.size();
    }

    bool has_blender(const xr_string& shader) const
    {
        return m_materials.contains(shader);
    }

    bool surface_mode(const xr_string& shader, const xr_string& texture, SurfaceMode& mode, xr_string& error, int* alpha_ref = nullptr,
        int* blend_mode = nullptr, bool particle_pipeline = false, bool screen_pipeline = false, bool level_pipeline = false, bool water_pipeline = false,
        uint32_t* material_flags = nullptr, TerrainMaterialTextures* terrain = nullptr, MaterialDefinition* definition = nullptr, bool model_pipeline = false) const
    {
        if (m_materials.size())
            return m_materials.resolve(shader, mode, error, alpha_ref, blend_mode, particle_pipeline, screen_pipeline, level_pipeline, water_pipeline,
                material_flags, terrain, definition, model_pipeline);
        mode = SurfaceMode::Unresolved;
        error = "shaders.xr material library is not loaded for shader='" + shader + "' texture='" + texture + "'";
        return false;
    }

    void destroy();

private:
    bool m_retirement_safe{};
    bool retirement_idle() const;
    void rebind_surface_materials();
    xr_unordered_map<xr_string, HeightField> m_height_fields;

    struct CachedMetadata
    {
        DetailMetadata value;
        uint32_t age{};
        int bytes{};
    };

    mutable xr_unordered_map<xr_string, CachedMetadata> m_detail_metadata_cache;

    struct Asset
    {
        UploadedTexture texture;
        MipDemand demand;
        uint32_t failed_mip{ UINT32_MAX };
        xr_string cache_key;
        xr_string source_path;
        xr_string quality_name;
        VkDescriptorSet material_set{};
        VkDescriptorSet clamp_material_set{};
        VkDescriptorSet ui_set{};
        VkDescriptorSet wrap_ui_set{};
        PersistentTextureUpload ui_upload;
        VkExtent2D extent{};
        uint32_t layers{ 1 };
        bool cube{};
        bool volume{};
        uint64_t bytes{};
        uint32_t maximum_dimension{};
        uint32_t mip_skip{};
        bool force_linear{};
        bool quality_managed{};
        size_t material_refs{};
        size_t clamp_material_refs{};
        size_t lightmap_refs{};
        size_t ui_refs{};
        size_t wrap_ui_refs{};
        size_t environment_refs{};
        DeferredPass* material_pass{};
        ScenePass* ui_pass{};
    };

    // A single outstanding read and copy bounds staging pressure. Never
    // retain pointers to assets across background work or cache eviction.
    struct MipTransfer
    {
        xr_string key;
        uint64_t generation{};
        uint32_t first{};
        UploadedTexture candidate;
        VkExtent2D extent{};
        bool ready{};
    };

    MipTransfer m_mip_transfer;
    xr_unique_ptr<DdsDecodeWorker> m_mip_decoder;
    Asset* m_mip_wanted{};
    uint32_t m_mip_frame{};
    Asset* trim_candidate(uint32_t frame, const PhysicalDevice& physical);
    void discard_mip_transfer();

    struct LightmappedMaterial
    {
        VkDescriptorSet set{};
        Asset* diffuse{};
        Asset* lightmap{};
        DeferredPass* pass{};
        xr_string diffuse_path, lightmap_path;
        size_t refs{};
    };

    struct TerrainMaterial
    {
        VkDescriptorSet set{};
        std::array<Asset*, SURFACE_MATERIAL_TEXTURE_COUNT> assets{};
        std::array<xr_string, SURFACE_MATERIAL_TEXTURE_COUNT> paths{};
        size_t count{ 7 };
        bool clamp{};
        DeferredPass* pass{};
        size_t refs{};
    };

    bool load(const xr_string& name, Asset*& asset, xr_string& error, bool preserve_resolution = false, bool force_linear = false);
    void request(const UploadedTexture& texture, TextureConsumer consumer, VkPipelineStageFlags stages, bool required = true);
    void evict_if_unused(const xr_string& name);
    VkDevice m_device{};
    VkQueue m_queue{};
    VkCommandPool m_pool{};
    VkPhysicalDeviceMemoryProperties m_memory{};
    bool m_bc_supported{};
    bool m_sampler_anisotropy_supported{};
    float m_max_sampler_anisotropy{ 1.f };
    float m_max_sampler_lod_bias{};
    float m_active_anisotropy{ 1.f };
    float m_active_mip_bias{};
    uint64_t m_asset_generation{};
    int m_active_texture_lod{};
    unsigned m_active_quality_preset{};
    void prefetch_next();
    LevelTextureSources m_level_sources;
    xr_unique_ptr<DdsDecodeWorker> m_decoder;
    size_t m_next_source{};
    int m_planned_lod{};
    unsigned m_planned_quality{};
    TextureUploadDispatch m_dispatch{};
    PFN_vkCreateSampler m_create_sampler{};
    PFN_vkDestroySampler m_destroy_sampler{};
    PFN_vkDeviceWaitIdle m_wait_idle{};
    VkSampler m_sampler{};
    VkSampler m_ui_sampler{};
    VkSampler m_lightmap_sampler{};
    ImageStateTracker m_states;
    xr_vector<PendingTextureUpload> m_pending;
    TextureStagingCache m_staging_cache;

    struct MipBinding
    {
        Asset* asset;
        MipRole role;
    };

    xr_unordered_map<VkDescriptorSet, xr_vector<MipBinding>> m_mip_bindings;
    void track_material(const TerrainMaterial& material);
    xr_unordered_map<xr_string, Asset> m_assets;
    xr_unordered_map<VkDescriptorSet, Asset*> m_ui_assets;
    xr_unordered_map<VkDescriptorSet, Asset*> m_dynamic_ui_assets;
    Asset* find_ui_asset(VkDescriptorSet set);
    xr_unordered_map<xr_string, LightmappedMaterial> m_lightmapped;
    xr_unordered_map<xr_string, TerrainMaterial> m_terrain;
    uint64_t m_transient_id{};
    ShaderMaterialLibrary m_materials;
};
} // namespace xray::render::vulkan
