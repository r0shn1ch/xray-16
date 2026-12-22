#pragma once
#include "WaterSurfaceMask.h"
#include "xrCommon/xr_string.h"
#include "xrCommon/xr_unordered_map.h"
#include "xrCommon/xr_smart_pointers.h"

#include "BufferUpload.h"
#include "LevelRayScene.h"
#include "DeferredPass.h"
#include "EngineLevelModels.h"
#include "GameTextureFactory.h"
#include "TransparentDrawOrder.h"
#include "xrCommon/xr_vector.h"
#include "LevelPassGraph.h"
#include "LevelHierarchyBounds.h"
#include "HiZExclusions.h"
#include "VulkanHardware.h"
#include "ClusterVisibility.h"
#include "VisibilitySelection.h"
#include "Layers/xrRenderGraph/VisibilityId.h"
#include "VisibilityMaterialAnimation.h"
#include "DetailGeneratePass.h"
#include "DetailCellCullPass.h"
#include "DetailBendPass.h"
#include "LocalShadowTargets.h"
#include <bitset>
#include "ResourceIssueCounter.h"
#include "xrCore/_matrix.h"
#include <algorithm>
#include <array>
#include <cstddef>
#include <memory>
#include <optional>

class IRenderVisual;

namespace xray::render::vulkan
{
class LevelSphereFrustum;
struct VsmCasterScene;
class SunShadowReceivers;
class VulkanVisual;
class ObjectVelocityPass;

// GPU ownership of the supported static level subset. A failed load leaves
// the previous level intact; no partially uploaded scene is exposed.
class GpuLevel
{
public:
    using RayGeometryBatch = xray::render::vulkan::RayGeometryBatch;

    struct VisibilityDrawRange
    {
        uint32_t geometry_batch;
        uint32_t first_draw;
        uint32_t draw_count;
    };

    const xr_vector<VisibilityDrawRange>& visibility_draw_ranges() const
    {
        return m_visibility_draw_ranges;
    }

    struct VisibilityTexture
    {
        xr_string name;
        bool lightmap;
        bool linear;
        bool clamp;
    };

    const xr_vector<VisibilityTexture>& visibility_textures() const
    {
        return m_visibility_textures;
    }

    const xr_vector<xr_string>& visibility_cubemaps() const
    {
        return m_visibility_cubemaps;
    }

    bool visibility_draw_entries(uint32_t frame, VkDescriptorBufferInfo& entries, bool& host_written, xr_string& error) const;

    VkDescriptorBufferInfo visibility_camera_commands(uint32_t frame) const
    {
        return m_cluster_visibility.camera_commands(frame);
    }

    bool visibility_geometry(uint32_t batch, VkDescriptorBufferInfo& vertices, VkDescriptorBufferInfo& indices) const;
    void mark_visibility_draws(uint32_t visual, VisibilitySelection& selection) const;
    GpuLevel() = default;
    ~GpuLevel();
    GpuLevel(const GpuLevel&) = delete;
    GpuLevel& operator=(const GpuLevel&) = delete;

    bool load(IReader& level, VkDevice device, VkQueue queue, VkCommandPool pool, const VkPhysicalDeviceMemoryProperties& memory,
        const BufferUploadDispatch& upload, GameTextureFactory& textures, DeferredPass& pass, xr_string& error,
        PFN_vkGetBufferDeviceAddress get_buffer_address = nullptr, PFN_vkGetDeviceProcAddr get_device_proc = nullptr, VkDeviceSize max_storage_buffer_range = 0);

    const xr_vector<RayGeometryBatch>& ray_geometry_batches() const
    {
        return m_ray_batches;
    }

    // Entries follow the same batch/geometry ordering as the RT metadata.
    const xr_vector<xr_vector<TextureMatrixSet>>& ray_texture_matrices() const
    {
        return m_ray_texture_matrices;
    }

    const xr_vector<xr_string>& ray_texture_names() const
    {
        return m_ray_texture_names;
    }

    const xr_vector<xr_string>& ray_diffuse_texture_names() const
    {
        return m_ray_diffuse_texture_names;
    }

    const xr_vector<uint8_t>& ray_diffuse_texture_linear() const
    {
        return m_ray_diffuse_texture_linear;
    }

    // Call after load, while the graphics queue is idle with respect to this level.
    // A failed optional RT build leaves the raster level intact.
    bool build_ray_scene(VkQueue queue, const AccelerationStructureDispatch& dispatch, const VkPhysicalDeviceAccelerationStructurePropertiesKHR& properties,
        xr_string& error);

    VkDeviceAddress ray_scene_address() const
    {
        return m_ray_scene.address();
    }

    const LevelRayScene& ray_scene() const
    {
        return m_ray_scene;
    }

    bool record(const FrameRecordingContext& frame, const DeferredPass& pass, const float (&mvp)[16]) const;

    const WaterSurfaceMask& water_surface() const
    {
        return m_water_surface;
    }

    bool record_cluster_visibility(const FrameRecordingContext& frame, const float (&camera_mvp)[16], const float (*sun_mvp)[16], xr_string& error,
        const float* previous_mvp = nullptr, VkImage previous_hiz_image = VK_NULL_HANDLE, VkImageView previous_hiz = VK_NULL_HANDLE,
        VkSampler hiz_sampler = VK_NULL_HANDLE, const FrameImageSharing* previous_hiz_sharing = nullptr, uint32_t previous_hiz_levels = 0,
        bool hiz_valid = false) const;
    bool record_cluster_shadow_visibility(const FrameRecordingContext& frame, const float (&shadow_mvp)[16], xr_string& error) const;

    uint32_t cluster_shadow_capacity(uint32_t frame) const
    {
        return m_cluster_visibility.shadow_capacity(frame);
    }

    bool has_cluster_visibility() const
    {
        return m_cluster_visibility.ready();
    }

    bool record(const FrameRecordingContext& frame, const DeferredPass& pass, const float (&mvp)[16], GeometryPhase phase) const;

    // Frame-local opaque draws, in depth order. Copy the transform because portal
    // and billboard transforms are temporary and can differ for the same visual.
    struct ForwardDraw
    {
        float mvp[16];
        size_t visual;
        SlideWindow window;
        float lod;
        bool indirect;
        VkBuffer filtered{};
        int32_t billboard_mesh{ -1 };
        float alpha_ref{}, weight{};
    };

    struct ForwardDraws
    {
        xr_vector<ForwardDraw> entries;
        VkBuffer filtered{};
    };

    bool record_forward_color(const FrameRecordingContext& frame, const DeferredPass& pass, const ForwardDraws& draws) const;
    bool record_visual(size_t index, const FrameRecordingContext& frame, const DeferredPass& pass, const float (&mvp)[16],
        GeometryPhase phase = GeometryPhase::OpaqueAndAlphaTest, float lod = 1.f, bool cull_static = true, bool secondary_only = false, int priority_filter = -1,
        const VisibilitySelection* visibility_selection = nullptr, const LevelSphereFrustum* shared_frustum = nullptr, ForwardDraws* capture = nullptr) const;
    bool record_hud_visual(size_t index, const FrameRecordingContext& frame, const DeferredPass& pass, const float (&mvp)[16], float lod = 1.f) const;
    bool record_object_velocity_visual(size_t index, const FrameRecordingContext& frame, const ObjectVelocityPass& pass, const float (&current_mvp)[16],
        const float (&previous_mvp)[16], float lod = 1.f, bool mark_base_geometry = true, const LevelSphereFrustum* shared_frustum = nullptr) const;
    bool supports_dynamic_occluder_mask(size_t visual) const;
    void collect_hiz_exclusions(size_t visual, const float* current, const float* previous, float wind, HiZExclusions& exclusions) const;
    bool record_tree_velocity(const FrameRecordingContext& frame, const ObjectVelocityPass& pass, const float (&current_mvp)[16],
        const float (&previous_mvp)[16], const TreeWindParameters& current_wind, const TreeWindParameters& previous_wind) const;
    bool record_detail_velocity(const FrameRecordingContext& frame, const ObjectVelocityPass& pass, const float (&current_mvp)[16],
        const float (&previous_mvp)[16], const DetailWindParameters& current_wind, const DetailWindParameters& previous_wind) const;

    size_t model_count() const
    {
        return m_meshes.size();
    }

    bool retire_completed_uploads();

    uint64_t geometry_bytes() const
    {
        uint64_t bytes = m_mesh_geometry_bytes + m_cluster_visibility.bytes();
        return bytes;
    }

    size_t visual_count() const
    {
        return m_visuals.size();
    }

    bool has_secondary_priority(size_t index) const
    {
        return index < m_visual_phases.size() && (m_visual_phases[index] & 4u) != 0;
    }

    bool has_transparent_priority(size_t index, uint8_t priority) const
    {
        return index < m_visual_priorities.size() && priority < 8 && (m_visual_priorities[index] & (1u << priority)) != 0;
    }

    bool has_water() const
    {
        return m_has_water;
    }

    uint64_t revision() const
    {
        return m_revision;
    }

    IRenderVisual* get_visual(size_t index) const;
    int find_visual_index(const IRenderVisual* visual) const;
    const LevelVisual* visual_node(size_t index) const;
    size_t camera_sector(const Fvector& position, const Fvector& direction, float geometry_distance, size_t geometry_sector) const;
    bool visible_sector_roots(size_t camera_sector, const Fmatrix& view_projection, const Fvector& camera_position, xr_vector<uint32_t>& roots,
        xr_vector<std::array<float, 4>>& openings) const;
    void all_level_roots(xr_vector<uint32_t>& roots) const;
    bool enable_gpu_details(PFN_vkGetDeviceProcAddr get, const VkPhysicalDeviceLimits& limits, xr_string& error);
    bool enable_detail_interaction(VkPhysicalDevice physical, PFN_vkGetDeviceProcAddr get, const VkPhysicalDeviceLimits& limits, const FrameDispatch& dispatch,
        xr_string& error);
    bool record_detail_interaction(const FrameRecordingContext& frame, xr_string& error) const;

    void commit_detail_interaction() const
    {
        if (m_detail_interaction)
            m_detail_interaction->commit();
    }

    void commit_detail_generation(uint32_t slot) const;
    void discard_detail_generation() const;

    void discard_detail_interaction() const
    {
        if (m_detail_interaction)
            m_detail_interaction->reset_history();
    }

    void disable_detail_interaction() const
    {
        discard_detail_interaction();
        m_detail_interaction_failed = true;
    }

    struct DetailGroundSource
    {
        // Both pointers are null when cell_count is zero. A heightmap caller
        // must clear the output or supply valid dummy descriptor buffers.
        const BufferResource* cells{};
        const BufferResource* triangles{};
        uint32_t cell_count{}, width{}, height{};
        int32_t offset_x{}, offset_z{};
        uint64_t revision{};
    };

    // Host uploads are allowed only after this frame slot's fence. The same
    // immutable source buffers feed generation and the interaction heightmap.
    bool detail_ground_source(uint32_t frame_index, DetailGroundSource& source, xr_string& error) const;
    bool record_detail_cull(const FrameRecordingContext& frame, const float (&mvp)[16], xr_string& error, float wind_amplitude = 0.f) const;
    bool prepare_detail_shadows(const FrameRecordingContext& frame, float wind, const SunShadowReceivers* receivers, const xr_vector<LocalLightUniform>* lights,
        xr_string& error) const;
    bool record_detail_shadows(const FrameRecordingContext& frame, const DeferredPass& pass, const float (&projection)[16],
        uint32_t face = LOCAL_SHADOW_SLOTS * LOCAL_SHADOW_FACES) const;
    bool has_detail_shadow_face(uint32_t frame, uint32_t face) const;
    void prepare_details(const Fvector& camera_position, float max_distance = 40.f);
    bool record_details(const FrameRecordingContext& frame, const DeferredPass& pass, const float (&mvp)[16]) const;
    bool prepare_transparent_details(const FrameRecordingContext& frame, const float (&mvp)[16], float wind_amplitude = 0.f) const;
    bool append_transparent_details(uint32_t frame_index, xr_vector<TransparentDrawRef>& draws) const;
    bool record_transparent_detail_velocity(size_t draw_index, const FrameRecordingContext& frame, const ObjectVelocityPass& pass, const float (&current_mvp)[16],
        const float (&previous_mvp)[16], const DetailWindParameters& current_wind, const DetailWindParameters& previous_wind) const;
    bool record_transparent_detail(size_t draw_index, const FrameRecordingContext& frame, const DeferredPass& pass, const float (&mvp)[16]) const;
    bool record_sun_shadow(const FrameRecordingContext& frame, const DeferredPass& pass, const float (&sun_mvp)[16], bool include_static = true,
        bool include_trees = true, bool use_cluster_visibility = false, const SunShadowReceivers* receivers = nullptr,
        const xr_vector<uint32_t>* prepared_casters = nullptr) const;
    xr_shared_ptr<const VsmCasterScene> vsm_caster_scene() const;
    void destroy();

private:
    bool record_visual_node(size_t index, const FrameRecordingContext& frame, const DeferredPass& pass, const float (&mvp)[16], GeometryPhase phase,
        std::optional<float> root_lod, const LevelSphereFrustum* frustum, bool secondary_only, int priority_filter,
        const VisibilitySelection* visibility_selection, ForwardDraws* capture = nullptr) const;
    bool record_mesh(size_t index, const FrameRecordingContext& frame, const DeferredPass& pass, const float (&mvp)[16], GeometryPhase phase, float lod,
        SlideWindow window, bool allow_indirect, ForwardDraws* capture, VkBuffer filtered) const;
    bool record_velocity_node(size_t index, const FrameRecordingContext& frame, const ObjectVelocityPass& pass, const float (&current_mvp)[16],
        const float (&previous_mvp)[16], std::optional<float> root_lod, bool mark_base_geometry, const LevelSphereFrustum& frustum) const;
    void report_visual_record_failure(size_t visual, int32_t mesh, GeometryPhase phase, bool water, uint32_t indices, float lod, pcstr reason) const;

    struct MaterialData
    {
        struct TerrainRayLayer
        {
            xr_string diffuse, pbr, metallic, roughness, ao, bump, bump_aux, parallax;
        };

        xr_string visibility_cubemap;
        xr_string shader;
        xr_string lightmap_texture_name;
        LevelPassGraph pass_graph;
        std::array<WaveForm, 4> constant_waveforms{};
        TextureMatrixSet matrices;
        xr_string bump_texture;
        xr_string visibility_external_normal;
        xr_string visibility_detail_texture, visibility_detail_bump;
        xr_string pbr_texture, metallic_texture, roughness_texture, ao_texture;
        xr_string parallax_texture;
        xr_string ray_normal_texture;
        std::array<TerrainRayLayer, 4> terrain_ray_layers;
    };

    struct Mesh
    {
        xr_shared_ptr<MaterialData> material_data;
        BufferResource vertices, indices;
        VkBuffer packed_vertices{}, packed_indices{};
        VkIndexType index_type{ VK_INDEX_TYPE_UINT32 };
        uint32_t geometry_batch{ UINT32_MAX };
        bool visibility_rasterizable{};
        bool visibility_material_supported{};
        bool visibility_clamp{};
        float visibility_material_class{ 1.f / 3.f };
        float detail_radius{}, detail_wind_extent{};
        uint32_t first_vertex{}, first_index{};
        uint64_t vertex_bytes{}, index_bytes{};

        VkBuffer vertex_buffer() const
        {
            return packed_vertices ? packed_vertices : vertices.handle();
        }

        IndexBufferBinding index_buffer() const
        {
            return { packed_indices ? packed_indices : indices.handle(), index_type };
        }

        uint32_t index_count{};
        uint32_t visibility_first{}, visibility_count{};
        xr_vector<SlideWindow> windows;
        xr_vector<LevelCullBox> sun_shadow_bounds;
        VkDescriptorSet material{};
        bool owns_material{};
        uint32_t material_id{};
        SurfaceMode mode{ SurfaceMode::Opaque };
        bool secondary_opaque{};
        uint8_t priority{ 1 };
        int alpha_ref{ 128 };
        bool wallmark_multiply{};
        bool wallmark_blend{};
        bool glow_alpha_add{};
        bool fog{};
        bool lightmapped{};
        bool lod_atlas{};
        bool terrain{};
        bool surface{};
        bool single_detail{};
        bool environment{};
        bool laemb{};
        bool environment_constant{};
        mutable std::array<DeferredPass::GeometryPipelineRef, 2> geometry_pipeline_refs{};
        uint8_t tessellation{};
        uint32_t visibility_detail_mode{};
        uint32_t bump_mode{ 1 };
        float bump_height{ .05f };
        float terrain_scale{ 1.f };
        bool water{};
        bool glass{};
        bool tree{};
        bool tree_wave{};

        bool has_tree_velocity() const
        {
            return tree_wave && !secondary_opaque && (mode == SurfaceMode::Opaque || mode == SurfaceMode::AlphaTest);
        }

        bool emissive{};
        float tree_wind_extent{};
        bool depth_proxy{};
        xr_unique_ptr<Mesh> fast;
    };

    struct DetailBatch
    {
        BufferResource vertices, indices;
        uint32_t index_count{};
        uint32_t instance_count{};
    };

    VkDevice m_device{};
    LevelGameProfile m_profile{ LevelGameProfile::Unknown };
    VkPhysicalDeviceMemoryProperties m_memory{};
    VkCommandPool m_pool{};
    BufferUploadDispatch m_upload{};
    GameTextureFactory* m_textures{};
    DeferredPass* m_pass{};
    xr_vector<PendingBufferUpload> m_pending;

    struct GeometryBatch
    {
        BufferResource vertices, indices, compact_indices;
    };

    mutable xr_vector<GeometryBatch> m_geometry_batches;

    struct ShadowDrawGroup
    {
        xr_vector<VkDrawIndexedIndirectCommand> commands;
        uint32_t triangles{};
    };

    mutable std::array<BufferResource, FrameContext::FRAMES_IN_FLIGHT> m_shadow_commands;
    // Two groups per packed batch, one for each of its index streams.
    mutable xr_vector<ShadowDrawGroup> m_shadow_groups;
    BufferResource m_visibility_draw_entries;
    xr_vector<VisibilityMatrixRange> m_visibility_matrix_ranges;
    mutable xr_vector<visibility::DrawEntry> m_visibility_dynamic_entries;
    mutable std::array<BufferResource, FrameContext::FRAMES_IN_FLIGHT> m_visibility_frame_entries;
    xr_vector<VisibilityDrawRange> m_visibility_draw_ranges;
    xr_vector<VisibilityTexture> m_visibility_textures;
    xr_vector<xr_string> m_visibility_cubemaps;
    // CPU-authored indirect arguments use one fenced buffer per frame slot.
    // The command array is also storage-capable for the planned GPU culler.
    ClusterVisibility m_cluster_visibility;
    xr_vector<RayGeometryBatch> m_ray_batches;
    xr_vector<xr_vector<TextureMatrixSet>> m_ray_texture_matrices;
    xr_vector<xr_string> m_ray_texture_names;
    xr_vector<xr_string> m_ray_diffuse_texture_names;
    xr_vector<uint8_t> m_ray_diffuse_texture_linear;
    LevelRayScene m_ray_scene;
    xr_vector<Mesh> m_meshes;
    uint64_t m_mesh_geometry_bytes{};

    struct DetailPlacement
    {
        uint8_t model{};
        uint8_t baked_hemisphere{ 15 };
        float x{}, y{}, z{}, yaw{}, scale{};

        float hemisphere() const
        {
            return float(baked_hemisphere) / 15.f;
        }
    };

    DetailAssets m_details;
    xr_vector<Mesh> m_detail_meshes;
    xr_unordered_map<size_t, xr_vector<DetailPlacement>> m_detail_cache;
    static constexpr uint32_t DETAIL_SUN = LOCAL_SHADOW_SLOTS * LOCAL_SHADOW_FACES;

    struct DetailCasterCell
    {
        size_t index;
        std::bitset<DETAIL_SUN + 1> faces;
    };

    void collect_detail_shadow_cells(float distance, float wind, const SunShadowReceivers* receivers, const xr_vector<LocalLightUniform>* lights,
        xr_vector<DetailCasterCell>& indices) const;

    struct DetailShadowBatch
    {
        struct Range
        {
            uint32_t model, first, count;
        };

        BufferResource instances;
        std::array<xr_vector<Range>, DETAIL_SUN + 1> ranges;
        uint32_t count{};
    };

    mutable std::array<DetailShadowBatch, FrameContext::FRAMES_IN_FLIGHT> m_detail_shadow_batches;
    mutable xr_unordered_map<size_t, xr_vector<DetailPlacement>> m_detail_shadow_cache;
    float m_detail_spacing{};
    xr_vector<DetailPlacement> m_visible_details;
    // Each frame slot is reused only after FrameContext has waited on its fence.
    mutable std::array<xr_vector<DetailBatch>, FrameContext::FRAMES_IN_FLIGHT> m_detail_batches;

    struct GpuDetailBatch
    {
        BufferResource placements, instances, arguments;
        uint32_t count{};
    };

    xr_unique_ptr<DetailCullPass> m_detail_cull;
    xr_unique_ptr<DetailGeneratePass> m_detail_generate;
    xr_unique_ptr<DetailCellCullPass> m_detail_cell_cull;
    xr_unique_ptr<FrameImagePool> m_detail_interaction_pool;
    mutable xr_unique_ptr<DetailInteractionField> m_detail_interaction;
    xr_unique_ptr<DetailBendPass> m_detail_bend;
    mutable bool m_detail_interaction_failed{};
    std::array<float, 4> m_detail_generation_camera{};
    std::optional<Fvector> m_detail_streaming_origin;
    mutable bool m_detail_gpu_generation_failed{};
    bool m_detail_cache_gpu_only{};

    struct DetailPlacementInputs
    {
        uint64_t revision;
        uint32_t grid;
        float spacing, density;

        bool matches(const DetailPlacementInputs& other) const
        {
            return revision == other.revision && grid == other.grid && spacing == other.spacing && density == other.density;
        }
    };

    struct DetailGenerationFrame
    {
        BufferResource cells, triangles, placed, visible_cells, dispatch;
        xr_vector<uint32_t> uploaded_cell_ids;
        xr_vector<uint32_t> model_capacities;
        uint64_t ground_generation{};
        uint64_t source_revision{}, model_revision{};
        uint32_t model_grid{};
        std::optional<DetailPlacementInputs> placed_inputs, pending_inputs;
    };

    mutable std::array<DetailGenerationFrame, FrameContext::FRAMES_IN_FLIGHT> m_detail_generation_frames;
    mutable BufferResource m_detail_generation_prototypes;
    uint64_t m_detail_ground_generation{};
    xr_unordered_map<size_t, xr_vector<DetailGroundTriangle>> m_detail_ground_cache;
    xr_vector<DetailGenerateSlot> m_detail_generation_cells;
    xr_vector<DetailGroundTriangle> m_detail_generation_triangles;
    DetailGeneratePass::Parameters m_detail_generation_params;
    uint32_t m_detail_ground_cell_count{};
    bool record_generated_details(const FrameRecordingContext& frame, const float (&mvp)[16], xr_string& error, float wind_amplitude) const;

    mutable std::array<xr_vector<GpuDetailBatch>, FrameContext::FRAMES_IN_FLIGHT> m_gpu_detail_batches;
    mutable std::array<bool, FrameContext::FRAMES_IN_FLIGHT> m_gpu_detail_recorded{};

    mutable std::array<uint64_t, FrameContext::FRAMES_IN_FLIGHT> m_detail_signatures{};
    mutable std::array<BufferResource, FrameContext::FRAMES_IN_FLIGHT> m_transparent_detail_instances;

    struct TransparentDetailDraw
    {
        uint8_t model;
        uint32_t instance;
        float distance;
    };

    mutable std::array<xr_vector<TransparentDetailDraw>, FrameContext::FRAMES_IN_FLIGHT> m_transparent_detail_draws;
    xr_vector<LevelVisual> m_visuals;
    xr_vector<LevelCullSphere> m_cull_bounds;
    xr_vector<float> m_cull_wind_extents;

    enum : uint8_t
    {
        TreeVelocityPhase = 8,
        LodVelocityPhase = 16,
        IncompleteOccluderMask = 32
    };

    xr_vector<uint8_t> m_visual_phases;     // opaque 1, forward 2, secondary opaque 4, flags above
    xr_vector<uint8_t> m_visual_priorities; // ordinary transparent priority bits 1..3
    xr_vector<uint32_t> m_roots;
    mutable xr_shared_ptr<const VsmCasterScene> m_vsm_caster_scene;
    xr_vector<LevelSector> m_sectors;
    xr_vector<LevelPortal> m_portals;
    xr_vector<xr_unique_ptr<VulkanVisual>> m_visual_objects;
    xr_unordered_map<const IRenderVisual*, uint32_t> m_visual_indices;
    uint64_t m_revision{};
    WaterSurfaceMask m_water_surface;
    bool m_has_water{};
    mutable ResourceIssueCounter m_draw_failures;
};
} // namespace xray::render::vulkan
