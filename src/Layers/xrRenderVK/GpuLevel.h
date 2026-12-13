#pragma once
#include "WaterReflectionMath.h"

#include "BufferUpload.h"
#include "LevelRayScene.h"
#include "DeferredPass.h"
#include "EngineLevelModels.h"
#include "GameTextureFactory.h"
#include "TransparentDrawOrder.h"
#include "LevelPassGraph.h"
#include "LevelHierarchyBounds.h"
#include "HiZExclusions.h"
#include "ClusterIndexStats.h"
#include "ClusterPageStream.h"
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
#include <unordered_map>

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
    const std::vector<VisibilityDrawRange>& visibility_draw_ranges() const { return visibility_draw_ranges_; }
    struct VisibilityTexture { std::string name; bool lightmap; bool linear; bool clamp; };
    const std::vector<VisibilityTexture>& visibility_textures() const { return visibility_textures_; }
    const std::vector<std::string>& visibility_cubemaps() const { return visibility_cubemaps_; }
    bool visibility_draw_entries(uint32_t frame, VkDescriptorBufferInfo& entries,
        bool& host_written, std::string& error) const;
    VkDescriptorBufferInfo visibility_camera_commands(uint32_t frame) const
    { return cluster_visibility_.camera_commands(frame); }
    bool visibility_geometry(uint32_t batch, VkDescriptorBufferInfo& vertices, VkDescriptorBufferInfo& indices) const;
    void mark_visibility_draws(uint32_t visual, float lod, VisibilitySelection& selection) const;
    GpuLevel() = default;
    ~GpuLevel();
    GpuLevel(const GpuLevel &) = delete;
    GpuLevel &operator=(const GpuLevel &) = delete;

    bool load(IReader &level, VkDevice device, VkQueue queue, VkCommandPool pool,
              const VkPhysicalDeviceMemoryProperties &memory, const BufferUploadDispatch &upload,
              GameTextureFactory &textures, DeferredPass &pass, std::string &error,
              PFN_vkGetBufferDeviceAddress get_buffer_address = nullptr,
              PFN_vkGetDeviceProcAddr get_device_proc = nullptr,
              VkDeviceSize max_storage_buffer_range = 0, const PhysicalDevice* physical = nullptr);
    bool streams_cluster_pages() const { return bool(page_stream_); }
    void update_cluster_pages(uint32_t slot, const std::vector<ClusterPageView>& views) const;
    const std::vector<RayGeometryBatch>& ray_geometry_batches() const { return ray_batches_; }
    // Entries follow the same batch/geometry ordering as the RT metadata.
    const std::vector<std::vector<TextureMatrixSet>>& ray_texture_matrices() const { return ray_texture_matrices_; }
    const std::vector<std::string>& ray_texture_names() const { return ray_texture_names_; }
    const std::vector<std::string>& ray_diffuse_texture_names() const { return ray_diffuse_texture_names_; }
    const std::vector<uint8_t>& ray_diffuse_texture_linear() const { return ray_diffuse_texture_linear_; }
    // Call after load, while the graphics queue is idle with respect to this level.
    // A failed optional RT build leaves the raster level intact.
    bool build_ray_scene(VkQueue queue, const AccelerationStructureDispatch& dispatch,
        const VkPhysicalDeviceAccelerationStructurePropertiesKHR& properties, std::string& error);
    VkDeviceAddress ray_scene_address() const { return ray_scene_.address(); }
    const LevelRayScene& ray_scene() const { return ray_scene_; }
    bool record(const FrameRecordingContext &frame, const DeferredPass &pass, const float (&mvp)[16]) const;
    size_t reflection_surface_count() const { return reflection_surfaces_.size(); }
    std::optional<ReflectionPlane> reflection_plane(const float (&camera)[16], const float* eye,
        const WaterVisibility& visibility, std::optional<float> previous) const;
    void bound_reflection(FrameRecordingContext& frame, const float (&projection)[16], float height) const;
    bool record_reflection(const FrameRecordingContext& frame, const DeferredPass& pass,
        const float (&projection)[16], const float* eye) const;
    bool record_cluster_visibility(const FrameRecordingContext& frame, const float (&camera_mvp)[16],
        const float (&sun_mvp)[16], uint32_t shadow_height, std::string& error,
        const float* previous_mvp = nullptr, VkImage previous_hiz_image = VK_NULL_HANDLE,
        VkImageView previous_hiz = VK_NULL_HANDLE, VkSampler hiz_sampler = VK_NULL_HANDLE,
        const FrameImageSharing* previous_hiz_sharing = nullptr, uint32_t previous_hiz_levels = 0,
        bool hiz_valid = false) const;
    bool record_cluster_shadow_visibility(const FrameRecordingContext& frame,
        const float (&shadow_mvp)[16], std::string& error) const;
    uint32_t cluster_shadow_capacity(uint32_t frame) const { return cluster_visibility_.shadow_capacity(frame); }
    bool has_cluster_visibility() const { return cluster_visibility_.ready(); }
    bool record(const FrameRecordingContext &frame, const DeferredPass &pass, const float (&mvp)[16],
                GeometryPhase phase) const;
    bool record_visual(size_t index, const FrameRecordingContext &frame, const DeferredPass &pass,
                       const float (&mvp)[16], GeometryPhase phase = GeometryPhase::OpaqueAndAlphaTest, float lod = 1.f,
                       bool cull_static = true, bool secondary_only = false, int priority_filter = -1,
                       const VisibilitySelection* visibility_selection = nullptr, const LevelSphereFrustum* shared_frustum = nullptr) const;
    bool record_hud_visual(size_t index, const FrameRecordingContext &frame, const DeferredPass &pass,
                           const float (&mvp)[16], float lod = 1.f) const;
    bool record_object_velocity_visual(size_t index, const FrameRecordingContext& frame,
        const ObjectVelocityPass& pass, const float (&current_mvp)[16],
        const float (&previous_mvp)[16], float lod = 1.f, bool mark_base_geometry = true,
        const LevelSphereFrustum* shared_frustum = nullptr) const;
    bool supports_dynamic_occluder_mask(size_t visual) const;
    void collect_hiz_exclusions(size_t visual, const float* current, const float* previous,
        float wind, HiZExclusions& exclusions) const;
    bool record_tree_velocity(const FrameRecordingContext& frame, const ObjectVelocityPass& pass,
        const float (&current_mvp)[16], const float (&previous_mvp)[16],
        const TreeWindParameters& current_wind, const TreeWindParameters& previous_wind) const;
    bool record_detail_velocity(const FrameRecordingContext& frame, const ObjectVelocityPass& pass,
        const float (&current_mvp)[16], const float (&previous_mvp)[16],
        const DetailWindParameters& current_wind, const DetailWindParameters& previous_wind) const;
    size_t model_count() const
    {
        return meshes_.size();
    }
    bool retire_completed_uploads();
    void cluster_index_stats(ClusterIndexStats& stats) const;
    uint64_t geometry_bytes() const
    {
        uint64_t bytes = mesh_geometry_bytes_ + cluster_visibility_.bytes();
        for (const BufferResource& commands : cluster_draw_commands_)
            bytes += commands.size();
        return bytes;
    }
    size_t visual_count() const
    {
        return visuals_.size();
    }
    bool has_secondary_priority(size_t index) const
    {
        return index < visual_phases_.size() && (visual_phases_[index] & 4u) != 0;
    }
    bool has_transparent_priority(size_t index, uint8_t priority) const
    {
        return index < visual_priorities_.size() && priority < 8 && (visual_priorities_[index] & (1u << priority)) != 0;
    }
    bool has_water() const
    {
        return has_water_;
    }
    uint64_t revision() const
    {
        return revision_;
    }
    IRenderVisual *get_visual(size_t index) const;
    int find_visual_index(const IRenderVisual *visual) const;
    const LevelVisual *visual_node(size_t index) const;
    size_t camera_sector(const Fvector &position, const Fvector &direction, float geometry_distance,
                         size_t geometry_sector) const;
    bool visible_sector_roots(size_t camera_sector, const Fmatrix &view_projection, const Fvector &camera_position,
                              std::vector<uint32_t> &roots, std::vector<std::array<float, 4>>& openings) const;
    void all_level_roots(std::vector<uint32_t> &roots) const;
    bool enable_gpu_details(PFN_vkGetDeviceProcAddr get, const VkPhysicalDeviceLimits& limits, std::string& error);
    bool enable_detail_interaction(VkPhysicalDevice physical, PFN_vkGetDeviceProcAddr get,
        const VkPhysicalDeviceLimits& limits, const FrameDispatch& dispatch, std::string& error);
    bool record_detail_interaction(const FrameRecordingContext& frame, std::string& error) const;
    void commit_detail_interaction() const { if (detail_interaction_) detail_interaction_->commit(); }
    void commit_detail_generation(uint32_t slot) const;
    void discard_detail_generation() const;
    void discard_detail_interaction() const { if (detail_interaction_) detail_interaction_->reset_history(); }
    void disable_detail_interaction() const { discard_detail_interaction(); detail_interaction_failed_ = true; }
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
    bool detail_ground_source(uint32_t frame_index, DetailGroundSource& source, std::string& error) const;
    bool record_detail_cull(const FrameRecordingContext& frame, const float (&mvp)[16], std::string& error,
        float wind_amplitude = 0.f) const;
    bool prepare_detail_shadows(const FrameRecordingContext& frame, float wind, const SunShadowReceivers* receivers,
        const std::vector<LocalLightUniform>* lights, std::string& error) const;
    bool record_detail_shadows(const FrameRecordingContext& frame, const DeferredPass& pass,
        const float (&projection)[16], uint32_t face = LocalShadowSlots * LocalShadowFaces) const;
    bool has_detail_shadow_face(uint32_t frame, uint32_t face) const;
    void prepare_details(const Fvector &camera_position, float max_distance = 40.f);
    bool record_details(const FrameRecordingContext &frame, const DeferredPass &pass, const float (&mvp)[16]) const;
    bool prepare_transparent_details(const FrameRecordingContext &frame, const float (&mvp)[16],
                                     float wind_amplitude = 0.f) const;
    bool append_transparent_details(uint32_t frame_index, std::vector<TransparentDrawRef>& draws) const;
    bool record_transparent_detail_velocity(size_t draw_index, const FrameRecordingContext& frame,
        const ObjectVelocityPass& pass, const float (&current_mvp)[16], const float (&previous_mvp)[16],
        const DetailWindParameters& current_wind, const DetailWindParameters& previous_wind) const;
    bool record_transparent_detail(size_t draw_index, const FrameRecordingContext &frame, const DeferredPass &pass,
                                   const float (&mvp)[16]) const;
    bool record_sun_shadow(const FrameRecordingContext &frame, const DeferredPass &pass,
                           const float (&sun_mvp)[16], bool include_static = true, bool include_trees = true,
                           bool use_cluster_visibility = false, const SunShadowReceivers* receivers = nullptr,
                           const std::vector<uint32_t>* prepared_casters = nullptr) const;
    std::shared_ptr<const VsmCasterScene> vsm_caster_scene() const;
    void destroy();

  private:
    bool record_visual(size_t index, const FrameRecordingContext& frame, const DeferredPass& pass,
        const float (&mvp)[16], GeometryPhase phase, float lod, const LevelSphereFrustum* frustum,
        bool secondary_only, int priority_filter, const VisibilitySelection* visibility_selection) const;
    bool record_object_velocity_visual(size_t index, const FrameRecordingContext& frame, const ObjectVelocityPass& pass,
        const float (&current_mvp)[16], const float (&previous_mvp)[16], float lod, bool mark_base_geometry,
        const LevelSphereFrustum& frustum) const;
    void report_visual_record_failure(size_t visual, int32_t mesh, GeometryPhase phase, bool water, uint32_t indices,
                                      float lod, const char *reason) const;
    struct Mesh
    {
        struct TerrainRayLayer
        {
            std::string diffuse, pbr, metallic, roughness, ao, bump, bump_aux, parallax;
        };
        BufferResource vertices, indices;
        VkBuffer packed_vertices{}, packed_indices{};
        VkIndexType index_type{VK_INDEX_TYPE_UINT32};
        uint32_t geometry_batch{UINT32_MAX};
        bool visibility_rasterizable{};
        bool visibility_material_supported{};
        bool visibility_clamp{};
        std::string visibility_cubemap;
        float visibility_material_class{1.f / 3.f};
        float detail_radius{}, detail_wind_extent{};
        uint32_t first_vertex{}, first_index{};
        uint64_t vertex_bytes{}, index_bytes{};
        uint64_t cluster_index_bytes{};
        VkBuffer vertex_buffer() const
        {
            return packed_vertices ? packed_vertices : vertices.handle();
        }
        IndexBufferBinding index_buffer() const
        {
            return {packed_indices ? packed_indices : indices.handle(), index_type};
        }
        uint32_t index_count{};
        uint32_t cluster_first_index{};
        uint32_t cluster_first_draw_command{};
        uint32_t cluster_cull_group_first{}, cluster_cull_group_count{};
        uint32_t cluster_cull_cluster_first{}, cluster_cull_cluster_count{};
        VkBuffer packed_cluster_indices{};
        ClusterLodData cluster_lod;
        struct ClusterWindow
        {
            ClusterLodData data;
            uint32_t first_index{};
            uint32_t index_count{};
            uint32_t first_draw_command{};
            uint32_t cull_group_first{}, cull_group_count{};
            uint32_t cull_cluster_first{}, cull_cluster_count{};
            bool visibility_rasterizable{};
        };
        std::vector<ClusterWindow> cluster_lod_windows;
        size_t cluster_index_count() const
        {
            size_t count = cluster_lod.indices.size();
            for (const ClusterWindow& window : cluster_lod_windows)
                count += window.data.indices.size();
            return count;
        }
        bool has_cluster_lod() const
        {
            if (!cluster_lod.clusters.empty()) return true;
            return std::any_of(cluster_lod_windows.begin(), cluster_lod_windows.end(),
                [](const ClusterWindow& window) { return !window.data.clusters.empty(); });
        }
        std::vector<SlideWindow> windows;
        std::vector<LevelCullBox> sun_shadow_bounds;
        VkDescriptorSet material{};
        bool owns_material{};
        uint32_t material_id{};
        std::string shader;
        SurfaceMode mode{SurfaceMode::Opaque};
        bool secondary_opaque{};
        uint8_t priority{1};
        int alpha_ref{128};
        bool wallmark_multiply{};
        bool wallmark_blend{};
        bool glow_alpha_add{};
        bool fog{};
        bool lightmapped{};
        std::string lightmap_texture_name;
        bool lod_atlas{};
        bool terrain{};
        bool surface{};
        bool single_detail{};
        bool environment{};
        bool laemb{};
        bool environment_constant{};
        LevelPassGraph pass_graph;
        mutable std::array<DeferredPass::GeometryPipelineRef, 2> geometry_pipeline_refs{};
        std::array<WaveForm, 4> constant_waveforms{};
        TextureMatrixSet matrices;
        uint8_t tessellation{};
        std::string bump_texture;
        std::string visibility_external_normal;
        std::string visibility_detail_texture, visibility_detail_bump;
        uint32_t visibility_detail_mode{};
        std::string pbr_texture, metallic_texture, roughness_texture, ao_texture;
        std::string parallax_texture;
        std::string ray_normal_texture;
        std::array<TerrainRayLayer, 4> terrain_ray_layers;
        uint32_t bump_mode{1};
        float bump_height{.05f};
        float terrain_scale{1.f};
        bool water{};
        bool glass{};
        bool tree{};
        bool tree_wave{};
        bool has_tree_velocity() const
        {
            return tree_wave && !secondary_opaque &&
                (mode == SurfaceMode::Opaque || mode == SurfaceMode::AlphaTest);
        }
        bool emissive{};
        float tree_wind_extent{};
        bool depth_proxy{};
        std::unique_ptr<Mesh> fast;
    };
    struct DetailBatch
    {
        BufferResource vertices, indices;
        uint32_t index_count{};
        uint32_t instance_count{};
    };
    VkDevice device_{};
    LevelGameProfile profile_{LevelGameProfile::Unknown};
    VkPhysicalDeviceMemoryProperties memory_{};
    VkCommandPool pool_{};
    BufferUploadDispatch upload_{};
    GameTextureFactory *textures_{};
    DeferredPass *pass_{};
    std::vector<PendingBufferUpload> pending_;
    struct GeometryBatch
    {
        BufferResource vertices, indices, compact_indices, cluster_indices;
        std::unique_ptr<ClusterPageCache> cache;
    };
    mutable std::vector<GeometryBatch> geometry_batches_;
    std::unique_ptr<ClusterPageStream> page_stream_;
    struct ShadowDrawGroup
    {
        std::vector<VkDrawIndexedIndirectCommand> commands;
        uint32_t triangles{};
    };
    mutable std::array<BufferResource, FrameContext::FramesInFlight> sun_shadow_commands_;
    // Two groups per packed batch, one for each of its index streams.
    mutable std::vector<ShadowDrawGroup> sun_shadow_groups_;
    BufferResource visibility_draw_entries_;
    std::vector<VisibilityMatrixRange> visibility_matrix_ranges_;
    mutable std::vector<visibility::DrawEntry> visibility_dynamic_entries_;
    mutable std::array<BufferResource, FrameContext::FramesInFlight> visibility_frame_entries_;
    std::vector<VisibilityDrawRange> visibility_draw_ranges_;
    std::vector<VisibilityTexture> visibility_textures_;
    std::vector<std::string> visibility_cubemaps_;
    // CPU-authored indirect arguments use one fenced buffer per frame slot.
    // The command array is also storage-capable for the planned GPU culler.
    mutable std::array<BufferResource, FrameContext::FramesInFlight> cluster_draw_commands_;
    uint32_t cluster_draw_command_count_{};
    ClusterVisibility cluster_visibility_;
    std::vector<RayGeometryBatch> ray_batches_;
    std::vector<std::vector<TextureMatrixSet>> ray_texture_matrices_;
    std::vector<std::string> ray_texture_names_;
    std::vector<std::string> ray_diffuse_texture_names_;
    std::vector<uint8_t> ray_diffuse_texture_linear_;
    LevelRayScene ray_scene_;
    std::vector<Mesh> meshes_;
    uint64_t mesh_geometry_bytes_{};
    struct DetailPlacement
    {
        uint8_t model{};
        uint8_t baked_hemisphere{15};
        float x{}, y{}, z{}, yaw{}, scale{};

        float hemisphere() const { return float(baked_hemisphere) / 15.f; }
    };
    DetailAssets details_;
    std::vector<Mesh> detail_meshes_;
    std::unordered_map<size_t, std::vector<DetailPlacement>> detail_cache_;
    static constexpr uint32_t DetailSun = LocalShadowSlots * LocalShadowFaces;
    struct DetailCasterCell
    {
        size_t index;
        std::bitset<DetailSun + 1> faces;
    };
    void collect_detail_shadow_cells(float distance, float wind, const SunShadowReceivers* receivers,
        const std::vector<LocalLightUniform>* lights, std::vector<DetailCasterCell>& indices) const;
    struct DetailShadowBatch
    {
        struct Range { uint32_t model, first, count; };
        BufferResource instances;
        std::array<std::vector<Range>, DetailSun + 1> ranges;
        uint32_t count{};
    };
    mutable std::array<DetailShadowBatch, FrameContext::FramesInFlight> detail_shadow_batches_;
    mutable std::unordered_map<size_t, std::vector<DetailPlacement>> detail_shadow_cache_;
    float detail_spacing_{};
    std::vector<DetailPlacement> visible_details_;
    // Each frame slot is reused only after FrameContext has waited on its fence.
    mutable std::array<std::vector<DetailBatch>, FrameContext::FramesInFlight> detail_batches_;
    struct GpuDetailBatch { BufferResource placements, instances, arguments; uint32_t count{}; };
    std::unique_ptr<DetailCullPass> detail_cull_;
    std::unique_ptr<DetailGeneratePass> detail_generate_;
    std::unique_ptr<DetailCellCullPass> detail_cell_cull_;
    std::unique_ptr<FrameImagePool> detail_interaction_pool_;
    mutable std::unique_ptr<DetailInteractionField> detail_interaction_;
    std::unique_ptr<DetailBendPass> detail_bend_;
    mutable bool detail_interaction_failed_{};
    std::array<float, 4> detail_generation_camera_{};
    std::optional<Fvector> detail_streaming_origin_;
    mutable bool detail_gpu_generation_failed_{};
    bool detail_cache_gpu_only_{};
    struct DetailPlacementInputs
    {
        uint64_t revision;
        uint32_t grid;
        float spacing, density;

        bool matches(const DetailPlacementInputs& other) const
        {
            return revision == other.revision && grid == other.grid &&
                spacing == other.spacing && density == other.density;
        }
    };
    struct DetailGenerationFrame
    {
        BufferResource cells, triangles, placed, visible_cells, dispatch;
        std::vector<uint32_t> uploaded_cell_ids;
        std::vector<uint32_t> model_capacities;
        uint64_t ground_generation{};
        uint64_t source_revision{}, model_revision{};
        uint32_t model_grid{};
        std::optional<DetailPlacementInputs> placed_inputs, pending_inputs;
    };
    mutable std::array<DetailGenerationFrame, FrameContext::FramesInFlight> detail_generation_frames_;
    mutable BufferResource detail_generation_prototypes_;
    uint64_t detail_ground_generation_{};
    std::unordered_map<size_t, std::vector<DetailGroundTriangle>> detail_ground_cache_;
    std::vector<DetailGenerateSlot> detail_generation_cells_;
    std::vector<DetailGroundTriangle> detail_generation_triangles_;
    DetailGeneratePass::Parameters detail_generation_params_;
    uint32_t detail_ground_cell_count_{};
    bool record_generated_details(const FrameRecordingContext& frame, const float (&mvp)[16], std::string& error,
        float wind_amplitude) const;

    mutable std::array<std::vector<GpuDetailBatch>, FrameContext::FramesInFlight> gpu_detail_batches_;
    mutable std::array<bool, FrameContext::FramesInFlight> gpu_detail_recorded_{};

    mutable std::array<uint64_t, FrameContext::FramesInFlight> detail_signatures_{};
    mutable std::array<BufferResource, FrameContext::FramesInFlight> transparent_detail_instances_;
    struct TransparentDetailDraw
    {
        uint8_t model;
        uint32_t instance;
        float distance;
    };
    mutable std::array<std::vector<TransparentDetailDraw>, FrameContext::FramesInFlight> transparent_detail_draws_;
    std::vector<LevelVisual> visuals_;
    std::vector<LevelCullSphere> cull_bounds_;
    std::vector<float> cull_wind_extents_;
    enum : uint8_t { TreeVelocityPhase = 8, LodVelocityPhase = 16, IncompleteOccluderMask = 32 };
    std::vector<uint8_t> visual_phases_;     // opaque 1, forward 2, secondary opaque 4, flags above
    std::vector<uint8_t> visual_priorities_; // ordinary transparent priority bits 1..3
    std::vector<uint32_t> roots_;
    mutable std::shared_ptr<const VsmCasterScene> vsm_caster_scene_;
    std::vector<LevelSector> sectors_;
    std::vector<LevelPortal> portals_;
    std::vector<std::unique_ptr<VulkanVisual>> visual_objects_;
    std::unordered_map<const IRenderVisual *, uint32_t> visual_indices_;
    uint64_t revision_{};
    bool has_water_{};
    std::vector<uint32_t> reflection_surfaces_;
    mutable ResourceIssueCounter draw_failures_;
};
} // namespace xray::render::vulkan
