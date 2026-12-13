#include "xrEngine/stdafx.h"
#include "GpuLevel.h"
#include "VisibilityTerrain.h"
#include "MaterialTextureRequests.h"
#include "WaterVisibility.h"
#include "ObjectVelocityPass.h"
#include "TangentBasis.h"
#include "DetailInstance.h"
#include "xrEngine/GrassInteractionCollector.h"
#include "DeferredShaderFactory.h"
#include "LevelLightmap.h"
#include "VulkanSettings.h"
#include "VsmPageRender.h"
#include "PackedLevelGeometry.h"
#include "ClusterLodSelection.h"
#include "LevelVisibility.h"
#include "ReceiverBounds.h"
#include "VulkanVisual.h"
#include "SpecialVisuals.h"
#include "SlidingWindows.h"
#include "ModelTessellation.h"
#include "ShadowStability.h"
#include "DetailShadowCells.h"
#include "xrEngine/device.h"
#if defined(XR_PLATFORM_ANDROID)
#include "xrEngine/x_ray.h"
#endif
#include "xrEngine/IGame_Level.h"
#include "xrCDB/xr_area.h"
#include "xrCDB/Intersect.hpp"
#include "xrMaterialSystem/GameMtlLib.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <charconv>
#include <limits>
#include <unordered_set>
#if defined(XR_PLATFORM_ANDROID)
#include <unistd.h>
#endif

namespace xray::render::vulkan
{
namespace
{
const char* legacy_surface_fragment(std::string_view fragment)
{
    static constexpr std::pair<std::string_view, const char*> variants[]{
        {"vk\\level_opaque.ps", "vk\\level_opaque_legacy_maps.ps"},
        {"vk\\level_lightmap.ps", "vk\\level_lightmap_legacy_maps.ps"},
        {"vk\\level_detail.ps", "vk\\level_detail_legacy_maps.ps"},
        {"vk\\level_detail_cutout.ps", "vk\\level_detail_cutout_legacy_maps.ps"},
        {"vk\\level_detail_unlit_cutout.ps", "vk\\level_detail_unlit_cutout_legacy_maps.ps"},
        {"vk\\level_detail_unlit.ps", "vk\\level_detail_unlit_legacy_maps.ps"},
        {"vk\\level_cutout.ps", "vk\\level_cutout_legacy_maps.ps"},
        {"vk\\level_lightmap_cutout.ps", "vk\\level_lightmap_cutout_legacy_maps.ps"},
    };
    for (const auto& [source, legacy] : variants)
        if (source == fragment)
            return legacy;
    return nullptr;
}

bool matches_surface_fragment(std::string_view actual, const char* original)
{
    const char* legacy = legacy_surface_fragment(original);
    return actual == original || (legacy && actual == legacy);
}
}

bool GpuLevel::visibility_draw_entries(uint32_t frame, VkDescriptorBufferInfo& result,
    bool& host_written, std::string& error) const
{
    result = {};
    host_written = false;
    if (visibility_matrix_ranges_.empty())
    {
        result = {visibility_draw_entries_.handle(), 0, visibility_draw_entries_.size()};
        return result.buffer != VK_NULL_HANDLE;
    }
    if (frame >= visibility_frame_entries_.size() || visibility_dynamic_entries_.empty())
    {
        error = "invalid animated visibility frame";
        return false;
    }
    if (!update_visibility_material_matrices(visibility_dynamic_entries_, visibility_matrix_ranges_,
            Device.fTimeGlobal, reinterpret_cast<const float*>(&Device.mView)))
    {
        error = "invalid animated visibility material transform";
        return false;
    }
    auto& buffer = visibility_frame_entries_[frame];
    for (const auto& range : visibility_matrix_ranges_)
    {
        if (!range.count) continue;
        const VkDeviceSize offset = VkDeviceSize(range.first) * sizeof(visibility::DrawEntry);
        if (!buffer.write(offset, visibility_dynamic_entries_.data() + range.first,
                size_t(range.count) * sizeof(visibility::DrawEntry), error))
            return false;
    }
    result = {buffer.handle(), 0, buffer.size()};
    host_written = true;
    error.clear();
    return true;
}
namespace
{
#if defined(XR_PLATFORM_ANDROID)
unsigned long long descriptor_number(VkDescriptorSet set)
{
    uint64_t bits = 0;
    static_assert(sizeof(set) <= sizeof(bits));
    std::memcpy(&bits, &set, sizeof(set));
    return static_cast<unsigned long long>(bits);
}
size_t current_rss_kib()
{
    FILE *statm = std::fopen("/proc/self/statm", "r");
    if (!statm)
        return 0;
    unsigned long total = 0, resident = 0;
    const bool parsed = std::fscanf(statm, "%lu %lu", &total, &resident) == 2;
    std::fclose(statm);
    const long page_size = sysconf(_SC_PAGESIZE);
    return parsed && page_size > 0 ? size_t(resident) * size_t(page_size) / 1024 : 0;
}
#endif
float lod_billboard_alpha(const LevelVisual& visual, VkExtent2D extent, float fov,
    const Fvector& camera_position)
{
    if (visual.type != 6 || visual.bounds[9] <= 0.f || !extent.width || !extent.height)
        return 0.f;
    const auto& bounds = visual.bounds;
    const float radius = bounds[9];
    std::array<float, 3> half_extents{(bounds[3] - bounds[0]) * .5f,
        (bounds[4] - bounds[1]) * .5f, (bounds[5] - bounds[2]) * .5f};
    std::sort(half_extents.begin(), half_extents.end());
    const float ratio = std::clamp(half_extents[1] / radius, 0.f, 1.f);
    const float factor = (2.f / 3.14159265f) *
        (std::asin(ratio) + ratio * std::sqrt(1.f - ratio * ratio));
    const float dx = bounds[6] - camera_position.x;
    const float dy = bounds[7] - camera_position.y;
    const float dz = bounds[8] - camera_position.z;
    const float fov_scale = 90.f / std::max(fov, 1.f);
    const float screen_area = radius * factor / std::max(dx * dx + dy * dy + dz * dz, 1e-6f) *
        float(extent.width) * float(extent.height) * fov_scale * fov_scale * .75f;
    if (screen_area < 3.5f * 3.5f)
        return -1.f;
    constexpr float near_area = (64.f / 3.f) * (64.f / 3.f);
    constexpr float far_area = (48.f / 3.f) * (48.f / 3.f);
    return std::clamp((near_area - screen_area) / (near_area - far_area), 0.f, 1.f);
}

ClusterLodSelection select_cluster_lod(const ClusterLodData& lod_data,
    const FrameRecordingContext& frame, const float (&mvp)[16], const Fvector& camera, float fov)
{
    const std::array<float, 3> camera_position{camera.x, camera.y, camera.z};
    return select_cluster_lod(lod_data, frame.extent, mvp, nullptr, camera_position, fov);
}

FrameRecordingContext::ShadowLodView shadow_lod_view(const FrameRecordingContext& frame)
{
    return frame.shadow_lod_view.value_or(FrameRecordingContext::ShadowLodView{
        {Device.vCameraPosition.x, Device.vCameraPosition.y, Device.vCameraPosition.z}, Device.fFOV});
}

std::string lightmap_texture(const std::string &textures, const MaterialDefinition &definition)
{
    const std::string &cls = definition.class_name;
    if (cls != "LM      " && cls != "LM_AREF " && cls != "BmmD    " && cls != "BmmDold " && cls != "LmBmmD  " &&
        cls != "LmEbB   " && cls != "LaEmB   ")
        return {};
    return select_level_lightmap(textures, cls == "LaEmB   ");
}
} // namespace
GpuLevel::~GpuLevel()
{
    destroy();
}

bool GpuLevel::visibility_geometry(uint32_t batch_index, VkDescriptorBufferInfo& vertices,
    VkDescriptorBufferInfo& indices) const
{
    vertices = {};
    indices = {};
    if (batch_index >= geometry_batches_.size())
        return false;
    const auto& batch = geometry_batches_[batch_index];
    if (!batch.vertices.handle() || !batch.cluster_indices.handle())
        return false;
    vertices = {batch.vertices.handle(), 0, batch.vertices.size()};
    indices = {batch.cluster_indices.handle(), 0, batch.cluster_indices.size()};
    return true;
}

void GpuLevel::mark_visibility_draws(uint32_t index, float lod, VisibilitySelection& selection) const
{
    if (index >= visuals_.size())
        return;
    const auto& visual = visuals_[index];
    if (visual.type == 6)
        return;
    for (uint32_t child : visual.children)
    {
        if (child >= visuals_.size())
            continue;
        const auto& bounds = visuals_[child].bounds;
        const float dx = bounds[6] - Device.vCameraPosition.x;
        const float dy = bounds[7] - Device.vCameraPosition.y;
        const float dz = bounds[8] - Device.vCameraPosition.z;
        mark_visibility_draws(child, lod_for_distance(bounds[9], dx * dx + dy * dy + dz * dz), selection);
    }
    if (visual.mesh < 0 || size_t(visual.mesh) >= meshes_.size())
        return;
    const auto& mesh = meshes_[visual.mesh];
    const size_t window_index = select_slide_window_index(mesh.windows, lod);
    const auto* window = window_index < mesh.cluster_lod_windows.size() ? &mesh.cluster_lod_windows[window_index] : nullptr;
    if (!(window ? window->visibility_rasterizable : mesh.visibility_rasterizable))
        return;
    const uint32_t first_draw = window ? window->first_draw_command : mesh.cluster_first_draw_command;
    const uint32_t count = window ? window->cull_cluster_count : mesh.cluster_cull_cluster_count;
    selection.select(first_draw, count);
}

bool GpuLevel::build_ray_scene(VkQueue queue, const AccelerationStructureDispatch& dispatch,
    const VkPhysicalDeviceAccelerationStructurePropertiesKHR& properties, std::string& error)
{
    return ray_scene_.build(device_, queue, pool_, memory_, upload_, pending_, ray_batches_,
        dispatch, properties, error);
}

void GpuLevel::report_visual_record_failure(size_t visual, int32_t mesh, GeometryPhase phase, bool water,
                                            uint32_t indices, float lod, const char *reason) const
{
    const std::string cause = reason ? reason : "unknown";
    const Mesh *resource = mesh >= 0 && size_t(mesh) < meshes_.size() ? &meshes_[mesh] : nullptr;
    const std::string material_id = resource ? std::to_string(resource->material_id) : "unknown";
    const std::string key = "profile=" + std::string(level_profile_name(profile_)) +
                            " visual=" + std::to_string(visual) + " material=" + material_id + " shader='" +
                            (resource ? resource->shader : "unknown") + "' mesh=" + std::to_string(mesh) +
                            " phase=" + std::to_string(static_cast<int>(phase)) + " reason=" + cause;
    if (!draw_failures_.record(key))
        return;
    Msg("! [renderer-vulkan] profile=%s file=$level$/level.geom visual=%zu material=%s shader='%s' mesh=%d phase=%d "
        "water=%d indices=%u lod=%.3f reason=%s (repeats summarized on unload)",
        level_profile_name(profile_), visual, material_id.c_str(), resource ? resource->shader.c_str() : "unknown",
        mesh, static_cast<int>(phase), water ? 1 : 0, indices, lod, cause.c_str());
}

bool GpuLevel::load(IReader &level, VkDevice device, VkQueue queue, VkCommandPool pool,
                    const VkPhysicalDeviceMemoryProperties &memory, const BufferUploadDispatch &upload,
                    GameTextureFactory &textures, DeferredPass &pass, std::string &error,
                    PFN_vkGetBufferDeviceAddress get_buffer_address,
                    PFN_vkGetDeviceProcAddr get_device_proc, VkDeviceSize max_storage_buffer_range,
                    const PhysicalDevice* physical)
{
    if (!device || !queue || !pool)
    {
        error = "Vulkan level requires a device and command pool";
        return false;
    }
    textures.invalidate_metadata();
    LevelModelData models;
    if (!load_engine_level_models(level, models, error))
        return false;
    Msg("[renderer-vulkan] level.geometry decoded models=%zu materials=%zu visuals=%zu", models.models.size(),
        models.materials.size(), models.visuals.size());
    // The export build audits every material before the first GPU upload.
    // One unsupported blender must not hide the rest of the level's material
    // requirements in the next device log.
    if (std::strstr(Core.Params, "-vk_export_shaders_xr"))
    {
        size_t unsupported = 0;
        for (size_t id = 0; id < models.materials.size(); ++id)
        {
            const auto &material = models.materials[id];
            if (material.shader.empty() && material.textures.empty())
                continue; // Reserved table slot.
            SurfaceMode mode{};
            std::string issue;
            if (!textures.surface_mode(material.shader, material.textures, mode, issue, nullptr, nullptr, false, false,
                                       true))
            {
                ++unsupported;
                Msg("! [renderer-vulkan] level.material.audit id=%zu shader='%s' textures='%s': %s", id,
                    material.shader.c_str(), material.textures.c_str(), issue.c_str());
            }
        }
        Msg("[renderer-vulkan] level.material.audit total=%zu unsupported=%zu", models.materials.size(), unsupported);
    }
    DetailAssets details;
    Msg("[renderer-vulkan] level.details decoding");
    if (!load_engine_detail_assets(details, error))
        return false;
    Msg("[renderer-vulkan] level.details decoded prototypes=%zu", details.prototypes.size());
    // Portal data is an optimization input. If an old or incomplete level
    // omits it, the renderer uses the complete root list rather than hiding
    // geometry based on partial visibility information.
    std::string visibility_error;
    if (!load_engine_level_visibility(level, models, visibility_error))
        Msg("! Vulkan: level visibility data unavailable (%s); rendering all level roots", visibility_error.c_str());
    GpuLevel prepared;
    prepared.device_ = device;
    prepared.profile_ = models.profile;
    prepared.memory_ = memory;
    prepared.pool_ = pool;
    prepared.upload_ = upload;
    prepared.textures_ = &textures;
    prepared.pass_ = &pass;
    prepared.visuals_ = std::move(models.visuals);
    prepared.roots_ = std::move(models.roots);
    prepared.sectors_ = std::move(models.sectors);
    prepared.portals_ = std::move(models.portals);
    const auto upload_start = std::chrono::steady_clock::now();
    std::chrono::steady_clock::duration material_time{}, pipeline_time{};
    size_t uploaded_models = 0;
    size_t legacy_surface_materials = 0;
    const bool specialize_level_materials = !Core.Params || !std::strstr(Core.Params, "-vk-generic-level-materials");
    [[maybe_unused]] bool prefer_device_local = true;
    [[maybe_unused]] bool direct_upload = true;
    const auto upload_geometry = [&](const void *data, size_t bytes, VkBufferUsageFlags usage,
                                     BufferResource &destination) -> bool {
#if defined(XR_PLATFORM_ANDROID)
        if (direct_upload)
        {
            constexpr auto mapped = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            if (prefer_device_local)
            {
                // Static draws benefit from local memory even though the buffers are mapped once for loading.
                VkResult allocation{};
                if (destination.initialize(device, bytes, usage, mapped | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                        memory, upload.buffer, error, true, 0, &allocation))
                    return destination.write(0, data, bytes, error);
                if (allocation != VK_ERROR_OUT_OF_DEVICE_MEMORY &&
                    error != "no Vulkan memory type satisfies the buffer requirements")
                    return false;
                prefer_device_local = false;
                Msg("[renderer-vulkan] level.geometry mapped device-local memory unavailable; trying host-visible memory");
            }
            if (destination.initialize(device, bytes, usage, mapped, memory, upload.buffer, error, true))
                return destination.write(0, data, bytes, error);
            if (error != "no Vulkan memory type satisfies the buffer requirements")
                return false;
            direct_upload = false;
            Msg("[renderer-vulkan] level.geometry host-visible buffers unavailable; using staging uploads");
        }
#endif
        return upload_buffer(device, queue, pool, memory, upload, data, bytes, usage, destination, prepared.pending_,
                             error, true);
    };
    PackedLevelGeometry packing;
    std::vector<Mesh *> awaiting_batch;
    std::unordered_map<std::string, uint32_t> ray_texture_slots;
    std::unordered_map<std::string, uint32_t> ray_diffuse_texture_slots;
    std::unordered_map<uint32_t, const Mesh *> material_cache;
    std::unordered_set<uint16_t> reported_multiply;
    const auto flush_geometry = [&]() -> bool {
        if (awaiting_batch.empty())
            return true;
        GeometryBatch batch;
        constexpr VkBufferUsageFlags geometry_storage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        const VkBufferUsageFlags ray_input = get_buffer_address ?
            VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR : 0;
        if (!upload_geometry(packing.vertices.data(), packing.vertices.size() * sizeof(LevelVertex),
                             VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | geometry_storage | ray_input, batch.vertices))
            return false;
        if (!packing.indices.empty() &&
            !upload_geometry(packing.indices.data(), packing.indices.size() * sizeof(uint32_t),
                             VK_BUFFER_USAGE_INDEX_BUFFER_BIT | geometry_storage | ray_input, batch.indices))
            return false;
        if (!packing.compact_indices.empty())
        {
            // Keep staging copies aligned without changing any mesh offset.
            if (packing.compact_indices.size() % 2)
                packing.compact_indices.push_back(0);
            if (!upload_geometry(packing.compact_indices.data(), packing.compact_indices.size() * sizeof(uint16_t),
                                 VK_BUFFER_USAGE_INDEX_BUFFER_BIT, batch.compact_indices))
                return false;
        }
        if (!packing.cluster_indices.empty())
        {
            uint64_t allowance = packing.cluster_indices.size();
            if (physical)
            {
                const auto budget = physical->memory_budget();
                uint64_t available = 0;
                bool known = false;
                for (uint32_t i = 0; i < memory.memoryHeapCount; ++i)
                    if ((memory.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) && budget[i].known())
                    {
                        available = std::max<uint64_t>(available, budget[i].available());
                        known = true;
                    }
                // Leave room for the next packed geometry upload.
                if (known)
                    allowance = std::min<uint64_t>(allowance,
                        (available - std::min<uint64_t>(available, PackedLevelGeometry::TargetBytes)) / sizeof(uint32_t));
            }
            if (const char* value = std::getenv("XRAY_VK_CLUSTER_BATCH_BYTES"))
            {
                uint64_t bytes{};
                const auto* end = value + std::strlen(value);
                const auto parsed = std::from_chars(value, end, bytes);
                if (parsed.ec == std::errc{} && parsed.ptr == end)
                    allowance = std::min<uint64_t>(allowance, bytes / sizeof(uint32_t));
            }
            if (allowance < packing.cluster_indices.size())
            {
                std::vector<std::pair<ClusterLodData*, uint32_t>> sources;
                for (auto* mesh : awaiting_batch)
                {
                    if (!mesh->cluster_lod.pages.empty())
                        sources.emplace_back(&mesh->cluster_lod, mesh->cluster_first_index);
                    for (auto& window : mesh->cluster_lod_windows)
                        if (!window.data.pages.empty())
                            sources.emplace_back(&window.data, window.first_index);
                }
                uint32_t pinned = 0;
                for (const auto& source : sources)
                    for (const auto& page : source.first->pages)
                        if (!page.parent_count) pinned += page.index_count;
                const auto capacity = std::max(pinned, uint32_t(allowance));
                if (pinned && capacity < packing.cluster_indices.size())
                {
                    auto cache = std::make_unique<ClusterPageCache>(capacity);
                    std::vector<uint32_t> roots;
                    roots.reserve(pinned);
                    bool valid = true;
                    for (auto& source : sources)
                        if (!cache->add(*source.first, packing.cluster_indices.data() + source.second, roots))
                        {
                            valid = false;
                            break;
                        }
                    BufferResource mapped;
                    constexpr auto flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
                    std::string issue;
                    if (valid && mapped.initialize(device, VkDeviceSize(capacity) * sizeof(uint32_t),
                            VK_BUFFER_USAGE_INDEX_BUFFER_BIT, flags, memory, upload.buffer, issue, true) &&
                        mapped.write(0, roots.data(), roots.size() * sizeof(uint32_t), issue))
                    {
                        batch.cluster_indices = std::move(mapped);
                        batch.cache = std::move(cache);
                        if (!prepared.page_stream_)
                            prepared.page_stream_ = std::make_unique<ClusterPageStream>();
                    }
                    else
                    {
                        for (auto& source : sources)
                        {
                            source.first->physical_indices.clear();
                            source.first->reachable.clear();
                        }
                    }
                }
            }
        }
        if (!packing.cluster_indices.empty() && !batch.cache &&
            !upload_geometry(packing.cluster_indices.data(), packing.cluster_indices.size() * sizeof(uint32_t),
                             VK_BUFFER_USAGE_INDEX_BUFFER_BIT | geometry_storage, batch.cluster_indices))
            return false;
        RayGeometryBatch ray_batch;
        std::vector<TextureMatrixSet> ray_matrices;
        if (get_buffer_address)
        {
            VkBufferDeviceAddressInfo info{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
            info.buffer = batch.vertices.handle();
            const VkDeviceAddress vertices = get_buffer_address(device, &info);
            info.buffer = batch.indices.handle();
            const VkDeviceAddress indices = get_buffer_address(device, &info);
            if (!vertices || !indices)
            {
                error = "level ray geometry device address unavailable";
                wait_for_buffer_uploads(device, pool, upload, prepared.pending_);
                return false;
            }
            for (const Mesh* mesh : awaiting_batch)
            {
                if (mesh->depth_proxy || mesh->tree || mesh->water || mesh->lod_atlas ||
                    mesh->wallmark_multiply || mesh->wallmark_blend ||
                    mesh->mode == SurfaceMode::Transparent)
                    continue;
                RayIndexedMesh input{};
                input.vertices = vertices;
                input.indices = indices;
                input.first_vertex = mesh->first_vertex;
                input.vertex_count = static_cast<uint32_t>(mesh->vertex_bytes / sizeof(LevelVertex));
                input.first_index = mesh->first_index;
                input.index_count = mesh->index_count;
                input.vertex_stride = sizeof(LevelVertex);
                input.opaque = mesh->mode == SurfaceMode::Opaque;
                VkAccelerationStructureGeometryKHR geometry{};
                uint32_t count = 0;
                std::string issue;
                if (!make_ray_triangle_geometry(input, geometry, count, issue))
                {
                    Msg("! [renderer-vulkan] level ray geometry material=%u skipped: %s",
                        mesh->material_id, issue.c_str());
                    continue;
                }
                ray_batch.geometries.push_back(geometry);
                ray_batch.primitive_counts.push_back(count);
                ray_batch.material_ids.push_back(mesh->material_id);
                ray_batch.alpha_cutoffs.push_back(input.opaque ? 0.f : float(mesh->alpha_ref) / 255.f);
                uint32_t texture_slot = UINT32_MAX;
                uint32_t diffuse_texture_slot = UINT32_MAX;
                std::string diffuse_name;
                if (mesh->material_id < models.materials.size())
                {
                    const std::string& list = models.materials[mesh->material_id].textures;
                    const size_t comma = list.find(',');
                    std::string diffuse = list.substr(0, comma);
                    while (!diffuse.empty() && std::isspace(static_cast<unsigned char>(diffuse.back())))
                        diffuse.pop_back();
                    const size_t first = diffuse.find_first_not_of(" \t");
                    if (first != std::string::npos) diffuse.erase(0, first);
                    if (!diffuse.empty())
                    {
                        diffuse_name = diffuse;
                        const auto [diffuse_slot, diffuse_inserted] = ray_diffuse_texture_slots.emplace("C:" + diffuse,
                            static_cast<uint32_t>(prepared.ray_diffuse_texture_names_.size()));
                        if (diffuse_inserted)
                        {
                            prepared.ray_diffuse_texture_names_.push_back(diffuse);
                            prepared.ray_diffuse_texture_linear_.push_back(0);
                        }
                        diffuse_texture_slot = diffuse_slot->second;
                        if (!input.opaque)
                        {
                            const auto [slot, inserted] = ray_texture_slots.emplace(diffuse,
                                static_cast<uint32_t>(prepared.ray_texture_names_.size()));
                            if (inserted) prepared.ray_texture_names_.push_back(diffuse);
                            texture_slot = slot->second;
                        }
                    }
                }
                ray_batch.texture_slots.push_back(texture_slot);
                ray_batch.diffuse_texture_slots.push_back(diffuse_texture_slot);
                uint32_t pbr_slot = UINT32_MAX;
                if (!mesh->pbr_texture.empty())
                {
                    const auto [slot, inserted] = ray_diffuse_texture_slots.emplace("L:" + mesh->pbr_texture,
                        static_cast<uint32_t>(prepared.ray_diffuse_texture_names_.size()));
                    if (inserted)
                    {
                        prepared.ray_diffuse_texture_names_.push_back(mesh->pbr_texture);
                        prepared.ray_diffuse_texture_linear_.push_back(1);
                    }
                    pbr_slot = slot->second;
                }
                ray_batch.pbr_texture_slots.push_back(pbr_slot);
                auto acquire_linear_slot = [&](const std::string& name) -> uint32_t {
                    if (name.empty()) return UINT32_MAX;
                    const auto [slot, inserted] = ray_diffuse_texture_slots.emplace("L:" + name,
                        static_cast<uint32_t>(prepared.ray_diffuse_texture_names_.size()));
                    if (inserted)
                    {
                        prepared.ray_diffuse_texture_names_.push_back(name);
                        prepared.ray_diffuse_texture_linear_.push_back(1);
                    }
                    return slot->second;
                };
                ray_batch.metallic_texture_slots.push_back(acquire_linear_slot(mesh->metallic_texture));
                ray_batch.roughness_texture_slots.push_back(acquire_linear_slot(mesh->roughness_texture));
                ray_batch.ao_texture_slots.push_back(acquire_linear_slot(mesh->ao_texture));
                uint32_t normal_slot = UINT32_MAX;
                if (!mesh->ray_normal_texture.empty())
                {
                    const auto [slot, inserted] = ray_diffuse_texture_slots.emplace("L:" + mesh->ray_normal_texture,
                        static_cast<uint32_t>(prepared.ray_diffuse_texture_names_.size()));
                    if (inserted)
                    {
                        prepared.ray_diffuse_texture_names_.push_back(mesh->ray_normal_texture);
                        prepared.ray_diffuse_texture_linear_.push_back(1);
                    }
                    normal_slot = slot->second;
                }
                ray_batch.normal_texture_slots.push_back(normal_slot);
                uint32_t normal_aux_slot = UINT32_MAX;
                if (!mesh->ray_normal_texture.empty() && mesh->bump_mode >= 2)
                {
                    const std::string aux_name = mesh->ray_normal_texture + "#";
                    const auto [slot, inserted] = ray_diffuse_texture_slots.emplace("L:" + aux_name,
                        static_cast<uint32_t>(prepared.ray_diffuse_texture_names_.size()));
                    if (inserted)
                    {
                        prepared.ray_diffuse_texture_names_.push_back(aux_name);
                        prepared.ray_diffuse_texture_linear_.push_back(1);
                    }
                    normal_aux_slot = slot->second;
                }
                ray_batch.normal_aux_texture_slots.push_back(normal_aux_slot);
                std::array<uint32_t, 33> terrain_slots;
                terrain_slots.fill(UINT32_MAX);
                if (mesh->terrain && !diffuse_name.empty())
                {
                    auto acquire_color_slot = [&](const std::string& name) -> uint32_t {
                        if (name.empty()) return UINT32_MAX;
                        const auto [slot, inserted] = ray_diffuse_texture_slots.emplace("C:" + name,
                            static_cast<uint32_t>(prepared.ray_diffuse_texture_names_.size()));
                        if (inserted)
                        {
                            prepared.ray_diffuse_texture_names_.push_back(name);
                            prepared.ray_diffuse_texture_linear_.push_back(0);
                        }
                        return slot->second;
                    };
                    terrain_slots[0] = acquire_linear_slot(diffuse_name + "_mask");
                    for (size_t layer = 0; layer < mesh->terrain_ray_layers.size(); ++layer)
                    {
                        const auto& source = mesh->terrain_ray_layers[layer];
                        terrain_slots[1 + layer] = acquire_color_slot(source.diffuse);
                        terrain_slots[5 + layer] = acquire_linear_slot(source.pbr);
                        terrain_slots[9 + layer] = acquire_linear_slot(source.metallic);
                        terrain_slots[13 + layer] = acquire_linear_slot(source.roughness);
                        terrain_slots[17 + layer] = acquire_linear_slot(source.ao);
                        terrain_slots[21 + layer] = acquire_linear_slot(source.bump);
                        terrain_slots[25 + layer] = acquire_linear_slot(source.bump_aux);
                        terrain_slots[29 + layer] = acquire_linear_slot(source.parallax);
                    }
                }
                else if (!mesh->terrain)
                    terrain_slots[28] = acquire_linear_slot(mesh->parallax_texture);
                ray_batch.terrain_texture_slots.push_back(terrain_slots);
                ray_batch.terrain_scales.push_back(mesh->terrain ? mesh->terrain_scale : 1.f);
                ray_batch.parallax_heights.push_back(mesh->bump_height);
                ray_batch.material_flags.push_back(mesh->emissive ? RayMaterialEmissive : 0u);
                ray_matrices.push_back(mesh->matrices);
            }
        }
        const VkBuffer vertices = batch.vertices.handle();
        const VkBuffer indices = batch.indices.handle();
        const VkBuffer compact_indices = batch.compact_indices.handle();
        const VkBuffer cluster_indices = batch.cluster_indices.handle();
        const auto batch_index = static_cast<uint32_t>(prepared.geometry_batches_.size());
        prepared.geometry_batches_.push_back(std::move(batch));
        prepared.ray_batches_.push_back(std::move(ray_batch));
        prepared.ray_texture_matrices_.push_back(std::move(ray_matrices));
        for (Mesh *mesh : awaiting_batch)
        {
            mesh->geometry_batch = batch_index;
            mesh->packed_vertices = vertices;
            mesh->packed_indices = mesh->index_type == VK_INDEX_TYPE_UINT16 ? compact_indices : indices;
            if (mesh->has_cluster_lod())
                mesh->packed_cluster_indices = cluster_indices;
        }
        awaiting_batch.clear();
        packing.reset();
        return true;
    };
    const auto append_geometry = [&](const LevelModel& model, Mesh& mesh) -> bool {
        // Ray hit shaders read the original uint32 indices using device addresses.
        const bool compact = !get_buffer_address && PackedLevelGeometry::fits_compact_indices(model);
        if (packing.would_flush(model, mesh.cluster_index_count(), compact) && !flush_geometry())
            return false;
        if (!packing.append(model, mesh.first_vertex, mesh.first_index, error, compact))
            return false;
        mesh.index_type = compact ? VK_INDEX_TYPE_UINT16 : VK_INDEX_TYPE_UINT32;
        mesh.index_bytes = model.indices.size() * (compact ? sizeof(uint16_t) : sizeof(uint32_t));
        if (!mesh.tessellation && (mesh.mode == SurfaceMode::Opaque || mesh.mode == SurfaceMode::AlphaTest))
            mesh.sun_shadow_bounds = sun_shadow_index_bounds(model);
        return true;
    };
    struct MaterialPlan
    {
        std::string diffuse, lightmap, detail, environment;
        TerrainMaterialTextures terrain;
        SurfaceParameters surface{};
        std::array<std::string, SurfaceMaterialTextureCount> names;
        uint32_t terrain_flags{}, surface_flags{};
        bool clamp{}, atlas{};
    };
    MaterialTextureRequests requests;
    std::unordered_map<uint32_t, MaterialPlan> plans;
    const auto variant_key = [](const LevelModel& model) {
        return uint32_t(model.material) | (uint32_t(model.lod_pairs) << 16) | (uint32_t(model.tree) << 17);
    };
    constexpr const char* terrain_fragment = "vk\\level_terrain.ps";
    constexpr const char* legacy_terrain_fragment = "vk\\level_terrain_legacy.ps";
    constexpr const char* flat_base_terrain = "vk\\level_terrain_no_base_bump.ps";
    const auto describe_material = [&](const LevelModel& model, Mesh& mesh, MaterialPlan& plan) -> bool {
        const auto& material = models.materials[model.material];
        const auto material_start = std::chrono::steady_clock::now();
        SurfaceMode mode;
        int blend_mode = -1;
        uint32_t material_flags = 0;
        TerrainMaterialTextures terrain;
        MaterialDefinition definition;
        if (!textures.surface_mode(material.shader, material.textures, mode, error, &mesh.alpha_ref, &blend_mode, false,
                                   false, true, false, &material_flags, &terrain, &definition))
        {
            error = "level material id=" + std::to_string(model.material) + " (" + material.shader + "/" +
                    material.textures + "): " + error;
            return false;
        }
        Msg("[renderer-vulkan] level.material id=%u shader='%s' textures='%s' mode=%u priority=%u blend=%d "
            "flags=0x%x lightmap-uv=%d",
            model.material, material.shader.c_str(), material.textures.c_str(), unsigned(mode),
            definition.priority, blend_mode, material_flags, model.lightmap_uv);
        if ((blend_mode == 3 || blend_mode == 4 || blend_mode == 6) && reported_multiply.insert(model.material).second)
            Msg("[renderer-vulkan] level.multiply material=%u shader='%s' textures='%s' blend=%d flags=0x%x",
                model.material, material.shader.c_str(), material.textures.c_str(), blend_mode, material_flags);
        if (definition.class_name == "MODELEbB")
        {
            error = "level material id=" + std::to_string(model.material) + " shader='" + material.shader +
                    "' class='MODELEbB' requires OGF model geometry";
            return false;
        }
        if (definition.class_name == "LaEmB   " && mode != SurfaceMode::Opaque)
        {
            error = "level material id=" + std::to_string(model.material) + " shader='" + material.shader +
                    "' class='LaEmB' requires opaque two-pass rendering";
            return false;
        }
        std::string lightmap = lightmap_texture(material.textures, definition);
        const size_t comma = material.textures.find(',');
        const std::string diffuse = material.textures.substr(0, comma);
        std::string detail_texture = definition.detail_texture;
        GameTextureFactory::DetailMetadata metadata;
        const bool implicit_detail = definition.class_name == "LM      " || definition.class_name == "LM_AREF " ||
                                     definition.class_name == "V       " || definition.class_name == "V_AREF  ";
        if (!textures.texture_detail_metadata(diffuse, metadata, error))
        {
            error =
                "level material id=" + std::to_string(model.material) + " shader='" + material.shader + "': " + error;
            return false;
        }
        if (implicit_detail && (metadata.diffuse || metadata.normal))
            detail_texture = metadata.texture;
        mesh.secondary_opaque = definition.priority >= 2 && definition.mode == SurfaceMode::Opaque;
        mesh.priority = definition.priority;
        if (mesh.secondary_opaque)
            mode = SurfaceMode::Transparent;
        if (mode == SurfaceMode::Transparent && !mesh.secondary_opaque && detail_texture.empty() &&
            definition.class_name != "LmEbB   ")
            lightmap.clear();
        if ((terrain.enabled || !definition.detail_texture.empty() || definition.class_name == "LmEbB   " ||
             definition.class_name == "LaEmB   ") &&
            lightmap.empty())
        {
            error = "level material id=" + std::to_string(model.material) + " shader='" + material.shader +
                    "' requires lightmap texture slot 1: " + material.textures;
            return false;
        }
        if (!detail_texture.empty() && mode == SurfaceMode::AlphaTest && lightmap.empty() &&
            definition.class_name != "V_AREF  ")
        {
            error = "level material id=" + std::to_string(model.material) + " shader='" + material.shader +
                    "': cutout detail requires lightmap texture slot 1";
            return false;
        }
        if (!lightmap.empty() && !model.lightmap_uv && !terrain.enabled)
        {
            error = "level lightmap material has no TEXCOORD1: " + material.textures;
            return false;
        }
        mesh.wallmark_multiply = blend_mode == 6;
        mesh.wallmark_blend = definition.role == MaterialDefinition::Role::WallmarkBlend;
        mesh.glow_alpha_add = blend_mode == 5;
        mesh.emissive = definition.emissive;
        mesh.fog = definition.class_name == "S_SET   " && definition.pass.fog;
        mesh.laemb = definition.class_name == "LaEmB   ";
        mesh.environment = definition.class_name == "LmEbB   " || mesh.laemb;
        if (mesh.environment && !mesh.laemb) mesh.visibility_cubemap = definition.environment_texture;
        mesh.environment_constant = definition.has_environment_constant;
        mesh.constant_waveforms = definition.constant_waveforms;
        mesh.matrices = definition.matrices;
        mesh.tessellation = tessellation_enabled ? definition.tessellation : 0;
        mesh.bump_texture = metadata.bump_texture;
        mesh.visibility_external_normal = metadata.external_normal_texture;
        mesh.bump_mode = metadata.bump_mode;
        mesh.bump_height = metadata.bump_height;
        mesh.lightmapped = !lightmap.empty();
        mesh.lightmap_texture_name = lightmap;
        mesh.terrain = terrain.enabled;
        if (!mesh.terrain)
        {
            mesh.parallax_texture = metadata.parallax_texture;
            mesh.pbr_texture = metadata.pbr_texture;
            mesh.metallic_texture = metadata.metallic_texture;
            mesh.roughness_texture = metadata.roughness_texture;
            mesh.ao_texture = metadata.ao_texture;
        }
        if (mode != SurfaceMode::Transparent)
            mesh.ray_normal_texture = metadata.bump_mode >= 2 ? metadata.bump_texture : metadata.external_normal_texture;
        // The four-channel impl pass ignores the serialized Detail map/Name;
        // slot 2 belongs to its mask, slots 3–6 to R2-R/G/B/A.
        mesh.single_detail = !detail_texture.empty() && !mesh.terrain;
        mesh.visibility_detail_texture = mesh.single_detail ? detail_texture : std::string{};
        mesh.water = mode == SurfaceMode::Transparent && definition.role == MaterialDefinition::Role::Water;
        mesh.glass = false;
        prepared.has_water_ |= mesh.water;
        const uint16_t roles = (metadata.bump_mode >= 2 ? BumpRole | BumpAuxRole | GlossRole : 0u) |
                               (!metadata.external_normal_texture.empty() || metadata.normal ? NormalRole : 0u);
        if (mesh.secondary_opaque)
            mesh.pass_graph = secondary_opaque_level_graph(roles, mesh.lightmapped, mesh.single_detail);
        else if (!build_render_pass_graph(LevelPassSelection{mode, mesh.lightmapped, mesh.terrain, mesh.single_detail,
                                                             mesh.environment, mesh.laemb, mesh.wallmark_multiply,
                                                             mesh.glow_alpha_add, mesh.fog, roles,
                                                             definition.class_name == "S_SET   " &&
                                                                     definition.role != MaterialDefinition::Role::Lod
                                                                 ? blend_mode
                                                                 : -1,
                                                             definition.object_lod || model.tree},
                                          mesh.pass_graph, error))
        {
            error =
                "level / material id=" + std::to_string(model.material) + " shader='" + material.shader + "': " + error;
            return false;
        }
        if (mesh.wallmark_blend)
            mesh.pass_graph.passes[0].fragment = "vk\\wallmark_blended.ps";
        mesh.tree_wave = model.tree && definition.class_name == "D_TREE  " && !definition.object_lod;
        if (mesh.tree_wave) mesh.pass_graph.passes[0].vertex = "vk\\level_tree_w.vs";
        if (mesh.terrain)
            mesh.terrain_scale = metadata.scale;
        if (mesh.single_detail)
            mesh.terrain_scale = metadata.scale;
        std::string water_normal;
        if (mesh.water && !mesh.glass)
        {
            water_normal = metadata.external_normal_texture;
            string_path path;
            // The stock water blender shares this normal map across its surface materials.
            constexpr pcstr stock_water_normal = "water\\water_normal";
            if (water_normal.empty() && FS.exist(path, "$game_textures$", stock_water_normal, ".dds"))
                water_normal = stock_water_normal;
        }
        const bool surface_roles = !model.lod_pairs && definition.role != MaterialDefinition::Role::Lod &&
            (!water_normal.empty() || metadata.bump_mode >= 2 || metadata.normal || !metadata.external_normal_texture.empty() ||
             metadata.material != 1 || metadata.material_weight != 0.f || mesh.terrain ||
             (!mesh.pbr_texture.empty() || !mesh.metallic_texture.empty() ||
              !mesh.roughness_texture.empty() || !mesh.ao_texture.empty() ||
              !metadata.parallax_texture.empty()) ||
             definition.emissive);
        mesh.surface = surface_roles;
        mesh.visibility_clamp = definition.class_name == "S_SET   " && definition.pass.clamp &&
            (surface_roles || (!mesh.lightmapped && !mesh.single_detail && !mesh.terrain && !mesh.environment));
        mesh.visibility_material_supported = true;
        mesh.visibility_material_class = std::clamp((float(metadata.material) + metadata.material_weight) / 3.f, 0.f, 1.f);
        uint32_t terrain_map_flags = 0u;
        uint32_t surface_map_flags = 0u;
        if (surface_roles)
        {
            auto& names = plan.names;
            names.fill(diffuse);
            names[1] = lightmap.empty() ? diffuse : lightmap;
            if (mesh.environment)
                names[2] = definition.environment_texture;
            if (mesh.terrain)
            {
                names[2] = diffuse + "_mask";
                for (size_t channel = 0; channel < 4; ++channel)
                {
                    names[3 + channel] = terrain.detail[channel];
                    GameTextureFactory::DetailMetadata channel_metadata;
                    if (!textures.texture_detail_metadata(terrain.detail[channel], channel_metadata, error))
                        return false;
                    auto& ray_layer = mesh.terrain_ray_layers[channel];
                    ray_layer.diffuse = terrain.detail[channel];
                    ray_layer.pbr = channel_metadata.pbr_texture;
                    ray_layer.metallic = channel_metadata.metallic_texture;
                    ray_layer.roughness = channel_metadata.roughness_texture;
                    ray_layer.ao = channel_metadata.ao_texture;
                    ray_layer.parallax = channel_metadata.parallax_texture;
                    if (channel_metadata.bump_mode >= 2)
                    {
                        ray_layer.bump = channel_metadata.bump_texture;
                        ray_layer.bump_aux = channel_metadata.bump_texture + "#";
                        names[11 + channel] = channel_metadata.bump_texture;
                        names[16 + channel] = channel_metadata.bump_texture + "#";
                        terrain_map_flags |= 1u << channel;
                    }
                    if (!channel_metadata.pbr_texture.empty())
                    {
                        names[20 + channel] = channel_metadata.pbr_texture;
                        terrain_map_flags |= 1u << (4 + channel);
                    }
                    if (!channel_metadata.metallic_texture.empty())
                    {
                        names[24 + channel] = channel_metadata.metallic_texture;
                        terrain_map_flags |= 1u << (8 + channel);
                    }
                    if (!channel_metadata.roughness_texture.empty())
                    {
                        names[28 + channel] = channel_metadata.roughness_texture;
                        terrain_map_flags |= 1u << (12 + channel);
                    }
                    if (!channel_metadata.ao_texture.empty())
                    {
                        names[32 + channel] = channel_metadata.ao_texture;
                        terrain_map_flags |= 1u << (16 + channel);
                    }
                    if (!channel_metadata.parallax_texture.empty())
                    {
                        names[37 + channel] = channel_metadata.parallax_texture;
                        terrain_map_flags |= 1u << (20 + channel);
                    }
                }
            }
            if (mesh.single_detail)
            {
                for (size_t slot = 2; slot <= 6; ++slot)
                    names[slot] = detail_texture;
            }
            if (metadata.bump_mode >= 2)
            {
                names[7] = metadata.bump_texture;
                names[8] = metadata.bump_texture + "#";
            }
            if (!metadata.external_normal_texture.empty())
                names[15] = metadata.external_normal_texture;
            surface_map_flags = metadata.external_normal_texture.empty() ? 0u : SurfaceMapExternalNormal;
            if (!water_normal.empty())
            {
                names[15] = water_normal;
                surface_map_flags |= SurfaceMapExternalNormal;
            }
            if (!mesh.terrain)
            {
                if (!metadata.parallax_texture.empty())
                {
                    names[36] = metadata.parallax_texture;
                    surface_map_flags |= SurfaceMapParallax;
                }
                if (!mesh.pbr_texture.empty())
                {
                    names[19] = mesh.pbr_texture;
                    surface_map_flags |= SurfaceMapPackedPbr;
                }
                if (!mesh.metallic_texture.empty())
                {
                    names[16] = mesh.metallic_texture;
                    surface_map_flags |= SurfaceMapMetallic;
                }
                if (!mesh.roughness_texture.empty())
                {
                    names[17] = mesh.roughness_texture;
                    surface_map_flags |= SurfaceMapRoughness;
                }
                if (!mesh.ao_texture.empty())
                {
                    names[18] = mesh.ao_texture;
                    surface_map_flags |= SurfaceMapAo;
                }
            }
            auto& surface = plan.surface;
            surface.bump_mode = float(metadata.bump_mode >= 2 ? metadata.bump_mode : 0);
            surface.external_normal = float(surface_map_flags);
            surface.material = float(metadata.material);
            surface.material_weight = metadata.material_weight;
            surface.bump_height = metadata.bump_height;
            surface.emissive = definition.emissive ? 1.f : 0.f;
            if (mesh.environment)
                surface.terrain_bump = metadata.scale;
            if (mesh.terrain)
            {
                surface.terrain_bump = float(terrain_map_flags);
                // Bits 0 through 3 are the legacy bump layers. Any other
                // map needs the full terrain shader.
                auto& fragment = mesh.pass_graph.passes[0].fragment;
                if ((terrain_map_flags & ~0xFu) == 0 && fragment == terrain_fragment)
                    fragment = pass.compact_materials() && metadata.bump_mode < 2 ?
                        flat_base_terrain : legacy_terrain_fragment;
            }
            if (metadata.normal && (mesh.single_detail || mesh.environment))
            {
                GameTextureFactory::DetailMetadata detail_metadata;
                const std::string normal_detail = mesh.environment ? metadata.texture : detail_texture;
                if (!textures.texture_detail_metadata(normal_detail, detail_metadata, error))
                    return false;
                if (mesh.environment)
                    names[3] = normal_detail;
                names[9] = detail_metadata.bump_mode >= 2 ? detail_metadata.bump_texture : normal_detail + "_bump";
                names[10] = names[9] + "#";
                surface.detail_normal = metadata.diffuse ? 2.f : 1.f;
                if (mesh.single_detail)
                {
                    mesh.visibility_detail_bump = names[9];
                    mesh.visibility_detail_mode = metadata.diffuse ? 2u : 1u;
                }
            }
            requests.surface(names, surface);
        }
        plan.diffuse = diffuse;
        plan.lightmap = lightmap;
        plan.detail = detail_texture;
        plan.environment = definition.environment_texture;
        plan.terrain = terrain;
        plan.clamp = definition.class_name == "S_SET   " && definition.pass.clamp;
        plan.atlas = definition.role == MaterialDefinition::Role::Lod;
        plan.terrain_flags = terrain_map_flags;
        plan.surface_flags = surface_map_flags;
        mesh.mode = mode;
        if (model.lod_pairs)
        {
            requests.add(diffuse, true);
            requests.add(diffuse + "_nm", true);
        }
        if (!surface_roles)
        {
            requests.add(diffuse, plan.atlas && lightmap.empty() && !mesh.single_detail && !mesh.environment);
            requests.add(lightmap);
            if (mesh.single_detail) requests.add(detail_texture);
            if (mesh.environment) requests.add(plan.environment);
        }
        material_time += std::chrono::steady_clock::now() - material_start;
        return true;
    };
    prepared.meshes_.resize(models.models.size());
    for (size_t index = 0; index < models.models.size(); ++index)
    {
        const auto& model = models.models[index];
        if (model.material >= models.materials.size())
        {
            error = "invalid Vulkan level material index";
            return false;
        }
        auto [it, first] = plans.try_emplace(variant_key(model));
        if (first && !describe_material(model, prepared.meshes_[index], it->second))
            return false;
    }
    for (const DetailPrototype& prototype : details.prototypes)
    {
        GameTextureFactory::DetailMetadata metadata;
        if (!textures.texture_detail_metadata(prototype.texture, metadata, error))
            return false;
        requests.add(prototype.texture);
        if (metadata.diffuse)
            requests.add(metadata.texture);
        if (metadata.bump_mode >= 2)
        {
            requests.add(metadata.bump_texture);
            requests.add(metadata.bump_texture + "#");
        }
        if (metadata.normal)
        {
            GameTextureFactory::DetailMetadata detail;
            if (!textures.texture_detail_metadata(metadata.texture, detail, error))
                return false;
            const auto bump = detail.bump_mode >= 2 ? detail.bump_texture : metadata.texture + "_bump";
            requests.add(bump);
            requests.add(bump + "#");
        }
        for (const auto* map : {&metadata.external_normal_texture, &metadata.parallax_texture,
                &metadata.pbr_texture, &metadata.metallic_texture, &metadata.roughness_texture, &metadata.ao_texture})
            requests.add(*map, false, true);
    }
    if (vulkan_detailed_diagnostics())
        Msg("[renderer-vulkan] level.texture requests=%zu variants=%zu", requests.items().size(), plans.size());
    textures.begin_level_requests(requests);
    struct LevelRequestScope
    {
        GameTextureFactory& factory;
        ~LevelRequestScope() { factory.end_level_requests(); }
    } request_scope{textures};
    const auto upload_mesh = [&](LevelModel &model, Mesh &mesh) -> bool {
        if (prepared.pending_.size() >= 128 && !wait_for_buffer_uploads(device, pool, upload, prepared.pending_))
        {
            error = "Vulkan level geometry upload batch did not complete";
            return false;
        }
        if (model.material >= models.materials.size() || model.vertices.empty() || model.indices.empty() ||
            model.indices.size() > std::numeric_limits<uint32_t>::max())
        {
            error = "invalid or empty Vulkan level model";
            return false;
        }
        const auto &material = models.materials[model.material];
        mesh.material_id = model.material;
        mesh.shader = material.shader;
        const auto tessellate = [&]() -> bool
        {
            if (mesh.tree_wave && (mesh.lightmapped || !pack_tree_wind_attributes(model)))
            {
                error = "tree wind requires unused lightmap coordinates and matching rigidity values";
                return false;
            }
            if (mesh.wallmark_multiply || mesh.wallmark_blend)
                offset_level_wallmark(model);
            if (model.lod_pairs) return true;
            if (!mesh.tessellation)
            {
                prepare_tangent_basis(model.vertices, model.indices);
                return true;
            }
            const HeightField *height = nullptr;
            if (mesh.tessellation & 2)
            {
                if (mesh.bump_mode < 2 || mesh.bump_texture.empty())
                {
                    error = "level HM tessellation requires a bump auxiliary texture";
                    return false;
                }
                if (!textures.height_field(mesh.bump_texture + "#", height, error))
                    return false;
            }
            if (!tessellate_level(model, mesh.tessellation, height, mesh.bump_height, error))
                return false;
            prepare_tangent_basis(model.vertices, model.indices);
            return true;
        };
        const auto prepare_cluster_lod = [&]() {
            if (!Core.Params || !std::strstr(Core.Params, "-vk-cluster-dag"))
                return;
            const LevelClusterLodEligibility eligibility{model.lod_pairs, mesh.tree,
                mesh.tree && !mesh.tree_wave, mesh.water, mesh.glass,
                mesh.lod_atlas, mesh.depth_proxy,
                mesh.wallmark_multiply, mesh.wallmark_blend, mesh.mode, &mesh.pass_graph};
            if (!supports_level_cluster_lod(eligibility))
                return;
            std::string cluster_error;
            if (model.windows.empty())
            {
                if (!build_cluster_lod(model, mesh.cluster_lod, cluster_error))
                {
                    Msg("! [renderer-vulkan] cluster DAG bake skipped material=%u vertices=%zu indices=%zu: %s",
                        mesh.material_id, model.vertices.size(), model.indices.size(), cluster_error.c_str());
                    return;
                }
            }
            else
            {
                mesh.cluster_lod_windows.reserve(model.windows.size());
                for (const SlideWindow& source_window : model.windows)
                {
                    SlideWindow cluster_window = source_window;
                    // Tessellation replaces the progressive vertex stream with
                    // per-triangle vertices; the authored active-vertex limit
                    // no longer describes the tessellated indices.
                    if (mesh.tessellation)
                        cluster_window.vertex_count = 0;
                    Mesh::ClusterWindow window;
                    if (!build_cluster_lod(model, cluster_window, window.data, cluster_error) ||
                        (source_window.index_count && window.data.indices.empty()))
                    {
                        if (cluster_error.empty())
                            cluster_error = "progressive level window produced no cluster indices";
                        mesh.cluster_lod_windows.clear();
                        Msg("! [renderer-vulkan] cluster DAG window bake skipped material=%u: %s",
                            mesh.material_id, cluster_error.c_str());
                        return;
                    }
                    mesh.cluster_lod_windows.push_back(std::move(window));
                }
            }
            mesh.cluster_index_bytes = mesh.cluster_index_count() * sizeof(uint32_t);
        };
        const auto append_cluster_indices = [&]() -> bool {
            if (!mesh.cluster_lod_windows.empty())
            {
                for (Mesh::ClusterWindow& window : mesh.cluster_lod_windows)
                {
                    if (!append_packed_cluster_indices(packing.cluster_indices, window.data,
                            window.first_index, window.index_count, error))
                        return false;
                }
                return true;
            }
            uint32_t index_count = 0;
            if (!append_packed_cluster_indices(packing.cluster_indices, mesh.cluster_lod,
                    mesh.cluster_first_index, index_count, error))
                return false;
            return true;
        };
        const uint32_t material_key = variant_key(model);
        if (const auto cached = material_cache.find(material_key); cached != material_cache.end())
        {
            const Mesh &source = *cached->second;
            if (source.lightmapped && !source.terrain && !model.lightmap_uv)
            {
                error = "level lightmap material has no TEXCOORD1: " + material.textures;
                return false;
            }
            mesh.material = source.material;
            mesh.mode = source.mode;
            mesh.secondary_opaque = source.secondary_opaque;
            mesh.priority = source.priority;
            mesh.alpha_ref = source.alpha_ref;
            mesh.wallmark_multiply = source.wallmark_multiply;
            mesh.wallmark_blend = source.wallmark_blend;
            mesh.glow_alpha_add = source.glow_alpha_add;
            mesh.emissive = source.emissive;
            mesh.fog = source.fog;
            mesh.lightmapped = source.lightmapped;
            mesh.lightmap_texture_name = source.lightmap_texture_name;
            mesh.lod_atlas = source.lod_atlas;
            mesh.terrain = source.terrain;
            mesh.surface = source.surface;
            mesh.visibility_material_supported = source.visibility_material_supported;
            mesh.visibility_clamp = source.visibility_clamp;
            mesh.visibility_cubemap = source.visibility_cubemap;
            mesh.visibility_material_class = source.visibility_material_class;
            mesh.single_detail = source.single_detail;
            mesh.environment = source.environment;
            mesh.laemb = source.laemb;
            mesh.environment_constant = source.environment_constant;
            mesh.pass_graph = source.pass_graph;
            mesh.constant_waveforms = source.constant_waveforms;
            mesh.matrices = source.matrices;
            mesh.tessellation = source.tessellation;
            mesh.bump_texture = source.bump_texture;
            mesh.visibility_external_normal = source.visibility_external_normal;
            mesh.visibility_detail_texture = source.visibility_detail_texture;
            mesh.visibility_detail_bump = source.visibility_detail_bump;
            mesh.visibility_detail_mode = source.visibility_detail_mode;
            mesh.pbr_texture = source.pbr_texture;
            mesh.metallic_texture = source.metallic_texture;
            mesh.roughness_texture = source.roughness_texture;
            mesh.ao_texture = source.ao_texture;
            mesh.parallax_texture = source.parallax_texture;
            mesh.ray_normal_texture = source.ray_normal_texture;
            mesh.terrain_ray_layers = source.terrain_ray_layers;
            mesh.bump_mode = source.bump_mode;
            mesh.bump_height = source.bump_height;
            mesh.terrain_scale = source.terrain_scale;
            mesh.water = source.water;
            mesh.glass = source.glass;
            mesh.tree = model.tree;
            mesh.tree_wave = source.tree_wave;
            prepared.has_water_ |= mesh.water;
            if (!tessellate())
                return false;
            prepare_cluster_lod();
            if (!append_geometry(model, mesh))
                return false;
            if (!append_cluster_indices())
                return false;
            awaiting_batch.push_back(&mesh);
            mesh.vertex_bytes = model.vertices.size() * sizeof(LevelVertex);
            mesh.index_count = static_cast<uint32_t>(model.indices.size());
            mesh.windows = model.windows;
            return true;
        }
        const auto material_start = std::chrono::steady_clock::now();
        const auto& plan = plans.at(material_key);
        const auto& diffuse = plan.diffuse;
        const auto& lightmap = plan.lightmap;
        const auto mode = mesh.mode;
        const auto surface_map_flags = plan.surface_flags;
        const auto terrain_map_flags = plan.terrain_flags;
        if (model.lod_pairs && textures.lightmapped_material(diffuse, diffuse + "_nm", pass, mesh.material, error, true))
            mesh.lod_atlas = true;
        const bool material_ready = mesh.lod_atlas ||
            (mesh.surface ? textures.surface_material(plan.names, plan.surface, pass, mesh.material, error,
                                mesh.environment && !mesh.laemb, plan.clamp)
            : mesh.terrain       ? textures.terrain_material(diffuse, lightmap, plan.terrain, pass, mesh.material, error)
            : mesh.single_detail ? textures.detail_material(diffuse, lightmap.empty() ? diffuse : lightmap,
                                                            plan.detail, pass, mesh.material, error)
            : mesh.environment   ? textures.environment_material(diffuse, lightmap, plan.environment,
                                                                 !mesh.laemb, pass, mesh.material, error)
            : lightmap.empty()   ? textures.material(material.textures, pass, mesh.material, error,
                                                     plan.clamp, plan.atlas)
                                 : textures.lightmapped_material(diffuse, lightmap, pass, mesh.material, error));
        if (!material_ready)
        {
            error = "level material id=" + std::to_string(model.material) + " shader='" + material.shader +
                    "' textures='" + material.textures + "': " + error;
            return false;
        }
        if (mode == SurfaceMode::AlphaTest || mesh.lod_atlas || plan.atlas)
            textures.pin_material(mesh.material);
        mesh.owns_material = true;
        for (uint8_t index = 0; index < mesh.pass_graph.count; ++index)
        {
            auto& node = mesh.pass_graph.passes[index];
            const auto pipeline_start = std::chrono::steady_clock::now();
            bool pipeline_ready = false;
            if (specialize_level_materials && index == 0 && !surface_map_flags && !mesh.terrain &&
                (mode == SurfaceMode::Opaque || mode == SurfaceMode::AlphaTest))
                if (const char* legacy = legacy_surface_fragment(node.fragment);
                    legacy && pass.request_game_pipeline(node.vertex, legacy, mode, false, false,
                        error, node.shader_defines, &node.shader_variant_hash))
                {
                    node.fragment = legacy;
                    ++legacy_surface_materials;
                    pipeline_ready = true;
                }
            if (!pipeline_ready)
                pipeline_ready = pass.request_game_pipeline(node.vertex, node.fragment, mode, false, false,
                    error, node.shader_defines, &node.shader_variant_hash);
            if (!pipeline_ready && node.fragment == flat_base_terrain)
            {
                node.fragment = legacy_terrain_fragment;
                pipeline_ready = pass.request_game_pipeline(node.vertex, node.fragment, mode, false, false,
                    error, node.shader_defines, &node.shader_variant_hash);
            }
            if (!pipeline_ready && node.fragment == legacy_terrain_fragment)
            {
                node.fragment = terrain_fragment;
                pipeline_ready = pass.request_game_pipeline(node.vertex, node.fragment, mode, false, false,
                    error, node.shader_defines, &node.shader_variant_hash);
            }
            pipeline_time += std::chrono::steady_clock::now() - pipeline_start;
            if (!pipeline_ready)
            {
                error = "level / material id=" + std::to_string(model.material) + " shader='" + material.shader +
                        "' pass=" + std::to_string(index) + " shader pair: " + error;
                return false;
            }
        }
        if (mesh.terrain)
        {
            static_assert(VisibilityTerrain::Slots == SurfaceMaterialTextureCount);
            const auto layout = visibility_terrain(mesh.pass_graph, terrain_map_flags, mesh.bump_mode >= 2,
                (surface_map_flags & SurfaceMapExternalNormal) != 0, mesh.terrain_scale);
            mesh.visibility_material_supported = mesh.surface && !lightmap.empty() && layout.complete(plan.names);
        }
        if (mesh.terrain && vulkan_detailed_diagnostics())
            Msg("[renderer-vulkan] terrain.material id=%u maps=0x%x shader='%s'", model.material,
                terrain_map_flags, mesh.pass_graph.passes[0].fragment.c_str());
        material_time += std::chrono::steady_clock::now() - material_start;
        mesh.mode = mode;
        mesh.tree = model.tree;
        if (!tessellate())
            return false;
        prepare_cluster_lod();
        if (!append_geometry(model, mesh))
        {
            error = "level material id=" + std::to_string(model.material) + " geometry batch upload: " + error;
            return false;
        }
        if (!append_cluster_indices())
            return false;
        awaiting_batch.push_back(&mesh);
        mesh.vertex_bytes = model.vertices.size() * sizeof(LevelVertex);
        mesh.index_count = static_cast<uint32_t>(model.indices.size());
        mesh.windows = model.windows;
        material_cache.emplace(material_key, &mesh);
        // The visibility table uses the exact names selected for the ordinary pass.
        if (!mesh.terrain || !mesh.visibility_material_supported || model.tree || model.lod_pairs)
            plans.erase(material_key);
        return true;
    };
    size_t released_cpu_bytes = 0;
    const auto describe_upload_failure = [&](const LevelModel &model, size_t mesh_id, const char *geometry) {
        std::string context = "profile=" + std::string(level_profile_name(models.profile)) +
                              " file=$level$/level.geom mesh=" + std::to_string(mesh_id) + " geometry=" + geometry +
                              " material_id=" + std::to_string(model.material);
        if (model.material < models.materials.size())
            context += " shader='" + models.materials[model.material].shader + "' textures='" +
                       models.materials[model.material].textures + "'";
        error = context + " / GPU preparation: " + error;
    };
    if (!pass.request_game_pipeline("vk\\level_lod.vs", "vk\\level_lod.ps", SurfaceMode::AlphaTest, false, false, error))
        return false;
    for (LevelModel &model : models.models)
    {
        if (uploaded_models % 64 == 0)
            Msg("[renderer-vulkan] level.geometry progress=%zu/%zu pending=%zu elapsed-ms=%lld", uploaded_models,
                models.models.size(), prepared.pending_.size(),
                static_cast<long long>(std::chrono::duration_cast<std::chrono::milliseconds>(
                                           std::chrono::steady_clock::now() - upload_start)
                                           .count()));
        Mesh &mesh = prepared.meshes_[uploaded_models];
        if (!upload_mesh(model, mesh))
        {
            describe_upload_failure(model, uploaded_models, "regular");
            return false;
        }
        if (mesh.tree_wave)
            for (const auto& vertex : model.vertices)
            {
                const float extent = std::abs((vertex.position[1] - vertex.lightmap_uv[1]) * vertex.lightmap_uv[0]);
                if (!std::isfinite(extent)) { mesh.tree_wind_extent = std::numeric_limits<float>::infinity(); break; }
                mesh.tree_wind_extent = std::max(mesh.tree_wind_extent, extent);
            }
        if (model.fast)
        {
            mesh.fast = std::make_unique<Mesh>();
            Mesh &fast = *mesh.fast;
            // geomX is a depth proxy. It has no lightmap/normal/UV contract;
            // share the regular material and bypass all shading/tessellation.
            fast.material = mesh.material;
            fast.material_id = mesh.material_id;
            fast.mode = mesh.mode;
            fast.alpha_ref = mesh.alpha_ref;
            fast.windows = model.fast->windows;
            fast.depth_proxy = true;
            if (Core.Params && std::strstr(Core.Params, "-vk-cluster-dag"))
            {
                std::string cluster_error;
                bool cluster_valid = true;
                if (model.fast->windows.empty())
                    cluster_valid = build_cluster_lod(*model.fast, fast.cluster_lod, cluster_error);
                else
                {
                    fast.cluster_lod_windows.reserve(model.fast->windows.size());
                    for (const SlideWindow& source_window : model.fast->windows)
                    {
                        Mesh::ClusterWindow window;
                        if (!build_cluster_lod(*model.fast, source_window, window.data, cluster_error) ||
                            (source_window.index_count && window.data.indices.empty()))
                        {
                            if (cluster_error.empty())
                                cluster_error = "progressive depth proxy produced no cluster indices";
                            cluster_valid = false;
                            break;
                        }
                        fast.cluster_lod_windows.push_back(std::move(window));
                    }
                }
                if (!cluster_valid)
                {
                    fast.cluster_lod = {};
                    fast.cluster_lod_windows.clear();
                    Msg("! [renderer-vulkan] depth-proxy cluster bake skipped material=%u: %s",
                        mesh.material_id, cluster_error.c_str());
                }
                else
                {
                    const size_t cluster_index_count = fast.cluster_index_count();
                    if (cluster_index_count > std::numeric_limits<size_t>::max() / sizeof(uint32_t))
                    {
                        fast.cluster_lod = {};
                        fast.cluster_lod_windows.clear();
                        Msg("! [renderer-vulkan] depth-proxy cluster index size overflow material=%u",
                            mesh.material_id);
                    }
                    else
                        fast.cluster_index_bytes = cluster_index_count * sizeof(uint32_t);
                }
            }
            if (!append_geometry(*model.fast, fast))
            {
                describe_upload_failure(*model.fast, uploaded_models, "fast level.geomX");
                return false;
            }
            if (!fast.cluster_lod_windows.empty())
            {
                for (Mesh::ClusterWindow& window : fast.cluster_lod_windows)
                    if (!append_packed_cluster_indices(packing.cluster_indices, window.data,
                            window.first_index, window.index_count, error))
                        return false;
            }
            else if (!fast.cluster_lod.indices.empty())
            {
                uint32_t cluster_index_count = 0;
                if (!append_packed_cluster_indices(packing.cluster_indices, fast.cluster_lod,
                        fast.cluster_first_index, cluster_index_count, error))
                    return false;
            }
            fast.index_count = static_cast<uint32_t>(model.fast->indices.size());
            fast.vertex_bytes = model.fast->vertices.size() * sizeof(LevelVertex);
            awaiting_batch.push_back(&fast);
            released_cpu_bytes += model.fast->vertices.capacity() * sizeof(LevelVertex) +
                                  model.fast->indices.capacity() * sizeof(uint32_t) +
                                  fast.cluster_index_bytes;
            model.fast.reset();
        }
        // The CPU batch now owns a copy. Release each decoded mesh while the
        // batch is assembled, before allocating its Vulkan buffers.
        released_cpu_bytes +=
            model.vertices.capacity() * sizeof(LevelVertex) + model.indices.capacity() * sizeof(uint32_t) +
            mesh.cluster_index_bytes;
        std::vector<LevelVertex>().swap(model.vertices);
        std::vector<uint32_t>().swap(model.indices);
        std::vector<SlideWindow>().swap(model.windows);
        std::vector<float>().swap(model.tree_wind_weights);
        ++uploaded_models;
    }
    if (!flush_geometry())
    {
        error = "level geometry final batch upload: " + error;
        return false;
    }
    uint64_t cluster_draw_count = 0;
    for (Mesh& mesh : prepared.meshes_)
    {
        const auto reserve_commands = [&](size_t cluster_count, uint32_t& first_command) {
            if (!cluster_count)
                return true;
            if (cluster_draw_count > std::numeric_limits<uint32_t>::max() ||
                cluster_count > std::numeric_limits<uint32_t>::max() - cluster_draw_count)
                return false;
            first_command = static_cast<uint32_t>(cluster_draw_count);
            cluster_draw_count += cluster_count;
            return true;
        };
        if (!mesh.cluster_lod.groups.empty() && !mesh.cluster_lod.clusters.empty() &&
            !reserve_commands(mesh.cluster_lod.clusters.size(), mesh.cluster_first_draw_command))
        {
            cluster_draw_count = 0;
            break;
        }
        bool valid = true;
        for (Mesh::ClusterWindow& window : mesh.cluster_lod_windows)
        {
            if (!window.data.groups.empty() && !window.data.clusters.empty() &&
                !reserve_commands(window.data.clusters.size(), window.first_draw_command))
            {
                valid = false;
                break;
            }
        }
        if (valid && mesh.fast)
        {
            Mesh& fast = *mesh.fast;
            if (!fast.cluster_lod.groups.empty() && !fast.cluster_lod.clusters.empty() &&
                !reserve_commands(fast.cluster_lod.clusters.size(), fast.cluster_first_draw_command))
                valid = false;
            for (Mesh::ClusterWindow& window : fast.cluster_lod_windows)
            {
                if (!window.data.groups.empty() && !window.data.clusters.empty() &&
                    !reserve_commands(window.data.clusters.size(), window.first_draw_command))
                {
                    valid = false;
                    break;
                }
            }
        }
        if (!valid)
        {
            cluster_draw_count = 0;
            break;
        }
    }
    prepared.cluster_draw_command_count_ = static_cast<uint32_t>(cluster_draw_count);
    // The GPU culling table stores immutable offsets. Use the existing CPU
    // cut and indirect draws when page offsets can change between frames.
    if (!prepared.page_stream_ && cluster_draw_count && pass.supports_multi_draw_indirect() && get_device_proc && max_storage_buffer_range)
    {
        std::vector<ClusterCullGroup> cull_groups;
        std::vector<ClusterCullRecord> cull_clusters;
        std::vector<ClusterCullSpan> cull_spans;
        bool metadata_valid = true;
        bool opaque = false;
        uint32_t material_id = 0;
        const auto append_hierarchy = [&](const ClusterLodData& data, uint32_t command_first,
            uint32_t first_index, int32_t vertex_offset, uint32_t& group_first, uint32_t& group_count,
            uint32_t& cluster_first, uint32_t& cluster_count) -> bool
        {
            if (data.groups.empty() || data.clusters.empty())
                return true;
            if (data.groups.size() > std::numeric_limits<uint32_t>::max() ||
                data.clusters.size() > std::numeric_limits<uint32_t>::max() ||
                cull_groups.size() > std::numeric_limits<uint32_t>::max() - data.groups.size() ||
                cull_clusters.size() > std::numeric_limits<uint32_t>::max() - data.clusters.size())
                return false;
            ClusterCullSpan span{};
            span.group_first = static_cast<uint32_t>(cull_groups.size());
            span.group_count = static_cast<uint32_t>(data.groups.size());
            span.cluster_first = static_cast<uint32_t>(cull_clusters.size());
            span.cluster_count = static_cast<uint32_t>(data.clusters.size());
            span.command_first = command_first;
            span.material_id = material_id;
            span.opaque = opaque;
            span.first_index = first_index;
            span.vertex_offset = vertex_offset;
            group_first = span.group_first;
            group_count = span.group_count;
            cluster_first = span.cluster_first;
            cluster_count = span.cluster_count;

            std::vector<int32_t> cluster_owners(data.clusters.size(), -1);
            for (uint32_t group_index = 0; group_index < span.group_count; ++group_index)
            {
                const ClusterLodGroup& source = data.groups[group_index];
                if (source.first_cluster > cluster_owners.size() ||
                    source.cluster_count > cluster_owners.size() - source.first_cluster)
                    return false;
                ClusterCullGroup target{};
                std::copy_n(source.center, 3, target.bounds);
                target.bounds[3] = source.radius;
                target.error = data.selection_error(group_index);
                cull_groups.push_back(target);
                for (uint32_t i = 0; i < source.cluster_count; ++i)
                    cluster_owners[source.first_cluster + i] = static_cast<int32_t>(group_index);
            }
            for (size_t i = 0; i < data.clusters.size(); ++i)
            {
                const ClusterLodCluster& source = data.clusters[i];
                ClusterCullRecord target{};
                std::copy_n(source.center, 3, target.bounds);
                target.bounds[3] = source.radius;
                target.refined_group = source.refined_group >= 0 &&
                    size_t(source.refined_group) < span.group_count ? source.refined_group : -1;
                target.owner_group = cluster_owners[i];
                target.first_index = source.first_index;
                target.index_count = source.index_count;
                cull_clusters.push_back(target);
            }
            cull_spans.push_back(span);
            return true;
        };
        for (Mesh& mesh : prepared.meshes_)
        {
            material_id = mesh.material_id;
            opaque = mesh.mode == SurfaceMode::Opaque && supports_cluster_lod_pass_graph(mesh.pass_graph);
            if (!append_hierarchy(mesh.cluster_lod, mesh.cluster_first_draw_command,
                    mesh.cluster_first_index, static_cast<int32_t>(mesh.first_vertex),
                    mesh.cluster_cull_group_first, mesh.cluster_cull_group_count,
                    mesh.cluster_cull_cluster_first, mesh.cluster_cull_cluster_count))
            {
                metadata_valid = false;
                break;
            }
            for (Mesh::ClusterWindow& window : mesh.cluster_lod_windows)
            {
                if (!append_hierarchy(window.data, window.first_draw_command, window.first_index,
                        static_cast<int32_t>(mesh.first_vertex), window.cull_group_first,
                        window.cull_group_count, window.cull_cluster_first, window.cull_cluster_count))
                {
                    metadata_valid = false;
                    break;
                }
            }
            if (metadata_valid && mesh.fast)
            {
                Mesh& fast = *mesh.fast;
                opaque = false;
                if (!append_hierarchy(fast.cluster_lod, fast.cluster_first_draw_command,
                        fast.cluster_first_index, static_cast<int32_t>(fast.first_vertex),
                        fast.cluster_cull_group_first, fast.cluster_cull_group_count,
                        fast.cluster_cull_cluster_first, fast.cluster_cull_cluster_count))
                    metadata_valid = false;
                for (Mesh::ClusterWindow& window : fast.cluster_lod_windows)
                {
                    if (!metadata_valid || !append_hierarchy(window.data, window.first_draw_command,
                            window.first_index, static_cast<int32_t>(fast.first_vertex),
                            window.cull_group_first, window.cull_group_count,
                            window.cull_cluster_first, window.cull_cluster_count))
                    {
                        metadata_valid = false;
                        break;
                    }
                }
            }
            if (!metadata_valid)
                break;
        }
        if (metadata_valid && !cull_spans.empty() &&
            !prepared.cluster_visibility_.initialize(device, get_device_proc, pass.pipeline_cache(), memory,
                upload.buffer, cull_groups, cull_clusters, cull_spans,
                static_cast<uint32_t>(cluster_draw_count), max_storage_buffer_range, error, pass.cluster_count_limit()))
        {
            Msg("! [renderer-vulkan] GPU cluster visibility unavailable; retaining CPU selection: %s", error.c_str());
            error.clear();
        }
        else if (!metadata_valid)
            Msg("! [renderer-vulkan] GPU cluster visibility metadata is invalid; retaining CPU selection");

        auto entry_bytes = VkDeviceSize(cluster_draw_count) * sizeof(visibility::DrawEntry);
        if (prepared.cluster_visibility_.ready() && cluster_draw_count <= visibility::EntryCountLimit &&
            entry_bytes <= max_storage_buffer_range)
        {
            std::vector<visibility::DrawEntry> entries(static_cast<size_t>(cluster_draw_count));
            prepared.visibility_draw_ranges_.resize(prepared.geometry_batches_.size());
            std::unordered_map<std::string, uint32_t> texture_slots;
            std::unordered_map<std::string, uint32_t> cube_slots;
            std::unordered_map<uint32_t, uint32_t> terrain_rows;
            const auto texture_slot = [&](std::string name, bool lightmap, bool linear = false, bool clamp = false) {
                const auto [slot, inserted] = texture_slots.try_emplace(
                    (lightmap ? "L:" : linear ? "P:" : "B:") + std::string(clamp ? "C:" : "W:") + name,
                    static_cast<uint32_t>(prepared.visibility_textures_.size()));
                if (inserted)
                    prepared.visibility_textures_.push_back({std::move(name), lightmap, linear, clamp});
                return slot->second;
            };
            const auto append_entries = [&](const Mesh& mesh, const ClusterLodData& hierarchy,
                                            uint32_t first_draw, uint32_t first_index, uint32_t draw_count,
                                            uint32_t material_slot, uint32_t lightmap_slot,
                                            const std::array<uint32_t, 4>& pbr_slots,
                                            const std::array<uint32_t, 3>& normal_slots, uint32_t parallax_slot,
                                            const std::array<uint32_t, 3>& detail_slots, uint32_t cube_slot) -> bool {
                if (!draw_count || draw_count != hierarchy.clusters.size() || first_draw > cluster_draw_count ||
                    draw_count > cluster_draw_count - first_draw || mesh.geometry_batch >= prepared.geometry_batches_.size())
                    return false;
                const GeometryBatch& batch = prepared.geometry_batches_[mesh.geometry_batch];
                if (batch.vertices.size() > max_storage_buffer_range ||
                    batch.cluster_indices.size() > max_storage_buffer_range)
                    return false;
                for (const auto& cluster : hierarchy.clusters)
                    if (!visibility_cluster_range(first_index, cluster.first_index, cluster.index_count,
                            batch.cluster_indices.size() / sizeof(uint32_t)))
                        return false;
                for (uint32_t i = 0; i < draw_count; ++i)
                {
                    const auto& cluster = hierarchy.clusters[i];
                    entries[first_draw + i] = {first_index + cluster.first_index, cluster.index_count,
                        static_cast<int32_t>(mesh.first_vertex), material_slot, mesh.geometry_batch, lightmap_slot,
                        mesh.visibility_material_class, pbr_slots[0], pbr_slots[1], pbr_slots[2], pbr_slots[3],
                        normal_slots[0], normal_slots[1], normal_slots[2], mesh.bump_height, parallax_slot,
                        mesh.mode == SurfaceMode::AlphaTest ? float(mesh.alpha_ref) / 255.f : -1.f,
                        detail_slots[0], detail_slots[1], detail_slots[2], mesh.terrain_scale, mesh.visibility_detail_mode,
                        mesh.emissive ? 1.f : 0.f};
                    entries[first_draw + i].environment_cube = cube_slot;
                    if (mesh.terrain)
                        VisibilityTerrainRow::link(entries[first_draw + i], terrain_rows.at(mesh.material_id));
                }
                auto& range = prepared.visibility_draw_ranges_[mesh.geometry_batch];
                if (mesh.matrices.enabled[0] || ((mesh.single_detail || mesh.terrain) && mesh.matrices.enabled[1]) ||
                    (cube_slot != UINT32_MAX && mesh.matrices.enabled[2]))
                    prepared.visibility_matrix_ranges_.push_back({first_draw, draw_count, mesh.matrices});
                if (!range.draw_count)
                    range = {mesh.geometry_batch, first_draw, draw_count};
                else
                {
                    const uint32_t end = std::max(range.first_draw + range.draw_count, first_draw + draw_count);
                    range.first_draw = std::min(range.first_draw, first_draw);
                    range.draw_count = end - range.first_draw;
                }
                return true;
            };
            for (Mesh& mesh : prepared.meshes_)
            {
                const auto& node = mesh.pass_graph.passes[0];
                const bool cutout = mesh.mode == SurfaceMode::AlphaTest;
                const bool cube_shader = mesh.environment && !mesh.laemb && !cutout && !mesh.single_detail &&
                    mesh.lightmapped && !mesh.lightmap_texture_name.empty() && !mesh.visibility_cubemap.empty() &&
                    (node.textures & ~(BumpRole | BumpAuxRole | GlossRole | NormalRole)) ==
                        (BaseRole | LightmapRole | EnvironmentRole) &&
                    node.vertex == "vk\\level_environment.vs" && node.fragment == "vk\\level_environment.ps";
                const bool simple_shader = mesh.single_detail
                    ? (node.textures & ~(BumpRole | BumpAuxRole | GlossRole | NormalRole)) ==
                          (BaseRole | DetailRole | (mesh.lightmapped ? LightmapRole : 0)) &&
                        node.vertex == (cutout ? "vk\\level_detail_cutout.vs" :
                            mesh.lightmapped ? "vk\\level_detail.vs" : "vk\\level_detail_unlit.vs") &&
                        matches_surface_fragment(node.fragment, cutout ? (mesh.lightmapped ? "vk\\level_detail_cutout.ps" :
                            "vk\\level_detail_unlit_cutout.ps") : mesh.lightmapped ?
                            "vk\\level_detail.ps" : "vk\\level_detail_unlit.ps")
                    : mesh.lightmapped
                    ? !mesh.lightmap_texture_name.empty() &&
                        (node.textures & ~(BumpRole | BumpAuxRole | GlossRole | NormalRole)) == (BaseRole | LightmapRole) &&
                        node.vertex == (cutout ? "vk\\level_lightmap_cutout.vs" : "vk\\level_lightmap.vs") &&
                        matches_surface_fragment(node.fragment, cutout ? "vk\\level_lightmap_cutout.ps" : "vk\\level_lightmap.ps")
                    : (node.textures & ~(BumpRole | BumpAuxRole | GlossRole | NormalRole)) == BaseRole &&
                        node.vertex == (cutout ? "vk\\level_cutout.vs" : "vk\\level_opaque.vs") &&
                        matches_surface_fragment(node.fragment, cutout ? "vk\\level_cutout.ps" : "vk\\level_opaque.ps");
                if ((mesh.mode != SurfaceMode::Opaque && !cutout) || !mesh.packed_cluster_indices || mesh.secondary_opaque ||
                    !mesh.visibility_material_supported || (mesh.environment && !cube_shader) ||
                    mesh.environment_constant || mesh.laemb || mesh.lod_atlas || mesh.tree ||
                    mesh.tessellation || mesh.fog || mesh.depth_proxy ||
                    mesh.pass_graph.count != 1 ||
                    !(simple_shader || cube_shader || (mesh.terrain && !cutout)) ||
                    mesh.material_id >= models.materials.size())
                    continue;
                if (mesh.terrain && !terrain_rows.count(mesh.material_id))
                {
                    const auto it = plans.find(mesh.material_id);
                    if (it == plans.end() || entries.size() >= max_storage_buffer_range / sizeof(visibility::DrawEntry))
                        continue;
                    const auto& plan = it->second;
                    const auto layout = visibility_terrain(mesh.pass_graph, plan.terrain_flags, mesh.bump_mode >= 2,
                        (plan.surface_flags & SurfaceMapExternalNormal) != 0, mesh.terrain_scale);
                    if (!layout.complete(plan.names)) continue;
                    VisibilityTerrainRow row{};
                    row.flags = layout.layer_flags;
                    row.variant = uint32_t(layout.variant);
                    row.slots.fill(UINT32_MAX);
                    for (uint32_t slot = 0; slot < row.slots.size(); ++slot)
                        if (layout.needs(slot))
                            row.slots[slot] = texture_slot(plan.names[slot], slot == VisibilityTerrain::Lightmap,
                                VisibilityTerrain::linear(slot));
                    terrain_rows.emplace(mesh.material_id, uint32_t(entries.size()));
                    entries.emplace_back();
                    row.store(entries.back());
                }
                const auto& list = models.materials[mesh.material_id].textures;
                auto diffuse = list.substr(0, list.find(','));
                const auto begin = diffuse.find_first_not_of(" \t\r\n");
                if (begin == std::string::npos)
                    continue;
                diffuse = diffuse.substr(begin, diffuse.find_last_not_of(" \t\r\n") - begin + 1);
                const auto base_slot = texture_slot(std::move(diffuse), false, false, mesh.visibility_clamp);
                const auto lightmap_slot = mesh.lightmapped ? texture_slot(mesh.lightmap_texture_name, true) : UINT32_MAX;
                const auto optional_slot = [&](const std::string& name) {
                    return name.empty() ? UINT32_MAX : texture_slot(name, false, true, mesh.visibility_clamp);
                };
                const auto optional_normal_slot = [&](const std::string& name) {
                    return name.empty() ? UINT32_MAX : texture_slot(name, false, false, mesh.visibility_clamp);
                };
                const std::array<uint32_t, 4> pbr_slots{optional_slot(mesh.pbr_texture),
                    optional_slot(mesh.metallic_texture), optional_slot(mesh.roughness_texture), optional_slot(mesh.ao_texture)};
                const bool has_bump = mesh.bump_mode >= 2 && !mesh.bump_texture.empty();
                const std::array<uint32_t, 3> normal_slots{
                    has_bump ? optional_normal_slot(mesh.bump_texture) : UINT32_MAX,
                    has_bump ? optional_normal_slot(mesh.bump_texture + "#") : UINT32_MAX,
                    mesh.terrain ? optional_slot(mesh.visibility_external_normal) :
                        optional_normal_slot(mesh.visibility_external_normal)};
                const uint32_t parallax_slot = optional_slot(mesh.parallax_texture);
                const std::array<uint32_t, 3> detail_slots{
                    mesh.single_detail ? texture_slot(mesh.visibility_detail_texture, false, false, mesh.visibility_clamp) : UINT32_MAX,
                    optional_normal_slot(mesh.visibility_detail_bump),
                    mesh.visibility_detail_bump.empty() ? UINT32_MAX : optional_normal_slot(mesh.visibility_detail_bump + "#")};
                uint32_t cube_slot = UINT32_MAX;
                if (cube_shader)
                {
                    const auto [slot, inserted] = cube_slots.try_emplace(mesh.visibility_cubemap,
                        static_cast<uint32_t>(prepared.visibility_cubemaps_.size()));
                    if (inserted) prepared.visibility_cubemaps_.push_back(mesh.visibility_cubemap);
                    cube_slot = slot->second;
                }
                if (mesh.windows.empty())
                    mesh.visibility_rasterizable = append_entries(mesh, mesh.cluster_lod, mesh.cluster_first_draw_command,
                        mesh.cluster_first_index, mesh.cluster_cull_cluster_count, base_slot, lightmap_slot, pbr_slots, normal_slots, parallax_slot, detail_slots, cube_slot);
                for (auto& window : mesh.cluster_lod_windows)
                    window.visibility_rasterizable = append_entries(mesh, window.data, window.first_draw_command,
                        window.first_index, window.cull_cluster_count, base_slot, lightmap_slot, pbr_slots, normal_slots, parallax_slot, detail_slots, cube_slot);
            }
            entry_bytes = VkDeviceSize(entries.size()) * sizeof(visibility::DrawEntry);
            auto& ranges = prepared.visibility_draw_ranges_;
            ranges.erase(std::remove_if(ranges.begin(), ranges.end(), [](const VisibilityDrawRange& range) {
                return range.draw_count == 0;
            }), ranges.end());
            if (!ranges.empty() &&
                !upload_geometry(entries.data(), entry_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                    prepared.visibility_draw_entries_))
            {
                Msg("! [renderer-vulkan] visibility draw table unavailable: %s", error.c_str());
                prepared.visibility_draw_ranges_.clear();
                prepared.visibility_draw_entries_.destroy();
                error.clear();
            }
            if (prepared.visibility_draw_ranges_.empty())
            {
                prepared.visibility_textures_.clear();
                prepared.visibility_cubemaps_.clear();
            }
            else if (!prepared.visibility_matrix_ranges_.empty())
            {
                prepared.visibility_dynamic_entries_ = std::move(entries);
                for (auto& frame_entries : prepared.visibility_frame_entries_)
                    if (!frame_entries.initialize(device, entry_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                            memory, upload.buffer, error) ||
                        !frame_entries.write(0, prepared.visibility_dynamic_entries_.data(),
                            static_cast<size_t>(entry_bytes), error))
                    {
                        Msg("! [renderer-vulkan] animated visibility materials unavailable: %s", error.c_str());
                        prepared.visibility_draw_ranges_.clear();
                        prepared.visibility_textures_.clear();
                        prepared.visibility_cubemaps_.clear();
                        prepared.visibility_dynamic_entries_.clear();
                        prepared.visibility_matrix_ranges_.clear();
                        for (auto& allocated : prepared.visibility_frame_entries_) allocated.destroy();
                        prepared.visibility_draw_entries_.destroy();
                        error.clear();
                        break;
                    }
            }
        }
    }
    if (cluster_draw_count && pass.supports_multi_draw_indirect() && !prepared.cluster_visibility_.ready())
    {
        if (cluster_draw_count > std::numeric_limits<VkDeviceSize>::max() /
                sizeof(VkDrawIndexedIndirectCommand))
        {
            Msg("! [renderer-vulkan] cluster DAG indirect argument size overflow; retaining CPU draws");
        }
        else
        {
            const VkDeviceSize bytes = cluster_draw_count * sizeof(VkDrawIndexedIndirectCommand);
            for (BufferResource& commands : prepared.cluster_draw_commands_)
            {
                if (!commands.initialize(device, bytes,
                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                        memory, upload.buffer, error, true))
                {
                    for (BufferResource& allocated : prepared.cluster_draw_commands_)
                        allocated.destroy();
                    error.clear();
                    Msg("! [renderer-vulkan] cluster DAG indirect buffers unavailable; retaining CPU draws");
                    cluster_draw_count = 0;
                    break;
                }
            }
        }
    }
    if (pass.supports_multi_draw_indirect() && !prepared.visuals_.empty())
    {
        // Traversal visits each visual once, and each eligible visual
        // contributes at most one command to the primary sun map.
        const VkDeviceSize bytes = VkDeviceSize(prepared.visuals_.size()) * sizeof(VkDrawIndexedIndirectCommand);
        std::string issue;
        bool ready = true;
        for (auto& commands : prepared.sun_shadow_commands_)
            if (!commands.initialize(device, bytes, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                    memory, upload.buffer, issue, true))
            {
                ready = false;
                break;
            }
        if (ready)
            prepared.sun_shadow_groups_.resize(prepared.geometry_batches_.size() * 2);
        else
        {
            for (auto& commands : prepared.sun_shadow_commands_)
                commands.destroy();
            Msg("! [renderer-vulkan] sun shadow indirect buffers unavailable: %s", issue.c_str());
        }
    }
    size_t geometry_buffers = 0;
    uint64_t compact_index_bytes = 0, full_index_bytes = 0;
    for (const auto& batch : prepared.geometry_batches_)
    {
        geometry_buffers += 1 + bool(batch.indices.handle()) + bool(batch.compact_indices.handle()) +
            bool(batch.cluster_indices.handle());
        compact_index_bytes += batch.compact_indices.size();
        full_index_bytes += batch.indices.size();
    }
    Msg("[renderer-vulkan] level.geometry batches=%zu vk-buffers=%zu materials=%zu (regular/fast meshes=%zu) "
        "uint16-index-bytes=%llu uint32-index-bytes=%llu",
        prepared.geometry_batches_.size(), geometry_buffers, material_cache.size(), uploaded_models,
        static_cast<unsigned long long>(compact_index_bytes), static_cast<unsigned long long>(full_index_bytes));
    Msg("[renderer-vulkan] level.material.legacy-maps materials=%zu", legacy_surface_materials);
    Msg("[renderer-vulkan] level.geometry uploaded=%zu elapsed-ms=%lld pending=%zu cpu-released=%zu", uploaded_models,
        static_cast<long long>(
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - upload_start)
                .count()),
        prepared.pending_.size(), released_cpu_bytes);
    Msg("[renderer-vulkan] level.geometry preparation material-ms=%.1f pipeline-ms=%.1f",
        std::chrono::duration<double, std::milli>(material_time - pipeline_time).count(),
        std::chrono::duration<double, std::milli>(pipeline_time).count());
#if defined(XR_PLATFORM_ANDROID)
    Msg("[renderer-vulkan] level.geometry resident-current=%zuK resident-peak=%zuK", current_rss_kib(),
        Memory.mem_usage() / 1024);
#endif
    prepared.details_ = std::move(details);
    prepared.detail_meshes_.reserve(prepared.details_.prototypes.size());
    for (const DetailPrototype &prototype : prepared.details_.prototypes)
    {
        if (prepared.pending_.size() >= 128 && !wait_for_buffer_uploads(device, pool, upload, prepared.pending_))
        {
            error = "Vulkan level detail upload batch did not complete";
            return false;
        }
        prepared.detail_meshes_.emplace_back();
        Mesh &mesh = prepared.detail_meshes_.back();
        for (const auto& vertex : prototype.vertices)
        {
            mesh.detail_radius = std::max(mesh.detail_radius, std::hypot(
                vertex.position[0], vertex.position[1], vertex.position[2]));
            mesh.detail_wind_extent = std::max(mesh.detail_wind_extent,
                std::abs(vertex.position[1] * vertex.lightmap_uv[0]));
        }
        MaterialDefinition detail_definition;
        if (!textures.surface_mode(prototype.shader, prototype.texture, mesh.mode, error, &mesh.alpha_ref, nullptr,
                                   false, false, true, false, nullptr, nullptr, &detail_definition))
        {
            error = "level.details / " + prototype.shader + ": " + error;
            return false;
        }
        mesh.emissive = detail_definition.emissive;
        mesh.matrices = detail_definition.matrices;
        GameTextureFactory::DetailMetadata metadata;
        if (!textures.texture_detail_metadata(prototype.texture, metadata, error))
        {
            error = "level.details / " + prototype.texture + ": " + error;
            return false;
        }
        mesh.single_detail = metadata.diffuse;
        mesh.terrain_scale = metadata.scale;
        mesh.bump_height = metadata.bump_height;
        mesh.parallax_texture = metadata.parallax_texture;
        const bool surface_roles = metadata.bump_mode >= 2 || metadata.normal ||
                                   !metadata.external_normal_texture.empty() || metadata.material != 1 ||
                                   metadata.material_weight != 0.f ||
                                   (!metadata.pbr_texture.empty() || !metadata.metallic_texture.empty() ||
                                    !metadata.roughness_texture.empty() || !metadata.ao_texture.empty() ||
                                    !metadata.parallax_texture.empty()) ||
                                   detail_definition.emissive;
        mesh.surface = surface_roles;
        const uint16_t roles = (metadata.bump_mode >= 2 ? BumpRole | BumpAuxRole | GlossRole : 0u) |
                               (metadata.normal || !metadata.external_normal_texture.empty() ? NormalRole : 0u);
        if (!build_vegetation_pass_graph(mesh.mode, mesh.single_detail, roles, mesh.pass_graph, error))
        {
            error = "level.details / " + prototype.shader + ": " + error;
            return false;
        }
        mesh.pass_graph.passes[0].vertex = "vk\\level_detail_interaction.vs";
        auto &node = mesh.pass_graph.passes[0];
        bool material_ready = false;
        if (surface_roles)
        {
            std::array<std::string, SurfaceMaterialTextureCount> names;
            names.fill(prototype.texture);
            if (mesh.single_detail)
                for (size_t slot = 2; slot <= 6; ++slot)
                    names[slot] = metadata.texture;
            if (metadata.bump_mode >= 2)
            {
                names[7] = metadata.bump_texture;
                names[8] = metadata.bump_texture + "#";
            }
            if (!metadata.external_normal_texture.empty())
                names[15] = metadata.external_normal_texture;
            uint32_t surface_map_flags = metadata.external_normal_texture.empty() ? 0u : SurfaceMapExternalNormal;
            if (!metadata.parallax_texture.empty())
            {
                names[36] = metadata.parallax_texture;
                surface_map_flags |= SurfaceMapParallax;
            }
            {
                if (!metadata.pbr_texture.empty())
                {
                    names[19] = metadata.pbr_texture;
                    surface_map_flags |= SurfaceMapPackedPbr;
                }
                if (!metadata.metallic_texture.empty())
                {
                    names[16] = metadata.metallic_texture;
                    surface_map_flags |= SurfaceMapMetallic;
                }
                if (!metadata.roughness_texture.empty())
                {
                    names[17] = metadata.roughness_texture;
                    surface_map_flags |= SurfaceMapRoughness;
                }
                if (!metadata.ao_texture.empty())
                {
                    names[18] = metadata.ao_texture;
                    surface_map_flags |= SurfaceMapAo;
                }
            }
            SurfaceParameters surface;
            surface.bump_mode = metadata.bump_mode >= 2 ? float(metadata.bump_mode) : 0.f;
            surface.external_normal = float(surface_map_flags);
            surface.material = float(metadata.material);
            surface.material_weight = metadata.material_weight;
            surface.bump_height = metadata.bump_height;
            surface.emissive = detail_definition.emissive ? 1.f : 0.f;
            if (metadata.normal)
            {
                GameTextureFactory::DetailMetadata detail;
                if (!textures.texture_detail_metadata(metadata.texture, detail, error))
                {
                    error = "level.details / " + metadata.texture + ": " + error;
                    return false;
                }
                names[9] = detail.bump_mode >= 2 ? detail.bump_texture : metadata.texture + "_bump";
                names[10] = names[9] + "#";
                surface.detail_normal = mesh.single_detail ? 2.f : 1.f;
            }
            material_ready = textures.surface_material(names, surface, pass, mesh.material, error);
        }
        else if (mesh.single_detail)
            material_ready = textures.detail_material(prototype.texture, prototype.texture, metadata.texture, pass,
                                                      mesh.material, error);
        else
            material_ready = textures.material(prototype.texture, pass, mesh.material, error);
        if (!pass.request_game_pipeline(node.vertex, node.fragment, mesh.mode, false, false, error,
                node.shader_defines, &node.shader_variant_hash) ||
            !material_ready ||
            !upload_geometry(prototype.vertices.data(), prototype.vertices.size() * sizeof(LevelVertex),
                             VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, mesh.vertices) ||
            !upload_geometry(prototype.indices.data(), prototype.indices.size() * sizeof(uint32_t),
                             VK_BUFFER_USAGE_INDEX_BUFFER_BIT, mesh.indices))
        {
            error = "level.details / " + prototype.texture + ": " + error;
            return false;
        }
        textures.pin_material(mesh.material);
        mesh.index_count = static_cast<uint32_t>(prototype.indices.size());
        mesh.vertex_bytes = prototype.vertices.size() * sizeof(LevelVertex);
        mesh.index_bytes = prototype.indices.size() * sizeof(uint32_t);
    }
    // The old level may still have been submitted. Its owner must wait for
    // those frames before replacing the level. Uploads within prepared use
    // the same queue as the first draw and preserve staging until retired.
    destroy();
    device_ = prepared.device_;
    profile_ = prepared.profile_;
    memory_ = prepared.memory_;
    pool_ = prepared.pool_;
    upload_ = prepared.upload_;
    textures_ = prepared.textures_;
    pass_ = prepared.pass_;
    pending_ = std::move(prepared.pending_);
    geometry_batches_ = std::move(prepared.geometry_batches_);
    page_stream_ = std::move(prepared.page_stream_);
    sun_shadow_commands_ = std::move(prepared.sun_shadow_commands_);
    sun_shadow_groups_ = std::move(prepared.sun_shadow_groups_);
    visibility_draw_entries_ = std::move(prepared.visibility_draw_entries_);
    visibility_matrix_ranges_ = std::move(prepared.visibility_matrix_ranges_);
    visibility_dynamic_entries_ = std::move(prepared.visibility_dynamic_entries_);
    for (size_t frame = 0; frame < visibility_frame_entries_.size(); ++frame)
        visibility_frame_entries_[frame] = std::move(prepared.visibility_frame_entries_[frame]);
    visibility_draw_ranges_ = std::move(prepared.visibility_draw_ranges_);
    visibility_textures_ = std::move(prepared.visibility_textures_);
    visibility_cubemaps_ = std::move(prepared.visibility_cubemaps_);
    for (size_t frame = 0; frame < cluster_draw_commands_.size(); ++frame)
        cluster_draw_commands_[frame] = std::move(prepared.cluster_draw_commands_[frame]);
    cluster_draw_command_count_ = prepared.cluster_draw_command_count_;
    cluster_visibility_ = std::move(prepared.cluster_visibility_);
    ray_batches_ = std::move(prepared.ray_batches_);
    ray_texture_matrices_ = std::move(prepared.ray_texture_matrices_);
    ray_texture_names_ = std::move(prepared.ray_texture_names_);
    ray_diffuse_texture_names_ = std::move(prepared.ray_diffuse_texture_names_);
    ray_diffuse_texture_linear_ = std::move(prepared.ray_diffuse_texture_linear_);
    meshes_ = std::move(prepared.meshes_);
    has_water_ = prepared.has_water_;
    details_ = std::move(prepared.details_);
    detail_meshes_ = std::move(prepared.detail_meshes_);
    visuals_ = std::move(prepared.visuals_);
    cull_bounds_ = level_hierarchy_bounds(visuals_);
    for (uint32_t i = 0; i < visuals_.size(); ++i)
    {
        const auto& visual = visuals_[i];
        if (visual.mesh < 0 || size_t(visual.mesh) >= meshes_.size())
            continue;
        const auto& mesh = meshes_[visual.mesh];
        if (mesh.water && !mesh.glass)
            reflection_surfaces_.push_back(i);
    }
    // Mesh and fast-path sizes are fixed once this level's geometry is published.
    const auto mesh_bytes = [](const Mesh& mesh) {
        uint64_t bytes = mesh.vertex_bytes + mesh.index_bytes + mesh.cluster_index_bytes;
        if (mesh.fast)
            bytes += mesh.fast->vertex_bytes + mesh.fast->index_bytes + mesh.fast->cluster_index_bytes;
        return bytes;
    };
    std::vector<float> wind_extents;
    wind_extents.reserve(meshes_.size());
    for (const auto& mesh : meshes_)
    {
        mesh_geometry_bytes_ += mesh_bytes(mesh);
        wind_extents.push_back(mesh.tree_wind_extent);
    }
    for (const auto& mesh : detail_meshes_)
        mesh_geometry_bytes_ += mesh_bytes(mesh);
    cull_wind_extents_ = level_hierarchy_wind_extents(visuals_, wind_extents);
    visual_phases_.assign(visuals_.size(), 0);
    visual_priorities_.assign(visuals_.size(), 0);
    std::vector<uint8_t> phase_state(visuals_.size(), 0);
    const auto phases = [&](const auto &self, size_t index) -> uint8_t {
        if (index >= visuals_.size())
            return 3 | TreeVelocityPhase | LodVelocityPhase | IncompleteOccluderMask;
        if (phase_state[index] == 2)
            return visual_phases_[index];
        if (phase_state[index] == 1)
            return 3 | TreeVelocityPhase | LodVelocityPhase | IncompleteOccluderMask;
        phase_state[index] = 1;
        const LevelVisual &visual = visuals_[index];
        uint8_t mask = visual.type == 6 ? LodVelocityPhase : 0;
        if (visual.mesh >= 0 && size_t(visual.mesh) < meshes_.size())
        {
            const Mesh &mesh = meshes_[visual.mesh];
            mask |= mesh.mode == SurfaceMode::Transparent ? 2 : 1;
            if (mesh.has_tree_velocity())
                mask |= TreeVelocityPhase;
            if (mesh.secondary_opaque)
            {
                mask |= 4;
                if (mesh.mode == SurfaceMode::Opaque || mesh.mode == SurfaceMode::AlphaTest)
                    mask |= IncompleteOccluderMask;
            }
            else if (mesh.mode == SurfaceMode::Transparent)
                visual_priorities_[index] |= uint8_t(1u << mesh.priority);
        }
        else if (visual.mesh >= 0)
            mask |= TreeVelocityPhase | IncompleteOccluderMask;
        for (int32_t facet : visual.lod_facets)
            if (facet >= 0 && size_t(facet) < meshes_.size())
            {
                const Mesh &mesh = meshes_[facet];
                mask |= mesh.mode == SurfaceMode::Transparent ? 2 : 1;
                if (mesh.secondary_opaque)
                    mask |= 4;
                else if (mesh.mode == SurfaceMode::Transparent)
                    visual_priorities_[index] |= uint8_t(1u << mesh.priority);
            }
        for (uint32_t child : visual.children)
        {
            mask |= self(self, child);
            if (child < visual_priorities_.size())
                visual_priorities_[index] |= visual_priorities_[child];
        }
        phase_state[index] = 2;
        return visual_phases_[index] = mask;
    };
    for (size_t index = 0; index < visuals_.size(); ++index)
        phases(phases, index);
    roots_ = std::move(prepared.roots_);
    sectors_ = std::move(prepared.sectors_);
    portals_ = std::move(prepared.portals_);
    visual_objects_.reserve(visuals_.size());
    for (size_t index = 0; index < visuals_.size(); ++index)
    {
        visual_objects_.emplace_back(
            std::make_unique<VulkanVisual>(*this, static_cast<uint32_t>(index), visuals_[index]));
        visual_indices_.emplace(visual_objects_.back().get(), static_cast<uint32_t>(index));
    }
    prepared.device_ = VK_NULL_HANDLE;
    prepared.textures_ = nullptr;
    prepared.pass_ = nullptr;
    prepared.pool_ = VK_NULL_HANDLE;
    Msg("[renderer-vulkan] level geometry buffers ready models=%zu details=%zu pending-uploads=%zu bytes=%llu",
        meshes_.size(), detail_meshes_.size(), pending_.size(), static_cast<unsigned long long>(geometry_bytes()));
    error.clear();
    return true;
}

bool GpuLevel::record(const FrameRecordingContext &frame, const DeferredPass &pass, const float (&mvp)[16]) const
{
    for (GeometryPhase phase : {GeometryPhase::OpaqueAndAlphaTest, GeometryPhase::Transparent})
        if (!record(frame, pass, mvp, phase))
            return false;
    return true;
}

void GpuLevel::update_cluster_pages(uint32_t slot, const std::vector<ClusterPageView>& views) const
{
    static_assert(FrameContext::FramesInFlight <= 32);
    if (!page_stream_ || slot >= FrameContext::FramesInFlight) return;
    for (uint32_t i = 0; i < geometry_batches_.size(); ++i)
        if (auto& cache = geometry_batches_[i].cache)
            cache->update(slot, i, views, *page_stream_);
    ClusterPageStream::Result result{};
    while (page_stream_->take(result))
    {
        auto& batch = geometry_batches_[result.batch];
        batch.cache->accept(result, static_cast<uint32_t*>(batch.cluster_indices.mapped_data()));
    }
    for (auto& batch : geometry_batches_)
        if (batch.cache) batch.cache->publish(slot);
}

void GpuLevel::cluster_index_stats(ClusterIndexStats& stats) const
{
    const auto add = [&](const Mesh& mesh) {
        if (!mesh.cluster_index_bytes) return;
        if (mesh.cluster_lod_windows.empty())
            stats.add(mesh.cluster_lod, mesh.cluster_index_bytes, !mesh.cluster_lod.camera_use.empty());
        for (const auto& window : mesh.cluster_lod_windows)
            stats.add(window.data, uint64_t(window.index_count) * sizeof(uint32_t), !window.data.camera_use.empty());
    };
    for (const auto& mesh : meshes_)
    {
        add(mesh);
        if (mesh.fast) add(*mesh.fast);
    }
}

bool GpuLevel::record_cluster_visibility(const FrameRecordingContext& frame,
    const float (&camera_mvp)[16], const float (&sun_mvp)[16], uint32_t shadow_height,
    std::string& error, const float* previous_mvp, VkImage previous_hiz_image,
    VkImageView previous_hiz, VkSampler hiz_sampler,
    const FrameImageSharing* previous_hiz_sharing, uint32_t previous_hiz_levels, bool hiz_valid) const
{
    if (!cluster_visibility_.ready())
    {
        error.clear();
        return true;
    }
    const float camera[3]{Device.vCameraPosition.x, Device.vCameraPosition.y, Device.vCameraPosition.z};
    const bool report = vulkan_detailed_diagnostics();
    const bool tune = cluster_visibility_.has_packets();
    const bool profile = profile_cluster_indices();
    if (report || tune || profile)
    {
        uint32_t serial{};
        std::vector<uint8_t> selected;
        for (const auto& stats : cluster_visibility_.consume_camera_sample(frame.frame_index, serial, report, tune,
                 profile ? &selected : nullptr))
            Msg("[renderer-vulkan] clusters frame=%u material=%u selected=%u commands=%u empty=%.2f%%",
                serial, stats.material, stats.selected, stats.total, stats.empty_percent());
        if (!selected.empty())
        {
            const auto sample = [&](const ClusterLodData& data, uint32_t offset) {
                if (offset > selected.size() || data.clusters.size() > selected.size() - offset) return;
                sample_cluster_groups(data, serial, [&](uint32_t i) { return selected[offset + i]; });
            };
            for (const auto& mesh : meshes_)
            {
                sample(mesh.cluster_lod, mesh.cluster_first_draw_command);
                for (const auto& window : mesh.cluster_lod_windows)
                    sample(window.data, window.first_draw_command);
            }
        }
    }
    const bool recorded = cluster_visibility_.record(frame, camera_mvp, sun_mvp, camera, Device.fFOV, shadow_height,
        error, previous_mvp, previous_hiz_image, previous_hiz, hiz_sampler,
        previous_hiz_sharing, previous_hiz_levels, hiz_valid);
    if (recorded && (cluster_visibility_.needs_policy_sample() ||
            ((report || tune || profile) && vulkan_diagnostic_sample(Device.dwFrame))))
        cluster_visibility_.sample_camera_commands(frame, Device.dwFrame);
    return recorded;
}

bool GpuLevel::record_cluster_shadow_visibility(const FrameRecordingContext& frame,
    const float (&shadow_mvp)[16], std::string& error) const
{
    if (!cluster_visibility_.ready())
    {
        error.clear();
        return true;
    }
    const auto lod_view = shadow_lod_view(frame);
    const float eye[]{lod_view.origin[0], lod_view.origin[1], lod_view.origin[2]};
    return cluster_visibility_.record_shadow_view(frame, shadow_mvp, eye, lod_view.fov, error);
}

bool GpuLevel::record(const FrameRecordingContext &frame, const DeferredPass &pass, const float (&mvp)[16],
                      GeometryPhase phase) const
{
    const LevelSphereFrustum frustum(mvp);
    for (uint32_t root : roots_)
        if (!record_visual(root, frame, pass, mvp, phase, 1.f, &frustum, false, -1, nullptr))
            return false;
    if (phase == GeometryPhase::OpaqueAndAlphaTest && !record_details(frame, pass, mvp))
        return false;
    return true;
}

std::optional<ReflectionPlane> GpuLevel::reflection_plane(const float (&camera)[16], const float* eye,
    const WaterVisibility& visibility, std::optional<float> previous) const
{
    const LevelSphereFrustum frustum(camera);
    ReflectionPlanes planes(previous);
    for (uint32_t index : reflection_surfaces_)
    {
        const auto& box = visuals_[index].bounds;
        const float plane = (box[1] + box[4]) * .5f;
        const float center[]{(box[0] + box[3]) * .5f, plane, (box[2] + box[5]) * .5f};
        const float extent[]{(box[3] - box[0]) * .5f, (box[4] - box[1]) * .5f, (box[5] - box[2]) * .5f};
        if (eye[1] <= plane + .01f || !frustum.visible_box(center, extent))
            continue;
        const float dx = eye[0] - std::clamp(eye[0], box[0], box[3]);
        const float dz = eye[2] - std::clamp(eye[2], box[2], box[5]);
        const float dy = eye[1] - plane;
        const float area = (box[3] - box[0]) * (box[5] - box[2]);
        const float score = area / (1.f + dx * dx + dy * dy + dz * dz);
        planes.add(box[1], box[4], score, visibility.visible(index));
    }
    return planes.select();
}

void GpuLevel::bound_reflection(FrameRecordingContext& frame, const float (&projection)[16], float height) const
{
    ReceiverBounds bounds;
    for (uint32_t index : reflection_surfaces_)
        bounds.include_water(projection, height, visuals_[index].bounds.data());
    const int margin = 2 + int(std::ceil(.01f * std::max(frame.extent.width, frame.extent.height)));
    const auto rect = bounds.pixels(frame.extent, margin);
    if (rect.extent.width && rect.extent.height)
        frame.geometry_scissor = rect;
}

bool GpuLevel::record_reflection(const FrameRecordingContext& frame, const DeferredPass& pass,
    const float (&projection)[16], const float* eye) const
{
    const auto command_batch = pass.geometry_batch();
    const auto opening = frame.geometry_clip_bounds();
    const LevelSphereFrustum frustum(projection, opening ? &*opening : nullptr);
    const auto visit = [&](auto&& recurse, uint32_t index) -> bool {
        if (index >= visuals_.size())
            return false;
        const auto& sphere = cull_bounds_[index];
        if (!frustum.visible(sphere[0], sphere[1], sphere[2], sphere[3]))
            return true;
        const auto& visual = visuals_[index];
        if (visual.mesh >= 0)
        {
            if (size_t(visual.mesh) >= meshes_.size())
                return false;
            const auto& mesh = meshes_[visual.mesh];
            if (mesh.mode != SurfaceMode::Transparent && !mesh.secondary_opaque && mesh.material)
            {
                const float dx = sphere[0] - eye[0], dy = sphere[1] - eye[1], dz = sphere[2] - eye[2];
                const float lod = lod_for_distance(sphere[3], dx * dx + dy * dy + dz * dz);
                const auto window = select_slide_window(mesh.windows, lod, mesh.index_count);
                bool clustered = false;
                if (page_stream_ && mesh.packed_cluster_indices && window.index_count)
                {
                    const auto index = select_slide_window_index(mesh.windows, lod);
                    const auto* slice = index < mesh.cluster_lod_windows.size() ? &mesh.cluster_lod_windows[index] : nullptr;
                    const auto& data = slice ? slice->data : mesh.cluster_lod;
                    const auto base = slice ? slice->first_index : mesh.cluster_first_index;
                    if (!data.physical_indices.empty())
                    {
                        const auto cut = select_cluster_lod(data, frame.extent, projection, nullptr,
                            {eye[0], eye[1], eye[2]}, Device.fFOV, 0.f, true);
                        if (cut.disposition == ClusterLodDisposition::UseClusters)
                        {
                            for (auto id : cut.clusters)
                                if (!pass.record_sun_shadow(frame, mesh.vertex_buffer(), mesh.packed_cluster_indices,
                                        data.clusters[id].index_count, projection, mesh.material,
                                        mesh.mode == SurfaceMode::AlphaTest, data.draw_index(base, id),
                                        float(mesh.alpha_ref) / 255.f, mesh.first_vertex))
                                    return false;
                            clustered = true;
                        }
                    }
                }
                if (!clustered && window.index_count && !pass.record_sun_shadow(frame, mesh.vertex_buffer(), mesh.index_buffer(),
                        window.index_count, projection, mesh.material, mesh.mode == SurfaceMode::AlphaTest,
                        mesh.first_index + window.offset, float(mesh.alpha_ref) / 255.f, mesh.first_vertex))
                    return false;
            }
        }
        for (uint32_t child : visual.children)
            if (!recurse(recurse, child))
                return false;
        return true;
    };
    for (uint32_t root : roots_)
        if (!visit(visit, root))
            return false;
    return true;
}

std::shared_ptr<const VsmCasterScene> GpuLevel::vsm_caster_scene() const
{
    if (vsm_caster_scene_)
        return vsm_caster_scene_;
    auto scene = std::make_shared<VsmCasterScene>();
    scene->roots = roots_;
    scene->nodes.reserve(visuals_.size());
    for (size_t index = 0; index < visuals_.size(); ++index)
    {
        const auto& visual = visuals_[index];
        auto& node = scene->nodes.emplace_back();
        node.bounded = index < cull_bounds_.size();
        if (node.bounded)
        {
            node.sphere = cull_bounds_[index];
            node.wind_extent = cull_wind_extents_[index];
        }
        node.static_caster = visual.mesh >= 0 &&
            (size_t(visual.mesh) >= meshes_.size() || !meshes_[visual.mesh].tree);
        node.first_child = static_cast<uint32_t>(scene->children.size());
        node.child_count = static_cast<uint32_t>(visual.children.size());
        scene->children.insert(scene->children.end(), visual.children.begin(), visual.children.end());
    }
    vsm_caster_scene_ = std::move(scene);
    return vsm_caster_scene_;
}

bool GpuLevel::record_sun_shadow(const FrameRecordingContext &frame, const DeferredPass &pass,
                                 const float (&sun_mvp)[16], bool include_static, bool include_trees,
                                 bool use_cluster_visibility, const SunShadowReceivers* receivers,
                                 const std::vector<uint32_t>* prepared_casters) const
{
    auto command_batch = pass.geometry_batch();
    const auto lod_view = shadow_lod_view(frame);
    const float shadow_scale = orthographic_shadow_scale(sun_mvp, frame.extent.width, frame.extent.height);
    const bool batch_static = receivers && pass.is_sun_shadow_pass(frame.render_pass) &&
        frame.frame_index < sun_shadow_commands_.size() && !sun_shadow_groups_.empty();
    if (batch_static)
        for (auto& group : sun_shadow_groups_)
        {
            group.commands.clear();
            group.triangles = 0;
        }
    const auto draw_mesh = [&](uint32_t index) -> bool {
        if (index >= visuals_.size())
            return false;
        const auto& visual = visuals_[index];
        if (visual.mesh >= 0)
        {
            if (size_t(visual.mesh) >= meshes_.size())
                return false;
            const Mesh &base = meshes_[visual.mesh];
            if ((base.tree && include_trees) || (!base.tree && include_static))
            {
                // Alpha-tested casters need original UVs; displaced meshes need
                // their tessellated silhouette. Only opaque flat proxies qualify.
                const Mesh &mesh = base.fast && use_fast_depth_proxy(base.mode, base.tessellation) ? *base.fast : base;
                const float dx = visual.bounds[6] - lod_view.origin[0];
                const float dy = visual.bounds[7] - lod_view.origin[1];
                const float dz = visual.bounds[8] - lod_view.origin[2];
                const float lod = shadow_scale > 0.f ? sun_caster_lod(visual.bounds[9], shadow_scale) :
                    lod_for_distance(visual.bounds[9], dx * dx + dy * dy + dz * dz);
                const SlideWindow window = select_slide_window(mesh.windows, lod, mesh.index_count);
                const size_t window_index = select_slide_window_index(mesh.windows, lod);
                const Mesh::ClusterWindow* window_cluster = window_index < mesh.cluster_lod_windows.size()
                    ? &mesh.cluster_lod_windows[window_index] : nullptr;
                bool cluster_rendered = false;
                if (window_cluster && mesh.packed_cluster_indices &&
                    !window_cluster->data.groups.empty() && !window_cluster->data.clusters.empty())
                {
                    if (cluster_visibility_.ready() &&
                        (pass.is_sun_shadow_pass(frame.render_pass) || use_cluster_visibility) &&
                        window_cluster->cull_cluster_count == window_cluster->data.clusters.size())
                    {
                        const VkBuffer commands = cluster_visibility_.command_buffer(frame.frame_index);
                        if (!commands || !pass.record_sun_shadow(frame, mesh.vertex_buffer(),
                                mesh.packed_cluster_indices, 0, sun_mvp, mesh.material,
                                mesh.mode == SurfaceMode::AlphaTest, 0, float(mesh.alpha_ref) / 255.f,
                                mesh.first_vertex, VK_NULL_HANDLE, false, &mesh.matrices, commands,
                                cluster_visibility_.command_offset(frame.shadow_command_view, window_cluster->first_draw_command),
                                window_cluster->cull_cluster_count))
                            return false;
                        cluster_rendered = true;
                    }
                    if (!cluster_rendered)
                    {
                    const ClusterLodSelection selection = select_cluster_lod(
                        window_cluster->data, frame.extent, sun_mvp, nullptr, lod_view.origin, lod_view.fov,
                        shadow_scale, true);
                    if (selection.disposition == ClusterLodDisposition::FullyCulled)
                        cluster_rendered = true;
                    else if (selection.disposition == ClusterLodDisposition::UseClusters)
                    {
                        bool valid = true;
                        for (uint32_t cluster_index : selection.clusters)
                        {
                            if (cluster_index >= window_cluster->data.clusters.size())
                            {
                                valid = false;
                                break;
                            }
                            const ClusterLodCluster& cluster = window_cluster->data.clusters[cluster_index];
                            if (!cluster.index_count || cluster.index_count % 3 ||
                                cluster.first_index > window_cluster->index_count ||
                                cluster.index_count > window_cluster->index_count - cluster.first_index ||
                                window_cluster->first_index > UINT32_MAX - cluster.first_index ||
                                cluster.index_count > UINT32_MAX - window_cluster->first_index - cluster.first_index)
                            {
                                valid = false;
                                break;
                            }
                        }
                        if (valid)
                        {
                            for (uint32_t cluster_index : selection.clusters)
                            {
                                const ClusterLodCluster& cluster = window_cluster->data.clusters[cluster_index];
                                if (!pass.record_sun_shadow(frame, mesh.vertex_buffer(),
                                        mesh.packed_cluster_indices, cluster.index_count, sun_mvp, mesh.material,
                                        mesh.mode == SurfaceMode::AlphaTest,
                                        window_cluster->data.draw_index(window_cluster->first_index, cluster_index),
                                        float(mesh.alpha_ref) / 255.f, mesh.first_vertex, VK_NULL_HANDLE, false,
                                        &mesh.matrices))
                                    return false;
                            }
                            cluster_rendered = true;
                        }
                    }
                    }
                }
                else if (!window_cluster && mesh.packed_cluster_indices && !mesh.cluster_lod.groups.empty())
                {
                    if (cluster_visibility_.ready() &&
                        (pass.is_sun_shadow_pass(frame.render_pass) || use_cluster_visibility))
                    {
                        const VkBuffer commands = cluster_visibility_.command_buffer(frame.frame_index);
                        if (!commands || !pass.record_sun_shadow(frame, mesh.vertex_buffer(),
                                mesh.packed_cluster_indices, 0, sun_mvp, mesh.material,
                                mesh.mode == SurfaceMode::AlphaTest, 0, float(mesh.alpha_ref) / 255.f,
                                mesh.first_vertex, VK_NULL_HANDLE, false, &mesh.matrices, commands,
                                cluster_visibility_.command_offset(frame.shadow_command_view, mesh.cluster_first_draw_command),
                                mesh.cluster_cull_cluster_count))
                            return false;
                        cluster_rendered = true;
                    }
                    else
                    {
                        const ClusterLodSelection selection = select_cluster_lod(
                            mesh.cluster_lod, frame.extent, sun_mvp, nullptr, lod_view.origin, lod_view.fov,
                            shadow_scale, true);
                        if (selection.disposition == ClusterLodDisposition::FullyCulled)
                        {
                            cluster_rendered = true;
                        }
                        else if (selection.disposition == ClusterLodDisposition::UseClusters)
                        {
                            const std::vector<uint32_t>& cluster_draws = selection.clusters;
                            for (uint32_t cluster_index : cluster_draws)
                            {
                                if (cluster_index >= mesh.cluster_lod.clusters.size())
                                    return false;
                                const ClusterLodCluster& cluster = mesh.cluster_lod.clusters[cluster_index];
                                if (!pass.record_sun_shadow(frame, mesh.vertex_buffer(), mesh.packed_cluster_indices,
                                        cluster.index_count, sun_mvp, mesh.material,
                                        mesh.mode == SurfaceMode::AlphaTest,
                                        mesh.cluster_lod.draw_index(mesh.cluster_first_index, cluster_index),
                                        float(mesh.alpha_ref) / 255.f, mesh.first_vertex, VK_NULL_HANDLE, false,
                                        &mesh.matrices))
                                    return false;
                            }
                            cluster_rendered = true;
                        }
                    }
                }
                if (mesh.mode != SurfaceMode::Transparent && window.index_count && !cluster_rendered)
                {
                    SlideWindow shadow_window = window;
                    if (receivers && !mesh.sun_shadow_bounds.empty())
                    {
                        const float wind = base.tree_wave ? pass.tree_wind_amplitude() : 0.f;
                        shadow_window = trim_sun_shadow_indices(window, mesh.sun_shadow_bounds,
                            [&](const LevelCullBox& box) {
                                auto extent = box.half_extent;
                                if (base.tree_wave)
                                {
                                    extent[0] = wind_expanded_radius(extent[0], base.tree_wind_extent, wind);
                                    extent[2] = wind_expanded_radius(extent[2], base.tree_wind_extent, wind);
                                }
                                return receivers->visible_box(box.center, extent);
                            });
                    }
                    const uint32_t first_index = mesh.first_index + shadow_window.offset;
                    if (shadow_window.index_count && batch_static && mesh.mode == SurfaceMode::Opaque && !base.tree_wave &&
                        mesh.geometry_batch < geometry_batches_.size())
                    {
                        const size_t key = size_t(mesh.geometry_batch) * 2 + (mesh.index_type == VK_INDEX_TYPE_UINT16);
                        auto& group = sun_shadow_groups_[key];
                        group.commands.push_back({shadow_window.index_count, 1, first_index, int32_t(mesh.first_vertex), 0});
                        group.triangles += shadow_window.index_count / 3;
                    }
                    else if (shadow_window.index_count && !pass.record_sun_shadow(frame, mesh.vertex_buffer(), mesh.index_buffer(),
                            shadow_window.index_count, sun_mvp, mesh.material, mesh.mode == SurfaceMode::AlphaTest,
                            first_index, float(mesh.alpha_ref) / 255.f, mesh.first_vertex,
                            VK_NULL_HANDLE, base.tree_wave, &mesh.matrices))
                        return false;
                }
            }
        }
        return true;
    };
    if (prepared_casters)
    {
        for (uint32_t index : *prepared_casters)
            if (!draw_mesh(index))
                return false;
    }
    else
    {
        std::vector<uint8_t> visited(visuals_.size(), 0);
        const auto opening = frame.geometry_clip_bounds();
        const LevelSphereFrustum frustum(sun_mvp, opening ? &*opening : nullptr);
        const auto visit = [&](const auto &self, uint32_t index) -> bool {
            if (index >= visuals_.size())
                return false;
            if (visited[index])
                return true;
            visited[index] = 1;
            const LevelVisual &visual = visuals_[index];
            if (index < cull_bounds_.size())
            {
                const auto &sphere = cull_bounds_[index];
                const float radius = wind_expanded_radius(sphere[3], cull_wind_extents_[index], pass.tree_wind_amplitude());
                if (!frustum.visible(sphere[0], sphere[1], sphere[2], radius))
                    return true;
                if (receivers && !receivers->visible(sphere[0], sphere[1], sphere[2], radius))
                    return true;
            }
            if (!draw_mesh(index))
                return false;
            for (uint32_t child : visual.children)
                if (!self(self, child))
                    return false;
            return true;
        };
        for (uint32_t root : roots_)
            if (!visit(visit, root))
                return false;
    }
    if (batch_static)
    {
        auto& indirect = sun_shadow_commands_[frame.frame_index];
        VkDeviceSize offset = 0;
        for (size_t key = 0; key < sun_shadow_groups_.size(); ++key)
        {
            const auto& group = sun_shadow_groups_[key];
            if (group.commands.empty())
                continue;
            const auto& buffers = geometry_batches_[key / 2];
            const IndexBufferBinding indices = key % 2 ?
                IndexBufferBinding{buffers.compact_indices.handle(), VK_INDEX_TYPE_UINT16} :
                IndexBufferBinding{buffers.indices.handle()};
            const auto vertices = buffers.vertices.handle();
            if (group.commands.size() == 1)
            {
                const auto& command = group.commands.front();
                if (!pass.record_sun_shadow(frame, vertices, indices, command.indexCount, sun_mvp, VK_NULL_HANDLE,
                        false, command.firstIndex, 0.f, command.vertexOffset))
                    return false;
            }
            else
            {
                const VkDeviceSize bytes = group.commands.size() * sizeof(VkDrawIndexedIndirectCommand);
                std::string error;
                if (!indirect.write(offset, group.commands.data(), static_cast<size_t>(bytes), error))
                {
                    Msg("! [renderer-vulkan] sun shadow indirect upload failed: %s", error.c_str());
                    return false;
                }
                if (!pass.record_sun_shadow(frame, vertices, indices, 0, sun_mvp, VK_NULL_HANDLE, false, 0, 0.f,
                        0, VK_NULL_HANDLE, false, nullptr, indirect.handle(), offset,
                        static_cast<uint32_t>(group.commands.size()), group.triangles))
                    return false;
                offset += bytes;
            }
        }
    }
    return true;
}

namespace
{
uint32_t detail_random(uint32_t value)
{
    value ^= value >> 16;
    value *= 0x7feb352du;
    value ^= value >> 15;
    value *= 0x846ca68bu;
    return value ^ (value >> 16);
}
} // namespace

template<class Accept, class Height, class Emit>
static void generate_detail_slot(const DetailAssets& details, size_t index, unsigned grid_size,
    float sample_spacing, float density, Accept accept, Height height, Emit emit)
{
    const auto& cell = details.cells[index];
    const float slot_x = float(int(index % details.width) - details.offset_x) * 2.f;
    const float slot_z = float(int(index / details.width) - details.offset_z) * 2.f;
    for (unsigned rz = 0; rz < grid_size; ++rz)
        for (unsigned rx = 0; rx < grid_size; ++rx)
        {
            const uint32_t seed = detail_random(uint32_t(index) ^ (uint32_t(rx + rz * grid_size) * 0x9e3779b9u));
            const float u = (float(rx) + .5f) / grid_size;
            const float v = (float(rz) + .5f) / grid_size;
            float weights[4]{};
            float sum = 0.f;
            for (unsigned n = 0; n < 4; ++n)
            {
                if (cell.ids[n] == 63)
                    continue;
                const auto &p = cell.palette[n];
                weights[n] = (p[0] * (1 - u) + p[1] * u) * (1 - v) + (p[2] * (1 - u) + p[3] * u) * v;
                sum += weights[n];
            }
            if (sum <= 0.f || float(seed & 255u) / 255.f > density * std::min(1.f, sum / 15.f))
                continue;
            float choice = float((seed >> 8) & 65535u) / 65536.f * sum;
            unsigned model = 0;
            for (; model < 3 && choice >= weights[model]; ++model)
                choice -= weights[model];
            if (!accept(cell.ids[model])) continue;
            const float jx = float((seed >> 16) & 15u) / 16.f - .5f;
            const float jz = float((seed >> 20) & 15u) / 16.f - .5f;
            const float x = slot_x + (float(rx) + .5f + jx * .5f) * sample_spacing;
            const float z = slot_z + (float(rz) + .5f + jz * .5f) * sample_spacing;
            const float ground = height(x, z);
            if (ground < cell.ground)
                continue;
            const DetailPrototype &prototype = details.prototypes[cell.ids[model]];
            const auto range = prototype.placement_scale_range();
            const float t = float((seed >> 24) & 255u) / 255.f;
            emit(cell.ids[model], cell.baked_hemisphere, x, ground, z,
                                  float(seed & 65535u) * (6.2831853f / 65536.f),
                                  range[0] + t * (range[1] - range[0]));
        }
}

void GpuLevel::collect_detail_shadow_cells(float distance, float wind, const SunShadowReceivers* receivers,
    const std::vector<LocalLightUniform>* lights, std::vector<DetailCasterCell>& indices) const
{
    indices.clear();
    auto range = detail_generation_camera_;
    range[3] = std::min(range[3], distance);
    if (!(range[3] > 0.f) || details_.cells.empty()) return;
    if (detail_interaction_ && !detail_interaction_failed_) wind += 1.25f;
    std::array<float, 63> reach{};
    for (size_t i = 0; i < std::min(reach.size(), detail_meshes_.size()); ++i)
    {
        const auto& mesh = detail_meshes_[i];
        reach[i] = detail_wind_radius(mesh.detail_radius, mesh.detail_wind_extent, wind) *
            details_.prototypes[i].placement_scale_range()[1];
    }
    struct Face
    {
        uint32_t index;
        std::array<float, 4> sphere;
        LevelSphereFrustum frustum;
    };
    std::vector<Face> faces;
    if (lights)
    {
        for (const auto& light : *lights)
        {
            if (light.shadow_params[2] <= .5f) continue;
            const auto first = uint32_t(light.shadow_params[0]);
            if (first >= DetailSun || first % LocalShadowFaces) continue;
            const auto& p = light.position_range;
            const uint32_t count = light.color_type[3] >= .5f ? 1 : LocalShadowFaces;
            for (uint32_t i = 0; i < count; ++i)
                faces.push_back({first + i, {p[0], p[1], p[2], p[3]}, LevelSphereFrustum(light.shadow_matrices[i])});
        }
    }
    if (!receivers && faces.empty()) return;
    // Both placement paths register resident slots before any camera frustum culling.
    for (const auto& entry : detail_cache_)
    {
        const auto index = entry.first;
        const auto& cell = details_.cells[index];
        float radius = 0.f;
        for (auto id : cell.ids)
            if (id < reach.size()) radius = std::max(radius, reach[id]);
        if (!(radius > 0.f)) continue;
        const auto bounds = DetailShadowCell::bounds(int(index % details_.width) - details_.offset_x,
            int(index / details_.width) - details_.offset_z, cell.ground, cell.height, radius);
        if (!bounds.casts_into(range, faces.empty() ? receivers : nullptr)) continue;
        DetailCasterCell candidate{index, {}};
        if (receivers && (faces.empty() || receivers->visible_box(bounds.center, bounds.extent))) candidate.faces.set(DetailSun);
        for (const auto& face : faces)
            if (bounds.casts_into_face(face.sphere, face.frustum))
                candidate.faces.set(face.index);
        if (candidate.faces.any()) indices.push_back(candidate);
    }
    std::sort(indices.begin(), indices.end(), [](const auto& a, const auto& b) { return a.index < b.index; });
}

bool GpuLevel::prepare_detail_shadows(const FrameRecordingContext& frame, float wind,
    const SunShadowReceivers* receivers, const std::vector<LocalLightUniform>* lights, std::string& error) const
{
    auto& batch = detail_shadow_batches_[frame.frame_index];
    batch.count = 0;
    for (auto& ranges : batch.ranges) ranges.clear();
    if (detail_shadow_radius <= 0) return true;
    std::vector<DetailCasterCell> cells;
    collect_detail_shadow_cells(float(detail_shadow_radius), wind, receivers, lights, cells);
    if (cells.empty()) return true;

    const auto& camera = detail_generation_camera_;
    const float radius = std::min(camera[3], float(detail_shadow_radius));
    std::bitset<DetailSun + 1> active;
    for (const auto& cell : cells) active |= cell.faces;
    std::vector<uint32_t> active_faces;
    for (uint32_t face = 0; face <= DetailSun; ++face)
        if (active.test(face)) active_faces.push_back(face);
    struct Span { size_t cell; uint32_t count; };
    std::vector<std::vector<Span>> spans(detail_meshes_.size());
    std::vector<std::vector<DetailInstance>> groups(detail_meshes_.size());
    for (size_t n = 0; n < cells.size(); ++n)
    {
        const size_t index = cells[n].index;
        const float dx = float(int(index % details_.width) - details_.offset_x) * 2.f + 1.f - camera[0];
        const float dz = float(int(index / details_.width) - details_.offset_z) * 2.f + 1.f - camera[2];
        const auto lod = detail_shadow_lod(dx*dx + dz*dz, camera[3], radius);
        if (lod.coverage <= 0.f) continue;
        const auto append = [&](const DetailPlacement& p) {
            auto& runs = spans[p.model];
            if (runs.empty() || runs.back().cell != n) runs.push_back({n, 0});
            ++runs.back().count;
            // The depth-only stream uses the unused hemisphere channel for coverage.
            groups[p.model].push_back(detail_instance(p.x, p.y, p.z, p.yaw, p.scale * lod.scale, lod.coverage));
        };
        for (const auto& p : detail_cache_.at(index)) append(p);
        if (!detail_cache_gpu_only_) continue;
        // The camera dispatch deliberately removes offscreen slots. Recreate
        // opaque placements once from the same resident ground triangles.
        const auto ground = detail_ground_cache_.find(index);
        if (ground == detail_ground_cache_.end() || ground->second.empty()) continue;
        auto [it, inserted] = detail_shadow_cache_.try_emplace(index);
        if (inserted)
        {
            const auto& params = detail_generation_params_;
            const auto& cell = details_.cells[index];
            generate_detail_slot(details_, index, params.grid_size, params.sample_spacing, params.density,
                [&](uint8_t model) {
                    return model < detail_meshes_.size() && detail_meshes_[model].mode != SurfaceMode::Transparent;
                },
                [&](float x, float z) {
                    float best = cell.ground - 5.f;
                    for (const auto& t : ground->second)
                    {
                        const float ax = t.b[0]-t.a[0], az = t.b[2]-t.a[2];
                        const float bx = t.c[0]-t.a[0], bz = t.c[2]-t.a[2];
                        const float det = az*bx - ax*bz;
                        if (det < 1e-6f) continue;
                        const float u = (z-t.a[2])*bx - (x-t.a[0])*bz;
                        const float v = (x-t.a[0])*az - (z-t.a[2])*ax;
                        if (std::min(u,v) < 0.f || u+v > det) continue;
                        const float y = t.a[1] + (u/det)*(t.b[1]-t.a[1]) + (v/det)*(t.c[1]-t.a[1]);
                        if (y >= cell.ground && y <= cell.ground + cell.height + .1f) best = std::max(best, y);
                    }
                    return best;
                },
                [&](uint8_t model, uint8_t hemi, float x, float y, float z, float yaw, float scale) {
                    it->second.push_back({model, hemi, x, y, z, yaw, scale});
                });
        }
        for (const auto& p : it->second) append(p);
    }
    std::vector<DetailInstance> instances;
    for (uint32_t i = 0; i < groups.size(); ++i)
    {
        const auto& group = groups[i];
        if (group.empty()) continue;
        // Upload each instance once. Merge adjacent slots independently for each light face.
        uint32_t first = uint32_t(instances.size());
        for (const auto& span : spans[i])
        {
            const auto& mask = cells[span.cell].faces;
            for (uint32_t face : active_faces)
            {
                if (!mask.test(face)) continue;
                auto& ranges = batch.ranges[face];
                if (!ranges.empty() && ranges.back().model == i && ranges.back().first + ranges.back().count == first)
                    ranges.back().count += span.count;
                else
                    ranges.push_back({i, first, span.count});
            }
            first += span.count;
        }
        instances.insert(instances.end(), group.begin(), group.end());
    }
    if (instances.empty()) return true;
    auto& buffer = batch.instances;
    const auto bytes = instances.size() * sizeof(DetailInstance);
    if ((buffer.size() < bytes && !buffer.initialize(device_, std::max<VkDeviceSize>(bytes, buffer.size()*2),
            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, memory_, upload_.buffer, error)) ||
        !buffer.write(0, instances.data(), bytes, error))
        return false;
    batch.count = uint32_t(instances.size());
    return true;
}

bool GpuLevel::has_detail_shadow_face(uint32_t frame, uint32_t face) const
{
    const auto& batch = detail_shadow_batches_[frame];
    return batch.count && face < DetailSun && !batch.ranges[face].empty();
}

bool GpuLevel::record_detail_shadows(const FrameRecordingContext& frame, const DeferredPass& pass,
    const float (&projection)[16], uint32_t face) const
{
    const auto& batch = detail_shadow_batches_[frame.frame_index];
    if (!batch.count) return true;
    for (const auto& range : batch.ranges[face])
    {
        const auto& mesh = detail_meshes_[range.model];
        const float cutoff = float(std::max(mesh.alpha_ref, 1)) / 255.f;
        if (!pass.record_sun_shadow(frame, mesh.vertex_buffer(), mesh.index_buffer(), mesh.index_count,
                projection, mesh.material, true, 0, cutoff, 0, {}, false, &mesh.matrices, {}, 0, 0, 0,
                batch.instances.handle(), range.count, range.first))
            return false;
    }
    return true;
}

void GpuLevel::prepare_details(const Fvector &camera, float max_distance)
{
    visible_details_.clear();
    detail_generation_camera_ = {};
    detail_generation_params_ = {};
    detail_ground_cell_count_ = 0;
    if (details_.cells.empty() || !g_pGameLevel || !std::isfinite(camera.x) || !std::isfinite(camera.y) ||
        !std::isfinite(camera.z))
        return;
    max_distance = std::clamp(max_distance, 0.f, 80.f);
    if (max_distance < 1.f)
        return;
    const float spacing = std::isfinite(detail_spacing) ? std::clamp(detail_spacing, .25f, 1.f) : .5f;
    const unsigned grid_size = detail_grid_size(spacing);
    const float sample_spacing = 2.f / grid_size;
    const float density = sample_spacing * sample_spacing / (spacing * spacing);
    const int cx = static_cast<int>(std::floor(camera.x / 2.f)) + details_.offset_x;
    const int cz = static_cast<int>(std::floor(camera.z / 2.f)) + details_.offset_z;
    const int radius = static_cast<int>(max_distance / 2.f) + 1;
    bool gpu_generation = detail_generate_ && detail_cell_cull_ && !detail_gpu_generation_failed_;
    detail_generation_camera_ = {camera.x, camera.y, camera.z, max_distance};
    if (gpu_generation)
    {
        // Keep resident cells stable until the camera is near the edge of
        // the four-meter streaming apron. The exact view is still culled below.
        constexpr float travel = 3.5f;
        if (!detail_streaming_origin_ || detail_streaming_origin_->distance_to_xz_sqr(camera) > travel * travel ||
            std::abs(detail_streaming_origin_->y - camera.y) > travel)
            detail_streaming_origin_ = camera;
    }
    const Fvector& stream = gpu_generation ? *detail_streaming_origin_ : camera;
    const int sx = static_cast<int>(std::floor(stream.x / 2.f)) + details_.offset_x;
    const int sz = static_cast<int>(std::floor(stream.z / 2.f)) + details_.offset_z;
    const int stream_radius = radius + (gpu_generation ? 2 : 0);
    CDB::COLLIDER collider;
    struct NearbyCell
    {
        size_t index;
        float distance_squared;
    };
    std::vector<size_t> cells;
    std::vector<NearbyCell> updates;
    const float max_distance_squared = max_distance * max_distance;
    const float inverse_radius_squared = 1.f / max_distance_squared;
    for (int z = std::max(0, sz - stream_radius); z <= std::min(int(details_.height) - 1, sz + stream_radius); ++z)
    {
        const float dz = float(z - details_.offset_z) * 2.f + 1.f - camera.z;
        for (int x = std::max(0, sx - stream_radius); x <= std::min(int(details_.width) - 1, sx + stream_radius); ++x)
        {
            const float dx = float(x - details_.offset_x) * 2.f + 1.f - camera.x;
            const float distance_squared = dx * dx + dz * dz;
            const size_t index = size_t(z) * details_.width + x;
            const auto& cell = details_.cells[index];
            const float vertical_distance = std::abs(cell.ground - camera.y);
            const float stream_x = float(x - details_.offset_x) * 2.f + 1.f - stream.x;
            const float stream_z = float(z - details_.offset_z) * 2.f + 1.f - stream.z;
            if ((gpu_generation ? detail_streaming_cell(stream_x * stream_x + stream_z * stream_z,
                    std::abs(cell.ground - stream.y), cell.height, max_distance) :
                (distance_squared <= max_distance_squared && vertical_distance <= max_distance + cell.height)) &&
                std::any_of(cell.ids.begin(), cell.ids.end(), [](uint8_t id) { return id != 63; }))
            {
                cells.push_back(index);
                updates.push_back({index, distance_squared});
            }
        }
    }
    if (gpu_generation && !cells.empty())
    {
        // Decide before populating the caches so a large view can use CPU
        // placements and a later smaller view can resume GPU generation.
        uint32_t candidates{};
        std::string capacity_error;
        gpu_generation = detail_generate_->candidate_count(
            {static_cast<uint32_t>(cells.size()), grid_size, sample_spacing, density}, candidates, capacity_error);
    }
    if (!gpu_generation)
    {
        const auto out_of_range = [&](size_t index) {
            const float dx = float(int(index % details_.width) - details_.offset_x) * 2.f + 1.f - camera.x;
            const float dz = float(int(index / details_.width) - details_.offset_z) * 2.f + 1.f - camera.z;
            const auto& cell = details_.cells[index];
            return dx * dx + dz * dz > max_distance_squared ||
                std::abs(cell.ground - camera.y) > max_distance + cell.height;
        };
        cells.erase(std::remove_if(cells.begin(), cells.end(), out_of_range), cells.end());
        updates.erase(std::remove_if(updates.begin(), updates.end(),
            [&](const NearbyCell& cell) { return out_of_range(cell.index); }), updates.end());
    }
    if (detail_spacing_ != spacing || detail_cache_gpu_only_ != gpu_generation)
    {
        detail_cache_.clear();
        detail_shadow_cache_.clear();
        detail_ground_cache_.clear();
        detail_generation_cells_.clear();
        detail_generation_triangles_.clear();
        ++detail_ground_generation_;
        detail_spacing_ = spacing;
        detail_cache_gpu_only_ = gpu_generation;
    }
    updates.erase(std::remove_if(updates.begin(), updates.end(), [&](const NearbyCell& cell) {
        return detail_cache_.find(cell.index) != detail_cache_.end();
    }), updates.end());
    std::stable_sort(updates.begin(), updates.end(), [](const NearbyCell& a, const NearbyCell& b) {
        return a.distance_squared < b.distance_squared;
    });
#if defined(XR_PLATFORM_ANDROID)
    const auto prepare_begin = std::chrono::steady_clock::now();
#endif
    int updated = 0;
    for (const NearbyCell& nearby : updates)
    {
        const size_t index = nearby.index;
        const int x = int(index % details_.width), z = int(index / details_.width);
        const DetailCell &cell = details_.cells[index];
        const float slot_x = float(x - details_.offset_x) * 2.f;
        const float slot_z = float(z - details_.offset_z) * 2.f;
        auto found = detail_cache_.find(index);
        if (found == detail_cache_.end())
        {
            if (updated >= detail_update_cells)
                continue;
#if defined(XR_PLATFORM_ANDROID)
            if (updated &&
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - prepare_begin).count() >=
                    detail_prepare_ms)
                break;
#endif
            ++updated;
            std::vector<DetailPlacement> placements;
            // Query the slot once, then test its triangles for every
            // placement. A ray query per blade causes long frame stalls
            // whenever a new group of cells enters the camera radius.
            Fvector box_center, box_half;
            box_center.set(slot_x + 1.f, cell.ground + cell.height * .5f, slot_z + 1.f);
            box_half.set(1.f, cell.height * .5f + 5.f, 1.f);
            collider.box_query(CDB::OPT_FULL_TEST, g_pGameLevel->ObjectSpace.GetStaticModel(), box_center, box_half);
            const auto *tris = g_pGameLevel->ObjectSpace.GetStaticTris();
            const auto *verts = g_pGameLevel->ObjectSpace.GetStaticVerts();
            if (gpu_generation || (detail_interaction_ && !detail_interaction_failed_))
            {
                auto& ground = detail_ground_cache_[index];
                for (const auto& hit : *collider.r_get())
                {
                    const auto& tri = tris[hit.id];
                    const auto* material = GMLib.GetMaterialByIdx(tri.material);
                    if (!material || material->Flags.test(SGameMtl::flPassable))
                        continue;
                    const auto& a = verts[tri.verts[0]];
                    const auto& b = verts[tri.verts[1]];
                    const auto& c = verts[tri.verts[2]];
                    ground.push_back({{a.x, a.y, a.z, 0.f}, {b.x, b.y, b.z, 0.f}, {c.x, c.y, c.z, 0.f}});
                }
            }
            const bool needs_cpu_placements = !gpu_generation ||
                std::any_of(cell.ids.begin(), cell.ids.end(), [this](uint8_t id) {
                    return id < detail_meshes_.size() && detail_meshes_[id].mode == SurfaceMode::Transparent;
                });
            if (needs_cpu_placements)
            {
                generate_detail_slot(details_, index, grid_size, sample_spacing, density,
                    [&](uint8_t model) {
                        return model < detail_meshes_.size() &&
                            (!gpu_generation || detail_meshes_[model].mode == SurfaceMode::Transparent);
                    },
                    [&](float x, float z) {
                        Fvector origin, down;
                        origin.set(x, cell.ground + cell.height + 5.f, z);
                        down.set(0.f, -1.f, 0.f);
                        // Match the GLES decompressor: ignore passable faces
                        // and intersect only triangles belonging to this slot.
                        float ground = cell.ground - 5.f;
                        for (const auto &hit : *collider.r_get())
                        {
                            const auto &triangle = tris[hit.id];
                            const auto *material = GMLib.GetMaterialByIdx(triangle.material);
                            if (!material || material->Flags.test(SGameMtl::flPassable))
                                continue;
                            Fvector points[3]{verts[triangle.verts[0]], verts[triangle.verts[1]], verts[triangle.verts[2]]};
                            float u, v, range;
                            if (CDB::TestRayTri(origin, down, points, u, v, range, TRUE) && range >= 0.f &&
                                range <= cell.height + 10.f)
                            {
                                const float height = origin.y - range;
                                if (height >= cell.ground && height <= cell.ground + cell.height + .1f)
                                    ground = std::max(ground, height);
                            }
                        }
                        return ground;
                    },
                    [&](uint8_t model, uint8_t hemi, float x, float y, float z, float yaw, float scale) {
                        placements.push_back({model, hemi, x, y, z, yaw, scale});
                    });
            }
            found = detail_cache_.emplace(index, std::move(placements)).first;
        }
    }
    // Keep draw order independent of generation priority, so camera motion
    // does not invalidate the cached detail vertex buffers by reordering cells.
    for (size_t index : cells)
    {
        const auto found = detail_cache_.find(index);
        if (found == detail_cache_.end() || found->second.empty())
            continue;
        // Transparent details also use this path when GPU generation is active.
        const auto& cell = details_.cells[index];
        if (std::abs(cell.ground - camera.y) > max_distance + cell.height)
            continue;
        const float dx = float(int(index % details_.width) - details_.offset_x) * 2.f + 1.f - camera.x;
        const float dz = float(int(index / details_.width) - details_.offset_z) * 2.f + 1.f - camera.z;
        const float scale = detail_distance_scale((dx * dx + dz * dz) * inverse_radius_squared);
        if (scale <= 0.f)
            continue;
        const auto first = visible_details_.size();
        visible_details_.insert(visible_details_.end(), found->second.begin(), found->second.end());
        if (scale < 1.f)
            for (size_t i = first; i < visible_details_.size(); ++i)
                visible_details_[i].scale *= scale;
    }
    if (gpu_generation || (detail_interaction_ && !detail_interaction_failed_))
    {
        cells.erase(std::remove_if(cells.begin(), cells.end(), [&](size_t index) {
            const auto ground = detail_ground_cache_.find(index);
            return ground == detail_ground_cache_.end() || ground->second.empty();
        }), cells.end());
        const bool unchanged = std::equal(cells.begin(), cells.end(),
            detail_generation_cells_.begin(), detail_generation_cells_.end(),
            [](size_t index, const DetailGenerateSlot& slot) { return index == slot.data[0]; });
        if (!unchanged)
        {
            ++detail_ground_generation_;
            detail_generation_cells_.clear();
            detail_generation_triangles_.clear();
            for (size_t index : cells)
            {
                const auto& cell = details_.cells[index];
                const auto& ground = detail_ground_cache_.at(index);
                DetailGenerateSlot slot{};
                slot.bounds[0] = float(int(index % details_.width) - details_.offset_x) * 2.f;
                slot.bounds[1] = float(int(index / details_.width) - details_.offset_z) * 2.f;
                slot.bounds[2] = cell.ground;
                slot.bounds[3] = cell.height;
                slot.data[0] = uint32_t(index);
                slot.data[2] = uint32_t(detail_generation_triangles_.size());
                slot.data[3] = uint32_t(ground.size());
                // Palette corners are four bits each, stored one per byte.
                slot.palettes[0] = uint32_t(cell.baked_hemisphere) << 28;
                for (unsigned model = 0; model < 4; ++model)
                {
                    slot.data[1] |= uint32_t(cell.ids[model]) << (8 * model);
                    for (unsigned corner = 0; corner < 4; ++corner)
                        slot.palettes[model] |= uint32_t(cell.palette[model][corner]) << (8 * corner);
                }
                detail_generation_cells_.push_back(slot);
                detail_generation_triangles_.insert(detail_generation_triangles_.end(), ground.begin(), ground.end());
            }
        }
        detail_ground_cell_count_ = static_cast<uint32_t>(detail_generation_cells_.size());
        if (gpu_generation)
            detail_generation_params_ = {detail_ground_cell_count_, grid_size, sample_spacing, density, 1,
                camera.x, camera.z, inverse_radius_squared};
    }
    if (detail_cache_.size() > 4096)
    {
        for (auto it = detail_cache_.begin(); it != detail_cache_.end();)
        {
            const int x = static_cast<int>(it->first % details_.width);
            const int z = static_cast<int>(it->first / details_.width);
            if (std::abs(x - cx) > radius * 2 || std::abs(z - cz) > radius * 2)
            {
                detail_ground_cache_.erase(it->first);
                detail_shadow_cache_.erase(it->first);
                it = detail_cache_.erase(it);
            }
            else
                ++it;
        }
    }
}

bool GpuLevel::enable_gpu_details(PFN_vkGetDeviceProcAddr get, const VkPhysicalDeviceLimits& limits,
    std::string& error)
{
    if (detail_meshes_.empty())
        return true;
    auto cull = std::make_unique<DetailCullPass>();
    const auto slots = detail_meshes_.size() * FrameContext::FramesInFlight;
    if (slots > 1024 || !cull->initialize(device_, get, limits, static_cast<uint32_t>(slots),
            pass_->pipeline_cache(), error))
    {
        if (error.empty()) error = "too many GPU detail prototypes";
        return false;
    }
    auto generate = std::make_unique<DetailGeneratePass>();
    auto cell_cull = std::make_unique<DetailCellCullPass>();
    if (generate->initialize(device_, get, limits, FrameContext::FramesInFlight,
            pass_->pipeline_cache(), read_engine_shader, error) &&
        cell_cull->initialize(device_, get, limits, FrameContext::FramesInFlight,
            pass_->pipeline_cache(), error))
    {
        detail_generate_ = std::move(generate);
        detail_cell_cull_ = std::move(cell_cull);
    }
    else
    {
        Msg("! [renderer-vulkan] GPU detail generation unavailable: %s", error.c_str());
        error.clear();
    }
    detail_cull_ = std::move(cull);
    return true;
}

bool GpuLevel::detail_ground_source(uint32_t frame_index, DetailGroundSource& source, std::string& error) const
{
    source = {};
    if (frame_index>=detail_generation_frames_.size())
    { error="invalid detail ground frame slot"; return false; }
    source.cell_count=detail_ground_cell_count_;
    source.width=details_.width; source.height=details_.height;
    source.offset_x=details_.offset_x; source.offset_z=details_.offset_z;
    source.revision=detail_ground_generation_;
    if (!source.cell_count) return true;
    auto& data=detail_generation_frames_[frame_index];
    const bool same_inputs=data.ground_generation==detail_ground_generation_ &&
        std::equal(data.uploaded_cell_ids.begin(),data.uploaded_cell_ids.end(),
            detail_generation_cells_.begin(),detail_generation_cells_.end(),
            [](uint32_t id,const DetailGenerateSlot& cell) { return id==cell.data[0]; });
    if (!same_inputs)
    {
        const auto upload=[&](BufferResource& buffer,const auto& input) {
            const VkDeviceSize bytes=input.size()*sizeof(input.front());
            return (buffer.size()>=bytes || buffer.initialize(device_,bytes,VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,memory_,upload_.buffer,error)) &&
                buffer.write(0,input.data(),bytes,error);
        };
        data.uploaded_cell_ids.clear();
        if (!upload(data.cells,detail_generation_cells_) || !upload(data.triangles,detail_generation_triangles_)) return false;
        data.uploaded_cell_ids.reserve(detail_generation_cells_.size());
        for (const auto& cell : detail_generation_cells_) data.uploaded_cell_ids.push_back(cell.data[0]);
        data.ground_generation=detail_ground_generation_;
        ++data.source_revision;
    }
    source.cells=&data.cells; source.triangles=&data.triangles;
    return true;
}

bool GpuLevel::enable_detail_interaction(VkPhysicalDevice physical, PFN_vkGetDeviceProcAddr get,
    const VkPhysicalDeviceLimits& limits, const FrameDispatch& vk, std::string& error)
{
    if (detail_interaction_) return true;
    if (!detail_generate_ || detail_meshes_.empty()) return true;
    const size_t slots=(detail_meshes_.size()+2)*FrameContext::FramesInFlight;
    if (slots>1024) { error="too many detail interaction prototypes"; return false; }
    auto pool=std::make_unique<FrameImagePool>();
    if (!pool->initialize(device_,memory_,{vk.create_image,vk.destroy_image,vk.get_image_memory_requirements,
            vk.allocate_memory,vk.free_memory,vk.bind_image_memory}))
    { error="cannot initialize detail interaction image pool"; return false; }
    auto field=std::make_unique<DetailInteractionField>();
#if defined(XR_PLATFORM_ANDROID)
    constexpr uint32_t field_size=512;
    constexpr float field_texel=.125f;
#else
    constexpr uint32_t field_size=1024;
    constexpr float field_texel=.0625f;
#endif
    if (!field->initialize(physical,device_,get,limits,memory_,upload_.buffer,vk,*pool,
            FrameContext::FramesInFlight,pass_->pipeline_cache(),error,field_size,field_texel)) return false;
    auto bend=std::make_unique<DetailBendPass>();
    if (!bend->initialize(device_,get,limits,static_cast<uint32_t>(slots),pass_->pipeline_cache(),error)) return false;
    detail_interaction_pool_=std::move(pool);
    detail_interaction_=std::move(field);
    detail_bend_=std::move(bend);
    return true;
}

bool GpuLevel::record_detail_interaction(const FrameRecordingContext& frame, std::string& error) const
{
    if (!detail_interaction_ || !detail_bend_ || detail_interaction_failed_ || frame.frame_index>=gpu_detail_batches_.size() ||
        !gpu_detail_recorded_[frame.frame_index]) return true;
    DetailGroundSource source;
    if (!detail_ground_source(frame.frame_index,source,error)) return false;
    DetailInteractionField::Ground ground{source.cells,source.triangles,source.cell_count,
        source.width,source.height,source.offset_x,source.offset_z,source.revision};
    auto contacts=xray::grass::snapshot();
    // The collector orders objects nearest-first; the field shader has a
    // bounded per-pixel loop and consumes only its first 64 contacts.
    if (contacts.entities.size()>64) contacts.entities.resize(64);
    const float camera[]{Device.vCameraPosition.x,Device.vCameraPosition.z};
    DetailInteractionField::Output field;
    if (!detail_interaction_->record(frame,ground,contacts.entities,camera,Device.fTimeDelta,1.f,.5f,field,error))
        return false;
    const auto& batches=gpu_detail_batches_[frame.frame_index];
    const uint32_t first=static_cast<uint32_t>(frame.frame_index*(detail_meshes_.size()+2));
    detail_bend_->begin(frame.command_buffer);
    bool recorded = true;
    for (size_t model=0; model<batches.size(); ++model)
    {
        const auto& batch=batches[model];
        if (batch.count && !detail_bend_->record(frame.command_buffer,first+static_cast<uint32_t>(model),
                batch.instances,&batch.arguments,batch.count,field,error))
        {
            recorded = false;
            break;
        }
    }
    const auto count=transparent_detail_draws_[frame.frame_index].size();
    if (recorded && count)
        recorded = detail_bend_->record(frame.command_buffer,first+static_cast<uint32_t>(detail_meshes_.size()),
            transparent_detail_instances_[frame.frame_index],nullptr,static_cast<uint32_t>(count),field,error);
    const auto& shadow = detail_shadow_batches_[frame.frame_index];
    if (recorded && detail_shadow_radius > 0 && shadow.count)
        recorded = detail_bend_->record(frame.command_buffer, first + static_cast<uint32_t>(detail_meshes_.size()+1),
            shadow.instances, nullptr, shadow.count, field, error);
    detail_bend_->end(frame.command_buffer);
    return recorded;
}

bool GpuLevel::record_generated_details(const FrameRecordingContext& frame, const float (&mvp)[16],
    std::string& error, float wind_amplitude) const
{
    auto& data = detail_generation_frames_[frame.frame_index];
    auto& batches = gpu_detail_batches_[frame.frame_index];
    batches.resize(detail_meshes_.size());

    constexpr auto storage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    constexpr auto host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    constexpr auto local = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    const auto ensure = [&](BufferResource& buffer, VkDeviceSize size, VkBufferUsageFlags usage,
                            VkMemoryPropertyFlags properties) {
        return buffer.size() >= size || buffer.initialize(device_, size, usage, properties, memory_, upload_.buffer, error);
    };
    const auto upload = [&](BufferResource& buffer, const auto& source) {
        const VkDeviceSize bytes = source.size() * sizeof(source.front());
        return ensure(buffer, bytes, storage, host) && buffer.write(0, source.data(), bytes, error);
    };
    const uint32_t grid = detail_generation_params_.grid_size;
    uint32_t candidates{};
    if (!detail_generate_->candidate_count(detail_generation_params_, candidates, error))
        return false;
    const uint32_t per_cell = grid * grid;
    if (!detail_generation_prototypes_.handle())
    {
        std::vector<std::array<float, 2>> scales;
        scales.reserve(details_.prototypes.size());
        for (const auto& prototype : details_.prototypes)
            scales.push_back(prototype.placement_scale_range());
        if (!upload(detail_generation_prototypes_, scales))
        {
            detail_generation_prototypes_.destroy();
            return false;
        }
    }
    DetailGroundSource ground_source;
    if (!detail_ground_source(frame.frame_index,ground_source,error)) return false;
    if (data.model_revision!=data.source_revision || data.model_grid!=grid)
    {
        data.model_capacities.assign(batches.size(), 0);
        for (const auto& cell : detail_generation_cells_)
        {
            uint64_t counted = 0;
            for (unsigned i = 0; i < 4; ++i)
            {
                const uint32_t model = (cell.data[1] >> (8 * i)) & 255u;
                if (model < data.model_capacities.size() && model < 63u && !(counted & (uint64_t(1) << model)))
                {
                    data.model_capacities[model] += per_cell;
                    counted |= uint64_t(1) << model;
                }
            }
        }
        data.model_revision=data.source_revision;
        data.model_grid=grid;
    }
    float margin = 0.f;
    for (size_t i = 0; i < detail_meshes_.size(); ++i)
        margin = std::max(margin, detail_wind_radius(detail_meshes_[i].detail_radius,
            detail_meshes_[i].detail_wind_extent, wind_amplitude) * details_.prototypes[i].placement_scale_range()[1]);
    if (!ensure(data.placed, VkDeviceSize(candidates) * sizeof(GeneratedDetail), storage, local) ||
        !ensure(data.visible_cells, (VkDeviceSize(detail_generation_params_.slot_count) + 1) * sizeof(uint32_t),
            storage | VK_BUFFER_USAGE_TRANSFER_DST_BIT, local) ||
        !ensure(data.dispatch, sizeof(VkDispatchIndirectCommand),
            storage | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, local) ||
        !detail_cell_cull_->record(frame.command_buffer, frame.frame_index, data.cells, data.visible_cells,
            data.dispatch, mvp, detail_generation_camera_.data(), margin, detail_generation_params_, error))
        return false;

    const auto& params = detail_generation_params_;
    const DetailPlacementInputs inputs{data.source_revision, grid, params.sample_spacing, params.density};
    const bool regenerate = !data.placed_inputs || !data.placed_inputs->matches(inputs);
    if (regenerate)
    {
        // Generate into world-cell order. Camera visibility and distance fade
        // are applied by culling without intersecting the ground again.
        const DetailGeneratePass::Parameters placement{params.slot_count, grid, params.sample_spacing, params.density};
        if (!detail_generate_->record(frame.command_buffer, frame.frame_index, data.cells, data.triangles,
                detail_generation_prototypes_, data.placed, placement, error))
            return false;
    }

    std::vector<DetailCullPass::Batch> dispatches;
    dispatches.reserve(batches.size());
    for (size_t model = 0; model < batches.size(); ++model)
    {
        auto& batch = batches[model];
        batch.count = detail_meshes_[model].mode == SurfaceMode::Transparent ? 0 : data.model_capacities[model];
        if (!batch.count)
            continue;
        if (!ensure(batch.instances, VkDeviceSize(batch.count) * sizeof(DetailInstance),
                storage | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, local) ||
            !ensure(batch.arguments, sizeof(VkDrawIndexedIndirectCommand),
                storage | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, local))
            return false;
        dispatches.push_back({static_cast<uint32_t>(frame.frame_index * batches.size() + model),
            data.placed, batch.instances, batch.arguments, candidates, batch.count, detail_meshes_[model].index_count,
            detail_wind_radius(detail_meshes_[model].detail_radius,
                detail_meshes_[model].detail_wind_extent, wind_amplitude), static_cast<uint32_t>(model)});
    }
    const DetailCullPass::CellSelection selection{data.visible_cells, data.dispatch, per_cell,
        params.camera_x, params.camera_z, params.inverse_radius_squared};
    if (!detail_cull_->record(frame.command_buffer, dispatches, mvp, error, &selection))
        return false;
    if (regenerate)
        data.pending_inputs = inputs;
    return true;
}

void GpuLevel::commit_detail_generation(uint32_t slot) const
{
    if (slot >= detail_generation_frames_.size())
        return;
    auto& data = detail_generation_frames_[slot];
    if (data.pending_inputs)
    {
        data.placed_inputs = data.pending_inputs;
        data.pending_inputs.reset();
    }
}

void GpuLevel::discard_detail_generation() const
{
    for (auto& data : detail_generation_frames_)
        if (data.pending_inputs)
        {
            data.placed_inputs.reset();
            data.pending_inputs.reset();
        }
}

bool GpuLevel::record_detail_cull(const FrameRecordingContext& frame, const float (&mvp)[16],
    std::string& error, float wind_amplitude) const
{
    // Interaction displaces the tip by up to 1.25 times its weighted height.
    if (detail_interaction_ && !detail_interaction_failed_) wind_amplitude += 1.25f;
    const auto slot = frame.frame_index;
    if (slot >= gpu_detail_batches_.size())
        return true;
    detail_generation_frames_[slot].pending_inputs.reset();
    gpu_detail_recorded_[slot] = false;
    if (!detail_cull_ || !(frame.command_queue_flags & VK_QUEUE_COMPUTE_BIT))
    {
        if (detail_generate_)
            detail_gpu_generation_failed_ = true;
        return true;
    }

    if (detail_generate_ && !detail_gpu_generation_failed_ && detail_generation_params_.slot_count)
    {
        if (!record_generated_details(frame, mvp, error, wind_amplitude))
        {
            detail_gpu_generation_failed_ = true;
            return false;
        }
        gpu_detail_recorded_[slot] = true;
        return true;
    }

    std::vector<std::vector<DetailCullInput>> grouped(detail_meshes_.size());
    for (const auto& placement : visible_details_)
    {
        if (placement.model >= detail_meshes_.size())
            return false;
        if (detail_meshes_[placement.model].mode != SurfaceMode::Transparent)
            grouped[placement.model].push_back(
                {placement.x, placement.y, placement.z, placement.yaw, placement.scale, placement.hemisphere()});
    }
    auto& batches = gpu_detail_batches_[slot];
    batches.resize(grouped.size());
    std::vector<DetailCullPass::Batch> dispatches;
    dispatches.reserve(batches.size());
    constexpr auto host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    constexpr auto local = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    const auto ensure = [&](BufferResource& buffer, VkDeviceSize size, VkBufferUsageFlags usage,
                            VkMemoryPropertyFlags memory) {
        return buffer.size() >= size || buffer.initialize(device_, size, usage, memory, memory_, upload_.buffer, error);
    };
    for (size_t model = 0; model < grouped.size(); ++model)
    {
        const auto& inputs = grouped[model];
        auto& batch = batches[model];
        batch.count = static_cast<uint32_t>(inputs.size());
        if (!batch.count)
            continue;
        constexpr auto storage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        if (!ensure(batch.placements, VkDeviceSize(batch.count) * sizeof(DetailCullInput), storage, host) ||
            !ensure(batch.instances, VkDeviceSize(batch.count) * sizeof(DetailInstance),
                storage | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, local) ||
            !ensure(batch.arguments, sizeof(VkDrawIndexedIndirectCommand),
                storage | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, local) ||
            !batch.placements.write(0, inputs.data(), inputs.size() * sizeof(DetailCullInput), error))
            return false;
        dispatches.push_back({static_cast<uint32_t>(slot * grouped.size() + model),
            batch.placements, batch.instances, batch.arguments, batch.count, batch.count, detail_meshes_[model].index_count,
            detail_wind_radius(detail_meshes_[model].detail_radius,
                detail_meshes_[model].detail_wind_extent, wind_amplitude)});
    }
    if (!detail_cull_->record(frame.command_buffer, dispatches, mvp, error))
        return false;
    gpu_detail_recorded_[slot] = true;
    return true;
}

bool GpuLevel::record_details(const FrameRecordingContext &frame, const DeferredPass &pass,
                              const float (&mvp)[16]) const
{
    if (frame.frame_index >= detail_batches_.size())
        return false;
    if (gpu_detail_recorded_[frame.frame_index])
    {
        const auto& batches = gpu_detail_batches_[frame.frame_index];
        for (size_t i = 0; i < batches.size(); ++i)
        {
            const auto& batch = batches[i];
            if (!batch.count)
                continue;
            const auto& mesh = detail_meshes_[i];
            if (textures_) textures_->visible_material(mesh.material, Device.dwFrame, UINT32_MAX, true);
            const auto& node = mesh.pass_graph.passes[0];
            if (!pass.record_geometry(frame, mesh.vertex_buffer(), mesh.index_buffer(), mesh.index_count, mvp,
                    mesh.material, mesh.mode, 0, node.vertex.c_str(), node.fragment.c_str(),
                    float(mesh.alpha_ref) / 255.f, nullptr, mesh.terrain_scale, nullptr, nullptr, 0,
                    &mesh.matrices, batch.instances.handle(), 1, batch.arguments.handle(), 0, 1,
                    node.shader_variant_hash))
                return false;
        }
        return true;
    }
    auto &buffers = detail_batches_[frame.frame_index];
    if (buffers.size() != detail_meshes_.size())
        buffers.resize(detail_meshes_.size());
    uint64_t signature = 14695981039346656037ull;
    std::vector<std::vector<DetailInstance>> grouped(detail_meshes_.size());
    const LevelSphereFrustum frustum(mvp);
    for (const auto &p : visible_details_)
    {
        if (p.model >= detail_meshes_.size())
            return false;
        const auto& mesh = detail_meshes_[p.model];
        if (mesh.mode == SurfaceMode::Transparent ||
            !frustum.visible(p.x, p.y, p.z, detail_wind_radius(mesh.detail_radius,
                mesh.detail_wind_extent, pass.detail_wind_amplitude() +
                    (detail_interaction_ && !detail_interaction_failed_ ? 1.25f : 0.f)) *
                std::abs(p.scale)))
            continue;
        auto instance = detail_instance(p.x, p.y, p.z, p.yaw, p.scale, p.hemisphere());
        const auto *bytes = reinterpret_cast<const uint8_t *>(&instance);
        for (size_t i = 0; i < sizeof(instance); ++i)
            signature = (signature ^ bytes[i]) * 1099511628211ull;
        signature = (signature ^ p.model) * 1099511628211ull;
        grouped[p.model].push_back(instance);
    }
    const bool changed = detail_signatures_[frame.frame_index] != signature;
    for (size_t i = 0; i < grouped.size(); ++i)
    {
        auto &buffer = buffers[i];
        const auto &instances = grouped[i];
        const auto &mesh = detail_meshes_[i];
        if (changed)
        {
            buffer.instance_count = uint32_t(instances.size());
            if (!instances.empty())
            {
                std::string error;
                const size_t bytes = instances.size() * sizeof(DetailInstance);
                if ((buffer.vertices.size() < bytes &&
                     !buffer.vertices.initialize(
                         device_, std::max<VkDeviceSize>(bytes, buffer.vertices.size() * 2 + 4096),
                         VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, memory_,
                         upload_.buffer, error)) ||
                    !buffer.vertices.write(0, instances.data(), bytes, error))
                {
                    Msg("! [renderer-vulkan] detail instances: %s", error.c_str());
                    return false;
                }
            }
        }
        if (!buffer.instance_count)
            continue;
        if (textures_) textures_->visible_material(mesh.material, Device.dwFrame, UINT32_MAX, true);
        const auto &node = mesh.pass_graph.passes[0];
        if (!pass.record_geometry(frame, mesh.vertex_buffer(), mesh.index_buffer(), mesh.index_count, mvp,
                                  mesh.material, mesh.mode, 0, node.vertex.c_str(), node.fragment.c_str(),
                                  float(mesh.alpha_ref) / 255.f, nullptr, mesh.terrain_scale, nullptr, nullptr, 0,
                                  &mesh.matrices, buffer.vertices.handle(), buffer.instance_count,
                                  VK_NULL_HANDLE, 0, 0, node.shader_variant_hash))
            return false;
    }
    detail_signatures_[frame.frame_index] = signature;
    return true;
}

bool GpuLevel::prepare_transparent_details(const FrameRecordingContext &frame, const float (&mvp)[16],
                                           float wind_amplitude) const
{
    if (detail_interaction_ && !detail_interaction_failed_) wind_amplitude += 1.25f;
    if (frame.frame_index >= transparent_detail_instances_.size())
        return false;
    auto &draws = transparent_detail_draws_[frame.frame_index];
    draws.clear();
    std::vector<const DetailPlacement *> visible;
    visible.reserve(visible_details_.size());
    const LevelSphereFrustum frustum(mvp);
    for (const DetailPlacement &placement : visible_details_)
    {
        if (placement.model >= detail_meshes_.size())
            return false;
        const auto& mesh = detail_meshes_[placement.model];
        if (mesh.mode == SurfaceMode::Transparent && frustum.visible(placement.x, placement.y, placement.z,
                detail_wind_radius(mesh.detail_radius, mesh.detail_wind_extent, wind_amplitude) * std::abs(placement.scale)))
            visible.push_back(&placement);
    }
    const auto distance = [](const DetailPlacement *placement) {
        const float dx = placement->x - Device.vCameraPosition.x;
        const float dy = placement->y - Device.vCameraPosition.y;
        const float dz = placement->z - Device.vCameraPosition.z;
        return dx * dx + dy * dy + dz * dz;
    };
    if (visible.empty())
        return true;

    std::vector<DetailInstance> instances;
    instances.reserve(visible.size());
    // Keep one instance per global transparent-sort entry. The draw binds its
    // byte offset, so interleaving details with other transparent surfaces does
    // not require transformed vertex/index copies or drawIndirectFirstInstance.
    for (const DetailPlacement *placement : visible)
    {
        if (instances.size() >= UINT32_MAX)
            return false;
        draws.push_back({placement->model, static_cast<uint32_t>(instances.size()), distance(placement)});
        instances.push_back(detail_instance(placement->x, placement->y, placement->z, placement->yaw, placement->scale,
            placement->hemisphere()));
    }
    auto &buffer = transparent_detail_instances_[frame.frame_index];
    std::string error;
    const size_t bytes = instances.size() * sizeof(DetailInstance);
    if ((buffer.size() < bytes && !buffer.initialize(device_,
            std::max<VkDeviceSize>(bytes, buffer.size() ? buffer.size() * 2 : 4096),
            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, memory_, upload_.buffer, error)) ||
        !buffer.write(0, instances.data(), bytes, error))
    {
        Msg("! [renderer-vulkan] transparent detail upload: %s", error.c_str());
        return false;
    }
    return true;
}

bool GpuLevel::append_transparent_details(uint32_t frame_index, std::vector<TransparentDrawRef>& draws) const
{
    if (frame_index >= transparent_detail_draws_.size()) return false;
    const auto& prepared = transparent_detail_draws_[frame_index];
    for (size_t i = 0; i < prepared.size(); ++i)
        draws.push_back({prepared[i].distance, false, i, false, true});
    return true;
}

bool GpuLevel::record_transparent_detail_velocity(size_t draw_index, const FrameRecordingContext& frame,
    const ObjectVelocityPass& pass, const float (&current_mvp)[16], const float (&previous_mvp)[16],
    const DetailWindParameters& current_wind, const DetailWindParameters& previous_wind) const
{
    if (frame.frame_index >= transparent_detail_draws_.size() ||
        draw_index >= transparent_detail_draws_[frame.frame_index].size()) return false;
    const auto& draw = transparent_detail_draws_[frame.frame_index][draw_index];
    const auto& mesh = detail_meshes_[draw.model];
    float rows[8]{1.f, 0.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f};
    if (mesh.matrices.enabled[0])
    {
        const auto matrix = mesh.matrices.values[0].evaluate(Device.fTimeGlobal,
            reinterpret_cast<const float*>(&Device.mView));
        for (size_t row = 0; row < 2; ++row)
            std::copy(matrix[row].begin(), matrix[row].end(), rows + row * 4);
    }
    return pass.draw_details(frame, mesh.vertex_buffer(), mesh.index_buffer(), mesh.index_count,
        transparent_detail_instances_[frame.frame_index].handle(), 1, current_mvp, previous_mvp,
        current_wind, previous_wind, mesh.material, .01f, rows, VK_NULL_HANDLE, true,
        VkDeviceSize(draw.instance) * sizeof(DetailInstance));
}

bool GpuLevel::record_transparent_detail(size_t draw_index, const FrameRecordingContext &frame,
                                         const DeferredPass &pass, const float (&mvp)[16]) const
{
    if (frame.frame_index >= transparent_detail_instances_.size() ||
        draw_index >= transparent_detail_draws_[frame.frame_index].size() ||
        !transparent_detail_instances_[frame.frame_index].handle())
        return false;
    const auto &draw = transparent_detail_draws_[frame.frame_index][draw_index];
    const auto &instances = transparent_detail_instances_[frame.frame_index];
    const Mesh &mesh = detail_meshes_[draw.model];
    const auto &node = mesh.pass_graph.passes[0];
    {
        const char *failure = nullptr;
        if (!pass.record_transparent(frame, mesh.vertex_buffer(), mesh.index_buffer(), mesh.index_count, mvp,
                                     mesh.material, 0, node.vertex.c_str(), node.fragment.c_str(), &failure,
                                     float(mesh.alpha_ref) / 255.f, nullptr, mesh.terrain_scale, 0, &mesh.matrices,
                                     node.shader_variant_hash, instances.handle(),
                                     VkDeviceSize(draw.instance) * sizeof(DetailInstance)))
        {
            Msg("! [renderer-vulkan] transparent detail shader='%s' texture='%s': %s",
                details_.prototypes[draw.model].shader.c_str(), details_.prototypes[draw.model].texture.c_str(),
                failure ? failure : "unknown");
            return false;
        }
    }
    return true;
}

bool GpuLevel::record_visual(size_t index, const FrameRecordingContext &frame, const DeferredPass &pass,
                             const float (&mvp)[16], GeometryPhase phase, float lod, bool cull_static,
                             bool secondary_only, int priority_filter, const VisibilitySelection* visibility_selection,
                             const LevelSphereFrustum* shared_frustum) const
{
    if (!cull_static || shared_frustum)
        return record_visual(index, frame, pass, mvp, phase, lod, cull_static ? shared_frustum : nullptr,
            secondary_only, priority_filter, visibility_selection);
    const LevelSphereFrustum frustum(mvp);
    return record_visual(index, frame, pass, mvp, phase, lod, &frustum,
        secondary_only, priority_filter, visibility_selection);
}

bool GpuLevel::record_visual(size_t index, const FrameRecordingContext &frame, const DeferredPass &pass,
                             const float (&mvp)[16], GeometryPhase phase, float lod, const LevelSphereFrustum* frustum,
                             bool secondary_only, int priority_filter, const VisibilitySelection* visibility_selection) const
{
    if (index >= visuals_.size())
        return false;
    if (index < visual_phases_.size() && !(visual_phases_[index] & (secondary_only                        ? 4
                                                                    : phase == GeometryPhase::Transparent ? 2
                                                                                                          : 1)))
        return true;
    if (phase == GeometryPhase::Transparent && !secondary_only && priority_filter >= 0 &&
        !has_transparent_priority(index, static_cast<uint8_t>(priority_filter)))
        return true;
    const LevelVisual &visual = visuals_[index];
    if (visual.type == 6) visibility_selection = nullptr;
    // Rebuilt bounds enclose every descendant. Reject an offscreen branch
    // once instead of walking its leaves again for each material priority.
    const auto &sphere = cull_bounds_[index];
    const float radius = wind_expanded_radius(sphere[3], cull_wind_extents_[index], pass.tree_wind_amplitude());
    if (frustum && !frustum->visible(sphere[0], sphere[1], sphere[2], radius))
        return true;
#if defined(XR_PLATFORM_ANDROID)
    if (Device.dwPrecacheFrame)
    {
        char context[96];
        std::snprintf(context, sizeof(context), "vulkan level visual=%zu mesh=%d phase=%d", index, visual.mesh,
                      static_cast<int>(phase));
        android_set_load_context(context);
    }
#endif
    const float billboard_alpha = lod_billboard_alpha(
        visual, frame.extent, Device.fFOV, Device.vCameraPosition);
    if (visual.type == 6 && visual.bounds[9] > 0.f && billboard_alpha < 0.f)
        return true;
    if (billboard_alpha >= 96.f/255.f && phase == GeometryPhase::OpaqueAndAlphaTest)
    {
        Fvector direction;
        direction.set(visual.bounds[6] - Device.vCameraPosition.x, visual.bounds[7] - Device.vCameraPosition.y,
                      visual.bounds[8] - Device.vCameraPosition.z);
        auto views = select_lod_views(visual.lod_normals, {direction.x, direction.y, direction.z});
        if (views.first > views.second)
        {
            std::swap(views.first, views.second);
            views.weight = 1.f - views.weight;
        }
        const auto facet = views.first;
        const int32_t mesh_index = visual.lod_facets[facet];
        if (mesh_index < 0 || size_t(mesh_index) >= meshes_.size())
            return false;
        const Mesh &mesh = meshes_[mesh_index];
        const bool transparent = mesh.mode == SurfaceMode::Transparent;
        if ((phase == GeometryPhase::Transparent) != transparent ||
            (transparent && (mesh.secondary_opaque != secondary_only ||
                             (!secondary_only && priority_filter >= 0 && mesh.priority != priority_filter))))
            return true;
        if (textures_)
            textures_->visible_material(mesh.material, Device.dwFrame, UINT32_MAX, true);
        const char *vertex = "vk\\level_lod.vs";
        const char *fragment = "vk\\level_lod.ps";
#if defined(XR_PLATFORM_ANDROID)
        if (Device.dwPrecacheFrame)
        {
            char context[192];
            std::snprintf(context, sizeof(context),
                          "vulkan level visual=%zu mesh=%d phase=%d water=%d indices=%u set=%llu", index, mesh_index,
                          static_cast<int>(phase), mesh.water ? 1 : 0, mesh.index_count,
                          descriptor_number(mesh.material));
            android_set_load_context(context);
        }
#endif
        const char *failure = nullptr;
        Fmatrix view_projection, offset, shifted;
        std::memcpy(&view_projection, mvp, sizeof(mvp));
        direction.normalize_safe().mul(-.5f * visual.bounds[9]);
        offset.translate(direction);
        shifted.mul(view_projection, offset);
        float billboard_mvp[16];
        std::memcpy(billboard_mvp, &shifted, sizeof(billboard_mvp));
        const bool completed = pass.record_geometry(frame, mesh.vertex_buffer(), mesh.index_buffer(), 6, billboard_mvp,
            mesh.material, SurfaceMode::AlphaTest, mesh.first_index + (views.second - views.first) * 6,
            vertex, fragment, (mesh.lod_atlas ? 1.f : -1.f) * (96.f/255.f) / billboard_alpha,
            nullptr, views.weight, nullptr, nullptr, mesh.first_vertex);
        if (!completed)
            report_visual_record_failure(index, mesh_index, phase, mesh.water, mesh.index_count, lod, failure);
        if (!completed || billboard_alpha >= 1.f)
            return completed;
    }
    if (billboard_alpha >= 1.f)
        return true;
    if (visual.mesh >= 0)
    {
        if (static_cast<size_t>(visual.mesh) >= meshes_.size())
            return false;
        const Mesh &base = meshes_[visual.mesh];
        const Mesh &mesh = base;
        const bool transparent = mesh.mode == SurfaceMode::Transparent;
        const bool selected = phase == GeometryPhase::Transparent
                                  ? transparent && mesh.secondary_opaque == secondary_only &&
                                        (secondary_only || priority_filter < 0 || mesh.priority == priority_filter)
                                  : phase == GeometryPhase::OpaqueAndAlphaTest && !transparent;
        const char *failure = nullptr;
        const SlideWindow window = select_slide_window(mesh.windows, lod, mesh.index_count);
        const size_t window_index = select_slide_window_index(mesh.windows, lod);
        const Mesh::ClusterWindow* window_cluster = window_index < mesh.cluster_lod_windows.size()
            ? &mesh.cluster_lod_windows[window_index] : nullptr;
        const auto &first = mesh.pass_graph.passes[0];
        const char *vertex = first.vertex_for_visual(&mesh != &base, visual.type);
        const char *fragment = first.fragment.c_str();
        auto* pipeline_ref = vertex == first.vertex.c_str() ? &mesh.geometry_pipeline_refs[0] : nullptr;
        const bool visibility_owns_geometry = visibility_selection && phase == GeometryPhase::OpaqueAndAlphaTest &&
            (window_cluster ? window_cluster->visibility_rasterizable &&
                visibility_selection->owns(window_cluster->first_draw_command, window_cluster->cull_cluster_count) :
                mesh.visibility_rasterizable &&
                visibility_selection->owns(mesh.cluster_first_draw_command, mesh.cluster_cull_cluster_count));
        if (selected && window.index_count && textures_)
            textures_->visible_material(mesh.material, Device.dwFrame,
                mip_screen_span(sphere.data(), radius, mvp, frame.extent.width, frame.extent.height),
                mesh.mode == SurfaceMode::AlphaTest);
        if (selected && window.index_count && !visibility_owns_geometry)
        {
            const float camera[4]{Device.vCameraPosition.x, Device.vCameraPosition.y, Device.vCameraPosition.z, 0.f};
            float factor[4]{1.f, 1.f, 1.f, 1.f};
            if (mesh.environment_constant)
                for (unsigned channel = 0; channel < 4; ++channel)
                {
                    WaveForm waveform = mesh.constant_waveforms[channel];
                    factor[channel] = waveform.Calculate(Device.fTimeGlobal);
                }
#if defined(XR_PLATFORM_ANDROID)
            if (Device.dwPrecacheFrame)
            {
                char context[192];
                std::snprintf(context, sizeof(context),
                              "vulkan level visual=%zu mesh=%d phase=%d water=%d first=%u count=%u set=%llu", index,
                              visual.mesh, static_cast<int>(phase), mesh.water ? 1 : 0, window.offset,
                              window.index_count, descriptor_number(mesh.material));
                android_set_load_context(context);
            }
#endif
            const auto record_followup_material_pass = [&](IndexBufferBinding indices, uint32_t index_count,
                uint32_t first_index, VkBuffer indirect_commands, VkDeviceSize indirect_offset,
                uint32_t indirect_draw_count) {
                if (mesh.pass_graph.count == 1)
                    return true;
                if (!supports_cluster_lod_pass_graph(mesh.pass_graph))
                    return false;
                const LevelPassNode& node = mesh.pass_graph.passes[1];
                return pass.record_geometry(frame, mesh.vertex_buffer(), indices, index_count, mvp,
                    mesh.material, mesh.mode, first_index, node.vertex.c_str(), node.fragment.c_str(),
                    128.f / 255.f, nullptr, 1.f, nullptr, nullptr, mesh.first_vertex, &mesh.matrices,
                    VK_NULL_HANDLE, 1, indirect_commands, indirect_offset, indirect_draw_count,
                    node.shader_variant_hash, &mesh.geometry_pipeline_refs[1]);
            };
            bool cluster_rendered = false;
            // The instance path disables the shared level-space frustum.
            const bool use_clusters = use_level_clusters(mesh.terrain, frustum == nullptr);
            if (use_clusters && !transparent && window_cluster && mesh.packed_cluster_indices &&
                !window_cluster->data.groups.empty() && !window_cluster->data.clusters.empty())
            {
                const bool gpu_window_ready = cluster_visibility_.ready() &&
                    supports_cluster_lod_pass_graph(mesh.pass_graph) &&
                    window_cluster->cull_cluster_count == window_cluster->data.clusters.size();
                if (gpu_window_ready)
                {
                    const VkBuffer commands = cluster_visibility_.command_buffer(frame.frame_index);
                    const VkDeviceSize command_offset = cluster_visibility_.command_offset(
                        0, window_cluster->first_draw_command);
                    if (commands && pass.record_geometry(frame, mesh.vertex_buffer(), mesh.packed_cluster_indices,
                            0, mvp, mesh.material, mesh.mode, 0, vertex,
                            fragment, float(mesh.alpha_ref) / 255.f, nullptr,
                            mesh.terrain_scale, mesh.environment ? camera : nullptr,
                            mesh.laemb ? factor : nullptr, mesh.first_vertex, &mesh.matrices,
                            VK_NULL_HANDLE, 1, commands, command_offset,
                            window_cluster->cull_cluster_count, first.shader_variant_hash, pipeline_ref,
                            cluster_visibility_.compact_offset(frame.frame_index, window_cluster->first_draw_command)))
                    {
                        if (!record_followup_material_pass(mesh.packed_cluster_indices, 0, 0, commands,
                                command_offset, window_cluster->cull_cluster_count))
                        {
                            report_visual_record_failure(index, visual.mesh, phase, false, window.index_count, lod,
                                "windowed cluster DAG material pass recording failed");
                            return false;
                        }
                        cluster_rendered = true;
                    }
                }
                if (!cluster_rendered)
                {
                    const ClusterLodSelection selection = select_cluster_lod(
                        window_cluster->data, frame, mvp, Device.vCameraPosition, Device.fFOV);
                    if (profile_cluster_indices() && vulkan_diagnostic_sample(Device.dwFrame))
                        sample_cpu_clusters(window_cluster->data, Device.dwFrame, selection.clusters);
                    if (selection.disposition == ClusterLodDisposition::FullyCulled)
                        cluster_rendered = true;
                    else if (selection.disposition == ClusterLodDisposition::UseClusters)
                    {
                        bool valid = true;
                        for (uint32_t cluster_index : selection.clusters)
                        {
                            if (cluster_index >= window_cluster->data.clusters.size())
                            {
                                valid = false;
                                break;
                            }
                            const ClusterLodCluster& cluster = window_cluster->data.clusters[cluster_index];
                            if (!cluster.index_count || cluster.index_count % 3 ||
                                cluster.first_index > window_cluster->index_count ||
                                cluster.index_count > window_cluster->index_count - cluster.first_index ||
                                window_cluster->first_index > UINT32_MAX - cluster.first_index ||
                                cluster.index_count > UINT32_MAX - window_cluster->first_index - cluster.first_index)
                            {
                                valid = false;
                                break;
                            }
                        }
                        if (valid)
                        {
                            for (uint32_t cluster_index : selection.clusters)
                            {
                                const ClusterLodCluster& cluster = window_cluster->data.clusters[cluster_index];
                                const uint32_t first_index = window_cluster->data.draw_index(window_cluster->first_index, cluster_index);
                                if (!pass.record_geometry(frame, mesh.vertex_buffer(), mesh.packed_cluster_indices,
                                        cluster.index_count, mvp, mesh.material, mesh.mode, first_index,
                                        vertex, fragment,
                                        float(mesh.alpha_ref) / 255.f, nullptr, mesh.terrain_scale,
                                        mesh.environment ? camera : nullptr, mesh.laemb ? factor : nullptr,
                                        mesh.first_vertex, &mesh.matrices, VK_NULL_HANDLE, 1, VK_NULL_HANDLE, 0, 0,
                                        first.shader_variant_hash, pipeline_ref) ||
                                    !record_followup_material_pass(mesh.packed_cluster_indices, cluster.index_count,
                                        first_index, VK_NULL_HANDLE, 0, 0))
                                {
                                    report_visual_record_failure(index, visual.mesh, phase, false,
                                        cluster.index_count, lod, "windowed cluster DAG draw failed");
                                    return false;
                                }
                            }
                            cluster_rendered = true;
                        }
                    }
                }
            }
            if (use_clusters && !cluster_rendered && !window_cluster && !transparent &&
                supports_cluster_lod_pass_graph(mesh.pass_graph) &&
                mesh.packed_cluster_indices && !mesh.cluster_lod.groups.empty())
            {
                if (cluster_visibility_.ready())
                {
                    const VkBuffer commands = cluster_visibility_.command_buffer(frame.frame_index);
                    const VkDeviceSize command_offset = cluster_visibility_.command_offset(
                        0, mesh.cluster_first_draw_command);
                    if (commands && mesh.cluster_cull_cluster_count == mesh.cluster_lod.clusters.size() &&
                        pass.record_geometry(frame, mesh.vertex_buffer(), mesh.packed_cluster_indices,
                            0, mvp, mesh.material, mesh.mode, 0, vertex,
                            fragment, float(mesh.alpha_ref) / 255.f, nullptr,
                            mesh.terrain_scale, mesh.environment ? camera : nullptr,
                            mesh.laemb ? factor : nullptr, mesh.first_vertex, &mesh.matrices,
                            VK_NULL_HANDLE, 1, commands, command_offset,
                            mesh.cluster_cull_cluster_count, first.shader_variant_hash, pipeline_ref,
                            cluster_visibility_.compact_offset(frame.frame_index, mesh.cluster_first_draw_command)))
                    {
                        if (!record_followup_material_pass(mesh.packed_cluster_indices, 0, 0, commands,
                                command_offset, mesh.cluster_cull_cluster_count))
                        {
                            report_visual_record_failure(index, visual.mesh, phase, false, window.index_count, lod,
                                "cluster DAG material pass 1 recording failed");
                            return false;
                        }
                        cluster_rendered = true;
                    }
                    // GPU visibility is an optional draw optimization. Keep the
                    // authored mesh visible if per-frame indirect data or its
                    // metadata is unavailable on a device or frame.
                }
                else
                {
                    const ClusterLodSelection selection = select_cluster_lod(
                        mesh.cluster_lod, frame, mvp, Device.vCameraPosition, Device.fFOV);
                    if (profile_cluster_indices() && vulkan_diagnostic_sample(Device.dwFrame))
                        sample_cpu_clusters(mesh.cluster_lod, Device.dwFrame, selection.clusters);
                    if (selection.disposition == ClusterLodDisposition::FullyCulled)
                    {
                        cluster_rendered = true;
                    }
                    else if (selection.disposition == ClusterLodDisposition::UseClusters)
                    {
                        const std::vector<uint32_t>& cluster_draws = selection.clusters;
                        bool recorded_indirect = false;
                        if (pass.supports_multi_draw_indirect() && frame.frame_index < cluster_draw_commands_.size() &&
                            cluster_draw_commands_[frame.frame_index].handle() &&
                            mesh.cluster_first_draw_command <= cluster_draw_command_count_ &&
                            mesh.cluster_lod.clusters.size() <= cluster_draw_command_count_ -
                                mesh.cluster_first_draw_command)
                        {
                        std::vector<VkDrawIndexedIndirectCommand> commands(mesh.cluster_lod.clusters.size());
                        for (uint32_t cluster_index : cluster_draws)
                        {
                            if (cluster_index >= mesh.cluster_lod.clusters.size())
                                return false;
                            const ClusterLodCluster& cluster = mesh.cluster_lod.clusters[cluster_index];
                            auto& command = commands[cluster_index];
                            command.indexCount = cluster.index_count;
                            command.instanceCount = 1;
                            command.firstIndex = mesh.cluster_lod.draw_index(mesh.cluster_first_index, cluster_index);
                            command.vertexOffset = static_cast<int32_t>(mesh.first_vertex);
                        }
                        const VkDeviceSize command_offset = VkDeviceSize(mesh.cluster_first_draw_command) *
                            sizeof(VkDrawIndexedIndirectCommand);
                        std::string write_error;
                        if (cluster_draw_commands_[frame.frame_index].write(command_offset, commands.data(),
                                commands.size() * sizeof(VkDrawIndexedIndirectCommand), write_error) &&
                            pass.record_geometry(frame, mesh.vertex_buffer(), mesh.packed_cluster_indices,
                                0, mvp, mesh.material, mesh.mode, 0, vertex,
                                fragment, float(mesh.alpha_ref) / 255.f, nullptr,
                                mesh.terrain_scale, mesh.environment ? camera : nullptr,
                                mesh.laemb ? factor : nullptr, mesh.first_vertex, &mesh.matrices,
                                VK_NULL_HANDLE, 1, cluster_draw_commands_[frame.frame_index].handle(),
                                command_offset, static_cast<uint32_t>(commands.size()), first.shader_variant_hash, pipeline_ref))
                        {
                            if (!record_followup_material_pass(mesh.packed_cluster_indices, 0, 0,
                                    cluster_draw_commands_[frame.frame_index].handle(), command_offset,
                                    static_cast<uint32_t>(commands.size())))
                            {
                                report_visual_record_failure(index, visual.mesh, phase, false, window.index_count,
                                    lod, "cluster DAG material pass 1 recording failed");
                                return false;
                            }
                            recorded_indirect = true;
                        }
                        }
                        if (!recorded_indirect)
                        {
                            for (uint32_t cluster_index : cluster_draws)
                            {
                                if (cluster_index >= mesh.cluster_lod.clusters.size())
                                    return false;
                                const ClusterLodCluster& cluster = mesh.cluster_lod.clusters[cluster_index];
                                if (!pass.record_geometry(frame, mesh.vertex_buffer(), mesh.packed_cluster_indices,
                                        cluster.index_count, mvp, mesh.material, mesh.mode,
                                        mesh.cluster_lod.draw_index(mesh.cluster_first_index, cluster_index),
                                        vertex, fragment,
                                        float(mesh.alpha_ref) / 255.f, nullptr, mesh.terrain_scale,
                                        mesh.environment ? camera : nullptr, mesh.laemb ? factor : nullptr,
                                        mesh.first_vertex, &mesh.matrices, VK_NULL_HANDLE, 1, VK_NULL_HANDLE, 0, 0,
                                        first.shader_variant_hash, pipeline_ref))
                                {
                                    report_visual_record_failure(index, visual.mesh, phase, mesh.water,
                                        cluster.index_count, lod, "cluster DAG geometry draw failed");
                                    return false;
                                }
                                if (!record_followup_material_pass(mesh.packed_cluster_indices, cluster.index_count,
                                        mesh.cluster_lod.draw_index(mesh.cluster_first_index, cluster_index), VK_NULL_HANDLE, 0, 0))
                                {
                                    report_visual_record_failure(index, visual.mesh, phase, false,
                                        cluster.index_count, lod, "cluster DAG material pass 1 recording failed");
                                    return false;
                                }
                            }
                        }
                        cluster_rendered = true;
                    }
                }
            }
            if (!cluster_rendered && !(transparent
                      ? mesh.water
                            ? pass.record_water(frame, mesh.vertex_buffer(), mesh.index_buffer(), window.index_count,
                                                mvp, mesh.material, mesh.first_index + window.offset,
                                                Device.fTimeGlobal, mesh.glass ? -.35f : .72f, mesh.first_vertex,
                                                static_cast<uint32_t>(index))
                            : pass.record_transparent(
                                  frame, mesh.vertex_buffer(), mesh.index_buffer(), window.index_count, mvp,
                                  mesh.material, mesh.first_index + window.offset, vertex,
                                  fragment, &failure, float(mesh.alpha_ref) / 255.f, nullptr,
                                  mesh.terrain_scale, mesh.first_vertex, &mesh.matrices, first.shader_variant_hash)
                      : pass.record_geometry(frame, mesh.vertex_buffer(), mesh.index_buffer(), window.index_count, mvp,
                                             mesh.material, mesh.mode, mesh.first_index + window.offset,
                                             vertex, fragment,
                                             float(mesh.alpha_ref) / 255.f, nullptr, mesh.terrain_scale,
                                             mesh.environment ? camera : nullptr, mesh.laemb ? factor : nullptr,
                                             mesh.first_vertex, &mesh.matrices, VK_NULL_HANDLE, 1, VK_NULL_HANDLE, 0,
                                             0, first.shader_variant_hash, pipeline_ref)))
            {
                report_visual_record_failure(index, visual.mesh, phase, mesh.water, window.index_count, lod, failure);
                return false;
            }
            if (!cluster_rendered && mesh.pass_graph.count > 1 &&
                !record_followup_material_pass(mesh.index_buffer(), window.index_count,
                    mesh.first_index + window.offset, VK_NULL_HANDLE, 0, 0))
            {
                report_visual_record_failure(index, visual.mesh, phase, false, window.index_count, lod,
                                             "material pass 1 multiply failed");
                return false;
            }
        }
    }
    for (uint32_t child : visual.children)
    {
        if (child >= visuals_.size())
            return false;
        const auto &bounds = visuals_[child].bounds;
        const float dx = bounds[6] - Device.vCameraPosition.x;
        const float dy = bounds[7] - Device.vCameraPosition.y;
        const float dz = bounds[8] - Device.vCameraPosition.z;
        const float child_lod = lod_for_distance(bounds[9], dx * dx + dy * dy + dz * dz);
        if (!record_visual(child, frame, pass, mvp, phase, child_lod, frustum, secondary_only, priority_filter,
                visibility_selection))
            return false;
    }
    return true;
}

bool GpuLevel::record_tree_velocity(const FrameRecordingContext& frame, const ObjectVelocityPass& pass,
    const float (&current_mvp)[16], const float (&previous_mvp)[16],
    const TreeWindParameters& current_wind, const TreeWindParameters& previous_wind) const
{
    if (!pass.ready()) return false;
    auto geometry = pass.geometry_batch();
    std::vector<uint8_t> visited(visuals_.size(), 0);
    const LevelSphereFrustum frustum(current_mvp);
    const float amplitude = std::max(std::hypot(current_wind.direction[0], current_wind.direction[1]),
        std::hypot(previous_wind.direction[0], previous_wind.direction[1]));
    const auto visit = [&](const auto& self, uint32_t index) -> bool {
        if (index >= visuals_.size()) return false;
        if (visited[index] || !(visual_phases_[index] & TreeVelocityPhase)) return true;
        visited[index] = 1;
        const auto& visual = visuals_[index];
        if (index < cull_bounds_.size())
        {
            const auto& sphere = cull_bounds_[index];
            if (!frustum.visible(sphere[0], sphere[1], sphere[2],
                    wind_expanded_radius(sphere[3], cull_wind_extents_[index], amplitude))) return true;
        }
        if (visual.mesh >= 0)
        {
            if (size_t(visual.mesh) >= meshes_.size()) return false;
            const auto& mesh = meshes_[visual.mesh];
            if (mesh.has_tree_velocity())
            {
                const float dx = visual.bounds[6] - Device.vCameraPosition.x;
                const float dy = visual.bounds[7] - Device.vCameraPosition.y;
                const float dz = visual.bounds[8] - Device.vCameraPosition.z;
                const auto window = select_slide_window(mesh.windows,
                    lod_for_distance(visual.bounds[9], dx * dx + dy * dy + dz * dz), mesh.index_count);
                float rows[8]{1.f, 0.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f};
                if (mesh.matrices.enabled[0])
                {
                    const auto matrix = mesh.matrices.values[0].evaluate(Device.fTimeGlobal,
                        reinterpret_cast<const float*>(&Device.mView));
                    for (size_t row = 0; row < 2; ++row)
                        std::copy(matrix[row].begin(), matrix[row].end(), rows + row * 4);
                }
                if (window.index_count)
                    pass.draw(frame, mesh.vertex_buffer(), mesh.vertex_buffer(), mesh.index_buffer(),
                        window.index_count, mesh.first_index + window.offset, static_cast<int32_t>(mesh.first_vertex),
                        current_mvp, previous_mvp, mesh.mode == SurfaceMode::AlphaTest ? mesh.material : VK_NULL_HANDLE,
                        float(mesh.alpha_ref) / 255.f, rows, &current_wind, &previous_wind);
            }
        }
        for (uint32_t child : visual.children) if (!self(self, child)) return false;
        return true;
    };
    for (uint32_t root : roots_) if (!visit(visit, root)) return false;
    return true;
}

bool GpuLevel::record_detail_velocity(const FrameRecordingContext& frame, const ObjectVelocityPass& pass,
    const float (&current_mvp)[16], const float (&previous_mvp)[16],
    const DetailWindParameters& current_wind, const DetailWindParameters& previous_wind) const
{
    if (!pass.ready() || frame.frame_index >= detail_batches_.size()) return false;
    const auto slot = frame.frame_index;
    for (size_t model = 0; model < detail_meshes_.size(); ++model)
    {
        const auto& mesh = detail_meshes_[model];
        if (mesh.mode == SurfaceMode::Transparent) continue;
        VkBuffer instances{}, arguments{};
        uint32_t count = 0;
        if (gpu_detail_recorded_[slot])
        {
            if (model >= gpu_detail_batches_[slot].size()) return false;
            const auto& batch = gpu_detail_batches_[slot][model];
            instances = batch.instances.handle(); arguments = batch.arguments.handle(); count = batch.count;
        }
        else if (model < detail_batches_[slot].size())
        {
            const auto& batch = detail_batches_[slot][model];
            instances = batch.vertices.handle(); count = batch.instance_count;
        }
        if (!count) continue;
        float rows[8]{1.f, 0.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f};
        if (mesh.matrices.enabled[0])
        {
            const auto matrix = mesh.matrices.values[0].evaluate(Device.fTimeGlobal,
                reinterpret_cast<const float*>(&Device.mView));
            for (size_t row = 0; row < 2; ++row)
                std::copy(matrix[row].begin(), matrix[row].end(), rows + row * 4);
        }
        if (!pass.draw_details(frame, mesh.vertex_buffer(), mesh.index_buffer(), mesh.index_count,
                instances, count, current_mvp, previous_mvp, current_wind, previous_wind,
                mesh.mode == SurfaceMode::AlphaTest ? mesh.material : VK_NULL_HANDLE,
                float(mesh.alpha_ref) / 255.f, rows, arguments)) return false;
    }
    return true;
}

void GpuLevel::collect_hiz_exclusions(size_t visual, const float* current, const float* previous,
    float wind, HiZExclusions& exclusions) const
{
    const auto visit = [&](auto&& self, size_t index, unsigned depth) -> void {
        if (exclusions.unknown || supports_dynamic_occluder_mask(index))
            return;
        if (depth > 512 || index >= visuals_.size() || index >= cull_bounds_.size() ||
            index >= cull_wind_extents_.size() || !(cull_bounds_[index][3] > 0.f))
        {
            exclusions.unknown = true;
            return;
        }
        const auto& node = visuals_[index];
        if (node.mesh >= 0)
        {
            if (size_t(node.mesh) >= meshes_.size())
            {
                exclusions.unknown = true;
                return;
            }
            const auto& mesh = meshes_[node.mesh];
            if (mesh.secondary_opaque && (mesh.mode == SurfaceMode::Opaque || mesh.mode == SurfaceMode::AlphaTest))
            {
                const auto& sphere = cull_bounds_[index];
                exclusions.include(sphere.data(), wind_expanded_radius(sphere[3], cull_wind_extents_[index], wind),
                    current, previous);
                return; // Hierarchy bounds already include all children.
            }
        }
        for (const auto child : node.children)
            self(self, child, depth + 1);
    };
    visit(visit, visual, 0);
}

bool GpuLevel::supports_dynamic_occluder_mask(size_t index) const
{
    return index < visual_phases_.size() && !(visual_phases_[index] & IncompleteOccluderMask);
}

bool GpuLevel::record_object_velocity_visual(size_t index, const FrameRecordingContext& frame,
    const ObjectVelocityPass& pass, const float (&current_mvp)[16],
    const float (&previous_mvp)[16], float lod, bool mark_base_geometry, const LevelSphereFrustum* shared_frustum) const
{
    if (shared_frustum)
        return record_object_velocity_visual(index, frame, pass, current_mvp, previous_mvp, lod, mark_base_geometry,
            *shared_frustum);
    const LevelSphereFrustum frustum(current_mvp);
    return record_object_velocity_visual(index, frame, pass, current_mvp, previous_mvp, lod, mark_base_geometry,
        frustum);
}

bool GpuLevel::record_object_velocity_visual(size_t index, const FrameRecordingContext& frame,
    const ObjectVelocityPass& pass, const float (&current_mvp)[16], const float (&previous_mvp)[16],
    float lod, bool mark_base_geometry, const LevelSphereFrustum& frustum) const
{
    if (index >= visuals_.size() || !pass.ready()) return false;
    if (index < visual_phases_.size())
    {
        const uint8_t phases = visual_phases_[index];
        // Static meshes already get camera motion from scene depth. Only
        // their changing LOD billboards need this per-object recording path.
        if (!(phases & 1u) || (!mark_base_geometry && !(phases & LodVelocityPhase)))
            return true;
    }
    const LevelVisual& visual = visuals_[index];
    const auto& sphere = cull_bounds_[index];
    if (!frustum.visible(sphere[0], sphere[1], sphere[2], sphere[3]))
        return true;
    const float billboard_alpha = lod_billboard_alpha(
        visual, frame.extent, Device.fFOV, Device.vCameraPosition);
    if (visual.type == 6 && visual.bounds[9] > 0.f && billboard_alpha < 0.f)
        return true;
    if (billboard_alpha >= 96.f / 255.f)
    {
        Fvector direction;
        direction.set(visual.bounds[6] - Device.vCameraPosition.x,
            visual.bounds[7] - Device.vCameraPosition.y,
            visual.bounds[8] - Device.vCameraPosition.z);
        auto views = select_lod_views(visual.lod_normals, {direction.x, direction.y, direction.z});
        if (views.first > views.second)
        {
            std::swap(views.first, views.second);
            views.weight = 1.f - views.weight;
        }
        const int32_t mesh_index = visual.lod_facets[views.first];
        if (mesh_index < 0 || size_t(mesh_index) >= meshes_.size()) return false;
        const Mesh& billboard = meshes_[mesh_index];
        if (billboard.mode == SurfaceMode::Transparent)
            return true;
        if (!billboard.material || !billboard.vertex_buffer() || !billboard.index_buffer())
            return false;
        direction.normalize_safe().mul(-.5f * visual.bounds[9]);
        Fmatrix view_projection, offset, shifted;
        std::memcpy(&view_projection, current_mvp, sizeof(view_projection));
        offset.translate(direction);
        shifted.mul(view_projection, offset);
        float billboard_mvp[16];
        std::memcpy(billboard_mvp, &shifted, sizeof(billboard_mvp));
        const float alpha_ref = (billboard.lod_atlas ? 1.f : -1.f) *
            (96.f / 255.f) / billboard_alpha;
        pass.draw_lod(frame, billboard.vertex_buffer(), billboard.index_buffer(), 6,
            billboard.first_index + (views.second - views.first) * 6,
            billboard_mvp, billboard.material, alpha_ref, views.weight);
        if (billboard_alpha >= 1.f)
            return true;
    }
    if (mark_base_geometry && visual.mesh >= 0)
    {
        if (size_t(visual.mesh) >= meshes_.size()) return false;
        const Mesh& mesh = meshes_[visual.mesh];
        const bool cutout = mesh.mode == SurfaceMode::AlphaTest && !mesh.lod_atlas;
        if ((mesh.mode == SurfaceMode::Opaque || cutout) && !mesh.secondary_opaque)
        {
            const SlideWindow window = select_slide_window(mesh.windows, lod, mesh.index_count);
            const size_t window_index = select_slide_window_index(mesh.windows, lod);
            const Mesh::ClusterWindow* window_cluster = window_index < mesh.cluster_lod_windows.size()
                ? &mesh.cluster_lod_windows[window_index] : nullptr;
            if (!mesh.vertex_buffer() || !mesh.index_buffer()) return false;
            float base_rows[8]{1.f, 0.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f};
            if (cutout && mesh.matrices.enabled[0])
            {
                const auto matrix = mesh.matrices.values[0].evaluate(Device.fTimeGlobal,
                    reinterpret_cast<const float*>(&Device.mView));
                for (size_t row = 0; row < 2; ++row)
                    std::copy(matrix[row].begin(), matrix[row].end(), base_rows + row * 4);
            }
            const std::array<float, 3> camera_position{
                Device.vCameraPosition.x, Device.vCameraPosition.y, Device.vCameraPosition.z};
            const ClusterLodData* cluster_data = nullptr;
            uint32_t cluster_first_index = 0;
            uint64_t cluster_index_count = 0;
            uint32_t cluster_first_draw_command = 0;
            uint32_t cluster_cull_count = 0;
            if (window_cluster)
            {
                cluster_data = &window_cluster->data;
                cluster_first_index = window_cluster->first_index;
                cluster_index_count = window_cluster->index_count;
                cluster_first_draw_command = window_cluster->first_draw_command;
                cluster_cull_count = window_cluster->cull_cluster_count;
            }
            else if (!mesh.cluster_lod.groups.empty() && !mesh.cluster_lod.clusters.empty())
            {
                cluster_data = &mesh.cluster_lod;
                cluster_first_index = mesh.cluster_first_index;
                cluster_index_count = mesh.cluster_index_bytes / sizeof(uint32_t);
                cluster_first_draw_command = mesh.cluster_first_draw_command;
                cluster_cull_count = mesh.cluster_cull_cluster_count;
            }
            bool clustered = false;
            if (use_level_clusters(mesh.terrain, mark_base_geometry) && cluster_data && mesh.packed_cluster_indices &&
                !cluster_data->groups.empty() && !cluster_data->clusters.empty())
            {
                if (cluster_visibility_.ready() && cluster_cull_count == cluster_data->clusters.size())
                {
                    const VkBuffer commands = cluster_visibility_.command_buffer(frame.frame_index);
                    if (commands)
                    {
                        pass.draw(frame, mesh.vertex_buffer(), mesh.vertex_buffer(),
                            mesh.packed_cluster_indices, 0, 0, static_cast<int32_t>(mesh.first_vertex),
                            current_mvp, previous_mvp, cutout ? mesh.material : VK_NULL_HANDLE,
                            float(mesh.alpha_ref) / 255.f, base_rows, nullptr, nullptr, commands,
                            cluster_visibility_.command_offset(0, cluster_first_draw_command),
                            cluster_cull_count);
                        clustered = true;
                    }
                }
                if (!clustered)
                {
                    const ClusterLodSelection selection = select_cluster_lod(*cluster_data,
                        frame.extent, current_mvp, nullptr, camera_position, Device.fFOV);
                    if (selection.disposition == ClusterLodDisposition::FullyCulled)
                        clustered = true;
                    else if (selection.disposition == ClusterLodDisposition::UseClusters)
                    {
                        bool valid = true;
                        for (uint32_t cluster_index : selection.clusters)
                        {
                            if (cluster_index >= cluster_data->clusters.size())
                            {
                                valid = false;
                                break;
                            }
                            const ClusterLodCluster& cluster = cluster_data->clusters[cluster_index];
                            // The CPU index vector is released after packing.
                            // Validate the retained GPU range for this LOD.
                            if (!cluster.index_count || cluster.index_count % 3 ||
                                cluster.first_index > cluster_index_count ||
                                cluster.index_count > cluster_index_count - cluster.first_index ||
                                cluster_first_index > UINT32_MAX - cluster.first_index ||
                                cluster.index_count > UINT32_MAX - cluster_first_index - cluster.first_index)
                            {
                                valid = false;
                                break;
                            }
                        }
                        if (valid)
                        {
                            for (uint32_t cluster_index : selection.clusters)
                            {
                                const ClusterLodCluster& cluster = cluster_data->clusters[cluster_index];
                                pass.draw(frame, mesh.vertex_buffer(), mesh.vertex_buffer(),
                                    mesh.packed_cluster_indices, cluster.index_count,
                                    cluster_data->draw_index(cluster_first_index, cluster_index),
                                    static_cast<int32_t>(mesh.first_vertex), current_mvp, previous_mvp,
                                    cutout ? mesh.material : VK_NULL_HANDLE,
                                    float(mesh.alpha_ref) / 255.f, base_rows);
                            }
                            clustered = true;
                        }
                    }
                }
            }
            if (!clustered && window.index_count)
                pass.draw(frame, mesh.vertex_buffer(), mesh.vertex_buffer(), mesh.index_buffer(),
                    window.index_count, mesh.first_index + window.offset,
                    static_cast<int32_t>(mesh.first_vertex), current_mvp, previous_mvp,
                    cutout ? mesh.material : VK_NULL_HANDLE, float(mesh.alpha_ref) / 255.f, base_rows);
        }
    }
    for (uint32_t child : visual.children)
    {
        if (child >= visuals_.size()) return false;
        const auto& bounds = visuals_[child].bounds;
        const float dx = bounds[6] - Device.vCameraPosition.x;
        const float dy = bounds[7] - Device.vCameraPosition.y;
        const float dz = bounds[8] - Device.vCameraPosition.z;
        const float child_lod = lod_for_distance(bounds[9], dx * dx + dy * dy + dz * dz);
        if (!record_object_velocity_visual(child, frame, pass, current_mvp, previous_mvp,
                child_lod, mark_base_geometry, frustum))
            return false;
    }
    return true;
}

bool GpuLevel::record_hud_visual(size_t index, const FrameRecordingContext &frame, const DeferredPass &pass,
                                 const float (&mvp)[16], float lod) const
{
    if (index >= visuals_.size())
        return false;
    const LevelVisual &visual = visuals_[index];
    if (visual.mesh >= 0)
    {
        if (static_cast<size_t>(visual.mesh) >= meshes_.size())
            return false;
        const Mesh &base = meshes_[visual.mesh];
        const Mesh &mesh = base;
        const SlideWindow window = select_slide_window(mesh.windows, lod, mesh.index_count);
        if (window.index_count && !pass.record_hud(frame, mesh.vertex_buffer(), mesh.index_buffer(), window.index_count, mvp, mesh.material,
                             mesh.first_index + window.offset, nullptr, nullptr, 0.f, nullptr, mesh.first_vertex,
                             &mesh.matrices))
            return false;
    }
    for (uint32_t child : visual.children)
        if (!record_hud_visual(child, frame, pass, mvp, lod))
            return false;
    return true;
}

IRenderVisual *GpuLevel::get_visual(size_t index) const
{
    return index < visual_objects_.size() ? visual_objects_[index].get() : nullptr;
}

int GpuLevel::find_visual_index(const IRenderVisual *visual) const
{
    const auto it = visual_indices_.find(visual);
    return it == visual_indices_.end() ? -1 : static_cast<int>(it->second);
}

const LevelVisual *GpuLevel::visual_node(size_t index) const
{
    return index < visuals_.size() ? &visuals_[index] : nullptr;
}

size_t GpuLevel::camera_sector(const Fvector &position, const Fvector &direction, float geometry_distance,
                               size_t geometry_sector) const
{
    return camera_sector_from_portals(portals_, position, direction, geometry_distance, geometry_sector);
}

bool GpuLevel::visible_sector_roots(size_t camera_sector, const Fmatrix &view_projection,
                                    const Fvector &camera_position, std::vector<uint32_t> &roots,
                                    std::vector<std::array<float, 4>>& openings) const
{
    if (!select_visible_sector_roots(sectors_, portals_, visuals_.size(), camera_sector, view_projection,
                                     camera_position, roots, &openings))
        return false;
    append_unsectored_level_roots(roots_, sectors_, visuals_.size(), roots);
    openings.resize(roots.size(), {-1.f, -1.f, 1.f, 1.f});
    return true;
}

void GpuLevel::all_level_roots(std::vector<uint32_t> &roots) const
{
    roots.clear();
    std::vector<uint8_t> added(visuals_.size(), 0);
    const auto add = [&](uint32_t root) {
        if (root < visuals_.size() && !added[root])
        {
            roots.push_back(root);
            added[root] = 1;
        }
    };
    for (uint32_t root : roots_)
        add(root);
    for (const LevelSector &sector : sectors_)
        add(sector.root);
}

bool GpuLevel::retire_completed_uploads()
{
    if (device_)
        collect_completed_buffer_uploads(device_, pool_, upload_, pending_);
    return pending_.empty();
}

void GpuLevel::destroy()
{
    vsm_caster_scene_.reset();
    draw_failures_.report_repeats([](const std::string &key, uint64_t count) {
        Msg("! [renderer-vulkan] file=$level$/level.geom repeated draw failure %s occurrences=%llu", key.c_str(),
            static_cast<unsigned long long>(count));
    });
    draw_failures_.clear();
    ++revision_;
    if (device_)
        wait_for_buffer_uploads(device_, pool_, upload_, pending_);
    ray_scene_.destroy();
    visual_indices_.clear();
    visual_objects_.clear();
    if (textures_ && pass_)
        for (const Mesh &mesh : meshes_)
        {
            if (!mesh.owns_material || !mesh.material)
                continue;
            if (mesh.lod_atlas)
                textures_->release_lightmapped_material(mesh.material, *pass_);
            else if (mesh.surface || mesh.terrain || mesh.single_detail || mesh.environment)
                textures_->release_terrain_material(mesh.material, *pass_);
            else if (mesh.lightmapped)
                textures_->release_lightmapped_material(mesh.material, *pass_);
            else
                textures_->release_material(mesh.material, *pass_);
        }
    if (textures_ && pass_)
        for (const Mesh &mesh : detail_meshes_)
            if (mesh.surface || mesh.single_detail)
                textures_->release_terrain_material(mesh.material, *pass_);
            else
                textures_->release_material(mesh.material, *pass_);
    cluster_visibility_.destroy();
    meshes_.clear();
    mesh_geometry_bytes_ = 0;
    page_stream_.reset();
    geometry_batches_.clear();
    sun_shadow_groups_.clear();
    for (auto& commands : sun_shadow_commands_)
        commands.destroy();
    visibility_draw_entries_.destroy();
    for (auto& entries : visibility_frame_entries_) entries.destroy();
    visibility_dynamic_entries_.clear();
    visibility_matrix_ranges_.clear();
    visibility_draw_ranges_.clear();
    visibility_textures_.clear();
    visibility_cubemaps_.clear();
    for (BufferResource& commands : cluster_draw_commands_)
        commands.destroy();
    cluster_draw_command_count_ = 0;
    ray_batches_.clear();
    ray_texture_matrices_.clear();
    ray_texture_names_.clear();
    ray_diffuse_texture_names_.clear();
    ray_diffuse_texture_linear_.clear();
    has_water_ = false;
    reflection_surfaces_.clear();
    detail_cull_.reset();
    detail_generate_.reset();
    detail_cell_cull_.reset();
    detail_bend_.reset();
    detail_interaction_.reset();
    detail_interaction_pool_.reset();
    detail_interaction_failed_ = false;
    detail_generation_camera_ = {};
    detail_gpu_generation_failed_ = detail_cache_gpu_only_ = false;
    detail_generation_frames_ = {};
    detail_streaming_origin_.reset();
    detail_generation_prototypes_.destroy();
    detail_ground_generation_ = 0;
    detail_ground_cache_.clear();
    detail_generation_cells_.clear();
    detail_generation_triangles_.clear();
    detail_generation_params_ = {};
    detail_ground_cell_count_ = 0;
    for (auto& batches : gpu_detail_batches_)
        batches.clear();
    gpu_detail_recorded_ = {};
    detail_meshes_.clear();
    details_ = {};
    detail_cache_.clear();
    detail_shadow_cache_.clear();
    for (auto& batch : detail_shadow_batches_)
    {
        batch.instances.destroy();
        for (auto& ranges : batch.ranges) ranges.clear();
        batch.count = 0;
    }
    visible_details_.clear();
    for (auto &buffers : detail_batches_)
        buffers.clear();
    for (auto &buffer : transparent_detail_instances_)
        buffer.destroy();
    for (auto &draws : transparent_detail_draws_)
        draws.clear();
    detail_signatures_.fill(0);
    visuals_.clear();
    cull_bounds_.clear();
    cull_wind_extents_.clear();
    visual_phases_.clear();
    visual_priorities_.clear();
    roots_.clear();
    sectors_.clear();
    portals_.clear();
    pending_.clear();
    device_ = VK_NULL_HANDLE;
    profile_ = LevelGameProfile::Unknown;
    pool_ = VK_NULL_HANDLE;
    upload_ = {};
    textures_ = nullptr;
    pass_ = nullptr;
}
} // namespace xray::render::vulkan
