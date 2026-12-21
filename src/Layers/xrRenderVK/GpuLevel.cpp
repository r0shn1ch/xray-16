#include "xrEngine/stdafx.h"
#include "xrCommon/xr_to_string.h"
#include "GpuLevel.h"
#include "xrCommon/xr_array.h"
#include "Layers/xrRender/DetailConstants.h"
#include "VisibilityTerrain.h"
#include "MaterialTextureRequests.h"
#include "ObjectVelocityPass.h"
#include "TangentBasis.h"
#include "DetailInstance.h"
#include "xrEngine/GrassInteractionCollector.h"
#include "DeferredShaderFactory.h"
#include "LevelLightmap.h"
#include "VulkanSettings.h"
#include "VsmPageRender.h"
#include "PackedLevelGeometry.h"
#include "LevelVisibility.h"
#include "ReceiverBounds.h"
#include "VulkanVisual.h"
#include "SpecialVisuals.h"
#include "SlidingWindows.h"
#include "ModelTessellation.h"
#include "ShadowStability.h"
#include "DetailShadowCells.h"
#include "xrEngine/device.h"
#include "xrCommon/xr_vector.h"
#include "xrCommon/xr_unordered_map.h"
#include "xrCommon/xr_allocator.h"
#include "xrCommon/xr_smart_pointers.h"
#if defined(XR_PLATFORM_ANDROID)
#    include "xrEngine/x_ray.h"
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
#if defined(XR_PLATFORM_ANDROID)
#    include <unistd.h>
#endif

namespace xray::render::vulkan
{
namespace
{
pcstr legacy_surface_fragment(std::string_view fragment)
{
    static constexpr std::pair<std::string_view, pcstr> variants[]{
        {              "vk\\level_opaque.ps",              "vk\\level_opaque_legacy_maps.ps" },
        {            "vk\\level_lightmap.ps",            "vk\\level_lightmap_legacy_maps.ps" },
        {              "vk\\level_detail.ps",              "vk\\level_detail_legacy_maps.ps" },
        {       "vk\\level_detail_cutout.ps",       "vk\\level_detail_cutout_legacy_maps.ps" },
        { "vk\\level_detail_unlit_cutout.ps", "vk\\level_detail_unlit_cutout_legacy_maps.ps" },
        {        "vk\\level_detail_unlit.ps",        "vk\\level_detail_unlit_legacy_maps.ps" },
        {              "vk\\level_cutout.ps",              "vk\\level_cutout_legacy_maps.ps" },
        {     "vk\\level_lightmap_cutout.ps",     "vk\\level_lightmap_cutout_legacy_maps.ps" },
    };
    for (const auto& [source, legacy] : variants)
        if (source == fragment)
            return legacy;
    return nullptr;
}

bool matches_surface_fragment(std::string_view actual, pcstr original)
{
    pcstr legacy = legacy_surface_fragment(original);
    return actual == original || (legacy && actual == legacy);
}
} // namespace

bool GpuLevel::visibility_draw_entries(uint32_t frame, VkDescriptorBufferInfo& result, bool& host_written, xr_string& error) const
{
    result = {};
    host_written = false;
    if (m_visibility_matrix_ranges.empty())
    {
        result = { m_visibility_draw_entries.handle(), 0, m_visibility_draw_entries.size() };
        return result.buffer != VK_NULL_HANDLE;
    }
    if (frame >= m_visibility_frame_entries.size() || m_visibility_dynamic_entries.empty())
    {
        error = "invalid animated visibility frame";
        return false;
    }
    if (!update_visibility_material_matrices(m_visibility_dynamic_entries, m_visibility_matrix_ranges, Device.fTimeGlobal,
            reinterpret_cast<const float*>(&Device.mView)))
    {
        error = "invalid animated visibility material transform";
        return false;
    }
    auto& buffer = m_visibility_frame_entries[frame];
    for (const auto& range : m_visibility_matrix_ranges)
    {
        if (!range.count)
            continue;
        const VkDeviceSize offset = VkDeviceSize(range.first) * sizeof(visibility::DrawEntry);
        if (!buffer.write(offset, m_visibility_dynamic_entries.data() + range.first, size_t(range.count) * sizeof(visibility::DrawEntry), error))
            return false;
    }
    result = { buffer.handle(), 0, buffer.size() };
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

#endif
float lod_billboard_alpha(const LevelVisual& visual, VkExtent2D extent, float fov, const Fvector& camera_position)
{
    if (visual.type != 6 || visual.bounds[9] <= 0.f || !extent.width || !extent.height)
        return 0.f;
    const auto& bounds = visual.bounds;
    const float radius = bounds[9];
    std::array<float, 3> half_extents{ (bounds[3] - bounds[0]) * .5f, (bounds[4] - bounds[1]) * .5f, (bounds[5] - bounds[2]) * .5f };
    std::sort(half_extents.begin(), half_extents.end());
    const float ratio = std::clamp(half_extents[1] / radius, 0.f, 1.f);
    const float factor = (2.f / 3.14159265f) * (std::asin(ratio) + ratio * std::sqrt(1.f - ratio * ratio));
    const float dx = bounds[6] - camera_position.x;
    const float dy = bounds[7] - camera_position.y;
    const float dz = bounds[8] - camera_position.z;
    const float fov_scale = 90.f / std::max(fov, 1.f);
    const float screen_area =
        radius * factor / std::max(dx * dx + dy * dy + dz * dz, 1e-6f) * float(extent.width) * float(extent.height) * fov_scale * fov_scale * .75f;
    if (screen_area < 3.5f * 3.5f)
        return -1.f;
    constexpr float near_area = (64.f / 3.f) * (64.f / 3.f);
    constexpr float far_area = (48.f / 3.f) * (48.f / 3.f);
    return std::clamp((near_area - screen_area) / (near_area - far_area), 0.f, 1.f);
}

FrameRecordingContext::ShadowLodView shadow_lod_view(const FrameRecordingContext& frame)
{
    return frame.shadow_lod_view.value_or(FrameRecordingContext::ShadowLodView{
        { Device.vCameraPosition.x, Device.vCameraPosition.y, Device.vCameraPosition.z },
        Device.fFOV
    });
}

xr_string lightmap_texture(const xr_string& textures, const MaterialDefinition& definition)
{
    const xr_string& cls = definition.class_name;
    if (cls != "LM      " && cls != "LM_AREF " && cls != "BmmD    " && cls != "BmmDold " && cls != "LmBmmD  " && cls != "LmEbB   " && cls != "LaEmB   ")
        return {};
    return select_level_lightmap(textures, cls == "LaEmB   ");
}
} // namespace

GpuLevel::~GpuLevel()
{
    destroy();
}

bool GpuLevel::visibility_geometry(uint32_t batch_index, VkDescriptorBufferInfo& vertices, VkDescriptorBufferInfo& indices) const
{
    vertices = {};
    indices = {};
    if (batch_index >= m_geometry_batches.size())
        return false;
    const auto& batch = m_geometry_batches[batch_index];
    if (!batch.vertices.handle() || !batch.indices.handle())
        return false;
    vertices = { batch.vertices.handle(), 0, batch.vertices.size() };
    indices = { batch.indices.handle(), 0, batch.indices.size() };
    return true;
}

void GpuLevel::mark_visibility_draws(uint32_t index, VisibilitySelection& selection) const
{
    if (index >= m_visuals.size())
        return;
    const auto& visual = m_visuals[index];
    if (visual.type == 6)
        return;
    for (uint32_t child : visual.children)
        mark_visibility_draws(child, selection);
    if (visual.mesh < 0 || size_t(visual.mesh) >= m_meshes.size())
        return;
    const auto& mesh = m_meshes[visual.mesh];
    if (!mesh.visibility_rasterizable)
        return;
    selection.select(mesh.visibility_first, mesh.visibility_count);
}

bool GpuLevel::build_ray_scene(VkQueue queue, const AccelerationStructureDispatch& dispatch,
    const VkPhysicalDeviceAccelerationStructurePropertiesKHR& properties, xr_string& error)
{
    return m_ray_scene.build(m_device, queue, m_pool, m_memory, m_upload, m_pending, m_ray_batches, dispatch, properties, error);
}

void GpuLevel::report_visual_record_failure(size_t visual, int32_t mesh, GeometryPhase phase, bool water, uint32_t indices, float lod, pcstr reason) const
{
    const xr_string cause = reason ? reason : "unknown";
    const Mesh* resource = mesh >= 0 && size_t(mesh) < m_meshes.size() ? &m_meshes[mesh] : nullptr;
    const xr_string material_id = resource ? xr_to_string(resource->material_id) : "unknown";
    const xr_string key = "profile=" +
        xr_string(level_profile_name(m_profile)) +
        " visual=" +
        xr_to_string(visual) +
        " material=" +
        material_id +
        " shader='" +
        (resource ? resource->shader : "unknown") +
        "' mesh=" +
        xr_to_string(mesh) +
        " phase=" +
        xr_to_string(static_cast<int>(phase)) +
        " reason=" +
        cause;
    if (!m_draw_failures.record(key))
        return;
    Msg("! [renderer-vulkan] profile=%s file=$level$/level.geom visual=%zu material=%s shader='%s' mesh=%d phase=%d "
        "water=%d indices=%u lod=%.3f reason=%s (repeats summarized on unload)",
        level_profile_name(m_profile), visual, material_id.c_str(), resource ? resource->shader.c_str() : "unknown", mesh, static_cast<int>(phase),
        water ? 1 : 0, indices, lod, cause.c_str());
}

bool GpuLevel::load(IReader& level, VkDevice device, VkQueue queue, VkCommandPool pool, const VkPhysicalDeviceMemoryProperties& memory,
    const BufferUploadDispatch& upload, GameTextureFactory& textures, DeferredPass& pass, xr_string& error, PFN_vkGetBufferDeviceAddress get_buffer_address,
    PFN_vkGetDeviceProcAddr get_device_proc, VkDeviceSize max_storage_buffer_range)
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
    Msg("[renderer-vulkan] level.geometry decoded models=%zu materials=%zu visuals=%zu", models.models.size(), models.materials.size(), models.visuals.size());
    // The export build audits every material before the first GPU upload.
    // One unsupported blender must not hide the rest of the level's material
    // requirements in the next device log.
    if (std::strstr(Core.Params, "-vk_export_shaders_xr"))
    {
        size_t unsupported = 0;
        for (size_t id = 0; id < models.materials.size(); ++id)
        {
            const auto& material = models.materials[id];
            if (material.shader.empty() && material.textures.empty())
                continue; // Reserved table slot.
            SurfaceMode mode{};
            xr_string issue;
            if (!textures.surface_mode(material.shader, material.textures, mode, issue, nullptr, nullptr, false, false, true))
            {
                ++unsupported;
                Msg("! [renderer-vulkan] level.material.audit id=%zu shader='%s' textures='%s': %s", id, material.shader.c_str(), material.textures.c_str(),
                    issue.c_str());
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
    xr_string visibility_error;
    if (!load_engine_level_visibility(level, models, visibility_error))
        Msg("! Vulkan: level visibility data unavailable (%s); rendering all level roots", visibility_error.c_str());
    GpuLevel prepared;
    prepared.m_device = device;
    prepared.m_profile = models.profile;
    prepared.m_memory = memory;
    prepared.m_pool = pool;
    prepared.m_upload = upload;
    prepared.m_textures = &textures;
    prepared.m_pass = &pass;
    prepared.m_visuals = std::move(models.visuals);
    prepared.m_roots = std::move(models.roots);
    prepared.m_sectors = std::move(models.sectors);
    prepared.m_portals = std::move(models.portals);
    const auto upload_start = std::chrono::steady_clock::now();
    std::chrono::steady_clock::duration material_time{}, pipeline_time{};
    size_t uploaded_models = 0;
    size_t legacy_surface_materials = 0;
    const bool specialize_level_materials = !Core.Params || !std::strstr(Core.Params, "-vk-generic-level-materials");
    [[maybe_unused]] bool prefer_device_local = true;
    [[maybe_unused]] bool direct_upload = true;
    const auto upload_geometry = [&](const void* data, size_t bytes, VkBufferUsageFlags usage, BufferResource& destination) -> bool
    {
#if defined(XR_PLATFORM_ANDROID)
        if (direct_upload)
        {
            constexpr auto mapped = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            if (prefer_device_local)
            {
                // Static draws benefit from local memory even though the buffers are mapped once for loading.
                VkResult allocation{};
                if (destination
                        .initialize(device, bytes, usage, mapped | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, memory, upload.buffer, error, true, 0, &allocation))
                    return destination.write(0, data, bytes, error);
                if (allocation != VK_ERROR_OUT_OF_DEVICE_MEMORY && error != "no Vulkan memory type satisfies the buffer requirements")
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
        return upload_buffer(device, queue, pool, memory, upload, data, bytes, usage, destination, prepared.m_pending, error, true);
    };
    PackedLevelGeometry packing;
    xr_vector<Mesh*> awaiting_batch;
    xr_unordered_map<xr_string, uint32_t> ray_texture_slots;
    xr_unordered_map<xr_string, uint32_t> ray_diffuse_texture_slots;
    xr_unordered_map<uint32_t, const Mesh*> material_cache;
    const auto flush_geometry = [&]() -> bool
    {
        if (awaiting_batch.empty())
            return true;
        GeometryBatch batch;
        constexpr VkBufferUsageFlags geometry_storage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        const VkBufferUsageFlags ray_input =
            get_buffer_address ? VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR : 0;
        if (!upload_geometry(packing.vertices.data(), packing.vertices.size() * sizeof(LevelVertex),
                VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | geometry_storage | ray_input, batch.vertices))
            return false;
        if (!packing.indices.empty() &&
            !upload_geometry(packing.indices.data(), packing.indices.size() * sizeof(uint32_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT | geometry_storage | ray_input,
                batch.indices))
            return false;
        if (!packing.compact_indices.empty())
        {
            // Keep staging copies aligned without changing any mesh offset.
            if (packing.compact_indices.size() % 2)
                packing.compact_indices.push_back(0);
            if (!upload_geometry(packing.compact_indices.data(), packing.compact_indices.size() * sizeof(uint16_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                    batch.compact_indices))
                return false;
        }
        RayGeometryBatch ray_batch;
        xr_vector<TextureMatrixSet> ray_matrices;
        if (get_buffer_address)
        {
            VkBufferDeviceAddressInfo info{ VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO };
            info.buffer = batch.vertices.handle();
            const VkDeviceAddress vertices = get_buffer_address(device, &info);
            info.buffer = batch.indices.handle();
            const VkDeviceAddress indices = get_buffer_address(device, &info);
            if (!vertices || !indices)
            {
                error = "level ray geometry device address unavailable";
                wait_for_buffer_uploads(device, pool, upload, prepared.m_pending);
                return false;
            }
            for (const Mesh* mesh : awaiting_batch)
            {
                if (mesh->depth_proxy ||
                    mesh->tree ||
                    mesh->water ||
                    mesh->lod_atlas ||
                    mesh->wallmark_multiply ||
                    mesh->wallmark_blend ||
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
                xr_string issue;
                if (!make_ray_triangle_geometry(input, geometry, count, issue))
                {
                    Msg("! [renderer-vulkan] level ray geometry material=%u skipped: %s", mesh->material_id, issue.c_str());
                    continue;
                }
                ray_batch.geometries.push_back(geometry);
                ray_batch.primitive_counts.push_back(count);
                ray_batch.material_ids.push_back(mesh->material_id);
                ray_batch.alpha_cutoffs.push_back(input.opaque ? 0.f : float(mesh->alpha_ref) / 255.f);
                uint32_t texture_slot = UINT32_MAX;
                uint32_t diffuse_texture_slot = UINT32_MAX;
                xr_string diffuse_name;
                if (mesh->material_id < models.materials.size())
                {
                    const xr_string& list = models.materials[mesh->material_id].textures;
                    const size_t comma = list.find(',');
                    xr_string diffuse = list.substr(0, comma);
                    while (!diffuse.empty() && std::isspace(static_cast<unsigned char>(diffuse.back())))
                        diffuse.pop_back();
                    const size_t first = diffuse.find_first_not_of(" \t");
                    if (first != xr_string::npos)
                        diffuse.erase(0, first);
                    if (!diffuse.empty())
                    {
                        diffuse_name = diffuse;
                        const auto [diffuse_slot, diffuse_inserted] =
                            ray_diffuse_texture_slots.emplace("C:" + diffuse, static_cast<uint32_t>(prepared.m_ray_diffuse_texture_names.size()));
                        if (diffuse_inserted)
                        {
                            prepared.m_ray_diffuse_texture_names.push_back(diffuse);
                            prepared.m_ray_diffuse_texture_linear.push_back(0);
                        }
                        diffuse_texture_slot = diffuse_slot->second;
                        if (!input.opaque)
                        {
                            const auto [slot, inserted] = ray_texture_slots.emplace(diffuse, static_cast<uint32_t>(prepared.m_ray_texture_names.size()));
                            if (inserted)
                                prepared.m_ray_texture_names.push_back(diffuse);
                            texture_slot = slot->second;
                        }
                    }
                }
                ray_batch.texture_slots.push_back(texture_slot);
                ray_batch.diffuse_texture_slots.push_back(diffuse_texture_slot);
                uint32_t pbr_slot = UINT32_MAX;
                if (!mesh->pbr_texture.empty())
                {
                    const auto [slot, inserted] = ray_diffuse_texture_slots
                                                      .emplace("L:" + mesh->pbr_texture, static_cast<uint32_t>(prepared.m_ray_diffuse_texture_names.size()));
                    if (inserted)
                    {
                        prepared.m_ray_diffuse_texture_names.push_back(mesh->pbr_texture);
                        prepared.m_ray_diffuse_texture_linear.push_back(1);
                    }
                    pbr_slot = slot->second;
                }
                ray_batch.pbr_texture_slots.push_back(pbr_slot);
                auto acquire_linear_slot = [&](const xr_string& name) -> uint32_t
                {
                    if (name.empty())
                        return UINT32_MAX;
                    const auto [slot, inserted] = ray_diffuse_texture_slots
                                                      .emplace("L:" + name, static_cast<uint32_t>(prepared.m_ray_diffuse_texture_names.size()));
                    if (inserted)
                    {
                        prepared.m_ray_diffuse_texture_names.push_back(name);
                        prepared.m_ray_diffuse_texture_linear.push_back(1);
                    }
                    return slot->second;
                };
                ray_batch.metallic_texture_slots.push_back(acquire_linear_slot(mesh->metallic_texture));
                ray_batch.roughness_texture_slots.push_back(acquire_linear_slot(mesh->roughness_texture));
                ray_batch.ao_texture_slots.push_back(acquire_linear_slot(mesh->ao_texture));
                uint32_t normal_slot = UINT32_MAX;
                if (!mesh->ray_normal_texture.empty())
                {
                    const auto [slot, inserted] =
                        ray_diffuse_texture_slots.emplace("L:" + mesh->ray_normal_texture, static_cast<uint32_t>(prepared.m_ray_diffuse_texture_names.size()));
                    if (inserted)
                    {
                        prepared.m_ray_diffuse_texture_names.push_back(mesh->ray_normal_texture);
                        prepared.m_ray_diffuse_texture_linear.push_back(1);
                    }
                    normal_slot = slot->second;
                }
                ray_batch.normal_texture_slots.push_back(normal_slot);
                uint32_t normal_aux_slot = UINT32_MAX;
                if (!mesh->ray_normal_texture.empty() && mesh->bump_mode >= 2)
                {
                    const xr_string aux_name = mesh->ray_normal_texture + "#";
                    const auto [slot, inserted] = ray_diffuse_texture_slots
                                                      .emplace("L:" + aux_name, static_cast<uint32_t>(prepared.m_ray_diffuse_texture_names.size()));
                    if (inserted)
                    {
                        prepared.m_ray_diffuse_texture_names.push_back(aux_name);
                        prepared.m_ray_diffuse_texture_linear.push_back(1);
                    }
                    normal_aux_slot = slot->second;
                }
                ray_batch.normal_aux_texture_slots.push_back(normal_aux_slot);
                std::array<uint32_t, 33> terrain_slots;
                terrain_slots.fill(UINT32_MAX);
                if (mesh->terrain && !diffuse_name.empty())
                {
                    auto acquire_color_slot = [&](const xr_string& name) -> uint32_t
                    {
                        if (name.empty())
                            return UINT32_MAX;
                        const auto [slot, inserted] = ray_diffuse_texture_slots
                                                          .emplace("C:" + name, static_cast<uint32_t>(prepared.m_ray_diffuse_texture_names.size()));
                        if (inserted)
                        {
                            prepared.m_ray_diffuse_texture_names.push_back(name);
                            prepared.m_ray_diffuse_texture_linear.push_back(0);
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
                ray_batch.material_flags.push_back(mesh->emissive ? RAY_MATERIAL_EMISSIVE : 0u);
                ray_matrices.push_back(mesh->matrices);
            }
        }
        const VkBuffer vertices = batch.vertices.handle();
        const VkBuffer indices = batch.indices.handle();
        const VkBuffer compact_indices = batch.compact_indices.handle();
        const auto batch_index = static_cast<uint32_t>(prepared.m_geometry_batches.size());
        prepared.m_geometry_batches.push_back(std::move(batch));
        prepared.m_ray_batches.push_back(std::move(ray_batch));
        prepared.m_ray_texture_matrices.push_back(std::move(ray_matrices));
        for (Mesh* mesh : awaiting_batch)
        {
            mesh->geometry_batch = batch_index;
            mesh->packed_vertices = vertices;
            mesh->packed_indices = mesh->index_type == VK_INDEX_TYPE_UINT16 ? compact_indices : indices;
        }
        awaiting_batch.clear();
        packing.reset();
        return true;
    };
    const bool visibility_enabled =
        Core.Params && std::strstr(Core.Params, "-vk-visibility-buffer") && pass.supports_multi_draw_indirect() && get_device_proc && max_storage_buffer_range;
    const auto append_geometry = [&](const LevelModel& model, Mesh& mesh) -> bool
    {
        // Ray hit shaders read the original uint32 indices using device addresses.
        const bool compact = !visibility_enabled && !get_buffer_address && PackedLevelGeometry::fits_compact_indices(model);
        if (packing.would_flush(model, compact) && !flush_geometry())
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
        xr_string diffuse, lightmap, detail, environment;
        TerrainMaterialTextures terrain;
        SurfaceParameters surface{};
        std::array<xr_string, SURFACE_MATERIAL_TEXTURE_COUNT> names;
        uint32_t terrain_flags{}, surface_flags{};
        bool clamp{}, atlas{};
    };

    MaterialTextureRequests requests;
    xr_unordered_map<uint32_t, MaterialPlan> plans;
    const auto variant_key = [](const LevelModel& model)
    {
        return uint32_t(model.material) | (uint32_t(model.lod_pairs) << 16) | (uint32_t(model.tree) << 17);
    };
    constexpr pcstr terrain_fragment = "vk\\level_terrain.ps";
    constexpr pcstr legacy_terrain_fragment = "vk\\level_terrain_legacy.ps";
    constexpr pcstr flat_base_terrain = "vk\\level_terrain_no_base_bump.ps";
    const auto describe_material = [&](const LevelModel& model, Mesh& mesh, MaterialPlan& plan) -> bool
    {
        const auto& material = models.materials[model.material];
        const auto material_start = std::chrono::steady_clock::now();
        SurfaceMode mode;
        int blend_mode = -1;
        uint32_t material_flags = 0;
        TerrainMaterialTextures terrain;
        MaterialDefinition definition;
        if (!textures.surface_mode(material.shader, material.textures, mode, error, &mesh.alpha_ref, &blend_mode, false, false, true, false, &material_flags,
                &terrain, &definition))
        {
            error = "level material id=" + xr_to_string(model.material) + " (" + material.shader + "/" + material.textures + "): " + error;
            return false;
        }
        if (definition.class_name == "MODELEbB")
        {
            error = "level material id=" + xr_to_string(model.material) + " shader='" + material.shader + "' class='MODELEbB' requires OGF model geometry";
            return false;
        }
        if (definition.class_name == "LaEmB   " && mode != SurfaceMode::Opaque)
        {
            error = "level material id=" + xr_to_string(model.material) + " shader='" + material.shader + "' class='LaEmB' requires opaque two-pass rendering";
            return false;
        }
        xr_string lightmap = lightmap_texture(material.textures, definition);
        const size_t comma = material.textures.find(',');
        const xr_string diffuse = material.textures.substr(0, comma);
        xr_string detail_texture = definition.detail_texture;
        GameTextureFactory::DetailMetadata metadata;
        const bool implicit_detail = definition.class_name == "LM      " ||
            definition.class_name == "LM_AREF " ||
            definition.class_name == "V       " ||
            definition.class_name == "V_AREF  ";
        if (!textures.texture_detail_metadata(diffuse, metadata, error))
        {
            error = "level material id=" + xr_to_string(model.material) + " shader='" + material.shader + "': " + error;
            return false;
        }
        if (implicit_detail && (metadata.diffuse || metadata.normal))
            detail_texture = metadata.texture;
        mesh.secondary_opaque = definition.priority >= 2 && definition.mode == SurfaceMode::Opaque;
        mesh.priority = definition.priority;
        if (mesh.secondary_opaque)
            mode = SurfaceMode::Transparent;
        if (mode == SurfaceMode::Transparent && !mesh.secondary_opaque && detail_texture.empty() && definition.class_name != "LmEbB   ")
            lightmap.clear();
        if ((terrain.enabled || !definition.detail_texture.empty() || definition.class_name == "LmEbB   " || definition.class_name == "LaEmB   ") &&
            lightmap.empty())
        {
            error =
                "level material id=" + xr_to_string(model.material) + " shader='" + material.shader + "' requires lightmap texture slot 1: " + material.textures;
            return false;
        }
        if (!detail_texture.empty() && mode == SurfaceMode::AlphaTest && lightmap.empty() && definition.class_name != "V_AREF  ")
        {
            error = "level material id=" + xr_to_string(model.material) + " shader='" + material.shader + "': cutout detail requires lightmap texture slot 1";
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
        if (mesh.environment && !mesh.laemb)
            mesh.visibility_cubemap = definition.environment_texture;
        mesh.environment_constant = definition.has_environment_constant;
        mesh.constant_waveforms = definition.constant_waveforms;
        mesh.matrices = definition.matrices;
        mesh.tessellation = (sizeof(void*) > 4 && g_tessellation_enabled) ? definition.tessellation : 0;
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
        mesh.visibility_detail_texture = mesh.single_detail ? detail_texture : xr_string{};
        mesh.water = mode == SurfaceMode::Transparent && definition.role == MaterialDefinition::Role::Water;
        mesh.glass = false;
        prepared.m_has_water |= mesh.water;
        const uint16_t roles = (metadata.bump_mode >= 2 ? BumpRole | BumpAuxRole | GlossRole : 0u) |
            (!metadata.external_normal_texture.empty() || metadata.normal ? NormalRole : 0u);
        if (mesh.secondary_opaque)
            mesh.pass_graph = secondary_opaque_level_graph(roles, mesh.lightmapped, mesh.single_detail);
        else if (!build_render_pass_graph(LevelPassSelection{ mode, mesh.lightmapped, mesh.terrain, mesh.single_detail, mesh.environment, mesh.laemb,
                                              mesh.wallmark_multiply, mesh.glow_alpha_add, mesh.fog, roles,
                                              definition.class_name == "S_SET   " && definition.role != MaterialDefinition::Role::Lod ? blend_mode : -1,
                                              definition.object_lod || model.tree },
                     mesh.pass_graph, error))
        {
            error = "level / material id=" + xr_to_string(model.material) + " shader='" + material.shader + "': " + error;
            return false;
        }
        if (mesh.wallmark_blend)
            mesh.pass_graph.passes[0].fragment = "vk\\wallmark_blended.ps";
        mesh.tree_wave = model.tree && definition.class_name == "D_TREE  " && !definition.object_lod;
        if (mesh.tree_wave)
            mesh.pass_graph.passes[0].vertex = "vk\\level_tree_w.vs";
        if (mesh.terrain)
            mesh.terrain_scale = metadata.scale;
        if (mesh.single_detail)
            mesh.terrain_scale = metadata.scale;
        xr_string water_normal;
        if (mesh.water && !mesh.glass)
        {
            water_normal = metadata.external_normal_texture;
            string_path path;
            // The stock water blender shares this normal map across its surface materials.
            constexpr pcstr stock_water_normal = "water\\water_normal";
            if (water_normal.empty() && FS.exist(path, "$game_textures$", stock_water_normal, ".dds"))
                water_normal = stock_water_normal;
        }
        const bool surface_roles = !model.lod_pairs &&
            definition.role != MaterialDefinition::Role::Lod &&
            (!water_normal.empty() ||
                metadata.bump_mode >= 2 ||
                metadata.normal ||
                !metadata.external_normal_texture.empty() ||
                metadata.material != 1 ||
                metadata.material_weight != 0.f ||
                mesh.terrain ||
                (!mesh.pbr_texture.empty() ||
                    !mesh.metallic_texture.empty() ||
                    !mesh.roughness_texture.empty() ||
                    !mesh.ao_texture.empty() ||
                    !metadata.parallax_texture.empty()) ||
                definition.emissive);
        mesh.surface = surface_roles;
        mesh.visibility_clamp = definition.class_name == "S_SET   " &&
            definition.pass.clamp &&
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
            surface_map_flags = metadata.external_normal_texture.empty() ? 0u : SURFACE_MAP_EXTERNAL_NORMAL;
            if (!water_normal.empty())
            {
                names[15] = water_normal;
                surface_map_flags |= SURFACE_MAP_EXTERNAL_NORMAL;
            }
            if (!mesh.terrain)
            {
                if (!metadata.parallax_texture.empty())
                {
                    names[36] = metadata.parallax_texture;
                    surface_map_flags |= SURFACE_MAP_PARALLAX;
                }
                if (!mesh.pbr_texture.empty())
                {
                    names[19] = mesh.pbr_texture;
                    surface_map_flags |= SURFACE_MAP_PACKED_PBR;
                }
                if (!mesh.metallic_texture.empty())
                {
                    names[16] = mesh.metallic_texture;
                    surface_map_flags |= SURFACE_MAP_METALLIC;
                }
                if (!mesh.roughness_texture.empty())
                {
                    names[17] = mesh.roughness_texture;
                    surface_map_flags |= SURFACE_MAP_ROUGHNESS;
                }
                if (!mesh.ao_texture.empty())
                {
                    names[18] = mesh.ao_texture;
                    surface_map_flags |= SURFACE_MAP_AO;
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
                    fragment = pass.compact_materials() && metadata.bump_mode < 2 ? flat_base_terrain : legacy_terrain_fragment;
            }
            if (metadata.normal && (mesh.single_detail || mesh.environment))
            {
                GameTextureFactory::DetailMetadata detail_metadata;
                const xr_string normal_detail = mesh.environment ? metadata.texture : detail_texture;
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
            if (mesh.single_detail)
                requests.add(detail_texture);
            if (mesh.environment)
                requests.add(plan.environment);
        }
        material_time += std::chrono::steady_clock::now() - material_start;
        return true;
    };
    prepared.m_meshes.resize(models.models.size());
    for (size_t index = 0; index < models.models.size(); ++index)
    {
        const auto& model = models.models[index];
        if (model.material >= models.materials.size())
        {
            error = "invalid Vulkan level material index";
            return false;
        }
        auto [it, first] = plans.try_emplace(variant_key(model));
        if (first && !describe_material(model, prepared.m_meshes[index], it->second))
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
        for (const auto* map : { &metadata.external_normal_texture, &metadata.parallax_texture, &metadata.pbr_texture, &metadata.metallic_texture,
                 &metadata.roughness_texture, &metadata.ao_texture })
            requests.add(*map, false, true);
    }
    if (vulkan_detailed_diagnostics())
        Msg("[renderer-vulkan] level.texture requests=%zu variants=%zu", requests.items().size(), plans.size());
    textures.begin_level_requests(requests);

    struct LevelRequestScope
    {
        GameTextureFactory& factory;

        ~LevelRequestScope()
        {
            factory.end_level_requests();
        }
    } request_scope{ textures };

    const auto upload_mesh = [&](LevelModel& model, Mesh& mesh) -> bool
    {
        if (prepared.m_pending.size() >= 128 && !wait_for_buffer_uploads(device, pool, upload, prepared.m_pending))
        {
            error = "Vulkan level geometry upload batch did not complete";
            return false;
        }
        if (model.material >= models.materials.size() ||
            model.vertices.empty() ||
            model.indices.empty() ||
            model.indices.size() > std::numeric_limits<uint32_t>::max())
        {
            error = "invalid or empty Vulkan level model";
            return false;
        }
        const auto& material = models.materials[model.material];
        mesh.material_id = model.material;
        mesh.shader = material.shader;
        const auto tessellate = [&]() -> bool
        {
            if (mesh.tree_wave && (mesh.lightmapped || !pack_tree_wind_attributes(model)))
            {
                error = "tree wind requires unused lightmap coordinates and matching rigidity values";
                return false;
            }
            if (mesh.tree && mesh.mode == SurfaceMode::AlphaTest && !model.lod_pairs)
                smooth_leaf_normals(model);
            if (mesh.wallmark_multiply || mesh.wallmark_blend)
                offset_level_wallmark(model);
            if (model.lod_pairs)
                return true;
            if (!mesh.tessellation)
            {
                prepare_tangent_basis(model.vertices, model.indices);
                return true;
            }
            const HeightField* height = nullptr;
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
        const uint32_t material_key = variant_key(model);
        if (const auto cached = material_cache.find(material_key); cached != material_cache.end())
        {
            const Mesh& source = *cached->second;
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
            prepared.m_has_water |= mesh.water;
            if (!tessellate())
                return false;
            if (!append_geometry(model, mesh))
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
            (mesh.surface ? textures.surface_material(plan.names, plan.surface, pass, mesh.material, error, mesh.environment && !mesh.laemb, plan.clamp) :
                    mesh.terrain       ? textures.terrain_material(diffuse, lightmap, plan.terrain, pass, mesh.material, error) :
                    mesh.single_detail ? textures.detail_material(diffuse, lightmap.empty() ? diffuse : lightmap, plan.detail, pass, mesh.material, error) :
                    mesh.environment   ? textures.environment_material(diffuse, lightmap, plan.environment, !mesh.laemb, pass, mesh.material, error) :
                    lightmap.empty()   ? textures.material(material.textures, pass, mesh.material, error, plan.clamp, plan.atlas) :
                                         textures.lightmapped_material(diffuse, lightmap, pass, mesh.material, error));
        if (!material_ready)
        {
            error = "level material id=" + xr_to_string(model.material) + " shader='" + material.shader + "' textures='" + material.textures + "': " + error;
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
            if (specialize_level_materials && index == 0 && !surface_map_flags && !mesh.terrain && (mode == SurfaceMode::Opaque || mode == SurfaceMode::AlphaTest))
                if (pcstr legacy = legacy_surface_fragment(node.fragment);
                    legacy && pass.request_game_pipeline(node.vertex, legacy, mode, false, false, error, node.shader_defines, &node.shader_variant_hash))
                {
                    node.fragment = legacy;
                    ++legacy_surface_materials;
                    pipeline_ready = true;
                }
            if (!pipeline_ready)
                pipeline_ready =
                    pass.request_game_pipeline(node.vertex, node.fragment, mode, false, false, error, node.shader_defines, &node.shader_variant_hash);
            if (!pipeline_ready && node.fragment == flat_base_terrain)
            {
                node.fragment = legacy_terrain_fragment;
                pipeline_ready =
                    pass.request_game_pipeline(node.vertex, node.fragment, mode, false, false, error, node.shader_defines, &node.shader_variant_hash);
            }
            if (!pipeline_ready && node.fragment == legacy_terrain_fragment)
            {
                node.fragment = terrain_fragment;
                pipeline_ready =
                    pass.request_game_pipeline(node.vertex, node.fragment, mode, false, false, error, node.shader_defines, &node.shader_variant_hash);
            }
            pipeline_time += std::chrono::steady_clock::now() - pipeline_start;
            if (!pipeline_ready)
            {
                error =
                    "level / material id=" + xr_to_string(model.material) + " shader='" + material.shader + "' pass=" + xr_to_string(index) + " shader pair: " + error;
                return false;
            }
        }
        if (mesh.terrain)
        {
            static_assert(VisibilityTerrain::SLOTS == SURFACE_MATERIAL_TEXTURE_COUNT);
            const auto layout = visibility_terrain(mesh.pass_graph, terrain_map_flags, mesh.bump_mode >= 2, (surface_map_flags & SURFACE_MAP_EXTERNAL_NORMAL) != 0,
                mesh.terrain_scale);
            mesh.visibility_material_supported = mesh.surface && !lightmap.empty() && layout.complete(plan.names);
        }
        if (mesh.terrain && vulkan_detailed_diagnostics())
            Msg("[renderer-vulkan] terrain.material id=%u maps=0x%x shader='%s'", model.material, terrain_map_flags, mesh.pass_graph.passes[0].fragment.c_str());
        material_time += std::chrono::steady_clock::now() - material_start;
        mesh.mode = mode;
        mesh.tree = model.tree;
        if (!tessellate())
            return false;
        if (!append_geometry(model, mesh))
        {
            error = "level material id=" + xr_to_string(model.material) + " geometry batch upload: " + error;
            return false;
        }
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
    const auto describe_upload_failure = [&](const LevelModel& model, size_t mesh_id, pcstr geometry)
    {
        xr_string context = "profile=" +
            xr_string(level_profile_name(models.profile)) +
            " file=$level$/level.geom mesh=" +
            xr_to_string(mesh_id) +
            " geometry=" +
            geometry +
            " material_id=" +
            xr_to_string(model.material);
        if (model.material < models.materials.size())
            context += " shader='" + models.materials[model.material].shader + "' textures='" + models.materials[model.material].textures + "'";
        error = context + " / GPU preparation: " + error;
    };
    if (!pass.request_game_pipeline("vk\\level_lod.vs", "vk\\level_lod.ps", SurfaceMode::AlphaTest, false, false, error))
        return false;
    for (LevelModel& model : models.models)
    {
        if (vulkan_detailed_diagnostics() && uploaded_models % 64 == 0)
            Msg("[renderer-vulkan] level.geometry progress=%zu/%zu pending=%zu elapsed-ms=%lld", uploaded_models, models.models.size(), prepared.m_pending.size(),
                static_cast<long long>(std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - upload_start).count()));
        Mesh& mesh = prepared.m_meshes[uploaded_models];
        if (!upload_mesh(model, mesh))
        {
            describe_upload_failure(model, uploaded_models, "regular");
            return false;
        }
        if (mesh.water && !mesh.glass)
        {
            for (size_t i = 0; i + 2 < model.indices.size(); i += 3)
            {
                const auto* triangle = model.indices.data() + i;
                if (std::max({ triangle[0], triangle[1], triangle[2] }) < model.vertices.size())
                    prepared.m_water_surface.add(model.vertices[triangle[0]].position, model.vertices[triangle[1]].position, model.vertices[triangle[2]].position);
            }
        }
        if (mesh.tree_wave)
            for (const auto& vertex : model.vertices)
            {
                const float extent = std::abs((vertex.position[1] - vertex.lightmap_uv[1]) * vertex.lightmap_uv[0]);
                if (!std::isfinite(extent))
                {
                    mesh.tree_wind_extent = std::numeric_limits<float>::infinity();
                    break;
                }
                mesh.tree_wind_extent = std::max(mesh.tree_wind_extent, extent);
            }
        if (model.fast)
        {
            mesh.fast = xr_make_unique<Mesh>();
            Mesh& fast = *mesh.fast;
            // geomX is a depth proxy. It has no lightmap/normal/UV contract;
            // share the regular material and bypass all shading/tessellation.
            fast.material = mesh.material;
            fast.material_id = mesh.material_id;
            fast.mode = mesh.mode;
            fast.alpha_ref = mesh.alpha_ref;
            fast.windows = model.fast->windows;
            fast.depth_proxy = true;
            if (!append_geometry(*model.fast, fast))
            {
                describe_upload_failure(*model.fast, uploaded_models, "fast level.geomX");
                return false;
            }
            fast.index_count = static_cast<uint32_t>(model.fast->indices.size());
            fast.vertex_bytes = model.fast->vertices.size() * sizeof(LevelVertex);
            awaiting_batch.push_back(&fast);
            released_cpu_bytes += model.fast->vertices.capacity() * sizeof(LevelVertex) + model.fast->indices.capacity() * sizeof(uint32_t);
            model.fast.reset();
        }
        // The CPU batch now owns a copy. Release each decoded mesh while the
        // batch is assembled, before allocating its Vulkan buffers.
        released_cpu_bytes += model.vertices.capacity() * sizeof(LevelVertex) + model.indices.capacity() * sizeof(uint32_t);
        xr_vector<LevelVertex>().swap(model.vertices);
        xr_vector<uint32_t>().swap(model.indices);
        xr_vector<SlideWindow>().swap(model.windows);
        xr_vector<float>().swap(model.tree_wind_weights);
        ++uploaded_models;
    }
    if (!flush_geometry())
    {
        error = "level geometry final batch upload: " + error;
        return false;
    }
    if (visibility_enabled)
    {
        // Visibility IDs encode a bounded primitive number. Split the original
        // index range at that boundary, without simplifying or copying triangles.
        xr_vector<ClusterCullRecord> cull_clusters;
        xr_vector<ClusterCullSpan> cull_spans;
        constexpr uint32_t indices_per_entry = visibility::TRIANGLES_PER_ENTRY * 3;
        for (const auto& visual : prepared.m_visuals)
        {
            if (visual.mesh < 0 || size_t(visual.mesh) >= prepared.m_meshes.size())
                continue;
            Mesh& mesh = prepared.m_meshes[visual.mesh];
            if (mesh.visibility_count ||
                !mesh.windows.empty() ||
                !mesh.index_count ||
                mesh.index_count % 3 ||
                mesh.index_type != VK_INDEX_TYPE_UINT32 ||
                mesh.tree ||
                mesh.water ||
                mesh.glass ||
                mesh.lod_atlas ||
                mesh.depth_proxy ||
                mesh.tessellation ||
                mesh.secondary_opaque ||
                mesh.wallmark_multiply ||
                mesh.wallmark_blend ||
                mesh.mode == SurfaceMode::Transparent ||
                !supports_shared_geometry_passes(mesh.pass_graph))
                continue;
            const uint32_t count = 1 + (mesh.index_count - 1) / indices_per_entry;
            if (count > visibility::ENTRY_COUNT_LIMIT - cull_clusters.size())
                continue;
            mesh.visibility_first = uint32_t(cull_clusters.size());
            mesh.visibility_count = count;
            ClusterCullSpan span{};
            span.cluster_first = span.command_first = mesh.visibility_first;
            span.cluster_count = count;
            span.material_id = mesh.material_id;
            span.opaque = mesh.mode == SurfaceMode::Opaque;
            cull_spans.push_back(span);
            for (uint32_t i = 0; i < count; ++i)
            {
                ClusterCullRecord record{};
                std::copy_n(&visual.bounds[6], 4, record.bounds);
                record.index_base = mesh.first_index;
                record.vertex_offset = static_cast<int32_t>(mesh.first_vertex);
                record.first_index = i * indices_per_entry;
                record.index_count = std::min(indices_per_entry, mesh.index_count - record.first_index);
                cull_clusters.push_back(record);
            }
        }
        const uint32_t cluster_draw_count = uint32_t(cull_clusters.size());
        if (!cull_spans.empty() &&
            !prepared.m_cluster_visibility.initialize(device, get_device_proc, pass.pipeline_cache(), memory, upload.buffer, cull_clusters, cull_spans,
                static_cast<uint32_t>(cluster_draw_count), max_storage_buffer_range, error, pass.cluster_count_limit(), pass.scene_device()))
        {
            Msg("! [renderer-vulkan] GPU cluster visibility unavailable; retaining CPU selection: %s", error.c_str());
            error.clear();
        }

        auto entry_bytes = VkDeviceSize(cluster_draw_count) * sizeof(visibility::DrawEntry);
        if (prepared.m_cluster_visibility.ready() && cluster_draw_count <= visibility::ENTRY_COUNT_LIMIT && entry_bytes <= max_storage_buffer_range)
        {
            xr_vector<visibility::DrawEntry> entries(static_cast<size_t>(cluster_draw_count));
            prepared.m_visibility_draw_ranges.resize(prepared.m_geometry_batches.size());
            xr_unordered_map<xr_string, uint32_t> texture_slots;
            xr_unordered_map<xr_string, uint32_t> cube_slots;
            xr_unordered_map<uint32_t, uint32_t> terrain_rows;
            const auto texture_slot = [&](xr_string name, bool lightmap, bool linear = false, bool clamp = false)
            {
                const auto [slot, inserted] = texture_slots.try_emplace((lightmap      ? "L:" :
                                                                                linear ? "P:" :
                                                                                         "B:") +
                        xr_string(clamp ? "C:" : "W:") +
                        name,
                    static_cast<uint32_t>(prepared.m_visibility_textures.size()));
                if (inserted)
                    prepared.m_visibility_textures.push_back({ std::move(name), lightmap, linear, clamp });
                return slot->second;
            };
            const auto append_entries = [&](const Mesh& mesh, uint32_t first_draw, uint32_t first_index, uint32_t draw_count, uint32_t material_slot,
                                            uint32_t lightmap_slot, const std::array<uint32_t, 4>& pbr_slots, const std::array<uint32_t, 3>& normal_slots,
                                            uint32_t parallax_slot, const std::array<uint32_t, 3>& detail_slots, uint32_t cube_slot) -> bool
            {
                if (!draw_count ||
                    first_draw > cluster_draw_count ||
                    draw_count > cluster_draw_count - first_draw ||
                    mesh.geometry_batch >= prepared.m_geometry_batches.size())
                    return false;
                const GeometryBatch& batch = prepared.m_geometry_batches[mesh.geometry_batch];
                if (batch.vertices.size() > max_storage_buffer_range || batch.indices.size() > max_storage_buffer_range)
                    return false;
                for (uint32_t i = 0; i < draw_count; ++i)
                {
                    const auto& cluster = cull_clusters[first_draw + i];
                    if (!visibility_cluster_range(first_index, cluster.first_index, cluster.index_count, batch.indices.size() / sizeof(uint32_t)))
                        return false;
                    entries[first_draw + i] = { first_index + cluster.first_index, cluster.index_count, static_cast<int32_t>(mesh.first_vertex), material_slot,
                        mesh.geometry_batch, lightmap_slot, mesh.visibility_material_class, pbr_slots[0], pbr_slots[1], pbr_slots[2], pbr_slots[3],
                        normal_slots[0], normal_slots[1], normal_slots[2], mesh.bump_height, parallax_slot,
                        mesh.mode == SurfaceMode::AlphaTest ? float(mesh.alpha_ref) / 255.f : -1.f, detail_slots[0], detail_slots[1], detail_slots[2],
                        mesh.terrain_scale, mesh.visibility_detail_mode, mesh.emissive ? 1.f : 0.f };
                    entries[first_draw + i].environment_cube = cube_slot;
                    if (mesh.terrain)
                        VisibilityTerrainRow::link(entries[first_draw + i], terrain_rows.at(mesh.material_id));
                }
                auto& range = prepared.m_visibility_draw_ranges[mesh.geometry_batch];
                if (mesh.matrices.enabled[0] ||
                    ((mesh.single_detail || mesh.terrain) && mesh.matrices.enabled[1]) ||
                    (cube_slot != UINT32_MAX && mesh.matrices.enabled[2]))
                    prepared.m_visibility_matrix_ranges.push_back({ first_draw, draw_count, mesh.matrices });
                if (!range.draw_count)
                    range = { mesh.geometry_batch, first_draw, draw_count };
                else
                {
                    const uint32_t end = std::max(range.first_draw + range.draw_count, first_draw + draw_count);
                    range.first_draw = std::min(range.first_draw, first_draw);
                    range.draw_count = end - range.first_draw;
                }
                return true;
            };
            for (Mesh& mesh : prepared.m_meshes)
            {
                const auto& node = mesh.pass_graph.passes[0];
                const bool cutout = mesh.mode == SurfaceMode::AlphaTest;
                const bool cube_shader = mesh.environment &&
                    !mesh.laemb &&
                    !cutout &&
                    !mesh.single_detail &&
                    mesh.lightmapped &&
                    !mesh.lightmap_texture_name.empty() &&
                    !mesh.visibility_cubemap.empty() &&
                    (node.textures & ~(BumpRole | BumpAuxRole | GlossRole | NormalRole)) == (BaseRole | LightmapRole | EnvironmentRole) &&
                    node.vertex == "vk\\level_environment.vs" &&
                    node.fragment == "vk\\level_environment.ps";
                const bool simple_shader = mesh.single_detail ?
                    (node.textures & ~(BumpRole | BumpAuxRole | GlossRole | NormalRole)) == (BaseRole | DetailRole | (mesh.lightmapped ? LightmapRole : 0)) &&
                        node.vertex ==
                            (cutout                  ? "vk\\level_detail_cutout.vs" :
                                    mesh.lightmapped ? "vk\\level_detail.vs" :
                                                       "vk\\level_detail_unlit.vs") &&
                        matches_surface_fragment(node.fragment,
                            cutout               ? (mesh.lightmapped ? "vk\\level_detail_cutout.ps" : "vk\\level_detail_unlit_cutout.ps") :
                                mesh.lightmapped ? "vk\\level_detail.ps" :
                                                   "vk\\level_detail_unlit.ps") :
                    mesh.lightmapped ? !mesh.lightmap_texture_name.empty() &&
                        (node.textures & ~(BumpRole | BumpAuxRole | GlossRole | NormalRole)) == (BaseRole | LightmapRole) &&
                        node.vertex == (cutout ? "vk\\level_lightmap_cutout.vs" : "vk\\level_lightmap.vs") &&
                        matches_surface_fragment(node.fragment, cutout ? "vk\\level_lightmap_cutout.ps" : "vk\\level_lightmap.ps") :
                                       (node.textures & ~(BumpRole | BumpAuxRole | GlossRole | NormalRole)) == BaseRole &&
                        node.vertex == (cutout ? "vk\\level_cutout.vs" : "vk\\level_opaque.vs") &&
                        matches_surface_fragment(node.fragment, cutout ? "vk\\level_cutout.ps" : "vk\\level_opaque.ps");
                if ((mesh.mode != SurfaceMode::Opaque && !cutout) ||
                    !mesh.visibility_count ||
                    mesh.secondary_opaque ||
                    !mesh.visibility_material_supported ||
                    (mesh.environment && !cube_shader) ||
                    mesh.environment_constant ||
                    mesh.laemb ||
                    mesh.lod_atlas ||
                    mesh.tree ||
                    mesh.tessellation ||
                    mesh.fog ||
                    mesh.depth_proxy ||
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
                        (plan.surface_flags & SURFACE_MAP_EXTERNAL_NORMAL) != 0, mesh.terrain_scale);
                    if (!layout.complete(plan.names))
                        continue;
                    VisibilityTerrainRow row{};
                    row.flags = layout.layer_flags;
                    row.variant = uint32_t(layout.variant);
                    row.slots.fill(UINT32_MAX);
                    for (uint32_t slot = 0; slot < row.slots.size(); ++slot)
                        if (layout.needs(slot))
                            row.slots[slot] = texture_slot(plan.names[slot], slot == VisibilityTerrain::LIGHTMAP, VisibilityTerrain::linear(slot));
                    terrain_rows.emplace(mesh.material_id, uint32_t(entries.size()));
                    entries.emplace_back();
                    row.store(entries.back());
                }
                const auto& list = models.materials[mesh.material_id].textures;
                auto diffuse = list.substr(0, list.find(','));
                const auto begin = diffuse.find_first_not_of(" \t\r\n");
                if (begin == xr_string::npos)
                    continue;
                diffuse = diffuse.substr(begin, diffuse.find_last_not_of(" \t\r\n") - begin + 1);
                const auto base_slot = texture_slot(std::move(diffuse), false, false, mesh.visibility_clamp);
                const auto lightmap_slot = mesh.lightmapped ? texture_slot(mesh.lightmap_texture_name, true) : UINT32_MAX;
                const auto optional_slot = [&](const xr_string& name)
                {
                    return name.empty() ? UINT32_MAX : texture_slot(name, false, true, mesh.visibility_clamp);
                };
                const auto optional_normal_slot = [&](const xr_string& name)
                {
                    return name.empty() ? UINT32_MAX : texture_slot(name, false, false, mesh.visibility_clamp);
                };
                const std::array<uint32_t, 4> pbr_slots{ optional_slot(mesh.pbr_texture), optional_slot(mesh.metallic_texture),
                    optional_slot(mesh.roughness_texture), optional_slot(mesh.ao_texture) };
                const bool has_bump = mesh.bump_mode >= 2 && !mesh.bump_texture.empty();
                const std::array<uint32_t, 3> normal_slots{ has_bump ? optional_normal_slot(mesh.bump_texture) : UINT32_MAX,
                    has_bump ? optional_normal_slot(mesh.bump_texture + "#") : UINT32_MAX,
                    mesh.terrain ? optional_slot(mesh.visibility_external_normal) : optional_normal_slot(mesh.visibility_external_normal) };
                const uint32_t parallax_slot = optional_slot(mesh.parallax_texture);
                const std::array<uint32_t, 3> detail_slots{ mesh.single_detail ?
                        texture_slot(mesh.visibility_detail_texture, false, false, mesh.visibility_clamp) :
                        UINT32_MAX,
                    optional_normal_slot(mesh.visibility_detail_bump),
                    mesh.visibility_detail_bump.empty() ? UINT32_MAX : optional_normal_slot(mesh.visibility_detail_bump + "#") };
                uint32_t cube_slot = UINT32_MAX;
                if (cube_shader)
                {
                    const auto [slot, inserted] = cube_slots.try_emplace(mesh.visibility_cubemap, static_cast<uint32_t>(prepared.m_visibility_cubemaps.size()));
                    if (inserted)
                        prepared.m_visibility_cubemaps.push_back(mesh.visibility_cubemap);
                    cube_slot = slot->second;
                }
                mesh.visibility_rasterizable = append_entries(mesh, mesh.visibility_first, mesh.first_index, mesh.visibility_count, base_slot, lightmap_slot,
                    pbr_slots, normal_slots, parallax_slot, detail_slots, cube_slot);
            }
            entry_bytes = VkDeviceSize(entries.size()) * sizeof(visibility::DrawEntry);
            auto& ranges = prepared.m_visibility_draw_ranges;
            ranges.erase(std::remove_if(ranges.begin(), ranges.end(),
                             [](const VisibilityDrawRange& range)
                             {
                                 return range.draw_count == 0;
                             }),
                ranges.end());
            if (!ranges.empty() && !upload_geometry(entries.data(), entry_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, prepared.m_visibility_draw_entries))
            {
                Msg("! [renderer-vulkan] visibility draw table unavailable: %s", error.c_str());
                prepared.m_visibility_draw_ranges.clear();
                prepared.m_visibility_draw_entries.destroy();
                error.clear();
            }
            if (prepared.m_visibility_draw_ranges.empty())
            {
                prepared.m_visibility_textures.clear();
                prepared.m_visibility_cubemaps.clear();
            }
            else if (!prepared.m_visibility_matrix_ranges.empty())
            {
                prepared.m_visibility_dynamic_entries = std::move(entries);
                for (auto& frame_entries : prepared.m_visibility_frame_entries)
                    if (!frame_entries.initialize(device, entry_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, memory, upload.buffer, error) ||
                        !frame_entries.write(0, prepared.m_visibility_dynamic_entries.data(), static_cast<size_t>(entry_bytes), error))
                    {
                        Msg("! [renderer-vulkan] animated visibility materials unavailable: %s", error.c_str());
                        prepared.m_visibility_draw_ranges.clear();
                        prepared.m_visibility_textures.clear();
                        prepared.m_visibility_cubemaps.clear();
                        prepared.m_visibility_dynamic_entries.clear();
                        prepared.m_visibility_matrix_ranges.clear();
                        for (auto& allocated : prepared.m_visibility_frame_entries)
                            allocated.destroy();
                        prepared.m_visibility_draw_entries.destroy();
                        error.clear();
                        break;
                    }
            }
        }
    }
    const auto shadow_meshes = pass.supports_multi_draw_indirect() ? std::count_if(prepared.m_visuals.begin(), prepared.m_visuals.end(),
                                                                         [](const LevelVisual& visual)
                                                                         {
                                                                             return visual.mesh >= 0;
                                                                         }) :
                                                                     0;
    if (shadow_meshes)
    {
        // Each traversal visits a mesh visual at most once. Keep disjoint
        // ranges: the sun draws may still be pending when we record rain.
        const VkDeviceSize bytes = 2 * VkDeviceSize(shadow_meshes) * sizeof(VkDrawIndexedIndirectCommand);
        xr_string issue;
        bool ready = true;
        for (auto& commands : prepared.m_shadow_commands)
            if (!commands.initialize(device, bytes, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, memory, upload.buffer, issue, true))
            {
                ready = false;
                break;
            }
        if (ready)
            prepared.m_shadow_groups.resize(prepared.m_geometry_batches.size() * 2);
        else
        {
            for (auto& commands : prepared.m_shadow_commands)
                commands.destroy();
            Msg("! [renderer-vulkan] shadow indirect buffers unavailable: %s", issue.c_str());
        }
    }
    size_t geometry_buffers = 0;
    uint64_t compact_index_bytes = 0, full_index_bytes = 0;
    for (const auto& batch : prepared.m_geometry_batches)
    {
        geometry_buffers += 1 + bool(batch.indices.handle()) + bool(batch.compact_indices.handle());
        compact_index_bytes += batch.compact_indices.size();
        full_index_bytes += batch.indices.size();
    }
    Msg("[renderer-vulkan] level.geometry batches=%zu vk-buffers=%zu materials=%zu (regular/fast meshes=%zu) "
        "uint16-index-bytes=%llu uint32-index-bytes=%llu",
        prepared.m_geometry_batches.size(), geometry_buffers, material_cache.size(), uploaded_models, static_cast<unsigned long long>(compact_index_bytes),
        static_cast<unsigned long long>(full_index_bytes));
    Msg("[renderer-vulkan] level.material.legacy-maps materials=%zu", legacy_surface_materials);
    Msg("[renderer-vulkan] level.geometry uploaded=%zu elapsed-ms=%lld pending=%zu cpu-released=%zu", uploaded_models,
        static_cast<long long>(std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - upload_start).count()),
        prepared.m_pending.size(), released_cpu_bytes);
    Msg("[renderer-vulkan] level.geometry preparation material-ms=%.1f pipeline-ms=%.1f",
        std::chrono::duration<double, std::milli>(material_time - pipeline_time).count(), std::chrono::duration<double, std::milli>(pipeline_time).count());
    prepared.m_details = std::move(details);
    prepared.m_detail_meshes.reserve(prepared.m_details.prototypes.size());
    for (const DetailPrototype& prototype : prepared.m_details.prototypes)
    {
        if (prepared.m_pending.size() >= 128 && !wait_for_buffer_uploads(device, pool, upload, prepared.m_pending))
        {
            error = "Vulkan level detail upload batch did not complete";
            return false;
        }
        prepared.m_detail_meshes.emplace_back();
        Mesh& mesh = prepared.m_detail_meshes.back();
        for (const auto& vertex : prototype.vertices)
        {
            mesh.detail_radius = std::max(mesh.detail_radius, std::hypot(vertex.position[0], vertex.position[1], vertex.position[2]));
            mesh.detail_wind_extent = std::max(mesh.detail_wind_extent, std::abs(vertex.position[1] * vertex.lightmap_uv[0]));
        }
        MaterialDefinition detail_definition;
        if (!textures.surface_mode(prototype.shader, prototype.texture, mesh.mode, error, &mesh.alpha_ref, nullptr, false, false, true, false, nullptr, nullptr,
                &detail_definition))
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
        const bool surface_roles = metadata.bump_mode >= 2 ||
            metadata.normal ||
            !metadata.external_normal_texture.empty() ||
            metadata.material != 1 ||
            metadata.material_weight != 0.f ||
            (!metadata.pbr_texture.empty() ||
                !metadata.metallic_texture.empty() ||
                !metadata.roughness_texture.empty() ||
                !metadata.ao_texture.empty() ||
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
        auto& node = mesh.pass_graph.passes[0];
        bool material_ready = false;
        if (surface_roles)
        {
            std::array<xr_string, SURFACE_MATERIAL_TEXTURE_COUNT> names;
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
            uint32_t surface_map_flags = metadata.external_normal_texture.empty() ? 0u : SURFACE_MAP_EXTERNAL_NORMAL;
            if (!metadata.parallax_texture.empty())
            {
                names[36] = metadata.parallax_texture;
                surface_map_flags |= SURFACE_MAP_PARALLAX;
            }
            {
                if (!metadata.pbr_texture.empty())
                {
                    names[19] = metadata.pbr_texture;
                    surface_map_flags |= SURFACE_MAP_PACKED_PBR;
                }
                if (!metadata.metallic_texture.empty())
                {
                    names[16] = metadata.metallic_texture;
                    surface_map_flags |= SURFACE_MAP_METALLIC;
                }
                if (!metadata.roughness_texture.empty())
                {
                    names[17] = metadata.roughness_texture;
                    surface_map_flags |= SURFACE_MAP_ROUGHNESS;
                }
                if (!metadata.ao_texture.empty())
                {
                    names[18] = metadata.ao_texture;
                    surface_map_flags |= SURFACE_MAP_AO;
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
            material_ready = textures.detail_material(prototype.texture, prototype.texture, metadata.texture, pass, mesh.material, error);
        else
            material_ready = textures.material(prototype.texture, pass, mesh.material, error);
        if (!pass.request_game_pipeline(node.vertex, node.fragment, mesh.mode, false, false, error, node.shader_defines, &node.shader_variant_hash) ||
            !material_ready ||
            !upload_geometry(prototype.vertices.data(), prototype.vertices.size() * sizeof(LevelVertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, mesh.vertices) ||
            !upload_geometry(prototype.indices.data(), prototype.indices.size() * sizeof(uint32_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT, mesh.indices))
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
    m_device = prepared.m_device;
    m_profile = prepared.m_profile;
    m_memory = prepared.m_memory;
    m_pool = prepared.m_pool;
    m_upload = prepared.m_upload;
    m_textures = prepared.m_textures;
    m_pass = prepared.m_pass;
    m_pending = std::move(prepared.m_pending);
    m_geometry_batches = std::move(prepared.m_geometry_batches);
    m_shadow_commands = std::move(prepared.m_shadow_commands);
    m_shadow_groups = std::move(prepared.m_shadow_groups);
    m_visibility_draw_entries = std::move(prepared.m_visibility_draw_entries);
    m_visibility_matrix_ranges = std::move(prepared.m_visibility_matrix_ranges);
    m_visibility_dynamic_entries = std::move(prepared.m_visibility_dynamic_entries);
    for (size_t frame = 0; frame < m_visibility_frame_entries.size(); ++frame)
        m_visibility_frame_entries[frame] = std::move(prepared.m_visibility_frame_entries[frame]);
    m_visibility_draw_ranges = std::move(prepared.m_visibility_draw_ranges);
    m_visibility_textures = std::move(prepared.m_visibility_textures);
    m_visibility_cubemaps = std::move(prepared.m_visibility_cubemaps);
    m_cluster_visibility = std::move(prepared.m_cluster_visibility);
    m_ray_batches = std::move(prepared.m_ray_batches);
    m_ray_texture_matrices = std::move(prepared.m_ray_texture_matrices);
    m_ray_texture_names = std::move(prepared.m_ray_texture_names);
    m_ray_diffuse_texture_names = std::move(prepared.m_ray_diffuse_texture_names);
    m_ray_diffuse_texture_linear = std::move(prepared.m_ray_diffuse_texture_linear);
    m_meshes = std::move(prepared.m_meshes);
    m_water_surface = std::move(prepared.m_water_surface);
    m_has_water = prepared.m_has_water;
    m_details = std::move(prepared.m_details);
    m_detail_meshes = std::move(prepared.m_detail_meshes);
    m_visuals = std::move(prepared.m_visuals);
    m_cull_bounds = level_hierarchy_bounds(m_visuals);
    // Mesh and fast-path sizes are fixed once this level's geometry is published.
    const auto mesh_bytes = [](const Mesh& mesh)
    {
        uint64_t bytes = mesh.vertex_bytes + mesh.index_bytes;
        if (mesh.fast)
            bytes += mesh.fast->vertex_bytes + mesh.fast->index_bytes;
        return bytes;
    };
    xr_vector<float> wind_extents;
    wind_extents.reserve(m_meshes.size());
    for (const auto& mesh : m_meshes)
    {
        m_mesh_geometry_bytes += mesh_bytes(mesh);
        wind_extents.push_back(mesh.tree_wind_extent);
    }
    for (const auto& mesh : m_detail_meshes)
        m_mesh_geometry_bytes += mesh_bytes(mesh);
    m_cull_wind_extents = level_hierarchy_wind_extents(m_visuals, wind_extents);
    m_visual_phases.assign(m_visuals.size(), 0);
    m_visual_priorities.assign(m_visuals.size(), 0);
    xr_vector<uint8_t> phase_state(m_visuals.size(), 0);
    const auto phases = [&](const auto& self, size_t index) -> uint8_t
    {
        if (index >= m_visuals.size())
            return 3 | TreeVelocityPhase | LodVelocityPhase | IncompleteOccluderMask;
        if (phase_state[index] == 2)
            return m_visual_phases[index];
        if (phase_state[index] == 1)
            return 3 | TreeVelocityPhase | LodVelocityPhase | IncompleteOccluderMask;
        phase_state[index] = 1;
        const LevelVisual& visual = m_visuals[index];
        uint8_t mask = visual.type == 6 ? LodVelocityPhase : 0;
        if (visual.mesh >= 0 && size_t(visual.mesh) < m_meshes.size())
        {
            const Mesh& mesh = m_meshes[visual.mesh];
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
                m_visual_priorities[index] |= uint8_t(1u << mesh.priority);
        }
        else if (visual.mesh >= 0)
            mask |= TreeVelocityPhase | IncompleteOccluderMask;
        for (int32_t facet : visual.lod_facets)
            if (facet >= 0 && size_t(facet) < m_meshes.size())
            {
                const Mesh& mesh = m_meshes[facet];
                mask |= mesh.mode == SurfaceMode::Transparent ? 2 : 1;
                if (mesh.secondary_opaque)
                    mask |= 4;
                else if (mesh.mode == SurfaceMode::Transparent)
                    m_visual_priorities[index] |= uint8_t(1u << mesh.priority);
            }
        for (uint32_t child : visual.children)
        {
            mask |= self(self, child);
            if (child < m_visual_priorities.size())
                m_visual_priorities[index] |= m_visual_priorities[child];
        }
        phase_state[index] = 2;
        return m_visual_phases[index] = mask;
    };
    for (size_t index = 0; index < m_visuals.size(); ++index)
        phases(phases, index);
    m_roots = std::move(prepared.m_roots);
    m_sectors = std::move(prepared.m_sectors);
    m_portals = std::move(prepared.m_portals);
    m_visual_objects.reserve(m_visuals.size());
    for (size_t index = 0; index < m_visuals.size(); ++index)
    {
        m_visual_objects.emplace_back(xr_make_unique<VulkanVisual>(*this, static_cast<uint32_t>(index), m_visuals[index]));
        m_visual_indices.emplace(m_visual_objects.back().get(), static_cast<uint32_t>(index));
    }
    prepared.m_device = VK_NULL_HANDLE;
    prepared.m_textures = nullptr;
    prepared.m_pass = nullptr;
    prepared.m_pool = VK_NULL_HANDLE;
    Msg("[renderer-vulkan] level geometry buffers ready models=%zu details=%zu pending-uploads=%zu bytes=%llu", m_meshes.size(), m_detail_meshes.size(),
        m_pending.size(), static_cast<unsigned long long>(geometry_bytes()));
    error.clear();
    return true;
}

bool GpuLevel::record(const FrameRecordingContext& frame, const DeferredPass& pass, const float (&mvp)[16]) const
{
    for (GeometryPhase phase : { GeometryPhase::OpaqueAndAlphaTest, GeometryPhase::Transparent })
        if (!record(frame, pass, mvp, phase))
            return false;
    return true;
}

bool GpuLevel::record_cluster_visibility(const FrameRecordingContext& frame, const float (&camera_mvp)[16], const float (&sun_mvp)[16], xr_string& error,
    const float* previous_mvp, VkImage previous_hiz_image, VkImageView previous_hiz, VkSampler hiz_sampler, const FrameImageSharing* previous_hiz_sharing,
    uint32_t previous_hiz_levels, bool hiz_valid) const
{
    if (!m_cluster_visibility.ready())
    {
        error.clear();
        return true;
    }
    const bool report = vulkan_detailed_diagnostics();
    const bool tune = m_cluster_visibility.has_packets();
    if (report || tune)
    {
        uint32_t serial{};
        for (const auto& stats : m_cluster_visibility.consume_camera_sample(frame.frame_index, serial, report, tune))
            Msg("[renderer-vulkan] clusters frame=%u material=%u selected=%u commands=%u empty=%.2f%%", serial, stats.material, stats.selected, stats.total,
                stats.empty_percent());
    }
    const bool recorded = m_cluster_visibility.record(frame, camera_mvp, sun_mvp, error, previous_mvp, previous_hiz_image, previous_hiz, hiz_sampler,
        previous_hiz_sharing, previous_hiz_levels, hiz_valid);
    if (recorded && (m_cluster_visibility.needs_policy_sample() || (tune && Device.dwFrame % 300u == 0) || (report && vulkan_diagnostic_sample(Device.dwFrame))))
        m_cluster_visibility.sample_camera_commands(frame, Device.dwFrame);
    return recorded;
}

bool GpuLevel::record_cluster_shadow_visibility(const FrameRecordingContext& frame, const float (&shadow_mvp)[16], xr_string& error) const
{
    if (!m_cluster_visibility.ready())
    {
        error.clear();
        return true;
    }
    return m_cluster_visibility.record_shadow_view(frame, shadow_mvp, error);
}

bool GpuLevel::record(const FrameRecordingContext& frame, const DeferredPass& pass, const float (&mvp)[16], GeometryPhase phase) const
{
    const LevelSphereFrustum frustum(mvp);
    for (uint32_t root : m_roots)
        if (!record_visual(root, frame, pass, mvp, phase, 1.f, &frustum, false, -1, nullptr))
            return false;
    if (phase == GeometryPhase::OpaqueAndAlphaTest && !record_details(frame, pass, mvp))
        return false;
    return true;
}

xr_shared_ptr<const VsmCasterScene> GpuLevel::vsm_caster_scene() const
{
    if (m_vsm_caster_scene)
        return m_vsm_caster_scene;
    auto scene = std::allocate_shared<VsmCasterScene>(xr_allocator<VsmCasterScene>{});
    scene->roots = m_roots;
    scene->nodes.reserve(m_visuals.size());
    for (size_t index = 0; index < m_visuals.size(); ++index)
    {
        const auto& visual = m_visuals[index];
        auto& node = scene->nodes.emplace_back();
        node.bounded = index < m_cull_bounds.size();
        if (node.bounded)
        {
            node.sphere = m_cull_bounds[index];
            node.wind_extent = m_cull_wind_extents[index];
        }
        node.static_caster = visual.mesh >= 0 && (size_t(visual.mesh) >= m_meshes.size() || !m_meshes[visual.mesh].tree);
        node.first_child = static_cast<uint32_t>(scene->children.size());
        node.child_count = static_cast<uint32_t>(visual.children.size());
        scene->children.insert(scene->children.end(), visual.children.begin(), visual.children.end());
    }
    m_vsm_caster_scene = std::move(scene);
    return m_vsm_caster_scene;
}

bool GpuLevel::record_sun_shadow(const FrameRecordingContext& frame, const DeferredPass& pass, const float (&sun_mvp)[16], bool include_static,
    bool include_trees, bool use_cluster_visibility, const SunShadowReceivers* receivers, const xr_vector<uint32_t>* prepared_casters) const
{
    auto command_batch = pass.geometry_batch();
    const auto lod_view = shadow_lod_view(frame);
    const float shadow_scale = orthographic_shadow_scale(sun_mvp, frame.extent.width, frame.extent.height);
    const bool rain = pass.is_rain_shadow_pass(frame.render_pass);
    const bool batch_static = receivers &&
        !prepared_casters &&
        (rain || pass.is_sun_shadow_pass(frame.render_pass)) &&
        frame.frame_index < m_shadow_commands.size() &&
        !m_shadow_groups.empty();
    if (batch_static)
        for (auto& group : m_shadow_groups)
        {
            group.commands.clear();
            group.triangles = 0;
        }
    const auto draw_mesh = [&](uint32_t index) -> bool
    {
        if (index >= m_visuals.size())
            return false;
        const auto& visual = m_visuals[index];
        if (visual.mesh >= 0)
        {
            if (size_t(visual.mesh) >= m_meshes.size())
                return false;
            const Mesh& base = m_meshes[visual.mesh];
            if ((base.tree && include_trees) || (!base.tree && include_static))
            {
                // Alpha-tested casters need original UVs; displaced meshes need
                // their tessellated silhouette. Only opaque flat proxies qualify.
                const Mesh& mesh = base.fast && use_fast_depth_proxy(base.mode, base.tessellation, base.tree_wave) ? *base.fast : base;
                const float dx = visual.bounds[6] - lod_view.origin[0];
                const float dy = visual.bounds[7] - lod_view.origin[1];
                const float dz = visual.bounds[8] - lod_view.origin[2];
                const float lod =
                    shadow_scale > 0.f ? sun_caster_lod(visual.bounds[9], shadow_scale) : lod_for_distance(visual.bounds[9], dx * dx + dy * dy + dz * dz);
                const SlideWindow window = select_slide_window(mesh.windows, lod, mesh.index_count);
                bool indirect_rendered = false;
                if (mesh.visibility_count && m_cluster_visibility.ready() && (pass.is_sun_shadow_pass(frame.render_pass) || use_cluster_visibility))
                {
                    const VkBuffer commands = m_cluster_visibility.command_buffer(frame.frame_index);
                    if (!commands ||
                        !pass.record_sun_shadow(frame, mesh.vertex_buffer(), mesh.index_buffer(), 0, sun_mvp, mesh.material,
                            mesh.mode == SurfaceMode::AlphaTest, 0, float(mesh.alpha_ref) / 255.f, mesh.first_vertex, VK_NULL_HANDLE, false, &mesh.matrices,
                            commands, m_cluster_visibility.command_offset(frame.shadow_command_view, mesh.visibility_first), mesh.visibility_count))
                        return false;
                    indirect_rendered = true;
                }
                if (mesh.mode != SurfaceMode::Transparent && window.index_count && !indirect_rendered)
                {
                    SlideWindow shadow_window = window;
                    if (receivers && !mesh.sun_shadow_bounds.empty())
                    {
                        const float wind = base.tree_wave ? pass.tree_wind_amplitude() : 0.f;
                        shadow_window = trim_sun_shadow_indices(window, mesh.sun_shadow_bounds,
                            [&](const LevelCullBox& box)
                            {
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
                    if (shadow_window.index_count &&
                        batch_static &&
                        mesh.mode == SurfaceMode::Opaque &&
                        !base.tree_wave &&
                        mesh.geometry_batch < m_geometry_batches.size())
                    {
                        const size_t key = size_t(mesh.geometry_batch) * 2 + (mesh.index_type == VK_INDEX_TYPE_UINT16);
                        auto& group = m_shadow_groups[key];
                        group.commands.push_back({ shadow_window.index_count, 1, first_index, int32_t(mesh.first_vertex), 0 });
                        group.triangles += shadow_window.index_count / 3;
                    }
                    else if (shadow_window.index_count &&
                        !pass.record_sun_shadow(frame, mesh.vertex_buffer(), mesh.index_buffer(), shadow_window.index_count, sun_mvp, mesh.material,
                            mesh.mode == SurfaceMode::AlphaTest, first_index, float(mesh.alpha_ref) / 255.f, mesh.first_vertex, VK_NULL_HANDLE, base.tree_wave,
                            &mesh.matrices))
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
        xr_vector<uint8_t> visited(m_visuals.size(), 0);
        const auto opening = frame.geometry_clip_bounds();
        const LevelSphereFrustum frustum(sun_mvp, opening ? &*opening : nullptr);
        const auto visit = [&](const auto& self, uint32_t index) -> bool
        {
            if (index >= m_visuals.size())
                return false;
            if (visited[index])
                return true;
            visited[index] = 1;
            const LevelVisual& visual = m_visuals[index];
            if (index < m_cull_bounds.size())
            {
                const auto& sphere = m_cull_bounds[index];
                const float radius = wind_expanded_radius(sphere[3], m_cull_wind_extents[index], pass.tree_wind_amplitude());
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
        for (uint32_t root : m_roots)
            if (!visit(visit, root))
                return false;
    }
    if (batch_static)
    {
        auto& indirect = m_shadow_commands[frame.frame_index];
        const VkDeviceSize pass_bytes = indirect.size() / 2;
        VkDeviceSize offset = rain ? pass_bytes : 0;
        const VkDeviceSize end = offset + pass_bytes;
        for (size_t key = 0; key < m_shadow_groups.size(); ++key)
        {
            const auto& group = m_shadow_groups[key];
            if (group.commands.empty())
                continue;
            const auto& buffers = m_geometry_batches[key / 2];
            const IndexBufferBinding indices =
                key % 2 ? IndexBufferBinding{ buffers.compact_indices.handle(), VK_INDEX_TYPE_UINT16 } : IndexBufferBinding{ buffers.indices.handle() };
            const auto vertices = buffers.vertices.handle();
            if (group.commands.size() == 1)
            {
                const auto& command = group.commands.front();
                if (!pass.record_sun_shadow(frame, vertices, indices, command.indexCount, sun_mvp, VK_NULL_HANDLE, false, command.firstIndex, 0.f,
                        command.vertexOffset))
                    return false;
            }
            else
            {
                const VkDeviceSize bytes = group.commands.size() * sizeof(VkDrawIndexedIndirectCommand);
                xr_string error;
                if (bytes > end - offset || !indirect.write(offset, group.commands.data(), static_cast<size_t>(bytes), error))
                {
                    Msg("! [renderer-vulkan] shadow indirect upload failed: %s", error.c_str());
                    return false;
                }
                if (!pass.record_sun_shadow(frame, vertices, indices, 0, sun_mvp, VK_NULL_HANDLE, false, 0, 0.f, 0, VK_NULL_HANDLE, false, nullptr,
                        indirect.handle(), offset, static_cast<uint32_t>(group.commands.size()), group.triangles))
                    return false;
                offset += bytes;
            }
        }
        if (rain && vulkan_diagnostic_sample(Device.dwFrame))
            Msg("[renderer-vulkan] rain.shadow indirect-draws=%llu",
                static_cast<unsigned long long>((offset - pass_bytes) / sizeof(VkDrawIndexedIndirectCommand)));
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

template <class Accept, class Height, class Emit>
static void generate_detail_slot(const DetailAssets& details, size_t index, unsigned grid_size, float sample_spacing, float density, Accept accept,
    Height height, Emit emit)
{
    const auto& cell = details.cells[index];
    const float slot_x = float(int(index % details.width) - details.offset_x) * DETAIL_SLOT_SIZE;
    const float slot_z = float(int(index / details.width) - details.offset_z) * DETAIL_SLOT_SIZE;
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
                if (cell.ids[n] == DETAIL_EMPTY_ID)
                    continue;
                const auto& p = cell.palette[n];
                weights[n] = (p[0] * (1 - u) + p[1] * u) * (1 - v) + (p[2] * (1 - u) + p[3] * u) * v;
                sum += weights[n];
            }
            if (sum <= 0.f || float(seed & 255u) / 255.f > density * std::min(1.f, sum / 15.f))
                continue;
            float choice = float((seed >> 8) & 65535u) / 65536.f * sum;
            unsigned model = 0;
            for (; model < 3 && choice >= weights[model]; ++model)
                choice -= weights[model];
            if (!accept(cell.ids[model]))
                continue;
            const float jx = float((seed >> 16) & 15u) / 16.f - .5f;
            const float jz = float((seed >> 20) & 15u) / 16.f - .5f;
            const float x = slot_x + (float(rx) + .5f + jx * .5f) * sample_spacing;
            const float z = slot_z + (float(rz) + .5f + jz * .5f) * sample_spacing;
            const float ground = height(x, z);
            if (ground < cell.ground)
                continue;
            const DetailPrototype& prototype = details.prototypes[cell.ids[model]];
            const auto range = prototype.placement_scale_range();
            const float t = float((seed >> 24) & 255u) / 255.f;
            emit(cell.ids[model], cell.baked_hemisphere, x, ground, z, float(seed & 65535u) * (6.2831853f / 65536.f), range[0] + t * (range[1] - range[0]));
        }
}

void GpuLevel::collect_detail_shadow_cells(float distance, float wind, const SunShadowReceivers* receivers, const xr_vector<LocalLightUniform>* lights,
    xr_vector<DetailCasterCell>& indices) const
{
    indices.clear();
    auto range = m_detail_generation_camera;
    range[3] = std::min(range[3], distance);
    if (!(range[3] > 0.f) || m_details.cells.empty())
        return;
    if (m_detail_interaction && !m_detail_interaction_failed)
        wind += 1.25f;
    std::array<float, DETAIL_EMPTY_ID> reach{};
    for (size_t i = 0; i < std::min(reach.size(), m_detail_meshes.size()); ++i)
    {
        const auto& mesh = m_detail_meshes[i];
        reach[i] = detail_wind_radius(mesh.detail_radius, mesh.detail_wind_extent, wind) * m_details.prototypes[i].placement_scale_range()[1];
    }

    struct Face
    {
        uint32_t index;
        std::array<float, 4> sphere;
        LevelSphereFrustum frustum;
    };

    xr_vector<Face> faces;
    if (lights)
    {
        for (const auto& light : *lights)
        {
            if (light.shadow_params[2] <= .5f)
                continue;
            const auto first = uint32_t(light.shadow_params[0]);
            if (first >= DETAIL_SUN || first % LOCAL_SHADOW_FACES)
                continue;
            const auto& p = light.position_range;
            const uint32_t count = light.color_type[3] >= .5f ? 1 : LOCAL_SHADOW_FACES;
            for (uint32_t i = 0; i < count; ++i)
                faces.push_back({
                    first + i, { p[0], p[1], p[2], p[3] },
                       LevelSphereFrustum(light.shadow_matrices[i])
                });
        }
    }
    if (!receivers && faces.empty())
        return;
    // Both placement paths register resident slots before any camera frustum culling.
    for (const auto& entry : m_detail_cache)
    {
        const auto index = entry.first;
        const auto& cell = m_details.cells[index];
        float radius = 0.f;
        for (auto id : cell.ids)
            if (id < reach.size())
                radius = std::max(radius, reach[id]);
        if (!(radius > 0.f))
            continue;
        const auto bounds = DetailShadowCell::bounds(int(index % m_details.width) - m_details.offset_x, int(index / m_details.width) - m_details.offset_z,
            cell.ground, cell.height, radius);
        if (!bounds.casts_into(range, faces.empty() ? receivers : nullptr))
            continue;
        DetailCasterCell candidate{ index, {} };
        if (receivers && (faces.empty() || receivers->visible_box(bounds.center, bounds.extent)))
            candidate.faces.set(DETAIL_SUN);
        for (const auto& face : faces)
            if (bounds.casts_into_face(face.sphere, face.frustum))
                candidate.faces.set(face.index);
        if (candidate.faces.any())
            indices.push_back(candidate);
    }
    std::sort(indices.begin(), indices.end(),
        [](const auto& a, const auto& b)
        {
            return a.index < b.index;
        });
}

bool GpuLevel::prepare_detail_shadows(const FrameRecordingContext& frame, float wind, const SunShadowReceivers* receivers,
    const xr_vector<LocalLightUniform>* lights, xr_string& error) const
{
    auto& batch = m_detail_shadow_batches[frame.frame_index];
    batch.count = 0;
    for (auto& ranges : batch.ranges)
        ranges.clear();
    if (g_detail_shadow_radius <= 0)
        return true;
    xr_vector<DetailCasterCell> cells;
    collect_detail_shadow_cells(float(g_detail_shadow_radius), wind, receivers, lights, cells);
    if (cells.empty())
        return true;

    const auto& camera = m_detail_generation_camera;
    const float radius = std::min(camera[3], float(g_detail_shadow_radius));
    std::bitset<DETAIL_SUN + 1> active;
    for (const auto& cell : cells)
        active |= cell.faces;
    xr_array<uint32_t, DETAIL_SUN + 1> active_faces;
    size_t active_count = 0;
    for (uint32_t face = 0; face <= DETAIL_SUN; ++face)
        if (active.test(face))
            active_faces[active_count++] = face;

    struct Span
    {
        size_t cell;
        uint32_t count;
    };

    xr_vector<xr_vector<Span>> spans(m_detail_meshes.size());
    xr_vector<xr_vector<DetailInstance>> groups(m_detail_meshes.size());
    for (size_t n = 0; n < cells.size(); ++n)
    {
        const size_t index = cells[n].index;
        const float dx = float(int(index % m_details.width) - m_details.offset_x) * DETAIL_SLOT_SIZE + DETAIL_SLOT_SIZE_2 - camera[0];
        const float dz = float(int(index / m_details.width) - m_details.offset_z) * DETAIL_SLOT_SIZE + DETAIL_SLOT_SIZE_2 - camera[2];
        const auto lod = detail_shadow_lod(dx * dx + dz * dz, camera[3], radius);
        if (lod.coverage <= 0.f)
            continue;
        const auto append = [&](const DetailPlacement& p)
        {
            auto& runs = spans[p.model];
            if (runs.empty() || runs.back().cell != n)
                runs.push_back({ n, 0 });
            ++runs.back().count;
            // The depth-only stream uses the unused hemisphere channel for coverage.
            groups[p.model].push_back(detail_instance(p.x, p.y, p.z, p.yaw, p.scale * lod.scale, lod.coverage));
        };
        for (const auto& p : m_detail_cache.at(index))
            append(p);
        if (!m_detail_cache_gpu_only)
            continue;
        // The camera dispatch deliberately removes offscreen slots. Recreate
        // opaque placements once from the same resident ground triangles.
        const auto ground = m_detail_ground_cache.find(index);
        if (ground == m_detail_ground_cache.end() || ground->second.empty())
            continue;
        auto [it, inserted] = m_detail_shadow_cache.try_emplace(index);
        if (inserted)
        {
            const auto& params = m_detail_generation_params;
            const auto& cell = m_details.cells[index];
            generate_detail_slot(
                m_details, index, params.grid_size, params.sample_spacing, params.density,
                [&](uint8_t model)
                {
                    return model < m_detail_meshes.size() && m_detail_meshes[model].mode != SurfaceMode::Transparent;
                },
                [&](float x, float z)
                {
                    float best = cell.ground - 5.f;
                    for (const auto& t : ground->second)
                    {
                        const float ax = t.b[0] - t.a[0], az = t.b[2] - t.a[2];
                        const float bx = t.c[0] - t.a[0], bz = t.c[2] - t.a[2];
                        const float det = az * bx - ax * bz;
                        if (det < 1e-6f)
                            continue;
                        const float u = (z - t.a[2]) * bx - (x - t.a[0]) * bz;
                        const float v = (x - t.a[0]) * az - (z - t.a[2]) * ax;
                        if (std::min(u, v) < 0.f || u + v > det)
                            continue;
                        const float y = t.a[1] + (u / det) * (t.b[1] - t.a[1]) + (v / det) * (t.c[1] - t.a[1]);
                        if (y >= cell.ground && y <= cell.ground + cell.height + .1f)
                            best = std::max(best, y);
                    }
                    return best;
                },
                [&](uint8_t model, uint8_t hemi, float x, float y, float z, float yaw, float scale)
                {
                    it->second.push_back({ model, hemi, x, y, z, yaw, scale });
                });
        }
        for (const auto& p : it->second)
            append(p);
    }
    xr_vector<DetailInstance> instances;
    for (uint32_t i = 0; i < groups.size(); ++i)
    {
        const auto& group = groups[i];
        if (group.empty())
            continue;
        // Upload each instance once. Merge adjacent slots independently for each light face.
        uint32_t first = uint32_t(instances.size());
        for (const auto& span : spans[i])
        {
            const auto& mask = cells[span.cell].faces;
            for (size_t j = 0; j < active_count; ++j)
            {
                const uint32_t face = active_faces[j];
                if (!mask.test(face))
                    continue;
                auto& ranges = batch.ranges[face];
                if (!ranges.empty() && ranges.back().model == i && ranges.back().first + ranges.back().count == first)
                    ranges.back().count += span.count;
                else
                    ranges.push_back({ i, first, span.count });
            }
            first += span.count;
        }
        instances.insert(instances.end(), group.begin(), group.end());
    }
    if (instances.empty())
        return true;
    auto& buffer = batch.instances;
    const auto bytes = instances.size() * sizeof(DetailInstance);
    if ((buffer.size() < bytes &&
            !buffer.initialize(m_device, std::max<VkDeviceSize>(bytes, buffer.size() * 2), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, m_memory, m_upload.buffer, error)) ||
        !buffer.write(0, instances.data(), bytes, error))
        return false;
    batch.count = uint32_t(instances.size());
    return true;
}

bool GpuLevel::has_detail_shadow_face(uint32_t frame, uint32_t face) const
{
    const auto& batch = m_detail_shadow_batches[frame];
    return batch.count && face < DETAIL_SUN && !batch.ranges[face].empty();
}

bool GpuLevel::record_detail_shadows(const FrameRecordingContext& frame, const DeferredPass& pass, const float (&projection)[16], uint32_t face) const
{
    const auto& batch = m_detail_shadow_batches[frame.frame_index];
    if (!batch.count)
        return true;
    for (const auto& range : batch.ranges[face])
    {
        const auto& mesh = m_detail_meshes[range.model];
        const float cutoff = float(std::max(mesh.alpha_ref, 1)) / 255.f;
        if (!pass.record_sun_shadow(frame, mesh.vertex_buffer(), mesh.index_buffer(), mesh.index_count, projection, mesh.material, true, 0, cutoff, 0, {},
                false, &mesh.matrices, {}, 0, 0, 0, batch.instances.handle(), range.count, range.first))
            return false;
    }
    return true;
}

void GpuLevel::prepare_details(const Fvector& camera, float max_distance)
{
    m_visible_details.clear();
    m_detail_generation_camera = {};
    m_detail_generation_params = {};
    m_detail_ground_cell_count = 0;
    if (m_details.cells.empty() || !g_pGameLevel || !std::isfinite(camera.x) || !std::isfinite(camera.y) || !std::isfinite(camera.z))
        return;
    max_distance = std::clamp(max_distance, 0.f, 80.f);
    if (max_distance < 1.f)
        return;
    const float spacing = std::isfinite(g_detail_spacing) ? std::clamp(g_detail_spacing, .25f, 1.f) : .5f;
    const unsigned grid_size = detail_grid_size(spacing);
    const float sample_spacing = DETAIL_SLOT_SIZE / grid_size;
    const float density = sample_spacing * sample_spacing / (spacing * spacing);
    const int cx = static_cast<int>(std::floor(camera.x / DETAIL_SLOT_SIZE)) + m_details.offset_x;
    const int cz = static_cast<int>(std::floor(camera.z / DETAIL_SLOT_SIZE)) + m_details.offset_z;
    const int radius = static_cast<int>(max_distance / DETAIL_SLOT_SIZE) + 1;
    bool gpu_generation = m_detail_generate && m_detail_cell_cull && !m_detail_gpu_generation_failed;
    m_detail_generation_camera = { camera.x, camera.y, camera.z, max_distance };
    if (gpu_generation)
    {
        // Keep resident cells stable until the camera is near the edge of
        // the four-meter streaming apron. The exact view is still culled below.
        constexpr float travel = 3.5f;
        if (!m_detail_streaming_origin ||
            m_detail_streaming_origin->distance_to_xz_sqr(camera) > travel * travel ||
            std::abs(m_detail_streaming_origin->y - camera.y) > travel)
            m_detail_streaming_origin = camera;
    }
    const Fvector& stream = gpu_generation ? *m_detail_streaming_origin : camera;
    const int sx = static_cast<int>(std::floor(stream.x / DETAIL_SLOT_SIZE)) + m_details.offset_x;
    const int sz = static_cast<int>(std::floor(stream.z / DETAIL_SLOT_SIZE)) + m_details.offset_z;
    const int stream_radius = radius + (gpu_generation ? 2 : 0);
    CDB::COLLIDER collider;

    struct NearbyCell
    {
        size_t index;
        float distance_squared;
    };

    xr_vector<size_t> cells;
    xr_vector<NearbyCell> updates;
    const float max_distance_squared = max_distance * max_distance;
    const float inverse_radius_squared = 1.f / max_distance_squared;
    for (int z = std::max(0, sz - stream_radius); z <= std::min(int(m_details.height) - 1, sz + stream_radius); ++z)
    {
        const float dz = float(z - m_details.offset_z) * DETAIL_SLOT_SIZE + DETAIL_SLOT_SIZE_2 - camera.z;
        for (int x = std::max(0, sx - stream_radius); x <= std::min(int(m_details.width) - 1, sx + stream_radius); ++x)
        {
            const float dx = float(x - m_details.offset_x) * DETAIL_SLOT_SIZE + DETAIL_SLOT_SIZE_2 - camera.x;
            const float distance_squared = dx * dx + dz * dz;
            const size_t index = size_t(z) * m_details.width + x;
            const auto& cell = m_details.cells[index];
            const float vertical_distance = std::abs(cell.ground - camera.y);
            const float stream_x = float(x - m_details.offset_x) * DETAIL_SLOT_SIZE + DETAIL_SLOT_SIZE_2 - stream.x;
            const float stream_z = float(z - m_details.offset_z) * DETAIL_SLOT_SIZE + DETAIL_SLOT_SIZE_2 - stream.z;
            if ((gpu_generation ? detail_streaming_cell(stream_x * stream_x + stream_z * stream_z, std::abs(cell.ground - stream.y), cell.height, max_distance) :
                                  (distance_squared <= max_distance_squared && vertical_distance <= max_distance + cell.height)) &&
                std::any_of(cell.ids.begin(), cell.ids.end(),
                    [](uint8_t id)
                    {
                        return id != DETAIL_EMPTY_ID;
                    }))
            {
                cells.push_back(index);
                updates.push_back({ index, distance_squared });
            }
        }
    }
    if (gpu_generation && !cells.empty())
    {
        // Decide before populating the caches so a large view can use CPU
        // placements and a later smaller view can resume GPU generation.
        uint32_t candidates{};
        xr_string capacity_error;
        gpu_generation = m_detail_generate
                             ->candidate_count({ static_cast<uint32_t>(cells.size()), grid_size, sample_spacing, density }, candidates, capacity_error);
    }
    if (!gpu_generation)
    {
        const auto out_of_range = [&](size_t index)
        {
            const float dx = float(int(index % m_details.width) - m_details.offset_x) * DETAIL_SLOT_SIZE + DETAIL_SLOT_SIZE_2 - camera.x;
            const float dz = float(int(index / m_details.width) - m_details.offset_z) * DETAIL_SLOT_SIZE + DETAIL_SLOT_SIZE_2 - camera.z;
            const auto& cell = m_details.cells[index];
            return dx * dx + dz * dz > max_distance_squared || std::abs(cell.ground - camera.y) > max_distance + cell.height;
        };
        cells.erase(std::remove_if(cells.begin(), cells.end(), out_of_range), cells.end());
        updates.erase(std::remove_if(updates.begin(), updates.end(),
                          [&](const NearbyCell& cell)
                          {
                              return out_of_range(cell.index);
                          }),
            updates.end());
    }
    if (m_detail_spacing != spacing || m_detail_cache_gpu_only != gpu_generation)
    {
        m_detail_cache.clear();
        m_detail_shadow_cache.clear();
        m_detail_ground_cache.clear();
        m_detail_generation_cells.clear();
        m_detail_generation_triangles.clear();
        ++m_detail_ground_generation;
        m_detail_spacing = spacing;
        m_detail_cache_gpu_only = gpu_generation;
    }
    updates.erase(std::remove_if(updates.begin(), updates.end(),
                      [&](const NearbyCell& cell)
                      {
                          return m_detail_cache.find(cell.index) != m_detail_cache.end();
                      }),
        updates.end());
    std::stable_sort(updates.begin(), updates.end(),
        [](const NearbyCell& a, const NearbyCell& b)
        {
            return a.distance_squared < b.distance_squared;
        });
#if defined(XR_PLATFORM_ANDROID)
    const auto prepare_begin = std::chrono::steady_clock::now();
#endif
    int updated = 0;
    for (const NearbyCell& nearby : updates)
    {
        const size_t index = nearby.index;
        const int x = int(index % m_details.width), z = int(index / m_details.width);
        const DetailCell& cell = m_details.cells[index];
        const float slot_x = float(x - m_details.offset_x) * DETAIL_SLOT_SIZE;
        const float slot_z = float(z - m_details.offset_z) * DETAIL_SLOT_SIZE;
        auto found = m_detail_cache.find(index);
        if (found == m_detail_cache.end())
        {
            if (updated >= g_detail_update_cells)
                continue;
#if defined(XR_PLATFORM_ANDROID)
            if (updated && std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - prepare_begin).count() >= g_detail_prepare_ms)
                break;
#endif
            ++updated;
            xr_vector<DetailPlacement> placements;
            // Query the slot once, then test its triangles for every
            // placement. A ray query per blade causes long frame stalls
            // whenever a new group of cells enters the camera radius.
            Fvector box_center, box_half;
            box_center.set(slot_x + 1.f, cell.ground + cell.height * .5f, slot_z + 1.f);
            box_half.set(1.f, cell.height * .5f + 5.f, 1.f);
            collider.box_query(CDB::OPT_FULL_TEST, g_pGameLevel->ObjectSpace.GetStaticModel(), box_center, box_half);
            const auto* tris = g_pGameLevel->ObjectSpace.GetStaticTris();
            const auto* verts = g_pGameLevel->ObjectSpace.GetStaticVerts();
            if (gpu_generation || (m_detail_interaction && !m_detail_interaction_failed))
            {
                auto& ground = m_detail_ground_cache[index];
                for (const auto& hit : *collider.r_get())
                {
                    const auto& tri = tris[hit.id];
                    const auto* material = GMLib.GetMaterialByIdx(tri.material);
                    if (!material || material->Flags.test(SGameMtl::flPassable))
                        continue;
                    const auto& a = verts[tri.verts[0]];
                    const auto& b = verts[tri.verts[1]];
                    const auto& c = verts[tri.verts[2]];
                    ground.push_back({
                        { a.x, a.y, a.z, 0.f },
                        { b.x, b.y, b.z, 0.f },
                        { c.x, c.y, c.z, 0.f }
                    });
                }
            }
            const bool needs_cpu_placements = !gpu_generation ||
                std::any_of(cell.ids.begin(), cell.ids.end(),
                    [this](uint8_t id)
                    {
                        return id < m_detail_meshes.size() && m_detail_meshes[id].mode == SurfaceMode::Transparent;
                    });
            if (needs_cpu_placements)
            {
                generate_detail_slot(
                    m_details, index, grid_size, sample_spacing, density,
                    [&](uint8_t model)
                    {
                        return model < m_detail_meshes.size() && (!gpu_generation || m_detail_meshes[model].mode == SurfaceMode::Transparent);
                    },
                    [&](float x, float z)
                    {
                        Fvector origin, down;
                        origin.set(x, cell.ground + cell.height + 5.f, z);
                        down.set(0.f, -1.f, 0.f);
                        // Match the GLES decompressor: ignore passable faces
                        // and intersect only triangles belonging to this slot.
                        float ground = cell.ground - 5.f;
                        for (const auto& hit : *collider.r_get())
                        {
                            const auto& triangle = tris[hit.id];
                            const auto* material = GMLib.GetMaterialByIdx(triangle.material);
                            if (!material || material->Flags.test(SGameMtl::flPassable))
                                continue;
                            Fvector points[3]{ verts[triangle.verts[0]], verts[triangle.verts[1]], verts[triangle.verts[2]] };
                            float u, v, range;
                            if (CDB::TestRayTri(origin, down, points, u, v, range, TRUE) && range >= 0.f && range <= cell.height + 10.f)
                            {
                                const float height = origin.y - range;
                                if (height >= cell.ground && height <= cell.ground + cell.height + .1f)
                                    ground = std::max(ground, height);
                            }
                        }
                        return ground;
                    },
                    [&](uint8_t model, uint8_t hemi, float x, float y, float z, float yaw, float scale)
                    {
                        placements.push_back({ model, hemi, x, y, z, yaw, scale });
                    });
            }
            found = m_detail_cache.emplace(index, std::move(placements)).first;
        }
    }
    // Keep draw order independent of generation priority, so camera motion
    // does not invalidate the cached detail vertex buffers by reordering cells.
    for (size_t index : cells)
    {
        const auto found = m_detail_cache.find(index);
        if (found == m_detail_cache.end() || found->second.empty())
            continue;
        // Transparent details also use this path when GPU generation is active.
        const auto& cell = m_details.cells[index];
        if (std::abs(cell.ground - camera.y) > max_distance + cell.height)
            continue;
        const float dx = float(int(index % m_details.width) - m_details.offset_x) * DETAIL_SLOT_SIZE + DETAIL_SLOT_SIZE_2 - camera.x;
        const float dz = float(int(index / m_details.width) - m_details.offset_z) * DETAIL_SLOT_SIZE + DETAIL_SLOT_SIZE_2 - camera.z;
        const float scale = detail_distance_scale((dx * dx + dz * dz) * inverse_radius_squared);
        if (scale <= 0.f)
            continue;
        const auto first = m_visible_details.size();
        m_visible_details.insert(m_visible_details.end(), found->second.begin(), found->second.end());
        if (scale < 1.f)
            for (size_t i = first; i < m_visible_details.size(); ++i)
                m_visible_details[i].scale *= scale;
    }
    if (gpu_generation || (m_detail_interaction && !m_detail_interaction_failed))
    {
        cells.erase(std::remove_if(cells.begin(), cells.end(),
                        [&](size_t index)
                        {
                            const auto ground = m_detail_ground_cache.find(index);
                            return ground == m_detail_ground_cache.end() || ground->second.empty();
                        }),
            cells.end());
        const bool unchanged = std::equal(cells.begin(), cells.end(), m_detail_generation_cells.begin(), m_detail_generation_cells.end(),
            [](size_t index, const DetailGenerateSlot& slot)
            {
                return index == slot.data[0];
            });
        if (!unchanged)
        {
            ++m_detail_ground_generation;
            m_detail_generation_cells.clear();
            m_detail_generation_triangles.clear();
            for (size_t index : cells)
            {
                const auto& cell = m_details.cells[index];
                const auto& ground = m_detail_ground_cache.at(index);
                DetailGenerateSlot slot{};
                slot.bounds[0] = float(int(index % m_details.width) - m_details.offset_x) * DETAIL_SLOT_SIZE;
                slot.bounds[1] = float(int(index / m_details.width) - m_details.offset_z) * DETAIL_SLOT_SIZE;
                slot.bounds[2] = cell.ground;
                slot.bounds[3] = cell.height;
                slot.data[0] = uint32_t(index);
                slot.data[2] = uint32_t(m_detail_generation_triangles.size());
                slot.data[3] = uint32_t(ground.size());
                // Palette corners are four bits each, stored one per byte.
                slot.palettes[0] = uint32_t(cell.baked_hemisphere) << 28;
                for (unsigned model = 0; model < 4; ++model)
                {
                    slot.data[1] |= uint32_t(cell.ids[model]) << (8 * model);
                    for (unsigned corner = 0; corner < 4; ++corner)
                        slot.palettes[model] |= uint32_t(cell.palette[model][corner]) << (8 * corner);
                }
                m_detail_generation_cells.push_back(slot);
                m_detail_generation_triangles.insert(m_detail_generation_triangles.end(), ground.begin(), ground.end());
            }
        }
        m_detail_ground_cell_count = static_cast<uint32_t>(m_detail_generation_cells.size());
        if (gpu_generation)
            m_detail_generation_params = { m_detail_ground_cell_count, grid_size, sample_spacing, density, 1, camera.x, camera.z, inverse_radius_squared };
    }
    if (m_detail_cache.size() > 4096)
    {
        for (auto it = m_detail_cache.begin(); it != m_detail_cache.end();)
        {
            const int x = static_cast<int>(it->first % m_details.width);
            const int z = static_cast<int>(it->first / m_details.width);
            if (std::abs(x - cx) > radius * 2 || std::abs(z - cz) > radius * 2)
            {
                m_detail_ground_cache.erase(it->first);
                m_detail_shadow_cache.erase(it->first);
                it = m_detail_cache.erase(it);
            }
            else
                ++it;
        }
    }
}

bool GpuLevel::enable_gpu_details(PFN_vkGetDeviceProcAddr get, const VkPhysicalDeviceLimits& limits, xr_string& error)
{
    if (m_detail_meshes.empty())
        return true;
    auto cull = xr_make_unique<DetailCullPass>();
    const auto slots = m_detail_meshes.size() * FrameContext::FRAMES_IN_FLIGHT;
    if (slots > 1024 || !cull->initialize(m_device, get, limits, static_cast<uint32_t>(slots), m_pass->pipeline_cache(), error, m_pass->scene_device()))
    {
        if (error.empty())
            error = "too many GPU detail prototypes";
        return false;
    }
    auto generate = xr_make_unique<DetailGeneratePass>();
    auto cell_cull = xr_make_unique<DetailCellCullPass>();
    if (generate->initialize(m_device, get, limits, FrameContext::FRAMES_IN_FLIGHT, m_pass->pipeline_cache(), read_engine_shader, error, m_pass->scene_device()) &&
        cell_cull->initialize(m_device, get, limits, FrameContext::FRAMES_IN_FLIGHT, m_pass->pipeline_cache(), error, m_pass->scene_device()))
    {
        m_detail_generate = std::move(generate);
        m_detail_cell_cull = std::move(cell_cull);
    }
    else
    {
        Msg("! [renderer-vulkan] GPU detail generation unavailable: %s", error.c_str());
        error.clear();
    }
    m_detail_cull = std::move(cull);
    return true;
}

bool GpuLevel::detail_ground_source(uint32_t frame_index, DetailGroundSource& source, xr_string& error) const
{
    source = {};
    if (frame_index >= m_detail_generation_frames.size())
    {
        error = "invalid detail ground frame slot";
        return false;
    }
    source.cell_count = m_detail_ground_cell_count;
    source.width = m_details.width;
    source.height = m_details.height;
    source.offset_x = m_details.offset_x;
    source.offset_z = m_details.offset_z;
    source.revision = m_detail_ground_generation;
    if (!source.cell_count)
        return true;
    auto& data = m_detail_generation_frames[frame_index];
    const bool same_inputs = data.ground_generation == m_detail_ground_generation &&
        std::equal(data.uploaded_cell_ids.begin(), data.uploaded_cell_ids.end(), m_detail_generation_cells.begin(), m_detail_generation_cells.end(),
            [](uint32_t id, const DetailGenerateSlot& cell)
            {
                return id == cell.data[0];
            });
    if (!same_inputs)
    {
        const auto upload = [&](BufferResource& buffer, const auto& input)
        {
            const VkDeviceSize bytes = input.size() * sizeof(input.front());
            return (buffer.size() >= bytes ||
                       buffer.initialize(m_device, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, m_memory, m_upload.buffer, error)) &&
                buffer.write(0, input.data(), bytes, error);
        };
        data.uploaded_cell_ids.clear();
        if (!upload(data.cells, m_detail_generation_cells) || !upload(data.triangles, m_detail_generation_triangles))
            return false;
        data.uploaded_cell_ids.reserve(m_detail_generation_cells.size());
        for (const auto& cell : m_detail_generation_cells)
            data.uploaded_cell_ids.push_back(cell.data[0]);
        data.ground_generation = m_detail_ground_generation;
        ++data.source_revision;
    }
    source.cells = &data.cells;
    source.triangles = &data.triangles;
    return true;
}

bool GpuLevel::enable_detail_interaction(VkPhysicalDevice physical, PFN_vkGetDeviceProcAddr get, const VkPhysicalDeviceLimits& limits, const FrameDispatch& vk,
    xr_string& error)
{
    if (m_detail_interaction)
        return true;
    if (!m_detail_generate || m_detail_meshes.empty())
        return true;
    const size_t slots = (m_detail_meshes.size() + 2) * FrameContext::FRAMES_IN_FLIGHT;
    if (slots > 1024)
    {
        error = "too many detail interaction prototypes";
        return false;
    }
    auto pool = xr_make_unique<FrameImagePool>();
    if (!pool->initialize(m_device, m_memory,
            { vk.create_image, vk.destroy_image, vk.get_image_memory_requirements, vk.allocate_memory, vk.free_memory, vk.bind_image_memory }))
    {
        error = "cannot initialize detail interaction image pool";
        return false;
    }
    auto field = xr_make_unique<DetailInteractionField>();
#if defined(XR_PLATFORM_ANDROID)
    constexpr uint32_t field_size = 512;
    constexpr float field_texel = .125f;
#else
    constexpr uint32_t field_size = 1024;
    constexpr float field_texel = .0625f;
#endif
    if (!field->initialize(physical, m_device, get, limits, m_memory, m_upload.buffer, vk, *pool, FrameContext::FRAMES_IN_FLIGHT, m_pass->pipeline_cache(), error,
            field_size, field_texel))
        return false;
    auto bend = xr_make_unique<DetailBendPass>();
    if (!bend->initialize(m_device, get, limits, static_cast<uint32_t>(slots), m_pass->pipeline_cache(), error, m_pass->scene_device()))
        return false;
    m_detail_interaction_pool = std::move(pool);
    m_detail_interaction = std::move(field);
    m_detail_bend = std::move(bend);
    return true;
}

bool GpuLevel::record_detail_interaction(const FrameRecordingContext& frame, xr_string& error) const
{
    if (!m_detail_interaction ||
        !m_detail_bend ||
        m_detail_interaction_failed ||
        frame.frame_index >= m_gpu_detail_batches.size() ||
        !m_gpu_detail_recorded[frame.frame_index])
        return true;
    DetailGroundSource source;
    if (!detail_ground_source(frame.frame_index, source, error))
        return false;
    DetailInteractionField::Ground ground{ source.cells, source.triangles, source.cell_count, source.width, source.height, source.offset_x, source.offset_z,
        source.revision };
    auto contacts = xray::grass::snapshot();
    // The collector orders objects nearest-first; the field shader has a
    // bounded per-pixel loop and consumes only its first 64 contacts.
    if (contacts.entities.size() > 64)
        contacts.entities.resize(64);
    const float camera[]{ Device.vCameraPosition.x, Device.vCameraPosition.z };
    DetailInteractionField::Output field;
    if (!m_detail_interaction->record(frame, ground, contacts.entities, camera, Device.fTimeDelta, 1.f, .5f, field, error))
        return false;
    const auto& batches = m_gpu_detail_batches[frame.frame_index];
    const uint32_t first = static_cast<uint32_t>(frame.frame_index * (m_detail_meshes.size() + 2));
    m_detail_bend->begin(frame.command_buffer);
    bool recorded = true;
    for (size_t model = 0; model < batches.size(); ++model)
    {
        const auto& batch = batches[model];
        if (batch.count &&
            !m_detail_bend->record(frame.command_buffer, first + static_cast<uint32_t>(model), batch.instances, &batch.arguments, batch.count, field, error))
        {
            recorded = false;
            break;
        }
    }
    const auto count = m_transparent_detail_draws[frame.frame_index].size();
    if (recorded && count)
        recorded = m_detail_bend->record(frame.command_buffer, first + static_cast<uint32_t>(m_detail_meshes.size()),
            m_transparent_detail_instances[frame.frame_index], nullptr, static_cast<uint32_t>(count), field, error);
    const auto& shadow = m_detail_shadow_batches[frame.frame_index];
    if (recorded && g_detail_shadow_radius > 0 && shadow.count)
        recorded = m_detail_bend->record(frame.command_buffer, first + static_cast<uint32_t>(m_detail_meshes.size() + 1), shadow.instances, nullptr, shadow.count,
            field, error);
    m_detail_bend->end(frame.command_buffer);
    return recorded;
}

bool GpuLevel::record_generated_details(const FrameRecordingContext& frame, const float (&mvp)[16], xr_string& error, float wind_amplitude) const
{
    auto& data = m_detail_generation_frames[frame.frame_index];
    auto& batches = m_gpu_detail_batches[frame.frame_index];
    batches.resize(m_detail_meshes.size());

    constexpr auto storage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    constexpr auto host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    constexpr auto local = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    const auto ensure = [&](BufferResource& buffer, VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags properties)
    {
        return buffer.size() >= size || buffer.initialize(m_device, size, usage, properties, m_memory, m_upload.buffer, error);
    };
    const auto upload = [&](BufferResource& buffer, const auto& source)
    {
        const VkDeviceSize bytes = source.size() * sizeof(source.front());
        return ensure(buffer, bytes, storage, host) && buffer.write(0, source.data(), bytes, error);
    };
    const uint32_t grid = m_detail_generation_params.grid_size;
    uint32_t candidates{};
    if (!m_detail_generate->candidate_count(m_detail_generation_params, candidates, error))
        return false;
    const uint32_t per_cell = grid * grid;
    if (!m_detail_generation_prototypes.handle())
    {
        xr_vector<std::array<float, 2>> scales;
        scales.reserve(m_details.prototypes.size());
        for (const auto& prototype : m_details.prototypes)
            scales.push_back(prototype.placement_scale_range());
        if (!upload(m_detail_generation_prototypes, scales))
        {
            m_detail_generation_prototypes.destroy();
            return false;
        }
    }
    DetailGroundSource ground_source;
    if (!detail_ground_source(frame.frame_index, ground_source, error))
        return false;
    if (data.model_revision != data.source_revision || data.model_grid != grid)
    {
        data.model_capacities.assign(batches.size(), 0);
        for (const auto& cell : m_detail_generation_cells)
        {
            uint64_t counted = 0;
            for (unsigned i = 0; i < 4; ++i)
            {
                const uint32_t model = (cell.data[1] >> (8 * i)) & 255u;
                if (model < data.model_capacities.size() && model < DETAIL_EMPTY_ID && !(counted & (uint64_t(1) << model)))
                {
                    data.model_capacities[model] += per_cell;
                    counted |= uint64_t(1) << model;
                }
            }
        }
        data.model_revision = data.source_revision;
        data.model_grid = grid;
    }
    float margin = 0.f;
    for (size_t i = 0; i < m_detail_meshes.size(); ++i)
        margin = std::max(margin,
            detail_wind_radius(m_detail_meshes[i].detail_radius, m_detail_meshes[i].detail_wind_extent, wind_amplitude) *
                m_details.prototypes[i].placement_scale_range()[1]);
    if (!ensure(data.placed, VkDeviceSize(candidates) * sizeof(GeneratedDetail), storage, local) ||
        !ensure(data.visible_cells, (VkDeviceSize(m_detail_generation_params.slot_count) + 1) * sizeof(uint32_t), storage | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            local) ||
        !ensure(data.dispatch, sizeof(VkDispatchIndirectCommand), storage | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, local) ||
        !m_detail_cell_cull->record(frame.command_buffer, frame.frame_index, data.cells, data.visible_cells, data.dispatch, mvp,
            m_detail_generation_camera.data(), margin, m_detail_generation_params, error))
        return false;

    const auto& params = m_detail_generation_params;
    const DetailPlacementInputs inputs{ data.source_revision, grid, params.sample_spacing, params.density };
    const bool regenerate = !data.placed_inputs || !data.placed_inputs->matches(inputs);
    if (regenerate)
    {
        // Generate into world-cell order. Camera visibility and distance fade
        // are applied by culling without intersecting the ground again.
        const DetailGeneratePass::Parameters placement{ params.slot_count, grid, params.sample_spacing, params.density };
        if (!m_detail_generate
                ->record(frame.command_buffer, frame.frame_index, data.cells, data.triangles, m_detail_generation_prototypes, data.placed, placement, error))
            return false;
    }

    xr_vector<DetailCullPass::Batch> dispatches;
    dispatches.reserve(batches.size());
    for (size_t model = 0; model < batches.size(); ++model)
    {
        auto& batch = batches[model];
        batch.count = m_detail_meshes[model].mode == SurfaceMode::Transparent ? 0 : data.model_capacities[model];
        if (!batch.count)
            continue;
        if (!ensure(batch.instances, VkDeviceSize(batch.count) * sizeof(DetailInstance), storage | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, local) ||
            !ensure(batch.arguments, sizeof(VkDrawIndexedIndirectCommand), storage | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
                local))
            return false;
        dispatches.push_back({ static_cast<uint32_t>(frame.frame_index * batches.size() + model), data.placed, batch.instances, batch.arguments, candidates,
            batch.count, m_detail_meshes[model].index_count,
            detail_wind_radius(m_detail_meshes[model].detail_radius, m_detail_meshes[model].detail_wind_extent, wind_amplitude), static_cast<uint32_t>(model) });
    }
    const DetailCullPass::CellSelection selection{ data.visible_cells, data.dispatch, per_cell, params.camera_x, params.camera_z, params.inverse_radius_squared };
    if (!m_detail_cull->record(frame.command_buffer, dispatches, mvp, error, &selection))
        return false;
    if (regenerate)
        data.pending_inputs = inputs;
    return true;
}

void GpuLevel::commit_detail_generation(uint32_t slot) const
{
    if (slot >= m_detail_generation_frames.size())
        return;
    auto& data = m_detail_generation_frames[slot];
    if (data.pending_inputs)
    {
        data.placed_inputs = data.pending_inputs;
        data.pending_inputs.reset();
    }
}

void GpuLevel::discard_detail_generation() const
{
    for (auto& data : m_detail_generation_frames)
        if (data.pending_inputs)
        {
            data.placed_inputs.reset();
            data.pending_inputs.reset();
        }
}

bool GpuLevel::record_detail_cull(const FrameRecordingContext& frame, const float (&mvp)[16], xr_string& error, float wind_amplitude) const
{
    // Interaction displaces the tip by up to 1.25 times its weighted height.
    if (m_detail_interaction && !m_detail_interaction_failed)
        wind_amplitude += 1.25f;
    const auto slot = frame.frame_index;
    if (slot >= m_gpu_detail_batches.size())
        return true;
    m_detail_generation_frames[slot].pending_inputs.reset();
    m_gpu_detail_recorded[slot] = false;
    if (!m_detail_cull || !(frame.command_queue_flags & VK_QUEUE_COMPUTE_BIT))
    {
        if (m_detail_generate)
            m_detail_gpu_generation_failed = true;
        return true;
    }

    if (m_detail_generate && !m_detail_gpu_generation_failed && m_detail_generation_params.slot_count)
    {
        if (!record_generated_details(frame, mvp, error, wind_amplitude))
        {
            m_detail_gpu_generation_failed = true;
            return false;
        }
        m_gpu_detail_recorded[slot] = true;
        return true;
    }

    xr_vector<xr_vector<DetailCullInput>> grouped(m_detail_meshes.size());
    for (const auto& placement : m_visible_details)
    {
        if (placement.model >= m_detail_meshes.size())
            return false;
        if (m_detail_meshes[placement.model].mode != SurfaceMode::Transparent)
            grouped[placement.model].push_back({ placement.x, placement.y, placement.z, placement.yaw, placement.scale, placement.hemisphere() });
    }
    auto& batches = m_gpu_detail_batches[slot];
    batches.resize(grouped.size());
    xr_vector<DetailCullPass::Batch> dispatches;
    dispatches.reserve(batches.size());
    constexpr auto host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    constexpr auto local = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    const auto ensure = [&](BufferResource& buffer, VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags memory)
    {
        return buffer.size() >= size || buffer.initialize(m_device, size, usage, memory, m_memory, m_upload.buffer, error);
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
            !ensure(batch.instances, VkDeviceSize(batch.count) * sizeof(DetailInstance), storage | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, local) ||
            !ensure(batch.arguments, sizeof(VkDrawIndexedIndirectCommand), storage | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
                local) ||
            !batch.placements.write(0, inputs.data(), inputs.size() * sizeof(DetailCullInput), error))
            return false;
        dispatches.push_back({ static_cast<uint32_t>(slot * grouped.size() + model), batch.placements, batch.instances, batch.arguments, batch.count,
            batch.count, m_detail_meshes[model].index_count,
            detail_wind_radius(m_detail_meshes[model].detail_radius, m_detail_meshes[model].detail_wind_extent, wind_amplitude) });
    }
    if (!m_detail_cull->record(frame.command_buffer, dispatches, mvp, error))
        return false;
    m_gpu_detail_recorded[slot] = true;
    return true;
}

bool GpuLevel::record_details(const FrameRecordingContext& frame, const DeferredPass& pass, const float (&mvp)[16]) const
{
    if (frame.frame_index >= m_detail_batches.size())
        return false;
    if (m_gpu_detail_recorded[frame.frame_index])
    {
        const auto& batches = m_gpu_detail_batches[frame.frame_index];
        for (size_t i = 0; i < batches.size(); ++i)
        {
            const auto& batch = batches[i];
            if (!batch.count)
                continue;
            const auto& mesh = m_detail_meshes[i];
            if (m_textures)
                m_textures->visible_material(mesh.material, Device.dwFrame, UINT32_MAX, true);
            const auto& node = mesh.pass_graph.passes[0];
            if (!pass.record_geometry(frame, mesh.vertex_buffer(), mesh.index_buffer(), mesh.index_count, mvp, mesh.material, mesh.mode, 0, node.vertex.c_str(),
                    node.fragment.c_str(), float(mesh.alpha_ref) / 255.f, nullptr, mesh.terrain_scale, nullptr, nullptr, 0, &mesh.matrices,
                    batch.instances.handle(), 1, batch.arguments.handle(), 0, 1, node.shader_variant_hash))
                return false;
        }
        return true;
    }
    auto& buffers = m_detail_batches[frame.frame_index];
    if (buffers.size() != m_detail_meshes.size())
        buffers.resize(m_detail_meshes.size());
    uint64_t signature = 14695981039346656037ull;
    xr_vector<xr_vector<DetailInstance>> grouped(m_detail_meshes.size());
    const LevelSphereFrustum frustum(mvp);
    for (const auto& p : m_visible_details)
    {
        if (p.model >= m_detail_meshes.size())
            return false;
        const auto& mesh = m_detail_meshes[p.model];
        if (mesh.mode == SurfaceMode::Transparent ||
            !frustum.visible(p.x, p.y, p.z,
                detail_wind_radius(mesh.detail_radius, mesh.detail_wind_extent,
                    pass.detail_wind_amplitude() + (m_detail_interaction && !m_detail_interaction_failed ? 1.25f : 0.f)) *
                    std::abs(p.scale)))
            continue;
        auto instance = detail_instance(p.x, p.y, p.z, p.yaw, p.scale, p.hemisphere());
        const auto* bytes = reinterpret_cast<const uint8_t*>(&instance);
        for (size_t i = 0; i < sizeof(instance); ++i)
            signature = (signature ^ bytes[i]) * 1099511628211ull;
        signature = (signature ^ p.model) * 1099511628211ull;
        grouped[p.model].push_back(instance);
    }
    const bool changed = m_detail_signatures[frame.frame_index] != signature;
    for (size_t i = 0; i < grouped.size(); ++i)
    {
        auto& buffer = buffers[i];
        const auto& instances = grouped[i];
        const auto& mesh = m_detail_meshes[i];
        if (changed)
        {
            buffer.instance_count = uint32_t(instances.size());
            if (!instances.empty())
            {
                xr_string error;
                const size_t bytes = instances.size() * sizeof(DetailInstance);
                if ((buffer.vertices.size() < bytes &&
                        !buffer.vertices.initialize(m_device, std::max<VkDeviceSize>(bytes, buffer.vertices.size() * 2 + 4096), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, m_memory, m_upload.buffer, error)) ||
                    !buffer.vertices.write(0, instances.data(), bytes, error))
                {
                    Msg("! [renderer-vulkan] detail instances: %s", error.c_str());
                    return false;
                }
            }
        }
        if (!buffer.instance_count)
            continue;
        if (m_textures)
            m_textures->visible_material(mesh.material, Device.dwFrame, UINT32_MAX, true);
        const auto& node = mesh.pass_graph.passes[0];
        if (!pass.record_geometry(frame, mesh.vertex_buffer(), mesh.index_buffer(), mesh.index_count, mvp, mesh.material, mesh.mode, 0, node.vertex.c_str(),
                node.fragment.c_str(), float(mesh.alpha_ref) / 255.f, nullptr, mesh.terrain_scale, nullptr, nullptr, 0, &mesh.matrices,
                buffer.vertices.handle(), buffer.instance_count, VK_NULL_HANDLE, 0, 0, node.shader_variant_hash))
            return false;
    }
    m_detail_signatures[frame.frame_index] = signature;
    return true;
}

bool GpuLevel::prepare_transparent_details(const FrameRecordingContext& frame, const float (&mvp)[16], float wind_amplitude) const
{
    if (m_detail_interaction && !m_detail_interaction_failed)
        wind_amplitude += 1.25f;
    if (frame.frame_index >= m_transparent_detail_instances.size())
        return false;
    auto& draws = m_transparent_detail_draws[frame.frame_index];
    draws.clear();
    xr_vector<const DetailPlacement*> visible;
    visible.reserve(m_visible_details.size());
    const LevelSphereFrustum frustum(mvp);
    for (const DetailPlacement& placement : m_visible_details)
    {
        if (placement.model >= m_detail_meshes.size())
            return false;
        const auto& mesh = m_detail_meshes[placement.model];
        if (mesh.mode == SurfaceMode::Transparent &&
            frustum.visible(placement.x, placement.y, placement.z,
                detail_wind_radius(mesh.detail_radius, mesh.detail_wind_extent, wind_amplitude) * std::abs(placement.scale)))
            visible.push_back(&placement);
    }
    const auto distance = [](const DetailPlacement* placement)
    {
        const float dx = placement->x - Device.vCameraPosition.x;
        const float dy = placement->y - Device.vCameraPosition.y;
        const float dz = placement->z - Device.vCameraPosition.z;
        return dx * dx + dy * dy + dz * dz;
    };
    if (visible.empty())
        return true;

    xr_vector<DetailInstance> instances;
    instances.reserve(visible.size());
    // A direct draw selects firstInstance in global transparency order.
    // No per-instance stream rebind or indirect feature is required.
    for (const DetailPlacement* placement : visible)
    {
        if (instances.size() >= UINT32_MAX)
            return false;
        draws.push_back({ placement->model, static_cast<uint32_t>(instances.size()), distance(placement) });
        instances.push_back(detail_instance(placement->x, placement->y, placement->z, placement->yaw, placement->scale, placement->hemisphere()));
    }
    auto& buffer = m_transparent_detail_instances[frame.frame_index];
    xr_string error;
    const size_t bytes = instances.size() * sizeof(DetailInstance);
    if ((buffer.size() < bytes &&
            !buffer.initialize(m_device, std::max<VkDeviceSize>(bytes, buffer.size() ? buffer.size() * 2 : 4096),
                VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, m_memory, m_upload.buffer, error)) ||
        !buffer.write(0, instances.data(), bytes, error))
    {
        Msg("! [renderer-vulkan] transparent detail upload: %s", error.c_str());
        return false;
    }
    return true;
}

bool GpuLevel::append_transparent_details(uint32_t frame_index, xr_vector<TransparentDrawRef>& draws) const
{
    if (frame_index >= m_transparent_detail_draws.size())
        return false;
    const auto& prepared = m_transparent_detail_draws[frame_index];
    for (size_t i = 0; i < prepared.size(); ++i)
        draws.push_back({ prepared[i].distance, false, i, false, true });
    return true;
}

bool GpuLevel::record_transparent_detail_velocity(size_t draw_index, const FrameRecordingContext& frame, const ObjectVelocityPass& pass,
    const float (&current_mvp)[16], const float (&previous_mvp)[16], const DetailWindParameters& current_wind, const DetailWindParameters& previous_wind) const
{
    if (frame.frame_index >= m_transparent_detail_draws.size() || draw_index >= m_transparent_detail_draws[frame.frame_index].size())
        return false;
    const auto& draw = m_transparent_detail_draws[frame.frame_index][draw_index];
    const auto& mesh = m_detail_meshes[draw.model];
    float rows[8]{ 1.f, 0.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f };
    if (mesh.matrices.enabled[0])
    {
        const auto matrix = mesh.matrices.values[0].evaluate(Device.fTimeGlobal, reinterpret_cast<const float*>(&Device.mView));
        for (size_t row = 0; row < 2; ++row)
            std::copy(matrix[row].begin(), matrix[row].end(), rows + row * 4);
    }
    return pass.draw_details(frame, mesh.vertex_buffer(), mesh.index_buffer(), mesh.index_count, m_transparent_detail_instances[frame.frame_index].handle(), 1,
        current_mvp, previous_mvp, current_wind, previous_wind, mesh.material, .01f, rows, VK_NULL_HANDLE, true,
        VkDeviceSize(draw.instance) * sizeof(DetailInstance));
}

bool GpuLevel::record_transparent_detail(size_t draw_index, const FrameRecordingContext& frame, const DeferredPass& pass, const float (&mvp)[16]) const
{
    if (frame.frame_index >= m_transparent_detail_instances.size() ||
        draw_index >= m_transparent_detail_draws[frame.frame_index].size() ||
        !m_transparent_detail_instances[frame.frame_index].handle())
        return false;
    const auto& draw = m_transparent_detail_draws[frame.frame_index][draw_index];
    const auto& instances = m_transparent_detail_instances[frame.frame_index];
    const Mesh& mesh = m_detail_meshes[draw.model];
    const auto& node = mesh.pass_graph.passes[0];
    {
        pcstr failure = nullptr;
        if (!pass.record_transparent(frame, mesh.vertex_buffer(), mesh.index_buffer(), mesh.index_count, mvp, mesh.material, 0, node.vertex.c_str(),
                node.fragment.c_str(), &failure, float(mesh.alpha_ref) / 255.f, nullptr, mesh.terrain_scale, 0, &mesh.matrices, node.shader_variant_hash,
                instances.handle(), VkDeviceSize(draw.instance) * sizeof(DetailInstance)))
        {
            Msg("! [renderer-vulkan] transparent detail shader='%s' texture='%s': %s", m_details.prototypes[draw.model].shader.c_str(),
                m_details.prototypes[draw.model].texture.c_str(), failure ? failure : "unknown");
            return false;
        }
    }
    return true;
}

bool GpuLevel::record_visual(size_t index, const FrameRecordingContext& frame, const DeferredPass& pass, const float (&mvp)[16], GeometryPhase phase, float lod,
    bool cull_static, bool secondary_only, int priority_filter, const VisibilitySelection* visibility_selection, const LevelSphereFrustum* shared_frustum,
    ForwardDraws* capture) const
{
    if (!cull_static || shared_frustum)
        return record_visual(index, frame, pass, mvp, phase, lod, cull_static ? shared_frustum : nullptr, secondary_only, priority_filter, visibility_selection,
            capture);
    const LevelSphereFrustum frustum(mvp);
    return record_visual(index, frame, pass, mvp, phase, lod, &frustum, secondary_only, priority_filter, visibility_selection, capture);
}

bool GpuLevel::record_visual(size_t index, const FrameRecordingContext& frame, const DeferredPass& pass, const float (&mvp)[16], GeometryPhase phase, float lod,
    const LevelSphereFrustum* frustum, bool secondary_only, int priority_filter, const VisibilitySelection* visibility_selection, ForwardDraws* capture) const
{
    if (index >= m_visuals.size())
        return false;
    if (index < m_visual_phases.size() && !(m_visual_phases[index] & (secondary_only ? 4 : phase == GeometryPhase::Transparent ? 2 : 1)))
        return true;
    if (phase == GeometryPhase::Transparent && !secondary_only && priority_filter >= 0 && !has_transparent_priority(index, static_cast<uint8_t>(priority_filter)))
        return true;
    const LevelVisual& visual = m_visuals[index];
    if (visual.type == 6)
        visibility_selection = nullptr;
    // Rebuilt bounds enclose every descendant. Reject an offscreen branch
    // once instead of walking its leaves again for each material priority.
    const auto& sphere = m_cull_bounds[index];
    const float radius = wind_expanded_radius(sphere[3], m_cull_wind_extents[index], pass.tree_wind_amplitude());
    if (frustum && !frustum->visible(sphere[0], sphere[1], sphere[2], radius))
        return true;
#if defined(XR_PLATFORM_ANDROID)
    if (Device.dwPrecacheFrame)
    {
        char context[96];
        std::snprintf(context, sizeof(context), "vulkan level visual=%zu mesh=%d phase=%d", index, visual.mesh, static_cast<int>(phase));
        android_set_load_context(context);
    }
#endif
    const float billboard_alpha = lod_billboard_alpha(visual, frame.extent, Device.fFOV, Device.vCameraPosition);
    if (visual.type == 6 && visual.bounds[9] > 0.f && billboard_alpha < 0.f)
        return true;
    if (billboard_alpha >= 96.f / 255.f && phase == GeometryPhase::OpaqueAndAlphaTest)
    {
        Fvector direction;
        direction.set(visual.bounds[6] - Device.vCameraPosition.x, visual.bounds[7] - Device.vCameraPosition.y, visual.bounds[8] - Device.vCameraPosition.z);
        auto views = select_lod_views(visual.lod_normals, { direction.x, direction.y, direction.z });
        if (views.first > views.second)
        {
            std::swap(views.first, views.second);
            views.weight = 1.f - views.weight;
        }
        const auto facet = views.first;
        const int32_t mesh_index = visual.lod_facets[facet];
        if (mesh_index < 0 || size_t(mesh_index) >= m_meshes.size())
            return false;
        const Mesh& mesh = m_meshes[mesh_index];
        const bool transparent = mesh.mode == SurfaceMode::Transparent;
        if ((phase == GeometryPhase::Transparent) != transparent ||
            (transparent && (mesh.secondary_opaque != secondary_only || (!secondary_only && priority_filter >= 0 && mesh.priority != priority_filter))))
            return true;
        if (m_textures)
            m_textures->visible_material(mesh.material, Device.dwFrame, UINT32_MAX, true);
        pcstr vertex = "vk\\level_lod.vs";
        pcstr fragment = "vk\\level_lod.ps";
#if defined(XR_PLATFORM_ANDROID)
        if (Device.dwPrecacheFrame)
        {
            char context[192];
            std::snprintf(context, sizeof(context), "vulkan level visual=%zu mesh=%d phase=%d water=%d indices=%u set=%llu", index, mesh_index,
                static_cast<int>(phase), mesh.water ? 1 : 0, mesh.index_count, descriptor_number(mesh.material));
            android_set_load_context(context);
        }
#endif
        pcstr failure = nullptr;
        Fmatrix view_projection, offset, shifted;
        std::memcpy(&view_projection, mvp, sizeof(mvp));
        direction.normalize_safe().mul(-.5f * visual.bounds[9]);
        offset.translate(direction);
        shifted.mul(view_projection, offset);
        float billboard_mvp[16];
        std::memcpy(billboard_mvp, &shifted, sizeof(billboard_mvp));
        const uint32_t first_index = mesh.first_index + (views.second - views.first) * 6;
        const float alpha_ref = (mesh.lod_atlas ? 1.f : -1.f) * (96.f / 255.f) / billboard_alpha;
        const bool completed = pass.record_geometry(frame, mesh.vertex_buffer(), mesh.index_buffer(), 6, billboard_mvp, mesh.material, SurfaceMode::AlphaTest,
            first_index, vertex, fragment, alpha_ref, nullptr, views.weight, nullptr, nullptr, mesh.first_vertex);
        if (completed && capture)
        {
            ForwardDraw& draw = capture->entries.emplace_back();
            std::copy_n(billboard_mvp, 16, draw.mvp);
            draw.visual = index;
            draw.billboard_mesh = mesh_index;
            draw.window = { first_index, 6 };
            draw.alpha_ref = alpha_ref;
            draw.weight = views.weight;
        }
        if (!completed)
            report_visual_record_failure(index, mesh_index, phase, mesh.water, mesh.index_count, lod, failure);
        if (!completed || billboard_alpha >= 1.f)
            return completed;
    }
    if (billboard_alpha >= 1.f)
        return true;
    if (visual.mesh >= 0)
    {
        if (static_cast<size_t>(visual.mesh) >= m_meshes.size())
            return false;
        const Mesh& mesh = m_meshes[visual.mesh];
        const bool transparent = mesh.mode == SurfaceMode::Transparent;
        const bool selected = phase == GeometryPhase::Transparent ?
            transparent && mesh.secondary_opaque == secondary_only && (secondary_only || priority_filter < 0 || mesh.priority == priority_filter) :
            phase == GeometryPhase::OpaqueAndAlphaTest && !transparent;
        const SlideWindow window = select_slide_window(mesh.windows, lod, mesh.index_count);
        const bool visibility_owns_geometry = visibility_selection &&
            phase == GeometryPhase::OpaqueAndAlphaTest &&
            mesh.visibility_rasterizable &&
            visibility_selection->owns(mesh.visibility_first, mesh.visibility_count);
        if (selected && window.index_count && m_textures && !(phase == GeometryPhase::OpaqueAndAlphaTest && pass.direct_color_pass(frame)))
            m_textures->visible_material(mesh.material, Device.dwFrame, mip_screen_span(sphere.data(), radius, mvp, frame.extent.width, frame.extent.height),
                mesh.mode == SurfaceMode::AlphaTest);
        if (selected &&
            window.index_count &&
            (!visibility_owns_geometry || capture) &&
            !record_mesh(index, frame, pass, mvp, phase, lod, window, frustum != nullptr, capture,
                visibility_owns_geometry && capture ? capture->filtered : VK_NULL_HANDLE))
            return false;
    }
    for (uint32_t child : visual.children)
    {
        if (child >= m_visuals.size())
            return false;
        const auto& bounds = m_visuals[child].bounds;
        const float dx = bounds[6] - Device.vCameraPosition.x;
        const float dy = bounds[7] - Device.vCameraPosition.y;
        const float dz = bounds[8] - Device.vCameraPosition.z;
        const float child_lod = lod_for_distance(bounds[9], dx * dx + dy * dy + dz * dz, g_geometry_lod_scale);
        if (!record_visual(child, frame, pass, mvp, phase, child_lod, frustum, secondary_only, priority_filter, visibility_selection, capture))
            return false;
    }
    return true;
}

bool GpuLevel::record_mesh(size_t index, const FrameRecordingContext& frame, const DeferredPass& pass, const float (&mvp)[16], GeometryPhase phase, float lod,
    SlideWindow window, bool allow_indirect, ForwardDraws* capture, VkBuffer filtered) const
{
    const auto& visual = m_visuals[index];
    const Mesh& mesh = m_meshes[visual.mesh];
    const bool transparent = mesh.mode == SurfaceMode::Transparent;
    pcstr failure = nullptr;
    const auto& first = mesh.pass_graph.passes[0];
    pcstr vertex = first.vertex_for_visual(false, visual.type);
    pcstr fragment = first.fragment.c_str();
    auto* pipeline_ref = vertex == first.vertex.c_str() ? &mesh.geometry_pipeline_refs[0] : nullptr;
    const float camera[4]{ Device.vCameraPosition.x, Device.vCameraPosition.y, Device.vCameraPosition.z, 0.f };
    float factor[4]{ 1.f, 1.f, 1.f, 1.f };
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
        std::snprintf(context, sizeof(context), "vulkan level visual=%zu mesh=%d phase=%d water=%d first=%u count=%u set=%llu", index, visual.mesh,
            static_cast<int>(phase), mesh.water ? 1 : 0, window.offset, window.index_count, descriptor_number(mesh.material));
        android_set_load_context(context);
    }
#endif
    const auto record_followup_material_pass = [&](IndexBufferBinding indices, uint32_t index_count, uint32_t first_index, VkBuffer indirect_commands,
                                                   VkDeviceSize indirect_offset, uint32_t indirect_draw_count)
    {
        if (mesh.pass_graph.count == 1)
            return true;
        if (!supports_shared_geometry_passes(mesh.pass_graph))
            return false;
        const LevelPassNode& node = mesh.pass_graph.passes[1];
        return pass.record_geometry(frame, mesh.vertex_buffer(), indices, index_count, mvp, mesh.material, mesh.mode, first_index, node.vertex.c_str(),
            node.fragment.c_str(), 128.f / 255.f, nullptr, 1.f, nullptr, nullptr, mesh.first_vertex, &mesh.matrices, VK_NULL_HANDLE, 1, indirect_commands,
            indirect_offset, indirect_draw_count, node.shader_variant_hash, &mesh.geometry_pipeline_refs[1]);
    };
    bool indirect_rendered = false;
    if (mesh.visibility_count && allow_indirect && !transparent && m_cluster_visibility.ready())
    {
        const VkBuffer commands = filtered ? filtered : m_cluster_visibility.command_buffer(frame.frame_index);
        const VkDeviceSize command_offset = m_cluster_visibility.command_offset(0, mesh.visibility_first);
        if (commands &&
            pass.record_geometry(frame, mesh.vertex_buffer(), mesh.index_buffer(), 0, mvp, mesh.material, mesh.mode, 0, vertex, fragment,
                float(mesh.alpha_ref) / 255.f, nullptr, mesh.terrain_scale, mesh.environment ? camera : nullptr, mesh.laemb ? factor : nullptr,
                mesh.first_vertex, &mesh.matrices, VK_NULL_HANDLE, 1, commands, command_offset, mesh.visibility_count, first.shader_variant_hash, pipeline_ref,
                filtered ? VK_WHOLE_SIZE : m_cluster_visibility.compact_offset(frame.frame_index, mesh.visibility_first)))
        {
            if (!record_followup_material_pass(mesh.index_buffer(), 0, 0, commands, command_offset, mesh.visibility_count))
            {
                report_visual_record_failure(index, visual.mesh, phase, false, window.index_count, lod, "indirect material pass 1 recording failed");
                return false;
            }
            indirect_rendered = true;
        }
        // GPU visibility is an optional draw optimization. Keep the
        // authored mesh visible if per-frame indirect data or its
        // metadata is unavailable on a device or frame.
    }
    if (!indirect_rendered &&
        !(transparent ? mesh.water ? pass.record_water(frame, mesh.vertex_buffer(), mesh.index_buffer(), window.index_count, mvp, mesh.material,
                                         mesh.first_index + window.offset, Device.fTimeGlobal, mesh.glass ? -.35f : .72f, mesh.first_vertex) :
                                     pass.record_transparent(frame, mesh.vertex_buffer(), mesh.index_buffer(), window.index_count, mvp, mesh.material,
                                         mesh.first_index + window.offset, vertex, fragment, &failure, float(mesh.alpha_ref) / 255.f, nullptr,
                                         mesh.terrain_scale, mesh.first_vertex, &mesh.matrices, first.shader_variant_hash) :
                        pass.record_geometry(frame, mesh.vertex_buffer(), mesh.index_buffer(), window.index_count, mvp, mesh.material, mesh.mode,
                            mesh.first_index + window.offset, vertex, fragment, float(mesh.alpha_ref) / 255.f, nullptr, mesh.terrain_scale,
                            mesh.environment ? camera : nullptr, mesh.laemb ? factor : nullptr, mesh.first_vertex, &mesh.matrices, VK_NULL_HANDLE, 1,
                            VK_NULL_HANDLE, 0, 0, first.shader_variant_hash, pipeline_ref)))
    {
        report_visual_record_failure(index, visual.mesh, phase, mesh.water, window.index_count, lod, failure);
        return false;
    }
    if (!indirect_rendered &&
        mesh.pass_graph.count > 1 &&
        !record_followup_material_pass(mesh.index_buffer(), window.index_count, mesh.first_index + window.offset, VK_NULL_HANDLE, 0, 0))
    {
        report_visual_record_failure(index, visual.mesh, phase, false, window.index_count, lod, "material pass 1 multiply failed");
        return false;
    }
    if (capture)
    {
        ForwardDraw& draw = capture->entries.emplace_back();
        std::copy_n(mvp, 16, draw.mvp);
        draw.visual = index;
        draw.window = window;
        draw.lod = lod;
        draw.indirect = indirect_rendered;
        draw.filtered = filtered;
    }
    return true;
}

bool GpuLevel::record_forward_color(const FrameRecordingContext& frame, const DeferredPass& pass, const ForwardDraws& draws) const
{
    for (const auto& draw : draws.entries)
    {
        if (draw.billboard_mesh >= 0)
        {
            const Mesh& mesh = m_meshes[draw.billboard_mesh];
            if (!pass.record_geometry(frame, mesh.vertex_buffer(), mesh.index_buffer(), draw.window.index_count, draw.mvp, mesh.material, SurfaceMode::AlphaTest,
                    draw.window.offset, "vk\\level_lod.vs", "vk\\level_lod.ps", draw.alpha_ref, nullptr, draw.weight, nullptr, nullptr, mesh.first_vertex))
                return false;
        }
        else if (!record_mesh(draw.visual, frame, pass, draw.mvp, GeometryPhase::OpaqueAndAlphaTest, draw.lod, draw.window, draw.indirect, nullptr, draw.filtered))
            return false;
    }
    return true;
}

bool GpuLevel::record_tree_velocity(const FrameRecordingContext& frame, const ObjectVelocityPass& pass, const float (&current_mvp)[16],
    const float (&previous_mvp)[16], const TreeWindParameters& current_wind, const TreeWindParameters& previous_wind) const
{
    if (!pass.ready())
        return false;
    auto geometry = pass.geometry_batch();
    xr_vector<uint8_t> visited(m_visuals.size(), 0);
    const LevelSphereFrustum frustum(current_mvp);
    const float amplitude =
        std::max(std::hypot(current_wind.direction[0], current_wind.direction[1]), std::hypot(previous_wind.direction[0], previous_wind.direction[1]));
    const auto visit = [&](const auto& self, uint32_t index) -> bool
    {
        if (index >= m_visuals.size())
            return false;
        if (visited[index] || !(m_visual_phases[index] & TreeVelocityPhase))
            return true;
        visited[index] = 1;
        const auto& visual = m_visuals[index];
        if (index < m_cull_bounds.size())
        {
            const auto& sphere = m_cull_bounds[index];
            if (!frustum.visible(sphere[0], sphere[1], sphere[2], wind_expanded_radius(sphere[3], m_cull_wind_extents[index], amplitude)))
                return true;
        }
        if (visual.mesh >= 0)
        {
            if (size_t(visual.mesh) >= m_meshes.size())
                return false;
            const auto& mesh = m_meshes[visual.mesh];
            if (mesh.has_tree_velocity())
            {
                const float dx = visual.bounds[6] - Device.vCameraPosition.x;
                const float dy = visual.bounds[7] - Device.vCameraPosition.y;
                const float dz = visual.bounds[8] - Device.vCameraPosition.z;
                const auto window =
                    select_slide_window(mesh.windows, lod_for_distance(visual.bounds[9], dx * dx + dy * dy + dz * dz, g_geometry_lod_scale), mesh.index_count);
                float rows[8]{ 1.f, 0.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f };
                if (mesh.matrices.enabled[0])
                {
                    const auto matrix = mesh.matrices.values[0].evaluate(Device.fTimeGlobal, reinterpret_cast<const float*>(&Device.mView));
                    for (size_t row = 0; row < 2; ++row)
                        std::copy(matrix[row].begin(), matrix[row].end(), rows + row * 4);
                }
                if (window.index_count)
                    pass.draw(frame, mesh.vertex_buffer(), mesh.vertex_buffer(), mesh.index_buffer(), window.index_count, mesh.first_index + window.offset,
                        static_cast<int32_t>(mesh.first_vertex), current_mvp, previous_mvp, mesh.mode == SurfaceMode::AlphaTest ? mesh.material : VK_NULL_HANDLE,
                        float(mesh.alpha_ref) / 255.f, rows, &current_wind, &previous_wind);
            }
        }
        for (uint32_t child : visual.children)
            if (!self(self, child))
                return false;
        return true;
    };
    for (uint32_t root : m_roots)
        if (!visit(visit, root))
            return false;
    return true;
}

bool GpuLevel::record_detail_velocity(const FrameRecordingContext& frame, const ObjectVelocityPass& pass, const float (&current_mvp)[16],
    const float (&previous_mvp)[16], const DetailWindParameters& current_wind, const DetailWindParameters& previous_wind) const
{
    if (!pass.ready() || frame.frame_index >= m_detail_batches.size())
        return false;
    auto geometry = pass.geometry_batch();
    const auto slot = frame.frame_index;
    for (size_t model = 0; model < m_detail_meshes.size(); ++model)
    {
        const auto& mesh = m_detail_meshes[model];
        if (mesh.mode == SurfaceMode::Transparent)
            continue;
        VkBuffer instances{}, arguments{};
        uint32_t count = 0;
        if (m_gpu_detail_recorded[slot])
        {
            if (model >= m_gpu_detail_batches[slot].size())
                return false;
            const auto& batch = m_gpu_detail_batches[slot][model];
            instances = batch.instances.handle();
            arguments = batch.arguments.handle();
            count = batch.count;
        }
        else if (model < m_detail_batches[slot].size())
        {
            const auto& batch = m_detail_batches[slot][model];
            instances = batch.vertices.handle();
            count = batch.instance_count;
        }
        if (!count)
            continue;
        float rows[8]{ 1.f, 0.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f };
        if (mesh.matrices.enabled[0])
        {
            const auto matrix = mesh.matrices.values[0].evaluate(Device.fTimeGlobal, reinterpret_cast<const float*>(&Device.mView));
            for (size_t row = 0; row < 2; ++row)
                std::copy(matrix[row].begin(), matrix[row].end(), rows + row * 4);
        }
        if (!pass.draw_details(frame, mesh.vertex_buffer(), mesh.index_buffer(), mesh.index_count, instances, count, current_mvp, previous_mvp, current_wind,
                previous_wind, mesh.mode == SurfaceMode::AlphaTest ? mesh.material : VK_NULL_HANDLE, float(mesh.alpha_ref) / 255.f, rows, arguments))
            return false;
    }
    return true;
}

void GpuLevel::collect_hiz_exclusions(size_t visual, const float* current, const float* previous, float wind, HiZExclusions& exclusions) const
{
    const auto visit = [&](auto&& self, size_t index, unsigned depth) -> void
    {
        if (exclusions.unknown || supports_dynamic_occluder_mask(index))
            return;
        if (depth > 512 || index >= m_visuals.size() || index >= m_cull_bounds.size() || index >= m_cull_wind_extents.size() || !(m_cull_bounds[index][3] > 0.f))
        {
            exclusions.unknown = true;
            return;
        }
        const auto& node = m_visuals[index];
        if (node.mesh >= 0)
        {
            if (size_t(node.mesh) >= m_meshes.size())
            {
                exclusions.unknown = true;
                return;
            }
            const auto& mesh = m_meshes[node.mesh];
            if (mesh.secondary_opaque && (mesh.mode == SurfaceMode::Opaque || mesh.mode == SurfaceMode::AlphaTest))
            {
                const auto& sphere = m_cull_bounds[index];
                exclusions.include(sphere.data(), wind_expanded_radius(sphere[3], m_cull_wind_extents[index], wind), current, previous);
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
    return index < m_visual_phases.size() && !(m_visual_phases[index] & IncompleteOccluderMask);
}

bool GpuLevel::record_object_velocity_visual(size_t index, const FrameRecordingContext& frame, const ObjectVelocityPass& pass, const float (&current_mvp)[16],
    const float (&previous_mvp)[16], float lod, bool mark_base_geometry, const LevelSphereFrustum* shared_frustum) const
{
    if (shared_frustum)
        return record_object_velocity_visual(index, frame, pass, current_mvp, previous_mvp, lod, mark_base_geometry, *shared_frustum);
    const LevelSphereFrustum frustum(current_mvp);
    return record_object_velocity_visual(index, frame, pass, current_mvp, previous_mvp, lod, mark_base_geometry, frustum);
}

bool GpuLevel::record_object_velocity_visual(size_t index, const FrameRecordingContext& frame, const ObjectVelocityPass& pass, const float (&current_mvp)[16],
    const float (&previous_mvp)[16], float lod, bool mark_base_geometry, const LevelSphereFrustum& frustum) const
{
    if (index >= m_visuals.size() || !pass.ready())
        return false;
    if (index < m_visual_phases.size())
    {
        const uint8_t phases = m_visual_phases[index];
        // Static meshes already get camera motion from scene depth. Only
        // their changing LOD billboards need this per-object recording path.
        if (!(phases & 1u) || (!mark_base_geometry && !(phases & LodVelocityPhase)))
            return true;
    }
    const LevelVisual& visual = m_visuals[index];
    const auto& sphere = m_cull_bounds[index];
    if (!frustum.visible(sphere[0], sphere[1], sphere[2], sphere[3]))
        return true;
    const float billboard_alpha = lod_billboard_alpha(visual, frame.extent, Device.fFOV, Device.vCameraPosition);
    if (visual.type == 6 && visual.bounds[9] > 0.f && billboard_alpha < 0.f)
        return true;
    if (billboard_alpha >= 96.f / 255.f)
    {
        Fvector direction;
        direction.set(visual.bounds[6] - Device.vCameraPosition.x, visual.bounds[7] - Device.vCameraPosition.y, visual.bounds[8] - Device.vCameraPosition.z);
        auto views = select_lod_views(visual.lod_normals, { direction.x, direction.y, direction.z });
        if (views.first > views.second)
        {
            std::swap(views.first, views.second);
            views.weight = 1.f - views.weight;
        }
        const int32_t mesh_index = visual.lod_facets[views.first];
        if (mesh_index < 0 || size_t(mesh_index) >= m_meshes.size())
            return false;
        const Mesh& billboard = m_meshes[mesh_index];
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
        const float alpha_ref = (billboard.lod_atlas ? 1.f : -1.f) * (96.f / 255.f) / billboard_alpha;
        pass.draw_lod(frame, billboard.vertex_buffer(), billboard.index_buffer(), 6, billboard.first_index + (views.second - views.first) * 6, billboard_mvp,
            billboard.material, alpha_ref, views.weight);
        if (billboard_alpha >= 1.f)
            return true;
    }
    if (mark_base_geometry && visual.mesh >= 0)
    {
        if (size_t(visual.mesh) >= m_meshes.size())
            return false;
        const Mesh& mesh = m_meshes[visual.mesh];
        const bool cutout = mesh.mode == SurfaceMode::AlphaTest && !mesh.lod_atlas;
        if ((mesh.mode == SurfaceMode::Opaque || cutout) && !mesh.secondary_opaque)
        {
            const SlideWindow window = select_slide_window(mesh.windows, lod, mesh.index_count);
            if (!mesh.vertex_buffer() || !mesh.index_buffer())
                return false;
            float base_rows[8]{ 1.f, 0.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f };
            if (cutout && mesh.matrices.enabled[0])
            {
                const auto matrix = mesh.matrices.values[0].evaluate(Device.fTimeGlobal, reinterpret_cast<const float*>(&Device.mView));
                for (size_t row = 0; row < 2; ++row)
                    std::copy(matrix[row].begin(), matrix[row].end(), base_rows + row * 4);
            }
            if (window.index_count)
                pass.draw(frame, mesh.vertex_buffer(), mesh.vertex_buffer(), mesh.index_buffer(), window.index_count, mesh.first_index + window.offset,
                    static_cast<int32_t>(mesh.first_vertex), current_mvp, previous_mvp, cutout ? mesh.material : VK_NULL_HANDLE, float(mesh.alpha_ref) / 255.f,
                    base_rows);
        }
    }
    for (uint32_t child : visual.children)
    {
        if (child >= m_visuals.size())
            return false;
        const auto& bounds = m_visuals[child].bounds;
        const float dx = bounds[6] - Device.vCameraPosition.x;
        const float dy = bounds[7] - Device.vCameraPosition.y;
        const float dz = bounds[8] - Device.vCameraPosition.z;
        const float child_lod = lod_for_distance(bounds[9], dx * dx + dy * dy + dz * dz, g_geometry_lod_scale);
        if (!record_object_velocity_visual(child, frame, pass, current_mvp, previous_mvp, child_lod, mark_base_geometry, frustum))
            return false;
    }
    return true;
}

bool GpuLevel::record_hud_visual(size_t index, const FrameRecordingContext& frame, const DeferredPass& pass, const float (&mvp)[16], float lod) const
{
    if (index >= m_visuals.size())
        return false;
    const LevelVisual& visual = m_visuals[index];
    if (visual.mesh >= 0)
    {
        if (static_cast<size_t>(visual.mesh) >= m_meshes.size())
            return false;
        const Mesh& base = m_meshes[visual.mesh];
        const Mesh& mesh = base;
        const SlideWindow window = select_slide_window(mesh.windows, lod, mesh.index_count);
        if (window.index_count &&
            !pass.record_hud(frame, mesh.vertex_buffer(), mesh.index_buffer(), window.index_count, mvp, mesh.material, mesh.first_index + window.offset,
                nullptr, nullptr, 0.f, nullptr, mesh.first_vertex, &mesh.matrices))
            return false;
    }
    for (uint32_t child : visual.children)
        if (!record_hud_visual(child, frame, pass, mvp, lod))
            return false;
    return true;
}

IRenderVisual* GpuLevel::get_visual(size_t index) const
{
    return index < m_visual_objects.size() ? m_visual_objects[index].get() : nullptr;
}

int GpuLevel::find_visual_index(const IRenderVisual* visual) const
{
    const auto it = m_visual_indices.find(visual);
    return it == m_visual_indices.end() ? -1 : static_cast<int>(it->second);
}

const LevelVisual* GpuLevel::visual_node(size_t index) const
{
    return index < m_visuals.size() ? &m_visuals[index] : nullptr;
}

size_t GpuLevel::camera_sector(const Fvector& position, const Fvector& direction, float geometry_distance, size_t geometry_sector) const
{
    return camera_sector_from_portals(m_portals, position, direction, geometry_distance, geometry_sector);
}

bool GpuLevel::visible_sector_roots(size_t camera_sector, const Fmatrix& view_projection, const Fvector& camera_position, xr_vector<uint32_t>& roots,
    xr_vector<std::array<float, 4>>& openings) const
{
    if (!select_visible_sector_roots(m_sectors, m_portals, m_visuals.size(), camera_sector, view_projection, camera_position, roots, &openings))
        return false;
    append_unsectored_level_roots(m_roots, m_sectors, m_visuals.size(), roots);
    openings.resize(roots.size(), { -1.f, -1.f, 1.f, 1.f });
    return true;
}

void GpuLevel::all_level_roots(xr_vector<uint32_t>& roots) const
{
    roots.clear();
    xr_vector<uint8_t> added(m_visuals.size(), 0);
    const auto add = [&](uint32_t root)
    {
        if (root < m_visuals.size() && !added[root])
        {
            roots.push_back(root);
            added[root] = 1;
        }
    };
    for (uint32_t root : m_roots)
        add(root);
    for (const LevelSector& sector : m_sectors)
        add(sector.root);
}

bool GpuLevel::retire_completed_uploads()
{
    if (m_device)
        collect_completed_buffer_uploads(m_device, m_pool, m_upload, m_pending);
    return m_pending.empty();
}

void GpuLevel::destroy()
{
    m_vsm_caster_scene.reset();
    m_draw_failures.report_repeats(
        [](const xr_string& key, uint64_t count)
        {
            Msg("! [renderer-vulkan] file=$level$/level.geom repeated draw failure %s occurrences=%llu", key.c_str(), static_cast<unsigned long long>(count));
        });
    m_draw_failures.clear();
    ++m_revision;
    if (m_device)
        wait_for_buffer_uploads(m_device, m_pool, m_upload, m_pending);
    m_ray_scene.destroy();
    m_visual_indices.clear();
    m_visual_objects.clear();
    if (m_textures && m_pass)
        for (const Mesh& mesh : m_meshes)
        {
            if (!mesh.owns_material || !mesh.material)
                continue;
            if (mesh.lod_atlas)
                m_textures->release_lightmapped_material(mesh.material, *m_pass);
            else if (mesh.surface || mesh.terrain || mesh.single_detail || mesh.environment)
                m_textures->release_terrain_material(mesh.material, *m_pass);
            else if (mesh.lightmapped)
                m_textures->release_lightmapped_material(mesh.material, *m_pass);
            else
                m_textures->release_material(mesh.material, *m_pass);
        }
    if (m_textures && m_pass)
        for (const Mesh& mesh : m_detail_meshes)
            if (mesh.surface || mesh.single_detail)
                m_textures->release_terrain_material(mesh.material, *m_pass);
            else
                m_textures->release_material(mesh.material, *m_pass);
    m_cluster_visibility.destroy();
    m_meshes.clear();
    m_mesh_geometry_bytes = 0;
    m_geometry_batches.clear();
    m_shadow_groups.clear();
    for (auto& commands : m_shadow_commands)
        commands.destroy();
    m_visibility_draw_entries.destroy();
    for (auto& entries : m_visibility_frame_entries)
        entries.destroy();
    m_visibility_dynamic_entries.clear();
    m_visibility_matrix_ranges.clear();
    m_visibility_draw_ranges.clear();
    m_visibility_textures.clear();
    m_visibility_cubemaps.clear();
    m_ray_batches.clear();
    m_ray_texture_matrices.clear();
    m_ray_texture_names.clear();
    m_ray_diffuse_texture_names.clear();
    m_ray_diffuse_texture_linear.clear();
    m_water_surface = {};
    m_has_water = false;
    m_detail_cull.reset();
    m_detail_generate.reset();
    m_detail_cell_cull.reset();
    m_detail_bend.reset();
    m_detail_interaction.reset();
    m_detail_interaction_pool.reset();
    m_detail_interaction_failed = false;
    m_detail_generation_camera = {};
    m_detail_gpu_generation_failed = m_detail_cache_gpu_only = false;
    m_detail_generation_frames = {};
    m_detail_streaming_origin.reset();
    m_detail_generation_prototypes.destroy();
    m_detail_ground_generation = 0;
    m_detail_ground_cache.clear();
    m_detail_generation_cells.clear();
    m_detail_generation_triangles.clear();
    m_detail_generation_params = {};
    m_detail_ground_cell_count = 0;
    for (auto& batches : m_gpu_detail_batches)
        batches.clear();
    m_gpu_detail_recorded = {};
    m_detail_meshes.clear();
    m_details = {};
    m_detail_cache.clear();
    m_detail_shadow_cache.clear();
    for (auto& batch : m_detail_shadow_batches)
    {
        batch.instances.destroy();
        for (auto& ranges : batch.ranges)
            ranges.clear();
        batch.count = 0;
    }
    m_visible_details.clear();
    for (auto& buffers : m_detail_batches)
        buffers.clear();
    for (auto& buffer : m_transparent_detail_instances)
        buffer.destroy();
    for (auto& draws : m_transparent_detail_draws)
        draws.clear();
    m_detail_signatures.fill(0);
    m_visuals.clear();
    m_cull_bounds.clear();
    m_cull_wind_extents.clear();
    m_visual_phases.clear();
    m_visual_priorities.clear();
    m_roots.clear();
    m_sectors.clear();
    m_portals.clear();
    m_pending.clear();
    m_device = VK_NULL_HANDLE;
    m_profile = LevelGameProfile::Unknown;
    m_pool = VK_NULL_HANDLE;
    m_upload = {};
    m_textures = nullptr;
    m_pass = nullptr;
}
} // namespace xray::render::vulkan
