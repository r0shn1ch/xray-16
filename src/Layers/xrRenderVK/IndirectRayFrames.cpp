#include "IndirectRayFrames.h"
#include "xrCommon/xr_string.h"
#include "NvrhiCommands.h"
#include "IndirectRadianceShaders.h"
#include "IndirectLocalShaders.h"
#include "RestirGIShaders.h"
#include "WorldRadianceCacheShaders.h"
#include "ReferencePathTracePass.h"
#include "LightingLimits.h"
#include "FrameImageGraph.h"
#include "xrCommon/xr_vector.h"
#include "xrCommon/xr_smart_pointers.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace xray::render::vulkan
{
namespace
{
constexpr uint32_t WORLD_RADIANCE_CACHE_CAPACITY = 32768;

struct WorldRadianceCacheCellLayout
{
    uint32_t state{};
    int32_t cell_x{}, cell_y{}, cell_z{};
    uint32_t normal_class{}, sample_count{}, last_frame{}, cell_level{};
    float radiance_r{}, radiance_g{}, radiance_b{}, radiance_padding{};
    float normal_x{}, normal_y{}, normal_z{}, normal_padding{};
    float direction_r_x{}, direction_r_y{}, direction_r_z{}, direction_r_padding{};
    float direction_g_x{}, direction_g_y{}, direction_g_z{}, direction_g_padding{};
    float direction_b_x{}, direction_b_y{}, direction_b_z{}, direction_b_padding{};
    float second_order_r[5]{};
    float second_order_g[5]{};
    float second_order_b[5]{};
};

static_assert(sizeof(WorldRadianceCacheCellLayout) == 172);

uint32_t world_cache_signature(const LevelRayScene& scene, const float* sun_direction_distance, const float* sky_color, const float* sun_color,
    const xr_vector<IndirectLocalLight>& local_lights)
{
    uint32_t hash = 2166136261u;
    const auto mix = [](uint32_t& target, uint32_t value)
    {
        target = (target ^ value) * 16777619u;
    };
    const auto quantize = [](float value, float scale)
    {
        if (!std::isfinite(value))
            return 0x7fc00000u;
        const double scaled = std::clamp(double(value) * scale, double(std::numeric_limits<int32_t>::min()), double(std::numeric_limits<int32_t>::max()));
        return static_cast<uint32_t>(static_cast<int32_t>(std::llround(scaled)));
    };

    const VkDeviceAddress scene_address = scene.address();
    mix(hash, static_cast<uint32_t>(scene_address));
    mix(hash, static_cast<uint32_t>(scene_address >> 32));
    for (uint32_t axis = 0; axis < 3; ++axis)
    {
        mix(hash, quantize(sun_direction_distance[axis], 512.f));
        mix(hash, quantize(sky_color[axis], 16.f));
        mix(hash, quantize(sun_color[axis], 16.f));
    }

    // Light order can change as the renderer builds its visible-light list, so
    // fold each light independently and combine the hashes commutatively.
    uint32_t light_xor = 0;
    uint32_t light_sum = 0;
    for (const IndirectLocalLight& light : local_lights)
    {
        uint32_t light_hash = 2166136261u;
        for (uint32_t axis = 0; axis < 3; ++axis)
        {
            mix(light_hash, quantize(light.position_range[axis], 0.25f)); // 4 m spatial bins
            mix(light_hash, quantize(light.direction_cone[axis], 16.f));
            mix(light_hash, quantize(light.color_type[axis], 16.f));
            mix(light_hash, quantize(light.spot_right[axis], 16.f));
        }
        mix(light_hash, quantize(light.position_range[3], 0.25f));
        mix(light_hash, quantize(light.direction_cone[3], 32.f));
        mix(light_hash, quantize(light.color_type[3], 1.f));
        mix(light_hash, quantize(light.spot_right[3], 16.f));
        mix(light_hash, light.projection_slot);
        light_xor ^= light_hash;
        light_sum += light_hash * 0x9e3779b9u;
    }
    mix(hash, static_cast<uint32_t>(local_lights.size()));
    mix(hash, light_xor);
    mix(hash, light_sum);
    return hash ? hash : 1u;
}
} // namespace

bool IndirectRayFrames::initialize(VkDevice device, PFN_vkGetDeviceProcAddr get, VkExtent2D extent, const xr_vector<VkImageView>& depth,
    const xr_vector<VkImageView>& normal, VkSampler sampler, const VkPhysicalDeviceProperties& properties, const VkPhysicalDeviceMemoryProperties& memory,
    const BufferResourceDispatch& buffers, const BindlessTextureTable& alpha_textures, const RaySurfacePass& surfaces,
    const VkPhysicalDeviceDescriptorIndexingProperties& indexing, VkPipelineCache cache, xr_string& error,
    const xr_vector<VkImage>& depth_images, const xr_vector<VkImage>& normal_images, const xr_vector<VkImageView>& albedo_views,
    const xr_vector<VkImageView>& surface_views, const xr_vector<VkImage>& albedo_images, const xr_vector<VkImage>& surface_images,
    const FrameImageSharing* sharing, bool reconstruct_normals)
{
    destroy();
    const uint64_t pixels = uint64_t(extent.width) * extent.height;
    const uint64_t groups = (pixels + 63) / 64;
    const uint64_t groups_x = groups < 65535 ? groups : 65535;
    const uint64_t groups_y = groups_x ? (groups + groups_x - 1) / groups_x : 0;
    const auto* materials = surfaces.material_textures();
    if (!device ||
        !get ||
        !sampler ||
        !materials ||
        !pixels ||
        pixels > UINT32_MAX ||
        depth.empty() ||
        depth.size() > 16 ||
        depth.size() != normal.size() ||
        pixels > properties.limits.maxStorageBufferRange / sizeof(RayQueryInput) ||
        pixels > properties.limits.maxStorageBufferRange / sizeof(RayQueryHit) ||
        pixels > properties.limits.maxStorageBufferRange / sizeof(RaySurface) ||
        pixels > properties.limits.maxStorageBufferRange / (sizeof(float) * 4) ||
        pixels > properties.limits.maxStorageBufferRange / sizeof(RestirGIReservoir) ||
        properties.limits.maxPerStageDescriptorStorageBuffers < 7 ||
        properties.limits.maxDescriptorSetStorageBuffers < 7 ||
        properties.limits.maxPerStageDescriptorSampledImages < 4 ||
        properties.limits.maxDescriptorSetSampledImages < 4 ||
        properties.limits.maxPerStageDescriptorSamplers < 4 ||
        properties.limits.maxDescriptorSetSamplers < 4 ||
        groups_x > properties.limits.maxComputeWorkGroupCount[0] ||
        groups_y > properties.limits.maxComputeWorkGroupCount[1] ||
        (uint64_t(extent.width) + 7) / 8 > properties.limits.maxComputeWorkGroupCount[0] ||
        (uint64_t(extent.height) + 7) / 8 > properties.limits.maxComputeWorkGroupCount[1] ||
        depth_images.size() != normal_images.size() ||
        (!depth_images.empty() &&
            (depth_images.size() != depth.size() ||
                std::any_of(
                    depth_images.begin(), depth_images.end(),
                    [](VkImage image)
                    {
                        return image == VK_NULL_HANDLE;
                    }) ||
                std::any_of(
                    normal_images.begin(), normal_images.end(),
                    [](VkImage image)
                    {
                        return image == VK_NULL_HANDLE;
                    }))) ||
        albedo_views.size() != surface_views.size() ||
        albedo_images.size() != surface_images.size() ||
        (!albedo_views.empty() &&
            (albedo_views.size() != depth.size() ||
                std::any_of(
                    albedo_views.begin(), albedo_views.end(),
                    [](VkImageView view)
                    {
                        return view == VK_NULL_HANDLE;
                    }) ||
                std::any_of(
                    surface_views.begin(), surface_views.end(),
                    [](VkImageView view)
                    {
                        return view == VK_NULL_HANDLE;
                    }))) ||
        (!albedo_images.empty() &&
            (albedo_images.size() != depth.size() ||
                std::any_of(
                    albedo_images.begin(), albedo_images.end(),
                    [](VkImage image)
                    {
                        return image == VK_NULL_HANDLE;
                    }) ||
                std::any_of(
                    surface_images.begin(), surface_images.end(),
                    [](VkImage image)
                    {
                        return image == VK_NULL_HANDLE;
                    }))) ||
        (albedo_views.empty() != albedo_images.empty()) ||
        (!albedo_images.empty() && depth_images.empty()))
    {
        error = "indirect ray extent exceeds device limits";
        return false;
    }
    m_cmd_pipeline_barrier = reinterpret_cast<PFN_vkCmdPipelineBarrier>(get(device, "vkCmdPipelineBarrier"));
    m_cmd_fill_buffer = reinterpret_cast<PFN_vkCmdFillBuffer>(get(device, "vkCmdFillBuffer"));
    if (!m_cmd_pipeline_barrier || !m_cmd_fill_buffer)
    {
        error = "indirect frame graph requires vkCmdPipelineBarrier";
        destroy();
        return false;
    }
    m_extent = extent;
    m_material_texture_capacity = materials->capacity();
    m_depth_images.assign(depth_images.begin(), depth_images.end());
    m_normal_images.assign(normal_images.begin(), normal_images.end());
    m_normal_views.assign(normal.begin(), normal.end());
    m_albedo_views.assign(albedo_views.begin(), albedo_views.end());
    m_surface_views.assign(surface_views.begin(), surface_views.end());
    m_albedo_images.assign(albedo_images.begin(), albedo_images.end());
    m_surface_images.assign(surface_images.begin(), surface_images.end());
    m_sharing = sharing ? *sharing : FrameImageSharing{};
    m_local_shadows = properties.limits.maxPerStageDescriptorStorageBuffers >= 8 && properties.limits.maxDescriptorSetStorageBuffers >= 8;
    m_rays.resize(depth.size());
    m_hits.resize(depth.size());
    m_surfaces.resize(depth.size());
    m_primary_surfaces.resize(depth.size());
    m_sun_rays.resize(depth.size());
    m_sun_hits.resize(depth.size());
    if (m_local_shadows)
    {
        m_local_rays.resize(depth.size());
        m_local_hits.resize(depth.size());
    }
    m_radiance.resize(depth.size());
    m_restir_radiance.resize(depth.size());
    m_reservoir_history.resize(2);
    m_local_lights.resize(FrameContext::FRAMES_IN_FLIGHT);
    for (auto& buffer : m_local_lights)
        if (!buffer.initialize(device, XRAY_VK_MAX_LOCAL_LIGHTS * sizeof(IndirectLocalLight), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, memory, buffers, error))
        {
            destroy();
            return false;
        }
    if (uint64_t(WORLD_RADIANCE_CACHE_CAPACITY) * sizeof(WorldRadianceCacheCellLayout) > properties.limits.maxStorageBufferRange ||
        !m_world_radiance_cache.initialize(device, VkDeviceSize(WORLD_RADIANCE_CACHE_CAPACITY) * sizeof(WorldRadianceCacheCellLayout),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, memory, buffers, error) ||
        !m_world_cache_update_pass.initialize(device, get, FrameContext::FRAMES_IN_FLIGHT, 4, 16, properties.limits.maxStorageBufferRange, cache,
            world_radiance_cache_shaders::Update, sizeof(world_radiance_cache_shaders::Update), error, buffers.nvrhi_device))
    {
        if (error.empty())
            error = "world radiance cache exceeds device limits";
        destroy();
        return false;
    }
    m_world_cache_clear_pending = true;
    for (auto& buffer : m_reservoir_history)
        if (!buffer.initialize(device, pixels * sizeof(RestirGIReservoir), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, memory,
                buffers, error))
        {
            destroy();
            return false;
        }
    const uint32_t projection_capacity = std::min(8u, alpha_textures.capacity());
    // Secondary hits use the same material indices as surface reconstruction.
    // The compact alpha table only describes cutouts for visibility queries.
    const uint64_t sampled = uint64_t(materials->capacity()) + projection_capacity + 1u;
    constexpr uint32_t storage_buffers = 9;
    m_path_trace_enabled = properties.limits.maxPerStageDescriptorStorageBuffers >= storage_buffers &&
        properties.limits.maxDescriptorSetStorageBuffers >= storage_buffers &&
        properties.limits.maxBoundDescriptorSets >= 3 &&
        indexing.maxPerStageDescriptorUpdateAfterBindStorageBuffers >= storage_buffers &&
        indexing.maxDescriptorSetUpdateAfterBindStorageBuffers >= storage_buffers &&
        sampled <= indexing.maxPerStageDescriptorUpdateAfterBindSampledImages &&
        sampled <= indexing.maxDescriptorSetUpdateAfterBindSampledImages &&
        sampled <= indexing.maxPerStageDescriptorUpdateAfterBindSamplers &&
        sampled <= indexing.maxDescriptorSetUpdateAfterBindSamplers &&
        sampled + storage_buffers + 1u <= indexing.maxPerStageUpdateAfterBindResources &&
        pixels <= properties.limits.maxStorageBufferRange / sizeof(ReferencePathTraceHistoryCell);
    if (m_path_trace_enabled)
    {
        m_path_trace_history.resize(2);
        bool allocated = true;
        for (auto& history : m_path_trace_history)
            if (!history.initialize(device, pixels * sizeof(ReferencePathTraceHistoryCell), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, memory, buffers, error))
            {
                allocated = false;
                break;
            }
        if (!allocated)
        {
            for (auto& history : m_path_trace_history)
                history.destroy();
            m_path_trace_history.clear();
            m_path_trace_enabled = false;
            error.clear();
        }
    }
    xr_vector<BufferResource*> outputs;
    for (size_t i = 0; i < depth.size(); ++i)
    {
        const auto storage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        const auto device_local = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        if (!m_rays[i].initialize(device, pixels * sizeof(RayQueryInput), storage, device_local, memory, buffers, error) ||
            !m_hits[i].initialize(device, pixels * sizeof(RayQueryHit), storage, device_local, memory, buffers, error) ||
            !m_sun_rays[i].initialize(device, pixels * sizeof(RayQueryInput), storage | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, device_local, memory, buffers, error) ||
            !m_sun_hits[i].initialize(device, pixels * sizeof(RayQueryHit), storage, device_local, memory, buffers, error) ||
            (m_local_shadows && !m_local_rays[i].initialize(device, pixels * sizeof(RayQueryInput), storage, device_local, memory, buffers, error)) ||
            (m_local_shadows && !m_local_hits[i].initialize(device, pixels * sizeof(RayQueryHit), storage, device_local, memory, buffers, error)) ||
            !m_radiance[i].initialize(device, pixels * sizeof(float) * 4, storage | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, device_local, memory, buffers, error) ||
            !m_restir_radiance[i].initialize(device, pixels * sizeof(float) * 4, storage | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, device_local, memory, buffers, error) ||
            !m_primary_surfaces[i].initialize(device, pixels * sizeof(uint32_t) * 2, storage, device_local, memory, buffers, error) ||
            !m_surfaces[i].initialize(device, pixels * sizeof(RaySurface), storage | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, device_local, memory, buffers, error))
        {
            destroy();
            return false;
        }
        outputs.push_back(&m_rays[i]);
    }
    xr_vector<BufferResource*> primary_surface_outputs;
    for (auto& buffer : m_primary_surfaces)
        primary_surface_outputs.push_back(&buffer);
    m_compute_device = buffers.nvrhi_device;
    if (!m_generator.initialize(device, get, extent, depth, normal, sampler, outputs, cache, error, RayGeneratePass::Mode::Indirect, primary_surface_outputs,
            m_compute_device, reconstruct_normals) ||
        !m_queries.initialize(device, get, FrameContext::FRAMES_IN_FLIGHT, cache, alpha_textures, error, m_compute_device) ||
        !m_sun_generator.initialize(device, get, FrameContext::FRAMES_IN_FLIGHT, properties.limits.maxStorageBufferRange, cache, error, m_compute_device) ||
        !m_sun_queries.initialize(device, get, FrameContext::FRAMES_IN_FLIGHT, cache, alpha_textures, error, m_compute_device) ||
        (m_local_shadows &&
            !m_local_generator.initialize(device, get, FrameContext::FRAMES_IN_FLIGHT, 3, 16, properties.limits.maxStorageBufferRange, cache,
                indirect_local_shaders::Generate, sizeof(indirect_local_shaders::Generate), error, buffers.nvrhi_device)) ||
        (m_local_shadows && !m_local_queries.initialize(device, get, FrameContext::FRAMES_IN_FLIGHT, cache, alpha_textures, error, m_compute_device)))
    {
        destroy();
        return false;
    }
    const xr_vector<StorageComputePass::Binding> restir_bindings{
        { 0,         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER },
        { 1,         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER },
        { 2,         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER },
        { 3,         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER },
        { 4,         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER },
        { 5,         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER },
        { 6, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER },
        { 7, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER },
        { 8, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER },
        { 9, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER }
    };
    if (!m_restir_spatial_pass.initialize(device, get, FrameContext::FRAMES_IN_FLIGHT, restir_bindings, 20, properties.limits.maxStorageBufferRange, 0, cache,
            restir_gi_shaders::Spatial, sizeof(restir_gi_shaders::Spatial), error, {}, buffers.nvrhi_device))
    {
        destroy();
        return false;
    }
    reset_reservoir_history();
    const uint32_t capacity = projection_capacity;
    for (uint32_t slot = 0; slot < FrameContext::FRAMES_IN_FLIGHT && capacity; ++slot)
    {
        auto table = xr_make_unique<BindlessTextureTable>();
        if (!table->initialize(device, get, capacity, error, 0, m_compute_device))
        {
            m_projection_tables.clear();
            break;
        }
        m_projection_tables.push_back(std::move(table));
    }
    if (m_path_trace_enabled &&
        !m_reference_path_trace_pass.initialize(device, get, FrameContext::FRAMES_IN_FLIGHT, properties.limits.maxStorageBufferRange, cache, *materials,
            m_projection_tables.empty() ? VK_NULL_HANDLE : m_projection_tables[0]->layout(), error, m_compute_device))
    {
        m_reference_path_trace_pass.destroy();
        for (auto& history : m_path_trace_history)
            history.destroy();
        m_path_trace_history.clear();
        m_path_trace_enabled = false;
        error.clear();
    }
    xr_vector<StorageComputePass::Binding> layout;
    for (uint32_t binding = 0; binding < (m_local_shadows ? 7u : 6u); ++binding)
        layout.push_back({ binding, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER });
    layout.push_back({ 7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER });
    if (!m_projection_tables.empty())
    {
        const uint32_t* code = m_local_shadows ? indirect_radiance_shaders::EvaluateProjection : indirect_radiance_shaders::EvaluateProjectionUnshadowed;
        const size_t size =
            m_local_shadows ? sizeof(indirect_radiance_shaders::EvaluateProjection) : sizeof(indirect_radiance_shaders::EvaluateProjectionUnshadowed);
        if (!m_radiance_pass.initialize(device, get, FrameContext::FRAMES_IN_FLIGHT, layout, 48, properties.limits.maxStorageBufferRange, 0, cache, code, size,
                error, m_projection_tables[0]->layout(), buffers.nvrhi_device))
            m_projection_tables.clear();
    }
    if (m_projection_tables.empty() &&
        !m_radiance_pass.initialize(device, get, FrameContext::FRAMES_IN_FLIGHT, layout, 48, properties.limits.maxStorageBufferRange, 0, cache,
            m_local_shadows ? indirect_radiance_shaders::Evaluate : indirect_radiance_shaders::EvaluateUnshadowed,
            m_local_shadows ? sizeof(indirect_radiance_shaders::Evaluate) : sizeof(indirect_radiance_shaders::EvaluateUnshadowed), error, {}, buffers.nvrhi_device))
    {
        destroy();
        return false;
    }
    error.clear();
    return true;
}

bool IndirectRayFrames::attach_output(VkDevice device, PFN_vkGetDeviceProcAddr get, const xr_vector<VkImage>& images, const xr_vector<VkImageView>& views,
    VkPipelineCache cache, xr_string& error)
{
    release_output();
    if (images.size() != m_radiance.size() || views.size() != m_radiance.size() || images.empty())
    {
        error = "indirect output image count does not match frame resources";
        return false;
    }
    xr_vector<BufferResource*> buffers;
    for (auto& buffer : m_restir_radiance)
        buffers.push_back(&buffer);
    if (!m_image_resolve.initialize(device, get, m_extent, images, views, buffers, cache, error, RayVisibilityPass::Mode::IndirectRadiance, m_compute_device))
        return false;
    m_output_layouts.assign(images.size(), VK_IMAGE_LAYOUT_UNDEFINED);
    m_output_views.assign(views.begin(), views.end());
    return true;
}

bool IndirectRayFrames::prepare_output(VkPhysicalDevice physical, VkDevice device, PFN_vkGetDeviceProcAddr get, const FrameDispatch& dispatch,
    FrameImagePool& pool, VkPipelineCache cache, xr_string& error)
{
    if (!physical || !device || !get || !dispatch.get_format_properties || !dispatch.create_image_view || !dispatch.destroy_image_view || m_restir_radiance.empty())
    {
        error = "indirect image creation requires initialized frame resources";
        return false;
    }
    VkFormatProperties properties{};
    dispatch.get_format_properties(physical, VK_FORMAT_R16G16B16A16_SFLOAT, &properties);
    const VkFormatFeatureFlags required = VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
    if ((properties.optimalTilingFeatures & required) != required)
    {
        error = "indirect output requires sampled and storage RGBA16F images";
        return false;
    }
    xr_vector<VkImage> images(m_restir_radiance.size());
    xr_vector<VkImageView> views(m_restir_radiance.size());
    const auto discard = [&]
    {
        for (VkImageView view : views)
            if (view)
                dispatch.destroy_image_view(device, view, nullptr);
        for (VkImage image : images)
            if (image)
                pool.release(image);
    };
    VkImageCreateInfo info{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
    info.imageType = VK_IMAGE_TYPE_2D;
    info.format = VK_FORMAT_R16G16B16A16_SFLOAT;
    info.extent = { m_extent.width, m_extent.height, 1 };
    info.mipLevels = info.arrayLayers = 1;
    info.samples = VK_SAMPLE_COUNT_1_BIT;
    info.tiling = VK_IMAGE_TILING_OPTIMAL;
    info.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    m_sharing.apply(info);
    for (size_t i = 0; i < images.size(); ++i)
    {
        if (!pool.acquire(info, images[i], error, ImageOwner::History))
        {
            discard();
            return false;
        }
        VkImageViewCreateInfo view{ VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
        view.image = images[i];
        view.viewType = VK_IMAGE_VIEW_TYPE_2D;
        view.format = info.format;
        view.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        if (dispatch.create_image_view(device, &view, nullptr, &views[i]) != VK_SUCCESS)
        {
            error = "indirect output image view creation failed";
            discard();
            return false;
        }
    }
    if (!attach_output(device, get, images, views, cache, error))
    {
        discard();
        return false;
    }
    m_output_device = device;
    m_destroy_output_view = dispatch.destroy_image_view;
    m_output_pool = &pool;
    m_owned_images.assign(images.begin(), images.end());
    error.clear();
    return true;
}

bool IndirectRayFrames::record(const FrameRecordingContext& frame, const LevelRayScene& scene, RaySurfacePass& surface_pass,
    const float* inverse_view_projection, float max_distance, uint32_t seed, const float* sun_direction_distance, const float* sky_color,
    const float* sun_color, const xr_vector<IndirectLocalLight>& local_lights, xr_string& error, const xr_vector<VkImageView>& projections,
    VkSampler projection_sampler, VkImageView motion_view, bool motion_history_valid, bool temporal_history_valid, VkImage motion_image,
    bool motion_has_previous_depth, const std::function<bool(const FrameRecordingContext&)>& temporal_resolve)
{
    m_path_trace_history_reused = false;
    if (!frame.command_buffer ||
        frame.image_index >= m_rays.size() ||
        !inverse_view_projection ||
        !(max_distance > 0.f) ||
        !scene.address() ||
        !sun_direction_distance ||
        !sky_color ||
        !sun_color ||
        frame.frame_index >= m_local_lights.size() ||
        local_lights.size() > XRAY_VK_MAX_LOCAL_LIGHTS ||
        !projection_sampler ||
        !motion_view ||
        (temporal_resolve && (!motion_image || m_output_layouts.empty())))
    {
        error = "invalid indirect ray recording request";
        return false;
    }
    const uint32_t current_world_cache_signature = world_cache_signature(scene, sun_direction_distance, sky_color, sun_color, local_lights);
    if (m_world_cache_signature != current_world_cache_signature)
    {
        m_world_cache_signature = current_world_cache_signature;
        m_world_cache_clear_pending = true;
    }
    FrameRecordingContext reduced_frame = frame;
    reduced_frame.extent = m_extent;
    const FrameImageSharing frame_sharing = frame_image_sharing(frame.graphics_queue_family, frame.compute_queue_family);
    const bool sharing_matches_frame = m_sharing.mode == frame_sharing.mode && m_sharing.queue_families == frame_sharing.queue_families;
    // The RTGI graph reads global bindless alpha textures and the ray scene's
    // acceleration-structure backing buffers, which are not imported into this
    // graph for ownership transfers. Keep those accesses on the graphics
    // family until those external resources are created for concurrent sharing.
    const bool compute_inputs_are_queue_shareable = frame.graphics_queue_family != VK_QUEUE_FAMILY_IGNORED &&
        frame.compute_queue_family != VK_QUEUE_FAMILY_IGNORED &&
        frame.compute_queue_family == frame.graphics_queue_family &&
        (frame.compute_queue_flags & VK_QUEUE_COMPUTE_BIT) != 0;
    const bool use_generated_compute = frame.submission_graph &&
        frame.compute_submission_pass != FrameSubmissionGraph::INVALID_PASS &&
        frame.graphics_prepass_pass != FrameSubmissionGraph::INVALID_PASS &&
        frame.graphics_continuation_pass != FrameSubmissionGraph::INVALID_PASS &&
        frame.request_submission_command_buffer &&
        sharing_matches_frame &&
        compute_inputs_are_queue_shareable;
    const FrameSubmissionGraph::Queue recording_queue = use_generated_compute ? FrameSubmissionGraph::Queue::Compute : frame.command_queue;
    FrameRecordingContext recording_frame = frame;
    float constants[4]{ 0.f, float(m_extent.width), float(m_extent.height), max_distance };
    static_assert(sizeof(seed) == sizeof(constants[0]));
    std::memcpy(&constants[0], &seed, sizeof(seed));
    const uint32_t count = m_extent.width * m_extent.height;
    auto& rays = m_rays[frame.image_index];
    auto& hits = m_hits[frame.image_index];
    auto& light_buffer = m_local_lights[frame.frame_index];
    TableBinding projection_set;
    if (!m_projection_tables.empty())
    {
        auto& table = *m_projection_tables[frame.frame_index];
        if (projections.size() > table.capacity() || (!projections.empty() && !projection_sampler))
        {
            error = "invalid indirect projection textures";
            return false;
        }
        for (size_t index = 0; index < projections.size(); ++index)
            if (!table.write(static_cast<uint32_t>(index), projections[index], projection_sampler, error))
                return false;
        for (const auto& light : local_lights)
            if (light.projection_slot != UINT32_MAX && light.projection_slot >= projections.size())
            {
                error = "indirect light projection slot is out of bounds";
                return false;
            }
        projection_set = table.binding();
    }
    if (!local_lights.empty() && !light_buffer.write(0, local_lights.data(), local_lights.size() * sizeof(IndirectLocalLight), error))
        return false;
    m_reservoir_output_index = m_reservoir_history_valid ? (m_reservoir_history_index ^ 1u) : 0u;
    const uint32_t reservoir_input_index = m_reservoir_output_index ^ 1u;

    struct Constants
    {
        float sky[4], sun[4];
        uint32_t count, groups_x, light_count, seed;
    } parameters{};

    std::memcpy(parameters.sky, sky_color, sizeof(float) * 3);
    parameters.sky[3] = m_path_trace_enabled ? 1.f : 0.f;
    std::memcpy(parameters.sun, sun_color, sizeof(float) * 3);
    const uint32_t groups = static_cast<uint32_t>((uint64_t(count) + 63) / 64);
    parameters.count = count;
    parameters.light_count = static_cast<uint32_t>(local_lights.size());
    parameters.seed = seed;
    parameters.groups_x = groups < 65535u ? groups : 65535u;
    const auto info = [](const BufferResource& buffer)
    {
        return VkDescriptorBufferInfo{ buffer.handle(), 0, buffer.size() };
    };
    xr_vector<VkDescriptorBufferInfo> buffers{ info(rays), info(m_surfaces[frame.image_index]), info(m_sun_rays[frame.image_index]),
        info(m_sun_hits[frame.image_index]), info(m_radiance[frame.image_index]), info(light_buffer) };
    if (m_local_shadows)
        buffers.push_back(info(m_local_hits[frame.image_index]));
    buffers.push_back(info(m_world_radiance_cache));

    FrameImageGraph graph(recording_queue);
    ImageStateTracker image_states;
    using GraphBuffer = FrameImageGraph::BufferResource;
    const auto import_device_buffer = [&](const BufferResource& buffer, GraphBuffer& resource)
    {
        return graph.import_buffer(buffer.handle(), 0, buffer.size(), BufferUse::AllCommandsReadWrite, resource, error, FrameSubmissionGraph::Queue::Graphics,
            frame.previous_graphics_submission, buffer.sharing_mode(), buffer.sharing_queue_families());
    };
    GraphBuffer rays_resource, hits_resource, surfaces_resource, primary_surfaces_resource;
    GraphBuffer sun_rays_resource, sun_hits_resource, radiance_resource;
    GraphBuffer previous_reservoir_resource, output_reservoir_resource, resolved_radiance_resource;
    if (!import_device_buffer(rays, rays_resource) ||
        !import_device_buffer(hits, hits_resource) ||
        !import_device_buffer(m_surfaces[frame.image_index], surfaces_resource) ||
        !import_device_buffer(m_primary_surfaces[frame.image_index], primary_surfaces_resource) ||
        !import_device_buffer(m_sun_rays[frame.image_index], sun_rays_resource) ||
        !import_device_buffer(m_sun_hits[frame.image_index], sun_hits_resource) ||
        !import_device_buffer(m_radiance[frame.image_index], radiance_resource) ||
        !import_device_buffer(m_reservoir_history[reservoir_input_index], previous_reservoir_resource) ||
        !import_device_buffer(m_reservoir_history[m_reservoir_output_index], output_reservoir_resource) ||
        !import_device_buffer(m_restir_radiance[frame.image_index], resolved_radiance_resource))
        return false;
    const bool path_trace_history_valid = m_path_trace_enabled && motion_history_valid && m_reservoir_history_valid && motion_image != VK_NULL_HANDLE;
    m_path_trace_history_reused = path_trace_history_valid;
    GraphBuffer previous_path_trace_history_resource{}, next_path_trace_history_resource{};
    if (m_path_trace_enabled)
    {
        if ((path_trace_history_valid &&
                !graph.import_buffer(m_path_trace_history[reservoir_input_index].handle(), 0, m_path_trace_history[reservoir_input_index].size(),
                    BufferUse::AllCommandsReadWrite, previous_path_trace_history_resource, error, FrameSubmissionGraph::Queue::Graphics,
                    frame.previous_graphics_submission, m_path_trace_history[reservoir_input_index].sharing_mode(),
                    m_path_trace_history[reservoir_input_index].sharing_queue_families())) ||
            !graph.import_buffer(m_path_trace_history[m_reservoir_output_index].handle(), 0, m_path_trace_history[m_reservoir_output_index].size(),
                path_trace_history_valid ? BufferUse::AllCommandsReadWrite : BufferUse::Undefined, next_path_trace_history_resource, error,
                FrameSubmissionGraph::Queue::Graphics, frame.previous_graphics_submission, m_path_trace_history[m_reservoir_output_index].sharing_mode(),
                m_path_trace_history[m_reservoir_output_index].sharing_queue_families()))
            return false;
    }

    GraphBuffer world_cache_resource{};
    if (!graph.import_buffer(m_world_radiance_cache.handle(), 0, m_world_radiance_cache.size(),
            m_world_cache_clear_pending ? BufferUse::Undefined : BufferUse::AllCommandsReadWrite, world_cache_resource, error,
            FrameSubmissionGraph::Queue::Graphics, frame.previous_graphics_submission, m_world_radiance_cache.sharing_mode(),
            m_world_radiance_cache.sharing_queue_families()))
        return false;
    if (m_world_cache_clear_pending)
    {
        const auto clear_cache = graph.add_checked_pass("clear world radiance cache",
            [&](xr_string& pass_error)
            {
                pass_error.clear();
                rhi_commands::clearBuffer(m_cmd_fill_buffer, recording_frame.command_buffer, m_world_radiance_cache.handle(), m_world_radiance_cache.size());
                return true;
            });
        GraphBuffer cleared_cache;
        if (!graph.write_buffer(clear_cache, world_cache_resource, BufferUse::TransferDestination, cleared_cache, error))
            return false;
        world_cache_resource = cleared_cache;
    }

    GraphBuffer light_resource{};
    if (!local_lights.empty() && !graph.import_buffer(light_buffer.handle(), 0, light_buffer.size(), BufferUse::HostWrite, light_resource, error))
        return false;

    GraphBuffer local_rays_resource{}, local_hits_resource{};
    const bool use_local_shadow_rays = m_local_shadows &&
        std::any_of(local_lights.begin(), local_lights.end(),
            [](const IndirectLocalLight& light)
            {
                return light.color_type[3] >= INDIRECT_LOCAL_LIGHT_SHADOW_FLAG;
            });
    if (use_local_shadow_rays &&
        (!import_device_buffer(m_local_rays[frame.image_index], local_rays_resource) || !import_device_buffer(m_local_hits[frame.image_index], local_hits_resource)))
        return false;

    const auto import_geometry_image = [&](VkImage image, VkImageSubresourceRange range, FrameSubmissionGraph::Pass producer, FrameImageGraph::Resource& resource)
    {
        const uint64_t prior_submission = producer == FrameSubmissionGraph::INVALID_PASS ? frame.previous_graphics_submission : 0;
        return image_states.register_image(image, range, ImageUse::SampledGraphicsCompute, error) &&
            graph.import_image(image, range, resource, error, FrameSubmissionGraph::Queue::Graphics, prior_submission, m_sharing.mode, m_sharing.queue_families,
                ImageUse::SampledGraphicsCompute, producer);
    };
    FrameImageGraph::Resource depth_resource{}, normal_resource{}, motion_resource{};
    const bool have_primary_images = !m_depth_images.empty() && !m_normal_images.empty();
    if (have_primary_images)
    {
        const VkImageSubresourceRange depth_range{ VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 };
        const VkImageSubresourceRange normal_range{ VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        if (!import_geometry_image(m_depth_images[frame.image_index], depth_range, frame.graphics_prepass_pass, depth_resource) ||
            (m_normal_images != m_depth_images &&
                !import_geometry_image(m_normal_images[frame.image_index], normal_range, frame.graphics_prepass_pass, normal_resource)))
            return false;
    }
    if (motion_image != VK_NULL_HANDLE)
    {
        const VkImageSubresourceRange motion_range{ VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        if (!import_geometry_image(motion_image, motion_range, frame.geometry_motion_submission_pass, motion_resource))
            return false;
    }
    const bool material_inputs_valid = !m_albedo_views.empty() && !m_surface_views.empty() && !m_albedo_images.empty() && !m_surface_images.empty();
    FrameImageGraph::Resource albedo_resource{}, gbuffer_surface_resource{};
    if (material_inputs_valid)
    {
        const VkImageSubresourceRange color_range{ VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        if (!import_geometry_image(m_albedo_images[frame.image_index], color_range, frame.graphics_prepass_pass, albedo_resource) ||
            !import_geometry_image(m_surface_images[frame.image_index], color_range, frame.graphics_prepass_pass, gbuffer_surface_resource))
            return false;
    }

    const auto primary = graph.add_checked_pass("indirect primary ray generation",
        [&](xr_string& pass_error)
        {
            if (!m_generator.record(reduced_frame, inverse_view_projection, constants))
            {
                pass_error = "indirect primary ray generation failed";
                return false;
            }
            return true;
        });
    if (have_primary_images &&
        (!graph.read(primary, depth_resource, ImageUse::ComputeSampled, error) ||
            (m_normal_images != m_depth_images && !graph.read(primary, normal_resource, ImageUse::ComputeSampled, error))))
        return false;
    GraphBuffer generated_rays, generated_primary_surfaces;
    if (!graph.write_buffer(primary, rays_resource, BufferUse::ComputeWrite, generated_rays, error) ||
        !graph.write_buffer(primary, primary_surfaces_resource, BufferUse::ComputeWrite, generated_primary_surfaces, error))
        return false;

    const auto trace_primary = graph.add_checked_pass("indirect primary ray query",
        [&](xr_string& pass_error)
        {
            return m_queries.record(recording_frame.command_buffer, frame.frame_index, scene, rays, hits, count, pass_error);
        });
    if (!graph.read_buffer(trace_primary, generated_rays, BufferUse::ComputeRead, error))
        return false;
    GraphBuffer primary_hits;
    if (!graph.write_buffer(trace_primary, hits_resource, BufferUse::ComputeWrite, primary_hits, error))
        return false;

    const auto reconstruct = graph.add_checked_pass("indirect hit surface reconstruction",
        [&](xr_string& pass_error)
        {
            return surface_pass.record(recording_frame.command_buffer, frame.frame_index, scene, rays, hits, m_surfaces[frame.image_index], count, pass_error);
        });
    if (!graph.read_buffer(reconstruct, generated_rays, BufferUse::ComputeRead, error) ||
        !graph.read_buffer(reconstruct, primary_hits, BufferUse::ComputeRead, error))
        return false;
    GraphBuffer reconstructed_surfaces;
    if (!graph.write_buffer(reconstruct, surfaces_resource, BufferUse::ComputeWrite, reconstructed_surfaces, error))
        return false;

    const auto generate_sun = graph.add_checked_pass("indirect sun ray generation",
        [&](xr_string& pass_error)
        {
            return m_sun_generator.record(recording_frame.command_buffer, frame.frame_index, m_surfaces[frame.image_index], m_sun_rays[frame.image_index], count,
                sun_direction_distance, pass_error);
        });
    if (!graph.read_buffer(generate_sun, reconstructed_surfaces, BufferUse::ComputeRead, error))
        return false;
    GraphBuffer generated_sun_rays;
    if (!graph.write_buffer(generate_sun, sun_rays_resource, BufferUse::ComputeWrite, generated_sun_rays, error))
        return false;

    const auto trace_sun = graph.add_checked_pass("indirect sun ray query",
        [&](xr_string& pass_error)
        {
            return m_sun_queries
                .record(recording_frame.command_buffer, frame.frame_index, scene, m_sun_rays[frame.image_index], m_sun_hits[frame.image_index], count, pass_error);
        });
    if (!graph.read_buffer(trace_sun, generated_sun_rays, BufferUse::ComputeRead, error))
        return false;
    GraphBuffer traced_sun_hits;
    if (!graph.write_buffer(trace_sun, sun_hits_resource, BufferUse::ComputeWrite, traced_sun_hits, error))
        return false;

    GraphBuffer traced_local_hits{};
    if (use_local_shadow_rays)
    {
        const uint32_t local_parameters[]{ count, parameters.groups_x, parameters.light_count, seed };
        const xr_vector<VkDescriptorBufferInfo> local_buffers{ info(m_surfaces[frame.image_index]), info(light_buffer), info(m_local_rays[frame.image_index]) };
        const auto generate_local = graph.add_checked_pass("indirect local ray generation",
            [&, local_buffers, local_parameters](xr_string& pass_error)
            {
                return m_local_generator.record(recording_frame.command_buffer, frame.frame_index, local_buffers, local_parameters, parameters.groups_x,
                    (groups + parameters.groups_x - 1) / parameters.groups_x, pass_error);
            });
        if (!graph.read_buffer(generate_local, reconstructed_surfaces, BufferUse::ComputeRead, error) ||
            !graph.read_buffer(generate_local, light_resource, BufferUse::ComputeRead, error))
            return false;
        GraphBuffer generated_local_rays;
        if (!graph.write_buffer(generate_local, local_rays_resource, BufferUse::ComputeWrite, generated_local_rays, error))
            return false;

        const auto trace_local = graph.add_checked_pass("indirect local ray query",
            [&](xr_string& pass_error)
            {
                return m_local_queries.record(recording_frame.command_buffer, frame.frame_index, scene, m_local_rays[frame.image_index],
                    m_local_hits[frame.image_index], count, pass_error);
            });
        if (!graph.read_buffer(trace_local, generated_local_rays, BufferUse::ComputeRead, error) ||
            !graph.write_buffer(trace_local, local_hits_resource, BufferUse::ComputeWrite, traced_local_hits, error))
            return false;
    }

    const auto evaluate_radiance = graph.add_checked_pass("indirect radiance evaluation",
        [&](xr_string& pass_error)
        {
            if (!m_radiance_pass.record(recording_frame.command_buffer, frame.frame_index, buffers, &parameters, parameters.groups_x,
                    (groups + parameters.groups_x - 1) / parameters.groups_x, pass_error, projection_set))
            {
                if (pass_error.empty())
                    pass_error = "indirect radiance evaluation failed";
                return false;
            }
            return true;
        });
    if (!graph.read_buffer(evaluate_radiance, generated_rays, BufferUse::ComputeRead, error) ||
        !graph.read_buffer(evaluate_radiance, reconstructed_surfaces, BufferUse::ComputeRead, error) ||
        !graph.read_buffer(evaluate_radiance, generated_sun_rays, BufferUse::ComputeRead, error) ||
        !graph.read_buffer(evaluate_radiance, traced_sun_hits, BufferUse::ComputeRead, error) ||
        (!local_lights.empty() && !graph.read_buffer(evaluate_radiance, light_resource, BufferUse::ComputeRead, error)) ||
        (use_local_shadow_rays && !graph.read_buffer(evaluate_radiance, traced_local_hits, BufferUse::ComputeRead, error)) ||
        !graph.read_buffer(evaluate_radiance, world_cache_resource, BufferUse::ComputeRead, error))
        return false;
    GraphBuffer evaluated_radiance;
    if (!graph.write_buffer(evaluate_radiance, radiance_resource, BufferUse::ComputeWrite, evaluated_radiance, error))
        return false;

    ReferencePathTraceParameters path_trace_parameters{};
    std::memcpy(path_trace_parameters.sky, sky_color, sizeof(float) * 3);
    path_trace_parameters.sky[3] = static_cast<float>(m_extent.width);
    std::memcpy(path_trace_parameters.sun_direction_distance, sun_direction_distance, sizeof(float) * 4);
    std::memcpy(path_trace_parameters.sun_color, sun_color, sizeof(float) * 3);
    path_trace_parameters.dimensions[0] = count;
    path_trace_parameters.dimensions[1] = parameters.groups_x;
    path_trace_parameters.dimensions[2] = m_material_texture_capacity;
    path_trace_parameters.dimensions[3] = seed;
    path_trace_parameters.control[0] = 2;
    path_trace_parameters.control[1] = path_trace_history_valid ? (motion_has_previous_depth ? 3u : 1u) : 0u;
    path_trace_parameters.control[2] = 64;
    path_trace_parameters.control[3] = static_cast<uint32_t>(local_lights.size());
    path_trace_parameters.limits[0] = max_distance;
    path_trace_parameters.limits[1] = 0.01f;
    path_trace_parameters.limits[2] = 0.1f;
    path_trace_parameters.limits[3] = static_cast<float>(m_projection_tables.empty() ? 0u : projections.size());
    FrameImageGraph::BufferResource path_traced_radiance = evaluated_radiance;
    if (m_path_trace_enabled)
    {
        const auto path_trace = graph.add_checked_pass("diffuse reference path trace",
            [&](xr_string& pass_error)
            {
                return m_reference_path_trace_pass.record(recording_frame.command_buffer, frame.frame_index, scene, rays, m_surfaces[frame.image_index],
                    m_path_trace_history[reservoir_input_index], m_path_trace_history[m_reservoir_output_index], light_buffer, projection_set,
                    path_trace_history_valid ? motion_view : m_normal_views[frame.image_index], projection_sampler, m_radiance[frame.image_index],
                    path_trace_parameters, pass_error);
            });
        FrameImageGraph::BufferResource written_path_trace_history;
        if (!graph.read_buffer(path_trace, generated_rays, BufferUse::ComputeRead, error) ||
            !graph.read_buffer(path_trace, reconstructed_surfaces, BufferUse::ComputeRead, error) ||
            !(path_trace_history_valid ? graph.read_buffer(path_trace, previous_path_trace_history_resource, BufferUse::ComputeRead, error) : true) ||
            !graph.write_buffer(path_trace, next_path_trace_history_resource, BufferUse::ComputeWrite, written_path_trace_history, error) ||
            (path_trace_history_valid && !graph.read(path_trace, motion_resource, ImageUse::SampledGraphicsCompute, error)) ||
            (!local_lights.empty() && !graph.read_buffer(path_trace, light_resource, BufferUse::ComputeRead, error)) ||
            !graph.read_write_buffer(path_trace, evaluated_radiance, BufferUse::ComputeReadWrite, path_traced_radiance, error))
            return false;
    }

    const uint32_t cache_constants[]{ count, parameters.groups_x, seed, 0u };
    const xr_vector<VkDescriptorBufferInfo> cache_buffers{ info(m_surfaces[frame.image_index]), info(m_radiance[frame.image_index]), info(rays),
        info(m_world_radiance_cache) };
    const auto update_world_cache = graph.add_checked_pass("update world radiance cache",
        [&](xr_string& pass_error)
        {
            return m_world_cache_update_pass.record(recording_frame.command_buffer, frame.frame_index, cache_buffers, cache_constants, parameters.groups_x,
                (groups + parameters.groups_x - 1) / parameters.groups_x, pass_error);
        });
    FrameImageGraph::BufferResource next_world_cache;
    if (!graph.read_buffer(update_world_cache, reconstructed_surfaces, BufferUse::ComputeRead, error) ||
        !graph.read_buffer(update_world_cache, generated_rays, BufferUse::ComputeRead, error) ||
        !graph.read_buffer(update_world_cache, path_traced_radiance, BufferUse::ComputeRead, error) ||
        !graph.read_write_buffer(update_world_cache, world_cache_resource, BufferUse::ComputeReadWrite, next_world_cache, error))
        return false;

    const bool reuse_reservoir = temporal_history_valid && m_reservoir_history_valid && motion_image != VK_NULL_HANDLE;
    const uint32_t spatial_constants[]{ m_extent.width, m_extent.height, seed, reuse_reservoir ? (motion_has_previous_depth ? 3u : 1u) : 0u,
        material_inputs_valid ? 1u : 0u };
    const xr_vector<VkDescriptorBufferInfo> spatial_buffers{ info(m_radiance[frame.image_index]), info(m_primary_surfaces[frame.image_index]), info(rays),
        info(m_reservoir_history[reservoir_input_index]), info(m_reservoir_history[m_reservoir_output_index]), info(m_restir_radiance[frame.image_index]) };
    const VkImageView fallback_view = m_normal_views[frame.image_index];
    const xr_vector<VkDescriptorImageInfo> spatial_images{
        { projection_sampler,  material_inputs_valid ? m_albedo_views[frame.image_index] : fallback_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
        { projection_sampler,                                                             fallback_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
        { projection_sampler, material_inputs_valid ? m_surface_views[frame.image_index] : fallback_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
        // A statically used descriptor needs a readable layout even on the first frame.
        { projection_sampler,                             reuse_reservoir ? motion_view : fallback_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL }
    };
    const auto resample = graph.add_checked_pass("spatiotemporal ReSTIR GI",
        [&](xr_string& pass_error)
        {
            return m_restir_spatial_pass.record_mixed(recording_frame.command_buffer, frame.frame_index, spatial_buffers, spatial_images, spatial_constants,
                (m_extent.width + 7) / 8, (m_extent.height + 7) / 8, pass_error);
        });
    if (!graph.read_buffer(resample, path_traced_radiance, BufferUse::ComputeRead, error) ||
        !graph.read_buffer(resample, generated_primary_surfaces, BufferUse::ComputeRead, error) ||
        !graph.read_buffer(resample, generated_rays, BufferUse::ComputeRead, error) ||
        !graph.read_buffer(resample, previous_reservoir_resource, BufferUse::ComputeRead, error))
        return false;
    FrameImageGraph::BufferResource next_reservoir, next_radiance;
    if (!graph.write_buffer(resample, output_reservoir_resource, BufferUse::ComputeWrite, next_reservoir, error) ||
        !graph.write_buffer(resample, resolved_radiance_resource, BufferUse::ComputeWrite, next_radiance, error))
        return false;
    if (reuse_reservoir && !graph.read(resample, motion_resource, ImageUse::ComputeSampled, error))
        return false;
    if (material_inputs_valid &&
        (!graph.read(resample, albedo_resource, ImageUse::ComputeSampled, error) ||
            !graph.read(resample, normal_resource, ImageUse::ComputeSampled, error) ||
            !graph.read(resample, gbuffer_surface_resource, ImageUse::ComputeSampled, error)))
        return false;
    if (!m_output_layouts.empty())
    {
        const auto resolve = graph.add_checked_pass("resolve indirect radiance",
            [&](xr_string& pass_error)
            {
                if (!m_image_resolve.record(reduced_frame, m_output_layouts[frame.image_index]))
                {
                    pass_error = "indirect radiance image resolve failed";
                    return false;
                }
                // Generated compute may run after the graphics prepass. Record the
                // consumer on the producer's command buffer, after its image barrier.
                if (temporal_resolve && !temporal_resolve(recording_frame))
                {
                    pass_error = "indirect temporal resolve failed";
                    return false;
                }
                return true;
            });
        if (!graph.read_buffer(resolve, next_radiance, BufferUse::ComputeRead, error) ||
            (temporal_resolve && !graph.read(resolve, motion_resource, ImageUse::ComputeSampled, error)))
            return false;
    }
    if (use_generated_compute)
    {
        xr_vector<FrameImageGraph::QueueGroup> groups;
        xr_vector<FrameSubmissionGraph::Pass> submission_for_pass;
        const auto queue_family = [&](FrameSubmissionGraph::Queue queue)
        {
            if (queue == FrameSubmissionGraph::Queue::Compute)
                return frame.compute_queue_family;
            if (queue == FrameSubmissionGraph::Queue::Copy)
                return frame.copy_queue_family;
            return frame.graphics_queue_family;
        };
        if (!graph.generate_submission_groups(*frame.submission_graph, queue_family, groups, submission_for_pass, error))
            return false;
        FrameImageGraph::ExecutionState execution;
        if (!graph.begin_execution(execution, error))
            return false;
        const ImageStateDispatch state_dispatch{ m_cmd_pipeline_barrier };
        for (const FrameImageGraph::QueueGroup& group : groups)
        {
            if (group.queue != FrameSubmissionGraph::Queue::Compute ||
                group.passes.empty() ||
                group.submission == FrameSubmissionGraph::INVALID_PASS ||
                !frame.submission_graph->depends_on(group.submission, frame.graphics_prepass_pass, error) ||
                !frame.submission_graph->depends_on(frame.graphics_continuation_pass, group.submission, error))
                return false;
            VkCommandBuffer group_command = VK_NULL_HANDLE;
            if (!frame.request_submission_command_buffer(group.submission, group.queue, group_command, error))
                return false;
            recording_frame.command_buffer = group_command;
            recording_frame.command_queue = group.queue;
            recording_frame.command_queue_flags = frame.compute_queue_flags;
            reduced_frame.command_buffer = group_command;
            reduced_frame.command_queue = group.queue;
            reduced_frame.command_queue_flags = frame.compute_queue_flags;
            if (!graph.execute_group(group, group_command, image_states, execution, state_dispatch, error, frame.compute_queue_flags, frame.semaphore_handoff))
                return false;
        }
    }
    else if (!graph.execute(recording_frame.command_buffer, image_states, { m_cmd_pipeline_barrier }, error, frame.command_queue_flags, frame.semaphore_handoff,
                 frame.command_queue))
        return false;
    error.clear();
    return true;
}

void IndirectRayFrames::destroy()
{
    m_compute_device = nullptr;
    m_generator.destroy();
    m_queries.destroy();
    m_sun_generator.destroy();
    m_sun_queries.destroy();
    m_local_generator.destroy();
    m_local_queries.destroy();
    m_radiance_pass.destroy();
    m_reference_path_trace_pass.destroy();
    m_world_cache_update_pass.destroy();
    m_restir_spatial_pass.destroy();
    m_projection_tables.clear();
    release_output();
    m_rays.clear();
    m_hits.clear();
    m_surfaces.clear();
    m_primary_surfaces.clear();
    m_sun_rays.clear();
    m_sun_hits.clear();
    m_local_rays.clear();
    m_local_hits.clear();
    m_radiance.clear();
    m_restir_radiance.clear();
    m_reservoir_history.clear();
    for (auto& history : m_path_trace_history)
        history.destroy();
    m_path_trace_history.clear();
    m_world_radiance_cache.destroy();
    m_local_lights.clear();
    m_depth_images.clear();
    m_normal_images.clear();
    m_albedo_images.clear();
    m_surface_images.clear();
    m_normal_views.clear();
    m_albedo_views.clear();
    m_surface_views.clear();
    m_cmd_pipeline_barrier = nullptr;
    m_cmd_fill_buffer = nullptr;
    m_extent = {};
    m_local_shadows = false;
    m_path_trace_enabled = false;
    m_path_trace_history_reused = false;
    m_reservoir_history_index = m_reservoir_output_index = 0;
    m_material_texture_capacity = 0;
    m_reservoir_history_valid = false;
    m_sharing = {};
    m_world_cache_clear_pending = true;
    m_world_cache_signature = 0;
}

void IndirectRayFrames::release_output()
{
    m_image_resolve.destroy();
    if (m_output_device && m_destroy_output_view && m_output_pool)
        for (VkImageView view : m_output_views)
            if (view)
                m_destroy_output_view(m_output_device, view, nullptr);
    if (m_output_pool)
        for (VkImage image : m_owned_images)
            if (image)
                m_output_pool->release(image);
    m_output_layouts.clear();
    m_output_views.clear();
    m_owned_images.clear();
    m_output_device = VK_NULL_HANDLE;
    m_destroy_output_view = nullptr;
    m_output_pool = nullptr;
}
} // namespace xray::render::vulkan
