#include "xrCore/stdafx.h"
#include "xrCommon/xr_to_string.h"
#include "Fsr3Upscaler.h"
#include "NvrhiCommands.h"
#include "FsrMaskCapabilities.h"
#include "DeferredShaderFactory.h"
#include "ShaderModule.h"
#include "xrCommon/xr_vector.h"
#include "xrCommon/xr_smart_pointers.h"

#include "xrCore/log.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <tuple>
#include <utility>

#if defined(XR_PLATFORM_ANDROID) && (defined(XRAY_HAS_FSR3) || defined(XRAY_HAS_BETTER_FSR3))
namespace
{
// The FidelityFX Vulkan backend uses one device context for all its effects.
PFN_vkGetPhysicalDeviceProperties2 fsr_get_properties2 = nullptr;
PFN_vkGetPhysicalDeviceFeatures2 fsr_get_features2 = nullptr;

bool fsr_load_queries(VkInstance instance, PFN_vkGetInstanceProcAddr get)
{
    fsr_get_properties2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(get(instance, "vkGetPhysicalDeviceProperties2"));
    fsr_get_features2 = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(get(instance, "vkGetPhysicalDeviceFeatures2"));
    return fsr_get_properties2 && fsr_get_features2;
}
}

extern "C" VKAPI_ATTR void VKAPI_CALL xrayFsrGetPhysicalDeviceProperties2(VkPhysicalDevice physical, VkPhysicalDeviceProperties2* properties)
{
    fsr_get_properties2(physical, properties);
}

extern "C" VKAPI_ATTR void VKAPI_CALL xrayFsrGetPhysicalDeviceFeatures2(VkPhysicalDevice physical, VkPhysicalDeviceFeatures2* features)
{
    fsr_get_features2(physical, features);
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL xrayFsrWaitSemaphores(VkDevice device, const VkSemaphoreWaitInfo* info, uint64_t timeout)
{
    auto wait = reinterpret_cast<PFN_vkWaitSemaphores>(vkGetDeviceProcAddr(device, "vkWaitSemaphores"));
    if (!wait)
        wait = reinterpret_cast<PFN_vkWaitSemaphores>(vkGetDeviceProcAddr(device, "vkWaitSemaphoresKHR"));
    return wait ? wait(device, info, timeout) : VK_ERROR_EXTENSION_NOT_PRESENT;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL xrayFsrGetSemaphoreCounterValue(VkDevice device, VkSemaphore semaphore, uint64_t* value)
{
    auto get_counter = reinterpret_cast<PFN_vkGetSemaphoreCounterValue>(vkGetDeviceProcAddr(device, "vkGetSemaphoreCounterValue"));
    if (!get_counter)
        get_counter = reinterpret_cast<PFN_vkGetSemaphoreCounterValue>(vkGetDeviceProcAddr(device, "vkGetSemaphoreCounterValueKHR"));
    return get_counter ? get_counter(device, semaphore, value) : VK_ERROR_EXTENSION_NOT_PRESENT;
}
#endif

namespace xray::render::vulkan
{
namespace
{
template <typename T>
T device_proc(VkDevice device, PFN_vkGetDeviceProcAddr get, pcstr name)
{
    return reinterpret_cast<T>(get ? get(device, name) : nullptr);
}

#if defined(XRAY_HAS_FSR3)
// The SDK retains one Vulkan device context and requests the extension alias
// even when Vulkan 1.1 makes the equivalent core function available.
PFN_vkGetDeviceProcAddr fsr_device_proc = nullptr;

#    if defined(XR_PLATFORM_ANDROID)
using FsrImageViews = xr_vector<std::pair<VkImageViewCreateInfo, VkImageView>>;

struct FsrViewScope;
thread_local FsrViewScope* fsr_view_scope = nullptr;

struct FsrViewScope
{
    FsrViewScope(FsrImageViews& views, std::array<VkImage, 4> images = {}) : views(views), images(images), previous(std::exchange(fsr_view_scope, this)) {}

    ~FsrViewScope()
    {
        fsr_view_scope = previous;
    }

    FsrImageViews& views;
    std::array<VkImage, 4> images;
    FsrViewScope* previous;
};

auto image_view_key(const VkImageViewCreateInfo& info)
{
    const auto& c = info.components;
    const auto& r = info.subresourceRange;
    return std::tie(info.image, info.flags, info.viewType, info.format, c.r, c.g, c.b, c.a, r.aspectMask, r.baseMipLevel, r.levelCount, r.baseArrayLayer,
        r.layerCount);
}

VKAPI_ATTR VkResult VKAPI_CALL fsr_create_image_view(VkDevice device, const VkImageViewCreateInfo* info, const VkAllocationCallbacks* allocator, VkImageView* view)
{
    const auto scope = fsr_view_scope;
    const bool reusable =
        scope && !allocator && !info->pNext && info->image && std::find(scope->images.begin(), scope->images.end(), info->image) != scope->images.end();
    if (reusable)
    {
        for (const auto& entry : scope->views)
            if (image_view_key(entry.first) == image_view_key(*info))
            {
                *view = entry.second;
                return VK_SUCCESS;
            }
    }
    const auto create = device_proc<PFN_vkCreateImageView>(device, fsr_device_proc, "vkCreateImageView");
    const VkResult result = create(device, info, allocator, view);
    if (reusable && result == VK_SUCCESS)
        scope->views.emplace_back(*info, *view);
    return result;
}

VKAPI_ATTR void VKAPI_CALL fsr_destroy_image_view(VkDevice device, VkImageView view, const VkAllocationCallbacks* allocator)
{
    const auto scope = fsr_view_scope;
    if (scope &&
        std::any_of(scope->views.begin(), scope->views.end(),
            [view](const auto& entry)
            {
                return entry.second == view;
            }))
        return;
    const auto destroy = device_proc<PFN_vkDestroyImageView>(device, fsr_device_proc, "vkDestroyImageView");
    destroy(device, view, allocator);
}
#    endif

// Some SDK effects can report successful context creation after a pipeline
// failed. Check those callbacks before allowing the context to record commands.
FfxCreatePipelineFunc fsr_backend_create_pipeline = nullptr;
thread_local FfxErrorCode* fsr_pipeline_failure = nullptr;

FfxErrorCode fsr_create_pipeline(FfxInterface* backend, FfxEffect effect, FfxPass pass, uint32_t permutations, const FfxPipelineDescription* description,
    FfxUInt32 context_id, FfxPipelineState* pipeline)
{
    const auto result = fsr_backend_create_pipeline(backend, effect, pass, permutations, description, context_id, pipeline);
    if (result != FFX_OK)
    {
        if (fsr_pipeline_failure)
            *fsr_pipeline_failure = result;
        Msg("! [renderer-vulkan][FSR3] pipeline %ls effect=%d pass=%d permutations=%#x failed with code %d", description->name, static_cast<int>(effect),
            static_cast<int>(pass), permutations, static_cast<int>(result));
    }
    return result;
}

VKAPI_ATTR VkResult VKAPI_CALL fsr_create_descriptor_pool(VkDevice device, const VkDescriptorPoolCreateInfo* info, const VkAllocationCallbacks* allocator,
    VkDescriptorPool* pool)
{
    const auto create = device_proc<PFN_vkCreateDescriptorPool>(device, fsr_device_proc, "vkCreateDescriptorPool");
    if (!info->poolSizeCount)
        return create(device, info, allocator, pool);
    const auto* begin = info->pPoolSizes;
    const auto* end = begin + info->poolSizeCount;
    // The effect pool budgets every resource in the context for each type
    // in every set. Only the bindings of one dispatch can occupy a set.
    // Leave the separate bindless and swapchain pools untouched.
    if (!info->maxSets ||
        !std::all_of(begin, end,
            [&](const VkDescriptorPoolSize& size)
            {
                return size.descriptorCount == uint64_t(info->maxSets) * FFX_MAX_RESOURCE_COUNT;
            }))
        return create(device, info, allocator, pool);

    xr_vector<VkDescriptorPoolSize> sizes(begin, end);
    bool storage = false;
    const uint32_t buffers = info->maxSets * (FFX_MAX_NUM_SRVS + FFX_MAX_NUM_UAVS);
    for (auto& size : sizes)
    {
        switch (size.type)
        {
        case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:  size.descriptorCount = info->maxSets * FFX_MAX_NUM_SRVS; break;
        case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:  size.descriptorCount = info->maxSets * FFX_MAX_NUM_UAVS; break;
        case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER: size.descriptorCount = info->maxSets * FFX_MAX_NUM_CONST_BUFFERS; break;
        case VK_DESCRIPTOR_TYPE_SAMPLER:        size.descriptorCount = info->maxSets * FFX_MAX_SAMPLERS; break;
        case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
            storage = true;
            size.descriptorCount = buffers;
            break;
        default: return create(device, info, allocator, pool);
        }
    }
    if (!storage)
        sizes.push_back({ VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, buffers });
    VkDescriptorPoolCreateInfo complete = *info;
    complete.poolSizeCount = static_cast<uint32_t>(sizes.size());
    complete.pPoolSizes = sizes.data();
    return create(device, &complete, allocator, pool);
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL fsr_get_device_proc(VkDevice device, pcstr name)
{
    if (std::strcmp(name, "vkCreateDescriptorPool") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(fsr_create_descriptor_pool);
#    if defined(XR_PLATFORM_ANDROID)
    if (std::strcmp(name, "vkCreateImageView") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(fsr_create_image_view);
    if (std::strcmp(name, "vkDestroyImageView") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(fsr_destroy_image_view);
#    endif
    auto proc = fsr_device_proc(device, name);
    if (!proc && std::strcmp(name, "vkGetBufferMemoryRequirements2KHR") == 0)
        proc = fsr_device_proc(device, "vkGetBufferMemoryRequirements2");
    return proc;
}

void fsr3_message(FfxMsgType type, const wchar_t* message)
{
    if (type == FFX_MESSAGE_TYPE_ERROR)
        Msg("! [renderer-vulkan][FSR3] %ls", message ? message : L"(no message)");
}
#endif
} // namespace

bool Fsr3Upscaler::initialize(VkInstance instance, PFN_vkGetInstanceProcAddr get_instance, VkPhysicalDevice physical, VkDevice device,
    PFN_vkGetDeviceProcAddr get, uint32_t api_version, PFN_vkGetPhysicalDeviceFormatProperties get_format_properties, VkExtent2D render_extent,
    VkExtent2D display_extent, VkFormat scene_format, VkFormat display_format, VkFormat depth_format, VkFormat motion_format, uint32_t scene_mip_levels,
    const xr_vector<VkImage>& color_images, const xr_vector<VkImage>& depth_images, const xr_vector<VkImage>& motion_images, FrameImagePool& image_pool,
    xr_string& error, FrameImageSharing sharing)
{
    if (m_frame_generation_context)
        release_output_resources();
    else
        destroy();
#if !defined(XRAY_HAS_FSR3) && !defined(XRAY_HAS_BETTER_FSR3)
    (void)instance;
    (void)get_instance;
    (void)physical;
    (void)device;
    (void)get;
    (void)api_version;
    (void)get_format_properties;
    (void)render_extent;
    (void)display_extent;
    (void)scene_format;
    (void)display_format;
    (void)depth_format;
    (void)motion_format;
    (void)scene_mip_levels;
    (void)color_images;
    (void)depth_images;
    (void)motion_images;
    (void)image_pool;
    (void)sharing;
    error = "FSR3 is not compiled for this platform";
    return false;
#else
    if (!instance ||
        !get_instance ||
        !physical ||
        !device ||
        !get ||
        !get_format_properties ||
        !render_extent.width ||
        !render_extent.height ||
        !display_extent.width ||
        !display_extent.height ||
        color_images.empty() ||
        color_images.size() != depth_images.size() ||
        color_images.size() != motion_images.size() ||
        color_images.size() > 16 ||
        scene_format == VK_FORMAT_UNDEFINED ||
        display_format == VK_FORMAT_UNDEFINED ||
        depth_format == VK_FORMAT_UNDEFINED ||
        motion_format == VK_FORMAT_UNDEFINED ||
        !scene_mip_levels ||
        !image_pool.initialized() ||
        std::any_of(color_images.begin(), color_images.end(),
            [](VkImage image)
            {
                return !image;
            }) ||
        std::any_of(depth_images.begin(), depth_images.end(),
            [](VkImage image)
            {
                return !image;
            }) ||
        std::any_of(motion_images.begin(), motion_images.end(),
            [](VkImage image)
            {
                return !image;
            }))
    {
        error = "FSR3 requires live images, formats and a Vulkan frame image pool";
        return false;
    }
    if (api_version < VK_API_VERSION_1_1)
    {
        error = "FSR3 needs Vulkan 1.1 or newer";
        return false;
    }

    if (m_frame_generation_context &&
        (m_physical != physical ||
            m_device != device ||
            m_render_extent.width != render_extent.width ||
            m_render_extent.height != render_extent.height ||
            m_display_extent.width != display_extent.width ||
            m_display_extent.height != display_extent.height))
    {
        error = "FSR frame-generation context does not match the renderer extents";
        return false;
    }
    m_instance = instance;
    m_get_instance = get_instance;
    m_physical = physical;
    m_device = device;
    m_get = get;
    m_image_pool = &image_pool;
    m_sharing = std::move(sharing);
    m_render_extent = render_extent;
    m_display_extent = display_extent;
    m_scene_format = scene_format;
    m_display_format = display_format;
    m_depth_format = depth_format;
    m_motion_format = motion_format;
    m_scene_mip_levels = scene_mip_levels;
    m_color_images = color_images;
    m_depth_images = depth_images;
    m_motion_images = motion_images;
    m_create_image_view = device_proc<PFN_vkCreateImageView>(m_device, m_get, "vkCreateImageView");
    m_destroy_image_view = device_proc<PFN_vkDestroyImageView>(m_device, m_get, "vkDestroyImageView");
    if (!m_create_image_view || !m_destroy_image_view)
    {
        error = "FSR3 Vulkan image view procedures are unavailable";
        release_output_resources();
        return false;
    }

    VkFormatProperties output_properties{};
    const VkFormat output_format = upscale_output_format();
    get_format_properties(m_physical, output_format, &output_properties);
    const VkFormatFeatureFlags required = VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
    if ((output_properties.optimalTilingFeatures & required) != required)
    {
        error = "FSR3 output format does not support both storage and sampling";
        release_output_resources();
        return false;
    }

    m_output_images.reserve(m_color_images.size());
    m_output_views.reserve(m_color_images.size());
    for (size_t i = 0; i < m_color_images.size(); ++i)
    {
        VkImageCreateInfo output_info{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
        output_info.imageType = VK_IMAGE_TYPE_2D;
        output_info.format = output_format;
        output_info.extent = { m_display_extent.width, m_display_extent.height, 1 };
        output_info.mipLevels = output_info.arrayLayers = 1;
        output_info.samples = VK_SAMPLE_COUNT_1_BIT;
        output_info.tiling = VK_IMAGE_TILING_OPTIMAL;
        output_info.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        m_sharing.apply(output_info);
        VkImage output = VK_NULL_HANDLE;
        if (!m_image_pool->acquire(output_info, output, error, ImageOwner::History))
        {
            error = "FSR3 output image: " + error;
            release_output_resources();
            return false;
        }
        m_output_images.push_back(output);
        VkImageViewCreateInfo view_info{ VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
        view_info.image = output;
        view_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
        view_info.format = output_info.format;
        view_info.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        VkImageView view = VK_NULL_HANDLE;
        if (m_create_image_view(m_device, &view_info, nullptr, &view) != VK_SUCCESS)
        {
            error = "FSR3 output image view creation failed";
            release_output_resources();
            return false;
        }
        m_output_views.push_back(view);
    }

#    if defined(XRAY_HAS_BETTER_FSR3)
    if (!m_frame_generation_context && api_version >= VK_API_VERSION_1_2 && fsr_load_queries(m_instance, m_get_instance))
        m_context_initialized = initialize_better(fsr_get_features2, error);
#    endif
#    if defined(XRAY_HAS_FSR3)
    if (!m_context_initialized && initialize_backend_interfaces(error))
        create_context(m_render_extent, m_display_extent, m_display_format, false, m_scene_format == VK_FORMAT_R16G16B16A16_SFLOAT, error);
#    endif
    if (!m_context_initialized)
    {
        if (error.empty())
            error = "FSR3 requires Vulkan 1.2 with compatible images and 16-bit shaders";
        destroy();
        return false;
    }
    if (!m_frame_generation_context)
        m_frame_generation_requested = false;
    m_history_valid = false;
    m_active = false;
    error.clear();
    return true;
#endif
}

bool Fsr3Upscaler::setup_masks(FrameContext& frame, const xr_vector<VkImageView>& depth, VkDescriptorSetLayout material, VkDescriptorSetLayout water,
    VkDescriptorSetLayout particles, VkPipelineCache cache, xr_string& error, const xr_shared_ptr<rhi_commands::DeferredPipelines>& pipelines)
{
    if (!needs_mask_setup())
        return m_masks_ready;
    m_mask_setup_attempted = true;
    const auto format = reinterpret_cast<PFN_vkGetPhysicalDeviceFormatProperties>(m_get_instance(m_instance, "vkGetPhysicalDeviceFormatProperties"));
    const auto image = reinterpret_cast<PFN_vkGetPhysicalDeviceImageFormatProperties>(m_get_instance(m_instance, "vkGetPhysicalDeviceImageFormatProperties"));
    if (!supports_fsr_masks(m_physical, m_render_extent, format, image))
    {
        error = "single-channel FSR mask blending unavailable at render resolution";
        return false;
    }
    if (!matches_render_extent(frame.extent()) || !m_image_pool || !water || depth.size() != m_output_images.size())
    {
        error = "FSR mask inputs do not match render targets";
        return false;
    }
    ShaderModule vertex;
    if (particles)
    {
        const ShaderModuleDispatch shaders{ reinterpret_cast<PFN_vkCreateShaderModule>(m_get(m_device, "vkCreateShaderModule")),
            reinterpret_cast<PFN_vkDestroyShaderModule>(m_get(m_device, "vkDestroyShaderModule")) };
        xr_vector<uint8_t> bytes;
        if (!read_engine_shader("vk/gpu_particle_draw.vs.spv", bytes, error) ||
            !has_spirv_entry(bytes.data(), bytes.size(), 0, "main") ||
            !vertex.initialize_bytes(m_device, shaders, bytes.data(), bytes.size(), error))
            return false;
    }
    if (!m_reactive_mask.initialize(m_device, m_get, m_render_extent, *m_image_pool, m_sharing, m_depth_format, depth, material, cache, error, particles,
            vertex.handle(), {}, pipelines) ||
        !m_composition_mask
            .initialize(m_device, m_get, m_render_extent, *m_image_pool, m_sharing, m_depth_format, depth, material, cache, error, {}, {}, water, pipelines))
    {
        m_reactive_mask.destroy();
        m_composition_mask.destroy();
        return false;
    }
    FrameContext::FsrMask reactive, composition;
    for (uint32_t i = 0; i < depth.size(); ++i)
    {
        reactive.images.push_back(m_reactive_mask.image(i));
        composition.images.push_back(m_composition_mask.image(i));
    }
    reactive.needed = [](void* data)
    {
        const auto& sources = static_cast<Fsr3Upscaler*>(data)->m_mask_sources;
        return sources.reactive() && !sources.particles().empty();
    };
    composition.needed = [](void* data)
    {
        const auto& sources = static_cast<Fsr3Upscaler*>(data)->m_mask_sources;
        return sources.composition() && !sources.surfaces().empty();
    };
    reactive.record = [](const FrameRecordingContext& context, void* data, xr_string& reason)
    {
        auto& self = *static_cast<Fsr3Upscaler*>(data);
        if (self.m_reactive_mask.record(context.command_buffer, context.image_index, self.m_mask_sources))
            return true;
        reason = "FSR reactive mask recording failed";
        return false;
    };
    composition.record = [](const FrameRecordingContext& context, void* data, xr_string& reason)
    {
        auto& self = *static_cast<Fsr3Upscaler*>(data);
        if (self.m_composition_mask.record(context.command_buffer, context.image_index, self.m_mask_sources))
            return true;
        reason = "FSR composition mask recording failed";
        return false;
    };
    if (!frame.attach_fsr_masks(std::move(reactive), std::move(composition), error))
    {
        m_reactive_mask.destroy();
        m_composition_mask.destroy();
        return false;
    }
    m_masks_ready = true;
    return true;
}

void Fsr3Upscaler::release_output_resources()
{
    m_reactive_mask.destroy();
    m_composition_mask.destroy();
    m_mask_sources.begin(false);
    m_masks_ready = m_mask_setup_attempted = false;
    if (m_device && m_destroy_image_view)
        for (VkImageView view : m_output_views)
            if (view)
                m_destroy_image_view(m_device, view, nullptr);
    if (m_image_pool)
        for (VkImage image : m_output_images)
            if (image)
                m_image_pool->release(image);
    m_image_pool = nullptr;
    m_sharing = {};
    m_color_images.clear();
    m_depth_images.clear();
    m_motion_images.clear();
    m_output_images.clear();
    m_output_views.clear();
}

void Fsr3Upscaler::release_swapchain_views()
{
#if defined(XRAY_HAS_FSR3) && defined(XR_PLATFORM_ANDROID)
    if (!m_sdk_image_views.empty())
        destroy_context();
#endif
}

void Fsr3Upscaler::reset_for_reinitialize()
{
    if (m_frame_generation_requested)
    {
        release_swapchain_views();
        release_output_resources();
    }
    else
        destroy();
}

void Fsr3Upscaler::destroy()
{
#if defined(XRAY_HAS_BETTER_FSR3)
    if (m_better)
    {
        m_better.reset();
        m_context_initialized = false;
    }
#endif
#if defined(XRAY_HAS_FSR3)
    if (m_frame_interpolation_swapchain)
        (void)ffxWaitForPresents(ffxGetSwapchainVK(m_frame_interpolation_swapchain));
    destroy_context();
#endif
    release_output_resources();
    m_physical = VK_NULL_HANDLE;
    m_instance = VK_NULL_HANDLE;
    m_get_instance = nullptr;
    m_device = VK_NULL_HANDLE;
    m_get = nullptr;
    m_render_extent = m_display_extent = {};
    m_scene_format = m_display_format = m_depth_format = m_motion_format = VK_FORMAT_UNDEFINED;
    m_scene_mip_levels = 1;
    m_create_image_view = nullptr;
    m_destroy_image_view = nullptr;
#if defined(XRAY_HAS_FSR3)
    m_scratch_shared.clear();
    m_scratch_upscaling.clear();
    m_scratch_frame_interpolation.clear();
    m_backend_shared = {};
    m_backend_upscaling = {};
    m_backend_frame_interpolation = {};
    std::memset(&m_context, 0, sizeof(m_context));
#endif
    m_backend_interfaces_initialized = false;
    m_frame_generation_requested = false;
    m_frame_generation_context = false;
    m_frame_generation_frame_enabled = false;
    m_frame_interpolation_swapchain = VK_NULL_HANDLE;
    m_frame_id = 0;
    m_delta_ms = 16.67f;
    m_jitter = {};
    m_jitter_phase_count = 1;
    m_active = false;
    m_history_valid = false;
}

void Fsr3Upscaler::set_frame(uint64_t frame_id, float delta_ms, float camera_near, float camera_far, float camera_fov_vertical)
{
    if (m_history_valid && frame_id - m_history_frame_id != 1)
        reset_history();
    m_interpolation_prepared = false;
    m_upscale_recorded = false;
    m_frame_id = frame_id;
    m_delta_ms = std::isfinite(delta_ms) ? std::clamp(delta_ms, 0.1f, 1000.f) : 16.67f;
    // Both FSR dispatches require an ordered pair of finite clip planes.
    if (std::isfinite(camera_near) && std::isfinite(camera_far) && camera_near > 0.f && camera_far > camera_near)
    {
        m_camera_near = camera_near;
        m_camera_far = camera_far;
    }
    else
    {
        m_camera_near = .1f;
        m_camera_far = 500.f;
        reset_history();
    }
    m_camera_fov_vertical = std::isfinite(camera_fov_vertical) && camera_fov_vertical > 0.f && camera_fov_vertical < 3.13f ? camera_fov_vertical : 1.04719755f;
#if defined(XRAY_HAS_FSR3)
    if (m_frame_generation_context && m_frame_interpolation_swapchain)
        configure_frame_generation(m_active && m_frame_generation_requested && m_history_valid && m_interpolation_history_valid);
#endif
}

#if defined(XRAY_HAS_FSR3)
void Fsr3Upscaler::configure_frame_generation(bool enabled)
{
    FfxFrameGenerationConfig config{};
    config.swapChain = ffxGetSwapchainVK(m_frame_interpolation_swapchain);
    config.frameGenerationCallback = [](const FfxFrameGenerationDispatchDescription* desc, void*)
    {
        return ffxFsr3DispatchFrameGeneration(desc);
    };
    config.frameGenerationEnabled = enabled;
    config.allowAsyncWorkloads = false;
    config.onlyPresentInterpolated = false;
    config.interpolationRect = { 0, 0, static_cast<int32_t>(m_display_extent.width), static_cast<int32_t>(m_display_extent.height) };
    config.frameID = m_frame_id;
    const FfxErrorCode result = ffxFsr3ConfigureFrameGeneration(&m_context, &config);
    m_frame_generation_frame_enabled = result == FFX_OK && config.frameGenerationEnabled;
    m_frame_generation_config_valid = result == FFX_OK;
    if (result != FFX_OK)
    {
        Msg("! [renderer-vulkan][FSR3] frame-generation configuration failed with code %d", static_cast<int>(result));
        if (enabled)
            configure_frame_generation(false);
    }
}
#endif

bool Fsr3Upscaler::jitter_offset(uint32_t sample, float& x, float& y) const
{
#if defined(XRAY_HAS_BETTER_FSR3)
    if (m_better)
        return jitter_better(sample, x, y);
#endif
#if defined(XRAY_HAS_FSR3)
    if (!ready())
        return false;
    const FfxErrorCode result = ffxFsr3GetJitterOffset(&x, &y, static_cast<int32_t>(sample % static_cast<uint32_t>(m_jitter_phase_count)), m_jitter_phase_count);
    return result == FFX_OK;
#else
    (void)sample;
    (void)x;
    (void)y;
    return false;
#endif
}

VkImage Fsr3Upscaler::output_image(uint32_t image_index) const
{
    return image_index < m_output_images.size() ? m_output_images[image_index] : VK_NULL_HANDLE;
}

VkImageView Fsr3Upscaler::output_view(uint32_t image_index) const
{
    return image_index < m_output_views.size() ? m_output_views[image_index] : VK_NULL_HANDLE;
}

bool Fsr3Upscaler::active_callback(void* user)
{
    return user && static_cast<Fsr3Upscaler*>(user)->active();
}

bool Fsr3Upscaler::record_callback(const FrameRecordingContext& frame, void* user, xr_string& error)
{
    return user && static_cast<Fsr3Upscaler*>(user)->record(frame, error);
}

uint64_t Fsr3Upscaler::frame_generation_present_count() const
{
#if defined(XRAY_HAS_FSR3)
    if (m_frame_interpolation_swapchain && m_frame_generation_present_counter)
        return m_frame_generation_present_counter(m_frame_interpolation_swapchain);
#endif
    return 0;
}

bool Fsr3Upscaler::frame_generation_ui_active_callback(void* user)
{
#if defined(XRAY_HAS_FSR3)
    const auto* self = static_cast<const Fsr3Upscaler*>(user);
    return self && self->m_frame_generation_context && self->m_frame_generation_frame_enabled && self->m_frame_interpolation_swapchain != VK_NULL_HANDLE;
#else
    (void)user;
    return false;
#endif
}

bool Fsr3Upscaler::register_frame_generation_ui_callback(VkImage image, VkFormat format, VkExtent2D extent, VkImageUsageFlags usage, void* user,
    xr_string& error)
{
    if (!user)
    {
        error = "FSR frame-generation UI callback has no owner";
        return false;
    }
    return static_cast<Fsr3Upscaler*>(user)->register_frame_generation_ui(image, format, extent, usage, error);
}

bool Fsr3Upscaler::register_frame_generation_ui(VkImage image, VkFormat format, VkExtent2D extent, VkImageUsageFlags usage, xr_string& error)
{
#if defined(XRAY_HAS_FSR3)
    if (!m_frame_interpolation_swapchain || !m_frame_generation_context)
    {
        error = "FSR frame-generation UI requires an initialized interpolation swapchain";
        return false;
    }
    FfxResource ui_resource{};
    uint32_t flags = 0;
    if (image)
    {
        if (format == VK_FORMAT_UNDEFINED || !extent.width || !extent.height || !(usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT))
        {
            error = "invalid FSR frame-generation UI image";
            return false;
        }
        VkImageCreateInfo image_info{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
        image_info.imageType = VK_IMAGE_TYPE_2D;
        image_info.format = format;
        image_info.extent = { extent.width, extent.height, 1 };
        image_info.mipLevels = image_info.arrayLayers = 1;
        image_info.samples = VK_SAMPLE_COUNT_1_BIT;
        image_info.tiling = VK_IMAGE_TILING_OPTIMAL;
        image_info.usage = usage;
        image_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        const FfxResourceDescription description = ffxGetImageResourceDescriptionVK(image, image_info);
        ui_resource = ffxGetResourceVK(image, description, L"XRayFrameGenerationUI", FFX_RESOURCE_STATE_COPY_SRC);
        flags = FFX_UI_COMPOSITION_FLAG_ENABLE_INTERNAL_UI_DOUBLE_BUFFERING;
    }
    const FfxErrorCode result = ffxRegisterFrameinterpolationUiResourceVK(ffxGetSwapchainVK(m_frame_interpolation_swapchain), ui_resource, flags);
    if (result != FFX_OK)
    {
        error = "ffxRegisterFrameinterpolationUiResourceVK failed with code " + xr_to_string(static_cast<int>(result));
        return false;
    }
    error.clear();
    return true;
#else
    (void)image;
    (void)format;
    (void)extent;
    (void)usage;
    error = "FSR frame generation is unavailable in this build";
    return false;
#endif
}

bool Fsr3Upscaler::record(const FrameRecordingContext& frame, xr_string& error)
{
    m_mask_sources.seal();
#if !defined(XRAY_HAS_FSR3) && !defined(XRAY_HAS_BETTER_FSR3)
    (void)frame;
    error = "FSR3 is not compiled for this platform";
    return false;
#else
    if (!ready() ||
        !m_active ||
        !frame.command_buffer ||
        frame.image_index >= m_color_images.size() ||
        frame.image_index >= m_depth_images.size() ||
        frame.image_index >= m_motion_images.size() ||
        frame.image_index >= m_output_images.size())
    {
        error = "FSR3 dispatch has invalid frame inputs";
        return false;
    }
    if (!matches_render_extent(frame.extent) || frame.viewport_offset.x || frame.viewport_offset.y)
    {
        error = "FSR3 dispatch extent or viewport does not match the configured inputs";
        reset_history();
#    if defined(XRAY_HAS_FSR3)
        if (m_frame_generation_frame_enabled)
            configure_frame_generation(false);
#    endif
        return false;
    }
#    if defined(XRAY_HAS_BETTER_FSR3)
    if (m_better)
    {
        m_upscale_recorded = record_better(frame, error);
        if (!m_upscale_recorded)
            reset_history();
        return m_upscale_recorded;
    }
#    endif
#    if defined(XRAY_HAS_FSR3)
    if (m_frame_generation_context && !m_frame_generation_config_valid)
    {
        error = "FSR could not configure or disable interpolation for this frame";
        return false;
    }
    const auto image_info = [this](VkExtent2D extent, VkFormat format, VkImageUsageFlags usage)
    {
        VkImageCreateInfo info{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
        info.imageType = VK_IMAGE_TYPE_2D;
        info.format = format;
        info.extent = { extent.width, extent.height, 1 };
        info.mipLevels = info.arrayLayers = 1;
        info.samples = VK_SAMPLE_COUNT_1_BIT;
        info.tiling = VK_IMAGE_TILING_OPTIMAL;
        info.usage = usage;
        m_sharing.apply(info);
        return info;
    };
    VkImageCreateInfo color_info = image_info(m_render_extent, m_scene_format, VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
    color_info.mipLevels = frame.fsr_scene_color ? 1u : m_scene_mip_levels;
    if (frame.fsr_scene_color)
    {
        color_info.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        color_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        color_info.queueFamilyIndexCount = 0;
        color_info.pQueueFamilyIndices = nullptr;
    }
    else if (m_scene_mip_levels > 1)
        color_info.usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    const VkImageCreateInfo depth_info = image_info(m_render_extent, m_depth_format, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    const VkImageCreateInfo motion_info =
        image_info(m_render_extent, m_motion_format, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
    const VkImageCreateInfo output_info =
        image_info(m_display_extent, upscale_output_format(), VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
    const uint32_t index = frame.image_index;
    const VkImage color_image = frame.fsr_scene_color ? frame.fsr_scene_color : m_color_images[index];
    const FfxResource color =
        ffxGetResourceVK(color_image, ffxGetImageResourceDescriptionVK(color_image, color_info), L"XRaySceneColor", FFX_RESOURCE_STATE_COMPUTE_READ);
    const FfxResource depth = ffxGetResourceVK(m_depth_images[index], ffxGetImageResourceDescriptionVK(m_depth_images[index], depth_info), L"XRaySceneDepth",
        FFX_RESOURCE_STATE_COMPUTE_READ);
    const FfxResource motion = ffxGetResourceVK(m_motion_images[index], ffxGetImageResourceDescriptionVK(m_motion_images[index], motion_info),
        L"XRayMotionVectors", FFX_RESOURCE_STATE_COMPUTE_READ);
    const FfxResource output = ffxGetResourceVK(m_output_images[index],
        ffxGetImageResourceDescriptionVK(m_output_images[index], output_info, FFX_RESOURCE_USAGE_UAV), L"XRayUpscaleOutput", FFX_RESOURCE_STATE_UNORDERED_ACCESS);
    FfxFsr3DispatchUpscaleDescription dispatch{};
    dispatch.commandList = ffxGetCommandListVK(frame.command_buffer);
    dispatch.color = color;
    dispatch.depth = depth;
    dispatch.motionVectors = motion;
    const auto mask_info = image_info(m_render_extent, VK_FORMAT_R8_UNORM, FSR_MASK_USAGE);
    if (frame.fsr_reactive)
        dispatch.reactive = ffxGetResourceVK(frame.fsr_reactive, ffxGetImageResourceDescriptionVK(frame.fsr_reactive, mask_info), L"XRayReactive",
            FFX_RESOURCE_STATE_COMPUTE_READ);
    if (frame.fsr_composition)
        dispatch.transparencyAndComposition = ffxGetResourceVK(frame.fsr_composition, ffxGetImageResourceDescriptionVK(frame.fsr_composition, mask_info),
            L"XRayComposition", FFX_RESOURCE_STATE_COMPUTE_READ);
    dispatch.upscaleOutput = output;
    dispatch.jitterOffset = { m_jitter[0], m_jitter[1] };
    // Both motion passes store previous UV minus current UV in image space.
    // Convert that UV delta to pixels for FidelityFX on both axes.
    dispatch.motionVectorScale = { static_cast<float>(m_render_extent.width), static_cast<float>(m_render_extent.height) };
    dispatch.renderSize = { m_render_extent.width, m_render_extent.height };
    dispatch.upscaleSize = { m_display_extent.width, m_display_extent.height };
    dispatch.enableSharpening = true;
    dispatch.sharpness = .2f;
    dispatch.frameTimeDelta = m_delta_ms;
    dispatch.preExposure = 1.f;
    dispatch.reset = !m_history_valid;
    dispatch.cameraNear = m_camera_near;
    dispatch.cameraFar = m_camera_far;
    dispatch.cameraFovAngleVertical = m_camera_fov_vertical;
    dispatch.viewSpaceToMetersFactor = 1.f;
    dispatch.frameID = m_frame_id;
    FfxErrorCode result;
    {
#    if defined(XR_PLATFORM_ANDROID)
        // The game device releases the upscaling context before these attachments.
        // Interpolation has its own queue and continues to own its SDK views.
        const auto reusable = m_frame_generation_requested || m_frame_generation_context ?
            std::array<VkImage, 4>{} :
            std::array<VkImage, 4>{ color_image, m_depth_images[index], m_motion_images[index], m_output_images[index] };
        FsrViewScope views(m_sdk_image_views, reusable);
#    endif
        rhi_commands::invalidate(frame.command_buffer);
        result = ffxFsr3ContextDispatchUpscale(&m_context, &dispatch);
    }
    if (result != FFX_OK)
    {
        error = "ffxFsr3ContextDispatchUpscale failed with code " + xr_to_string(static_cast<int>(result));
        reset_history();
        if (m_frame_generation_frame_enabled)
            configure_frame_generation(false);
        return false;
    }
    if (m_frame_generation_context && m_frame_generation_requested)
    {
        FfxFsr3DispatchFrameGenerationPrepareDescription prepare{};
        prepare.commandList = ffxGetCommandListVK(frame.command_buffer);
        prepare.depth = depth;
        prepare.motionVectors = motion;
        prepare.jitterOffset = { m_jitter[0], m_jitter[1] };
        prepare.motionVectorScale = dispatch.motionVectorScale;
        prepare.renderSize = { m_render_extent.width, m_render_extent.height };
        prepare.frameTimeDelta = m_delta_ms;
        prepare.cameraNear = m_camera_near;
        prepare.cameraFar = m_camera_far;
        prepare.viewSpaceToMetersFactor = 1.f;
        prepare.cameraFovAngleVertical = m_camera_fov_vertical;
        prepare.frameID = m_frame_id;
        const FfxErrorCode prepare_result = ffxFsr3ContextDispatchFrameGenerationPrepare(&m_context, &prepare);
        m_interpolation_prepared = prepare_result == FFX_OK;
        if (prepare_result != FFX_OK)
        {
            Msg("! [renderer-vulkan][FSR3] frame-generation prepare failed with code %d", static_cast<int>(prepare_result));
            configure_frame_generation(false);
            if (!m_frame_generation_config_valid)
            {
                error = "FSR could not disable interpolation after frame-generation prepare failed";
                return false;
            }
        }
    }
    m_upscale_recorded = true;
    error.clear();
    return true;
#    else
    error = "FSR3 context is unavailable";
    return false;
#    endif
#endif
}

#if defined(XRAY_HAS_FSR3)
bool Fsr3Upscaler::create_backend_interface(FfxInterface& iface, xr_vector<uint8_t>& scratch, size_t max_contexts, xr_string& error)
{
    const size_t size = ffxGetScratchMemorySizeVK(m_physical, max_contexts);
    if (!size)
    {
        error = "FSR3 Vulkan backend scratch memory size is zero";
        return false;
    }
    scratch.resize(size);
    VkDeviceContext context{ m_device, m_physical, fsr_get_device_proc };
    const FfxErrorCode result = ffxGetInterfaceVK(&iface, ffxGetDeviceVK(&context), scratch.data(), scratch.size(), max_contexts);
    if (result != FFX_OK)
    {
        error = "ffxGetInterfaceVK failed with code " + xr_to_string(static_cast<int>(result));
        return false;
    }
    return true;
}

bool Fsr3Upscaler::initialize_backend_interfaces(xr_string& error)
{
    if (m_backend_interfaces_initialized)
        return true;
    fsr_device_proc = m_get;
#    if defined(XR_PLATFORM_ANDROID)
    if (!fsr_load_queries(m_instance, m_get_instance))
    {
        error = "FSR3 Vulkan physical-device queries are unavailable";
        return false;
    }
#    endif
    // Separate backends own shared resources, upscaling, and the pair of
    // optical flow and frame interpolation effects, respectively.
    if (!create_backend_interface(m_backend_shared, m_scratch_shared, 1, error) ||
        !create_backend_interface(m_backend_upscaling, m_scratch_upscaling, 1, error) ||
        !create_backend_interface(m_backend_frame_interpolation, m_scratch_frame_interpolation, 2, error))
        return false;
    m_backend_interfaces_initialized = true;
    return true;
}

bool Fsr3Upscaler::create_context(VkExtent2D render_extent, VkExtent2D display_extent, VkFormat back_buffer_format, bool frame_generation, bool hdr_input,
    xr_string& error)
{
    if (!m_backend_interfaces_initialized || m_context_initialized || !render_extent.width || !render_extent.height || !display_extent.width || !display_extent.height)
    {
        error = "FSR3 context creation has invalid backend state or extents";
        return false;
    }
    FfxFsr3ContextDescription description{};
    description.flags = FFX_FSR3_ENABLE_AUTO_EXPOSURE | FFX_FSR3_ENABLE_MOTION_VECTORS_JITTER_CANCELLATION;
    if (hdr_input)
        description.flags |= FFX_FSR3_ENABLE_HIGH_DYNAMIC_RANGE;
    if (!frame_generation)
        description.flags |= FFX_FSR3_ENABLE_UPSCALING_ONLY;
    description.maxRenderSize = { render_extent.width, render_extent.height };
    description.maxUpscaleSize = { display_extent.width, display_extent.height };
    description.displaySize = { display_extent.width, display_extent.height };
    description.backendInterfaceSharedResources = m_backend_shared;
    description.backendInterfaceUpscaling = m_backend_upscaling;
    description.backendInterfaceFrameInterpolation = m_backend_frame_interpolation;
    description.fpMessage = fsr3_message;
    description.backBufferFormat = ffxGetSurfaceFormatVK(back_buffer_format);
    FfxErrorCode pipeline_failure = FFX_OK;
    fsr_backend_create_pipeline = m_backend_upscaling.fpCreatePipeline;
    description.backendInterfaceSharedResources.fpCreatePipeline = fsr_create_pipeline;
    description.backendInterfaceUpscaling.fpCreatePipeline = fsr_create_pipeline;
    description.backendInterfaceFrameInterpolation.fpCreatePipeline = fsr_create_pipeline;
    fsr_pipeline_failure = &pipeline_failure;
    const FfxErrorCode result = ffxFsr3ContextCreate(&m_context, &description);
    fsr_pipeline_failure = nullptr;
    if (result == FFX_OK && pipeline_failure != FFX_OK)
    {
        ffxFsr3ContextDestroy(&m_context);
        std::memset(&m_context, 0, sizeof(m_context));
        error = "FSR3 context has failed pipelines (" + xr_to_string(static_cast<int>(pipeline_failure)) + ")";
        return false;
    }
    if (result != FFX_OK)
    {
        std::memset(&m_context, 0, sizeof(m_context));
        error = "ffxFsr3ContextCreate failed with code " + xr_to_string(static_cast<int>(result));
        return false;
    }
    m_render_extent = render_extent;
    m_display_extent = display_extent;
    m_context_initialized = true;
    m_frame_generation_context = frame_generation;
    m_frame_generation_frame_enabled = false;
    m_jitter_phase_count = std::max(1, ffxFsr3GetJitterPhaseCount(static_cast<int32_t>(m_render_extent.width), static_cast<int32_t>(m_display_extent.width)));
    m_history_valid = false;
    error.clear();
    return true;
}

void Fsr3Upscaler::destroy_context()
{
    if (m_context_initialized)
    {
        {
#    if defined(XR_PLATFORM_ANDROID)
            FsrViewScope views(m_sdk_image_views);
#    endif
            ffxFsr3ContextDestroy(&m_context);
        }
#    if defined(XR_PLATFORM_ANDROID)
        for (const auto& entry : m_sdk_image_views)
            m_destroy_image_view(m_device, entry.second, nullptr);
        m_sdk_image_views.clear();
#    endif
        m_context_initialized = false;
    }
    std::memset(&m_context, 0, sizeof(m_context));
    m_frame_generation_context = false;
    m_frame_generation_frame_enabled = false;
}

bool Fsr3Upscaler::create_frame_generation_swapchain(VkSwapchainCreateInfoKHR& create_info, const FrameSwapchainCreateContext& frame_context,
    FrameDispatch& dispatch, VkSwapchainKHR& swapchain, xr_string& error)
{
    if (!m_frame_generation_requested ||
        !frame_context.instance ||
        !frame_context.get_instance_proc ||
        !frame_context.physical_device ||
        !frame_context.device ||
        !frame_context.get_device_proc ||
        !frame_context.game_queue ||
        !frame_context.present_queue ||
        !frame_context.compute_queue ||
        !frame_context.image_acquire_queue ||
        (frame_context.game_queue_flags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) != (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT) ||
        frame_context.game_queue_family == UINT32_MAX ||
        frame_context.present_queue_family == UINT32_MAX ||
        frame_context.compute_queue_family == UINT32_MAX ||
        frame_context.image_acquire_queue_family == UINT32_MAX ||
        !frame_context.scene_extent.width ||
        !frame_context.scene_extent.height ||
        !create_info.imageExtent.width ||
        !create_info.imageExtent.height)
    {
        error = "FSR frame generation requires four Vulkan queue roles and valid extents";
        return false;
    }
    if (frame_context.api_version < VK_API_VERSION_1_1)
    {
        error = "FSR frame generation requires Vulkan 1.1 or newer";
        return false;
    }
    if ((m_device && m_device != frame_context.device) || (m_physical && m_physical != frame_context.physical_device))
    {
        const bool requested = m_frame_generation_requested;
        destroy();
        m_frame_generation_requested = requested;
    }
    m_instance = frame_context.instance;
    m_get_instance = frame_context.get_instance_proc;
    m_physical = frame_context.physical_device;
    m_device = frame_context.device;
    m_get = frame_context.get_device_proc;
    m_render_extent = frame_context.scene_extent;
    m_display_extent = create_info.imageExtent;
    if (!initialize_backend_interfaces(error))
        return false;

    FfxSwapchainReplacementFunctions replacement_functions{};
    // This swapchain API takes the raw VkDevice. The effect backend instead
    // uses the VkDeviceContext wrapped by ffxGetDeviceVK.
    FfxErrorCode result = ffxGetSwapchainReplacementFunctionsVK(reinterpret_cast<FfxDevice>(m_device), &replacement_functions);
    if (result != FFX_OK ||
        !replacement_functions.destroySwapchainKHR ||
        !replacement_functions.getSwapchainImagesKHR ||
        !replacement_functions.acquireNextImageKHR ||
        !replacement_functions.queuePresentKHR)
    {
        error = "FSR Vulkan swapchain replacement procedures are unavailable";
        return false;
    }

    create_info.imageUsage |= VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    VkFrameInterpolationInfoFFX interpolation_info{};
    interpolation_info.physicalDevice = m_physical;
    interpolation_info.device = m_device;
    interpolation_info.gameQueue = { frame_context.game_queue, frame_context.game_queue_family, nullptr };
    interpolation_info.asyncComputeQueue = { frame_context.compute_queue, frame_context.compute_queue_family, nullptr };
    interpolation_info.presentQueue = { frame_context.present_queue, frame_context.present_queue_family, nullptr };
    interpolation_info.imageAcquireQueue = { frame_context.image_acquire_queue, frame_context.image_acquire_queue_family, nullptr };
    interpolation_info.compositionMode = VK_COMPOSITION_MODE_GAME_QUEUE_FFX;

    FfxSwapchain ffx_swapchain{};
    result = ffxReplaceSwapchainForFrameinterpolationVK(ffxGetCommandQueueVK(frame_context.game_queue), ffx_swapchain, &create_info, &interpolation_info);
    if (result != FFX_OK || !ffx_swapchain)
    {
        if (ffx_swapchain)
            replacement_functions.destroySwapchainKHR(m_device, ffxGetVKSwapchain(ffx_swapchain), nullptr);
        error = "ffxReplaceSwapchainForFrameinterpolationVK failed with code " + xr_to_string(static_cast<int>(result));
        return false;
    }

    swapchain = ffxGetVKSwapchain(ffx_swapchain);
    dispatch.destroy_swapchain = replacement_functions.destroySwapchainKHR;
    dispatch.get_swapchain_images = replacement_functions.getSwapchainImagesKHR;
    dispatch.acquire_next_image = replacement_functions.acquireNextImageKHR;
    dispatch.queue_present = replacement_functions.queuePresentKHR;
    m_frame_interpolation_swapchain = swapchain;
    m_frame_generation_present_counter = replacement_functions.getLastPresentCountFFX;
    if (!create_context(frame_context.scene_extent, create_info.imageExtent, create_info.imageFormat, true, false, error))
    {
        replacement_functions.destroySwapchainKHR(m_device, swapchain, nullptr);
        swapchain = VK_NULL_HANDLE;
        m_frame_interpolation_swapchain = VK_NULL_HANDLE;
        return false;
    }
    error.clear();
    return true;
}
#endif

bool Fsr3Upscaler::swapchain_create_callback(VkSwapchainCreateInfoKHR& create_info, const FrameSwapchainCreateContext& context, FrameDispatch& dispatch,
    VkSwapchainKHR& swapchain, bool& frame_interpolation, void* user_data, xr_string& error)
{
#if defined(XRAY_HAS_FSR3)
    auto* self = static_cast<Fsr3Upscaler*>(user_data);
    if (!self)
    {
        error = "FSR frame-generation callback has no owner";
        return false;
    }
    if (!self->m_frame_generation_requested)
        return false;
    const bool created = self->create_frame_generation_swapchain(create_info, context, dispatch, swapchain, error);
    frame_interpolation = created;
    if (!created)
        Msg("! [renderer-vulkan][FSR3] frame generation unavailable; using upscaling only: %s", error.c_str());
    return created;
#else
    (void)create_info;
    (void)context;
    (void)dispatch;
    (void)swapchain;
    (void)frame_interpolation;
    (void)user_data;
    error = "FSR frame generation is unavailable in this build";
    return false;
#endif
}

void Fsr3Upscaler::swapchain_destroyed_callback(void* user_data)
{
#if defined(XRAY_HAS_FSR3)
    auto* self = static_cast<Fsr3Upscaler*>(user_data);
    if (!self)
        return;
    if (self->m_frame_interpolation_swapchain)
        (void)ffxWaitForPresents(ffxGetSwapchainVK(self->m_frame_interpolation_swapchain));
    self->destroy_context();
    self->m_frame_interpolation_swapchain = VK_NULL_HANDLE;
#else
    (void)user_data;
#endif
}
} // namespace xray::render::vulkan
