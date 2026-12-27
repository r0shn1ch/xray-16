#include "FrameContext.h"
#include "xrCommon/xr_to_string.h"
#include "CommandBarriers.h"
#include "NvrhiCommands.h"
#include "Common/Platform.hpp"
#include "FrameImageGraph.h"
#include "FrameSubmissionGraph.h"
#include "Layers/xrRenderGraph/NvrhiQueue.h"
#include "xrCommon/xr_vector.h"
#if defined(XR_PLATFORM_ANDROID)
#include <android/api-level.h>
#include <sys/system_properties.h>
extern void android_set_load_context(pcstr context);
extern void android_set_vulkan_stage(pcstr stage);
#endif

#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstring>
#include <exception>
#include <limits>
#include <stdexcept>
#include <utility>

namespace xray::render::vulkan
{
namespace
{
#if defined(XR_PLATFORM_ANDROID)
bool supports_secondary_commands()
{
    // The Android 11 emulator can submit the primary before forwarding its secondary buffers to the host GPU.
    char driver[PROP_VALUE_MAX]{};
    return android_get_device_api_level() > 30 || __system_property_get("ro.hardware.vulkan", driver) <= 0 ||
        std::strcmp(driver, "ranchu") != 0;
}
#endif

VkCommandBuffer nvrhi_command_buffer(nvrhi::ICommandList* command_list)
{
    if (!command_list)
        return VK_NULL_HANDLE;
    const nvrhi::Object native = command_list->getNativeObject(nvrhi::ObjectTypes::VK_CommandBuffer);
    return static_cast<VkCommandBuffer>(native.pointer);
}

struct FrameSubmissionGuard
{
    bool& submission_failed;
    nvrhi::ICommandList* command_list{};
    bool command_list_open{};
    nvrhi::ICommandList* compute_command_list{};
    bool compute_command_list_open{};
    xr_vector<nvrhi::ICommandList*> generated_command_lists_open;
    bool submitted{};

    void track_generated(nvrhi::ICommandList* list)
    {
        if (list)
            generated_command_lists_open.push_back(list);
    }

    void mark_generated_closed(nvrhi::ICommandList* list)
    {
        generated_command_lists_open
            .erase(std::remove(generated_command_lists_open.begin(), generated_command_lists_open.end(), list), generated_command_lists_open.end());
    }

    ~FrameSubmissionGuard()
    {
        if (submitted)
            return;
        if (command_list_open && command_list)
        {
            try
            {
                command_list->close();
            }
            catch (...)
            {}
        }
        if (compute_command_list_open && compute_command_list)
        {
            try
            {
                compute_command_list->close();
            }
            catch (...)
            {}
        }
        for (nvrhi::ICommandList* list : generated_command_lists_open)
        {
            try
            {
                list->close();
            }
            catch (...)
            {}
        }
        submission_failed = true;
    }
};

void crash_stage(pcstr stage)
{
#if defined(XR_PLATFORM_ANDROID)
    android_set_load_context(stage);
    android_set_vulkan_stage(stage);
#else
    (void)stage;
#endif
}
} // namespace

bool mark_surface_lost(VkResult result, bool& surface_lost, FrameStatus& status)
{
    if (result != VK_ERROR_SURFACE_LOST_KHR)
        return false;
    surface_lost = true;
    status = FrameStatus::RecreateRequired;
    return true;
}

namespace
{
bool complete(const FrameDispatch& vk)
{
    return vk.get_surface_capabilities &&
        vk.get_surface_formats &&
        vk.create_swapchain &&
        vk.destroy_swapchain &&
        vk.get_swapchain_images &&
        vk.acquire_next_image &&
        vk.queue_present &&
        vk.create_image_view &&
        vk.destroy_image_view &&
        vk.get_format_properties &&
        vk.get_memory_properties &&
        vk.create_image &&
        vk.destroy_image &&
        vk.get_image_memory_requirements &&
        vk.allocate_memory &&
        vk.free_memory &&
        vk.bind_image_memory &&
        vk.create_render_pass &&
        vk.destroy_render_pass &&
        vk.create_framebuffer &&
        vk.destroy_framebuffer &&
        vk.create_command_pool &&
        vk.destroy_command_pool &&
        vk.allocate_command_buffers &&
        vk.free_command_buffers &&
        vk.reset_command_buffer &&
        vk.begin_command_buffer &&
        vk.cmd_begin_render_pass &&
        vk.cmd_end_render_pass &&
        vk.cmd_clear_attachments &&
        vk.cmd_copy_image_to_buffer &&
        vk.cmd_copy_image &&
        vk.cmd_pipeline_barrier &&
        vk.end_command_buffer &&
        vk.create_semaphore &&
        vk.destroy_semaphore &&
        vk.create_fence &&
        vk.destroy_fence &&
        vk.wait_for_fences &&
        vk.reset_fences &&
        vk.queue_submit &&
        vk.device_wait_idle;
}

template <typename T, typename Query>
bool enumerate(Query query, xr_vector<T>& values)
{
    for (unsigned attempt = 0; attempt != 3; ++attempt)
    {
        uint32_t count = 0;
        if (query(&count, nullptr) != VK_SUCCESS || count == 0)
            return false;
        values.resize(count);
        const VkResult result = query(&count, values.data());
        if (result == VK_SUCCESS)
        {
            values.resize(count);
            return !values.empty();
        }
        if (result != VK_INCOMPLETE)
            return false;
    }
    return false;
}

template <typename T>
T load_instance_proc(VkInstance instance, PFN_vkGetInstanceProcAddr get_proc, pcstr name)
{
    return reinterpret_cast<T>(get_proc(instance, name));
}

template <typename T>
T load_device_proc(VkDevice device, PFN_vkGetDeviceProcAddr get_proc, pcstr name)
{
    return reinterpret_cast<T>(get_proc(device, name));
}
} // namespace

bool load_frame_dispatch(VkInstance instance, PFN_vkGetInstanceProcAddr get_instance_proc, VkDevice device, PFN_vkGetDeviceProcAddr get_device_proc,
    FrameDispatch& dispatch, xr_string& error)
{
    dispatch = {};
    if (!instance || !get_instance_proc || !device || !get_device_proc)
    {
        error = "Vulkan frame dispatch requires valid instance and device handles";
        return false;
    }

#define XRAY_LOAD_INSTANCE(member, name) dispatch.member = load_instance_proc<decltype(dispatch.member)>(instance, get_instance_proc, name)
#define XRAY_LOAD_DEVICE(member, name) dispatch.member = load_device_proc<decltype(dispatch.member)>(device, get_device_proc, name)
    XRAY_LOAD_INSTANCE(get_surface_capabilities, "vkGetPhysicalDeviceSurfaceCapabilitiesKHR");
    XRAY_LOAD_INSTANCE(get_surface_formats, "vkGetPhysicalDeviceSurfaceFormatsKHR");
    XRAY_LOAD_INSTANCE(get_surface_present_modes, "vkGetPhysicalDeviceSurfacePresentModesKHR");
    XRAY_LOAD_INSTANCE(get_format_properties, "vkGetPhysicalDeviceFormatProperties");
    XRAY_LOAD_INSTANCE(get_memory_properties, "vkGetPhysicalDeviceMemoryProperties");
    XRAY_LOAD_DEVICE(create_swapchain, "vkCreateSwapchainKHR");
    XRAY_LOAD_DEVICE(destroy_swapchain, "vkDestroySwapchainKHR");
    XRAY_LOAD_DEVICE(get_swapchain_images, "vkGetSwapchainImagesKHR");
    XRAY_LOAD_DEVICE(acquire_next_image, "vkAcquireNextImageKHR");
    XRAY_LOAD_DEVICE(queue_present, "vkQueuePresentKHR");
    XRAY_LOAD_DEVICE(set_hdr_metadata, "vkSetHdrMetadataEXT");
    XRAY_LOAD_DEVICE(create_image_view, "vkCreateImageView");
    XRAY_LOAD_DEVICE(destroy_image_view, "vkDestroyImageView");
    XRAY_LOAD_DEVICE(create_image, "vkCreateImage");
    XRAY_LOAD_DEVICE(destroy_image, "vkDestroyImage");
    XRAY_LOAD_DEVICE(get_image_memory_requirements, "vkGetImageMemoryRequirements");
    XRAY_LOAD_DEVICE(allocate_memory, "vkAllocateMemory");
    XRAY_LOAD_DEVICE(free_memory, "vkFreeMemory");
    XRAY_LOAD_DEVICE(bind_image_memory, "vkBindImageMemory");
    XRAY_LOAD_DEVICE(create_render_pass, "vkCreateRenderPass");
    XRAY_LOAD_DEVICE(destroy_render_pass, "vkDestroyRenderPass");
    XRAY_LOAD_DEVICE(create_framebuffer, "vkCreateFramebuffer");
    XRAY_LOAD_DEVICE(destroy_framebuffer, "vkDestroyFramebuffer");
    XRAY_LOAD_DEVICE(create_command_pool, "vkCreateCommandPool");
    XRAY_LOAD_DEVICE(destroy_command_pool, "vkDestroyCommandPool");
    XRAY_LOAD_DEVICE(allocate_command_buffers, "vkAllocateCommandBuffers");
    XRAY_LOAD_DEVICE(free_command_buffers, "vkFreeCommandBuffers");
    dispatch.opaque_pools.create = dispatch.create_command_pool;
    dispatch.opaque_pools.destroy = dispatch.destroy_command_pool;
    dispatch.opaque_pools.allocate = dispatch.allocate_command_buffers;
    XRAY_LOAD_DEVICE(opaque_pools.reset, "vkResetCommandPool");
    XRAY_LOAD_DEVICE(opaque_pools.create_sets, "vkCreateDescriptorPool");
    XRAY_LOAD_DEVICE(opaque_pools.destroy_sets, "vkDestroyDescriptorPool");
    XRAY_LOAD_DEVICE(opaque_pools.reset_sets, "vkResetDescriptorPool");
    XRAY_LOAD_DEVICE(opaque_pools.allocate_sets, "vkAllocateDescriptorSets");
    XRAY_LOAD_DEVICE(reset_command_buffer, "vkResetCommandBuffer");
    XRAY_LOAD_DEVICE(begin_command_buffer, "vkBeginCommandBuffer");
    XRAY_LOAD_DEVICE(cmd_begin_render_pass, "vkCmdBeginRenderPass");
    XRAY_LOAD_DEVICE(cmd_end_render_pass, "vkCmdEndRenderPass");
    XRAY_LOAD_DEVICE(cmd_clear_attachments, "vkCmdClearAttachments");
    XRAY_LOAD_DEVICE(cmd_copy_image_to_buffer, "vkCmdCopyImageToBuffer");
    XRAY_LOAD_DEVICE(cmd_copy_image, "vkCmdCopyImage");
    XRAY_LOAD_DEVICE(cmd_blit_image, "vkCmdBlitImage");
    XRAY_LOAD_DEVICE(cmd_pipeline_barrier, "vkCmdPipelineBarrier");
    XRAY_LOAD_DEVICE(end_command_buffer, "vkEndCommandBuffer");
    dispatch.opaque_pools.begin = dispatch.begin_command_buffer;
    dispatch.opaque_pools.end = dispatch.end_command_buffer;
    XRAY_LOAD_DEVICE(opaque_pools.execute, "vkCmdExecuteCommands");
    XRAY_LOAD_DEVICE(create_semaphore, "vkCreateSemaphore");
    XRAY_LOAD_DEVICE(destroy_semaphore, "vkDestroySemaphore");
    XRAY_LOAD_DEVICE(create_fence, "vkCreateFence");
    XRAY_LOAD_DEVICE(destroy_fence, "vkDestroyFence");
    XRAY_LOAD_DEVICE(wait_for_fences, "vkWaitForFences");
    XRAY_LOAD_DEVICE(reset_fences, "vkResetFences");
    XRAY_LOAD_DEVICE(queue_submit, "vkQueueSubmit");
    XRAY_LOAD_DEVICE(device_wait_idle, "vkDeviceWaitIdle");
    XRAY_LOAD_DEVICE(create_query_pool, "vkCreateQueryPool");
    XRAY_LOAD_DEVICE(destroy_query_pool, "vkDestroyQueryPool");
    XRAY_LOAD_DEVICE(cmd_reset_query_pool, "vkCmdResetQueryPool");
    XRAY_LOAD_DEVICE(cmd_write_timestamp, "vkCmdWriteTimestamp");
    XRAY_LOAD_DEVICE(get_query_pool_results, "vkGetQueryPoolResults");
#undef XRAY_LOAD_DEVICE
#undef XRAY_LOAD_INSTANCE

    if (!complete(dispatch))
    {
        dispatch = {};
        error = "required Vulkan frame procedures are unavailable";
        return false;
    }
    error.clear();
    return true;
}

bool FrameContext::recreate(VkPhysicalDevice physical_device, VkSurfaceKHR surface, VkExtent2D requested_extent, xr_string& error)
{
    if (!m_device || !m_queue || !m_command_pool || !physical_device || !surface)
    {
        error = "Vulkan frame context cannot recreate an uninitialized swapchain";
        return false;
    }
    if (!wait_idle())
    {
        error = "could not wait for Vulkan device before swapchain recreation";
        return false;
    }

    const VkFormat previous_format = m_format;
    const VkColorSpaceKHR previous_color_space = m_color_space;
    const bool previous_hdr10_available = m_hdr10_surface_available;
    if (!m_commands.empty())
        m_vk.free_command_buffers(m_device, m_command_pool, static_cast<uint32_t>(m_commands.size()), m_commands.data());
    m_commands.clear();
    destroy_swapchain_resources();
    m_vk = m_native_vk;
    m_device_lost = false;
    m_submission_failed = false;

    if (!create_swapchain(physical_device, surface, requested_extent, error))
        goto failed;
    if (m_format != previous_format || m_color_space != previous_color_space)
    {
        error = "Vulkan surface format or color space changed; existing renderer pipelines must be rebuilt";
        goto failed;
    }
    if (!create_render_targets(error) || !create_commands(error) || !create_sync(error))
        goto failed;
    m_current_frame = 0;
    m_surface_lost = false;
    error.clear();
    return true;

failed:
    destroy_swapchain_resources();
    m_format = previous_format;
    m_color_space = previous_color_space;
    m_hdr10_surface_available = previous_hdr10_available;
    return false;
}

bool FrameContext::release_swapchain()
{
    if (!m_device || !m_command_pool || !wait_idle())
        return false;
    if (!m_commands.empty())
        m_vk.free_command_buffers(m_device, m_command_pool, static_cast<uint32_t>(m_commands.size()), m_commands.data());
    m_commands.clear();
    destroy_swapchain_resources();
    return true;
}

bool FrameContext::wait_idle()
{
    if (!m_device || !m_vk.device_wait_idle || m_device_lost)
        return false;
    const VkResult result = m_vk.device_wait_idle(m_device);
    m_device_lost = result == VK_ERROR_DEVICE_LOST;
    if (result == VK_SUCCESS && m_nvrhi_device)
    {
        try
        {
            m_nvrhi_device->runGarbageCollection();
        }
        catch (...)
        {
            return false;
        }
    }
    return result == VK_SUCCESS;
}

FrameContext::~FrameContext()
{
    destroy();
}

bool FrameContext::initialize(VkPhysicalDevice physical_device, VkDevice device, VkSurfaceKHR surface, VkQueue queue, uint32_t queue_family,
    VkExtent2D requested_extent, const FrameDispatch& dispatch, xr_string& error, bool allow_readback, bool use_depth, bool preserve_prepass_depth,
    bool postprocess, float timestamp_period_ns, uint32_t timestamp_valid_bits, VkExtent2D scene_extent, nvrhi::vulkan::DeviceHandle nvrhi_device,
    bool async_compute_queue, VkQueueFlags graphics_queue_flags, VkQueueFlags compute_queue_flags, const FrameSwapchainCreateContext* swapchain_context,
    FrameSwapchainCreate swapchain_create, FrameSwapchainDestroyed swapchain_destroyed, void* swapchain_data, bool async_copy_queue,
    VkQueueFlags copy_queue_flags, uint32_t compute_queue_family, uint32_t copy_queue_family, bool linear_scene, bool hdr10,
    FrameSceneExtentResolver scene_extent_resolver, FrameVSyncPreference vsync_preference)
{
    destroy();
    if (!physical_device || !device || !surface || !queue || queue_family == UINT32_MAX)
    {
        error = "Vulkan frame context requires valid device, surface and queue handles";
        return false;
    }
    if (!complete(dispatch))
    {
        error = "Vulkan frame context dispatch is incomplete";
        return false;
    }

    m_device = device;
    m_nvrhi_device = std::move(nvrhi_device);
    m_async_compute_available = async_compute_queue && bool(m_nvrhi_device);
    m_async_copy_available = async_copy_queue && bool(m_nvrhi_device);
    m_graphics_queue_flags = graphics_queue_flags;
    m_compute_queue_flags = compute_queue_flags;
    m_copy_queue_flags = copy_queue_flags;
    m_queue = queue;
    m_queue_family = queue_family;
    m_compute_queue_family = compute_queue_family == VK_QUEUE_FAMILY_IGNORED ? queue_family : compute_queue_family;
    m_copy_queue_family = copy_queue_family == VK_QUEUE_FAMILY_IGNORED ? queue_family : copy_queue_family;
    m_frame_image_sharing = frame_image_sharing(m_queue_family, m_compute_queue_family);
    m_vk = dispatch;
    m_vk.targets.initialize(m_nvrhi_device.Get());
    m_native_vk = m_vk;
    m_swapchain_context = swapchain_context ? *swapchain_context : FrameSwapchainCreateContext{};
    m_swapchain_create = swapchain_create;
    m_scene_extent_resolver = scene_extent_resolver;
    m_vsync_preference = vsync_preference;
    m_swapchain_destroyed = swapchain_destroyed;
    m_swapchain_data = swapchain_data;
    m_frame_interpolation_swapchain = false;
    m_device_lost = false;
    m_submission_failed = false;
    m_surface_lost = false;
    m_allow_readback = allow_readback;
    m_preserve_prepass_depth = preserve_prepass_depth;
    m_postprocess = postprocess;
    m_linear_scene = linear_scene;
    m_hdr10_requested = hdr10;
    if ((scene_extent.width || scene_extent.height) && (!scene_extent.width || !scene_extent.height || !postprocess))
    {
        error = "independent scene extent requires nonzero dimensions and postprocessing";
        destroy();
        return false;
    }
    m_requested_scene_extent = scene_extent;
    if (timestamp_period_ns > 0.f &&
        timestamp_valid_bits &&
        m_vk.create_query_pool &&
        m_vk.destroy_query_pool &&
        m_vk.cmd_reset_query_pool &&
        m_vk.cmd_write_timestamp &&
        m_vk.get_query_pool_results)
    {
        VkQueryPoolCreateInfo query_info{ VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO };
        query_info.queryType = VK_QUERY_TYPE_TIMESTAMP;
        query_info.queryCount = TIMESTAMP_STRIDE * FRAMES_IN_FLIGHT;
        if (m_vk.create_query_pool(m_device, &query_info, nullptr, &m_timestamp_pool) == VK_SUCCESS)
        {
            m_timestamp_period_ns = timestamp_period_ns;
            m_timestamp_valid_bits = timestamp_valid_bits;
        }
    }
    if (postprocess && !allow_readback)
    {
        error = "Vulkan postprocess requires swapchain transfer-source support";
        destroy();
        return false;
    }
    if (preserve_prepass_depth && !use_depth)
    {
        error = "prepass depth requires a depth attachment";
        destroy();
        return false;
    }
    if (use_depth || postprocess)
        m_vk.get_memory_properties(physical_device, &m_memory_properties);
    if (postprocess &&
        !m_frame_image_pool.initialize(device, m_memory_properties,
            { m_vk.create_image, m_vk.destroy_image, m_vk.get_image_memory_requirements, m_vk.allocate_memory, m_vk.free_memory, m_vk.bind_image_memory },
            m_nvrhi_device))
    {
        error = "Vulkan frame image pool procedures are unavailable";
        destroy();
        return false;
    }
    if (use_depth)
    {
        const VkFormat candidates[]{ VK_FORMAT_D32_SFLOAT, VK_FORMAT_D16_UNORM };
        for (VkFormat candidate : candidates)
        {
            VkFormatProperties properties{};
            m_vk.get_format_properties(physical_device, candidate, &properties);
            const VkFormatFeatureFlags required = VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
            if ((properties.optimalTilingFeatures & required) == required)
            {
                m_depth_format = candidate;
                break;
            }
        }
        if (m_depth_format == VK_FORMAT_UNDEFINED)
        {
            error = "Vulkan device has no depth format that supports attachment and sampling";
            destroy();
            return false;
        }
    }

    if (!create_swapchain(physical_device, surface, requested_extent, error) || !create_render_targets(error) || !create_commands(error) || !create_sync(error))
    {
        destroy();
        return false;
    }
    error.clear();
    return true;
}

bool FrameContext::create_swapchain(VkPhysicalDevice physical_device, VkSurfaceKHR surface, VkExtent2D requested_extent, xr_string& error)
{
    m_physical_device = physical_device;
    VkSurfaceCapabilitiesKHR capabilities{};
    const auto record_surface_error = [&](VkResult result)
    {
        m_device_lost = result == VK_ERROR_DEVICE_LOST;
        m_surface_lost = result == VK_ERROR_SURFACE_LOST_KHR;
    };
    const VkResult capabilities_result = m_vk.get_surface_capabilities(physical_device, surface, &capabilities);
    if (capabilities_result != VK_SUCCESS)
    {
        record_surface_error(capabilities_result);
        error = "could not query Vulkan surface capabilities";
        return false;
    }
    if (!(capabilities.supportedUsageFlags & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT))
    {
        error = "Vulkan surface does not support color attachments";
        return false;
    }
    xr_vector<VkSurfaceFormatKHR> formats;
    VkResult formats_result = VK_SUCCESS;
    if (!enumerate<VkSurfaceFormatKHR>(
            [&](uint32_t* count, VkSurfaceFormatKHR* values)
            {
                return formats_result = m_vk.get_surface_formats(physical_device, surface, count, values);
            },
            formats))
    {
        record_surface_error(formats_result);
        error = "Vulkan surface has no supported formats";
        return false;
    }

    const auto hdr10 = std::find_if(formats.begin(), formats.end(),
        [](const VkSurfaceFormatKHR& format)
        {
            return format.colorSpace == VK_COLOR_SPACE_HDR10_ST2084_EXT &&
                (format.format == VK_FORMAT_A2B10G10R10_UNORM_PACK32 || format.format == VK_FORMAT_A2R10G10B10_UNORM_PACK32);
        });
    VkFormatProperties linear_format{};
    if (hdr10 != formats.end() && m_postprocess && m_requested_scene_extent.width)
        m_vk.get_format_properties(m_physical_device, VK_FORMAT_R16G16B16A16_SFLOAT, &linear_format);
    constexpr VkFormatFeatureFlags linear_required = VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT |
        VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT |
        VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
        VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
    const bool hdr10_available = hdr10 != formats.end() && (linear_format.optimalTilingFeatures & linear_required) == linear_required;
    const bool use_hdr10 = m_hdr10_requested && hdr10_available;
    // Presentation does not guarantee transfer-source usage. Keep the game,
    // UI and readback on an ordinary color image if the surface cannot be read.
    const bool offscreen_sdr = !use_hdr10 && m_allow_readback && !(capabilities.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
    if (offscreen_sdr && !m_postprocess)
    {
        error = "Vulkan readback requires a readable swapchain or an independent scene target";
        return false;
    }
    VkSurfaceFormatKHR surface_format{};
    if (use_hdr10)
        surface_format = *hdr10;
    else if (formats.size() == 1 && formats.front().format == VK_FORMAT_UNDEFINED)
    {
        const bool previous_sdr = m_color_space == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR && m_format != VK_FORMAT_UNDEFINED;
        surface_format = { previous_sdr ? m_format : VK_FORMAT_B8G8R8A8_UNORM, formats.front().colorSpace };
    }
    else
    {
        const auto score = [&](const VkSurfaceFormatKHR& format)
        {
            if (format.colorSpace != VK_COLOR_SPACE_SRGB_NONLINEAR_KHR)
                return 0;
            const bool rgba8 = format.format == VK_FORMAT_R8G8B8A8_UNORM || format.format == VK_FORMAT_B8G8R8A8_UNORM;
            if (m_allow_readback && !rgba8)
                return 0;
            if (format.format == m_format && format.colorSpace == m_color_space)
                return 4;
            return format.format == VK_FORMAT_B8G8R8A8_UNORM ? 3 : rgba8 ? 2 : 1;
        };
        const auto preferred = std::max_element(formats.begin(), formats.end(),
            [&](const auto& a, const auto& b)
            {
                return score(a) < score(b);
            });
        if (score(*preferred) != 0)
            surface_format = *preferred;
    }
    if (!use_hdr10 &&
        (surface_format.format == VK_FORMAT_UNDEFINED ||
            surface_format.colorSpace != VK_COLOR_SPACE_SRGB_NONLINEAR_KHR ||
            (m_allow_readback && surface_format.format != VK_FORMAT_B8G8R8A8_UNORM && surface_format.format != VK_FORMAT_R8G8B8A8_UNORM)))
    {
        error = m_allow_readback ? "Vulkan surface has no 8-bit SDR RGBA swapchain format for readback" : "Vulkan surface has no SDR swapchain color space";
        return false;
    }

    if (capabilities.currentExtent.width != std::numeric_limits<uint32_t>::max())
        m_presentation_extent = capabilities.currentExtent;
    else
    {
        m_presentation_extent.width = std::clamp(requested_extent.width, capabilities.minImageExtent.width, capabilities.maxImageExtent.width);
        m_presentation_extent.height = std::clamp(requested_extent.height, capabilities.minImageExtent.height, capabilities.maxImageExtent.height);
    }
    if (!m_presentation_extent.width || !m_presentation_extent.height)
    {
        error = "Vulkan surface has zero extent";
        return false;
    }

    m_extent = m_requested_scene_extent.width ? m_requested_scene_extent : m_presentation_extent;
    if (m_requested_scene_extent.width && m_scene_extent_resolver)
        m_extent = m_scene_extent_resolver(m_presentation_extent);
#if defined(XR_PLATFORM_ANDROID)
    if (!m_scene_scale_reference.width && requested_extent.width && requested_extent.height)
        m_scene_scale_reference = requested_extent;
    const auto reference = m_scene_scale_reference;
    if (!m_scene_extent_resolver &&
        m_requested_scene_extent.width &&
        reference.width &&
        reference.height &&
        (reference.width != m_presentation_extent.width || reference.height != m_presentation_extent.height))
    {
        // A resumed surface can report a different extent than the native
        // window queried before swapchain creation. Preserve the scene scale.
        const auto rescale = [](uint32_t scene, uint32_t requested, uint32_t actual)
        {
            if (scene == requested || actual < 2)
                return actual;
            const auto scaled = uint64_t(scene) * actual / requested;
            return static_cast<uint32_t>(std::clamp<uint64_t>(scaled & ~uint64_t(1), 2, actual));
        };
        m_extent = { rescale(m_extent.width, reference.width, m_presentation_extent.width),
            rescale(m_extent.height, reference.height, m_presentation_extent.height) };
    }
#endif

    VkCompositeAlphaFlagBitsKHR composite_alpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    if (!(capabilities.supportedCompositeAlpha & composite_alpha))
    {
        constexpr std::array<VkCompositeAlphaFlagBitsKHR, 3> alternatives{ VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR,
            VK_COMPOSITE_ALPHA_POST_MULTIPLIED_BIT_KHR, VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR };
        const auto supported = std::find_if(alternatives.begin(), alternatives.end(),
            [&](auto candidate)
            {
                return capabilities.supportedCompositeAlpha & candidate;
            });
        if (supported == alternatives.end())
        {
            error = "Vulkan surface has no supported composite alpha mode";
            return false;
        }
        composite_alpha = *supported;
    }

    uint32_t image_count = capabilities.minImageCount;
    // Each swapchain slot also owns a set of scene targets. Android maps
    // those allocations into the same address space as the 32-bit game.
    constexpr bool limitedAddressSpace = sizeof(void*) == 4;
    if (!limitedAddressSpace && image_count < std::numeric_limits<uint32_t>::max())
        ++image_count;
    if (capabilities.maxImageCount && image_count > capabilities.maxImageCount)
        image_count = capabilities.maxImageCount;

    VkSwapchainCreateInfoKHR info{};
    info.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
    info.surface = surface;
    info.minImageCount = image_count;
    info.imageFormat = surface_format.format;
    info.imageColorSpace = surface_format.colorSpace;
    info.imageExtent = m_presentation_extent;
    info.imageArrayLayers = 1;
    info.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | (m_allow_readback && !use_hdr10 && !offscreen_sdr ? VK_IMAGE_USAGE_TRANSFER_SRC_BIT : 0);
    info.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    // The engine renders upright in the Android window's logical orientation.
    // With currentTransform on rotated displays, the compositor interprets
    // those pixels as already rotated, yielding a sideways, reduced frame.
    info.preTransform =
        (capabilities.supportedTransforms & VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR) ? VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR : capabilities.currentTransform;
    info.compositeAlpha = composite_alpha;
    info.presentMode = VK_PRESENT_MODE_FIFO_KHR;
    if (!limitedAddressSpace && m_vsync_preference && !m_vsync_preference() && m_vk.get_surface_present_modes)
    {
        xr_vector<VkPresentModeKHR> modes;
        if (enumerate<VkPresentModeKHR>(
                [&](uint32_t* count, VkPresentModeKHR* values)
                {
                    return m_vk.get_surface_present_modes(physical_device, surface, count, values);
                },
                modes))
        {
            for (const auto mode : { VK_PRESENT_MODE_IMMEDIATE_KHR, VK_PRESENT_MODE_MAILBOX_KHR })
            {
                if (std::find(modes.begin(), modes.end(), mode) == modes.end())
                    continue;
                info.presentMode = mode;
                break;
            }
        }
    }
    info.clipped = VK_TRUE;
    constexpr VkImageUsageFlags frame_interpolation_usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (!use_hdr10 &&
        !offscreen_sdr &&
        m_swapchain_create &&
        m_swapchain_context.device == m_device &&
        (capabilities.supportedUsageFlags & frame_interpolation_usage) == frame_interpolation_usage)
    {
        const VkSwapchainCreateInfoKHR native_info = info;
        const FrameDispatch native_dispatch = m_native_vk;
        FrameSwapchainCreateContext callback_context = m_swapchain_context;
        callback_context.scene_extent = m_extent;
        VkSwapchainKHR replacement = VK_NULL_HANDLE;
        bool frame_interpolation = false;
        xr_string callback_error;
        if (m_swapchain_create(info, callback_context, m_vk, replacement, frame_interpolation, m_swapchain_data, callback_error))
        {
            if (!replacement || !m_vk.destroy_swapchain || !m_vk.get_swapchain_images || !m_vk.acquire_next_image || !m_vk.queue_present)
            {
                error = "frame interpolation returned an incomplete replacement swapchain";
                if (replacement && m_vk.destroy_swapchain)
                    m_vk.destroy_swapchain(m_device, replacement, nullptr);
                m_vk = native_dispatch;
                return false;
            }
            m_swapchain = replacement;
            m_frame_interpolation_swapchain = frame_interpolation;
        }
        else
        {
            // Frame interpolation is optional. Restore the ordinary SDL
            // swapchain path when the provider cannot initialize its backend.
            info = native_info;
            m_vk = native_dispatch;
        }
    }
    if (!m_swapchain)
    {
        const VkResult result = m_vk.create_swapchain(m_device, &info, nullptr, &m_swapchain);
        if (result != VK_SUCCESS)
        {
            record_surface_error(result);
            error = "vkCreateSwapchainKHR failed: " + xr_to_string(result);
            return false;
        }
    }
    m_offscreen_sdr = offscreen_sdr;
    m_format = surface_format.format;
    m_color_space = surface_format.colorSpace;
    m_hdr10_surface_available = hdr10_available;
    m_hdr_metadata_peak = m_hdr_metadata_black = -1.f;

    if (!enumerate<VkImage>(
            [&](uint32_t* count, VkImage* values)
            {
                return m_vk.get_swapchain_images(m_device, m_swapchain, count, values);
            },
            m_images))
    {
        error = "could not enumerate Vulkan swapchain images";
        return false;
    }
    m_present_mode = info.presentMode;
    return true;
}

void FrameContext::update_hdr_metadata(float paper_white, float peak, float black)
{
    if (!hdr10_active() || !m_swapchain || !m_vk.set_hdr_metadata || !std::isfinite(paper_white) || !std::isfinite(peak) || !std::isfinite(black))
        return;
    peak = std::clamp(peak, 80.f, 10000.f);
    paper_white = std::clamp(paper_white, 80.f, peak);
    black = std::clamp(black, 0.f, paper_white - 1.f);
    if (peak == m_hdr_metadata_peak && black == m_hdr_metadata_black)
        return;
    VkHdrMetadataEXT metadata{};
    metadata.sType = VK_STRUCTURE_TYPE_HDR_METADATA_EXT;
    metadata.displayPrimaryRed = { 0.708f, 0.292f };
    metadata.displayPrimaryGreen = { 0.170f, 0.797f };
    metadata.displayPrimaryBlue = { 0.131f, 0.046f };
    metadata.whitePoint = { 0.3127f, 0.3290f };
    metadata.maxLuminance = peak;
    metadata.minLuminance = black;
    metadata.maxContentLightLevel = peak;
    // Frame-average luminance is unknown without measuring the encoded frames.
    m_vk.set_hdr_metadata(m_device, 1, &m_swapchain, &metadata);
    m_hdr_metadata_peak = peak;
    m_hdr_metadata_black = black;
}

bool FrameContext::create_scene_colors(xr_string& error)
{
    VkFormatProperties properties{};
    m_vk.get_format_properties(m_physical_device, m_scene_format, &properties);
    const VkFormatFeatureFlags sampled = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
    m_scene_color_sampled = m_compute_queue_family == m_queue_family && (properties.optimalTilingFeatures & sampled) == sampled;
    for (size_t i = 0; i < m_images.size(); ++i)
    {
        VkImageCreateInfo info{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
        info.imageType = VK_IMAGE_TYPE_2D;
        info.format = m_scene_format;
        info.extent = { m_extent.width, m_extent.height, 1 };
        info.mipLevels = info.arrayLayers = 1;
        info.samples = VK_SAMPLE_COUNT_1_BIT;
        info.tiling = VK_IMAGE_TILING_OPTIMAL;
        constexpr VkImageUsageFlags attachment = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        info.usage = attachment | (m_scene_color_sampled ? VK_IMAGE_USAGE_SAMPLED_BIT : 0);
        info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VkImage image = VK_NULL_HANDLE;
        if (!m_frame_image_pool.acquire(info, image, error))
        {
            if (!m_scene_color_sampled)
            {
                error = "independent scene color: " + error;
                return false;
            }
            m_scene_color_sampled = false;
            info.usage = attachment;
            if (!m_frame_image_pool.acquire(info, image, error))
            {
                error = "independent scene color: " + error;
                return false;
            }
        }
        m_scene_images.push_back(image);
        VkImageViewCreateInfo view{ VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
        view.image = image;
        view.viewType = VK_IMAGE_VIEW_TYPE_2D;
        view.format = m_scene_format;
        view.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        view.subresourceRange.levelCount = view.subresourceRange.layerCount = 1;
        VkImageView output = VK_NULL_HANDLE;
        if (m_vk.create_image_view(m_device, &view, nullptr, &output) != VK_SUCCESS)
        {
            error = "could not create independent scene color view";
            return false;
        }
        m_scene_views.push_back(output);
    }
    return true;
}

bool FrameContext::create_multisampled_scene_colors(xr_string& error)
{
    if (m_scene_samples == VK_SAMPLE_COUNT_1_BIT)
        return true;
    if (!m_postprocess)
    {
        error = "multisampled scene color requires the frame image pool";
        return false;
    }
    for (size_t i = 0; i < m_images.size(); ++i)
    {
        VkImageCreateInfo info{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
        info.imageType = VK_IMAGE_TYPE_2D;
        info.format = m_scene_format;
        info.extent = { m_extent.width, m_extent.height, 1 };
        info.mipLevels = info.arrayLayers = 1;
        info.samples = m_scene_samples;
        info.tiling = VK_IMAGE_TILING_OPTIMAL;
        info.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VkImage image = VK_NULL_HANDLE;
        if (!m_frame_image_pool.acquire(info, image, error))
        {
            error = "multisampled scene color: " + error;
            return false;
        }
        m_multisampled_scene_images.push_back(image);
        VkImageViewCreateInfo view{ VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
        view.image = image;
        view.viewType = VK_IMAGE_VIEW_TYPE_2D;
        view.format = m_scene_format;
        view.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        view.subresourceRange.levelCount = view.subresourceRange.layerCount = 1;
        VkImageView output = VK_NULL_HANDLE;
        if (m_vk.create_image_view(m_device, &view, nullptr, &output) != VK_SUCCESS)
        {
            error = "could not create multisampled scene color view";
            return false;
        }
        m_multisampled_scene_views.push_back(output);
    }
    return true;
}

bool FrameContext::request_scene_samples(VkSampleCountFlagBits samples, xr_string& error)
{
    if (samples != VK_SAMPLE_COUNT_1_BIT && samples != VK_SAMPLE_COUNT_2_BIT && samples != VK_SAMPLE_COUNT_4_BIT && samples != VK_SAMPLE_COUNT_8_BIT)
    {
        error = "scene sample count must be 1x, 2x, 4x or 8x";
        return false;
    }
    if (samples != VK_SAMPLE_COUNT_1_BIT && (!m_postprocess || m_depth_format == VK_FORMAT_UNDEFINED))
    {
        error = "multisampled scene rendering requires postprocess targets and a depth attachment";
        return false;
    }
    m_scene_samples = samples;
    error.clear();
    return true;
}

bool FrameContext::request_scene_extent(VkExtent2D extent, xr_string& error)
{
    if ((extent.width == 0) != (extent.height == 0) || ((extent.width || extent.height) && (!m_postprocess || !m_device)))
    {
        error = "independent scene extent requires a live postprocess frame context";
        return false;
    }
    m_requested_scene_extent = extent;
    m_scene_scale_reference = {};
    error.clear();
    return true;
}

std::array<VkSubpassDependency, 2> FrameContext::scene_pass_dependencies(bool has_depth_attachment) const
{
    std::array<VkSubpassDependency, 2> dependencies{};
    dependencies[0].srcSubpass = VK_SUBPASS_EXTERNAL;
    dependencies[0].dstSubpass = 0;
    dependencies[0].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dependencies[0].dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dependencies[0].dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    if (has_depth_attachment)
    {
        dependencies[0].srcStageMask |= m_preserve_prepass_depth ? VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT : VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
        dependencies[0].dstStageMask |= VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
        dependencies[0].srcAccessMask |= m_preserve_prepass_depth ? VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT : 0;
        dependencies[0].dstAccessMask |= VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    }
    dependencies[1].srcSubpass = 0;
    dependencies[1].dstSubpass = VK_SUBPASS_EXTERNAL;
    dependencies[1].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dependencies[1].dstStageMask = m_allow_readback ? VK_PIPELINE_STAGE_TRANSFER_BIT : VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;
    dependencies[1].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    dependencies[1].dstAccessMask = m_allow_readback ? VK_ACCESS_TRANSFER_READ_BIT : 0;
    if (m_scene_samples != VK_SAMPLE_COUNT_1_BIT)
    {
        dependencies[1].dstStageMask |= VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
        dependencies[1].dstAccessMask |= VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
            VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    }
    // The overlay loads color after the refraction copy and loads depth from
    // the scene pass. Both passes share framebuffers and graphics pipelines.
    if (m_allow_readback && m_preserve_prepass_depth && has_depth_attachment)
    {
        constexpr VkPipelineStageFlags depth_tests = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
        dependencies[0].srcStageMask |= VK_PIPELINE_STAGE_TRANSFER_BIT | depth_tests;
        dependencies[0].dstStageMask |= depth_tests;
        dependencies[0].srcAccessMask |= VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    }
    return dependencies;
}

bool FrameContext::prepare_prepass_color()
{
    if (m_lighting_load_pass)
        return true;
    if (!m_lighting_color_pass || m_scene_views.empty() || m_scene_views.size() != m_images.size() || m_scene_samples != VK_SAMPLE_COUNT_1_BIT || !m_allow_readback)
        return false;
    VkAttachmentDescription color{};
    color.format = m_scene_format;
    color.samples = VK_SAMPLE_COUNT_1_BIT;
    color.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    color.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    color.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    color.initialLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    color.finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    const VkAttachmentReference reference{ 0, color.initialLayout };
    VkSubpassDescription subpass{};
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.colorAttachmentCount = 1;
    subpass.pColorAttachments = &reference;
    // Match the existing color-only pipelines and framebuffers. The graph
    // supplies the write -> load barrier before this compatible pass begins.
    const auto dependencies = scene_pass_dependencies(false);
    VkRenderPassCreateInfo info{ VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO };
    info.attachmentCount = 1;
    info.pAttachments = &color;
    info.subpassCount = 1;
    info.pSubpasses = &subpass;
    info.dependencyCount = uint32_t(dependencies.size());
    info.pDependencies = dependencies.data();
    VkRenderPass pass{};
    if (m_vk.targets.create(m_vk.create_render_pass, m_device, info, &pass) != VK_SUCCESS)
        return false;
    m_lighting_load_pass = pass;
    return true;
}

bool FrameContext::create_render_targets(xr_string& error)
{
    m_scene_format = m_format;
    if ((m_linear_scene || hdr10_active()) && m_postprocess && m_requested_scene_extent.width && !m_frame_interpolation_swapchain)
    {
        VkFormatProperties properties{};
        m_vk.get_format_properties(m_physical_device, VK_FORMAT_R16G16B16A16_SFLOAT, &properties);
        constexpr VkFormatFeatureFlags required = VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT |
            VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT |
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
        if ((properties.optimalTilingFeatures & required) == required)
            m_scene_format = VK_FORMAT_R16G16B16A16_SFLOAT;
    }
    m_scene_depth_attached = false;
    m_scene_depth_images.clear();
    if ((m_requested_scene_extent.width || m_offscreen_sdr) && !create_scene_colors(error))
        return false;
    if (!create_multisampled_scene_colors(error))
        return false;
    VkAttachmentDescription attachments[3]{};
    attachments[0].format = m_scene_format;
    attachments[0].samples = m_scene_samples;
    attachments[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    attachments[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    attachments[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    attachments[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    attachments[0].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    attachments[0].finalLayout = m_scene_samples == VK_SAMPLE_COUNT_1_BIT ?
        (m_allow_readback ? VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL : VK_IMAGE_LAYOUT_PRESENT_SRC_KHR) :
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    uint32_t depth_attachment = 1;
    uint32_t resolve_attachment = UINT32_MAX;
    VkAttachmentReference color{ 0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
    VkAttachmentReference resolve{};
    if (m_scene_samples != VK_SAMPLE_COUNT_1_BIT)
    {
        resolve_attachment = 1;
        attachments[resolve_attachment].format = m_scene_format;
        attachments[resolve_attachment].samples = VK_SAMPLE_COUNT_1_BIT;
        attachments[resolve_attachment].loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        attachments[resolve_attachment].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        attachments[resolve_attachment].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        attachments[resolve_attachment].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        attachments[resolve_attachment].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        attachments[resolve_attachment].finalLayout = m_allow_readback ? VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL : VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        resolve = { resolve_attachment, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
        depth_attachment = 2;
    }
    attachments[depth_attachment].format = m_depth_format;
    attachments[depth_attachment].samples = m_scene_samples;
    attachments[depth_attachment].loadOp = m_preserve_prepass_depth ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_CLEAR;
    attachments[depth_attachment].storeOp = m_preserve_prepass_depth ? VK_ATTACHMENT_STORE_OP_STORE : VK_ATTACHMENT_STORE_OP_DONT_CARE;
    attachments[depth_attachment].initialLayout = m_preserve_prepass_depth ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED;
    attachments[depth_attachment].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    VkAttachmentReference depth{ depth_attachment, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL };
    VkSubpassDescription subpass{};
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.colorAttachmentCount = 1;
    subpass.pColorAttachments = &color;
    if (resolve_attachment != UINT32_MAX)
        subpass.pResolveAttachments = &resolve;
    if (m_depth_format != VK_FORMAT_UNDEFINED)
        subpass.pDepthStencilAttachment = &depth;

    const auto dependencies = scene_pass_dependencies(m_depth_format != VK_FORMAT_UNDEFINED);

    VkRenderPassCreateInfo render_pass_info{};
    render_pass_info.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    render_pass_info.attachmentCount = m_depth_format != VK_FORMAT_UNDEFINED ? (m_scene_samples == VK_SAMPLE_COUNT_1_BIT ? 2u : 3u) : 1u;
    render_pass_info.pAttachments = attachments;
    render_pass_info.subpassCount = 1;
    render_pass_info.pSubpasses = &subpass;
    render_pass_info.dependencyCount = static_cast<uint32_t>(dependencies.size());
    render_pass_info.pDependencies = dependencies.data();
    if (m_vk.targets.create(m_vk.create_render_pass, m_device, render_pass_info, &m_render_pass) != VK_SUCCESS)
    {
        error = "vkCreateRenderPass failed";
        return false;
    }
    if (m_preserve_prepass_depth && m_allow_readback && m_depth_format != VK_FORMAT_UNDEFINED && m_scene_samples == VK_SAMPLE_COUNT_1_BIT)
    {
        subpass.pDepthStencilAttachment = nullptr;
        render_pass_info.attachmentCount = 1;
        // The full-screen lighting draw initializes every color pixel.
        attachments[0].loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        // The frame graph synchronizes sampled inputs. The depth attachment
        // dependency belongs to the later forward overlay.
        const auto color_dependencies = scene_pass_dependencies(false);
        render_pass_info.pDependencies = color_dependencies.data();
        if (m_vk.targets.create(m_vk.create_render_pass, m_device, render_pass_info, &m_lighting_color_pass) != VK_SUCCESS)
        {
            error = "cannot create Vulkan color-only lighting pass";
            return false;
        }
#ifdef XRAY_VK_PASS_BEGIN_PROBE
        attachments[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        if (m_vk.targets.create(m_vk.create_render_pass, m_device, render_pass_info, &m_lighting_color_clear_pass) != VK_SUCCESS)
        {
            error = "cannot create Vulkan color-only lighting clear probe";
            return false;
        }
#endif
    }

    m_image_views.reserve(m_images.size());
    m_depth_images.reserve(m_images.size());
    m_depth_memories.reserve(m_images.size());
    m_depth_views.reserve(m_images.size());
    m_framebuffers.reserve(m_images.size());
    for (size_t image_index = 0; image_index < m_images.size(); ++image_index)
    {
        const VkImage image = m_images[image_index];
        VkImageViewCreateInfo view_info{};
        view_info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        view_info.image = image;
        view_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
        view_info.format = m_format;
        view_info.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        view_info.subresourceRange.levelCount = 1;
        view_info.subresourceRange.layerCount = 1;
        VkImageView view = VK_NULL_HANDLE;
        if (m_vk.create_image_view(m_device, &view_info, nullptr, &view) != VK_SUCCESS)
        {
            error = "vkCreateImageView failed";
            return false;
        }
        m_image_views.push_back(view);

        VkImageView framebuffer_views[3]{ view, VK_NULL_HANDLE, VK_NULL_HANDLE };
        const bool borrowed_depth_pending = m_preserve_prepass_depth && m_scene_samples != VK_SAMPLE_COUNT_1_BIT;
        if (m_depth_format != VK_FORMAT_UNDEFINED && !borrowed_depth_pending)
        {
            VkImageCreateInfo image_info{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
            image_info.imageType = VK_IMAGE_TYPE_2D;
            image_info.format = m_depth_format;
            image_info.extent = { m_extent.width, m_extent.height, 1 };
            image_info.mipLevels = image_info.arrayLayers = 1;
            image_info.samples = m_scene_samples;
            image_info.tiling = VK_IMAGE_TILING_OPTIMAL;
            image_info.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
            image_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            VkImage depth_image = VK_NULL_HANDLE;
            if (m_postprocess)
            {
                if (!m_frame_image_pool.acquire(image_info, depth_image, error))
                {
                    error = "depth attachment: " + error;
                    return false;
                }
            }
            else
            {
                if (m_vk.create_image(m_device, &image_info, nullptr, &depth_image) != VK_SUCCESS)
                {
                    error = "vkCreateImage failed for depth attachment";
                    return false;
                }
            }
            m_depth_images.push_back(depth_image);
            if (!m_postprocess)
            {
                VkMemoryRequirements requirements{};
                m_vk.get_image_memory_requirements(m_device, depth_image, &requirements);
                uint32_t memory_type = UINT32_MAX;
                for (uint32_t i = 0; i < m_memory_properties.memoryTypeCount; ++i)
                    if ((requirements.memoryTypeBits & (1u << i)) && (m_memory_properties.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
                    {
                        memory_type = i;
                        break;
                    }
                if (memory_type == UINT32_MAX)
                {
                    error = "no device-local memory type for depth attachment";
                    return false;
                }
                VkMemoryAllocateInfo allocation{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
                allocation.allocationSize = requirements.size;
                allocation.memoryTypeIndex = memory_type;
                VkDeviceMemory memory = VK_NULL_HANDLE;
                if (m_vk.allocate_memory(m_device, &allocation, nullptr, &memory) != VK_SUCCESS)
                {
                    error = "vkAllocateMemory failed for depth attachment";
                    return false;
                }
                if (m_vk.bind_image_memory(m_device, depth_image, memory, 0) != VK_SUCCESS)
                {
                    m_vk.free_memory(m_device, memory, nullptr);
                    error = "vkBindImageMemory failed for depth attachment";
                    return false;
                }
                m_depth_memories.push_back(memory);
            }
            VkImageViewCreateInfo depth_view_info{ VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
            depth_view_info.image = depth_image;
            depth_view_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
            depth_view_info.format = m_depth_format;
            depth_view_info.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
            depth_view_info.subresourceRange.levelCount = depth_view_info.subresourceRange.layerCount = 1;
            VkImageView depth_view = VK_NULL_HANDLE;
            if (m_vk.create_image_view(m_device, &depth_view_info, nullptr, &depth_view) != VK_SUCCESS)
            {
                error = "vkCreateImageView failed for depth attachment";
                return false;
            }
            m_depth_views.push_back(depth_view);
            framebuffer_views[m_scene_samples == VK_SAMPLE_COUNT_1_BIT ? 1 : 2] = depth_view;
        }

        if (m_scene_samples != VK_SAMPLE_COUNT_1_BIT)
        {
            framebuffer_views[0] = m_multisampled_scene_views[image_index];
            framebuffer_views[1] = m_scene_views.empty() ? view : m_scene_views[image_index];
        }
        else if (!m_scene_views.empty())
            framebuffer_views[0] = m_scene_views[image_index];
        if (m_lighting_color_pass)
        {
            const VkFramebufferCreateInfo lighting_info{ VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, nullptr, 0, m_lighting_color_pass, 1, framebuffer_views,
                m_extent.width, m_extent.height, 1 };
            VkFramebuffer framebuffer = VK_NULL_HANDLE;
            if (m_vk.targets.create(m_vk.create_framebuffer, m_device, lighting_info, &framebuffer) != VK_SUCCESS)
            {
                error = "cannot create Vulkan color-only lighting framebuffer";
                return false;
            }
            m_lighting_color_framebuffers.push_back(framebuffer);
        }
        // The multisampled G-buffer owns this depth image. The game attaches
        // it after G-buffer target creation, before any frame can be recorded.
        if (borrowed_depth_pending)
            continue;
        VkFramebufferCreateInfo framebuffer_info{};
        framebuffer_info.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        framebuffer_info.renderPass = m_render_pass;
        framebuffer_info.attachmentCount = m_depth_format != VK_FORMAT_UNDEFINED ? (m_scene_samples == VK_SAMPLE_COUNT_1_BIT ? 2u : 3u) : 1u;
        framebuffer_info.pAttachments = framebuffer_views;
        framebuffer_info.width = m_extent.width;
        framebuffer_info.height = m_extent.height;
        framebuffer_info.layers = 1;
        VkFramebuffer framebuffer = VK_NULL_HANDLE;
        if (m_vk.targets.create(m_vk.create_framebuffer, m_device, framebuffer_info, &framebuffer) != VK_SUCCESS)
        {
            error = "vkCreateFramebuffer failed";
            return false;
        }
        m_framebuffers.push_back(framebuffer);
    }
    if (m_postprocess && !create_postprocess_targets(error, hdr10_active() ? VK_FORMAT_R16G16B16A16_SFLOAT : VK_FORMAT_UNDEFINED))
        return false;
    return true;
}

VkImageView FrameContext::composite_view(uint32_t index) const
{
    const auto& views = m_composite_views.empty() ? m_image_views : m_composite_views;
    return index < views.size() ? views[index] : VK_NULL_HANDLE;
}

bool FrameContext::create_spatial_fxaa_targets(xr_string& error)
{
    // The bloom bright pass and this filter share a single-color render pass.
    // A floating-point target also avoids quantizing a filtered SDR image.
    if (!m_bloom_pass || m_post_mip_levels == 1 || (m_scene_format == VK_FORMAT_R16G16B16A16_SFLOAT && m_bloom_format != m_scene_format))
        return false;
    VkImageCreateInfo image{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
    image.imageType = VK_IMAGE_TYPE_2D;
    image.format = m_bloom_format;
    image.extent = { m_extent.width, m_extent.height, 1 };
    image.mipLevels = image.arrayLayers = 1;
    image.samples = VK_SAMPLE_COUNT_1_BIT;
    image.tiling = VK_IMAGE_TILING_OPTIMAL;
    image.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    VkImageViewCreateInfo view{ VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
    view.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view.format = image.format;
    view.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
    VkFramebufferCreateInfo framebuffer{ VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO };
    framebuffer.renderPass = m_bloom_pass;
    framebuffer.attachmentCount = framebuffer.layers = 1;
    framebuffer.width = m_extent.width;
    framebuffer.height = m_extent.height;
    for (size_t i = 0; i < m_images.size(); ++i)
    {
        auto& target = m_spatial_fxaa_targets.emplace_back();
        if (!m_frame_image_pool.acquire(image, target.image, error) ||
            !m_post_image_states.register_image(target.image, view.subresourceRange, ImageUse::Undefined, error))
            break;
        view.image = target.image;
        if (m_vk.create_image_view(m_device, &view, nullptr, &target.view) != VK_SUCCESS)
        {
            error = "could not create the spatial FXAA view";
            break;
        }
        framebuffer.pAttachments = &target.view;
        if (m_vk.targets.create(m_vk.create_framebuffer, m_device, framebuffer, &target.framebuffer) != VK_SUCCESS)
        {
            error = "could not create the spatial FXAA framebuffer";
            break;
        }
    }
    if (error.empty() && m_spatial_fxaa_targets.size() == m_images.size())
        return true;
    destroy_spatial_fxaa_targets();
    return false;
}

void FrameContext::destroy_spatial_fxaa_targets()
{
    for (const auto& target : m_spatial_fxaa_targets)
    {
        if (target.framebuffer)
            m_vk.targets.destroyFramebuffer(m_vk.destroy_framebuffer, m_device, target.framebuffer);
        if (target.view)
            m_vk.destroy_image_view(m_device, target.view, nullptr);
        if (target.image)
        {
            m_post_image_states.forget_image(target.image);
            m_frame_image_pool.release(target.image);
        }
    }
    m_spatial_fxaa_targets.clear();
    set_spatial_fxaa(nullptr, nullptr);
}

bool FrameContext::create_postprocess_targets(xr_string& error, VkFormat composite_format)
{
    m_composite_format = composite_format == VK_FORMAT_UNDEFINED ? m_format : composite_format;
    const bool independent_composite = m_offscreen_sdr || m_composite_format != m_format;
    VkFormatProperties format_properties{};
    m_vk.get_format_properties(m_physical_device, m_scene_format, &format_properties);
    const auto required = VK_FORMAT_FEATURE_BLIT_SRC_BIT | VK_FORMAT_FEATURE_BLIT_DST_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
    m_post_mip_levels = m_vk.cmd_blit_image && (format_properties.optimalTilingFeatures & required) == required ?
        1u + uint32_t(std::floor(std::log2(std::max(m_extent.width, m_extent.height)))) :
        1u;
    m_bloom_extent = { std::max(1u, m_extent.width / 2), std::max(1u, m_extent.height / 2) };
    VkFormatProperties bloom_properties{};
    m_vk.get_format_properties(m_physical_device, VK_FORMAT_R16G16B16A16_SFLOAT, &bloom_properties);
    const VkFormatFeatureFlags bloom_required = VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | required;
    m_bloom_format = (bloom_properties.optimalTilingFeatures & bloom_required) == bloom_required ? VK_FORMAT_R16G16B16A16_SFLOAT : m_format;
    m_bloom_mip_levels = 1;
    if (m_post_mip_levels > 1)
        while (m_bloom_mip_levels < 8 && (std::min(m_bloom_extent.width, m_bloom_extent.height) >> m_bloom_mip_levels) >= 8)
            ++m_bloom_mip_levels;
    VkAttachmentDescription color{};
    color.format = m_composite_format;
    color.samples = VK_SAMPLE_COUNT_1_BIT;
    color.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    color.initialLayout = m_scene_images.empty() ? VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED;
    color.finalLayout = m_allow_readback || independent_composite ? VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL : VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    const VkAttachmentReference reference{ 0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
    VkSubpassDescription subpass{};
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.colorAttachmentCount = 1;
    subpass.pColorAttachments = &reference;
    VkSubpassDependency deps[2]{};
    deps[0].srcSubpass = VK_SUBPASS_EXTERNAL;
    deps[0].dstSubpass = 0;
    deps[0].srcStageMask = VK_PIPELINE_STAGE_TRANSFER_BIT;
    deps[0].dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    deps[0].srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    deps[0].dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    if (!m_scene_images.empty())
    {
        // The composite and UI load passes share framebuffers and UI pipelines.
        deps[0].srcStageMask |= VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        deps[0].srcAccessMask |= VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        deps[0].dstAccessMask |= VK_ACCESS_COLOR_ATTACHMENT_READ_BIT;
    }
    deps[1].srcSubpass = 0;
    deps[1].dstSubpass = VK_SUBPASS_EXTERNAL;
    deps[1].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    deps[1].dstStageMask = VK_PIPELINE_STAGE_TRANSFER_BIT;
    deps[1].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    deps[1].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    VkRenderPassCreateInfo pass{ VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO };
    pass.attachmentCount = 1;
    pass.pAttachments = &color;
    pass.subpassCount = 1;
    pass.pSubpasses = &subpass;
    pass.dependencyCount = 2;
    pass.pDependencies = deps;
    if (m_vk.targets.create(m_vk.create_render_pass, m_device, pass, &m_composite_pass) != VK_SUCCESS)
    {
        error = "could not create Vulkan postprocess render pass";
        return false;
    }
    if (independent_composite)
    {
        VkAttachmentDescription output = color;
        output.format = m_format;
        output.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        output.finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        VkRenderPassCreateInfo output_pass = pass;
        output_pass.pAttachments = &output;
        const VkSubpassDependency acquire_dependency{ VK_SUBPASS_EXTERNAL, 0, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, 0 };
        output_pass.dependencyCount = 1;
        output_pass.pDependencies = &acquire_dependency;
        if (m_vk.targets.create(m_vk.create_render_pass, m_device, output_pass, &m_display_output_pass) != VK_SUCCESS)
        {
            error = "could not create Vulkan display encoding render pass";
            return false;
        }
    }
    if (!m_scene_images.empty())
    {
        color.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        color.initialLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        if (m_vk.targets.create(m_vk.create_render_pass, m_device, pass, &m_presentation_pass) != VK_SUCCESS)
        {
            error = "could not create native-resolution UI load pass";
            return false;
        }
    }
    if (m_frame_interpolation_swapchain && m_presentation_pass)
    {
        VkAttachmentDescription ui_color = color;
        ui_color.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        ui_color.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        ui_color.finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        VkRenderPassCreateInfo ui_pass = pass;
        ui_pass.pAttachments = &ui_color;
        if (m_vk.targets.create(m_vk.create_render_pass, m_device, ui_pass, &m_ui_clear_pass) != VK_SUCCESS)
        {
            error = "could not create FSR UI composition clear render pass";
            return false;
        }
    }
    VkAttachmentDescription bloom_color{};
    bloom_color.format = m_bloom_format;
    bloom_color.samples = VK_SAMPLE_COUNT_1_BIT;
    bloom_color.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    bloom_color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    bloom_color.initialLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    bloom_color.finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    VkRenderPassCreateInfo bloom_pass{ VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO };
    bloom_pass.attachmentCount = 1;
    bloom_pass.pAttachments = &bloom_color;
    bloom_pass.subpassCount = 1;
    bloom_pass.pSubpasses = &subpass;
    if (m_vk.targets.create(m_vk.create_render_pass, m_device, bloom_pass, &m_bloom_pass) != VK_SUCCESS)
    {
        error = "could not create Vulkan bloom render pass";
        return false;
    }
    bloom_color.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    if (m_vk.targets.create(m_vk.create_render_pass, m_device, bloom_pass, &m_bloom_upsample_pass) != VK_SUCCESS)
    {
        error = "could not create Vulkan bloom upsample render pass";
        return false;
    }
    for (size_t i = 0; i < m_images.size(); ++i)
    {
        const VkImage scene_image = m_scene_images.empty() ? m_images[i] : m_scene_images[i];
        const VkImageSubresourceRange scene_range{ VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        if (!m_post_image_states.register_image(scene_image, scene_range, ImageUse::Undefined, error))
            return false;
        if (!m_multisampled_scene_images.empty() && !m_post_image_states.register_image(m_multisampled_scene_images[i], scene_range, ImageUse::Undefined, error))
            return false;
        if (!m_scene_images.empty() && !m_post_image_states.register_image(m_images[i], scene_range, ImageUse::Undefined, error))
            return false;
        VkImageCreateInfo info{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
        info.imageType = VK_IMAGE_TYPE_2D;
        info.format = m_scene_format;
        info.extent = { m_extent.width, m_extent.height, 1 };
        info.mipLevels = m_post_mip_levels;
        info.arrayLayers = 1;
        info.samples = VK_SAMPLE_COUNT_1_BIT;
        info.tiling = VK_IMAGE_TILING_OPTIMAL;
        info.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | (m_post_mip_levels > 1 ? VK_IMAGE_USAGE_TRANSFER_SRC_BIT : 0);
        m_frame_image_sharing.apply(info);
        VkImage image = VK_NULL_HANDLE;
        if (!m_frame_image_pool.acquire(info, image, error))
        {
            error = "Vulkan postprocess source image: " + error;
            return false;
        }
        m_post_images.push_back(image);
        const VkImageSubresourceRange post_range{ VK_IMAGE_ASPECT_COLOR_BIT, 0, m_post_mip_levels, 0, 1 };
        if (!m_post_image_states.register_image(image, post_range, ImageUse::Undefined, error))
            return false;
        VkImageViewCreateInfo view{ VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
        view.image = image;
        view.viewType = VK_IMAGE_VIEW_TYPE_2D;
        view.format = m_scene_format;
        view.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        view.subresourceRange.levelCount = m_post_mip_levels;
        view.subresourceRange.layerCount = 1;
        VkImageView source = VK_NULL_HANDLE;
        if (m_vk.create_image_view(m_device, &view, nullptr, &source) != VK_SUCCESS)
        {
            error = "could not create Vulkan postprocess source view";
            return false;
        }
        m_post_views.push_back(source);
        view.subresourceRange.levelCount = 1;
        VkImageView base_source = VK_NULL_HANDLE;
        if (m_vk.create_image_view(m_device, &view, nullptr, &base_source) != VK_SUCCESS)
        {
            error = "could not create Vulkan postprocess base-mip view";
            return false;
        }
        m_post_base_views.push_back(base_source);
        view.subresourceRange.levelCount = m_post_mip_levels;
        VkImageCreateInfo bloom_info = info;
        bloom_info.format = m_bloom_format;
        bloom_info.extent = { m_bloom_extent.width, m_bloom_extent.height, 1 };
        bloom_info.mipLevels = m_bloom_mip_levels;
        bloom_info.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        FrameImageSharing{}.apply(bloom_info);
        VkImage bloom_image = VK_NULL_HANDLE;
        if (!m_frame_image_pool.acquire(bloom_info, bloom_image, error))
        {
            error = "Vulkan bloom image: " + error;
            return false;
        }
        m_bloom_images.push_back(bloom_image);
        const VkImageSubresourceRange bloom_range{ VK_IMAGE_ASPECT_COLOR_BIT, 0, m_bloom_mip_levels, 0, 1 };
        if (!m_post_image_states.register_image(bloom_image, bloom_range, ImageUse::Undefined, error))
            return false;
        view.image = bloom_image;
        view.format = m_bloom_format;
        view.subresourceRange.levelCount = m_bloom_mip_levels;
        VkImageView bloom_view = VK_NULL_HANDLE;
        if (m_vk.create_image_view(m_device, &view, nullptr, &bloom_view) != VK_SUCCESS)
        {
            error = "could not create Vulkan bloom source view";
            return false;
        }
        m_bloom_views.push_back(bloom_view);
        view.subresourceRange.levelCount = 1;
        VkImageView bloom_target_view = VK_NULL_HANDLE;
        if (m_vk.create_image_view(m_device, &view, nullptr, &bloom_target_view) != VK_SUCCESS)
        {
            error = "could not create Vulkan bloom target view";
            return false;
        }
        m_bloom_target_views.push_back(bloom_target_view);
        VkFramebufferCreateInfo bloom_framebuffer{ VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO };
        bloom_framebuffer.renderPass = m_bloom_pass;
        bloom_framebuffer.attachmentCount = 1;
        bloom_framebuffer.pAttachments = &m_bloom_target_views.back();
        bloom_framebuffer.width = m_bloom_extent.width;
        bloom_framebuffer.height = m_bloom_extent.height;
        bloom_framebuffer.layers = 1;
        VkFramebuffer bloom_output = VK_NULL_HANDLE;
        if (m_vk.targets.create(m_vk.create_framebuffer, m_device, bloom_framebuffer, &bloom_output) != VK_SUCCESS)
        {
            error = "could not create Vulkan bloom framebuffer";
            return false;
        }
        m_bloom_framebuffers.push_back(bloom_output);
        m_bloom_level_views.emplace_back();
        m_bloom_upsample_framebuffers.emplace_back();
        for (uint32_t mip = 0; mip < m_bloom_mip_levels; ++mip)
        {
            view.subresourceRange.baseMipLevel = mip;
            VkImageView level_view = VK_NULL_HANDLE;
            if (m_vk.create_image_view(m_device, &view, nullptr, &level_view) != VK_SUCCESS)
            {
                error = "could not create Vulkan bloom mip view";
                return false;
            }
            m_bloom_level_views.back().push_back(level_view);
            if (mip + 1 == m_bloom_mip_levels)
                continue;
            VkFramebufferCreateInfo level_framebuffer{ VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO };
            level_framebuffer.renderPass = m_bloom_upsample_pass;
            level_framebuffer.attachmentCount = 1;
            level_framebuffer.pAttachments = &m_bloom_level_views.back().back();
            level_framebuffer.width = std::max(1u, m_bloom_extent.width >> mip);
            level_framebuffer.height = std::max(1u, m_bloom_extent.height >> mip);
            level_framebuffer.layers = 1;
            VkFramebuffer level_output = VK_NULL_HANDLE;
            if (m_vk.targets.create(m_vk.create_framebuffer, m_device, level_framebuffer, &level_output) != VK_SUCCESS)
            {
                error = "could not create Vulkan bloom upsample framebuffer";
                return false;
            }
            m_bloom_upsample_framebuffers.back().push_back(level_output);
        }
        if (independent_composite)
        {
            VkImageCreateInfo composition{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
            composition.imageType = VK_IMAGE_TYPE_2D;
            composition.format = m_composite_format;
            composition.extent = { m_presentation_extent.width, m_presentation_extent.height, 1 };
            composition.mipLevels = composition.arrayLayers = 1;
            composition.samples = VK_SAMPLE_COUNT_1_BIT;
            composition.tiling = VK_IMAGE_TILING_OPTIMAL;
            composition.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
            composition.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            VkImage image{};
            if (!m_frame_image_pool.acquire(composition, image, error))
                return false;
            m_composite_images.push_back(image);
            if (!m_post_image_states.register_image(image, scene_range, ImageUse::Undefined, error))
                return false;
            VkImageViewCreateInfo view{ VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
            view.image = image;
            view.viewType = VK_IMAGE_VIEW_TYPE_2D;
            view.format = m_composite_format;
            view.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
            VkImageView output{};
            if (m_vk.create_image_view(m_device, &view, nullptr, &output) != VK_SUCCESS)
            {
                error = "could not create independent presentation composition view";
                return false;
            }
            m_composite_views.push_back(output);
        }
        VkFramebufferCreateInfo framebuffer{ VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO };
        framebuffer.renderPass = m_composite_pass;
        framebuffer.attachmentCount = 1;
        const VkImageView composite_attachment = composite_view(static_cast<uint32_t>(i));
        framebuffer.pAttachments = &composite_attachment;
        framebuffer.width = m_presentation_extent.width;
        framebuffer.height = m_presentation_extent.height;
        framebuffer.layers = 1;
        VkFramebuffer output = VK_NULL_HANDLE;
        if (m_vk.targets.create(m_vk.create_framebuffer, m_device, framebuffer, &output) != VK_SUCCESS)
        {
            error = "could not create Vulkan postprocess framebuffer";
            return false;
        }
        m_composite_framebuffers.push_back(output);
        if (m_display_output_pass)
        {
            framebuffer.renderPass = m_display_output_pass;
            framebuffer.pAttachments = &m_image_views[i];
            VkFramebuffer encoded{};
            if (m_vk.targets.create(m_vk.create_framebuffer, m_device, framebuffer, &encoded) != VK_SUCCESS)
            {
                error = "could not create Vulkan display encoding framebuffer";
                return false;
            }
            m_display_output_framebuffers.push_back(encoded);
        }

        if (m_ui_clear_pass)
        {
            VkImageCreateInfo ui_info{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
            ui_info.imageType = VK_IMAGE_TYPE_2D;
            ui_info.format = m_composite_format;
            ui_info.extent = { m_presentation_extent.width, m_presentation_extent.height, 1 };
            ui_info.mipLevels = ui_info.arrayLayers = 1;
            ui_info.samples = VK_SAMPLE_COUNT_1_BIT;
            ui_info.tiling = VK_IMAGE_TILING_OPTIMAL;
            ui_info.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
            ui_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            VkImage ui_image = VK_NULL_HANDLE;
            if (!m_frame_image_pool.acquire(ui_info, ui_image, error))
            {
                error = "FSR UI composition image: " + error;
                return false;
            }
            m_frame_generation_ui_images.push_back(ui_image);
            VkImageViewCreateInfo ui_view{ VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
            ui_view.image = ui_image;
            ui_view.viewType = VK_IMAGE_VIEW_TYPE_2D;
            ui_view.format = m_composite_format;
            ui_view.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            ui_view.subresourceRange.levelCount = 1;
            ui_view.subresourceRange.layerCount = 1;
            VkImageView image_view = VK_NULL_HANDLE;
            if (m_vk.create_image_view(m_device, &ui_view, nullptr, &image_view) != VK_SUCCESS)
            {
                error = "could not create FSR UI composition image view";
                return false;
            }
            m_frame_generation_ui_views.push_back(image_view);
            VkFramebufferCreateInfo ui_framebuffer{ VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO };
            ui_framebuffer.renderPass = m_ui_clear_pass;
            ui_framebuffer.attachmentCount = 1;
            ui_framebuffer.pAttachments = &m_frame_generation_ui_views.back();
            ui_framebuffer.width = m_presentation_extent.width;
            ui_framebuffer.height = m_presentation_extent.height;
            ui_framebuffer.layers = 1;
            VkFramebuffer ui_output = VK_NULL_HANDLE;
            if (m_vk.targets.create(m_vk.create_framebuffer, m_device, ui_framebuffer, &ui_output) != VK_SUCCESS)
            {
                error = "could not create FSR UI composition framebuffer";
                return false;
            }
            m_frame_generation_ui_framebuffers.push_back(ui_output);
        }
    }
    return true;
}

bool FrameContext::attach_scene_depth(const xr_vector<VkImageView>& views, const xr_vector<VkImage>& images, xr_string& error)
{
    if (!m_preserve_prepass_depth ||
        !m_render_pass ||
        (views.empty() != images.empty()) ||
        (!views.empty() &&
            (views.size() != m_image_views.size() ||
                images.size() != views.size() ||
                std::any_of(views.begin(), views.end(),
                    [](VkImageView view)
                    {
                        return !view;
                    }) ||
                std::any_of(images.begin(), images.end(),
                    [](VkImage image)
                    {
                        return !image;
                    }))))
    {
        error = "invalid borrowed Vulkan scene depth views";
        return false;
    }
    xr_vector<VkFramebuffer> replacements;
    replacements.reserve(m_image_views.size());
    for (size_t i = 0; i < m_image_views.size(); ++i)
    {
        VkImageView attachments[3]{};
        uint32_t attachment_count = 2;
        if (m_scene_samples == VK_SAMPLE_COUNT_1_BIT)
        {
            attachments[0] = m_scene_views.empty() ? m_image_views[i] : m_scene_views[i];
            attachments[1] = views.empty() ? m_depth_views[i] : views[i];
        }
        else
        {
            attachments[0] = m_multisampled_scene_views[i];
            attachments[1] = m_scene_views.empty() ? m_image_views[i] : m_scene_views[i];
            attachments[2] = views.empty() ? m_depth_views[i] : views[i];
            attachment_count = 3;
        }
        VkFramebufferCreateInfo info{ VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO };
        info.renderPass = m_render_pass;
        info.attachmentCount = attachment_count;
        info.pAttachments = attachments;
        info.width = m_extent.width;
        info.height = m_extent.height;
        info.layers = 1;
        VkFramebuffer framebuffer = VK_NULL_HANDLE;
        if (m_vk.targets.create(m_vk.create_framebuffer, m_device, info, &framebuffer) != VK_SUCCESS)
        {
            for (auto created : replacements)
                m_vk.targets.destroyFramebuffer(m_vk.destroy_framebuffer, m_device, created);
            error = "could not attach Vulkan scene depth to swapchain";
            return false;
        }
        replacements.push_back(framebuffer);
    }
    for (auto old : m_framebuffers)
        m_vk.targets.destroyFramebuffer(m_vk.destroy_framebuffer, m_device, old);
    m_framebuffers.swap(replacements);
    m_scene_depth_images = images;
    m_scene_depth_attached = !views.empty();
    error.clear();
    return true;
}

bool FrameContext::attach_temporal_exposure(VkImage image, FrameCheckedRecorder recorder, FrameHistoryValid history_valid, void* data, xr_string& error)
{
    if (!m_postprocess || !image || !recorder || !history_valid || m_exposure_image)
    {
        error = "temporal exposure requires an unused postprocess history slot";
        return false;
    }
    const VkImageSubresourceRange range{ VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
    if (!m_post_image_states.register_image(image, range, ImageUse::Undefined, error))
        return false;
    m_exposure_image = image;
    m_exposure_recorder = recorder;
    m_exposure_history_valid = history_valid;
    m_exposure_data = data;
    error.clear();
    return true;
}

bool FrameContext::attach_temporal_resolve(const std::array<VkImage, 2>& history_images, const xr_vector<VkImage>& motion_images, FrameCheckedRecorder recorder,
    FrameHistoryValid active, FrameOutputSlot output_slot, void* data, xr_string& error, VkExtent2D history_extent)
{
    if (!m_postprocess ||
        m_post_mip_levels < 2 ||
        m_post_depth_images.empty() ||
        m_temporal_images[0] ||
        !history_images[0] ||
        !history_images[1] ||
        history_images[0] == history_images[1] ||
        motion_images.size() != m_images.size() ||
        !recorder ||
        !active ||
        !output_slot)
    {
        error = "temporal resolve requires two histories and one motion image per frame target";
        return false;
    }
    ImageStateTracker candidate = m_post_image_states;
    const VkImageSubresourceRange range{ VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
    for (VkImage image : history_images)
        if (!candidate.register_image(image, range, ImageUse::Undefined, error))
            return false;
    for (VkImage image : motion_images)
        if (!candidate.has_image(image) && !candidate.register_image(image, range, ImageUse::Sampled, error))
            return false;
    m_post_image_states = std::move(candidate);
    m_temporal_images = history_images;
    m_temporal_extent = history_extent.width && history_extent.height ? history_extent : m_extent;
    m_temporal_motion_images = motion_images;
    m_temporal_recorder = recorder;
    m_temporal_active = active;
    m_temporal_output_slot = output_slot;
    m_temporal_data = data;
    error.clear();
    return true;
}

bool FrameContext::attach_fsr_masks(FsrMask reactive, FsrMask composition, xr_string& error)
{
    if (!m_fsr3_recorder || !m_reactive_mask.images.empty() || !m_composition_mask.images.empty() || !m_scene_depth_attached || !m_preserve_prepass_depth)
    {
        error = "FSR masks require an attached upscaler and preserved scene depth";
        return false;
    }
    ImageStateTracker candidate = m_post_image_states;
    const VkImageSubresourceRange range{ VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
    for (const auto* mask : { &reactive, &composition })
    {
        if (!mask->record || !mask->needed || mask->images.size() != m_images.size())
        {
            error = "incomplete FSR mask targets";
            return false;
        }
        for (auto image : mask->images)
        {
            if (!image || candidate.has_image(image))
            {
                error = "FSR mask aliases another frame image";
                return false;
            }
            if (!candidate.register_image(image, range, ImageUse::Undefined, error))
                return false;
        }
    }
    m_post_image_states = std::move(candidate);
    m_reactive_mask = std::move(reactive);
    m_composition_mask = std::move(composition);
    return true;
}

bool FrameContext::attach_fsr3_upscale(const xr_vector<VkImage>& output_images, const xr_vector<VkImage>& motion_images, FrameCheckedRecorder recorder,
    FrameHistoryValid active, void* data, xr_string& error)
{
    if (!m_postprocess ||
        m_post_depth_images.empty() ||
        !m_fsr3_output_images.empty() ||
        output_images.size() != m_images.size() ||
        motion_images.size() != m_images.size() ||
        !recorder ||
        !active ||
        std::any_of(output_images.begin(), output_images.end(),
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
        error = "FSR3 upscale requires one output and motion image per frame target";
        return false;
    }
    ImageStateTracker candidate = m_post_image_states;
    const VkImageSubresourceRange color_range{ VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
    for (VkImage image : output_images)
        if (!candidate.register_image(image, color_range, ImageUse::Undefined, error))
            return false;
    for (VkImage image : motion_images)
        if (!candidate.has_image(image) && !candidate.register_image(image, color_range, ImageUse::Sampled, error))
            return false;
    m_post_image_states = std::move(candidate);
    m_fsr3_output_images = output_images;
    m_fsr3_motion_images = motion_images;
    m_fsr3_recorder = recorder;
    m_fsr3_active = active;
    m_fsr3_data = data;
    error.clear();
    return true;
}

bool FrameContext::attach_postprocess_depth(const xr_vector<VkImage>& images, xr_string& error)
{
    if (!m_postprocess || !m_post_depth_images.empty() || images.size() != m_images.size() || images.empty())
    {
        error = "postprocess depth needs one borrowed image per swapchain image";
        return false;
    }
    ImageStateTracker candidate = m_post_image_states;
    const VkImageSubresourceRange range{ VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 };
    for (VkImage image : images)
        if (!image || !candidate.register_image(image, range, ImageUse::Sampled, error))
        {
            if (error.empty())
                error = "postprocess depth image is null";
            return false;
        }
    m_post_image_states = std::move(candidate);
    m_post_depth_images = images;
    error.clear();
    return true;
}

bool FrameContext::attach_postprocess_motion(const xr_vector<VkImage>& images, xr_string& error)
{
    if (!m_postprocess ||
        !m_post_motion_images.empty() ||
        images.size() != m_images.size() ||
        images.empty() ||
        std::any_of(images.begin(), images.end(),
            [](VkImage image)
            {
                return !image;
            }))
    {
        error = "postprocess motion needs one borrowed image per swapchain image";
        return false;
    }
    if ((!m_temporal_motion_images.empty() && m_temporal_motion_images != images) || (!m_fsr3_motion_images.empty() && m_fsr3_motion_images != images))
    {
        error = "postprocess motion images must match the temporal-upscaler motion inputs";
        return false;
    }
    ImageStateTracker candidate = m_post_image_states;
    if (m_temporal_motion_images.empty() && m_fsr3_motion_images.empty())
    {
        const VkImageSubresourceRange range{ VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        for (VkImage image : images)
            if (!candidate.register_image(image, range, ImageUse::Sampled, error))
                return false;
        m_post_image_states = std::move(candidate);
    }
    m_post_motion_images = images;
    error.clear();
    return true;
}

bool FrameContext::enable_interpass(xr_string& error)
{
    if (m_overlay_pass)
        return true;
    if (!m_device || !m_render_pass || !m_allow_readback || !m_scene_depth_attached || m_depth_format == VK_FORMAT_UNDEFINED)
    {
        error = "water interpass requires a readable color target and scene depth";
        return false;
    }
    VkAttachmentDescription attachments[3]{};
    attachments[0].format = m_scene_format;
    attachments[0].samples = m_scene_samples;
    attachments[0].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    attachments[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    attachments[0].initialLayout = m_scene_samples == VK_SAMPLE_COUNT_1_BIT ? VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    attachments[0].finalLayout = m_scene_samples == VK_SAMPLE_COUNT_1_BIT ? VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    uint32_t depth_attachment = 1;
    uint32_t resolve_attachment = UINT32_MAX;
    if (m_scene_samples != VK_SAMPLE_COUNT_1_BIT)
    {
        resolve_attachment = 1;
        attachments[resolve_attachment].format = m_scene_format;
        attachments[resolve_attachment].samples = VK_SAMPLE_COUNT_1_BIT;
        attachments[resolve_attachment].loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        attachments[resolve_attachment].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        attachments[resolve_attachment].initialLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        attachments[resolve_attachment].finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        depth_attachment = 2;
    }
    attachments[depth_attachment].format = m_depth_format;
    attachments[depth_attachment].samples = m_scene_samples;
    attachments[depth_attachment].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    attachments[depth_attachment].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    attachments[depth_attachment].initialLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    attachments[depth_attachment].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    const VkAttachmentReference color{ 0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
    const VkAttachmentReference resolve{ resolve_attachment, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
    const VkAttachmentReference depth{ depth_attachment, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL };
    VkSubpassDescription subpass{};
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.colorAttachmentCount = 1;
    subpass.pColorAttachments = &color;
    if (resolve_attachment != UINT32_MAX)
        subpass.pResolveAttachments = &resolve;
    subpass.pDepthStencilAttachment = &depth;
    const auto dependencies = scene_pass_dependencies(true);
    VkRenderPassCreateInfo info{ VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO };
    info.attachmentCount = m_scene_samples == VK_SAMPLE_COUNT_1_BIT ? 2u : 3u;
    info.pAttachments = attachments;
    info.subpassCount = 1;
    info.pSubpasses = &subpass;
    info.dependencyCount = static_cast<uint32_t>(dependencies.size());
    info.pDependencies = dependencies.data();
    if (m_vk.targets.create(m_vk.create_render_pass, m_device, info, &m_overlay_pass) != VK_SUCCESS)
    {
        error = "cannot create Vulkan water overlay pass";
        return false;
    }
    if (m_scene_samples == VK_SAMPLE_COUNT_1_BIT)
    {
        // Keep the overlay pipeline compatible while clearing the separate
        // mask attachment instead of loading its previous contents.
        attachments[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        attachments[0].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        attachments[0].finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        // Mask pipelines test scene depth without writing it. Keep the
        // overlay's STORE for HUD and other depth-writing draws.
        if (m_vk.store_none)
            attachments[depth_attachment].storeOp = VK_ATTACHMENT_STORE_OP_NONE;
        VkRenderPass distortion{};
        if (m_vk.targets.create(m_vk.create_render_pass, m_device, info, &distortion) == VK_SUCCESS)
            m_distortion_pass = distortion;
    }
    error.clear();
    return true;
}

void FrameContext::record_distortion_mask(VkCommandBuffer command, uint32_t image_index, FrameRecorder recorder, void* data, VkFramebuffer target) const
{
    VkRenderPassBeginInfo begin{ VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO };
    begin.renderPass = target ? m_distortion_pass : m_overlay_pass;
    begin.framebuffer = target ? target : m_framebuffers[image_index];
    begin.renderArea.extent = m_extent;
    const VkClearValue mask_clear{ { { 127.f / 255.f, 127.f / 255.f, 0.f, 127.f / 255.f } } };
    if (target)
    {
        begin.clearValueCount = 1;
        begin.pClearValues = &mask_clear;
    }
    rhi_commands::beginPass(m_vk.cmd_begin_render_pass, command, &begin, VK_SUBPASS_CONTENTS_INLINE, 1, &m_vk.targets);
    if (!target)
    {
        VkClearAttachment clear{};
        clear.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        clear.clearValue = mask_clear;
        VkClearRect rect{};
        rect.rect.extent = m_extent;
        rect.layerCount = 1;
        rhi_commands::clearRegion(m_vk.cmd_clear_attachments, command, clear, rect);
    }
    recorder({ command, m_overlay_pass, begin.framebuffer, m_extent, image_index, m_current_frame }, data);
    rhi_commands::endPass(m_vk.cmd_end_render_pass, command);
}

void FrameContext::clear_depth(VkCommandBuffer command) const
{
    VkClearAttachment attachment{};
    attachment.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
    attachment.clearValue.depthStencil = { 1.0f, 0 };
    VkClearRect rect{};
    rect.rect.extent = m_extent;
    rect.layerCount = 1;
    rhi_commands::clearRegion(m_vk.cmd_clear_attachments, command, attachment, rect);
}

bool FrameContext::create_commands(xr_string& error)
{
    // A previous command-list allocation failure may have been transient.
    m_async_compute_enabled = m_async_compute_available;
    m_async_copy_enabled = m_async_copy_available;
    if (!m_command_pool)
    {
        VkCommandPoolCreateInfo pool_info{};
        pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pool_info.queueFamilyIndex = m_queue_family;
        pool_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        if (m_vk.create_command_pool(m_device, &pool_info, nullptr, &m_command_pool) != VK_SUCCESS)
        {
            error = "vkCreateCommandPool failed";
            return false;
        }
    }

    if (m_nvrhi_device)
    {
        const auto create_optional_graphics_list = [&]() -> nvrhi::CommandListHandle
        {
            try
            {
                return m_nvrhi_device->createCommandList();
            }
            catch (...)
            {
                // Optional split submissions fall back to the main list.
                return {};
            }
        };
        try
        {
            for (auto& frame_lists : m_nvrhi_command_lists)
            {
                if (!frame_lists[0])
                    frame_lists[0] = m_nvrhi_device->createCommandList();
                if (!frame_lists[0])
                {
                    error = "NVRHI could not create a frame command list";
                    m_nvrhi_command_lists = {};
                    return false;
                }
                if ((m_async_compute_enabled || m_async_copy_enabled) && !frame_lists[1])
                    frame_lists[1] = create_optional_graphics_list();
                if ((m_async_compute_enabled || m_async_copy_enabled) && !frame_lists[1])
                {
                    m_async_compute_enabled = false;
                    m_async_copy_enabled = false;
                }
                if (m_async_compute_enabled && !frame_lists[2])
                    frame_lists[2] = create_optional_graphics_list();
                if (m_async_compute_enabled && !frame_lists[2])
                    m_async_compute_enabled = false;
            }
        }
        catch (const std::exception& exception)
        {
            m_nvrhi_command_lists = {};
            m_nvrhi_compute_command_lists = {};
            m_async_compute_enabled = false;
            m_async_copy_enabled = false;
            error = xr_string("NVRHI frame command-list creation failed: ") + exception.what();
            return false;
        }
        if (m_async_compute_enabled)
        {
            try
            {
                for (auto& command_list : m_nvrhi_compute_command_lists)
                {
                    if (!command_list)
                        command_list = framegraph::create_nvrhi_command_list(*m_nvrhi_device.Get(), FrameSubmissionGraph::Queue::Compute);
                    if (!command_list)
                    {
                        m_async_compute_enabled = false;
                        break;
                    }
                }
            }
            catch (...)
            {
                m_async_compute_enabled = false;
            }
        }
        if (!m_async_compute_enabled)
        {
            m_nvrhi_compute_command_lists = {};
            for (auto& frame_lists : m_nvrhi_command_lists)
            {
                frame_lists[2] = nullptr;
                if (!m_async_copy_enabled)
                    frame_lists[1] = nullptr;
            }
        }
    }
    else
    {
        m_commands.resize(m_images.size());
        VkCommandBufferAllocateInfo allocate_info{};
        allocate_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        allocate_info.commandPool = m_command_pool;
        allocate_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocate_info.commandBufferCount = static_cast<uint32_t>(m_commands.size());
        if (m_vk.allocate_command_buffers(m_device, &allocate_info, m_commands.data()) != VK_SUCCESS)
        {
            error = "vkAllocateCommandBuffers failed";
            return false;
        }
    }

    return true;
}

bool FrameContext::create_sync(xr_string& error)
{
    if (m_nvrhi_device && m_native_vk.wait_semaphores)
        m_completion_timeline = m_nvrhi_device->getQueueSemaphore(nvrhi::CommandQueue::Graphics);
    VkSemaphoreCreateInfo semaphore_info{};
    semaphore_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    VkFenceCreateInfo fence_info{};
    fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    fence_info.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    for (uint32_t frame = 0; frame < FRAMES_IN_FLIGHT; ++frame)
    {
        if (m_vk.create_semaphore(m_device, &semaphore_info, nullptr, &m_image_available[frame]) != VK_SUCCESS ||
            (!uses_completion_timeline() && m_vk.create_fence(m_device, &fence_info, nullptr, &m_frame_fences[frame]) != VK_SUCCESS))
        {
            error = "could not create Vulkan frame synchronization objects";
            return false;
        }
    }

    m_render_finished.resize(m_images.size());
    for (VkSemaphore& semaphore : m_render_finished)
        if (m_vk.create_semaphore(m_device, &semaphore_info, nullptr, &semaphore) != VK_SUCCESS)
        {
            error = "could not create Vulkan presentation semaphores";
            return false;
        }
    m_image_completion_slots.assign(m_images.size(), FRAMES_IN_FLIGHT);
    return true;
}

bool FrameContext::wait_for_submitted_frames(xr_string& error)
{
    // Called between frames, before acquiring the next image. Presentation and
    // unrelated upload work do not use the frame's scene descriptors.
    for (uint32_t slot = 0; slot < FRAMES_IN_FLIGHT; ++slot)
    {
        const VkResult result = wait_for_frame_slot(slot);
        if (result != VK_SUCCESS)
        {
            m_device_lost = result == VK_ERROR_DEVICE_LOST;
            error = "waiting for submitted frames failed: " + xr_to_string(result);
            return false;
        }
    }
    return true;
}

VkResult FrameContext::wait_for_frame_slot(uint32_t slot) const
{
    if (!uses_completion_timeline())
        return m_vk.wait_for_fences(m_device, 1, &m_frame_fences[slot], VK_TRUE, UINT64_MAX);
    const uint64_t value = m_frame_completion_values[slot];
    if (!value)
        return VK_SUCCESS;
    VkSemaphoreWaitInfo wait{ VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO };
    wait.semaphoreCount = 1;
    wait.pSemaphores = &m_completion_timeline;
    wait.pValues = &value;
    return m_native_vk.wait_semaphores(m_device, &wait, UINT64_MAX);
}

bool FrameContext::prefer_inline_spatial_compute() const
{
    const bool graphics_can_compute = m_queue_family == m_compute_queue_family && (m_graphics_queue_flags & VK_QUEUE_COMPUTE_BIT);
    const bool fsr3_active = m_fsr3_recorder && m_fsr3_active(m_fsr3_data);
    if (fsr3_active)
        return graphics_can_compute;
#if defined(__ANDROID__)
    return graphics_can_compute && !(m_temporal_recorder && m_temporal_active(m_temporal_data));
#else
    return false;
#endif
}

bool FrameContext::render_frame(const VkClearColorValue& clear, FrameStatus& status, xr_string& error, FrameRecorder recorder, void* user_data,
    FrameReadbackRecorder readback, void* readback_data, FramePrepassRecorder prepass, void* prepass_data, bool clear_target, FrameRecorder compositor,
    void* compositor_data, FrameInterpassRecorder interpass, void* interpass_data, FrameRecorder overlay, void* overlay_data,
    FrameInterpassRecorder final_capture, void* final_capture_data, FrameRecorder final_overlay, void* final_overlay_data,
    FrameInterpassRecorder refraction_capture, void* refraction_capture_data, FrameRecorder refraction_overlay, void* refraction_overlay_data,
    FrameRecorder presentation_overlay, void* presentation_overlay_data, FrameInterpassRecorder presentation_capture, void* presentation_capture_data,
    FrameRecorder presentation_distortion, void* presentation_distortion_data, FrameInterpassRecorder display_capture, void* display_capture_data,
    FrameRecorder display_grade, void* display_grade_data, bool async_compute_requested, FrameRecordValidation validate_recording, void* validation_data,
    FrameSampledImageProvider sampled_images, void* sampled_images_data, bool lighting_overwrites_color_without_depth)
{
    using Clock = std::chrono::steady_clock;
    const auto milliseconds = [](Clock::time_point begin)
    {
        return std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
    };
    m_cpu_timing = {};
    m_sampled_gpu_timing_frame.reset();
    m_last_gpu_pass_timings = {};
    const auto gpu_pass_sample = m_sample_gpu_passes_frame;
    m_sample_gpu_passes_frame.reset();
    const auto pass_begin_probe = std::exchange(m_sample_pass_begin_probe, PassBeginProbeMode::Off);
    std::array<bool, FrameRecordingContext::SAMPLED_PASS_COUNT> compute_pass_samples{};
    const uint32_t first_query = TIMESTAMP_STRIDE * m_current_frame;
    status = FrameStatus::Presented;
    if (!m_device || !m_swapchain)
    {
        error = "Vulkan frame context is not initialized";
        return false;
    }
    if (m_submission_failed)
    {
        // A failed submit leaves the acquired image and reset fence unusable
        // for another frame. Swapchain recreation restores both.
        error = "Vulkan frame submission failed; recreate the swapchain before rendering";
        return false;
    }
    if (m_preserve_prepass_depth && !m_scene_depth_attached)
    {
        error = "Vulkan swapchain has no attached scene depth";
        return false;
    }
    if ((final_capture || final_overlay) && (!m_overlay_pass || !final_capture || !final_overlay))
    {
        error = "UI distortion requires capture and overlay recorders";
        return false;
    }
    if ((interpass || overlay) && (!m_overlay_pass || !interpass || !overlay))
    {
        error = "water overlay pass requires capture and overlay recorders";
        return false;
    }
    if ((refraction_capture || refraction_overlay) && (!m_overlay_pass || !interpass || !refraction_capture || !refraction_overlay))
    {
        error = "particle refraction requires completed world capture and overlay recorders";
        return false;
    }
    if ((presentation_overlay || presentation_capture || presentation_distortion || display_capture || display_grade) &&
        (!m_presentation_pass ||
            !presentation_overlay ||
            bool(presentation_capture) != bool(presentation_distortion) ||
            bool(display_capture) != bool(display_grade)))
    {
        error = "presentation UI requires its load pass and paired distortion capture/overlay";
        return false;
    }
    const bool separate_frame_generation_ui =
        m_frame_interpolation_swapchain && m_frame_generation_ui_active && m_frame_generation_ui_active(m_frame_generation_ui_data);
    const bool combined_presentation_ui = presentation_overlay && m_postprocess && !m_frame_interpolation_swapchain;
    m_cpu_timing.combined_presentation_ui = combined_presentation_ui;
    if (separate_frame_generation_ui &&
        (!m_ui_clear_pass ||
            !m_frame_generation_ui_register ||
            m_frame_generation_ui_images.size() != m_images.size() ||
            m_frame_generation_ui_framebuffers.size() != m_images.size()))
    {
        error = "FSR frame-generation UI targets are unavailable";
        return false;
    }

    crash_stage("vulkan frame: wait for slot");
    const auto fence_begin = Clock::now();
    VkFence frame_fence = m_frame_fences[m_current_frame];
    const VkResult slot_wait = wait_for_frame_slot(m_current_frame);
    if (slot_wait != VK_SUCCESS)
    {
        m_device_lost = slot_wait == VK_ERROR_DEVICE_LOST;
        error = "could not wait for Vulkan frame completion";
        return false;
    }
    const auto frame_fence_end = Clock::now();
    auto& opaque_pools = m_opaque_pools[m_current_frame];
    opaque_pools.retire(m_device, m_queue_family, m_native_vk.opaque_pools);
    m_cpu_timing.fence_ms = std::chrono::duration<double, std::milli>(frame_fence_end - fence_begin).count();
    const uint32_t completed_image = m_completion_images[m_current_frame];
    // A slot is reused for later submissions. Forget its completed
    // image before that image can accidentally wait for a different frame.
    // Another slot may already own the image, so clear only our association.
    if (completed_image < m_image_completion_slots.size() && m_image_completion_slots[completed_image] == m_current_frame)
        m_image_completion_slots[completed_image] = FRAMES_IN_FLIGHT;
    if (m_nvrhi_device)
    {
        try
        {
            m_nvrhi_device->runGarbageCollection();
        }
        catch (const std::exception& exception)
        {
            error = xr_string("NVRHI frame garbage collection failed: ") + exception.what();
            return false;
        }
    }
    if (m_completion_pending[m_current_frame])
    {
        if (m_frame_completed && !m_frame_completed(m_current_frame, completed_image, m_frame_completed_data, error))
        {
            if (error.empty())
                error = "Vulkan frame completion callback failed";
            return false;
        }
        if (m_observer_completed && !m_observer_completed(m_current_frame, completed_image, m_frame_observer_data, error))
        {
            if (error.empty())
                error = "Vulkan frame observer completion failed";
            return false;
        }
        m_completion_pending[m_current_frame] = false;
    }
    if (m_timestamp_pool && m_timestamp_submitted[m_current_frame])
    {
        uint64_t ticks[TIMESTAMP_COUNT]{};
        const auto sampled_frame = m_gpu_pass_sample_submitted[m_current_frame];

        struct TimestampResult
        {
            uint64_t ticks;
            uint64_t available;
        };

        std::array<TimestampResult, TIMESTAMP_STRIDE> sampled_ticks;
        const bool timestamps_ready = [&]
        {
            if (!sampled_frame)
                return m_vk.get_query_pool_results(m_device, m_timestamp_pool, first_query, TIMESTAMP_COUNT, sizeof(ticks), ticks, sizeof(uint64_t),
                           VK_QUERY_RESULT_64_BIT) == VK_SUCCESS;

            // Some passes are skipped. Read all results at once and check each
            // availability word without waiting for a query that was not written.
            const VkResult result = m_vk.get_query_pool_results(m_device, m_timestamp_pool, first_query, TIMESTAMP_STRIDE, sizeof(sampled_ticks),
                sampled_ticks.data(), sizeof(TimestampResult), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
            if (result != VK_SUCCESS && result != VK_NOT_READY)
                return false;
            for (uint32_t i = 0; i < TIMESTAMP_COUNT; ++i)
            {
                if (!sampled_ticks[i].available)
                    return false;
                ticks[i] = sampled_ticks[i].ticks;
            }
            return true;
        }();
        if (timestamps_ready)
        {
            const uint64_t mask = m_timestamp_valid_bits == 64 ? UINT64_MAX : ((uint64_t{ 1 } << m_timestamp_valid_bits) - 1);
            const uint64_t elapsed = (ticks[TIMESTAMP_COUNT - 1] - ticks[0]) & mask;
            m_last_gpu_ms = static_cast<double>(elapsed) * m_timestamp_period_ns / 1000000.0;
            const auto interval = [&](uint32_t i)
            {
                return double((ticks[i + 1] - ticks[i]) & mask) * m_timestamp_period_ns / 1000000.0;
            };
            // Generated submission groups may execute independently. Do not
            // report a wrapped interval as a huge pass cost if their ordering
            // does not put these boundary markers on one monotonic timeline.
            uint64_t measured = 0;
            bool ordered = true;
            for (uint32_t i = 0; i + 1 < TIMESTAMP_COUNT; ++i)
            {
                const uint64_t part = (ticks[i + 1] - ticks[i]) & mask;
                if (part > elapsed || measured > elapsed - part)
                {
                    ordered = false;
                    break;
                }
                measured += part;
            }
            if (ordered && measured == elapsed)
                m_last_gpu_timing = GpuTiming{ interval(0), interval(1), interval(2), interval(3), interval(4) };
            else
                m_last_gpu_timing.reset();
            if (sampled_frame)
            {
                if (m_last_gpu_timing)
                    m_sampled_gpu_timing_frame = sampled_frame;
                for (uint32_t pass = 0; pass < m_last_gpu_pass_timings.size(); ++pass)
                {
                    const auto& start = sampled_ticks[TIMESTAMP_COUNT + 2 * pass];
                    const auto& end = sampled_ticks[TIMESTAMP_COUNT + 2 * pass + 1];
                    if (!start.available || !end.available)
                        continue;
                    const uint64_t begin = (start.ticks - ticks[0]) & mask;
                    const uint64_t duration = (end.ticks - start.ticks) & mask;
                    const bool compute_queue = m_gpu_compute_pass_submitted[m_current_frame][pass];
                    if (compute_queue)
                    {
                        // Both timestamps are in the same compute submission.
                        // Keep this duration independent of graphics timestamps.
                        m_last_gpu_pass_timings[pass] =
                            PassTiming{ *sampled_frame, static_cast<double>(duration) * m_timestamp_period_ns / 1000000.0, "postprocess", std::nullopt, true };
                        continue;
                    }
                    if (begin <= elapsed && duration <= elapsed - begin)
                    {
                        using SampledPass = FrameRecordingContext::SampledPass;
                        const auto sampled_pass = static_cast<SampledPass>(pass);
                        const bool graphics_prepass = sampled_pass == SampledPass::HiZ ||
                            (sampled_pass >= SampledPass::LocalShadowRaster && sampled_pass <= SampledPass::LocalShadowOverlay);
                        const uint32_t stage = graphics_prepass           ? 0u :
                            sampled_pass >= SampledPass::PostprocessCopy  ? 3u :
                            sampled_pass >= SampledPass::WaterCapture     ? 2u :
                            sampled_pass >= SampledPass::IndividualLights ? 1u :
                                                                            0u;
                        static constexpr pcstr stage_names[] = { "prepass", "lighting", "forward", "postprocess" };
                        const uint64_t stage_begin = (ticks[stage] - ticks[0]) & mask;
                        const uint64_t stage_end = (ticks[stage + 1] - ticks[0]) & mask;
                        const bool within_stage = m_last_gpu_timing && begin >= stage_begin && begin + duration <= stage_end;
                        m_last_gpu_pass_timings[pass] = PassTiming{ *sampled_frame, static_cast<double>(duration) * m_timestamp_period_ns / 1000000.0,
                            stage_names[stage], within_stage ? std::optional<double>{ interval(stage) } : std::nullopt };
                    }
                }
            }
        }
        m_timestamp_submitted[m_current_frame] = false;
        m_gpu_pass_sample_submitted[m_current_frame].reset();
    }

    crash_stage("vulkan frame: acquire image");
    const auto acquire_begin = Clock::now();
    m_cpu_timing.maintenance_ms = std::chrono::duration<double, std::milli>(acquire_begin - frame_fence_end).count();
    uint32_t image_index = 0;
    const VkResult acquire = m_vk.acquire_next_image(m_device, m_swapchain, UINT64_MAX, m_image_available[m_current_frame], VK_NULL_HANDLE, &image_index);
    m_cpu_timing.acquire_ms = milliseconds(acquire_begin);
    if (acquire == VK_ERROR_OUT_OF_DATE_KHR)
    {
        status = FrameStatus::RecreateRequired;
        error.clear();
        return true;
    }
    if (mark_surface_lost(acquire, m_surface_lost, status))
    {
        error.clear();
        return true;
    }
    if (acquire != VK_SUCCESS && acquire != VK_SUBOPTIMAL_KHR)
    {
        m_device_lost = acquire == VK_ERROR_DEVICE_LOST;
        error = "vkAcquireNextImageKHR failed";
        return false;
    }
    FrameSubmissionGuard submission_guard{ m_submission_failed };
    if (image_index >= m_images.size())
    {
        error = "Vulkan returned an invalid swapchain image index";
        return false;
    }

    const auto image_fence_begin = Clock::now();
    const uint32_t image_slot = m_image_completion_slots[image_index];
    const bool wait_for_image = image_slot != FRAMES_IN_FLIGHT && image_slot != m_current_frame;
    if (wait_for_image)
    {
        const VkResult image_wait = wait_for_frame_slot(image_slot);
        if (image_wait != VK_SUCCESS)
        {
            m_device_lost = image_wait == VK_ERROR_DEVICE_LOST;
            error = "could not wait for the previous Vulkan image submission";
            return false;
        }
    }
    m_cpu_timing.image_fence_ms = wait_for_image ? milliseconds(image_fence_begin) : 0.;
    m_cpu_timing.fence_ms += m_cpu_timing.image_fence_ms;
    const auto record_begin = Clock::now();
    auto record_phase_begin = record_begin;
    const bool time_recording_phases = gpu_pass_sample || m_capture_cpu_recording;
    const auto finish_record_phase = [&](double& phase_ms)
    {
        if (time_recording_phases)
        {
            const auto phase_end = Clock::now();
            phase_ms = std::chrono::duration<double, std::milli>(phase_end - record_phase_begin).count();
            record_phase_begin = phase_end;
        }
    };
    crash_stage("vulkan frame: begin command buffer");
    VkCommandBuffer command = VK_NULL_HANDLE;
    VkCommandBuffer compute_command = VK_NULL_HANDLE;
    // A command-scoped performance query may not span command buffers.
    // Keep both arms of the opt-in calibration on the same graphics queue.
    const bool inline_profile = m_gbuffer_queries && lighting_overwrites_color_without_depth && interpass && (m_graphics_queue_flags & VK_QUEUE_COMPUTE_BIT);
    const bool record_async_compute = async_compute_requested && m_async_compute_enabled && prepass && !inline_profile;
    m_cpu_timing.asynchronous_compute = record_async_compute;
    const bool record_async_copy = prepass && m_async_copy_enabled && !inline_profile;
    bool split_async_frame = record_async_compute;
    FrameSubmissionGraph async_submissions;
    FrameSubmissionGraph::Pass compute_submission_pass = FrameSubmissionGraph::INVALID_PASS;
    FrameSubmissionGraph::Pass graphics_prepass_pass = FrameSubmissionGraph::INVALID_PASS;
    FrameSubmissionGraph::Pass graphics_continuation_pass = FrameSubmissionGraph::INVALID_PASS;
    FrameSubmissionGraph::Pass final_graphics_pass = FrameSubmissionGraph::INVALID_PASS;
    xr_vector<FrameSubmissionGraph::Pass> submission_order;
    xr_vector<std::pair<FrameSubmissionGraph::Pass, FrameSubmissionGraph::Execute>> group_executors;
    xr_vector<FrameSubmissionGraph::Pass> generated_group_passes;
    std::array<size_t, 3> generated_group_cursors{};
    bool generated_frame_graph_groups = false;
    bool acquire_wait_queued = false;
    xr_vector<std::pair<VkCommandBuffer, nvrhi::ICommandList*>> nvrhi_recordings;
    rhi_commands::Frame recording(m_command_cache, m_nvrhi_device.Get());
    const auto register_nvrhi_recording = [&](VkCommandBuffer command_buffer, nvrhi::ICommandList* list)
    {
        const auto found = std::find_if(nvrhi_recordings.begin(), nvrhi_recordings.end(),
            [command_buffer](const auto& item)
            {
                return item.first == command_buffer;
            });
        if (found == nvrhi_recordings.end())
            nvrhi_recordings.emplace_back(command_buffer, list);
        else
            found->second = list;
        recording.attach(command_buffer, list);
    };
    const auto resolve_nvrhi_recording = [&](VkCommandBuffer command_buffer) -> nvrhi::ICommandList*
    {
        const auto found = std::find_if(nvrhi_recordings.begin(), nvrhi_recordings.end(),
            [command_buffer](const auto& item)
            {
                return item.first == command_buffer;
            });
        if (found == nvrhi_recordings.end())
            return nullptr;
        nvrhi::ICommandList* list = found->second;
        const bool active = (list == submission_guard.command_list && submission_guard.command_list_open) ||
            (list == submission_guard.compute_command_list && submission_guard.compute_command_list_open) ||
            std::find(submission_guard.generated_command_lists_open.begin(), submission_guard.generated_command_lists_open.end(), list) !=
                submission_guard.generated_command_lists_open.end();
        return active ? list : nullptr;
    };
    // A later recording group can introduce additional texture consumers.
    // Resolve only the reads observed up to each submission boundary.
    const auto prepare_resources = [&]()
    {
        const VkResult result = m_prepare_resources ? m_prepare_resources(m_frame_observer_data) : VK_SUCCESS;
        if (result == VK_SUCCESS)
            return true;
        m_device_lost = result == VK_ERROR_DEVICE_LOST;
        m_submission_failed = true;
        error = "Vulkan texture dependency failed before submission: " + xr_to_string(result);
        return false;
    };
    using framegraph::submit_nvrhi_command_list;
    const auto queue_wait = framegraph::nvrhi_queue_wait(m_nvrhi_device.Get());
    const auto request_submission_command_buffer = [this, &async_submissions, &group_executors, &generated_group_passes, &generated_group_cursors,
                                                       &submission_guard, &generated_frame_graph_groups, &register_nvrhi_recording, record_async_compute,
                                                       record_async_copy, &compute_submission_pass, &graphics_prepass_pass](FrameSubmissionGraph::Pass pass,
                                                       FrameSubmissionGraph::Queue queue, VkCommandBuffer& command_buffer, xr_string& request_error)
    {
        if (!m_nvrhi_device ||
            pass == FrameSubmissionGraph::INVALID_PASS ||
            async_submissions.queue(pass) != queue ||
            async_submissions.queue_family(pass) == FrameSubmissionGraph::INVALID_QUEUE_FAMILY)
        {
            request_error = "Vulkan frame graph: generated submission group is invalid";
            return false;
        }
        if (FrameSubmissionGraph::is_fixed_submission_pass(pass, compute_submission_pass, graphics_prepass_pass))
        {
            request_error = "Vulkan frame graph: generated group cannot replace a fixed frame submission";
            return false;
        }
        if ((queue == FrameSubmissionGraph::Queue::Compute && !record_async_compute) || (queue == FrameSubmissionGraph::Queue::Copy && !record_async_copy))
        {
            request_error = "Vulkan frame graph: requested queue class is not enabled for this frame";
            return false;
        }
        const size_t queue_index = static_cast<size_t>(queue);
        if (queue_index >= generated_group_cursors.size())
        {
            request_error = "Vulkan frame graph: generated submission queue is invalid";
            return false;
        }
        if (std::find(generated_group_passes.begin(), generated_group_passes.end(), pass) != generated_group_passes.end())
        {
            request_error = "Vulkan frame graph: generated submission group was registered twice";
            return false;
        }

        auto& lists = m_nvrhi_frame_graph_command_lists[m_current_frame][queue_index];
        const size_t list_index = generated_group_cursors[queue_index]++;
        try
        {
            if (list_index == lists.size())
            {
                auto created = framegraph::create_nvrhi_command_list(*m_nvrhi_device.Get(), queue);
                if (!created)
                {
                    request_error = "NVRHI could not create a generated frame graph command list";
                    return false;
                }
                lists.push_back(std::move(created));
            }
            nvrhi::ICommandList* list = lists[list_index].Get();
            if (!list)
            {
                request_error = "NVRHI could not create a generated frame graph command list";
                return false;
            }
            submission_guard.track_generated(list);
            list->open();
            command_buffer = nvrhi_command_buffer(list);
            if (!command_buffer)
            {
                list->close();
                submission_guard.mark_generated_closed(list);
                request_error = "NVRHI generated command list has no Vulkan command buffer";
                return false;
            }
            register_nvrhi_recording(command_buffer, list);
            group_executors.emplace_back(pass,
                [this, &submission_guard, list](FrameSubmissionGraph::Queue submitted_queue)
                {
                    list->close();
                    submission_guard.mark_generated_closed(list);
                    return submit_nvrhi_command_list(*m_nvrhi_device.Get(), list, submitted_queue);
                });
            generated_group_passes.push_back(pass);
            generated_frame_graph_groups = true;
        }
        catch (const std::exception& exception)
        {
            request_error = xr_string("NVRHI generated command-list recording failed: ") + exception.what();
            return false;
        }
        request_error.clear();
        return true;
    };
    if (record_async_compute || record_async_copy)
    {
        if (record_async_compute)
            compute_submission_pass = async_submissions.add_pass("pre-geometry compute", FrameSubmissionGraph::Queue::Compute, m_compute_queue_family);
        graphics_prepass_pass = async_submissions.add_pass("graphics shadow prepass", FrameSubmissionGraph::Queue::Graphics, m_queue_family);
        if (record_async_compute || record_async_copy)
            graphics_continuation_pass = async_submissions.add_pass("graphics frame continuation", FrameSubmissionGraph::Queue::Graphics, m_queue_family);
        if (record_async_compute)
            final_graphics_pass = graphics_continuation_pass;
        else if (record_async_copy)
            final_graphics_pass = graphics_continuation_pass;
        if ((record_async_compute &&
                m_last_graphics_submission &&
                !async_submissions.depends_on_submission(compute_submission_pass, FrameSubmissionGraph::Queue::Graphics, m_last_graphics_submission, error)) ||
            (record_async_compute &&
                (!async_submissions.depends_on(graphics_continuation_pass, compute_submission_pass, error) ||
                    !async_submissions.depends_on(graphics_continuation_pass, graphics_prepass_pass, error))))
            return false;
    }
    m_nvrhi_graphics_list_index = 0;
    if (m_nvrhi_device)
    {
        nvrhi::ICommandList* command_list = m_nvrhi_command_lists[m_current_frame][0].Get();
        if (!command_list)
        {
            error = "NVRHI frame command list is unavailable";
            return false;
        }
        submission_guard.command_list = command_list;
        submission_guard.command_list_open = true;
        try
        {
            command_list->open();
            command = nvrhi_command_buffer(command_list);
        }
        catch (const std::exception& exception)
        {
            error = xr_string("NVRHI could not begin the frame command list: ") + exception.what();
            return false;
        }
        if (!command)
        {
            error = "NVRHI frame command list has no Vulkan command buffer";
            return false;
        }
        register_nvrhi_recording(command, command_list);
        if (record_async_compute)
        {
            nvrhi::ICommandList* compute_list = m_nvrhi_compute_command_lists[m_current_frame].Get();
            if (!compute_list)
            {
                error = "NVRHI asynchronous compute command list is unavailable";
                return false;
            }
            submission_guard.compute_command_list = compute_list;
            submission_guard.compute_command_list_open = true;
            try
            {
                if (!async_submissions.prepare(compute_submission_pass, queue_wait, error))
                    return false;
                compute_list->open();
                compute_command = nvrhi_command_buffer(compute_list);
            }
            catch (const std::exception& exception)
            {
                error = xr_string("NVRHI could not begin the compute command list: ") + exception.what();
                return false;
            }
            if (!compute_command)
            {
                error = "NVRHI compute command list has no Vulkan command buffer";
                return false;
            }
            register_nvrhi_recording(compute_command, compute_list);
        }
    }
    else
    {
        command = m_commands[image_index];
        const VkResult reset_command = m_vk.reset_command_buffer(command, 0);
        if (reset_command != VK_SUCCESS)
        {
            m_device_lost = reset_command == VK_ERROR_DEVICE_LOST;
            error = "could not reset Vulkan command buffer";
            return false;
        }
        VkCommandBufferBeginInfo begin_info{};
        begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        const VkResult begin_result = m_vk.begin_command_buffer(command, &begin_info);
        if (begin_result != VK_SUCCESS)
        {
            m_device_lost = begin_result == VK_ERROR_DEVICE_LOST;
            error = "vkBeginCommandBuffer failed";
            return false;
        }
    }
    if (m_timestamp_pool)
    {
        m_vk.cmd_reset_query_pool(command, m_timestamp_pool, first_query, gpu_pass_sample ? TIMESTAMP_STRIDE : TIMESTAMP_COUNT);
        m_vk.cmd_write_timestamp(command, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, m_timestamp_pool, first_query);
    }
    FrameRecordingContext callback_context{};
    callback_context.command_buffer = command;
    if (m_nvrhi_device)
        callback_context.resolve_nvrhi_command_list = resolve_nvrhi_recording;
    callback_context.extent = m_extent;
    callback_context.image_index = image_index;
    callback_context.frame_index = m_current_frame;
    callback_context.asynchronous_copy_available = record_async_copy;
    callback_context.cmd_set_checkpoint = m_native_vk.cmd_set_checkpoint;
    callback_context.checkpoint_frame = m_checkpoint_frame;
    callback_context.command_queue_flags = m_graphics_queue_flags;
    callback_context.graphics_queue_flags = m_graphics_queue_flags;
    callback_context.compute_queue_flags = m_compute_queue_flags;
    callback_context.copy_queue_flags = m_copy_queue_flags;
    callback_context.semaphore_handoff = record_async_compute || record_async_copy;
    callback_context.previous_graphics_submission = m_last_graphics_submission;
    callback_context.graphics_queue_family = m_queue_family;
    callback_context.compute_queue_family = m_compute_queue_family;
    callback_context.copy_queue_family = m_copy_queue_family;
    callback_context.command_queue = FrameSubmissionGraph::Queue::Graphics;
    callback_context.cmd_pipeline_barrier = m_vk.cmd_pipeline_barrier;
    if (m_timestamp_pool && gpu_pass_sample && pass_begin_probe != PassBeginProbeMode::Off)
    {
        m_cpu_timing.pass_begin_probe.mode = pass_begin_probe;
        callback_context.pass_begin_probe = &m_cpu_timing.pass_begin_probe;
    }
    if (m_timestamp_pool && gpu_pass_sample)
        for (uint32_t pass = 0; pass < callback_context.pass_timestamps.size(); ++pass)
            callback_context.pass_timestamps[pass] = { m_timestamp_pool, m_vk.cmd_write_timestamp, first_query + TIMESTAMP_COUNT + 2 * pass };
    finish_record_phase(m_cpu_timing.recording.setup_ms);
    if (prepass)
    {
        crash_stage("vulkan frame: record prepass");
        FrameRecordingContext frame = callback_context;
        frame.compute_command_buffer = compute_command;
        if (record_async_compute || record_async_copy)
        {
            frame.submission_graph = &async_submissions;
            frame.compute_submission_pass = compute_submission_pass;
            frame.graphics_prepass_pass = graphics_prepass_pass;
            frame.graphics_continuation_pass = graphics_continuation_pass;
            frame.previous_graphics_submission = m_last_graphics_submission;
            frame.request_submission_command_buffer = request_submission_command_buffer;
        }
        if (m_lighting_load_pass && lighting_overwrites_color_without_depth && interpass && m_scene_depth_attached && !frame.pass_begin_probe && !frame.submission_graph)
            frame.prepass_color_view = m_scene_views[image_index];
        frame.opaque_pools = &opaque_pools;
#if defined(XR_PLATFORM_ANDROID)
        static const bool allow_secondary = supports_secondary_commands();
        if (!allow_secondary)
            frame.opaque_pools = nullptr;
#endif
        prepass(frame, prepass_data);
        frame.opaque_pools = nullptr;
        frame.prepass_color_written &= frame.prepass_color_view != VK_NULL_HANDLE;
        callback_context = frame;
    }
    opaque_pools.seal();
    if (generated_frame_graph_groups)
    {
        if (graphics_continuation_pass == FrameSubmissionGraph::INVALID_PASS)
        {
            graphics_continuation_pass = async_submissions.add_pass("graphics frame continuation", FrameSubmissionGraph::Queue::Graphics, m_queue_family);
            final_graphics_pass = graphics_continuation_pass;
            if (graphics_prepass_pass != FrameSubmissionGraph::INVALID_PASS &&
                !async_submissions.depends_on(graphics_continuation_pass, graphics_prepass_pass, error))
                return false;
        }
        for (FrameSubmissionGraph::Pass pass : generated_group_passes)
        {
            if (async_submissions.queue(pass) == FrameSubmissionGraph::Queue::Graphics &&
                graphics_prepass_pass != FrameSubmissionGraph::INVALID_PASS &&
                !async_submissions.depends_on(pass, graphics_prepass_pass, error))
                return false;
            if (!async_submissions.depends_on(graphics_continuation_pass, pass, error))
                return false;
        }
    }
    split_async_frame = record_async_compute || generated_frame_graph_groups;
    callback_context.semaphore_handoff = split_async_frame;
    if (split_async_frame)
    {
        xr_vector<FrameSubmissionGraph::Pass> deferred_groups{ graphics_continuation_pass };
        if (compute_submission_pass != FrameSubmissionGraph::INVALID_PASS)
            group_executors.emplace_back(compute_submission_pass,
                [this, &submission_guard](FrameSubmissionGraph::Queue queue)
                {
                    submission_guard.compute_command_list->close();
                    submission_guard.compute_command_list_open = false;
                    return submit_nvrhi_command_list(*m_nvrhi_device.Get(), submission_guard.compute_command_list, queue);
                });
        if (graphics_prepass_pass != FrameSubmissionGraph::INVALID_PASS)
            group_executors.emplace_back(graphics_prepass_pass,
                [this, &submission_guard](FrameSubmissionGraph::Queue queue)
                {
                    submission_guard.command_list->close();
                    submission_guard.command_list_open = false;
                    return submit_nvrhi_command_list(*m_nvrhi_device.Get(), submission_guard.command_list, queue);
                });
        // The prepass callback may add resource-derived queue dependencies.
        // Compute submission order only after those edges are present, then
        // submit the recorded command lists in that topological order.
        if (!async_submissions.execution_order(submission_order, error) || !prepare_resources())
            return false;
        try
        {
            for (const FrameSubmissionGraph::Pass pass : submission_order)
            {
                if (std::find(deferred_groups.begin(), deferred_groups.end(), pass) != deferred_groups.end())
                    continue;
                const auto executor = std::find_if(group_executors.begin(), group_executors.end(),
                    [pass](const auto& group)
                    {
                        return group.first == pass;
                    });
                if (executor == group_executors.end())
                {
                    error = "Vulkan frame submission graph pass has no recorded command group";
                    return false;
                }
                if (!async_submissions.submit(pass, executor->second, queue_wait, error))
                {
                    m_device_lost = true;
                    return false;
                }
            }
            // Install continuation waits after submitting its producers.
            // Independent graphics, compute, and copy work can overlap when
            // the graph contains no dependency between their submissions.
            if (!async_submissions.prepare(graphics_continuation_pass, queue_wait, error))
            {
                m_device_lost = true;
                return false;
            }
            m_nvrhi_graphics_list_index = 1;
            nvrhi::ICommandList* continuation = m_nvrhi_command_lists[m_current_frame][1].Get();
            if (!continuation)
            {
                error = "NVRHI graphics continuation command list is unavailable";
                return false;
            }
            submission_guard.command_list = continuation;
            submission_guard.command_list_open = true;
            continuation->open();
            command = nvrhi_command_buffer(continuation);
            if (!command)
            {
                error = "NVRHI graphics continuation has no Vulkan command buffer";
                return false;
            }
            register_nvrhi_recording(command, continuation);
        }
        catch (const std::exception& exception)
        {
            m_device_lost = true;
            error = xr_string("NVRHI asynchronous frame split failed: ") + exception.what();
            return false;
        }
    }
    const auto timestamp_boundary = [&](uint32_t index)
    {
        if (m_timestamp_pool)
            m_vk.cmd_write_timestamp(command, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, m_timestamp_pool, first_query + index);
    };
    timestamp_boundary(1);
    finish_record_phase(m_cpu_timing.recording.prepass_ms);
    const VkImage scene_image = m_scene_images.empty() ? m_images[image_index] : m_scene_images[image_index];
    const bool independent_composite = !m_composite_images.empty();
    const VkImage composite_image = independent_composite ? m_composite_images[image_index] : m_images[image_index];
    const ImageUse composite_final_use = m_allow_readback || independent_composite ? ImageUse::TransferSource : ImageUse::Present;
    ImageStateTracker submitted_states = m_post_image_states;
    VkClearValue clear_values[3]{};
    clear_values[0].color = clear_target ?
        VkClearColorValue{
            { 0.f, 0.f, 0.f, 1.f }
    } :
        clear;
    const uint32_t depth_clear_index = m_scene_samples == VK_SAMPLE_COUNT_1_BIT ? 1u : 2u;
    clear_values[depth_clear_index].depthStencil = { 1.0f, 0 };
    VkRenderPassBeginInfo render_info{};
    render_info.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    const bool can_skip_lighting_depth = lighting_overwrites_color_without_depth && interpass && m_lighting_color_pass;
    const bool lighting_depth_control = callback_context.pass_begin_probe && can_skip_lighting_depth && pass_begin_probe == PassBeginProbeMode::LightingDepth;
    const bool color_only_lighting = can_skip_lighting_depth && !lighting_depth_control;
    const bool color_clear_control = color_only_lighting &&
        m_lighting_color_clear_pass &&
        (callback_context.probe_mode(PassBeginProbeMode::LightingColorClear) ||
            callback_context.probe_mode(PassBeginProbeMode::LightingNoCombine) ||
            callback_context.probe_mode(PassBeginProbeMode::LightingClearOnly));
    const VkRenderPass scene_render_pass = color_only_lighting ? m_lighting_color_pass : m_render_pass;
    m_cpu_timing.lighting_depth_io_skipped = color_only_lighting;
    const bool load_prepass_color = color_only_lighting && callback_context.prepass_color_written;
    render_info.renderPass = load_prepass_color ? m_lighting_load_pass : (color_clear_control ? m_lighting_color_clear_pass : scene_render_pass);
    render_info.framebuffer = color_only_lighting ? m_lighting_color_framebuffers[image_index] : m_framebuffers[image_index];
    render_info.renderArea.extent = m_extent;
    render_info.clearValueCount = color_only_lighting ? unsigned(color_clear_control) :
        m_depth_format == VK_FORMAT_UNDEFINED         ? 1u :
        m_scene_samples == VK_SAMPLE_COUNT_1_BIT      ? 2u :
                                                        3u;
    render_info.pClearValues = clear_values;
    bool scene_requires_generated_ownership_transfer = false;
    const auto record_scene_pass = [&](VkCommandBuffer recording_command, xr_string& pass_error)
    {
        if (!scene_requires_generated_ownership_transfer)
            callback_context.mark_pass(FrameRecordingContext::SampledPass::LightingInputs, 1, recording_command);
        callback_context.mark_pass(FrameRecordingContext::SampledPass::LightingScene, 0, recording_command);
        callback_context.probe_pass_drain(FrameRecordingContext::SampledPass::LightingDrain, recording_command);
        callback_context.mark_pass(FrameRecordingContext::SampledPass::LightingLoad, 0, recording_command);
        auto* probe = callback_context.pass_begin_probe;
        const auto start = probe ? Clock::now() : Clock::time_point{};
        rhi_commands::beginPass(m_vk.cmd_begin_render_pass, recording_command, &render_info, VK_SUBPASS_CONTENTS_INLINE, 1, &m_vk.targets);
        if (probe)
        {
            probe->lighting_begin_cpu_ms = milliseconds(start);
            probe->lighting_color_clear = !color_only_lighting || color_clear_control;
            probe->lighting_depth_control = lighting_depth_control;
        }
        callback_context.mark_pass(FrameRecordingContext::SampledPass::LightingLoad, 1, recording_command);
        VkBuffer lighting_readback{};
        if (recorder)
        {
            crash_stage("vulkan frame: record scene");
            FrameRecordingContext frame = make_frame_recording_context(callback_context, recording_command, scene_render_pass, render_info.framebuffer,
                m_extent, 0, {}, FrameSubmissionGraph::Queue::Graphics);
            frame.lighting_without_depth = color_only_lighting;
            frame.prepass_color_written = load_prepass_color;
            frame.lighting_readback = &lighting_readback;
            recorder(frame, user_data);
        }
        callback_context.mark_pass(FrameRecordingContext::SampledPass::LightingStore, 0, recording_command);
        const auto end_start = probe ? Clock::now() : Clock::time_point{};
        rhi_commands::endPass(m_vk.cmd_end_render_pass, recording_command);
        if (callback_context.gbuffer_query_started)
            m_gbuffer_queries.end(recording_command, 0);
        if (lighting_readback)
        {
            VkBufferMemoryBarrier readback{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER };
            readback.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            readback.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
            readback.srcQueueFamilyIndex = readback.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            readback.buffer = lighting_readback;
            readback.size = VK_WHOLE_SIZE;
            rhi_commands::barriers(m_vk.cmd_pipeline_barrier, recording_command, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 0,
                nullptr, 1, &readback, 0, nullptr);
        }
        if (probe)
            probe->lighting_end_cpu_ms = milliseconds(end_start);
        callback_context.mark_pass(FrameRecordingContext::SampledPass::LightingStore, 1, recording_command);
        callback_context.mark_pass(FrameRecordingContext::SampledPass::LightingScene, 1, recording_command);
        pass_error.clear();
        return true;
    };
    bool scene_pass_recorded = false;
    FrameImageGraph scene_graph(FrameSubmissionGraph::Queue::Graphics);
    FrameImageGraph::Resource scene_color{};
    FrameImageGraph::Resource multisampled_scene_color{};
    FrameImageGraph::Resource scene_depth{};
    const VkImageSubresourceRange scene_range{ VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
    ImageStateTracker scene_states = submitted_states;
    xr_string scene_graph_error;
    const bool has_scene_depth = m_depth_format != VK_FORMAT_UNDEFINED;
    const bool borrowed_scene_depth = m_preserve_prepass_depth && m_scene_depth_attached;
    const VkImage scene_depth_image = has_scene_depth ?
        (borrowed_scene_depth ? m_scene_depth_images[image_index] : (m_depth_images.empty() ? VK_NULL_HANDLE : m_depth_images[image_index])) :
        VK_NULL_HANDLE;
    const VkImageSubresourceRange scene_depth_range{ VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 };
    const ImageUse initial_scene_depth_use = borrowed_scene_depth ? ImageUse::DepthStencilReadOnly : ImageUse::Undefined;
    scene_pass_recorded = scene_states.has_image(scene_image) || scene_states.register_image(scene_image, scene_range, ImageUse::Undefined, scene_graph_error);
    if (scene_pass_recorded && load_prepass_color)
        scene_pass_recorded = scene_states.set_render_pass_final_state(scene_image, scene_range, ImageUse::ColorAttachment, scene_graph_error);
    if (scene_pass_recorded && has_scene_depth)
    {
        scene_pass_recorded = scene_depth_image != VK_NULL_HANDLE;
        if (scene_pass_recorded && !scene_states.has_image(scene_depth_image))
            scene_pass_recorded = scene_states.register_image(scene_depth_image, scene_depth_range, initial_scene_depth_use, scene_graph_error);
        // The G-buffer render pass above is the external producer and ends with
        // the borrowed depth image in read-only layout on every acquired frame.
        if (scene_pass_recorded && borrowed_scene_depth)
        {
            if (color_only_lighting)
            {
                // The first depth consumer is the forward overlay. Keep the
                // G-buffer's depth write as the source of its layout barrier.
                scene_states.forget_image(scene_depth_image);
                scene_pass_recorded = scene_states.register_image(scene_depth_image, scene_depth_range, ImageUse::DepthStencilProduced, scene_graph_error);
            }
            else
                scene_pass_recorded = scene_states
                                          .set_render_pass_final_state(scene_depth_image, scene_depth_range, ImageUse::DepthStencilReadOnly, scene_graph_error);
        }
    }
    if (scene_pass_recorded)
    {
        scene_pass_recorded = scene_graph.import_image(scene_image, scene_range, scene_color, scene_graph_error);
        if (scene_pass_recorded && has_scene_depth && !color_only_lighting)
            scene_pass_recorded = scene_graph.import_image(scene_depth_image, scene_depth_range, scene_depth, scene_graph_error,
                FrameSubmissionGraph::Queue::Graphics, 0, borrowed_scene_depth ? m_frame_image_sharing.mode : VK_SHARING_MODE_EXCLUSIVE,
                borrowed_scene_depth ? m_frame_image_sharing.queue_families : xr_vector<uint32_t>{}, initial_scene_depth_use);
        if (scene_pass_recorded && !m_multisampled_scene_images.empty())
            scene_pass_recorded = scene_graph.import_image(m_multisampled_scene_images[image_index], scene_range, multisampled_scene_color, scene_graph_error);
    }
    const auto scene_pass = scene_pass_recorded ? scene_graph.add_checked_command_pass("scene color and depth", FrameSubmissionGraph::Queue::Graphics,
                                                      [&](VkCommandBuffer recording_command, xr_string& pass_error)
                                                      {
                                                          return record_scene_pass(recording_command, pass_error);
                                                      }) :
                                                  ~0u;
    FrameImageGraph::Resource rendered_scene{};
    FrameImageGraph::Resource rendered_multisampled_scene{};
    FrameImageGraph::Resource rendered_scene_depth{};
    if (scene_pass_recorded && !m_multisampled_scene_images.empty())
        scene_pass_recorded = scene_graph.write_render_pass(scene_pass, multisampled_scene_color, ImageUse::ColorAttachment, ImageUse::ColorAttachment,
            rendered_multisampled_scene, scene_graph_error, ImageUse::Undefined);
    if (scene_pass_recorded && has_scene_depth && !color_only_lighting)
        scene_pass_recorded = scene_graph.write_render_pass(scene_pass, scene_depth, ImageUse::DepthStencilAttachment, ImageUse::DepthStencilAttachment,
            rendered_scene_depth, scene_graph_error, initial_scene_depth_use);
    if (scene_pass_recorded)
        scene_pass_recorded =
            scene_graph.write_render_pass(scene_pass, scene_color, ImageUse::ColorAttachment, m_allow_readback ? ImageUse::TransferSource : ImageUse::Present,
                rendered_scene, scene_graph_error, load_prepass_color ? ImageUse::ColorAttachment : ImageUse::Undefined);
    const FrameSampledImageSink import_scene_input = [&](const FrameSampledImage& input, xr_string& input_error)
    {
        const bool has_producer = input.producer_pass != FrameSubmissionGraph::INVALID_PASS;
        // The copy queue may be available without recording a copy group.
        // In that case the graphics producer and consumer share this command
        // buffer. Keep the producer's image use for the inline barrier.
        const auto producer_submission = split_async_frame ? input.producer_pass : FrameSubmissionGraph::INVALID_PASS;
        FrameSubmissionGraph::Queue producer_queue = FrameSubmissionGraph::Queue::Graphics;
        const ImageUse producer_use = has_producer ? input.producer_use : input.use;
        if (has_producer)
        {
            if (input.producer_use == ImageUse::Undefined)
            {
                input_error = "Vulkan scene graph: sampled input has no producer image use";
                return false;
            }
            scene_states.forget_image(input.image);
        }
        if (producer_submission != FrameSubmissionGraph::INVALID_PASS)
        {
            producer_queue = async_submissions.queue(producer_submission);
            const uint32_t producer_family = async_submissions.queue_family(producer_submission);
            if (producer_family == FrameSubmissionGraph::INVALID_QUEUE_FAMILY || graphics_continuation_pass == FrameSubmissionGraph::INVALID_PASS)
            {
                input_error = "Vulkan scene graph: sampled input has incomplete submission metadata";
                return false;
            }
            if (input.sharing.mode == VK_SHARING_MODE_EXCLUSIVE && producer_family != m_queue_family)
                scene_requires_generated_ownership_transfer = true;
        }
        if (!scene_states.has_image(input.image) && !scene_states.register_image(input.image, input.range, producer_use, input_error))
            return false;
        FrameImageGraph::Resource resource{};
        const bool imported = scene_graph.import_image(input.image, input.range, resource, input_error, producer_queue, 0, input.sharing.mode,
                                  input.sharing.queue_families, producer_use, producer_submission) &&
            scene_graph.read(scene_pass, resource, input.use, input_error);
        return imported;
    };
    if (scene_pass_recorded && sampled_images)
        scene_pass_recorded = sampled_images(image_index, import_scene_input, sampled_images_data, scene_graph_error);
    if (scene_pass_recorded && split_async_frame)
    {
        const auto queue_family_for_queue = [this](FrameSubmissionGraph::Queue queue)
        {
            switch (queue)
            {
            case FrameSubmissionGraph::Queue::Graphics: return m_queue_family;
            case FrameSubmissionGraph::Queue::Compute:  return m_compute_queue_family;
            case FrameSubmissionGraph::Queue::Copy:     return m_copy_queue_family;
            }
            return FrameSubmissionGraph::INVALID_QUEUE_FAMILY;
        };
        if (scene_requires_generated_ownership_transfer)
        {
            xr_vector<FrameImageGraph::QueueGroup> scene_groups;
            xr_vector<FrameSubmissionGraph::Pass> submission_for_pass;
            FrameImageGraph::ExecutionState execution;
            if (!scene_graph.generate_submission_groups(async_submissions, queue_family_for_queue, scene_groups, submission_for_pass, scene_graph_error) ||
                !scene_graph.begin_execution(execution, scene_graph_error))
                scene_pass_recorded = false;

            const auto queue_flags_for_queue = [this](FrameSubmissionGraph::Queue queue)
            {
                switch (queue)
                {
                case FrameSubmissionGraph::Queue::Graphics: return m_graphics_queue_flags;
                case FrameSubmissionGraph::Queue::Compute:  return m_compute_queue_flags;
                case FrameSubmissionGraph::Queue::Copy:     return m_copy_queue_flags;
                }
                return VkQueueFlags{};
            };
            for (const FrameImageGraph::QueueGroup& group : scene_groups)
            {
                if (!scene_pass_recorded)
                    break;
                VkCommandBuffer recording_command = VK_NULL_HANDLE;
                if (!request_submission_command_buffer(group.submission, group.queue, recording_command, scene_graph_error) ||
                    !scene_graph.execute_group(group, recording_command, scene_states, execution, { m_vk.cmd_pipeline_barrier }, scene_graph_error,
                        queue_flags_for_queue(group.queue), callback_context.semaphore_handoff))
                    scene_pass_recorded = false;
            }
            if (scene_pass_recorded && !prepare_resources())
                return false;
            for (const FrameImageGraph::QueueGroup& group : scene_groups)
            {
                if (!scene_pass_recorded)
                    break;
                const auto executor = std::find_if(group_executors.begin(), group_executors.end(),
                    [&group](const auto& candidate)
                    {
                        return candidate.first == group.submission;
                    });
                if (executor == group_executors.end() || !async_submissions.submit(group.submission, executor->second, queue_wait, scene_graph_error))
                    scene_pass_recorded = false;
            }
            if (scene_pass_recorded &&
                (scene_pass >= submission_for_pass.size() ||
                    submission_for_pass[scene_pass] == FrameSubmissionGraph::INVALID_PASS ||
                    !async_submissions.depends_on(graphics_continuation_pass, submission_for_pass[scene_pass], scene_graph_error) ||
                    !async_submissions.prepare(graphics_continuation_pass, queue_wait, scene_graph_error)))
                scene_pass_recorded = false;
        }
        else
        {
            const auto submission_for_pass = [&](FrameImageGraph::Pass pass)
            {
                return pass == scene_pass ? graphics_continuation_pass : FrameSubmissionGraph::INVALID_PASS;
            };
            scene_pass_recorded = scene_graph.connect_submission_dependencies(async_submissions, submission_for_pass, queue_family_for_queue, scene_graph_error);
            if (scene_pass_recorded)
                scene_pass_recorded = async_submissions.prepare(graphics_continuation_pass, queue_wait, scene_graph_error);
        }
    }
    if (scene_pass_recorded && !scene_requires_generated_ownership_transfer)
    {
        callback_context.mark_pass(FrameRecordingContext::SampledPass::LightingInputs, 0, command);
        scene_pass_recorded = scene_graph.execute(command, scene_states, { m_vk.cmd_pipeline_barrier }, scene_graph_error, m_graphics_queue_flags,
            callback_context.semaphore_handoff, FrameSubmissionGraph::Queue::Graphics);
    }
    if (!scene_pass_recorded)
    {
        error = "Vulkan scene graph recording failed";
        if (!scene_graph_error.empty())
            error += ": " + scene_graph_error;
        return false;
    }
    timestamp_boundary(2);
    finish_record_phase(m_cpu_timing.recording.lighting_ms);
    if (interpass || refraction_capture || final_capture)
    {
        crash_stage("vulkan frame: record overlay");
        FrameImageGraph overlay_graph(FrameSubmissionGraph::Queue::Graphics);
        FrameImageGraph::Resource overlay_scene{};
        FrameImageGraph::Resource overlay_depth{};
        FrameImageGraph::Resource overlay_multisampled_scene{};
        ImageStateTracker overlay_states = scene_states;
        xr_string overlay_error;
        bool overlay_graph_ready = has_scene_depth && m_overlay_pass && m_allow_readback;
        if (!overlay_graph_ready)
            overlay_error = "scene overlays require readable color and depth targets";
        if (overlay_graph_ready)
            overlay_graph_ready = overlay_graph.import_image(scene_image, scene_range, overlay_scene, overlay_error, FrameSubmissionGraph::Queue::Graphics, 0,
                                      VK_SHARING_MODE_EXCLUSIVE, {}, ImageUse::TransferSource) &&
                overlay_graph.import_image(scene_depth_image, scene_depth_range, overlay_depth, overlay_error, FrameSubmissionGraph::Queue::Graphics, 0,
                    borrowed_scene_depth ? m_frame_image_sharing.mode : VK_SHARING_MODE_EXCLUSIVE,
                    borrowed_scene_depth ? m_frame_image_sharing.queue_families : xr_vector<uint32_t>{},
                    color_only_lighting ? ImageUse::DepthStencilProduced : ImageUse::DepthStencilAttachment);
        if (overlay_graph_ready && !m_multisampled_scene_images.empty())
            overlay_graph_ready = overlay_graph.import_image(m_multisampled_scene_images[image_index], scene_range, overlay_multisampled_scene, overlay_error,
                FrameSubmissionGraph::Queue::Graphics, 0, VK_SHARING_MODE_EXCLUSIVE, {}, ImageUse::ColorAttachment);

        const auto add_capture_pass = [&](pcstr name, FrameInterpassRecorder capture, void* capture_data, bool sample_water)
        {
            const auto pass = overlay_graph.add_checked_command_pass(name, FrameSubmissionGraph::Queue::Graphics,
                [&, capture, capture_data, sample_water](VkCommandBuffer recording_command, xr_string& pass_error)
                {
                    if (sample_water)
                        callback_context.mark_pass(FrameRecordingContext::SampledPass::WaterCapture, 0, recording_command);
                    const bool captured = capture(recording_command, scene_image, image_index, capture_data, pass_error);
                    if (sample_water)
                        callback_context.mark_pass(FrameRecordingContext::SampledPass::WaterCapture, 1, recording_command);
                    return captured;
                });
            return overlay_graph_ready && overlay_graph.read(pass, overlay_scene, ImageUse::TransferSource, overlay_error);
        };
        const auto add_overlay_pass = [&](pcstr name, FrameInterpassRecorder capture, void* capture_data, FrameRecorder draw, void* draw_data)
        {
            const auto pass = overlay_graph.add_checked_command_pass(name, FrameSubmissionGraph::Queue::Graphics,
                [&, capture, capture_data, draw, draw_data](VkCommandBuffer recording_command, xr_string& pass_error)
                {
                    if (capture)
                        if (!capture(recording_command, scene_image, image_index, capture_data, pass_error))
                            return false;
                    VkRenderPassBeginInfo overlay_info = render_info;
                    overlay_info.renderPass = m_overlay_pass;
                    overlay_info.framebuffer = m_framebuffers[image_index];
                    rhi_commands::beginPass(m_vk.cmd_begin_render_pass, recording_command, &overlay_info, VK_SUBPASS_CONTENTS_INLINE, 1, &m_vk.targets);
                    const FrameRecordingContext overlay_frame = make_frame_recording_context(callback_context, recording_command, m_overlay_pass,
                        m_framebuffers[image_index], m_extent, 0, {}, FrameSubmissionGraph::Queue::Graphics);
                    draw(overlay_frame, draw_data);
                    rhi_commands::endPass(m_vk.cmd_end_render_pass, recording_command);
                    pass_error.clear();
                    return true;
                });
            FrameImageGraph::Resource next_scene{};
            FrameImageGraph::Resource next_depth{};
            FrameImageGraph::Resource next_multisampled_scene{};
            bool ready = overlay_graph_ready &&
                overlay_graph.write_render_pass(pass, overlay_scene, ImageUse::ColorAttachment, ImageUse::TransferSource, next_scene, overlay_error,
                    ImageUse::TransferSource) &&
                overlay_graph.write_render_pass(pass, overlay_depth, ImageUse::DepthStencilAttachment, ImageUse::DepthStencilAttachment, next_depth,
                    overlay_error, ImageUse::DepthStencilAttachment);
            if (ready && !m_multisampled_scene_images.empty())
                ready = overlay_graph.write_render_pass(pass, overlay_multisampled_scene, ImageUse::ColorAttachment, ImageUse::ColorAttachment,
                    next_multisampled_scene, overlay_error, ImageUse::ColorAttachment);
            if (ready)
            {
                overlay_scene = next_scene;
                overlay_depth = next_depth;
                if (!m_multisampled_scene_images.empty())
                    overlay_multisampled_scene = next_multisampled_scene;
            }
            return ready;
        };

        if (overlay_graph_ready && interpass)
            overlay_graph_ready = add_capture_pass("water scene capture", interpass, interpass_data, true) &&
                add_overlay_pass("water scene overlay", nullptr, nullptr, overlay, overlay_data);
        if (overlay_graph_ready && refraction_capture)
            overlay_graph_ready =
                add_overlay_pass("refraction capture and overlay", refraction_capture, refraction_capture_data, refraction_overlay, refraction_overlay_data);
        if (overlay_graph_ready && final_capture)
            overlay_graph_ready = add_capture_pass("final scene capture", final_capture, final_capture_data, false) &&
                add_overlay_pass("final scene overlay", nullptr, nullptr, final_overlay, final_overlay_data);
        if (overlay_graph_ready)
            overlay_graph_ready = overlay_graph.execute(command, overlay_states, { m_vk.cmd_pipeline_barrier }, overlay_error, m_graphics_queue_flags,
                record_async_compute, FrameSubmissionGraph::Queue::Graphics);
        if (!overlay_graph_ready)
        {
            error = "Vulkan scene overlay graph recording failed";
            if (!overlay_error.empty())
                error += ": " + overlay_error;
            return false;
        }
        scene_states = std::move(overlay_states);
    }
    timestamp_boundary(3);
    finish_record_phase(m_cpu_timing.recording.forward_ms);
    submitted_states = std::move(scene_states);
    if (m_postprocess)
    {
        crash_stage("vulkan frame: record postprocess");
        if (!compositor)
        {
            error = "Vulkan postprocess compositor was not provided";
            return false;
        }
        const VkImage post_image = m_post_images[image_index];
        const VkImage bloom_image = m_bloom_images[image_index];
        const bool fsr3_active = m_fsr3_recorder && m_fsr3_active(m_fsr3_data);
        const bool temporal_active = m_temporal_recorder && m_temporal_active(m_temporal_data);
        const bool direct_composite = m_direct_composite && !m_spatial_fxaa_recorder && composite_image != scene_image;
        const bool fsr_reads_scene = fsr3_active && prefer_inline_spatial_compute();
        const bool direct_scene_color = (fsr_reads_scene || m_spatial_fxaa_recorder || direct_composite) &&
            m_scene_color_sampled &&
            !m_scene_average_fallback &&
            !temporal_active &&
            (!fsr3_active || fsr_reads_scene);
        m_cpu_timing.composite_reads_scene = direct_scene_color && direct_composite;
        const VkImageView postprocess_view = direct_scene_color ? m_scene_views[image_index] : m_post_base_views[image_index];
        const ImageStateDispatch state_dispatch{ m_vk.cmd_pipeline_barrier };
        const auto mip_range = [](uint32_t mip)
        {
            return VkImageSubresourceRange{ VK_IMAGE_ASPECT_COLOR_BIT, mip, 1, 0, 1 };
        };
        FrameImageGraph graph;
        FrameImageGraph::Resource scene_color{};
        const VkImageSubresourceRange scene_range{ VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        const auto import_compute_shared_image = [&](VkImage image, const VkImageSubresourceRange& range, FrameImageGraph::Resource& resource)
        {
            return graph.import_image(image, range, resource, error, FrameSubmissionGraph::Queue::Graphics, 0, m_frame_image_sharing.mode,
                m_frame_image_sharing.queue_families);
        };
        const ImageUse scene_source = direct_scene_color ? ImageUse::ColorAttachmentWriteTransferSource : ImageUse::TransferSource;
        if (direct_scene_color && !submitted_states.set_render_pass_final_state(scene_image, scene_range, scene_source, error))
            return false;
        if (!graph.import_image(scene_image, scene_range, scene_color, error, FrameSubmissionGraph::Queue::Graphics, 0, VK_SHARING_MODE_EXCLUSIVE, {},
                scene_source))
            return false;
        FrameImageGraph::Resource presentation_color = scene_color;
        if (composite_image != scene_image && !graph.import_image(composite_image, scene_range, presentation_color, error))
            return false;
        xr_vector<FrameImageGraph::Resource> mips;
        xr_vector<FrameImageGraph::Resource> bloom_mips;
        const uint32_t source_mips = direct_scene_color ? 0u : m_scene_average_fallback ? m_post_mip_levels : 1u;
        mips.reserve(source_mips);
        bloom_mips.reserve(m_bloom_mip_levels);
        for (uint32_t mip = 0; mip < source_mips; ++mip)
        {
            FrameImageGraph::Resource resource;
            if (!import_compute_shared_image(post_image, mip_range(mip), resource))
                return false;
            mips.push_back(resource);
        }
        for (uint32_t mip = 0; mip < m_bloom_mip_levels; ++mip)
        {
            FrameImageGraph::Resource resource;
            if (!graph.import_image(bloom_image, mip_range(mip), resource, error))
                return false;
            bloom_mips.push_back(resource);
        }
        FrameImageGraph::Resource exposure{};
        FrameImageGraph::Resource sampled_depth{};
        FrameImageGraph::Resource postprocess_motion{};
        const bool has_postprocess_motion = !m_post_motion_images.empty();
        if (has_postprocess_motion && !import_compute_shared_image(m_post_motion_images[image_index], scene_range, postprocess_motion))
            return false;
        if (!m_post_depth_images.empty())
        {
            const VkImageSubresourceRange range{ VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 };
            if (!import_compute_shared_image(m_post_depth_images[image_index], range, sampled_depth))
                return false;
        }
        if (m_exposure_recorder)
        {
            const VkImageSubresourceRange range{ VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
            if (!import_compute_shared_image(m_exposure_image, range, exposure) || !graph.retain(exposure, FrameImageGraph::Retention::History))
                return false;
        }
        using SampledPass = FrameRecordingContext::SampledPass;
        const auto record_compute_post_pass = [&](const FrameRecordingContext& context, FrameSubmissionGraph::Queue queue, SampledPass pass,
                                                  FrameCheckedRecorder recorder, void* data, xr_string& record_error)
        {
            // The scene dependency orders compute after the graphics query
            // reset. Use graphics-family valid bits only.
            const bool compute_queue = queue == FrameSubmissionGraph::Queue::Compute;
            const bool sample = gpu_pass_sample && (!compute_queue || m_compute_queue_family == m_queue_family);
            if (sample)
            {
                compute_pass_samples[static_cast<size_t>(pass)] = compute_queue;
                context.mark_pass(pass, 0);
            }
            else
                context.mark_checkpoint(pass, 0);
            const bool recorded = recorder(context, data, record_error);
            if (sample)
                context.mark_pass(pass, 1);
            else
                context.mark_checkpoint(pass, 1);
            return recorded;
        };
        // Temporal resolve can read the completed offscreen scene directly.
        // Its resolved copy still supplies bloom, exposure and scene mips.
        if (!direct_scene_color && (fsr3_active || !temporal_active || !m_scene_color_sampled))
        {
            const auto copy = graph.add_command_pass("postprocess scene copy",
                [&](VkCommandBuffer recording_command)
                {
                    callback_context.mark_pass(SampledPass::PostprocessCopy, 0, recording_command);
                    rhi_commands::copyColor(m_vk.cmd_copy_image, recording_command, scene_image, post_image, m_scene_format, m_extent, m_post_mip_levels);
                    callback_context.mark_pass(SampledPass::PostprocessCopy, 1, recording_command);
                });
            if (!graph.read(copy, scene_color, ImageUse::TransferSource, error) || !graph.write(copy, mips[0], ImageUse::TransferDestination, mips[0], error))
                return false;
        }
        FrameImageGraph::Resource temporal_output{};
        bool temporal_output_valid = false;
        FrameImageGraph::Resource fsr3_output{};
        bool fsr3_output_valid = false;
        if (fsr3_active)
        {
            FrameImageGraph::Resource output_image, motion = postprocess_motion;
            const VkImageSubresourceRange output_range{ VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
            if (!import_compute_shared_image(m_fsr3_output_images[image_index], output_range, output_image) ||
                (!has_postprocess_motion && !import_compute_shared_image(m_fsr3_motion_images[image_index], scene_range, motion)))
                return false;
            // The forward scene has been recorded. Replay only draws from this
            // image, with the same jittered MVP and the unscaled render extent.
            const bool reactive = m_reactive_mask.needed && m_reactive_mask.needed(m_fsr3_data);
            const bool composition = m_composition_mask.needed && m_composition_mask.needed(m_fsr3_data);
            FrameImageGraph::Resource reactive_output{}, composition_output{};
            const auto add_mask = [&](const FsrMask& mask, pcstr name, bool surface, FrameImageGraph::Resource& result)
            {
                FrameImageGraph::Resource target{}, depth = sampled_depth;
                if (!import_compute_shared_image(mask.images[image_index], scene_range, target))
                    return false;
                // With MSAA the sampled texture is already the single-sample
                // depth resolve. Without MSAA it is a separate sampled copy.
                if (!surface && m_scene_samples == VK_SAMPLE_COUNT_1_BIT && !import_compute_shared_image(scene_depth_image, scene_depth_range, depth))
                    return false;
                const auto pass = graph.add_checked_command_pass(name, FrameSubmissionGraph::Queue::Graphics,
                    [&, recorder = mask.record](VkCommandBuffer cmd, xr_string& reason)
                    {
                        auto context = make_frame_recording_context(callback_context, cmd, VK_NULL_HANDLE, VK_NULL_HANDLE, m_extent, 0, {},
                            FrameSubmissionGraph::Queue::Graphics);
                        return recorder(context, m_fsr3_data, reason);
                    });
                if (surface)
                {
                    if (!graph.read(pass, depth, ImageUse::Sampled, error))
                        return false;
                }
                else
                {
                    // STORE preserves the depth values, but is still a memory
                    // write. Order subsequent sampling of the same resolve.
                    FrameImageGraph::Resource stored{};
                    if (!graph.write_render_pass(pass, depth, ImageUse::DepthStencilAttachment, ImageUse::DepthStencilReadOnly, stored, error,
                            ImageUse::DepthStencilReadOnly))
                        return false;
                    if (m_scene_samples != VK_SAMPLE_COUNT_1_BIT)
                        sampled_depth = stored;
                }
                return graph.write(pass, target, ImageUse::ColorAttachment, result, error);
            };
            if ((reactive && !add_mask(m_reactive_mask, "FSR particle coverage", false, reactive_output)) ||
                (composition && !add_mask(m_composition_mask, "FSR surface coverage", true, composition_output)))
                return false;
            const auto upscale_queue = record_async_compute ? FrameSubmissionGraph::Queue::Compute : FrameSubmissionGraph::Queue::Graphics;
            const auto upscale = graph.add_checked_command_pass("FSR3 temporal upscale", upscale_queue,
                [&, upscale_queue, reactive, composition](VkCommandBuffer recording_command, xr_string& record_error)
                {
                    FrameRecordingContext context =
                        make_frame_recording_context(callback_context, recording_command, VK_NULL_HANDLE, VK_NULL_HANDLE, m_extent, 0, {}, upscale_queue);
                    if (direct_scene_color)
                        context.fsr_scene_color = scene_image;
                    if (reactive)
                        context.fsr_reactive = m_reactive_mask.images[image_index];
                    if (composition)
                        context.fsr_composition = m_composition_mask.images[image_index];
                    return record_compute_post_pass(context, upscale_queue, SampledPass::Fsr3Upscale, m_fsr3_recorder, m_fsr3_data, record_error);
                });
            const auto fsr_input = direct_scene_color ? scene_color : mips.front();
            if ((reactive && !graph.read(upscale, reactive_output, ImageUse::ComputeSampled, error)) ||
                (composition && !graph.read(upscale, composition_output, ImageUse::ComputeSampled, error)) ||
                !graph.read(upscale, fsr_input, ImageUse::ComputeSampled, error) ||
                !graph.read(upscale, motion, ImageUse::ComputeSampled, error) ||
                !graph.read(upscale, sampled_depth, ImageUse::ComputeSampled, error) ||
                !graph.write(upscale, output_image, ImageUse::StorageWrite, fsr3_output, error))
                return false;
            fsr3_output_valid = true;
        }
        if (temporal_active)
        {
            const uint32_t output_slot = m_temporal_output_slot(m_temporal_data);
            if (output_slot > 1)
            {
                error = "temporal resolve returned an invalid history slot";
                return false;
            }
            FrameImageGraph::Resource previous, output, motion = postprocess_motion;
            if (!import_compute_shared_image(m_temporal_images[output_slot ^ 1], scene_range, previous) ||
                !import_compute_shared_image(m_temporal_images[output_slot], scene_range, output) ||
                !graph.retain(previous, FrameImageGraph::Retention::History) ||
                !graph.retain(output, FrameImageGraph::Retention::History) ||
                (!has_postprocess_motion && !import_compute_shared_image(m_temporal_motion_images[image_index], scene_range, motion)))
                return false;
            const auto resolve_queue = record_async_compute ? FrameSubmissionGraph::Queue::Compute : FrameSubmissionGraph::Queue::Graphics;
            const auto resolve = graph.add_checked_command_pass("temporal color resolve", resolve_queue,
                [&, resolve_queue](VkCommandBuffer recording_command, xr_string& record_error)
                {
                    const FrameRecordingContext context =
                        make_frame_recording_context(callback_context, recording_command, VK_NULL_HANDLE, VK_NULL_HANDLE, m_extent, 0, {}, resolve_queue);
                    return record_compute_post_pass(context, resolve_queue, SampledPass::TemporalUpscale, m_temporal_recorder, m_temporal_data, record_error);
                });
            const auto input = m_scene_color_sampled ? scene_color : mips[0];
            if (!graph.read(resolve, input, ImageUse::ComputeSampled, error) ||
                !graph.read(resolve, motion, ImageUse::ComputeSampled, error) ||
                !graph.read(resolve, sampled_depth, ImageUse::ComputeSampled, error) ||
                !graph.read(resolve, previous, ImageUse::ComputeSampled, error) ||
                !graph.write(resolve, output, ImageUse::StorageWrite, output, error))
                return false;
            const auto copy_resolved = graph.add_command_pass("temporal color copy",
                [&, output_slot](VkCommandBuffer recording_command)
                {
                    VkImageBlit region{};
                    region.srcSubresource.aspectMask = region.dstSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                    region.srcSubresource.layerCount = region.dstSubresource.layerCount = 1;
                    region.srcOffsets[1] = { int32_t(m_temporal_extent.width), int32_t(m_temporal_extent.height), 1 };
                    region.dstOffsets[1] = { int32_t(m_extent.width), int32_t(m_extent.height), 1 };
                    rhi_commands::blit(m_vk.cmd_blit_image, recording_command, m_temporal_images[output_slot], post_image, region, VK_FILTER_NEAREST);
                });
            if (!graph.read(copy_resolved, output, ImageUse::TransferSource, error) ||
                !graph.write(copy_resolved, mips[0], ImageUse::TransferDestination, mips[0], error))
                return false;
            temporal_output = output;
            temporal_output_valid = m_temporal_extent.width != m_extent.width || m_temporal_extent.height != m_extent.height;
        }
        uint32_t width = m_extent.width, height = m_extent.height;
        for (uint32_t mip = 1; mip < source_mips; ++mip)
        {
            const uint32_t next_width = std::max(1u, width / 2), next_height = std::max(1u, height / 2);
            const auto blit_pass = graph.add_command_pass("postprocess mip blit",
                [&, mip, width, height, next_width, next_height](VkCommandBuffer recording_command)
                {
                    VkImageBlit blit{};
                    blit.srcSubresource.aspectMask = blit.dstSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                    blit.srcSubresource.mipLevel = mip - 1;
                    blit.dstSubresource.mipLevel = mip;
                    blit.srcSubresource.layerCount = blit.dstSubresource.layerCount = 1;
                    blit.srcOffsets[1] = { int32_t(width), int32_t(height), 1 };
                    blit.dstOffsets[1] = { int32_t(next_width), int32_t(next_height), 1 };
                    rhi_commands::blit(m_vk.cmd_blit_image, recording_command, post_image, post_image, blit, VK_FILTER_LINEAR);
                });
            if (!graph.read(blit_pass, mips[mip - 1], ImageUse::TransferSource, error) ||
                !graph.write(blit_pass, mips[mip], ImageUse::TransferDestination, mips[mip], error))
                return false;
            width = next_width;
            height = next_height;
        }
        const auto postprocess_input = direct_scene_color ? scene_color : mips.front();
        if (m_frame_exposure && m_exposure_recorder)
        {
            // Exposure depends on scene color and the compositor depends on
            // exposure. Keep both in the graphics submission on the mobile spatial path.
            const bool async_exposure = record_async_compute && !prefer_inline_spatial_compute();
            const auto adapt_queue = async_exposure ? FrameSubmissionGraph::Queue::Compute : FrameSubmissionGraph::Queue::Graphics;
            const auto adapt = graph.add_checked_command_pass("temporal exposure", adapt_queue,
                [&, adapt_queue](VkCommandBuffer recording_command, xr_string& record_error)
                {
                    FrameRecordingContext context =
                        make_frame_recording_context(callback_context, recording_command, VK_NULL_HANDLE, VK_NULL_HANDLE, m_extent, 0, {}, adapt_queue);
                    context.postprocess_input = postprocess_view;
                    return record_compute_post_pass(context, adapt_queue, SampledPass::Exposure, m_exposure_recorder, m_exposure_data, record_error);
                });
            if (!graph.read(adapt, postprocess_input, ImageUse::ComputeSampled, error))
                return false;
            if (m_exposure_history_valid(m_exposure_data))
            {
                if (!graph.read_write(adapt, exposure, exposure, error, ImageUse::StorageReadWrite))
                    return false;
            }
            else if (!graph.write(adapt, exposure, ImageUse::StorageWrite, exposure, error))
                return false;
        }
        if (m_frame_bloom)
        {
            const auto bright_pass = graph.add_command_pass("bloom bright pass",
                [&](VkCommandBuffer recording_command)
                {
                    callback_context.mark_pass(SampledPass::Bloom, 0, recording_command);
                    VkClearValue clear{};
                    VkRenderPassBeginInfo info{ VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO };
                    info.renderPass = m_bloom_pass;
                    info.framebuffer = m_bloom_framebuffers[image_index];
                    info.renderArea.extent = m_bloom_extent;
                    info.clearValueCount = 1;
                    info.pClearValues = &clear;
                    rhi_commands::beginPass(m_vk.cmd_begin_render_pass, recording_command, &info, VK_SUBPASS_CONTENTS_INLINE, 1, &m_vk.targets);
                    FrameRecordingContext context = make_frame_recording_context(callback_context, recording_command, m_bloom_pass,
                        m_bloom_framebuffers[image_index], m_bloom_extent, 0, {}, FrameSubmissionGraph::Queue::Graphics);
                    context.postprocess_input = postprocess_view;
                    compositor(context, compositor_data);
                    rhi_commands::endPass(m_vk.cmd_end_render_pass, recording_command);
                    if (m_bloom_mip_levels == 1)
                        callback_context.mark_pass(SampledPass::Bloom, 1, recording_command);
                });
            if (!graph.read(bright_pass, postprocess_input, ImageUse::Sampled, error) ||
                !graph.write(bright_pass, bloom_mips[0], ImageUse::ColorAttachment, bloom_mips[0], error))
                return false;
            width = m_bloom_extent.width;
            height = m_bloom_extent.height;
            for (uint32_t mip = 1; mip < m_bloom_mip_levels; ++mip)
            {
                const uint32_t next_width = std::max(1u, width / 2), next_height = std::max(1u, height / 2);
                const auto blit_pass = graph.add_command_pass("bloom mip blit",
                    [&, mip, width, height, next_width, next_height](VkCommandBuffer recording_command)
                    {
                        VkImageBlit blit{};
                        blit.srcSubresource.aspectMask = blit.dstSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                        blit.srcSubresource.mipLevel = mip - 1;
                        blit.dstSubresource.mipLevel = mip;
                        blit.srcSubresource.layerCount = blit.dstSubresource.layerCount = 1;
                        blit.srcOffsets[1] = { int32_t(width), int32_t(height), 1 };
                        blit.dstOffsets[1] = { int32_t(next_width), int32_t(next_height), 1 };
                        rhi_commands::blit(m_vk.cmd_blit_image, recording_command, bloom_image, bloom_image, blit, VK_FILTER_LINEAR);
                    });
                if (!graph.read(blit_pass, bloom_mips[mip - 1], ImageUse::TransferSource, error) ||
                    !graph.write(blit_pass, bloom_mips[mip], ImageUse::TransferDestination, bloom_mips[mip], error))
                    return false;
                width = next_width;
                height = next_height;
            }
            for (uint32_t level = m_bloom_mip_levels; level > 1; --level)
            {
                const uint32_t target_mip = level - 2;
                const VkExtent2D target_extent{ std::max(1u, m_bloom_extent.width >> target_mip), std::max(1u, m_bloom_extent.height >> target_mip) };
                const auto upsample_pass = graph.add_command_pass("bloom upsample",
                    [&, target_mip, target_extent](VkCommandBuffer recording_command)
                    {
                        VkRenderPassBeginInfo info{ VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO };
                        info.renderPass = m_bloom_upsample_pass;
                        info.framebuffer = m_bloom_upsample_framebuffers[image_index][target_mip];
                        info.renderArea.extent = target_extent;
                        rhi_commands::beginPass(m_vk.cmd_begin_render_pass, recording_command, &info, VK_SUBPASS_CONTENTS_INLINE, 1, &m_vk.targets);
                        const FrameRecordingContext context = make_frame_recording_context(callback_context, recording_command, m_bloom_upsample_pass,
                            info.framebuffer, target_extent, target_mip, {}, FrameSubmissionGraph::Queue::Graphics);
                        compositor(context, compositor_data);
                        rhi_commands::endPass(m_vk.cmd_end_render_pass, recording_command);
                        if (!target_mip)
                            callback_context.mark_pass(SampledPass::Bloom, 1, recording_command);
                    });
                if (!graph.read(upsample_pass, bloom_mips[target_mip + 1], ImageUse::Sampled, error) ||
                    !graph.read_write(upsample_pass, bloom_mips[target_mip], bloom_mips[target_mip], error, ImageUse::ColorAttachment))
                    return false;
            }
        }
        FrameImageGraph::Resource fxaa_color{};
        if (m_spatial_fxaa_recorder)
        {
            const auto& target = m_spatial_fxaa_targets[image_index];
            if (!graph.import_image(target.image, scene_range, fxaa_color, error))
                return false;
            const auto fxaa = graph.add_command_pass("scene-resolution FXAA",
                [&, framebuffer = target.framebuffer](VkCommandBuffer recording_command)
                {
                    callback_context.mark_pass(SampledPass::SpatialFxaa, 0, recording_command);
                    VkClearValue clear{};
                    VkRenderPassBeginInfo info{ VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO };
                    info.renderPass = m_bloom_pass;
                    info.framebuffer = framebuffer;
                    info.renderArea.extent = m_extent;
                    info.clearValueCount = 1;
                    info.pClearValues = &clear;
                    rhi_commands::beginPass(m_vk.cmd_begin_render_pass, recording_command, &info, VK_SUBPASS_CONTENTS_INLINE, 1, &m_vk.targets);
                    auto context = make_frame_recording_context(callback_context, recording_command, m_bloom_pass, framebuffer, m_extent, 0, {},
                        FrameSubmissionGraph::Queue::Graphics);
                    context.postprocess_input = postprocess_view;
                    m_spatial_fxaa_recorder(context, m_spatial_fxaa_data);
                    rhi_commands::endPass(m_vk.cmd_end_render_pass, recording_command);
                    callback_context.mark_pass(SampledPass::SpatialFxaa, 1, recording_command);
                });
            if (!graph.read(fxaa, postprocess_input, ImageUse::Sampled, error) ||
                (!m_post_depth_images.empty() && !graph.read(fxaa, sampled_depth, ImageUse::Sampled, error)) ||
                !graph.write(fxaa, fxaa_color, ImageUse::ColorAttachment, fxaa_color, error))
                return false;
            for (const auto mip : bloom_mips)
                if (!graph.read(fxaa, mip, ImageUse::Sampled, error))
                    return false;
            if (m_exposure_recorder && !graph.read(fxaa, exposure, ImageUse::VertexSampled, error))
                return false;
        }
        const auto composite_pass = graph.add_command_pass("postprocess composite",
            [&](VkCommandBuffer recording_command)
            {
                callback_context.mark_pass(SampledPass::Composite, 0, recording_command);
                VkRenderPassBeginInfo composite{ VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO };
                composite.renderPass = m_composite_pass;
                composite.framebuffer = m_composite_framebuffers[image_index];
                composite.renderArea.extent = m_presentation_extent;
                rhi_commands::beginPass(m_vk.cmd_begin_render_pass, recording_command, &composite, VK_SUBPASS_CONTENTS_INLINE, 1, &m_vk.targets);
                FrameRecordingContext context = make_frame_recording_context(callback_context, recording_command, m_composite_pass,
                    m_composite_framebuffers[image_index], m_presentation_extent, 0, {}, FrameSubmissionGraph::Queue::Graphics);
                context.postprocess_input = m_cpu_timing.composite_reads_scene ? postprocess_view : m_post_views[image_index];
                compositor(context, compositor_data);
                if (combined_presentation_ui)
                    presentation_overlay(context, presentation_overlay_data);
                rhi_commands::endPass(m_vk.cmd_end_render_pass, recording_command);
                callback_context.mark_pass(SampledPass::Composite, 1, recording_command);
            });
        for (const auto mip : mips)
            if (!graph.read(composite_pass, mip, ImageUse::Sampled, error))
                return false;
        if (m_spatial_fxaa_recorder && !graph.read(composite_pass, fxaa_color, ImageUse::Sampled, error))
            return false;
        if (m_cpu_timing.composite_reads_scene && !graph.read(composite_pass, scene_color, ImageUse::Sampled, error))
            return false;
        if (!direct_scene_color && source_mips < m_post_mip_levels)
        {
            // The compositor's descriptor still covers the full mip range.
            // Put the unused tail in the sampled layout without filling it.
            FrameImageGraph::Resource unused_mips{};
            const VkImageSubresourceRange tail{ VK_IMAGE_ASPECT_COLOR_BIT, source_mips, m_post_mip_levels - source_mips, 0, 1 };
            if (!import_compute_shared_image(post_image, tail, unused_mips) || !graph.read(composite_pass, unused_mips, ImageUse::Sampled, error))
                return false;
        }
        if (!m_spatial_fxaa_grades_scene)
            for (const auto mip : bloom_mips)
                if (!graph.read(composite_pass, mip, ImageUse::Sampled, error))
                    return false;
        FrameImageGraph::Resource composited_color{};
        if (!graph.write_render_pass(composite_pass, presentation_color, ImageUse::ColorAttachment, composite_final_use, composited_color, error,
                composite_image == scene_image ? ImageUse::TransferSource : ImageUse::Undefined))
            return false;
        if (temporal_output_valid && !graph.read(composite_pass, temporal_output, ImageUse::Sampled, error))
            return false;
        if (fsr3_output_valid && !graph.read(composite_pass, fsr3_output, ImageUse::Sampled, error))
            return false;
        if (!m_spatial_fxaa_grades_scene && m_exposure_recorder && !graph.read(composite_pass, exposure, ImageUse::VertexSampled, error))
            return false;
        if (!m_post_depth_images.empty() && !graph.read(composite_pass, sampled_depth, ImageUse::Sampled, error))
            return false;
        if (has_postprocess_motion && !graph.read(composite_pass, postprocess_motion, ImageUse::Sampled, error))
            return false;
        xr_vector<FrameImageGraph::QueueGroup> postprocess_groups;
        FrameImageGraph::ExecutionState graph_execution;
        if (!graph.build_queue_groups(postprocess_groups, error) || !graph.begin_execution(graph_execution, error))
            return false;
        const bool has_compute_group = std::any_of(postprocess_groups.begin(), postprocess_groups.end(),
            [](const FrameImageGraph::QueueGroup& group)
            {
                return group.queue == FrameSubmissionGraph::Queue::Compute;
            });
        if (has_compute_group)
        {
            if (!record_async_compute ||
                !split_async_frame ||
                !m_nvrhi_device ||
                graphics_continuation_pass == FrameSubmissionGraph::INVALID_PASS ||
                m_nvrhi_graphics_list_index != 1)
            {
                error = "Vulkan postprocess compute groups require an asynchronous frame continuation";
                return false;
            }

            const auto queue_family_for_queue = [this](FrameSubmissionGraph::Queue queue)
            {
                switch (queue)
                {
                case FrameSubmissionGraph::Queue::Graphics: return m_queue_family;
                case FrameSubmissionGraph::Queue::Compute:  return m_compute_queue_family;
                case FrameSubmissionGraph::Queue::Copy:     return m_copy_queue_family;
                }
                return FrameSubmissionGraph::INVALID_QUEUE_FAMILY;
            };
            xr_vector<FrameSubmissionGraph::Pass> postprocess_passes;
            if (!graph.generate_submission_groups(async_submissions, queue_family_for_queue, postprocess_groups, postprocess_passes, error))
                return false;
            if (std::find(postprocess_passes.begin(), postprocess_passes.end(), FrameSubmissionGraph::INVALID_PASS) != postprocess_passes.end())
            {
                error = "Vulkan postprocess graph left a pass without a submission group";
                return false;
            }

            final_graphics_pass = async_submissions.add_pass("graphics presentation continuation", FrameSubmissionGraph::Queue::Graphics, m_queue_family);
            if (postprocess_groups.empty() || !async_submissions.depends_on(postprocess_groups.front().submission, graphics_continuation_pass, error))
            {
                if (error.empty())
                    error = "Vulkan postprocess graph has no initial submission group";
                return false;
            }
            for (const FrameImageGraph::QueueGroup& group : postprocess_groups)
            {
                if (!async_submissions.depends_on(final_graphics_pass, group.submission, error))
                    return false;
            }

            // The current graphics list owns the rendered scene. Submit it
            // before the generated postprocess groups so their resource edges
            // can wait on this producer. The acquire semaphore must be consumed
            // here because a non-upscaled scene can render directly to the
            // acquired swapchain image.
            if (!prepare_resources())
                return false;
            nvrhi::ICommandList* scene_list = submission_guard.command_list;
            try
            {
                scene_list->close();
                submission_guard.command_list_open = false;
                m_nvrhi_device->queueWaitForSemaphore(nvrhi::CommandQueue::Graphics, m_image_available[m_current_frame], 0);
                acquire_wait_queued = true;
            }
            catch (const std::exception& exception)
            {
                error = xr_string("NVRHI could not close the scene continuation: ") + exception.what();
                return false;
            }
            if (!async_submissions.submit(
                    graphics_continuation_pass,
                    [this, scene_list](FrameSubmissionGraph::Queue queue)
                    {
                        return submit_nvrhi_command_list(*m_nvrhi_device.Get(), scene_list, queue);
                    },
                    queue_wait, error))
            {
                m_device_lost = true;
                return false;
            }

            for (const FrameImageGraph::QueueGroup& group : postprocess_groups)
            {
                VkCommandBuffer group_command = VK_NULL_HANDLE;
                if (!request_submission_command_buffer(group.submission, group.queue, group_command, error))
                    return false;
                const VkQueueFlags group_flags = group.queue == FrameSubmissionGraph::Queue::Compute ? m_compute_queue_flags :
                    group.queue == FrameSubmissionGraph::Queue::Copy                                 ? m_copy_queue_flags :
                                                                                                       m_graphics_queue_flags;
                if (!graph.execute_group(group, group_command, submitted_states, graph_execution, state_dispatch, error, group_flags, true))
                    return false;
            }
            if (!prepare_resources())
                return false;
            for (const FrameImageGraph::QueueGroup& group : postprocess_groups)
            {
                const auto executor = std::find_if(group_executors.begin(), group_executors.end(),
                    [&group](const auto& candidate)
                    {
                        return candidate.first == group.submission;
                    });
                if (executor == group_executors.end() || !async_submissions.submit(group.submission, executor->second, queue_wait, error))
                {
                    if (error.empty())
                        error = "Vulkan postprocess group has no NVRHI command-list executor";
                    m_device_lost = true;
                    return false;
                }
            }

            if (!async_submissions.prepare(final_graphics_pass, queue_wait, error))
            {
                m_device_lost = true;
                return false;
            }
            m_nvrhi_graphics_list_index = 2;
            nvrhi::ICommandList* continuation = m_nvrhi_command_lists[m_current_frame][2].Get();
            if (!continuation)
            {
                error = "NVRHI presentation continuation command list is unavailable";
                return false;
            }
            submission_guard.command_list = continuation;
            submission_guard.command_list_open = true;
            try
            {
                continuation->open();
                command = nvrhi_command_buffer(continuation);
            }
            catch (const std::exception& exception)
            {
                error = xr_string("NVRHI could not begin the presentation continuation: ") + exception.what();
                return false;
            }
            if (!command)
            {
                error = "NVRHI presentation continuation has no Vulkan command buffer";
                return false;
            }
            register_nvrhi_recording(command, continuation);
        }
        else
        {
            for (const FrameImageGraph::QueueGroup& group : postprocess_groups)
            {
                if (group.queue != FrameSubmissionGraph::Queue::Graphics)
                {
                    error = "Vulkan postprocess contains an unsubmitted non-graphics queue group";
                    return false;
                }
                if (!graph.execute_group(group, command, submitted_states, graph_execution, state_dispatch, error, m_graphics_queue_flags))
                    return false;
            }
        }
    }
    timestamp_boundary(4);
    finish_record_phase(m_cpu_timing.recording.postprocess_ms);
    if (presentation_overlay)
    {
        if (!combined_presentation_ui)
        {
            // The scene has already been scaled and postprocessed. When frame
            // generation is active, render 2D UI into a transparent native-size
            // layer so FidelityFX can composite it after interpolation.
            const VkFramebuffer overlay_framebuffer =
                separate_frame_generation_ui ? m_frame_generation_ui_framebuffers[image_index] : m_composite_framebuffers[image_index];
            const VkImage overlay_image = separate_frame_generation_ui ? m_frame_generation_ui_images[image_index] : composite_image;
            const VkImageSubresourceRange overlay_range{ VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
            ImageStateTracker overlay_states = submitted_states;
            if (separate_frame_generation_ui && !overlay_states.register_image(overlay_image, overlay_range, ImageUse::Undefined, error))
                return false;
            FrameImageGraph overlay_graph(FrameSubmissionGraph::Queue::Graphics);
            FrameImageGraph::Resource overlay_color{};
            const ImageUse overlay_initial_use = separate_frame_generation_ui ? ImageUse::Undefined : composite_final_use;
            if (!overlay_graph.import_image(overlay_image, overlay_range, overlay_color, error, FrameSubmissionGraph::Queue::Graphics, 0,
                    VK_SHARING_MODE_EXCLUSIVE, {}, overlay_initial_use))
                return false;
            FrameImageGraph::Resource overlay_input = overlay_color;
            if (separate_frame_generation_ui)
            {
                const auto clear_ui = overlay_graph.add_command_pass("frame-generation UI clear",
                    [&](VkCommandBuffer recording_command)
                    {
                        VkClearValue transparent{};
                        transparent.color = {
                            { 0.f, 0.f, 0.f, 0.f }
                        };
                        VkRenderPassBeginInfo clear_info{ VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO };
                        clear_info.renderPass = m_ui_clear_pass;
                        clear_info.framebuffer = overlay_framebuffer;
                        clear_info.renderArea.extent = m_presentation_extent;
                        clear_info.clearValueCount = 1;
                        clear_info.pClearValues = &transparent;
                        rhi_commands::beginPass(m_vk.cmd_begin_render_pass, recording_command, &clear_info, VK_SUBPASS_CONTENTS_INLINE, 1, &m_vk.targets);
                        rhi_commands::endPass(m_vk.cmd_end_render_pass, recording_command);
                    });
                if (!overlay_graph.write_render_pass(clear_ui, overlay_color, ImageUse::ColorAttachment, ImageUse::TransferSource, overlay_input, error))
                    return false;
            }
            const auto overlay_pass = overlay_graph.add_checked_command_pass("presentation UI overlay", FrameSubmissionGraph::Queue::Graphics,
                [&](VkCommandBuffer recording_command, xr_string& pass_error)
                {
                    VkRenderPassBeginInfo info{ VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO };
                    info.renderPass = m_presentation_pass;
                    info.framebuffer = overlay_framebuffer;
                    info.renderArea.extent = m_presentation_extent;
                    rhi_commands::beginPass(m_vk.cmd_begin_render_pass, recording_command, &info, VK_SUBPASS_CONTENTS_INLINE, 1, &m_vk.targets);
                    const FrameRecordingContext output = make_frame_recording_context(callback_context, recording_command, m_presentation_pass,
                        overlay_framebuffer, m_presentation_extent, 0, {}, FrameSubmissionGraph::Queue::Graphics);
                    presentation_overlay(output, presentation_overlay_data);
                    rhi_commands::endPass(m_vk.cmd_end_render_pass, recording_command);
                    pass_error.clear();
                    return true;
                });
            FrameImageGraph::Resource overlay_output{};
            if (!overlay_graph.write_render_pass(overlay_pass, overlay_input, ImageUse::ColorAttachment, composite_final_use, overlay_output, error,
                    ImageUse::TransferSource) ||
                !overlay_graph.execute(command, overlay_states, { m_vk.cmd_pipeline_barrier }, error, m_graphics_queue_flags, record_async_compute,
                    FrameSubmissionGraph::Queue::Graphics))
            {
                if (error.empty())
                    error = "Vulkan presentation UI graph recording failed";
                return false;
            }
            if (!separate_frame_generation_ui)
                submitted_states = std::move(overlay_states);
        }
        // Both UI routes have finished composing the base image before an effect snapshots it.
        if (presentation_capture || display_capture || (m_frame_interpolation_swapchain && m_frame_generation_ui_register))
        {
            FrameImageGraph display_graph(FrameSubmissionGraph::Queue::Graphics);
            ImageStateTracker display_states = submitted_states;
            const VkImageSubresourceRange display_range{ VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
            const ImageUse display_initial_use = composite_final_use;
            const ImageUse display_final_use = display_initial_use;
            FrameImageGraph::Resource scene_output{};
            xr_string display_error;
            bool display_graph_ready = display_graph.import_image(composite_image, display_range, scene_output, display_error,
                FrameSubmissionGraph::Queue::Graphics, 0, VK_SHARING_MODE_EXCLUSIVE, {}, display_initial_use);
            FrameImageGraph::Resource ui_output{};
            if (display_graph_ready && separate_frame_generation_ui)
            {
                const VkImage ui_image = m_frame_generation_ui_images[image_index];
                const bool ui_registered =
                    display_states.has_image(ui_image) || display_states.register_image(ui_image, display_range, display_initial_use, display_error);
                display_graph_ready = ui_registered &&
                    display_graph.import_image(ui_image, display_range, ui_output, display_error, FrameSubmissionGraph::Queue::Graphics, 0,
                        VK_SHARING_MODE_EXCLUSIVE, {}, display_initial_use);
            }
            const auto add_capture = [&](pcstr name, FrameInterpassRecorder capture, void* capture_data, VkImage source, FrameImageGraph::Resource image)
            {
                const auto pass = display_graph.add_checked_command_pass(name, FrameSubmissionGraph::Queue::Graphics,
                    [&, capture, capture_data, source](VkCommandBuffer recording_command, xr_string& pass_error)
                    {
                        return capture(recording_command, source, image_index, capture_data, pass_error);
                    });
                return display_graph_ready && display_graph.read(pass, image, ImageUse::TransferSource, display_error);
            };
            const auto add_grade = [&](pcstr name, FrameRecorder grade, void* grade_data, VkFramebuffer framebuffer, FrameImageGraph::Resource& image)
            {
                const auto pass = display_graph.add_checked_command_pass(name, FrameSubmissionGraph::Queue::Graphics,
                    [&, grade, grade_data, framebuffer](VkCommandBuffer recording_command, xr_string& pass_error)
                    {
                        VkRenderPassBeginInfo info{ VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO };
                        info.renderPass = m_presentation_pass;
                        info.framebuffer = framebuffer;
                        info.renderArea.extent = m_presentation_extent;
                        rhi_commands::beginPass(m_vk.cmd_begin_render_pass, recording_command, &info, VK_SUBPASS_CONTENTS_INLINE, 1, &m_vk.targets);
                        const FrameRecordingContext output = make_frame_recording_context(callback_context, recording_command, m_presentation_pass, framebuffer,
                            m_presentation_extent, 0, {}, FrameSubmissionGraph::Queue::Graphics);
                        grade(output, grade_data);
                        rhi_commands::endPass(m_vk.cmd_end_render_pass, recording_command);
                        pass_error.clear();
                        return true;
                    });
                FrameImageGraph::Resource next{};
                if (!display_graph_ready ||
                    !display_graph.write_render_pass(pass, image, ImageUse::ColorAttachment, display_final_use, next, display_error, ImageUse::TransferSource))
                    return false;
                image = next;
                return true;
            };

            if (display_graph_ready && presentation_capture)
                display_graph_ready =
                    add_capture("presentation distortion capture", presentation_capture, presentation_capture_data, composite_image, scene_output) &&
                    add_grade("presentation distortion overlay", presentation_distortion, presentation_distortion_data, m_composite_framebuffers[image_index],
                        scene_output);
            if (display_graph_ready && display_capture && separate_frame_generation_ui)
                display_graph_ready = add_capture("frame-generation UI display capture", display_capture, display_capture_data,
                                          m_frame_generation_ui_images[image_index], ui_output) &&
                    add_grade("frame-generation UI display grade", display_grade, display_grade_data, m_frame_generation_ui_framebuffers[image_index], ui_output);
            if (display_graph_ready && display_capture)
                display_graph_ready = add_capture("scene display capture", display_capture, display_capture_data, composite_image, scene_output) &&
                    add_grade("scene display grade", display_grade, display_grade_data, m_composite_framebuffers[image_index], scene_output);
            if (display_graph_ready && m_frame_interpolation_swapchain && m_frame_generation_ui_register)
            {
                constexpr VkImageUsageFlags ui_usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
                const VkImage ui_image = separate_frame_generation_ui ? m_frame_generation_ui_images[image_index] : VK_NULL_HANDLE;
                const auto register_ui = display_graph.add_checked_command_pass("frame-generation UI registration", FrameSubmissionGraph::Queue::Graphics,
                    [&, ui_image](VkCommandBuffer, xr_string& pass_error)
                    {
                        const bool registered = m_frame_generation_ui_register(ui_image, ui_image ? m_composite_format : VK_FORMAT_UNDEFINED,
                            ui_image ? m_presentation_extent : VkExtent2D{}, ui_image ? ui_usage : 0, m_frame_generation_ui_data, pass_error);
                        if (!registered && pass_error.empty())
                            pass_error = "frame-generation UI registration failed";
                        return registered;
                    });
                if (separate_frame_generation_ui)
                    display_graph_ready = display_graph.read(register_ui, ui_output, ImageUse::TransferSource, display_error);
            }
            if (display_graph_ready)
                display_graph_ready = display_graph.execute(command, display_states, { m_vk.cmd_pipeline_barrier }, display_error, m_graphics_queue_flags,
                    record_async_compute, FrameSubmissionGraph::Queue::Graphics);
            if (!display_graph_ready)
            {
                error = "Vulkan presentation capture graph recording failed";
                if (!display_error.empty())
                    error += ": " + display_error;
                return false;
            }
            if (!separate_frame_generation_ui)
                submitted_states = std::move(display_states);
        }
    }
    if (independent_composite)
    {
        if (!m_display_output_recorder || !m_display_output_pass || image_index >= m_display_output_framebuffers.size())
        {
            error = "independent presentation requires a display encoding recorder";
            return false;
        }
        FrameImageGraph output_graph(FrameSubmissionGraph::Queue::Graphics);
        const VkImageSubresourceRange range{ VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        FrameImageGraph::Resource linear, swapchain, encoded;
        if (!output_graph.import_image(composite_image, range, linear, error, FrameSubmissionGraph::Queue::Graphics, 0, VK_SHARING_MODE_EXCLUSIVE, {},
                composite_final_use) ||
            !output_graph.import_image(m_images[image_index], range, swapchain, error, FrameSubmissionGraph::Queue::Graphics, 0, VK_SHARING_MODE_EXCLUSIVE, {},
                ImageUse::Undefined))
            return false;
        // The intermediate SDR image has exactly the format expected by
        // screenshots. Read it before switching to shader sampling.
        if (m_offscreen_sdr && readback)
        {
            const auto capture = output_graph.add_command_pass("SDR readback",
                [&](VkCommandBuffer cb)
                {
                    readback(cb, composite_image, m_presentation_extent, readback_data);
                });
            if (!output_graph.read(capture, linear, ImageUse::TransferSource, error))
                return false;
        }
        const auto output = output_graph.add_command_pass("display encoding",
            [&](VkCommandBuffer cb)
            {
                VkRenderPassBeginInfo begin{ VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO };
                begin.renderPass = m_display_output_pass;
                begin.framebuffer = m_display_output_framebuffers[image_index];
                begin.renderArea.extent = m_presentation_extent;
                rhi_commands::beginPass(m_vk.cmd_begin_render_pass, cb, &begin, VK_SUBPASS_CONTENTS_INLINE, 1, &m_vk.targets);
                const auto recording = make_frame_recording_context(callback_context, cb, begin.renderPass, begin.framebuffer, m_presentation_extent, 0, {},
                    FrameSubmissionGraph::Queue::Graphics);
                m_display_output_recorder(recording, m_display_output_data);
                rhi_commands::endPass(m_vk.cmd_end_render_pass, cb);
            });
        if (!output_graph.read(output, linear, ImageUse::Sampled, error) ||
            !output_graph.write_render_pass(output, swapchain, ImageUse::ColorAttachment, ImageUse::Present, encoded, error, ImageUse::Undefined) ||
            !output_graph.execute(command, submitted_states, { m_vk.cmd_pipeline_barrier }, error, m_graphics_queue_flags, record_async_compute,
                FrameSubmissionGraph::Queue::Graphics))
            return false;
    }
    else if (m_allow_readback)
    {
        if (readback)
        {
            FrameImageGraph readback_graph(FrameSubmissionGraph::Queue::Graphics);
            FrameImageGraph::Resource readback_source{};
            const VkImageSubresourceRange range{ VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
            xr_string readback_error;
            ImageStateTracker readback_states = submitted_states;
            if (!readback_graph.import_image(m_images[image_index], range, readback_source, readback_error, FrameSubmissionGraph::Queue::Graphics, 0,
                    VK_SHARING_MODE_EXCLUSIVE, {}, ImageUse::TransferSource))
                return false;
            const auto readback_pass = readback_graph.add_checked_command_pass("frame readback", FrameSubmissionGraph::Queue::Graphics,
                [&](VkCommandBuffer recording_command, xr_string& pass_error)
                {
                    readback(recording_command, m_images[image_index], m_presentation_extent, readback_data);
                    pass_error.clear();
                    return true;
                });
            if (!readback_graph.read(readback_pass, readback_source, ImageUse::TransferSource, readback_error) ||
                !readback_graph.execute(command, readback_states, { m_vk.cmd_pipeline_barrier }, readback_error, m_graphics_queue_flags, record_async_compute,
                    FrameSubmissionGraph::Queue::Graphics))
            {
                error = "Vulkan frame readback graph recording failed";
                if (!readback_error.empty())
                    error += ": " + readback_error;
                return false;
            }
            submitted_states = std::move(readback_states);
        }
        FrameImageGraph presentation_graph(FrameSubmissionGraph::Queue::Graphics);
        ImageStateTracker presentation_states = submitted_states;
        FrameImageGraph::Resource presentation_image{};
        xr_string presentation_error;
        const VkImageSubresourceRange presentation_range{ VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        const ImageUse presentation_initial_use = readback ? ImageUse::TransferSource : ImageUse::ColorAttachmentWriteTransferSource;
        bool presentation_ready = readback ||
            presentation_states.set_render_pass_final_state(m_images[image_index], presentation_range, presentation_initial_use, presentation_error);
        presentation_ready = presentation_ready &&
            presentation_graph.import_image(m_images[image_index], presentation_range, presentation_image, presentation_error,
                FrameSubmissionGraph::Queue::Graphics, 0, VK_SHARING_MODE_EXCLUSIVE, {}, presentation_initial_use);
        const auto handoff_pass = presentation_graph.add_checked_command_pass("swapchain presentation handoff", FrameSubmissionGraph::Queue::Graphics,
            [](VkCommandBuffer, xr_string& pass_error)
            {
                pass_error.clear();
                return true;
            });
        presentation_ready = presentation_ready &&
            presentation_graph
                .read(handoff_pass, presentation_image, m_frame_interpolation_swapchain ? ImageUse::Sampled : ImageUse::Present, presentation_error);
        if (presentation_ready)
            presentation_ready = presentation_graph.execute(command, presentation_states, { m_vk.cmd_pipeline_barrier }, presentation_error,
                m_graphics_queue_flags, record_async_compute, FrameSubmissionGraph::Queue::Graphics);
        if (!presentation_ready)
        {
            error = "Vulkan presentation handoff graph recording failed";
            if (!presentation_error.empty())
                error += ": " + presentation_error;
            return false;
        }
        submitted_states = std::move(presentation_states);
    }
    if (validate_recording && !validate_recording(validation_data, error))
    {
        if (error.empty())
            error = "Vulkan frame command recording failed";
        return false;
    }
    if (m_timestamp_pool)
        m_vk.cmd_write_timestamp(command, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, m_timestamp_pool, first_query + TIMESTAMP_COUNT - 1);
    crash_stage("vulkan frame: end command buffer");
    finish_record_phase(m_cpu_timing.recording.display_ms);
    if (m_nvrhi_device)
    {
        try
        {
            submission_guard.command_list->close();
            submission_guard.command_list_open = false;
        }
        catch (const std::exception& exception)
        {
            error = xr_string("NVRHI could not close the frame command list: ") + exception.what();
            return false;
        }
    }
    else
    {
        const VkResult end_result = m_vk.end_command_buffer(command);
        if (end_result != VK_SUCCESS)
        {
            m_device_lost = end_result == VK_ERROR_DEVICE_LOST;
            error = "vkEndCommandBuffer failed";
            return false;
        }
    }
    const auto record_end = Clock::now();
    m_cpu_timing.record_ms = std::chrono::duration<double, std::milli>(record_end - record_begin).count();
    if (time_recording_phases)
        m_cpu_timing.recording.close_ms = std::chrono::duration<double, std::milli>(record_end - record_phase_begin).count();
    if (!prepare_resources())
        return false;
    const VkResult reset_fence = uses_completion_timeline() ? VK_SUCCESS : m_vk.reset_fences(m_device, 1, &frame_fence);
    if (reset_fence != VK_SUCCESS)
    {
        m_device_lost = reset_fence == VK_ERROR_DEVICE_LOST;
        m_submission_failed = true;
        error = "could not reset Vulkan frame fence";
        return false;
    }

    crash_stage("vulkan frame: queue submit");
    const auto submit_begin = Clock::now();
    VkResult submit_result = VK_SUCCESS;
    if (m_nvrhi_device)
    {
        try
        {
            if (!acquire_wait_queued)
            {
                m_nvrhi_device->queueWaitForSemaphore(nvrhi::CommandQueue::Graphics, m_image_available[m_current_frame], 0);
                acquire_wait_queued = true;
            }
            m_nvrhi_device->queueSignalSemaphore(nvrhi::CommandQueue::Graphics, m_render_finished[image_index], 0);
            nvrhi::ICommandList* command_list = m_nvrhi_command_lists[m_current_frame][m_nvrhi_graphics_list_index].Get();
            uint64_t graphics_submission = 0;
            if (split_async_frame)
            {
                if (final_graphics_pass == FrameSubmissionGraph::INVALID_PASS)
                {
                    error = "Vulkan frame submission graph has no final graphics pass";
                    return false;
                }
                if (!async_submissions.submit(
                        final_graphics_pass,
                        [this, command_list](FrameSubmissionGraph::Queue queue)
                        {
                            return submit_nvrhi_command_list(*m_nvrhi_device.Get(), command_list, queue);
                        },
                        queue_wait, error))
                {
                    m_device_lost = true;
                    return false;
                }
                // The final graphics pass can follow asynchronous postprocess
                // work and consume resources after the scene continuation.
                // Next frame's compute must wait for that last submission.
                graphics_submission = async_submissions.submission(final_graphics_pass);
            }
            else
                graphics_submission = m_nvrhi_device->executeCommandList(command_list);
            if (!graphics_submission)
            {
                error = "NVRHI graphics frame submission failed";
                return false;
            }
            m_last_graphics_submission = graphics_submission;
        }
        catch (const std::exception& exception)
        {
            m_device_lost = true;
            error = xr_string("NVRHI frame submission failed: ") + exception.what();
            return false;
        }

        if (uses_completion_timeline())
            m_frame_completion_values[m_current_frame] = m_last_graphics_submission;
        else
        {
            // Attach the fence after NVRHI's work when there is no host timeline wait.
            VkSubmitInfo fence_submit{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
            submit_result = m_vk.queue_submit(m_queue, 1, &fence_submit, frame_fence);
        }
    }
    else
    {
        VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        VkSubmitInfo submit{};
        submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submit.waitSemaphoreCount = 1;
        submit.pWaitSemaphores = &m_image_available[m_current_frame];
        submit.pWaitDstStageMask = &wait_stage;
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &command;
        submit.signalSemaphoreCount = 1;
        submit.pSignalSemaphores = &m_render_finished[image_index];
        submit_result = m_vk.queue_submit(m_queue, 1, &submit, frame_fence);
    }
    m_cpu_timing.submit_ms = milliseconds(submit_begin);
    if (submit_result != VK_SUCCESS)
    {
        m_device_lost = submit_result == VK_ERROR_DEVICE_LOST;
        m_submission_failed = true;
        error = "vkQueueSubmit failed";
        return false;
    }
    submission_guard.submitted = true;
    ++m_submission_serial;
    if (m_postprocess)
        m_post_image_states = std::move(submitted_states);
    if (m_postprocess)
        m_frame_image_pool.tick();
    m_image_completion_slots[image_index] = m_current_frame;
    m_completion_images[m_current_frame] = image_index;
    m_completion_pending[m_current_frame] = m_frame_completed != nullptr || m_observer_completed != nullptr;
    if (m_frame_submitted)
        m_frame_submitted(m_current_frame, image_index, m_frame_observer_data);
    if (m_timestamp_pool)
    {
        m_timestamp_submitted[m_current_frame] = true;
        m_gpu_pass_sample_submitted[m_current_frame] = gpu_pass_sample;
        m_gpu_compute_pass_submitted[m_current_frame] = compute_pass_samples;
    }

    VkPresentInfoKHR present{};
    present.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
    present.waitSemaphoreCount = 1;
    present.pWaitSemaphores = &m_render_finished[image_index];
    present.swapchainCount = 1;
    present.pSwapchains = &m_swapchain;
    present.pImageIndices = &image_index;
    crash_stage("vulkan frame: queue present");
    const auto present_begin = Clock::now();
    const VkResult result = m_vk.queue_present(m_queue, &present);
    m_cpu_timing.present_ms = milliseconds(present_begin);
    crash_stage("vulkan frame: presented");
    m_current_frame = (m_current_frame + 1) % FRAMES_IN_FLIGHT;
    if (mark_surface_lost(result, m_surface_lost, status))
    {
        error.clear();
        return true;
    }
    if (result != VK_SUCCESS && result != VK_SUBOPTIMAL_KHR && result != VK_ERROR_OUT_OF_DATE_KHR)
    {
        m_device_lost = result == VK_ERROR_DEVICE_LOST;
        error = "vkQueuePresentKHR failed";
        return false;
    }
    // Android may report SUBOPTIMAL every frame when the supported identity
    // transform differs from the display's natural rotation. Presentation is
    // valid; rebuilding the same swapchain cannot resolve that condition.
    if (result == VK_ERROR_OUT_OF_DATE_KHR)
        status = FrameStatus::RecreateRequired;
    error.clear();
    return true;
}

void FrameContext::destroy()
{
    if (m_device && m_vk.device_wait_idle)
    {
        const VkResult result = m_vk.device_wait_idle(m_device);
        m_device_lost = result == VK_ERROR_DEVICE_LOST;
        if (result == VK_SUCCESS && m_nvrhi_device)
        {
            try
            {
                m_nvrhi_device->runGarbageCollection();
            }
            catch (...)
            {}
        }
    }
    m_nvrhi_command_lists = {};
    m_nvrhi_compute_command_lists = {};
    m_nvrhi_frame_graph_command_lists = {};
    m_async_compute_available = m_async_compute_enabled = false;
    m_async_copy_available = m_async_copy_enabled = false;
    m_last_graphics_submission = 0;
    m_nvrhi_graphics_list_index = 0;
    if (m_device)
    {
        destroy_swapchain_resources();
        m_frame_image_pool.reset();
        if (m_timestamp_pool)
            m_vk.destroy_query_pool(m_device, m_timestamp_pool, nullptr);
        if (m_command_pool)
            m_vk.destroy_command_pool(m_device, m_command_pool, nullptr);
        for (auto& pools : m_opaque_pools)
            pools.destroy();
        m_gbuffer_queries.destroy();
    }
    m_device = VK_NULL_HANDLE;
    m_command_cache.reset();
    m_nvrhi_device = nullptr;
    m_queue = VK_NULL_HANDLE;
    m_queue_family = UINT32_MAX;
    m_compute_queue_family = VK_QUEUE_FAMILY_IGNORED;
    m_copy_queue_family = VK_QUEUE_FAMILY_IGNORED;
    m_frame_image_sharing = {};
    m_vk = {};
    m_native_vk = {};
    m_swapchain_context = {};
    m_swapchain_create = nullptr;
    m_scene_extent_resolver = nullptr;
    m_vsync_preference = nullptr;
    m_swapchain_destroyed = nullptr;
    m_swapchain_data = nullptr;
    m_frame_generation_ui_active = nullptr;
    m_frame_generation_ui_register = nullptr;
    m_frame_generation_ui_data = nullptr;
    m_frame_interpolation_swapchain = false;
    m_swapchain = VK_NULL_HANDLE;
    m_render_pass = VK_NULL_HANDLE;
    m_command_pool = VK_NULL_HANDLE;
    m_timestamp_pool = VK_NULL_HANDLE;
    m_timestamp_period_ns = 0.f;
    m_timestamp_valid_bits = 0;
    m_timestamp_submitted = {};
    m_gpu_pass_sample_submitted = {};
    m_gpu_compute_pass_submitted = {};
    m_sample_gpu_passes_frame.reset();
    m_sample_pass_begin_probe = PassBeginProbeMode::Off;
    m_last_gpu_pass_timings = {};
    m_last_gpu_timing.reset();
    m_sampled_gpu_timing_frame.reset();
    m_last_gpu_ms.reset();
    m_extent = {};
    m_presentation_extent = {};
    m_requested_scene_extent = {};
    m_scene_scale_reference = {};
    m_scene_samples = VK_SAMPLE_COUNT_1_BIT;
    m_format = VK_FORMAT_UNDEFINED;
    m_scene_format = VK_FORMAT_UNDEFINED;
    m_composite_format = VK_FORMAT_UNDEFINED;
    m_linear_scene = false;
    m_color_space = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    m_hdr10_surface_available = false;
    m_hdr10_requested = false;
    m_depth_format = VK_FORMAT_UNDEFINED;
    m_memory_properties = {};
    m_allow_readback = false;
    m_offscreen_sdr = false;
    m_preserve_prepass_depth = false;
    m_postprocess = false;
    m_scene_average_fallback = true;
    m_frame_exposure = true;
    m_frame_bloom = true;
    m_scene_color_sampled = false;
    m_submission_failed = false;
    m_scene_depth_attached = false;
    m_scene_depth_images.clear();
    m_images.clear();
    m_image_views.clear();
    m_scene_images.clear();
    m_scene_views.clear();
    m_multisampled_scene_images.clear();
    m_multisampled_scene_views.clear();
    m_depth_images.clear();
    m_depth_memories.clear();
    m_depth_views.clear();
    m_framebuffers.clear();
    m_lighting_color_framebuffers.clear();
    m_post_images.clear();
    m_post_depth_images.clear();
    m_post_motion_images.clear();
    m_post_image_states = {};
    m_bloom_mip_levels = 1;
    m_bloom_extent = {};
    m_bloom_format = VK_FORMAT_UNDEFINED;
    m_post_views.clear();
    m_post_base_views.clear();
    m_bloom_images.clear();
    m_bloom_views.clear();
    m_bloom_target_views.clear();
    m_bloom_framebuffers.clear();
    m_bloom_level_views.clear();
    m_bloom_upsample_framebuffers.clear();
    m_composite_framebuffers.clear();
    m_display_output_framebuffers.clear();
    m_display_output_pass = VK_NULL_HANDLE;
    m_display_output_recorder = nullptr;
    m_display_output_data = nullptr;
    m_composite_images.clear();
    m_composite_views.clear();
    m_frame_generation_ui_images.clear();
    m_frame_generation_ui_views.clear();
    m_frame_generation_ui_framebuffers.clear();
    m_composite_pass = VK_NULL_HANDLE;
    m_bloom_pass = VK_NULL_HANDLE;
    m_bloom_upsample_pass = VK_NULL_HANDLE;
    m_presentation_pass = VK_NULL_HANDLE;
    m_ui_clear_pass = VK_NULL_HANDLE;
    m_commands.clear();
    m_render_finished.clear();
    m_image_available = {};
    m_frame_fences = {};
    m_completion_timeline = VK_NULL_HANDLE;
    m_frame_completion_values = {};
    m_completion_pending = {};
    m_completion_images = {};
    m_frame_completed = nullptr;
    m_frame_completed_data = nullptr;
    m_frame_submitted = nullptr;
    m_prepare_resources = nullptr;
    m_observer_completed = nullptr;
    m_frame_observer_data = nullptr;
    m_image_completion_slots.clear();
    m_current_frame = 0;
    m_surface_lost = false;
}

void FrameContext::destroy_swapchain_resources()
{
    if (!m_device)
        return;
    if (m_frame_interpolation_swapchain && m_frame_generation_ui_register && !m_frame_generation_ui_images.empty())
    {
        // Clear the SDK's UI image reference before returning the images to the pool.
        xr_string error;
        (void)m_frame_generation_ui_register(VK_NULL_HANDLE, VK_FORMAT_UNDEFINED, {}, 0, m_frame_generation_ui_data, error);
    }
    // The interpolation backend may still be presenting on its own queues.
    if (m_frame_interpolation_swapchain && m_swapchain_destroyed)
        m_swapchain_destroyed(m_swapchain_data);
    m_completion_pending = {};
    m_completion_images = {};
    for (VkFramebuffer framebuffer : m_framebuffers)
        if (framebuffer)
            m_vk.targets.destroyFramebuffer(m_vk.destroy_framebuffer, m_device, framebuffer);
    for (VkFramebuffer framebuffer : m_lighting_color_framebuffers)
        if (framebuffer)
            m_vk.targets.destroyFramebuffer(m_vk.destroy_framebuffer, m_device, framebuffer);
    for (VkFramebuffer framebuffer : m_composite_framebuffers)
        if (framebuffer)
            m_vk.targets.destroyFramebuffer(m_vk.destroy_framebuffer, m_device, framebuffer);
    for (VkFramebuffer framebuffer : m_display_output_framebuffers)
        if (framebuffer)
            m_vk.targets.destroyFramebuffer(m_vk.destroy_framebuffer, m_device, framebuffer);
    if (m_display_output_pass)
        m_vk.targets.destroy(m_vk.destroy_render_pass, m_device, m_display_output_pass);
    m_display_output_framebuffers.clear();
    m_display_output_pass = VK_NULL_HANDLE;
    for (VkImageView view : m_composite_views)
        if (view)
            m_vk.destroy_image_view(m_device, view, nullptr);
    for (VkImage image : m_composite_images)
        if (image)
            m_frame_image_pool.release(image);
    for (VkFramebuffer framebuffer : m_frame_generation_ui_framebuffers)
        if (framebuffer)
            m_vk.targets.destroyFramebuffer(m_vk.destroy_framebuffer, m_device, framebuffer);
    destroy_spatial_fxaa_targets();
    for (VkFramebuffer framebuffer : m_bloom_framebuffers)
        if (framebuffer)
            m_vk.targets.destroyFramebuffer(m_vk.destroy_framebuffer, m_device, framebuffer);
    for (const auto& image_framebuffers : m_bloom_upsample_framebuffers)
        for (VkFramebuffer framebuffer : image_framebuffers)
            if (framebuffer)
                m_vk.targets.destroyFramebuffer(m_vk.destroy_framebuffer, m_device, framebuffer);
    for (VkImageView view : m_scene_views)
        if (view)
            m_vk.destroy_image_view(m_device, view, nullptr);
    for (VkImageView view : m_frame_generation_ui_views)
        if (view)
            m_vk.destroy_image_view(m_device, view, nullptr);
    for (VkImage image : m_frame_generation_ui_images)
        if (image)
            m_frame_image_pool.release(image);
    for (VkImage image : m_scene_images)
        if (image)
            m_frame_image_pool.release(image);
    for (VkImageView view : m_multisampled_scene_views)
        if (view)
            m_vk.destroy_image_view(m_device, view, nullptr);
    for (VkImage image : m_multisampled_scene_images)
        if (image)
            m_frame_image_pool.release(image);
    for (VkImageView view : m_post_views)
        if (view)
            m_vk.destroy_image_view(m_device, view, nullptr);
    for (VkImageView view : m_post_base_views)
        if (view)
            m_vk.destroy_image_view(m_device, view, nullptr);
    for (VkImage image : m_post_images)
        if (image)
            m_frame_image_pool.release(image);
    for (VkImageView view : m_bloom_target_views)
        if (view)
            m_vk.destroy_image_view(m_device, view, nullptr);
    for (VkImageView view : m_bloom_views)
        if (view)
            m_vk.destroy_image_view(m_device, view, nullptr);
    for (const auto& image_views : m_bloom_level_views)
        for (VkImageView view : image_views)
            if (view)
                m_vk.destroy_image_view(m_device, view, nullptr);
    for (VkImage image : m_bloom_images)
        if (image)
            m_frame_image_pool.release(image);
    if (m_bloom_pass)
        m_vk.targets.destroy(m_vk.destroy_render_pass, m_device, m_bloom_pass);
    if (m_bloom_upsample_pass)
        m_vk.targets.destroy(m_vk.destroy_render_pass, m_device, m_bloom_upsample_pass);
    if (m_composite_pass)
        m_vk.targets.destroy(m_vk.destroy_render_pass, m_device, m_composite_pass);
    if (m_presentation_pass)
        m_vk.targets.destroy(m_vk.destroy_render_pass, m_device, m_presentation_pass);
    if (m_ui_clear_pass)
        m_vk.targets.destroy(m_vk.destroy_render_pass, m_device, m_ui_clear_pass);
    if (m_distortion_pass)
        m_vk.targets.destroy(m_vk.destroy_render_pass, m_device, m_distortion_pass);
    if (m_overlay_pass)
        m_vk.targets.destroy(m_vk.destroy_render_pass, m_device, m_overlay_pass);
    if (m_lighting_color_clear_pass)
        m_vk.targets.destroy(m_vk.destroy_render_pass, m_device, m_lighting_color_clear_pass);
    if (m_lighting_load_pass)
        m_vk.targets.destroy(m_vk.destroy_render_pass, m_device, m_lighting_load_pass);
    if (m_lighting_color_pass)
        m_vk.targets.destroy(m_vk.destroy_render_pass, m_device, m_lighting_color_pass);
    for (VkImageView view : m_image_views)
        if (view)
            m_vk.destroy_image_view(m_device, view, nullptr);
    for (VkImageView view : m_depth_views)
        if (view)
            m_vk.destroy_image_view(m_device, view, nullptr);
    for (VkImage image : m_depth_images)
        if (image)
        {
            if (m_postprocess)
                m_frame_image_pool.release(image);
            else
                m_vk.destroy_image(m_device, image, nullptr);
        }
    for (VkDeviceMemory memory : m_depth_memories)
        if (memory)
            m_vk.free_memory(m_device, memory, nullptr);
    if (m_render_pass)
        m_vk.targets.destroy(m_vk.destroy_render_pass, m_device, m_render_pass);
    for (VkSemaphore semaphore : m_render_finished)
        if (semaphore)
            m_vk.destroy_semaphore(m_device, semaphore, nullptr);
    for (VkSemaphore semaphore : m_image_available)
        if (semaphore)
            m_vk.destroy_semaphore(m_device, semaphore, nullptr);
    for (VkFence fence : m_frame_fences)
        if (fence)
            m_vk.destroy_fence(m_device, fence, nullptr);
    if (m_swapchain)
        m_vk.destroy_swapchain(m_device, m_swapchain, nullptr);
    m_swapchain = VK_NULL_HANDLE;
    m_frame_interpolation_swapchain = false;
    m_vk = m_native_vk;
    m_render_pass = VK_NULL_HANDLE;
    m_overlay_pass = VK_NULL_HANDLE;
    m_lighting_color_pass = VK_NULL_HANDLE;
    m_lighting_load_pass = VK_NULL_HANDLE;
    m_lighting_color_clear_pass = VK_NULL_HANDLE;
    m_distortion_pass = VK_NULL_HANDLE;
    m_composite_pass = VK_NULL_HANDLE;
    m_ui_clear_pass = VK_NULL_HANDLE;
    m_bloom_pass = VK_NULL_HANDLE;
    m_bloom_upsample_pass = VK_NULL_HANDLE;
    m_presentation_pass = VK_NULL_HANDLE;
    m_frame_generation_ui_images.clear();
    m_frame_generation_ui_views.clear();
    m_frame_generation_ui_framebuffers.clear();
    m_extent = {};
    m_presentation_extent = {};
    m_present_mode = VK_PRESENT_MODE_FIFO_KHR;
    m_bloom_extent = {};
    m_bloom_mip_levels = 1;
    m_bloom_format = VK_FORMAT_UNDEFINED;
    m_images.clear();
    m_image_views.clear();
    m_scene_images.clear();
    m_scene_views.clear();
    m_scene_color_sampled = false;
    m_multisampled_scene_images.clear();
    m_multisampled_scene_views.clear();
    m_depth_images.clear();
    m_depth_memories.clear();
    m_depth_views.clear();
    m_framebuffers.clear();
    m_lighting_color_framebuffers.clear();
    m_post_images.clear();
    m_post_depth_images.clear();
    m_post_motion_images.clear();
    m_post_image_states = {};
    m_exposure_image = VK_NULL_HANDLE;
    m_exposure_recorder = nullptr;
    m_exposure_history_valid = nullptr;
    m_exposure_data = nullptr;
    m_temporal_images = {};
    m_temporal_extent = {};
    m_temporal_motion_images.clear();
    m_temporal_recorder = nullptr;
    m_temporal_active = nullptr;
    m_temporal_output_slot = nullptr;
    m_temporal_data = nullptr;
    m_reactive_mask = {};
    m_composition_mask = {};
    m_fsr3_output_images.clear();
    m_fsr3_motion_images.clear();
    m_fsr3_recorder = nullptr;
    m_fsr3_active = nullptr;
    m_fsr3_data = nullptr;
    m_post_views.clear();
    m_post_base_views.clear();
    m_bloom_images.clear();
    m_bloom_views.clear();
    m_bloom_target_views.clear();
    m_bloom_framebuffers.clear();
    m_bloom_level_views.clear();
    m_bloom_upsample_framebuffers.clear();
    m_composite_framebuffers.clear();
    m_composite_images.clear();
    m_composite_views.clear();
    m_scene_depth_attached = false;
    m_scene_depth_images.clear();
    m_render_finished.clear();
    m_image_available = {};
    m_frame_fences = {};
    m_completion_timeline = VK_NULL_HANDLE;
    m_frame_completion_values = {};
    m_image_completion_slots.clear();
}
} // namespace xray::render::vulkan
