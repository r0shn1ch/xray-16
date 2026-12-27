#include "xrCore/stdafx.h"
#include "Fsr3Upscaler.h"
#include "NvrhiCommands.h"
#include "xrCommon/xr_to_string.h"
#include "xrCore/log.h"

#include <host/backends/vk/ffxm_vk.h>
#include <host/ffxm_fsr3upscaler.h>

#include <algorithm>
#include <cstring>

namespace xray::render::vulkan
{
namespace
{
arm::FfxmFsr3UpscalerQualityMode quality_mode(VkExtent2D render, VkExtent2D display)
{
    const float ratio = static_cast<float>(display.width) / render.width;
    if (ratio < 1.25f)
        return arm::FFXM_FSR3UPSCALER_QUALITY_MODE_NATIVEAA;
    if (ratio < 1.6f)
        return arm::FFXM_FSR3UPSCALER_QUALITY_MODE_QUALITY;
    if (ratio < 1.85f)
        return arm::FFXM_FSR3UPSCALER_QUALITY_MODE_BALANCED;
    if (ratio < 2.5f)
        return arm::FFXM_FSR3UPSCALER_QUALITY_MODE_PERFORMANCE;
    return arm::FFXM_FSR3UPSCALER_QUALITY_MODE_ULTRA_PERFORMANCE;
}

arm::FfxmResource texture(VkImage image, VkExtent2D extent, arm::FfxmSurfaceFormat format,
    arm::FfxmResourceUsage usage = arm::FFXM_RESOURCE_USAGE_READ_ONLY)
{
    arm::FfxmResourceDescription desc{};
    desc.type = arm::FFXM_RESOURCE_TYPE_TEXTURE2D;
    desc.format = format;
    desc.width = extent.width;
    desc.height = extent.height;
    desc.depth = desc.mipCount = 1;
    desc.usage = usage;
    return arm::ffxmGetResourceVK(image, desc, nullptr,
        usage == arm::FFXM_RESOURCE_USAGE_UAV ? arm::FFXM_RESOURCE_STATE_UNORDERED_ACCESS : arm::FFXM_RESOURCE_STATE_COMPUTE_READ);
}
}

struct Fsr3Upscaler::BetterContext
{
    xr_vector<uint8_t> scratch;
    arm::FfxmFsr3UpscalerContext context{};
    FrameImagePool* pool{};
    std::array<VkImage, 3> images{};
    std::array<arm::FfxmResourceDescription, 3> descriptions{};
    bool initialized{};
    bool first{ true };

    ~BetterContext()
    {
        if (initialized)
            arm::ffxmFsr3UpscalerContextDestroy(&context);
        for (auto image : images)
            if (image)
                pool->release(image);
    }

    arm::FfxmResource shared(size_t index) const
    {
        auto desc = descriptions[index];
        desc.flags = first ? arm::FFXM_RESOURCE_FLAGS_UNDEFINED : arm::FFXM_RESOURCE_FLAGS_NONE;
        return arm::ffxmGetResourceVK(images[index], desc, nullptr, arm::FFXM_RESOURCE_STATE_UNORDERED_ACCESS);
    }
};

bool Fsr3Upscaler::initialize_better(PFN_vkGetPhysicalDeviceFeatures2 get_features, xr_string& error)
{
    using namespace arm;
    VkPhysicalDeviceShaderFloat16Int8Features half{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES };
    VkPhysicalDeviceFeatures2 features{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 };
    features.pNext = &half;
    get_features(m_physical, &features);
    if (!half.shaderFloat16 || !features.features.shaderInt16 || !features.features.shaderStorageImageExtendedFormats ||
        !features.features.shaderStorageImageWriteWithoutFormat || m_depth_format != VK_FORMAT_D32_SFLOAT ||
        (m_scene_format != VK_FORMAT_R16G16B16A16_SFLOAT && m_scene_format != VK_FORMAT_R8G8B8A8_UNORM) ||
        (m_motion_format != VK_FORMAT_R16G16_SFLOAT && m_motion_format != VK_FORMAT_R16G16B16A16_SFLOAT))
        return false;

    auto state = xr_make_shared<BetterContext>();
    state->pool = m_image_pool;
    constexpr size_t count = FFXM_FSR3UPSCALER_CONTEXT_COUNT;
    state->scratch.resize(ffxmGetScratchMemorySizeVK(m_physical, count));
    arm::VkDeviceContext device{ m_device, m_physical, m_get };
    FfxmFsr3UpscalerContextDescription desc{};
    if (state->scratch.empty() ||
        ffxmGetInterfaceVK(&desc.backendInterface, ffxmGetDeviceVK(&device), state->scratch.data(), state->scratch.size(), count) != FFXM_OK)
    {
        error = "Better FSR3 Vulkan backend initialization failed";
        return false;
    }
    desc.flags = FFXM_FSR3UPSCALER_ENABLE_AUTO_EXPOSURE | FFXM_FSR3UPSCALER_ENABLE_MOTION_VECTORS_JITTER_CANCELLATION |
        FFXM_FSR3UPSCALER_ENABLE_SPD_QUADS;
    if (m_scene_format == VK_FORMAT_R16G16B16A16_SFLOAT)
        desc.flags |= FFXM_FSR3UPSCALER_ENABLE_HIGH_DYNAMIC_RANGE;
    desc.maxRenderSize = { m_render_extent.width, m_render_extent.height };
    desc.maxUpscaleSize = { m_display_extent.width, m_display_extent.height };
    desc.qualityMode = quality_mode(m_render_extent, m_display_extent);
    const auto result = ffxmFsr3UpscalerContextCreate(&state->context, &desc);
    if (result != FFXM_OK)
    {
        error = "Better FSR3 context creation failed with code " + xr_to_string(static_cast<int>(result));
        return false;
    }
    state->initialized = true;
    FfxmFsr3UpscalerSharedResourceDescriptions shared{};
    if (ffxmFsr3UpscalerGetSharedResourceDescriptions(&state->context, &shared) != FFXM_OK)
    {
        error = "Better FSR3 shared resource descriptions unavailable";
        return false;
    }
    state->descriptions = { shared.dilatedDepth.resourceDescription, shared.dilatedMotionVectors.resourceDescription,
        shared.reconstructedPrevNearestDepth.resourceDescription };
    constexpr VkFormat formats[]{ VK_FORMAT_R32_SFLOAT, VK_FORMAT_R16G16_SFLOAT, VK_FORMAT_R32_UINT };
    for (size_t i = 0; i < state->images.size(); ++i)
    {
        VkImageCreateInfo image{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
        image.imageType = VK_IMAGE_TYPE_2D;
        image.format = formats[i];
        image.extent = { state->descriptions[i].width, state->descriptions[i].height, 1 };
        image.mipLevels = image.arrayLayers = 1;
        image.samples = VK_SAMPLE_COUNT_1_BIT;
        image.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        m_sharing.apply(image);
        if (!m_image_pool->acquire(image, state->images[i], error, ImageOwner::History))
            return false;
    }
    m_jitter_phase_count = std::max(1, ffxmFsr3UpscalerGetJitterPhaseCount(m_render_extent.width, m_display_extent.width));
    m_better = std::move(state);
    return true;
}

bool Fsr3Upscaler::jitter_better(uint32_t sample, float& x, float& y) const
{
    return arm::ffxmFsr3UpscalerGetJitterOffset(&x, &y, static_cast<int32_t>(sample % m_jitter_phase_count), m_jitter_phase_count) == arm::FFXM_OK;
}

bool Fsr3Upscaler::record_better(const FrameRecordingContext& frame, xr_string& error)
{
    using namespace arm;
    const auto index = frame.image_index;
    const auto format = m_scene_format == VK_FORMAT_R16G16B16A16_SFLOAT ? FFXM_SURFACE_FORMAT_R16G16B16A16_FLOAT : FFXM_SURFACE_FORMAT_R8G8B8A8_UNORM;
    FfxmFsr3UpscalerDispatchDescription dispatch{};
    dispatch.commandList = ffxmGetCommandListVK(frame.command_buffer);
    dispatch.color = texture(frame.fsr_scene_color ? frame.fsr_scene_color : m_color_images[index], m_render_extent, format);
    dispatch.depth = texture(m_depth_images[index], m_render_extent, FFXM_SURFACE_FORMAT_R32_FLOAT, FFXM_RESOURCE_USAGE_DEPTHTARGET);
    dispatch.motionVectors = texture(m_motion_images[index], m_render_extent,
        m_motion_format == VK_FORMAT_R16G16_SFLOAT ? FFXM_SURFACE_FORMAT_R16G16_FLOAT : FFXM_SURFACE_FORMAT_R16G16B16A16_FLOAT);
    if (frame.fsr_reactive)
        dispatch.reactive = texture(frame.fsr_reactive, m_render_extent, FFXM_SURFACE_FORMAT_R8_UNORM);
    if (frame.fsr_composition)
        dispatch.transparencyAndComposition = texture(frame.fsr_composition, m_render_extent, FFXM_SURFACE_FORMAT_R8_UNORM);
    dispatch.dilatedDepth = m_better->shared(0);
    dispatch.dilatedMotionVectors = m_better->shared(1);
    dispatch.reconstructedPrevNearestDepth = m_better->shared(2);
    dispatch.output = texture(m_output_images[index], m_display_extent, format, FFXM_RESOURCE_USAGE_UAV);
    dispatch.jitterOffset = { m_jitter[0], m_jitter[1] };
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
    rhi_commands::invalidate(frame.command_buffer);
    const auto result = ffxmFsr3UpscalerContextDispatch(&m_better->context, &dispatch);
    if (result != FFXM_OK)
    {
        error = "Better FSR3 dispatch failed with code " + xr_to_string(static_cast<int>(result));
        return false;
    }
    if (m_better->first && std::strstr(Core.Params, "-vk-profile-passes"))
        Msg("[renderer-vulkan] Better FSR3 dispatch %ux%u -> %ux%u", m_render_extent.width, m_render_extent.height, m_display_extent.width, m_display_extent.height);
    m_better->first = false;
    error.clear();
    return true;
}
} // namespace xray::render::vulkan
