#pragma once

#include <vulkan/vulkan.h>

namespace xray::render::vulkan
{
// Each mask has its own single-color pass. Neither independentBlend nor
// spare color attachments in the scene pass are required.
inline constexpr VkImageUsageFlags FSR_MASK_USAGE = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;

inline bool supports_fsr_masks(VkPhysicalDevice device, VkExtent2D extent, PFN_vkGetPhysicalDeviceFormatProperties get_format,
    PFN_vkGetPhysicalDeviceImageFormatProperties get_image)
{
    if (!device || !get_format || !get_image || !extent.width || !extent.height)
        return false;
    VkFormatProperties format{};
    get_format(device, VK_FORMAT_R8_UNORM, &format);
    constexpr VkFormatFeatureFlags required = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
        VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT |
        VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT |
        VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT;
    if ((format.optimalTilingFeatures & required) != required)
        return false;
    VkImageFormatProperties image{};
    return get_image(device, VK_FORMAT_R8_UNORM, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL, FSR_MASK_USAGE, 0, &image) == VK_SUCCESS &&
        (image.sampleCounts & VK_SAMPLE_COUNT_1_BIT) &&
        image.maxExtent.width >= extent.width &&
        image.maxExtent.height >= extent.height &&
        image.maxResourceSize >= VkDeviceSize(extent.width) * extent.height;
}
} // namespace xray::render::vulkan
