// Offscreen execution of the shipped fragment SPIR-V with 20 distinguishable
// sampled slots. Run with a software Vulkan ICD when no physical GPU exists.
#include "xrCommon/xr_vector.h"
#include <vulkan/vulkan.h>
#include "../src/Layers/xrRenderVK/DistortionShaders.h"
#include "../src/Layers/xrRenderVK/ParticleSprite.h"
#include "../src/Layers/xrRenderVK/LevelLights.h"
#include "../src/Layers/xrRenderVK/ModelPoseConstants.h"
#include "../src/Layers/xrRenderVK/GeometryDepth.h"
#include "../src/Layers/xrRenderVK/SceneShaders.h"
#include "../src/Layers/xrRenderVK/WeatherShaders.h"
#include "../src/Layers/xrRenderVK/SunShadowTargets.h"
#include "../src/Layers/xrRenderVK/WaterShaders.h"
#include "../src/Layers/xrRenderVK/WaterTargets.h"
#include "../src/Layers/xrRenderVK/RenderPolicy.h"
#include "../src/Layers/xrRenderVK/DeferredShaders.h"
#include "../src/Layers/xrRenderVK/DeferredPass.h"
#include "../src/Layers/xrRenderVK/LocalLightShaders.h"
#include "../src/Layers/xrRenderVK/LocalShadowTargets.h"
#include "../src/Layers/xrRenderVK/DetailInstance.h"
#include "../src/Layers/xrRenderVK/DetailWind.h"
#include "../src/Layers/xrRenderVK/ForwardLighting.h"
#include "vulkan_motion_scene.h"
#include "../src/Include/xrRender/WaterContactEffect.h"
#include <array>
#include <cstdlib>
#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include "xrCommon/xr_string.h"

#ifdef near
#    undef near
#endif

static void check(VkResult r)
{
    if (r != VK_SUCCESS)
        throw std::runtime_error("Vulkan result " + std::to_string(r));
}

static xr_vector<uint32_t> shader(const std::string& name)
{
    std::ifstream input(name, std::ios::binary | std::ios::ate);
    if (!input || input.tellg() < 20 || input.tellg() % 4)
        throw std::runtime_error("SPIR-V: " + name);
    xr_vector<uint32_t> code(size_t(input.tellg()) / 4);
    input.seekg(0);
    input.read(reinterpret_cast<char*>(code.data()), std::streamsize(code.size() * 4));
    return code;
}

struct GpuMemory
{
    VkDevice device{};
    VkPhysicalDeviceMemoryProperties types{};

    uint32_t select(uint32_t bits, VkMemoryPropertyFlags required)
    {
        for (uint32_t i = 0; i < types.memoryTypeCount; ++i)
            if ((bits & (1u << i)) && (types.memoryTypes[i].propertyFlags & required) == required)
                return i;
        throw std::runtime_error("Vulkan memory type unavailable");
    }

    VkDeviceMemory allocate(VkMemoryRequirements requirements, VkMemoryPropertyFlags flags)
    {
        VkMemoryAllocateInfo info{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
        info.allocationSize = requirements.size;
        info.memoryTypeIndex = select(requirements.memoryTypeBits, flags);
        VkDeviceMemory result{};
        check(vkAllocateMemory(device, &info, nullptr, &result));
        return result;
    }
};

struct Image
{
    VkImage image{};
    VkImageView view{};
    VkDeviceMemory memory{};
    uint32_t width{ 1 }, height{ 1 };
};

static Image image(GpuMemory& memory, VkFormat format, VkImageTiling tiling, VkImageUsageFlags usage, VkMemoryPropertyFlags flags, uint32_t layers = 1,
    uint32_t width = 1, uint32_t levels = 1, uint32_t height = 1)
{
    Image result;
    VkImageCreateInfo info{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
    info.imageType = VK_IMAGE_TYPE_2D;
    info.format = format;
    info.extent = { width, layers == 6 ? width : height, 1 };
    result.width = width;
    result.height = info.extent.height;
    info.mipLevels = levels;
    info.arrayLayers = layers;
    if (layers == 6)
        info.flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
    info.samples = VK_SAMPLE_COUNT_1_BIT;
    info.tiling = tiling;
    info.usage = usage;
    info.initialLayout = tiling == VK_IMAGE_TILING_LINEAR ? VK_IMAGE_LAYOUT_PREINITIALIZED : VK_IMAGE_LAYOUT_UNDEFINED;
    const VkResult created = vkCreateImage(memory.device, &info, nullptr, &result.image);
    if (created != VK_SUCCESS)
        throw std::runtime_error("vkCreateImage format=" +
            std::to_string(info.format) +
            " tiling=" +
            std::to_string(info.tiling) +
            " usage=" +
            std::to_string(info.usage) +
            " extent=" +
            std::to_string(width) +
            "x" +
            std::to_string(info.extent.height) +
            " layers=" +
            std::to_string(layers) +
            " mips=" +
            std::to_string(levels) +
            " returned " +
            std::to_string(created));
    VkMemoryRequirements requirements{};
    vkGetImageMemoryRequirements(memory.device, result.image, &requirements);
    result.memory = memory.allocate(requirements, flags);
    check(vkBindImageMemory(memory.device, result.image, result.memory, 0));
    VkImageViewCreateInfo view{ VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
    view.image = result.image;
    view.viewType = layers == 6 ? VK_IMAGE_VIEW_TYPE_CUBE : VK_IMAGE_VIEW_TYPE_2D;
    view.format = format;
    view.subresourceRange.aspectMask = format == VK_FORMAT_D32_SFLOAT ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
    view.subresourceRange.levelCount = levels;
    view.subresourceRange.layerCount = layers;
    check(vkCreateImageView(memory.device, &view, nullptr, &result.view));
    return result;
}

static void fill(GpuMemory& memory, const Image& image, const std::array<float, 4>& rgba, uint32_t layers = 1, uint32_t width = 1)
{
    void* mapped{};
    check(vkMapMemory(memory.device, image.memory, 0, VK_WHOLE_SIZE, 0, &mapped));
    for (uint32_t face = 0; face < layers; ++face)
    {
        VkImageSubresource subresource{ VK_IMAGE_ASPECT_COLOR_BIT, 0, face };
        VkSubresourceLayout layout{};
        vkGetImageSubresourceLayout(memory.device, image.image, &subresource, &layout);
        for (uint32_t y = 0; y < image.height; ++y)
            for (uint32_t x = 0; x < image.width; ++x)
                std::memcpy(static_cast<uint8_t*>(mapped) + layout.offset + y * layout.rowPitch + x * sizeof(float) * 4, rgba.data(), sizeof(float) * 4);
    }
    vkUnmapMemory(memory.device, image.memory);
}

static void upload_optimal_image(GpuMemory& memory, VkQueue queue, VkCommandPool commands, VkCommandBuffer command, VkImage image, uint32_t levels,
    uint32_t layers, const xr_vector<uint8_t>& pixels, const xr_vector<VkBufferImageCopy>& regions, VkImageLayout previous_layout)
{
    VkBufferCreateInfo buffer_info{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
    buffer_info.size = pixels.size();
    buffer_info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkBuffer staging{};
    check(vkCreateBuffer(memory.device, &buffer_info, nullptr, &staging));
    VkMemoryRequirements requirements{};
    vkGetBufferMemoryRequirements(memory.device, staging, &requirements);
    VkDeviceMemory staging_memory = memory.allocate(requirements, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    check(vkBindBufferMemory(memory.device, staging, staging_memory, 0));
    void* mapped{};
    check(vkMapMemory(memory.device, staging_memory, 0, pixels.size(), 0, &mapped));
    std::memcpy(mapped, pixels.data(), pixels.size());
    vkUnmapMemory(memory.device, staging_memory);

    check(vkResetCommandPool(memory.device, commands, 0));
    VkCommandBufferBeginInfo begin{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    check(vkBeginCommandBuffer(command, &begin));
    VkImageMemoryBarrier to_transfer{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER };
    to_transfer.srcAccessMask = previous_layout == VK_IMAGE_LAYOUT_UNDEFINED ? 0 : VK_ACCESS_SHADER_READ_BIT;
    to_transfer.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    to_transfer.oldLayout = previous_layout;
    to_transfer.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    to_transfer.srcQueueFamilyIndex = to_transfer.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    to_transfer.image = image;
    to_transfer.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, levels, 0, layers };
    vkCmdPipelineBarrier(command, previous_layout == VK_IMAGE_LAYOUT_UNDEFINED ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT : VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &to_transfer);
    vkCmdCopyBufferToImage(command, staging, image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, static_cast<uint32_t>(regions.size()), regions.data());
    VkImageMemoryBarrier to_sample{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER };
    to_sample.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    to_sample.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    to_sample.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    to_sample.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    to_sample.srcQueueFamilyIndex = to_sample.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    to_sample.image = image;
    to_sample.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, levels, 0, layers };
    vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &to_sample);
    check(vkEndCommandBuffer(command));
    VkSubmitInfo submit{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &command;
    check(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE));
    check(vkQueueWaitIdle(queue));
    vkDestroyBuffer(memory.device, staging, nullptr);
    vkFreeMemory(memory.device, staging_memory, nullptr);
}

static void upload_solid_cube(GpuMemory& memory, VkQueue queue, VkCommandPool commands, VkCommandBuffer command, const Image& image,
    const std::array<float, 4>& rgba, VkImageLayout previous_layout)
{
    const size_t texels = size_t(image.width) * image.height;
    xr_vector<uint8_t> pixels(texels * sizeof(float) * 4);
    for (size_t texel = 0; texel < texels; ++texel)
        std::memcpy(pixels.data() + texel * sizeof(float) * 4, rgba.data(), sizeof(float) * 4);
    xr_vector<VkBufferImageCopy> regions(6);
    for (uint32_t face = 0; face < 6; ++face)
    {
        VkBufferImageCopy& region = regions[face];
        region.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, face, 1 };
        region.imageExtent = { image.width, image.height, 1 };
    }
    upload_optimal_image(memory, queue, commands, command, image.image, 1, 6, pixels, regions, previous_layout);
}

struct Vertex
{
    float position[3], normal[3], uv[2], lightmap_uv[2], baked[4];
    uint16_t bones[4]{};
    float weights[4]{ 1, 0, 0, 0 };
    float tangent[3]{ 0, 1, 0 }, bitangent[3]{ -1, 0, 0 };
    int8_t static_tangent[4]{}, static_bitangent[4]{};
    float clip_depth_w[2]{ 0, 1 };
};

struct Push
{
    float mvp[16];
    float threshold{}, scale{};
    float padding[2]{};
    float modes[4]{}, factors[4]{}, extra[4]{}, matrices[28]{}, rotation[4]{ 0, 0, 0, 1 };
};

static_assert(sizeof(Push) == 256);

static void near(float actual, float expected, const char* label)
{
    if (!std::isfinite(actual) || std::abs(actual - expected) > .015f)
        throw std::runtime_error(std::string(label) + " expected " + std::to_string(expected) + ", got " + std::to_string(actual));
}
template <class Draw>
#if defined(_MSC_VER)
__declspec(noinline)
#endif
static void check_sun_depth_edge(VkDevice device, VkDescriptorSet set, const Image& image, VkDeviceSize offset, const VkDescriptorImageInfo& depth,
    const VkDescriptorImageInfo& boundary_depth, Draw draw)
{
    VkWriteDescriptorSet write{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
    write.dstSet = set;
    write.dstBinding = 2;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    write.pImageInfo = &boundary_depth;
    vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);
    // Moving the background edge across the quad must not affect the
    // unchanged foreground receiver or its shadow-map taps.
    for (const auto& foreground : {
             std::pair{  0u, 64u },
             std::pair{  0u, 63u },
             std::pair{ 62u, 63u }
    })
    {
        void* mapped = nullptr;
        check(vkMapMemory(device, image.memory, 0, VK_WHOLE_SIZE, 0, &mapped));
        for (unsigned x = 0; x < 128; ++x)
        {
            const float rgba[]{ x >= foreground.first && x < foreground.second ? .5f : .515f, .8f, .5f, .75f };
            std::memcpy(static_cast<uint8_t*>(mapped) + offset + x * sizeof(rgba), rgba, sizeof(rgba));
        }
        vkUnmapMemory(device, image.memory);
        near(draw(), 1.f, "sun receiver stays lit beside a depth discontinuity");
    }
    write.pImageInfo = &depth;
    vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);
}

int main(int argc, char** argv)
{
    try
    {
        if (argc < 2)
            throw std::runtime_error("usage: vulkan_surface_channels <vk shader directory> [menu-preview.ppm] [weather-preview.ppm] [--device-index N]");
        xr_vector<std::string> preview_paths;
        int selected_device = 0;
        for (int argument = 2; argument < argc; ++argument)
        {
            if (std::string(argv[argument]) == "--device-index")
            {
                if (++argument >= argc)
                    throw std::runtime_error("--device-index requires an adapter index");
                selected_device = std::stoi(argv[argument]);
            }
            else
                preview_paths.emplace_back(argv[argument]);
        }
        if (preview_paths.size() > 2)
            throw std::runtime_error("at most two preview paths may be specified");
        VkInstance instance{};
        VkInstanceCreateInfo instance_info{ VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
        // The shipped bindless tree vertex module uses SPIR-V 1.3.
        VkApplicationInfo application{ VK_STRUCTURE_TYPE_APPLICATION_INFO };
        application.apiVersion = VK_API_VERSION_1_1;
        instance_info.pApplicationInfo = &application;
        check(vkCreateInstance(&instance_info, nullptr, &instance));
        uint32_t count{};
        check(vkEnumeratePhysicalDevices(instance, &count, nullptr));
        if (!count)
            throw std::runtime_error("no Vulkan physical device");
        xr_vector<VkPhysicalDevice> devices(count);
        check(vkEnumeratePhysicalDevices(instance, &count, devices.data()));
        if (selected_device < 0 || uint32_t(selected_device) >= count)
            throw std::runtime_error("selected Vulkan physical device index is out of range");
        VkPhysicalDevice physical = devices[size_t(selected_device)];
        VkPhysicalDeviceProperties gpu{};
        vkGetPhysicalDeviceProperties(physical, &gpu);
        constexpr VkFormat format = VK_FORMAT_R32G32B32A32_SFLOAT;
        VkFormatProperties support{};
        vkGetPhysicalDeviceFormatProperties(physical, format, &support);
        if (gpu.limits.maxPushConstantsSize < sizeof(Push) || !(support.linearTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) ||
            !(support.optimalTilingFeatures & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT))
        {
            std::cerr << "Surface channels require 256-byte push constants and RGBA32F linear sampling and color attachments.\n";
            vkDestroyInstance(instance, nullptr);
            return 77;
        }
        uint32_t families{};
        vkGetPhysicalDeviceQueueFamilyProperties(physical, &families, nullptr);
        xr_vector<VkQueueFamilyProperties> properties(families);
        vkGetPhysicalDeviceQueueFamilyProperties(physical, &families, properties.data());
        uint32_t family = 0;
        while (family < families && !(properties[family].queueFlags & VK_QUEUE_GRAPHICS_BIT))
            ++family;
        if (family == families)
            throw std::runtime_error("no graphics queue");
        float priority = 1;
        VkDeviceQueueCreateInfo queue_info{ VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO };
        queue_info.queueFamilyIndex = family;
        queue_info.queueCount = 1;
        queue_info.pQueuePriorities = &priority;
        VkDeviceCreateInfo device_info{ VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO };
        device_info.queueCreateInfoCount = 1;
        device_info.pQueueCreateInfos = &queue_info;
        VkPhysicalDeviceFeatures enabled{};
        vkGetPhysicalDeviceFeatures(physical, &enabled);
        if (!enabled.independentBlend)
            throw std::runtime_error("fixture requires independent blend");
        device_info.pEnabledFeatures = &enabled;
        VkDevice device{};
        check(vkCreateDevice(physical, &device_info, nullptr, &device));
        VkQueue queue{};
        vkGetDeviceQueue(device, family, 0, &queue);
        GpuMemory memory{ device };
        vkGetPhysicalDeviceMemoryProperties(physical, &memory.types);
        VkCommandPoolCreateInfo cmd_pool_info{ VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
        cmd_pool_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cmd_pool_info.queueFamilyIndex = family;
        VkCommandPool commands{};
        check(vkCreateCommandPool(device, &cmd_pool_info, nullptr, &commands));
        VkCommandBufferAllocateInfo cmd_info{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
        cmd_info.commandPool = commands;
        cmd_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cmd_info.commandBufferCount = 1;
        VkCommandBuffer cmd{};
        check(vkAllocateCommandBuffers(device, &cmd_info, &cmd));
        std::array<Image, 20> input;
        for (size_t i = 0; i < input.size(); ++i)
            input[i] = image(memory, format, VK_IMAGE_TILING_LINEAR, VK_IMAGE_USAGE_SAMPLED_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 1,
                i == 3     ? 128 :
                    i == 0 ? 2 :
                             1,
                1, i == 0 ? 2 : 1);
        std::array<Image, 3> output;
        for (auto& target : output)
            target = image(memory, format, VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 1, 128, 1, 96);
        // Each slot and each channel has a different value; neutral slots are
        // overridden for the variant under test below.
        std::array<std::array<float, 4>, 20> pixels{};
        for (uint32_t slot = 0; slot != 20; ++slot)
            pixels[slot] = { .03f + slot * .01f, .11f + slot * .012f, .19f + slot * .009f, .27f + slot * .011f };
        pixels[0] = { .25f, .4f, .6f, .8f };
        pixels[1] = { .5f, .63f, .75f, .9f };
        pixels[2] = { .15f, .3f, .45f, .6f };
        pixels[3] = { .2f, .3f, .4f, .5f };
        pixels[4] = { .4f, .2f, .7f, .5f };
        pixels[5] = { .6f, .5f, .2f, .5f };
        pixels[6] = { .8f, .7f, .5f, .5f };
        pixels[7] = { .3f, .4f, .5f, .6f };
        pixels[8] = { .1f, .2f, .7f, .4f };
        for (size_t i = 0; i < input.size(); ++i)
            fill(memory, input[i], pixels[i]);
        const Image material_mips = image(memory, format, VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 1, 4, 3, 4);
        xr_vector<uint8_t> material_pixels((16 + 4 + 1) * sizeof(float) * 4);
        xr_vector<VkBufferImageCopy> material_regions(3);
        size_t material_offset = 0;
        for (unsigned mip = 0, dimension = 4; mip < 3; ++mip, dimension = std::max(1u, dimension / 2))
        {
            for (unsigned y = 0; y < dimension; ++y)
                for (unsigned x = 0; x < dimension; ++x)
                {
                    const float rgba[]{ mip == 2 ? .9f : mip == 1 ? .6f : x < 2 ? .2f : .8f, .5f, 1.f, 1.f };
                    std::memcpy(material_pixels.data() + material_offset + (y * dimension + x) * sizeof(float) * 4, rgba, sizeof(rgba));
                }
            VkBufferImageCopy& region = material_regions[mip];
            region.bufferOffset = material_offset;
            region.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, mip, 0, 1 };
            region.imageExtent = { dimension, dimension, 1 };
            material_offset += size_t(dimension) * dimension * sizeof(float) * 4;
        }
        upload_optimal_image(memory, queue, commands, cmd, material_mips.image, 3, 1, material_pixels, material_regions, VK_IMAGE_LAYOUT_UNDEFINED);
        const Image cube =
            image(memory, format, VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 6);
        const std::array<float, 4> cube_pixel{ .91f, .22f, .34f, .67f };
        upload_solid_cube(memory, queue, commands, cmd, cube, cube_pixel, VK_IMAGE_LAYOUT_UNDEFINED);
        VkSampler sampler{};
        VkSamplerCreateInfo sampler_info{ VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
        sampler_info.magFilter = sampler_info.minFilter = VK_FILTER_NEAREST;
        sampler_info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        check(vkCreateSampler(device, &sampler_info, nullptr, &sampler));
        constexpr uint32_t material_slots = xray::render::vulkan::SURFACE_MATERIAL_TEXTURE_COUNT;
        std::array<VkDescriptorSetLayoutBinding, material_slots> bindings{};
        for (uint32_t i = 0; i < bindings.size(); ++i)
            bindings[i] = { i, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr };
        VkDescriptorSetLayoutCreateInfo layout_info{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
        layout_info.bindingCount = bindings.size();
        layout_info.pBindings = bindings.data();
        VkDescriptorSetLayout descriptor_layout{};
        check(vkCreateDescriptorSetLayout(device, &layout_info, nullptr, &descriptor_layout));
        const VkDescriptorPoolSize pool_sizes[]{
            { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, material_slots * 3 + 40 },
            {         VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,                       5 },
            {         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,                       2 }
        };
        VkDescriptorPoolCreateInfo pool_info{ VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
        pool_info.maxSets = 9;
        pool_info.poolSizeCount = 3;
        pool_info.pPoolSizes = pool_sizes;
        VkDescriptorPool pool{};
        check(vkCreateDescriptorPool(device, &pool_info, nullptr, &pool));
        VkDescriptorSetAllocateInfo alloc{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
        alloc.descriptorPool = pool;
        alloc.descriptorSetCount = 1;
        alloc.pSetLayouts = &descriptor_layout;
        VkDescriptorSet set{};
        check(vkAllocateDescriptorSets(device, &alloc, &set));
        VkDescriptorSet scene_set{};
        check(vkAllocateDescriptorSets(device, &alloc, &scene_set));
        std::array<VkDescriptorImageInfo, material_slots> images{};
        std::array<VkWriteDescriptorSet, material_slots> writes{};
        for (uint32_t i = 0; i < material_slots; ++i)
        {
            images[i] = { sampler, input[i < input.size() ? i : 0].view, VK_IMAGE_LAYOUT_GENERAL };
            writes[i] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
            writes[i].dstSet = set;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            writes[i].pImageInfo = &images[i];
        }
        vkUpdateDescriptorSets(device, writes.size(), writes.data(), 0, nullptr);
        auto scene_images = images;
        auto scene_writes = writes;
        scene_images[0].imageView = input[3].view;
        scene_images[2].imageView = input[19].view;
        for (uint32_t i = 0; i < material_slots; ++i)
        {
            scene_writes[i].dstSet = scene_set;
            scene_writes[i].pImageInfo = &scene_images[i];
        }
        vkUpdateDescriptorSets(device, scene_writes.size(), scene_writes.data(), 0, nullptr);
        VkPushConstantRange range{ VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(Push) };
        VkPipelineLayoutCreateInfo pipeline_layout_info{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
        const VkDescriptorSetLayout test_layouts[]{ descriptor_layout, descriptor_layout };
        pipeline_layout_info.setLayoutCount = 2;
        pipeline_layout_info.pSetLayouts = test_layouts;
        pipeline_layout_info.pushConstantRangeCount = 1;
        pipeline_layout_info.pPushConstantRanges = &range;
        VkPipelineLayout pipeline_layout{};
        check(vkCreatePipelineLayout(device, &pipeline_layout_info, nullptr, &pipeline_layout));
        const VkDescriptorSetLayoutBinding pose_binding{ 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr };
        layout_info.bindingCount = 1;
        layout_info.pBindings = &pose_binding;
        VkDescriptorSetLayout pose_layout{};
        check(vkCreateDescriptorSetLayout(device, &layout_info, nullptr, &pose_layout));
        alloc.pSetLayouts = &pose_layout;
        VkDescriptorSet pose_set{};
        check(vkAllocateDescriptorSets(device, &alloc, &pose_set));
        const VkDescriptorSetLayout skinned_layouts[]{ descriptor_layout, pose_layout };
        pipeline_layout_info.pSetLayouts = skinned_layouts;
        VkPipelineLayout skinned_pipeline_layout{};
        check(vkCreatePipelineLayout(device, &pipeline_layout_info, nullptr, &skinned_pipeline_layout));
        const Image floor_depth = image(memory, VK_FORMAT_D32_SFLOAT, VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 1, 128, 1, 96);
        std::array<VkAttachmentDescription, 4> attachments{};
        std::array<VkAttachmentReference, 3> references{};
        for (uint32_t i = 0; i < 3; ++i)
        {
            attachments[i].format = format;
            attachments[i].samples = VK_SAMPLE_COUNT_1_BIT;
            attachments[i].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            attachments[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            attachments[i].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            attachments[i].finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            references[i] = { i, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
        }
        attachments[3].format = VK_FORMAT_D32_SFLOAT;
        attachments[3].samples = VK_SAMPLE_COUNT_1_BIT;
        attachments[3].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        attachments[3].storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        attachments[3].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        attachments[3].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        const VkAttachmentReference depth_reference{ 3, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL };
        VkSubpassDescription subpass{};
        subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        subpass.pDepthStencilAttachment = &depth_reference;
        subpass.colorAttachmentCount = 3;
        subpass.pColorAttachments = references.data();
        VkRenderPassCreateInfo rp_info{ VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO };
        rp_info.attachmentCount = 4;
        rp_info.pAttachments = attachments.data();
        rp_info.subpassCount = 1;
        rp_info.pSubpasses = &subpass;
        VkSubpassDependency dependencies[2]{};
        dependencies[0].srcSubpass = VK_SUBPASS_EXTERNAL;
        dependencies[0].dstSubpass = 0;
        dependencies[0].srcStageMask = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
        dependencies[0].dstStageMask =
            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
        dependencies[0].dstAccessMask =
            VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        dependencies[1].srcSubpass = 0;
        dependencies[1].dstSubpass = VK_SUBPASS_EXTERNAL;
        dependencies[1].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        dependencies[1].dstStageMask = VK_PIPELINE_STAGE_TRANSFER_BIT;
        dependencies[1].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        dependencies[1].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        rp_info.dependencyCount = 2;
        rp_info.pDependencies = dependencies;
        VkRenderPass render_pass{};
        check(vkCreateRenderPass(device, &rp_info, nullptr, &render_pass));
        std::array<VkImageView, 4> views{ output[0].view, output[1].view, output[2].view, floor_depth.view };
        VkFramebufferCreateInfo framebuffer_info{ VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO };
        framebuffer_info.renderPass = render_pass;
        framebuffer_info.attachmentCount = 4;
        framebuffer_info.pAttachments = views.data();
        framebuffer_info.width = 128;
        framebuffer_info.height = 96;
        framebuffer_info.layers = 1;
        VkFramebuffer framebuffer{};
        check(vkCreateFramebuffer(device, &framebuffer_info, nullptr, &framebuffer));
        VkBufferCreateInfo buffer_info{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
        buffer_info.size = sizeof(Vertex) * 6;
        buffer_info.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
        VkBuffer vertices{};
        check(vkCreateBuffer(device, &buffer_info, nullptr, &vertices));
        VkMemoryRequirements required{};
        vkGetBufferMemoryRequirements(device, vertices, &required);
        VkDeviceMemory vertex_memory = memory.allocate(required, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        check(vkBindBufferMemory(device, vertices, vertex_memory, 0));
        std::array<Vertex, 3> triangle{};
        triangle[0].position[0] = -1;
        triangle[0].position[1] = 1;
        triangle[1].position[0] = 3;
        triangle[1].position[1] = 1;
        triangle[2].position[0] = -1;
        triangle[2].position[1] = -3;
        for (auto& vertex : triangle)
        {
            vertex.normal[2] = 1;
            vertex.static_tangent[0] = 127;
            vertex.static_bitangent[1] = -127;
            vertex.uv[0] = vertex.uv[1] = .5f;
            vertex.lightmap_uv[0] = vertex.lightmap_uv[1] = .5f;
            vertex.baked[0] = .5f;
            vertex.baked[1] = .25f;
            vertex.baked[2] = .75f;
            vertex.baked[3] = 1.f;
        }
        // Match the prepared mesh tangent frame to these UVs, independently
        // of screen derivatives and camera angle.
        triangle[0].uv[0] = 0;
        triangle[0].uv[1] = 0;
        triangle[1].uv[0] = 2;
        triangle[1].uv[1] = 0;
        triangle[2].uv[0] = 0;
        triangle[2].uv[1] = 2;
        void* mapped{};
        check(vkMapMemory(device, vertex_memory, 0, VK_WHOLE_SIZE, 0, &mapped));
        std::memcpy(mapped, triangle.data(), sizeof(triangle));
        vkUnmapMemory(device, vertex_memory);
        buffer_info.size = 192;
        buffer_info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        VkBuffer pose_buffer{};
        check(vkCreateBuffer(device, &buffer_info, nullptr, &pose_buffer));
        vkGetBufferMemoryRequirements(device, pose_buffer, &required);
        auto pose_memory = memory.allocate(required, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        check(vkBindBufferMemory(device, pose_buffer, pose_memory, 0));
        std::array<float, 48> pose_data{};
        for (unsigned i = 0; i < 16; i += 5)
            pose_data[i] = 1;
        const float object_rows[]{ 1, 0, 0, -1, 0, 1, 0, 0, 0, 0, 1, 0 };
        auto object_data = xray::render::vulkan::model_pose_constants(object_rows, nullptr);
        std::copy(object_data.begin(), object_data.end(), pose_data.begin() + 16);
        auto write_pose = [&]()
        {
            void* data{};
            check(vkMapMemory(device, pose_memory, 0, VK_WHOLE_SIZE, 0, &data));
            std::memcpy(data, pose_data.data(), sizeof(pose_data));
            vkUnmapMemory(device, pose_memory);
        };
        write_pose();
        VkDescriptorBufferInfo pose_info{ pose_buffer, 0, 128 };
        VkWriteDescriptorSet pose_write{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
        pose_write.dstSet = pose_set;
        pose_write.descriptorCount = 1;
        pose_write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        pose_write.pBufferInfo = &pose_info;
        vkUpdateDescriptorSets(device, 1, &pose_write, 0, nullptr);
        buffer_info.size = 128 * 96 * 3 * 16;
        buffer_info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        VkBuffer readback{};
        check(vkCreateBuffer(device, &buffer_info, nullptr, &readback));
        vkGetBufferMemoryRequirements(device, readback, &required);
        VkDeviceMemory readback_memory = memory.allocate(required, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        check(vkBindBufferMemory(device, readback, readback_memory, 0));
        VkVertexInputBindingDescription vertex_binding{ 0, sizeof(Vertex), VK_VERTEX_INPUT_RATE_VERTEX };
        VkVertexInputAttributeDescription attributes[]{
            {  0, 0,    VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex,         position) },
            {  1, 0,    VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex,           normal) },
            {  2, 0,       VK_FORMAT_R32G32_SFLOAT, offsetof(Vertex,               uv) },
            {  5, 0,       VK_FORMAT_R32G32_SFLOAT, offsetof(Vertex,      lightmap_uv) },
            {  6, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(Vertex,            baked) },
            {  7, 0,      VK_FORMAT_R8G8B8A8_SNORM, offsetof(Vertex,   static_tangent) },
            {  8, 0,      VK_FORMAT_R8G8B8A8_SNORM, offsetof(Vertex, static_bitangent) },
            { 11, 0,       VK_FORMAT_R32G32_SFLOAT, offsetof(Vertex,      lightmap_uv) }
        };
        const VkVertexInputAttributeDescription skinned_attributes[]{
            attributes[0], attributes[1], attributes[2], { 3, 0,   VK_FORMAT_R16G16B16A16_UINT, offsetof(Vertex,     bones) },
            { 4, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(Vertex,   weights) },
               { 7, 0,    VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex,   tangent) },
            { 8, 0,    VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, bitangent) }
        };
        VkPipelineVertexInputStateCreateInfo vertex_input{ VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
        vertex_input.vertexBindingDescriptionCount = 1;
        vertex_input.pVertexBindingDescriptions = &vertex_binding;
        vertex_input.vertexAttributeDescriptionCount = 7;
        vertex_input.pVertexAttributeDescriptions = attributes;
        VkPipelineInputAssemblyStateCreateInfo assembly{ VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO };
        assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkViewport viewport{ 0, 0, 1, 1, 0, 1 };
        VkRect2D scissor{
            { 0, 0 },
            { 1, 1 }
        };
        VkPipelineViewportStateCreateInfo viewport_state{ VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO };
        viewport_state.viewportCount = 1;
        viewport_state.pViewports = &viewport;
        viewport_state.scissorCount = 1;
        viewport_state.pScissors = &scissor;
        VkPipelineRasterizationStateCreateInfo raster{ VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO };
        raster.polygonMode = VK_POLYGON_MODE_FILL;
        raster.cullMode = VK_CULL_MODE_NONE;
        raster.lineWidth = 1;
        VkPipelineMultisampleStateCreateInfo multisample{ VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO };
        multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineColorBlendAttachmentState blend_attachment{};
        blend_attachment.colorWriteMask = 15;
        std::array<VkPipelineColorBlendAttachmentState, 3> color_blends{};
        color_blends.fill(blend_attachment);
        VkPipelineColorBlendStateCreateInfo blend_state{ VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO };
        blend_state.attachmentCount = 3;
        blend_state.pAttachments = color_blends.data();
        VkPipelineDepthStencilStateCreateInfo depth{ VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO };
        VkGraphicsPipelineCreateInfo pipeline_info{ VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO };
        pipeline_info.pVertexInputState = &vertex_input;
        pipeline_info.pInputAssemblyState = &assembly;
        pipeline_info.pViewportState = &viewport_state;
        pipeline_info.pRasterizationState = &raster;
        pipeline_info.pMultisampleState = &multisample;
        pipeline_info.pDepthStencilState = &depth;
        pipeline_info.pColorBlendState = &blend_state;
        pipeline_info.layout = pipeline_layout;
        pipeline_info.renderPass = render_pass;
        auto module = [&](const std::string& filename)
        {
            auto code = shader(std::string(argv[1]) + "/" + filename);
            VkShaderModuleCreateInfo info{ VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
            info.codeSize = code.size() * 4;
            info.pCode = code.data();
            VkShaderModule result{};
            check(vkCreateShaderModule(device, &info, nullptr, &result));
            return result;
        };
        const auto vs = module("level_terrain.vs.spv");
        const auto terrain = module("level_terrain.ps.spv");
        const auto terrain_flat = module("level_terrain_no_base_bump.ps.spv");
        const auto terrain_legacy = module("level_terrain_legacy.ps.spv");
        const auto detail = module("level_detail.ps.spv");
        const auto flat = module("level_lightmap.ps.spv");
        const auto lod_vertex = module("level_lod.vs.spv");
        const auto lod_fragment = module("level_lod.ps.spv");
        const auto laemb_multiply = module("level_laemb_multiply.ps.spv");
        const auto laemb = module("level_laemb_base.ps.spv");
        const auto reflection = module("level_environment.ps.spv");
        const auto deferred_particle = module("particle_world_deferred.ps.spv");
        const auto additive_particle = module("particle_world_additive.ps.spv");
        const auto additive_world_set = module("world_set_additive.ps.spv");
        auto embedded = [&](const uint32_t* code, size_t bytes)
        {
            VkShaderModuleCreateInfo info{ VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
            info.codeSize = bytes;
            info.pCode = code;
            VkShaderModule result{};
            check(vkCreateShaderModule(device, &info, nullptr, &result));
            return result;
        };
        using namespace xray::render::vulkan;
        const auto distort_vs = embedded(distortion_shaders::Vertex, sizeof(distortion_shaders::Vertex));
        const auto distort_ps = embedded(distortion_shaders::Fragment, sizeof(distortion_shaders::Fragment));
        const auto ui_vs = embedded(scene_shaders::UiVertex, sizeof(scene_shaders::UiVertex));
        const auto ui_ps = embedded(scene_shaders::UiFragment, sizeof(scene_shaders::UiFragment));
        std::array<std::array<float, 4>, 128> last_ui_pixels{};
        std::array<std::array<float, 4>, 128 * 96> scene_pixels{};
        bool scene_test = false;
        bool distortion_mask = false;
        std::array<std::array<float, 4>, 4> sprite_pixels{};
        const auto weather_ps = embedded(weather_shaders::Fragment, sizeof(weather_shaders::Fragment));
        const auto tiled_ps = embedded(weather_shaders::FragmentTiles, sizeof(weather_shaders::FragmentTiles));
        const auto weather_vs = embedded(deferred_shaders::LightVertex, sizeof(deferred_shaders::LightVertex));
        const Image weather_normal = image(memory, format, VK_IMAGE_TILING_LINEAR, VK_IMAGE_USAGE_SAMPLED_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 1, 128);
        const Image weather_shadow = image(memory, format, VK_IMAGE_TILING_LINEAR, VK_IMAGE_USAGE_SAMPLED_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 1, 128);
        const Image weather_cube = image(memory, format, VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 6, 64, 7);
        // Deliberately different mip contents expose implicit-LOD selection.
        constexpr uint32_t weather_mip_count = 7;
        constexpr uint32_t weather_face_count = 6;
        constexpr size_t weather_mip_texels = 64 * 64 + 32 * 32 + 16 * 16 + 8 * 8 + 4 * 4 + 2 * 2 + 1;
        xr_vector<uint8_t> weather_pixels(weather_mip_texels * weather_face_count * sizeof(float) * 4);
        xr_vector<VkBufferImageCopy> weather_regions(weather_mip_count * weather_face_count);
        size_t weather_offset = 0;
        size_t region_index = 0;
        for (uint32_t face = 0; face < weather_face_count; ++face)
            for (uint32_t mip = 0, dimension = 64; mip < weather_mip_count; ++mip, dimension = std::max(1u, dimension / 2))
            {
                const float rgba[]{ mip ? 0.f : .8f, mip ? 0.f : .6f, mip ? 0.f : .4f, 1.f };
                for (uint32_t texel = 0; texel < dimension * dimension; ++texel)
                    std::memcpy(weather_pixels.data() + weather_offset + size_t(texel) * sizeof(float) * 4, rgba, sizeof(rgba));
                VkBufferImageCopy& region = weather_regions[region_index++];
                region.bufferOffset = weather_offset;
                region.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, mip, face, 1 };
                region.imageExtent = { dimension, dimension, 1 };
                weather_offset += size_t(dimension) * dimension * sizeof(float) * 4;
            }
        upload_optimal_image(memory, queue, commands, cmd, weather_cube.image, weather_mip_count, weather_face_count, weather_pixels, weather_regions,
            VK_IMAGE_LAYOUT_UNDEFINED);
        check(vkMapMemory(device, weather_normal.memory, 0, VK_WHOLE_SIZE, 0, &mapped));
        VkImageSubresource normal_sub{ VK_IMAGE_ASPECT_COLOR_BIT, 0, 0 };
        VkSubresourceLayout normal_layout{};
        vkGetImageSubresourceLayout(device, weather_normal.image, &normal_sub, &normal_layout);
        for (unsigned x = 0; x < 128; ++x)
        {
            const float rgba[]{ x % 2 ? .9f : .1f, .8f, .5f, .75f };
            std::memcpy(static_cast<uint8_t*>(mapped) + normal_layout.offset + x * 16, rgba, 16);
        }
        vkUnmapMemory(device, weather_normal.memory);
        check(vkMapMemory(device, weather_shadow.memory, 0, VK_WHOLE_SIZE, 0, &mapped));
        VkSubresourceLayout shadow_layout{};
        vkGetImageSubresourceLayout(device, weather_shadow.image, &normal_sub, &shadow_layout);
        for (unsigned x = 0; x < 128; ++x)
        {
            const float rgba[]{ x % 2 ? .75f : .25f, 0, 0, 1 };
            std::memcpy(static_cast<uint8_t*>(mapped) + shadow_layout.offset + x * 16, rgba, 16);
        }
        vkUnmapMemory(device, weather_shadow.memory);
        VkBuffer weather_uniform{};
        using xray::render::vulkan::SunShadowUniform;
        float constants[sizeof(SunShadowUniform) / sizeof(float)]{};
        buffer_info.size = sizeof(constants);
        buffer_info.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
        check(vkCreateBuffer(device, &buffer_info, nullptr, &weather_uniform));
        vkGetBufferMemoryRequirements(device, weather_uniform, &required);
        auto weather_memory = memory.allocate(required, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        check(vkBindBufferMemory(device, weather_uniform, weather_memory, 0));
        for (unsigned i = 0; i < 16; ++i)
            constants[i] = constants[16 + i] = constants[44 + i] = i % 5 == 0 ? 1.f : 0.f;
        constants[36] = constants[37] = constants[38] = .04f;
        constants[40] = .5f;
        constants[41] = .45f;
        constants[42] = .4f;
        constants[67] = 1.f; // Fog plane: keep the test geometry fully visible.
        const auto write_weather_constants = [&]
        {
            check(vkMapMemory(device, weather_memory, 0, VK_WHOLE_SIZE, 0, &mapped));
            std::memcpy(mapped, constants, sizeof(constants));
            vkUnmapMemory(device, weather_memory);
        };
        write_weather_constants();
        auto weather_bindings = bindings;
        weather_bindings[4].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        layout_info.pBindings = weather_bindings.data();
        // Match every resource declared by weather.frag. The newer combine
        // pass also binds ray visibility, indirect radiance, resolved depth /
        // normal, and the rain shadow map even when a particular frame has
        // those effects disabled.
        layout_info.bindingCount = 11;
        VkDescriptorSetLayout weather_descriptor_layout{};
        check(vkCreateDescriptorSetLayout(device, &layout_info, nullptr, &weather_descriptor_layout));
        alloc.pSetLayouts = &weather_descriptor_layout;
        VkDescriptorSet weather_set{};
        check(vkAllocateDescriptorSets(device, &alloc, &weather_set));
        alloc.pSetLayouts = &descriptor_layout;
        VkDescriptorSet weather_environment_set{};
        check(vkAllocateDescriptorSets(device, &alloc, &weather_environment_set));
        auto environment_bindings = bindings;
        environment_bindings[8].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        environment_bindings[6].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        auto environment_info = layout_info;
        environment_info.bindingCount = 12;
        environment_info.pBindings = environment_bindings.data();
        VkDescriptorSetLayout environment_layout{};
        check(vkCreateDescriptorSetLayout(device, &environment_info, nullptr, &environment_layout));
        alloc.pSetLayouts = &environment_layout;
        VkDescriptorSet direct_environment_set{};
        check(vkAllocateDescriptorSets(device, &alloc, &direct_environment_set));
        auto shadow_sampler_info = sampler_info;
        shadow_sampler_info.addressModeU = shadow_sampler_info.addressModeV = shadow_sampler_info.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        VkSampler sun_shadow_sampler{};
        check(vkCreateSampler(device, &shadow_sampler_info, nullptr, &sun_shadow_sampler));
        VkDescriptorImageInfo weather_images[]{
            { sampler, input[0].view, VK_IMAGE_LAYOUT_GENERAL },
            { sampler, weather_normal.view, VK_IMAGE_LAYOUT_GENERAL },
            { sampler, input[19].view, VK_IMAGE_LAYOUT_GENERAL },
            { sun_shadow_sampler, weather_shadow.view, VK_IMAGE_LAYOUT_GENERAL },
            {},
            { sampler, input[2].view, VK_IMAGE_LAYOUT_GENERAL },
            { sampler, input[19].view, VK_IMAGE_LAYOUT_GENERAL },
            { sampler, input[0].view, VK_IMAGE_LAYOUT_GENERAL },
            { sampler, input[19].view, VK_IMAGE_LAYOUT_GENERAL },
            { sampler, weather_normal.view, VK_IMAGE_LAYOUT_GENERAL },
            { sampler, weather_shadow.view, VK_IMAGE_LAYOUT_GENERAL }
        };
        VkDescriptorBufferInfo uniform_info{ weather_uniform, 0, sizeof(constants) };
        for (unsigned i = 0; i < 11; ++i)
        {
            VkWriteDescriptorSet write{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
            write.dstSet = weather_set;
            write.dstBinding = i;
            write.descriptorCount = 1;
            write.descriptorType = i == 4 ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            write.pImageInfo = &weather_images[i];
            if (i == 4)
                write.pBufferInfo = &uniform_info;
            vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);
            if (i < 6)
            {
                VkDescriptorImageInfo cube_info{ sampler, weather_cube.view, VK_IMAGE_LAYOUT_GENERAL };
                write.dstSet = weather_environment_set;
                write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                // Direct receivers sample sun and scene depth in slots 0 and 1.
                // Restore sky cubemaps before running the weather pass below.
                write.pImageInfo = i == 1 ? &weather_images[3] : i < 4 ? &weather_images[0] : &cube_info;
                write.pBufferInfo = nullptr;
                vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);
                write.dstSet = direct_environment_set;
                vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);
            }
        }
        const VkDescriptorSetLayout weather_layouts[]{ weather_descriptor_layout, descriptor_layout };
        const VkPushConstantRange weather_range{ VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 128 };
        pipeline_layout_info.pSetLayouts = weather_layouts;
        pipeline_layout_info.pPushConstantRanges = &weather_range;
        VkPipelineLayout weather_pipeline_layout{};
        check(vkCreatePipelineLayout(device, &pipeline_layout_info, nullptr, &weather_pipeline_layout));
        bool weather_initialized = false;
        const auto forward_volume = embedded(local_light_shaders::ForwardVolume, sizeof(local_light_shaders::ForwardVolume));
        const auto local_fragment = embedded(local_light_shaders::Fragment, sizeof(local_light_shaders::Fragment));
        const VkDescriptorSetLayoutBinding local_bindings[]{
            { 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr },
            { 1,         VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr },
            { 2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr },
            { 3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr }
        };
        layout_info.bindingCount = std::size(local_bindings);
        layout_info.pBindings = local_bindings;
        VkDescriptorSetLayout local_layout{};
        check(vkCreateDescriptorSetLayout(device, &layout_info, nullptr, &local_layout));
        alloc.pSetLayouts = &local_layout;
        VkDescriptorSet local_set{};
        check(vkAllocateDescriptorSets(device, &alloc, &local_set));
        const VkDescriptorSetLayout local_layouts[]{ weather_descriptor_layout, local_layout };
        pipeline_layout_info.pSetLayouts = local_layouts;
        pipeline_layout_info.pPushConstantRanges = &range;
        VkPipelineLayout local_pipeline_layout{};
        check(vkCreatePipelineLayout(device, &pipeline_layout_info, nullptr, &local_pipeline_layout));
        const Image local_atlas = image(memory, format, VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 6, 8);
        upload_solid_cube(memory, queue, commands, cmd, local_atlas, { .25f, 0, 0, 1 }, VK_IMAGE_LAYOUT_UNDEFINED);
        VkImageViewCreateInfo array_view_info{ VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
        array_view_info.image = local_atlas.image;
        array_view_info.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
        array_view_info.format = format;
        array_view_info.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 6 };
        VkImageView shadow_array_view{};
        check(vkCreateImageView(device, &array_view_info, nullptr, &shadow_array_view));
        const Image static_atlas = image(memory, format, VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 6, 8);
        upload_solid_cube(memory, queue, commands, cmd, static_atlas, { 1, 0, 0, 1 }, VK_IMAGE_LAYOUT_UNDEFINED);
        array_view_info.image = static_atlas.image;
        xr_vector<uint8_t> tent_pixels(size_t(local_atlas.width) * local_atlas.height * sizeof(float) * 4);
        for (uint32_t y = 0; y < local_atlas.height; ++y)
            for (uint32_t x = 0; x < local_atlas.width; ++x)
            {
                const float pixel[]{ x >= 3 && x <= 4 && y >= 3 && y <= 4 ? .75f : .25f, 0, 0, 1 };
                std::memcpy(tent_pixels.data() + (y * local_atlas.width + x) * sizeof(pixel), pixel, sizeof(pixel));
            }
        VkBufferImageCopy tent_region{};
        tent_region.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
        tent_region.imageExtent = { local_atlas.width, local_atlas.height, 1 };
        VkImageView static_array_view{};
        check(vkCreateImageView(device, &array_view_info, nullptr, &static_array_view));
        buffer_info.size = sizeof(LocalLightUniform);
        buffer_info.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
        VkBuffer local_buffer{};
        check(vkCreateBuffer(device, &buffer_info, nullptr, &local_buffer));
        vkGetBufferMemoryRequirements(device, local_buffer, &required);
        auto local_memory = memory.allocate(required, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        check(vkBindBufferMemory(device, local_buffer, local_memory, 0));
        LocalLightUniform local_uniform{};
        const auto set_local_shadow_tiles = [&]
        {
            for (unsigned face = 0; face < LOCAL_SHADOW_FACES; ++face)
            {
                local_uniform.shadow_tiles[face][0] = 0;
                local_uniform.shadow_tiles[face][1] = 0;
                local_uniform.shadow_tiles[face][2] = static_cast<int32_t>(local_atlas.width);
                local_uniform.shadow_tiles[face][3] = static_cast<int32_t>(face);
            }
        };
        auto write_local = [&]()
        {
            void* value{};
            check(vkMapMemory(device, local_memory, 0, VK_WHOLE_SIZE, 0, &value));
            std::memcpy(value, &local_uniform, sizeof(local_uniform));
            vkUnmapMemory(device, local_memory);
        };
        const VkDescriptorImageInfo local_images[]{
            { sampler, shadow_array_view, VK_IMAGE_LAYOUT_GENERAL },
            { sampler,    input[18].view, VK_IMAGE_LAYOUT_GENERAL },
            { sampler, static_array_view, VK_IMAGE_LAYOUT_GENERAL }
        };
        const VkDescriptorBufferInfo local_buffer_info{ local_buffer, 0, sizeof(LocalLightUniform) };
        VkWriteDescriptorSet local_writes[4]{};
        for (unsigned i = 0; i < std::size(local_writes); ++i)
        {
            auto& write = local_writes[i];
            write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            write.dstSet = local_set;
            write.dstBinding = i;
            write.descriptorCount = 1;
            write.descriptorType = i == 1 ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            if (i == 1)
                write.pBufferInfo = &local_buffer_info;
            else
                write.pImageInfo = &local_images[i == 0 ? 0 : i - 1];
        }
        vkUpdateDescriptorSets(device, std::size(local_writes), local_writes, 0, nullptr);
        const auto tree_vertex = module("level_tree_w.vs.spv");
        const auto table_tree_vertex = module("level_bindless_tree_w.vs.spv");
        const auto instanced_vertex = module("level_detail_interaction.vs.spv");
        const DetailInstance detail_instances[]{ detail_instance(-.5f, 0, .5f, 0, .6f, .4f), detail_instance(.5f, 0, .5f, 3.14159265359f, .6f, .8f) };
        buffer_info.size = sizeof(detail_instances);
        buffer_info.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
        VkBuffer instance_buffer{};
        check(vkCreateBuffer(device, &buffer_info, nullptr, &instance_buffer));
        vkGetBufferMemoryRequirements(device, instance_buffer, &required);
        auto instance_memory = memory.allocate(required, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        check(vkBindBufferMemory(device, instance_buffer, instance_memory, 0));
        check(vkMapMemory(device, instance_memory, 0, VK_WHOLE_SIZE, 0, &mapped));
        std::memcpy(mapped, detail_instances, sizeof(detail_instances));
        vkUnmapMemory(device, instance_memory);
        const VkVertexInputBindingDescription instance_bindings[]{
            vertex_binding, { 1, sizeof(DetailInstance), VK_VERTEX_INPUT_RATE_INSTANCE }
        };
        const VkVertexInputAttributeDescription instance_attributes[]{
            attributes[0], attributes[1], attributes[2], attributes[3], attributes[4], attributes[5], attributes[6],
            {  9, 1, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(DetailInstance, position_scale) },
            { 10, 1,       VK_FORMAT_R32G32_SFLOAT, offsetof(DetailInstance,       rotation) },
                  { 12, 1,       VK_FORMAT_R32G32_SFLOAT, offsetof(DetailInstance,    interaction) },
            { 13, 1,          VK_FORMAT_R32_SFLOAT, offsetof(DetailInstance,     hemisphere) }
        };
        bool inputs_initialized = false;
        const auto transparent_fragment = module("object_priority_opaque_forward_lit.ps.spv");
        const auto primary_fragment = module("object_forward_opaque.ps.spv");
        const auto forward_fragment = module("object_priority_opaque.ps.spv");
        const auto forward_vertex = module("object_opaque.vs.spv");
        ForwardLightUniform forward_data{};
        for (unsigned i = 0; i < 16; i += 5)
            forward_data.inverse_view_projection[i] = 1;
        forward_data.sun_direction_ambient[2] = -1;
        forward_data.sun_color_count[3] = FORWARD_LIGHT_CAPACITY;
        forward_data.viewport[0] = forward_data.viewport[1] = 1;
        for (unsigned i : { 32u, 63u })
        {
            forward_data.local[i].position_range[2] = 2;
            forward_data.local[i].position_range[3] = 10;
        }
        forward_data.local[32].color_type[0] = 1;
        forward_data.local[63].color_type[1] = 1;
        buffer_info.size = sizeof(forward_data);
        buffer_info.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
        VkBuffer forward_buffer{};
        check(vkCreateBuffer(device, &buffer_info, nullptr, &forward_buffer));
        vkGetBufferMemoryRequirements(device, forward_buffer, &required);
        auto forward_memory = memory.allocate(required, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        check(vkBindBufferMemory(device, forward_buffer, forward_memory, 0));
        check(vkMapMemory(device, forward_memory, 0, VK_WHOLE_SIZE, 0, &mapped));
        std::memcpy(mapped, &forward_data, sizeof(forward_data));
        vkUnmapMemory(device, forward_memory);
        const VkDescriptorSetLayoutBinding forward_binding{ 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr };
        VkDescriptorSetLayoutCreateInfo forward_layout_info{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
        forward_layout_info.bindingCount = 1;
        forward_layout_info.pBindings = &forward_binding;
        VkDescriptorSetLayout forward_descriptor{};
        check(vkCreateDescriptorSetLayout(device, &forward_layout_info, nullptr, &forward_descriptor));
        auto forward_allocation = alloc;
        forward_allocation.pSetLayouts = &forward_descriptor;
        VkDescriptorSet forward_set{};
        check(vkAllocateDescriptorSets(device, &forward_allocation, &forward_set));
        VkDescriptorBufferInfo forward_info{ forward_buffer, 0, sizeof(forward_data) };
        VkWriteDescriptorSet forward_write{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
        forward_write.dstSet = forward_set;
        forward_write.dstBinding = 0;
        forward_write.descriptorCount = 1;
        forward_write.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        forward_write.pBufferInfo = &forward_info;
        vkUpdateDescriptorSets(device, 1, &forward_write, 0, nullptr);
        std::array<ForwardLightBlock, 2> overflow{};
        auto extra_info = buffer_info;
        extra_info.size = sizeof(overflow);
        extra_info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        VkBuffer extra_buffer{};
        check(vkCreateBuffer(device, &extra_info, nullptr, &extra_buffer));
        vkGetBufferMemoryRequirements(device, extra_buffer, &required);
        auto extra_memory = memory.allocate(required, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        check(vkBindBufferMemory(device, extra_buffer, extra_memory, 0));
        VkDescriptorBufferInfo extra_binding{ extra_buffer, 0, sizeof(overflow) };
        auto extra_write = forward_write;
        extra_write.dstSet = direct_environment_set;
        extra_write.dstBinding = 6;
        extra_write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        extra_write.pBufferInfo = &extra_binding;
        vkUpdateDescriptorSets(device, 1, &extra_write, 0, nullptr);
        ForwardShadowUniform direct_shadows{};
        auto shadow_info = buffer_info;
        shadow_info.size = sizeof(direct_shadows);
        VkBuffer shadow_buffer{};
        check(vkCreateBuffer(device, &shadow_info, nullptr, &shadow_buffer));
        vkGetBufferMemoryRequirements(device, shadow_buffer, &required);
        auto shadow_memory = memory.allocate(required, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        check(vkBindBufferMemory(device, shadow_buffer, shadow_memory, 0));
        auto write_shadows = [&]
        {
            check(vkMapMemory(device, shadow_memory, 0, VK_WHOLE_SIZE, 0, &mapped));
            std::memcpy(mapped, &direct_shadows, sizeof(direct_shadows));
            vkUnmapMemory(device, shadow_memory);
        };
        write_shadows();
        VkDescriptorBufferInfo shadow_binding{ shadow_buffer, 0, sizeof(direct_shadows) };
        extra_write.dstBinding = 8;
        extra_write.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        extra_write.pBufferInfo = &shadow_binding;
        vkUpdateDescriptorSets(device, 1, &extra_write, 0, nullptr);
        for (auto binding : { 3u, 7u, 9u })
        {
            VkDescriptorImageInfo atlas{ sampler, binding == 7 ? static_array_view : shadow_array_view, VK_IMAGE_LAYOUT_GENERAL };
            extra_write.dstBinding = binding;
            extra_write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            extra_write.pImageInfo = &atlas;
            vkUpdateDescriptorSets(device, 1, &extra_write, 0, nullptr);
        }
        extra_write.dstBinding = 10;
        extra_write.pImageInfo = &weather_images[0];
        vkUpdateDescriptorSets(device, 1, &extra_write, 0, nullptr);
        extra_write.dstBinding = 11;
        vkUpdateDescriptorSets(device, 1, &extra_write, 0, nullptr);
        const VkDescriptorSetLayout forward_layouts[]{ descriptor_layout, forward_descriptor, environment_layout };
        auto forward_pipeline_info = pipeline_layout_info;
        forward_pipeline_info.setLayoutCount = 3;
        forward_pipeline_info.pSetLayouts = forward_layouts;
        forward_pipeline_info.pPushConstantRanges = &range;
        VkPipelineLayout forward_pipeline_layout{};
        check(vkCreatePipelineLayout(device, &forward_pipeline_info, nullptr, &forward_pipeline_layout));
        const VkDescriptorSetLayout tiled_layouts[]{ weather_descriptor_layout, descriptor_layout, forward_descriptor };
        auto tiled_info = forward_pipeline_info;
        tiled_info.pSetLayouts = tiled_layouts;
        tiled_info.pPushConstantRanges = &weather_range;
        VkPipelineLayout tiled_layout{};
        check(vkCreatePipelineLayout(device, &tiled_info, nullptr, &tiled_layout));
        VkDescriptorSetLayoutBinding composite_bindings[]{
            bindings[0], bindings[1], bindings[2], { 3, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr }
        };
        VkDescriptorSetLayoutCreateInfo composite_layout_info{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
        composite_layout_info.bindingCount = 4;
        composite_layout_info.pBindings = composite_bindings;
        VkDescriptorSetLayout composite_descriptor{};
        check(vkCreateDescriptorSetLayout(device, &composite_layout_info, nullptr, &composite_descriptor));
        alloc.pSetLayouts = &composite_descriptor;
        VkDescriptorSet composite_set{};
        check(vkAllocateDescriptorSets(device, &alloc, &composite_set));
        const VkDescriptorSetLayout composite_layouts[]{ descriptor_layout, composite_descriptor };
        auto composite_pipeline_info = pipeline_layout_info;
        composite_pipeline_info.setLayoutCount = 2;
        composite_pipeline_info.pSetLayouts = composite_layouts;
        composite_pipeline_info.pPushConstantRanges = &range;
        VkPipelineLayout composite_pipeline_layout{};
        check(vkCreatePipelineLayout(device, &composite_pipeline_info, nullptr, &composite_pipeline_layout));
        const auto composite_ps = embedded(distortion_shaders::Composite, sizeof(distortion_shaders::Composite));
        const auto water_ps = embedded(water_shaders::Fragment, sizeof(water_shaders::Fragment));
        const auto water_vs = embedded(deferred_shaders::GBufferVertex, sizeof(deferred_shaders::GBufferVertex));
        bool cube_initialized = true;
        bool material_mips_initialized = true;
        const VkSpecializationInfo* weather_specialization = nullptr;
        const VkSpecializationInfo* material_specialization = nullptr;
        const uint32_t object_pose_index = 1;
        auto execute = [&](VkShaderModule fragment, const Push& push, bool use_cube = false, VkShaderModule custom_vertex = VK_NULL_HANDLE, bool sprite = false,
                           bool skinned = false, bool coplanar = false, bool multiply_decal = false, bool cutout_bias = false)
        {
            VkPipelineShaderStageCreateInfo stages[2]{};
            for (auto& stage : stages)
                stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
            stages[0].module = custom_vertex ? custom_vertex : vs;
            stages[0].pName = "main";
            stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
            stages[1].module = fragment;
            stages[1].pName = "main";
            if (fragment == weather_ps)
                stages[1].pSpecializationInfo = weather_specialization;
            else if (fragment == primary_fragment)
                stages[1].pSpecializationInfo = material_specialization;
            pipeline_info.stageCount = 2;
            pipeline_info.pStages = stages;
            const VkVertexInputAttributeDescription ui_attributes[]{
                { 0, 0,       VK_FORMAT_R32G32_SFLOAT, offsetof(Vertex,     position) },
                { 1, 0,       VK_FORMAT_R32G32_SFLOAT, offsetof(Vertex,           uv) },
                { 2, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(Vertex,        baked) },
                { 3, 0,       VK_FORMAT_R32G32_SFLOAT, offsetof(Vertex, clip_depth_w) }
            };
            const bool ui = custom_vertex == ui_vs;
            const bool tiled = fragment == tiled_ps;
            const bool weather = fragment == weather_ps || tiled;
            const bool local = fragment == local_fragment || fragment == forward_volume;
            const bool forward = fragment == forward_fragment || fragment == primary_fragment || fragment == transparent_fragment;
            const bool instanced = custom_vertex == instanced_vertex;
            const bool wide = ui || weather || scene_test;
            viewport.width = wide ? 128.f : sprite ? 2.f : 1.f;
            scissor.extent.width = wide ? 128 : sprite ? 2 : 1;
            viewport.height = scene_test ? 96.f : sprite ? 2.f : 1.f;
            scissor.extent.height = scene_test ? 96 : sprite ? 2 : 1;
            pipeline_info.layout = (fragment == composite_ps || fragment == water_ps) ? composite_pipeline_layout :
                forward                                                               ? forward_pipeline_layout :
                local                                                                 ? local_pipeline_layout :
                tiled                                                                 ? tiled_layout :
                weather                                                               ? weather_pipeline_layout :
                skinned                                                               ? skinned_pipeline_layout :
                                                                                        pipeline_layout;
            const bool tree = custom_vertex == tree_vertex || custom_vertex == table_tree_vertex;
            vertex_input.vertexAttributeDescriptionCount = instanced ? 11 : ui ? 4 : tree ? 8 : 7;
            vertex_input.vertexBindingDescriptionCount = instanced ? 2 : 1;
            vertex_input.pVertexBindingDescriptions = instanced ? instance_bindings : &vertex_binding;
            vertex_input.pVertexAttributeDescriptions = instanced ? instance_attributes : ui ? ui_attributes : skinned ? skinned_attributes : attributes;
            depth.depthTestEnable = coplanar;
            depth.depthWriteEnable = coplanar;
            depth.depthCompareOp = xray::render::vulkan::geometry_depth_compare(false);
            const auto bias = xray::render::vulkan::geometry_depth_bias(false, false, cutout_bias);
            raster.depthBiasEnable = bias.enabled;
            raster.depthBiasConstantFactor = bias.constant;
            raster.depthBiasSlopeFactor = bias.slope;
            color_blends[0].blendEnable = multiply_decal || local || distortion_mask;
            color_blends[0].colorWriteMask = multiply_decal ? 7 : 15;
            color_blends[0].srcColorBlendFactor = VK_BLEND_FACTOR_DST_COLOR;
            color_blends[0].dstColorBlendFactor = local ? VK_BLEND_FACTOR_ONE : VK_BLEND_FACTOR_SRC_COLOR;
            if (local)
                color_blends[0].srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
            if (distortion_mask)
            {
                color_blends[0].srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
                color_blends[0].dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            }
            VkPipeline pipeline{};
            check(vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &pipeline_info, nullptr, &pipeline));
            check(vkResetCommandPool(device, commands, 0));
            VkCommandBufferBeginInfo begin{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
            check(vkBeginCommandBuffer(cmd, &begin));
            if ((weather || forward) && !weather_initialized)
            {
                VkImageMemoryBarrier barriers[2]{};
                const VkImage host_images[]{ weather_normal.image, weather_shadow.image };
                for (unsigned i = 0; i < 2; ++i)
                {
                    auto& b = barriers[i];
                    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                    b.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
                    b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                    b.oldLayout = VK_IMAGE_LAYOUT_PREINITIALIZED;
                    b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
                    b.image = host_images[i];
                    b.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
                    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                }
                vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 2, barriers);
                weather_initialized = true;
            }
            if ((use_cube || local) && !cube_initialized)
            {
                VkImageMemoryBarrier barrier{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER };
                barrier.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
                barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                barrier.oldLayout = VK_IMAGE_LAYOUT_PREINITIALIZED;
                barrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
                barrier.image = cube.image;
                barrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                barrier.subresourceRange.levelCount = 1;
                barrier.subresourceRange.layerCount = 6;
                barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &barrier);
                cube_initialized = true;
            }
            {
                std::array<VkImageMemoryBarrier, 20> barriers{};
                for (size_t i = 0; i < barriers.size(); ++i)
                {
                    barriers[i] = { VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER };
                    barriers[i].oldLayout = inputs_initialized ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_PREINITIALIZED;
                    barriers[i].newLayout = VK_IMAGE_LAYOUT_GENERAL;
                    barriers[i].image = input[i].image;
                    barriers[i].subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                    barriers[i].subresourceRange.levelCount = barriers[i].subresourceRange.layerCount = 1;
                    barriers[i].srcQueueFamilyIndex = barriers[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    barriers[i].srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
                    barriers[i].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                }
                vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, barriers.size(),
                    barriers.data());
                inputs_initialized = true;
            }
            if (!material_mips_initialized)
            {
                VkImageMemoryBarrier b{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER };
                b.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
                b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                b.oldLayout = VK_IMAGE_LAYOUT_PREINITIALIZED;
                b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
                b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                b.image = material_mips.image;
                b.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 3, 0, 1 };
                vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
                material_mips_initialized = true;
            }
            std::array<VkClearValue, 4> clear{};
            clear[3].depthStencil = { cutout_bias ? .5f : coplanar ? 0.f : 1.f, 0 };
            if (multiply_decal)
                clear[0].color = {
                    { .2f, .3f, .4f, 1.f }
                };
            if (local)
                clear[0].color = {
                    { .1f, .1f, .1f, 1.f }
                };
            if (distortion_mask)
                clear[0].color = {
                    { 127.f / 255.f, 127.f / 255.f, 0.f, 127.f / 255.f }
                };
            VkRenderPassBeginInfo rp{ VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO };
            rp.renderPass = render_pass;
            rp.framebuffer = framebuffer;
            rp.renderArea.extent = { 1, 1 };
            rp.renderArea.extent.width = wide ? 128 : sprite ? 2 : 1;
            rp.renderArea.extent.height = scene_test ? 96 : sprite ? 2 : 1;
            rp.clearValueCount = 4;
            rp.pClearValues = clear.data();
            vkCmdBeginRenderPass(cmd, &rp, VK_SUBPASS_CONTENTS_INLINE);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
            const VkDescriptorSet draw_sets[]{ (weather || local) ? weather_set : set,
                local                                                  ? local_set :
                    weather                                            ? weather_environment_set :
                    skinned                                            ? pose_set :
                    (fragment == composite_ps || fragment == water_ps) ? composite_set :
                                                                         scene_set };
            const VkDescriptorSet forward_sets[]{ set, forward_set, direct_environment_set };
            const VkDescriptorSet tiled_sets[]{ weather_set, weather_environment_set, forward_set };
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_info.layout, 0, (forward || tiled) ? 3 : 2,
                tiled       ? tiled_sets :
                    forward ? forward_sets :
                              draw_sets,
                0, nullptr);
            VkDeviceSize offset{};
            vkCmdBindVertexBuffers(cmd, 0, 1, &vertices, &offset);
            vkCmdPushConstants(cmd, pipeline_info.layout, range.stageFlags, 0, weather ? 128 : sizeof(push), &push);
            if (skinned)
                vkCmdPushConstants(cmd, pipeline_info.layout, range.stageFlags, xray::render::vulkan::SKINNED_OBJECT_POSE_INDEX_OFFSET,
                    sizeof(object_pose_index), &object_pose_index);
            if (instanced)
                vkCmdBindVertexBuffers(cmd, 1, 1, &instance_buffer, &offset);
            vkCmdDraw(cmd, sprite ? 6 : 3, instanced ? 2 : 1, 0, 0);
            vkCmdEndRenderPass(cmd);
            std::array<VkBufferImageCopy, 3> copies{};
            for (uint32_t i = 0; i < 3; ++i)
            {
                copies[i].bufferOffset = i * (128 * 96) * 16;
                copies[i].imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                copies[i].imageSubresource.layerCount = 1;
                copies[i].imageExtent = { wide ? 128u : sprite ? 2u : 1u, scene_test ? 96u : sprite ? 2u : 1u, 1 };
            }
            for (uint32_t i = 0; i < 3; ++i)
                vkCmdCopyImageToBuffer(cmd, output[i].image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readback, 1, &copies[i]);
            VkBufferMemoryBarrier host{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER };
            host.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            host.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
            host.buffer = readback;
            host.size = 128 * 96 * 48;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 0, nullptr, 1, &host, 0, nullptr);
            check(vkEndCommandBuffer(cmd));
            VkSubmitInfo submit{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
            submit.commandBufferCount = 1;
            submit.pCommandBuffers = &cmd;
            check(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE));
            check(vkQueueWaitIdle(queue));
            std::array<std::array<float, 4>, 3> result{};
            void* data{};
            check(vkMapMemory(device, readback_memory, 0, VK_WHOLE_SIZE, 0, &data));
            for (unsigned i = 0; i < 3; ++i)
                std::memcpy(result[i].data(), static_cast<uint8_t*>(data) + i * (128 * 96) * 16, 16);
            if (scene_test)
                std::memcpy(scene_pixels.data(), data, sizeof(scene_pixels));
            if (wide)
                std::memcpy(last_ui_pixels.data(), data, sizeof(last_ui_pixels));
            if (sprite)
                std::memcpy(sprite_pixels.data(), data, sizeof(sprite_pixels));
            vkUnmapMemory(device, readback_memory);
            vkDestroyPipeline(device, pipeline, nullptr);
            return result;
        };
        Push push{};
        for (int i = 0; i < 16; ++i)
            push.mvp[i] = (i % 5 == 0 ? 1.f : 0.f);
        for (int index : { 0, 5, 8, 13, 16, 21, 26 })
            push.matrices[index] = 1.f;
        push.scale = 1;
        push.modes[3] = 1;
        push.factors[1] = 1;
        const auto forward_color = execute(forward_fragment, push, false, forward_vertex);
        near(forward_color[0][0], pixels[0][0] * .96f, "forward object receives light 32 beyond old camera-dependent first-16 cutoff");
        near(forward_color[0][1], pixels[0][1] * .96f, "forward object receives light 63");
        near(forward_color[0][2], 0.f, "forward object unlit channel");
        const auto tiled_draw = [&](bool include_last, bool distant = false, bool far_eye = false)
        {
            forward_data.viewport[3] = 1.f / 16.f;
            forward_data.tiles = {};
            forward_data.tiles.rectangle(32, 16, 0, 0, 1, 1);
            forward_data.tiles.rectangle(63, 16, include_last ? 0u : 16u, 0, 17, 1);
            forward_data.fog_end_camera[3] = far_eye ? 512.f : 0.f;
            forward_data.tiles.sphere(32, far_eye ? 510.f : 2.f, 10.f);
            forward_data.tiles.sphere(63, distant ? 128.f : (far_eye ? 510.f : 2.f), 10.f);
            forward_data.tiles.finish();
            check(vkMapMemory(device, forward_memory, 0, VK_WHOLE_SIZE, 0, &mapped));
            std::memcpy(mapped, &forward_data, sizeof(forward_data));
            vkUnmapMemory(device, forward_memory);
            return execute(forward_fragment, push, false, forward_vertex);
        };
        auto both = tiled_draw(true);
        for (unsigned c = 0; c < 3; ++c)
            near(both[0][c], forward_color[0][c], "Forward+ matches linear lighting");
        auto last_shell = tiled_draw(true, false, true);
        for (unsigned c = 0; c < 3; ++c)
            near(last_shell[0][c], forward_color[0][c], "Forward+ reads the last shell from both mask words");
        auto near_only = tiled_draw(true, true);
        near(near_only[0][0], forward_color[0][0], "Forward+ retains a light around the eye");
        near(near_only[0][1], 0.f, "Forward+ rejects a distant shell in the same tile");
        auto one = tiled_draw(false);
        near(one[0][0], forward_color[0][0], "Forward+ keeps the first visible tile");
        near(one[0][1], 0.f, "Forward+ skips light 63 outside its tile");
        // A primary opaque material must shade from world coordinates with
        // no G-buffer inputs, including the high word of the ownership mask.
        {
            forward_data.opaque_points[1] = 1u | (1u << 31);
            forward_data.fog_end_camera[3] = 2.f;
            const auto primary = [&](VkShaderModule shader = VK_NULL_HANDLE)
            {
                check(vkMapMemory(device, forward_memory, 0, VK_WHOLE_SIZE, 0, &mapped));
                std::memcpy(mapped, &forward_data, sizeof(forward_data));
                vkUnmapMemory(device, forward_memory);
                return execute(shader ? shader : primary_fragment, push, false, forward_vertex)[0];
            };
            const auto check_specialized_material = [&]
            {
                const auto mode = forward_data.receiver_mode();
                assert(mode != ForwardReceiverMode::Full);
                const auto reference = primary();
                const VkSpecializationMapEntry entry{ static_cast<uint32_t>(mode), 0, sizeof(VkBool32) };
                constexpr VkBool32 effects = VK_FALSE;
                const VkSpecializationInfo variant{ 1, &entry, sizeof(effects), &effects };
                material_specialization = &variant;
                const auto specialized = primary();
                material_specialization = nullptr;
                for (unsigned i = 0; i < 4; ++i)
                    near(specialized[i], reference[i], "Forward+ receiver specialization preserves material lighting");
            };
            check_specialized_material();
            const auto first = primary();
            near(first[0], forward_color[0][0], "primary Forward+ receives light 32");
            near(first[1], 0.f, "primary Forward+ rejects a neighboring tile");
            forward_data.receiver_options[1] = 3.f;
            near(primary()[0], 1.f, "Forward+ visibility probe without shadows");
            forward_data.receiver_options[1] = 4.f;
            near(primary()[2], 1.f, "Forward+ object has no static lightmap");
            forward_data.receiver_options[1] = 5.f;
            near(primary()[0], pixels[0][0], "Forward+ albedo probe bypasses lighting");
            forward_data.receiver_options[1] = 0.f;
            // The object transform in the vertex push constants contains rotation only.
            // Translate the camera and light together, leaving screen coverage unchanged.
            forward_data.inverse_view_projection[12] = forward_data.fog_end_camera[1] = 100.f;
            near(primary()[0], 0.f, "translated object leaves the original light");
            forward_data.local[32].position_range[0] = 100.f;
            near(primary()[0], first[0], "translated object receives its world-space light");
            forward_data.local[32].position_range[0] = 0.f;
            forward_data.inverse_view_projection[12] = forward_data.fog_end_camera[1] = 0.f;
            // Exercise the first bit beyond the uniform mask and the high bit of the next block.
            for (unsigned block : { 0u, 1u })
            {
                auto& page = overflow[block];
                const uint32_t slot = block ? 63u : 0u;
                page.lights[slot] = forward_data.local[block ? 32 : 63];
                page.tiles.rectangle(slot, 16, 0, 0, 16, 16);
                page.tiles.sphere(slot, 0.f, 10.f);
                page.lights[31] = forward_data.local[63];
                page.tiles.rectangle(31, 16, 0, 0, 16, 16);
                page.tiles.sphere(31, 500.f, 1.f);
                page.lights[32] = forward_data.local[63];
                page.tiles.rectangle(32, 16, 16, 0, 32, 16);
                page.tiles.sphere(32, 0.f, 10.f);
                page.tiles.finish();
            }
            check(vkMapMemory(device, extra_memory, 0, VK_WHOLE_SIZE, 0, &mapped));
            std::memcpy(mapped, overflow.data(), sizeof(overflow));
            vkUnmapMemory(device, extra_memory);
            forward_data.extra_blocks = 1;
            const auto second = primary();
            near(second[0], first[0], "overflow preserves the first 64 lights");
            near(second[1], forward_color[0][1], "light 64 respects tile and distance masks");
            forward_data.extra_blocks = 2;
            const auto third = primary();
            check_specialized_material();
            const auto blended = primary(transparent_fragment);
            near(blended[0], third[0], "transparent receiver includes light 191");
            near(blended[1], third[1], "transparent receiver includes light 64");
            near(third[0], 2.f * first[0], "light 191 adds to the first block");
            near(third[1], second[1], "overflow rejects unrelated tiles and shells");
            forward_data.extra_blocks = 0;
            near(primary()[1], 0.f, "shorter light list ignores stale storage");
            forward_data.tiles = {};
            for (unsigned index : { 32u, 63u })
            {
                forward_data.tiles.rectangle(index, 16, 0, 0, 1, 1);
                forward_data.tiles.sphere(index, 0.f, 10.f);
            }
            forward_data.tiles.finish();
            forward_data.opaque_points[1] = 1u << 31;
            auto& spot = forward_data.local[63];
            spot.color_type[3] = 1.f;
            spot.direction_cone[2] = -1.f;
            spot.direction_cone[3] = .8f;
            const auto inside = primary();
            near(inside[0], 0.f, "primary Forward+ excludes lights owned by separate passes");
            near(inside[1], forward_color[0][1], "primary Forward+ receives spot 63");
            auto& lens = forward_data.projectors[63];
            lens[0] = 1.f;
            lens[3] = 1.f;
            forward_data.receiver_effects = XRAY_VK_FORWARD_PROJECTION;
            near(primary()[1], .25f * inside[1], "projected spot samples red channel");
            near(primary(transparent_fragment)[1], .25f * inside[1], "transparent projected spot");
            auto projection_region = tent_region;
            projection_region.imageSubresource.baseArrayLayer = 1;
            upload_optimal_image(memory, queue, commands, cmd, local_atlas.image, 1, 6, tent_pixels, { projection_region }, VK_IMAGE_LAYOUT_GENERAL);
            lens[3] = 2.f;
            near(primary()[1], .75f * inside[1], "projected spot selects its own layer");
            check_specialized_material();
            forward_data.receiver_effects |= XRAY_VK_FORWARD_AO;
            check_specialized_material();
            forward_data.receiver_effects = XRAY_VK_FORWARD_PROJECTION;
            spot.position_range[0] = .8f;
            spot.direction_cone[3] = .4f;
            lens[0] = 0.f;
            lens[1] = 3.f;
            near(primary()[1], 0.f, "projector rejects coordinates beyond the image");
            spot.position_range[0] = 0.f;
            spot.direction_cone[3] = .8f;
            lens[3] = 0.f;
            near(primary()[1], inside[1], "spot without projection stays unmodulated");
            auto& caster = direct_shadows.slots[23];
            caster.parameters[2] = 1.f;
            caster.tiles[0][2] = 8;
            caster.matrices[0][14] = .5f;
            caster.matrices[0][15] = 1.f;
            forward_data.receiver_effects = XRAY_VK_FORWARD_LOCAL_SHADOW;
            spot.color_type[3] = 25.f;
            write_shadows();
            near(primary()[1], 0.f, "Forward+ dynamic spot caster in last slot");
            near(primary(transparent_fragment)[1], 0.f, "transparent dynamic spot shadow");
            caster.tiles[0][3] = ~0;
            write_shadows();
            near(primary()[1], inside[1], "Forward+ cached face ignores stale dynamic depth");
            caster.tiles[0][3] = 0;
            caster.matrices[0][12] = -.99f;
            write_shadows();
            near(primary()[1], 0.f, "Forward+ spot PCF at tile edge");
            upload_optimal_image(memory, queue, commands, cmd, local_atlas.image, 1, 6, tent_pixels, { tent_region }, VK_IMAGE_LAYOUT_GENERAL);
            caster.tiles[0][0] = caster.tiles[0][1] = 2;
            caster.tiles[0][2] = 4;
            caster.matrices[0][12] = 0.f;
            write_shadows();
            near(primary()[1], inside[1] * (9.f / 16.f), "Forward+ full 4x4 shadow tent");
            // Both axes straddle the tile boundary. The two central lit
            // texels receive weights 0.75 along X and 1.5 along Y.
            for (float x : { -.875f, .875f })
                for (float y : { -.625f, .625f })
                {
                    caster.matrices[0][12] = x;
                    caster.matrices[0][13] = y;
                    write_shadows();
                    near(primary()[1], inside[1] * (9.f / 128.f), "Forward+ fractional shadow tent at atlas corner");
                }
            caster.matrices[0][13] = 0.f;
            caster.tiles[0][0] = caster.tiles[0][1] = 3;
            caster.tiles[0][2] = 2;
            caster.matrices[0][12] = -.99f;
            write_shadows();
            near(primary()[1], inside[1], "Forward+ clamps PCF before adjacent dark tile");
            upload_solid_cube(memory, queue, commands, cmd, local_atlas, { .25f, 0, 0, 1 }, VK_IMAGE_LAYOUT_GENERAL);
            spot.color_type[3] = -24.f;
            caster.tiles[5][2] = 8;
            caster.matrices[5][14] = .5f;
            caster.matrices[5][15] = 1.f;
            write_shadows();
            near(primary()[1], 0.f, "Forward+ point receiver selects negative Z face");
            caster.matrices[5][14] = .15f;
            write_shadows();
            near(primary()[1], inside[1], "Forward+ point receiver in front of caster");
            spot.color_type[3] = 1.f;
            forward_data.receiver_effects = 0;
            spot.direction_cone[2] = 1.f;
            near(primary()[1], 0.f, "primary Forward+ rejects backward spot");
            forward_data.ambient_color[0] = .25f;
            forward_data.sun_color_count[2] = .5f;
            forward_data.fog_plane[3] = .5f;
            forward_data.fog_color_start[1] = .6f;
            push.factors[2] = .125f;
            const auto fogged = primary();
            near(fogged[0], pixels[0][0] * .1875f, "primary Forward+ ambient plus emission");
            near(fogged[1], pixels[0][1] * .0625f + .3f, "primary Forward+ fog");
            near(fogged[2], pixels[0][2] * .3125f, "primary Forward+ direct sunlight");
            push.factors[2] = 0.f;
            forward_data.fog_plane[3] = 1.f;
            forward_data.ambient_color[0] = 1.f;
            forward_data.sun_color_count[2] = 0.f;
            push.modes[2] = 2.f;
            const auto packed = primary();
            near(packed[0], pixels[0][0] * (1.f - pixels[19][0]) * pixels[19][2], "primary Forward+ packed metallic and occlusion");
            spot.direction_cone[2] = -1.f;
            const float metal = pixels[19][0], roughness = pixels[19][1];
            const float f0 = .04f * (1.f - metal) + pixels[0][1] * metal;
            const float a = roughness * roughness;
            const float expected = ((1.f - f0) * (1.f - metal) * pixels[0][1] + f0 / (4.f * a * a)) / 3.14159265f * .96f;
            near(primary()[1], expected, "primary Forward+ HDR spot BRDF at normal incidence");
            spot.color_type[1] = 4.f;
            forward_data.opaque_points[1] |= 1u;
            if (primary()[1] <= 1.f)
                throw std::runtime_error("direct lighting clips HDR spot");
            forward_data.opaque_points[1] = 1u << 31;
            spot.color_type[1] = 1.f;
            push.modes[2] = 0.f;
            forward_data.ambient_color[0] = 0.f;
            forward_data.hemi_color[0] = .25f;
            forward_data.hemi_color[3] = 1.f;
            push.matrices[10] = pack_model_hemi(1.f, 1.f);
            near(primary()[0], pixels[0][0] * .8f * .8f, "primary Forward+ environment diffuse");
            forward_data.ambient_color[3] = 1.f;
            near(primary()[0], pixels[0][0] * .8f * .8f, "primary Forward+ shared environment diffuse");
            push.matrices[10] = 0.f;

            // Isolate indirect red, local green and direct sun blue. Feed the
            forward_data.hemi_color[3] = 0.f;
            forward_data.ambient_color[0] = 2.f;
            forward_data.sun_color_count[2] = 3.f;
            forward_data.opaque_points[1] |= 1u;
            forward_data.local[32].color_type[0] = 0.f;
            constexpr uint32_t both_effects = XRAY_VK_FORWARD_AO | XRAY_VK_FORWARD_SUN_SHADOW;
            // Direct shading must retain all three independent contributions
            // without a decoder, even when both receiver effects are active.
            forward_data.receiver_effects = both_effects;
            forward_data.sun_projection[15] = 1.f;
            for (float filter : { -1.f, 0.f, 1.f })
            {
                forward_data.ao_settings[2] = filter;
                forward_data.sun_projection[14] = .125f;
                const auto lit = primary();
                near(lit[0], .5f, "direct ambient red");
                near(lit[1], .4f * .96f, "direct spot green");
                near(lit[2], 1.8f, "direct sun HDR blue");
                forward_data.rain_offset[3] = 1.f;
                const auto resolved = primary();
                near(resolved[0], lit[0], "screen visibility preserves ambient");
                near(resolved[2], lit[2] * .25f, "resolved screen visibility attenuates the sun");
                forward_data.rain_offset[3] = 0.f;
                forward_data.sun_projection[14] = .375f;
                const auto shaded = primary();
                check_specialized_material();
                near(shaded[0], lit[0], "sun shadow preserves environment");
                near(shaded[1], lit[1], "sun shadow preserves spot");
                near(shaded[2], 0.f, "direct sun depth comparison");
            }
            forward_data.receiver_options[3] = 1.f;
            for (auto& tap : forward_data.ao_offsets)
                tap = { 1, 0, 2, 0 };
            for (int mode : { 1, 3 })
            {
                forward_data.ao_settings[1] = float(mode);
                const auto blocked = primary();
                check_specialized_material();
                if (blocked[0] >= .49f || blocked[0] < .099f)
                    throw std::runtime_error("direct occlusion did not attenuate ambient light");
                near(blocked[1], .4f * .96f, "direct occlusion preserves local contribution");
            }
            forward_data.receiver_options[3] = 0.f;
            forward_data.sun_projection[14] = .125f;
        }
        // Binding 1 deliberately clamps lightmaps to mip zero; base and normal
        // textures must still repeat and select coarse mips with distance.
        {
            const auto saved_triangle = triangle;
            const auto saved_images = images;
            auto sampler_config = sampler_info;
            sampler_config.maxLod = VK_LOD_CLAMP_NONE;
            VkSampler material_sampler{};
            check(vkCreateSampler(device, &sampler_config, nullptr, &material_sampler));
            sampler_config.maxLod = 0;
            sampler_config.addressModeU = sampler_config.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            VkSampler lightmap_sampler{};
            check(vkCreateSampler(device, &sampler_config, nullptr, &lightmap_sampler));
            images[0] = { material_sampler, material_mips.view, VK_IMAGE_LAYOUT_GENERAL };
            images[1].sampler = lightmap_sampler;
            images[15] = { material_sampler, material_mips.view, VK_IMAGE_LAYOUT_GENERAL };
            for (unsigned i : { 3u, 4u, 5u, 6u })
                images[i] = { material_sampler, material_mips.view, VK_IMAGE_LAYOUT_GENERAL };
            for (unsigned i : { 0u, 1u, 3u, 4u, 5u, 6u, 15u })
                vkUpdateDescriptorSets(device, 1, &writes[i], 0, nullptr);
            for (auto& v : triangle)
                v.uv[0] = 1.125f, v.uv[1] = .125f;
            check(vkMapMemory(device, vertex_memory, 0, VK_WHOLE_SIZE, 0, &mapped));
            std::memcpy(mapped, triangle.data(), sizeof(triangle));
            vkUnmapMemory(device, vertex_memory);
            near(execute(flat, push)[0][0], .2f, "base texture repeats independently of clamped lightmap");
            near(execute(terrain, push)[0][0], .08f, "terrain base and four detail maps repeat instead of sampling black borders");
            triangle = saved_triangle;
            for (auto& v : triangle)
            {
                v.uv[0] *= 8;
                v.uv[1] *= 8;
            }
            check(vkMapMemory(device, vertex_memory, 0, VK_WHOLE_SIZE, 0, &mapped));
            std::memcpy(mapped, triangle.data(), sizeof(triangle));
            vkUnmapMemory(device, vertex_memory);
            near(execute(flat, push)[0][0], .9f, "base texture uses coarse mip independently of lightmap mip zero");
            auto normal_push = push;
            normal_push.modes[2] = 1;
            if (execute(flat, normal_push)[1][0] < .6f)
                throw std::runtime_error("normal map incorrectly sampled lightmap mip zero");
            images = saved_images;
            for (unsigned i : { 0u, 1u, 3u, 4u, 5u, 6u, 15u })
                vkUpdateDescriptorSets(device, 1, &writes[i], 0, nullptr);
            triangle = saved_triangle;
            check(vkMapMemory(device, vertex_memory, 0, VK_WHOLE_SIZE, 0, &mapped));
            std::memcpy(mapped, triangle.data(), sizeof(triangle));
            vkUnmapMemory(device, vertex_memory);
            vkDestroySampler(device, material_sampler, nullptr);
            vkDestroySampler(device, lightmap_sampler, nullptr);
        }
        // Singular level frames use the uploaded geometric normal rather
        // than a UV derivative frame that changes with the view projection.
        const auto prepared_triangle = triangle;
        for (auto& v : triangle)
            for (unsigned axis = 0; axis < 4; ++axis)
                v.static_tangent[axis] = v.static_bitangent[axis] = 0;
        check(vkMapMemory(device, vertex_memory, 0, VK_WHOLE_SIZE, 0, &mapped));
        std::memcpy(mapped, triangle.data(), sizeof(triangle));
        vkUnmapMemory(device, vertex_memory);
        auto level_normal_push = push;
        level_normal_push.modes[2] = 1;
        for (float angle : { -.4f, 0.f, .4f })
        {
            auto camera = level_normal_push;
            camera.mvp[0] = camera.mvp[10] = std::cos(angle);
            camera.mvp[2] = -std::sin(angle);
            camera.mvp[8] = std::sin(angle);
            camera.mvp[14] = .5f;
            auto level = execute(flat, camera);
            near(level[1][0], .5f, "singular level normal X is camera independent");
            near(level[1][1], .5f, "singular level normal Y is camera independent");
            near(level[1][2], 1.f, "singular level normal Z is camera independent");
        }
        triangle = prepared_triangle;
        check(vkMapMemory(device, vertex_memory, 0, VK_WHOLE_SIZE, 0, &mapped));
        std::memcpy(mapped, triangle.data(), sizeof(triangle));
        vkUnmapMemory(device, vertex_memory);
        // An authored frame rotated relative to the UV gradients must survive
        // GPU skinning, world rotation and changes to fragment material data.
        auto character_push = push;
        character_push.modes[0] = 0;
        character_push.modes[2] = 1;
        const auto saved_normal = pixels[15];
        fill(memory, input[15], { .8f, .5f, .9f, 1 });
        auto character_fragment = module("skinned_opaque.ps.spv");
        for (unsigned links = 1; links <= 4; ++links)
        {
            auto character_vertex = module("skinned_" + std::to_string(links) + ".vs.spv");
            auto character = execute(character_fragment, character_push, false, character_vertex, false, true);
            near(character[1][0], .5f, "authored character tangent X");
            near(character[1][1], .8f, "authored character tangent Y");
            near(character[1][2], .9f, "authored character tangent Z");
            character_push.modes[3] = 2;
            character_push.factors[0] = .7f;
            auto changed = execute(character_fragment, character_push, false, character_vertex, false, true);
            for (unsigned c = 0; c < 3; ++c)
                near(changed[1][c], character[1][c], "material constants do not overwrite model transform");
            vkDestroyShaderModule(device, character_vertex, nullptr);
        }
        // Singular UV frames keep a geometric normal in every skin mode.
        const auto authored_triangle = triangle;
        for (auto& v : triangle)
            for (unsigned axis = 0; axis < 3; ++axis)
                v.tangent[axis] = v.bitangent[axis] = 0;
        check(vkMapMemory(device, vertex_memory, 0, VK_WHOLE_SIZE, 0, &mapped));
        std::memcpy(mapped, triangle.data(), sizeof(triangle));
        vkUnmapMemory(device, vertex_memory);
        for (unsigned links = 1; links <= 4; ++links)
        {
            auto vertex = module("skinned_" + std::to_string(links) + ".vs.spv");
            auto fallback = execute(character_fragment, character_push, false, vertex, false, true);
            near(fallback[1][0], .5f, "missing frame geometric X");
            near(fallback[1][1], .5f, "missing frame geometric Y");
            near(fallback[1][2], 1.f, "missing frame geometric Z");
            for (float angle : { -.4f, .2f, .5f })
            {
                auto camera = character_push;
                camera.mvp[0] = camera.mvp[5] = std::cos(angle);
                camera.mvp[1] = std::sin(angle);
                camera.mvp[4] = -std::sin(angle);
                auto turned = execute(character_fragment, camera, false, vertex, false, true);
                for (unsigned axis = 0; axis < 3; ++axis)
                    near(turned[1][axis], fallback[1][axis], "singular model normal is camera independent");
            }
            vkDestroyShaderModule(device, vertex, nullptr);
        }
        for (auto& v : triangle)
        {
            v.tangent[0] = v.tangent[1] = v.bitangent[0] = v.bitangent[1] = 0;
            v.tangent[2] = 1;
            v.bitangent[2] = 2;
        }
        check(vkMapMemory(device, vertex_memory, 0, VK_WHOLE_SIZE, 0, &mapped));
        std::memcpy(mapped, triangle.data(), sizeof(triangle));
        vkUnmapMemory(device, vertex_memory);
        for (unsigned links = 1; links <= 4; ++links)
        {
            auto vertex = module("skinned_" + std::to_string(links) + ".vs.spv");
            auto fallback = execute(character_fragment, character_push, false, vertex, false, true);
            near(fallback[1][0], .5f, "collapsed frame keeps geometric X");
            near(fallback[1][2], 1.f, "collapsed frame keeps geometric Z");
            vkDestroyShaderModule(device, vertex, nullptr);
        }
        triangle = authored_triangle;
        check(vkMapMemory(device, vertex_memory, 0, VK_WHOLE_SIZE, 0, &mapped));
        std::memcpy(mapped, triangle.data(), sizeof(triangle));
        vkUnmapMemory(device, vertex_memory);
        const float rotated_rows[]{ 0, 0, 1, -1, 0, 1, 0, 0, -1, 0, 0, 0 };
        object_data = model_pose_constants(rotated_rows, nullptr);
        std::copy(object_data.begin(), object_data.end(), pose_data.begin() + 16);
        write_pose();
        auto character_vertex = module("skinned_1.vs.spv");
        auto rotated = execute(character_fragment, character_push, false, character_vertex, false, true);
        near(rotated[1][0], .9f, "character normal world rotation X");
        near(rotated[1][1], .8f, "character normal world rotation Y");
        near(rotated[1][2], .5f, "character normal world rotation Z");
        // A spare zero matrix must not change shader output when only the descriptor range grows.
        pose_info.range = sizeof(pose_data);
        vkUpdateDescriptorSets(device, 1, &pose_write, 0, nullptr);
        const auto padded_pose = execute(character_fragment, character_push, false, character_vertex, false, true);
        for (size_t attachment = 0; attachment < rotated.size(); ++attachment)
            for (size_t channel = 0; channel < rotated[attachment].size(); ++channel)
                near(padded_pose[attachment][channel], rotated[attachment][channel], "skinned pose ignores descriptor padding");
        vkDestroyShaderModule(device, character_vertex, nullptr);
        vkDestroyShaderModule(device, character_fragment, nullptr);
        fill(memory, input[15], saved_normal);
        // Forward decal at exactly the stored floor depth. LESS would reject
        // every pixel, leaving the clear color instead of the paper texture.
        auto paper_fragment = module("world_set_blended.ps.spv");
        auto paper = execute(paper_fragment, push, false, VK_NULL_HANDLE, false, false, true);
        near(paper[0][0], pixels[0][0] * triangle[0].baked[0], "coplanar paper decal survives floor depth");
        vkDestroyShaderModule(device, paper_fragment, nullptr);
        // Wallmark Lua uses simple.ps: zero baked COLOR must not erase alpha.
        const auto paper_vertices = triangle;
        for (auto& v : triangle)
            std::fill_n(v.baked, 4, 0.f);
        check(vkMapMemory(device, vertex_memory, 0, VK_WHOLE_SIZE, 0, &mapped));
        std::memcpy(mapped, triangle.data(), sizeof(triangle));
        vkUnmapMemory(device, vertex_memory);
        auto generic_paper = module("world_set_blended.ps.spv");
        auto hidden_paper = execute(generic_paper, push, false, VK_NULL_HANDLE, false, false, true);
        near(hidden_paper[0][0], 0.f, "old generic SET erases the zero-COLOR decal");
        vkDestroyShaderModule(device, generic_paper, nullptr);
        auto simple_paper = module("wallmark_blended.ps.spv");
        auto visible_paper = execute(simple_paper, push, false, VK_NULL_HANDLE, false, false, true);
        near(visible_paper[0][0], .5f + (pixels[0][0] - .5f) * pixels[0][3], "wallmark modulates receiver without baked RGB");
        vkDestroyShaderModule(device, simple_paper, nullptr);
        triangle = paper_vertices;
        check(vkMapMemory(device, vertex_memory, 0, VK_WHOLE_SIZE, 0, &mapped));
        std::memcpy(mapped, triangle.data(), sizeof(triangle));
        vkUnmapMemory(device, vertex_memory);
        // Static model rotation also lives outside fragment material bytes.
        auto object_vertex = module("object_opaque.vs.spv"), object_fragment = module("object_opaque.ps.spv");
        auto object_push = push;
        const auto object_quaternion = model_rotation_quaternion(rotated_rows);
        std::copy(object_quaternion.begin(), object_quaternion.end(), object_push.rotation);
        object_push.matrices[2] = pack_model_hemi(.2f, .8f);
        object_push.matrices[6] = pack_model_hemi(.4f, .6f);
        object_push.matrices[10] = pack_model_hemi(.5f, .7f);
        for (const char* name : { "object_wallmark_blended.ps.spv", "skinned_object_wallmark_blended.ps.spv" })
        {
            auto mark = module(name);
            auto params = object_push;
            for (float remaining : { 1.f, .5f, 0.f })
            {
                params.threshold = remaining;
                const auto decal = execute(mark, params, false, object_vertex);
                for (unsigned channel = 0; channel < 3; ++channel)
                    near(decal[0][channel], .5f + (pixels[0][channel] - .5f) * pixels[0][3] * remaining,
                        "impact fades to the neutral multiply factor");
            }
            vkDestroyShaderModule(device, mark, nullptr);
        }
        auto object_result = execute(object_fragment, object_push, false, object_vertex);
        near(object_result[1][3], .875f + .125f * .2f, "packed hemi survives static rotation/material block");
        near(object_result[1][0], 1.f, "static model normal rotation X");
        near(object_result[1][2], .5f, "static model normal rotation Z");
        fill(memory, input[19], { .8f, .25f, .4f, 1.f });
        auto pbr_push = object_push;
        pbr_push.modes[2] = 2.f;
        const auto pbr_result = execute(object_fragment, pbr_push, false, object_vertex);
        near(pbr_result[2][0], .25f, "PBR roughness from packed green channel");
        near(pbr_result[2][1], .8f, "PBR metallic from packed red channel");
        near(pbr_result[2][2], .4f, "PBR occlusion from packed blue channel");
        near(pbr_result[1][3], .82f + .05f * .2f, "PBR dynamic hemisphere marker");
        fill(memory, input[19], pixels[19]);
        object_push.modes[3] = 3;
        object_push.factors[0] = .8f;
        auto object_changed = execute(object_fragment, object_push, false, object_vertex);
        for (unsigned c = 0; c < 3; ++c)
            near(object_changed[1][c], object_result[1][c], "static material data cannot alter rotation");
        // Feed an authored build.lights record through the real object shader.
        // Camera depth must not remove the same object's local hemi term.
        std::array<uint8_t, 104> baked_light{};
        const auto put_float = [&](size_t offset, float value)
        {
            std::memcpy(baked_light.data() + offset, &value, 4);
        };
        baked_light[0] = 1;
        for (unsigned axis = 0; axis < 3; ++axis)
            put_float(4 + 4 * axis, 1);
        put_float(16, 5);
        put_float(40, 10);
        put_float(48, .01f);
        put_float(52, 2);
        put_float(56, .1f);
        xr_vector<xray::render::vulkan::VulkanLightSnapshot> baked_sources;
        xr_string baked_error;
        if (!xray::render::vulkan::decode_level_lights({ baked_light.data(), baked_light.size() }, true, baked_sources, baked_error))
            throw std::runtime_error(baked_error.c_str());
        const float no_environment[]{ 0, 0, 0 };
        const auto object_light = xray::render::vulkan::evaluate_object_lighting({ 0, 0, 0 }, no_environment, no_environment, no_environment,
            xray::render::vulkan::VulkanTraceAll, baked_sources);
        object_push.matrices[2] = pack_model_hemi(object_light.hemi_cube[0], object_light.hemi_cube[3]);
        for (float depth : { .1f, .8f })
        {
            object_push.mvp[14] = depth;
            const auto lit_object = execute(object_fragment, object_push, false, object_vertex);
            near(lit_object[1][3], .875f + .125f * .563f, "authored local hemi reaches object at near/far camera depth");
        }
        vkDestroyShaderModule(device, object_vertex, nullptr);
        vkDestroyShaderModule(device, object_fragment, nullptr);
        // GL level wallmarks sample their texture without baked vertex color.
        // A neutral 0.5 border must stay neutral even with black COLOR0 and
        // alpha=1; otherwise multiply-2x draws a dark rectangle around fire.
        const auto before_decal = triangle;
        const auto before_decal_texture = pixels[0];
        fill(memory, input[0], { .5f, .5f, .5f, 1 });
        for (auto& v : triangle)
        {
            v.baked[0] = v.baked[1] = v.baked[2] = 0;
            v.baked[3] = 1;
        }
        check(vkMapMemory(device, vertex_memory, 0, VK_WHOLE_SIZE, 0, &mapped));
        std::memcpy(mapped, triangle.data(), sizeof(triangle));
        vkUnmapMemory(device, vertex_memory);
        auto decal_shader = module("wallmark_multiply_2x.ps.spv");
        const auto decal = execute(decal_shader, push);
        for (unsigned c = 0; c < 3; ++c)
            near(decal[0][c], .5f, "level decal neutral border ignores baked COLOR0");
        const auto neutral_floor = execute(decal_shader, push, false, VK_NULL_HANDLE, false, false, false, true);
        for (unsigned c = 0; c < 3; ++c)
            near(neutral_floor[0][c], .2f + float(c) * .1f, "multiply decal border leaves lit floor unchanged");
        fill(memory, input[0], { .2f, .2f, .2f, 1 });
        const auto burned_floor = execute(decal_shader, push, false, VK_NULL_HANDLE, false, false, false, true);
        for (unsigned c = 0; c < 3; ++c)
            near(burned_floor[0][c], (.2f + float(c) * .1f) * .4f, "burn mark detail survives without a rectangular border");
        vkDestroyShaderModule(device, decal_shader, nullptr);
        triangle = before_decal;
        fill(memory, input[0], before_decal_texture);
        check(vkMapMemory(device, vertex_memory, 0, VK_WHOLE_SIZE, 0, &mapped));
        std::memcpy(mapped, triangle.data(), sizeof(triangle));
        vkUnmapMemory(device, vertex_memory);
        auto flat_result = execute(flat, push);
        near(flat_result[0][0], pixels[0][0], "base.R");
        near(flat_result[0][1], pixels[0][1], "static albedo does not multiply packed vertex light twice");
        near(flat_result[0][3], pixels[1][1], "lightmap sun channel G");
        near(flat_result[1][3], pixels[1][3] * .75f, "lightmap hemi channel A");
        push.modes[3] = 2.f;
        push.factors[0] = .5f;
        auto material = execute(flat, push);
        near(material[2][1], 2.5f / 3.f, "material class and weight in surface G");
        push.modes[3] = 1.f;
        push.factors[0] = 0.f;
        push.modes[0] = 2;
        auto bump = execute(flat, push);
        near(bump[2][0], pixels[7][0] * pixels[7][0], "bump gloss red");
        near(bump[2][3], pixels[8][2], "bump auxiliary height blue");
        fill(memory, input[7], { .5f, .5f, .5f, .5f });
        fill(memory, input[8], { .5f, .5f, .5f, .5f });
        const auto neutral_bump = execute(flat, push);
        near(neutral_bump[1][0], .5f, "degenerate bump retains geometric normal X");
        near(neutral_bump[1][2], 1.f, "degenerate bump retains geometric normal Z");
        fill(memory, input[7], pixels[7]);
        fill(memory, input[8], pixels[8]);
        push.modes[2] = 1;
        auto normal = execute(flat, push);
        if (std::abs(normal[1][0] - bump[1][0]) < .02f)
            throw std::runtime_error("external normal slot 15 did not change output normal");
        // Distance/resolution change the magnitude of UV derivatives, but
        // must not change the tangent-space lighting for the same surface.
        for (auto& vertex : triangle)
            for (float& uv : vertex.uv)
                uv *= 0.00001f;
        check(vkMapMemory(device, vertex_memory, 0, VK_WHOLE_SIZE, 0, &mapped));
        std::memcpy(mapped, triangle.data(), sizeof(triangle));
        vkUnmapMemory(device, vertex_memory);
        auto distant_normal = execute(flat, push);
        for (unsigned channel = 0; channel < 3; ++channel)
            near(distant_normal[1][channel], normal[1][channel], "normal mapping at small UV derivatives");
        for (auto& vertex : triangle)
            for (float& uv : vertex.uv)
                uv *= 100000.f;
        check(vkMapMemory(device, vertex_memory, 0, VK_WHOLE_SIZE, 0, &mapped));
        std::memcpy(mapped, triangle.data(), sizeof(triangle));
        vkUnmapMemory(device, vertex_memory);
        // Authored object-space frames take precedence even if UV derivatives
        // reverse or collapse as the mesh changes distance/projected orientation.
        const auto saved_frame_vertices = triangle;
        for (auto& v : triangle)
        {
            v.static_tangent[1] = 127;
            v.static_bitangent[0] = -127;
        }
        auto upload_frame_vertices = [&]
        {
            check(vkMapMemory(device, vertex_memory, 0, VK_WHOLE_SIZE, 0, &mapped));
            std::memcpy(mapped, triangle.data(), sizeof(triangle));
            vkUnmapMemory(device, vertex_memory);
        };
        upload_frame_vertices();
        const auto authored_frame = execute(flat, push);
        for (auto& v : triangle)
            for (float& uv : v.uv)
                uv *= -.00001f;
        upload_frame_vertices();
        const auto changed_derivatives = execute(flat, push);
        for (unsigned axis = 0; axis < 3; ++axis)
            near(changed_derivatives[1][axis], authored_frame[1][axis], "static authored tangent ignores view derivatives");
        triangle = saved_frame_vertices;
        upload_frame_vertices();
        push.modes[2] = 0;
        push.modes[1] = 0;
        push.factors[2] = .18f;
        auto emissive = execute(flat, push);
        near(emissive[2][2], .18f, "material emissive channel");
        push.factors[2] = 0;
        auto detailed = execute(detail, push);
        near(detailed[0][0], pixels[0][0] * pixels[2][0] * 2.f, "detail RGB");
        near(detailed[2][0], pixels[7][0] * pixels[7][0] * pixels[2][3] * 2.f, "detail alpha gloss");
        push.modes[1] = 1;
        auto detail_bump = execute(detail, push);
        near(detail_bump[2][0], pixels[7][0] * pixels[7][0] * pixels[9][0] * 2.f, "detail bump gloss");
        images[10].imageView = input[8].view;
        vkUpdateDescriptorSets(device, 1, &writes[10], 0, nullptr);
        auto changed_detail_aux = execute(detail, push);
        if (std::abs(changed_detail_aux[1][0] - detail_bump[1][0]) < .005f && std::abs(changed_detail_aux[1][1] - detail_bump[1][1]) < .005f)
            throw std::runtime_error("detail bump auxiliary slot 10 did not change normal");
        images[10].imageView = input[10].view;
        vkUpdateDescriptorSets(device, 1, &writes[10], 0, nullptr);
        push.modes[0] = 0;
        push.modes[1] = 0;
        push.factors[3] = 15;
        Push flat_base = push;
        flat_base.modes[0] = 0;
        const auto limited = execute(terrain_flat, flat_base);
        const auto reference = execute(terrain_legacy, flat_base);
        for (unsigned attachment = 0; attachment < 3; ++attachment)
            for (unsigned channel = 0; channel < 4; ++channel)
                near(limited[attachment][channel], reference[attachment][channel], "terrain without base bump preserves all G-buffer channels");
        auto terrain_result = execute(terrain, push);
        const float weight_sum = pixels[2][0] + pixels[2][1] + pixels[2][2] + pixels[2][3];
        float terrain_red = 0, terrain_gloss = 0;
        for (int i = 0; i < 4; ++i)
        {
            const float weight = pixels[2][i] / weight_sum;
            terrain_red += pixels[3 + i][0] * weight;
            terrain_gloss += pixels[11 + i][0] * pixels[11 + i][0] * weight;
        }
        near(terrain_result[0][0], pixels[0][0] * 2.f * terrain_red, "terrain mask R/G/B/A slots");
        near(terrain_result[2][0], terrain_gloss, "terrain four bump gloss slots");
        near(terrain_result[1][3], pixels[0][3] * .75f, "terrain hemi comes from base alpha, not atlas lightmap");
        float terrain_height = 0;
        for (int i = 0; i < 4; ++i)
            terrain_height += pixels[16 + i][2] * pixels[2][i] / weight_sum;
        near(terrain_result[2][3], terrain_height, "terrain four auxiliary height slots");
        // EnvironmentParams has a distinct push layout: factor at 80,
        // surface modes at 96, surface factors at 112.
        Push environment = push;
        environment.modes[0] = .7f;
        environment.modes[1] = .4f;
        environment.modes[2] = .6f;
        environment.factors[0] = 0;
        environment.factors[1] = 0;
        environment.factors[2] = 0;
        environment.factors[3] = 1;
        auto multiply = execute(laemb_multiply, environment);
        for (unsigned c = 0; c < 3; ++c)
        {
            near(multiply[1][c], .5f, "LaEmB neutral normal multiplier");
            near(multiply[2][c], .5f, "LaEmB neutral surface multiplier");
        }
        auto reflected_2d = execute(laemb, environment);
        near(reflected_2d[0][0], pixels[1][0] + pixels[2][0] * .7f, "LaEmB environment 2D red");
        near(reflected_2d[0][1], pixels[1][1] + pixels[2][1] * .4f, "LaEmB environment 2D green");
        images[2].imageView = cube.view;
        vkUpdateDescriptorSets(device, 1, &writes[2], 0, nullptr);
        environment.factors[3] = 1;
        auto reflected_cube = execute(reflection, environment, true);
        near(reflected_cube[0][0], cube_pixel[0] * (1 - pixels[0][3]) + pixels[0][0] * pixels[0][3], "reflection cube red");
        near(reflected_cube[0][1], cube_pixel[1] * (1 - pixels[0][3]) + pixels[0][1] * pixels[0][3], "reflection cube green");
        images[2].imageView = input[2].view;
        vkUpdateDescriptorSets(device, 1, &writes[2], 0, nullptr);
        push.threshold = 200.f / 255.f;
        auto particle = execute(deferred_particle, push);
        near(particle[0][0], pixels[0][0] * .5f, "deferred particle tint red");
        near(particle[0][1], pixels[0][1] * .25f, "deferred particle tint green");
        near(particle[0][3], pixels[0][3], "deferred particle alpha");
        push.threshold = .9f;
        particle = execute(deferred_particle, push);
        near(particle[0][0], 0.f, "deferred particle cutout at higher alpha reference");
        // Transparent texels may retain bright RGB in particle atlases.
        // The desktop particle shader discards zero alpha before additive blending.
        fill(memory, input[0], { 1.f, .5f, 1.f, 0.f });
        auto transparent_add = execute(additive_particle, push);
        near(transparent_add[0][0], 0.f, "zero-alpha additive particle RGB must be discarded");
        auto transparent_world_set = execute(additive_world_set, push);
        near(transparent_world_set[0][0], .5f, "S_SET additive preserves its alpha-independent RGB semantics");
        fill(memory, input[0], pixels[0]);
        // The same RG distortion field must output sampled scene color,
        // irrespective of its retained RGB, instead of emitting yellow quads.
        fill(memory, input[0], { .8f, .7f, .1f, 1.f });
        Push distort = push;
        distort.threshold = 0;
        distort.scale = 1;
        distort.padding[0] = 1;
        auto refracted = execute(distort_ps, distort, false, distort_vs);
        for (unsigned channel = 0; channel < 3; ++channel)
            near(refracted[0][channel], pixels[3][channel], "distortion reads scene color, not vector RGB");
        near(refracted[0][3], .495f, "distortion weight uses atlas alpha and particle RGB");
        // A horizontal scene gradient makes the displacement itself visible
        // in readback, including its direction and the neutral 127/255 field.
        void* gradient{};
        check(vkMapMemory(device, input[3].memory, 0, VK_WHOLE_SIZE, 0, &gradient));
        VkImageSubresource gradient_subresource{ VK_IMAGE_ASPECT_COLOR_BIT, 0, 0 };
        VkSubresourceLayout gradient_layout{};
        vkGetImageSubresourceLayout(device, input[3].image, &gradient_subresource, &gradient_layout);
        for (unsigned x = 0; x < 128; ++x)
        {
            const float rgba[]{ float(x) / 127.f, .3f, .4f, 1.f };
            std::memcpy(static_cast<uint8_t*>(gradient) + gradient_layout.offset + x * sizeof(rgba), rgba, sizeof(rgba));
        }
        vkUnmapMemory(device, input[3].memory);
        fill(memory, input[0], { 127.f / 255.f, 127.f / 255.f, .1f, 1.f });
        auto neutral = execute(distort_ps, distort, false, distort_vs);
        near(neutral[0][0], 64.f / 127.f, "neutral distortion leaves the sampled scene coordinate unchanged");
        fill(memory, input[0], { 1.f, 127.f / 255.f, .1f, 1.f });
        auto shifted = execute(distort_ps, distort, false, distort_vs);
        near(shifted[0][0], 67.f / 127.f, "distortion offsets the scene sample to the right");
        fill(memory, input[0], { .8f, .7f, .1f, 0.f });
        auto no_distortion = execute(distort_ps, distort, false, distort_vs);
        near(no_distortion[0][0], 0.f, "zero-weight distortion is discarded");
        // Execute the actual UI stages with a deliberately purple/yellow
        // distortion atlas and a differently colored completed-menu snapshot.
        // The old path displayed the atlas itself. The fixed path samples scene.
        for (unsigned i = 0; i < triangle.size(); ++i)
        {
            triangle[i].position[0] = i == 1 ? 256.f : 0.f;
            triangle[i].position[1] = i == 2 ? 2.f : 0.f;
            for (float& tint : triangle[i].baked)
                tint = 1.f;
        }
        check(vkMapMemory(device, vertex_memory, 0, VK_WHOLE_SIZE, 0, &mapped));
        std::memcpy(mapped, triangle.data(), sizeof(triangle));
        vkUnmapMemory(device, vertex_memory);
        Push ui_push{};
        ui_push.mvp[0] = 128.f;
        ui_push.mvp[1] = 1.f;
        ui_push.mvp[3] = -1.f;
        fill(memory, input[0], { .8f, .1f, .9f, .5f });
        fill(memory, input[3], { .12f, .65f, .23f, 1.f }, 1, 128);
        auto menu = execute(ui_ps, ui_push, false, ui_vs);
        near(menu[0][0], .12f, "menu PP red comes from scene, not distortion atlas");
        near(menu[0][1], .65f, "menu PP green comes from scene");
        near(menu[0][2], .23f, "menu PP blue comes from scene");
        near(menu[0][3], 1.f, "menu PP replaces the scene sample");
        ui_push.mvp[3] = 1.f;
        auto ordinary_ui = execute(ui_ps, ui_push, false, ui_vs);
        near(ordinary_ui[0][0], .8f, "ordinary UI still draws its color texture");
        near(ordinary_ui[0][3], .5f, "ordinary UI retains alpha");
        ui_push.mvp[3] = -1.f;
        check(vkMapMemory(device, input[3].memory, 0, VK_WHOLE_SIZE, 0, &gradient));
        for (unsigned x = 0; x < 128; ++x)
        {
            const float c = x % 5 < 2 ? .8f : .05f;
            const float rgba[]{ c, c, c, 1 };
            std::memcpy(static_cast<uint8_t*>(gradient) + gradient_layout.offset + x * 16, rgba, 16);
        }
        vkUnmapMemory(device, input[3].memory);
        fill(memory, input[0], { 1.f, 0.f, .9f, .5f });
        execute(ui_ps, ui_push, false, ui_vs);
        for (unsigned x = 0; x < 128; ++x)
            near(last_ui_pixels[x][0], (x % 5 < 2 ? .8f : .05f) * 1.02f, "menu selector preserves every glyph-pattern coordinate");
        // Selection can change brightness slightly, but never shift labels.
        check(vkMapMemory(device, input[3].memory, 0, VK_WHOLE_SIZE, 0, &gradient));
        for (unsigned x = 0; x < 128; ++x)
        {
            const float rgba[]{ float(x) / 127.f, .3f, .4f, 1.f };
            std::memcpy(static_cast<uint8_t*>(gradient) + gradient_layout.offset + x * sizeof(rgba), rgba, sizeof(rgba));
        }
        vkUnmapMemory(device, input[3].memory);
        fill(memory, input[0], { 127.f / 255.f, 127.f / 255.f, .9f, 1.f });
        execute(ui_ps, ui_push, false, ui_vs);
        for (unsigned x = 0; x < 128; ++x)
            near(last_ui_pixels[x][0], float(x) / 127.f * 1.04f, "neutral menu field preserves all scene coordinates");
        fill(memory, input[0], { 1.f, 127.f / 255.f, .9f, .5f });
        execute(ui_ps, ui_push, false, ui_vs);
        for (unsigned x = 0; x < 128; ++x)
            near(last_ui_pixels[x][0], float(x) / 127.f * 1.02f, "menu selection never displaces label pixels");
        if (!preview_paths.empty())
        {
            std::ofstream preview(preview_paths[0], std::ios::binary);
            preview << "P6\n128 96\n255\n";
            for (unsigned y = 0; y < 96; ++y)
                for (unsigned x = 0; x < 128; ++x)
                {
                    const std::array<float, 3> rgb = y < 32 ? std::array<float, 3>{ float(x) / 127.f, .3f, .4f } :
                        y < 64                              ? std::array<float, 3>{ 1.f, 127.f / 255.f, .9f } :
                                                              std::array<float, 3>{ last_ui_pixels[x][0], last_ui_pixels[x][1], last_ui_pixels[x][2] };
                    for (float value : rgb)
                        preview.put(static_cast<char>(std::clamp(value, 0.f, 1.f) * 255.f + .5f));
                }
            if (!preview)
                throw std::runtime_error("cannot save menu GPU preview");
        }
        fill(memory, input[0], { .8f, .1f, .9f, 0.f });
        auto transparent_ui = execute(ui_ps, ui_push, false, ui_vs);
        near(transparent_ui[0][3], 0.f, "transparent PP atlas texels leave scene untouched");
        // World UI/tracer path: clip-space depth must survive the UI API,
        // even when the attachment was cleared for HUD rendering.
        auto saved_triangle = triangle;
        for (unsigned i = 0; i < 3; ++i)
        {
            triangle[i].position[0] = i == 1 ? 3.f : -1.f;
            triangle[i].position[1] = i == 2 ? -3.f : 1.f;
            triangle[i].clip_depth_w[0] = .6f;
            triangle[i].clip_depth_w[1] = 1;
            triangle[i].uv[0] = i == 1 ? 2.f : 0.f;
            triangle[i].uv[1] = .5f;
        }
        auto write_triangle = [&]()
        {
            check(vkMapMemory(device, vertex_memory, 0, VK_WHOLE_SIZE, 0, &mapped));
            std::memcpy(mapped, triangle.data(), sizeof(triangle));
            vkUnmapMemory(device, vertex_memory);
        };
        write_triangle();
        fill(memory, input[0], { .8f, .1f, .9f, .5f });
        fill(memory, input[3], { .4f, .4f, .4f, 1 });
        ui_push.mvp[3] = 21; // World depth + alpha-add mode 5.
        execute(ui_ps, ui_push, false, ui_vs);
        for (const auto& pixel : last_ui_pixels)
            near(pixel[0], 0.f, "world tracer behind a wall is occluded");
        for (auto& v : triangle)
            v.clip_depth_w[0] = .2f;
        write_triangle();
        execute(ui_ps, ui_push, false, ui_vs);
        for (const auto& pixel : last_ui_pixels)
            near(pixel[0], .8f, "world tracer in front of a wall survives");
        // A late forward occluder can be nearer than the depth snapshot.
        // The world UI pipeline also tests the live attachment before HUD clear.
        auto late_occlusion = execute(ui_ps, ui_push, false, ui_vs, false, false, true);
        near(late_occlusion[0][0], 0.f, "late world depth also occludes the tracer");
        // Perspective UV differs from affine interpolation when clip W varies.
        triangle[1].position[0] *= 4;
        triangle[1].position[1] *= 4;
        triangle[1].clip_depth_w[0] *= 4;
        triangle[1].clip_depth_w[1] = 4;
        write_triangle();
        check(vkMapMemory(device, input[0].memory, 0, VK_WHOLE_SIZE, 0, &mapped));
        VkSubresourceLayout tracer_layout{};
        VkImageSubresource tracer_sub{ VK_IMAGE_ASPECT_COLOR_BIT, 0, 0 };
        vkGetImageSubresourceLayout(device, input[0].image, &tracer_sub, &tracer_layout);
        for (unsigned y = 0; y < 2; ++y)
            for (unsigned x = 0; x < 2; ++x)
            {
                const float color[]{ x ? .8f : .2f, .1f, .1f, 1 };
                std::memcpy(static_cast<uint8_t*>(mapped) + tracer_layout.offset + y * tracer_layout.rowPitch + x * 16, color, 16);
            }
        vkUnmapMemory(device, input[0].memory);
        execute(ui_ps, ui_push, false, ui_vs);
        near(last_ui_pixels[100][0], .2f, "world tracer UV uses perspective interpolation");
        // A triangle crossing the near plane must be clipped, not flattened
        // into an overlay or dropped as a whole.
        for (unsigned i = 0; i < 3; ++i)
        {
            triangle[i].position[0] = i == 1 ? 3.f : -1.f;
            triangle[i].position[1] = i == 2 ? -3.f : 1.f;
            triangle[i].clip_depth_w[0] = i == 0 ? -.5f : .5f;
            triangle[i].clip_depth_w[1] = 1;
        }
        write_triangle();
        fill(memory, input[3], { .9f, .9f, .9f, 1 });
        execute(ui_ps, ui_push, false, ui_vs);
        unsigned visible_pixels = 0;
        for (const auto& pixel : last_ui_pixels)
            if (pixel[0] > .01f)
                ++visible_pixels;
        if (!visible_pixels || visible_pixels >= 128)
            throw std::runtime_error("world tracer near-plane clipping lost homogeneous depth");
        triangle = saved_triangle;
        write_triangle();
        std::array<Vertex, 6> sprite_vertices{};
        const unsigned order[]{ 0, 1, 2, 0, 2, 3 };
        for (unsigned i = 0; i < 6; ++i)
        {
            const auto c = particle_sprite_corner(order[i], 1.f, 1.f, 0.f);
            auto& v = sprite_vertices[i];
            v.position[0] = c.right;
            v.position[1] = c.up;
            v.normal[2] = 1;
            v.uv[0] = c.u;
            v.uv[1] = c.v;
            for (float& color : v.baked)
                color = 1;
        }
        check(vkMapMemory(device, vertex_memory, 0, VK_WHOLE_SIZE, 0, &mapped));
        std::memcpy(mapped, sprite_vertices.data(), sizeof(sprite_vertices));
        vkUnmapMemory(device, vertex_memory);
        check(vkMapMemory(device, input[0].memory, 0, VK_WHOLE_SIZE, 0, &mapped));
        VkImageSubresource sprite_sub{ VK_IMAGE_ASPECT_COLOR_BIT, 0, 0 };
        VkSubresourceLayout sprite_layout{};
        vkGetImageSubresourceLayout(device, input[0].image, &sprite_sub, &sprite_layout);
        for (unsigned y = 0; y < 2; ++y)
            for (unsigned x = 0; x < 2; ++x)
            {
                const float rgba[]{ y == 0 ? .9f : .1f, 0.f, y == 0 ? .1f : .9f, 1.f };
                std::memcpy(static_cast<uint8_t*>(mapped) + sprite_layout.offset + y * sprite_layout.rowPitch + x * 16, rgba, 16);
            }
        vkUnmapMemory(device, input[0].memory);
        execute(additive_particle, push, false, VK_NULL_HANDLE, true);
        for (unsigned x = 0; x < 2; ++x)
        {
            near(sprite_pixels[x][0], .9f, "upright particle: atlas top is camera-up");
            near(sprite_pixels[x + 2][2], .9f, "upright particle: atlas bottom is camera-down");
        }
        for (float pitch : { .4f, 1.2f })
        {
            const auto basis = particle_path_basis({ 0, 1, 0 }, { 0, -std::sin(pitch), std::cos(pitch) });
            for (unsigned i = 0; i < 6; ++i)
            {
                const auto c = particle_sprite_corner(order[i], 1, 1, 0);
                for (unsigned axis = 0; axis < 3; ++axis)
                    sprite_vertices[i].position[axis] = basis.right[axis] * c.right + basis.up[axis] * c.up;
            }
            check(vkMapMemory(device, vertex_memory, 0, VK_WHOLE_SIZE, 0, &mapped));
            std::memcpy(mapped, sprite_vertices.data(), sizeof(sprite_vertices));
            vkUnmapMemory(device, vertex_memory);
            // Normalize the projected height to the two-pixel readback target.
            auto tilted_push = push;
            tilted_push.mvp[9] = std::tan(pitch);
            execute(additive_particle, tilted_push, false, VK_NULL_HANDLE, true);
            for (unsigned x = 0; x < 2; ++x)
            {
                near(sprite_pixels[x][0], .9f, "path-aligned flame keeps upper atlas at camera pitch");
                near(sprite_pixels[x + 2][2], .9f, "path-aligned flame keeps lower atlas at camera pitch");
            }
        }
        // Run the actual weather combine. Rapidly varying normals must not
        // select dark lower cube mips: the original hmodel explicitly uses LOD 0.
        sampler_info.maxLod = 6; // The original sampler used maxLod=0; use an unrestricted sampler below.
        VkSampler environment_sampler{};
        check(vkCreateSampler(device, &sampler_info, nullptr, &environment_sampler));
        for (unsigned binding : { 0u, 1u, 4u, 5u })
        {
            VkDescriptorImageInfo info{ environment_sampler, weather_cube.view, VK_IMAGE_LAYOUT_GENERAL };
            VkWriteDescriptorSet write{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
            write.dstSet = weather_environment_set;
            write.dstBinding = binding;
            write.descriptorCount = 1;
            write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            write.pImageInfo = &info;
            vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);
        }
        fill(memory, input[0], { .25f, .4f, .6f, 1.f });
        fill(memory, input[2], { 0.f, 1.f / 3.f, 0.f, 0.f });
        fill(memory, input[19], { .5f, 0.f, 0.f, 0.f });
        Push weather_push{};
        float* w = reinterpret_cast<float*>(&weather_push);
        w[2] = 1000.f;
        w[13] = -1.f;
        const auto set_shared_weather_textures = [&](uint32_t flags)
        {
            std::memcpy(reinterpret_cast<char*>(&weather_push) + offsetof(WeatherLighting, shared_textures), &flags, sizeof(flags));
        };
        // packHalf2x16(0,100) and (1000,1000).
        const uint32_t near_bits = 0x56400000u, far_bits = 0x63d063d0u;
        std::memcpy(w + 7, &near_bits, 4);
        std::memcpy(w + 11, &far_bits, 4);
        execute(weather_ps, weather_push, false, weather_vs);
        if (preview_paths.size() > 1)
        {
            std::ofstream preview(preview_paths[1], std::ios::binary);
            preview << "P6\n128 32\n255\n";
            for (unsigned y = 0; y < 32; ++y)
                for (const auto& pixel : last_ui_pixels)
                    for (unsigned c = 0; c < 3; ++c)
                        preview.put(static_cast<char>(std::clamp(pixel[c], 0.f, 1.f) * 255.f + .5f));
            if (!preview)
                throw std::runtime_error("cannot save weather GPU readback");
        }
        const std::array<float, 3> expected_lighting{ .25f * (.04f + 1.6f * 1.6f), .4f * (.04f + 1.08f * 1.08f), .6f * (.04f + .64f * .64f) };
        for (unsigned x = 0; x < 128; ++x)
            for (unsigned channel = 0; channel < 3; ++channel)
                near(last_ui_pixels[x][channel], expected_lighting[channel], "weather diffuse reads cube mip zero across rapidly changing normals");
        // At fixed view depth the outer pixels are beyond the radial fog limit.
        w[7] = 0.f;
        const uint32_t unit_far = 0x3c003c00u;
        std::memcpy(w + 11, &unit_far, sizeof(unit_far));
        execute(weather_ps, weather_push, false, weather_vs);
        near(last_ui_pixels.front()[0], 0.f, "fog at the edge of the view");
        const float fogAmount = std::sqrt(.25f + 1.f / (128.f * 128.f));
        near(last_ui_pixels[64][0], expected_lighting[0] * (1.f - fogAmount) * (1.f - fogAmount * fogAmount), "fog at the centre of the view");
        w[24] = 1.f;
        execute(weather_ps, weather_push, false, weather_vs);
        near(last_ui_pixels.front()[0], .8f, "distant geometry fades into the sky");
        w[24] = 0.f;
        std::memcpy(w + 7, &near_bits, sizeof(near_bits));
        std::memcpy(w + 11, &far_bits, sizeof(far_bits));
        execute(weather_ps, weather_push, false, weather_vs);
        // A red light in the first mask word covers the left half, a green
        // light in the second covers the right. The blue one is excluded
        // because another pass owns its shadow. Test pixels on both edges.
        const auto baseline = last_ui_pixels;
        forward_data = {};
        forward_data.viewport[3] = 1.f / 16.f;
        forward_data.opaque_points[0] = 1;
        forward_data.opaque_points[1] = 1u << 31;
        for (unsigned index : { 0u, 32u, 63u })
        {
            auto& light = forward_data.local[index];
            light.position_range[1] = 2.f;
            light.position_range[2] = .5f;
            light.position_range[3] = 4.f;
            light.color_type[index == 0 ? 0 : index == 63 ? 1 : 2] = 1.f;
            forward_data.tiles.rectangle(index, 16, index == 63 ? 64 : 0, 0, index == 0 ? 64 : 128, 1);
            forward_data.tiles.sphere(index, 2.1f, 4.f);
        }
        forward_data.tiles.finish();
        check(vkMapMemory(device, forward_memory, 0, VK_WHOLE_SIZE, 0, &mapped));
        std::memcpy(mapped, &forward_data, sizeof(forward_data));
        vkUnmapMemory(device, forward_memory);
        execute(tiled_ps, weather_push, false, weather_vs);
        for (unsigned x = 0; x < 128; ++x)
        {
            const float dx = 1.f - (float(x) + .5f) / 64.f;
            const float d2 = dx * dx + 4.f;
            const float diffuse = (1.2f + dx * (x % 2 ? .8f : -.8f)) / std::sqrt(d2);
            const float lighting = diffuse * (1.f - d2 / 16.f);
            near(last_ui_pixels[x][0], baseline[x][0] + (x < 64 ? .25f * lighting : 0.f), "tiled opaque red");
            near(last_ui_pixels[x][1], baseline[x][1] + (x >= 64 ? .4f * lighting : 0.f), "tiled opaque green");
            near(last_ui_pixels[x][2], baseline[x][2], "tiled opaque shadow exclusion");
        }
        // A non-unit direction exercises normalization. Across the right half
        // the spotlight moves from full strength through its penumbra to zero.
        auto& cone = forward_data.local[63];
        cone.color_type[3] = 1.f;
        cone.direction_cone[1] = -3.f;
        cone.direction_cone[3] = .925f;
        check(vkMapMemory(device, forward_memory, 0, VK_WHOLE_SIZE, 0, &mapped));
        std::memcpy(mapped, &forward_data, sizeof(forward_data));
        vkUnmapMemory(device, forward_memory);
        execute(tiled_ps, weather_push, false, weather_vs);
        for (unsigned x = 64; x < 128; ++x)
        {
            const float dx = 1.f - (float(x) + .5f) / 64.f;
            const float d2 = dx * dx + 4.f;
            const float t = std::clamp((2.f / std::sqrt(d2) - .925f) / .05f, 0.f, 1.f);
            const float diffuse = (1.2f + dx * (x % 2 ? .8f : -.8f)) / std::sqrt(d2);
            const float light = diffuse * (1.f - d2 / 16.f) * t * t * (3.f - 2.f * t);
            near(last_ui_pixels[x][1], baseline[x][1] + .4f * light, "tiled spotlight cone");
            near(last_ui_pixels[x][2], baseline[x][2], "tiled spotlight shadow exclusion");
        }
        last_ui_pixels = baseline;
        constexpr VkSpecializationMapEntry sunless_entry{ 0, 0, sizeof(VkBool32) };
        constexpr VkBool32 sunless = VK_TRUE;
        const VkSpecializationInfo sunless_weather{ 1, &sunless_entry, sizeof(sunless), &sunless };
        const auto generic_without_sun = last_ui_pixels;
        weather_specialization = &sunless_weather;
        execute(weather_ps, weather_push, false, weather_vs);
        weather_specialization = nullptr;
        for (size_t pixel = 0; pixel < generic_without_sun.size(); ++pixel)
            for (unsigned channel = 0; channel < 4; ++channel)
                if (std::abs(last_ui_pixels[pixel][channel] - generic_without_sun[pixel][channel]) > 1e-5f)
                    throw std::runtime_error("sunless weather specialization changed no-sun lighting");

        const auto compare_shared_weather = [&](uint32_t flags)
        {
            w[19] = .37f;
            execute(weather_ps, weather_push, false, weather_vs);
            const auto blended = last_ui_pixels;
            set_shared_weather_textures(flags);
            execute(weather_ps, weather_push, false, weather_vs);
            for (size_t pixel = 0; pixel < blended.size(); ++pixel)
                for (unsigned channel = 0; channel < 4; ++channel)
                    near(last_ui_pixels[pixel][channel], blended[pixel][channel], "shared weather textures match a blend of identical images");
            set_shared_weather_textures(0);
            w[19] = 0.f;
        };
        compare_shared_weather(WeatherLighting::SharedEnvironment);
        fill(memory, input[19], { 1.f, 0.f, 0.f, 0.f });
        w[1] = 80.f;
        w[24] = w[25] = w[26] = w[28] = w[29] = w[30] = w[31] = 1.f;
        compare_shared_weather(WeatherLighting::SharedSky | WeatherLighting::SharedClouds);
        w[1] = w[24] = w[25] = w[26] = w[28] = w[29] = w[30] = w[31] = 0.f;
        fill(memory, input[19], { .5f, 0.f, 0.f, 0.f });
        w[16] = w[17] = w[18] = 1.f;
        execute(weather_ps, weather_push, false, weather_vs);
        for (unsigned x = 0; x < 128; ++x)
        {
            // At a texel centre the radial kernel sums to 7, 10, 7 by
            // column. Edge taps repeat the first or last shadow texel.
            float visibility = 0.f;
            for (int dx = -1; dx <= 1; ++dx)
            {
                const int tap = std::clamp(int(x) + dx, 0, 127);
                if (tap % 2)
                    visibility += (dx == 0 ? 10.f : 7.f) / 24.f;
            }
            for (unsigned c = 0; c < 3; ++c)
                near(last_ui_pixels[x][c], expected_lighting[c] + pixels[0][c] * .6f * visibility, "shadow checker comparisons use continuous weighted PCF");
        }
        // A blocker halfway between the camera and the surface leaves half
        // of the ray illuminated. Direct surface lighting stays blocked.
        const uint32_t samples = 8;
        std::memcpy(w + 23, &samples, sizeof(samples));
        w[22] = .5f;
        for (float depth : { 0.f, .25f })
        {
            fill(memory, weather_shadow, { depth, 0.f, 0.f, 1.f });
            execute(weather_ps, weather_push, false, weather_vs);
            near(last_ui_pixels[64][0], expected_lighting[0] + .6f * depth, "sun shafts respect intervening casters");
        }
        w[22] = w[23] = 0.f;
        // The depth limits of the primary map must fade just like its lateral limits.
        fill(memory, weather_shadow, { 0.f, 0.f, 0.f, 1.f });
        constants[33] = 3.f;
        constants[34] = .08f;
        const std::pair<float, float> depth_edge_samples[]{
            { -.001f, 1.f },
            {  .015f, .5f },
            {    .5f, 0.f },
            {  .985f, .5f },
            { 1.001f, 1.f }
        };
        for (const auto& [depth, visibility] : depth_edge_samples)
        {
            constants[30] = depth - .5f;
            write_weather_constants();
            execute(weather_ps, weather_push, false, weather_vs);
            near(last_ui_pixels[64][0], visibility, "sun visibility fades at the near and far depth limits");
        }
        constants[30] = constants[33] = constants[34] = 0.f;

        // A short occluder must still darken the receiver after D16 quantization
        // and the constant part of the caster's raster bias.
        check(vkMapMemory(device, weather_shadow.memory, 0, VK_WHOLE_SIZE, 0, &mapped));
        constexpr float depth_span = SUN_SHADOW_FAR_PLANE - SUN_SHADOW_NEAR_PLANE;
        constexpr float d16 = 65535.f;
        for (unsigned x = 0; x < 128; ++x)
        {
            const float separation = x < 32 ? .8f : x < 88 ? .12f : 0.f;
            const float depth = std::round((.5f - separation / depth_span) * d16 + 1.25f) / d16;
            const float rgba[]{ depth, 0.f, 0.f, 1.f };
            std::memcpy(static_cast<uint8_t*>(mapped) + shadow_layout.offset + x * 16, rgba, 16);
        }
        vkUnmapMemory(device, weather_shadow.memory);
        constants[32] = 0.0015f;
        constants[33] = 3.f; // Visualize sun visibility independently of material lighting.
        write_weather_constants();
        execute(weather_ps, weather_push, false, weather_vs);
        near(last_ui_pixels[60][0], 1.f, "the former bias removed a twelve-centimeter sun shadow");
        constants[32] = SunShadowUniform{}.options[0];
        write_weather_constants();
        execute(weather_ps, weather_push, false, weather_vs);
        near(last_ui_pixels[16][0], 0.f, "the primary sun map still shadows behind a tall occluder");
        near(last_ui_pixels[60][0], 0.f, "the primary sun map preserves short contact shadows");
        near(last_ui_pixels[112][0], 1.f, "the primary sun map leaves a quantized flat receiver lit");
        constants[32] = constants[33] = 0.f;
        constants[34] = -1.f;
        write_weather_constants();
        execute(weather_ps, weather_push, false, weather_vs);
        for (unsigned x = 0; x < 128; ++x)
            for (unsigned c = 0; c < 3; ++c)
                near(last_ui_pixels[x][c], expected_lighting[c] + pixels[0][c] * .6f, "disabled sun map leaves direct lighting unshadowed");

        // At a half-texel offset, an isolated occluder contributes to all
        // four taps. The checker alone cannot distinguish their footprint.
        check(vkMapMemory(device, weather_shadow.memory, 0, VK_WHOLE_SIZE, 0, &mapped));
        for (unsigned x = 0; x < 128; ++x)
        {
            const float rgba[]{ x == 64 ? .25f : .75f, 0.f, 0.f, 1.f };
            std::memcpy(static_cast<uint8_t*>(mapped) + shadow_layout.offset + x * 16, rgba, 16);
        }
        vkUnmapMemory(device, weather_shadow.memory);
        constants[34] = 0.f;
        constants[28] = 1.f / 128.f;
        write_weather_constants();
        execute(weather_ps, weather_push, false, weather_vs);
        for (unsigned x = 60; x <= 67; ++x)
        {
            const float visibility = x == 62 || x == 65 ? .875f : x == 63 || x == 64 ? .625f : 1.f;
            for (unsigned c = 0; c < 3; ++c)
                near(last_ui_pixels[x][c], expected_lighting[c] + pixels[0][c] * .6f * visibility, "four weighted shadow taps span the subtexel penumbra");
        }
        // A sloped receiver must compare each tap at its own depth.
        // A nearer texel remains an occluder when the camera moves.
        check(vkMapMemory(device, weather_shadow.memory, 0, VK_WHOLE_SIZE, 0, &mapped));
        for (unsigned x = 0; x < 128; ++x)
        {
            const float depth = .25f + (float(x) + .5f) * (.5f / 128.f);
            const float rgba[]{ x == 64 ? .125f : depth, 0.f, 0.f, 1.f };
            std::memcpy(static_cast<uint8_t*>(mapped) + shadow_layout.offset + x * sizeof(rgba), rgba, sizeof(rgba));
        }
        vkUnmapMemory(device, weather_shadow.memory);
        constants[18] = .25f;
        constants[28] = 0.f;
        constants[32] = SunShadowUniform{}.options[0];
        // The same surface can project to short steps in one screen axis and
        // long steps in the other, especially at a grazing camera angle.
        for (float vertical_scale : { 1.f / 128.f, .5f })
        {
            constants[21] = vertical_scale;
            for (unsigned camera : { 0u, 16u })
            {
                constants[12] = float(camera) * (2.f / 128.f);
                write_weather_constants();
                execute(weather_ps, weather_push, false, weather_vs);
                for (unsigned x = 2; x < 126 - camera; ++x)
                {
                    const unsigned texel = x + camera;
                    const float visibility = texel == 64 ? 14.f / 24.f : texel == 63 || texel == 65 ? 17.f / 24.f : 1.f;
                    for (unsigned c = 0; c < 3; ++c)
                        near(last_ui_pixels[x][c], expected_lighting[c] + pixels[0][c] * .6f * visibility,
                            "sloped sun receiver is lit while the nearby occluder remains stationary");
                }
            }
        }
        constants[21] = 1.f / 128.f;
        constants[0] = .25f;
        constants[12] = 0.f;
        constants[16] = 4.f;
        constants[18] = 1.f;
        constants[33] = 3.f;
        write_weather_constants();
        check_sun_depth_edge(device, weather_set, weather_normal, normal_layout.offset, weather_images[2], weather_images[1],
            [&]
            {
                execute(weather_ps, weather_push, false, weather_vs);
                return last_ui_pixels[62][0];
            });
        constants[0] = constants[16] = 1.f;
        constants[33] = 0.f;
        constants[12] = constants[18] = constants[32] = 0.f;
        constants[21] = 1.f;
        write_weather_constants();
        // Isolate sun lighting with the flat-hemi diagnostic and hold the eye
        // at a grazing angle. The sun is only slightly behind the surface,
        // so the half vector alone would still produce a strong highlight.
        const float previous_shadow_mode = constants[34];
        constants[33] = 7.f;
        constants[34] = -1.f;
        constants[8] = .94f;
        constants[10] = .34f;
        write_weather_constants();
        fill(memory, weather_normal, { .5f, .5f, 0.f, 1.f });
        fill(memory, input[2], { .2f, 1.f, 0.f, 0.f });
        w[12] = -.998749f;
        w[13] = 0.f;
        w[14] = -.05f;
        w[16] = w[17] = w[18] = 0.f;
        execute(weather_ps, weather_push, false, weather_vs);
        const float unlit_rim = last_ui_pixels[64][0];
        w[16] = w[17] = w[18] = 1.f;
        execute(weather_ps, weather_push, false, weather_vs);
        near(last_ui_pixels[64][0], unlit_rim, "sun behind a glossy surface does not produce a highlight");
        w[12] = -.979796f;
        w[14] = .2f;
        fill(memory, input[2], { 0.f, 1.f, 0.f, 0.f });
        execute(weather_ps, weather_push, false, weather_vs);
        const float sun_diffuse = last_ui_pixels[64][0];
        fill(memory, input[2], { .2f, 1.f, 0.f, 0.f });
        execute(weather_ps, weather_push, false, weather_vs);
        if (!(last_ui_pixels[64][0] > sun_diffuse + .001f))
            throw std::runtime_error("front-facing sun lost its grazing highlight");
        constants[33] = constants[8] = 0.f;
        constants[34] = previous_shadow_mode;
        constants[10] = 1.f;
        w[12] = 0.f;
        w[13] = -1.f;
        w[14] = 0.f;
        write_weather_constants();
        // The same cube fixture has color only in mip zero. A smooth metal
        // should reflect it; a rough metal should select the dark coarse mip.
        w[16] = w[17] = w[18] = 0.f;
        fill(memory, weather_normal, { .5f, .5f, 0.f, .845f });
        fill(memory, input[2], { .04f, 1.f, 1.f, 0.f });
        execute(weather_ps, weather_push, false, weather_vs);
        const float smooth_reflection = last_ui_pixels[64][0];
        compare_shared_weather(WeatherLighting::SharedEnvironment);
        fill(memory, input[2], { 1.f, 1.f, 1.f, 0.f });
        execute(weather_ps, weather_push, false, weather_vs);
        const float rough_reflection = last_ui_pixels[64][0];
        compare_shared_weather(WeatherLighting::SharedEnvironment);
        if (!(smooth_reflection > rough_reflection + .01f))
            throw std::runtime_error("PBR roughness did not select environment mip");
        fill(memory, input[2], { .04f, 1.f, 0.f, 0.f });
        execute(weather_ps, weather_push, false, weather_vs);
        near(last_ui_pixels[64][0], 0.f, "PBR occlusion attenuates environment reflection");
        VkWriteDescriptorSet ao_depth{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
        ao_depth.dstSet = weather_set;
        ao_depth.dstBinding = 8;
        ao_depth.descriptorCount = 1;
        ao_depth.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        ao_depth.pImageInfo = &weather_images[3];
        vkUpdateDescriptorSets(device, 1, &ao_depth, 0, nullptr);
        fill(memory, weather_shadow, { .5f, 0.f, 0.f, 1.f });
        fill(memory, weather_normal, { 1.f, .5f, .5f, 1.f });
        constants[offsetof(SunShadowUniform, ao_settings) / sizeof(float)] = 4.f;
        auto* ao_taps = constants + offsetof(SunShadowUniform, ao_tap_offsets) / sizeof(float);
        for (unsigned tap = 0; tap < 4; ++tap)
        {
            const int32_t tap_offsets[]{ 4, 0, 8, 0 };
            std::memcpy(ao_taps + tap * 4, tap_offsets, sizeof(tap_offsets));
        }
        // All taps are nearby and on the positive side of the shading normal.
        // Subtract the matte control to isolate the environment reflection.
        const auto measure_environment_reflection = [&](float strength, float gloss)
        {
            constants[35] = strength;
            write_weather_constants();
            fill(memory, input[2], { 0.f, 1.f / 6.f, 0.f, 0.f });
            execute(weather_ps, weather_push, false, weather_vs);
            const float diffuse = last_ui_pixels[64][0];
            fill(memory, input[2], { gloss, 1.f / 6.f, 0.f, 0.f });
            execute(weather_ps, weather_push, false, weather_vs);
            return last_ui_pixels[64][0] - diffuse;
        };
        for (const VkSpecializationInfo* variant : { static_cast<const VkSpecializationInfo*>(nullptr), &sunless_weather })
        {
            weather_specialization = variant;
            const float clear = measure_environment_reflection(0.f, 1.f);
            if (clear < .1f)
                throw std::runtime_error("legacy environment fixture needs visible reflection");
            // The coarse mip is black. A rough legacy surface should lose
            // more than just the linear gloss multiplier.
            const float rough = measure_environment_reflection(0.f, .25f);
            if (!(rough >= -.001f && rough < clear * .25f))
                throw std::runtime_error("rough legacy reflection still samples the sharp mip");
            near(measure_environment_reflection(.75f, 1.f), .25f * clear, "legacy environment reflection follows ambient occlusion");
        }
        weather_specialization = nullptr;
        constants[67] = 1.f;
        constants[69] = 0.f;
        constants[35] = 0.f;
        fill(memory, input[0], pixels[0]);
        fill(memory, weather_shadow, { .5f, 0.f, 0.f, 1.f });
        write_weather_constants();
        ao_depth.pImageInfo = &weather_images[8];
        vkUpdateDescriptorSets(device, 1, &ao_depth, 0, nullptr);
        // Execute the real local-light shader and additive blend. The lamp
        // must illuminate a receiver, follow its cone/cookie and respect depth.
        // The local-light fixture uses the same Vulkan bindings as the scene,
        // but its normal and surface images are the standalone input slots 1
        // and 5 (the weather fixture above uses dedicated G-buffer images).
        const VkDescriptorImageInfo local_gbuffer_images[]{
            { sampler, input[1].view, VK_IMAGE_LAYOUT_GENERAL },
            { sampler, input[5].view, VK_IMAGE_LAYOUT_GENERAL }
        };
        VkWriteDescriptorSet local_gbuffer_writes[2]{};
        for (unsigned i = 0; i < 2; ++i)
        {
            local_gbuffer_writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            local_gbuffer_writes[i].dstSet = weather_set;
            local_gbuffer_writes[i].dstBinding = i == 0 ? 1 : 5;
            local_gbuffer_writes[i].descriptorCount = 1;
            local_gbuffer_writes[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            local_gbuffer_writes[i].pImageInfo = &local_gbuffer_images[i];
        }
        vkUpdateDescriptorSets(device, 2, local_gbuffer_writes, 0, nullptr);
        fill(memory, input[0], { .4f, .3f, .2f, 1 });
        fill(memory, input[1], { .5f, .5f, 0, 1 });
        fill(memory, input[2], { .5f, 0, 0, 0 });
        fill(memory, input[5], { 0, 0, 0, 0 });
        fill(memory, input[18], { 1, 1, 1, 1 });
        for (unsigned i = 0; i < 16; i += 5)
            local_uniform.inverse_view_projection[i] = 1;
        local_uniform.position_range[3] = 10;
        local_uniform.direction_cone[2] = 1;
        local_uniform.direction_cone[3] = std::cos(.5f);
        local_uniform.spot_right[0] = 1;
        local_uniform.spot_right[3] = std::tan(.5f);
        local_uniform.color_type[0] = local_uniform.color_type[1] = local_uniform.color_type[2] = local_uniform.color_type[3] = 1;
        write_local();
        auto lamp = execute(local_fragment, push, false, weather_vs);
        const float lamp_value = .1f + .4f * (1.f - .05f * .05f);
        near(lamp[0][0], lamp_value, "torch illuminates world through additive local pass");
        local_uniform.debug_mode[1] = 1.f;
        local_uniform.debug_mode[2] = 1.f;
        local_uniform.debug_mode[3] = 1.f;
        write_local();
        const float volume_full = execute(local_fragment, push, false, weather_vs)[0][0];
        if (!(volume_full > lamp_value + .001f))
            throw std::runtime_error("volumetric light did not add in-scattering");
        // Binding 1 holds depth in Forward+. Its red channel matches the deferred depth here.
        Push fog{};
        fog.mvp[3] = 1.f;
        near(execute(forward_volume, fog, false, weather_vs)[0][0], .1f + volume_full - lamp_value, "forward adds scattering without relighting the surface");
        fog.mvp[3] = 0.f;
        near(execute(forward_volume, fog, false, weather_vs)[0][0], .1f, "forward volume respects fog");
        fog.mvp[3] = 1.f;
        fill(memory, input[1], { 0, 0, 0, 1 });
        near(execute(forward_volume, fog, false, weather_vs)[0][0], .1f, "near depth clips forward volume");
        fill(memory, input[1], { .5f, .5f, 0, 1 });
        local_uniform.debug_mode[1] = .5f;
        write_local();
        near(execute(local_fragment, push, false, weather_vs)[0][0], lamp_value + .5f * (volume_full - lamp_value), "volumetric intensity scales contribution");
        local_uniform.debug_mode[3] = 0.f;
        write_local();
        near(execute(local_fragment, push, false, weather_vs)[0][0], lamp_value, "zero volumetric distance disables contribution");
        local_uniform.debug_mode[1] = local_uniform.debug_mode[2] = local_uniform.debug_mode[3] = 0.f;
        fill(memory, input[1], { .5f, .5f, 0.f, .83f });
        fill(memory, input[5], { .5f, 0.f, 1.f, 0.f });
        write_local();
        const float dielectric = execute(local_fragment, push, false, weather_vs)[0][0];
        fill(memory, input[5], { .5f, 1.f, 1.f, 0.f });
        const float metal = execute(local_fragment, push, false, weather_vs)[0][0];
        if (!(dielectric > .1f && metal > dielectric))
            throw std::runtime_error("PBR metallic did not change local-light response");
        const LocalLightUniform torch = local_uniform;
        fill(memory, input[1], { .5f, .5f, 0.f, 1.f });
        fill(memory, input[5], { .2f, 1.f, 0.f, 0.f });
        // A grazing eye and a light below the surface can produce a half
        // vector close to the normal without any incident light.
        local_uniform.inverse_view_projection[8] = .94f;
        local_uniform.inverse_view_projection[10] = .34f;
        local_uniform.inverse_view_projection[12] = -.47f;
        local_uniform.inverse_view_projection[14] = .33f;
        local_uniform.position_range[0] = .998749f;
        local_uniform.position_range[2] = .55f;
        local_uniform.color_type[3] = 0.f;
        write_local();
        near(execute(local_fragment, push, false, weather_vs)[0][0], .1f, "legacy local light behind the surface produces no grazing highlight");
        fill(memory, input[5], { .65f, 1.f, 0.f, 0.f });
        local_uniform.position_range[0] = .979796f;
        local_uniform.position_range[2] = .30f;
        write_local();
        if (execute(local_fragment, push, false, weather_vs)[0][0] < .2f)
            throw std::runtime_error("front-facing legacy light lost its grazing highlight");
        local_uniform = torch;
        fill(memory, input[1], { .5f, .5f, 0.f, 1.f });
        fill(memory, input[5], { 0.f, 0.f, 0.f, 0.f });
        local_uniform.direction_cone[2] = -1;
        write_local();
        near(execute(local_fragment, push, false, weather_vs)[0][0], .1f, "torch cone excludes opposite direction");
        local_uniform.direction_cone[2] = 1;
        local_uniform.inverse_view_projection[12] = 5;
        local_uniform.position_range[0] = 5;
        write_local();
        near(execute(local_fragment, push, false, weather_vs)[0][0], lamp_value, "torch world reconstruction is translation invariant");
        local_uniform.shadow_params[3] = 1;
        write_local();
        fill(memory, input[18], { 0, 0, 0, 1 });
        near(execute(local_fragment, push, false, weather_vs)[0][0], .1f, "torch projection rejects dark cookie");
        fill(memory, input[18], { 1, 1, 1, 1 });
        near(execute(local_fragment, push, false, weather_vs)[0][0], lamp_value, "torch projection preserves white cookie");
        local_uniform.inverse_view_projection[12] = local_uniform.position_range[0] = 0;
        for (unsigned i = 0; i < 16; i += 5)
            local_uniform.shadow_matrices[0][i] = 1;
        // The local shader samples atlas rectangles. This fixture uses one
        // full-size tile in each layer of its six-layer shadow image.
        set_local_shadow_tiles();
        local_uniform.shadow_params[2] = 1;
        write_local();
        near(execute(local_fragment, push, false, weather_vs)[0][0], .1f, "local shadow blocks receiver");
        // Move only the shadow near plane over a fixed receiver and use a fully occluding map.
        upload_solid_cube(memory, queue, commands, cmd, local_atlas, std::array<float, 4>{ 0.f, 0.f, 0.f, 1.f }, VK_IMAGE_LAYOUT_GENERAL);
        local_uniform.shadow_matrices[0][14] = -.501f;
        write_local();
        near(execute(local_fragment, push, false, weather_vs)[0][0], lamp_value, "local shadow outside near plane");
        local_uniform.shadow_matrices[0][14] = -.4375f;
        write_local();
        near(execute(local_fragment, push, false, weather_vs)[0][0], .5f * (lamp_value + .1f), "local shadow fades at near plane");
        local_uniform.shadow_matrices[0][14] = 0.f;
        write_local();
        upload_solid_cube(memory, queue, commands, cmd, local_atlas, std::array<float, 4>{ .25f, 0.f, 0.f, 1.f }, VK_IMAGE_LAYOUT_GENERAL);
        // A fixed eye sees the same receiver at the center and at the
        // clipped edge of the viewport. The old 5% scissor threshold
        // illuminated the shadowed receiver after turning the camera.
        for (unsigned coverage : { 8u, 3u })
        {
            LocalShadowBudget slots{ 2, 0, 1 };
            const auto slot = slots.reserve(true, true, 4.f, 10.f);
            local_uniform.shadow_params[2] = coverage >= 5;
            write_local();
            near(execute(local_fragment, push, false, weather_vs)[0][0], coverage >= 5 ? .1f : lamp_value, "old camera coverage reproduces light popping");
            local_uniform.shadow_params[2] = slot >= 0;
            write_local();
            near(execute(local_fragment, push, false, weather_vs)[0][0], .1f, "fixed camera position retains the lamp shadow on a turn");
        }
        upload_solid_cube(memory, queue, commands, cmd, local_atlas, std::array<float, 4>{ .75f, 0, 0, 1 }, VK_IMAGE_LAYOUT_GENERAL);
        near(execute(local_fragment, push, false, weather_vs)[0][0], lamp_value, "local shadow keeps visible receiver");
        upload_solid_cube(memory, queue, commands, cmd, static_atlas, { .25f, 0, 0, 1 }, VK_IMAGE_LAYOUT_GENERAL);
        near(execute(local_fragment, push, false, weather_vs)[0][0], .1f, "cached static depth blocks a receiver lit by the dynamic atlas");
        local_uniform.shadow_tiles[0][3] = ~0;
        write_local();
        near(execute(local_fragment, push, false, weather_vs)[0][0], .1f, "a tile without dynamic casters still uses its cached static shadow");
        upload_solid_cube(memory, queue, commands, cmd, static_atlas, { 1, 0, 0, 1 }, VK_IMAGE_LAYOUT_GENERAL);
        upload_solid_cube(memory, queue, commands, cmd, local_atlas, { .25f, 0, 0, 1 }, VK_IMAGE_LAYOUT_GENERAL);
        near(execute(local_fragment, push, false, weather_vs)[0][0], lamp_value, "a tile without current dynamic casters ignores stale dynamic depth");
        local_uniform.shadow_tiles[0][3] = 0;
        write_local();
        // At the tile centre, the inner four lit texels carry 9/16 of the
        // full tent. A 2x2 footprint would give the unshadowed light value.
        upload_optimal_image(memory, queue, commands, cmd, local_atlas.image, 1, 6, tent_pixels, { tent_region }, VK_IMAGE_LAYOUT_GENERAL);
        local_uniform.shadow_tiles[0][0] = local_uniform.shadow_tiles[0][1] = 2;
        local_uniform.shadow_tiles[0][2] = 4;
        write_local();
        near(execute(local_fragment, push, false, weather_vs)[0][0], .1f + (lamp_value - .1f) * (9.f / 16.f), "local shadow gather applies the full 4x4 tent");
        local_uniform.shadow_tiles[0][0] = local_uniform.shadow_tiles[0][1] = 3;
        local_uniform.shadow_tiles[0][2] = 2;
        write_local();
        near(execute(local_fragment, push, false, weather_vs)[0][0], lamp_value, "local shadow tent clamps taps to its lit atlas tile");
        set_local_shadow_tiles();
        // Constant scene depth is a flat receiver, even when its material
        // bends the shading normal. All taps clear the actual receiver plane.
        fill(memory, input[1], { .75f, .5f, .0669873f, 1.f });
        local_uniform.shadow_params[2] = 0.f;
        write_local();
        const float flat_receiver = execute(local_fragment, push, false, weather_vs)[0][0];
        upload_solid_cube(memory, queue, commands, cmd, local_atlas, std::array<float, 4>{ .501f, 0, 0, 1 }, VK_IMAGE_LAYOUT_GENERAL);
        local_uniform.shadow_params[2] = 1.f;
        write_local();
        near(execute(local_fragment, push, false, weather_vs)[0][0], flat_receiver, "local shadow tap depths follow geometry through a bumped surface");
        // A strong tangent-space normal still does not tilt the surface
        // written to the shadow map. Compare with the same lamp and no shadow.
        fill(memory, input[1], { .95f, .5f, .282055f, 1.f });
        local_uniform.shadow_params[2] = 0.f;
        write_local();
        const float strongly_bumped_receiver = execute(local_fragment, push, false, weather_vs)[0][0];
        if (strongly_bumped_receiver <= .2f)
            throw std::runtime_error("strongly bumped receiver was not illuminated");
        local_uniform.shadow_params[2] = 1.f;
        write_local();
        near(execute(local_fragment, push, false, weather_vs)[0][0], strongly_bumped_receiver,
            "local shadow filter does not use a strong shading normal as a geometric slope");
        upload_solid_cube(memory, queue, commands, cmd, local_atlas, std::array<float, 4>{ .48f, 0, 0, 1 }, VK_IMAGE_LAYOUT_GENERAL);
        near(execute(local_fragment, push, false, weather_vs)[0][0], .1f, "an occluder still shadows a strongly bumped receiver");
        fill(memory, input[1], { .5f, .5f, 0, 1 });
        const LocalLightUniform spot_before_point = local_uniform;
        // The point receiver lies on the +X/+Z seam. A dark strip in the
        // final column contributes once to the padded 4x4 footprint.
        for (uint32_t y = 0; y < local_atlas.height; ++y)
            for (uint32_t x = 0; x < local_atlas.width; ++x)
            {
                const float depth = x == local_atlas.width - 1 ? .25f : .75f;
                std::memcpy(tent_pixels.data() + (y * local_atlas.width + x) * sizeof(float) * 4, &depth, sizeof(depth));
            }
        upload_optimal_image(memory, queue, commands, cmd, local_atlas.image, 1, 6, tent_pixels, { tent_region }, VK_IMAGE_LAYOUT_GENERAL);
        local_uniform.position_range[0] = -.5f;
        local_uniform.color_type[3] = 0.f;
        local_uniform.shadow_params[3] = 0.f;
        std::fill_n(local_uniform.shadow_matrices[0], 16, 0.f);
        auto& point_face = local_uniform.shadow_matrices[0];
        point_face[12] = point_face[15] = 1.f;
        point_face[14] = .5f;
        const float point_light = .4f * (1.f - .5f / 100.f) * std::sqrt(.5f);
        write_local();
        near(execute(local_fragment, push, false, weather_vs)[0][0], .1f + .125f * point_light,
            "unexpanded point shadow repeats its edge depth at the face seam");
        pad_point_shadow_projection(point_face, local_atlas.width);
        write_local();
        near(execute(local_fragment, push, false, weather_vs)[0][0], .1f + .875f * point_light,
            "padded point shadow samples distinct guard depths at the face seam");

        // Give the overlapping +X and +Z faces different visibility so a
        // hard face switch would pop as the same receiver crosses the seam.
        upload_solid_cube(memory, queue, commands, cmd, local_atlas, std::array<float, 4>{ .75f, 0, 0, 1 }, VK_IMAGE_LAYOUT_GENERAL);
        for (size_t texel = 0; texel < size_t(local_atlas.width) * local_atlas.height; ++texel)
        {
            const float depth = .25f;
            std::memcpy(tent_pixels.data() + texel * sizeof(float) * 4, &depth, sizeof(depth));
        }
        upload_optimal_image(memory, queue, commands, cmd, local_atlas.image, 1, 6, tent_pixels, { tent_region }, VK_IMAGE_LAYOUT_GENERAL);
        std::fill_n(point_face, 16, 0.f);
        point_face[3] = point_face[5] = point_face[8] = 1.f;
        point_face[2] = point_face[15] = .5f;
        point_face[14] = .25f;
        auto& z_face = local_uniform.shadow_matrices[4];
        std::fill_n(z_face, 16, 0.f);
        z_face[0] = z_face[5] = z_face[11] = 1.f;
        z_face[10] = z_face[12] = .5f;
        pad_point_shadow_projection(point_face, local_atlas.width);
        pad_point_shadow_projection(z_face, local_atlas.width);
        for (float offset : { -.001f, 0.f, .001f })
        {
            local_uniform.inverse_view_projection[12] = offset;
            write_local();
            near(execute(local_fragment, push, false, weather_vs)[0][0], .1f + .5f * point_light,
                "point shadow visibility is continuous across the cube face seam");
        }
        // Integrate an unobstructed view ray along the same seam. The +X
        // map is blocked, the +Z map is clear, and the sky contributes only volume.
        fill(memory, input[2], { 1.f, 0.f, 0.f, 0.f });
        fill(memory, input[19], { 1.f, 0.f, 0.f, 0.f });
        local_uniform.position_range[0] = 0.f;
        auto& volume_projection = local_uniform.inverse_view_projection;
        volume_projection[8] = 1.f;
        volume_projection[14] = .5f;
        local_uniform.debug_mode[1] = 5.f;
        local_uniform.debug_mode[2] = local_uniform.debug_mode[3] = 1.f;
        for (float offset : { -.001f, 0.f, .001f })
        {
            volume_projection[12] = .5f + offset;
            local_uniform.shadow_params[2] = 0.f;
            write_local();
            const float unshadowed = execute(local_fragment, push, false, weather_vs)[0][0] - .1f;
            if (unshadowed < .1f)
                throw std::runtime_error("point shadow volume fixture needs visible scattering");
            local_uniform.shadow_params[2] = 1.f;
            write_local();
            near(execute(local_fragment, push, false, weather_vs)[0][0], .1f + .5f * unshadowed,
                "volumetric point shadow is continuous across the cube face seam");
        }
        fill(memory, input[2], { .5f, 0.f, 0.f, 0.f });
        fill(memory, input[19], { .5f, 0.f, 0.f, 0.f });
        local_uniform = spot_before_point;
        // At 50 m, a one-metre caster/receiver gap is only 0.00004 in
        // perspective depth. A fixed 0.002 bias incorrectly removes the shadow.
        local_uniform.inverse_view_projection[10] = 100;
        local_uniform.position_range[3] = 100;
        std::fill_n(local_uniform.shadow_matrices[0], 16, 0.f);
        auto* projection = local_uniform.shadow_matrices[0];
        projection[0] = projection[5] = 1;
        projection[10] = 100.f / 99.9f;
        projection[11] = 1;
        projection[14] = -.1f * 100.f / 99.9f;
        local_uniform.shadow_params[1] = LOCAL_SHADOW_RECEIVER_OFFSET;
        write_local();
        const auto projected_depth = [&](float z)
        {
            return (projection[10] * z + projection[14]) / z;
        };
        upload_solid_cube(memory, queue, commands, cmd, local_atlas, std::array<float, 4>{ projected_depth(49), 0, 0, 1 }, VK_IMAGE_LAYOUT_GENERAL);
        near(execute(local_fragment, push, false, weather_vs)[0][0], .1f, "world-space bias preserves distant character shadows");
        upload_solid_cube(memory, queue, commands, cmd, local_atlas, std::array<float, 4>{ projected_depth(51), 0, 0, 1 }, VK_IMAGE_LAYOUT_GENERAL);
        near(execute(local_fragment, push, false, weather_vs)[0][0], .4f, "world-space bias preserves visible distant receivers");
        // Execute the paired-view foliage shaders, including both endpoint
        // weights and the facet bisector, with the real static vertex layout.
        triangle = prepared_triangle;
        for (auto& v : triangle)
        {
            std::copy_n(v.position, 3, v.normal);
            for (unsigned k = 0; k < 4; ++k)
                v.static_tangent[k] = v.static_bitangent[k] = 0;
            v.static_tangent[2] = v.static_bitangent[2] = 127;
            v.baked[0] = v.baked[1] = .5f;
        }
        check(vkMapMemory(device, vertex_memory, 0, VK_WHOLE_SIZE, 0, &mapped));
        std::memcpy(mapped, triangle.data(), sizeof(triangle));
        vkUnmapMemory(device, vertex_memory);
        fill(memory, input[0], { .4f, .3f, .2f, 1 });
        Push lod_push{};
        for (unsigned i = 0; i < 16; i += 5)
            lod_push.mvp[i] = 1;
        lod_push.threshold = -96.f / 255.f;
        for (float weight : { 0.f, .5f, 1.f })
        {
            lod_push.scale = weight;
            auto lod_pixel = execute(lod_fragment, lod_push, false, lod_vertex);
            near(lod_pixel[0][0], .4f, "paired foliage preserves albedo");
            near(lod_pixel[1][2], 1.f, "paired foliage normal survives view interpolation");
            near(lod_pixel[1][3], .9375f, "paired foliage preserves baked hemisphere");
        }
        fill(memory, input[1], { .5f, 1.f, .5f, .2f });
        lod_push.threshold = 96.f / 255.f;
        const auto atlas_pixel = execute(lod_fragment, lod_push, false, lod_vertex);
        near(atlas_pixel[1][1], 1.f, "foliage uses the authored normal atlas");
        near(atlas_pixel[1][3], .875f + .125f * .5f * .2f * 3.1f, "atlas modulates baked hemisphere");
        lod_push.threshold = 1.1f;
        near(execute(lod_fragment, lod_push, false, lod_vertex)[0][0], 0.f, "LOD fade removes coverage");
        fill(memory, input[1], pixels[1]);
        std::array<Vertex, 6> grass_quad{};
        const float quad_positions[6][2]{
            { -1, -1 },
            {  1, -1 },
            { -1,  1 },
            { -1,  1 },
            {  1, -1 },
            {  1,  1 }
        };
        for (unsigned i = 0; i < 6; ++i)
        {
            auto& v = grass_quad[i];
            v.position[0] = quad_positions[i][0];
            v.position[1] = quad_positions[i][1];
            v.position[2] = .25f;
            v.normal[2] = 1;
            v.uv[0] = v.uv[1] = .5f;
            v.lightmap_uv[0] = v.lightmap_uv[1] = .5f;
            v.baked[3] = 1;
        }
        check(vkMapMemory(device, vertex_memory, 0, VK_WHOLE_SIZE, 0, &mapped));
        std::memcpy(mapped, grass_quad.data(), sizeof(grass_quad));
        vkUnmapMemory(device, vertex_memory);
        Push grass_push{};
        std::fill_n(grass_push.rotation, 4, 0.f); // still detail wind, rather than an object quaternion
        for (unsigned i = 0; i < 16; i += 5)
            grass_push.mvp[i] = 1;
        fill(memory, input[0], { .7f, .3f, .2f, 1 });
        fill(memory, input[1], { .2f, .2f, .2f, .5f });
        const auto grass_result = execute(flat, grass_push, false, instanced_vertex, true);
        for (const auto& pixel : sprite_pixels)
            near(pixel[0], .7f, "both grass instances retain prototype albedo");
        if (grass_result[1][1] <= .5f || grass_result[1][2] <= .5f)
            throw std::runtime_error("detail normal must point up and away from the root");
        check(vkMapMemory(device, readback_memory, 0, VK_WHOLE_SIZE, 0, &mapped));
        float right_normal[4];
        std::memcpy(right_normal, static_cast<char*>(mapped) + (128 * 96) * 16 + 16, 16);
        vkUnmapMemory(device, readback_memory);
        near(right_normal[2], 1.f - grass_result[1][2], "detail yaw mirrors the stem-relative normal");
        near(right_normal[1], grass_result[1][1], "detail yaw preserves vertical lighting");
        const auto grass_opaque = module("level_opaque.ps.spv");
        const auto grass_hemi = execute(grass_opaque, grass_push, false, instanced_vertex, true);
        near(grass_hemi[1][3], .875f + .125f * .4f, "first grass instance keeps baked hemisphere");
        check(vkMapMemory(device, readback_memory, 0, VK_WHOLE_SIZE, 0, &mapped));
        std::memcpy(right_normal, static_cast<char*>(mapped) + (128 * 96) * 16 + 16, 16);
        vkUnmapMemory(device, readback_memory);
        near(right_normal[3], .875f + .125f * .8f, "second grass instance keeps baked hemisphere");

        // Compare the shipped wind VS with CPU-deformed geometry at 128x96.
        // Exercise both wave groups, changing time and DO_NO_WAVING.
        scene_test = true;
        // Compare coverage from both shipped tree variants. The same quad
        // supplies a wind weight and pivot in the lightmap UV channel.
        xr_vector<bool> first_tree;
        unsigned changed = 0;
        for (const float phase : { .03f, .43f })
        {
            Push ordinary = grass_push;
            ordinary.mvp[0] = .65f;
            ordinary.mvp[10] = .4f;
            ordinary.mvp[14] = .5f;
            ordinary.rotation[0] = .04f;
            ordinary.rotation[1] = .07f;
            ordinary.rotation[3] = phase;
            ordinary.matrices[2] = .55f;
            ordinary.matrices[6] = .1f;
            // The same normal must produce different lighting for exposed and sheltered leaves.
            const float hemi = first_tree.empty() ? .2f : .8f;
            for (auto& vertex : grass_quad)
                vertex.baked[3] = hemi;
            check(vkMapMemory(device, vertex_memory, 0, VK_WHOLE_SIZE, 0, &mapped));
            std::memcpy(mapped, grass_quad.data(), sizeof(grass_quad));
            vkUnmapMemory(device, vertex_memory);
            const auto check_hemi = [&](const Push& constants, VkShaderModule shader)
            {
                execute(grass_opaque, constants, false, shader, true);
                check(vkMapMemory(device, readback_memory, 0, VK_WHOLE_SIZE, 0, &mapped));
                float normal[4];
                std::memcpy(normal, static_cast<char*>(mapped) + (128 * 96 + 128 * 48 + 64) * sizeof(normal), sizeof(normal));
                vkUnmapMemory(device, readback_memory);
                near(normal[3], .875f + .125f * hemi, "level geometry preserves baked hemisphere");
            };
            check_hemi(ordinary, vs);
            check_hemi(ordinary, tree_vertex);
            xr_vector<bool> reference;
            for (const auto& pixel : scene_pixels)
                reference.push_back(pixel[0] > .1f);
            Push table = grass_push;
            std::copy_n(ordinary.mvp, 16, table.mvp);
            table.threshold = ordinary.rotation[0];
            table.scale = ordinary.rotation[1];
            table.padding[1] = phase;
            table.modes[0] = ordinary.matrices[2];
            table.modes[1] = ordinary.matrices[6];
            check_hemi(table, table_tree_vertex);
            for (size_t i = 0; i < reference.size(); ++i)
            {
                if ((scene_pixels[i][0] > .1f) != reference[i])
                    throw std::runtime_error("bindless tree wind coverage differs");
                if (!first_tree.empty() && first_tree[i] != reference[i])
                    ++changed;
            }
            first_tree = std::move(reference);
        }
        vkDestroyShaderModule(device, grass_opaque, nullptr);
        if (changed < 100)
            throw std::runtime_error("tree wind did not animate");
        std::cout << "Bindless tree wind matches ordinary coverage at both phases\n";
        const auto still_quad = grass_quad;
        auto reference_push = grass_push;
        std::fill_n(reference_push.rotation, 4, 0.f);
        reference_push.rotation[3] = 1.f;
        bool tested_first_wave = false, tested_second_wave = false;
        std::array<std::array<float, 4>, 128 * 96> previous_wind_pixels{};
        unsigned animated_changes = 0;
        for (const float root_x : { -.4f, .35f })
        {
            DetailInstance test_instances[]{ detail_instance(root_x, 0.f, .5f, .7f, .6f), detail_instance(100.f, 0.f, .5f, 0.f, .6f) };
            test_instances[0].interaction[0] = .35f;
            test_instances[0].interaction[1] = -.2f;
            tested_second_wave |= detail_second_wave(root_x, .5f);
            tested_first_wave |= !detail_second_wave(root_x, .5f);
            check(vkMapMemory(device, instance_memory, 0, VK_WHOLE_SIZE, 0, &mapped));
            std::memcpy(mapped, test_instances, sizeof(test_instances));
            vkUnmapMemory(device, instance_memory);
            for (const uint32_t flags : { 0u, 1u })
                for (const float phase : { .07f, .43f })
                {
                    DetailWindParameters wind{
                        { .9f, .3f, -.5f, .6f },
                        phase
                    };
                    auto wind_push = grass_push;
                    wind_push.matrices[2] = phase;
                    std::copy_n(wind.directions, 4, wind_push.rotation);
                    auto prototype = still_quad;
                    float minimum_y = prototype[0].position[1], maximum_y = minimum_y;
                    for (const auto& vertex : prototype)
                    {
                        minimum_y = std::min(minimum_y, vertex.position[1]);
                        maximum_y = std::max(maximum_y, vertex.position[1]);
                    }
                    for (auto& vertex : prototype)
                        vertex.lightmap_uv[0] = detail_wind_weight(vertex.position[1], maximum_y - minimum_y, flags);
                    check(vkMapMemory(device, vertex_memory, 0, VK_WHOLE_SIZE, 0, &mapped));
                    std::memcpy(mapped, prototype.data(), sizeof(prototype));
                    vkUnmapMemory(device, vertex_memory);
                    execute(flat, wind_push, false, instanced_vertex, true);
                    const auto gpu_pixels = scene_pixels;
                    if (!flags && phase == .07f)
                        previous_wind_pixels = gpu_pixels;
                    if (!flags && phase == .43f)
                        for (size_t pixel = 0; pixel < gpu_pixels.size(); ++pixel)
                            animated_changes += std::abs(gpu_pixels[pixel][0] - previous_wind_pixels[pixel][0]) > .1f;
                    auto deformed = prototype;
                    for (auto& vertex : deformed)
                    {
                        const auto p = detail_transform(test_instances[0], vertex.position);
                        const auto displacement = detail_wind_displacement(p.data(), test_instances[0].position_scale, vertex.lightmap_uv[0], wind);
                        for (unsigned axis = 0; axis < 3; ++axis)
                            vertex.position[axis] = p[axis] + displacement[axis];
                        const float contact_weight = std::max(p[1] - test_instances[0].position_scale[1], 0.f) * std::clamp(vertex.lightmap_uv[0], 0.f, 1.f);
                        vertex.position[0] += test_instances[0].interaction[0] * contact_weight;
                        vertex.position[2] += test_instances[0].interaction[1] * contact_weight;
                        const float c = test_instances[0].rotation[0], s = test_instances[0].rotation[1];
                        const float x = vertex.normal[0], z = vertex.normal[2];
                        vertex.normal[0] = c * x + s * z;
                        vertex.normal[2] = -s * x + c * z;
                    }
                    check(vkMapMemory(device, vertex_memory, 0, VK_WHOLE_SIZE, 0, &mapped));
                    std::memcpy(mapped, deformed.data(), sizeof(deformed));
                    vkUnmapMemory(device, vertex_memory);
                    execute(flat, reference_push, false, VK_NULL_HANDLE, true);
                    unsigned mismatches = 0;
                    for (size_t pixel = 0; pixel < gpu_pixels.size(); ++pixel)
                        mismatches += std::abs(gpu_pixels[pixel][0] - scene_pixels[pixel][0]) > .015f;
                    if (mismatches > 8)
                        throw std::runtime_error("detail wind VS/CPU raster mismatch: " + std::to_string(mismatches));
                }
        }
        if (!tested_first_wave || !tested_second_wave || animated_changes < 10)
            throw std::runtime_error("detail wind raster did not exercise both waves/animation");
        std::cout << "Instanced detail wind raster, both waves and DO_NO_WAVING passed\n";
        scene_test = false;
        check(vkMapMemory(device, vertex_memory, 0, VK_WHOLE_SIZE, 0, &mapped));
        std::memcpy(mapped, still_quad.data(), sizeof(still_quad));
        vkUnmapMemory(device, vertex_memory);
        check(vkMapMemory(device, instance_memory, 0, VK_WHOLE_SIZE, 0, &mapped));
        std::memcpy(mapped, detail_instances, sizeof(detail_instances));
        vkUnmapMemory(device, instance_memory);
        fill(memory, input[0], { .7f, .3f, .2f, 0 });
        grass_push.threshold = .5f;
        const auto grass_cutout = module("level_cutout.ps.spv");
        execute(grass_cutout, grass_push, false, instanced_vertex, true);
        for (const auto& pixel : sprite_pixels)
            near(pixel[0], 0, "instanced cutout discards transparent grass texels");
        vkDestroyShaderModule(device, grass_cutout, nullptr);
        // A real two-dimensional scene exposes vertical sampling errors and
        // stale opaque snapshots that a 128x1 strip cannot detect. The red
        // channel is X, green is Y, and blue marks transparent water.
        const auto scene_image = image(memory, format, VK_IMAGE_TILING_LINEAR, VK_IMAGE_USAGE_SAMPLED_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 1, 128, 1, 96);
        check(vkMapMemory(device, scene_image.memory, 0, VK_WHOLE_SIZE, 0, &mapped));
        VkImageSubresource scene_subresource{ VK_IMAGE_ASPECT_COLOR_BIT, 0, 0 };
        VkSubresourceLayout scene_layout{};
        vkGetImageSubresourceLayout(device, scene_image.image, &scene_subresource, &scene_layout);
        for (unsigned y = 0; y < 96; ++y)
            for (unsigned x = 0; x < 128; ++x)
            {
                const float rgba[]{ float(x) / 127, float(y) / 95, .85f, 1 };
                std::memcpy(static_cast<uint8_t*>(mapped) + scene_layout.offset + y * scene_layout.rowPitch + x * 16, rgba, sizeof(rgba));
            }
        vkUnmapMemory(device, scene_image.memory);
        check(vkResetCommandPool(device, commands, 0));
        VkCommandBufferBeginInfo scene_begin{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        check(vkBeginCommandBuffer(cmd, &scene_begin));
        VkImageMemoryBarrier scene_barrier{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER };
        scene_barrier.oldLayout = VK_IMAGE_LAYOUT_PREINITIALIZED;
        scene_barrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        scene_barrier.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
        scene_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        scene_barrier.srcQueueFamilyIndex = scene_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        scene_barrier.image = scene_image.image;
        scene_barrier.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &scene_barrier);
        check(vkEndCommandBuffer(cmd));
        VkSubmitInfo scene_submit{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
        scene_submit.commandBufferCount = 1;
        scene_submit.pCommandBuffers = &cmd;
        check(vkQueueSubmit(queue, 1, &scene_submit, VK_NULL_HANDLE));
        check(vkQueueWaitIdle(queue));
        scene_test = true;
        triangle = prepared_triangle;
        for (auto& vertex : triangle)
            vertex.position[2] = .5f;
        check(vkMapMemory(device, vertex_memory, 0, VK_WHOLE_SIZE, 0, &mapped));
        std::memcpy(mapped, triangle.data(), sizeof(triangle));
        vkUnmapMemory(device, vertex_memory);
        fill(memory, input[19], { 1, 0, 0, 1 });
        fill(memory, input[0], { 127.f / 255, 127.f / 255, .1f, 1 });
        Push scene_push = push;
        scene_push.threshold = 0;
        scene_push.scale = 1.f / 128;
        scene_push.padding[0] = 1.f / 96;
        scene_images[0].imageView = scene_image.view;
        vkUpdateDescriptorSets(device, 1, &scene_writes[0], 0, nullptr);
        execute(distort_ps, scene_push, false, distort_vs);
        for (unsigned y = 1; y < 95; y += 7)
            for (unsigned x = 1; x < 127; x += 9)
            {
                const auto& p = scene_pixels[y * 128 + x];
                near(p[0], float(x) / 127, "2D neutral refraction preserves X");
                near(p[1], float(y) / 95, "2D neutral refraction preserves Y");
                near(p[2], .85f, "2D refraction retains transparent water");
            }
        // Both axes, both signs, and all four screen edges: a one-row
        // fixture cannot expose a vertical inversion or a wrong Y pixel size.
        for (const auto& field : std::array<std::array<float, 4>, 4>{
                 { { 1, 127.f / 255, 0, 1 }, { 0, 127.f / 255, 0, 1 }, { 127.f / 255, 1, 0, 1 }, { 127.f / 255, 0, 0, 1 } }
        })
        {
            fill(memory, input[0], field);
            execute(distort_ps, scene_push, false, distort_vs);
            for (unsigned y : { 0u, 32u, 63u, 95u })
                for (unsigned x : { 0u, 42u, 85u, 127u })
                {
                    const float sx = std::clamp((x + .5f) / 128 + (field[0] - 127.f / 255) * .05f, .5f / 128, 1 - .5f / 128);
                    const float sy = std::clamp((y + .5f) / 96 + (field[1] - 127.f / 255) * .05f, .5f / 96, 1 - .5f / 96);
                    const auto& p = scene_pixels[y * 128 + x];
                    near(p[0], (sx * 128 - .5f) / 127, "2D refraction X displacement and edge clamp");
                    near(p[1], (sy * 96 - .5f) / 95, "2D refraction Y displacement and edge clamp");
                }
        }
        // Foreground geometry must not be pulled into the particle.
        fill(memory, input[19], { 0, 0, 0, 1 });
        execute(distort_ps, scene_push, false, distort_vs);
        near(scene_pixels[32 * 128 + 42][1], 32.f / 95, "2D foreground depth cancels displaced sampling");
        fill(memory, input[19], { 1, 0, 0, 1 });
        fill(memory, input[0], { 127.f / 255, 127.f / 255, .1f, 1 });
        // Encode the particle field first, then use that output to displace
        // the complete scene. No scene color enters the particle pass.
        fill(memory, input[0], { 1, 127.f / 255, 0, 1 });
        scene_push.padding[1] = 1;
        execute(distort_ps, scene_push, false, distort_vs);
        near(scene_pixels[48 * 128 + 64][0], 1.f, "particle pass stores field rather than scene color");
        const auto field = image(memory, format, VK_IMAGE_TILING_LINEAR, VK_IMAGE_USAGE_SAMPLED_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 1, 128, 1, 96);
        VkSubresourceLayout field_layout{};
        vkGetImageSubresourceLayout(device, field.image, &scene_subresource, &field_layout);
        check(vkMapMemory(device, field.memory, 0, VK_WHOLE_SIZE, 0, &mapped));
        for (unsigned y = 0; y < 96; ++y)
        {
            auto* row = static_cast<uint8_t*>(mapped) + field_layout.offset + y * field_layout.rowPitch;
            std::memcpy(row, scene_pixels.data() + y * 128, 128 * 16);
            const float neutral[]{ 127.f / 255, 127.f / 255, 0, 1 };
            for (unsigned x = 0; x < 32; ++x)
                std::memcpy(row + x * sizeof(neutral), neutral, sizeof(neutral));
        }
        vkUnmapMemory(device, field.memory);
        check(vkResetCommandPool(device, commands, 0));
        check(vkBeginCommandBuffer(cmd, &scene_begin));
        scene_barrier.image = field.image;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &scene_barrier);
        check(vkEndCommandBuffer(cmd));
        check(vkQueueSubmit(queue, 1, &scene_submit, VK_NULL_HANDLE));
        check(vkQueueWaitIdle(queue));

        struct alignas(16)
        {
            WaterSceneUniform scene;
            uint32_t wave_count[4]{};
        } scene_constants{};

        for (unsigned i = 0; i < 16; i += 5)
            scene_constants.scene.inverse_view_projection[i] = 1;
        scene_constants.scene.fog_plane[1] = -1.f;
        check(vkMapMemory(device, weather_memory, 0, VK_WHOLE_SIZE, 0, &mapped));
        std::memcpy(mapped, &scene_constants, sizeof(scene_constants));
        vkUnmapMemory(device, weather_memory);
        const VkDescriptorBufferInfo scene_info{ weather_uniform, 0, sizeof(scene_constants) };
        const VkDescriptorImageInfo composite_images[]{
            { sampler, scene_image.view, VK_IMAGE_LAYOUT_GENERAL },
            { sampler,       field.view, VK_IMAGE_LAYOUT_GENERAL },
            { sampler,   input[19].view, VK_IMAGE_LAYOUT_GENERAL }
        };
        VkWriteDescriptorSet composite_writes[4]{};
        for (uint32_t i = 0; i < 4; ++i)
        {
            auto& write = composite_writes[i];
            write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            write.dstSet = composite_set;
            write.dstBinding = i;
            write.descriptorCount = 1;
            write.descriptorType = i < 3 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            if (i < 3)
                write.pImageInfo = &composite_images[i];
            else
                write.pBufferInfo = &scene_info;
        }
        vkUpdateDescriptorSets(device, 4, composite_writes, 0, nullptr);
        execute(composite_ps, scene_push, false, weather_vs);
        const auto& composited = scene_pixels[48 * 128 + 64];
        near(composited[0], (64.f + (1.f - 127.f / 255) * .05f * 128) / 127, "field displaces complete scene once");
        near(composited[1], 48.f / 95, "neutral vertical component");
        near(composited[2], .85f, "composite preserves water in scene snapshot");
        near(scene_pixels[48 * 128 + 16][2], .85f, "copied mask restores the scene at neutral pixels");
        Push preserve_scene = scene_push;
        preserve_scene.threshold = 1.f;
        execute(composite_ps, preserve_scene, false, weather_vs);
        near(scene_pixels[48 * 128 + 16][2], 0.f, "direct mask leaves the destination at neutral pixels");
        near(scene_pixels[48 * 128 + 64][0], (64.f + (1.f - 127.f / 255) * .05f * 128) / 127, "direct mask still displaces a nonneutral pixel");
        // A moving surface must not import a landmark from the mirrored opaque frame.
        scene_constants.scene.camera_position[1] = 1.5f;
        check(vkMapMemory(device, weather_memory, 0, VK_WHOLE_SIZE, 0, &mapped));
        std::memcpy(mapped, &scene_constants, sizeof(scene_constants));
        vkUnmapMemory(device, weather_memory);
        for (auto& vertex : triangle)
        {
            vertex.normal[0] = vertex.normal[2] = 0.f;
            vertex.normal[1] = 1.f;
        }
        check(vkMapMemory(device, vertex_memory, 0, VK_WHOLE_SIZE, 0, &mapped));
        std::memcpy(mapped, triangle.data(), sizeof(triangle));
        vkUnmapMemory(device, vertex_memory);
        fill(memory, input[0], { .5f, .5f, .5f, 1 });
        scene_push.padding[1] = .5f;
        for (float time : { 0.f, .12f, .24f })
        {
            scene_push.threshold = time;
            execute(water_ps, scene_push, false, water_vs);
            near(scene_pixels[80 * 128 + 64][1], 80.f / 95.f, "moving water samples only the submerged scene");
        }
        // A perspective divide separates the lake bed from the surface.
        // Deep water must hide the landmark even with soft edges disabled.
        scene_constants.scene.inverse_view_projection[11] = -.9f;
        check(vkMapMemory(device, weather_memory, 0, VK_WHOLE_SIZE, 0, &mapped));
        std::memcpy(mapped, &scene_constants, sizeof(scene_constants));
        vkUnmapMemory(device, weather_memory);
        execute(water_ps, scene_push, false, water_vs);
        near(scene_pixels[80 * 128 + 64][1], .16f, "deep water attenuates the submerged scene");
        near(scene_pixels[80 * 128 + 64][3], 1.f, "the lake bed cannot leak through the blend");
        scene_push.threshold = 0.f;
        {
            using namespace motion_scene;
            constexpr auto HostImage = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            const auto atlas = image(memory, format, VK_IMAGE_TILING_LINEAR, VK_IMAGE_USAGE_SAMPLED_BIT, HostImage, 1, Width, 1, Height);
            const auto wall_depth = image(memory, format, VK_IMAGE_TILING_LINEAR, VK_IMAGE_USAGE_SAMPLED_BIT, HostImage, 1, Width, 1, Height);
            auto upload_pixels = [&](const Image& target, const Frame& pixels, VkImageLayout old_layout = VK_IMAGE_LAYOUT_GENERAL)
            {
                VkSubresourceLayout layout{};
                vkGetImageSubresourceLayout(device, target.image, &scene_subresource, &layout);
                check(vkMapMemory(device, target.memory, 0, VK_WHOLE_SIZE, 0, &mapped));
                for (unsigned y = 0; y < Height; ++y)
                    std::memcpy(static_cast<uint8_t*>(mapped) + layout.offset + y * layout.rowPitch, pixels.data() + y * Width, Width * sizeof(Pixel));
                vkUnmapMemory(device, target.memory);
                check(vkResetCommandPool(device, commands, 0));
                check(vkBeginCommandBuffer(cmd, &scene_begin));
                scene_barrier.image = target.image;
                scene_barrier.oldLayout = old_layout;
                vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &scene_barrier);
                check(vkEndCommandBuffer(cmd));
                check(vkQueueSubmit(queue, 1, &scene_submit, VK_NULL_HANDLE));
                check(vkQueueWaitIdle(queue));
            };
            const auto update_texture = [&](VkWriteDescriptorSet write, const Image& target)
            {
                const VkDescriptorImageInfo info{ sampler, target.view, VK_IMAGE_LAYOUT_GENERAL };
                write.pImageInfo = &info;
                vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);
            };
            // Set XRAY_VK_MOTION_FRAMES to an existing directory to export
            // the paired 48-frame reproductions along with the pixel checks.
            const char* output = std::getenv("XRAY_VK_MOTION_FRAMES");
            const unsigned frame_count = output ? 48 : 3;
            auto save_frame = [&](const char* scene, unsigned number, const Frame& left, const Frame& right)
            {
                if (output)
                    write_pair(std::string(output) + "/" + scene + "-" + std::to_string(100 + number) + ".ppm", left, right);
            };
            const auto lake_camera = Camera({ 0, 1.55f, 0 }, 0, .21f, .48f);
            const auto lake_projection = lake_camera.projection();
            const auto lake_inverse = lake_camera.inverse_projection();
            std::copy(lake_inverse.begin(), lake_inverse.end(), scene_constants.scene.inverse_view_projection);
            std::copy(lake_camera.eye.begin(), lake_camera.eye.end(), scene_constants.scene.camera_position);
            check(vkMapMemory(device, weather_memory, 0, VK_WHOLE_SIZE, 0, &mapped));
            std::memcpy(mapped, &scene_constants, sizeof(scene_constants));
            vkUnmapMemory(device, weather_memory);

            Frame lake{}, ring{};
            std::array<bool, Width * Height> above_water{};
            for (unsigned y = 0; y < Height; ++y)
                for (unsigned x = 0; x < Width; ++x)
                {
                    const auto ray = lake_camera.ray(x, y);
                    const auto index = y * Width + x;
                    above_water[index] = ray[1] >= 0.f || -lake_camera.eye[1] * ray[2] / ray[1] > 11.f;
                    if (above_water[index])
                    {
                        const float post_x = 11.f * ray[0] / ray[2];
                        const bool post = std::abs(post_x - .28f * std::round(post_x / .28f)) < .04f;
                        lake[index] = post ? Pixel{ .24f, .19f, .11f, 1.f } : Pixel{ .61f, .72f, .74f, 1.f };
                    }
                    else
                    {
                        const float t = -lake_camera.eye[1] / ray[1];
                        const float pattern = .05f * std::sin(t * ray[0] * 15.f + t * ray[2] * 7.f);
                        lake[index] = { .20f + pattern, .36f + pattern, .42f + pattern, 1.f };
                    }
                    const float u = (2.f * (x + .5f) / Width - 1.f);
                    const float v = (2.f * (y + .5f) / Height - 1.f);
                    const float r = std::hypot(u, v);
                    const float weight = std::max(0.f, 1.f - std::abs(r - .72f) * 15.f);
                    ring[index] = { 127.f / 255.f + .44f * u, 127.f / 255.f + .44f * v, 0.f, weight };
                }
            upload_pixels(scene_image, lake);
            upload_pixels(atlas, ring, VK_IMAGE_LAYOUT_PREINITIALIZED);
            update_texture(writes[0], atlas);
            Push ripple = scene_push;
            std::copy(lake_projection.begin(), lake_projection.end(), ripple.mvp);
            ripple.threshold = 0;
            ripple.padding[1] = 1;
            unsigned upright_above = 0, flat_above = 0, flat_below = 0;
            for (unsigned frame = 0; frame < frame_count; ++frame)
            {
                const float progress = float(frame) / (frame_count - 1);
                const unsigned step = std::min(2u, unsigned(progress * 3));
                const float age = progress * 3.f - step;
                const Point contact{ (float(step) - 1.f) * .58f, 0.f, 8.8f - step * .75f };
                const Point simulated{ contact[0], .25f + age * .35f, contact[2] };
                const ParticleEmitterBasis impact_frame{
                    { 1.f, 0.f,  0.f },
                    { 0.f, 0.f, -1.f },
                    { 0.f, 1.f,  0.f }
                };
                const Point normal = particle_water_plane_normal(impact_frame);
                const bool water_effect =
                    is_water_contact_effect(step == 1 ? "hit_fx\\effects\\hit_water_hit_distort" : "hit_fx\\effects\\hit_water_hit_distort_big");
                const float radius = .82f + .55f * age;
                Frame upright{}, upright_difference{};
                for (bool horizontal : { false, true })
                {
                    const bool anchored = horizontal && water_effect;
                    const auto impact = anchored ? project_particle_to_water(simulated, contact, normal) : simulated;
                    const auto axes = anchored ? particle_face_basis(normal) :
                                                 ParticleSpriteBasis{
                                                     { 1, 0, 0 },
                                                     { 0, 1, 0 }
                    };
                    std::array<Vertex, 6> quad{};
                    constexpr unsigned corners[]{ 0, 1, 2, 0, 2, 3 };
                    for (unsigned i = 0; i < quad.size(); ++i)
                    {
                        const auto corner = particle_sprite_corner(corners[i], radius, radius, 0.f);
                        auto& vertex = quad[i];
                        for (unsigned axis = 0; axis < 3; ++axis)
                        {
                            vertex.position[axis] = impact[axis] + axes.right[axis] * corner.right + axes.up[axis] * corner.up;
                            vertex.baked[axis] = 1.f - .35f * age;
                        }
                        vertex.baked[3] = 1.f;
                        vertex.uv[0] = corner.u;
                        vertex.uv[1] = corner.v;
                    }
                    check(vkMapMemory(device, vertex_memory, 0, VK_WHOLE_SIZE, 0, &mapped));
                    std::memcpy(mapped, quad.data(), sizeof(quad));
                    vkUnmapMemory(device, vertex_memory);
                    distortion_mask = true;
                    execute(distort_ps, ripple, false, distort_vs, true);
                    distortion_mask = false;
                    upload_pixels(field, scene_pixels);
                    execute(composite_ps, ripple, false, weather_vs);
                    Frame changed{};
                    for (unsigned i = 0; i < scene_pixels.size(); ++i)
                    {
                        if (output)
                            changed[i] = above_water[i] ? Pixel{ .15f, .15f, .16f, 1.f } : Pixel{ .07f, .11f, .14f, 1.f };
                        const float difference = std::abs(scene_pixels[i][0] - lake[i][0]) + std::abs(scene_pixels[i][1] - lake[i][1]);
                        if (difference < .045f)
                            continue;
                        if (above_water[i])
                            ++(horizontal ? flat_above : upright_above);
                        else if (horizontal)
                            ++flat_below;
                        if (output)
                            changed[i] = above_water[i] ? Pixel{ 1.f, .57f, .10f, 1.f } : Pixel{ .22f, .81f, 1.f, 1.f };
                    }
                    if (!horizontal)
                    {
                        upright = scene_pixels;
                        upright_difference = changed;
                    }
                    else
                    {
                        save_frame("water", frame, upright, scene_pixels);
                        save_frame("water-diff", frame, upright_difference, changed);
                    }
                }
            }
            if (upright_above < frame_count * 5 || flat_above != 0 || flat_below < frame_count)
                throw std::runtime_error("moving particle scene did not isolate above-water distortion");
            std::cout << "Water, changed pixels over " << frame_count << " frames: upright above water " << upright_above << ", flat above water " << flat_above
                      << ", flat below water " << flat_below << '\n';

            // Local-light draws bind weather_set as set 0, so updating the
            // generic `set` descriptors above would leave the shader reading
            // the unrelated 1x1 albedo/depth fixtures. Bind the wall scene to
            // the actual local-light G-buffer and restore its original inputs
            // after the camera-turn regression.
            auto local_albedo_write = writes[0];
            local_albedo_write.dstSet = weather_set;
            auto local_depth_write = writes[2];
            local_depth_write.dstSet = weather_set;
            update_texture(local_albedo_write, scene_image);
            update_texture(local_depth_write, wall_depth);

            // Shift a depth boundary into and out of the quad of one lit
            // foreground pixel. Its material normal is bumped, so a
            // fallback to that normal alone would still cast a false shadow.
            update_texture(local_albedo_write, input[0]);
            local_uniform = spot_before_point;
            local_uniform.inverse_view_projection[5] = .75f;
            fill(memory, input[1], { .6294095f, .5f, .0170371f, 1.f });
            upload_solid_cube(memory, queue, commands, cmd, local_atlas, std::array<float, 4>{ .501f, 0, 0, 1 }, VK_IMAGE_LAYOUT_GENERAL);
            constexpr unsigned receiver_pixel = 48 * Width + 62;
            for (const auto& foreground : {
                     std::pair{  0u, 64u },
                     std::pair{  0u, 63u },
                     std::pair{ 62u, 63u }
            })
            {
                Frame depth_pixels{};
                for (unsigned y = 0; y < Height; ++y)
                    for (unsigned x = 0; x < Width; ++x)
                        depth_pixels[y * Width + x][0] = x >= foreground.first && x < foreground.second ? .5f : .525f;
                upload_pixels(wall_depth, depth_pixels, foreground.second == 64 ? VK_IMAGE_LAYOUT_PREINITIALIZED : VK_IMAGE_LAYOUT_GENERAL);
                local_uniform.shadow_params[2] = 0.f;
                write_local();
                execute(local_fragment, push, false, weather_vs);
                const float lit = scene_pixels[receiver_pixel][0];
                if (lit <= .2f)
                    throw std::runtime_error("depth-edge control lamp was not visible");
                local_uniform.shadow_params[2] = 1.f;
                write_local();
                execute(local_fragment, push, false, weather_vs);
                near(scene_pixels[receiver_pixel][0], lit, "local shadow stays lit beside a depth discontinuity");
            }

            // Change the aspect of the receiver's screen-space footprint
            // while keeping the observed point and its shadow-map taps fixed.
            const float ordinary_projection = scene_pixels[receiver_pixel][0];
            constexpr float receiver_y = 1.f - 2.f * (48.f + .5f) / Height;
            constexpr float foreshortened_y = .005f;
            local_uniform.inverse_view_projection[13] += (local_uniform.inverse_view_projection[5] - foreshortened_y) * receiver_y;
            local_uniform.inverse_view_projection[5] = foreshortened_y;
            write_local();
            execute(local_fragment, push, false, weather_vs);
            near(scene_pixels[receiver_pixel][0], ordinary_projection, "local shadow receiver is stable with an elongated pixel footprint");

            update_texture(local_albedo_write, scene_image);
            fill(memory, input[1], { .5f, .5f, 0, 1 });
            fill(memory, input[5], { 0, 0, 0, 0 });
            upload_solid_cube(memory, queue, commands, cmd, local_atlas, std::array<float, 4>{ .25f, 0, 0, 1 }, VK_IMAGE_LAYOUT_GENERAL);
            local_uniform = {};
            set_local_shadow_tiles();
            constexpr Point Lamp{ -.75f, 0.f, 7.75f };
            constexpr float Range = 1.65f;
            std::copy(Lamp.begin(), Lamp.end(), local_uniform.position_range);
            local_uniform.position_range[3] = Range;
            local_uniform.direction_cone[0] = .9486833f;
            local_uniform.direction_cone[2] = .3162278f;
            local_uniform.direction_cone[3] = std::cos(.65f);
            local_uniform.color_type[0] = 2.6f;
            local_uniform.color_type[1] = 2.0f;
            local_uniform.color_type[2] = 1.2f;
            local_uniform.color_type[3] = 1.f;
            local_uniform.shadow_matrices[0][0] = .65f;
            local_uniform.shadow_matrices[0][5] = .65f;
            local_uniform.shadow_matrices[0][14] = .5f;
            local_uniform.shadow_matrices[0][15] = 1.f;
            float legacy_min = 1.f, legacy_max = 0.f, fixed_min = 1.f, fixed_max = 0.f;
            for (unsigned frame = 0; frame < frame_count; ++frame)
            {
                const float phase = float(frame) / (frame_count - 1);
                const float yaw = .8f * std::sin(phase * 3.14159265f);
                const Camera camera({ 0, 0, 0 }, yaw, 0, 1.2f);
                const auto inverse = camera.inverse_projection();
                std::copy(inverse.begin(), inverse.end(), local_uniform.inverse_view_projection);
                Frame wall{}, depth_pixels{};
                for (unsigned y = 0; y < Height; ++y)
                    for (unsigned x = 0; x < Width; ++x)
                    {
                        const auto ray = camera.ray(x, y);
                        const auto i = y * Width + x;
                        if (ray[2] <= 0.f)
                        {
                            depth_pixels[i][0] = 1.f;
                            continue;
                        }
                        const float t = 8.f / ray[2];
                        const float wx = t * ray[0], wy = t * ray[1];
                        const bool panel = std::abs(wx) < .55f && std::abs(wy) < .45f;
                        const bool border = panel && (std::abs(wx) > .46f || std::abs(wy) > .37f);
                        const bool grille = panel && std::abs(wx) < .30f && wy < .08f && wy > -.29f && std::cos(wx * 100.f) * std::cos(wy * 85.f) > .12f;
                        const float grain = .07f * std::cos(wx * 11.f + std::sin(wy * 18.f)) * std::sin(wy * 22.f);
                        wall[i] = border || grille ? Pixel{ .29f, .25f, .18f, 1.f } :
                            panel                  ? Pixel{ .79f, .70f, .50f, 1.f } :
                                                     Pixel{ .45f + grain, .36f + grain, .24f + grain, 1.f };
                        depth_pixels[i][0] = Camera::A + Camera::B / t;
                    }
                upload_pixels(scene_image, wall);
                upload_pixels(wall_depth, depth_pixels);
                const auto sample = camera.screen({ 0, .15f, 8.f });
                const unsigned pixel = unsigned(sample[1]) * Width + unsigned(sample[0]);
                const unsigned area = camera.clipped_light_area(Lamp, Range);
                Frame legacy{};
                for (bool fixed : { false, true })
                {
                    LocalShadowBudget budget{ 2, 0, 1 };
                    local_uniform.shadow_params[2] = fixed ? budget.reserve(true, true, dot(Lamp, Lamp), Range) >= 0 : area * 20 >= Width * Height;
                    write_local();
                    execute(local_fragment, push, false, weather_vs);
                    const float value = scene_pixels[pixel][0];
                    auto& minimum = fixed ? fixed_min : legacy_min;
                    auto& maximum = fixed ? fixed_max : legacy_max;
                    minimum = std::min(minimum, value);
                    maximum = std::max(maximum, value);
                    // Add the same neutral ambient background to both panels
                    // so the fixture's wall and switch stay visible in shadow.
                    for (unsigned i = 0; i < scene_pixels.size(); ++i)
                        for (unsigned channel = 0; channel < 3; ++channel)
                            scene_pixels[i][channel] += .32f * wall[i][channel] - .10f;
                    if (!fixed)
                        legacy = scene_pixels;
                    else
                        save_frame("light", frame, legacy, scene_pixels);
                }
            }
            if (legacy_max - legacy_min < .15f || fixed_max - fixed_min > .01f)
                throw std::runtime_error("camera turn shadow range old=" +
                    std::to_string(legacy_min) +
                    ".." +
                    std::to_string(legacy_max) +
                    " fixed=" +
                    std::to_string(fixed_min) +
                    ".." +
                    std::to_string(fixed_max));
            std::cout << "Light, same wall panel during yaw: old " << legacy_min << ".." << legacy_max << ", 0.9.191 " << fixed_min << ".." << fixed_max << '\n';
            update_texture(local_albedo_write, input[0]);
            update_texture(local_depth_write, input[19]);

            check(vkMapMemory(device, vertex_memory, 0, VK_WHOLE_SIZE, 0, &mapped));
            std::memcpy(mapped, triangle.data(), sizeof(triangle));
            vkUnmapMemory(device, vertex_memory);
            update_texture(writes[0], input[0]);
            update_texture(writes[2], input[2]);
            for (const auto& asset : { atlas, wall_depth })
            {
                vkDestroyImageView(device, asset.view, nullptr);
                vkDestroyImage(device, asset.image, nullptr);
                vkFreeMemory(device, asset.memory, nullptr);
            }
        }
        vkDestroyShaderModule(device, water_ps, nullptr);
        vkDestroyShaderModule(device, water_vs, nullptr);
        vkDestroyImageView(device, field.view, nullptr);
        vkDestroyImage(device, field.image, nullptr);
        vkFreeMemory(device, field.memory, nullptr);
        vkDestroyShaderModule(device, composite_ps, nullptr);
        vkDestroyPipelineLayout(device, composite_pipeline_layout, nullptr);
        vkDestroyDescriptorSetLayout(device, composite_descriptor, nullptr);
        scene_push.padding[1] = 0;
        fill(memory, input[0], { 127.f / 255, 127.f / 255, .1f, 1 });

        // Negative control: the old opaque-only snapshot contains no water.
        scene_images[0].imageView = input[3].view;
        vkUpdateDescriptorSets(device, 1, &scene_writes[0], 0, nullptr);
        fill(memory, input[3], { .2f, .3f, .05f, 1 });
        execute(distort_ps, scene_push, false, distort_vs);
        near(scene_pixels[48 * 128 + 64][2], .05f, "stale snapshot visibly replaces water with the opaque background");
        vkDestroyImageView(device, scene_image.view, nullptr);
        vkDestroyImage(device, scene_image.image, nullptr);
        vkFreeMemory(device, scene_image.memory, nullptr);
        vkDestroyShaderModule(device, tree_vertex, nullptr);
        vkDestroyShaderModule(device, table_tree_vertex, nullptr);
        vkDestroyShaderModule(device, instanced_vertex, nullptr);
        vkDestroyBuffer(device, instance_buffer, nullptr);
        vkFreeMemory(device, instance_memory, nullptr);
        vkDestroyShaderModule(device, forward_volume, nullptr);
        vkDestroyShaderModule(device, local_fragment, nullptr);
        vkDestroyBuffer(device, local_buffer, nullptr);
        vkFreeMemory(device, local_memory, nullptr);
        vkDestroyPipelineLayout(device, local_pipeline_layout, nullptr);
        vkDestroyDescriptorSetLayout(device, local_layout, nullptr);
        vkDestroyImageView(device, shadow_array_view, nullptr);
        vkDestroyImageView(device, local_atlas.view, nullptr);
        vkDestroyImage(device, local_atlas.image, nullptr);
        vkFreeMemory(device, local_atlas.memory, nullptr);
        vkDestroyImageView(device, static_array_view, nullptr);
        vkDestroyImageView(device, static_atlas.view, nullptr);
        vkDestroyImage(device, static_atlas.image, nullptr);
        vkFreeMemory(device, static_atlas.memory, nullptr);
        vkDestroySampler(device, environment_sampler, nullptr);
        vkDestroySampler(device, sun_shadow_sampler, nullptr);
        std::cout << "surface channel readback: base/lightmap "
                     "sun+hemi/material/bump/aux/normal/detail/terrain/emission/environment2D/cube/particle OK\n";
        check(vkDeviceWaitIdle(device));
        for (auto module_handle : { vs, terrain, terrain_flat, terrain_legacy, detail, flat, laemb, laemb_multiply, reflection, deferred_particle,
                 additive_particle, additive_world_set, distort_vs, distort_ps, ui_vs, ui_ps, weather_vs, weather_ps, tiled_ps, lod_vertex, lod_fragment })
            vkDestroyShaderModule(device, module_handle, nullptr);
        vkDestroyCommandPool(device, commands, nullptr);
        vkDestroyBuffer(device, readback, nullptr);
        vkFreeMemory(device, readback_memory, nullptr);
        vkDestroyBuffer(device, vertices, nullptr);
        vkFreeMemory(device, vertex_memory, nullptr);
        vkDestroyFramebuffer(device, framebuffer, nullptr);
        vkDestroyImageView(device, floor_depth.view, nullptr);
        vkDestroyImage(device, floor_depth.image, nullptr);
        vkFreeMemory(device, floor_depth.memory, nullptr);
        vkDestroyRenderPass(device, render_pass, nullptr);
        vkDestroyBuffer(device, weather_uniform, nullptr);
        vkFreeMemory(device, weather_memory, nullptr);
        for (auto target : { weather_normal, weather_cube, weather_shadow })
        {
            vkDestroyImageView(device, target.view, nullptr);
            vkDestroyImage(device, target.image, nullptr);
            vkFreeMemory(device, target.memory, nullptr);
        }
        vkDestroyPipelineLayout(device, weather_pipeline_layout, nullptr);
        vkDestroyDescriptorSetLayout(device, weather_descriptor_layout, nullptr);
        vkDestroyBuffer(device, pose_buffer, nullptr);
        vkFreeMemory(device, pose_memory, nullptr);
        vkDestroyPipelineLayout(device, skinned_pipeline_layout, nullptr);
        vkDestroyDescriptorSetLayout(device, pose_layout, nullptr);
        vkDestroyDescriptorPool(device, pool, nullptr);
        vkDestroyPipelineLayout(device, pipeline_layout, nullptr);
        vkDestroyDescriptorSetLayout(device, descriptor_layout, nullptr);
        vkDestroySampler(device, sampler, nullptr);
        for (auto& target : output)
        {
            vkDestroyImageView(device, target.view, nullptr);
            vkDestroyImage(device, target.image, nullptr);
            vkFreeMemory(device, target.memory, nullptr);
        }
        for (auto& slot : input)
        {
            vkDestroyImageView(device, slot.view, nullptr);
            vkDestroyImage(device, slot.image, nullptr);
            vkFreeMemory(device, slot.memory, nullptr);
        }
        vkDestroyImageView(device, material_mips.view, nullptr);
        vkDestroyImage(device, material_mips.image, nullptr);
        vkFreeMemory(device, material_mips.memory, nullptr);
        vkDestroyShaderModule(device, transparent_fragment, nullptr);
        vkDestroyShaderModule(device, primary_fragment, nullptr);
        vkDestroyShaderModule(device, forward_fragment, nullptr);
        vkDestroyShaderModule(device, forward_vertex, nullptr);
        vkDestroyPipelineLayout(device, tiled_layout, nullptr);
        vkDestroyPipelineLayout(device, forward_pipeline_layout, nullptr);
        vkDestroyDescriptorSetLayout(device, forward_descriptor, nullptr);
        vkDestroyBuffer(device, shadow_buffer, nullptr);
        vkFreeMemory(device, shadow_memory, nullptr);
        vkDestroyBuffer(device, extra_buffer, nullptr);
        vkFreeMemory(device, extra_memory, nullptr);
        vkDestroyDescriptorSetLayout(device, environment_layout, nullptr);
        vkDestroyBuffer(device, forward_buffer, nullptr);
        vkFreeMemory(device, forward_memory, nullptr);
        vkDestroyImageView(device, cube.view, nullptr);
        vkDestroyImage(device, cube.image, nullptr);
        vkFreeMemory(device, cube.memory, nullptr);
        vkDestroyDevice(device, nullptr);
        vkDestroyInstance(instance, nullptr);
        return 0;
    }
    catch (const std::exception& e)
    {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
