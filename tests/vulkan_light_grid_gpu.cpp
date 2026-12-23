#include "src/Layers/xrRenderVK/LightGrid.h"
#include "src/Layers/xrRenderVK/PipelineCache.h"
#include "src/Layers/xrRenderVK/SunShadowTargets.h"
#include "VulkanKernelQueue.h"
#include "xrCommon/xr_vector.h"
#include "xrCommon/xr_smart_pointers.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include "xrCommon/xr_string.h"
#include <vulkan/vulkan.h>
using namespace xray::render::vulkan;
static unsigned grid_updates, counter_updates;

static void VKAPI_CALL count_grid_updates(VkDevice device, uint32_t count, const VkWriteDescriptorSet* writes, uint32_t copies, const VkCopyDescriptorSet* copy)
{
    if (writes[0].dstBinding == 2)
        ++counter_updates;
    else
        ++grid_updates;
    vkUpdateDescriptorSets(device, count, writes, copies, copy);
}

static void check(VkResult value)
{
    if (value != VK_SUCCESS)
        throw std::runtime_error("Vulkan result " + std::to_string(value));
}

int main(int argc, char** argv)
{
    VkApplicationInfo app{ VK_STRUCTURE_TYPE_APPLICATION_INFO };
    auto kernels = xr_make_unique<VulkanKernelQueue>();
    app.apiVersion = kernels->enabled ? VK_API_VERSION_1_2 : VK_API_VERSION_1_0;
    VkInstanceCreateInfo ii{ VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
    ii.pApplicationInfo = &app;
    VkInstance instance{};
    check(vkCreateInstance(&ii, nullptr, &instance));
    uint32_t n = 0;
    check(vkEnumeratePhysicalDevices(instance, &n, nullptr));
    xr_vector<VkPhysicalDevice> physical(n);
    check(vkEnumeratePhysicalDevices(instance, &n, physical.data()));
    if (!n)
        return 77;
    const int selected = argc > 1 ? std::stoi(argv[1]) : -1;
    if (selected >= 0 && size_t(selected) >= physical.size())
        return 77;
    uint32_t family = UINT32_MAX;
    VkQueueFlags queue_flags = 0;
    VkPhysicalDevice gpu{};
    for (size_t device_index = 0; device_index < physical.size(); ++device_index)
    {
        if (selected >= 0 && size_t(selected) != device_index)
            continue;
        const VkPhysicalDevice candidate = physical[device_index];
        vkGetPhysicalDeviceQueueFamilyProperties(candidate, &n, nullptr);
        xr_vector<VkQueueFamilyProperties> queues(n);
        vkGetPhysicalDeviceQueueFamilyProperties(candidate, &n, queues.data());
        for (uint32_t i = 0; i < n; ++i)
            if ((queues[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) == (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT))
            {
                family = i;
                queue_flags = queues[i].queueFlags;
                gpu = candidate;
                break;
            }
        if (gpu)
            break;
    }
    if (!gpu)
        return 77;
    const float priority = 1;
    VkDeviceQueueCreateInfo qi{ VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO };
    qi.queueFamilyIndex = family;
    qi.queueCount = 1;
    qi.pQueuePriorities = &priority;
    VkDeviceCreateInfo di{ VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO };
    VkPhysicalDeviceFeatures available{}, enabled{};
    vkGetPhysicalDeviceFeatures(gpu, &available);
    enabled.fragmentStoresAndAtomics = available.fragmentStoresAndAtomics;
    std::cout << "fragment counter support=" << enabled.fragmentStoresAndAtomics << '\n';
    di.pEnabledFeatures = &enabled;
    di.queueCreateInfoCount = 1;
    di.pQueueCreateInfos = &qi;
    VkDevice device{};
    if (!kernels->configure(gpu, di))
    {
        vkDestroyInstance(instance, nullptr);
        return 77;
    }
    check(vkCreateDevice(gpu, &di, nullptr, &device));
    VkQueue queue{};
    vkGetDeviceQueue(device, family, 0, &queue);
    VkPhysicalDeviceMemoryProperties memory{};
    vkGetPhysicalDeviceMemoryProperties(gpu, &memory);
    const auto allocate = [&](VkMemoryRequirements r, VkMemoryPropertyFlags flags)
    {
        uint32_t type = 0;
        for (; type < memory.memoryTypeCount; ++type)
            if ((r.memoryTypeBits & (1u << type)) && (memory.memoryTypes[type].propertyFlags & flags) == flags)
                break;
        assert(type < memory.memoryTypeCount);
        VkMemoryAllocateInfo a{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
        a.allocationSize = r.size;
        a.memoryTypeIndex = type;
        VkDeviceMemory result{};
        check(vkAllocateMemory(device, &a, nullptr, &result));
        return result;
    };

    struct Image
    {
        VkImage image;
        VkImageView view;
        VkDeviceMemory memory;
    };

    xr_vector<Image> images;
    for (unsigned i = 0; i < 5; ++i)
    {
        VkImageCreateInfo ci{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
        ci.imageType = VK_IMAGE_TYPE_2D;
        ci.format = VK_FORMAT_R32G32B32A32_SFLOAT;
        ci.extent = { 32, 1, 1 };
        ci.mipLevels = ci.arrayLayers = 1;
        ci.samples = VK_SAMPLE_COUNT_1_BIT;
        ci.tiling = i == 4 ? VK_IMAGE_TILING_OPTIMAL : VK_IMAGE_TILING_LINEAR;
        ci.usage = i == 4 ? (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT) : VK_IMAGE_USAGE_SAMPLED_BIT;
        ci.initialLayout = i == 4 ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_PREINITIALIZED;
        Image image{};
        check(vkCreateImage(device, &ci, nullptr, &image.image));
        VkMemoryRequirements r{};
        vkGetImageMemoryRequirements(device, image.image, &r);
        image.memory = allocate(r, i == 4 ? VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT : VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        check(vkBindImageMemory(device, image.image, image.memory, 0));
        VkImageViewCreateInfo vi{ VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
        vi.image = image.image;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = ci.format;
        vi.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        check(vkCreateImageView(device, &vi, nullptr, &image.view));
        if (i < 4)
        {
            const float pixels[4][4]{
                { .25f, .4f, .6f,   1 },
                {  .5f, .5f,   1,   1 },
                {  .5f, .5f, .5f, .5f },
                {    0,   0,   0,   0 }
            };
            VkImageSubresource sub{ VK_IMAGE_ASPECT_COLOR_BIT, 0, 0 };
            VkSubresourceLayout layout{};
            vkGetImageSubresourceLayout(device, image.image, &sub, &layout);
            void* p{};
            check(vkMapMemory(device, image.memory, 0, VK_WHOLE_SIZE, 0, &p));
            for (unsigned x = 0; x < 32; ++x)
                std::memcpy(static_cast<char*>(p) + layout.offset + x * 16, pixels[i], 16);
            vkUnmapMemory(device, image.memory);
        }
        images.push_back(image);
    }
    VkSamplerCreateInfo sci{ VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
    VkSampler sampler{};
    check(vkCreateSampler(device, &sci, nullptr, &sampler));
    VkDescriptorSetLayoutBinding bindings[6]{};
    const uint32_t slots[]{ 0, 1, 2, 5, 10 };
    for (uint32_t i = 0; i < 5; ++i)
        bindings[i] = { slots[i], VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr };
    bindings[5] = { 4, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr };
    VkDescriptorSetLayoutCreateInfo sli{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    sli.bindingCount = 6;
    sli.pBindings = bindings;
    VkDescriptorSetLayout layout{};
    check(vkCreateDescriptorSetLayout(device, &sli, nullptr, &layout));
    const VkDescriptorPoolSize sizes[]{
        { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 5 },
        {         VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1 }
    };
    VkDescriptorPoolCreateInfo dpi{ VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    dpi.maxSets = 1;
    dpi.poolSizeCount = 2;
    dpi.pPoolSizes = sizes;
    VkDescriptorPool pool{};
    check(vkCreateDescriptorPool(device, &dpi, nullptr, &pool));
    VkDescriptorSetAllocateInfo dai{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
    dai.descriptorPool = pool;
    dai.descriptorSetCount = 1;
    dai.pSetLayouts = &layout;
    VkDescriptorSet set{};
    check(vkAllocateDescriptorSets(device, &dai, &set));
    for (unsigned i = 0; i < 5; ++i)
    {
        // The last sampled binding reuses the depth image as a rain map with a uniform depth of 0.5.
        const VkDescriptorImageInfo info{ sampler, images[i == 4 ? 2 : i].view, VK_IMAGE_LAYOUT_GENERAL };
        VkWriteDescriptorSet w{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
        w.dstSet = set;
        w.dstBinding = slots[i];
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        w.pImageInfo = &info;
        vkUpdateDescriptorSets(device, 1, &w, 0, nullptr);
    }
    VkAttachmentDescription attachment{};
    attachment.format = VK_FORMAT_R32G32B32A32_SFLOAT;
    attachment.samples = VK_SAMPLE_COUNT_1_BIT;
    attachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    attachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    attachment.finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    VkAttachmentReference reference{ 0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
    VkSubpassDescription subpass{};
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.colorAttachmentCount = 1;
    subpass.pColorAttachments = &reference;
    VkSubpassDependency dependencies[2]{};
    dependencies[0] = { VK_SUBPASS_EXTERNAL, 0, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0,
        VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, 0 };
    dependencies[1] = { 0, VK_SUBPASS_EXTERNAL, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT, 0 };
    VkRenderPassCreateInfo rpi{ VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO };
    rpi.attachmentCount = 1;
    rpi.pAttachments = &attachment;
    rpi.subpassCount = 1;
    rpi.pSubpasses = &subpass;
    rpi.dependencyCount = 2;
    rpi.pDependencies = dependencies;
    VkRenderPass pass{};
    check(vkCreateRenderPass(device, &rpi, nullptr, &pass));
    VkFramebufferCreateInfo fbi{ VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO };
    fbi.renderPass = pass;
    fbi.attachmentCount = 1;
    fbi.pAttachments = &images[4].view;
    fbi.width = 32;
    fbi.height = fbi.layers = 1;
    VkFramebuffer framebuffer{};
    check(vkCreateFramebuffer(device, &fbi, nullptr, &framebuffer));
    BufferResourceDispatch bd{ vkCreateBuffer, vkDestroyBuffer, vkGetBufferMemoryRequirements, vkAllocateMemory, vkFreeMemory, vkBindBufferMemory, vkMapMemory,
        vkUnmapMemory };
    ScenePassDispatch graphics{};
    xr_string error;
    BufferResource environment;
    assert(environment.initialize(device, sizeof(SunShadowUniform), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, memory, bd, error));
    const VkDescriptorBufferInfo environment_info{ environment.handle(), 0, sizeof(SunShadowUniform) };
    VkWriteDescriptorSet environment_write{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
    environment_write.dstSet = set;
    environment_write.dstBinding = 4;
    environment_write.descriptorCount = 1;
    environment_write.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    environment_write.pBufferInfo = &environment_info;
    vkUpdateDescriptorSets(device, 1, &environment_write, 0, nullptr);
    assert(load_scene_pass_dispatch(device, vkGetDeviceProcAddr, graphics, error));
    graphics.scene_device = kernels->initialize(instance, gpu, device, queue, family);
    graphics.scene_color = attachment.format;
    graphics.update_descriptor_sets = count_grid_updates;
    ShaderModuleDispatch shaders{ vkCreateShaderModule, vkDestroyShaderModule };
    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(gpu, &properties);
    PipelineCache pipeline_cache;
    assert(pipeline_cache.initialize(device, vkGetDeviceProcAddr, properties, {}, 42));
    graphics.pipeline_cache = pipeline_cache.handle();
    const auto slices = LightGridDepth::make({ 0, 0, 1 }, { 0, 0, 2 }, 1.f, 256.f);
    assert(slices.layers() == 4 && slices.plane[3] == -1.f);
    assert(slices.layer(0.f) == 0 && slices.layer(4.f) == 1 && slices.layer(16.f) == 2);
    assert(slices.layer(64.f) == 3 && slices.layer(1024.f) == 3);
    assert(LightGridDepth::make({}, {}, 1.f, 256.f).layers() == 1);
    assert(LightGridDepth::make({}, { 0, 0, 1 }, 1.f, 1.f).layers() == 1);
    assert(slices.worthwhile(64, 4096, 16384, 2048, 1024));
    assert(!slices.worthwhile(64, 4096, 16383, 2048, 1024));
    assert(!slices.worthwhile(2, 4096, 16384, 2048, 1024));
    assert(!slices.worthwhile(64, 4096, 16384, 32, 1024));
    LightGrid grid;
    assert(grid.initialize(device, vkGetDeviceProcAddr, pass, layout, memory, bd, graphics, shaders, vkCmdPipelineBarrier, error, VK_NULL_HANDLE,
        enabled.fragmentStoresAndAtomics));
    BufferResource readback;
    assert(readback.initialize(device, 32 * 16, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        memory, bd, error));
    VkCommandPoolCreateInfo cpi{ VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
    cpi.queueFamilyIndex = family;
    VkCommandPool commands{};
    check(vkCreateCommandPool(device, &cpi, nullptr, &commands));
    VkCommandBufferAllocateInfo cai{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
    cai.commandPool = commands;
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 1;
    VkCommandBuffer command{};
    check(vkAllocateCommandBuffers(device, &cai, &command));
    xr_vector<LocalLightUniform> lights(3);
    xr_vector<VkRect2D> rectangles{
        {  { 0, 0 }, { 16, 1 } },
        { { 16, 0 }, { 16, 1 } },
        {  { 0, 0 }, { 32, 1 } }
    };
    for (unsigned j = 0; j < 3; ++j)
    {
        for (unsigned i = 0; i < 16; i += 5)
            lights[j].inverse_view_projection[i] = 1;
        lights[j].position_range[0] = j == 0 ? -.5f : .5f;
        lights[j].position_range[2] = 2;
        lights[j].position_range[3] = 5;
    }
    lights[0].color_type[0] = 1;
    lights[1].color_type[1] = 1;
    lights[2].shadow_params[2] = 1;
    {
        FrameRecordingContext oversized{
            command, pass, framebuffer, { 4096, 4096 },
               0, 0
        };
        assert(!grid.prepare(oversized, lights, rectangles, error, false, slices, 16384));
        assert(grid.count(0) == 0 && !grid.contains(0, 0));
        error.clear();
    }
    // Walk the edge of a shelter across both light tiles, then leave the
    // wet range and return. Reuse each image with both wet and dry data.
    constexpr float roof_edges[] = { -1.f, -.5f, 0.f, .5f, 1.f, 1.f, 0.f };
    for (unsigned frame = 0; frame < 10 + std::size(roof_edges); ++frame)
    {
        SunShadowUniform weather{};
        if (frame == 1)
        {
            weather.fog_plane[0] = .1f;
            weather.fog_plane[3] = .35f;
        }
        const bool crossing = frame >= 10;
        const float edge = crossing ? roof_edges[frame - 10] : 0.f;
        const bool beyond_range = frame == 15;
        if (frame == 4 || crossing)
        {
            for (unsigned i = 0; i < 16; i += 5)
                weather.rain_view_projection[i] = 1.f;
            weather.rain_view_projection[14] = -.25f;
            weather.rain_params[0] = .8f;
            weather.rain_params[1] = 10.f;
            weather.rain_params[2] = 12.f;
            if (crossing)
            {
                // The +Z normal shifts the sampled receiver towards the roof.
                // Compensate so the projected depth crosses .5 exactly at edge.
                weather.rain_view_projection[2] = .2f;
                weather.rain_view_projection[14] = -.2f * edge - weather.rain_receiver_offset;
                if (beyond_range)
                {
                    weather.rain_params[1] = 0.f;
                    weather.rain_params[2] = .25f;
                }
            }
        }
        assert(environment.write(0, &weather, sizeof(weather), error));
        check(vkResetCommandPool(device, commands, 0));
        VkCommandBufferBeginInfo begin{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        check(kernels->begin(command, begin));
        if (frame == 0)
        {
            VkImageMemoryBarrier b[4]{};
            for (unsigned i = 0; i < 4; ++i)
            {
                b[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                b[i].srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
                b[i].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                b[i].oldLayout = VK_IMAGE_LAYOUT_PREINITIALIZED;
                b[i].newLayout = VK_IMAGE_LAYOUT_GENERAL;
                b[i].srcQueueFamilyIndex = b[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                b[i].image = images[i].image;
                b[i].subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
            }
            vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 4, b);
        }
        if (frame == 1)
            lights[0].color_type[0] = .5f;
        if (frame == 2)
            lights.resize(1), rectangles.resize(1);
        if (frame == 3)
        {
            lights.assign(64, {});
            rectangles.assign(64,
                {
                    {  0, 0 },
                    { 32, 1 }
            });
            for (auto& light : lights)
            {
                for (unsigned i = 0; i < 16; i += 5)
                    light.inverse_view_projection[i] = 1;
                light.position_range[2] = 2;
                light.position_range[3] = 5;
                light.color_type[0] = .01f;
            }
        }
        if (frame == 5)
        {
            // Only the first half of the lights overlaps the left tile.
            // Give the upper half another color to catch wrong bit indices.
            for (unsigned i = 0; i < lights.size(); ++i)
            {
                if (i < 32)
                    rectangles[i] = {
                        {  0, 0 },
                        { 16, 1 }
                    };
                else
                {
                    rectangles[i] = {
                        { 16, 0 },
                        { 16, 1 }
                    };
                    lights[i].color_type[0] = 0.f;
                    lights[i].color_type[1] = .01f;
                }
            }
        }
        if (frame == 6)
        {
            // Same tile coverage, but half the candidates cannot reach the surface.
            for (unsigned i = 0; i < lights.size(); i += 2)
                lights[i].position_range[2] = 100.f;
        }
        FrameRecordingContext context{
            command, pass, framebuffer, { 32, 1 },
               0, 0
        };
        // Alternate the pool endpoints, including the fragment-only
        // diagnostics and repeated updates to a previously used slot.
        const uint32_t imageIndex = (frame & 1) ? 15u : 0u;
        context.image_index = imageIndex;
        context.command_queue_flags = queue_flags;
        context.graphics_queue_flags = queue_flags;
        const bool profile = enabled.fragmentStoresAndAtomics && frame >= 4;
        VkBuffer diagnostic{};
        context.lighting_readback = &diagnostic;
        // The visible world plane is at z=.5. Exercise two different
        // layer choices, including an exact split, with identical lighting.
        const auto depth = frame < 7 ? LightGridDepth{} : LightGridDepth::make({ 0, 0, frame == 7 ? -3.5f : -15.5f }, { 0, 0, 1 }, 1.f, 256.f);
        if (frame == 9)
        {
            // The broad lights now overlap in depth. Extra masks save no work.
            for (unsigned i = 0; i < lights.size(); i += 2)
                lights[i].position_range[2] = 2.f;
        }
        if (!grid.prepare(context, lights, rectangles, error, profile, depth, properties.limits.maxStorageBufferRange))
        {
            std::cerr << "light grid prepare failed frame=" << frame << ": " << error << '\n';
            return 1;
        }
        const bool full_grid = frame >= 3;
        const bool split_grid = frame >= 5;
        assert(grid.count(imageIndex) == (frame == 2 ? 0 : full_grid ? 64 : 2));
        assert(grid.contains(imageIndex, 2) == full_grid);
        VkClearValue clear{};
        VkRenderPassBeginInfo rbi{ VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO };
        rbi.renderPass = pass;
        rbi.framebuffer = framebuffer;
        rbi.renderArea.extent = { 32, 1 };
        rbi.clearValueCount = 1;
        rbi.pClearValues = &clear;
        vkCmdBeginRenderPass(command, &rbi, VK_SUBPASS_CONTENTS_INLINE);
        assert(grid.record(context, set));
        vkCmdEndRenderPass(command);
        assert(bool(diagnostic) == profile);
        if (diagnostic)
        {
            VkMemoryBarrier host{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
            host.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            host.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
            vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &host, 0, nullptr, 0, nullptr);
        }
        VkBufferImageCopy copy{};
        copy.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
        copy.imageExtent = { 32, 1, 1 };
        vkCmdCopyImageToBuffer(command, images[4].image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readback.handle(), 1, &copy);
        VkBufferMemoryBarrier rb{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER };
        rb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        rb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        rb.srcQueueFamilyIndex = rb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        rb.buffer = readback.handle();
        rb.size = VK_WHOLE_SIZE;
        vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 0, nullptr, 1, &rb, 0, nullptr);
        if (kernels->enabled)
        {
            const unsigned active = frame == 2 ? 0u : 1u;
            assert(kernels->stats().kernels == active && kernels->stats().direct == active);
        }
        check(kernels->submit(command, queue, frame != 2));
        check(vkQueueWaitIdle(queue));
        LightGrid::Counters counts{};
        assert(!grid.read_counters(1, imageIndex, counts, error));
        assert(grid.read_counters(0, imageIndex, counts, error) == profile);
        if (profile)
        {
            if (frame < 7 || frame >= 9)
            {
                assert(counts.occupied == 2 && counts.entries == (split_grid ? 64 : 128));
                assert(counts.tested == counts.entries * 16 && counts.contributing == counts.tested / (frame == 6 ? 2 : 1));
            }
            else
            {
                assert(counts.occupied == 6 && counts.entries == 96);
                assert(counts.tested == 512 && counts.contributing == 512);
            }
            assert(!grid.read_counters(0, imageIndex, counts, error));
        }
        float pixels[32][4]{};
        assert(readback.read(0, pixels, sizeof(pixels), error));
        for (unsigned x = 0; x < 32; ++x)
        {
            const bool left = x < 16;
            const float world_x = (float(x) + .5f) / 16.f - 1.f;
            const float dx = world_x - (full_grid ? 0 : left ? -.5f : .5f);
            const float d2 = dx * dx + 2.25f;
            const float fog = frame == 1 ? .35f + .1f * world_x : 1.f;
            const unsigned light_channel = (full_grid && !split_grid) || left ? 0 : 1;
            const float albedo = light_channel == 0 ? .25f : .4f;
            const float intensity = full_grid ? (frame >= 6 && frame < 9 ? .16f : split_grid ? .32f : .64f) : left && frame == 1 ? .5f : 1.f;
            const float value = albedo * intensity * (1.f - d2 / 25.f) * 1.5f / std::sqrt(d2) * fog;
            for (unsigned channel = 0; channel < 3; ++channel)
            {
                const float expected = frame != 2 && channel == light_channel ? value : 0.f;
                const float actual = pixels[x][channel];
                if (!std::isfinite(actual))
                    throw std::runtime_error("Non-finite local lighting");
                const bool exposed = frame == 4 || (crossing && !beyond_range && world_x < edge);
                if (exposed && channel == light_channel)
                {
                    if (!(actual > expected * .8f && actual < expected * .98f))
                    {
                        std::cerr << "Rain did not darken the surface under tiled point lights"
                                  << " x=" << x << " dry=" << expected << " wet=" << actual << '\n';
                        return 1;
                    }
                }
                else if (std::abs(actual - expected) > .0001f)
                {
                    std::cerr << "GPU light grid pixel mismatch frame=" << frame << " x=" << x << " channel=" << channel << " actual=" << actual
                              << " expected=" << expected << '\n';
                    return 1;
                }
            }
        }
    }
    // Two alternating images each need a single profiling buffer binding,
    // independent of the number of frames or tile-buffer resizes.
    if (graphics.scene_device)
        assert(!grid_updates && !counter_updates);
    else
    {
        assert(grid_updates >= 2);
        assert(counter_updates == (enabled.fragmentStoresAndAtomics ? 2u : 0u));
    }
    const auto persisted = pipeline_cache.snapshot(42);
    assert(PipelineCache::compatible(persisted, properties, 42));
    grid.destroy();
    assert(pipeline_cache.initialize(device, vkGetDeviceProcAddr, properties, persisted, 42));
    assert(pipeline_cache.loaded_bytes() != 0);
    graphics.pipeline_cache = pipeline_cache.handle();
    assert(grid.initialize(device, vkGetDeviceProcAddr, pass, layout, memory, bd, graphics, shaders, vkCmdPipelineBarrier, error));
    grid.destroy();
    pipeline_cache.destroy();
    readback.destroy();
    environment.destroy();
    vkDestroyCommandPool(device, commands, nullptr);
    vkDestroyFramebuffer(device, framebuffer, nullptr);
    vkDestroyRenderPass(device, pass, nullptr);
    vkDestroyDescriptorPool(device, pool, nullptr);
    vkDestroyDescriptorSetLayout(device, layout, nullptr);
    vkDestroySampler(device, sampler, nullptr);
    for (auto image : images)
    {
        vkDestroyImageView(device, image.view, nullptr);
        vkDestroyImage(device, image.image, nullptr);
        vkFreeMemory(device, image.memory, nullptr);
    }
    kernels.reset();
    vkDestroyDevice(device, nullptr);
    vkDestroyInstance(instance, nullptr);
    std::cout << "light grid GPU: tile boundaries, summed color, exclusion and frame reuse OK\n";
}
