#include "Layers/xrRenderVK/ClusterVisibility.h"
#include "VulkanKernelQueue.h"
#include "xrCommon/xr_vector.h"
#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include "xrCommon/xr_string.h"

using namespace xray::render::vulkan;

namespace
{
unsigned dispatches = 0;

VKAPI_ATTR void VKAPI_CALL count_dispatch(VkCommandBuffer command, uint32_t x, uint32_t y, uint32_t z)
{
    ++dispatches;
    vkCmdDispatch(command, x, y, z);
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL device_proc(VkDevice device, const char* name)
{
    if (xr_string(name) == "vkCmdDispatch")
        return reinterpret_cast<PFN_vkVoidFunction>(count_dispatch);
    return vkGetDeviceProcAddr(device, name);
}

struct Fixture
{
    VkInstance instance{};
    VkDevice device{};
    VkCommandPool command_pool{};
    VkImageView hiz_view{};
    VkSampler hiz_sampler{};

    ~Fixture()
    {
        if (device)
        {
            vkDeviceWaitIdle(device);
            if (hiz_sampler)
                vkDestroySampler(device, hiz_sampler, nullptr);
            if (hiz_view)
                vkDestroyImageView(device, hiz_view, nullptr);
            if (command_pool)
                vkDestroyCommandPool(device, command_pool, nullptr);
            vkDestroyDevice(device, nullptr);
        }
        if (instance)
            vkDestroyInstance(instance, nullptr);
    }
};

void require(bool condition, const xr_string& message)
{
    if (!condition)
        throw std::runtime_error(message.c_str());
}

struct HiZSampling
{
    VkDevice device{};
    VkImageView view{};
    VkSampler sampler{};

    ~HiZSampling()
    {
        if (sampler)
            vkDestroySampler(device, sampler, nullptr);
        if (view)
            vkDestroyImageView(device, view, nullptr);
    }
};

struct DeviceDrain
{
    VkDevice device{};

    ~DeviceDrain()
    {
        if (device)
            vkDeviceWaitIdle(device);
    }
};

bool same_command(const VkDrawIndexedIndirectCommand& actual, uint32_t index_count, uint32_t instance_count, uint32_t first_index, int32_t vertex_offset)
{
    return actual.indexCount == index_count &&
        actual.instanceCount == instance_count &&
        actual.firstIndex == first_index &&
        actual.vertexOffset == vertex_offset &&
        actual.firstInstance == 0;
}
} // namespace

int main(int argc, char** argv)
{
    int requested_device = -1;
    for (int argument = 1; argument < argc; ++argument)
    {
        if (xr_string(argv[argument]) != "--device-index" || ++argument >= argc)
        {
            std::cerr << "usage: vulkan_cluster_visibility_gpu_test [--device-index N]\n";
            return 1;
        }
        try
        {
            size_t parsed = 0;
            requested_device = std::stoi(argv[argument], &parsed);
            if (parsed != xr_string(argv[argument]).size() || requested_device < 0)
                throw std::invalid_argument("invalid adapter index");
        }
        catch (const std::exception&)
        {
            std::cerr << "invalid --device-index value\n";
            return 1;
        }
    }

    Fixture fixture;
    VkApplicationInfo application{ VK_STRUCTURE_TYPE_APPLICATION_INFO };
    VulkanKernelQueue kernels;
    application.apiVersion = kernels.enabled ? VK_API_VERSION_1_2 : VK_API_VERSION_1_1;
    VkInstanceCreateInfo instance_info{ VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
    instance_info.pApplicationInfo = &application;
    if (vkCreateInstance(&instance_info, nullptr, &fixture.instance) != VK_SUCCESS)
    {
        std::cerr << "Vulkan instance creation failed\n";
        return 77;
    }

    uint32_t device_count = 0;
    if (vkEnumeratePhysicalDevices(fixture.instance, &device_count, nullptr) != VK_SUCCESS || !device_count)
    {
        std::cerr << "no Vulkan physical device is available\n";
        return 77;
    }
    xr_vector<VkPhysicalDevice> devices(device_count);
    if (vkEnumeratePhysicalDevices(fixture.instance, &device_count, devices.data()) != VK_SUCCESS)
    {
        std::cerr << "Vulkan physical-device enumeration failed\n";
        return 77;
    }
    if (requested_device >= 0 && static_cast<uint32_t>(requested_device) >= device_count)
    {
        std::cerr << "selected Vulkan physical-device index is out of range\n";
        return 1;
    }

    VkPhysicalDevice physical{};
    VkPhysicalDeviceProperties properties{};
    VkPhysicalDeviceMemoryProperties memory{};
    VkQueueFamilyProperties selected_queue{};
    uint32_t selected_family = UINT32_MAX;
    for (uint32_t index = 0; index < device_count; ++index)
    {
        if (requested_device >= 0 && index != static_cast<uint32_t>(requested_device))
            continue;
        VkPhysicalDeviceProperties candidate_properties{};
        vkGetPhysicalDeviceProperties(devices[index], &candidate_properties);
        uint32_t family_count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(devices[index], &family_count, nullptr);
        xr_vector<VkQueueFamilyProperties> families(family_count);
        vkGetPhysicalDeviceQueueFamilyProperties(devices[index], &family_count, families.data());
        for (uint32_t family = 0; family < family_count; ++family)
        {
            const VkQueueFlags required = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
            if (families[family].queueCount && (families[family].queueFlags & required) == required)
            {
                physical = devices[index];
                properties = candidate_properties;
                selected_family = family;
                selected_queue = families[family];
                vkGetPhysicalDeviceMemoryProperties(physical, &memory);
                break;
            }
        }
        if (physical)
            break;
    }
    if (!physical)
    {
        std::cerr << "selected device has no graphics and compute queue family\n";
        return 77;
    }
    std::cout << properties.deviceName << ": GPU visibility\n";

    const float priority = 1.f;
    VkDeviceQueueCreateInfo queue_info{ VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO };
    queue_info.queueFamilyIndex = selected_family;
    queue_info.queueCount = 1;
    queue_info.pQueuePriorities = &priority;
    VkDeviceCreateInfo device_info{ VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO };
    device_info.queueCreateInfoCount = 1;
    device_info.pQueueCreateInfos = &queue_info;
    if (!kernels.configure(physical, device_info))
        return 77;
    if (vkCreateDevice(physical, &device_info, nullptr, &fixture.device) != VK_SUCCESS)
    {
        std::cerr << "Vulkan logical-device creation failed\n";
        return 77;
    }
    VkQueue queue{};
    vkGetDeviceQueue(fixture.device, selected_family, 0, &queue);
    auto* rhi = kernels.initialize(fixture.instance, physical, fixture.device, queue, selected_family);
    VkCommandPoolCreateInfo pool_info{ VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
    pool_info.queueFamilyIndex = selected_family;
    pool_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    require(vkCreateCommandPool(fixture.device, &pool_info, nullptr, &fixture.command_pool) == VK_SUCCESS, "Vulkan command-pool creation failed");

    const BufferResourceDispatch buffers{ vkCreateBuffer, vkDestroyBuffer, vkGetBufferMemoryRequirements, vkAllocateMemory, vkFreeMemory, vkBindBufferMemory,
        vkMapMemory, vkUnmapMemory, nullptr, selected_family, selected_family, selected_family };
    const xr_vector<ClusterCullRecord> clusters{
        { { .2f, 0.f, .5f, .1f }, 100, 3,  4, 3 },
        { { 4.f, 0.f, .5f, .1f }, 100, 3, 20, 6 },
        { { 0.f, 0.f, .5f, .1f }, 200, 7,  4, 3 },
        { { 4.f, 0.f, .5f, .1f }, 200, 7, 20, 6 }
    };
    // Independent mesh ranges have separate indirect-command segments.
    const xr_vector<ClusterCullSpan> spans{
        { 0, 2, 0, 42, true },
        { 2, 2, 2, 42, true }
    };
    const uint32_t command_count = 4;
    xr_string error;
    ClusterVisibility initial;
    require(initial.initialize(fixture.device, device_proc, VK_NULL_HANDLE, memory, buffers, clusters, spans, command_count,
                properties.limits.maxStorageBufferRange, error, 2, rhi),
        error);
    ClusterVisibility visibility(std::move(initial));
    require(visibility.ready() && !initial.ready(), "visibility bindings did not follow kernel move");
    require(ClusterVisibility::prefer_compact(128, 8, 64) &&
            !ClusterVisibility::prefer_compact(128, 120, 64) &&
            !ClusterVisibility::prefer_compact(128, 8, 1) &&
            !ClusterVisibility::prefer_compact(2, 1, 2),
        "unexpected packet traffic estimate");
    const auto first_packet = visibility.compact_offset(0, 0);
    const auto second_packet = visibility.compact_offset(0, 2);
    require(first_packet == visibility.command_offset(visibility.shadow_capacity(0) + 1, 0) &&
            second_packet == first_packet + sizeof(uint32_t) + 2 * ClusterVisibility::COMPACT_ENTRY_BYTES &&
            visibility.compact_offset(0, 1) == VK_WHOLE_SIZE &&
            visibility.command_buffer(0) != visibility.command_buffer(1) &&
            visibility.compact_offset(1, 0) != VK_WHOLE_SIZE,
        "overlapping frame or packet ranges");

    BufferResource readback;
    BufferResource depth_upload;
    FrameImagePool hiz_pool;
    HiZSampling hiz_sampling{ fixture.device };
    const VkDeviceSize readback_bytes = second_packet + sizeof(uint32_t) + 2 * ClusterVisibility::COMPACT_ENTRY_BYTES;
    require(readback.initialize(fixture.device, readback_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, memory, buffers, error),
        error);
    const std::array<float, 3> clear_depths{ 1.f, 1.f, std::numeric_limits<float>::quiet_NaN() };
    require(depth_upload.initialize(fixture.device, sizeof(clear_depths), VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, memory, buffers, error),
        error);
    require(depth_upload.write(0, clear_depths.data(), sizeof(clear_depths), error), error);
    DeviceDrain device_drain{ fixture.device };

    VkCommandBufferAllocateInfo command_allocation{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
    command_allocation.commandPool = fixture.command_pool;
    command_allocation.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    command_allocation.commandBufferCount = 1;
    VkCommandBuffer command{};
    require(vkAllocateCommandBuffers(fixture.device, &command_allocation, &command) == VK_SUCCESS, "Vulkan command-buffer allocation failed");
    VkCommandBufferBeginInfo begin{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    require(kernels.begin(command, begin) == VK_SUCCESS, "Vulkan command-buffer begin failed");

    constexpr float identity[16]{ 1.f, 0.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 0.f, 1.f };
    float sun_mvp[16];
    std::copy(std::begin(identity), std::end(identity), std::begin(sun_mvp));
    sun_mvp[12] = -4.f;
    FrameRecordingContext frame{
        command, VK_NULL_HANDLE, VK_NULL_HANDLE, { 64, 64 },
           0, 0
    };
    const auto restart = [&]()
    {
        if (vkResetCommandBuffer(command, 0) != VK_SUCCESS || kernels.begin(command, begin) != VK_SUCCESS)
            return false;
        frame.command_buffer = command;
        return true;
    };
    frame.command_queue_flags = selected_queue.queueFlags;
    frame.graphics_queue_flags = selected_queue.queueFlags;
    frame.compute_queue_flags = selected_queue.queueFlags;
    uint32_t serial{};
    require(visibility.consume_camera_sample(frame.frame_index, serial).empty(), "unexpected initial sample");
    dispatches = 0;
    require(visibility.record(frame, identity, &sun_mvp, error), error);
    require((rhi ? kernels.stats().kernels : dispatches) == 2, "expected one camera dispatch for both packets and one sun dispatch");
    require(!rhi || kernels.stats().computeStates == 2, "compact packets rebound the same visibility state");
    visibility.sample_camera_commands(frame, 123);

    VkBufferMemoryBarrier command_read{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER };
    command_read.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    command_read.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    command_read.srcQueueFamilyIndex = command_read.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    command_read.buffer = visibility.command_buffer(frame.frame_index);
    command_read.offset = 0;
    command_read.size = readback_bytes;
    vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 1, &command_read, 0, nullptr);
    const VkBufferCopy command_copy{ 0, 0, readback_bytes };
    vkCmdCopyBuffer(command, visibility.command_buffer(frame.frame_index), readback.handle(), 1, &command_copy);
    VkMemoryBarrier host_read{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
    host_read.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    host_read.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &host_read, 0, nullptr, 0, nullptr);
    require(kernels.submit(command, queue) == VK_SUCCESS && vkQueueWaitIdle(queue) == VK_SUCCESS, "compute dispatch did not complete");

    xr_vector<uint8_t> camera_selection;
    const auto stats = visibility.consume_camera_sample(frame.frame_index, serial, true, false, &camera_selection);
    require(camera_selection == xr_vector<uint8_t>({ 1, 0, 1, 0 }), "camera profile mixed shadow commands or mesh ranges");
    require(serial == 123 && stats.size() == 1 && stats[0].material == 42 && stats[0].selected == 2 && stats[0].total == 4 && stats[0].empty_percent() == 50.f,
        "incorrect material command statistics");
    require(visibility.consume_camera_sample(frame.frame_index, serial).empty(), "repeated camera sample");
    std::array<VkDrawIndexedIndirectCommand, 8> commands{};
    require(readback.read(0, commands.data(), sizeof(commands), error), error);
    const auto check_packets = [&](uint32_t packet_count = 2)
    {
        for (uint32_t i = 0; i < packet_count; ++i)
        {
            const auto offset = i ? second_packet : first_packet;
            uint32_t count{};
            require(readback.read(offset, &count, sizeof(count), error), error);
            uint32_t expected = 0, seen = 0;
            for (uint32_t j = 0; j < 2; ++j)
                expected += commands[2 * i + j].indexCount != 0;
            require(count == expected, "compact count mismatched source range");
            for (uint32_t j = 0; j < count; ++j)
            {
                VkDrawIndexedIndirectCommand draw{};
                uint32_t source{};
                static_assert(ClusterVisibility::COMPACT_STRIDE == sizeof(draw));
                const auto entry = offset + sizeof(count) + j * sizeof(draw);
                const auto ids = offset + sizeof(count) + 2 * sizeof(draw);
                require(readback.read(entry, &draw, sizeof(draw), error) && readback.read(ids + j * sizeof(source), &source, sizeof(source), error), error);
                require(source / 2 == i && !(seen & (1u << source)) && draw.indexCount && std::memcmp(&draw, &commands[source], sizeof(draw)) == 0,
                    "compact draw lost its source cluster or changed material ranges");
                seen |= 1u << source;
            }
        }
    };
    check_packets();
    require(same_command(commands[0], 3, 1, 104, 3) &&
            same_command(commands[1], 0, 0, 120, 3) &&
            same_command(commands[2], 3, 1, 204, 7) &&
            same_command(commands[3], 0, 0, 220, 7),
        "camera culling did not preserve independent mesh command and index ranges");
    require(same_command(commands[4], 0, 0, 104, 3) &&
            same_command(commands[5], 6, 1, 120, 3) &&
            same_command(commands[6], 0, 0, 204, 7) &&
            same_command(commands[7], 6, 1, 220, 7),
        "sun culling did not preserve mesh ranges in its independent shadow view");

    require(restart(), "local-shadow command-buffer reset failed");
    dispatches = 0;
    require(visibility.record_shadow_view(frame, identity, error), error);
    require((rhi ? kernels.stats().kernels : dispatches) == 1, "adjacent mesh ranges must share a local shadow dispatch");
    frame.shadow_command_view = 0;
    require(!visibility.record_shadow_view(frame, identity, error), "camera range overwritten");
    frame.shadow_command_view = visibility.shadow_capacity(frame.frame_index) + 1;
    require(!visibility.record_shadow_view(frame, identity, error), "invalid face accepted");
    frame.shadow_command_view = 2;
    float outside[16]{};
    std::memcpy(outside, identity, sizeof(outside));
    outside[12] = 10000.f;
    require(visibility.record_shadow_view(frame, outside, error), error);
    frame.shadow_command_view = 1;
    command_read.offset = visibility.command_offset(1, 0);
    command_read.size = sizeof(commands);
    vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 1, &command_read, 0, nullptr);
    const VkBufferCopy local_shadow_copy{ command_read.offset, 0, command_read.size };
    vkCmdCopyBuffer(command, visibility.command_buffer(frame.frame_index), readback.handle(), 1, &local_shadow_copy);
    vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &host_read, 0, nullptr, 0, nullptr);
    require(kernels.submit(command, queue) == VK_SUCCESS && vkQueueWaitIdle(queue) == VK_SUCCESS, "local-shadow dispatch did not complete");
    require(readback.read(0, commands.data(), sizeof(commands), error), error);
    require(!commands[4].indexCount && !commands[5].indexCount && !commands[6].indexCount && !commands[7].indexCount,
        "second shadow face reused first face commands");
    require(same_command(commands[0], 3, 1, 104, 3) &&
            same_command(commands[1], 0, 0, 120, 3) &&
            same_command(commands[2], 3, 1, 204, 7) &&
            same_command(commands[3], 0, 0, 220, 7),
        "local-shadow culling did not refresh both mesh command ranges");

    float wide[16];
    std::memcpy(wide, identity, sizeof(wide));
    wide[0] = .125f;
    require(restart(), "full packet reset failed");
    dispatches = 0;
    require(visibility.record(frame, wide, nullptr, error), error);
    require((rhi ? kernels.stats().kernels : dispatches) == 1, "camera-only visibility dispatched unused sun culling");
    command_read.offset = 0;
    command_read.size = readback_bytes;
    vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 1, &command_read, 0, nullptr);
    vkCmdCopyBuffer(command, visibility.command_buffer(frame.frame_index), readback.handle(), 1, &command_copy);
    vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &host_read, 0, nullptr, 0, nullptr);
    require(kernels.submit(command, queue) == VK_SUCCESS && vkQueueWaitIdle(queue) == VK_SUCCESS, "full packet dispatch failed");
    require(readback.read(0, commands.data(), sizeof(commands), error), error);
    require(commands[0].indexCount && commands[1].indexCount && commands[2].indexCount && commands[3].indexCount, "wide view did not fill both packets");
    check_packets();

    // A 65x65 source yields a 32x32 base. At mip 2 the first cluster spans
    // columns 3 through 5. A clear texel in column 4 must prevent occlusion.
    constexpr uint32_t hiz_levels = 4;
    require(hiz_pool.initialize(fixture.device, memory,
                { vkCreateImage, vkDestroyImage, vkGetImageMemoryRequirements, vkAllocateMemory, vkFreeMemory, vkBindImageMemory }),
        "Hi-Z image pool initialization failed");
    VkImageCreateInfo hiz_info{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
    hiz_info.imageType = VK_IMAGE_TYPE_2D;
    hiz_info.format = VK_FORMAT_R32_SFLOAT;
    hiz_info.extent = { 32, 32, 1 };
    hiz_info.mipLevels = hiz_levels;
    hiz_info.arrayLayers = 1;
    hiz_info.samples = VK_SAMPLE_COUNT_1_BIT;
    hiz_info.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    VkImage hiz_image{};
    require(hiz_pool.acquire(hiz_info, hiz_image, error), error);
    const VkImageSubresourceRange hiz_range{ VK_IMAGE_ASPECT_COLOR_BIT, 0, hiz_levels, 0, 1 };
    VkImageViewCreateInfo hiz_view_info{ VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
    hiz_view_info.image = hiz_image;
    hiz_view_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
    hiz_view_info.format = hiz_info.format;
    hiz_view_info.subresourceRange = hiz_range;
    require(vkCreateImageView(fixture.device, &hiz_view_info, nullptr, &hiz_sampling.view) == VK_SUCCESS, "Hi-Z image view creation failed");
    VkSamplerCreateInfo sampler_info{ VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
    sampler_info.maxLod = float(hiz_levels - 1);
    require(vkCreateSampler(fixture.device, &sampler_info, nullptr, &hiz_sampling.sampler) == VK_SUCCESS, "Hi-Z sampler creation failed");
    HiZSampling truncated_hiz{ fixture.device };
    hiz_view_info.subresourceRange.levelCount = 1;
    require(vkCreateImageView(fixture.device, &hiz_view_info, nullptr, &truncated_hiz.view) == VK_SUCCESS, "truncated Hi-Z view creation failed");

    frame.extent = { 65, 65 };
    const FrameImageSharing hiz_sharing;
    enum class DepthCase
    {
        Blocked,
        Gap,
        Invalid,
        Truncated,
        Turn,
        Reveal
    };
    constexpr float rotated[16]{ .8f, 0.f, -.6f, 0.f, 0.f, 1.f, 0.f, 0.f, .6f, 0.f, .8f, 0.f, 0.f, 0.f, 0.f, 1.f };
    for (const auto scenario : { DepthCase::Blocked, DepthCase::Gap, DepthCase::Invalid, DepthCase::Truncated, DepthCase::Turn, DepthCase::Reveal })
    {
        const bool first_frame = scenario == DepthCase::Blocked;
        const bool truncated = scenario == DepthCase::Truncated;
        require(restart(), "Hi-Z command-buffer reset failed");
        VkImageMemoryBarrier hiz_barrier{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER };
        hiz_barrier.srcAccessMask = first_frame ? 0 : VK_ACCESS_SHADER_READ_BIT;
        hiz_barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        hiz_barrier.oldLayout = first_frame ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        hiz_barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        hiz_barrier.srcQueueFamilyIndex = hiz_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        hiz_barrier.image = hiz_image;
        hiz_barrier.subresourceRange = hiz_range;
        vkCmdPipelineBarrier(command, first_frame ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT : VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
            0, nullptr, 0, nullptr, 1, &hiz_barrier);
        if (scenario == DepthCase::Gap || scenario == DepthCase::Invalid)
        {
            const VkDeviceSize sample_offset = scenario == DepthCase::Invalid ? 2 * sizeof(float) : 0;
            const std::array<VkBufferImageCopy, 2> gaps{
                { { sample_offset, 0, 0, { VK_IMAGE_ASPECT_COLOR_BIT, 2, 0, 1 }, { 4, 3, 0 }, { 1, 1, 1 } },
                 { sample_offset, 0, 0, { VK_IMAGE_ASPECT_COLOR_BIT, 3, 0, 1 }, { 2, 1, 0 }, { 1, 1, 1 } } }
            };
            vkCmdCopyBufferToImage(command, depth_upload.handle(), hiz_image, hiz_barrier.newLayout, static_cast<uint32_t>(gaps.size()), gaps.data());
        }
        else
        {
            const VkClearColorValue blocked{
                { .1f, 0.f, 0.f, 0.f }
            };
            vkCmdClearColorImage(command, hiz_image, hiz_barrier.newLayout, &blocked, 1, &hiz_range);
        }
        hiz_barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        hiz_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        hiz_barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        hiz_barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &hiz_barrier);
        require(visibility.record(frame, identity, &sun_mvp, error, scenario == DepthCase::Turn ? rotated : identity, hiz_image,
                    truncated ? truncated_hiz.view : hiz_sampling.view, hiz_sampling.sampler, &hiz_sharing, truncated ? 1u : hiz_levels,
                    scenario != DepthCase::Reveal),
            error);
        command_read.offset = 0;
        command_read.size = readback_bytes;
        vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 1, &command_read, 0, nullptr);
        vkCmdCopyBuffer(command, visibility.command_buffer(frame.frame_index), readback.handle(), 1, &command_copy);
        vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &host_read, 0, nullptr, 0, nullptr);
        require(kernels.submit(command, queue) == VK_SUCCESS && vkQueueWaitIdle(queue) == VK_SUCCESS, "Hi-Z dispatch did not complete");
        require(readback.read(0, commands.data(), sizeof(commands), error), error);
        check_packets();
        if (!same_command(commands[0], first_frame ? 0 : 3, first_frame ? 0 : 1, 104, 3))
        {
            std::cerr << "Unexpected visibility in Hi-Z scenario " << static_cast<int>(scenario) << '\n';
            return 1;
        }
    }
    // Policy updates from a completed slot may only affect later recordings.
    for (uint32_t iteration = 0; iteration < 3; ++iteration)
    {
        require(restart(), "policy reset failed");
        const auto& view = iteration == 1 ? outside : wide;
        require(visibility.record(frame, view, &sun_mvp, error), error);
        const auto offset = visibility.compact_offset(frame.frame_index, 0);
        require(offset == (iteration == 1 ? VK_WHOLE_SIZE : first_packet) && visibility.compact_offset(1, 0) != VK_WHOLE_SIZE,
            "packet choice leaked across frames");
        visibility.sample_camera_commands(frame, iteration);
        require(kernels.submit(command, queue) == VK_SUCCESS && vkQueueWaitIdle(queue) == VK_SUCCESS, "packet policy dispatch failed");
        require(visibility.consume_camera_sample(frame.frame_index, serial, false, true).empty() &&
                serial == iteration &&
                visibility.compact_offset(frame.frame_index, 0) == offset &&
                !visibility.needs_policy_sample(),
            "policy change affected a recorded frame or enabled diagnostics");
    }
    // Compare the packet fallback, a single mesh split at the draw limit,
    // and a packed view with both compact and ordinary commands.
    enum class Layout
    {
        Limited,
        Split,
        Mixed
    };
    for (auto layout : { Layout::Limited, Layout::Split, Layout::Mixed })
    {
        auto ranges = spans;
        if (layout == Layout::Split)
            ranges = {
                { 0, 4, 0, 42, true }
            };
        if (layout == Layout::Mixed)
            ranges[1].opaque = false;
        ClusterVisibility alternate;
        const auto limit = layout == Layout::Limited ? readback_bytes : properties.limits.maxStorageBufferRange;
        require(alternate.initialize(fixture.device, device_proc, VK_NULL_HANDLE, memory, buffers, clusters, ranges, command_count, limit, error, 2, rhi), error);
        require(alternate.compact_offset(0, 0) == first_packet, "packet fallback lost compact storage");
        require(restart(), "alternate packet reset failed");
        dispatches = 0;
        require(alternate.record(frame, identity, &sun_mvp, error), error);
        require((rhi ? kernels.stats().kernels : dispatches) == (layout == Layout::Limited ? 3u : 2u), "unexpected dispatch count for packet layout");
        command_read.buffer = alternate.command_buffer(frame.frame_index);
        command_read.size = layout == Layout::Mixed ? second_packet : readback_bytes;
        vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 1, &command_read, 0, nullptr);
        const VkBufferCopy region{ 0, 0, command_read.size };
        vkCmdCopyBuffer(command, command_read.buffer, readback.handle(), 1, &region);
        vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &host_read, 0, nullptr, 0, nullptr);
        require(kernels.submit(command, queue) == VK_SUCCESS && vkQueueWaitIdle(queue) == VK_SUCCESS, "alternate packet dispatch failed");
        require(readback.read(0, commands.data(), sizeof(commands), error), error);
        require(same_command(commands[0], 3, 1, 104, 3) && same_command(commands[2], 3, 1, 204, 7) && !commands[1].indexCount && !commands[3].indexCount,
            "packet layout changed camera visibility");
        check_packets(layout == Layout::Mixed ? 1u : 2u);
    }
    vkDestroyImageView(fixture.device, hiz_sampling.view, nullptr);
    hiz_sampling.view = VK_NULL_HANDLE;
    vkFreeCommandBuffers(fixture.device, fixture.command_pool, 1, &command);
    std::cout << properties.deviceName << ": camera, sun, local-shadow and Hi-Z indirect culling passed\n";
    return 0;
}
