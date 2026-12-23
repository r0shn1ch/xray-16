#pragma once
#include "src/Layers/xrRenderVK/NvrhiCommands.h"
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>
#if defined(XRAY_HAS_NVRHI_VULKAN)
#include <nvrhi/vulkan.h>
namespace xray::render::vulkan
{
nvrhi::vulkan::DeviceHandle create_nvrhi_vulkan_device(const nvrhi::vulkan::DeviceDesc&, PFN_vkGetInstanceProcAddr);
}
#endif

namespace xray::render::vulkan
{
// Run the same GPU readback assertions with a native command buffer and a
// real NVRHI list. Only the latter needs timeline semaphores and sync2.
class VulkanKernelQueue
{
public:
    bool enabled = std::getenv("XRAY_TEST_NVRHI") != nullptr;

    VulkanKernelQueue() = default;
    explicit VulkanKernelQueue(nvrhi::IDevice* device) : enabled(device != nullptr), rhi(device)
    {
        if (enabled) createList();
    }

    bool configure(VkPhysicalDevice physical, VkDeviceCreateInfo& info)
    {
        if (!enabled) return true;
#if defined(XRAY_HAS_NVRHI_VULKAN)
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(physical, &props);
        if (props.apiVersion < VK_API_VERSION_1_2) return false;
        uint32_t count = 0;
        vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, nullptr);
        std::vector<VkExtensionProperties> extensions(count);
        if (vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, extensions.data()) != VK_SUCCESS)
            throw std::runtime_error("cannot enumerate compute device extensions");
        for (const auto& extension : extensions)
        {
            if (std::strcmp(extension.extensionName, syncName)) continue;
            VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
            features.pNext = &timeline;
            timeline.pNext = &sync;
            vkGetPhysicalDeviceFeatures2(physical, &features);
            if (!timeline.timelineSemaphore || !sync.synchronization2) return false;
            info.pNext = &timeline;
            info.enabledExtensionCount = 1;
            info.ppEnabledExtensionNames = &syncName;
            return true;
        }
#endif
        return false;
    }

    nvrhi::IDevice* initialize(VkInstance instance, VkPhysicalDevice physical, VkDevice device,
        VkQueue queue, uint32_t family)
    {
        if (!enabled) return nullptr;
#if defined(XRAY_HAS_NVRHI_VULKAN)
        nvrhi::vulkan::DeviceDesc desc{};
        desc.instance = instance;
        desc.physicalDevice = physical;
        desc.device = device;
        desc.graphicsQueue = queue;
        desc.graphicsQueueIndex = int(family);
        rhi = create_nvrhi_vulkan_device(desc, vkGetInstanceProcAddr);
        if (!rhi) throw std::runtime_error("NVRHI test device creation failed");
        createList();
#endif
        return rhi;
    }

    VkResult begin(VkCommandBuffer& command, const VkCommandBufferBeginInfo& info)
    {
        if (!enabled) return vkBeginCommandBuffer(command, &info);
        original = command;
        list->open();
        command = static_cast<VkCommandBuffer>(list->getNativeObject(nvrhi::ObjectTypes::VK_CommandBuffer).pointer);
        recording = std::make_unique<rhi_commands::Frame>(storage, rhi);
        recording->attach(command, list);
        return VK_SUCCESS;
    }

    rhi_commands::Stats stats() const { return recording ? recording->stats() : rhi_commands::Stats{}; }

    VkResult submit(VkCommandBuffer& command, VkQueue queue, bool expectKernel = true)
    {
        if (!enabled)
        {
            const VkResult status = vkEndCommandBuffer(command);
            if (status != VK_SUCCESS) return status;
            VkSubmitInfo info{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            info.commandBufferCount = 1;
            info.pCommandBuffers = &command;
            return vkQueueSubmit(queue, 1, &info, VK_NULL_HANDLE);
        }
        if (bool(recording->stats().kernels) != expectKernel)
            throw std::runtime_error("unexpected NVRHI compute dispatch activity");
        recording.reset();
        list->close();
        rhi->executeCommandList(list);
        command = original;
        if (!rhi->waitForIdle()) return VK_ERROR_DEVICE_LOST;
        rhi->runGarbageCollection();
        return VK_SUCCESS;
    }

private:
    void createList()
    {
        list = rhi->createCommandList();
        if (!list) throw std::runtime_error("NVRHI test list creation failed");
    }

    const char* syncName = VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME;
    VkPhysicalDeviceTimelineSemaphoreFeatures timeline{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES};
    VkPhysicalDeviceSynchronization2Features sync{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES};
    VkCommandBuffer original{};
    nvrhi::DeviceHandle rhi;
    nvrhi::CommandListHandle list;
    std::shared_ptr<rhi_commands::Cache> storage;
    std::unique_ptr<rhi_commands::Frame> recording;
};
}
