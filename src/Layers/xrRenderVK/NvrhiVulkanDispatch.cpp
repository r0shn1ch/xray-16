#define VULKAN_HPP_DISPATCH_LOADER_DYNAMIC 1
#include <vulkan/vulkan.hpp>
#include "NvrhiVulkanDispatch.h"
#ifdef __ANDROID__
#include <string_view>
#include <unordered_set>
#endif

// NVRHI is linked statically and uses Vulkan-Hpp's dynamic dispatcher. Keep
// its single storage definition in the Vulkan renderer module.
VULKAN_HPP_DEFAULT_DISPATCH_LOADER_DYNAMIC_STORAGE

namespace xray::render::vulkan
{
#ifdef __ANDROID__
namespace
{
struct AndroidDispatch
{
    PFN_vkGetInstanceProcAddr instance;
    PFN_vkGetDeviceProcAddr device{};
    std::unordered_set<std::string_view> commands;

    AndroidDispatch(const nvrhi::vulkan::DeviceDesc& desc, PFN_vkGetInstanceProcAddr get, uint32_t api_version) : instance(get)
    {
        std::unordered_set<std::string_view> extensions;
        for (size_t i = 0; i < desc.numInstanceExtensions; ++i)
            extensions.insert(desc.instanceExtensions[i]);
        for (size_t i = 0; i < desc.numDeviceExtensions; ++i)
            extensions.insert(desc.deviceExtensions[i]);
#include "VulkanCommands.inl"
    }
};

// The Android native bridge logs an error for each unknown entry point probed by Vulkan-Hpp.
thread_local const AndroidDispatch* android_dispatch;

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL instance_command(VkInstance instance, const char* name)
{
    return android_dispatch->commands.count(name) ? android_dispatch->instance(instance, name) : nullptr;
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL device_command(VkDevice device, const char* name)
{
    return android_dispatch->commands.count(name) ? android_dispatch->device(device, name) : nullptr;
}
}
#endif

nvrhi::vulkan::DeviceHandle create_nvrhi_vulkan_device(const nvrhi::vulkan::DeviceDesc& description,
    PFN_vkGetInstanceProcAddr get_instance_proc, [[maybe_unused]] uint32_t api_version)
{
    auto& dispatcher = VULKAN_HPP_DEFAULT_DISPATCHER;
#ifdef __ANDROID__
    AndroidDispatch allowed(description, get_instance_proc, api_version);
    android_dispatch = &allowed;
    dispatcher.init(instance_command);
    dispatcher.init(vk::Instance(description.instance));
    dispatcher.vkGetInstanceProcAddr = get_instance_proc;
    allowed.device = dispatcher.vkGetDeviceProcAddr;
    if (allowed.device)
    {
        dispatcher.vkGetDeviceProcAddr = device_command;
        dispatcher.init(vk::Device(description.device));
        dispatcher.vkGetDeviceProcAddr = allowed.device;
    }
    android_dispatch = nullptr;
    if (!allowed.device)
        return {};
#else
    dispatcher.init(get_instance_proc);
    dispatcher.init(vk::Instance(description.instance));
    dispatcher.init(vk::Device(description.device));
#endif
    // A guest driver may advertise timeline semaphores without exposing
    // the device entry points. NVRHI calls both unconditionally on its queues.
    if (!dispatcher.vkGetSemaphoreCounterValue || !dispatcher.vkWaitSemaphores)
        return {};
    return nvrhi::vulkan::createDevice(description);
}
}
