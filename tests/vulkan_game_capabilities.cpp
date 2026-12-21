#include "src/Layers/xrRenderVK/VulkanHardware.h"
#include "xrCommon/xr_vector.h"

#include "src/Layers/xrRenderVK/LevelBindlessLimits.h"
#include "src/Layers/xrRenderVK/FsrMaskCapabilities.h"
#include <cassert>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>

using namespace xray::render::vulkan;

namespace
{
bool sampled_depth = true;
bool color_attachment = true;
VkPhysicalDeviceFeatures enabled_features{};
bool enabled_rt_address{}, enabled_rt_acceleration{}, enabled_rt_query{}, enabled_rt_pipeline{};
bool enabled_bindless{};
bool enabled_count{}, enabled_timeline{}, expose_count{};
std::string count_entry;
xr_vector<std::string> enabled_extensions;
bool rt_address = true, rt_acceleration = true, rt_query = true, rt_pipeline = true;
bool bindless_features = true;

void VKAPI_PTR ray_features(VkPhysicalDevice, VkPhysicalDeviceFeatures2* features)
{
    if (features->pNext &&
        static_cast<VkBaseOutStructure*>(features->pNext)->sType ==
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES)
    {
        auto* indexing = static_cast<VkPhysicalDeviceDescriptorIndexingFeatures*>(features->pNext);
        indexing->shaderSampledImageArrayNonUniformIndexing = bindless_features;
        indexing->runtimeDescriptorArray = bindless_features;
        indexing->descriptorBindingPartiallyBound = bindless_features;
        indexing->descriptorBindingSampledImageUpdateAfterBind = bindless_features;
        return;
    }
    auto* address = static_cast<VkPhysicalDeviceBufferDeviceAddressFeatures*>(features->pNext);
    auto* acceleration = static_cast<VkPhysicalDeviceAccelerationStructureFeaturesKHR*>(address->pNext);
    auto* query = static_cast<VkPhysicalDeviceRayQueryFeaturesKHR*>(acceleration->pNext);
    auto* pipeline = static_cast<VkPhysicalDeviceRayTracingPipelineFeaturesKHR*>(query->pNext);
    assert(address->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES);
    assert(acceleration->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR);
    assert(query->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR);
    assert(pipeline->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR);
    address->bufferDeviceAddress = rt_address;
    acceleration->accelerationStructure = rt_acceleration;
    query->rayQuery = rt_query;
    pipeline->rayTracingPipeline = rt_pipeline;
}

VkExtensionProperties extension(const char* name)
{
    VkExtensionProperties result{};
    std::strncpy(result.extensionName, name, VK_MAX_EXTENSION_NAME_SIZE - 1);
    return result;
}

bool reject_profiling{}, enabled_profiling{};
unsigned profiling_attempts{};
VkResult VKAPI_PTR create_device(VkPhysicalDevice, const VkDeviceCreateInfo* info,
    const VkAllocationCallbacks*, VkDevice* output)
{
    enabled_profiling = false;
    enabled_extensions.clear();
    for (uint32_t i = 0; i < info->enabledExtensionCount; ++i)
        enabled_extensions.emplace_back(info->ppEnabledExtensionNames[i]);
    enabled_rt_address = enabled_rt_acceleration = enabled_rt_query = enabled_rt_pipeline = false;
    enabled_bindless = false;
    enabled_count = enabled_timeline = false;
    count_entry.clear();
    if (info->pNext)
    {
        assert(info->pEnabledFeatures == nullptr);
        const auto* features = static_cast<const VkPhysicalDeviceFeatures2*>(info->pNext);
        enabled_features = features->features;
        const VkBaseInStructure* next = static_cast<const VkBaseInStructure*>(features->pNext);
        while (next)
        {
            if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PERFORMANCE_QUERY_FEATURES_KHR)
            {
                ++profiling_attempts;
                enabled_profiling = reinterpret_cast<const VkPhysicalDevicePerformanceQueryFeaturesKHR*>(next)
                    ->performanceCounterQueryPools;
                assert(enabled_profiling && enabled_extensions.back() == VK_KHR_PERFORMANCE_QUERY_EXTENSION_NAME);
                if (reject_profiling) return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES)
            {
                const auto* core = reinterpret_cast<const VkPhysicalDeviceVulkan12Features*>(next);
                enabled_count = core->drawIndirectCount;
                enabled_timeline = core->timelineSemaphore;
                enabled_rt_address = core->bufferDeviceAddress;
                enabled_bindless = core->shaderSampledImageArrayNonUniformIndexing &&
                    core->runtimeDescriptorArray && core->descriptorBindingPartiallyBound &&
                    core->descriptorBindingSampledImageUpdateAfterBind;
            }
            if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES)
                enabled_rt_address = reinterpret_cast<const VkPhysicalDeviceBufferDeviceAddressFeatures*>(next)
                    ->bufferDeviceAddress;
            if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR)
                enabled_rt_acceleration = reinterpret_cast<const VkPhysicalDeviceAccelerationStructureFeaturesKHR*>(next)
                    ->accelerationStructure;
            if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR)
                enabled_rt_query = reinterpret_cast<const VkPhysicalDeviceRayQueryFeaturesKHR*>(next)->rayQuery;
            if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR)
                enabled_rt_pipeline = reinterpret_cast<const VkPhysicalDeviceRayTracingPipelineFeaturesKHR*>(next)
                    ->rayTracingPipeline;
            if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES)
            {
                const auto* indexing = reinterpret_cast<const VkPhysicalDeviceDescriptorIndexingFeatures*>(next);
                enabled_bindless = indexing->shaderSampledImageArrayNonUniformIndexing &&
                    indexing->runtimeDescriptorArray && indexing->descriptorBindingPartiallyBound &&
                    indexing->descriptorBindingSampledImageUpdateAfterBind;
            }
            next = next->pNext;
        }
    }
    else enabled_features = *info->pEnabledFeatures;
    *output = reinterpret_cast<VkDevice>(uintptr_t(11));
    return VK_SUCCESS;
}
void VKAPI_PTR get_queue(VkDevice, uint32_t, uint32_t, VkQueue* output)
{ *output = reinterpret_cast<VkQueue>(uintptr_t(12)); }
PFN_vkVoidFunction VKAPI_PTR device_proc(VkDevice, const char* name)
{
    if (std::strcmp(name, "vkCmdDrawIndexedIndirectCount") == 0 ||
        std::strcmp(name, "vkCmdDrawIndexedIndirectCountKHR") == 0)
    {
        count_entry = name;
        return expose_count ? reinterpret_cast<PFN_vkVoidFunction>(get_queue) : nullptr;
    }
    if (std::strcmp(name, "vkGetDeviceQueue") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(get_queue);
    return nullptr;
}

VkFormatFeatureFlags mask_features{};
VkResult VKAPI_PTR mask_image(VkPhysicalDevice, VkFormat format, VkImageType type, VkImageTiling tiling,
    VkImageUsageFlags usage, VkImageCreateFlags flags, VkImageFormatProperties* properties)
{
    assert(format == VK_FORMAT_R8_UNORM && type == VK_IMAGE_TYPE_2D && tiling == VK_IMAGE_TILING_OPTIMAL &&
        usage == FsrMaskUsage && flags == 0);
    properties->maxExtent = {1280, 720, 1};
    properties->maxResourceSize = 1280 * 720;
    properties->sampleCounts = VK_SAMPLE_COUNT_1_BIT;
    return VK_SUCCESS;
}

void VKAPI_PTR formats(VkPhysicalDevice, VkFormat format, VkFormatProperties* output)
{
    *output = {};
    if (format == VK_FORMAT_R8_UNORM)
        output->optimalTilingFeatures = mask_features;
    if (format == VK_FORMAT_R8G8B8A8_UNORM)
        output->optimalTilingFeatures = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
            (color_attachment ? VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT : 0);
    if (format == VK_FORMAT_D32_SFLOAT || format == VK_FORMAT_D16_UNORM)
        output->optimalTilingFeatures = VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT |
            (sampled_depth ? VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT : 0);
}
}

static void VKAPI_PTR query_heaps(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties2* properties)
{
    auto* out = static_cast<VkPhysicalDeviceMemoryBudgetPropertiesEXT*>(properties->pNext);
    assert(out && out->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT);
    properties->memoryProperties.memoryHeapCount = 4;
    for (unsigned i = 0; i < 4; ++i)
        properties->memoryProperties.memoryHeaps[i].size = 1024;
    out->heapBudget[0] = 900;
    out->heapUsage[0] = 600;
    out->heapBudget[1] = 1025;
    out->heapBudget[2] = 500;
    out->heapUsage[2] = 700;
}

int main()
{
    {
        const auto device = reinterpret_cast<VkPhysicalDevice>(uintptr_t(1));
        mask_features = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT |
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
        assert(!supports_fsr_masks(device, {1280, 720}, formats, mask_image));
        mask_features |= VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT;
        assert(supports_fsr_masks(device, {1280, 720}, formats, mask_image));
        assert(!supports_fsr_masks(device, {1281, 720}, formats, mask_image));
        assert(!supports_fsr_masks(device, {1280, 720}, formats, nullptr));
    }
    {
        VkPhysicalDeviceLimits l{};
        l.maxPushConstantsSize = 128;
        l.maxDrawIndirectCount = 2;
        l.maxBoundDescriptorSets = 3;
        l.maxStorageBufferRange = 8192 * 176;
        l.maxDescriptorSetStorageBuffers = l.maxPerStageDescriptorStorageBuffers = 1;
        VkPhysicalDeviceFeatures f{};
        f.multiDrawIndirect = f.drawIndirectFirstInstance = true;
        assert(supports_level_batch(l, f, true, 8192 * 176));
        assert(!supports_level_batch(l, f, false, 8192 * 176));
        assert(!supports_level_batch(l, f, true, 8192 * 176 + 1));
        f.drawIndirectFirstInstance = false;
        assert(!supports_level_batch(l, f, true, 8192 * 176));
        VkPhysicalDeviceDescriptorIndexingProperties p{};
        p.maxDescriptorSetUpdateAfterBindSampledImages = p.maxPerStageDescriptorUpdateAfterBindSampledImages = 128;
        p.maxDescriptorSetUpdateAfterBindSamplers = p.maxPerStageDescriptorUpdateAfterBindSamplers = 16;
        p.maxDescriptorSetUpdateAfterBindStorageBuffers = p.maxPerStageDescriptorUpdateAfterBindStorageBuffers = 1;
        p.maxPerStageUpdateAfterBindResources = 64;
        p.maxUpdateAfterBindDescriptorsInAllPools = 96;
        const auto compact = level_bindless_limits(p, 6, 2);
        assert(compact.images == 38 && compact.samplers == 10);
        assert(!level_bindless_limits(p, 21, 2).images);
        l.maxBoundDescriptorSets = 4;
        p.maxPerStageDescriptorUpdateAfterBindUniformBuffers = 1;
        p.maxDescriptorSetUpdateAfterBindUniformBuffers = 1;
        assert(!supports_packed_level(l, p, compact, 6));
        p.maxDescriptorSetUpdateAfterBindSamplers = p.maxPerStageDescriptorUpdateAfterBindSamplers = 18;
        assert(!supports_packed_level(l, p, compact, 6));
        p.maxDescriptorSetUpdateAfterBindSamplers = p.maxPerStageDescriptorUpdateAfterBindSamplers = 19;
        assert(supports_packed_level(l, p, compact, 6));
        p.maxPerStageUpdateAfterBindResources = 57;
        assert(!supports_packed_level(l, p, compact, 6));
        p.maxPerStageUpdateAfterBindResources = 59;
        assert(supports_packed_level(l, p, compact, 6));
        assert(!supports_packed_level(l, p, compact, 6, true));
        assert(!level_bindless_limits(p, 6, 2, true).images);
        p.maxDescriptorSetUpdateAfterBindStorageBuffers = p.maxPerStageDescriptorUpdateAfterBindStorageBuffers = 2;
        const auto direct = level_bindless_limits(p, 6, 2, true);
        assert(direct.images == 36 && direct.samplers == 3);
        assert(!supports_packed_level(l, p, direct, 6, true));
        p.maxPerStageDescriptorUpdateAfterBindUniformBuffers = p.maxDescriptorSetUpdateAfterBindUniformBuffers = 2;
        assert(supports_packed_level(l, p, direct, 6, true));
        --p.maxPerStageUpdateAfterBindResources;
        assert(!supports_packed_level(l, p, direct, 6, true));
        l.maxBoundDescriptorSets = 3;
        assert(!supports_packed_level(l, p, compact, 6));
        p.maxPerStageDescriptorUpdateAfterBindStorageBuffers = 0;
        assert(!level_bindless_limits(p, 6, 2).images);
    }
    VkPhysicalDeviceProperties properties{};
    properties.limits.maxPushConstantsSize = 256;
    properties.limits.maxColorAttachments = 3;
    properties.limits.maxImageDimension2D = 4096;
    properties.limits.maxPerStageDescriptorSamplers = 20;
    properties.limits.maxPerStageDescriptorSampledImages = 20;
    std::string error;
    assert(supports_game_formats(VK_NULL_HANDLE, formats, properties, error) && error.empty());
    properties.limits.maxPerStageDescriptorSampledImages = 15;
    assert(!supports_game_formats(VK_NULL_HANDLE, formats, properties, error) &&
        error.find("16 fragment sampled images") != std::string::npos);
    properties.limits.maxPerStageDescriptorSampledImages = 20;
    properties.limits.maxPerStageDescriptorSamplers = 15;
    assert(!supports_game_formats(VK_NULL_HANDLE, formats, properties, error));
    properties.limits.maxPerStageDescriptorSamplers = 20;
    properties.limits.maxColorAttachments = 2;
    assert(!supports_game_formats(VK_NULL_HANDLE, formats, properties, error) &&
        error.find("three color attachments") != std::string::npos);
    properties.limits.maxColorAttachments = 3;
    sampled_depth = false;
    assert(!supports_game_formats(VK_NULL_HANDLE, formats, properties, error) && !error.empty());
    sampled_depth = true;
    color_attachment = false;
    assert(!supports_game_formats(VK_NULL_HANDLE, formats, properties, error));
    color_attachment = true;
    properties.limits.maxPushConstantsSize = 128;
    properties.limits.maxPerStageDescriptorSampledImages = 16;
    properties.limits.maxPerStageDescriptorSamplers = 16;
    assert(supports_game_formats(VK_NULL_HANDLE, formats, properties, error));
    properties.limits.maxPushConstantsSize = 127;
    assert(!supports_game_formats(VK_NULL_HANDLE, formats, properties, error));

    const auto fake_gpu = reinterpret_cast<VkPhysicalDevice>(uintptr_t(10));
    {
        PhysicalDevice gpu{};
        gpu.handle = fake_gpu;
        gpu.memory.memoryHeapCount = 4;
        for (unsigned i = 0; i < 4; ++i) gpu.memory.memoryHeaps[i].size = 1024;
        assert(!gpu.memory_budget()[0].known());
        gpu.query_budget = query_heaps;
        const auto heaps = gpu.memory_budget();
        assert(heaps[0].available() == 300 && !heaps[1].known());
        assert(heaps[2].known() && !heaps[2].available() && !heaps[3].known());
        gpu.memory.memoryHeapCount = 3;
        assert(!gpu.memory_budget()[0].known());
    }
    xr_vector<VkExtensionProperties> rt_extensions{
        extension(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME),
        extension(VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME),
        extension(VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME),
        extension(VK_EXT_DESCRIPTOR_INDEXING_EXTENSION_NAME),
        extension(VK_KHR_SPIRV_1_4_EXTENSION_NAME),
        extension(VK_KHR_SHADER_FLOAT_CONTROLS_EXTENSION_NAME),
        extension(VK_KHR_RAY_QUERY_EXTENSION_NAME),
        extension(VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME)};
    auto rt = probe_ray_tracing_availability(fake_gpu, rt_extensions, VK_API_VERSION_1_1, ray_features);
    assert(rt.acceleration_structure && rt.ray_query && rt.ray_tracing_pipeline);
    assert(probe_bindless_texture_availability(fake_gpu, rt_extensions,
        VK_API_VERSION_1_1, ray_features));
    bindless_features = false;
    assert(!probe_bindless_texture_availability(fake_gpu, rt_extensions,
        VK_API_VERSION_1_1, ray_features));
    bindless_features = true;
    assert(!probe_bindless_texture_availability(fake_gpu,
        xr_vector<VkExtensionProperties>{}, VK_API_VERSION_1_1, ray_features));
    assert(probe_bindless_texture_availability(fake_gpu,
        xr_vector<VkExtensionProperties>{}, VK_API_VERSION_1_2, ray_features));
    rt = probe_ray_tracing_availability(fake_gpu, rt_extensions, VK_API_VERSION_1_0, ray_features);
    assert(!rt.acceleration_structure && !rt.ray_query && !rt.ray_tracing_pipeline);
    const auto without = [&](const char* name)
    {
        auto copy = rt_extensions;
        copy.erase(std::remove_if(copy.begin(), copy.end(), [name](const VkExtensionProperties& value)
            { return std::strcmp(value.extensionName, name) == 0; }), copy.end());
        return copy;
    };
    rt = probe_ray_tracing_availability(fake_gpu,
        without(VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME), VK_API_VERSION_1_1, ray_features);
    assert(rt.acceleration_structure && rt.ray_query && !rt.ray_tracing_pipeline);
    rt = probe_ray_tracing_availability(fake_gpu,
        without(VK_KHR_SPIRV_1_4_EXTENSION_NAME), VK_API_VERSION_1_1, ray_features);
    assert(rt.acceleration_structure && !rt.ray_query && !rt.ray_tracing_pipeline);
    rt = probe_ray_tracing_availability(fake_gpu,
        without(VK_EXT_DESCRIPTOR_INDEXING_EXTENSION_NAME), VK_API_VERSION_1_1, ray_features);
    assert(!rt.acceleration_structure && !rt.ray_query && !rt.ray_tracing_pipeline);
    rt = probe_ray_tracing_availability(fake_gpu,
        without(VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME), VK_API_VERSION_1_2, ray_features);
    assert(rt.acceleration_structure && rt.ray_query && rt.ray_tracing_pipeline);
    rt_address = false;
    rt = probe_ray_tracing_availability(fake_gpu, rt_extensions, VK_API_VERSION_1_1, ray_features);
    assert(!rt.acceleration_structure && !rt.ray_query && !rt.ray_tracing_pipeline);
    rt_address = true;
    rt_acceleration = false;
    rt = probe_ray_tracing_availability(fake_gpu, rt_extensions, VK_API_VERSION_1_1, ray_features);
    assert(!rt.acceleration_structure && !rt.ray_query && !rt.ray_tracing_pipeline);
    rt = probe_ray_tracing_availability(fake_gpu, rt_extensions, VK_API_VERSION_1_1, nullptr);
    assert(!rt.acceleration_structure && !rt.ray_query && !rt.ray_tracing_pipeline);

    VkPhysicalDeviceProperties ray_properties{};
    ray_properties.limits.maxPerStageDescriptorStorageBuffers = 5;
    ray_properties.limits.maxDescriptorSetStorageBuffers = 5;
    VkPhysicalDeviceDescriptorIndexingProperties ray_indexing{};
    ray_indexing.maxPerStageDescriptorUpdateAfterBindStorageBuffers = 5;
    ray_indexing.maxDescriptorSetUpdateAfterBindStorageBuffers = 5;
    ray_indexing.maxPerStageDescriptorUpdateAfterBindSampledImages = 64;
    ray_indexing.maxPerStageDescriptorUpdateAfterBindSamplers = 64;
    ray_indexing.maxDescriptorSetUpdateAfterBindSampledImages = 64;
    ray_indexing.maxDescriptorSetUpdateAfterBindSamplers = 64;
    ray_indexing.maxUpdateAfterBindDescriptorsInAllPools = 64;
    ray_indexing.maxPerStageUpdateAfterBindResources = 70;
    VkPhysicalDeviceAccelerationStructurePropertiesKHR ray_acceleration{};
    ray_acceleration.maxPerStageDescriptorUpdateAfterBindAccelerationStructures = 1;
    ray_acceleration.maxDescriptorSetUpdateAfterBindAccelerationStructures = 1;
    assert(ray_query_texture_capacity(ray_properties, ray_indexing, ray_acceleration) == 64);
    ray_indexing.maxPerStageUpdateAfterBindResources = 20;
    assert(ray_query_texture_capacity(ray_properties, ray_indexing, ray_acceleration) == 14);
    ray_indexing.maxDescriptorSetUpdateAfterBindStorageBuffers = 4;
    assert(ray_query_texture_capacity(ray_properties, ray_indexing, ray_acceleration) == 0);
    ray_indexing.maxDescriptorSetUpdateAfterBindStorageBuffers = 5;
    ray_acceleration.maxDescriptorSetUpdateAfterBindAccelerationStructures = 0;
    assert(ray_query_texture_capacity(ray_properties, ray_indexing, ray_acceleration) == 0);

    VkPhysicalDeviceProperties visibility_properties{};
    visibility_properties.limits.maxPerStageDescriptorStorageBuffers = 4;
    visibility_properties.limits.maxDescriptorSetStorageBuffers = 4;
    visibility_properties.limits.maxPerStageDescriptorStorageImages = 3;
    visibility_properties.limits.maxDescriptorSetStorageImages = 3;
    VkPhysicalDeviceDescriptorIndexingProperties visibility_indexing{};
    visibility_indexing.maxPerStageDescriptorUpdateAfterBindStorageBuffers = 4;
    visibility_indexing.maxDescriptorSetUpdateAfterBindStorageBuffers = 4;
    visibility_indexing.maxPerStageDescriptorUpdateAfterBindStorageImages = 3;
    visibility_indexing.maxDescriptorSetUpdateAfterBindStorageImages = 3;
    visibility_indexing.maxPerStageDescriptorUpdateAfterBindSampledImages = 64;
    visibility_indexing.maxPerStageDescriptorUpdateAfterBindSamplers = 64;
    visibility_indexing.maxDescriptorSetUpdateAfterBindSampledImages = 64;
    visibility_indexing.maxDescriptorSetUpdateAfterBindSamplers = 64;
    visibility_indexing.maxUpdateAfterBindDescriptorsInAllPools = 128;
    visibility_indexing.maxPerStageUpdateAfterBindResources = 100;
    assert(visibility_texture_capacity(visibility_properties, visibility_indexing) == 63);
    visibility_indexing.maxPerStageUpdateAfterBindResources = 20;
    assert(visibility_texture_capacity(visibility_properties, visibility_indexing) == 13);
    visibility_indexing.maxPerStageDescriptorUpdateAfterBindStorageImages = 2;
    assert(visibility_texture_capacity(visibility_properties, visibility_indexing) == 0);

    PhysicalDevice selected;
    selected.handle = fake_gpu;
    selected.graphics_present_family = 0;
    selected.features.independentBlend = VK_TRUE;
    selected.features.textureCompressionBC = VK_TRUE;
    selected.features.geometryShader = VK_TRUE;
    selected.features.tessellationShader = VK_TRUE;
    selected.features.shaderStorageImageExtendedFormats = VK_TRUE;
    VkDevice device{};
    VkQueue queue{};
    assert(create_logical_device(selected, {create_device, device_proc}, device, queue, error));
    assert(device && queue && enabled_features.independentBlend && enabled_features.textureCompressionBC);
    assert(enabled_features.geometryShader && enabled_features.tessellationShader &&
        enabled_features.shaderStorageImageExtendedFormats);
    EnabledDeviceInfo store;
    selected.properties.apiVersion = VK_API_VERSION_1_1;
    selected.gbuffer_counters = {{7, 9}, 36};
    assert(create_logical_device(selected, {create_device, device_proc}, device, queue, error,
        false, VK_API_VERSION_1_1, false, &store));
    assert(store.performance_queries && enabled_profiling && profiling_attempts == 1);
    reject_profiling = true;
    assert(create_logical_device(selected, {create_device, device_proc}, device, queue, error,
        false, VK_API_VERSION_1_1, false, &store));
    assert(!store.performance_queries && !enabled_profiling && profiling_attempts == 2);
    assert(enabled_features.independentBlend && enabled_features.textureCompressionBC);
    assert(std::find(enabled_extensions.begin(), enabled_extensions.end(),
        VK_KHR_PERFORMANCE_QUERY_EXTENSION_NAME) == enabled_extensions.end());
    selected.gbuffer_counters = {};
    reject_profiling = false;
    selected.features.textureCompressionBC = VK_FALSE;
    selected.features.independentBlend = VK_FALSE;
    for (const char* name : {VK_QCOM_RENDER_PASS_STORE_OPS_EXTENSION_NAME, VK_EXT_LOAD_STORE_OP_NONE_EXTENSION_NAME})
    {
        selected.store_none_extension = name;
        assert(create_logical_device(selected, {create_device, device_proc}, device, queue, error,
            false, VK_API_VERSION_1_1, false, &store));
        assert(store.store_none && !enabled_features.textureCompressionBC && !enabled_features.independentBlend);
        assert(std::find(enabled_extensions.begin(), enabled_extensions.end(), name) != enabled_extensions.end());
    }
    selected.store_none_extension = nullptr;
    assert(create_logical_device(selected, {create_device, device_proc}, device, queue, error,
        false, VK_API_VERSION_1_1, false, &store) && !store.store_none);
    selected.properties.apiVersion = VK_API_VERSION_1_3;
    assert(create_logical_device(selected, {create_device, device_proc}, device, queue, error,
        false, VK_API_VERSION_1_3, false, &store) && store.store_none);
    selected.features.geometryShader = VK_FALSE;
    selected.features.tessellationShader = VK_FALSE;
    selected.features.shaderStorageImageExtendedFormats = VK_FALSE;
    assert(create_logical_device(selected, {create_device, device_proc}, device, queue, error));
    assert(!enabled_features.geometryShader && !enabled_features.tessellationShader &&
        !enabled_features.shaderStorageImageExtendedFormats);
    selected.properties.apiVersion = VK_API_VERSION_1_2;
    {
        auto indirect = selected;
        indirect.draw_indirect_count_core = true;
        indirect.features.multiDrawIndirect = VK_TRUE;
        indirect.properties.limits.maxDrawIndirectCount = 64;
        indirect.timeline_semaphore = true;
        indirect.bindless_textures = true;
        indirect.ray_tracing = {true, true, true};
        EnabledDeviceInfo enabled;
        assert(create_logical_device(indirect, {create_device, device_proc}, device, queue, error,
            true, VK_API_VERSION_1_2, true, &enabled));
        assert(enabled_count && enabled_timeline && enabled_rt_address && enabled_rt_query &&
            enabled_rt_acceleration && enabled_rt_pipeline && enabled_bindless);
        assert(!enabled.draw_indexed_indirect_count && count_entry == "vkCmdDrawIndexedIndirectCount");
        expose_count = true;
        const auto available = [&](uint32_t api) {
            assert(create_logical_device(indirect, {create_device, device_proc}, device, queue, error,
                false, api, false, &enabled));
            return enabled.draw_indexed_indirect_count != nullptr;
        };
        assert(available(VK_API_VERSION_1_2) && enabled_count);
        assert(!available(VK_API_VERSION_1_1) && count_entry.empty());
        indirect.draw_indirect_count_extension = true;
        assert(available(VK_API_VERSION_1_1) && !enabled_count &&
            count_entry == "vkCmdDrawIndexedIndirectCountKHR");
        assert(std::find(enabled_extensions.begin(), enabled_extensions.end(),
            VK_KHR_DRAW_INDIRECT_COUNT_EXTENSION_NAME) != enabled_extensions.end());
        indirect.properties.limits.maxDrawIndirectCount = 1;
        assert(!available(VK_API_VERSION_1_2) && count_entry.empty());
        indirect.properties.limits.maxDrawIndirectCount = 64;
        indirect.features.multiDrawIndirect = VK_FALSE;
        assert(!available(VK_API_VERSION_1_2) && !enabled_count);
        expose_count = false;
    }
    selected.ray_tracing = {true, true, true};
    selected.bindless_textures = true;
    assert(create_logical_device(selected, {create_device, device_proc}, device, queue, error,
        true, VK_API_VERSION_1_2, true));
    assert(enabled_rt_address && enabled_rt_acceleration && enabled_rt_query &&
        enabled_rt_pipeline && enabled_bindless);
    assert(enabled_extensions.size() == 5);
    assert(create_logical_device(selected, {create_device, device_proc}, device, queue, error,
        false, VK_API_VERSION_1_2, true));
    assert(!enabled_rt_address && enabled_bindless && enabled_extensions.size() == 1);
    assert(create_logical_device(selected, {create_device, device_proc}, device, queue, error,
        false, VK_API_VERSION_1_1, true));
    assert(enabled_bindless && enabled_extensions.size() == 2);
    assert(create_logical_device(selected, {create_device, device_proc}, device, queue, error,
        true, VK_API_VERSION_1_2));
    assert(enabled_rt_address && enabled_rt_acceleration && enabled_rt_query && enabled_rt_pipeline);
    assert(enabled_extensions.size() == 5);
    selected.ray_tracing.ray_tracing_pipeline = false;
    assert(create_logical_device(selected, {create_device, device_proc}, device, queue, error,
        true, VK_API_VERSION_1_2));
    assert(enabled_rt_address && enabled_rt_acceleration && enabled_rt_query && !enabled_rt_pipeline);
    assert(enabled_extensions.size() == 4);
    assert(!create_logical_device(selected, {create_device, device_proc}, device, queue, error, true));
    selected.ray_tracing.vulkan11_dependencies = true;
    assert(create_logical_device(selected, {create_device, device_proc}, device, queue, error,
        true, VK_API_VERSION_1_1));
    assert(enabled_extensions.size() == 8);
    selected.ray_tracing.ray_query = false;
    assert(!create_logical_device(selected, {create_device, device_proc}, device, queue, error,
        true, VK_API_VERSION_1_2));
}
