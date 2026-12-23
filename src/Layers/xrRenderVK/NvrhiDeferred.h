#pragma once
#include "xrCommon/xr_smart_pointers.h"
#include <memory>
#include <initializer_list>
#include <nvrhi/nvrhi.h>
#include <vulkan/vulkan.h>

namespace xray::render::vulkan
{
struct ScenePassDispatch;

namespace rhi_commands
{
class DeferredPipelines;
class FrameUpdates;
xr_shared_ptr<FrameUpdates> makeFrameUpdates(nvrhi::IBindingLayout* layout, VkDevice device, PFN_vkGetDeviceProcAddr get);

struct BindingDispatch
{
    PFN_vkUpdateDescriptorSets update_descriptor_sets;
    DeferredPipelines* deferred_pipelines;
    BindingDispatch(const ScenePassDispatch&);

    BindingDispatch(PFN_vkUpdateDescriptorSets update) : update_descriptor_sets(update), deferred_pipelines(nullptr) {}
};

void writeFrameImages(const ScenePassDispatch&, VkDevice, FrameUpdates*, nvrhi::IBindingSet*, VkDescriptorSet, uint32_t first,
    std::initializer_list<VkDescriptorImageInfo> images, const VkDescriptorSetLayoutBinding* bindings);

// Payloads are consumed immediately. The owning NVRHI layout caches only
// the resource types, binding numbers and offsets, never frame resources.
struct DeferredValue
{
    uint32_t binding;
    VkDescriptorType type;

    union
    {
        VkDescriptorImageInfo image;
        VkDescriptorBufferInfo buffer;
        VkAccelerationStructureKHR acceleration;
    };

    DeferredValue(uint32_t slot, VkAccelerationStructureKHR value) : binding(slot), type(VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR), acceleration(value) {}

    DeferredValue(uint32_t slot, VkDescriptorImageInfo value, VkDescriptorType kind = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
        : binding(slot), type(kind), image(value)
    {}

    DeferredValue(uint32_t slot, VkDescriptorBufferInfo value, VkDescriptorType kind = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER)
        : binding(slot), type(kind), buffer(value)
    {}

    static DeferredValue storage(uint32_t slot, VkDescriptorBufferInfo value)
    {
        return { slot, value, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER };
    }
};

void writeDeferred(BindingDispatch, VkDevice, VkDescriptorSet, std::initializer_list<DeferredValue>, FrameUpdates* page = nullptr,
    nvrhi::IBindingSet* binding = nullptr);
// Images are indexed by binding relative to first. Zero counts skip gaps.
// An array consumes consecutive images starting at its binding.
void writeDeferredImages(const ScenePassDispatch&, VkDevice, VkDescriptorSet, uint32_t first, uint32_t size, const VkDescriptorImageInfo* images,
    const uint32_t* counts = nullptr);

nvrhi::IDevice* deferredDevice(const ScenePassDispatch& vk);
xr_shared_ptr<DeferredPipelines> makeDeferredPipelines(nvrhi::IDevice& device);
VkResult createSetLayout(const ScenePassDispatch& vk, VkDevice device, const VkDescriptorSetLayoutCreateInfo& info, VkDescriptorSetLayout* output);
void destroySetLayout(const ScenePassDispatch& vk, VkDevice device, VkDescriptorSetLayout layout);
bool allocateDeferredSet(DeferredPipelines& owner, VkDescriptorSetLayout layout, VkDescriptorSet& result);
bool releaseDeferredSet(DeferredPipelines& owner, VkDescriptorSet set);
nvrhi::IBindingSet* findDeferredSet(const DeferredPipelines& owner, VkDescriptorSet set);
VkResult createLayout(const ScenePassDispatch& vk, VkDevice device, const VkPipelineLayoutCreateInfo& info, VkPipelineLayout* output,
    nvrhi::IBindingLayout* shared = nullptr);
void destroyLayout(const ScenePassDispatch& vk, VkDevice device, VkPipelineLayout layout);
void destroyPipeline(const ScenePassDispatch& vk, VkDevice device, VkPipeline pipeline);
VkResult createDeferred(const ScenePassDispatch& vk, VkDevice device, const VkGraphicsPipelineCreateInfo& info, VkPipeline& output, bool sceneDepthOnly = false);
nvrhi::IGraphicsPipeline* findDeferred(const DeferredPipelines& owner, VkPipeline pipeline);
} // namespace rhi_commands
} // namespace xray::render::vulkan
