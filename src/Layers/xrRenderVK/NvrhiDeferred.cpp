#include "ScenePassDispatch.h"
#include "NvrhiDeferred.h"
#include "NvrhiCommands.h"
#include "xrCommon/xr_vector.h"
#include "xrCommon/xr_unordered_map.h"
#include "xrCommon/xr_allocator.h"
#include "xrCommon/xr_smart_pointers.h"

#if defined(XRAY_HAS_NVRHI_VULKAN)
#    include "NvrhiImports.h"
#    include <algorithm>
#    include <cstring>
#endif

namespace xray::render::vulkan::rhi_commands
{
#if defined(XRAY_HAS_NVRHI_VULKAN)
struct UpdateProcedures
{
    template <class Get>
    void load(Get get)
    {
        createUpdate = reinterpret_cast<PFN_vkCreateDescriptorUpdateTemplate>(get("vkCreateDescriptorUpdateTemplate"));
        destroyUpdate = reinterpret_cast<PFN_vkDestroyDescriptorUpdateTemplate>(get("vkDestroyDescriptorUpdateTemplate"));
        applyUpdate = reinterpret_cast<PFN_vkUpdateDescriptorSetWithTemplate>(get("vkUpdateDescriptorSetWithTemplate"));
    }

    PFN_vkCreateDescriptorUpdateTemplate createUpdate{};
    PFN_vkDestroyDescriptorUpdateTemplate destroyUpdate{};
    PFN_vkUpdateDescriptorSetWithTemplate applyUpdate{};
};

class DeferredPipelines : public UpdateProcedures
{
public:
    explicit DeferredPipelines(nvrhi::IDevice& d) : device(d), imports(std::allocate_shared<Imports>(xr_allocator<Imports>{}, d))
    {
        load(
            [&](pcstr name)
            {
                return imports->context.device.getProcAddr(name);
            });
    }

    struct UpdatePlan
    {
        VkDevice device{};
        PFN_vkDestroyDescriptorUpdateTemplate destroy{};
        VkDescriptorUpdateTemplate handle{};
        xr_vector<VkDescriptorUpdateTemplateEntry> entries;

        ~UpdatePlan()
        {
            if (handle)
                destroy(device, handle, nullptr);
        }
    };

    struct Layout
    {
        nvrhi::BindingLayoutVector bindings;
        xr_vector<VkDescriptorSetLayout> sets;
        xr_vector<VkPushConstantRange> ranges;
    };

    nvrhi::IDevice& device;
    xr_shared_ptr<Imports> imports;
    struct SetLayout;

    struct Slot
    {
        SetLayout* group;
        VkDescriptorSet set;
        nvrhi::BindingSetHandle binding;
        bool active{};
    };

    struct SetLayout
    {
        nvrhi::BindingLayoutHandle handle;
        xr_vector<VkDescriptorSet> allocated;
        xr_vector<Slot*> available;
        xr_vector<xr_unique_ptr<UpdatePlan>> updates;
        size_t users{};
    };

    // References to map elements survive rehash. Only the render thread
    // allocates and recycles slots, after the owning resources are retired.
    xr_unordered_map<VkDescriptorSetLayout, SetLayout> setLayouts;
    xr_unordered_map<VkDescriptorSet, Slot> slots;
    xr_unordered_map<VkPipelineLayout, Layout> layouts;
    xr_unordered_map<VkPipeline, nvrhi::GraphicsPipelineHandle> pipelines;
};

namespace
{
// Shader modules belong to the shader cache. Specializations are per pipeline.
struct Module final : Lifetime,
                      nv::Shader
{
    Module(const xr_shared_ptr<Imports>& imports, const VkPipelineShaderStageCreateInfo& stage) : Lifetime{ imports }, nv::Shader(imports->context)
    {
        shaderModule = stage.module;
        stageFlagBits = vk::ShaderStageFlagBits(stage.stage);
        desc.shaderType = nvrhi::ShaderType(stage.stage);
        desc.entryName = stage.pName;
    }

    ~Module() override
    {
        shaderModule = nullptr;
    }
};

nvrhi::Format formatOf(VkFormat format)
{
    for (int i = 1; i < int(nvrhi::Format::COUNT); ++i)
        if (nv::convertFormat(nvrhi::Format(i)) == format)
            return nvrhi::Format(i);
    return nvrhi::Format::UNKNOWN;
}

nvrhi::BlendOp blendOperation(VkBlendOp op)
{
    using B = nvrhi::BlendOp;
    switch (op)
    {
    case VK_BLEND_OP_SUBTRACT:         return B::Subtract;
    case VK_BLEND_OP_REVERSE_SUBTRACT: return B::ReverseSubtract;
    case VK_BLEND_OP_MIN:              return B::Min;
    case VK_BLEND_OP_MAX:              return B::Max;
    default:                           return B::Add;
    }
}

nvrhi::BlendFactor blendFactor(VkBlendFactor value)
{
    using B = nvrhi::BlendFactor;
    switch (value)
    {
    case VK_BLEND_FACTOR_ONE:                 return B::One;
    case VK_BLEND_FACTOR_SRC_COLOR:           return B::SrcColor;
    case VK_BLEND_FACTOR_DST_COLOR:           return B::DstColor;
    case VK_BLEND_FACTOR_SRC_ALPHA:           return B::SrcAlpha;
    case VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA: return B::InvSrcAlpha;
    default:                                  return B::Zero;
    }
}

bool setInputs(nvrhi::IDevice& device, nvrhi::GraphicsPipelineDesc& desc, const VkPipelineVertexInputStateCreateInfo& inputs)
{
    if (!inputs.vertexAttributeDescriptionCount)
        return true;
    xr_vector<nvrhi::VertexAttributeDesc> attrs(inputs.vertexAttributeDescriptionCount);
    for (uint32_t i = 0; i < attrs.size(); ++i)
    {
        const auto& src = inputs.pVertexAttributeDescriptions[i];
        auto& dst = attrs[i];
        dst.format = formatOf(src.format);
        if (dst.format == nvrhi::Format::UNKNOWN)
            return false;
        dst.bufferIndex = src.binding;
        dst.offset = src.offset;
        for (uint32_t j = 0; j < inputs.vertexBindingDescriptionCount; ++j)
        {
            const auto& binding = inputs.pVertexBindingDescriptions[j];
            if (binding.binding != src.binding)
                continue;
            dst.elementStride = binding.stride;
            dst.isInstanced = binding.inputRate == VK_VERTEX_INPUT_RATE_INSTANCE;
            break;
        }
    }
    desc.inputLayout = device.createInputLayout(attrs.data(), uint32_t(attrs.size()), desc.VS);
    if (!desc.inputLayout)
        return false;
    // SPIR-V locations can have gaps when a shader variant drops an attribute.
    auto& native = static_cast<nv::InputLayout*>(desc.inputLayout.Get())->attributeDesc;
    for (uint32_t i = 0; i < attrs.size(); ++i)
        native[i].location = inputs.pVertexAttributeDescriptions[i].location;
    return true;
}

void setRenderState(nvrhi::RenderState& state, const VkGraphicsPipelineCreateInfo& info)
{
    auto& raster = state.rasterState;
    const auto& rasterization = *info.pRasterizationState;
    raster.cullMode = rasterization.cullMode == VK_CULL_MODE_BACK_BIT ? nvrhi::RasterCullMode::Back :
        rasterization.cullMode == VK_CULL_MODE_FRONT_BIT ? nvrhi::RasterCullMode::Front : nvrhi::RasterCullMode::None;
    raster.frontCounterClockwise = rasterization.frontFace == VK_FRONT_FACE_COUNTER_CLOCKWISE;
    raster.depthClipEnable = true;
    raster.depthBias = info.pRasterizationState->depthBiasEnable ? 1 : 0;
    raster.slopeScaledDepthBias = info.pRasterizationState->depthBiasSlopeFactor;
    auto& depth = state.depthStencilState;
    const auto& src = *info.pDepthStencilState;
    depth.depthTestEnable = src.depthTestEnable != 0;
    depth.depthWriteEnable = src.depthWriteEnable != 0;
    using C = nvrhi::ComparisonFunc;
    depth.depthFunc = src.depthCompareOp == VK_COMPARE_OP_EQUAL ? C::Equal : src.depthCompareOp == VK_COMPARE_OP_LESS ? C::Less : C::LessOrEqual;
    for (uint32_t i = 0; i < info.pColorBlendState->attachmentCount; ++i)
    {
        const auto& a = info.pColorBlendState->pAttachments[i];
        auto& b = state.blendState.targets[i];
        b.blendEnable = a.blendEnable != 0;
        b.blendOp = blendOperation(a.colorBlendOp);
        b.blendOpAlpha = blendOperation(a.alphaBlendOp);
        b.colorWriteMask = nvrhi::ColorMask(a.colorWriteMask);
        b.srcBlend = blendFactor(a.srcColorBlendFactor);
        b.destBlend = blendFactor(a.dstColorBlendFactor);
        b.srcBlendAlpha = blendFactor(a.srcAlphaBlendFactor);
        b.destBlendAlpha = blendFactor(a.dstAlphaBlendFactor);
    }
}
} // namespace
#endif

xr_shared_ptr<DeferredPipelines> makeDeferredPipelines(nvrhi::IDevice& device)
{
#if defined(XRAY_HAS_NVRHI_VULKAN)
    return std::allocate_shared<DeferredPipelines>(xr_allocator<DeferredPipelines>{}, device);
#else
    return {};
#endif
}

nvrhi::IDevice* deferredDevice(const ScenePassDispatch& vk)
{
#if defined(XRAY_HAS_NVRHI_VULKAN)
    if (vk.deferred_pipelines)
        return &vk.deferred_pipelines->device;
#endif
    return nullptr;
}

// Pipelines and pooled descriptor sets share one layout per Vulkan handle.
VkResult createSetLayout(const ScenePassDispatch& vk, VkDevice device, const VkDescriptorSetLayoutCreateInfo& info, VkDescriptorSetLayout* output)
{
#if defined(XRAY_HAS_NVRHI_VULKAN)
    if (vk.deferred_pipelines && info.bindingCount && !info.pNext && !info.flags)
    {
        auto& owner = *vk.deferred_pipelines;
        auto layout = createShaderLayout(owner.device, owner.imports, info, 0, true);
        if (!layout)
            return VK_ERROR_INITIALIZATION_FAILED;
        *output = VkDescriptorSetLayout(layout->getNativeObject(nvrhi::ObjectTypes::VK_DescriptorSetLayout).integer);
        if (!*output)
            return VK_ERROR_INITIALIZATION_FAILED;
        auto& group = owner.setLayouts[*output];
        if (!group.users++)
            group.handle = std::move(layout);
        return VK_SUCCESS;
    }
#endif
    return vk.create_descriptor_set_layout(device, &info, nullptr, output);
}

void destroySetLayout(const ScenePassDispatch& vk, VkDevice device, VkDescriptorSetLayout layout)
{
#if defined(XRAY_HAS_NVRHI_VULKAN)
    if (vk.deferred_pipelines)
    {
        auto& owner = *vk.deferred_pipelines;
        const auto found = owner.setLayouts.find(layout);
        if (found != owner.setLayouts.end())
        {
            if (--found->second.users == 0)
            {
                for (auto set : found->second.allocated)
                    owner.slots.erase(set);
                owner.setLayouts.erase(found);
            }
            return;
        }
    }
#endif
    vk.destroy_descriptor_set_layout(device, layout, nullptr);
}

bool allocateDeferredSet(DeferredPipelines& owner, VkDescriptorSetLayout layout, VkDescriptorSet& result)
{
    result = VK_NULL_HANDLE;
#if defined(XRAY_HAS_NVRHI_VULKAN)
    const auto found = owner.setLayouts.find(layout);
    if (found == owner.setLayouts.end())
        return false;
    auto& group = found->second;
    auto& available = group.available;
    // A submitted graphics list retains its bindings until retirement.
    // Releasing a material only makes its slot a candidate for reuse.
    for (size_t i = available.size(); i; --i)
    {
        auto* slot = available[i - 1];
        if (slot->binding->GetRefCount() != 1)
            continue;
        available[i - 1] = available.back();
        available.pop_back();
        slot->active = true;
        result = slot->set;
        return true;
    }
    // Sparse shader variants often need only a single set. Grow with demand,
    // reducing the batch if a mobile driver cannot allocate the full page.
    size_t count = std::clamp<size_t>(group.allocated.size(), 1, 256);
    xr_vector<VkDescriptorSet> sets(count);
    xr_vector<nvrhi::BindingSetHandle> bindings;
    while (!allocateBindingPage(owner.imports, group.handle.Get(), sets, bindings, true))
    {
        count /= 2;
        if (!count)
            return false;
        sets.resize(count);
    }
    group.allocated.insert(group.allocated.end(), sets.begin(), sets.end());
    for (size_t i = 0; i < count; ++i)
    {
        const auto it = owner.slots.emplace(sets[i], DeferredPipelines::Slot{ &group, sets[i], std::move(bindings[i]), i == 0 }).first;
        if (i)
            available.push_back(&it->second);
    }
    result = sets.front();
    return true;
#else
    return false;
#endif
}

bool releaseDeferredSet(DeferredPipelines& owner, VkDescriptorSet set)
{
#if defined(XRAY_HAS_NVRHI_VULKAN)
    const auto found = owner.slots.find(set);
    if (found == owner.slots.end() || !found->second.active)
        return false;
    auto& slot = found->second;
    slot.active = false;
    slot.group->available.push_back(&slot);
    return true;
#else
    return false;
#endif
}

nvrhi::IBindingSet* findDeferredSet(const DeferredPipelines& owner, VkDescriptorSet set)
{
#if defined(XRAY_HAS_NVRHI_VULKAN)
    const auto found = owner.slots.find(set);
    if (found != owner.slots.end() && found->second.active)
        return found->second.binding.Get();
#endif
    return nullptr;
}

// A frame page owns its layout and bindings directly, outside the recyclable
// material pool. Keep partial update templates with that page.
class FrameUpdates
{
public:
#if defined(XRAY_HAS_NVRHI_VULKAN)
    UpdateProcedures procedures;
    DeferredPipelines::SetLayout group;
#endif
};

BindingDispatch::BindingDispatch(const ScenePassDispatch& api)
    : update_descriptor_sets(api.update_descriptor_sets), deferred_pipelines(api.deferred_pipelines.get())
{}

xr_shared_ptr<FrameUpdates> makeFrameUpdates(nvrhi::IBindingLayout* layout, VkDevice device, PFN_vkGetDeviceProcAddr get)
{
#if defined(XRAY_HAS_NVRHI_VULKAN)
    if (layout)
    {
        auto result = std::allocate_shared<FrameUpdates>(xr_allocator<FrameUpdates>{});
        result->group.handle = layout;
        if (get)
            result->procedures.load(
                [&](pcstr name)
                {
                    return get(device, name);
                });
        return result;
    }
#endif
    return {};
}

namespace
{
// The number of distinct partial updates is fixed by the pass (e.g. sun,
// rain and indirect illumination share a G-buffer layout). Compile each
// pattern once per layout and reuse it across pages and recycled slots.
template <class Entry>
void updateBindings(BindingDispatch api, VkDevice device, VkDescriptorSet set, const void* data, size_t size, Entry entry, FrameUpdates* page = nullptr,
    nvrhi::IBindingSet* binding = nullptr)
{
#if defined(XRAY_HAS_NVRHI_VULKAN)
    if (api.deferred_pipelines || page)
    {
        const UpdateProcedures& owner = api.deferred_pipelines ? static_cast<const UpdateProcedures&>(*api.deferred_pipelines) : page->procedures;
        auto* layout = page ? &page->group : nullptr;
        if (!page)
        {
            const auto& slots = api.deferred_pipelines->slots;
            const auto found = slots.find(set);
            if (found != slots.end() && found->second.active)
            {
                layout = found->second.group;
                binding = found->second.binding.Get();
            }
        }
        if (layout && binding && owner.createUpdate && owner.destroyUpdate && owner.applyUpdate)
        {
            auto& group = *layout;
            auto& plans = group.updates;
            const auto matches = [&](const auto& plan)
            {
                size_t used = 0;
                for (size_t i = 0; i < size; ++i)
                {
                    const auto e = entry(i);
                    if (!e.descriptorCount)
                        continue;
                    if (used == plan->entries.size())
                        return false;
                    const auto& cached = plan->entries[used++];
                    if (cached.dstBinding != e.dstBinding ||
                        cached.descriptorCount != e.descriptorCount ||
                        cached.descriptorType != e.descriptorType ||
                        cached.offset != e.offset ||
                        cached.stride != e.stride)
                        return false;
                }
                return used == plan->entries.size();
            };
            auto it = std::find_if(plans.begin(), plans.end(), matches);
            if (it == plans.end())
            {
                auto plan = xr_make_unique<DeferredPipelines::UpdatePlan>();
                plan->entries.reserve(size);
                for (size_t i = 0; i < size; ++i)
                {
                    const auto e = entry(i);
                    if (e.descriptorCount)
                        plan->entries.push_back(e);
                }
                if (plan->entries.empty())
                    return;
                VkDescriptorUpdateTemplateCreateInfo info{};
                info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_UPDATE_TEMPLATE_CREATE_INFO;
                info.descriptorUpdateEntryCount = uint32_t(plan->entries.size());
                info.pDescriptorUpdateEntries = plan->entries.data();
                info.templateType = VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_DESCRIPTOR_SET;
                info.descriptorSetLayout = static_cast<nv::BindingLayout*>(group.handle.Get())->descriptorSetLayout;
                VkDescriptorUpdateTemplate handle{};
                if (owner.createUpdate(device, &info, nullptr, &handle) == VK_SUCCESS)
                {
                    plan->device = device;
                    plan->destroy = owner.destroyUpdate;
                    plan->handle = handle;
                }
                // Cache unsupported patterns too, to avoid retrying per draw.
                plans.push_back(std::move(plan));
                it = plans.end() - 1;
            }
            if ((*it)->handle)
            {
                const auto native = static_cast<nv::BindingSet*>(binding)->descriptorSet;
                return owner.applyUpdate(device, native, (*it)->handle, data);
            }
        }
    }
#endif
    // Native devices and drivers without update templates.
    VkWriteDescriptorSet writes[64];
    VkWriteDescriptorSetAccelerationStructureKHR acceleration{};
    bool hasAcceleration = false;
    uint32_t used = 0;
    for (size_t i = 0; i < size; ++i)
    {
        const auto e = entry(i);
        if (!e.descriptorCount)
            continue;
        // A template reads a raw acceleration handle. Native updates need
        // a pNext chain which must remain live until the call returns.
        if (e.descriptorType == VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR && hasAcceleration)
        {
            api.update_descriptor_sets(device, used, writes, 0, nullptr);
            used = 0;
        }
        auto& write = writes[used++];
        write = {};
        write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        write.dstSet = set;
        write.dstBinding = e.dstBinding;
        write.descriptorCount = e.descriptorCount;
        write.descriptorType = e.descriptorType;
        const auto* value = static_cast<const unsigned char*>(data) + e.offset;
        if (e.descriptorType == VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR)
        {
            acceleration.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR;
            acceleration.accelerationStructureCount = e.descriptorCount;
            acceleration.pAccelerationStructures = reinterpret_cast<const VkAccelerationStructureKHR*>(value);
            write.pNext = &acceleration;
            hasAcceleration = true;
        }
        else if (e.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ||
            e.descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
            e.descriptorType == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
            e.descriptorType == VK_DESCRIPTOR_TYPE_SAMPLER)
            write.pImageInfo = reinterpret_cast<const VkDescriptorImageInfo*>(value);
        else
            write.pBufferInfo = reinterpret_cast<const VkDescriptorBufferInfo*>(value);
        if (used == std::size(writes))
        {
            hasAcceleration = false;
            api.update_descriptor_sets(device, used, writes, 0, nullptr);
            used = 0;
        }
    }
    if (used)
        api.update_descriptor_sets(device, used, writes, 0, nullptr);
}
} // namespace

void writeFrameImages(const ScenePassDispatch& api, VkDevice device, FrameUpdates* page, nvrhi::IBindingSet* binding, VkDescriptorSet set, uint32_t first,
    std::initializer_list<VkDescriptorImageInfo> images, const VkDescriptorSetLayoutBinding* bindings)
{
    updateBindings(
        api, device, set, images.begin(), images.size(),
        [&](size_t i)
        {
            const auto& item = bindings[first + i];
            return VkDescriptorUpdateTemplateEntry{ item.binding, 0, 1, item.descriptorType, i * sizeof(VkDescriptorImageInfo), 0 };
        },
        page, binding);
}

void writeDeferred(BindingDispatch api, VkDevice device, VkDescriptorSet set, std::initializer_list<DeferredValue> values, FrameUpdates* page,
    nvrhi::IBindingSet* binding)
{
    updateBindings(
        api, device, set, values.begin(), values.size(),
        [&](size_t i)
        {
            const auto& v = values.begin()[i];
            return VkDescriptorUpdateTemplateEntry{ v.binding, 0, 1, v.type, i * sizeof(DeferredValue) + offsetof(DeferredValue, image), 0 };
        },
        page, binding);
}

void writeDeferredImages(const ScenePassDispatch& api, VkDevice device, VkDescriptorSet set, uint32_t first, uint32_t size, const VkDescriptorImageInfo* images,
    const uint32_t* counts)
{
    updateBindings(api, device, set, images, size,
        [&](size_t i)
        {
            return VkDescriptorUpdateTemplateEntry{ first + uint32_t(i), 0, counts ? counts[i] : 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                i * sizeof(*images), sizeof(*images) };
        });
}

VkResult createLayout(const ScenePassDispatch& vk, VkDevice device, const VkPipelineLayoutCreateInfo& info, VkPipelineLayout* output,
    nvrhi::IBindingLayout* shared)
{
    const auto result = vk.create_pipeline_layout(device, &info, nullptr, output);
#if defined(XRAY_HAS_NVRHI_VULKAN)
    if (result == VK_SUCCESS && vk.deferred_pipelines)
    {
        auto& layout = vk.deferred_pipelines->layouts[*output];
        for (uint32_t i = 0; i < info.setLayoutCount; ++i)
        {
            layout.sets.push_back(info.pSetLayouts[i]);
            const auto& owned = vk.deferred_pipelines->setLayouts;
            const auto found = owned.find(info.pSetLayouts[i]);
            if (shared && shared->getNativeObject(nvrhi::ObjectTypes::VK_DescriptorSetLayout).integer == uint64_t(info.pSetLayouts[i]))
                layout.bindings.push_back(shared);
            else if (found != owned.end())
                layout.bindings.push_back(found->second.handle);
            else
                layout.bindings.push_back(importLayout(vk.deferred_pipelines->device, info.pSetLayouts[i], 0));
        }
        if (info.pushConstantRangeCount)
            layout.ranges.assign(info.pPushConstantRanges, info.pPushConstantRanges + info.pushConstantRangeCount);
    }
#endif
    return result;
}

void destroyLayout(const ScenePassDispatch& vk, VkDevice device, VkPipelineLayout layout)
{
#if defined(XRAY_HAS_NVRHI_VULKAN)
    if (vk.deferred_pipelines)
        vk.deferred_pipelines->layouts.erase(layout);
#endif
    vk.destroy_pipeline_layout(device, layout, nullptr);
}

void destroyPipeline(const ScenePassDispatch& vk, VkDevice device, VkPipeline pipeline)
{
#if defined(XRAY_HAS_NVRHI_VULKAN)
    if (vk.deferred_pipelines && vk.deferred_pipelines->pipelines.erase(pipeline))
        return;
#endif
    vk.destroy_pipeline(device, pipeline, nullptr);
}

nvrhi::IGraphicsPipeline* findDeferred(const DeferredPipelines& owner, VkPipeline pipeline)
{
#if defined(XRAY_HAS_NVRHI_VULKAN)
    const auto it = owner.pipelines.find(pipeline);
    if (it != owner.pipelines.end())
        return it->second.Get();
#endif
    return nullptr;
}

VkResult createDeferred(const ScenePassDispatch& vk, VkDevice device, const VkGraphicsPipelineCreateInfo& info, VkPipeline& output, bool sceneDepthOnly)
{
#if defined(XRAY_HAS_NVRHI_VULKAN)
    if (vk.deferred_pipelines && vk.deferred_pipelines->layouts.count(info.layout))
    {
        auto& owner = *vk.deferred_pipelines;
        const auto& layout = owner.layouts.at(info.layout);
        nvrhi::GraphicsPipelineDesc desc;
        desc.bindingLayouts = layout.bindings;
        for (uint32_t i = 0; i < info.stageCount; ++i)
        {
            const auto& stage = info.pStages[i];
            auto* module = new Module(owner.imports, stage);
            auto shader = nvrhi::ShaderHandle::Create(module);
            if (const auto* spec = stage.pSpecializationInfo)
            {
                for (uint32_t j = 0; j < spec->mapEntryCount; ++j)
                {
                    const auto& entry = spec->pMapEntries[j];
                    uint32_t word;
                    if (entry.size != sizeof(word) || entry.offset + entry.size > spec->dataSize)
                        return VK_ERROR_INITIALIZATION_FAILED;
                    std::memcpy(&word, static_cast<pcstr>(spec->pData) + entry.offset, sizeof(word));
                    module->specializationConstants.push_back(nvrhi::ShaderSpecialization::UInt32(entry.constantID, word));
                }
            }
            switch (stage.stage)
            {
            case VK_SHADER_STAGE_VERTEX_BIT:                  desc.VS = shader; break;
            case VK_SHADER_STAGE_FRAGMENT_BIT:                desc.PS = shader; break;
            case VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT:    desc.HS = shader; break;
            case VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT: desc.DS = shader; break;
            case VK_SHADER_STAGE_GEOMETRY_BIT:                desc.GS = shader; break;
            default:                                          return VK_ERROR_FEATURE_NOT_PRESENT;
            }
        }
        if (info.pTessellationState)
        {
            desc.primType = nvrhi::PrimitiveType::PatchList;
            desc.patchControlPoints = info.pTessellationState->patchControlPoints;
        }
        if (!setInputs(owner.device, desc, *info.pVertexInputState))
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
        setRenderState(desc.renderState, info);
        nvrhi::FramebufferInfo fb;
        fb.sampleCount = info.pMultisampleState->rasterizationSamples;
        const auto colors = info.pColorBlendState->attachmentCount;
        for (uint32_t i = 0; i < colors; ++i)
            fb.colorFormats.push_back(colors == 3 ? nvrhi::Format::RGBA8_UNORM : formatOf(vk.scene_color));
        fb.depthFormat = formatOf(colors || sceneDepthOnly  ? vk.scene_depth :
                info.renderPass == vk.auxiliary_shadow_pass ? vk.auxiliary_shadow_depth :
                                                              vk.shadow_depth);
        VkPipelineLayoutCreateInfo ranges{};
        ranges.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        ranges.setLayoutCount = uint32_t(layout.sets.size());
        ranges.pSetLayouts = layout.sets.data();
        ranges.pushConstantRangeCount = uint32_t(layout.ranges.size());
        ranges.pPushConstantRanges = layout.ranges.data();
        nv::SubpassInfo pass{ info.renderPass, info.subpass, info.pRasterizationState->depthBiasConstantFactor, vk.pipeline_cache,
            layout.ranges.empty() ? nullptr : &ranges };
        auto pso = nv::createSubpassPipeline(owner.device, pass, desc, fb);
        if (!pso)
            return VK_ERROR_INITIALIZATION_FAILED;
        const auto object = pso->getNativeObject(nvrhi::ObjectTypes::VK_Pipeline);
        std::memcpy(&output, &object.integer, sizeof(output));
        owner.pipelines.emplace(output, std::move(pso));
        return VK_SUCCESS;
    }
#endif
    // External layouts, including the visibility prepass, have their own lifetime.
    return vk.create_graphics_pipelines(device, vk.pipeline_cache, 1, &info, nullptr, &output);
}
} // namespace xray::render::vulkan::rhi_commands
