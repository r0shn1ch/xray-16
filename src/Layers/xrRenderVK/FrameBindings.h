#pragma once
#include "NvrhiCommands.h"
#include "NvrhiDeferred.h"
#include "ScenePassDispatch.h"
#include "xrCommon/xr_vector.h"
#include "xrCommon/xr_smart_pointers.h"
#include <algorithm>

namespace xray::render::vulkan
{
// A slot has one native handle for descriptor writes and optionally an
// NVRHI owner passed directly to the command list. The frame graph waits
// for the slot fence before changing any descriptors.
struct FrameBinding
{
    VkDescriptorSet set;
    nvrhi::IBindingSet* owner;
};

class FrameBindings
{
public:
    FrameBindings() = default;

    ~FrameBindings()
    {
        clear();
    }

    FrameBindings(const FrameBindings&) = delete;
    FrameBindings& operator=(const FrameBindings&) = delete;

    bool initialize(nvrhi::IDevice* rhi, VkDevice device, PFN_vkGetDeviceProcAddr get, const VkDescriptorSetLayoutCreateInfo& info, uint32_t count,
        uint32_t pushBytes, const ScenePassDispatch* api = nullptr)
    {
        clear();
        if (!device || (!get && !api) || !count || !info.bindingCount || !info.pBindings)
            return false;
        device_ = device;
        get_ = get;
        slots_.resize(count);
        if (rhi)
        {
            layout_ = rhi_commands::createFrameBindings(*rhi, info, pushBytes, slots_, handles_);
            if (layout_)
                return true;
            clear();
            return false;
        }

        const auto create =
            api ? api->create_descriptor_set_layout : reinterpret_cast<PFN_vkCreateDescriptorSetLayout>(get(device, "vkCreateDescriptorSetLayout"));
        const auto createPool = api ? api->create_descriptor_pool : reinterpret_cast<PFN_vkCreateDescriptorPool>(get(device, "vkCreateDescriptorPool"));
        const auto allocate = api ? api->allocate_descriptor_sets : reinterpret_cast<PFN_vkAllocateDescriptorSets>(get(device, "vkAllocateDescriptorSets"));
        destroyLayout_ =
            api ? api->destroy_descriptor_set_layout : reinterpret_cast<PFN_vkDestroyDescriptorSetLayout>(get(device, "vkDestroyDescriptorSetLayout"));
        destroyPool_ = api ? api->destroy_descriptor_pool : reinterpret_cast<PFN_vkDestroyDescriptorPool>(get(device, "vkDestroyDescriptorPool"));
        const auto fail = [&]()
        {
            clear();
            return false;
        };
        if (!create || !createPool || !allocate || !destroyLayout_ || !destroyPool_)
            return fail();

        xr_vector<VkDescriptorPoolSize> sizes;
        for (uint32_t i = 0; i < info.bindingCount; ++i)
        {
            const auto& binding = info.pBindings[i];
            auto it = std::find_if(sizes.begin(), sizes.end(),
                [&](const VkDescriptorPoolSize& item)
                {
                    return item.type == binding.descriptorType;
                });
            if (it == sizes.end())
            {
                sizes.push_back({ binding.descriptorType, 0 });
                it = sizes.end() - 1;
            }
            if (binding.descriptorCount > (UINT32_MAX - it->descriptorCount) / count)
                return fail();
            it->descriptorCount += count * binding.descriptorCount;
        }
        VkDescriptorSetLayout layout{};
        if (create(device, &info, nullptr, &layout) != VK_SUCCESS)
            return fail();
        native_ = layout;
        VkDescriptorPoolCreateInfo poolInfo{};
        poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        poolInfo.maxSets = count;
        poolInfo.poolSizeCount = uint32_t(sizes.size());
        poolInfo.pPoolSizes = sizes.data();
        VkDescriptorPool pool{};
        if (createPool(device, &poolInfo, nullptr, &pool) != VK_SUCCESS)
            return fail();
        pool_ = pool;
        xr_vector<VkDescriptorSetLayout> layouts(count, native_);
        VkDescriptorSetAllocateInfo alloc{};
        alloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        alloc.descriptorPool = pool_;
        alloc.descriptorSetCount = count;
        alloc.pSetLayouts = layouts.data();
        if (allocate(device, &alloc, slots_.data()) != VK_SUCCESS)
            return fail();
        return true;
    }

    VkDescriptorSetLayout nativeLayout() const
    {
        return native_;
    }

    nvrhi::IBindingLayout* ownedLayout() const
    {
        return layout_.Get();
    }

    VkDescriptorSetLayout pipelineLayoutBinding() const
    {
        return layout_ ? VkDescriptorSetLayout(layout_->getNativeObject(nvrhi::ObjectTypes::VK_DescriptorSetLayout).integer) : native_;
    }

    size_t size() const
    {
        return slots_.size();
    }

    VkDescriptorSet operator[](size_t i) const
    {
        return slots_[i];
    }

    FrameBinding binding(size_t i) const
    {
        return { slots_[i], handles_.empty() ? nullptr : handles_[i].Get() };
    }

    // The render thread updates a retired slot before recording its consumers.
    void write(rhi_commands::BindingDispatch api, size_t index, std::initializer_list<rhi_commands::DeferredValue> values) const
    {
        const auto slot = binding(index);
        rhi_commands::writeDeferred(api, device_, slot.set, values, updates(), slot.owner);
    }

    void writeImages(const ScenePassDispatch& api, FrameBinding slot, uint32_t first, std::initializer_list<VkDescriptorImageInfo> images,
        const VkDescriptorSetLayoutBinding* bindings)
    {
        rhi_commands::writeFrameImages(api, device_, updates(), slot.owner, slot.set, first, images, bindings);
    }

    void clear()
    {
        updates_.reset();
        slots_.clear();
        handles_.clear();
        layout_ = nullptr;
        if (pool_)
            destroyPool_(device_, pool_, nullptr);
        if (native_)
            destroyLayout_(device_, native_, nullptr);
        native_ = VK_NULL_HANDLE;
        pool_ = VK_NULL_HANDLE;
        device_ = VK_NULL_HANDLE;
    }

private:
    rhi_commands::FrameUpdates* updates() const
    {
        if (layout_ && !updates_)
            updates_ = rhi_commands::makeFrameUpdates(layout_.Get(), device_, get_);
        return updates_.get();
    }

    xr_vector<VkDescriptorSet> slots_;
    xr_vector<nvrhi::BindingSetHandle> handles_;
    nvrhi::BindingLayoutHandle layout_;
    mutable xr_shared_ptr<rhi_commands::FrameUpdates> updates_;
    PFN_vkGetDeviceProcAddr get_{};
    VkDevice device_{};
    VkDescriptorSetLayout native_{};
    VkDescriptorPool pool_{};
    PFN_vkDestroyDescriptorSetLayout destroyLayout_{};
    PFN_vkDestroyDescriptorPool destroyPool_{};
};

// Full-set writes for passes that stream a new buffer slice or image per draw.
// Bindings within each resource category follow the layout declaration order.
class StreamingBindings final : public FrameBindings
{
public:
    bool initialize(nvrhi::IDevice* rhi, VkDevice device, PFN_vkGetDeviceProcAddr get, const VkDescriptorSetLayoutCreateInfo& info, uint32_t count,
        uint32_t pushBytes)
    {
        clear();
        if (!FrameBindings::initialize(rhi, device, get, info, count, pushBytes))
            return false;
        if (writer_.initialize(device, get, ownedLayout(), info))
            return true;
        clear();
        return false;
    }

    void clear()
    {
        writer_.clear();
        FrameBindings::clear();
    }

    bool compiled() const
    {
        return writer_.compiled();
    }

    FrameBinding update(size_t slot, const VkDescriptorBufferInfo* buffers, size_t bufferCount, const VkDescriptorImageInfo* images, size_t imageCount,
        VkBufferView texels) const
    {
        const auto target = binding(slot);
        writer_.update(target.owner, target.set, buffers, bufferCount, images, imageCount, texels);
        return target;
    }

    template <size_t N>
    FrameBinding update(size_t slot, const VkDescriptorBufferInfo (&buffers)[N], const VkDescriptorImageInfo* image = nullptr) const
    {
        static_assert(N <= rhi_commands::StorageWriter::Capacity);
        return update(slot, buffers, N, image, image ? 1 : 0, VK_NULL_HANDLE);
    }

private:
    rhi_commands::StorageWriter writer_;
};
} // namespace xray::render::vulkan
