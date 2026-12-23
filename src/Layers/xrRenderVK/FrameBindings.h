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
        m_device = device;
        m_get = get;
        m_slots.resize(count);
        if (rhi)
        {
            m_layout = rhi_commands::createFrameBindings(*rhi, info, pushBytes, m_slots, m_handles);
            if (m_layout)
                return true;
            clear();
            return false;
        }

        const auto create =
            api ? api->create_descriptor_set_layout : reinterpret_cast<PFN_vkCreateDescriptorSetLayout>(get(device, "vkCreateDescriptorSetLayout"));
        const auto createPool = api ? api->create_descriptor_pool : reinterpret_cast<PFN_vkCreateDescriptorPool>(get(device, "vkCreateDescriptorPool"));
        const auto allocate = api ? api->allocate_descriptor_sets : reinterpret_cast<PFN_vkAllocateDescriptorSets>(get(device, "vkAllocateDescriptorSets"));
        m_destroy_layout =
            api ? api->destroy_descriptor_set_layout : reinterpret_cast<PFN_vkDestroyDescriptorSetLayout>(get(device, "vkDestroyDescriptorSetLayout"));
        m_destroy_pool = api ? api->destroy_descriptor_pool : reinterpret_cast<PFN_vkDestroyDescriptorPool>(get(device, "vkDestroyDescriptorPool"));
        const auto fail = [&]()
        {
            clear();
            return false;
        };
        if (!create || !createPool || !allocate || !m_destroy_layout || !m_destroy_pool)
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
        m_native = layout;
        VkDescriptorPoolCreateInfo poolInfo{};
        poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        poolInfo.maxSets = count;
        poolInfo.poolSizeCount = uint32_t(sizes.size());
        poolInfo.pPoolSizes = sizes.data();
        VkDescriptorPool pool{};
        if (createPool(device, &poolInfo, nullptr, &pool) != VK_SUCCESS)
            return fail();
        m_pool = pool;
        xr_vector<VkDescriptorSetLayout> layouts(count, m_native);
        VkDescriptorSetAllocateInfo alloc{};
        alloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        alloc.descriptorPool = m_pool;
        alloc.descriptorSetCount = count;
        alloc.pSetLayouts = layouts.data();
        if (allocate(device, &alloc, m_slots.data()) != VK_SUCCESS)
            return fail();
        return true;
    }

    VkDescriptorSetLayout nativeLayout() const
    {
        return m_native;
    }

    nvrhi::IBindingLayout* ownedLayout() const
    {
        return m_layout.Get();
    }

    VkDescriptorSetLayout pipelineLayoutBinding() const
    {
        return m_layout ? VkDescriptorSetLayout(m_layout->getNativeObject(nvrhi::ObjectTypes::VK_DescriptorSetLayout).integer) : m_native;
    }

    size_t size() const
    {
        return m_slots.size();
    }

    VkDescriptorSet operator[](size_t i) const
    {
        return m_slots[i];
    }

    FrameBinding binding(size_t i) const
    {
        return { m_slots[i], m_handles.empty() ? nullptr : m_handles[i].Get() };
    }

    // The render thread updates a retired slot before recording its consumers.
    void write(rhi_commands::BindingDispatch api, size_t index, std::initializer_list<rhi_commands::DeferredValue> values) const
    {
        const auto slot = binding(index);
        rhi_commands::writeDeferred(api, m_device, slot.set, values, updates(), slot.owner);
    }

    void writeImages(const ScenePassDispatch& api, FrameBinding slot, uint32_t first, std::initializer_list<VkDescriptorImageInfo> images,
        const VkDescriptorSetLayoutBinding* bindings)
    {
        rhi_commands::writeFrameImages(api, m_device, updates(), slot.owner, slot.set, first, images, bindings);
    }

    void clear()
    {
        m_updates.reset();
        m_slots.clear();
        m_handles.clear();
        m_layout = nullptr;
        if (m_pool)
            m_destroy_pool(m_device, m_pool, nullptr);
        if (m_native)
            m_destroy_layout(m_device, m_native, nullptr);
        m_native = VK_NULL_HANDLE;
        m_pool = VK_NULL_HANDLE;
        m_device = VK_NULL_HANDLE;
    }

private:
    rhi_commands::FrameUpdates* updates() const
    {
        if (m_layout && !m_updates)
            m_updates = rhi_commands::makeFrameUpdates(m_layout.Get(), m_device, m_get);
        return m_updates.get();
    }

    xr_vector<VkDescriptorSet> m_slots;
    xr_vector<nvrhi::BindingSetHandle> m_handles;
    nvrhi::BindingLayoutHandle m_layout;
    mutable xr_shared_ptr<rhi_commands::FrameUpdates> m_updates;
    PFN_vkGetDeviceProcAddr m_get{};
    VkDevice m_device{};
    VkDescriptorSetLayout m_native{};
    VkDescriptorPool m_pool{};
    PFN_vkDestroyDescriptorSetLayout m_destroy_layout{};
    PFN_vkDestroyDescriptorPool m_destroy_pool{};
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
        if (m_writer.initialize(device, get, ownedLayout(), info))
            return true;
        clear();
        return false;
    }

    void clear()
    {
        m_writer.clear();
        FrameBindings::clear();
    }

    bool compiled() const
    {
        return m_writer.compiled();
    }

    FrameBinding update(size_t slot, const VkDescriptorBufferInfo* buffers, size_t bufferCount, const VkDescriptorImageInfo* images, size_t imageCount,
        VkBufferView texels) const
    {
        const auto target = binding(slot);
        m_writer.update(target.owner, target.set, buffers, bufferCount, images, imageCount, texels);
        return target;
    }

    template <size_t N>
    FrameBinding update(size_t slot, const VkDescriptorBufferInfo (&buffers)[N], const VkDescriptorImageInfo* image = nullptr) const
    {
        static_assert(N <= rhi_commands::StorageWriter::CAPACITY);
        return update(slot, buffers, N, image, image ? 1 : 0, VK_NULL_HANDLE);
    }

private:
    rhi_commands::StorageWriter m_writer;
};
} // namespace xray::render::vulkan
