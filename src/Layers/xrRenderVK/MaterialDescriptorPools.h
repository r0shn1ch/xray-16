#pragma once

#include "ScenePass.h"
#include "xrCommon/xr_vector.h"
#include "xrCommon/xr_unordered_map.h"

namespace xray::render::vulkan
{
// Each pool contains only combined image samplers, with the same descriptor
// count per set. Vulkan guarantees that frees in such a pool do not fragment
// subsequent allocations of that size. Allocate pages on first material use.
class MaterialDescriptorPools
{
    struct Page
    {
        VkDescriptorPool pool{};
        uint32_t descriptors{}, capacity{}, used{};
    };

    xr_vector<Page> pages_;
    xr_unordered_map<VkDescriptorSet, size_t> owners_;

public:
    VkResult allocate(VkDevice device, const ScenePassDispatch& vk, VkDescriptorSetLayout layout, uint32_t descriptors, VkDescriptorSet& result)
    {
        result = VK_NULL_HANDLE;
        if (!descriptors || descriptors > UINT32_MAX / 256u)
            return VK_ERROR_INITIALIZATION_FAILED;
        size_t index = 0;
        while (index < pages_.size() && (pages_[index].descriptors != descriptors || pages_[index].used == pages_[index].capacity))
            ++index;
        const bool new_page = index == pages_.size();
        if (new_page)
        {
            // Small shader-specific groups start small. Further pages grow
            // independently, without a cap on the number of loaded materials.
            uint32_t capacity = 64;
            for (const auto& page : pages_)
                if (page.descriptors == descriptors)
                    capacity = 256;
            VkDescriptorPoolSize size{ VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, capacity * descriptors };
            VkDescriptorPoolCreateInfo pool{ VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
            pool.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
            pool.maxSets = capacity;
            pool.poolSizeCount = 1;
            pool.pPoolSizes = &size;
            VkDescriptorPool handle{};
            const auto created = vk.create_descriptor_pool(device, &pool, nullptr, &handle);
            if (created != VK_SUCCESS)
                return created;
            pages_.push_back({ handle, descriptors, capacity, 0 });
        }
        auto& page = pages_[index];
        VkDescriptorSetAllocateInfo info{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
        info.descriptorPool = page.pool;
        info.descriptorSetCount = 1;
        info.pSetLayouts = &layout;
        const auto allocated = vk.allocate_descriptor_sets(device, &info, &result);
        if (allocated != VK_SUCCESS)
        {
            if (new_page)
            {
                vk.destroy_descriptor_pool(device, page.pool, nullptr);
                pages_.pop_back();
            }
            result = VK_NULL_HANDLE;
            return allocated;
        }
        ++page.used;
        owners_.emplace(result, index);
        return VK_SUCCESS;
    }

    bool release(VkDevice device, const ScenePassDispatch& vk, VkDescriptorSet set)
    {
        const auto owner = owners_.find(set);
        if (owner == owners_.end())
            return false;
        auto& page = pages_[owner->second];
        if (vk.free_descriptor_sets(device, page.pool, 1, &set) == VK_SUCCESS)
        {
            --page.used;
            owners_.erase(owner);
        }
        return true;
    }

    void destroy(VkDevice device, const ScenePassDispatch& vk)
    {
        for (const auto& page : pages_)
            vk.destroy_descriptor_pool(device, page.pool, nullptr);
        owners_.clear();
        pages_.clear();
    }
};
} // namespace xray::render::vulkan
