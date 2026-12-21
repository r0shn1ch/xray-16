#pragma once

#include "NvrhiCommands.h"
#include "xrCommon/xr_vector.h"
#include "xrCommon/xr_smart_pointers.h"
#include <atomic>
#include <memory>

namespace xray::render::vulkan
{
struct OpaquePoolDispatch
{
    PFN_vkCreateCommandPool create{};
    PFN_vkDestroyCommandPool destroy{};
    PFN_vkResetCommandPool reset{};
    PFN_vkAllocateCommandBuffers allocate{};
    PFN_vkCreateDescriptorPool create_sets{};
    PFN_vkDestroyDescriptorPool destroy_sets{};
    PFN_vkResetDescriptorPool reset_sets{};
    PFN_vkAllocateDescriptorSets allocate_sets{};
    PFN_vkBeginCommandBuffer begin{};
    PFN_vkEndCommandBuffer end{};
    PFN_vkCmdExecuteCommands execute{};
};

struct OpaqueReplayState
{
    VkPipeline pipeline{};
};

// Exactly one recording job may use this worker at a time. Command buffers
// and temporary descriptors stay alive until their frame slot retires.
class OpaqueWorker
{
    friend class OpaqueFramePools;
    VkDevice device_{};
    OpaquePoolDispatch vk_{};
    VkCommandPool pool_{};
    VkCommandBuffer command_{};
    VkDescriptorPool descriptors_{};
    OpaqueReplayState state_{};
    xr_shared_ptr<rhi_commands::Cache> cache_;
    nvrhi::CommandListHandle recording_;
    xr_vector<VkDescriptorPoolSize> sizes_;
    uint32_t capacity_{};
    bool allocated_{};
    std::atomic<bool> claimed_{ false };

    bool initialize(VkDevice device, uint32_t family, const OpaquePoolDispatch& vk)
    {
        device_ = device;
        vk_ = vk;
        VkCommandPoolCreateInfo info{ VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
        info.queueFamilyIndex = family;
        info.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
        VkCommandPool pool{};
        if (vk.create(device, &info, nullptr, &pool) != VK_SUCCESS)
            return false;
        pool_ = pool;
        VkCommandBufferAllocateInfo alloc{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
        alloc.commandPool = pool;
        alloc.level = VK_COMMAND_BUFFER_LEVEL_SECONDARY;
        alloc.commandBufferCount = 1;
        return vk.allocate(device, &alloc, &command_) == VK_SUCCESS;
    }

    bool retire()
    {
        if (!claimed_)
            return true;
        if (vk_.reset(device_, pool_, 0) != VK_SUCCESS || (descriptors_ && vk_.reset_sets(device_, descriptors_, 0) != VK_SUCCESS))
            return false;
        // References captured by the secondary retire with its primary.
        recording_ = nullptr;
        allocated_ = false;
        state_ = {};
        claimed_ = false;
        return true;
    }

public:
    ~OpaqueWorker()
    {
        if (pool_)
            vk_.destroy(device_, pool_, nullptr);
        if (descriptors_)
            vk_.destroy_sets(device_, descriptors_, nullptr);
    }

    VkCommandBuffer command() const
    {
        return command_;
    }

    xr_shared_ptr<rhi_commands::Cache>& cache()
    {
        return cache_;
    }

    nvrhi::CommandListHandle& recording()
    {
        return recording_;
    }

    OpaqueReplayState& state()
    {
        return state_;
    }

    // Existing material sets are read-only and require no pool. Allocate
    // scratch descriptors lazily only for jobs that need their own writes.
    bool temporary_sets(const VkDescriptorPoolSize* sizes, uint32_t size_count, const VkDescriptorSetLayout* layouts, uint32_t count, VkDescriptorSet* output)
    {
        if (!claimed_ || allocated_ || !sizes || !size_count || !layouts || !count || !output || !vk_.create_sets || !vk_.destroy_sets || !vk_.reset_sets || !vk_.allocate_sets)
            return false;
        bool fits = capacity_ >= count && sizes_.size() == size_count;
        for (uint32_t i = 0; fits && i < size_count; ++i)
            fits = sizes_[i].type == sizes[i].type && sizes_[i].descriptorCount >= sizes[i].descriptorCount;
        if (descriptors_ && !fits)
        {
            vk_.destroy_sets(device_, descriptors_, nullptr);
            descriptors_ = VK_NULL_HANDLE;
        }
        if (!descriptors_)
        {
            VkDescriptorPoolCreateInfo info{ VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
            info.maxSets = count;
            info.poolSizeCount = size_count;
            info.pPoolSizes = sizes;
            VkDescriptorPool pool{};
            if (vk_.create_sets(device_, &info, nullptr, &pool) != VK_SUCCESS)
                return false;
            descriptors_ = pool;
            capacity_ = count;
            sizes_.assign(sizes, sizes + size_count);
        }
        VkDescriptorSetAllocateInfo alloc{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
        alloc.descriptorPool = descriptors_;
        alloc.descriptorSetCount = count;
        alloc.pSetLayouts = layouts;
        allocated_ = true;
        return vk_.allocate_sets(device_, &alloc, output) == VK_SUCCESS;
    }
};

class OpaqueFramePools
{
    xr_vector<xr_unique_ptr<OpaqueWorker>> workers_;
    VkDevice device_{};
    uint32_t family_{};
    OpaquePoolDispatch vk_{};
    bool open_{};
    uint32_t prepared_{};

public:
    // Called on the render thread after successful fence or timeline wait
    // and after all prior CPU jobs have joined. Failed resets discard the
    // retired allocation, never the resources of a different in-flight slot.
    void retire(VkDevice device, uint32_t family, const OpaquePoolDispatch& vk)
    {
        device_ = device;
        family_ = family;
        vk_ = vk;
        prepared_ = 0;
        open_ = device && vk.create && vk.destroy && vk.allocate && vk.reset;
        for (auto& worker : workers_)
            if (worker && !worker->retire())
                worker.reset();
    }

    // Finish growing the array before dispatching any jobs.
    bool prepare(uint32_t count)
    {
        if (!open_ || prepared_ || !count)
            return false;
        if (workers_.size() < count)
            workers_.resize(count);
        for (uint32_t i = 0; i < count; ++i)
        {
            if (workers_[i])
                continue;
            auto worker = xr_make_unique<OpaqueWorker>();
            if (!worker->initialize(device_, family_, vk_))
                return false;
            workers_[i] = std::move(worker);
        }
        prepared_ = count;
        return true;
    }

    OpaqueWorker* claim(uint32_t index)
    {
        if (!open_ || index >= prepared_)
            return nullptr;
        auto* worker = workers_[index].get();
        return worker && !worker->claimed_.exchange(true) ? worker : nullptr;
    }

    const OpaquePoolDispatch& dispatch() const
    {
        return vk_;
    }

    void seal()
    {
        open_ = false;
    }

    void destroy()
    {
        seal();
        workers_.clear();
    }
};
} // namespace xray::render::vulkan
