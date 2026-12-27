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
    VkDevice m_device{};
    OpaquePoolDispatch m_vk{};
    VkCommandPool m_pool{};
    VkCommandBuffer m_command{};
    VkDescriptorPool m_descriptors{};
    OpaqueReplayState m_state{};
    xr_shared_ptr<rhi_commands::Cache> m_cache;
    nvrhi::CommandListHandle m_recording;
    xr_vector<VkDescriptorPoolSize> m_sizes;
    uint32_t m_capacity{};
    bool m_allocated{};
    std::atomic<bool> m_claimed{ false };

    bool initialize(VkDevice device, uint32_t family, const OpaquePoolDispatch& vk)
    {
        m_device = device;
        m_vk = vk;
        VkCommandPoolCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        info.queueFamilyIndex = family;
        info.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
        VkCommandPool pool{};
        if (vk.create(device, &info, nullptr, &pool) != VK_SUCCESS)
            return false;
        m_pool = pool;
        VkCommandBufferAllocateInfo alloc{};
        alloc.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        alloc.commandPool = pool;
        alloc.level = VK_COMMAND_BUFFER_LEVEL_SECONDARY;
        alloc.commandBufferCount = 1;
        return vk.allocate(device, &alloc, &m_command) == VK_SUCCESS;
    }

    bool retire()
    {
        if (!m_claimed)
            return true;
        if (m_vk.reset(m_device, m_pool, 0) != VK_SUCCESS || (m_descriptors && m_vk.reset_sets(m_device, m_descriptors, 0) != VK_SUCCESS))
            return false;
        // References captured by the secondary retire with its primary.
        m_recording = nullptr;
        m_allocated = false;
        m_state = {};
        m_claimed = false;
        return true;
    }

public:
    ~OpaqueWorker()
    {
        if (m_pool)
            m_vk.destroy(m_device, m_pool, nullptr);
        if (m_descriptors)
            m_vk.destroy_sets(m_device, m_descriptors, nullptr);
    }

    VkCommandBuffer command() const
    {
        return m_command;
    }

    xr_shared_ptr<rhi_commands::Cache>& cache()
    {
        return m_cache;
    }

    nvrhi::CommandListHandle& recording()
    {
        return m_recording;
    }

    OpaqueReplayState& state()
    {
        return m_state;
    }

    // Existing material sets are read-only and require no pool. Allocate
    // scratch descriptors lazily only for jobs that need their own writes.
    bool temporary_sets(const VkDescriptorPoolSize* sizes, uint32_t size_count, const VkDescriptorSetLayout* layouts, uint32_t count, VkDescriptorSet* output)
    {
        if (!m_claimed || m_allocated || !sizes || !size_count || !layouts || !count || !output || !m_vk.create_sets || !m_vk.destroy_sets || !m_vk.reset_sets || !m_vk.allocate_sets)
            return false;
        bool fits = m_capacity >= count && m_sizes.size() == size_count;
        for (uint32_t i = 0; fits && i < size_count; ++i)
            fits = m_sizes[i].type == sizes[i].type && m_sizes[i].descriptorCount >= sizes[i].descriptorCount;
        if (m_descriptors && !fits)
        {
            m_vk.destroy_sets(m_device, m_descriptors, nullptr);
            m_descriptors = VK_NULL_HANDLE;
        }
        if (!m_descriptors)
        {
            VkDescriptorPoolCreateInfo info{};
            info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
            info.maxSets = count;
            info.poolSizeCount = size_count;
            info.pPoolSizes = sizes;
            VkDescriptorPool pool{};
            if (m_vk.create_sets(m_device, &info, nullptr, &pool) != VK_SUCCESS)
                return false;
            m_descriptors = pool;
            m_capacity = count;
            m_sizes.assign(sizes, sizes + size_count);
        }
        VkDescriptorSetAllocateInfo alloc{};
        alloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        alloc.descriptorPool = m_descriptors;
        alloc.descriptorSetCount = count;
        alloc.pSetLayouts = layouts;
        m_allocated = true;
        return m_vk.allocate_sets(m_device, &alloc, output) == VK_SUCCESS;
    }
};

class OpaqueFramePools
{
    xr_vector<xr_unique_ptr<OpaqueWorker>> m_workers;
    VkDevice m_device{};
    uint32_t m_family{};
    OpaquePoolDispatch m_vk{};
    bool m_open{};
    uint32_t m_prepared{};

public:
    // Called on the render thread after successful fence or timeline wait
    // and after all prior CPU jobs have joined. Failed resets discard the
    // retired allocation, never the resources of a different in-flight slot.
    void retire(VkDevice device, uint32_t family, const OpaquePoolDispatch& vk)
    {
        m_device = device;
        m_family = family;
        m_vk = vk;
        m_prepared = 0;
        m_open = device && vk.create && vk.destroy && vk.allocate && vk.reset;
        for (auto& worker : m_workers)
            if (worker && !worker->retire())
                worker.reset();
    }

    // Finish growing the array before dispatching any jobs.
    bool prepare(uint32_t count)
    {
        if (!m_open || m_prepared || !count)
            return false;
        if (m_workers.size() < count)
            m_workers.resize(count);
        for (uint32_t i = 0; i < count; ++i)
        {
            if (m_workers[i])
                continue;
            auto worker = xr_make_unique<OpaqueWorker>();
            if (!worker->initialize(m_device, m_family, m_vk))
                return false;
            m_workers[i] = std::move(worker);
        }
        m_prepared = count;
        return true;
    }

    OpaqueWorker* claim(uint32_t index)
    {
        if (!m_open || index >= m_prepared)
            return nullptr;
        auto* worker = m_workers[index].get();
        return worker && !worker->m_claimed.exchange(true) ? worker : nullptr;
    }

    const OpaquePoolDispatch& dispatch() const
    {
        return m_vk;
    }

    void seal()
    {
        m_open = false;
    }

    void destroy()
    {
        seal();
        m_workers.clear();
    }
};
} // namespace xray::render::vulkan
