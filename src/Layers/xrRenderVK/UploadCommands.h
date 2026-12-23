#pragma once
#include "UploadTimeline.h"
#include "NvrhiDeviceLost.h"
#include "xrCommon/xr_vector.h"
#include "xrCommon/xr_allocator.h"
#include <nvrhi/vulkan.h>
#include <mutex>

namespace xray::render::vulkan
{
// NVRHI detaches the submitted command buffer on execute. The queue retains
// its resources while the same recorder can open a fresh command buffer.
// Never share an open recorder or return a failed submission to this cache.
class UploadListCache
{
public:
    nvrhi::CommandListHandle take()
    {
        std::lock_guard lock(m_mutex);
        return std::move(m_idle);
    }

    void recycle(nvrhi::CommandListHandle list)
    {
        std::lock_guard lock(m_mutex);
        if (!m_idle)
            m_idle = std::move(list);
    }

private:
    std::mutex m_mutex;
    nvrhi::CommandListHandle m_idle;
};

inline UploadTimeline upload_timeline(nvrhi::IDevice* device, VkDevice native, PFN_vkGetDeviceProcAddr get)
{
    if (!device || !native || !get)
        return {};
    UploadTimeline result{};
    result.wait = reinterpret_cast<PFN_vkWaitSemaphores>(get(native, "vkWaitSemaphoresKHR"));
    if (!result.wait)
        result.wait = reinterpret_cast<PFN_vkWaitSemaphores>(get(native, "vkWaitSemaphores"));
    result.counter = reinterpret_cast<PFN_vkGetSemaphoreCounterValue>(get(native, "vkGetSemaphoreCounterValueKHR"));
    if (!result.counter)
        result.counter = reinterpret_cast<PFN_vkGetSemaphoreCounterValue>(get(native, "vkGetSemaphoreCounterValue"));
    if (!result.wait || !result.counter)
        return {};
    constexpr auto graphics = nvrhi::CommandQueue::Graphics;
    result.queue = static_cast<VkQueue>(device->getNativeQueue(nvrhi::ObjectTypes::VK_Queue, graphics).pointer);
    result.semaphore = static_cast<nvrhi::vulkan::IDevice*>(device)->getQueueSemaphore(graphics);
    if (!result.queue || !result.semaphore)
        return {};
    result.owner = device;
    result.lists = std::allocate_shared<UploadListCache>(xr_allocator<UploadListCache>{});
    return result;
}

// The upload retains staging until completion. Native transfer commands use
// the list's command buffer and the existing explicit memory dependencies.
class UploadCommands
{
public:
    template <class Dispatch>
    bool begin(VkDevice device, VkQueue queue, VkCommandPool pool, const Dispatch& vk, VkCommandBuffer& owned, VkCommandBuffer& command)
    {
        if (vk.timeline.owner && queue == vk.timeline.queue)
        {
            try
            {
                if (vk.timeline.lists)
                    m_list = vk.timeline.lists->take();
                if (!m_list)
                    m_list = vk.timeline.owner->createCommandList();
                if (!m_list)
                    return false;
                m_list->open();
                m_list->setEnableAutomaticBarriers(false);
                command = static_cast<VkCommandBuffer>(m_list->getNativeObject(nvrhi::ObjectTypes::VK_CommandBuffer).pointer);
                return command != VK_NULL_HANDLE;
            }
            catch (...)
            {
                return false;
            }
        }
        VkCommandBufferAllocateInfo alloc{};
        alloc.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        alloc.commandPool = pool;
        alloc.commandBufferCount = 1;
        alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        if (!owned && vk.allocate_command_buffers(device, &alloc, &owned) != VK_SUCCESS)
            return false;
        command = owned;
        VkCommandBufferBeginInfo info{};
        info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        return vk.begin_command_buffer(command, &info) == VK_SUCCESS;
    }

    template <class Dispatch>
    VkResult end(const Dispatch& vk, VkCommandBuffer command)
    {
        if (!m_list)
            return vk.end_command_buffer(command);
        try
        {
            m_list->close();
        }
        catch (...)
        {
            return VK_ERROR_UNKNOWN;
        }
        return VK_SUCCESS;
    }

    nvrhi::ICommandList* list() const
    {
        return m_list.Get();
    }

    template <class Dispatch>
    VkResult submit(VkQueue queue, const Dispatch& vk, VkCommandBuffer command, VkFence fence, uint64_t& serial)
    {
        if (m_list)
        {
            try
            {
                serial = vk.timeline.owner->executeCommandList(m_list);
            }
            catch (const NvrhiDeviceLost&)
            {
                return VK_ERROR_DEVICE_LOST;
            }
            catch (...)
            {
                return VK_ERROR_UNKNOWN;
            }
            if (!serial)
                return VK_ERROR_UNKNOWN;
            if (vk.timeline.lists)
                vk.timeline.lists->recycle(std::move(m_list));
            return VK_SUCCESS;
        }
        VkSubmitInfo info{};
        info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        info.commandBufferCount = 1;
        info.pCommandBuffers = &command;
        return vk.queue_submit(queue, 1, &info, fence);
    }

private:
    nvrhi::CommandListHandle m_list;
};

inline void retire_upload_commands(const UploadTimeline& timeline)
{
    // Loading a level can submit many copies before the first frame collects
    // garbage. Return completed command buffers to NVRHI during loading too.
    try
    {
        timeline.owner->runGarbageCollection();
    }
    catch (...)
    {} // Retirement can be retried by the next frame.
}

inline VkResult wait_upload_serial(VkDevice device, const UploadTimeline& timeline, uint64_t serial)
{
    VkSemaphoreWaitInfo info{};
    info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
    info.semaphoreCount = 1;
    info.pSemaphores = &timeline.semaphore;
    info.pValues = &serial;
    const auto result = timeline.wait(device, &info, UINT64_MAX);
    if (result == VK_SUCCESS)
        retire_upload_commands(timeline);
    return result;
}

template <class Dispatch, class Pending>
VkResult wait_upload(VkDevice device, const Dispatch& vk, const Pending& upload)
{
    return upload.serial ? wait_upload_serial(device, vk.timeline, upload.serial) : vk.wait_for_fences(device, 1, &upload.fence, VK_TRUE, UINT64_MAX);
}

template <class Dispatch, class Pending, class Predicate>
VkResult wait_upload_batch(VkDevice device, const Dispatch& vk, const xr_vector<Pending>& pending, Predicate required)
{
    uint64_t last = 0;
    xr_vector<VkFence> fences;
    for (const auto& upload : pending)
    {
        if (!required(upload))
            continue;
        if (upload.serial)
        {
            if (upload.serial > last)
                last = upload.serial;
        }
        else
            fences.push_back(upload.fence);
    }
    if (last)
    {
        const auto result = wait_upload_serial(device, vk.timeline, last);
        if (result != VK_SUCCESS)
            return result;
    }
    return fences.empty() ? VK_SUCCESS : vk.wait_for_fences(device, uint32_t(fences.size()), fences.data(), VK_TRUE, UINT64_MAX);
}

class UploadPoll
{
public:
    template <class Dispatch, class Pending>
    VkResult status(VkDevice device, const Dispatch& vk, const Pending& upload)
    {
        if (!upload.serial)
            return vk.get_fence_status(device, upload.fence);
        if (!m_queried)
        {
            m_result = vk.timeline.counter(device, vk.timeline.semaphore, &m_completed);
            m_queried = true;
        }
        if (m_result != VK_SUCCESS)
            return m_result;
        if (upload.serial > m_completed)
            return VK_NOT_READY;
        if (!m_retired)
        {
            retire_upload_commands(vk.timeline);
            m_retired = true;
        }
        return VK_SUCCESS;
    }

private:
    VkResult m_result{ VK_SUCCESS };
    uint64_t m_completed{};
    bool m_queried{}, m_retired{};
};
} // namespace xray::render::vulkan
