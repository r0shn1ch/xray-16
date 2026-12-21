#include "BufferUpload.h"
#include "xrCommon/xr_to_string.h"
#include "CommandBarriers.h"
#include "UploadCommands.h"
#include "NvrhiCommands.h"
#include "Common/Platform.hpp"
#include "xrCommon/xr_vector.h"
#if defined(XR_PLATFORM_ANDROID)
extern void android_set_load_context(pcstr context);
#endif

#include <limits>
#include <utility>

namespace xray::render::vulkan
{
namespace
{
bool complete(const BufferUploadDispatch& vk)
{
    return vk.buffer.create_buffer &&
        vk.buffer.destroy_buffer &&
        vk.buffer.get_buffer_memory_requirements &&
        vk.buffer.allocate_memory &&
        vk.buffer.free_memory &&
        vk.buffer.bind_buffer_memory &&
        vk.buffer.map_memory &&
        vk.buffer.unmap_memory &&
        vk.allocate_command_buffers &&
        vk.free_command_buffers &&
        vk.begin_command_buffer &&
        vk.end_command_buffer &&
        vk.cmd_copy_buffer &&
        vk.cmd_pipeline_barrier &&
        vk.queue_submit &&
        vk.create_fence &&
        vk.destroy_fence &&
        vk.get_fence_status &&
        vk.wait_for_fences;
}

void release_upload(VkDevice device, VkCommandPool pool, const BufferUploadDispatch& vk, PendingBufferUpload& upload)
{
    if (upload.fence)
        vk.destroy_fence(device, upload.fence, nullptr);
    if (upload.command_buffer)
        vk.free_command_buffers(device, pool, 1, &upload.command_buffer);
    upload.staging.destroy();
    upload = {};
}

bool write_buffer(BufferResource& buffer, const void* data, size_t size, size_t padded_size, xr_string& error)
{
    constexpr unsigned char padding[3]{};
    return buffer.write(0, data, size, error) && (size == padded_size || buffer.write(size, padding, padded_size - size, error));
}

constexpr VkMemoryPropertyFlags COHERENT_LOCAL = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

bool has_coherent_unified_memory(const VkPhysicalDeviceMemoryProperties& memory)
{
    uint32_t ordinary_heaps = 0;
    bool has_coherent_local_type = false;
    for (uint32_t index = 0; index < memory.memoryTypeCount; ++index)
    {
        const auto& type = memory.memoryTypes[index];
        if (type.propertyFlags & (VK_MEMORY_PROPERTY_PROTECTED_BIT | VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT))
            continue;
        ordinary_heaps |= 1u << type.heapIndex;
        has_coherent_local_type |= (type.propertyFlags & COHERENT_LOCAL) == COHERENT_LOCAL;
    }
    return has_coherent_local_type && (ordinary_heaps & (ordinary_heaps - 1)) == 0;
}
} // namespace

bool upload_buffer(VkDevice device, VkQueue queue, VkCommandPool pool, const VkPhysicalDeviceMemoryProperties& memory_properties,
    const BufferUploadDispatch& vk, const void* data, size_t size, VkBufferUsageFlags usage, BufferResource& result,
    xr_vector<PendingBufferUpload>& pending_uploads, xr_string& error, bool pooled_destination, BufferUploadPath path)
{
    if (!device || !queue || !pool || !data || !size || !usage || result.handle() || !complete(vk))
    {
        error = "Vulkan buffer upload requires empty output, data, usage, queue and complete procedures";
        return false;
    }
    if (size > std::numeric_limits<size_t>::max() - 3)
    {
        error = "Vulkan buffer upload size overflows four-byte copy alignment";
        return false;
    }

    const size_t padded_size = (size + 3) & ~size_t(3);
    const VkDeviceSize buffer_size = static_cast<VkDeviceSize>(padded_size);
    const VkBufferUsageFlags destination_usage = usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (path == BufferUploadPath::PreferUnifiedMemory && has_coherent_unified_memory(memory_properties))
    {
        // The consuming draw is submitted after these writes. Vulkan queue
        // submission makes coherent host writes visible to that draw.
        BufferResource direct;
        if (direct.initialize(device, buffer_size, destination_usage, COHERENT_LOCAL, memory_properties, vk.buffer, error, pooled_destination) &&
            write_buffer(direct, data, size, padded_size, error))
        {
            result = std::move(direct);
            return true;
        }
    }

    collect_completed_buffer_uploads(device, pool, vk, pending_uploads);
    VkDeviceSize pending_bytes = 0;
    for (const auto& entry : pending_uploads)
        pending_bytes += entry.staging.size();
    while (!pending_uploads.empty() &&
        (pending_uploads.size() >= MAX_PENDING_BUFFER_UPLOADS ||
            buffer_size > MAX_PENDING_BUFFER_STAGING_BYTES ||
            pending_bytes > MAX_PENDING_BUFFER_STAGING_BYTES - buffer_size))
    {
        PendingBufferUpload& oldest = pending_uploads.front();
        const VkResult waited = wait_upload(device, vk, oldest);
        if (waited != VK_SUCCESS)
        {
            error = "Vulkan buffer upload fence wait failed: " + xr_to_string(waited);
            return false;
        }
        pending_bytes -= oldest.staging.size();
        release_upload(device, pool, vk, oldest);
        pending_uploads.erase(pending_uploads.begin());
    }
    PendingBufferUpload upload;
    BufferResource destination;
    auto cleanup = [&]
    {
        release_upload(device, pool, vk, upload);
    };
    auto fail = [&](pcstr why)
    {
        error = why;
        cleanup();
        destination.destroy();
        return false;
    };

    if (!destination
            .initialize(device, buffer_size, destination_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, memory_properties, vk.buffer, error, pooled_destination))
    {
        cleanup();
        return false;
    }

    // NVRHI records vkCmdUpdateBuffer up to its Vulkan limit. Its backend
    // rounds sizes up to four bytes, so never expose an unpadded source.
    const bool inline_write = vk.timeline.owner && vk.timeline.queue == queue && destination.nvrhi_buffer() && size == padded_size && size <= 65536;
    if (!inline_write &&
        (!upload.staging
                .initialize(device, buffer_size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, memory_properties, vk.buffer, error) ||
            !write_buffer(upload.staging, data, size, padded_size, error)))
    {
        cleanup();
        return false;
    }
    UploadCommands commands;
    VkCommandBuffer command{};
    if (!commands.begin(device, queue, pool, vk, upload.command_buffer, command))
        return fail("could not begin buffer upload commands");

    const VkBufferCopy copy{ 0, 0, buffer_size };
    if (inline_write)
    {
        try
        {
            commands.list()->writeBuffer(destination.nvrhi_buffer(), data, size);
        }
        catch (...)
        {
            return fail("NVRHI buffer write failed");
        }
    }
    else
    {
        bool recorded = false;
        if (auto* list = commands.list())
        {
            try
            {
                recorded = rhi_commands::copyUploadBuffer(*vk.timeline.owner, *list, upload.staging.handle(), destination.handle(), destination.nvrhi_buffer(),
                    buffer_size);
            }
            catch (...)
            {
                return fail("NVRHI staging buffer copy failed");
            }
        }
        if (!recorded)
            vk.cmd_copy_buffer(command, upload.staging.handle(), destination.handle(), 1, &copy);
    }
    VkBufferMemoryBarrier destination_barrier{};
    destination_barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    destination_barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    destination_barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    destination_barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    destination_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    destination_barrier.buffer = destination.handle();
    destination_barrier.offset = 0;
    destination_barrier.size = buffer_size;
    rhi_commands::barriers(vk.cmd_pipeline_barrier, command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 1,
        &destination_barrier, 0, nullptr);
    if (commands.end(vk, command) != VK_SUCCESS)
        return fail("vkEndCommandBuffer failed for buffer upload");

    VkFenceCreateInfo fence_info{};
    fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (!commands.list() && vk.create_fence(device, &fence_info, nullptr, &upload.fence) != VK_SUCCESS)
        return fail("vkCreateFence failed for buffer upload");

    try
    {
        if (pending_uploads.size() == pending_uploads.max_size())
            return fail("pending Vulkan buffer upload queue is full");
        if (pending_uploads.size() == pending_uploads.capacity())
        {
            const size_t capacity = pending_uploads.capacity();
            const size_t next = capacity > pending_uploads.max_size() / 2 ? capacity + 1 : capacity ? capacity * 2 : 1;
            pending_uploads.reserve(next);
        }
    }
    catch (...)
    {
        return fail("pending Vulkan buffer upload queue allocation failed");
    }

#if defined(XR_PLATFORM_ANDROID)
    android_set_load_context("vulkan buffer: queue submit");
#endif
    const VkResult submitted = commands.submit(queue, vk, command, upload.fence, upload.serial);
#if defined(XR_PLATFORM_ANDROID)
    android_set_load_context(nullptr);
#endif
    if (submitted != VK_SUCCESS)
        return fail("vkQueueSubmit failed for buffer upload");

    pending_uploads.push_back(std::move(upload));
    result = std::move(destination);
    error.clear();
    return true;
}

void collect_completed_buffer_uploads(VkDevice device, VkCommandPool pool, const BufferUploadDispatch& vk, xr_vector<PendingBufferUpload>& pending_uploads)
{
    UploadPoll poll;
    auto it = pending_uploads.begin();
    while (it != pending_uploads.end())
    {
        if (poll.status(device, vk, *it) == VK_SUCCESS)
        {
            release_upload(device, pool, vk, *it);
            it = pending_uploads.erase(it);
        }
        else
            ++it;
    }
}

bool wait_for_buffer_uploads(VkDevice device, VkCommandPool pool, const BufferUploadDispatch& vk, xr_vector<PendingBufferUpload>& pending_uploads)
{
    uint64_t last = 0;
    VkResult result = VK_SUCCESS;
    for (const auto& upload : pending_uploads)
    {
        if (upload.serial)
        {
            if (upload.serial > last)
                last = upload.serial;
            continue;
        }
        result = wait_upload(device, vk, upload);
        if (result != VK_SUCCESS)
            break;
    }
    if (result == VK_SUCCESS && last)
        result = wait_upload_serial(device, vk.timeline, last);
    const bool device_lost = result == VK_ERROR_DEVICE_LOST;
    if (result != VK_SUCCESS && !device_lost)
        return false;
    for (auto& upload : pending_uploads)
        release_upload(device, pool, vk, upload);
    pending_uploads.clear();
    return !device_lost;
}
} // namespace xray::render::vulkan
