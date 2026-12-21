#include "NvrhiCommands.h"
#include "xrCommon/xr_string.h"
#include "GpuParticleUpload.h"
#include "FrameImageGraph.h"
#include "xrCommon/xr_vector.h"
#include <nvrhi/vulkan.h>
#include <cstring>

namespace xray::render::vulkan
{
bool GpuParticleUpload::initialize(VkDevice device, PFN_vkGetDeviceProcAddr get, VkDeviceSize bytes, const VkPhysicalDeviceMemoryProperties& memory,
    const BufferResourceDispatch& dispatch, xr_string& error)
{
    destroy();
    if (!device || !get || !bytes || bytes % 4)
    {
        error = "invalid GPU particle staging configuration";
        return false;
    }
    m_copy = reinterpret_cast<PFN_vkCmdCopyBuffer>(get(device, "vkCmdCopyBuffer"));
    m_barrier = reinterpret_cast<PFN_vkCmdPipelineBarrier>(get(device, "vkCmdPipelineBarrier"));
    if (!m_copy || !m_barrier)
    {
        error = "GPU particle upload procedures unavailable";
        destroy();
        return false;
    }
    const auto host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const bool address = dispatch.nvrhi_device && dispatch.buffer_device_address_enabled;
    bool can_wrap = dispatch.nvrhi_device != nullptr;
    if (!m_staging.initialize(device, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | (address ? VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT : 0), host, memory,
            dispatch, error))
    {
        // Keep uploads available if a host-visible device-address allocation fails.
        can_wrap = false;
        if (!address || !m_staging.initialize(device, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, host, memory, dispatch, error))
        {
            destroy();
            return false;
        }
    }
    if (can_wrap)
    {
        nvrhi::BufferDesc descriptor{};
        descriptor.byteSize = bytes;
        descriptor.debugName = "GPU particle upload staging";
        uint64_t native{};
        const VkBuffer handle = m_staging.handle();
        static_assert(sizeof(handle) <= sizeof(native));
        std::memcpy(&native, &handle, sizeof(handle));
        try
        {
            m_nvrhi_staging = dispatch.nvrhi_device->createHandleForNativeBuffer(nvrhi::ObjectTypes::VK_Buffer, nvrhi::Object(native), descriptor);
        }
        catch (const std::exception&)
        {
            // The native Vulkan copy path remains available.
        }
    }
    error.clear();
    return true;
}

bool GpuParticleUpload::prepare(const xr_vector<Update>& updates, xr_string& error)
{
    if (!m_staging.handle() || !m_copy || !m_barrier || updates.empty())
    {
        error = "invalid GPU particle upload";
        return false;
    }
    VkDeviceSize total = 0;
    for (size_t i = 0; i < updates.size(); ++i)
    {
        const auto& item = updates[i];
        if (!item.destination ||
            !item.destination->handle() ||
            !item.data ||
            !item.size ||
            item.offset % 4 ||
            item.size % 4 ||
            item.offset > item.destination->size() ||
            item.size > item.destination->size() - item.offset ||
            total > m_staging.size() ||
            item.size > m_staging.size() - total)
        {
            error = "invalid GPU particle upload range";
            return false;
        }
        for (size_t j = 0; j < i; ++j)
            if (updates[j].destination->handle() == item.destination->handle() &&
                updates[j].offset < item.offset + item.size &&
                item.offset < updates[j].offset + updates[j].size)
            {
                error = "overlapping GPU particle uploads";
                return false;
            }
        total += item.size;
    }
    total = 0;
    for (const auto& item : updates)
    {
        if (!m_staging.write(total, item.data, item.size, error))
            return false;
        total += item.size;
    }
    error.clear();
    return true;
}

bool GpuParticleUpload::record_copy(VkCommandBuffer command, const xr_vector<Update>& updates, xr_string& error, nvrhi::ICommandList* nvrhi_command) const
{
    if (!command || !m_staging.handle() || !m_copy || updates.empty())
    {
        error = "invalid GPU particle copy recording";
        return false;
    }
    VkDeviceSize total = 0;
    for (const auto& item : updates)
    {
        if (!item.destination ||
            !item.destination->handle() ||
            !item.size ||
            item.offset > item.destination->size() ||
            item.size > item.destination->size() - item.offset ||
            total > m_staging.size() ||
            item.size > m_staging.size() - total)
        {
            error = "invalid GPU particle upload range during copy recording";
            return false;
        }
        if (nvrhi_command && m_nvrhi_staging && item.destination->nvrhi_buffer())
        {
            try
            {
                // Native graph barriers have already established these states.
                nvrhi_command->beginTrackingBufferState(m_nvrhi_staging, nvrhi::ResourceStates::CopySource);
                nvrhi_command->beginTrackingBufferState(item.destination->nvrhi_buffer(), nvrhi::ResourceStates::CopyDest);
                nvrhi_command->copyBuffer(item.destination->nvrhi_buffer(), item.offset, m_nvrhi_staging, total, item.size);
            }
            catch (const std::exception& exception)
            {
                error = xr_string("NVRHI particle upload failed: ") + exception.what();
                return false;
            }
        }
        else
        {
            rhi_commands::copyBuffer(m_copy, command, m_staging.handle(), item.destination->handle(), item.size, total, item.offset);
        }
        total += item.size;
    }
    error.clear();
    return true;
}

bool GpuParticleUpload::record(VkCommandBuffer command, const xr_vector<Update>& updates, VkQueueFlags queue_flags, xr_string& error,
    FrameSubmissionGraph::Queue recording_queue)
{
    if (!command || !m_barrier || !prepare(updates, error))
        return false;
    VkDeviceSize total = 0;
    for (const auto& item : updates)
        total += item.size;
    FrameImageGraph graph(recording_queue);
    FrameImageGraph::BufferResource staging_resource;
    if (!graph.import_buffer(m_staging.handle(), 0, total, BufferUse::HostWrite, staging_resource, error))
        return false;
    xr_vector<FrameImageGraph::BufferResource> destinations(updates.size());
    xr_vector<FrameImageGraph::BufferResource> uploaded(updates.size());
    for (size_t i = 0; i < updates.size(); ++i)
    {
        const auto& item = updates[i];
        if (!graph.import_buffer(item.destination->handle(), item.offset, item.size, BufferUse::AllCommandsReadWrite, destinations[i], error))
            return false;
    }
    const auto upload = graph.add_checked_command_pass("upload GPU particle inputs", recording_queue,
        [this, &updates](VkCommandBuffer recording_command, xr_string& pass_error)
        {
            return record_copy(recording_command, updates, pass_error);
        });
    if (!graph.read_buffer(upload, staging_resource, BufferUse::TransferSource, error))
        return false;
    for (size_t i = 0; i < updates.size(); ++i)
        if (!graph.write_buffer(upload, destinations[i], BufferUse::TransferDestination, uploaded[i], error))
            return false;
    ImageStateTracker image_states;
    const ImageStateDispatch state_dispatch{ m_barrier };
    if (!graph.execute(command, image_states, state_dispatch, error, queue_flags, false, recording_queue))
        return false;
    error.clear();
    return true;
}

void GpuParticleUpload::destroy()
{
    m_nvrhi_staging = nullptr;
    m_staging.destroy();
    m_copy = nullptr;
    m_barrier = nullptr;
}
} // namespace xray::render::vulkan
