#include "NvrhiCommands.h"
#include "xrCommon/xr_string.h"
#include "xrEngine/stdafx.h"
#include "GpuParticleReadback.h"
#include "FrameImageGraph.h"

namespace xray::render::vulkan
{
bool GpuParticleReadback::initialize(VkDevice device, PFN_vkGetDeviceProcAddr get, uint32_t roots, const VkPhysicalDeviceMemoryProperties& memory,
    const BufferResourceDispatch& dispatch, xr_string& error)
{
    destroy();
    if (!device || !get || !roots)
    {
        error = "invalid GPU particle readback configuration";
        return false;
    }
    m_copy = reinterpret_cast<PFN_vkCmdCopyBuffer>(get(device, "vkCmdCopyBuffer"));
    m_barrier = reinterpret_cast<PFN_vkCmdPipelineBarrier>(get(device, "vkCmdPipelineBarrier"));
    if (!m_copy || !m_barrier)
    {
        error = "GPU particle readback procedures unavailable";
        destroy();
        return false;
    }
    const VkDeviceSize bytes = VkDeviceSize(roots) * sizeof(fg::GpuPapiStatus) + sizeof(uint32_t);
    if (!m_buffer.initialize(device, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, memory,
            dispatch, error))
    {
        destroy();
        return false;
    }
    m_roots = roots;
    error.clear();
    return true;
}

bool GpuParticleReadback::record(VkCommandBuffer command, const GpuParticleBuffers& buffers, VkQueueFlags queue_flags, xr_string& error,
    FrameSubmissionGraph::Queue recording_queue) const
{
    const auto& statuses = buffers.get(GpuParticleBuffers::Status);
    const auto& errors = buffers.get(GpuParticleBuffers::Errors);
    const VkDeviceSize bytes = VkDeviceSize(m_roots) * sizeof(fg::GpuPapiStatus);
    if (!command || !m_buffer.handle() || !m_copy || !m_barrier || !statuses.handle() || statuses.size() < bytes || !errors.handle() || errors.size() < sizeof(uint32_t))
    {
        error = "invalid GPU particle readback buffers";
        return false;
    }
    FrameImageGraph graph(recording_queue);
    FrameImageGraph::BufferResource status_resource, error_resource, readback_resource, copied_resource;
    if (!graph.import_buffer(statuses.handle(), 0, bytes, BufferUse::AllCommandsReadWrite, status_resource, error) ||
        !graph.import_buffer(errors.handle(), 0, sizeof(uint32_t), BufferUse::AllCommandsReadWrite, error_resource, error) ||
        !graph.import_buffer(m_buffer.handle(), 0, bytes + sizeof(uint32_t), BufferUse::Undefined, readback_resource, error))
        return false;
    const auto copy_pass = graph.add_command_pass("copy GPU particle readback", recording_queue,
        [&](VkCommandBuffer recording_command)
        {
            rhi_commands::copyBuffer(m_copy, recording_command, statuses.handle(), m_buffer.handle(), bytes);
            rhi_commands::copyBuffer(m_copy, recording_command, errors.handle(), m_buffer.handle(), sizeof(uint32_t), 0, bytes);
        });
    if (!graph.read_buffer(copy_pass, status_resource, BufferUse::TransferSource, error) ||
        !graph.read_buffer(copy_pass, error_resource, BufferUse::TransferSource, error) ||
        !graph.write_buffer(copy_pass, readback_resource, BufferUse::TransferDestination, copied_resource, error))
        return false;
    const auto host_read = graph.add_pass("particle readback ready for host", {});
    if (!graph.read_buffer(host_read, copied_resource, BufferUse::HostRead, error))
        return false;
    ImageStateTracker image_states;
    const ImageStateDispatch state_dispatch{ m_barrier };
    if (!graph.execute(command, image_states, state_dispatch, error, queue_flags, false, recording_queue))
        return false;
    error.clear();
    return true;
}

bool GpuParticleReadback::read(Result& result, xr_string& error) const
{
    if (!m_roots || !m_buffer.handle())
    {
        error = "GPU particle readback not initialized";
        return false;
    }
    Result output;
    output.statuses.resize(m_roots);
    const size_t bytes = size_t(m_roots) * sizeof(fg::GpuPapiStatus);
    if (!m_buffer.read(0, output.statuses.data(), bytes, error) || !m_buffer.read(bytes, &output.errors, sizeof(output.errors), error))
        return false;
    result = std::move(output);
    error.clear();
    return true;
}

void GpuParticleReadback::destroy()
{
    m_buffer.destroy();
    m_roots = 0;
    m_copy = nullptr;
    m_barrier = nullptr;
}
} // namespace xray::render::vulkan
