#pragma once

#include "OpaquePacket.h"
#include "xrCommon/xr_vector.h"

namespace xray::render::vulkan
{
// Partition in production order. Marker-only packets travel with a neighbour
// so that no timestamp is lost and no empty recording task is scheduled.
class OpaqueSecondary
{
    const xr_vector<OpaquePacket>& m_packets;
    const FrameRecordingContext& m_frame;
    xr_vector<uint32_t> m_starts;
    xr_vector<VkCommandBuffer> m_commands;
    nvrhi::IDevice* m_device{};
    xr_vector<uint32_t> m_recorded_draws;

public:
    OpaqueSecondary(const xr_vector<OpaquePacket>& packets, const FrameRecordingContext& frame) : m_packets(packets), m_frame(frame) {}

    uint32_t prepare()
    {
        auto* pools = m_frame.opaque_pools;
        if (!pools || !m_frame.render_pass || !m_frame.framebuffer)
            return 0;
        const auto& vk = pools->dispatch();
        if (!vk.begin || !vk.end || !vk.execute)
            return 0;
        for (uint32_t i = 0; i < m_packets.size(); ++i)
            if (m_packets[i].draws())
                m_starts.push_back(m_starts.empty() ? 0u : i);
        const auto count = uint32_t(m_starts.size());
        if (!count || !pools->prepare(count))
            return 0;
        m_starts.push_back(uint32_t(m_packets.size()));
        m_device = rhi_commands::Frame::recordingDevice(m_frame.command_buffer);
        if (m_device)
            m_recorded_draws.resize(count);
        m_commands.resize(count);
        return count;
    }

    void record(uint32_t index)
    {
        auto* worker = m_frame.opaque_pools->claim(index);
        if (!worker)
            return;
        const auto& vk = m_frame.opaque_pools->dispatch();
        VkCommandBufferInheritanceInfo inheritance{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO };
        inheritance.renderPass = m_frame.render_pass;
        inheritance.subpass = 0;
        inheritance.framebuffer = m_frame.framebuffer;
        VkCommandBufferBeginInfo begin{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT | VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT;
        begin.pInheritanceInfo = &inheritance;
        const auto command = worker->command();
        if (vk.begin(command, &begin) != VK_SUCCESS)
            return;
        // A job can also run inline on the primary recording thread.
        // Frame restores that thread's previous cache on every exit path.
        rhi_commands::Frame recording(worker->cache(), m_device);
        if (m_device && !recording.attachSecondary(command, worker->recording()))
            return;
        using Pass = FrameRecordingContext::SampledPass;
        if (!index)
            m_frame.mark_pass(Pass::GBufferLoad, 1, command);
        for (uint32_t i = m_starts[index]; i < m_starts[index + 1]; ++i)
            m_packets[i].replay(command, worker->state());
        if (index + 1 == m_commands.size())
            m_frame.mark_pass(Pass::GBufferStore, 0, command);
        if (vk.end(command) != VK_SUCCESS)
            return;
        if (m_device)
        {
            const auto stats = recording.stats();
            m_recorded_draws[index] = stats.direct + stats.indirect;
        }
        m_commands[index] = command;
    }

    uint32_t recordedDraws() const
    {
        uint32_t total = 0;
        for (auto count : m_recorded_draws)
            total += count;
        return total;
    }

    bool ready() const
    {
        for (auto command : m_commands)
            if (!command)
                return false;
        return !m_commands.empty();
    }

    void execute(VkCommandBuffer primary) const
    {
        rhi_commands::executeSecondary(m_frame.opaque_pools->dispatch().execute, primary, uint32_t(m_commands.size()), m_commands.data());
    }
};
} // namespace xray::render::vulkan
