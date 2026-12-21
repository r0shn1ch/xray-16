#pragma once

#include "OpaquePacket.h"
#include "xrCommon/xr_vector.h"

namespace xray::render::vulkan
{
// Partition in production order. Marker-only packets travel with a neighbour
// so that no timestamp is lost and no empty recording task is scheduled.
class OpaqueSecondary
{
    const xr_vector<OpaquePacket>& packets_;
    const FrameRecordingContext& frame_;
    xr_vector<uint32_t> starts_;
    xr_vector<VkCommandBuffer> commands_;
    nvrhi::IDevice* device_{};
    xr_vector<uint32_t> recordedDraws_;

public:
    OpaqueSecondary(const xr_vector<OpaquePacket>& packets, const FrameRecordingContext& frame) : packets_(packets), frame_(frame) {}

    uint32_t prepare()
    {
        auto* pools = frame_.opaque_pools;
        if (!pools || !frame_.render_pass || !frame_.framebuffer)
            return 0;
        const auto& vk = pools->dispatch();
        if (!vk.begin || !vk.end || !vk.execute)
            return 0;
        for (uint32_t i = 0; i < packets_.size(); ++i)
            if (packets_[i].draws())
                starts_.push_back(starts_.empty() ? 0u : i);
        const auto count = uint32_t(starts_.size());
        if (!count || !pools->prepare(count))
            return 0;
        starts_.push_back(uint32_t(packets_.size()));
        device_ = rhi_commands::Frame::recordingDevice(frame_.command_buffer);
        if (device_)
            recordedDraws_.resize(count);
        commands_.resize(count);
        return count;
    }

    void record(uint32_t index)
    {
        auto* worker = frame_.opaque_pools->claim(index);
        if (!worker)
            return;
        const auto& vk = frame_.opaque_pools->dispatch();
        VkCommandBufferInheritanceInfo inheritance{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO };
        inheritance.renderPass = frame_.render_pass;
        inheritance.subpass = 0;
        inheritance.framebuffer = frame_.framebuffer;
        VkCommandBufferBeginInfo begin{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT | VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT;
        begin.pInheritanceInfo = &inheritance;
        const auto command = worker->command();
        if (vk.begin(command, &begin) != VK_SUCCESS)
            return;
        // A job can also run inline on the primary recording thread.
        // Frame restores that thread's previous cache on every exit path.
        rhi_commands::Frame recording(worker->cache(), device_);
        if (device_ && !recording.attachSecondary(command, worker->recording()))
            return;
        using Pass = FrameRecordingContext::SampledPass;
        if (!index)
            frame_.mark_pass(Pass::GBufferLoad, 1, command);
        for (uint32_t i = starts_[index]; i < starts_[index + 1]; ++i)
            packets_[i].replay(command, worker->state());
        if (index + 1 == commands_.size())
            frame_.mark_pass(Pass::GBufferStore, 0, command);
        if (vk.end(command) != VK_SUCCESS)
            return;
        if (device_)
        {
            const auto stats = recording.stats();
            recordedDraws_[index] = stats.direct + stats.indirect;
        }
        commands_[index] = command;
    }

    uint32_t recordedDraws() const
    {
        uint32_t total = 0;
        for (auto count : recordedDraws_)
            total += count;
        return total;
    }

    bool ready() const
    {
        for (auto command : commands_)
            if (!command)
                return false;
        return !commands_.empty();
    }

    void execute(VkCommandBuffer primary) const
    {
        rhi_commands::executeSecondary(frame_.opaque_pools->dispatch().execute, primary, uint32_t(commands_.size()), commands_.data());
    }
};
} // namespace xray::render::vulkan
