#pragma once
#include "BufferResource.h"
#include "xrCommon/xr_string.h"
#include "FrameSubmissionGraph.h"
#include "xrCommon/xr_vector.h"
#include <nvrhi/nvrhi.h>

namespace xray::render::vulkan
{
// One instance belongs to one fence-protected frame slot. Reuse or destroy it
// only after all submissions referencing its staging buffer have completed;
// record at most one batch per slot before that completion.
class GpuParticleUpload
{
public:
    struct Update
    {
        const BufferResource* destination;
        VkDeviceSize offset;
        const void* data;
        size_t size;
    };

    bool initialize(VkDevice device, PFN_vkGetDeviceProcAddr get, VkDeviceSize bytes, const VkPhysicalDeviceMemoryProperties& memory,
        const BufferResourceDispatch& dispatch, xr_string& error);
    bool prepare(const xr_vector<Update>& updates, xr_string& error);
    bool record_copy(VkCommandBuffer command, const xr_vector<Update>& updates, xr_string& error, nvrhi::ICommandList* nvrhi_command = nullptr) const;
    bool record(VkCommandBuffer command, const xr_vector<Update>& updates, VkQueueFlags queue_flags, xr_string& error,
        FrameSubmissionGraph::Queue recording_queue = FrameSubmissionGraph::Queue::Copy);

    VkDeviceSize capacity() const
    {
        return staging_.size();
    }

    VkBuffer staging_buffer() const
    {
        return staging_.handle();
    }

    nvrhi::IBuffer* nvrhi_staging_buffer() const
    {
        return nvrhi_staging_.Get();
    }

    void destroy();

private:
    BufferResource staging_;
    nvrhi::BufferHandle nvrhi_staging_;
    PFN_vkCmdCopyBuffer copy_{};
    PFN_vkCmdPipelineBarrier barrier_{};
};
} // namespace xray::render::vulkan
