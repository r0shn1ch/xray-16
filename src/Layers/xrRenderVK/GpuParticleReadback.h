#pragma once
#include "FrameSubmissionGraph.h"
#include "xrCommon/xr_string.h"
#include "GpuParticleBuffers.h"
#include "gpu_particles/gpu_particle_types.h"
#include "xrCommon/xr_vector.h"

namespace xray::render::vulkan
{
// Per-frame-slot readback. Wait for the submission fence before read or reuse.
class GpuParticleReadback
{
public:
    struct Result
    {
        xr_vector<fg::GpuPapiStatus> statuses;
        uint32_t errors{};
    };

    bool initialize(VkDevice device, PFN_vkGetDeviceProcAddr get, uint32_t roots, const VkPhysicalDeviceMemoryProperties& memory,
        const BufferResourceDispatch& dispatch, xr_string& error);
    bool record(VkCommandBuffer command, const GpuParticleBuffers& buffers, VkQueueFlags queue_flags, xr_string& error,
        FrameSubmissionGraph::Queue recording_queue = FrameSubmissionGraph::Queue::Graphics) const;
    bool read(Result& result, xr_string& error) const;
    void destroy();

private:
    BufferResource buffer_;
    uint32_t roots_{};
    PFN_vkCmdCopyBuffer copy_{};
    PFN_vkCmdPipelineBarrier barrier_{};
};
} // namespace xray::render::vulkan
