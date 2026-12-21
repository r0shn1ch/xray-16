#pragma once
#include "FrameSubmissionGraph.h"
#include "xrCommon/xr_string.h"
#include "GpuParticleBuffers.h"
#include "GpuParticleUpload.h"
#include "GpuParticleUniforms.h"
#include "gpu_particles/gpu_particle_types.h"
#include "xrCommon/xr_vector.h"
#include <functional>

namespace nvrhi
{
class ICommandList;
}

namespace xray::render::vulkan
{
// Records initialization, simulation and the three compaction phases.
// Upload commands must precede this on the same queue. Each in-flight frame
// needs a separate uniform arena and three descriptor slots beginning at base.
class GpuParticleFrame
{
public:
    using RequestSubmissionCommandBuffer = std::function<bool(FrameSubmissionGraph::Pass, FrameSubmissionGraph::Queue, VkCommandBuffer&, xr_string&)>;
    using ReadbackRecord = std::function<bool(VkCommandBuffer, xr_string&)>;
    using ResolveNvrhiCommandList = std::function<nvrhi::ICommandList*(VkCommandBuffer)>;
    bool initialize(VkDevice device, PFN_vkGetDeviceProcAddr get, xr_string& error);
    bool record(VkCommandBuffer command, GpuParticleCompute& compute, const GpuParticleBuffers& buffers, GpuParticleUniforms& uniforms, uint32_t base,
        const fg::GpuPapiConstants& capacities, uint32_t pending_roots, uint32_t visible_roots, const float* planes, bool initialize_buffers,
        xr_string& error, VkQueueFlags queue_flags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT, bool semaphore_handoff = false,
        FrameSubmissionGraph* submission_graph = nullptr, FrameSubmissionGraph::Pass compute_submission_pass = FrameSubmissionGraph::INVALID_PASS,
        FrameSubmissionGraph::Pass graphics_continuation_pass = FrameSubmissionGraph::INVALID_PASS, uint64_t previous_graphics_submission = 0,
        uint32_t graphics_queue_family = VK_QUEUE_FAMILY_IGNORED, uint32_t compute_queue_family = VK_QUEUE_FAMILY_IGNORED,
        uint32_t copy_queue_family = VK_QUEUE_FAMILY_IGNORED, FrameSubmissionGraph::Queue recording_queue = FrameSubmissionGraph::Queue::Compute,
        VkQueueFlags graphics_queue_flags = VK_QUEUE_GRAPHICS_BIT, RequestSubmissionCommandBuffer request_submission_command_buffer = {},
        ReadbackRecord readback_record = {}, GpuParticleUpload* upload = nullptr, const xr_vector<GpuParticleUpload::Update>* upload_updates = nullptr,
        bool use_copy_queue = false, ResolveNvrhiCommandList resolve_nvrhi_command_list = {}) const;

private:
    PFN_vkCmdFillBuffer m_fill{};
    PFN_vkCmdPipelineBarrier m_barrier{};
};
} // namespace xray::render::vulkan
