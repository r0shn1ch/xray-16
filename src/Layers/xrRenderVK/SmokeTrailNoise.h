#pragma once
#include "FrameSubmissionGraph.h"
#include "xrCommon/xr_string.h"
#include "../xrRenderGraph/ResourceRetirement.h"
#include "GpuParticleCompute.h"
#include "GpuParticleUniforms.h"
#include "xrCommon/xr_vector.h"
#include "xrCommon/xr_smart_pointers.h"
#include <cstdint>
#include <functional>
#include <memory>

namespace xray::render::vulkan
{
class FrameBufferPool;
class FrameImagePool;

// GPU-generated Perlin volume. With semaphore_handoff, the caller orders
// compute before graphics sampling and waits before reusing the frame slot.
class SmokeTrailNoise
{
public:
    using RequestSubmissionCommandBuffer = std::function<bool(FrameSubmissionGraph::Pass, FrameSubmissionGraph::Queue, VkCommandBuffer&, xr_string&)>;
    bool initialize(VkDevice device, PFN_vkGetDeviceProcAddr get, const VkPhysicalDeviceLimits& limits, const VkPhysicalDeviceMemoryProperties& memory,
        const BufferResourceDispatch& dispatch, uint32_t size, uint32_t frames, VkPipelineCache cache, const GpuParticleCompute::Source& source,
        xr_string& error, uint32_t graphics_queue_family = UINT32_MAX, uint32_t compute_queue_family = UINT32_MAX, FrameImagePool* image_pool = nullptr);
    bool record(VkCommandBuffer command, uint32_t slot, float time, float tile_scale, bool first, xr_string& error,
        VkQueueFlags queue_flags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT, bool semaphore_handoff = false,
        FrameSubmissionGraph* submission_graph = nullptr, FrameSubmissionGraph::Pass compute_submission_pass = FrameSubmissionGraph::INVALID_PASS,
        FrameSubmissionGraph::Pass graphics_continuation_pass = FrameSubmissionGraph::INVALID_PASS, uint64_t previous_graphics_submission = 0,
        FrameSubmissionGraph::Queue recording_queue = FrameSubmissionGraph::Queue::Compute, VkQueueFlags graphics_queue_flags = VK_QUEUE_GRAPHICS_BIT,
        RequestSubmissionCommandBuffer request_submission_command_buffer = {}, FrameBufferPool* buffer_pool = nullptr,
        framegraph::ResourceRetirement* retirement = nullptr);

    VkImageView view() const
    {
        return m_view;
    }

    VkSampler sampler() const
    {
        return m_sampler;
    }

    const BufferResource& buffer() const
    {
        return m_buffer;
    }

    void destroy(); // Caller waits for GPU idle.

    ~SmokeTrailNoise()
    {
        destroy();
    }

private:
    VkDevice m_device{};
    uint32_t m_size{};
    FrameImagePool* m_image_pool{};
    VkImage m_image{};
    VkDeviceMemory m_memory{};
    VkImageView m_view{};
    VkSampler m_sampler{};
    VkSharingMode m_image_sharing_mode = VK_SHARING_MODE_EXCLUSIVE;
    xr_vector<uint32_t> m_image_sharing_queue_families;
    uint32_t m_graphics_queue_family = VK_QUEUE_FAMILY_IGNORED;
    uint32_t m_compute_queue_family = VK_QUEUE_FAMILY_IGNORED;
    BufferResource m_buffer;
    StorageComputePass m_compute;
    xr_vector<xr_unique_ptr<GpuParticleUniforms>> m_uniforms;
    PFN_vkDestroyImage m_destroy_image{};
    PFN_vkFreeMemory m_free_memory{};
    PFN_vkDestroyImageView m_destroy_view{};
    PFN_vkDestroySampler m_destroy_sampler{};
    PFN_vkCmdPipelineBarrier m_barrier{};
    PFN_vkCmdCopyBufferToImage m_copy{};
};
} // namespace xray::render::vulkan
