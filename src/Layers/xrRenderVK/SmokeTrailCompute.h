#pragma once
#include "FrameBufferPool.h"
#include "xrCommon/xr_string.h"
#include "FrameSubmissionGraph.h"
#include "GpuParticleCompute.h"
#include "GpuParticleUniforms.h"
#include "xrCommon/xr_vector.h"
#include "xrCommon/xr_smart_pointers.h"
#include <array>
#include <functional>
#include <memory>

namespace xray::render::vulkan
{
struct SmokeTrailEmitParams
{
    float previous_x{}, previous_y{}, previous_z{}, current_x{};
    float current_y{}, current_z{}, direction_x{}, direction_y{};
    float direction_z{}, lifetime{}, lifetime_variance{}, max_width{};
    uint32_t count{}, max_points{};
    float seed{};
    uint32_t restart{};
};

struct SmokeTrailSimParams
{
    float dt{}, gravity{}, buoyancy{}, turbulence{}, drag{}, time{};
    uint32_t max_points{};
    float heat{};
};

struct SmokeTrailCompactParams
{
    uint32_t max_points{}, subdivisions{};
    float max_width{}, turbulence{};
    float frequency{}, evolution{}, sphere_radius{}, padding{};
    float center_x{}, center_y{}, center_z{}, padding2{};
};

static_assert(sizeof(SmokeTrailEmitParams) == 64 && sizeof(SmokeTrailSimParams) == 32 && sizeof(SmokeTrailCompactParams) == 48);

// One emitter's persistent ring. The caller owns fences and supplies a frame
// slot only after its previous submission completes. Recording can target a
// single queue or generated frame submissions; discard all recorded work if
// record fails.
class SmokeTrailCompute
{
public:
    static constexpr uint32_t MAX_POINTS = 256;
    using RequestSubmissionCommandBuffer = std::function<bool(FrameSubmissionGraph::Pass, FrameSubmissionGraph::Queue, VkCommandBuffer&, xr_string&)>;

    enum Resource
    {
        Simulation,
        ControlPoints,
        State,
        DrawArguments,
        ResourceCount
    };

    bool initialize(VkDevice device, PFN_vkGetDeviceProcAddr get, const VkPhysicalDeviceLimits& limits, const VkPhysicalDeviceMemoryProperties& memory,
        const BufferResourceDispatch& dispatch, uint32_t frames, VkPipelineCache cache, const GpuParticleCompute::Source& source, xr_string& error,
        FrameBufferPool* buffer_pool = nullptr);
    bool record(VkCommandBuffer command, uint32_t slot, const SmokeTrailEmitParams& emit, const SmokeTrailSimParams& simulation,
        const SmokeTrailCompactParams& compact, bool clear_buffers, xr_string& error, VkQueueFlags queue_flags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT,
        bool semaphore_handoff = false, FrameSubmissionGraph* submission_graph = nullptr,
        FrameSubmissionGraph::Pass compute_submission_pass = FrameSubmissionGraph::INVALID_PASS,
        FrameSubmissionGraph::Pass graphics_continuation_pass = FrameSubmissionGraph::INVALID_PASS, uint64_t previous_graphics_submission = 0,
        uint32_t graphics_queue_family = VK_QUEUE_FAMILY_IGNORED, uint32_t compute_queue_family = VK_QUEUE_FAMILY_IGNORED,
        uint32_t copy_queue_family = VK_QUEUE_FAMILY_IGNORED, FrameSubmissionGraph::Queue recording_queue = FrameSubmissionGraph::Queue::Compute,
        VkQueueFlags graphics_queue_flags = VK_QUEUE_GRAPHICS_BIT, RequestSubmissionCommandBuffer request_submission_command_buffer = {});

    const BufferResource& get(Resource resource) const
    {
        return m_buffers[resource] ? *m_buffers[resource] : m_empty_buffers[resource];
    }

    void destroy(); // Requires GPU idle.
private:
    FrameBufferPool* m_buffer_pool{};
    std::array<BufferResource*, ResourceCount> m_buffers{};
    std::array<xr_unique_ptr<BufferResource>, ResourceCount> m_owned_buffers{};
    std::array<BufferResource, ResourceCount> m_empty_buffers{};
    std::array<StorageComputePass, 3> m_passes;
    xr_vector<xr_unique_ptr<GpuParticleUniforms>> m_uniforms;
    PFN_vkCmdFillBuffer m_fill{};
    PFN_vkCmdPipelineBarrier m_barrier{};
};
} // namespace xray::render::vulkan
