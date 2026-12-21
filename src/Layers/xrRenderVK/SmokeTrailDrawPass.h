#pragma once
#include "FrameBindings.h"
#include "xrCommon/xr_string.h"
#include "SmokeTrailCompute.h"
#include "FrameContext.h"
#include "ScenePassDispatch.h"
#include "TrailState.h"
#include "xrCommon/xr_vector.h"
#include "xrCommon/xr_smart_pointers.h"

namespace xray::render::vulkan
{
struct SmokeTrailDrawParams
{
    uint32_t point_count{}, subdivisions{};
    float texcoord_factor{};
    uint32_t uv_policy{};
    float total_distance{};
    uint32_t tail_fade{}, smoothing{}, edge_policy{};
    uint32_t flip_x{}, flip_y{}, rotate90{}, material_id{};
    uint32_t use_gpu_state{ 1 };
    float turbulence{}, frequency{}, evolution{};
    float center_x{}, center_y{}, center_z{}, sphere_radius{};
    float camera_x{}, camera_y{}, camera_z{};
    uint32_t camera_facing{};
};

static_assert(sizeof(SmokeTrailDrawParams) == 96);

// Smoke mode reserves one set per frame; trail mode reserves one per group.
// Record at most once per frame slot and wait for its fence before reuse.
// The caller waits for the device before destroy.
class SmokeTrailDrawPass
{
public:
    bool initialize(VkDevice device, PFN_vkGetDeviceProcAddr get, const VkPhysicalDeviceLimits& limits, const VkPhysicalDeviceMemoryProperties& memory,
        const BufferResourceDispatch& dispatch, VkRenderPass render_pass, const ScenePassDispatch& scene_api, uint32_t frames,
        const GpuParticleCompute::Source& source, xr_string& error, bool trail_mode = false, VkSampleCountFlagBits scene_samples = VK_SAMPLE_COUNT_1_BIT);
    bool record(const FrameRecordingContext& frame, const SmokeTrailCompute& smoke, VkImageView noise, VkSampler sampler, const SmokeTrailDrawParams& params,
        const float* mvp, xr_string& error);
    bool record_trail(const FrameRecordingContext& frame, const xr_vector<TrailState::Group>& groups, const SmokeTrailDrawParams& params, const float* mvp,
        VkImageView texture, VkSampler sampler, xr_string& error);
    void destroy();

    ~SmokeTrailDrawPass()
    {
        destroy();
    }

private:
    VkDevice m_device{};
    VkRenderPass m_render_pass{};
    VkPipelineLayout m_layout{};
    VkPipeline m_pipeline{};
    StreamingBindings m_sets;
    xr_vector<xr_unique_ptr<GpuParticleUniforms>> m_uniforms;
    xr_vector<xr_unique_ptr<BufferResource>> m_trail_buffers;
    VkDeviceSize m_trail_alignment{};
    bool m_trail_mode{};
    static constexpr uint32_t MAX_TRAIL_GROUPS = 128;
    ScenePassDispatch m_api{};
    PFN_vkCmdBindPipeline m_bind_pipeline{};
    PFN_vkCmdBindDescriptorSets m_bind_sets{};
    PFN_vkCmdSetViewport m_viewport{};
    PFN_vkCmdSetScissor m_scissor{};
    PFN_vkCmdPushConstants m_push{};
    PFN_vkCmdDrawIndirect m_draw{};
    PFN_vkCmdDraw m_draw_direct{};
};
} // namespace xray::render::vulkan
