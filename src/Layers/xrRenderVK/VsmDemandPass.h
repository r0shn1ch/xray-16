#pragma once
#include "FrameKernel.h"
#include "xrCommon/xr_string.h"
#include "BufferResource.h"
#include "FrameContext.h"
#include "xrCommon/xr_vector.h"

namespace xray::render::vulkan
{
struct VsmDemandParameters
{
    float inverse_view_projection[16]{};
    float light_view[16]{};
    float level[6][4]{}; // light-space origin xy, width, reserved
    uint32_t axis{}, levels{}, step{}, lod_bias{};
    uint32_t page_size{};                      // Zero requests only receiver pages.
    float near_depth{}, inverse_depth_range{}; // Zero inverse range disables depth clipping.
    uint32_t reserved{};
};

static_assert(sizeof(VsmDemandParameters) == 256);

// Each image has its own writable parameter and demand buffers. The caller
// waits for the matching frame/image fence before reusing them; needed buffers
// require TRANSFER_DST and STORAGE usage and all resources outlive this pass.
class VsmDemandPass
{
public:
    ~VsmDemandPass()
    {
        destroy();
    }

    VsmDemandPass() = default;
    VsmDemandPass(const VsmDemandPass&) = delete;
    VsmDemandPass& operator=(const VsmDemandPass&) = delete;
    bool initialize(VkDevice device, PFN_vkGetDeviceProcAddr get, VkExtent2D extent, const xr_vector<VkImageView>& depths, VkSampler sampler,
        const xr_vector<BufferResource*>& parameters, const xr_vector<BufferResource*>& needed, VkPipelineCache cache, xr_string& error,
        nvrhi::IDevice* rhi = nullptr);
    bool record(const FrameRecordingContext& frame, const VsmDemandParameters& parameters, xr_string& error) const;
    void destroy();

private:
    VkDevice m_device{};
    VkExtent2D m_extent{};
    FrameKernel m_kernel;
    FrameBindings m_sets;
    xr_vector<BufferResource*> m_parameters, m_needed;
    PFN_vkCmdFillBuffer m_fill{};
    PFN_vkCmdPipelineBarrier m_barrier{};
};
} // namespace xray::render::vulkan
