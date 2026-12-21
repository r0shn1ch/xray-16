#pragma once
#include "FrameKernel.h"
#include "xrCommon/xr_string.h"
#include "RaySurface.h"

namespace xray::render::vulkan
{
// Each descriptor slot may be rewritten only after its frame fence completes.
class IndirectSunPass
{
public:
    ~IndirectSunPass()
    {
        destroy();
    }

    IndirectSunPass() = default;
    IndirectSunPass(const IndirectSunPass&) = delete;
    IndirectSunPass& operator=(const IndirectSunPass&) = delete;
    bool initialize(VkDevice device, PFN_vkGetDeviceProcAddr get, uint32_t slots, VkDeviceSize max_storage_range, VkPipelineCache cache, xr_string& error,
        nvrhi::IDevice* rhi = nullptr);
    bool record(VkCommandBuffer command, uint32_t slot, const BufferResource& surfaces, const BufferResource& rays, uint32_t count,
        const float* direction_distance, xr_string& error) const;
    void destroy();

private:
    VkDeviceSize m_max_storage_range{};
    FrameKernel m_kernel;
    StreamingBindings m_sets;
    PFN_vkCmdPipelineBarrier m_barrier{};
};
} // namespace xray::render::vulkan
