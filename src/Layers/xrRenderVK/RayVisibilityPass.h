#pragma once
#include "FrameKernel.h"
#include "xrCommon/xr_string.h"
#include "RayQueryBatch.h"
#include "FrameContext.h"
#include "xrCommon/xr_vector.h"

namespace xray::render::vulkan
{
// Image and hit buffer lifetimes and the initial image transition belong to the caller.
// record() leaves the image in SHADER_READ_ONLY_OPTIMAL for fragment sampling.
class RayVisibilityPass
{
public:
    enum class Mode
    {
        Visibility,
        IndirectRadiance
    };

    ~RayVisibilityPass()
    {
        destroy();
    }

    RayVisibilityPass() = default;
    RayVisibilityPass(const RayVisibilityPass&) = delete;
    RayVisibilityPass& operator=(const RayVisibilityPass&) = delete;
    bool initialize(VkDevice device, PFN_vkGetDeviceProcAddr get, VkExtent2D extent, const xr_vector<VkImage>& images, const xr_vector<VkImageView>& views,
        const xr_vector<BufferResource*>& hits, VkPipelineCache cache, xr_string& error, Mode mode = Mode::Visibility, nvrhi::IDevice* rhi = nullptr);
    bool record(const FrameRecordingContext& frame, VkImageLayout old_layout) const;
    void destroy();

private:
    VkDevice device_{};
    VkExtent2D extent_{};
    FrameKernel kernel_;
    FrameBindings sets_;
    xr_vector<VkImage> images_;
    PFN_vkCmdPipelineBarrier barrier_{};
};
} // namespace xray::render::vulkan
