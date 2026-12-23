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
    VkDevice m_device{};
    VkExtent2D m_extent{};
    FrameKernel m_kernel;
    FrameBindings m_sets;
    xr_vector<VkImage> m_images;
    PFN_vkCmdPipelineBarrier m_barrier{};
};
} // namespace xray::render::vulkan
