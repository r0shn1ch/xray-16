#pragma once
#include "FrameKernel.h"
#include "xrCommon/xr_string.h"
#include "RayQueryBatch.h"
#include "FrameContext.h"
#include "xrCommon/xr_vector.h"

namespace xray::render::vulkan
{
// Depth and normal views, sampler, and output buffers outlive this pass.
// Descriptor sets are per swapchain image; callers synchronize buffer reuse.
class RayGeneratePass
{
public:
    enum class Mode
    {
        Sun,
        Indirect
    };

    ~RayGeneratePass()
    {
        destroy();
    }

    RayGeneratePass() = default;
    RayGeneratePass(const RayGeneratePass&) = delete;
    RayGeneratePass& operator=(const RayGeneratePass&) = delete;
    bool initialize(VkDevice device, PFN_vkGetDeviceProcAddr get, VkExtent2D extent, const xr_vector<VkImageView>& depth, const xr_vector<VkImageView>& normal,
        VkSampler sampler, const xr_vector<BufferResource*>& outputs, VkPipelineCache cache, xr_string& error, Mode mode = Mode::Sun,
        const xr_vector<BufferResource*>& primary_surface_outputs = {}, nvrhi::IDevice* rhi = nullptr, bool reconstruct_normals = false);
    // In Indirect mode .x carries a bit-cast frame seed, .yz the output extent and .w the maximum distance.
    bool record(const FrameRecordingContext& frame, const float* inverse_view_projection, const float* direction_distance) const;
    void destroy();

private:
    VkDevice m_device{};
    VkExtent2D m_extent{};
    FrameKernel m_kernel;
    FrameBindings m_sets;
    PFN_vkCmdPipelineBarrier m_barrier{};
};
} // namespace xray::render::vulkan
