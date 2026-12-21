#pragma once
#include "FrameKernel.h"
#include "xrCommon/xr_string.h"
#include "BufferResource.h"
#include "FrameContext.h"
#include "xrCommon/xr_vector.h"

namespace xray::render::vulkan
{
struct VsmResolveParameters
{
    float inverse_view_projection[16]{};
    float light_view[16]{};
    float level[6][4]{};
    uint32_t axis{}, levels{}, page_size{}, static_columns{};
    uint32_t dynamic_columns{}, dynamic_enabled{}, static_slots{}, dynamic_slots{};
    float near_depth{}, inverse_depth_range{}, bias{}, reserved{};
};

static_assert(sizeof(VsmResolveParameters) == 272);

// R32_SFLOAT output images need STORAGE and SAMPLED usage. Atlas sampling,
// page table writes and per-image parameter updates are synchronized by the caller.
class VsmResolvePass
{
public:
    ~VsmResolvePass()
    {
        destroy();
    }

    VsmResolvePass() = default;
    VsmResolvePass(const VsmResolvePass&) = delete;
    VsmResolvePass& operator=(const VsmResolvePass&) = delete;
    bool initialize(VkDevice device, PFN_vkGetDeviceProcAddr get, VkExtent2D extent, const xr_vector<VkImageView>& depths, VkImageView static_atlas,
        VkImageView dynamic_atlas, VkSampler sampler, const xr_vector<BufferResource*>& static_tables, const xr_vector<BufferResource*>& dynamic_tables,
        const xr_vector<BufferResource*>& parameters, const xr_vector<VkImage>& images, const xr_vector<VkImageView>& views, VkPipelineCache cache,
        xr_string& error, nvrhi::IDevice* rhi = nullptr);
    bool record(const FrameRecordingContext& frame, const VsmResolveParameters& parameters, VkImageLayout old_layout, xr_string& error,
        uint32_t table_image = UINT32_MAX, const BufferResource* static_override = nullptr, const BufferResource* dynamic_override = nullptr,
        VkImageView ray_view = VK_NULL_HANDLE, VkSampler ray_sampler = VK_NULL_HANDLE) const;
    void destroy();

private:
    VkDevice device_{};
    VkExtent2D extent_{};
    FrameKernel kernel_;
    FrameBindings sets_;
    xr_vector<VkImage> images_;
    xr_vector<VkImageView> fallback_views_;
    VkSampler fallback_sampler_{};
    xr_vector<BufferResource*> static_tables_, dynamic_tables_, parameters_;
    PFN_vkCmdPipelineBarrier barrier_{};
    PFN_vkUpdateDescriptorSets update_sets_{};
};
} // namespace xray::render::vulkan
