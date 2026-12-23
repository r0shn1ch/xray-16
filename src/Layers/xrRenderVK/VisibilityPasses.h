#pragma once

#include "StorageComputePass.h"
#include "xrCommon/xr_string.h"
#include "BindlessTextureTable.h"
#include "FrameContext.h"
#include "Layers/xrRenderGraph/VisibilityId.h"
#include "Layers/xrRenderGraph/ResourceRetirement.h"
#include "xrCommon/xr_vector.h"

#include <functional>

namespace xray::render::vulkan
{
class GpuLevel;

class VisibilityPasses
{
public:
    using Source = std::function<bool(pcstr, xr_vector<uint8_t>&, xr_string&)>;

    struct Geometry
    {
        VkDescriptorBufferInfo entries{}, indices{}, vertices{};
    };
    enum class RasterPhase : uint32_t
    {
        Depth,
        Id
    };

    struct Target
    {
        VkImage image{};
        VkImageView view{};
    };

    struct Targets
    {
        Target depth, base_color, normals, surface;
        VkExtent2D extent{};
        VkSampler id_sampler{};
        VkDescriptorBufferInfo filtered{};
    };

    // Caller owns the outputs per in-flight slot. The graph allocates the ID image.
    bool record(const FrameRecordingContext& frame, const GpuLevel& level, const Targets& targets, const visibility::Camera& camera,
        const float (&eye_and_steep)[4], const BindlessTextureTable& materials, const BufferResource& draw_mask, VkBufferView draw_mask_view,
        FrameImagePool& pool, framegraph::ResourceRetirement& retirement, xr_string& error) const;

    bool initialize(VkDevice device, PFN_vkGetDeviceProcAddr get, const VkPhysicalDeviceLimits& limits, uint32_t slots, uint32_t batch_count,
        VkPipelineCache cache, const BindlessTextureTable& materials, const Source& source, xr_string& error, nvrhi::IDevice* rhi = nullptr);

    // Record all depth batches before any ID batch. Each batch and phase has
    // its own descriptor set in the frame slot.
    // The caller supplies equally sized R32_UINT images in GENERAL layout,
    // cleared to ID 0 and floatBitsToUint(1.0), with clears visible to compute.
    // Draw entries and the camera commands share an index. Unselected commands
    // have no indices or instances, and only entries in the draw range are read.
    bool rasterize(VkCommandBuffer command, uint32_t slot, uint32_t batch, RasterPhase phase, const Geometry& geometry,
        const VkDescriptorBufferInfo& draw_commands, VkBufferView draw_mask, const BindlessTextureTable& materials,
        visibility::SoftwareRasterParameters parameters, VkImageView ids, VkImageView depth, xr_string& error) const;

    // The RGBA16F outputs and ID image cover the same extent. Background
    // pixels retain their previous output values.
    bool resolve(VkCommandBuffer command, uint32_t slot, uint32_t batch, const Geometry& geometry, const VkDescriptorImageInfo& ids,
        const BindlessTextureTable& materials, VkImageView base_color, VkImageView normals, VkImageView surface, VkExtent2D extent,
        visibility::MaterialResolveParameters parameters, xr_string& error) const;

private:
    StorageComputePass m_raster, m_resolve, m_filter;
    uint32_t m_slots{};
    uint32_t m_batch_count{};
    VkDescriptorSetLayout m_material_layout{};
    VkExtent2D m_max_dispatch{};
    VkDevice m_device{};
    PFN_vkCreateImageView m_create_view{};
    PFN_vkDestroyImageView m_destroy_view{};
    PFN_vkCmdClearColorImage m_clear{};
    PFN_vkCmdPipelineBarrier m_barrier{};
};
} // namespace xray::render::vulkan
