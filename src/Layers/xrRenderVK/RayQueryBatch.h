#pragma once
#include "FrameKernel.h"
#include "xrCommon/xr_string.h"

#include "BufferResource.h"
#include "LevelRayScene.h"
#include "BindlessTextureTable.h"
#include <vector>

namespace xray::render::vulkan
{
struct RayQueryInput
{
    float origin_min[4]{};
    float direction_max[4]{};
};

static_assert(sizeof(RayQueryInput) == 32);

struct RayQueryHit
{
    uint32_t found{};
    float distance{};
    uint32_t instance{};
    uint32_t geometry{};
    uint32_t primitive{};
    uint32_t material_id{};
    float barycentric[2]{};
};

static_assert(sizeof(RayQueryHit) == 32);

// Query result indices address LevelRayScene's batch and geometry tables.
// The caller reuses a descriptor slot only after its frame fence completes.
class RayQueryBatch
{
public:
    static constexpr uint32_t MaxGroupsX = 4096;

    ~RayQueryBatch()
    {
        destroy();
    }

    RayQueryBatch() = default;
    RayQueryBatch(const RayQueryBatch&) = delete;
    RayQueryBatch& operator=(const RayQueryBatch&) = delete;

    bool initialize(VkDevice device, PFN_vkGetDeviceProcAddr get, uint32_t frame_slots, VkPipelineCache cache, const BindlessTextureTable& textures,
        xr_string& error, nvrhi::IDevice* rhi = nullptr);
    bool record(VkCommandBuffer command, uint32_t frame_slot, const LevelRayScene& scene, const BufferResource& rays, const BufferResource& hits,
        uint32_t ray_count, xr_string& error) const;
    void destroy();

    bool ready() const
    {
        return bool(kernel_);
    }

private:
    VkDevice device_ = VK_NULL_HANDLE;
    FrameKernel kernel_;
    TableBinding texture_set_ = VK_NULL_HANDLE;
    uint32_t texture_capacity_{};
    FrameBindings sets_;
    PFN_vkUpdateDescriptorSets update_sets_{};
    PFN_vkCmdPipelineBarrier barrier_{};
};
} // namespace xray::render::vulkan
