#pragma once
#include "FrameKernel.h"
#include "xrCommon/xr_string.h"

#include "RaySurface.h"
#include "BindlessTextureTable.h"

namespace xray::render::vulkan
{
struct ReferencePathTraceParameters
{
    float sky[4]{};
    float sun_direction_distance[4]{};
    float sun_color[4]{};
    uint32_t dimensions[4]{};
    uint32_t control[4]{};
    float limits[4]{};
};

static_assert(sizeof(ReferencePathTraceParameters) == 96);

struct ReferencePathTraceHistoryCell
{
    float radiance_count[4]{};
    float position[3]{};
    uint32_t packed_normal{};
};

static_assert(sizeof(ReferencePathTraceHistoryCell) == 32);

class ReferencePathTracePass
{
public:
    ~ReferencePathTracePass()
    {
        destroy();
    }

    ReferencePathTracePass() = default;
    ReferencePathTracePass(const ReferencePathTracePass&) = delete;
    ReferencePathTracePass& operator=(const ReferencePathTracePass&) = delete;

    bool initialize(VkDevice device, PFN_vkGetDeviceProcAddr get, uint32_t frame_slots, VkDeviceSize max_storage_range, VkPipelineCache cache,
        const BindlessTextureTable& textures, VkDescriptorSetLayout projection_layout, xr_string& error, nvrhi::IDevice* rhi = nullptr);
    bool record(VkCommandBuffer command, uint32_t frame_slot, const LevelRayScene& scene, const BufferResource& primary_rays,
        const BufferResource& primary_surfaces, const BufferResource& previous_history, const BufferResource& next_history, const BufferResource& local_lights,
        TableBinding projection_set, VkImageView motion_view, VkSampler motion_sampler, const BufferResource& radiance,
        const ReferencePathTraceParameters& parameters, xr_string& error) const;
    void destroy();

private:
    VkDevice m_device{};
    VkDeviceSize m_max_storage_range{};
    FrameKernel m_kernel;
    TableBinding m_texture_set{};
    BindlessTextureTable m_projection_fallback;
    uint32_t m_texture_capacity{};
    FrameBindings m_sets;
    PFN_vkUpdateDescriptorSets m_update_sets{};
};
} // namespace xray::render::vulkan
