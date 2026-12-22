#pragma once
#include "FrameKernel.h"

#include <cstdint>
#include <vulkan/vulkan.h>
#include "xrCommon/xr_string.h"

#include "RayQueryBatch.h"

namespace xray::render::vulkan
{
// std430 output: position_valid[3] is 1 for a reconstructed hit, 0 for a miss,
// and -1 for a hit with unavailable shading attributes.
struct RaySurface
{
    float position_valid[4]{};
    float normal[4]{};
    float uv[2]{};
    uint32_t material_id{ UINT32_MAX };
    uint32_t texture_slot{ UINT32_MAX }; // Index into GpuLevel::ray_diffuse_texture_names().
    float albedo[4]{ 1.f, 1.f, 1.f, 1.f };
    // metallic, roughness, AO, flags (bit 0 = packed PBR map, bit 1 = emissive)
    float pbr[4]{ 0.f, 1.f, 1.f, 0.f };
    float geometric_normal[4]{}; // Face normal oriented against the incoming ray.
};

static_assert(sizeof(RaySurface) == 96);

// The material table outlives the pass. Reuse descriptor slots only after
// the corresponding frame fence signals.
class RaySurfacePass
{
public:
    ~RaySurfacePass()
    {
        destroy();
    }

    RaySurfacePass() = default;
    RaySurfacePass(const RaySurfacePass&) = delete;
    RaySurfacePass& operator=(const RaySurfacePass&) = delete;
    bool initialize(VkDevice device, PFN_vkGetDeviceProcAddr get, uint32_t frame_slots, const VkPhysicalDeviceLimits& limits,
        const VkPhysicalDeviceDescriptorIndexingProperties& indexing, const BindlessTextureTable& textures, VkPipelineCache cache, xr_string& error,
        nvrhi::IDevice* rhi = nullptr);
    bool record(VkCommandBuffer command, uint32_t frame_slot, const LevelRayScene& scene, const BufferResource& rays, const BufferResource& hits,
        const BufferResource& surfaces, uint32_t count, xr_string& error) const;
    const BindlessTextureTable* material_textures() const { return m_material_textures; }
    void destroy();

private:
    VkDeviceSize m_max_storage_range{};
    const BindlessTextureTable* m_material_textures{};
    FrameKernel m_kernel;
    StreamingBindings m_sets;
    PFN_vkCmdPipelineBarrier m_barrier{};
};
} // namespace xray::render::vulkan
