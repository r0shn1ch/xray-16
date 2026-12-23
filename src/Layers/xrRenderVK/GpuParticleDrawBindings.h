#pragma once
#include "FrameBindings.h"
#include "xrCommon/xr_string.h"
#include "GpuParticleBuffers.h"
#include <array>

namespace xray::render::vulkan
{
struct GpuParticleDrawParams
{
    std::array<float, 4> camera_top{}, camera_right{}, camera_direction{}, eye_position{};
    uint32_t bucket{};
    float padding[3]{};
    std::array<float, 4> water_origin{}, water_normal{};
    std::array<float, 4> screen{};
};

static_assert(sizeof(GpuParticleDrawParams) == 128);

// Set 1 is reserved for particle buffers; set 0 remains the game material.
// A separate set and uniform range are required per in-flight draw bucket.
class GpuParticleDrawBindings
{
public:
    ~GpuParticleDrawBindings()
    {
        destroy();
    }

    GpuParticleDrawBindings() = default;
    GpuParticleDrawBindings(const GpuParticleDrawBindings&) = delete;
    GpuParticleDrawBindings& operator=(const GpuParticleDrawBindings&) = delete;
    bool initialize(VkDevice device, PFN_vkGetDeviceProcAddr get, const VkPhysicalDeviceLimits& limits, uint32_t slots, xr_string& error,
        nvrhi::IDevice* rhi = nullptr);
    bool bind(VkCommandBuffer command, VkPipelineLayout pipeline_layout, uint32_t slot, const GpuParticleBuffers& buffers, VkDescriptorBufferInfo params,
        VkDescriptorBufferInfo material_params, xr_string& error, VkDescriptorBufferInfo lighting = {}) const;

    VkDescriptorSet set(uint32_t slot) const
    {
        return slot < m_sets.size() ? m_sets[slot] : VK_NULL_HANDLE;
    }

    VkDescriptorSetLayout layout() const
    {
        return m_sets.pipelineLayoutBinding();
    }

    nvrhi::IBindingLayout* ownedLayout() const
    {
        return m_sets.ownedLayout();
    }

    void destroy();

private:
    VkDevice m_device{};
    StreamingBindings m_sets;
    VkDeviceSize m_max_storage{}, m_max_uniform{}, m_uniform_alignment{};
    PFN_vkCmdBindDescriptorSets m_bind{};
};
} // namespace xray::render::vulkan
