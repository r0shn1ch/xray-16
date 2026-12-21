#pragma once
#include "BufferResource.h"
#include "xrCommon/xr_string.h"
#include "LightGridDepth.h"
#include "FrameKernel.h"
#include "ScenePass.h"
#include "ShaderModule.h"
#include "LocalShadowTargets.h"
#include "xrCommon/xr_vector.h"
#include <array>

namespace xray::render::vulkan
{
// Point lights without shadows share one G-buffer read per pixel. Compute
// builds conservative tile lists; shadowed/projected lights retain their path.
class LightGrid
{
public:
    static constexpr uint32_t TILE_SIZE = XRAY_VK_LIGHT_TILE_SIZE;
    static_assert(LOCAL_LIGHT_CAPACITY <= 64);

    ~LightGrid()
    {
        destroy();
    }

    struct Counters
    {
        uint32_t occupied{}, entries{}, tested{}, contributing{};
    };

    bool read_counters(uint32_t slot, uint32_t image, Counters& counters, xr_string& error);
    bool initialize(VkDevice device, PFN_vkGetDeviceProcAddr get, VkRenderPass pass, VkDescriptorSetLayout gbuffer,
        const VkPhysicalDeviceMemoryProperties& memory, const BufferResourceDispatch& buffers, const ScenePassDispatch& graphics,
        const ShaderModuleDispatch& shaders, PFN_vkCmdPipelineBarrier barrier, xr_string& error, VkRenderPass color_lighting_pass = VK_NULL_HANDLE,
        bool profile = false);
    bool prepare(const FrameRecordingContext& frame, const xr_vector<LocalLightUniform>& lights, const xr_vector<VkRect2D>& scissors, xr_string& error,
        bool sample = false, LightGridDepth depth = {}, uint32_t max_storage_range = UINT32_MAX);
    bool record(const FrameRecordingContext& frame, VkDescriptorSet gbuffer) const;
    bool contains(uint32_t image, uint32_t light) const;
    uint32_t count(uint32_t image) const;

    void discard_frame(uint32_t image)
    {
        if (image < m_images.size())
        {
            m_images[image].count = 0;
            m_images[image].mask = 0;
        }
    }

    void destroy();

private:
    struct Image
    {
        BufferResource lights, tiles, counters;
        uint32_t profile_slot{ UINT32_MAX };
        VkExtent2D extent{};
        uint64_t mask{};
        uint32_t count{};
        bool tiles_ready{}, counters_bound{};
    };

    VkDevice m_device{};
    FrameBindings m_sets;
    VkPipelineLayout m_layout{};
    VkPipeline m_profile{}, m_color_profile{};
    VkPipeline m_shade{}, m_color_shade{};
    FrameKernel m_cull;
    PFN_vkCmdPipelineBarrier m_barrier{};
    ScenePassDispatch m_vk{};
    VkPhysicalDeviceMemoryProperties m_memory{};
    BufferResourceDispatch m_buffers{};
    std::array<Image, 16> m_images{};
};
} // namespace xray::render::vulkan
