#pragma once
#include "BufferResource.h"
#include "LightGridDepth.h"
#include "ScenePass.h"
#include "ShaderModule.h"
#include "LocalShadowTargets.h"
#include <array>

namespace xray::render::vulkan
{
// Point lights without shadows share one G-buffer read per pixel. Compute
// builds conservative tile lists; shadowed/projected lights retain their path.
class LightGrid
{
  public:
    static constexpr uint32_t TileSize = XRAY_VK_LIGHT_TILE_SIZE;
    static_assert(LocalLightCapacity <= 64);
    ~LightGrid()
    {
        destroy();
    }
    struct Counters
    {
        uint32_t occupied{}, entries{}, tested{}, contributing{};
    };
    bool read_counters(uint32_t slot, uint32_t image, Counters& counters, std::string& error);
    bool initialize(VkDevice device, PFN_vkGetDeviceProcAddr get, VkRenderPass pass, VkDescriptorSetLayout gbuffer,
                    const VkPhysicalDeviceMemoryProperties &memory, const BufferResourceDispatch &buffers,
                    const ScenePassDispatch &graphics, const ShaderModuleDispatch &shaders,
                    PFN_vkCmdPipelineBarrier barrier, std::string &error,
                    VkRenderPass color_lighting_pass = VK_NULL_HANDLE, bool profile = false);
    bool prepare(const FrameRecordingContext &frame, const std::vector<LocalLightUniform> &lights,
                 const std::vector<VkRect2D> &scissors, std::string &error, bool sample = false,
                 LightGridDepth depth = {}, uint32_t max_storage_range = UINT32_MAX);
    bool record(const FrameRecordingContext &frame, VkDescriptorSet gbuffer) const;
    bool contains(uint32_t image, uint32_t light) const;
    uint32_t count(uint32_t image) const;
    void discard_frame(uint32_t image)
    {
        if (image < images_.size())
        {
            images_[image].count = 0;
            images_[image].mask = 0;
        }
    }
    void destroy();

  private:
    struct Image
    {
        BufferResource lights, tiles, counters;
        uint32_t profile_slot{UINT32_MAX};
        VkDescriptorSet set{};
        VkExtent2D extent{};
        uint64_t mask{};
        uint32_t count{};
        bool tiles_ready{};
    };
    VkDevice device_{};
    VkDescriptorSetLayout set_layout_{};
    VkPipelineLayout layout_{};
    VkDescriptorPool pool_{};
    VkPipeline profile_{}, color_profile_{};
    VkPipeline cull_{}, shade_{}, color_shade_{};
    PFN_vkCmdDispatch dispatch_{};
    PFN_vkCmdPipelineBarrier barrier_{};
    ScenePassDispatch vk_{};
    VkPhysicalDeviceMemoryProperties memory_{};
    BufferResourceDispatch buffers_{};
    std::array<Image, 16> images_{};
};
} // namespace xray::render::vulkan
