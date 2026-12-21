#pragma once
#include "GpuParticleDrawBindings.h"
#include "xrCommon/xr_string.h"
#include "FrameContext.h"
#include "ScenePassDispatch.h"

namespace xray::render::vulkan
{
// One graphics pipeline for one compatible render pass and blend/depth state.
// Material uniforms preserve the existing 256-byte Vulkan game ABI; only the
// 64-byte view-projection matrix uses push constants.
enum class ParticleTarget
{
    Default,
    Depth,
    Direct
};

class GpuParticleDrawPass
{
public:
    ~GpuParticleDrawPass()
    {
        destroy();
    }

    GpuParticleDrawPass() = default;
    GpuParticleDrawPass(const GpuParticleDrawPass&) = delete;
    GpuParticleDrawPass& operator=(const GpuParticleDrawPass&) = delete;
    bool initialize(VkDevice device, PFN_vkGetDeviceProcAddr get, const VkPhysicalDeviceLimits& limits, VkRenderPass render_pass,
        VkDescriptorSetLayout material_layout, VkDescriptorSetLayout particle_layout, VkShaderModule vertex, VkShaderModule fragment,
        const ScenePassDispatch& scene_api, uint32_t blend, bool hud, bool gbuffer, xr_string& error, VkDescriptorSetLayout scene_layout = VK_NULL_HANDLE,
        VkSampleCountFlagBits gbuffer_samples = VK_SAMPLE_COUNT_1_BIT, bool velocity = false, bool transparent_velocity = false,
        nvrhi::IBindingLayout* owned = nullptr, ParticleTarget target = ParticleTarget::Default);
    bool record(const FrameRecordingContext& frame, const GpuParticleDrawBindings& bindings, const GpuParticleBuffers& buffers, VkDescriptorSet material,
        VkDescriptorBufferInfo camera, VkDescriptorBufferInfo material_params, uint32_t descriptor_slot, uint32_t bucket, const void* view_projection,
        xr_string& error, VkDescriptorSet scene = VK_NULL_HANDLE, VkDescriptorBufferInfo lighting = {}) const;
    void destroy();

private:
    VkDevice device_{};
    VkRenderPass render_pass_{};
    VkPipelineLayout layout_{};
    VkPipeline pipeline_{};
    bool has_scene_{};
    bool velocity_{};
    VkSampleCountFlagBits samples_{ VK_SAMPLE_COUNT_1_BIT };
    ScenePassDispatch api_{};
    PFN_vkCmdBindPipeline bind_pipeline_{};
    PFN_vkCmdBindDescriptorSets bind_sets_{};
    PFN_vkCmdSetViewport viewport_{};
    PFN_vkCmdSetScissor scissor_{};
    PFN_vkCmdPushConstants push_{};
    PFN_vkCmdDrawIndirect draw_{};
};
} // namespace xray::render::vulkan
