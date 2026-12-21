#pragma once
#include "GpuParticleDrawPass.h"
#include "xrCommon/xr_string.h"
#include "GpuParticleUniforms.h"
#include "GpuParticleCompute.h"
#include "xrCommon/xr_vector.h"
#include "xrCommon/xr_unordered_map.h"
#include "xrCommon/xr_smart_pointers.h"
#include <memory>

namespace xray::render::vulkan
{
// Per-frame descriptor sets and uniforms cannot be reused until the frame fence
// completes. Pipelines are retained until reset after all submitted work ends.
class GpuParticleGraphics
{
public:
    bool initialize(VkDevice device, PFN_vkGetDeviceProcAddr get, const VkPhysicalDeviceLimits& limits, const VkPhysicalDeviceMemoryProperties& memory,
        const BufferResourceDispatch& dispatch, VkDescriptorSetLayout material_layout, const ScenePassDispatch& scene_api, uint32_t frames,
        uint32_t draws_per_frame, GpuParticleCompute::Source source, xr_string& error, VkSampleCountFlagBits gbuffer_samples = VK_SAMPLE_COUNT_1_BIT,
        VkRenderPass velocity_render_pass = VK_NULL_HANDLE, VkDescriptorSetLayout gbuffer_layout = VK_NULL_HANDLE);

    VkDescriptorSetLayout particle_layout() const
    {
        return bindings_.layout();
    }

    bool begin_frame(uint32_t frame, xr_string& error);
    bool record(const FrameRecordingContext& frame, const GpuParticleBuffers& buffers, VkDescriptorSet material, const xr_string& fragment, uint32_t blend,
        bool hud, bool gbuffer, const GpuParticleDrawParams& camera, const float* material_constants, const float* mvp, xr_string& error,
        VkDescriptorSetLayout scene_layout = VK_NULL_HANDLE, VkDescriptorSet scene = VK_NULL_HANDLE, ParticleTarget target = ParticleTarget::Default,
        VkDescriptorBufferInfo lighting = {});
    bool record_velocity(const FrameRecordingContext& frame, const GpuParticleBuffers& buffers, VkDescriptorSet material, const GpuParticleDrawParams& camera,
        const float* material_constants, const float* current_mvp, const float* previous_mvp, bool transparent, xr_string& error);
    void clear_pipelines(); // Caller must wait for GPU idle first.
    void rebind_gbuffer_samples(VkSampleCountFlagBits samples);
    void destroy(); // Caller must wait for GPU idle first.

    ~GpuParticleGraphics()
    {
        destroy();
    }

private:
    struct Page
    {
        GpuParticleUniforms uniforms;
        GpuParticleDrawBindings bindings;
    };

    struct Slot
    {
        GpuParticleUniforms uniforms;
        xr_vector<xr_unique_ptr<Page>> overflow;
        uint32_t draws{};
    };

    struct Draw
    {
        const GpuParticleDrawBindings* bindings{};
        VkDescriptorBufferInfo camera{}, material{};
        uint32_t descriptor{};
    };

    bool allocate_draw(uint32_t frame, const GpuParticleDrawParams& camera, const float* constants, Draw& draw, xr_string& error);
    VkPhysicalDeviceMemoryProperties memory_{};
    BufferResourceDispatch dispatch_{};
    VkDevice device_{};
    PFN_vkGetDeviceProcAddr get_{};
    VkPhysicalDeviceLimits limits_{};
    VkDescriptorSetLayout material_layout_{}, gbuffer_layout_{};
    ScenePassDispatch api_{};
    uint32_t draws_per_frame_{};
    VkSampleCountFlagBits gbuffer_samples_{ VK_SAMPLE_COUNT_1_BIT };
    GpuParticleCompute::Source source_;
    GpuParticleDrawBindings bindings_;
    xr_vector<xr_unique_ptr<Slot>> slots_;
    xr_unordered_map<xr_string, xr_unique_ptr<GpuParticleDrawPass>> pipelines_;
    GpuParticleDrawPass velocity_opaque_, velocity_transparent_;
};
} // namespace xray::render::vulkan
