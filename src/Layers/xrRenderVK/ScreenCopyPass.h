#pragma once

#include "FrameContext.h"
#include "FrameBindings.h"
#include "ScenePassDispatch.h"
#include "xrCommon/xr_smart_pointers.h"

#include <vulkan/vulkan.h>

#include "xrCommon/xr_string.h"

namespace xray::render::vulkan
{
struct ScreenCopyPage;

struct ScreenCopyDispatch : ScenePassDispatch
{
    // Dispatch copies for HDR and presentation share the same allocation.
    xr_shared_ptr<ScreenCopyPage> page;
    bool reserve(VkDevice device, uint32_t count, xr_string& error);
    size_t remaining() const;
};

struct PostProcessConstants
{
    float grade[4]{ 1.f, 1.f, 1.f, 0.f };
    float tint[4]{ 1.f, 1.f, 1.f, 0.f };               // w is projected DOF focus depth
    float add[4]{};                                    // w is DOF strength
    float gray_weights[4]{ .333f, .333f, .333f, 0.f }; // w enables GPU temporal exposure
    float effect[4]{};                                 // Blur, duality and grayscale; auxiliary passes reuse the slots as needed.
    float noise[4]{};                                  // intensity, grain, fps, elapsed time
    float color_map[4]{};                              // influence, interpolation, middle gray, FXAA + 2 * cubic upscale
    float bloom[4]{ 0.14f, 0.72f, 4.f, 0.12f };        // intensity, threshold, upsample radius, soft knee
};

static_assert(sizeof(PostProcessConstants) <= 128);

bool load_screen_copy_dispatch(VkDevice device, PFN_vkGetDeviceProcAddr get_device_proc, ScreenCopyDispatch& dispatch, xr_string& error);

// Shader set 0 must use binding 0 as a sampled image and binding 1 as a
// sampler. Keep both resources and the pass alive until submitted frames finish.
class ScreenCopyPass
{
public:
    ScreenCopyPass() = default;
    ~ScreenCopyPass();
    ScreenCopyPass(const ScreenCopyPass&) = delete;
    ScreenCopyPass& operator=(const ScreenCopyPass&) = delete;

    bool initialize(VkDevice device, VkRenderPass render_pass, VkImageView source_view, VkSampler sampler, VkShaderModule vertex_shader,
        VkShaderModule fragment_shader, const ScreenCopyDispatch& dispatch, xr_string& error, bool additive = false, bool specialize_reconstruction = false);
    // Returns whether the optional specialization was used.
    bool record(const FrameRecordingContext& frame, bool allow_lean = false) const;
    bool set_source_view(VkImageView source);

    void set_constants(const PostProcessConstants& constants)
    {
        m_constants = constants;
        // A negative scale selects the game texture without expanding the push constant range.
        if (m_noise_view && constants.noise[0] > 0.f)
            m_constants.noise[1] = -constants.noise[1];
    }

    // The HDR10 output shader interprets the first four push constants as
    // display calibration instead of postprocess grading values.
    // pattern: 0 disabled, 1 full screen, 2 compact while controls are open.
    void set_hdr_calibration(float paper_white, float peak, float black, int pattern);
    void set_color_maps(VkImageView first, VkImageView second, VkImageView noise);
    void set_bloom_view(VkImageView bloom);
    void set_exposure_view(VkImageView exposure, VkSampler sampler);
    void set_depth_view(VkImageView depth, VkSampler sampler);
    void set_motion_view(VkImageView motion);
    static void record_callback(const FrameRecordingContext& frame, void* user_data);
    void destroy();

private:
    VkDevice m_device = VK_NULL_HANDLE;
    VkRenderPass m_render_pass = VK_NULL_HANDLE;
    ScenePassDispatch m_vk{};
    xr_shared_ptr<ScreenCopyPage> m_page;
    nvrhi::IBindingSet* m_owner{};
    VkDescriptorSet m_descriptor_set = VK_NULL_HANDLE;
    VkImageView m_source_view = VK_NULL_HANDLE;
    VkImageView m_noise_view = VK_NULL_HANDLE;
    PostProcessConstants m_constants{};
    VkPipelineLayout m_pipeline_layout = VK_NULL_HANDLE;
    VkPipeline m_pipeline = VK_NULL_HANDLE;
    VkPipeline m_bilinear_pipeline = VK_NULL_HANDLE;
    VkPipeline m_lean_pipeline = VK_NULL_HANDLE;
    VkPipeline m_lean_bilinear_pipeline = VK_NULL_HANDLE;
};
} // namespace xray::render::vulkan
