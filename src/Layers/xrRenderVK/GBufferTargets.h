#pragma once

#include "GBufferTrial.h"
#include "xrCommon/xr_string.h"
#include "FrameImagePool.h"
#include "xrCommon/xr_vector.h"

namespace xray::render::vulkan
{
class SunShadowTargets;
class GameShaderResources;

struct GBufferMsaaConfig
{
    VkSampleCountFlagBits samples{ VK_SAMPLE_COUNT_1_BIT };
    VkResolveModeFlagBits depth_resolve{ VK_RESOLVE_MODE_NONE };
    VkResolveModeFlagBits stencil_resolve{ VK_RESOLVE_MODE_NONE };
    PFN_vkCreateRenderPass2 create_render_pass{};
};

// Queries the actual attachment format/usage combinations and chooses the
// highest supported count no greater than the request. The caller must have
// enabled Vulkan 1.2 or the equivalent render-pass/depth-resolve extensions.
bool negotiate_gbuffer_msaa(VkPhysicalDevice physical, const VkPhysicalDeviceProperties& properties, VkFormat color_format, VkFormat depth_format,
    VkSampleCountFlagBits requested, PFN_vkGetPhysicalDeviceImageFormatProperties image_properties,
    const VkPhysicalDeviceDepthStencilResolveProperties& resolve_properties, PFN_vkCreateRenderPass2 create_render_pass, GBufferMsaaConfig& result,
    xr_string& error, VkFormat scene_color_format = VK_FORMAT_UNDEFINED);

// Only compare measurements for the same level and lighting workload.
// Attachment format, extent, sample count and device are checked separately.
struct GBufferScenePlan
{
    GBufferInput input{};
    uint64_t workload{};

    static GBufferScenePlan describe(VkFormat format, VkSampleCountFlagBits samples, uint64_t level, uint32_t consumers, const SunShadowUniform& shadow,
        const DeferredLight& light, const WeatherLighting* weather)
    {
        const auto input = GBufferInput::describe(format, samples, consumers, shadow, weather ? weather->sun_color_blend : light.color);
        if (!input.compatible())
            return {};
        uint64_t signature = level;
        const auto mix = [&](uint32_t value)
        {
            signature ^= uint64_t(value) + 0x9e3779b97f4a7c15ull + (signature << 6) + (signature >> 2);
        };
        mix(consumers);
        mix(weather != nullptr);
        mix(weather ? weather->shared_textures : 0);
        mix(shadow.rain_params[0] > 1e-4f);
        return { input, signature };
    }
};

struct GBufferCombineRequest
{
    GBufferInput input{};
    GBufferPassMeasurement measurement{};
    uint64_t workload{};
    // Borrowed scene color views in swapchain order. They must outlive the targets.
    xr_vector<VkImageView> outputs;
    GBufferQueries* queries{};
};

// Offscreen target triplets are indexed by the acquired swapchain image, so
// their reuse follows FrameContext's image fences. Destroy after GPU idle and
// before destroying the device, command pool or DeferredPass descriptor pool.
class GBufferTargets
{
public:
    GBufferTargets() = default;

    ~GBufferTargets()
    {
        destroy();
    }

    GBufferTargets(const GBufferTargets&) = delete;
    GBufferTargets& operator=(const GBufferTargets&) = delete;

    bool initialize(VkPhysicalDevice physical_device, VkDevice device, VkExtent2D extent, uint32_t image_count, VkFormat depth_format,
        const VkPhysicalDeviceMemoryProperties& memory, const FrameDispatch& dispatch, PFN_vkCreateSampler create_sampler, PFN_vkDestroySampler destroy_sampler,
        xr_string& error,
        // The pool outlives these targets. Destroy targets after GPU idle and
        // before resetting the pool or destroying its Vulkan device.
        FrameImagePool* image_pool = nullptr, bool enable_depth_readback = false, const GBufferMsaaConfig* msaa = nullptr,
        const FrameImageSharing* sharing = nullptr, bool enable_pass_begin_probe = false, const GBufferCombineRequest* combine = nullptr);
    // Forward+ produces only depth and its shader-readable snapshot.
    bool initialize_forward_depth(VkPhysicalDevice physical_device, VkDevice device, VkExtent2D extent, uint32_t image_count, VkFormat depth_format,
        const VkPhysicalDeviceMemoryProperties& memory, const FrameDispatch& dispatch, PFN_vkCreateSampler create_sampler, PFN_vkDestroySampler destroy_sampler,
        xr_string& error, FrameImagePool* image_pool = nullptr, bool enable_depth_readback = false, const GBufferMsaaConfig* msaa = nullptr,
        const FrameImageSharing* sharing = nullptr);

    bool depth_only() const
    {
        return m_depth_only;
    }

    // Recheck the live consumers before selecting geometry and lighting pipelines.
    VkRenderPass trial_pass(const GBufferScenePlan& plan) const;
    bool profile(const FrameRecordingContext& frame, const GBufferScenePlan& plan, const float* matrix, GBufferPassMeasurement& decision);
    VkRenderPass combined_pass(const GBufferInput& input, uint64_t workload) const;
    bool begin_combined(const FrameRecordingContext& frame, FrameRecordingContext& geometry_frame, const GBufferInput& input, uint64_t workload,
        bool sample_load = false) const;
    bool bind_lighting(DeferredPass& pass, xr_string& error);
    void bind_sun_shadow(DeferredPass& pass, const SunShadowTargets& shadow);
    void bind_rain_shadow(DeferredPass& pass, const SunShadowTargets& shadow);
    void prepare_combined_lighting(FrameContext& frame, DeferredPass& pass, GameShaderResources& resources, PFN_vkGetDeviceProcAddr get,
        const SunShadowTargets& sun, const SunShadowTargets& rain);
    void release_lighting(DeferredPass& pass);
    bool begin(const FrameRecordingContext& frame, FrameRecordingContext& geometry_frame, bool sample_load = false, bool secondary = false) const;

    VkFramebuffer framebuffer(uint32_t image) const
    {
        return image < m_targets.size() ? m_targets[image].framebuffer : VK_NULL_HANDLE;
    }

    void end(VkCommandBuffer command) const;
    // Returns the render-pass attachments in declaration order: the three
    // multisampled colors and depth followed by their resolved attachments,
    // or the four single-sample attachments when MSAA is disabled.
    uint32_t graph_attachment_count() const;
    VkImage graph_attachment_image(uint32_t image_index, uint32_t attachment_index) const;
    VkImageAspectFlags graph_attachment_aspect(uint32_t attachment_index) const;
    bool lighting_samples_attachment(uint32_t attachment_index) const;
    bool depth_copy_needed(uint32_t image_index, bool geometry_depth_is_clear) const;
    bool copy_depth(const FrameRecordingContext& frame, bool geometry_depth_is_clear = false, ImageUse source_use = ImageUse::DepthStencilProduced) const;
    void invalidate_sampled_depth();
    bool copy_scene_depth(const FrameRecordingContext& frame) const;
    bool record_depth_copy(VkCommandBuffer command, uint32_t image_index) const;
    VkDescriptorSet lighting_set(uint32_t image_index) const;
    VkDescriptorSet multisampled_lighting_set(uint32_t image_index) const;
    // Valid after geometry. The MSAA resolve is in shader-read-only layout.
    // Single-sample geometry depth is in depth-stencil-read-only layout.
    VkImageView depth_view(uint32_t image_index) const;
    VkImage depth_image(uint32_t image_index) const;
    // The MSAA scene pass writes a separate depth copy so lighting can sample
    // the original multisampled G-buffer depth in the same frame.
    VkImageView scene_depth_view(uint32_t image_index) const;
    VkImage scene_depth_image(uint32_t image_index) const;
    // Geometry snapshot in shader-read-only layout, independent of forward depth writes.
    VkImageView sampled_depth_view(uint32_t image_index) const;
    VkImage sampled_depth_image(uint32_t image_index) const;
    // Available after the geometry pass in SHADER_READ_ONLY_OPTIMAL layout.
    VkImageView albedo_view(uint32_t image_index) const;
    VkImage albedo_image(uint32_t image_index) const;
    VkImageView normal_view(uint32_t image_index) const;
    VkImage normal_image(uint32_t image_index) const;
    VkImageView surface_view(uint32_t image_index) const;
    VkImage surface_image(uint32_t image_index) const;

    VkSampler sampler() const
    {
        return m_sampler;
    }

    const FrameImageSharing& image_sharing() const
    {
        return m_sharing;
    }

    VkRenderPass render_pass() const
    {
        return m_pass;
    }

    VkSampleCountFlagBits samples() const
    {
        return m_samples;
    }

    void destroy();

private:
    bool initialize_targets(VkPhysicalDevice physical_device, VkDevice device, VkExtent2D extent, uint32_t image_count, VkFormat depth_format,
        const VkPhysicalDeviceMemoryProperties& memory, const FrameDispatch& dispatch, PFN_vkCreateSampler create_sampler, PFN_vkDestroySampler destroy_sampler,
        xr_string& error, FrameImagePool* image_pool, bool enable_depth_readback, const GBufferMsaaConfig* msaa, const FrameImageSharing* sharing,
        bool enable_pass_begin_probe, const GBufferCombineRequest* combine, bool depth_only = false);
    bool begin_pass(const FrameRecordingContext& frame, FrameRecordingContext& geometry_frame, bool sample_load, bool combined, bool secondary = false) const;
    static constexpr size_t MULTISAMPLED_DEPTH_ATTACHMENT = 3;

    struct Attachment
    {
        VkImage image{};
        VkDeviceMemory memory{};
        VkImageView view{};
    };

    struct Target
    {
        Attachment albedo, normal, surface, depth, sampled_depth, scene_depth;
        std::array<Attachment, 4> multisampled;
        VkFramebuffer framebuffer{}, combined_framebuffer{};
        VkImageView combined_output{};
        VkDescriptorSet lighting{}, multisampled_lighting{};
        mutable bool sampled_depth_clear{};
    };

    bool create_attachment(VkFormat format, VkImageUsageFlags usage, VkImageAspectFlags aspect, Attachment& attachment, xr_string& error,
        VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT);

    VkDevice m_device{};
    VkExtent2D m_extent{};
    VkFormat m_depth_format{ VK_FORMAT_UNDEFINED };
    VkSampleCountFlagBits m_samples{ VK_SAMPLE_COUNT_1_BIT };
    GBufferPassCache m_passes;
    VkRenderPass m_pass{}, m_combined_pass{};
    GBufferPassKey m_base_key{};
    bool m_depth_only{};
    GBufferPassMeasurement m_measurement{};
    GBufferQueries* m_queries{};
    GBufferTrial m_trial{};
    enum class QueryPhase
    {
        Reset,
        Ready,
        Pending,
        Finished
    };
    QueryPhase m_phase{ QueryPhase::Reset };
    uint32_t m_query_frame{ UINT32_MAX };
    bool m_trial_candidate{};
    VkRenderPass m_explicit_clear_pass{};
    VkSampler m_sampler{};
    VkPhysicalDeviceMemoryProperties m_memory{};
    FrameDispatch m_vk{};
    PFN_vkDestroySampler m_destroy_sampler{};
    FrameImagePool* m_image_pool{};
    FrameImageSharing m_sharing{};
    xr_vector<Target> m_targets;
};
} // namespace xray::render::vulkan
