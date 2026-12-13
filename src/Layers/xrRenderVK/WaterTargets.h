#pragma once

#include "FrameContext.h"
#include "BufferResource.h"
#include "WaterVisibility.h"
#include "WaterWaveUpload.h"
#include "WaterReflectionMath.h"
#include "MemoryBudget.h"

namespace xray::render::vulkan
{
struct alignas(16) WaterSceneUniform
{
    float view_projection[16]{};
    float inverse_view_projection[16]{};
    float camera_position[4]{};
    float fog_plane[4]{0.f, 0.f, 0.f, 1.f};
    float fog_color[3]{};
    float environment_blend{};
    float reflection_projection[16]{};
    float reflection_params[4]{}; // plane height, valid capture
};
static_assert(sizeof(WaterSceneUniform) == 256);
constexpr size_t WaterUniformRange = sizeof(WaterSceneUniform) + 16 + sizeof(WaterWaveUpload::layers);
static_assert(WaterUniformRange <= 16384);
static_assert(sizeof(WaterWaveUpload::Layer) == 16 + 450 * 16);
// The opaque snapshot serves water refraction. After
// transparent world rendering, particles reuse that snapshot and the field image.
class WaterTargets
{
public:
    WaterWaveUpload wave_upload_;
    ~WaterTargets() { destroy(); }
    VkExtent2D reflection_extent() const { return reflection_extent_; }
    bool initialize(VkPhysicalDevice physical, VkDevice device, VkFormat format, VkExtent2D extent, uint32_t count,
        const VkPhysicalDeviceMemoryProperties& memory, const FrameDispatch& dispatch,
        const BufferResourceDispatch& buffers, std::string& error, bool refraction_only = false,
        FrameImagePool* image_pool = nullptr, VkRenderPass mask_pass = VK_NULL_HANDLE,
        const std::vector<VkImageView>& depth_views = {});
    bool write_uniform(uint32_t index, const WaterSceneUniform& value, std::string& error);
    bool initialize_reflection(VkFormat depth_format, std::string& error, const MemoryBudget& budget = {});
    enum class ReflectionUpdate { Reuse, Full, Background, Models };
    const WaterVisibility& prepare_visibility(const FrameRecordingContext& frame, size_t surfaces, uint64_t revision)
    {
        visibility_.prepare(device_, vk_, frame, surfaces, revision);
        return visibility_;
    }
    std::optional<float> previous_plane(uint64_t revision) const
    {
        if (reflection_valid_ && reflection_revision_ == revision) return reflection_height_;
        return std::nullopt;
    }
    ReflectionUpdate reflection_view(const WaterSceneUniform& scene,
        float height, uint64_t revision, bool visible, const std::array<float, 12>& light,
        float (&projection)[16]);
    void no_reflection_plane() { visibility_.invalidate(); }
    WaterVisibility* visibility() { return reflection_pass_ ? &visibility_ : nullptr; }
    void use_reflection(WaterSceneUniform& scene, float height, uint64_t revision) const;
    void begin_reflection(const FrameRecordingContext& frame, FrameRecordingContext& reflection,
        ReflectionUpdate update) const;
    void end_reflection(const FrameRecordingContext& frame, const WaterSceneUniform& scene,
        const float (&projection)[16], float height, uint64_t revision, const std::array<float, 12>& light);
    void invalidate_reflection();
    void initialize_reflection_sample(const FrameRecordingContext& frame);
    void destroy_reflection();
    VkRenderPass reflection_pass() const { return reflection_pass_; }
    VkImageView reflection_image() const { return reflection_color_.view; }
    bool capture(VkCommandBuffer command, VkImage source, uint32_t index);
    bool capture_distortion(VkCommandBuffer command, VkImage source, uint32_t index);
    VkFramebuffer distortion_framebuffer(uint32_t index) const;
    void finish_distortion_field(VkCommandBuffer command, uint32_t index) const;
    VkImageView refraction(uint32_t index) const;
    VkImageView distortion_field(uint32_t index) const;
    VkBuffer uniform(uint32_t index) const;
    void destroy();

private:
    struct Image
    {
        VkImage image{};
        VkDeviceMemory memory{};
        VkImageView view{};
    };
    struct Target
    {
        Image refraction, field;
        BufferResource constants;
        VkFramebuffer mask_framebuffer{};
    };
    bool make_image(Image& image, std::string& error, bool attachment = false);
    bool make_image(Image& image, VkFormat format, VkExtent2D extent, VkImageUsageFlags usage,
        VkImageAspectFlags aspect, std::string& error);
    void release_image(Image& image);
    bool capture_images(VkCommandBuffer command, VkImage source, uint32_t index, bool distortion);
    bool can_cache_reflection(VkFormat depth_format, const MemoryBudget& budget) const;
    bool create_reflection_targets(VkFormat depth_format, bool cache, std::string& error);
    void restore_background(VkCommandBuffer command) const;
    VkPhysicalDevice physical_{};
    VkDevice device_{};
    VkFormat format_{VK_FORMAT_UNDEFINED};
    VkExtent2D extent_{};
    VkPhysicalDeviceMemoryProperties memory_{};
    FrameDispatch vk_{};
    FrameImagePool* image_pool_{};
    std::vector<Target> targets_;
    VkRenderPass reflection_pass_{};
    VkFramebuffer reflection_framebuffer_{};
    VkExtent2D reflection_extent_{};
    Image reflection_color_, reflection_depth_;
    VkRenderPass background_pass_{}, models_pass_{};
    VkFramebuffer background_framebuffer_{};
    Image background_color_, background_depth_;
    WaterVisibility visibility_;
    std::array<float, 12> reflection_light_{};
    float reflection_projection_[16]{}, reflection_eye_[3]{}, reflection_camera_[16]{};
    float reflection_height_{};
    uint64_t reflection_revision_{};
    bool reflection_valid_{}, reflection_initialized_{};
};
}
