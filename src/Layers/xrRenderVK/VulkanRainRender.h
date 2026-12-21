#pragma once

#include "Include/xrRender/RainRender.h"
#include "BufferResource.h"
#include "DetailAssets.h"
#include "FrameContext.h"
#include "xrCommon/xr_vector.h"

#include <array>

namespace xray::render::vulkan
{
class VulkanGameDevice;

class VulkanRainRender final : public IRainRender
{
public:
    explicit VulkanRainRender(VulkanGameDevice& device) : device_(device) {}

    ~VulkanRainRender() override;
    void Copy(IRainRender& source) override;
    void Render(CEffect_Rain& owner) override;

    const Fsphere& GetDropBounds() const override
    {
        return drop_bounds_;
    }

    bool record(const FrameRecordingContext& frame, std::string& error);

private:
    struct FrameBuffers
    {
        BufferResource vertices, indices, texcoords;
        size_t impact_capacity{};
        VkIndexType index_type{ VK_INDEX_TYPE_UINT16 };
    };

    void quad(const Fvector& a, const Fvector& b, const Fvector& right, float width);
    void load_splash();
    bool ensure(BufferResource& resource, size_t bytes, VkBufferUsageFlags usage, std::string& error);
    bool prepare_geometry(FrameBuffers& buffers, std::string& error);
    VulkanGameDevice& device_;
    Fsphere drop_bounds_{
        { 0.f, 0.f, 0.f },
        .6f
    };
    std::array<FrameBuffers, FrameContext::FramesInFlight> frames_{};
    xr_vector<RainVertex> vertices_;
    VkDescriptorSet material_{};
    DetailPrototype splash_;
    VkDescriptorSet splash_material_{};
    uint32_t streak_count_{}, impact_count_{};
    float tint_[4]{};
    bool splash_loaded_{};
    float mvp_[16]{};
};
} // namespace xray::render::vulkan
