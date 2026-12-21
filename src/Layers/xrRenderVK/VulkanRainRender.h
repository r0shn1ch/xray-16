#pragma once

#include "Include/xrRender/RainRender.h"
#include "xrCommon/xr_string.h"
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
    explicit VulkanRainRender(VulkanGameDevice& device) : m_device(device) {}

    ~VulkanRainRender() override;
    void Copy(IRainRender& source) override;
    void Render(CEffect_Rain& owner) override;

    const Fsphere& GetDropBounds() const override
    {
        return m_drop_bounds;
    }

    bool record(const FrameRecordingContext& frame, xr_string& error);

private:
    struct FrameBuffers
    {
        BufferResource vertices, indices, texcoords;
        size_t impact_capacity{};
        VkIndexType index_type{ VK_INDEX_TYPE_UINT16 };
    };

    void quad(const Fvector& a, const Fvector& b, const Fvector& right, float width);
    void load_splash();
    bool ensure(BufferResource& resource, size_t bytes, VkBufferUsageFlags usage, xr_string& error);
    bool prepare_geometry(FrameBuffers& buffers, xr_string& error);
    VulkanGameDevice& m_device;
    Fsphere m_drop_bounds{
        { 0.f, 0.f, 0.f },
        .6f
    };
    std::array<FrameBuffers, FrameContext::FRAMES_IN_FLIGHT> m_frames{};
    xr_vector<RainVertex> m_vertices;
    VkDescriptorSet m_material{};
    DetailPrototype m_splash;
    VkDescriptorSet m_splash_material{};
    u32 m_streak_count{}, m_impact_count{};
    float m_tint[4]{};
    bool m_splash_loaded{};
    float m_mvp[16]{};
};
} // namespace xray::render::vulkan
