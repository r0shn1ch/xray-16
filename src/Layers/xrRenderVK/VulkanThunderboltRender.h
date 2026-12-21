#pragma once

#include "Include/xrRender/ThunderboltDescRender.h"
#include "Include/xrRender/ThunderboltRender.h"
#include "BufferResource.h"
#include "FrameContext.h"
#include "LevelModels.h"
#include "xrCommon/xr_vector.h"

#include <array>
#include "xrCommon/xr_string.h"

namespace xray::render::vulkan
{
class VulkanGameDevice;

class VulkanThunderboltDescRender final : public IThunderboltDescRender
{
public:
    explicit VulkanThunderboltDescRender(VulkanGameDevice& device) : m_device(device) {}

    ~VulkanThunderboltDescRender() override
    {
        DestroyModel();
    }

    void Copy(IThunderboltDescRender& source) override;
    void CreateModel(LPCSTR name) override;
    void DestroyModel() override;

    const xr_vector<LevelVertex>& vertices() const
    {
        return m_vertices;
    }

    const xr_vector<u32>& indices() const
    {
        return m_indices;
    }

    VkDescriptorSet material() const
    {
        return m_material;
    }

private:
    VulkanGameDevice& m_device;
    xr_string m_name;
    xr_vector<LevelVertex> m_vertices;
    xr_vector<u32> m_indices;
    VkDescriptorSet m_material{};
};

class VulkanThunderboltRender final : public IThunderboltRender
{
public:
    explicit VulkanThunderboltRender(VulkanGameDevice& device) : m_device(device) {}

    ~VulkanThunderboltRender() override;
    void Copy(IThunderboltRender& source) override;
    void Render(CEffect_Thunderbolt& owner) override;
    bool record(const FrameRecordingContext& frame, xr_string& error);

private:
    struct FrameBuffers
    {
        BufferResource vertices, indices;
    };

    bool ensure(BufferResource& resource, size_t bytes, VkBufferUsageFlags usage, xr_string& error);
    VulkanGameDevice& m_device;
    std::array<FrameBuffers, FrameContext::FRAMES_IN_FLIGHT> m_frames{};
    xr_vector<LevelVertex> m_vertices;
    xr_vector<u32> m_indices;
    VkDescriptorSet m_material{};
    float m_mvp[16]{};
};
} // namespace xray::render::vulkan
