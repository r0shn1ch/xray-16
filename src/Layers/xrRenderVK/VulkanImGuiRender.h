#pragma once

#include "Include/xrRender/ImGuiRender.h"
#include "GameTextureFactory.h"
#include "imgui.h"
#include "xrCommon/xr_unordered_map.h"

namespace xray::render::vulkan
{
class VulkanGameDevice;

class VulkanImGuiRender final : public IImGuiRender
{
public:
    explicit VulkanImGuiRender(VulkanGameDevice& device) : m_device(device) {}

    ~VulkanImGuiRender() override
    {
        OnDeviceDestroy();
    }

    void Copy(IImGuiRender& source) override;
    void Frame() override;
    void Render(ImDrawData* data) override;
    void OnDeviceCreate(ImGuiContext* context) override;
    void OnDeviceDestroy() override;
    void OnDeviceResetBegin() override;
    void OnDeviceResetEnd() override;

private:
    void update_textures(ImDrawData* data);
    VulkanGameDevice& m_device;
    ImGuiContext* m_context{};
    xr_unordered_map<ImTextureData*, VkDescriptorSet> m_atlas;
};
} // namespace xray::render::vulkan
