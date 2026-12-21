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
    explicit VulkanImGuiRender(VulkanGameDevice& device) : device_(device) {}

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
    VulkanGameDevice& device_;
    ImGuiContext* context_{};
    xr_unordered_map<ImTextureData*, VkDescriptorSet> atlas_;
};
} // namespace xray::render::vulkan
