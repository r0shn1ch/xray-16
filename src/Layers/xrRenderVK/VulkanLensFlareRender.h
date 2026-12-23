#pragma once

#include "Include/xrRender/LensFlareRender.h"
#include <vulkan/vulkan.h>
#include "xrCommon/xr_string.h"

namespace xray::render::vulkan
{
class VulkanGameDevice;
class VulkanFlareRender final : public IFlareRender
{
public:
    explicit VulkanFlareRender(VulkanGameDevice& device) : m_device(device) {}
    ~VulkanFlareRender() override { DestroyShader(); }
    void Copy(IFlareRender& source) override;
    void CreateShader(LPCSTR shader, LPCSTR texture) override;
    void DestroyShader() override;
    VkDescriptorSet descriptor() const { return m_texture_set; }
private:
    VulkanGameDevice& m_device;
    xr_string m_texture_name;
    VkDescriptorSet m_texture_set{};
};

class VulkanLensFlareRender final : public ILensFlareRender
{
public:
    explicit VulkanLensFlareRender(VulkanGameDevice& device) : m_device(device) {}
    void Copy(ILensFlareRender& source) override;
    void Render(CLensFlare& owner, BOOL sun, BOOL flares, BOOL gradient) override;
    void OnDeviceCreate() override;
    void OnDeviceDestroy() override;
private:
    void draw(const Fvector& center, const Fvector& axis_x, const Fvector& axis_y,
        float radius, float opacity, const Fcolor& color, VkDescriptorSet texture, bool source = false);
    VulkanGameDevice& m_device;
};
}
