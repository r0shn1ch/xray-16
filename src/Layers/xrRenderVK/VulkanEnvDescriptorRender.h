#pragma once

#include "Include/xrRender/EnvironmentRender.h"
#include "GameTextureFactory.h"

#include "xrCommon/xr_string.h"

namespace xray::render::vulkan
{
class VulkanEnvDescriptorRender final : public IEnvDescriptorRender
{
public:
    explicit VulkanEnvDescriptorRender(GameTextureFactory& textures) : m_textures(textures) {}
    ~VulkanEnvDescriptorRender() override { OnDeviceDestroy(); }
    void Copy(IEnvDescriptorRender& source) override;
    void OnDeviceCreate(CEnvDescriptor& owner) override;
    void OnDeviceDestroy() override;

    VkImageView sky() const { return m_sky; }
    VkImageView sky_environment() const { return m_sky_environment; }
    VkImageView clouds() const { return m_clouds; }

private:
    void acquire(const xr_string& name, VkImageView& view);
    GameTextureFactory& m_textures;
    xr_string m_sky_name, m_sky_environment_name, m_clouds_name;
    VkImageView m_sky{}, m_sky_environment{}, m_clouds{};
};
}
