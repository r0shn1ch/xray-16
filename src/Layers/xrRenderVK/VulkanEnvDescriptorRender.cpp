#include "xrEngine/stdafx.h"
#include "xrCommon/xr_string.h"
#include "VulkanEnvDescriptorRender.h"
#include "xrEngine/Environment.h"

namespace xray::render::vulkan
{
void VulkanEnvDescriptorRender::acquire(const xr_string& name, VkImageView& view)
{
    if (name.empty())
        return;
    xr_string error;
    if (!m_textures.environment(name, view, error))
        Msg("! [renderer-vulkan] weather texture '%s': %s", name.c_str(), error.c_str());
}

void VulkanEnvDescriptorRender::OnDeviceCreate(CEnvDescriptor& owner)
{
    OnDeviceDestroy();
    // Weather effects include synthetic boundary descriptors without textures.
    if (pcstr name = owner.sky_texture_name.c_str())
        m_sky_name = name;
    if (pcstr name = owner.sky_texture_env_name.c_str())
        m_sky_environment_name = name;
    if (pcstr name = owner.clouds_texture_name.c_str())
        m_clouds_name = name;
    acquire(m_sky_name, m_sky);
    acquire(m_sky_environment_name, m_sky_environment);
    acquire(m_clouds_name, m_clouds);
}

void VulkanEnvDescriptorRender::Copy(IEnvDescriptorRender& source)
{
    if (&source == this)
        return;
    auto& other = static_cast<VulkanEnvDescriptorRender&>(source);
    OnDeviceDestroy();
    m_sky_name = other.m_sky_name;
    m_sky_environment_name = other.m_sky_environment_name;
    m_clouds_name = other.m_clouds_name;
    acquire(m_sky_name, m_sky);
    acquire(m_sky_environment_name, m_sky_environment);
    acquire(m_clouds_name, m_clouds);
}

void VulkanEnvDescriptorRender::OnDeviceDestroy()
{
    m_textures.release_environment(m_sky);
    m_textures.release_environment(m_sky_environment);
    m_textures.release_environment(m_clouds);
    m_sky = m_sky_environment = m_clouds = VK_NULL_HANDLE;
    m_sky_name.clear();
    m_sky_environment_name.clear();
    m_clouds_name.clear();
}
} // namespace xray::render::vulkan
