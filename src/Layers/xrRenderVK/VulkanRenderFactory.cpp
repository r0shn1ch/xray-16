#include "xrEngine/stdafx.h"
#include "VulkanRenderFactory.h"
#include "VulkanGameDevice.h"
#include "VulkanUIShader.h"
#include "VulkanFontRender.h"
#include "VulkanStatGraphRender.h"
#include "VulkanWallMarkArray.h"
#include "VulkanEnvDescriptorRender.h"
#include "VulkanEnvironmentRender.h"
#include "VulkanRainRender.h"
#include "VulkanLensFlareRender.h"
#include "VulkanThunderboltRender.h"
#include "VulkanDebugRender.h"
#include "VulkanImGuiRender.h"
#include "VulkanUISequenceVideoItem.h"

namespace xray::render::vulkan
{
IUIShader* VulkanRenderFactory::CreateUIShader()
{
    return xr_new<VulkanUIShader>(m_device.textures(), m_device.ui_pass());
}

void VulkanRenderFactory::DestroyUIShader(IUIShader* object)
{
    xr_delete(object);
}

IFontRender* VulkanRenderFactory::CreateFontRender()
{
    return xr_new<VulkanFontRender>(m_device);
}

void VulkanRenderFactory::DestroyFontRender(IFontRender* object)
{
    xr_delete(object);
}

IImGuiRender* VulkanRenderFactory::CreateImGuiRender()
{
    return xr_new<VulkanImGuiRender>(m_device);
}

void VulkanRenderFactory::DestroyImGuiRender(IImGuiRender* object)
{
    xr_delete(object);
}

IUISequenceVideoItem* VulkanRenderFactory::CreateUISequenceVideoItem()
{
    return xr_new<VulkanUISequenceVideoItem>(m_device);
}

void VulkanRenderFactory::DestroyUISequenceVideoItem(IUISequenceVideoItem* object)
{
    xr_delete(object);
}

IStatGraphRender* VulkanRenderFactory::CreateStatGraphRender()
{
    return xr_new<VulkanStatGraphRender>(m_device);
}

void VulkanRenderFactory::DestroyStatGraphRender(IStatGraphRender* object)
{
    xr_delete(object);
}

IWallMarkArray* VulkanRenderFactory::CreateWallMarkArray()
{
    return xr_new<VulkanWallMarkArray>(m_device);
}

void VulkanRenderFactory::DestroyWallMarkArray(IWallMarkArray* object)
{
    xr_delete(object);
}

#ifndef _EDITOR
IEnvDescriptorRender* VulkanRenderFactory::CreateEnvDescriptorRender()
{
    return xr_new<VulkanEnvDescriptorRender>(m_device.textures());
}

void VulkanRenderFactory::DestroyEnvDescriptorRender(IEnvDescriptorRender* object)
{
    xr_delete(object);
}

IEnvironmentRender* VulkanRenderFactory::CreateEnvironmentRender()
{
    return xr_new<VulkanEnvironmentRender>(m_device);
}

void VulkanRenderFactory::DestroyEnvironmentRender(IEnvironmentRender* object)
{
    xr_delete(object);
}

IRainRender* VulkanRenderFactory::CreateRainRender()
{
    return xr_new<VulkanRainRender>(m_device);
}

void VulkanRenderFactory::DestroyRainRender(IRainRender* object)
{
    xr_delete(object);
}

IFlareRender* VulkanRenderFactory::CreateFlareRender()
{
    return xr_new<VulkanFlareRender>(m_device);
}

void VulkanRenderFactory::DestroyFlareRender(IFlareRender* object)
{
    xr_delete(object);
}

ILensFlareRender* VulkanRenderFactory::CreateLensFlareRender()
{
    return xr_new<VulkanLensFlareRender>(m_device);
}

void VulkanRenderFactory::DestroyLensFlareRender(ILensFlareRender* object)
{
    xr_delete(object);
}

IThunderboltDescRender* VulkanRenderFactory::CreateThunderboltDescRender()
{
    return xr_new<VulkanThunderboltDescRender>(m_device);
}

void VulkanRenderFactory::DestroyThunderboltDescRender(IThunderboltDescRender* object)
{
    xr_delete(object);
}

IThunderboltRender* VulkanRenderFactory::CreateThunderboltRender()
{
    return xr_new<VulkanThunderboltRender>(m_device);
}

void VulkanRenderFactory::DestroyThunderboltRender(IThunderboltRender* object)
{
    xr_delete(object);
}
#endif

#ifndef _EDITOR
#    ifdef DEBUG
IObjectSpaceRender* VulkanRenderFactory::CreateObjectSpaceRender()
{
    return xr_new<VulkanObjectSpaceRender>();
}

void VulkanRenderFactory::DestroyObjectSpaceRender(IObjectSpaceRender* object)
{
    xr_delete(object);
}
#    endif
#endif
} // namespace xray::render::vulkan
