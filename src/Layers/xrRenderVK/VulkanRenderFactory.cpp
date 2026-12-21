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
    return xr_new<VulkanUIShader>(device_.textures(), device_.ui_pass());
}

void VulkanRenderFactory::DestroyUIShader(IUIShader* object)
{
    xr_delete(object);
}

IFontRender* VulkanRenderFactory::CreateFontRender()
{
    return xr_new<VulkanFontRender>(device_);
}

void VulkanRenderFactory::DestroyFontRender(IFontRender* object)
{
    xr_delete(object);
}

IImGuiRender* VulkanRenderFactory::CreateImGuiRender()
{
    return xr_new<VulkanImGuiRender>(device_);
}

void VulkanRenderFactory::DestroyImGuiRender(IImGuiRender* object)
{
    xr_delete(object);
}

IUISequenceVideoItem* VulkanRenderFactory::CreateUISequenceVideoItem()
{
    return xr_new<VulkanUISequenceVideoItem>(device_);
}

void VulkanRenderFactory::DestroyUISequenceVideoItem(IUISequenceVideoItem* object)
{
    xr_delete(object);
}

IStatGraphRender* VulkanRenderFactory::CreateStatGraphRender()
{
    return xr_new<VulkanStatGraphRender>(device_);
}

void VulkanRenderFactory::DestroyStatGraphRender(IStatGraphRender* object)
{
    xr_delete(object);
}

IWallMarkArray* VulkanRenderFactory::CreateWallMarkArray()
{
    return xr_new<VulkanWallMarkArray>(device_);
}

void VulkanRenderFactory::DestroyWallMarkArray(IWallMarkArray* object)
{
    xr_delete(object);
}

#ifndef _EDITOR
IEnvDescriptorRender* VulkanRenderFactory::CreateEnvDescriptorRender()
{
    return xr_new<VulkanEnvDescriptorRender>(device_.textures());
}

void VulkanRenderFactory::DestroyEnvDescriptorRender(IEnvDescriptorRender* object)
{
    xr_delete(object);
}

IEnvironmentRender* VulkanRenderFactory::CreateEnvironmentRender()
{
    return xr_new<VulkanEnvironmentRender>(device_);
}

void VulkanRenderFactory::DestroyEnvironmentRender(IEnvironmentRender* object)
{
    xr_delete(object);
}

IRainRender* VulkanRenderFactory::CreateRainRender()
{
    return xr_new<VulkanRainRender>(device_);
}

void VulkanRenderFactory::DestroyRainRender(IRainRender* object)
{
    xr_delete(object);
}

IFlareRender* VulkanRenderFactory::CreateFlareRender()
{
    return xr_new<VulkanFlareRender>(device_);
}

void VulkanRenderFactory::DestroyFlareRender(IFlareRender* object)
{
    xr_delete(object);
}

ILensFlareRender* VulkanRenderFactory::CreateLensFlareRender()
{
    return xr_new<VulkanLensFlareRender>(device_);
}

void VulkanRenderFactory::DestroyLensFlareRender(ILensFlareRender* object)
{
    xr_delete(object);
}

IThunderboltDescRender* VulkanRenderFactory::CreateThunderboltDescRender()
{
    return xr_new<VulkanThunderboltDescRender>(device_);
}

void VulkanRenderFactory::DestroyThunderboltDescRender(IThunderboltDescRender* object)
{
    xr_delete(object);
}

IThunderboltRender* VulkanRenderFactory::CreateThunderboltRender()
{
    return xr_new<VulkanThunderboltRender>(device_);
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
