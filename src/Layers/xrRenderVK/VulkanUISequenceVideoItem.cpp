#include "xrEngine/stdafx.h"
#include "VulkanUISequenceVideoItem.h"
#include "VulkanGameDevice.h"
#include "xrEngine/device.h"

namespace xray::render::vulkan
{
void VulkanUISequenceVideoItem::Copy(IUISequenceVideoItem& source)
{
    const auto* other = dynamic_cast<VulkanUISequenceVideoItem*>(&source);
    R_ASSERT2(other && &other->m_device == &m_device, "video item belongs to another Vulkan device");
    m_video = other->m_video;
}

void VulkanUISequenceVideoItem::CaptureTexture()
{
    m_video.reset();
    auto* shader = m_device.ui().current_shader();
    if (shader)
        m_video = shader->video();
}

void VulkanUISequenceVideoItem::video_Play(BOOL looped, u32 time)
{
    if (m_video) m_video->play(looped, time == 0xFFFFFFFF ? Device.dwTimeContinual : time);
}
}
