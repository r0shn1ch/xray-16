#pragma once

#include "Include/xrRender/UISequenceVideoItem.h"
#include "VulkanVideoTexture.h"
#include "xrCommon/xr_smart_pointers.h"

namespace xray::render::vulkan
{
class VulkanGameDevice;

class VulkanUISequenceVideoItem final : public IUISequenceVideoItem
{
public:
    explicit VulkanUISequenceVideoItem(VulkanGameDevice& device) : m_device(device) {}

    void Copy(IUISequenceVideoItem& source) override;

    bool HasTexture() override
    {
        return !!m_video;
    }

    void CaptureTexture() override;

    void ResetTexture() override
    {
        m_video.reset();
    }

    BOOL video_IsPlaying() override
    {
        return m_video && m_video->playing();
    }

    void video_Sync(u32 time) override
    {
        if (m_video)
            m_video->sync(time);
    }

    void video_Play(BOOL looped, u32 time = 0xFFFFFFFF) override;

    void video_Stop() override
    {
        if (m_video)
            m_video->stop();
    }

private:
    VulkanGameDevice& m_device;
    xr_shared_ptr<VulkanVideoTexture> m_video;
};
} // namespace xray::render::vulkan
