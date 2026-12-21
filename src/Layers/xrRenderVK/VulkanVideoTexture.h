#pragma once

#include "FrameContext.h"
#include "xrCommon/xr_string.h"
#include "GameTextureFactory.h"
#include "xrEngine/xrTheora_Surface.h"
#include "xrCommon/xr_vector.h"
#include "xrCommon/xr_smart_pointers.h"
#if defined(ANDROID)
#    include "AndroidMediaVideoDecoder.h"
#endif

#include <array>
#include <memory>

#if defined(XR_PLATFORM_WINDOWS)
#    include "xrEngine/tntQAVI.h"
#endif

namespace xray::render::vulkan
{
class VulkanVideoTexture
{
public:
    VulkanVideoTexture(GameTextureFactory& textures, ScenePass& pass, bool clamp = true) : m_textures(textures), m_pass(pass), m_clamp(clamp) {}

    ~VulkanVideoTexture();
    bool load(pcstr path, u32 time, xr_string& error);
    void update(u32 time, u32 frame_slot);

    void sync(u32 time)
    {
        m_sync_time = time;
        m_last_update_frame = UINT32_MAX;
    }

    void play(bool looped, u32 time);
    void stop();
    bool playing();

    VkDescriptorSet descriptor(u32 frame_slot) const
    {
        return frame_slot < m_slot_images.size() ? m_descriptors[m_slot_images[frame_slot]] : VK_NULL_HANDLE;
    }

    VkDescriptorSet descriptor() const
    {
        return m_descriptors[m_latest_image];
    }

    VkExtent2D extent() const
    {
        return m_extent;
    }

private:
    GameTextureFactory& m_textures;
    ScenePass& m_pass;
    CTheoraSurface m_surface;
#if defined(ANDROID)
    xr_unique_ptr<AndroidMediaVideoDecoder> m_android_surface;
#endif
#if defined(XR_PLATFORM_WINDOWS)
    xr_unique_ptr<CAviPlayerCustom> m_avi_surface;
#endif
    std::array<VkDescriptorSet, FrameContext::FRAMES_IN_FLIGHT> m_descriptors{};
    std::array<u32, FrameContext::FRAMES_IN_FLIGHT> m_slot_images{};
    xr_vector<u32> m_decoded_pixels;
    VkExtent2D m_extent{};
    u32 m_sync_time{ 0xFFFFFFFF };
    u32 m_last_update_frame{ UINT32_MAX };
    u32 m_last_update_slot{ UINT32_MAX };
    u32 m_latest_image{};
    bool m_upload_pending{};
    bool m_clamp{ true };
};
} // namespace xray::render::vulkan
