#pragma once

#include "FrameContext.h"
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
    VulkanVideoTexture(GameTextureFactory& textures, ScenePass& pass, bool clamp = true) : textures_(textures), pass_(pass), clamp_(clamp) {}

    ~VulkanVideoTexture();
    bool load(const char* path, u32 time, std::string& error);
    void update(u32 time, uint32_t frame_slot);

    void sync(u32 time)
    {
        sync_time_ = time;
        last_update_frame_ = UINT32_MAX;
    }

    void play(bool looped, u32 time);
    void stop();
    bool playing();

    VkDescriptorSet descriptor(uint32_t frame_slot) const
    {
        return frame_slot < slot_images_.size() ? descriptors_[slot_images_[frame_slot]] : VK_NULL_HANDLE;
    }

    VkDescriptorSet descriptor() const
    {
        return descriptors_[latest_image_];
    }

    VkExtent2D extent() const
    {
        return extent_;
    }

private:
    GameTextureFactory& textures_;
    ScenePass& pass_;
    CTheoraSurface surface_;
#if defined(ANDROID)
    xr_unique_ptr<AndroidMediaVideoDecoder> android_surface_;
#endif
#if defined(XR_PLATFORM_WINDOWS)
    xr_unique_ptr<CAviPlayerCustom> avi_surface_;
#endif
    std::array<VkDescriptorSet, FrameContext::FramesInFlight> descriptors_{};
    std::array<uint32_t, FrameContext::FramesInFlight> slot_images_{};
    xr_vector<u32> decoded_pixels_;
    VkExtent2D extent_{};
    u32 sync_time_{ 0xFFFFFFFF };
    u32 last_update_frame_{ UINT32_MAX };
    uint32_t last_update_slot_{ UINT32_MAX };
    uint32_t latest_image_{};
    bool upload_pending_{};
    bool clamp_{ true };
};
} // namespace xray::render::vulkan
