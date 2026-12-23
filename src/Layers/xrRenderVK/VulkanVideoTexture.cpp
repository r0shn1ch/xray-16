#include "xrEngine/stdafx.h"
#include "xrCommon/xr_string.h"
#include "VulkanVideoTexture.h"
#include "xrCommon/xr_smart_pointers.h"
#if defined(ANDROID)
#    include "AndroidMediaVideoDecoder.h"
#endif
#include "ScenePass.h"
#include "xrEngine/device.h"

#include <vector>

namespace xray::render::vulkan
{
VulkanVideoTexture::~VulkanVideoTexture()
{
    for (VkDescriptorSet& descriptor : m_descriptors)
        if (descriptor)
            m_textures.release_ui(descriptor, m_pass);
}

bool VulkanVideoTexture::load(pcstr path, u32 time, xr_string& error)
{
    bool avi = false;
#if defined(ANDROID)
    bool android_media = false;
    string_path android_path;
    xr_strcpy(android_path, path);
    pcstr android_extension = strext(android_path);
    if (android_extension &&
        (xr_stricmp(android_extension, ".mp4") == 0 ||
            xr_stricmp(android_extension, ".m4v") == 0 ||
            xr_stricmp(android_extension, ".mov") == 0 ||
            xr_stricmp(android_extension, ".3gp") == 0 ||
            xr_stricmp(android_extension, ".mkv") == 0))
    {
        m_android_surface = xr_make_unique<AndroidMediaVideoDecoder>();
        if (!m_android_surface->load(path, m_extent.width, m_extent.height, error))
        {
            m_android_surface.reset();
            return false;
        }
        android_media = true;
    }
#endif
#if defined(XR_PLATFORM_WINDOWS)
    string_path mutable_path;
    xr_strcpy(mutable_path, path);
    pcstr extension = strext(mutable_path);
    avi = extension && xr_stricmp(extension, ".avi") == 0;
    if (avi)
    {
        m_avi_surface = xr_make_unique<CAviPlayerCustom>();
        if (!m_avi_surface->Load(mutable_path))
        {
            error = "could not decode AVI video";
            m_avi_surface.reset();
            return false;
        }
        m_extent = { m_avi_surface->m_dwWidth, m_avi_surface->m_dwHeight };
    }
#endif
    if (!avi
#if defined(ANDROID)
        && !android_media
#endif
    )
    {
        if (!m_surface.Load(path))
        {
            error = "could not decode OGM video";
            return false;
        }
        m_surface.ForceSoftwareRGB();
        m_extent = { m_surface.Width(true), m_surface.Height(true) };
    }
    if (!m_extent.width || !m_extent.height || m_extent.width > 8192 || m_extent.height > 8192)
    {
        error = "video dimensions are invalid";
        return false;
    }
    if (u64(m_extent.width) * m_extent.height * 4 > 32ull * 1024 * 1024)
    {
        error = "video frame exceeds the persistent UI texture budget";
        return false;
    }
    const size_t pixel_count = size_t(m_extent.width) * m_extent.height;
    m_decoded_pixels.resize(pixel_count);
    static_assert(sizeof(u32) == 4);
    const auto* blank = reinterpret_cast<const u8*>(m_decoded_pixels.data());
    for (VkDescriptorSet& descriptor : m_descriptors)
        if (!m_textures.ui_pixels(blank, m_extent.width, m_extent.height, m_pass, descriptor, error, m_clamp))
        {
            for (VkDescriptorSet& created : m_descriptors)
                if (created)
                {
                    m_textures.release_ui(created, m_pass);
                    created = VK_NULL_HANDLE;
                }
            return false;
        }
    if (!avi
#if defined(ANDROID)
        && !android_media
#endif
    )
    {
        const bool stop_at_end = strstr(path, "intro\\") || strstr(path, "outro\\") || strstr(path, "intro/") || strstr(path, "outro/");
        m_surface.Play(!stop_at_end, time);
    }
#if defined(ANDROID)
    else if (android_media)
    {
        const bool stop_at_end = strstr(path, "intro\\") || strstr(path, "outro\\") || strstr(path, "intro/") || strstr(path, "outro/");
        m_android_surface->play(!stop_at_end, time);
    }
#endif
    return true;
}

void VulkanVideoTexture::play(bool looped, u32 time)
{
#if defined(ANDROID)
    if (m_android_surface)
    {
        m_sync_time = time;
        m_last_update_frame = UINT32_MAX;
        m_android_surface->play(looped, time);
        return;
    }
#endif
#if defined(XR_PLATFORM_WINDOWS)
    if (m_avi_surface)
        return;
#endif
    m_sync_time = time;
    m_last_update_frame = UINT32_MAX;
    m_surface.Play(looped, time);
}

void VulkanVideoTexture::stop()
{
#if defined(ANDROID)
    if (m_android_surface)
    {
        m_android_surface->stop();
        return;
    }
#endif
#if defined(XR_PLATFORM_WINDOWS)
    if (m_avi_surface)
        return;
#endif
    m_surface.Stop();
}

bool VulkanVideoTexture::playing()
{
#if defined(ANDROID)
    if (m_android_surface)
        return m_android_surface->playing();
#endif
#if defined(XR_PLATFORM_WINDOWS)
    if (m_avi_surface)
        return false;
#endif
    return m_surface.IsPlaying();
}

void VulkanVideoTexture::update(u32 time, u32 frame_slot)
{
    if (frame_slot >= m_slot_images.size() || !descriptor() || (m_last_update_frame == Device.dwFrame && m_last_update_slot == frame_slot))
        return;
    m_last_update_frame = Device.dwFrame;
    m_last_update_slot = frame_slot;
    bool decoded_new_frame = false;
#if defined(ANDROID)
    if (m_android_surface)
        decoded_new_frame = m_android_surface->update(m_sync_time == 0xFFFFFFFF ? time : m_sync_time, m_decoded_pixels);
#endif
#if defined(XR_PLATFORM_WINDOWS)
    if (m_avi_surface && m_avi_surface->NeedUpdate())
    {
        u8* frame = nullptr;
        if (m_avi_surface->GetFrame(&frame) && frame)
        {
            // VFW returns 32-bit BI_RGB pixels (B,G,R,X in memory). Convert
            // them to the RGBA layout used by the Vulkan UI upload path.
            auto* rgba = reinterpret_cast<u8*>(m_decoded_pixels.data());
            const auto* bgra = reinterpret_cast<const u8*>(frame);
            for (size_t i = 0; i < m_decoded_pixels.size(); ++i)
            {
                rgba[i * 4] = bgra[i * 4 + 2];
                rgba[i * 4 + 1] = bgra[i * 4 + 1];
                rgba[i * 4 + 2] = bgra[i * 4];
                rgba[i * 4 + 3] = 255;
            }
            decoded_new_frame = true;
        }
    }
#endif
    if (!decoded_new_frame
#if defined(ANDROID)
        &&
        !m_android_surface
#endif
        && m_surface.Valid() && m_surface.Update(m_sync_time == 0xFFFFFFFF ? time : m_sync_time))
    {
        int decoded = 0;
        m_surface.DecompressFrame(m_decoded_pixels.data(), 0, decoded);
        if (decoded == static_cast<int>(m_decoded_pixels.size()))
        {
            // Convert the decoder's packed 0xAARRGGBB words in place to RGBA
            // bytes. This keeps one decoded-frame cache instead of retaining a
            // second full-size CPU copy for the Vulkan upload path.
            auto* rgba = reinterpret_cast<u8*>(m_decoded_pixels.data());
            for (size_t i = 0; i < m_decoded_pixels.size(); ++i)
            {
                const u32 pixel = m_decoded_pixels[i];
                rgba[i * 4] = u8(pixel >> 16);
                rgba[i * 4 + 1] = u8(pixel >> 8);
                rgba[i * 4 + 2] = u8(pixel);
                rgba[i * 4 + 3] = u8(pixel >> 24);
            }
            decoded_new_frame = true;
        }
    }
    m_upload_pending |= decoded_new_frame;
    if (m_upload_pending && !m_decoded_pixels.empty())
    {
        // The current frame slot has completed before the UI recorder runs.
        // Keep the images referenced by the other slots available to the GPU.
        std::array<bool, FrameContext::FRAMES_IN_FLIGHT> in_use{};
        for (u32 slot = 0; slot < m_slot_images.size(); ++slot)
            if (slot != frame_slot)
                in_use[m_slot_images[slot]] = true;
        u32 image = 0;
        while (in_use[image])
            ++image;
        xr_string error;
        if (m_textures.update_ui_pixels(m_descriptors[image], reinterpret_cast<const u8*>(m_decoded_pixels.data()), m_extent.width, m_extent.height, error))
        {
            m_latest_image = image;
            m_upload_pending = false;
        }
        else
            Msg("! [renderer-vulkan] OGM frame: %s", error.c_str());
    }
    m_slot_images[frame_slot] = m_latest_image;
}
} // namespace xray::render::vulkan
