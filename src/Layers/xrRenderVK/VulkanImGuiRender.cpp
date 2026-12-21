#include "xrEngine/stdafx.h"
#include "xrCommon/xr_string.h"
#include "VulkanImGuiRender.h"
#include "VulkanGameDevice.h"
#include "xrCommon/xr_vector.h"

#include <cstring>

namespace xray::render::vulkan
{
void VulkanImGuiRender::Copy(IImGuiRender& source)
{
    const auto* other = dynamic_cast<VulkanImGuiRender*>(&source);
    R_ASSERT2(other && &other->m_device == &m_device, "ImGui renderer belongs to another Vulkan device");
    if (other == this)
        return;
    OnDeviceDestroy();
    OnDeviceCreate(other->m_context);
}

void VulkanImGuiRender::OnDeviceCreate(ImGuiContext* context)
{
    R_ASSERT2(context, "ImGui context is missing");
    m_context = context;
    ImGui::SetCurrentContext(context);
    ImGuiIO& io = ImGui::GetIO();
    io.BackendRendererName = "xrRenderVK";
    io.BackendFlags |= ImGuiBackendFlags_RendererHasVtxOffset | ImGuiBackendFlags_RendererHasTextures;
}

void VulkanImGuiRender::OnDeviceResetBegin()
{
    if (!m_context)
        return;
    ImGui::SetCurrentContext(m_context);
    for (auto& [texture, descriptor] : m_atlas)
    {
        m_device.textures().release_ui(descriptor, m_device.ui_pass());
        texture->SetTexID(ImTextureID_Invalid);
        texture->SetStatus(ImTextureStatus_WantCreate);
    }
    m_atlas.clear();
}

void VulkanImGuiRender::OnDeviceResetEnd()
{
    if (!m_context)
        return;
    ImGui::SetCurrentContext(m_context);
    // The atlas was invalidated in ResetBegin. ImGui requests its new pixels
    // in the next Render; restore the renderer contract for that request.
    ImGuiIO& io = ImGui::GetIO();
    io.BackendRendererName = "xrRenderVK";
    io.BackendFlags |= ImGuiBackendFlags_RendererHasVtxOffset | ImGuiBackendFlags_RendererHasTextures;
}

void VulkanImGuiRender::OnDeviceDestroy()
{
    if (!m_context)
        return;
    OnDeviceResetBegin();
    ImGuiIO& io = ImGui::GetIO();
    io.BackendFlags &= ~(ImGuiBackendFlags_RendererHasVtxOffset | ImGuiBackendFlags_RendererHasTextures);
    io.BackendRendererName = nullptr;
    m_context = nullptr;
}

void VulkanImGuiRender::Frame()
{
    if (m_context)
        ImGui::SetCurrentContext(m_context);
}

void VulkanImGuiRender::update_textures(ImDrawData* data)
{
    if (!data || !data->Textures)
        return;
    for (ImTextureData* texture : *data->Textures)
    {
        if (texture->Status == ImTextureStatus_WantDestroy)
        {
            auto it = m_atlas.find(texture);
            if (it != m_atlas.end())
            {
                m_device.textures().release_ui(it->second, m_device.ui_pass());
                m_atlas.erase(it);
            }
            texture->SetTexID(ImTextureID_Invalid);
            texture->SetStatus(ImTextureStatus_Destroyed);
            continue;
        }
        if (texture->Status != ImTextureStatus_WantCreate && texture->Status != ImTextureStatus_WantUpdates)
            continue;
        if (!texture->Pixels || texture->Width <= 0 || texture->Height <= 0)
            continue;
        const auto width = static_cast<u32>(texture->Width);
        const auto height = static_cast<u32>(texture->Height);
        xr_vector<u8> rgba;
        const u8* pixels = texture->Pixels;
        if (texture->Format == ImTextureFormat_Alpha8)
        {
            rgba.resize(size_t(width) * height * 4);
            for (size_t pixel = 0; pixel < size_t(width) * height; ++pixel)
            {
                rgba[pixel * 4] = rgba[pixel * 4 + 1] = rgba[pixel * 4 + 2] = 255;
                rgba[pixel * 4 + 3] = pixels[pixel];
            }
            pixels = rgba.data();
        }
        else if (texture->Format != ImTextureFormat_RGBA32)
            continue;
        VkDescriptorSet descriptor{};
        xr_string error;
        if (!m_device.textures().ui_pixels(pixels, width, height, m_device.ui_pass(), descriptor, error))
        {
            Msg("! [renderer-vulkan] ImGui atlas: %s", error.c_str());
            continue;
        }
        auto it = m_atlas.find(texture);
        if (it != m_atlas.end())
            m_device.textures().release_ui(it->second, m_device.ui_pass());
        m_atlas[texture] = descriptor;
        ImTextureID id{};
        static_assert(sizeof(descriptor) <= sizeof(id));
        std::memcpy(&id, &descriptor, sizeof(descriptor));
        texture->SetTexID(id);
        texture->SetStatus(ImTextureStatus_OK);
    }
}

void VulkanImGuiRender::Render(ImDrawData* data)
{
    if (!m_context || !data)
        return;
    ImGui::SetCurrentContext(m_context);
    update_textures(data);
    m_device.ui().append_imgui(data);
}
} // namespace xray::render::vulkan
