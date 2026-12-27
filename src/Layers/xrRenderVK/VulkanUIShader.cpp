#include "xrEngine/stdafx.h"
#include "VulkanUIShader.h"
#include "ScenePass.h"
#include "xrEngine/device.h"
#include "xrCommon/xr_allocator.h"

#include <algorithm>
#include <cstring>
#include <cstdlib>
#include "xrCommon/xr_string.h"

namespace xray::render::vulkan
{
void VulkanUIShader::Copy(IUIShader& source)
{
    const auto* other = dynamic_cast<VulkanUIShader*>(&source);
    R_ASSERT2(other && other->m_textures == m_textures && other->m_pass == m_pass, "Vulkan UI shaders can only be copied within their owning device");
    if (other == this)
        return;
    if (other->m_descriptor && !other->m_static_asset_generation && !other->m_video)
    {
        create(other->m_shader.c_str(), other->m_texture.c_str());
        return;
    }
    destroy();
    m_shader = other->m_shader;
    m_texture = other->m_texture;
    m_blend_mode = other->m_blend_mode;
    m_alpha_ref = other->m_alpha_ref;
    m_clamp = other->m_clamp;
    m_world_depth = other->m_world_depth;
    m_video = other->m_video;
    if (m_video)
    {
        m_descriptor = m_video->descriptor();
        m_extent = m_video->extent();
        return;
    }
    if (other->m_descriptor)
    {
        const auto generation = m_textures->asset_generation();
        if (other->m_static_asset_generation == generation && m_textures->retain_ui(other->m_descriptor, *m_pass))
        {
            m_descriptor = other->m_descriptor;
            m_extent = other->m_extent;
            m_static_asset_generation = generation;
            return;
        }
        if (!m_textures->ui(m_texture, *m_pass, m_descriptor, m_fallback_error, &m_extent, m_clamp))
            use_transparent_fallback();
        else
            m_static_asset_generation = generation;
    }
}

void VulkanUIShader::create(LPCSTR shader, LPCSTR texture)
{
    shader = shader ? shader : "";
    texture = texture ? texture : "";
    const auto generation = m_textures->asset_generation();
    if (m_static_asset_generation == generation && m_shader == shader && m_texture == texture)
        return;

    destroy();
    m_shader = shader;
    m_texture = texture;
    m_clamp = true;
    // Some engine-provided UI shaders (fonts, movies) have no shaders.xr
    // blender entry. They still need their real texture/video descriptor.
    if (!m_shader.empty() && m_textures->has_blender(m_shader))
    {
        SurfaceMode surface{};
        xr_string error;
        MaterialDefinition material;
        if (!m_textures->surface_mode(m_shader, m_texture, surface, error, &m_alpha_ref, &m_blend_mode, false, true, false, false, nullptr, nullptr, &material))
        {
            // The engine submits unlit world S_SET effects (notably tracers)
            // through IUIRender::pttLIT. Resolve their real depth contract;
            // accepting these as depth-free overlays would show through walls.
            m_world_depth =
                m_textures->surface_mode(m_shader, m_texture, surface, error, &m_alpha_ref, &m_blend_mode, false, false, true, false, nullptr, nullptr, &material) &&
                material.class_name == "S_SET   " &&
                material.pass.depth_test &&
                !material.pass.depth_write &&
                !material.pass.lighting &&
                !material.pass.fog;
            if (!m_world_depth)
            {
                if (error.empty())
                    error = "world UI needs unlit, unfogged Z-test=1/Z-write=0 S_SET";
                m_fallback_error = error;
                use_transparent_fallback();
                return;
            }
        }
        m_clamp = material.pass.clamp;
    }
    if (m_texture.empty())
    {
        // Named shaders can draw with vertex color alone, as the HUD crosshair does.
        if (!m_shader.empty())
        {
            static constexpr u8 white[]{ 255, 255, 255, 255 };
            xr_string error;
            if (m_textures->ui_pixels(white, 1, 1, *m_pass, m_descriptor, error, m_clamp))
            {
                m_extent = { 1, 1 };
                return;
            }
            Msg("! [renderer-vulkan] UI vertex color shader '%s': %s", m_shader.c_str(), error.c_str());
        }
        use_transparent_fallback();
        return;
    }
    string_path video_path;
    bool has_video = FS.exist(video_path, "$game_textures$", m_texture.c_str(), ".ogm");
    if (!has_video)
        has_video = FS.exist(video_path, "$game_textures$", m_texture.c_str(), ".ogv");
#if defined(XR_PLATFORM_WINDOWS)
    if (!has_video)
        has_video = FS.exist(video_path, "$game_textures$", m_texture.c_str(), ".avi");
#endif
    if (has_video)
    {
        m_video = std::allocate_shared<VulkanVideoTexture>(xr_allocator<VulkanVideoTexture>{}, *m_textures, *m_pass, m_clamp);
        xr_string error;
        if (!m_video->load(video_path, Device.dwTimeContinual, error))
        {
            Msg("! [renderer-vulkan] UI video '%s': %s", m_texture.c_str(), error.c_str());
            destroy();
            use_transparent_fallback();
            return;
        }
        m_descriptor = m_video->descriptor();
        m_extent = m_video->extent();
        return;
    }
    string_path sequence_path;
    if (FS.exist(sequence_path, "$game_textures$", m_texture.c_str(), ".seq"))
    {
        IReader* source = FS.r_open(sequence_path);
        if (!source)
        {
            use_transparent_fallback();
            return;
        }
        string256 line;
        source->r_string(line, sizeof(line));
        _Trim(line);
        if (xr_stricmp(line, "cycled") == 0)
        {
            m_sequence_cycled = true;
            source->r_string(line, sizeof(line));
            _Trim(line);
        }
        const int fps = std::atoi(line);
        if (fps <= 0 || fps > 1000)
        {
            Msg("! [renderer-vulkan] UI sequence '%s': invalid frame rate '%s'", m_texture.c_str(), line);
            FS.r_close(source);
            use_transparent_fallback();
            return;
        }
        m_sequence_ms_per_frame = std::max(1, 1000 / fps);
        while (!source->eof() && m_sequence.size() < 256)
        {
            source->r_string(line, sizeof(line));
            _Trim(line);
            if (!line[0])
                continue;
            VkDescriptorSet frame = VK_NULL_HANDLE;
            VkExtent2D size{};
            xr_string error;
            if (m_textures->ui(line, *m_pass, frame, error, &size, m_clamp))
                m_sequence.push_back({ frame, size });
            else
                Msg("! [renderer-vulkan] UI sequence '%s' frame='%s': %s", m_texture.c_str(), line, error.c_str());
        }
        FS.r_close(source);
        if (m_sequence.empty())
        {
            Msg("! [renderer-vulkan] UI sequence '%s' has no readable frames", m_texture.c_str());
            use_transparent_fallback();
            return;
        }
        m_descriptor = m_sequence.front().descriptor;
        m_extent = m_sequence.front().extent;
        Msg("[renderer-vulkan] UI sequence '%s' frames=%zu fps=%d cycled=%d", m_texture.c_str(), m_sequence.size(), fps, m_sequence_cycled ? 1 : 0);
        return;
    }
    if (!m_textures->ui(m_texture, *m_pass, m_descriptor, m_fallback_error, &m_extent, m_clamp))
        use_transparent_fallback();
    else
        m_static_asset_generation = generation;
}

void VulkanUIShader::use_transparent_fallback()
{
    static constexpr u8 transparent[]{ 0, 0, 0, 0 };
    xr_string error;
    if (!m_textures->ui_pixels(transparent, 1, 1, *m_pass, m_descriptor, error))
        Msg("! [renderer-vulkan] UI transparent fallback '%s': %s", m_texture.c_str(), error.c_str());
    else
        m_extent = { 1, 1 };
}

void VulkanUIShader::destroy()
{
    m_static_asset_generation.reset();
    const bool was_sequence = !m_sequence.empty();
    for (const auto& frame : m_sequence)
        m_textures->release_ui(frame.descriptor, *m_pass);
    m_sequence.clear();
    m_sequence_ms_per_frame = 0;
    m_sequence_cycled = false;
    if (m_descriptor && !m_video && !was_sequence)
        m_textures->release_ui(m_descriptor, *m_pass);
    m_video.reset();
    m_shader.clear();
    m_texture.clear();
    m_fallback_error.clear();
    m_descriptor = VK_NULL_HANDLE;
    m_extent = {};
    m_blend_mode = 1;
    m_alpha_ref = 0;
    m_clamp = true;
    m_world_depth = false;
}

bool VulkanUIShader::operator==(const IUIShader& source) const
{
    const auto* other = dynamic_cast<const VulkanUIShader*>(&source);
    return other && m_textures == other->m_textures && m_pass == other->m_pass && m_shader == other->m_shader && m_texture == other->m_texture;
}

bool VulkanUIShader::GetBaseTextureResolution(Fvector2& size)
{
    size.set(static_cast<float>(m_extent.width), static_cast<float>(m_extent.height));
    return inited() && m_extent.width && m_extent.height;
}

VkDescriptorSet VulkanUIShader::current_descriptor(u32 time)
{
    // The engine probes optional UI and debug assets that may never be drawn.
    if (!m_fallback_error.empty())
    {
        Msg("! [renderer-vulkan] UI shader='%s' texture='%s': %s", m_shader.c_str(), m_texture.c_str(), m_fallback_error.c_str());
        m_fallback_error.clear();
    }
    if (!m_sequence.empty())
    {
        const size_t count = m_sequence.size();
        size_t frame = (time / m_sequence_ms_per_frame) % (m_sequence_cycled ? count * 2 : count);
        if (m_sequence_cycled && frame >= count)
            frame = count * 2 - 1 - frame;
        m_descriptor = m_sequence[frame].descriptor;
        m_extent = m_sequence[frame].extent;
    }
    if (m_video)
    {
        m_descriptor = m_video->descriptor(Device.dwFrame % FrameContext::FRAMES_IN_FLIGHT);
    }
    return m_descriptor;
}

xrImTextureData VulkanUIShader::GetImGuiTextureId()
{
    // Both draw paths use ScenePass's sampled UI descriptor layout. ImGui
    // stores the descriptor handle in its texture ID until shader release.
    xrImTextureData result{};
    const VkDescriptorSet set = current_descriptor(Device.dwTimeContinual);
    static_assert(sizeof(set) <= sizeof(result.texture));
    std::memcpy(&result.texture, &set, sizeof(set));
    result.size.set(float(m_extent.width), float(m_extent.height));
    return result;
}
} // namespace xray::render::vulkan
