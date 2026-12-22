#include "xrEngine/stdafx.h"
#include "xrCommon/xr_to_string.h"
#include "xrCommon/xr_sstream.h"
#include "VulkanLevelRender.h"
#include "VulkanSettings.h"
#include "ShadowStability.h"
#include "VulkanGameDevice.h"
#include "DeferredShaderFactory.h"
#include "VulkanModelVisual.h"
#include "SpecialVisuals.h"
#include "ParticleVisual.h"
#include "EngineParticleSource.h"
#include "VulkanVisual.h"
#include "VulkanUIShader.h"
#include "VulkanDrawUtils.h"
#include "VulkanDebugRender.h"
#include "VulkanWallMarkArray.h"
#include "WallmarkGeometry.h"
#include "xrEngine/IGame_Level.h"
#include "xrEngine/IGame_Persistent.h"
#include "xrEngine/Rain.h"
#include "xrEngine/xr_efflensflare.h"
#include "xrEngine/xrImage_Resampler.h"
#include "xrEngine/thunderbolt.h"
#include "xrEngine/device.h"
#include "xrEngine/Engine.h"
#include "xrEngine/XR_IOConsole.h"
#include "xrEngine/defines.h"
#include "xrEngine/xr_object.h"
#include "xrEngine/IRenderable.h"
#include "xrEngine/CustomHUD.h"
#include "xrEngine/IGameFont.hpp"
#include "xrEngine/vis_common.h"
#include "xrCDB/ISpatial.h"
#include "xrCDB/Frustum.h"
#include "xrCore/FMesh.hpp"
#include "xrCore/Media/Image.hpp"
#include "xrCore/PostProcess/PPInfo.hpp"
#include "xrMaterialSystem/GameMtlLib.h"
#include "xrCommon/xr_vector.h"
#include "xrCommon/xr_allocator.h"
#include "xrCommon/xr_smart_pointers.h"

#include <SDL.h>
#include <SDL_vulkan.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <type_traits>

extern ENGINE_API float psHUD_FOV;

namespace xray::render::vulkan
{
namespace
{
Fmatrix hud_view_projection()
{
    Fmatrix projection, combined;
    const float far_plane = g_pGamePersistent ? g_pGamePersistent->Environment().CurrentEnv.far_plane : 500.f;
    projection.build_projection(deg2rad(psHUD_FOV * Device.fFOV), Device.fASPECT, HUD_VIEWPORT_NEAR, far_plane);
    combined.mul(projection, Device.mView);
    return combined;
}

bool retirement_idle(VkDevice device, PFN_vkDeviceWaitIdle wait)
{
    const VkResult result = wait(device);
    // Vulkan permits destroying a lost device's resources without a successful
    // wait. Keep all other wait failures visible during normal operation.
    return result == VK_SUCCESS || result == VK_ERROR_DEVICE_LOST;
}

float screen_detail_scale(VkExtent2D extent, float fov_degrees)
{
    if (!extent.width || !extent.height || !std::isfinite(fov_degrees) || fov_degrees <= 0.f || !std::isfinite(g_geometry_lod_scale))
        return 0.f;
    const float fov_scale = 90.f / fov_degrees;
    const float scale = float(extent.width) * float(extent.height) * fov_scale * fov_scale * (0.0001f + std::max(g_geometry_lod_scale, 0.f));
    return std::isfinite(scale) && scale > 0.f ? scale : 0.f;
}

float screen_space_area(float radius, float distance_squared)
{
    if (!std::isfinite(radius) || radius <= 0.f || !std::isfinite(distance_squared) || distance_squared < 0.f)
        return 0.f;
    return radius / std::max(distance_squared, 1e-6f);
}

float screen_threshold(float pixel_radius, float divisor, float detail_scale)
{
    if (!std::isfinite(pixel_radius) || pixel_radius <= 0.f || !std::isfinite(divisor) || divisor <= 0.f || !std::isfinite(detail_scale) || detail_scale <= 0.f)
        return 0.f;
    const float normalized = pixel_radius / divisor;
    return normalized * normalized / detail_scale;
}

xr_vector<xr_string> engine_shader_defines(const VulkanWindowDevice& window, s32 skinning, s32 msaa_sample, u32 msaa_samples)
{
    xr_vector<xr_string> defines;
    const auto add = [&defines](bool enabled, pcstr name, const xr_string& value = "1")
    {
        if (enabled)
            defines.emplace_back(xr_string(name) + "=" + value);
    };
    const PhysicalDevice& physical = window.physical();
    add(true, "XRAY_VULKAN");
    add(true, "XRAY_VK_VENDOR_ID", xr_to_string(physical.properties.vendorID));
    add(true, "XRAY_VK_DEVICE_ID", xr_to_string(physical.properties.deviceID));
    add(true, "XRAY_VK_API_VERSION", xr_to_string(physical.properties.apiVersion));
    add(true, "XRAY_VK_DRIVER_VERSION", xr_to_string(physical.properties.driverVersion));
    add(physical.features.samplerAnisotropy, "XRAY_VK_FEATURE_SAMPLER_ANISOTROPY");
    add(physical.features.multiDrawIndirect, "XRAY_VK_FEATURE_MULTI_DRAW_INDIRECT");
    add(physical.features.geometryShader, "XRAY_VK_FEATURE_GEOMETRY_SHADER");
    add(physical.features.tessellationShader, "XRAY_VK_FEATURE_TESSELLATION_SHADER");
    add(physical.features.shaderStorageImageExtendedFormats, "XRAY_VK_FEATURE_STORAGE_IMAGE_EXTENDED_FORMATS");
    add(physical.timeline_semaphore, "XRAY_VK_FEATURE_TIMELINE_SEMAPHORE");
    add(window.ray_tracing_enabled() && physical.ray_tracing.ray_query, "XRAY_VK_FEATURE_RAY_QUERY");
    add(window.ray_tracing_enabled() && physical.ray_tracing.ray_tracing_pipeline, "XRAY_VK_FEATURE_RAY_TRACING_PIPELINE");
    add(window.bindless_textures_enabled(), "XRAY_VK_FEATURE_BINDLESS_TEXTURES");
#if defined(XR_PLATFORM_ANDROID)
    add(true, "XRAY_ANDROID");
#elif defined(XR_PLATFORM_WINDOWS)
    add(true, "XRAY_WINDOWS");
#endif
    if (skinning < 0)
        add(true, "SKIN_NONE");
    else if (skinning <= 4)
        add(true, (xr_string("SKIN_") + xr_to_string(skinning)).c_str());
    add(g_motion_blur_strength > 0.f, "USE_MBLUR");
    add(g_dof_strength > 0.f, "USE_DOF");
    const xr_string quality = xr_to_string(g_quality_preset + 1);
    add(effective_sun_shafts_strength() > 0.f, "SUN_SHAFTS_QUALITY", g_shaft_quality_id == AUTO_QUALITY ? quality : xr_to_string(g_shaft_quality_id));
    add(effective_ao_strength() > 0.f, "SSAO_QUALITY", g_ao_quality_id == AUTO_QUALITY ? quality : xr_to_string(g_ao_quality_id));
    add(g_detail_bump != 0, "USE_DETAIL_BUMP");
    add(g_soft_particles != 0, "USE_SOFT_PARTICLES");
    add(g_steep_parallax != 0, "ALLOW_STEEPPARALLAX");
    if (msaa_samples > 1)
    {
        add(true, "USE_MSAA");
        add(true, "MSAA_SAMPLES", xr_to_string(msaa_samples));
        add(true, "ISAMPLE", xr_to_string(msaa_sample < 0 ? 0 : msaa_sample));
    }
    return defines;
}
} // namespace

static_assert(!std::is_abstract_v<VulkanLevelRender>, "Vulkan IRender implementation must be complete");

VulkanLevelRender::VulkanLevelRender()
{
    ViewBase._clear();
}

VulkanLevelRender::VulkanLevelRender(VulkanGameDevice& device) : VulkanLevelRender()
{
    m_external_game_device = &device;
}

void VulkanLevelRender::create()
{
    m_skinning = -1;
    m_MSAASample = -1;
}

void VulkanLevelRender::destroy()
{
    if (m_frame_phase.active())
        m_frame_phase.reset();
    destroy_all_models();
    level_Unload();
}

void VulkanLevelRender::DumpStatistics(IGameFont& font, IPerformanceAlert*)
{
    font.OutNext("Vulkan: %u draws, %u triangles", m_frame_draw_calls, m_frame_triangles);
    font.OutNext("Textures: %zu, %llu bytes", m_textures ? m_textures->resident_count() : 0,
        static_cast<unsigned long long>(m_textures ? m_textures->resident_bytes() : 0));
    font.OutNext("Models: %zu live, %zu pooled", m_models.size(), m_model_pool.size());
}

xrImTextureData VulkanLevelRender::GetImGuiTextureId(pcstr name)
{
    xrImTextureData result{};
    if (!m_game_device || !name || !*name)
        return result;
    VkDescriptorSet descriptor{};
    VkExtent2D extent{};
    auto it = m_imgui_textures.find(name);
    if (it == m_imgui_textures.end())
    {
        xr_string error;
        if (!m_textures->ui(name, m_game_device->ui_pass(), descriptor, error, &extent))
        {
            Msg("! [renderer-vulkan] ImGui texture %s: %s", name, error.c_str());
            return result;
        }
        m_imgui_textures.emplace(name, ImGuiTexture{ descriptor, extent });
    }
    else
    {
        descriptor = it->second.descriptor;
        extent = it->second.extent;
    }
    static_assert(sizeof(descriptor) <= sizeof(result.texture));
    std::memcpy(&result.texture, &descriptor, sizeof(descriptor));
    result.size.set(float(extent.width), float(extent.height));
    return result;
}

void VulkanLevelRender::models_Prefetch()
{
    // Uploads are queued at material creation; force completion at the engine's prefetch barrier.
    ResourcesDeferredUpload();
}

bool VulkanLevelRender::occ_visible(vis_data& visual)
{
    return occ_visible(visual.box);
}

bool VulkanLevelRender::occ_visible(Fbox& bounds)
{
    u32 mask = ViewBase.getMask();
    return ViewBase.testAABB(bounds.data(), mask) != fcvNone;
}

bool VulkanLevelRender::occ_visible(sPoly& polygon)
{
    return polygon.size() >= 3 && ViewBase.testPolyInside(polygon);
}

void VulkanLevelRender::BeforeWorldRender()
{
    if (m_gpu_particle_emitters && m_game_device && !m_game_device->gpu_particle_emitters())
        set_gpu_particle_emitters(nullptr);
}

void VulkanLevelRender::AfterWorldRender()
{
    if (!m_game_device || !g_pGameLevel || !g_pGameLevel->pHUD || !g_pGameLevel->pHUD->RenderActiveItemUIQuery())
        return;

    // The foreground records this world-space batch after HUD models, against
    // their depth. Keep the detector screen on the same HUD projection.
    const Fmatrix projection = hud_view_projection();
    auto& ui = m_game_device->ui();
    ui.set_world_view_projection(&projection);
    g_pGameLevel->pHUD->RenderActiveItemUI();
    ui.set_world_view_projection(nullptr);
}

void VulkanLevelRender::ObtainRequiredWindowFlags(u32& flags)
{
    flags |= SDL_WINDOW_VULKAN;
}

void VulkanLevelRender::overdrawBegin() {}

void VulkanLevelRender::overdrawEnd() {}

void VulkanLevelRender::DeferredLoad(bool enabled)
{
    m_deferred_load = enabled;
}

void VulkanLevelRender::ResourcesDeferredUpload()
{
    if (m_textures)
        R_ASSERT2(m_textures->finish_uploads(), "Vulkan deferred texture upload failed");
}

void VulkanLevelRender::ResourcesDeferredUnload()
{
    if (m_textures)
        m_textures->retire_unused();
    models_Clear(false);
}

void VulkanLevelRender::ResourcesGetMemoryUsage(u32& m_base, u32& c_base, u32& m_lmaps, u32& c_lmaps)
{
    const u64 bytes = m_textures ? m_textures->resident_bytes() : 0;
    m_base = static_cast<u32>(std::min<u64>(bytes, UINT32_MAX));
    c_base = m_textures ? static_cast<u32>(m_textures->resident_count()) : 0;
    m_lmaps = c_lmaps = 0;
}

void VulkanLevelRender::ResourcesDestroyNecessaryTextures()
{
    ResourcesDeferredUnload();
}

void VulkanLevelRender::ResourcesStoreNecessaryTextures()
{
    ResourcesDeferredUpload();
}

void VulkanLevelRender::ResourcesDumpMemoryUsage()
{
    Msg("* [renderer-vulkan] textures: %zu, approximate bytes: %llu", m_textures ? m_textures->resident_count() : 0,
        static_cast<unsigned long long>(m_textures ? m_textures->resident_bytes() : 0));
}

void VulkanLevelRender::OnAssetsChanged()
{
    if (m_frame_phase.active())
    {
        m_assets_dirty = true;
        return;
    }
    m_assets_dirty = false;
    if (m_device && m_wait_idle)
        R_ASSERT2(m_wait_idle(m_device) == VK_SUCCESS, "Vulkan shader reload needs idle GPU frames");
    if (m_game_device)
    {
        refresh_engine_shader_defines();
        xr_string shader_error;
        if (!m_game_device->reload_game_shaders(shader_error))
            Msg("! [renderer-vulkan] keeping previous game pipelines after reload failure: %s", shader_error.c_str());
    }
    const auto release_ray_views = [&]
    {
        if (m_game_device)
            m_game_device->release_trail_texture();
        if (m_game_device)
            m_game_device->release_level_glows();
        for (VkImageView view : m_ray_material_views)
            m_textures->release_environment(view);
        m_ray_material_views.clear();
        for (VkImageView view : m_ray_diffuse_material_views)
            m_textures->release_environment(view);
        m_ray_diffuse_material_views.clear();
    };
    const auto rebind_ray_views = [&]
    {
        if (!m_ray_materials.set())
            return;
        xr_string error;
        const auto& names = m_ray_material_names;
        for (size_t slot = 0; slot < names.size(); ++slot)
        {
            VkImageView view = VK_NULL_HANDLE;
            if (!m_textures->projection_texture(names[slot], view, error))
                break;
            m_ray_material_views.push_back(view);
            if (!m_ray_materials.write(static_cast<u32>(slot), view, m_textures->sampler(), error))
                break;
        }
        if (m_ray_material_views.size() != names.size() || !error.empty())
        {
            Msg("! [renderer-vulkan] ray materials disabled after texture reload: %s", error.c_str());
            release_ray_materials();
            return;
        }
        if (!m_ray_diffuse_materials.set())
            return;
        const auto& diffuse_names = m_ray_diffuse_material_names;
        for (size_t slot = 0; slot < diffuse_names.size(); ++slot)
        {
            VkImageView view = VK_NULL_HANDLE;
            if (!m_textures->projection_texture(diffuse_names[slot], view, error, m_ray_diffuse_material_linear[slot] != 0))
                break;
            m_ray_diffuse_material_views.push_back(view);
            if (!m_ray_diffuse_materials.write(static_cast<u32>(slot), view, m_textures->sampler(), error))
                break;
        }
        if (m_ray_diffuse_material_views.size() != diffuse_names.size() || !error.empty())
        {
            Msg("! [renderer-vulkan] ray diffuse materials disabled after texture reload: %s", error.c_str());
            release_ray_diffuse_materials();
        }
    };
    if (g_pGamePersistent && m_game_device)
    {
        auto& environment = g_pGamePersistent->Environment();
        const auto visit = [](CEnvironment::EnvsMap& presets, bool create)
        {
            for (auto& [name, descriptors] : presets)
                for (CEnvDescriptor* descriptor : descriptors)
                {
                    if (!descriptor || !descriptor->m_pDescriptor)
                        continue;
                    if (create)
                        descriptor->on_device_create();
                    else
                        descriptor->on_device_destroy();
                }
        };
        if (m_textures)
        {
            xr_string error;
            const auto before = [&]
            {
                release_ray_views();
                release_visibility_views();
                if (m_game_device)
                    m_game_device->detach_color_maps_for_asset_reload();
                // Old weather descriptors must be retired before old image views.
                environment.m_pRender->Clear();
                visit(environment.WeatherCycles, false);
                visit(environment.WeatherFXs, false);
            };
            const auto after = [&]
            {
                rebind_ray_views();
                if (!refresh_visibility_views(error))
                {
                    Msg("! [renderer-vulkan] visibility materials disabled after texture reload: %s", error.c_str());
                    release_visibility_materials();
                }
                xr_string color_map_error;
                if (!m_game_device->refresh_color_maps_after_asset_reload(color_map_error))
                    Msg("! [renderer-vulkan] color maps unavailable after asset reload: %s", color_map_error.c_str());
                visit(environment.WeatherCycles, true);
                visit(environment.WeatherFXs, true);
            };
            if (!m_textures->reload_assets(error, before, after))
                Msg("! [renderer-vulkan] keeping previous textures after reload failure: %s", error.c_str());
        }
    }
    else if (m_textures)
    {
        xr_string error;
        const auto before = [&]
        {
            release_ray_views();
            release_visibility_views();
            if (m_game_device)
                m_game_device->detach_color_maps_for_asset_reload();
        };
        const auto after = [&]
        {
            rebind_ray_views();
            if (!refresh_visibility_views(error))
            {
                Msg("! [renderer-vulkan] visibility materials disabled after texture reload: %s", error.c_str());
                release_visibility_materials();
            }
            if (m_game_device)
            {
                xr_string color_map_error;
                if (!m_game_device->refresh_color_maps_after_asset_reload(color_map_error))
                    Msg("! [renderer-vulkan] color maps unavailable after asset reload: %s", color_map_error.c_str());
            }
        };
        if (!m_textures->reload_assets(error, before, after))
            Msg("! [renderer-vulkan] keeping previous textures after reload failure: %s", error.c_str());
    }
    models_Clear(false);
    m_particle_catalog.reset();
    flush_resource_failures();
}

void VulkanLevelRender::Screenshot(ScreenshotMode mode, pcstr name)
{
    if (!m_game_device)
        return;
    if (mode != SM_NORMAL && (!name || !*name))
    {
        Msg("! [renderer-vulkan] screenshot requires a path or postfix");
        return;
    }
    m_screenshot = xr_make_unique<ScreenshotRequest>(ScreenshotRequest{ mode, name ? name : "" });
    m_game_device->request_screenshot();
}

void VulkanLevelRender::save_screenshot()
{
    if (!m_screenshot)
        return;
    xr_vector<u8> pixels;
    VkExtent2D extent{};
    VkFormat format{};
    if (!m_game_device->take_screenshot(pixels, extent, format))
    {
        Msg("! [renderer-vulkan] screenshot readback unavailable on this surface");
        m_screenshot.reset();
        return;
    }
    if (format == VK_FORMAT_B8G8R8A8_UNORM)
        for (size_t i = 0; i < pixels.size(); i += 4)
            std::swap(pixels[i], pixels[i + 2]);
    const auto request = std::move(m_screenshot);
    string_path filename{};
    IWriter* writer = nullptr;
    if (request->mode == SM_NORMAL)
    {
        string64 time;
        xr_sprintf(filename, "ss_%s_%s_(%s).jpg", Core.UserName, timestamp(time), g_pGameLevel ? g_pGameLevel->name().c_str() : "mainmenu");
        writer = FS.w_open("$screenshots$", filename);
    }
    else if (request->mode == SM_FOR_GAMESAVE)
        writer = FS.w_open(request->name.c_str());
    else
    {
        strconcat(sizeof(filename), filename, request->name.c_str(), ".tga");
        writer = FS.w_open("$screenshots$", filename);
    }
    if (!writer)
    {
        Msg("! [renderer-vulkan] screenshot output could not be opened");
        return;
    }

    if (request->mode == SM_NORMAL)
    {
        xr_vector<u8> rgb(size_t(extent.width) * extent.height * 3);
        for (size_t i = 0, j = 0; i < pixels.size(); i += 4, j += 3)
            std::copy_n(pixels.data() + i, 3, rgb.data() + j);
        XRay::Media::Image img(extent.width, extent.height, rgb.data(), XRay::Media::ImageDataFormat::RGB8);
        if (!img.SaveJPEG(*writer, 100))
            Msg("! [renderer-vulkan] JPEG screenshot encoding failed");
    }
    else if (request->mode == SM_FOR_GAMESAVE)
    {
        // 128x128 BC1 DDS, matching the game save preview's on-disk format.
        constexpr u32 side = 128;
        u32 header[32]{};
        header[0] = 0x20534444;
        header[1] = 124;
        header[2] = 0x81007;
        header[3] = side;
        header[4] = side;
        header[5] = side * side / 2;
        header[19] = 32;
        header[20] = 4;
        header[21] = 0x31545844;
        header[27] = 0x1000;
        writer->w(header, sizeof(header));
        std::array<u8, side * side * 3> scaled{};
        for (u32 y = 0; y < side; ++y)
            for (u32 x = 0; x < side; ++x)
            {
                const size_t src = (size_t(y) * extent.height / side * extent.width + size_t(x) * extent.width / side) * 4;
                const size_t dst = (size_t(y) * side + x) * 3;
                std::copy_n(pixels.data() + src, 3, scaled.data() + dst);
            }
        for (u32 by = 0; by < side; by += 4)
            for (u32 bx = 0; bx < side; bx += 4)
            {
                u8 low[3]{ 255, 255, 255 }, high[3]{};
                for (u32 y = 0; y < 4; ++y)
                    for (u32 x = 0; x < 4; ++x)
                        for (u32 c = 0; c < 3; ++c)
                        {
                            u8 v = scaled[((by + y) * side + bx + x) * 3 + c];
                            low[c] = std::min(low[c], v);
                            high[c] = std::max(high[c], v);
                        }
                const auto pack = [](const u8* v) -> u16
                {
                    return u16((v[0] >> 3) << 11 | (v[1] >> 2) << 5 | (v[2] >> 3));
                };
                u16 endpoints[2]{ pack(high), pack(low) };
                if (endpoints[0] <= endpoints[1])
                    endpoints[0] = endpoints[1] < 65535 ? endpoints[1] + 1 : 65535;
                u8 palette[4][3]{};
                for (u32 c = 0; c < 3; ++c)
                {
                    palette[0][c] = high[c];
                    palette[1][c] = low[c];
                    palette[2][c] = (2 * high[c] + low[c]) / 3;
                    palette[3][c] = (high[c] + 2 * low[c]) / 3;
                }
                u32 selectors = 0;
                for (u32 y = 0; y < 4; ++y)
                    for (u32 x = 0; x < 4; ++x)
                    {
                        const u8* p = &scaled[((by + y) * side + bx + x) * 3];
                        u32 best = 0, distance = UINT32_MAX;
                        for (u32 i = 0; i < 4; ++i)
                        {
                            u32 d = 0;
                            for (u32 c = 0; c < 3; ++c)
                            {
                                int delta = int(p[c]) - palette[i][c];
                                d += delta * delta;
                            }
                            if (d < distance)
                            {
                                distance = d;
                                best = i;
                            }
                        }
                        selectors |= best << (2 * (y * 4 + x));
                    }
                writer->w(endpoints, sizeof(endpoints));
                writer->w(&selectors, sizeof(selectors));
            }
    }
    else if (request->mode == SM_FOR_LEVELMAP || request->mode == SM_FOR_CUBEMAP)
    {
        // Match the other renderers' square TGA capture used by level-map
        // fragments and cubemap faces.
        const u32 side = extent.height;
        xr_vector<u32> square(size_t(side) * side);
        imf_Process(square.data(), side, side, reinterpret_cast<u32*>(pixels.data()), extent.width, extent.height, imf_lanczos3);
        XRay::Media::Image img(side, side, square.data(), XRay::Media::ImageDataFormat::RGBA8);
        img.SaveTGA(*writer, true);
    }
    else
    {
        const u32 side = extent.height;
        xr_vector<u8> square(size_t(side) * side * 4);
        for (u32 y = 0; y < side; ++y)
            for (u32 x = 0; x < side; ++x)
            {
                const u32 source_x = u32(u64(x) * extent.width / side);
                std::copy_n(pixels.data() + (size_t(y) * extent.width + source_x) * 4, 4, square.data() + (size_t(y) * side + x) * 4);
            }
        XRay::Media::Image img(side, side, square.data(), XRay::Media::ImageDataFormat::RGBA8);
        img.SaveTGA(*writer, true);
    }
    FS.w_close(writer);
}

void VulkanLevelRender::SetPostProcessParams(const SPPInfo& ppi)
{
    m_gray = std::clamp(ppi.gray, 0.f, 1.f);
    m_postprocess.effect[0] = std::max(ppi.blur, 0.f);
    m_postprocess.effect[1] = ppi.duality.h;
    m_postprocess.effect[2] = ppi.duality.v;
    m_postprocess.effect[3] = m_gray;
    m_postprocess.noise[0] = std::clamp(ppi.noise.intensity, 0.f, 1.f);
    m_postprocess.noise[1] = ppi.noise.grain > 0.f ? ppi.noise.grain : 1.f;
    m_postprocess.noise[2] = std::max(ppi.noise.fps, .01f);
    m_postprocess.tint[0] = ppi.color_base.r * 2.f;
    m_postprocess.tint[1] = ppi.color_base.g * 2.f;
    m_postprocess.tint[2] = ppi.color_base.b * 2.f;
    m_postprocess.add[0] = ppi.color_add.r * 2.f;
    m_postprocess.add[1] = ppi.color_add.g * 2.f;
    m_postprocess.add[2] = ppi.color_add.b * 2.f;
    m_postprocess.gray_weights[0] = ppi.color_gray.r;
    m_postprocess.gray_weights[1] = ppi.color_gray.g;
    m_postprocess.gray_weights[2] = ppi.color_gray.b;
    m_postprocess.color_map[0] = std::clamp(ppi.cm_influence, 0.f, 1.f);
    m_postprocess.color_map[1] = std::clamp(ppi.cm_interpolate, 0.f, 1.f);
    m_color_map_a = m_postprocess.color_map[0] > 0.f && ppi.cm_tex1.size() ? ppi.cm_tex1.c_str() : "";
    m_color_map_b = !m_color_map_a.empty() && ppi.cm_tex2.size() ? ppi.cm_tex2.c_str() : m_color_map_a;
    if (m_color_map_a.empty())
        m_postprocess.color_map[0] = 0.f;
}

void VulkanLevelRender::setGamma(float value)
{
    m_gamma = std::clamp(value, .01f, 4.f);
}

void VulkanLevelRender::setBrightness(float value)
{
    m_brightness = std::clamp(value, 0.f, 4.f);
}

void VulkanLevelRender::setContrast(float value)
{
    m_contrast = std::clamp(value, 0.f, 4.f);
}

void VulkanLevelRender::updateGamma()
{
    // Console and post-precache calls apply the requested grade immediately;
    // End copies these constants into the submitted frame as well.
    m_postprocess.grade[0] = m_gamma;
    m_postprocess.grade[1] = m_brightness;
    m_postprocess.grade[2] = m_contrast;
}

namespace
{
bool wallmark_geometry(const Fvector (&triangle)[3], const Fvector& point, float size, const xr_string& texture, ModelGeometry& result)
{
    if (!(size > EPS_L) || texture.empty() || !_valid(point))
        return false;
    Fvector normal;
    normal.mknormal(triangle[0], triangle[1], triangle[2]);
    if (!_valid(normal) || normal.square_magnitude() < EPS_L)
        return false;
    Fvector axis;
    axis.set(std::abs(normal.y) > .99f ? 1.f : 0.f, std::abs(normal.y) > .99f ? 0.f : 1.f, 0.f);
    Fvector right, up;
    right.crossproduct(axis, normal).normalize_safe();
    up.crossproduct(normal, right).normalize_safe();
    std::array<WallmarkVertex, 3> input;
    for (size_t i = 0; i < 3; ++i)
    {
        Fvector delta;
        delta.sub(triangle[i], point);
        input[i].position = { triangle[i].x, triangle[i].y, triangle[i].z };
        input[i].u = .5f + delta.dotproduct(right) / size;
        input[i].v = .5f - delta.dotproduct(up) / size;
    }
    const auto clipped = clip_wallmark_triangle(input);
    if (clipped.empty())
        return false;
    result = {};
    result.texture = texture;
    // Runtime wallmarks do not come from an OGF and therefore have no OGF
    // shader name. Resolve their actual blender from shaders.xr explicitly.
    result.shader = "effects\\wallmark";
    result.mode = SurfaceMode::Transparent;
    for (const auto& vertex : clipped)
    {
        ModelVertex model;
        Fvector offset = normal;
        Fvector to_camera;
        to_camera.sub(Device.vCameraPosition, point);
        if (offset.dotproduct(to_camera) < 0.f)
            offset.invert();
        for (size_t axis = 0; axis < 3; ++axis)
        {
            const float component = axis == 0 ? offset.x : axis == 1 ? offset.y : offset.z;
            model.position[axis] = vertex.position[axis] + component * .003f;
        }
        model.normal[0] = normal.x;
        model.normal[1] = normal.y;
        model.normal[2] = normal.z;
        model.uv[0] = vertex.u;
        model.uv[1] = vertex.v;
        result.indices.push_back(static_cast<u32>(result.vertices.size()));
        result.vertices.push_back(model);
    }
    return true;
}

xr_string model_cache_name(pcstr name)
{
    xr_string result = name ? name : "";
    std::transform(result.begin(), result.end(), result.begin(),
        [](unsigned char c)
        {
            return static_cast<char>(std::tolower(c == '\\' ? '/' : c));
        });
    if (result.size() >= 4 && result.compare(result.size() - 4, 4, ".ogf") == 0)
        result.resize(result.size() - 4);
    return result;
}

float distance_squared(const Fvector& left, const Fvector& right)
{
    const float x = left.x - right.x;
    const float y = left.y - right.y;
    const float z = left.z - right.z;
    const float result = x * x + y * y + z * z;
    return std::isfinite(result) ? result : 0.f;
}

Fvector visual_center(const LevelVisual* visual)
{
    Fvector center;
    if (visual)
        center.set(visual->bounds[6], visual->bounds[7], visual->bounds[8]);
    else
        center.set(0.f, 0.f, 0.f);
    return center;
}

DeferredEnvironment current_environment()
{
    DeferredEnvironment environment;
    if (g_pGamePersistent)
    {
        const CEnvDescriptorMixer& current = g_pGamePersistent->Environment().CurrentEnv;
        environment.sun_direction[0] = current.sun_dir.x;
        environment.sun_direction[1] = current.sun_dir.y;
        environment.sun_direction[2] = current.sun_dir.z;
        environment.sun_color[0] = current.sun_color.x;
        environment.sun_color[1] = current.sun_color.y;
        environment.sun_color[2] = current.sun_color.z;
        environment.ambient_color[0] = current.ambient.x;
        environment.ambient_color[1] = current.ambient.y;
        environment.ambient_color[2] = current.ambient.z;
        environment.hemi_color[0] = current.hemi_color.x;
        environment.hemi_color[1] = current.hemi_color.y;
        environment.hemi_color[2] = current.hemi_color.z;
        environment.fog_color[0] = current.fog_color.x;
        environment.fog_color[1] = current.fog_color.y;
        environment.fog_color[2] = current.fog_color.z;
        environment.fog_near = current.fog_near;
        environment.fog_far = current.fog_far;
    }
    return environment;
}
} // namespace

VulkanLevelRender::~VulkanLevelRender()
{
    Destroy();
}

void VulkanLevelRender::Create(SDL_Window* window, u32& width, u32& height, float& half_width, float& half_height)
{
    if (!window)
    {
        xrDebug::Fatal(DEBUG_INFO, "Vulkan renderer requires the engine SDL window");
        return;
    }
    const u32 window_flags = SDL_GetWindowFlags(window);
    if (!(window_flags & SDL_WINDOW_VULKAN) || (window_flags & SDL_WINDOW_OPENGL))
    {
        xrDebug::Fatal(DEBUG_INFO, "Vulkan renderer requires an SDL Vulkan window without OpenGL");
        return;
    }

    Destroy();
    auto device = m_external_game_device ? nullptr : xr_make_unique<VulkanGameDevice>();
    auto* resources = m_external_game_device ? m_external_game_device : device.get();
    xr_string error;
    if (!resources->initialize(window, { width, height }, error))
    {
        xrDebug::Fatal(DEBUG_INFO, "Vulkan device creation failed: %s", error.c_str());
        return;
    }
    const auto& gpu = resources->window().physical().properties;
    Msg("[renderer-vulkan] gpu.ready name='%s' vendor=0x%04x device=0x%04x driver=0x%x api=%u.%u", gpu.deviceName, gpu.vendorID, gpu.deviceID,
        gpu.driverVersion, VK_VERSION_MAJOR(gpu.apiVersion), VK_VERSION_MINOR(gpu.apiVersion));

    // Engine UI coordinates and font selection follow the display. Scene
    // resources use FrameContext::extent() independently of this logical size.
    const VkExtent2D extent = resources->window().frame().presentation_extent();
    if (!extent.width || !extent.height)
    {
        xrDebug::Fatal(DEBUG_INFO, "Vulkan swapchain has an empty extent");
        return;
    }
    width = extent.width;
    height = extent.height;
    half_width = static_cast<float>(width) * 0.5f;
    half_height = static_cast<float>(height) * 0.5f;

    m_owned_game_device = std::move(device);
    m_window = window;
    int drawable_width = 0, drawable_height = 0;
    SDL_Vulkan_GetDrawableSize(window, &drawable_width, &drawable_height);
    m_surface_state.reset();
    m_surface_state.finish_reset(drawable_width > 0 ? drawable_width : extent.width, drawable_height > 0 ? drawable_height : extent.height);
    bind_level_device(*resources);
    Msg("[renderer-vulkan] gameplay device initialized: logical=%ux%u swapchain=%ux%u", width, height, extent.width, extent.height);
    m_context_state.device_created();
    R_ASSERT2(m_device_resource_state.device_created(), "Vulkan renderer device resource state was not empty at creation");
    m_reset_in_progress = false;
}

VkExtent2D VulkanLevelRender::scene_extent() const
{
    return m_game_device ? m_game_device->window().frame().extent() : VkExtent2D{};
}

bool VulkanLevelRender::start_benchmark(u32 frames)
{
    if (!m_game_device || !m_benchmark.arm(frames, FrameContext::FRAMES_IN_FLIGHT, vulkan_detailed_diagnostics()))
        return false;
    const auto& window = m_game_device->window();
    const auto scene = window.frame().extent();
    const auto presentation = window.frame().presentation_extent();
    const auto& gpu = window.physical().properties;
    xr_ostringstream context;
    context << "{\"source_sha\": " << std::quoted(xrCore::GetBuildCommit())
            << ", \"frame_clock\": \"steady wall time\", \"cpu_scope\": \"renderer recording/submission/present\""
            << ", \"gpu\": " << std::quoted(gpu.deviceName) << ", \"driver_version\": " << gpu.driverVersion << ", \"scene_extent\": [" << scene.width << ", "
            << scene.height << "], \"presentation_extent\": [" << presentation.width << ", " << presentation.height
            << "], \"quality_preset\": " << g_quality_preset << ", \"texture_lod\": " << psTextureLOD << ", \"anisotropy\": " << effective_texture_anisotropy()
            << ", \"antialiasing_mode\": " << effective_antialiasing() << ", \"msaa_requested\": " << g_gbuffer_msaa_samples
            << ", \"scene_samples\": " << static_cast<u32>(window.frame().scene_samples()) << ", \"upscaler\": " << effective_spatial_upscaler()
            << ", \"render_scale_percent\": " << g_render_scale_percent << ", \"ao_strength\": " << effective_ao_strength()
            << ", \"ao_directions_override\": " << ao_directions_override() << ", \"sun_shafts_strength\": " << effective_sun_shafts_strength()
            << ", \"sun_shaft_samples_override\": " << sun_shaft_samples_override() << ", \"sun_shadow_draws\": " << sun_shadow_draws_enabled(Core.Params)
            << ", \"volumetric_lights\": " << effective_volumetric_lights() << ", \"motion_blur_strength\": " << g_motion_blur_strength
            << ", \"dof_strength\": " << g_dof_strength << ", \"detail_radius\": " << effective_detail_radius() << ", \"detail_spacing\": " << g_detail_spacing
            << ", \"point_shadows\": " << effective_local_shadow_budget(g_point_shadow_budget)
            << ", \"spot_shadows\": " << effective_local_shadow_budget(g_spot_shadow_budget)
            << ", \"particle_draw_percent\": " << g_mobile_vulkan_quality.particle_draw_percent << '}';
    m_benchmark_context = context.str();
    Device.seqAppDeactivate.Add(this);
    Msg("[renderer-vulkan] benchmark.armed frames=%u; close console and return to unpaused gameplay", frames);
    return true;
}

void VulkanLevelRender::request_graphics_settings_reset()
{
    if (m_textures && m_game_device)
        m_game_device->request_reset();
}

void VulkanLevelRender::interrupt_benchmark(pcstr reason)
{
    if (m_benchmark.interrupt(reason))
        save_benchmark();
}

void VulkanLevelRender::save_benchmark()
{
    Device.seqAppDeactivate.Remove(this);
    char* directory = SDL_GetPrefPath("OpenXRay", "vulkan-metrics");
    bool saved = false;
    if (directory)
    {
        const xr_string path = xr_string(directory) + "frame-benchmark.json";
        std::ofstream output(path.c_str(), std::ios::trunc);
        output << "{\n  \"context\": " << m_benchmark_context << ",\n  \"capture\": ";
        saved = m_benchmark.write_json(output);
        output << "}\n";
        output.flush();
        saved = saved && output.good();
        Msg("%s [renderer-vulkan] benchmark.report path=%s", saved ? "*" : "!", path.c_str());
        SDL_free(directory);
    }
    const auto summary = m_benchmark.metrics().summary();
    char gpu_p95[32] = "unavailable";
    if (summary.gpu_p95_ms)
        std::snprintf(gpu_p95, sizeof(gpu_p95), "%.2fms", *summary.gpu_p95_ms);
    Msg("[renderer-vulkan] benchmark.context %s", m_benchmark_context.c_str());
    Msg("[renderer-vulkan] benchmark.finished complete=%d saved=%d frames=%llu requested=%u "
        "frame-p50=%.2fms frame-p95=%.2fms frame-p99=%.2fms fps=%.2f cpu-p95=%.2fms gpu-p95=%s gpu-missing=%llu",
        m_benchmark.complete() ? 1 : 0, saved ? 1 : 0, static_cast<unsigned long long>(summary.frames), m_benchmark.requested_frames(), summary.frame_p50_ms,
        summary.frame_p95_ms, summary.frame_p99_ms, summary.fps, summary.cpu_p95_ms, gpu_p95, static_cast<unsigned long long>(summary.gpu_unavailable_frames));
}

void VulkanLevelRender::Destroy()
{
    interrupt_benchmark("device destroyed");
    if (m_metrics.frame_count())
    {
        char* directory = SDL_GetPrefPath("OpenXRay", "vulkan-metrics");
        if (directory)
        {
            const xr_string path = xr_string(directory) + "frame-metrics.json";
            if (!m_metrics.write_json(path))
                Msg("! [renderer-vulkan] could not save frame metrics: %s", path.c_str());
            else
                Msg("* [renderer-vulkan] frame metrics: %s", path.c_str());
            SDL_free(directory);
        }
    }
    m_metrics = {};
    m_last_metric_frame = {};
    m_device_loss_reported = false;
    // Shutdown can interrupt a calculated frame that will never be submitted.
    m_frame_phase.reset();
    // Game objects own the reference-counted light resources. Disable them
    // while the renderer is shutting down, but never delete through this
    // non-owning registry.
    for (VulkanLight* light : m_lights)
        if (light)
            light->set_active(false);
    for (VulkanGlow* glow : m_glows)
        if (glow)
            glow->set_active(false);
    if (m_device_resource_state.can_create_factory_objects())
        OnDeviceDestroy(false);
    else
    {
        destroy_all_models();
        level_Unload();
    }
    if (m_game_device)
        m_game_device->use_scene_visibility(false);
    set_gpu_particle_emitters(nullptr);
    m_game_device = nullptr;
    m_device = VK_NULL_HANDLE;
    m_queue = VK_NULL_HANDLE;
    m_pool = VK_NULL_HANDLE;
    m_memory = {};
    m_upload = {};
    m_textures = nullptr;
    m_pass = nullptr;
    m_wait_idle = nullptr;
    m_window = nullptr;
    m_surface_state.reset();
    m_reset_in_progress = false;
    m_frame_phase.reset();
    m_camera_state.reset();
    ViewBase._clear();
    m_context_state.device_destroyed();
    R_ASSERT2(m_device_resource_state.device_destroyed(), "Vulkan renderer device resources must be destroyed before the device");
    m_clear_target_pending = false;
    m_frame_clear_target = false;
    if (m_owned_game_device)
    {
        m_owned_game_device->destroy();
        m_owned_game_device.reset();
    }
    else if (m_external_game_device)
        m_external_game_device->destroy();
}

void VulkanLevelRender::Reset(SDL_Window* window, u32& width, u32& height, float& half_width, float& half_height)
{
    R_ASSERT2(window && window == m_window && (SDL_GetWindowFlags(window) & SDL_WINDOW_VULKAN), "Vulkan renderer reset requires its original SDL Vulkan window");
    if (!m_game_device)
    {
        xrDebug::Fatal(DEBUG_INFO, "Vulkan renderer reset requires an initialized device");
        return;
    }

    if (!m_reset_in_progress)
        reset_begin();

    int drawable_width = 0, drawable_height = 0;
    SDL_Vulkan_GetDrawableSize(window, &drawable_width, &drawable_height);
    if (drawable_width <= 0 || drawable_height <= 0)
    {
        m_surface_state.request_reset();
        reset_end();
        return;
    }

    xr_string error;
    if (m_textures)
    {
        const auto release_ray_views = [&]
        {
            if (m_game_device)
            {
                m_game_device->release_trail_texture();
                m_game_device->release_level_glows();
            }
            for (VkImageView view : m_ray_material_views)
                m_textures->release_environment(view);
            m_ray_material_views.clear();
            for (VkImageView view : m_ray_diffuse_material_views)
                m_textures->release_environment(view);
            m_ray_diffuse_material_views.clear();
        };
        const auto rebind_ray_views = [&]
        {
            xr_string bind_error;
            if (m_ray_materials.set())
            {
                for (size_t slot = 0; slot < m_ray_material_names.size(); ++slot)
                {
                    VkImageView view = VK_NULL_HANDLE;
                    if (!m_textures->projection_texture(m_ray_material_names[slot], view, bind_error))
                        break;
                    m_ray_material_views.push_back(view);
                    if (!m_ray_materials.write(static_cast<u32>(slot), view, m_textures->sampler(), bind_error))
                        break;
                }
                if (m_ray_material_views.size() != m_ray_material_names.size() || !bind_error.empty())
                {
                    Msg("! [renderer-vulkan] ray materials disabled after sampler update: %s", bind_error.c_str());
                    release_ray_materials();
                    return;
                }
            }
            if (m_ray_diffuse_materials.set())
            {
                for (size_t slot = 0; slot < m_ray_diffuse_material_names.size(); ++slot)
                {
                    VkImageView view = VK_NULL_HANDLE;
                    if (!m_textures->projection_texture(m_ray_diffuse_material_names[slot], view, bind_error, m_ray_diffuse_material_linear[slot] != 0))
                        break;
                    m_ray_diffuse_material_views.push_back(view);
                    if (!m_ray_diffuse_materials.write(static_cast<u32>(slot), view, m_textures->sampler(), bind_error))
                        break;
                }
                if (m_ray_diffuse_material_views.size() != m_ray_diffuse_material_names.size() || !bind_error.empty())
                {
                    Msg("! [renderer-vulkan] ray diffuse materials disabled after sampler update: %s", bind_error.c_str());
                    release_ray_diffuse_materials();
                }
            }
        };
        const auto retire_weather_descriptors = [&]
        {
            if (g_pGamePersistent && m_game_device)
            {
                auto& environment = g_pGamePersistent->Environment();
                environment.m_pRender->Clear();
                const auto visit = [](CEnvironment::EnvsMap& presets)
                {
                    for (auto& [name, descriptors] : presets)
                        for (CEnvDescriptor* descriptor : descriptors)
                            if (descriptor && descriptor->m_pDescriptor)
                                descriptor->on_device_destroy();
                };
                visit(environment.WeatherCycles);
                visit(environment.WeatherFXs);
            }
        };
        const auto restore_weather_descriptors = [&]
        {
            if (g_pGamePersistent && m_game_device)
            {
                auto& environment = g_pGamePersistent->Environment();
                const auto visit = [](CEnvironment::EnvsMap& presets)
                {
                    for (auto& [name, descriptors] : presets)
                        for (CEnvDescriptor* descriptor : descriptors)
                            if (descriptor && descriptor->m_pDescriptor)
                                descriptor->on_device_create();
                };
                visit(environment.WeatherCycles);
                visit(environment.WeatherFXs);
            }
        };
        const auto before_sampler_rebind = [&]
        {
            release_ray_views();
            retire_weather_descriptors();
        };
        const auto after_sampler_rebind = [&]
        {
            rebind_ray_views();
            xr_string visibility_error;
            if (!rebind_visibility_samplers(visibility_error))
            {
                Msg("! [renderer-vulkan] visibility materials disabled after sampler update: %s", visibility_error.c_str());
                release_visibility_materials();
            }
            restore_weather_descriptors();
        };
        if (m_textures->texture_quality_changed())
        {
            const auto before_texture_reload = [&]
            {
                before_sampler_rebind();
                release_visibility_views();
                if (m_game_device)
                    m_game_device->detach_color_maps_for_asset_reload();
            };
            const auto after_texture_reload = [&]
            {
                rebind_ray_views();
                xr_string visibility_error;
                if (!refresh_visibility_views(visibility_error))
                {
                    Msg("! [renderer-vulkan] visibility materials disabled after texture quality update: %s", visibility_error.c_str());
                    release_visibility_materials();
                }
                if (m_game_device)
                {
                    xr_string color_map_error;
                    if (!m_game_device->refresh_color_maps_after_asset_reload(color_map_error))
                        Msg("! [renderer-vulkan] color maps unavailable after texture quality change: %s", color_map_error.c_str());
                }
                restore_weather_descriptors();
            };
            if (!m_textures->reload_assets(error, before_texture_reload, after_texture_reload, true))
            {
                reset_end();
                xrDebug::Fatal(DEBUG_INFO, "Vulkan texture quality update failed: %s", error.c_str());
                return;
            }
        }
        if (!m_textures->update_sampler_settings(static_cast<float>(effective_texture_anisotropy()), g_texture_mip_bias, error, before_sampler_rebind,
                after_sampler_rebind))
        {
            reset_end();
            xrDebug::Fatal(DEBUG_INFO, "Vulkan sampler update failed: %s", error.c_str());
            return;
        }
    }
    if (!m_game_device->recreate_swapchain({ static_cast<u32>(drawable_width), static_cast<u32>(drawable_height) }, error, m_surface_state.replace_surface()))
    {
        reset_end();
        xrDebug::Fatal(DEBUG_INFO, "Vulkan swapchain recreation failed: %s", error.c_str());
        return;
    }
    refresh_engine_shader_defines();
    const VkExtent2D extent = m_game_device->window().frame().presentation_extent();
    width = extent.width;
    height = extent.height;
    half_width = static_cast<float>(width) * 0.5f;
    half_height = static_cast<float>(height) * 0.5f;
    m_game_device->clear_reset_required();
    m_surface_state.finish_reset(drawable_width, drawable_height);
    const VkExtent2D scene_extent = m_game_device->window().frame().extent();
    Msg("[renderer-vulkan] swapchain.reset ready logical=%ux%u extent=%ux%u scene=%ux%u present-mode=%d", width, height, extent.width, extent.height,
        scene_extent.width, scene_extent.height, static_cast<int>(m_game_device->window().frame().present_mode()));
    reset_end();
}

void VulkanLevelRender::reset_begin()
{
    interrupt_benchmark("surface reset");
    R_ASSERT2(m_game_device && !m_reset_in_progress && !m_frame_phase.active(), "Vulkan renderer reset_begin requires an idle initialized renderer");
    xr_string error;
    if (!m_game_device->prepare_for_reset(error))
    {
        xrDebug::Fatal(DEBUG_INFO, "Vulkan renderer reset preparation failed: %s", error.c_str());
        return;
    }
    m_reset_in_progress = true;
}

void VulkanLevelRender::reset_end()
{
    R_ASSERT2(m_reset_in_progress, "Vulkan renderer reset_end without reset_begin");
    m_reset_in_progress = false;
}

DeviceState VulkanLevelRender::GetDeviceState()
{
    if (!m_game_device || !m_window || !m_game_device->window().device())
        return DeviceState::Lost;
    if (m_game_device->device_lost())
    {
        if (!m_device_loss_reported)
        {
            m_device_loss_reported = true;
            Msg("! [renderer-vulkan] VK_ERROR_DEVICE_LOST: stopping gameplay; restart the app to create a new Vulkan "
                "device");
            m_game_device->window().log_device_loss_checkpoints();
            FlushLog();
            Engine.Event.Defer("KERNEL:quit");
        }
        return DeviceState::Lost;
    }
    if (m_pass && m_pass->forward_only() != bool(g_use_forward_plus))
        m_game_device->request_reset();
    if (m_textures)
    {
        if (m_textures->texture_quality_changed())
            m_game_device->request_reset();
    }
    int drawable_width = 0, drawable_height = 0;
    SDL_Vulkan_GetDrawableSize(m_window, &drawable_width, &drawable_height);
    switch (m_surface_state.state(drawable_width, drawable_height, m_game_device->device_lost(), m_game_device->reset_required() || m_game_device->surface_lost()))
    {
    case SurfaceState::Lost:      return DeviceState::Lost;
    case SurfaceState::NeedReset: return DeviceState::NeedReset;
    case SurfaceState::Normal:    return DeviceState::Normal;
    }
    return DeviceState::Lost;
}

void VulkanLevelRender::OnAppLifecycleChanged(bool active)
{
    if (!m_game_device || !m_surface_state.change_activity(active))
        return;
    if (!active)
    {
        if (!m_game_device->wait_idle())
            Msg("! Vulkan: device idle wait failed while suspending the Android surface");
        return;
    }

    // The lifecycle state requests a new surface once a drawable returns.
}

void VulkanLevelRender::SetupStates()
{
    R_ASSERT2(m_game_device && m_game_device->window().device(), "Vulkan renderer state setup requires a created Vulkan device");
    R_ASSERT2(m_device_resource_state.setup_states(), "Vulkan renderer SetupStates was called before device creation");
    m_game_device->ui().setup_states();
}

void VulkanLevelRender::OnCameraUpdated()
{
    m_camera_state.on_camera_updated(Device.mFullTransform.m, Device.vCameraPosition.x, Device.vCameraPosition.y, Device.vCameraPosition.z);
    update_view_frustum();
}

void VulkanLevelRender::SetCacheXform(Fmatrix& view, Fmatrix& project)
{
    m_camera_state.set_cache_xform(view.m, project.m);
    update_view_frustum();
}

void VulkanLevelRender::update_view_frustum()
{
    // Tracers and shared visibility queries read IRender::ViewBase before
    // Calculate. Keep it in sync with the camera, as the other renderers do.
    Fmatrix transform = current_view_projection();
    ViewBase.CreateFromMatrix(transform, FRUSTUM_P_LRTB | FRUSTUM_P_FAR);
}

IRender::RenderContext VulkanLevelRender::GetCurrentContext() const
{
    static_assert(VulkanRenderContextState::NO_CONTEXT == IRender::NoContext);
    static_assert(VulkanRenderContextState::PRIMARY_CONTEXT == IRender::PrimaryContext);
    static_assert(VulkanRenderContextState::HELPER_CONTEXT == IRender::HelperContext);
    return static_cast<IRender::RenderContext>(m_context_state.current());
}

void VulkanLevelRender::MakeContextCurrent(IRender::RenderContext context)
{
    R_ASSERT2(m_context_state.make_current(static_cast<int>(context)), "Vulkan renderer received an unknown render context");
}

Fmatrix VulkanLevelRender::current_view_projection() const
{
    Fmatrix result = Device.mFullTransform;
    if (m_camera_state.has_view_projection())
        m_camera_state.copy_view_projection(result.m);
    return result;
}

void VulkanLevelRender::OnDeviceCreate(pcstr shader_archive)
{
    R_ASSERT2(m_game_device && m_game_device->window().device(), "Vulkan renderer resources require a created Vulkan device");
    R_ASSERT2(m_device_resource_state.setup_states(), "Vulkan renderer resources require SetupStates first");
    if (m_device_resource_state.can_create_factory_objects())
        return;

    IReader* shader_file = shader_archive ? FS.r_open(shader_archive) : nullptr;
    xr_string shader_error;
    if (!shader_file || !m_textures->load_blender_library(*shader_file, shader_error))
    {
        if (shader_file)
            FS.r_close(shader_file);
        xrDebug::Fatal(DEBUG_INFO, "Vulkan shaders.xr material library failed (%s): %s", shader_archive ? shader_archive : "<null>",
            shader_error.empty() ? "missing archive" : shader_error.c_str());
        return;
    }
    // The VFS may have opened this virtual path from a .db/.xdb archive.
    // An explicit diagnostic switch exports the exact selected file (including
    // loose mod overrides) without teaching the renderer any archive format.
    if (std::strstr(Core.Params, "-vk_export_shaders_xr"))
    {
        string_path exported;
        FS.update_path(exported, "$app_data_root$", "vulkan-shaders.xr");
        IWriter* output = FS.w_open(exported);
        if (output)
        {
            // load_blender_library uses open_chunk(), which changes the
            // reader cursor. pointer() points at that cursor, not at byte 0.
            shader_file->seek(0);
            output->w(shader_file->pointer(), shader_file->length());
            FS.w_close(output);
            Msg("[renderer-vulkan] shaders.xr exported file='%s' bytes=%zu", exported, shader_file->length());
        }
        else
            Msg("! [renderer-vulkan] could not export shaders.xr to '%s'", exported);
    }
    FS.r_close(shader_file);
    Msg("[renderer-vulkan] materials.ready shaders.xr blender-count=%zu", m_textures->blender_count());

    m_game_device->ui().CreateUIGeom();
    if (auto* utils = dynamic_cast<VulkanDrawUtils*>(GEnv.DU))
        utils->OnDeviceCreate();
    R_ASSERT2(m_device_resource_state.device_resources_created(), "Vulkan renderer device resources were created out of order");
}

void VulkanLevelRender::OnDeviceDestroy(bool)
{
    if (m_device && m_wait_idle)
        R_ASSERT2(retirement_idle(m_device, m_wait_idle), "Vulkan UI teardown requires idle GPU frames");
    if (auto* utils = dynamic_cast<VulkanDrawUtils*>(GEnv.DU))
        utils->OnDeviceDestroy();
#ifdef DEBUG
    if (auto* debug = dynamic_cast<VulkanDebugRender*>(GEnv.DRender))
        debug->OnDeviceDestroy();
#endif
    if (m_game_device && m_textures)
        for (const auto& [name, texture] : m_imgui_textures)
            m_textures->release_ui(texture.descriptor, m_game_device->ui_pass());
    m_imgui_textures.clear();
    m_screenshot.reset();
    destroy_all_models();
    if (!m_game_device)
    {
        level_Unload();
        return;
    }

    // level_Unload waits for submitted work before dropping level buffers.
    level_Unload();
    m_game_device->ui().DestroyUIGeom();
    R_ASSERT2(m_device_resource_state.device_resources_destroyed(), "Vulkan renderer device resources were not active during destruction");
}

xr_unique_ptr<VulkanUIShader> VulkanLevelRender::create_ui_shader()
{
    R_ASSERT2(m_game_device && m_device_resource_state.can_create_factory_objects(), "Vulkan UI shaders require OnDeviceCreate before level loading");
    return m_game_device->create_ui_shader();
}

xr_unique_ptr<VulkanFontRender> VulkanLevelRender::create_font_render()
{
    R_ASSERT2(m_game_device && m_device_resource_state.can_create_factory_objects(), "Vulkan fonts require OnDeviceCreate before level loading");
    return m_game_device->create_font_render();
}

void VulkanLevelRender::Begin()
{
    R_ASSERT2(m_game_device && !m_frame_phase.active(), "Vulkan renderer Begin requires an initialized idle frame");
    if (m_assets_dirty)
        OnAssetsChanged();
    m_game_device->begin_frame();
    if (m_textures)
        m_textures->retire_completed_uploads();
    m_level.retire_completed_uploads();
    // A spawn burst can create many model instances before the next render.
    // Collect their completed staging buffers once at the frame boundary.
    retire_model_uploads();
    for (auto& mark : m_wallmarks)
        if (mark.model)
            mark.model->retire_completed_uploads();
    m_frame_draw_calls = m_frame_triangles = 0;
    m_scene_preparation = {};
    if (m_pass)
        m_pass->reset_draw_statistics();
    R_ASSERT2(m_frame_phase.begin(), "Vulkan renderer frame phase could not begin");
    m_frame_clear_target = m_clear_target_pending;
    m_clear_target_pending = false;
}

void VulkanLevelRender::Calculate()
{
    R_ASSERT2(m_game_device && m_frame_phase.active() && !m_frame_phase.world_calculated() && !m_frame_phase.world_rendered(),
        "Vulkan renderer Calculate requires one active frame");
    const bool sample_preparation = m_benchmark.recording() && vulkan_detailed_diagnostics();
    using Clock = std::chrono::steady_clock;
    auto section_start = sample_preparation ? Clock::now() : Clock::time_point{};
    const auto finish_section = [&](double& value)
    {
        if (sample_preparation)
        {
            const auto now = Clock::now();
            value = std::chrono::duration<double, std::milli>(now - section_start).count();
            section_start = now;
        }
    };

    // The game queries ROS from simulation, AI, rain and HUD code. Refresh its
    // environment and local-light values before the frame's render callbacks.
    const DeferredEnvironment environment = current_environment();
    m_light_database.Update(m_lights);
    m_game_device->queue_lights(m_light_database.SceneLights());
    if (!m_object_specifics.empty())
    {
        // The warmup light still renders during precache, but its intensity
        // must never be carried into gameplay by object lighting history.
        const auto* warmup = dynamic_cast<const VulkanLight*>(Device.GetPrecacheLight());
        std::optional<u64> excluded;
        if (warmup)
            excluded = warmup->snapshot().id;
        const bool rebuilt = m_object_scene_lights.refresh(m_light_database.SceneLights(), excluded);
        if (vulkan_diagnostic_sample(Device.dwFrame))
            Msg("[renderer-vulkan] lighting.object-grid frame=%u lights=%zu rebuilt=%d", Device.dwFrame, m_object_scene_lights.size(), int(rebuilt));
    }
    const unsigned initial_ray_budget = unsigned(std::max(g_ros_ray_budget, 0));
    unsigned ray_budget = initial_ray_budget, reused_rays = 0;
    const bool sample_rays = sample_preparation && Device.dwFrame % 300 == 0;
    const u64 static_revision = g_pGameLevel ? m_level.revision() : 0;
    for (size_t i = 0; i < m_object_specifics.size(); ++i)
    {
        auto* object = m_object_specifics[(i + Device.dwFrame) % m_object_specifics.size()];
        if (object)
            object->update(environment.ambient_color, environment.hemi_color, environment.sun_color, m_object_scene_lights, &m_light_database.HemiLights(), &ray_budget,
                m_game_device, static_revision, sample_rays ? &reused_rays : nullptr);
    }
    if (sample_rays)
        Msg("[renderer-vulkan] lighting.object-rays frame=%u requests=%u reused=%u", Device.dwFrame, initial_ray_budget - ray_budget, reused_rays);
    finish_section(m_scene_preparation.object_lighting_ms);

    xr_vector<u32> visible_roots;
    xr_vector<std::array<float, 4>> portal_openings;
    IGameObject* view_entity = g_pGameLevel ? g_pGameLevel->CurrentViewEntity() : nullptr;
    size_t camera_sector = view_entity ? view_entity->Sector() : IRender_Sector::INVALID_SECTOR_ID;
    const Fmatrix view_projection_matrix = current_view_projection();
    Fvector camera_position;
    if (m_camera_state.has_camera_position())
        camera_position.set(m_camera_state.camera_position()[0], m_camera_state.camera_position()[1], m_camera_state.camera_position()[2]);
    else
        camera_position.set(Device.vCameraPosition);
    if (g_pGameLevel)
    {
        for (float y : { -1.f, 1.f })
        {
            collide::rq_result hit;
            Fvector ray;
            ray.set(0, y, 0);
            const bool found = g_pGameLevel->ObjectSpace.RayPick(camera_position, ray, 500.f, collide::rqtStatic, hit, nullptr);
            const size_t static_sector = found ? g_pGameLevel->ObjectSpace.GetStaticTris()[hit.element].sector : IRender_Sector::INVALID_SECTOR_ID;
            const size_t selected = m_level.camera_sector(camera_position, ray, found ? hit.range : 500.f, static_sector);
            if (selected != IRender_Sector::INVALID_SECTOR_ID)
            {
                camera_sector = selected;
                break;
            }
        }
    }
    const auto selected_camera_sector = static_cast<IRender_Sector::sector_id_t>(camera_sector);
    if (selected_camera_sector != IRender_Sector::INVALID_SECTOR_ID && selected_camera_sector != m_last_camera_sector)
    {
        if (g_pGamePersistent)
            g_pGamePersistent->OnSectorChanged(selected_camera_sector);
        m_last_camera_sector = selected_camera_sector;
    }
    finish_section(m_scene_preparation.camera_sector_ms);
    if (!m_level.visible_sector_roots(camera_sector, view_projection_matrix, camera_position, visible_roots, portal_openings))
        m_level.all_level_roots(visible_roots);
    finish_section(m_scene_preparation.level_roots_ms);
    m_level.prepare_details(camera_position, psDeviceFlags.test(rsDrawDetails) ? float(effective_detail_radius()) : 0.f);
    finish_section(m_scene_preparation.detail_queue_ms);

    float view_projection[16];
    static_assert(sizeof(Fmatrix) == sizeof(view_projection));
    std::memcpy(view_projection, &view_projection_matrix, sizeof(view_projection));
    for (size_t index = 0; index < visible_roots.size(); ++index)
    {
        const u32 root = visible_roots[index];
        const LevelVisual* node = m_level.visual_node(root);
        const Fvector center = visual_center(node);
        const float distance = distance_squared(center, camera_position);
        m_game_device->queue_level_visual(root, view_projection, false, distance, nullptr,
            lod_for_distance(node ? node->bounds[9] : 0.f, distance, g_geometry_lod_scale), nullptr, portal_openings.empty() ? nullptr : &portal_openings[index]);
    }
    if (sample_preparation)
    {
        double root_queue_ms = 0;
        finish_section(root_queue_ms);
        m_scene_preparation.level_roots_ms += root_queue_ms;
    }

    // Game objects submit their models only when renderable_Render is called.
    // The static level roots above do not include actors, weapons, physics
    // objects or particles. Traverse the engine's spatial database just as the
    // other gameplay renderers do, then let add_Visual enqueue each submission.
    if (g_pGamePersistent && psDeviceFlags.test(rsDrawDynamic))
    {
        xr_vector<ISpatial*> visible;
        g_pGamePersistent->SpatialSpace.q_frustum(visible, 0, STYPE_RENDERABLE, ViewBase);
        for (ISpatial* spatial : visible)
        {
            if (!spatial)
                continue;
            IRenderable* renderable = spatial->dcast_Renderable();
            if (!renderable || !renderable->GetRenderData().visual)
                continue;
            renderable->renderable_Render(0, renderable);
        }
    }
    finish_section(m_scene_preparation.dynamic_models_ms);
    // Casters are selected independently of the camera visibility pass. In
    // first person the actor body and NPCs behind the camera never submit a
    // color draw, but must still cast shadows whenever a pass needs them.
    if (g_pGamePersistent && psDeviceFlags.test(rsDrawDynamic) && m_game_device->needs_model_shadow_casters())
    {
        xr_vector<ISpatial*> casters;
        g_pGamePersistent->SpatialSpace.q_sphere(casters, 0, STYPE_RENDERABLE, camera_position, sun_shadow_span(g_quality_preset));
        const auto submit_caster = [&](IRenderable* object)
        {
            if (!object || !object->renderable_ShadowGenerate())
                return;
            auto& data = object->GetRenderData();
            if (data.visual)
                queue_visual(object, data.visual, data.xform, true);
        };
        for (ISpatial* spatial : casters)
            submit_caster(spatial ? spatial->dcast_Renderable() : nullptr);
        // CActor::setVisible(!HUDview()) also removes STYPE_RENDERABLE, so a
        // spatial query alone cannot find the first-person body.
        if (g_pGameLevel)
        {
            submit_caster(g_pGameLevel->CurrentEntity());
            submit_caster(g_pGameLevel->CurrentViewEntity());
        }
    }
    finish_section(m_scene_preparation.shadow_casters_ms);
    if (g_pGameLevel && g_pGameLevel->pHUD)
        g_pGameLevel->pHUD->Render_Last(IRender::PrimaryContext);
    finish_section(m_scene_preparation.hud_ms);

    R_ASSERT2(m_frame_phase.calculate(), "Vulkan renderer world calculation is out of order");
}

bool VulkanLevelRender::UpdateProjectileTrail(u64 id, const Fvector& start, const Fvector& end, float width, u32 frame, float dt, u32 color)
{
    return m_game_device && m_game_device->update_projectile_trail(id, start, end, width, frame, dt, color);
}

void VulkanLevelRender::UpdateSmokeTrail(const Fvector& position, const Fvector& direction, float dt, bool hud)
{
    if (!m_game_device)
        return;
    Fvector corrected_position = position, corrected_direction = direction;
    if (hud && psHUD_FOV > 0.01f)
    {
        Fmatrix inverse_view, scale, scaled_view, warp;
        inverse_view.invert(Device.mView);
        scale.identity();
        scale._11 = scale._22 = 1.f / psHUD_FOV;
        scaled_view.mul(scale, Device.mView);
        warp.mul(inverse_view, scaled_view);
        warp.transform_tiny(corrected_position);
        warp.transform_dir(corrected_direction);
        corrected_direction.normalize_safe();
    }
    m_game_device->update_smoke_trail(corrected_position, corrected_direction, dt, Device.dwFrame);
}

void VulkanLevelRender::Render()
{
    R_ASSERT2(m_game_device && m_frame_phase.active() && m_frame_phase.world_calculated() && !m_frame_phase.world_rendered(),
        "Vulkan renderer Render requires a calculated world in the active frame");
    const bool sample_preparation = m_benchmark.recording() && vulkan_detailed_diagnostics();
    using Clock = std::chrono::steady_clock;
    const auto preparation_start = sample_preparation ? Clock::now() : Clock::time_point{};
    // Geometry is recorded into the deferred G-buffer at End(), after all
    // engine callbacks have queued their transforms and before the UI pass.
    if (g_pGamePersistent && g_pGameLevel)
    {
        auto& environment = g_pGamePersistent->Environment();
        environment.RenderSky();
        if (environment.eff_LensFlare)
            environment.eff_LensFlare->Render(true, false, false);
        environment.RenderClouds();
        if (environment.eff_Rain)
            environment.eff_Rain->Render();
        environment.RenderFlares();
        if (environment.eff_Thunderbolt)
            environment.eff_Thunderbolt->Render();
    }
    for (const VulkanGlow* glow : m_glows)
    {
        if (!glow || !glow->active() || glow->radius() <= EPS_L)
            continue;
        const auto& location = glow->position();
        const float facing =
            glow_facing(location, glow->direction(), { Device.vCameraPosition.x, Device.vCameraPosition.y, Device.vCameraPosition.z }, glow->radius());
        if (facing <= EPS_L)
            continue;
        Fvector center, right, up;
        center.set(location[0], location[1], location[2]);
        const auto direction = Fvector().sub(center, Device.vCameraPosition);
        const float distance = direction.magnitude();
        if (std::isfinite(distance) && distance > glow->radius())
        {
            auto& cached = m_glow_visibility[glow];
            if (cached.first == 0 || Device.dwFrame - cached.first >= 8)
            {
                collide::rq_result hit;
                Fvector ray;
                ray.div(direction, distance);
                cached.second = !g_pGameLevel->ObjectSpace
                                     .RayPick(Device.vCameraPosition, ray, distance - std::min(glow->radius() * 0.25f, 0.25f), collide::rqtStatic, hit, nullptr);
                cached.first = Device.dwFrame;
            }
            if (!cached.second)
                continue;
        }
        const VkDescriptorSet texture = m_game_device->glow_texture(glow->texture());
        if (!texture)
            continue;
        right.mul(Device.vCameraRight, glow->radius());
        up.mul(Device.vCameraTop, glow->radius());
        const auto& tint = glow->color();
        const u32 packed = color_rgba_f(tint[0] * facing, tint[1] * facing, tint[2] * facing, tint[3] * facing);
        auto& ui = m_game_device->ui();
        ui.SetGlow(texture, true);
        ui.CacheSetXformWorld(Fidentity);
        ui.CacheSetCullMode(IUIRender::cmNONE);
        ui.StartPrimitive(4, IUIRender::ptTriStrip, IUIRender::pttLIT);
        const float uv[4][2]{
            { 0, 0 },
            { 0, 1 },
            { 1, 0 },
            { 1, 1 }
        };
        const Fvector corners[4]{ Fvector().add(center, right).sub(up), Fvector().add(center, right).add(up), Fvector().sub(center, right).sub(up),
            Fvector().sub(center, right).add(up) };
        for (size_t i = 0; i < 4; ++i)
            ui.PushPoint(corners[i].x, corners[i].y, corners[i].z, packed, uv[i][0], uv[i][1]);
        ui.FlushPrimitive();
    }
    if (sample_preparation)
        m_scene_preparation.world_effects_ms = std::chrono::duration<double, std::milli>(Clock::now() - preparation_start).count();
    R_ASSERT2(m_frame_phase.render(), "Vulkan renderer world rendering is out of order");
}

void VulkanLevelRender::RenderMenu()
{
    R_ASSERT2(m_game_device && m_frame_phase.active(), "Vulkan renderer RenderMenu requires an active frame");
    R_ASSERT2(m_frame_phase.render_menu(), "Vulkan renderer menu callbacks are out of order");
    if (!g_pGamePersistent)
        return;

    // PP UI contains a distortion field, not displayable RGB. Keep its
    // batches separate so they can sample the completed menu image.
    g_pGamePersistent->OnRenderPPUI_main();
    m_game_device->ui().set_distortion(true);
    g_pGamePersistent->OnRenderPPUI_PP();
    m_game_device->ui().set_distortion(false);
}

void VulkanLevelRender::Clear()
{
    R_ASSERT2(m_game_device, "Vulkan renderer Clear requires an initialized device");
    // GBufferTargets begins each frame with clear load operations for albedo,
    // normal and depth, so this request is already part of the deferred pass.
    // Match D3D's optional backbuffer clear using the engine's existing flag.
    if (psDeviceFlags.test(rsClearBB))
        ClearTarget();
}

void VulkanLevelRender::ClearTarget()
{
    R_ASSERT2(m_game_device, "Vulkan renderer ClearTarget requires an initialized device");
    if (m_frame_phase.active())
        m_frame_clear_target = true;
    else
        m_clear_target_pending = true;
}

void VulkanLevelRender::End()
{
    R_ASSERT2(m_game_device && m_frame_phase.active(), "Vulkan renderer End requires a begun frame");
    R_ASSERT2(m_frame_phase.can_end(), "Vulkan renderer End was reached before the calculated world was rendered");
    // Loading overlays need the whole frame; a narrow gap at their bottom
    // otherwise exposes the already rendered level before user input.
    const bool loading = load_screen_renderer.IsActive();
    const bool render_world = m_frame_phase.world_rendered() && !loading;
    R_ASSERT2(m_frame_phase.end(), "Vulkan renderer frame end is out of order");

    float mvp[16];
    static_assert(sizeof(Fmatrix) == sizeof(mvp));
    const Fmatrix view_projection = current_view_projection();
    std::memcpy(mvp, &view_projection, sizeof(mvp));

    if (render_world)
        for (auto it = m_wallmarks.begin(); it != m_wallmarks.end();)
        {
            Wallmark& mark = *it;
            if (mark.remaining_ttl <= 0.f)
            {
                m_game_device->retire(std::move(mark.model));
                it = m_wallmarks.erase(it);
                continue;
            }
            Fvector object_center = mark.center;
            if (mark.skeleton && mark.bone < mark.skeleton->LL_BoneCount())
            {
                mark.skeleton->CalculateBones();
                mark.skeleton->LL_GetBoneInstance(mark.bone).mRenderTransform.transform_tiny(object_center, mark.center);
            }
            Fvector world_center = object_center;
            if (mark.transform)
                mark.transform->transform_tiny(world_center, object_center);
            const bool visible = ViewBase.testSphere_dirty(world_center, mark.radius);
            const float opacity = mark.lifetime > 0.f ? std::clamp(mark.remaining_ttl / mark.lifetime, 0.f, 1.f) : 1.f;
            Fmatrix transform = view_projection;
            if (mark.transform)
                transform.mul(view_projection, *mark.transform);
            float matrix[16];
            std::memcpy(matrix, &transform, sizeof(matrix));
            m_game_device->queue_model(*mark.model, mark.skeleton, matrix, false, distance_squared(world_center, Device.vCameraPosition), mark.model.get(), 1.f,
                mark.transform, nullptr, false, nullptr, opacity);
            // The final draw still references this model. Retire it on the next
            // world frame, after this draw has been submitted.
            mark.remaining_ttl -= std::max(Device.fTimeDelta, 0.f) * (visible ? .1f : 1.f);
            ++it;
        }

    const DeferredEnvironment environment = current_environment();
    DeferredLight light = make_environment_deferred_light(environment);
    for (unsigned i = 0; i < 3; ++i)
        light.color[i] *= g_sun_enabled ? g_sun_scale : 0.f;
    m_postprocess.grade[0] = m_gamma;
    m_postprocess.grade[1] = m_brightness;
    m_postprocess.grade[2] = m_contrast;
    m_postprocess.noise[3] = Device.fTimeGlobal;
    m_game_device->set_postprocess(m_postprocess, m_color_map_a, m_color_map_b);
    FrameStatus status = FrameStatus::Presented;
    xr_string error;
    const bool clear_target = m_frame_clear_target || loading;
    m_frame_clear_target = false;
    const bool capture_cpu_frame = m_benchmark.recording() && vulkan_detailed_diagnostics();
    m_game_device->window().frame().capture_cpu_recording(capture_cpu_frame);
    const auto cpu_begin = std::chrono::steady_clock::now();
    if (!m_game_device->render(m_level, mvp, light, status, error, render_world, clear_target, &environment))
    {
        const auto elapsed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - cpu_begin).count();
        m_repeated_render_errors = error == m_last_render_error ? m_repeated_render_errors + 1 : 1;
        m_last_render_error = error;
        interrupt_benchmark("frame submission failed");
        if (m_repeated_render_errors <= 4 || (m_repeated_render_errors & (m_repeated_render_errors - 1)) == 0)
            Msg("! Vulkan frame recording/submission failed occurrence=%u frame=%u precache=%u world=%d cpu=%.2fms: %s", m_repeated_render_errors,
                Device.dwFrame, Device.dwPrecacheFrame, render_world ? 1 : 0, elapsed, error.c_str());
        return;
    }
    if (m_repeated_render_errors)
        Msg("[renderer-vulkan] frame recording recovered after %u failures reason=%s", m_repeated_render_errors, m_last_render_error.c_str());
    m_repeated_render_errors = 0;
    m_last_render_error.clear();
    const auto now = std::chrono::steady_clock::now();
    const double cpu_ms = std::chrono::duration<double, std::milli>(now - cpu_begin).count();
    if (vulkan_detailed_diagnostics() && Device.dwPrecacheFrame && (Device.dwPrecacheFrame == Device.dwPrecacheTotal || Device.dwPrecacheFrame % 10 == 0))
        Msg("[renderer-vulkan] frame.end frame=%u precache=%u status=%d cpu=%.2fms ui-draws=%u", Device.dwFrame, Device.dwPrecacheFrame,
            static_cast<int>(status), cpu_ms, m_game_device->last_ui_draw_calls());
    const double frame_ms = m_last_metric_frame.time_since_epoch().count() ? std::chrono::duration<double, std::milli>(now - m_last_metric_frame).count() : cpu_ms;
    m_last_metric_frame = now;
    if (status == FrameStatus::Presented)
        save_screenshot();
    if (m_pass)
    {
        m_frame_draw_calls = m_pass->draw_calls() + m_game_device->last_ui_draw_calls();
        m_frame_triangles = m_pass->triangles() + m_game_device->last_ui_triangles();
    }
    const auto gpu_ms = m_game_device->window().frame().take_gpu_frame_ms();
    VulkanFrameSample sample{};
    if (m_benchmark.active() || vulkan_detailed_diagnostics())
    {
        const auto start = capture_cpu_frame ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        const auto geometry_bytes = m_level.geometry_bytes() + model_geometry_bytes();
        if (capture_cpu_frame)
            m_scene_preparation.geometry_metric_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        sample = { frame_ms, cpu_ms, gpu_ms, m_textures ? m_textures->resident_bytes() : 0, geometry_bytes, m_frame_draw_calls, m_game_device->frame_memory() };
        if (vulkan_detailed_diagnostics())
            m_metrics.record(sample);
    }
    const bool was_recording = m_benchmark.recording();
    const bool eligible = render_world &&
        Device.dwPrecacheFrame == 0 &&
        Device.b_is_Active &&
        !Device.Paused() &&
        (!Console || !Console->bVisible) &&
        (!g_pGamePersistent || !g_pGamePersistent->IsMainMenuActive());
    VulkanFrameBenchmark::CpuFrame cpu_frame;
    if (capture_cpu_frame)
    {
        const auto& timing = m_game_device->window().frame().cpu_timing();
        const auto& stats = Device.GetStats();
        // The end-to-end interval starts at the end of the preceding render.
        // Its parallel wait is published after that render returns.
        cpu_frame = { Device.dwFrame, stats.fFrameMoveReal, stats.fParallelWaitReal, timing.acquire_ms, timing.fence_ms - timing.image_fence_ms,
            timing.image_fence_ms, timing.record_ms, timing.recording.forward_ms, timing.present_ms, m_scene_preparation };
    }
    if (m_benchmark.frame(std::chrono::duration<double, std::milli>(now.time_since_epoch()).count(), sample, eligible, status == FrameStatus::Presented,
            capture_cpu_frame ? &cpu_frame : nullptr))
        save_benchmark();
    else if (!was_recording && m_benchmark.recording())
        Msg("[renderer-vulkan] benchmark.started frames=%u", m_benchmark.requested_frames());
    if (status == FrameStatus::RecreateRequired)
        m_surface_state.request_reset();
}

void VulkanLevelRender::bind_level_device(VulkanGameDevice& resources)
{
    auto& window = resources.window();
    bind_level_device(window.device(), window.queue(), window.frame().command_pool(), window.physical().memory, resources.buffer_upload(), resources.textures(),
        resources.deferred(), resources.device_wait_idle_proc());
    m_game_device = &resources;
    refresh_engine_shader_defines();
    set_gpu_particle_emitters(resources.gpu_particle_emitters());
    resources.use_scene_visibility(true);
}

void VulkanLevelRender::refresh_engine_shader_defines()
{
    if (!m_game_device)
        return;
    const VulkanWindowDevice& window = m_game_device->window();
    // These defaults are shared by runtime-created pipelines. The legacy
    // shader_compile hook adds its per-shader skinning and sample options
    // separately; do not persist those transient values as pipeline defaults.
    m_game_device->shader_resources().set_engine_defines(engine_shader_defines(window, -1, -1, static_cast<u32>(window.frame().scene_samples())));
}

void VulkanLevelRender::bind_level_device(VkDevice device, VkQueue queue, VkCommandPool pool, const VkPhysicalDeviceMemoryProperties& memory,
    const BufferUploadDispatch& upload, GameTextureFactory& textures, DeferredPass& pass, PFN_vkDeviceWaitIdle wait_idle)
{
    level_Unload();
    if (m_game_device)
        m_game_device->use_scene_visibility(false);
    set_gpu_particle_emitters(nullptr);
    m_game_device = nullptr;
    m_device = device;
    m_queue = queue;
    m_pool = pool;
    m_memory = memory;
    m_upload = upload;
    m_textures = &textures;
    m_pass = &pass;
    m_wait_idle = wait_idle;
}

void VulkanLevelRender::flush_render_failures()
{
    if (m_repeated_render_errors)
        Msg("! [renderer-vulkan] frame recording generation ended failures=%u reason=%s", m_repeated_render_errors, m_last_render_error.c_str());
    m_repeated_render_errors = 0;
    m_last_render_error.clear();
}

void VulkanLevelRender::flush_resource_failures()
{
    m_resource_failures.report_repeats(
        [](const xr_string& context, u64 count)
        {
            Msg("! [renderer-vulkan] repeated resource failure %s occurrences=%llu", context.c_str(), static_cast<unsigned long long>(count));
        });
    m_resource_failures.clear();
}

void VulkanLevelRender::retire_model_uploads()
{
    auto completed = std::remove_if(m_pending_model_uploads.begin(), m_pending_model_uploads.end(),
        [](const std::weak_ptr<GpuModel>& weak)
        {
            auto model = weak.lock();
            return !model || model->retire_completed_uploads();
        });
    m_pending_model_uploads.erase(completed, m_pending_model_uploads.end());
}

void VulkanLevelRender::level_Load(IReader* reader)
{
    m_last_camera_sector = IRender_Sector::INVALID_SECTOR_ID;
    flush_render_failures();
    flush_resource_failures();
    R_ASSERT2(!m_frame_phase.active(), "Vulkan level replacement requires an idle frame");
    R_ASSERT2(reader && m_device && m_queue && m_pool && m_textures && m_pass && m_wait_idle && m_device_resource_state.can_load_level(),
        "Vulkan level load requires OnDeviceCreate and an initialized gameplay device");
    // Replacing a level must wait for every submitted draw before its buffers
    // and visual identities are released. Uploads use the same graphics queue.
    const VkResult idle_result = m_wait_idle(m_device);
    if (idle_result != VK_SUCCESS)
        Msg("! [renderer-vulkan] level.load device wait failed result=%d", int(idle_result));
    R_ASSERT2(idle_result == VK_SUCCESS, "Vulkan queue did not become idle before level load");
    if (m_game_device)
        m_game_device->discard_scene_draws();
    m_wallmarks.clear();
    m_pending_model_uploads.clear();
    models_Clear(true);
    m_model_bases.clear();
    m_motion_sets.clear();
    m_geometry_models_dirty = true;
    m_model_gpu_cache.clear();
    release_visibility_materials();
    release_ray_materials();
    xr_string error;
    PFN_vkGetBufferDeviceAddress ray_address = nullptr;
    if (m_game_device && m_game_device->window().ray_tracing_enabled())
    {
        ray_address = m_game_device->ray_device().dispatch.get_buffer_address;
        R_ASSERT2(ray_address, "RT-enabled Vulkan device lacks buffer device address procedure");
    }
    const VulkanWindowDevice* device_owner = m_game_device ? &m_game_device->window() : nullptr;
    if (!m_level.load(*reader, m_device, m_queue, m_pool, m_memory, m_upload, *m_textures, *m_pass, error, ray_address,
            device_owner ? device_owner->device_proc() : nullptr, device_owner ? device_owner->physical().properties.limits.maxStorageBufferRange : 0))
    {
        Msg("! [renderer-vulkan] level.load file=$level$/level failed: %s", error.c_str());
        xrDebug::Fatal(DEBUG_INFO, "Vulkan level load file=$level$/level failed: %s", error.c_str());
    }
    if (device_owner &&
        (device_owner->physical().graphics_queue_flags & VK_QUEUE_COMPUTE_BIT) &&
        !m_level.enable_gpu_details(device_owner->device_proc(), device_owner->physical().properties.limits, error))
        Msg("! [renderer-vulkan] GPU detail preparation unavailable: %s", error.c_str());
    if (device_owner && (device_owner->physical().graphics_queue_flags & VK_QUEUE_COMPUTE_BIT) && !m_game_device->enable_level_detail_interaction(m_level, error))
        Msg("! [renderer-vulkan] GPU detail interaction unavailable: %s", error.c_str());
    if (ray_address)
    {
        const auto& window = m_game_device->window();
        const auto& ray = m_game_device->ray_device();
        if (ray.valid)
        {
            const auto& acceleration = ray.acceleration;
            const auto& indexing = ray.indexing;
            const auto& dispatch = ray.dispatch;
            if (!m_level.build_ray_scene(m_queue, dispatch, acceleration, error))
                Msg("! [renderer-vulkan] level ray scene unavailable: %s", error.c_str());
            else if (m_level.ray_scene_address())
                Msg("[renderer-vulkan] level ray scene ready BLAS batches=%zu", m_level.ray_geometry_batches().size());
            const auto& ray_names = m_level.ray_texture_names();
            m_ray_material_names = ray_names;
            m_ray_diffuse_material_names = m_level.ray_diffuse_texture_names();
            m_ray_diffuse_material_linear = m_level.ray_diffuse_texture_linear();
            if (m_level.ray_scene_address() && window.bindless_textures_enabled())
            {
                const u32 required_slots = std::max(1u, static_cast<u32>(ray_names.size()));
                const u32 limit = ray_query_texture_capacity(window.physical().properties, indexing, acceleration);
                const u64 diffuse_base = m_ray_diffuse_material_names.size();
                const u64 total_limit = indexing.maxUpdateAfterBindDescriptorsInAllPools;
                const u64 base_total = u64(required_slots) + diffuse_base;
                const u64 spare = base_total <= total_limit ? total_limit - base_total : 0;
                const u32 alpha_reserve = static_cast<u32>(std::min<u64>(std::min<u64>(64u, spare / 2), limit >= required_slots ? limit - required_slots : 0));
                const u32 diffuse_reserve =
                    static_cast<u32>(std::min<u64>(std::min<u64>(128u, spare - alpha_reserve), limit >= diffuse_base ? limit - diffuse_base : 0));
                const auto& scene = m_level.ray_scene();
                const auto max_buffer_range = window.physical().properties.limits.maxStorageBufferRange;
                const bool buffers_fit = scene.hit_batch_buffer().size() <= max_buffer_range &&
                    scene.hit_geometry_buffer().size() <= max_buffer_range &&
                    scene.texture_transform_buffer(0).size() <= max_buffer_range;
                if (required_slots > limit)
                    Msg("! [renderer-vulkan] level ray materials need %u bindless slots; GPU limit=%u", required_slots, limit);
                else if (!buffers_fit)
                    Msg("! [renderer-vulkan] level ray material buffers exceed GPU storage buffer range=%u", max_buffer_range);
                else
                {
                    bool ready = m_ray_materials.initialize(m_device, window.device_proc(), required_slots + alpha_reserve, error, 0, window.nvrhi_device());
                    for (size_t slot = 0; ready && slot < ray_names.size(); ++slot)
                    {
                        VkImageView view = VK_NULL_HANDLE;
                        ready = m_textures->projection_texture(ray_names[slot], view, error);
                        if (ready)
                        {
                            m_ray_material_views.push_back(view);
                            ready = m_ray_materials.write(static_cast<u32>(slot), view, m_textures->sampler(), error);
                        }
                    }
                    if (ready && !m_textures->finish_uploads())
                    {
                        error = "ray material texture uploads did not complete";
                        ready = false;
                    }
                    if (ready &&
                        window.physical().ray_tracing.ray_query &&
                        !m_ray_queries.initialize(m_device, window.device_proc(), FrameContext::FRAMES_IN_FLIGHT, VK_NULL_HANDLE, m_ray_materials, error,
                            window.nvrhi_device()))
                        ready = false;
                    if (ready && m_ray_queries.ready() && !m_game_device->prepare_ray_frames(error))
                        ready = false;
                    if (ready && m_ray_queries.ready())
                        m_game_device->set_ray_queries(&m_ray_queries, &m_ray_materials);
                    if (ready && m_ray_queries.ready() && !m_level.ray_diffuse_texture_names().empty())
                    {
                        error.clear();
                        const auto& diffuse_names = m_level.ray_diffuse_texture_names();
                        const u64 diffuse_slots = diffuse_names.size();
                        const u64 pool_slots = u64(required_slots) + alpha_reserve + diffuse_slots + diffuse_reserve;
                        bool diffuse_ready = diffuse_slots <= limit && pool_slots <= indexing.maxUpdateAfterBindDescriptorsInAllPools;
                        if (diffuse_ready)
                            diffuse_ready = m_ray_diffuse_materials.initialize(m_device, window.device_proc(), static_cast<u32>(diffuse_slots + diffuse_reserve),
                                error, 0, window.nvrhi_device());
                        for (size_t slot = 0; diffuse_ready && slot < diffuse_names.size(); ++slot)
                        {
                            VkImageView view = VK_NULL_HANDLE;
                            diffuse_ready = m_textures->projection_texture(diffuse_names[slot], view, error, m_level.ray_diffuse_texture_linear()[slot] != 0);
                            if (diffuse_ready)
                            {
                                m_ray_diffuse_material_views.push_back(view);
                                diffuse_ready = m_ray_diffuse_materials.write(static_cast<u32>(slot), view, m_textures->sampler(), error);
                            }
                        }
                        if (diffuse_ready && !m_textures->finish_uploads())
                        {
                            error = "ray diffuse texture uploads did not complete";
                            diffuse_ready = false;
                        }
                        if (diffuse_ready)
                            diffuse_ready = m_ray_surfaces.initialize(m_device, window.device_proc(), FrameContext::FRAMES_IN_FLIGHT,
                                window.physical().properties.limits, indexing, m_ray_diffuse_materials, VK_NULL_HANDLE, error, window.nvrhi_device());
                        if (diffuse_ready)
                            diffuse_ready = m_game_device->prepare_indirect_frames(m_ray_surfaces, m_ray_materials, error);
                        if (!diffuse_ready)
                        {
                            Msg("! [renderer-vulkan] ray diffuse materials unavailable: %s", error.empty() ? "GPU descriptor limits exceeded" : error.c_str());
                            release_ray_diffuse_materials();
                        }
                        else
                        {
                            m_game_device->set_model_ray_preparer(
                                [this](GpuModel& model, IKinematics* skeleton, const ModelRayKey& key, VkCommandBuffer command,
                                    const VkTransformMatrixKHR& transform, RayGeometryBatch& batch, xr_vector<TextureMatrixSet>& matrices, bool& updated,
                                    xr_string& reason)
                                {
                                    return prepare_model_ray_batch(model, skeleton, key, command, transform, batch, matrices, updated, reason);
                                });
                            Msg("[renderer-vulkan] ray diffuse material table ready textures=%zu", diffuse_names.size());
                        }
                    }
                    if (ready)
                        Msg("[renderer-vulkan] level ray material table ready textures=%zu", m_ray_material_views.size());
                    else
                    {
                        Msg("! [renderer-vulkan] level ray material table unavailable: %s", error.c_str());
                        release_ray_materials();
                    }
                }
            }
        }
        else
            Msg("! [renderer-vulkan] level ray scene properties procedure unavailable");
    }
    if (device_owner && !prepare_visibility_materials(*device_owner, error))
        Msg("! [renderer-vulkan] visibility buffer materials unavailable: %s", error.c_str());
    if (m_game_device)
    {
        m_game_device->prepare_level_pipelines();
        m_game_device->set_fog_volumes(load_fog_volumes());
    }
    m_light_database.Load(*reader);
    Msg("[renderer-vulkan] level.load ready visuals=%zu models=%zu textures=%zu", m_level.visual_count(), m_level.model_count(), m_textures->resident_count());
}

bool VulkanLevelRender::WantsWaterContacts() const
{
    return m_game_device && m_game_device->waves().enabled();
}

void VulkanLevelRender::WaterContact(const Fvector& position, float power)
{
    if (m_game_device)
        m_game_device->waves().contact(position.x, position.y, position.z, power);
}

void VulkanLevelRender::level_Unload()
{
    if (m_game_device)
    {
        m_game_device->set_fog_volumes({});
        m_game_device->waves().reset();
    }
    if (m_textures)
        m_textures->end_level_requests();
    m_last_camera_sector = IRender_Sector::INVALID_SECTOR_ID;
    interrupt_benchmark("level unloaded");
    m_light_database.Unload();
    m_object_scene_lights.reset();
    flush_render_failures();
    flush_resource_failures();
    R_ASSERT2(!m_frame_phase.active(), "Vulkan level unload requires an idle frame");
    if (m_device && m_wait_idle)
        R_ASSERT2(retirement_idle(m_device, m_wait_idle), "Vulkan queue did not become idle before level unload");
    if (m_game_device)
    {
        m_game_device->discard_scene_draws();
        m_game_device->release_level_glows();
    }
    m_wallmarks.clear();
    m_glow_visibility.clear();
    m_pending_model_uploads.clear();
    models_Clear(true);
    m_model_bases.clear();
    m_motion_sets.clear();
    m_geometry_models_dirty = true;
    m_model_gpu_cache.clear();
    release_visibility_materials();
    release_ray_materials();
    m_level.destroy();
}

bool VulkanLevelRender::prepare_visibility_materials(const VulkanWindowDevice& window, xr_string& error)
{
    const auto& names = m_level.visibility_textures();
    const auto& cubes = m_level.visibility_cubemaps();
    error.clear();
    pcstr enabled = SDL_getenv("XRAY_VK_VISIBILITY_BUFFER");
    if (!enabled ||
        std::strcmp(enabled, "1") != 0 ||
        names.empty() ||
        !window.bindless_textures_enabled() ||
        !(window.physical().graphics_queue_flags & VK_QUEUE_COMPUTE_BIT))
        return true;

    auto get_properties = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(window.instance_proc()(window.instance(), "vkGetPhysicalDeviceProperties2"));
    if (!get_properties)
    {
        error = "descriptor indexing properties unavailable";
        return false;
    }
    VkPhysicalDeviceDescriptorIndexingProperties indexing{};
    indexing.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_PROPERTIES;
    VkPhysicalDeviceProperties2 properties{};
    properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    properties.pNext = &indexing;
    get_properties(window.physical().handle, &properties);
    const u64 count = u64(names.size()) + cubes.size();
    const u64 total = u64(m_ray_materials.capacity()) + m_ray_diffuse_materials.capacity() + count;
    const auto capacity = visibility_texture_capacity(properties.properties, indexing);
    if (count > capacity || count > UINT32_MAX || total > indexing.maxUpdateAfterBindDescriptorsInAllPools)
    {
        error = "visibility materials exceed descriptor indexing limits";
        return false;
    }
    if (!m_visibility_materials
            .initialize(m_device, window.device_proc(), static_cast<u32>(names.size()), error, static_cast<u32>(cubes.size()), window.nvrhi_device()))
        return false;

    const bool ready = refresh_visibility_views(error);
    if (ready)
    {
        auto passes = xr_make_unique<VisibilityPasses>();
        if (passes->initialize(m_device, window.device_proc(), properties.properties.limits, FrameContext::FRAMES_IN_FLIGHT,
                static_cast<u32>(m_level.visibility_draw_ranges().size()), m_pass->pipeline_cache(), m_visibility_materials, read_engine_shader, error,
                m_pass->scene_device()))
        {
            m_visibility_passes = std::move(passes);
            m_game_device->set_level_visibility(m_visibility_passes.get(), &m_visibility_materials);
            return true;
        }
    }
    release_visibility_materials();
    return false;
}

void VulkanLevelRender::release_visibility_views()
{
    if (m_textures)
    {
        for (VkImageView view : m_visibility_material_views)
            m_textures->release_environment(view);
        for (VkImageView view : m_visibility_cube_views)
            m_textures->release_environment(view);
    }
    m_visibility_material_views.clear();
    m_visibility_cube_views.clear();
}

bool VulkanLevelRender::refresh_visibility_views(xr_string& error)
{
    if (!m_visibility_materials.set())
    {
        error.clear();
        return true;
    }
    const auto& names = m_level.visibility_textures();
    const auto& cubes = m_level.visibility_cubemaps();
    if (!m_textures ||
        !m_visibility_material_views.empty() ||
        !m_visibility_cube_views.empty() ||
        names.size() != m_visibility_materials.capacity() ||
        cubes.size() != m_visibility_materials.cube_capacity())
    {
        error = "visibility texture reload has inconsistent material state";
        return false;
    }
    m_visibility_material_views.reserve(names.size());
    for (const auto& texture : names)
    {
        VkImageView view{};
        if (!m_textures->projection_texture(texture.name, view, error, texture.linear))
            return false;
        m_visibility_material_views.push_back(view);
    }
    m_visibility_cube_views.reserve(cubes.size());
    for (const auto& name : cubes)
    {
        VkImageView view{};
        if (!m_textures->environment(name, view, error))
            return false;
        m_visibility_cube_views.push_back(view);
        ShaderImageShape shape{};
        if (!m_textures->image_shape(view, shape) || shape.dimension != ShaderImageDimension::Cube || shape.arrayed)
        {
            error = "visibility environment texture must be a single cubemap: " + name;
            return false;
        }
    }
    if (!m_textures->finish_uploads())
    {
        error = "visibility texture uploads did not complete";
        return false;
    }
    return rebind_visibility_samplers(error);
}

bool VulkanLevelRender::rebind_visibility_samplers(xr_string& error)
{
    if (!m_visibility_materials.set())
    {
        error.clear();
        return true;
    }
    const auto& names = m_level.visibility_textures();
    const auto& cubes = m_level.visibility_cubemaps();
    if (!m_textures ||
        names.size() != m_visibility_material_views.size() ||
        names.size() != m_visibility_materials.capacity() ||
        cubes.size() != m_visibility_cube_views.size() ||
        cubes.size() != m_visibility_materials.cube_capacity())
    {
        error = "visibility sampler update has inconsistent material state";
        return false;
    }
    for (u32 slot = 0; slot < names.size(); ++slot)
    {
        const auto sampler = names[slot].lightmap ? m_textures->lightmap_sampler() : names[slot].clamp ? m_textures->clamp_sampler() : m_textures->sampler();
        if (!m_visibility_materials.write(slot, m_visibility_material_views[slot], sampler, error, VK_IMAGE_LAYOUT_GENERAL))
            return false;
    }
    for (u32 slot = 0; slot < cubes.size(); ++slot)
        if (!m_visibility_materials.write_cube(slot, m_visibility_cube_views[slot], m_textures->sampler(), error, VK_IMAGE_LAYOUT_GENERAL))
            return false;
    error.clear();
    return true;
}

void VulkanLevelRender::release_visibility_materials()
{
    if (m_visibility_passes && m_game_device)
        m_game_device->set_level_visibility(nullptr, nullptr);
    m_visibility_passes.reset();
    m_visibility_materials.destroy();
    release_visibility_views();
}

void VulkanLevelRender::release_ray_materials()
{
    if (m_game_device)
        m_game_device->set_model_ray_preparer({});
    release_ray_diffuse_materials();
    if (m_game_device)
        m_game_device->release_ray_frames();
    m_ray_queries.destroy();
    m_ray_materials.destroy();
    if (m_textures)
        for (VkImageView view : m_ray_material_views)
            m_textures->release_environment(view);
    m_ray_material_views.clear();
    m_ray_material_names.clear();
}

bool VulkanLevelRender::prepare_model_ray_batch(GpuModel& model, IKinematics* skeleton, const ModelRayKey& key, VkCommandBuffer command,
    const VkTransformMatrixKHR& transform, RayGeometryBatch& batch, xr_vector<TextureMatrixSet>& matrices, bool& recorded_update, xr_string& error)
{
    recorded_update = false;
    if (!model.ray_geometry_enabled())
    {
        error.clear();
        return true;
    }
    if (!m_game_device)
    {
        error = "model ray device unavailable";
        return false;
    }
    const auto& ray = m_game_device->ray_device();
    if (!ray.valid)
    {
        error = "model ray properties unavailable";
        return false;
    }
    const auto& dispatch = ray.dispatch;
    const auto& acceleration = ray.acceleration;
    VkDeviceAddress address = 0;
    const xr_vector<RayModelGeometry>* geometry = nullptr;
    if (skeleton)
    {
        if (!model.prepare_skinned_ray_blas(key.slot, command, *skeleton, dispatch, acceleration, address, geometry, recorded_update, error, &key))
            return false;
    }
    else
    {
        if (!model.prepare_static_ray_blas(dispatch, acceleration, error))
            return false;
        address = model.static_ray_blas_address();
        geometry = &model.static_ray_geometry();
    }
    if (!geometry || geometry->empty())
    {
        error.clear();
        return true;
    }
    xr_vector<RayModelTextureSlots> slots;
    if (!acquire_model_ray_materials(*geometry, slots, error) || !make_model_ray_batch(address, transform, *geometry, slots, batch, error))
        return false;
    batch.external_owner = model.ray_owner(skeleton, key.slot);
    if (!batch.external_owner)
    {
        error = "model BLAS owner unavailable";
        return false;
    }
    matrices.clear();
    for (const auto& mesh : *geometry)
        matrices.push_back(mesh.texture_matrices);
    return true;
}

void VulkanLevelRender::release_ray_diffuse_materials()
{
    if (m_game_device)
        m_game_device->release_indirect_frames();
    m_ray_surfaces.destroy();
    m_ray_diffuse_materials.destroy();
    if (m_textures)
        for (VkImageView view : m_ray_diffuse_material_views)
            m_textures->release_environment(view);
    m_ray_diffuse_material_views.clear();
    m_ray_diffuse_material_names.clear();
    m_ray_diffuse_material_linear.clear();
}

bool VulkanLevelRender::acquire_model_ray_materials(const xr_vector<RayModelGeometry>& geometry, xr_vector<RayModelTextureSlots>& slots, xr_string& error)
{
    if (!m_textures || !m_ray_materials.set() || !m_ray_diffuse_materials.set())
    {
        error = "model ray material tables are unavailable";
        return false;
    }
    auto acquire = [&](const xr_string& name, bool linear, bool alpha, u32& result) -> bool
    {
        result = UINT32_MAX;
        if (name.empty())
            return true;
        auto& names = alpha ? m_ray_material_names : m_ray_diffuse_material_names;
        auto& views = alpha ? m_ray_material_views : m_ray_diffuse_material_views;
        auto& table = alpha ? m_ray_materials : m_ray_diffuse_materials;
        for (size_t i = 0; i < names.size(); ++i)
            if (names[i] == name && (alpha || (m_ray_diffuse_material_linear[i] != 0) == linear))
            {
                result = static_cast<u32>(i);
                return true;
            }
        if (names.size() >= table.capacity())
        {
            error = "model ray material table capacity exhausted";
            return false;
        }
        VkImageView view = VK_NULL_HANDLE;
        if (!m_textures->projection_texture(name, view, error, !alpha && linear))
            return false;
        if (!m_textures->finish_uploads())
        {
            m_textures->release_environment(view);
            error = "model ray material upload did not complete";
            return false;
        }
        const u32 index = static_cast<u32>(names.size());
        if (!table.write(index, view, m_textures->sampler(), error))
        {
            m_textures->release_environment(view);
            return false;
        }
        names.push_back(name);
        views.push_back(view);
        if (!alpha)
            m_ray_diffuse_material_linear.push_back(linear ? 1 : 0);
        result = index;
        return true;
    };
    xr_vector<RayModelTextureSlots> collected;
    collected.reserve(geometry.size());
    for (const auto& material : geometry)
    {
        RayModelTextureSlots item{};
        if ((material.alpha_cutoff > 0.f && !acquire(material.diffuse_texture, false, true, item.alpha)) ||
            !acquire(material.diffuse_texture, false, false, item.diffuse) ||
            !acquire(material.pbr_texture, true, false, item.pbr) ||
            !acquire(material.metallic_texture, true, false, item.metallic) ||
            !acquire(material.roughness_texture, true, false, item.roughness) ||
            !acquire(material.ao_texture, true, false, item.ao) ||
            !acquire(material.normal_texture, true, false, item.normal) ||
            !acquire(material.normal_aux_texture, true, false, item.normal_aux))
            return false;
        collected.push_back(item);
    }
    slots = std::move(collected);
    error.clear();
    return true;
}

IRenderVisual* VulkanLevelRender::getVisual(int index)
{
    return index >= 0 ? m_level.get_visual(static_cast<size_t>(index)) : nullptr;
}

HRESULT VulkanLevelRender::shader_compile(pcstr name, IReader* source, pcstr entry, pcstr target, u32 flags, void*& result)
{
    result = nullptr;
    // Prefer host-compiled SPIR-V when available; 64-bit Android builds also
    // compile missing source variants through Slang.
    GameShaderStage stage{};
    if (!m_device || !m_game_device || !source || !source->length() || !name || !*name || !entry || !*entry || !GameShaderResources::stage_from_target(target, stage))
    {
        Msg("! [renderer-vulkan] shader_compile: invalid device, entry or stage for '%s'", name ? name : "<unnamed>");
        return E_FAIL;
    }
    refresh_engine_shader_defines();
    xr_string error;
    GameShaderResource* resource = nullptr;
    const xr_string relative = xr_string(getShaderPath()) + name;
    const auto* source_bytes = static_cast<const u8*>(source->pointer());
    const size_t source_size = source->length();
    const xr_vector<xr_string> defines = GameShaderResources::has_manifest_variant(relative, stage, entry) ?
        xr_vector<xr_string>{} :
        engine_shader_defines(m_game_device->window(), m_skinning, m_MSAASample, static_cast<u32>(m_game_device->window().frame().scene_samples()));
    const bool compiled = m_game_device->shader_resources().shader(relative, stage, entry, flags, resource, error, source_bytes, source_size, false, defines);
    if (!compiled)
    {
        Msg("! [renderer-vulkan] shader_compile: '%s': %s", name, error.c_str());
        return E_FAIL;
    }
    result = resource;
    return S_OK;
}

IRenderVisual* VulkanLevelRender::model_Create(pcstr name, IReader* data)
{
    R_ASSERT2(m_device && m_queue && m_pool && m_textures && m_pass && m_wait_idle && m_device_resource_state.can_create_factory_objects(),
        "Vulkan model creation requires an initialized gameplay device");
    const xr_string cache_name = model_cache_name(name);
    if (!cache_name.empty())
    {
        auto reused = m_model_pool.find(cache_name);
        if (reused != m_model_pool.end())
        {
            auto instance = std::move(reused->second);
            m_model_pool.erase(reused);
            instance->reset_instance_state();
            IRenderVisual* visual = instance.get();
            m_models.emplace(visual, std::move(instance));
            return visual;
        }
    }
    xr_string error;
    xr_unique_ptr<VulkanModelVisual> model;
    if (cache_name.empty())
        model = load_model_base(name, data, "", error);
    else if (VulkanModelVisual* base = get_model_base(name, data, cache_name, error))
        model = xr_make_unique<VulkanModelVisual>(*base);
    if (!model)
    {
        const xr_string context = "file=" + xr_string(name ? name : "<reader>.ogf") + " stage=model_Create reason=" + error;
        if (m_resource_failures.record(context))
            Msg("! [renderer-vulkan] %s", context.c_str());
        return nullptr;
    }
    IRenderVisual* visual = model.get();
    m_models.emplace(visual, std::move(model));
    m_geometry_models_dirty = true;
    return visual;
}

void VulkanLevelRender::set_gpu_particle_emitters(GpuParticleEmitters* emitters)
{
    if (m_gpu_particle_emitters == emitters)
        return;
    for (auto& item : m_particle_effects)
        item.second->detach_gpu_emitter();
    for (auto& item : m_particle_groups)
        item.second->detach_gpu_emitters();
    m_gpu_particle_emitters = emitters;
}

IRenderVisual* VulkanLevelRender::model_CreateParticles(pcstr name)
{
    R_ASSERT2(m_device && m_textures && m_pass && m_wait_idle && m_device_resource_state.can_create_factory_objects(),
        "Vulkan particles require an initialized gameplay device");
    if (!name || !*name)
        return nullptr;
    const auto unavailable_particle = [&](pcstr reason) -> IRenderVisual*
    {
        // Gameplay calls IParticleCustom immediately after creation. A mod's
        // unsupported particle definition must not turn into a null visual.
        const xr_string context =
            "file=$game_data$/particles.xr particle='" + xr_string(name) + "' stage=model_CreateParticles reason=" + reason + "; using inert visual";
        if (m_resource_failures.record(context))
            Msg("! [renderer-vulkan] %s", context.c_str());
        auto catalog = std::allocate_shared<ParticleCatalog>(xr_allocator<ParticleCatalog>{});
        auto& definition = catalog->groups.emplace_back();
        definition.name = name;
        definition.time_limit = 1.f;
        auto visual = xr_make_unique<VulkanParticleGroup>(catalog, definition);
        IRenderVisual* result = visual.get();
        m_particle_groups.emplace(result, std::move(visual));
        return result;
    };
    if (!m_particle_catalog)
    {
        string_path path;
        FS.update_path(path, _game_data_, "particles.xr");
        IReader* source = FS.r_open(path);
        if (!source)
        {
            Msg("! [renderer-vulkan] particle library not found: %s", path);
            m_particle_catalog = std::allocate_shared<ParticleCatalog>(xr_allocator<ParticleCatalog>{});
            return unavailable_particle("library not found");
        }
        auto catalog = std::allocate_shared<ParticleCatalog>(xr_allocator<ParticleCatalog>{});
        xr_string error;
        const auto normalized = particle_library_bytes(*source);
        const bool parsed = parse_particle_catalog({ normalized.data(), normalized.size() }, *catalog, error);
        FS.r_close(source);
        if (!parsed)
        {
            Msg("! [renderer-vulkan] particle library: %s", error.c_str());
            m_particle_catalog = std::allocate_shared<ParticleCatalog>(xr_allocator<ParticleCatalog>{});
            return unavailable_particle(error.c_str());
        }
        if (!error.empty())
            Msg("! [renderer-vulkan] particle library: %s", error.c_str());
        m_particle_catalog = std::move(catalog);
    }
    xr_string error;
    if (m_game_device && m_gpu_particle_emitters)
        m_game_device->set_gpu_particle_catalog(m_particle_catalog);
    const auto report_cpu_fallback = [&]
    {
        const xr_string context = "particle='" + xr_string(name) + "' stage=GPU mirror reason=" + error + ", using CPU simulation";
        if (m_resource_failures.record(context))
            Msg("! [renderer-vulkan] %s", context.c_str());
    };
    // Ambient effects are selected from either of the two weather descriptors.
    // Identify them by their authored references, including particle groups.
    const auto weather_effect = [name]()
    {
        if (g_pGamePersistent)
            for (const auto* descriptor : g_pGamePersistent->Environment().Current)
                if (descriptor && descriptor->env_ambient)
                    for (const auto* effect : descriptor->env_ambient->effects())
                        if (effect && effect->particles.size() && xr_stricmp(effect->particles.c_str(), name) == 0)
                            return true;
        return false;
    };
    if (const auto* def = m_particle_catalog->effect(name))
    {
        auto visual = xr_make_unique<VulkanParticleEffect>(m_particle_catalog, *def);
        if (!visual->initialize(m_device, m_memory, m_upload.buffer, *m_textures, *m_pass, error))
        {
            return unavailable_particle(error.c_str());
        }
        if (weather_effect())
            visual->enable_weather_lighting();
        else if (m_gpu_particle_emitters && !visual->attach_gpu_emitter(*m_gpu_particle_emitters, error))
            report_cpu_fallback();
        IRenderVisual* result = visual.get();
        m_particle_effects.emplace(result, std::move(visual));
        return result;
    }
    if (const auto* def = m_particle_catalog->group(name))
    {
        auto visual = xr_make_unique<VulkanParticleGroup>(m_particle_catalog, *def);
        if (!visual->initialize(m_device, m_memory, m_upload.buffer, *m_textures, *m_pass, error))
        {
            return unavailable_particle(error.c_str());
        }
        if (weather_effect())
        {
            for (const auto& effect : visual->effects())
                if (effect)
                    effect->enable_weather_lighting();
        }
        else if (m_gpu_particle_emitters && !visual->attach_gpu_emitters(*m_gpu_particle_emitters, error))
            report_cpu_fallback();
        IRenderVisual* result = visual.get();
        m_particle_groups.emplace(result, std::move(visual));
        return result;
    }
    return unavailable_particle("effect or group not found");
}

xr_unique_ptr<VulkanModelVisual> VulkanLevelRender::load_model_base(pcstr name, IReader* data, const xr_string& cache_name, xr_string& error,
    bool skeletal_child)
{
    VisualRecord record;
    const bool parsed = data ? load_engine_model_reader(*data, name, record, error) : load_engine_model_visual(name, record, error);
    if (!parsed)
        return nullptr;
    auto result = create_model_tree(record, "", cache_name, error, skeletal_child);
    if (!result)
        error = xr_string(name && *name ? name : "<reader>.ogf") +
            " / type=" +
            xr_to_string(record.type) +
            " shader_id=" +
            xr_to_string(record.shader_id) +
            " create: " +
            error;
    return result;
}

VulkanModelVisual* VulkanLevelRender::get_model_base(pcstr name, IReader* data, const xr_string& cache_name, xr_string& error, bool skeletal_child)
{
    auto found = m_model_bases.find(cache_name);
    if (found != m_model_bases.end())
        return found->second.get();
    auto base = load_model_base(name, data, cache_name, error, skeletal_child);
    if (!base)
        return nullptr;
    VulkanModelVisual* visual = base.get();
    m_model_bases.emplace(cache_name, std::move(base));
    m_geometry_models_dirty = true;
    return visual;
}

xr_unique_ptr<VulkanModelVisual> VulkanLevelRender::create_model_tree(const VisualRecord& record, const xr_string& inherited_texture,
    const xr_string& cache_name, xr_string& error, bool skeletal_child, unsigned skeleton_lod_depth, ModelGeometry* decoded_skinned_mesh)
{
    const bool skeleton = record.type == 3 || record.type == 10;
    const bool skinned = record.type == 4 || record.type == 5;
    const bool tree = record.type == 7 || record.type == 11;
    if (record.type != 0 && record.type != 1 && record.type != 2 && record.type != 6 && !tree && !skeleton && !(skeletal_child && skinned))
    {
        error = "unsupported OGF model type " + xr_to_string(record.type);
        return nullptr;
    }
    if ((record.type == 0 || record.type == 2 || tree) && (!record.embedded_children.empty() || !record.linked_children.empty()))
    {
        error = "OGF mesh unexpectedly contains child references";
        return nullptr;
    }
    if (skinned && (!record.embedded_children.empty() || !record.linked_children.empty()))
    {
        error = "OGF skinned child unexpectedly contains nested visuals";
        return nullptr;
    }
    if ((record.type == 1 || record.type == 6) && (record.embedded_children.empty() == record.linked_children.empty()))
    {
        error = "OGF hierarchy needs exactly one nonempty child table";
        return nullptr;
    }
    xr_shared_ptr<GpuModel> gpu;
    if (record.type == 0 || record.type == 2 || tree || skinned)
    {
        if (!cache_name.empty())
            gpu = m_model_gpu_cache[cache_name].lock();
        if (!gpu)
        {
            gpu = std::allocate_shared<GpuModel>(xr_allocator<GpuModel>{});
            PFN_vkGetBufferDeviceAddress ray_address = nullptr;
            if (m_game_device && m_game_device->window().ray_tracing_enabled())
            {
                ray_address = m_game_device->ray_device().dispatch.get_buffer_address;
            }
            bool loaded;
            if (decoded_skinned_mesh)
            {
                if (decoded_skinned_mesh->texture.empty())
                    decoded_skinned_mesh->texture = inherited_texture;
                loaded = gpu->load_decoded(std::move(*decoded_skinned_mesh), m_device, m_queue, m_pool, m_memory, m_upload, *m_textures, *m_pass, error, ray_address);
            }
            else
                loaded = gpu->load_record(record, inherited_texture, m_device, m_queue, m_pool, m_memory, m_upload, *m_textures, *m_pass, error, ray_address);
            if (!loaded)
            {
                if (!ray_address)
                    return nullptr;
                Msg("! [renderer-vulkan] model ray buffers unavailable, retrying raster: %s", error.c_str());
                if (!gpu->load_record(record, inherited_texture, m_device, m_queue, m_pool, m_memory, m_upload, *m_textures, *m_pass, error))
                    return nullptr;
            }
            if (!gpu->retire_completed_uploads())
                m_pending_model_uploads.push_back(gpu);
            if (!cache_name.empty())
                m_model_gpu_cache[cache_name] = gpu;
        }
    }
    else if (!record.linked_children.empty())
    {
        for (u32 child : record.linked_children)
            if (!m_level.get_visual(child))
            {
                error = "OGF hierarchy refers to a missing level visual";
                return nullptr;
            }
    }
    auto model = xr_make_unique<VulkanModelVisual>(record, cache_name, std::move(gpu), record.linked_children.empty() ? nullptr : &m_level);
    if (skeleton && !skeletal_child && !record.skeleton_lod.empty() && skeleton_lod_depth == 0)
    {
        VisualRecord lod_record;
        if (!load_engine_model_visual(record.skeleton_lod.c_str(), lod_record, error))
        {
            Msg("! [renderer-vulkan] ignoring optional skeleton LOD '%s': %s", record.skeleton_lod.c_str(), error.c_str());
            error.clear();
        }
        else if (!is_static_skeleton_lod_type(lod_record.type))
        {
            Msg("! [renderer-vulkan] ignoring optional skeleton LOD '%s' with non-static OGF type=%u", record.skeleton_lod.c_str(), unsigned(lod_record.type));
        }
        else
        {
            const xr_string lod_cache_name =
                cache_name.empty() ? xr_string("skeleton-lod:") + record.skeleton_lod : cache_name + ":lod:" + record.skeleton_lod;
            auto lod_visual = create_model_tree(lod_record, "", lod_cache_name, error, false, skeleton_lod_depth + 1);
            if (lod_visual)
                model->set_skeleton_lod(std::move(lod_visual));
            else
            {
                Msg("! [renderer-vulkan] ignoring unusable optional skeleton LOD '%s': %s", record.skeleton_lod.c_str(), error.c_str());
                error.clear();
            }
        }
    }
    if (record.type == 6)
    {
        IReader source(const_cast<u8*>(record.source.data()), record.source.size());
        IReader* raw = source.open_chunk(OGF_LODDEF2);
        LodFacets facets;
        if (!raw || !decode_lod_facets({ static_cast<const u8*>(raw->pointer()), raw->length() }, 0, facets, error))
        {
            if (raw)
                raw->close();
            if (error.empty())
                error = "OGF LOD has no valid facets";
            return nullptr;
        }
        raw->close();
        std::array<xr_shared_ptr<GpuModel>, 8> lod_gpu;
        const auto& texture = !record.texture.empty() ? record.texture :
            !record.embedded_children.empty()         ? record.embedded_children.front().texture :
                                                        inherited_texture;
        for (size_t face = 0; face < lod_gpu.size(); ++face)
        {
            ModelGeometry geometry;
            geometry.type = 0;
            geometry.texture = texture;
            geometry.shader = !record.shader.empty() ? record.shader :
                !record.embedded_children.empty()    ? record.embedded_children.front().shader :
                                                       xr_string{};
            geometry.mode = SurfaceMode::Unresolved;
            geometry.indices = std::move(facets.meshes[face].indices);
            for (const LevelVertex& vertex : facets.meshes[face].vertices)
            {
                ModelVertex converted;
                std::copy_n(vertex.position, 3, converted.position);
                std::copy_n(vertex.normal, 3, converted.normal);
                std::copy_n(vertex.uv, 2, converted.uv);
                geometry.vertices.push_back(converted);
            }
            lod_gpu[face] = std::allocate_shared<GpuModel>(xr_allocator<GpuModel>{});
            if (!lod_gpu[face]->load_decoded(std::move(geometry), m_device, m_queue, m_pool, m_memory, m_upload, *m_textures, *m_pass, error))
                return nullptr;
            if (!lod_gpu[face]->retire_completed_uploads())
                m_pending_model_uploads.push_back(lod_gpu[face]);
        }
        model->set_lod(std::move(lod_gpu), facets.normals);
    }
    if (skeleton)
    {
        if (record.embedded_children.empty() || !record.linked_children.empty())
        {
            error = "Vulkan skeleton needs embedded child meshes";
            return nullptr;
        }
        SkeletonBones bones;
        if (!parse_skeleton_bones({ record.source.data(), record.source.size() }, bones, error))
            return nullptr;
        xr_vector<xr_string> bone_names;
        xr_string motion_key;
        xr_shared_ptr<VulkanMotionSet> shared;
        if (record.type == 3)
        {
            bone_names.reserve(bones.bones.size());
            for (const auto& bone : bones.bones)
                bone_names.push_back(bone.name);
            motion_key = motion_reference_key({ record.source.data(), record.source.size() }, bone_names);
            if (!motion_key.empty())
                shared = m_motion_sets[motion_key].lock();
        }
        auto instance = VulkanKinematics::create(bones, model.get(), error, shared);
        if (!instance)
            return nullptr;
        if (record.type == 3 && !shared)
        {
            xr_vector<MotionSlot> motions;
            if (!parse_skeleton_motions({ record.source.data(), record.source.size() }, bone_names, cache_name, load_engine_motion_files, motions, error))
                return nullptr;
            instance->set_motions(std::move(motions));
            if (!motion_key.empty())
                m_motion_sets[motion_key] = instance->motion_set();
        }
        // The regular model pool assigns runtime material indices after OGF
        // loading. Physics uses these indices for bone contacts; leaving the
        // OGF's material names unresolved makes every contact use u16(-1).
        R_ASSERT2(GMLib.GetMaterial("default_object"), "game material library has no default_object");
        const u16 fallback_material = GMLib.GetMaterialIdx("default_object");
        for (u16 bone = 0; bone < instance->LL_BoneCount(); ++bone)
        {
            CBoneData& data = instance->LL_GetData(bone);
            pcstr material_name = data.game_mtl_name.c_str();
            if (material_name && GMLib.GetMaterial(material_name))
                data.game_mtl_idx = GMLib.GetMaterialIdx(material_name);
            else
            {
                data.game_mtl_idx = fallback_material;
                if (material_name && *material_name)
                    Msg("! [renderer-vulkan] OGF '%s' bone='%s' material='%s' missing; using default_object", cache_name.c_str(), data.name.c_str(),
                        material_name);
            }
        }
        model->set_skeleton(std::move(instance));
    }
    ModelGeometry skeleton_geometry;
    if (skeleton)
    {
        // Bone queries retain their copy of the authored mesh. Upload the
        // same decoded skinned children instead of reading their OGF again.
        if (!decode_model_geometry(record, skeleton_geometry, error) || !model->skeleton()->attach_geometry(skeleton_geometry, error))
            return nullptr;
    }
    const xr_string texture = record.texture.empty() ? inherited_texture : record.texture;
    for (size_t index = 0; index < record.embedded_children.size(); ++index)
    {
        const auto& child = record.embedded_children[index];
        auto* decoded_child = skeleton && (child.type == 4 || child.type == 5) ? &skeleton_geometry.children[index] : nullptr;
        auto instance = create_model_tree(child, texture, "", error, skeletal_child || skeleton, skeleton_lod_depth, decoded_child);
        if (!instance)
            return nullptr;
        model->add_child(std::move(instance));
    }
    return model;
}

IRenderVisual* VulkanLevelRender::model_CreateChild(pcstr name, IReader* data)
{
    R_ASSERT2(m_device && m_queue && m_pool && m_textures && m_pass && m_wait_idle && m_device_resource_state.can_create_factory_objects(),
        "Vulkan child model creation requires an initialized gameplay device");
    const xr_string filename = model_cache_name(name);
    const xr_string cache_name = filename.empty() ? "" : "child:" + filename;
    xr_string error;
    xr_unique_ptr<VulkanModelVisual> child;
    if (cache_name.empty())
        child = load_model_base(name, data, "", error, true);
    else if (VulkanModelVisual* base = get_model_base(name, data, cache_name, error, true))
    {
        child = xr_make_unique<VulkanModelVisual>(*base);
        // Children belong to their parent; deleting one must not put it in
        // the pool of standalone model instances.
        child->set_cache_name("");
    }
    if (!child)
    {
        Msg("! [renderer-vulkan] OGF child '%s': %s", name ? name : "<reader>", error.c_str());
        return nullptr;
    }
    IRenderVisual* visual = child.get();
    m_models.emplace(visual, std::move(child));
    m_geometry_models_dirty = true;
    return visual;
}

void VulkanLevelRender::add_Visual(u32, IRenderable* root, IRenderVisual* visual, Fmatrix& world)
{
    queue_visual(root, visual, world, false);
}

void VulkanLevelRender::queue_visual(IRenderable* root, IRenderVisual* visual, Fmatrix& world, bool shadow_only)
{
    R_ASSERT2(m_game_device, "Vulkan level visuals require a bound gameplay device");
    const auto effect = m_particle_effects.find(visual);
    const auto group = m_particle_groups.find(visual);
    if (effect != m_particle_effects.end() || group != m_particle_groups.end())
    {
        if (shadow_only)
            return;
        // First-person muzzle effects carry their own HUD flag on a world renderable.
        const bool particleHud = effect != m_particle_effects.end() ? effect->second->GetHudMode() : group->second->GetHudMode();
        const bool hud = particleHud || (root && root->renderable_HUD());
        const Fmatrix view_projection = hud ? hud_view_projection() : current_view_projection();
        Fvector camera_position;
        if (m_camera_state.has_camera_position())
            camera_position.set(m_camera_state.camera_position()[0], m_camera_state.camera_position()[1], m_camera_state.camera_position()[2]);
        else
            camera_position.set(Device.vCameraPosition);
        const Fvector center = visual->getVisData().sphere.P;
        float transform[16];
        std::memcpy(transform, &view_projection, sizeof(transform));
        m_game_device->queue_particle(visual, transform, Device.vCameraRight, Device.vCameraTop, hud, distance_squared(center, camera_position));
        return;
    }
    const auto direct_model = m_models.find(visual);
    const int visual_index = direct_model == m_models.end() ? m_level.find_visual_index(visual) : -1;
    const VulkanModelVisual* model = nullptr;
    const void* model_owner = nullptr;
    if (direct_model != m_models.end())
    {
        model = direct_model->second.get();
        model_owner = direct_model->first;
    }
    else if (visual_index < 0)
    {
        const auto cached = m_model_visual_index.find(visual);
        if (cached != m_model_visual_index.end())
        {
            model = cached->second.first;
            model_owner = cached->second.second;
        }
        else
            for (const auto& entry : m_models)
                if ((model = entry.second->find(visual)))
                {
                    model_owner = entry.first;
                    m_model_visual_index.emplace(visual, std::make_pair(model, model_owner));
                    break;
                }
    }
    R_ASSERT2(visual_index >= 0 || model, "Vulkan scene submission received a visual outside this renderer");
    const bool hud = !shadow_only && root && root->renderable_HUD();
    const Fmatrix view_projection = hud ? hud_view_projection() : current_view_projection();
    Fmatrix mvp;
    mvp.mul(view_projection, world);
    Fvector center = model ? model->visibility().sphere.P : visual_center(m_level.visual_node(static_cast<size_t>(visual_index)));
    Fvector world_center;
    world.transform_tiny(world_center, center);
    center = world_center;
    static_assert(sizeof(Fmatrix) == 16 * sizeof(float));
    float transform[16];
    std::memcpy(transform, &mvp, sizeof(transform));
    Fvector camera_position;
    if (m_camera_state.has_camera_position())
        camera_position.set(m_camera_state.camera_position()[0], m_camera_state.camera_position()[1], m_camera_state.camera_position()[2]);
    else
        camera_position.set(Device.vCameraPosition);
    const float sort_distance = distance_squared(center, camera_position);
    const float scale = std::max({ world.i.magnitude(), world.j.magnitude(), world.k.magnitude() });
    const float radius = (model ? model->visibility().sphere.R : m_level.visual_node(static_cast<size_t>(visual_index))->bounds[9]) * scale;
    const float lod = lod_for_distance(radius, sort_distance, shadow_only ? DEFAULT_GEOMETRY_LOD : g_geometry_lod_scale);
    const VkExtent2D scene_extent = m_game_device->window().frame().extent();
    const float detail_scale = screen_detail_scale(scene_extent, Device.fFOV);
    const float ssa = screen_space_area(radius, sort_distance);
    // A small caster can project a visible shadow even when the camera drops
    // its color draw. The shadow pass culls the caster in its own view.
    if (!shadow_only && root && !hud && ssa <= screen_threshold(g_ssa_discard, 1.f, detail_scale))
        return;
    if (model)
    {
        // Primary models use the independent caster traversal in Calculate.
        // Keep casting for auxiliary visuals submitted by the color callback.
        const bool casts_shadow = shadow_only || !root || (root->renderable_ShadowGenerate() && root->GetRenderData().visual != visual);
        const float* hemi_faces = root && root->renderable_ROS() ? root->renderable_ROS()->get_luminocity_hemi_cube() : nullptr;
        if (vulkan_detailed_diagnostics() &&
            Device.dwFrame % 15 == 0 &&
            !shadow_only &&
            !hud &&
            hemi_faces &&
            root->GetRenderData().visual == visual &&
            sort_distance <= 16.f)
        {
            Fvector offset;
            offset.sub(center, camera_position);
            const float forward = offset.dotproduct(Device.vCameraDirection);
            if (forward > 0.f && forward * forward >= sort_distance * .8f)
                Msg("[renderer-vulkan] lighting.object frame=%u model='%s' center=(%.3f,%.3f,%.3f) "
                    "hemi=(%.3f,%.3f,%.3f,%.3f,%.3f,%.3f) lod=%.3f",
                    Device.dwFrame, model->cache_name().c_str(), center.x, center.y, center.z, hemi_faces[0], hemi_faces[1], hemi_faces[2], hemi_faces[3],
                    hemi_faces[4], hemi_faces[5], lod);
        }
        std::function<void(const VulkanModelVisual&, IKinematics*)> submit = [&](const VulkanModelVisual& node, IKinematics* skeleton)
        {
            if (node.skeleton())
                skeleton = node.skeleton();
            if (!shadow_only && !hud && skeleton && node.skeleton_lod() && ssa * .5f <= screen_threshold(g_skeleton_lod_threshold, 3.f, detail_scale))
            {
                submit(*node.skeleton_lod(), nullptr);
                return;
            }
            if (!shadow_only && node.has_lod() && lod < .33f)
            {
                std::array<std::array<float, 3>, 8> normals = node.lod_normals();
                for (auto& normal : normals)
                {
                    Fvector direction, transformed;
                    direction.set(normal[0], normal[1], normal[2]);
                    world.transform_dir(transformed, direction);
                    normal = { transformed.x, transformed.y, transformed.z };
                }
                Fvector center;
                world.transform_tiny(center, node.visibility().sphere.P);
                const u8 facet = select_lod_facet(normals, { center.x - camera_position.x, center.y - camera_position.y, center.z - camera_position.z });
                m_game_device->queue_model(node.lod_gpu(facet), skeleton, transform, hud, sort_distance, model_owner, lod, &world, hemi_faces, shadow_only,
                    &node.visibility().sphere, 1.f, casts_shadow);
                return;
            }
            if (node.has_gpu())
                m_game_device->queue_model(node.gpu(), skeleton, transform, hud, sort_distance, model_owner, lod, &world, hemi_faces, shadow_only,
                    &node.visibility().sphere, 1.f, casts_shadow, hud);
            for (const auto& child : node.children())
                submit(*child, skeleton);
            if (!shadow_only && !node.linked().empty())
            {
                R_ASSERT2(node.linked_valid(), "Vulkan model has level references from an unloaded level");
                for (u32 index : node.linked())
                    m_game_device->queue_level_visual(index, transform, hud, sort_distance, model_owner, lod, &world);
            }
        };
        submit(*model, nullptr);
    }
    else if (!shadow_only)
        m_game_device->queue_level_visual(static_cast<u32>(visual_index), transform, hud, sort_distance, nullptr, lod);
}

IRender_ObjectSpecific* VulkanLevelRender::ros_create(IRenderable* parent)
{
    R_ASSERT2(parent, "Vulkan object lighting requires a renderable parent");
    auto* object = xr_new<VulkanObjectSpecific>(parent);
    m_object_specifics.push_back(object);
    return object;
}

void VulkanLevelRender::create_wallmark(ModelGeometry&& geometry, const Fvector& center, IKinematics* skeleton, const Fmatrix* transform)
{
    if (!m_device || !m_game_device)
        return;
    const float lifetime = std::clamp(g_wallmark_ttl, 1.f, 600.f);
    Fvector bounds_min{}, bounds_max{};
    bounds_min.set(FLT_MAX, FLT_MAX, FLT_MAX);
    bounds_max.set(-FLT_MAX, -FLT_MAX, -FLT_MAX);
    for (const ModelVertex& vertex : geometry.vertices)
    {
        bounds_min.x = std::min(bounds_min.x, vertex.position[0]);
        bounds_min.y = std::min(bounds_min.y, vertex.position[1]);
        bounds_min.z = std::min(bounds_min.z, vertex.position[2]);
        bounds_max.x = std::max(bounds_max.x, vertex.position[0]);
        bounds_max.y = std::max(bounds_max.y, vertex.position[1]);
        bounds_max.z = std::max(bounds_max.z, vertex.position[2]);
    }
    const float dx = bounds_max.x - bounds_min.x;
    const float dy = bounds_max.y - bounds_min.y;
    const float dz = bounds_max.z - bounds_min.z;
    const float radius = .5f * std::sqrt(dx * dx + dy * dy + dz * dz);
    Fvector stored_center = center;
    u16 bone = UINT16_MAX;
    if (transform)
    {
        Fmatrix inverse;
        inverse.invert(*transform);
        inverse.transform_tiny(stored_center, center);
        if (skeleton && !geometry.vertices.empty())
        {
            bone = geometry.vertices.front().bones[0];
            if (bone < skeleton->LL_BoneCount())
            {
                Fmatrix inverse_bone;
                inverse_bone.invert(skeleton->LL_GetBoneInstance(bone).mRenderTransform);
                Fvector bind_center;
                inverse_bone.transform_tiny(bind_center, stored_center);
                stored_center = bind_center;
            }
        }
    }
    const xr_string texture = geometry.texture;
    auto model = xr_make_unique<GpuModel>();
    xr_string error;
    if (!model->load_decoded(std::move(geometry), m_device, m_queue, m_pool, m_memory, m_upload, *m_textures, *m_pass, error))
    {
        Msg("! [renderer-vulkan] wallmark: %s", error.c_str());
        return;
    }
    Wallmark mark{ std::move(model), skeleton, transform, stored_center, bone, lifetime, lifetime, radius, texture };
    if (!skeleton)
    {
        for (Wallmark& existing : m_wallmarks)
        {
            if (existing.skeleton || existing.texture != mark.texture || !existing.center.similar(center, .02f))
                continue;
            m_game_device->retire(std::move(existing.model));
            existing = std::move(mark);
            return;
        }
    }
    m_wallmarks.push_back(std::move(mark));
}

void VulkanLevelRender::add_StaticWallmark(const wm_shader& shader, const Fvector& point, float size, CDB::TRI* triangle, Fvector* vertices)
{
    if (!triangle || !vertices || triangle->suppress_wm)
        return;
    const auto* material = dynamic_cast<const VulkanUIShader*>(&*shader);
    R_ASSERT2(material, "Vulkan wallmark requires a Vulkan material");
    Fvector corners[3] = { vertices[triangle->verts[0]], vertices[triangle->verts[1]], vertices[triangle->verts[2]] };
    ModelGeometry geometry;
    if (wallmark_geometry(corners, point, size, material->texture_name(), geometry))
        create_wallmark(std::move(geometry), point);
}

void VulkanLevelRender::add_StaticWallmark(IWallMarkArray* array, const Fvector& point, float size, CDB::TRI* triangle, Fvector* vertices)
{
    auto* materials = dynamic_cast<VulkanWallMarkArray*>(array);
    R_ASSERT2(materials, "Vulkan wallmark requires a Vulkan material array");
    if (!triangle || !vertices || triangle->suppress_wm)
        return;
    const xr_string* texture = materials->select_texture();
    if (!texture)
        return;
    Fvector corners[3] = { vertices[triangle->verts[0]], vertices[triangle->verts[1]], vertices[triangle->verts[2]] };
    ModelGeometry geometry;
    if (wallmark_geometry(corners, point, size, *texture, geometry))
        create_wallmark(std::move(geometry), point);
}

void VulkanLevelRender::add_SkeletonWallmark(const Fmatrix* transform, IKinematics* skeleton, IWallMarkArray* array, const Fvector& start,
    const Fvector& direction, float size)
{
    auto* materials = dynamic_cast<VulkanWallMarkArray*>(array);
    R_ASSERT2(materials && transform && skeleton, "Vulkan skeletal wallmark requires a live skeleton and material array");
    const xr_string* texture = materials->select_texture();
    if (!texture || !(size > EPS_L))
        return;
    skeleton->CalculateBones();
    IKinematics::pick_result picked{};
    u16 bone = BI_NONE;
    float nearest = size * 3.f;
    for (u16 id = 0; id < skeleton->LL_BoneCount(); ++id)
    {
        IKinematics::pick_result hit{};
        if (skeleton->PickBone(*transform, hit, nearest, start, direction, id))
        {
            nearest = hit.dist;
            picked = hit;
            bone = id;
        }
    }
    if (bone == BI_NONE)
        return;
    Fvector contact;
    contact.mad(start, direction, nearest);
    ModelGeometry geometry;
    if (!wallmark_geometry(picked.tri, contact, size, *texture, geometry))
        return;
    // Store the decal in bind space; the model's ordinary skinning path then
    // carries it with the hit bone as its pose changes.
    Fmatrix inverse_world, inverse_bone;
    inverse_world.invert(*transform);
    inverse_bone.invert(skeleton->LL_GetBoneInstance(bone).mRenderTransform);
    for (auto& vertex : geometry.vertices)
    {
        Fvector world, local, bind;
        world.set(vertex.position[0], vertex.position[1], vertex.position[2]);
        inverse_world.transform_tiny(local, world);
        inverse_bone.transform_tiny(bind, local);
        vertex.position[0] = bind.x;
        vertex.position[1] = bind.y;
        vertex.position[2] = bind.z;
        vertex.bones[0] = bone;
    }
    geometry.type = 4;
    create_wallmark(std::move(geometry), contact, skeleton, transform);
}

void VulkanLevelRender::clear_static_wallmarks()
{
    if (m_game_device)
        R_ASSERT2(m_game_device->wait_idle(), "Vulkan wallmark clear requires idle GPU frames");
    m_wallmarks.erase(std::remove_if(m_wallmarks.begin(), m_wallmarks.end(),
                         [](const Wallmark& mark)
                         {
                             return !mark.skeleton;
                         }),
        m_wallmarks.end());
}

void VulkanLevelRender::ros_destroy(IRender_ObjectSpecific*& object)
{
    if (!object)
        return;
    auto* vulkan_object = dynamic_cast<VulkanObjectSpecific*>(object);
    R_ASSERT2(vulkan_object, "Vulkan renderer received foreign object-specific data");
    if (!vulkan_object)
        return;
    m_object_specifics.erase(std::remove(m_object_specifics.begin(), m_object_specifics.end(), vulkan_object), m_object_specifics.end());
    xr_delete(vulkan_object);
    object = nullptr;
}

IRender_Light* VulkanLevelRender::light_create()
{
    auto* light = xr_new<VulkanLight>();
    m_lights.push_back(light);
    return light;
}

void VulkanLevelRender::light_destroy(IRender_Light* light)
{
    // Called by IRender_Light's base destructor after the derived subobject is
    // gone: compare identities only and do not dereference the pointer.
    m_lights.erase(std::remove_if(m_lights.begin(), m_lights.end(),
                      [light](const VulkanLight* candidate)
                      {
                          return static_cast<const IRender_Light*>(candidate) == light;
                      }),
        m_lights.end());
}

IRender_Glow* VulkanLevelRender::glow_create()
{
    auto* glow = xr_new<VulkanGlow>();
    m_glows.push_back(glow);
    return glow;
}

void VulkanLevelRender::glow_destroy(IRender_Glow* glow)
{
    // Like lights, glows are xr_resources and call back from their base
    // destructor. Avoid accessing the object during that callback.
    m_glow_visibility.erase(static_cast<VulkanGlow*>(glow));
    m_glows.erase(std::remove_if(m_glows.begin(), m_glows.end(),
                     [glow](const VulkanGlow* candidate)
                     {
                         return static_cast<const IRender_Glow*>(candidate) == glow;
                     }),
        m_glows.end());
}
} // namespace xray::render::vulkan
