#include "xrEngine/stdafx.h"
#include "xrCommon/xr_string.h"
#include "Light_DB.h"
#include "VulkanSettings.h"
#include "Common/LevelStructure.hpp"
#include "xrCommon/xr_vector.h"

namespace xray::render::vulkan
{
void CLight_DB::Load(IReader& level)
{
    Unload();
    xr_string error;
    if (IReader* chunk = level.open_chunk(fsL_LIGHT_DYNAMIC))
    {
        if (!decode_level_lights({ static_cast<const u8*>(chunk->pointer()), chunk->length() }, false, m_static, error))
            Msg("! [renderer-vulkan] level.lights chunk=6 rejected: %s", error.c_str());
        chunk->close();
    }
    if (FS.exist("$level$", "build.lights"))
    {
        if (IReader* file = FS.r_open("$level$", "build.lights"))
        {
            if (IReader* chunk = file->open_chunk(fsL_HEADER))
            {
                xr_vector<VulkanLightSnapshot> hemi;
                if (decode_level_lights({ static_cast<const u8*>(chunk->pointer()), chunk->length() }, true, hemi, error))
                    m_hemi.reset(std::move(hemi));
                else
                    Msg("! [renderer-vulkan] level.hemi build.lights rejected: %s", error.c_str());
                chunk->close();
            }
            FS.r_close(file);
        }
    }
    Msg("[renderer-vulkan] level.lights direct=%zu hemi=%zu", m_static.size(), m_hemi.size());
}

void CLight_DB::Unload()
{
    m_static.clear();
    m_dynamic.clear();
    m_scene.clear();
    m_hemi.reset();
}

void CLight_DB::Update(const xr_vector<VulkanLight*>& dynamic)
{
    m_dynamic.clear();
    for (const VulkanLight* light : dynamic)
        if (light && light->snapshot().active)
            m_dynamic.push_back(light->snapshot());
    collect_scene_lights(m_scene, m_dynamic, m_static, g_legacy_level_lights != 0);
}
} // namespace xray::render::vulkan
