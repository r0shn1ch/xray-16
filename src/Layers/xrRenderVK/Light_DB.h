#pragma once
#include "LevelLights.h"
#include "VulkanGameLighting.h"
#include "xrCommon/xr_vector.h"

class IReader;

namespace xray::render::vulkan
{
class CLight_DB
{
public:
    void Load(IReader& level);
    void Unload();
    void Update(const xr_vector<VulkanLight*>& dynamic);

    const auto& DynamicLights() const
    {
        return m_dynamic;
    }

    const auto& SceneLights() const
    {
        return m_scene;
    }

    const auto& HemiLights() const
    {
        return m_hemi;
    }

private:
    xr_vector<VulkanLightSnapshot> m_static, m_dynamic, m_scene;
    VulkanHemiLightGrid m_hemi;
};
} // namespace xray::render::vulkan
