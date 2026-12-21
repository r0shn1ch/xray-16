#pragma once

#include "Include/xrRender/RenderVisual.h"
#include "xrEngine/vis_common.h"
#include "LevelModels.h"

namespace xray::render::vulkan
{
class GpuLevel;

// The engine-facing identity and bounds of a level visual. GPU meshes remain
// owned by GpuLevel, so a level unload invalidates all visual pointers.
class VulkanVisual final : public IRenderVisual
{
public:
    VulkanVisual(GpuLevel& owner, uint32_t index, const LevelVisual& visual);
    vis_data& getVisData() override { return m_visibility; }
    u32 getType() const override { return m_type; }
    IRenderVisual* getSubModel(u8 index) override;
    uint32_t index() const { return m_index; }
    const GpuLevel& owner() const { return m_owner; }
#ifdef DEBUG
    shared_str getDebugName() override { return m_name; }
#endif

private:
    GpuLevel& m_owner;
    uint32_t m_index;
    u32 m_type;
    vis_data m_visibility;
#ifdef DEBUG
    shared_str m_name;
#endif
};
}
