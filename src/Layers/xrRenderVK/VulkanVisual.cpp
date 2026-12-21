#include "xrEngine/stdafx.h"
#include "VulkanVisual.h"
#include "GpuLevel.h"

namespace xray::render::vulkan
{
VulkanVisual::VulkanVisual(GpuLevel& owner, u32 index, const LevelVisual& visual) : m_owner(owner), m_index(index), m_type(visual.type)
{
    m_visibility.clear();
    const auto& b = visual.bounds;
    m_visibility.box.set(b[0], b[1], b[2], b[3], b[4], b[5]);
    m_visibility.sphere.P.set(b[6], b[7], b[8]);
    m_visibility.sphere.R = b[9];
#ifdef DEBUG
    string64 name;
    xr_sprintf(name, "vulkan_level_visual_%u", index);
    m_name = name;
#endif
}

IRenderVisual* VulkanVisual::getSubModel(u8 child)
{
    const LevelVisual* visual = m_owner.visual_node(m_index);
    return visual && child < visual->children.size() ? m_owner.get_visual(visual->children[child]) : nullptr;
}
} // namespace xray::render::vulkan
