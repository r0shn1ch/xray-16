#include "xrEngine/stdafx.h"
#include "xrCommon/xr_string.h"
#include "VulkanWallMarkArray.h"
#include "VulkanGameDevice.h"

namespace xray::render::vulkan
{
void VulkanWallMarkArray::Copy(IWallMarkArray& source)
{
    const auto* other = dynamic_cast<VulkanWallMarkArray*>(&source);
    R_ASSERT2(other && &other->m_device == &m_device,
        "Vulkan wallmark arrays must belong to the same device");
    if (other != this) m_textures = other->m_textures;
}

void VulkanWallMarkArray::AppendMark(LPCSTR textures)
{
    if (textures && *textures) m_textures.emplace_back(textures);
}

const xr_string* VulkanWallMarkArray::select_texture() const
{
    return m_textures.empty() ? nullptr :
        &m_textures[::Random.randI(0, static_cast<int>(m_textures.size()))];
}

wm_shader VulkanWallMarkArray::GenerateWallmark()
{
    wm_shader shader;
    if (const xr_string* texture = select_texture())
        shader->create("effects\\wallmark", texture->c_str());
    return shader;
}
}
