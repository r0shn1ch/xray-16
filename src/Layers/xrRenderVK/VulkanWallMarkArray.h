#pragma once

#include "Include/xrRender/WallMarkArray.h"
#include "xrCommon/xr_vector.h"

#include "xrCommon/xr_string.h"

namespace xray::render::vulkan
{
class VulkanGameDevice;

// Material selection is kept independent of the marks placed in the scene.
// A generated shader owns its own descriptor, so clearing this array does not
// invalidate a mark already submitted to the renderer.
class VulkanWallMarkArray final : public IWallMarkArray
{
public:
    explicit VulkanWallMarkArray(VulkanGameDevice& device) : m_device(device) {}

    void Copy(IWallMarkArray& source) override;
    void AppendMark(LPCSTR textures) override;

    void clear() override
    {
        m_textures.clear();
    }

    bool empty() override
    {
        return m_textures.empty();
    }

    wm_shader GenerateWallmark() override;
    const xr_string* select_texture() const;

private:
    VulkanGameDevice& m_device;
    xr_vector<xr_string> m_textures;
};
} // namespace xray::render::vulkan
