#pragma once

#ifdef DEBUG
#    include "Include/xrRender/DebugRender.h"
#    include "Include/xrRender/ObjectSpaceRender.h"
#    include "xrCore/_matrix.h"
#    include "xrCore/_sphere.h"
#    include "xrCommon/xr_vector.h"
#    include <vulkan/vulkan.h>

#    include <array>

namespace xray::render::vulkan
{
class VulkanGameDevice;

class VulkanDebugRender final : public IDebugRender
{
public:
    explicit VulkanDebugRender(VulkanGameDevice& device) : m_device(device)
    {
        m_world.identity();
    }

    ~VulkanDebugRender() override;
    void OnDeviceDestroy();
    void Render() override;
    void add_lines(const Fvector* vertices, const u32& vertex_count, const u16* pairs, const u32& pair_count, const u32& color) override;
    void NextSceneMode() override;

    void ZEnable(bool enabled) override
    {
        m_depth_enabled = enabled;
    }

    void OnFrameEnd() override
    {
        Render();
    }

    void SetShader(const debug_shader& shader) override;

    void CacheSetXformWorld(const Fmatrix& matrix) override
    {
        m_world = matrix;
    }

    void CacheSetCullMode(CullMode mode) override
    {
        m_cull = mode;
    }

    void SetAmbient(u32 color) override
    {
        m_ambient = color;
    }

    void SetDebugShader(dbgShaderHandle handle) override;
    void DestroyDebugShader(dbgShaderHandle handle) override;
    void dbg_DrawTRI(Fmatrix& transform, Fvector& a, Fvector& b, Fvector& c, u32 color) override;

private:
    struct Line
    {
        Fvector a, b;
        u32 color;
    };

    VulkanGameDevice& m_device;
    xr_vector<Line> m_lines;
    Fmatrix m_world{};
    CullMode m_cull{ cmNONE };
    bool m_depth_enabled{ true };
    u32 m_ambient{};
    std::array<VkDescriptorSet, dbgShaderCount> m_shaders{};
    VkDescriptorSet m_selected{};
    unsigned m_scene_mode{};
};

class VulkanObjectSpaceRender final : public IObjectSpaceRender
{
public:
    void Copy(IObjectSpaceRender& source) override;
    void dbgRender() override;
    void dbgAddSphere(const Fsphere& sphere, u32 color) override;

    void dbgReserveSphere(size_t count) override
    {
        m_spheres.reserve(count);
    }

    void SetShader() override;

private:
    xr_vector<std::pair<Fsphere, u32>> m_spheres;
};
} // namespace xray::render::vulkan
#endif
