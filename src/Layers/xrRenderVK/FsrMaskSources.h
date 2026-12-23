#pragma once

#include "xrCommon/xr_vector.h"
#include <vulkan/vulkan.h>
#include <algorithm>
#include <array>
#include <cstdint>

namespace xray::render::vulkan
{
// Collect scene sources before the presentation UI. Coverage is recorded per draw.
enum class FsrMaskSource : uint8_t
{
    Opaque,
    Particle,
    Distortion,
    Water,
    Glass,
    Presentation
};

// References are valid through submission of the scene they came from.
// The GPU particle vertex shader only uses the second matrix for motion
// output, which the mask fragment shader ignores. Reuse those bytes for UVs.
struct FsrMaskDraw
{
    std::array<float, 32> constants{};
    VkDescriptorSet material{}, auxiliary{};
    VkBuffer vertices{}, indices{}, indirect{};
    VkDeviceSize indirect_offset{};
    uint32_t count{}, first{};
    int32_t base{};
    VkIndexType index_type{ VK_INDEX_TYPE_UINT32 };

    FsrMaskDraw(const float* mvp, VkDescriptorSet set) : material(set)
    {
        std::copy_n(mvp, 16, constants.begin());
        constants[16] = constants[21] = 1.f;
    }
};

class FsrMaskSources
{
public:
    void begin(bool enabled, bool capture = false)
    {
        m_collecting = enabled;
        m_sources = 0;
        m_capture = capture;
        m_particles.clear();
        m_surfaces.clear();
    }

    void include(FsrMaskSource source)
    {
        if (m_collecting && source != FsrMaskSource::Opaque && source != FsrMaskSource::Presentation)
            m_sources |= bit(source);
    }

    bool capturing() const
    {
        return m_collecting && m_capture;
    }

    void particle(const FsrMaskDraw& draw)
    {
        if (capturing())
            m_particles.push_back(draw);
    }

    const xr_vector<FsrMaskDraw>& particles() const
    {
        return m_particles;
    }

    void surface(const FsrMaskDraw& draw)
    {
        if (capturing())
            m_surfaces.push_back(draw);
    }

    const xr_vector<FsrMaskDraw>& surfaces() const
    {
        return m_surfaces;
    }

    void seal()
    {
        m_collecting = false;
    }

    bool contains(FsrMaskSource source) const
    {
        return (m_sources & bit(source)) != 0;
    }

    bool reactive() const
    {
        return contains(FsrMaskSource::Particle) || contains(FsrMaskSource::Distortion);
    }

    bool composition() const
    {
        return contains(FsrMaskSource::Water) || contains(FsrMaskSource::Glass);
    }

private:
    static constexpr uint32_t bit(FsrMaskSource source)
    {
        return 1u << static_cast<unsigned>(source);
    }

    uint32_t m_sources{};
    bool m_collecting{}, m_capture{};
    xr_vector<FsrMaskDraw> m_particles, m_surfaces;
};
} // namespace xray::render::vulkan
