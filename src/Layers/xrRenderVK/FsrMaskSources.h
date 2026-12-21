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
        collecting_ = enabled;
        sources_ = 0;
        capture_ = capture;
        particles_.clear();
        surfaces_.clear();
    }

    void include(FsrMaskSource source)
    {
        if (collecting_ && source != FsrMaskSource::Opaque && source != FsrMaskSource::Presentation)
            sources_ |= bit(source);
    }

    bool capturing() const
    {
        return collecting_ && capture_;
    }

    void particle(const FsrMaskDraw& draw)
    {
        if (capturing())
            particles_.push_back(draw);
    }

    const xr_vector<FsrMaskDraw>& particles() const
    {
        return particles_;
    }

    void surface(const FsrMaskDraw& draw)
    {
        if (capturing())
            surfaces_.push_back(draw);
    }

    const xr_vector<FsrMaskDraw>& surfaces() const
    {
        return surfaces_;
    }

    void seal()
    {
        collecting_ = false;
    }

    bool contains(FsrMaskSource source) const
    {
        return (sources_ & bit(source)) != 0;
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

    uint32_t sources_{};
    bool collecting_{}, capture_{};
    xr_vector<FsrMaskDraw> particles_, surfaces_;
};
} // namespace xray::render::vulkan
