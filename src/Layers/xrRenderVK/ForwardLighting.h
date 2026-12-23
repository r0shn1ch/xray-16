#pragma once

#include <cstddef>
#include <cstdint>
#include "ForwardLightTiles.h"
#include "AmbientOcclusionTaps.h"

namespace xray::render::vulkan
{
constexpr uint32_t FORWARD_LIGHT_CAPACITY = XRAY_VK_MAX_LOCAL_LIGHTS;

// Each reduced variant disables one specialization constant in forward_projector.h.
enum class ForwardReceiverMode : uint8_t
{
    Basic = 0,
    NoLocalShadows = 1,
    Full
};

struct alignas(16) ForwardLightUniform
{
    float inverse_view_projection[16]{};
    float sun_direction_ambient[4]{};
    float sun_color_count[4]{};
    float viewport[4]{};
    float fog_color_start[4]{};
    float fog_end_camera[4]{};
    float fog_plane[4]{ 0.f, 0.f, 0.f, 1.f };
    float ambient_color[4]{};
    float hemi_color[4]{};

    struct alignas(16) Local
    {
        float position_range[4]{};
        float direction_cone[4]{};
        float color_type[4]{};
    } local[FORWARD_LIGHT_CAPACITY]{};

    alignas(16) uint32_t extra_blocks{};
    uint32_t receiver_effects{};
    // Sources shaded by the tiled combine or by the material itself.
    uint32_t opaque_points[2]{};

    uint64_t opaque_mask() const
    {
        return opaque_points[0] | (uint64_t(opaque_points[1]) << 32);
    }

    ForwardReceiverMode receiver_mode() const
    {
        if (receiver_effects & XRAY_VK_FORWARD_LOCAL_SHADOW)
            return ForwardReceiverMode::Full;
        // Projector textures remain active in all variants.
        if ((receiver_effects & ~XRAY_VK_FORWARD_PROJECTION) != 0 || rain_offset[2] > 0.f)
            return ForwardReceiverMode::NoLocalShadows;
        return ForwardReceiverMode::Basic;
    }

    bool covers_opaque(std::size_t count) const
    {
        static_assert(FORWARD_LIGHT_CAPACITY == 64);
        if (!count || count > FORWARD_LIGHT_CAPACITY)
            return !count;
        const auto required = UINT64_MAX >> (FORWARD_LIGHT_CAPACITY - count);
        return (opaque_mask() & required) == required;
    }

    ForwardLightTiles tiles;
    float rain_projection[16]{};
    float rain_params[4]{};
    float rain_offset[4]{};
    float sun_projection[16]{};
    float receiver_options[4]{};
    float ao_settings[4]{};
    AmbientOcclusionTaps ao_offsets{};
    // xyz = orthogonal projector right vector / tan(half cone), w = layer + 1.
    float projectors[FORWARD_LIGHT_CAPACITY][4]{};
};

// Same addressing as the first 64 lights, stored only on frames that overflow.
struct alignas(16) ForwardLightBlock
{
    ForwardLightTiles tiles;
    ForwardLightUniform::Local lights[FORWARD_LIGHT_CAPACITY]{};
    float projectors[FORWARD_LIGHT_CAPACITY][4]{};
};

static_assert(sizeof(ForwardLightUniform::Local) == 48);
static_assert(offsetof(ForwardLightBlock, lights) == 2560);
static_assert(offsetof(ForwardLightBlock, projectors) == 5632);
static_assert(sizeof(ForwardLightBlock) == 6656);
static_assert(offsetof(ForwardLightUniform, local) == 192);
static_assert(offsetof(ForwardLightUniform, extra_blocks) == 3264);
static_assert(offsetof(ForwardLightUniform, tiles) == 3280);
static_assert(offsetof(ForwardLightUniform, tiles) + offsetof(ForwardLightTiles, radial) == 5328);
static_assert(offsetof(ForwardLightUniform, rain_projection) == 5840);
static_assert(offsetof(ForwardLightUniform, rain_params) == 5904);
static_assert(offsetof(ForwardLightUniform, rain_offset) == 5920);
static_assert(offsetof(ForwardLightUniform, sun_projection) == 5936);
static_assert(offsetof(ForwardLightUniform, receiver_options) == 6000);
static_assert(offsetof(ForwardLightUniform, ao_settings) == 6016);
static_assert(offsetof(ForwardLightUniform, ao_offsets) == 6032);
static_assert(offsetof(ForwardLightUniform, projectors) == 6288);
static_assert(sizeof(ForwardLightUniform) == 7312);
static_assert(sizeof(ForwardLightUniform) <= 16384);

// Two individually addressable UBO ranges in one image-owned allocation.
// Vulkan guarantees minUniformBufferOffsetAlignment is at most 256 bytes.
constexpr size_t FORWARD_SHADOW_OFFSET = (sizeof(ForwardLightUniform) + 255u) & ~size_t(255u);

struct alignas(16) ForwardShadowUniform
{
    struct alignas(16) Slot
    {
        float matrices[6][16]{};
        int32_t tiles[6][4]{};
        float parameters[4]{};
    } slots[XRAY_VK_FORWARD_SHADOW_SLOTS]{};
};

static_assert(sizeof(ForwardShadowUniform::Slot) == 496);
static_assert(sizeof(ForwardShadowUniform) <= 16384);
} // namespace xray::render::vulkan
