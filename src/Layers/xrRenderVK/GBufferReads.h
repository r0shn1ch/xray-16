#pragma once

#include <cstdint>

namespace xray::render::vulkan
{
// Logical attachment order matches GBufferTargets for both the multisample
// and resolved groups. Depth copies still depend on the original depth.
struct GBufferReads
{
    enum Attachment : uint32_t
    {
        Albedo = 1u,
        Normal = 2u,
        Surface = 4u,
        Depth = 8u,
        Materials = Albedo | Normal | Surface,
        All = Materials | Depth
    };

    enum Consumer : uint32_t
    {
        Combine = 1u << 0,
        AmbientOcclusion = 1u << 1,
        SunReceiver = 1u << 2,
        IndirectUpsample = 1u << 3,
        LocalLights = 1u << 4,
        LocalReceiver = 1u << 5,
        LightGrid = 1u << 6,
        RayVisibility = 1u << 7,
        IndirectRays = 1u << 8,
        VirtualShadows = 1u << 9,
        HierarchicalDepth = 1u << 10,
        Motion = 1u << 11,
        Transparent = 1u << 12,
        Water = 1u << 13,
        UpscalerMasks = 1u << 14,
        TemporalResolve = 1u << 15,
        SunShafts = 1u << 16,
        Postprocess = 1u << 17,
        UiDepth = 1u << 18
    };

    // Reads after geometry and before the main lighting draw prevent fusion.
    // Neighbourhood includes arbitrary UVs and lower-resolution sampling.
    uint32_t before{}, current{}, neighbours{}, later{}, later_neighbours{};

    static constexpr GBufferReads for_consumers(uint32_t active)
    {
        GBufferReads map{};
        if (active & Combine)
            map.current = All;
        if (active & (AmbientOcclusion | SunReceiver))
            map.neighbours |= Depth;
        if (active & IndirectUpsample)
            map.neighbours |= Depth | Normal;
        if (active & RayVisibility)
            map.before |= Depth | Normal;
        if (active & IndirectRays)
            map.before |= All;
        if (active & (VirtualShadows | HierarchicalDepth | Motion))
            map.before |= Depth;
        if (active & (LocalLights | LightGrid))
            map.later |= All;
        if (active & (Transparent | UpscalerMasks | UiDepth))
            map.later |= Depth;
        if (active & (LocalReceiver | Water | TemporalResolve | SunShafts | Postprocess))
            map.later_neighbours |= Depth;
        map.later |= map.later_neighbours;
        return map;
    }

    constexpr uint32_t sampled() const
    {
        return before | current | neighbours | later;
    }

    constexpr bool pixel_local() const
    {
        return current && !before && !neighbours;
    }

    // The standalone lighting graph imports resolved depth separately, with
    // the producer of the depth copy. MSAA lighting also reads raw depth.
    constexpr bool lighting_attachment(uint32_t index, bool msaa) const
    {
        if (index >= (msaa ? 8u : 4u))
            return false;
        const uint32_t bit = 1u << (index % 4);
        if (bit == Depth && (!msaa || index >= 4))
            return false;
        return (sampled() & bit) != 0;
    }
};
} // namespace xray::render::vulkan
