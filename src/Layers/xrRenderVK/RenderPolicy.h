#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <tuple>
namespace xray::render::vulkan
{
struct RenderQuality
{
    unsigned texture_limit;
    int detail_distance, detail_updates, point_shadows, spot_shadows;
    float sun_span;
};
inline constexpr std::array<RenderQuality, 5> RenderQualities{{{512, 0, 8, 0, 1, 64},
                                                               {512, 20, 12, 0, 1, 96},
                                                               {1024, 40, 16, 1, 1, 120},
                                                               {0, 60, 24, 1, 2, 160},
                                                               {0, 80, 32, 2, 2, 180}}};
inline const RenderQuality &render_quality(unsigned preset)
{
    return RenderQualities[std::min<unsigned>(preset, RenderQualities.size() - 1)];
}
inline unsigned detail_grid_size(float spacing)
{
    return static_cast<unsigned>(std::ceil(2.f / std::clamp(spacing, .25f, 1.f)));
}

// Match detail_generate.comp. Keep nearby placements at their authored size.
inline float detail_distance_scale(float normalized_distance_squared)
{
    constexpr float fade_start_squared = .75f * .75f;
    const float t = std::clamp((normalized_distance_squared - fade_start_squared) /
        (1.f - fade_start_squared), 0.f, 1.f);
    return 1.f - t * t * (3.f - 2.f * t);
}

struct DetailShadowLod
{
    float scale, coverage;
};

inline DetailShadowLod detail_shadow_lod(float distance_squared, float draw_distance, float shadow_distance)
{
    if (!(draw_distance > 0.f && shadow_distance > 0.f)) return {};
    const float scale = detail_distance_scale(distance_squared / (draw_distance * draw_distance));
    if (!(scale > 0.f)) return {};
    // The ordinary placement already fades at the detail limit. Only apply
    // extra coverage loss when the shadow setting ends before that limit.
    const float coverage = shadow_distance < draw_distance ?
        detail_distance_scale(distance_squared / (shadow_distance * shadow_distance)) : 1.f;
    return {scale, coverage};
}

// Keep a small streaming apron around the exact GPU distance test. This
// excludes the corners and distant floors of the rectangular search without
// removing a cell that can contribute to the current frame.
inline bool detail_streaming_cell(float distance_squared, float vertical_distance,
    float cell_height, float max_distance)
{
    constexpr float apron = 4.f;
    const float radius = max_distance + apron;
    return distance_squared <= radius * radius &&
        vertical_distance <= radius + cell_height;
}

inline uint32_t local_shadow_resolution(float distance_squared, float range, float projection_y,
    uint32_t viewport_height, uint32_t maximum, float fade = .5f, float quality = 1.f)
{
    // Use the angular diameter of the entire influence sphere. A scissor is
    // clipped to the viewport and shrinks near the edge as the camera rotates;
    // it is suitable for shading bounds, not for selecting shadow resolution.
    // Scale LOD with the original squared-distance fade. Never reject a
    // partially visible light or drop its shadow when quality decreases.
    const auto limit = std::min(maximum, std::max(128u, uint32_t(std::round(maximum * quality))));
    const double radius_squared = double(range) * range;
    if (!std::isfinite(distance_squared) || !std::isfinite(range) || range <= 0.f ||
        !std::isfinite(projection_y) || projection_y <= 0.f || !viewport_height ||
        distance_squared <= radius_squared)
        return limit;
    const double diameter = double(viewport_height) * projection_y * range *
        std::sqrt(double(fade) / .5 / (double(distance_squared) - radius_squared));
    const auto base = diameter <= 160. ? 128u : diameter <= 320. ? 256u : maximum;
    return std::min(limit, std::max(128u, uint32_t(std::round(base * quality))));
}

inline float local_shadow_rank_distance(float distance_squared, bool retained)
{
    // Let a challenger take the slot once it is clearly closer. Eligibility
    // and atlas resolution still use the actual distance to the light.
    if (!retained)
        return distance_squared;
    constexpr float switch_margin = .25f; // meters
    const float distance = std::max(0.f, std::sqrt(distance_squared) - switch_margin);
    return distance * distance;
}

inline auto local_shadow_priority(bool visible, bool lights_receiver, float distance_squared,
    float view_depth, bool retained, uint64_t id)
{
    // Measure proximity to the viewed region. A light behind the camera
    // receives no depth discount, and distant lights remain penalized even
    // when centered in the view. Keep the existing slot hysteresis.
    const float forward = std::max(view_depth, 0.f);
    const float axial_distance_squared = std::min(forward * forward, distance_squared);
    const float view_distance_squared = distance_squared - .75f * axial_distance_squared;
    return std::tuple{!visible, !lights_receiver, local_shadow_rank_distance(view_distance_squared, retained), id};
}

using LocalShadowPriority = decltype(local_shadow_priority(false, false, 0.f, 0.f, false, 0));

struct LocalShadowBudget
{
    unsigned total_limit, point_limit, spot_limit;
    unsigned used{}, points{}, spots{};

    int reserve(bool casts_shadow, bool spot, float distance_squared, float range, bool visible = false)
    {
        auto& type_count = spot ? spots : points;
        if (!casts_shadow || used >= total_limit || type_count >= (spot ? spot_limit : point_limit) ||
            (!visible && distance_squared > 25.f * range * range))
            return -1;
        ++type_count;
        return static_cast<int>(used++);
    }
};

template <std::size_t SlotCount>
std::array<int, SlotCount> retain_local_shadow_slots(std::array<uint64_t, SlotCount>& slot_lights,
    const std::array<uint64_t, SlotCount>& ranked_lights,
    const std::array<bool, SlotCount>& prefer_large = {}, std::size_t large_slots = 0)
{
    const auto previous = slot_lights;
    std::array<bool, SlotCount> occupied{};
    std::array<int, SlotCount> slots;
    slots.fill(-1);
    // Reserve all surviving lights before using gaps for new arrivals.
    const auto find_slot = [&](std::size_t start, std::size_t end) {
        for (auto slot = start; slot < end; ++slot)
            if (!slot_lights[slot])
                return slot;
        for (auto slot = start; slot < end; ++slot)
            if (!occupied[slot])
                return slot;
        return SlotCount;
    };
    for (std::size_t rank = 0; rank < SlotCount; ++rank)
    {
        const uint64_t id = ranked_lights[rank];
        if (!id)
            continue;
        const auto existing = std::find(previous.begin(), previous.end(), id);
        if (existing != previous.end())
        {
            slots[rank] = int(existing - previous.begin());
            occupied[slots[rank]] = true;
        }
    }
    for (bool preferred : {true, false})
    {
        for (std::size_t rank = 0; rank < SlotCount; ++rank)
        {
            if (!ranked_lights[rank] || prefer_large[rank] != preferred)
                continue;
            const int resident = slots[rank];
            if (resident >= 0 && (!preferred || std::size_t(resident) < large_slots))
                continue;
            // Keep offscreen residents until a visible light needs their space.
            auto slot = preferred ? find_slot(0, large_slots) : find_slot(large_slots, SlotCount);
            if (resident >= 0)
            {
                // Promote only into an unclaimed tile. Keep the old address
                // if all large tiles are still needed by visible lights.
                if (slot == SlotCount)
                    continue;
                slot_lights[resident] = 0;
                occupied[resident] = false;
            }
            if (slot == SlotCount)
                slot = find_slot(0, SlotCount);
            if (slot == SlotCount)
                return slots;
            slots[rank] = static_cast<int>(slot);
            slot_lights[slot] = ranked_lights[rank];
            occupied[slot] = true;
        }
    }
    return slots;
}

inline float glow_facing(const std::array<float, 3> &position, const std::array<float, 3> &direction,
                         const std::array<float, 3> &eye, float radius)
{
    float distance = 0, cosine = 0, length = 0;
    for (unsigned i = 0; i < 3; ++i)
    {
        const float d = eye[i] - position[i];
        distance += d * d;
        cosine += d * direction[i];
        length += direction[i] * direction[i];
    }
    if (!std::isfinite(distance) || !std::isfinite(length) || distance <= radius * radius)
        return 0;
    if (length < 1e-8f)
        return 1;
    return std::max(cosine / std::sqrt(distance * length), 0.f);
}
} // namespace xray::render::vulkan
