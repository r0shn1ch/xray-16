#pragma once

#include <string_view>
#include <cmath>

enum class WaterStepHit
{
    Ignore,
    Liquid,
    Solid
};

// Ray hits need not be sorted. A deck below a wet foot must not block
// the water above it, but a deck separating the foot from water must.
template <class Hits, class Classify>
float water_step_surface(const Hits& hits, float ankle, float sole, Classify classify)
{
    float surface = -1.f;
    float above = -1.f, below = ankle + sole + 1.f;
    for (const auto& hit : hits)
    {
        if (!(hit.range >= 0.f && hit.range <= ankle + sole))
            continue;
        switch (classify(hit))
        {
        case WaterStepHit::Liquid:
            if (surface < 0.f || std::abs(ankle - hit.range) < std::abs(ankle - surface))
                surface = hit.range;
            break;
        case WaterStepHit::Solid:
            if (hit.range <= ankle && hit.range > above)
                above = hit.range;
            if (hit.range >= ankle && hit.range < below)
                below = hit.range;
            break;
        case WaterStepHit::Ignore: break;
        }
    }
    return surface > above && surface < below ? surface : -1.f;
}

// These two impact atlases encode surface refraction. Other liquid effects
// contain airborne splashes and keep their authored particle alignment.
inline bool is_water_contact_effect(std::string_view name)
{
    return name == "hit_fx\\effects\\hit_water_hit_distort" ||
           name == "hit_fx\\effects\\hit_water_hit_distort_big";
}

inline bool is_water_contact_emitter(std::string_view name)
{
    // Material pairs name the group, while the renderer receives its children.
    return name == "hit_fx\\hit_water_00" || name == "hit_fx\\hit_water_01" ||
           is_water_contact_effect(name);
}
