#pragma once

#include <string_view>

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
