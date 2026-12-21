#pragma once

#include "LevelModels.h"
#include "xrCommon/xr_vector.h"

#include <array>
#include <optional>
#include "xrCommon/xr_string.h"

namespace xray::render::vulkan
{
struct ParticleEffectDef
{
    xr_string name, shader, texture;
    uint32_t flags{}, max_particles{};
    float time_limit{ -1.f };
    float collision_friction{ 1.f }, collision_resilience{}, collision_cutoff{};
    std::array<float, 2> frame_size{ 1.f, 1.f };
    uint32_t frame_columns{ 1 }, frame_count{ 1 };
    float frame_rate{ 24.f };
    std::array<float, 3> velocity_scale{};
    std::array<float, 3> align_rotation{ -1.57079632679f, 0.f, 0.f };
    xr_vector<uint8_t> actions;
};

struct ParticleGroupItem
{
    xr_string effect, on_play, on_birth, on_dead;
    float begin{}, end{};
    uint32_t flags{};
};

struct ParticleGroupDef
{
    xr_string name;
    uint32_t flags{};
    float time_limit{};
    float authored_time_limit{};
    xr_vector<ParticleGroupItem> effects;
};

struct ParticleCatalog
{
    xr_vector<ParticleEffectDef> effects;
    xr_vector<ParticleGroupDef> groups;
    const ParticleEffectDef* effect(const xr_string& name) const;
    const ParticleGroupDef* group(const xr_string& name) const;
};

bool parse_particle_catalog(LevelBytes bytes, ParticleCatalog& result, xr_string& error);
bool duplicate_particle_effect(xr_vector<uint8_t>& library, const xr_string& source, const xr_string& name, xr_string& error);
bool remove_particle_effect(xr_vector<uint8_t>& library, const xr_string& name, xr_string& error);

struct ParticleSpriteMaterial
{
    xr_string shader, texture;
};

bool edit_particle_effect_limit(xr_vector<uint8_t>& library, const xr_string& name, uint32_t max_particles, xr_string& error,
    std::optional<float> time_limit = {}, const ParticleSpriteMaterial* material = nullptr);
using ParticleGroupChildEdits = std::array<std::optional<xr_string>, 3>; // Attached, birth, death
inline constexpr std::array<uint32_t, 3> particle_group_child_flags{ 1u << 1, 1u << 5, 1u << 6 };
bool edit_particle_group_item(xr_vector<uint8_t>& library, const xr_string& name, size_t item_index, float begin, float end, xr_string& error,
    const xr_string* replacement = nullptr, const ParticleGroupChildEdits& children = {});
enum class ParticleGroupItemOperation
{
    Duplicate,
    Remove
};
bool change_particle_group_items(xr_vector<uint8_t>& library, const xr_string& name, size_t item_index, ParticleGroupItemOperation operation,
    xr_string& error);
bool add_particle_group_item(xr_vector<uint8_t>& library, const xr_string& group_name, const xr_string& effect_name, float begin, float end,
    xr_string& error);
bool edit_particle_group_duration(xr_vector<uint8_t>& library, const xr_string& group_name, float seconds, xr_string& error);
} // namespace xray::render::vulkan
