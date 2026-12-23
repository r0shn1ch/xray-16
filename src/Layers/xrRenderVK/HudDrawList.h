#pragma once

#include "xrCommon/xr_vector.h"
#include <algorithm>
#include <cstddef>

namespace xray::render::vulkan
{
// References are rebuilt from the final draw queues after model removals.
// The UI pass has no representation here, including active-item screens.
struct HudDrawList
{
    enum class Kind
    {
        Level,
        Model,
        Particle
    };

    struct Draw
    {
        float distance;
        Kind kind;
        size_t index;
    };

    struct Receiver
    {
        size_t model;
        size_t mesh;
    };

    xr_vector<Draw> draws;
    xr_vector<Receiver> receivers;

    void clear()
    {
        draws.clear();
        receivers.clear();
    }

    void add(Kind kind, size_t index, float distance, bool hud)
    {
        if (hud)
            draws.push_back({ distance, kind, index });
    }

    template <class Model>
    void add_model(size_t index, const Model& draw)
    {
        if (!draw.hud)
            return;
        add(Kind::Model, index, draw.sort_distance, true);
        if (!draw.first_person_geometry || !draw.model || !(draw.opacity > 0.f))
            return;
        draw.model->collect_hud_receivers(index, draw.lod, receivers);
    }

    void sort()
    {
        std::stable_sort(draws.begin(), draws.end(),
            [](const Draw& a, const Draw& b)
            {
                // Let the weapon establish depth before blending muzzle flashes and smoke.
                if ((a.kind == Kind::Particle) != (b.kind == Kind::Particle))
                    return b.kind == Kind::Particle;
                return a.distance > b.distance;
            });
    }
};
} // namespace xray::render::vulkan
