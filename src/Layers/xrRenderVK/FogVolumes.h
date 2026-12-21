#pragma once

#include "xrCommon/xr_vector.h"
#include <array>

namespace xray::render::vulkan
{
// Each group describes four overlapping density kernels in the local volume.
// Project the opaque depth into this space before integrating their extinction.
struct FogVolumeDraw
{
    float world_to_local[3][4]{};
    float center_radius[4][4]{};
    float radiance_density[4]{};
};

static_assert(sizeof(FogVolumeDraw) == 128);

struct FogVolume
{
    struct Emitter
    {
        std::array<float, 3> origin{}, velocity{};
        float radius{}, density{}, period{}, phase{}, amplitude{};
    };

    std::array<float, 12> inverse{};
    std::array<float, 3> center{};
    float radius{}, hemi{}, decay{}, buoyancy{}, confinement{};
    bool fire{};
    xr_vector<Emitter> emitters;
    xr_vector<std::array<float, 12>> obstacles;
};

xr_vector<FogVolume> load_fog_volumes();
} // namespace xray::render::vulkan
