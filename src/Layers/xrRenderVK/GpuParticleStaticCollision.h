#pragma once
#include "GpuParticleCollisionData.h"
#include "xrCommon/xr_string.h"
#include "xrCommon/xr_vector.h"

namespace xray::render::vulkan
{
// Builds the stackless collision tree consumed by gpu_particle_collision.h.
// Dynamic sections in output are retained; output is unchanged on failure.
bool build_gpu_particle_static_collision(const xr_vector<GpuParticleCollisionTriangle>& triangles, GpuParticleCollisionInput& output, xr_string& error);
}
