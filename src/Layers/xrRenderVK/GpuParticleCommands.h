#pragma once
#include "gpu_particles/gpu_particle_types.h"
#include "xrCommon/xr_vector.h"
#include <array>
#include <limits>
#include "xrCommon/xr_string.h"

namespace xray::render::vulkan
{
// Retains commands until GPU readback acknowledges their generation and
// serial. A snapshot can therefore be submitted again after a delayed frame.
class GpuParticleCommands
{
public:
    struct Batch
    {
        xr_vector<fg::GpuPapiCommand> commands;
        xr_vector<std::array<uint32_t, 2>> ranges;
    };

    explicit GpuParticleCommands(uint32_t roots) : m_roots(roots) {}

    bool begin_generation(uint32_t root, xr_string& error);
    bool enqueue(uint32_t root, fg::GpuPapiCommand command, xr_string& error);
    bool snapshot(Batch& batch, xr_string& error, uint32_t capacity = UINT32_MAX);
    bool acknowledge(uint32_t root, uint32_t generation, uint32_t serial, xr_string& error);
    bool acknowledge(const xr_vector<fg::GpuPapiStatus>& statuses, xr_string& error);
    bool state(uint32_t root, uint32_t& generation, uint32_t& serial) const;

private:
    struct Root
    {
        uint32_t generation{}, serial{}, submitted{}, acknowledged{};
        xr_vector<fg::GpuPapiCommand> pending;
    };

    xr_vector<Root> m_roots;
};
} // namespace xray::render::vulkan
