#pragma once
#include "gpu_particles/gpu_particle_types.h"
#include "xrCommon/xr_vector.h"
#include "xrCommon/xr_unordered_map.h"
#include "xrCommon/xr_string.h"

namespace xray::render::vulkan
{
struct ParticleEffectDef;

// Stable program IDs and a contiguous action table for GPU upload. A table
// belongs to one immutable ParticleCatalog and must outlive its emitters.
class GpuParticlePrograms
{
public:
    struct Limits
    {
        uint32_t particles, action_states, programs, actions;
    };

    GpuParticlePrograms() = default;

    explicit GpuParticlePrograms(Limits limits) : m_limits(limits) {}

    bool intern(const ParticleEffectDef& definition, uint32_t& id, xr_string& error);
    bool set_material(uint32_t id, uint32_t material, uint32_t blend, uint32_t variant, xr_string& error);

    const xr_vector<fg::GpuPapiProgram>& programs() const
    {
        return m_programs;
    }

    const xr_vector<fg::GpuPapiAction>& actions() const
    {
        return m_actions;
    }

    const xr_vector<xr_string>& names() const
    {
        return m_names;
    }

    bool dirty() const
    {
        return m_dirty;
    }

    void mark_uploaded()
    {
        m_dirty = false;
    }

    uint64_t revision() const
    {
        return m_revision;
    }

    void mark_uploaded(uint64_t revision)
    {
        if (revision == m_revision)
            m_dirty = false;
    }

    void clear();

private:
    Limits m_limits{ UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX };
    xr_vector<fg::GpuPapiProgram> m_programs;
    xr_vector<fg::GpuPapiAction> m_actions;
    xr_vector<xr_string> m_names;
    xr_unordered_map<xr_string, uint32_t> m_ids;
    bool m_dirty{};
    uint64_t m_revision{};
};
} // namespace xray::render::vulkan
