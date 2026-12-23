#pragma once
#include "GpuParticleStaticCollision.h"
#include "xrCommon/xr_string.h"

namespace xray::render::vulkan
{
// Caches immutable CDB geometry for the current game level. The returned data
// stays owned by this object and is rebuilt only when the CDB model changes.
class GpuParticleLevelCollision
{
public:
    bool update(bool& changed, xr_string& error);
    bool update_dynamic(bool enabled, bool& changed, xr_string& error);
    const GpuParticleCollisionInput& data() const { return m_data; }
    void clear();
private:
    const void *m_level{}, *m_model{}, *m_triangles{}, *m_vertices{};
    uint32_t m_triangle_count{}, m_vertex_count{};
    GpuParticleCollisionInput m_data;
};
}
