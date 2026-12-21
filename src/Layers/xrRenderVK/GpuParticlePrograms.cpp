#include "xrEngine/stdafx.h"
#include "xrCommon/xr_string.h"
#include "GpuParticlePrograms.h"
#include "GpuParticleTranslate.h"
#include "ParticleCatalog.h"

namespace xray::render::vulkan
{
bool GpuParticlePrograms::intern(const ParticleEffectDef& definition, uint32_t& id, xr_string& error)
{
    if (definition.name.empty()) { error = "GPU particle definition has no name"; return false; }
    const auto found = m_ids.find(definition.name);
    if (found != m_ids.end()) { id = found->second; error.clear(); return true; }
    if (m_programs.size() >= m_limits.programs)
    { error = "GPU particle program table capacity exhausted"; return false; }
    fg::GpuPapiProgram program{};
    xr_vector<fg::GpuPapiAction> translated;
    xr_string reason;
    if (!TranslateGpuParticleDefinition(definition, program, translated, reason))
    { error = reason.c_str(); return false; }
    if (program.maxParticles > m_limits.particles || program.stateCount > m_limits.action_states)
    { error = "GPU particle program exceeds particle or action-state capacity"; return false; }
    if (translated.size() > m_limits.actions - m_actions.size())
    { error = "GPU particle action table capacity exhausted"; return false; }
    program.actionFirst = static_cast<uint32_t>(m_actions.size());
    program.materialID = GPU_PAPI_INVALID;
    const auto index = static_cast<uint32_t>(m_programs.size());
    m_actions.insert(m_actions.end(), translated.begin(), translated.end());
    m_programs.push_back(program);
    m_names.push_back(definition.name);
    m_ids.emplace(definition.name, index);
    id = index; m_dirty = true; ++m_revision; error.clear(); return true;
}
bool GpuParticlePrograms::set_material(uint32_t id, uint32_t material, uint32_t blend, uint32_t variant,
    xr_string& error)
{
    if (id >= m_programs.size() || blend > 5 || variant > 2)
    { error = "invalid GPU particle material mapping"; return false; }
    auto& program = m_programs[id];
    if (program.materialID != material || program.blendMode != blend || program.shaderVariant != variant)
    { program.materialID = material; program.blendMode = blend; program.shaderVariant = variant; m_dirty = true; ++m_revision; }
    error.clear(); return true;
}
void GpuParticlePrograms::clear()
{
    m_programs.clear(); m_actions.clear(); m_names.clear(); m_ids.clear(); m_dirty = false; ++m_revision;
}
}
