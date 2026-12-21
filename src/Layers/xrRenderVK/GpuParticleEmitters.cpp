#include "xrEngine/stdafx.h"
#include "xrCommon/xr_string.h"
#include "GpuParticleEmitters.h"
#include "ParticleCatalog.h"
#include "xrCommon/xr_vector.h"
#include <algorithm>

namespace xray::render::vulkan
{
GpuParticleEmitters::GpuParticleEmitters(GpuParticlePrograms& programs, GpuParticleCommands& commands, uint32_t roots)
    : m_programs(programs), m_commands(commands), m_roots(roots)
{}

const GpuParticleEmitters::Root* GpuParticleEmitters::find(Handle handle) const
{
    const uint32_t low = static_cast<uint32_t>(handle), generation = static_cast<uint32_t>(handle >> 32);
    if (!m_enabled || !low || low - 1 >= m_roots.size())
        return nullptr;
    const auto& root = m_roots[low - 1];
    return root.live && root.generation == generation ? &root : nullptr;
}

GpuParticleEmitters::Root* GpuParticleEmitters::find(Handle handle)
{
    return const_cast<Root*>(static_cast<const GpuParticleEmitters*>(this)->find(handle));
}

bool GpuParticleEmitters::can_allocate(size_t count) const
{
    if (!m_enabled || count > m_roots.size() - m_first_free)
        return false;
    for (size_t i = m_first_free; count && i < m_roots.size(); ++i)
        if (!m_roots[i].live && !m_roots[i].retiring)
            --count;
    return count == 0;
}

bool GpuParticleEmitters::create(const ParticleEffectDef& definition, Handle& handle, xr_string& error)
{
    if (!m_enabled)
    {
        error = "GPU particle simulation is disabled";
        return false;
    }
    const size_t index = m_first_free;
    if (index >= m_roots.size() || index >= UINT32_MAX)
    {
        error = "GPU particle root emitter capacity exhausted";
        return false;
    }
    uint32_t program = 0, generation = 0, serial = 0;
    if (!m_programs.intern(definition, program, error))
        return false;
    if (!m_commands.begin_generation(static_cast<uint32_t>(index), error))
        return false;
    fg::GpuPapiCommand create{};
    create.type = 0;
    create.p0 = program;
    if (!m_commands.enqueue(static_cast<uint32_t>(index), create, error) || !m_commands.state(static_cast<uint32_t>(index), generation, serial))
        return false;
    Root root{};
    root.generation = generation;
    root.lifecycle_serial = serial;
    root.live = true;
    root.draw_programs.push_back(program);
    m_roots[index] = std::move(root);
    do
    {
        ++m_first_free;
    } while (m_first_free < m_roots.size() && (m_roots[m_first_free].live || m_roots[m_first_free].retiring));
    handle = (uint64_t(generation) << 32) | (index + 1);
    error.clear();
    return true;
}

bool GpuParticleEmitters::enqueue(Handle handle, fg::GpuPapiCommand command, bool lifecycle, xr_string& error)
{
    auto* root = find(handle);
    if (!root)
    {
        error = "invalid GPU particle emitter handle";
        return false;
    }
    const uint32_t index = static_cast<uint32_t>(handle) - 1;
    if (!m_commands.enqueue(index, command, error))
        return false;
    if (lifecycle)
    {
        uint32_t generation, serial;
        if (!m_commands.state(index, generation, serial))
        {
            error = "GPU particle command state unavailable";
            return false;
        }
        root->lifecycle_serial = serial;
    }
    error.clear();
    return true;
}

bool GpuParticleEmitters::destroy(Handle handle, xr_string& error)
{
    fg::GpuPapiCommand command{};
    command.type = 1;
    if (!enqueue(handle, command, true, error))
        return false;
    auto* root = find(handle);
    root->live = false;
    root->retiring = true;
    root->has_snapshot = false;
    return true;
}

bool GpuParticleEmitters::play(Handle handle, xr_string& error)
{
    fg::GpuPapiCommand command{};
    command.type = 2;
    return enqueue(handle, command, true, error);
}

bool GpuParticleEmitters::stop(Handle handle, bool deferred, xr_string& error)
{
    fg::GpuPapiCommand command{};
    command.type = 3;
    command.p0 = deferred;
    return enqueue(handle, command, true, error);
}

bool GpuParticleEmitters::set_parent(Handle handle, const Fmatrix& m, const Fvector& v, bool local, xr_string& error)
{
    fg::GpuPapiCommand command{};
    command.type = 4;
    command.p0 = local;
    command.basisX.set(m.i.x, m.i.y, m.i.z, 0);
    command.basisY.set(m.j.x, m.j.y, m.j.z, 0);
    command.basisZ.set(m.k.x, m.k.y, m.k.z, 0);
    command.origin.set(m.c.x, m.c.y, m.c.z, 1);
    command.velocity.set(v.x, v.y, v.z, 0);
    return enqueue(handle, command, false, error);
}

bool GpuParticleEmitters::set_hud(Handle handle, bool hud, xr_string& error)
{
    auto* root = find(handle);
    if (!root)
    {
        error = "invalid GPU particle emitter handle";
        return false;
    }
    if (root->hud == hud)
    {
        error.clear();
        return true;
    }
    fg::GpuPapiCommand command{};
    command.type = 5;
    command.p0 = hud;
    if (!enqueue(handle, command, false, error))
        return false;
    root->hud = hud;
    return true;
}

bool GpuParticleEmitters::tick(Handle handle, uint32_t milliseconds, xr_string& error)
{
    fg::GpuPapiCommand command{};
    command.type = 6;
    command.p0 = milliseconds;
    return enqueue(handle, command, false, error);
}

bool GpuParticleEmitters::children(Handle handle, uint32_t birth, uint32_t play, uint32_t death, uint32_t flags, xr_string& error)
{
    const auto valid = [&](uint32_t id)
    {
        return id == GPU_PAPI_INVALID || id < m_programs.programs().size();
    };
    if (!valid(birth) || !valid(play) || !valid(death))
    {
        error = "invalid GPU particle child program";
        return false;
    }
    if (((flags & 32u) && (birth == GPU_PAPI_INVALID || !(m_programs.programs()[birth].flags & (1u << 14)))) ||
        ((flags & 2u) && play == GPU_PAPI_INVALID) ||
        ((flags & 64u) && (death == GPU_PAPI_INVALID || !(m_programs.programs()[death].flags & (1u << 14)))))
    {
        error = "missing or unlimited GPU particle child effect";
        return false;
    }
    if (!(flags & 32u))
        birth = GPU_PAPI_INVALID;
    if (!(flags & 2u))
        play = GPU_PAPI_INVALID;
    if (!(flags & 64u))
        death = GPU_PAPI_INVALID;
    fg::GpuPapiCommand command{};
    command.type = 7;
    command.p0 = birth;
    command.p1 = play;
    command.p2 = death;
    command.p3 = flags;
    if (!enqueue(handle, command, false, error))
        return false;
    auto& programs = find(handle)->draw_programs;
    for (uint32_t id : { birth, play, death })
        if (id != GPU_PAPI_INVALID && std::find(programs.begin(), programs.end(), id) == programs.end())
            programs.push_back(id);
    return true;
}

bool GpuParticleEmitters::apply(const xr_vector<fg::GpuPapiStatus>& statuses, xr_string& error)
{
    if (statuses.size() != m_roots.size())
    {
        error = "GPU particle emitter status count mismatch";
        return false;
    }
    for (size_t i = 0; i < m_roots.size(); ++i)
    {
        auto& root = m_roots[i];
        const auto& status = statuses[i];
        if (status.generation == root.generation && status.error && status.retired)
        {
            root.live = root.retiring = root.has_snapshot = false;
            m_first_free = std::min(m_first_free, i);
            continue;
        }
        if (status.generation != root.generation || status.serial < root.lifecycle_serial || (root.has_snapshot && status.serial < root.snapshot.serial))
            continue;
        if (root.retiring && status.retired)
        {
            root.retiring = false;
            root.has_snapshot = false;
            m_first_free = std::min(m_first_free, i);
        }
        else if (root.live)
        {
            root.snapshot = status;
            root.has_snapshot = true;
        }
    }
    error.clear();
    return true;
}

bool GpuParticleEmitters::snapshot(Handle handle, fg::GpuPapiStatus& status) const
{
    const auto* root = find(handle);
    if (!root || !root->has_snapshot || root->snapshot.serial < root->lifecycle_serial)
        return false;
    status = root->snapshot;
    return true;
}

bool GpuParticleEmitters::draining(Handle handle) const
{
    const auto* root = find(handle);
    if (!root)
        return false;
    fg::GpuPapiStatus status{};
    return !snapshot(handle, status) || status.playing || status.count;
}

bool GpuParticleEmitters::visible_index(Handle handle, uint32_t& index) const
{
    const auto* root = find(handle);
    // Keep the CPU visual until the GPU has acknowledged allocation.
    if (!root || !root->has_snapshot)
        return false;
    index = (static_cast<uint32_t>(handle) - 1) * 2;
    return true;
}

const xr_vector<uint32_t>* GpuParticleEmitters::draw_programs(Handle handle) const
{
    const auto* root = find(handle);
    return root ? &root->draw_programs : nullptr;
}
} // namespace xray::render::vulkan
