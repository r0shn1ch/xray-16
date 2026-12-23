#include "xrEngine/stdafx.h"
#include "xrCommon/xr_string.h"
#include "GpuParticleCommands.h"
#include "xrCommon/xr_vector.h"
#include <algorithm>

namespace xray::render::vulkan
{
bool GpuParticleCommands::begin_generation(uint32_t root, xr_string& error)
{
    if (root >= m_roots.size() || root > UINT32_MAX / 2)
    {
        error = "invalid GPU particle root";
        return false;
    }
    auto& r = m_roots[root];
    if (!r.pending.empty() || r.generation == UINT32_MAX)
    {
        error = "GPU particle root still has pending commands or exhausted generations";
        return false;
    }
    ++r.generation;
    r.serial = r.submitted = r.acknowledged = 0;
    error.clear();
    return true;
}

bool GpuParticleCommands::enqueue(uint32_t root, fg::GpuPapiCommand command, xr_string& error)
{
    if (root >= m_roots.size() || root > UINT32_MAX / 2 || !m_roots[root].generation || m_roots[root].serial == UINT32_MAX || command.type > 7)
    {
        error = "invalid GPU particle command or root";
        return false;
    }
    auto& r = m_roots[root];
    command.emitter = root * 2;
    command.generation = r.generation;
    command.serial = r.serial + 1;
    r.pending.push_back(command);
    ++r.serial;
    error.clear();
    return true;
}

bool GpuParticleCommands::snapshot(Batch& batch, xr_string& error, uint32_t capacity)
{
    size_t remaining_roots = std::count_if(m_roots.begin(), m_roots.end(),
        [](const Root& root)
        {
            return !root.pending.empty();
        });
    if (remaining_roots > capacity)
    {
        error = "GPU particle command capacity is smaller than the number of pending roots";
        return false;
    }

    Batch result;
    for (auto& r : m_roots)
    {
        if (r.pending.empty())
            continue;
        // Keep space for the other roots even if one root cannot advance.
        const size_t budget = (capacity - result.commands.size()) / remaining_roots;
        const size_t count = std::min(r.pending.size(), budget);
        result.ranges.push_back({ static_cast<uint32_t>(result.commands.size()), static_cast<uint32_t>(count) });
        result.commands.insert(result.commands.end(), r.pending.begin(), r.pending.begin() + count);
        r.submitted = std::max(r.submitted, r.pending[count - 1].serial);
        --remaining_roots;
    }
    batch = std::move(result);
    error.clear();
    return true;
}

bool GpuParticleCommands::acknowledge(uint32_t root, uint32_t generation, uint32_t serial, xr_string& error)
{
    if (root >= m_roots.size())
    {
        error = "invalid GPU particle root";
        return false;
    }
    auto& r = m_roots[root];
    if (generation != r.generation)
    {
        error.clear();
        return true;
    }
    if (serial > r.submitted)
    {
        error = "GPU particle status acknowledges an unsubmitted command";
        return false;
    }
    if (serial > r.acknowledged)
    {
        const auto end = std::upper_bound(r.pending.begin(), r.pending.end(), serial,
            [](uint32_t value, const fg::GpuPapiCommand& item)
            {
                return value < item.serial;
            });
        r.pending.erase(r.pending.begin(), end);
        r.acknowledged = serial;
    }
    error.clear();
    return true;
}

bool GpuParticleCommands::acknowledge(const xr_vector<fg::GpuPapiStatus>& statuses, xr_string& error)
{
    if (statuses.size() != m_roots.size())
    {
        error = "GPU particle status root count mismatch";
        return false;
    }
    for (size_t i = 0; i < statuses.size(); ++i)
        if (statuses[i].generation == m_roots[i].generation && statuses[i].serial > m_roots[i].submitted)
        {
            error = "GPU particle status acknowledges an unsubmitted command";
            return false;
        }
    for (size_t i = 0; i < statuses.size(); ++i)
    {
        const auto& status = statuses[i];
        auto& root = m_roots[i];
        if (status.generation == root.generation && status.error && status.retired)
        {
            root.pending.clear();
            root.acknowledged = root.serial;
        }
        else if (!acknowledge(static_cast<uint32_t>(i), status.generation, status.serial, error))
            return false;
    }
    error.clear();
    return true;
}

bool GpuParticleCommands::state(uint32_t root, uint32_t& generation, uint32_t& serial) const
{
    if (root >= m_roots.size())
        return false;
    generation = m_roots[root].generation;
    serial = m_roots[root].serial;
    return true;
}
} // namespace xray::render::vulkan
