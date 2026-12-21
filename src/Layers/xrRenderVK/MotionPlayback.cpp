#include "Common/Common.hpp"
#include "xrCommon/xr_string.h"
#include "xrCore/xrCore.h"
#include "xrCore/Animation/Motion.hpp"
#include "MotionPlayback.h"
#include "xrCommon/xr_vector.h"
#include "xrCommon/xr_smart_pointers.h"

#include <algorithm>
#include <cmath>

namespace xray::render::vulkan
{
namespace
{
std::array<float, 4> quaternion(const std::array<int16_t, 4>& packed)
{
    std::array<float, 4> result;
    float length = 0.f;
    for (size_t i = 0; i < 4; ++i)
    {
        result[i] = packed[i] / KEY_Quant;
        length += result[i] * result[i];
    }
    if (length <= 0.f)
        return { 0.f, 0.f, 0.f, 1.f };
    for (auto& component : result)
        component /= std::sqrt(length);
    return result;
}

std::array<float, 4> interpolate(std::array<float, 4> a, std::array<float, 4> b, float fraction)
{
    float dot = 0.f;
    for (size_t i = 0; i < 4; ++i)
        dot += a[i] * b[i];
    if (dot < 0.f)
        for (auto& component : b)
            component = -component;
    std::array<float, 4> out;
    float length = 0.f;
    for (size_t i = 0; i < 4; ++i)
    {
        out[i] = a[i] * (1.f - fraction) + b[i] * fraction;
        length += out[i] * out[i];
    }
    if (length <= 0.f)
        return { 0.f, 0.f, 0.f, 1.f };
    for (auto& component : out)
        component /= std::sqrt(length);
    return out;
}
} // namespace

bool sample_motion_key(const MotionClip& clip, uint16_t bone, float seconds, MotionKey& key)
{
    if (bone >= clip.bones.size() || !clip.frames || !std::isfinite(seconds) || seconds < 0.f)
        return false;
    const auto& track = clip.bones[bone];
    if (track.rotations.size() != 1 && track.rotations.size() != clip.frames)
        return false;
    const float frame = std::fmod(seconds * SAMPLE_FPS, float(clip.frames));
    if (!std::isfinite(frame))
        return false;
    const size_t first = static_cast<size_t>(std::floor(frame));
    const size_t next = (first + 1) % clip.frames;
    const float fraction = frame - std::floor(frame);
    const auto rotation = [&](size_t at)
    {
        return quaternion(track.rotations[track.rotations.size() == 1 ? 0 : at]);
    };
    MotionKey sampled;
    sampled.rotation = interpolate(rotation(first), rotation(next), fraction);
    for (size_t axis = 0; axis < 3; ++axis)
    {
        float position = track.translation_init[axis];
        if (track.flags & flTKeyPresent)
        {
            const auto value = [&](size_t at) -> float
            {
                return (track.flags & flTKey16IsBit ? float(track.translations16[at][axis]) : float(track.translations8[at][axis])) *
                    track.translation_size[axis] +
                    position;
            };
            if ((track.flags & flTKey16IsBit ? track.translations16.size() : track.translations8.size()) != clip.frames)
                return false;
            sampled.translation[axis] = value(first) * (1.f - fraction) + value(next) * fraction;
        }
        else
            sampled.translation[axis] = position;
    }
    key = sampled;
    return true;
}

MotionPlayback::MotionPlayback(xr_shared_ptr<const xr_vector<MotionSlot>> slots, xr_vector<uint16_t> parents)
    : m_slots(std::move(slots)), m_parents(std::move(parents))
{}

bool MotionPlayback::find(const xr_string& name, bool fx, Handle& result) const
{
    if (!m_slots)
        return false;
    for (size_t s = m_slots->size(); s > 0; --s)
        for (size_t d = 0; d < (*m_slots)[s - 1].definitions.size(); ++d)
        {
            const auto& def = (*m_slots)[s - 1].definitions[d];
            if (def.name == name && bool(def.flags & esmFX) == fx)
            {
                result = { s - 1, d };
                return true;
            }
        }
    return false;
}

bool MotionPlayback::play(Handle handle, bool fx, bool mixing, float power, Finished finished, float accrue, float falloff, float speed, bool noloop,
    uint8_t channel, uint16_t part_override, const void* track)
{
    if (!m_slots ||
        handle.slot >= m_slots->size() ||
        handle.definition >= (*m_slots)[handle.slot].definitions.size() ||
        !std::isfinite(power) ||
        power < 0.f ||
        channel >= m_channel_factors.size())
        return false;
    const auto& def = (*m_slots)[handle.slot].definitions[handle.definition];
    const auto& slot = (*m_slots)[handle.slot];
    if (bool(def.flags & esmFX) != fx || def.motion >= slot.clips.size())
        return false;
    const uint16_t part = part_override == UINT16_MAX ? def.bone_or_part : part_override;
    if (!fx && part != UINT16_MAX && part >= slot.partitions.size())
        return false;
    const float replacement_falloff = falloff >= 0.f ? falloff : def.parameters[3];
    if (!fx && channel == 0)
        for (auto& prior : m_active)
            if (!prior.track && !prior.fx && prior.channel == channel && prior.part == part)
            {
                if (!mixing || replacement_falloff <= 0.f)
                    prior.weight = 0.f;
                else
                    prior.falloff = replacement_falloff;
                prior.stopping = true;
            }
    if (track)
        remove_track(track);
    Active state;
    state.track = track;
    state.handle = handle;
    state.fx = fx;
    state.channel = channel;
    state.part = part;
    state.power = power * def.parameters[1];
    state.accrue = accrue >= 0.f ? accrue : def.parameters[2];
    state.falloff = falloff >= 0.f ? falloff : def.parameters[3];
    state.speed = speed >= 0.f ? speed : def.parameters[0];
    state.stop_at_end = fx || noloop || (def.flags & esmStopAtEnd);
    state.weight = mixing ? 0.f : state.power;
    state.finished = std::move(finished);
    m_active.push_back(std::move(state));
    return true;
}

void MotionPlayback::sync_track(const void* track, float time, float weight)
{
    for (auto& active : m_active)
        if (active.track == track)
        {
            const auto& slot = (*m_slots)[active.handle.slot];
            const auto& clip = slot.clips[slot.definitions[active.handle.definition].motion];
            const float final_sample = float(clip.frames > 0 ? clip.frames - 1 : 0) / SAMPLE_FPS;
            active.time = std::clamp(time, 0.f, final_sample);
            active.weight = weight;
            break;
        }
}

void MotionPlayback::remove_track(const void* track)
{
    m_active.erase(std::remove_if(m_active.begin(), m_active.end(),
                      [track](const Active& active)
                      {
                          return active.track == track;
                      }),
        m_active.end());
}

void MotionPlayback::rebind_track(const void* from, const void* to)
{
    for (auto& active : m_active)
        if (active.track == from)
        {
            active.track = to;
            break;
        }
}

void MotionPlayback::stop_cycles(uint16_t part, uint8_t channel_mask)
{
    for (auto& active : m_active)
    {
        if (active.track || active.fx || !(channel_mask & (1u << active.channel)))
            continue;
        if (part == UINT16_MAX || active.part == part)
            active.stopping = true;
    }
}

void MotionPlayback::advance(float seconds)
{
    if (!std::isfinite(seconds) || seconds < 0.f)
        return;
    xr_vector<Finished> completed;
    for (auto& active : m_active)
    {
        if (active.track)
            continue;
        const auto& slot = (*m_slots)[active.handle.slot];
        const auto& def = slot.definitions[active.handle.definition];
        const float duration = slot.clips[def.motion].frames / SAMPLE_FPS;
        if (!active.ended)
            active.time += seconds * active.speed;
        if (active.time >= duration && active.stop_at_end)
        {
            active.time = duration > SAMPLE_SPF ? duration - SAMPLE_SPF : 0.f;
            if (!active.ended)
            {
                active.ended = true;
                if (!active.stopping && active.finished)
                    completed.push_back(std::move(active.finished));
                // Base and overlay cycles hold the final pose until replaced.
                // Effects and additive cycles fall off after completion.
                if (!active.stopping && active.channel > 1)
                    active.falloff = 2.f;
                active.stopping |= active.fx || active.channel > 1;
            }
        }
        else if (duration > 0.f && active.time >= duration)
            active.time = std::fmod(active.time, duration);
        if (active.stopping)
            active.weight = std::max(0.f, active.weight - seconds * active.falloff * active.power);
        else
            active.weight = std::min(active.power, active.weight + seconds * active.accrue * active.power);
    }
    m_active.erase(std::remove_if(m_active.begin(), m_active.end(),
                      [](const Active& active)
                      {
                          return !active.track && active.stopping && active.weight <= 0.f;
                      }),
        m_active.end());
    // Completion can start another motion on the same visual.
    for (auto& callback : completed)
        callback();
}

bool MotionPlayback::affects(const Active& active, uint16_t bone) const
{
    const auto& slot = (*m_slots)[active.handle.slot];
    const auto& def = slot.definitions[active.handle.definition];
    if (active.fx)
    {
        if (def.bone_or_part == UINT16_MAX)
            return true;
        uint16_t current = bone;
        for (size_t depth = 0; depth <= m_parents.size(); ++depth)
        {
            if (current == def.bone_or_part)
                return true;
            if (current >= m_parents.size())
                break;
            current = m_parents[current];
        }
        return false;
    }
    if (active.part == UINT16_MAX)
        return true;
    if (active.part >= slot.partitions.size())
        return false;
    const auto& part = slot.partitions[active.part];
    return std::find(part.begin(), part.end(), bone) != part.end();
}

namespace
{
std::array<float, 4> multiply(const std::array<float, 4>& a, const std::array<float, 4>& b)
{
    return { a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1], a[3] * b[1] + a[1] * b[3] + a[2] * b[0] - a[0] * b[2],
        a[3] * b[2] + a[2] * b[3] + a[0] * b[1] - a[1] * b[0], a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2] };
}
}

bool MotionPlayback::sample(uint16_t bone, MotionKey& key) const
{
    MotionKey offsets[2];
    float totals[2]{};
    MotionKey accumulated;
    accumulated.rotation = { 0.f, 0.f, 0.f, 0.f };
    float weight = 0.f;
    for (const auto& active : m_active)
    {
        const float effective_weight = active.weight * m_channel_factors[active.channel];
        if (effective_weight <= 0.f || !affects(active, bone))
            continue;
        const auto& slot = (*m_slots)[active.handle.slot];
        MotionKey current;
        if (!sample_motion_key(slot.clips[slot.definitions[active.handle.definition].motion], bone, active.time, current))
            continue;
        // Channels 2 and 3 contain changes relative to the first key.
        // Mixing their absolute poses would pull the arms towards the reference pose.
        if (active.channel >= 2)
        {
            MotionKey reference;
            if (!sample_motion_key(slot.clips[slot.definitions[active.handle.definition].motion], bone, 0.f, reference))
                continue;
            const auto& q = reference.rotation;
            const auto delta = multiply(current.rotation, { -q[0], -q[1], -q[2], q[3] });
            auto& total = totals[active.channel - 2];
            auto& offset = offsets[active.channel - 2];
            total += active.weight;
            const float ratio = active.weight / total;
            offset.rotation = interpolate(offset.rotation, delta, ratio);
            for (size_t axis = 0; axis < 3; ++axis)
                offset.translation[axis] += ratio * (current.translation[axis] - reference.translation[axis] - offset.translation[axis]);
            continue;
        }
        float sign = 1.f;
        if (weight > 0.f)
        {
            float dot = 0.f;
            for (size_t axis = 0; axis < 4; ++axis)
                dot += accumulated.rotation[axis] * current.rotation[axis];
            if (dot < 0.f)
                sign = -1.f;
        }
        for (size_t axis = 0; axis < 4; ++axis)
            accumulated.rotation[axis] += current.rotation[axis] * effective_weight * sign;
        for (size_t axis = 0; axis < 3; ++axis)
            accumulated.translation[axis] += current.translation[axis] * effective_weight;
        weight += effective_weight;
    }
    if (weight <= 0.f)
        return false;
    float magnitude = 0.f;
    for (float component : accumulated.rotation)
        magnitude += component * component;
    if (magnitude <= 0.f)
        return false;
    for (auto& component : accumulated.rotation)
        component /= std::sqrt(magnitude);
    for (auto& component : accumulated.translation)
        component /= weight;
    for (size_t i = 0; i < 2; ++i)
    {
        if (totals[i] == 0.f)
            continue;
        const float factor = m_channel_factors[i + 2];
        const auto rotation = interpolate({ 0.f, 0.f, 0.f, 1.f }, offsets[i].rotation, factor);
        accumulated.rotation = multiply(rotation, accumulated.rotation);
        for (size_t axis = 0; axis < 3; ++axis)
            accumulated.translation[axis] += offsets[i].translation[axis] * factor;
    }
    key = accumulated;
    return true;
}

void MotionPlayback::reset()
{
    m_active.clear();
}

void MotionPlayback::set_channel_factor(uint8_t channel, float factor)
{
    if (channel < m_channel_factors.size() && std::isfinite(factor))
        m_channel_factors[channel] = std::clamp(factor, 0.f, 1.f);
}

void MotionPlayback::clear_callbacks()
{
    for (auto& active : m_active)
        active.finished = {};
}
} // namespace xray::render::vulkan
