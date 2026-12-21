#pragma once
#include "SmokeTrailDrawPass.h"
#include <algorithm>
#include <array>
#include <cmath>

namespace xray::render::vulkan
{
// Frame preparation is transactional: simulation state advances only after
// the command buffer is submitted, so an aborted frame can be retried.
class SmokeTrailController
{
public:
    struct Frame
    {
        SmokeTrailEmitParams emit{}; SmokeTrailSimParams simulation{};
        SmokeTrailCompactParams compact{}; SmokeTrailDrawParams draw{};
        std::array<float, 3> position{}; float accumulator{};
        uint32_t sample_frame{}, seed{}; bool active{}, restart_pending{};
    };
    void update(const float* position, const float* direction, float dt, uint32_t frame)
    {
        if (!position || !direction || !std::isfinite(dt) || dt < 0.f) return;
        for (unsigned i = 0; i < 3; ++i)
            if (!std::isfinite(position[i]) || !std::isfinite(direction[i])) return;
        std::copy_n(position, 3, m_position.begin()); std::copy_n(direction, 3, m_direction.begin());
        m_sample_dt = std::min(dt, .1f); m_sample_frame = frame; m_has_sample = true;
    }
    Frame prepare(uint32_t frame, float dt, float time) const
    {
        Frame out{};
        out.active = m_has_sample && uint32_t(frame - m_sample_frame) <= 1 && (!m_has_committed || m_sample_frame != m_committed_frame);
        out.position = m_position; out.sample_frame = m_sample_frame; out.seed = m_seed * 1664525u + 1013904223u;
        const float frame_dt = std::isfinite(dt) ? std::clamp(dt, 0.f, .1f) : 0.f;
        const bool continuous = m_has_previous && uint32_t(m_sample_frame - m_committed_frame) <= 2;
        out.restart_pending = m_restart_pending || (out.active && m_has_committed && !continuous);
        const auto previous = continuous ? m_previous : m_position;
        out.accumulator = m_accumulator;
        if (out.active) out.accumulator += 45.f * m_sample_dt;
        const uint32_t count = std::min<uint32_t>(static_cast<uint32_t>(out.accumulator), SmokeTrailCompute::MAX_POINTS);
        out.accumulator -= count;
        auto& e = out.emit;
        e.previous_x = previous[0]; e.previous_y = previous[1]; e.previous_z = previous[2];
        e.current_x = m_position[0]; e.current_y = m_position[1]; e.current_z = m_position[2];
        e.direction_x = m_direction[0]; e.direction_y = m_direction[1]; e.direction_z = m_direction[2];
        e.lifetime = 2.5f; e.max_width = .04f; e.count = out.active ? count : 0;
        e.max_points = SmokeTrailCompute::MAX_POINTS; e.seed = float(out.seed) / 4294967296.f;
        e.restart = out.restart_pending && e.count != 0;
        out.restart_pending = out.restart_pending && !e.restart;
        auto& s = out.simulation;
        s.dt = frame_dt; s.gravity = .15f; s.buoyancy = 1.f; s.turbulence = .8f; s.drag = .7f;
        s.time = time; s.max_points = SmokeTrailCompute::MAX_POINTS; s.heat = 1.f;
        auto& c = out.compact;
        c.max_points = SmokeTrailCompute::MAX_POINTS; c.subdivisions = 12; c.max_width = .04f;
        c.turbulence = .8f; c.frequency = 2.f; c.evolution = time * .5f; c.sphere_radius = 3.f;
        c.center_x = m_position[0]; c.center_y = m_position[1]; c.center_z = m_position[2];
        auto& d = out.draw;
        d.subdivisions = 12; d.texcoord_factor = 1.f; d.tail_fade = 1; d.edge_policy = 1;
        d.turbulence = c.turbulence; d.frequency = c.frequency; d.evolution = c.evolution;
        d.center_x = c.center_x; d.center_y = c.center_y; d.center_z = c.center_z; d.sphere_radius = c.sphere_radius;
        return out;
    }
    void commit(const Frame& frame)
    {
        m_accumulator = frame.accumulator; m_seed = frame.seed; m_restart_pending = frame.restart_pending;
        if (frame.active) { m_previous = frame.position; m_committed_frame = frame.sample_frame; m_has_previous = m_has_committed = true; }
        else m_has_previous = false;
    }
    void reset() { *this = {}; }
private:
    std::array<float, 3> m_position{}, m_direction{}, m_previous{};
    float m_sample_dt{}, m_accumulator{};
    uint32_t m_sample_frame{}, m_committed_frame{}, m_seed{};
    bool m_has_sample{}, m_has_previous{}, m_has_committed{}, m_restart_pending{};
};
}
