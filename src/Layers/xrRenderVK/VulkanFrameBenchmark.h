#pragma once

#include "VulkanFrameMetrics.h"
#include "xrCommon/xr_string.h"
#include "xrCommon/xr_vector.h"
#include <iomanip>
#include <string_view>

namespace xray::render::vulkan
{
// A bounded, contiguous game interval. Session metrics intentionally remain
// separate: loading, menus and lifecycle gaps are useful diagnostics, but are
// not a reproducible gameplay benchmark.
class VulkanFrameBenchmark
{
public:
    static constexpr uint32_t MAXIMUM_FRAMES = 36000;

    struct ScenePreparation
    {
        double object_lighting_ms{}, camera_sector_ms{}, level_roots_ms{}, detail_queue_ms{};
        double dynamic_models_ms{}, shadow_casters_ms{}, hud_ms{}, world_effects_ms{}, geometry_metric_ms{};
    };

    struct CpuFrame
    {
        uint32_t engine_frame{};
        double frame_move_ms{}, previous_parallel_wait_ms{};
        double acquire_ms{}, slot_wait_ms{}, image_wait_ms{}, record_ms{}, forward_ms{}, present_ms{};
        ScenePreparation preparation{};
    };

    static bool parse_frame_count(std::string_view text, uint32_t& frames)
    {
        uint32_t value = 0;
        for (char digit : text)
        {
            if (digit < '0' || digit > '9')
                return false;
            value = value * 10 + static_cast<uint32_t>(digit - '0');
            if (value > MAXIMUM_FRAMES)
                return false;
        }
        if (!value)
            return false;
        frames = value;
        return true;
    }

    bool arm(uint32_t frames, uint32_t gpu_latency_frames, bool capture_cpu_frames = false)
    {
        if (active() || !frames || frames > MAXIMUM_FRAMES)
            return false;
        m_metrics = {};
        m_cpu_frames.clear();
        if (capture_cpu_frames)
            m_cpu_frames.reserve(frames);
        m_requested = frames;
        m_gpu_latency = gpu_latency_frames;
        m_state = State::Armed;
        m_reason.clear();
        return true;
    }

    bool active() const
    {
        return m_state == State::Armed || m_state == State::Recording;
    }

    bool recording() const
    {
        return m_state == State::Recording;
    }

    bool complete() const
    {
        return m_state == State::Complete;
    }

    uint32_t requested_frames() const
    {
        return m_requested;
    }

    const VulkanFrameMetrics& metrics() const
    {
        return m_metrics;
    }

    // now_ms must be a monotonic wall clock, independent of game time_factor.
    // GPU results describe submissions gpu_latency_ frames earlier. Omit the
    // first results so work submitted before the interval cannot contaminate
    // its GPU distribution; the final pending results are not awaited.
    bool frame(double now_ms, VulkanFrameSample sample, bool eligible, bool presented, const CpuFrame* cpu_frame = nullptr)
    {
        if (!active())
            return false;
        if (!eligible || !presented)
            return recording() ? interrupt(!eligible ? "gameplay interrupted" : "frame not presented") : false;
        if (m_state == State::Armed)
        {
            m_previous_ms = now_ms;
            m_state = State::Recording;
            return false; // Prime the interval at a completed game frame.
        }
        sample.frame_ms = now_ms - m_previous_ms;
        m_previous_ms = now_ms;
        if (!std::isfinite(sample.frame_ms) || sample.frame_ms <= 0. || !std::isfinite(sample.cpu_ms) || sample.cpu_ms < 0.)
            return interrupt("invalid frame timing");
        if (m_metrics.frame_count() < m_gpu_latency)
            sample.gpu_ms.reset();
        m_metrics.record(sample);
        if (cpu_frame)
            m_cpu_frames.push_back(*cpu_frame);
        if (m_metrics.frame_count() == m_requested)
        {
            m_state = State::Complete;
            return true;
        }
        return false;
    }

    bool interrupt(pcstr reason)
    {
        if (!active())
            return false;
        m_state = State::Interrupted;
        m_reason = reason;
        return true;
    }

    bool write_json(std::ostream& out) const
    {
        out << "{\n  \"schema_version\": 1,\n  \"complete\": " << (complete() ? "true" : "false") << ",\n  \"requested_frames\": " << m_requested
            << ",\n  \"gpu_latency_frames\": " << m_gpu_latency << ",\n  \"interruption\": " << std::quoted(m_reason) << ",\n  \"metrics\": ";
        if (!m_metrics.write_json(out))
            return false;
        if (!m_cpu_frames.empty())
        {
            out << ",\n  \"cpu_frames\": [";
            bool first = true;
            for (const auto& frame : m_cpu_frames)
            {
                if (!first)
                    out << ',';
                first = false;
                out << "\n    {\"engine_frame\": " << frame.engine_frame << ", \"frame_move_ms\": " << frame.frame_move_ms
                    << ", \"previous_parallel_wait_ms\": " << frame.previous_parallel_wait_ms << ", \"acquire_ms\": " << frame.acquire_ms
                    << ", \"slot_wait_ms\": " << frame.slot_wait_ms << ", \"image_wait_ms\": " << frame.image_wait_ms << ", \"record_ms\": " << frame.record_ms
                    << ", \"forward_ms\": " << frame.forward_ms << ", \"present_ms\": " << frame.present_ms
                    << ", \"object_lighting_ms\": " << frame.preparation.object_lighting_ms << ", \"camera_sector_ms\": " << frame.preparation.camera_sector_ms
                    << ", \"level_roots_ms\": " << frame.preparation.level_roots_ms << ", \"detail_queue_ms\": " << frame.preparation.detail_queue_ms
                    << ", \"dynamic_models_ms\": " << frame.preparation.dynamic_models_ms << ", \"shadow_casters_ms\": " << frame.preparation.shadow_casters_ms
                    << ", \"hud_preparation_ms\": " << frame.preparation.hud_ms << ", \"world_effects_ms\": " << frame.preparation.world_effects_ms
                    << ", \"geometry_metric_ms\": " << frame.preparation.geometry_metric_ms << '}';
            }
            out << "\n  ]\n";
        }
        out << "}\n";
        return out.good();
    }

private:
    enum class State
    {
        Idle,
        Armed,
        Recording,
        Complete,
        Interrupted
    };
    State m_state{ State::Idle };
    uint32_t m_requested{}, m_gpu_latency{};
    double m_previous_ms{};
    xr_string m_reason;
    VulkanFrameMetrics m_metrics;
    xr_vector<CpuFrame> m_cpu_frames;
};
} // namespace xray::render::vulkan
