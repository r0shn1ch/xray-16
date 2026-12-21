#pragma once
#include "FrameMemoryUsage.h"
#include "xrCommon/xr_vector.h"
#include "xrCommon/xr_deque.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <optional>
#include "xrCommon/xr_string.h"

namespace xray::render::vulkan
{
struct VulkanFrameSample
{
    double frame_ms{};
    double cpu_ms{};
    std::optional<double> gpu_ms;
    uint64_t texture_bytes{};
    uint64_t geometry_bytes{};
    uint32_t draws{};
    FrameMemoryUsage pools{};
};

class VulkanFrameMetrics
{
public:
    uint64_t frame_count() const
    {
        return m_total_frames;
    }

    struct Summary
    {
        uint64_t frames{};
        double fps{};
        double frame_p50_ms{}, frame_p95_ms{}, frame_p99_ms{}, frame_max_ms{};
        uint64_t frames_over_50_ms{};
        double cpu_p50_ms{}, cpu_p95_ms{}, cpu_p99_ms{};
        std::optional<double> gpu_p50_ms, gpu_p95_ms, gpu_p99_ms;
        uint64_t texture_bytes{}, geometry_bytes{};
        FrameMemoryUsage pools{};
        uint64_t peak_texture_bytes{}, peak_geometry_bytes{};
        uint64_t gpu_unavailable_frames{};
    };

    void record(VulkanFrameSample sample)
    {
        if (!std::isfinite(sample.frame_ms) || sample.frame_ms <= 0. || !std::isfinite(sample.cpu_ms) || sample.cpu_ms < 0.)
            return;
        if (sample.gpu_ms && (!std::isfinite(*sample.gpu_ms) || *sample.gpu_ms < 0.))
            sample.gpu_ms.reset();
        if (m_samples.size() == 36000)
            m_samples.pop_front();
        m_samples.push_back(sample);
        ++m_total_frames;
        m_peak_texture_bytes = std::max(m_peak_texture_bytes, sample.texture_bytes);
        m_peak_geometry_bytes = std::max(m_peak_geometry_bytes, sample.geometry_bytes);
    }

    Summary summary() const
    {
        Summary result;
        result.frames = m_total_frames;
        result.peak_texture_bytes = m_peak_texture_bytes;
        result.peak_geometry_bytes = m_peak_geometry_bytes;
        if (m_samples.empty())
            return result;
        result.pools = m_samples.back().pools;
        result.texture_bytes = m_samples.back().texture_bytes;
        result.geometry_bytes = m_samples.back().geometry_bytes;
        xr_vector<double> frame, cpu, gpu;
        double duration = 0.;
        for (const auto& sample : m_samples)
        {
            duration += sample.frame_ms;
            frame.push_back(sample.frame_ms);
            result.frame_max_ms = std::max(result.frame_max_ms, sample.frame_ms);
            result.frames_over_50_ms += sample.frame_ms > 50.0;
            cpu.push_back(sample.cpu_ms);
            if (sample.gpu_ms)
                gpu.push_back(*sample.gpu_ms);
            else
                ++result.gpu_unavailable_frames;
        }
        result.fps = 1000. * m_samples.size() / duration;
        result.frame_p50_ms = percentile(frame, .5);
        result.frame_p95_ms = percentile(frame, .95);
        result.frame_p99_ms = percentile(frame, .99);
        result.cpu_p50_ms = percentile(cpu, .5);
        result.cpu_p95_ms = percentile(cpu, .95);
        result.cpu_p99_ms = percentile(cpu, .99);
        if (!gpu.empty())
        {
            result.gpu_p50_ms = percentile(gpu, .5);
            result.gpu_p95_ms = percentile(gpu, .95);
            result.gpu_p99_ms = percentile(gpu, .99);
        }
        return result;
    }

    bool write_json(const xr_string& path) const
    {
        std::ofstream out(path.c_str(), std::ios::trunc);
        return write_json(out);
    }

    bool write_json(std::ostream& out) const
    {
        if (!out)
            return false;
        const auto stats = summary();
        out << "{\n  \"frame_p50_ms\": " << stats.frame_p50_ms << ",\n  \"frame_p99_ms\": " << stats.frame_p99_ms << ",\n  \"cpu_p50_ms\": " << stats.cpu_p50_ms
            << ",\n  \"cpu_p99_ms\": " << stats.cpu_p99_ms << ",\n  \"gpu_p50_ms\": ";
        if (stats.gpu_p50_ms)
            out << *stats.gpu_p50_ms;
        else
            out << "null";
        out << ",\n  \"gpu_p99_ms\": ";
        if (stats.gpu_p99_ms)
            out << *stats.gpu_p99_ms;
        else
            out << "null";
        out << ",\n";
        out << "  \"frames\": " << stats.frames << ",\n  \"fps\": " << stats.fps << ",\n  \"frame_p95_ms\": " << stats.frame_p95_ms
            << ",\n  \"cpu_p95_ms\": " << stats.cpu_p95_ms << ",\n  \"gpu_p95_ms\": ";
        if (stats.gpu_p95_ms)
            out << *stats.gpu_p95_ms;
        else
            out << "null";
        out << ",\n  \"gpu_unavailable_frames\": " << stats.gpu_unavailable_frames << ",\n  \"memory_bytes\": {\"textures\": " << stats.texture_bytes
            << ", \"geometry\": " << stats.geometry_bytes << ", \"peak_textures\": " << stats.peak_texture_bytes << ", \"frame_targets\": " << stats.pools.frame
            << ", \"shadows\": " << stats.pools.shadows << ", \"water\": " << stats.pools.water << ", \"history\": " << stats.pools.history
            << ", \"idle_images\": " << stats.pools.idle_images << ", \"idle_buffers\": " << stats.pools.idle_buffers
            << ", \"peak_geometry\": " << stats.peak_geometry_bytes << "},\n  \"samples\": [\n";
        bool first = true;
        for (const auto& sample : m_samples)
        {
            if (!first)
                out << ",\n";
            first = false;
            out << "    {\"frame_ms\": " << sample.frame_ms << ", \"cpu_ms\": " << sample.cpu_ms << ", \"gpu_ms\": ";
            if (sample.gpu_ms)
                out << *sample.gpu_ms;
            else
                out << "null";
            out << ", \"textures\": " << sample.texture_bytes << ", \"geometry\": " << sample.geometry_bytes << ", \"frame_targets\": " << sample.pools.frame
                << ", \"shadows\": " << sample.pools.shadows << ", \"water\": " << sample.pools.water << ", \"history\": " << sample.pools.history
                << ", \"idle_images\": " << sample.pools.idle_images << ", \"idle_buffers\": " << sample.pools.idle_buffers << ", \"draws\": " << sample.draws
                << '}';
        }
        out << "\n  ]\n}\n";
        return out.good();
    }

private:
    static double percentile(xr_vector<double>& values, double quantile)
    {
        std::sort(values.begin(), values.end());
        return values[static_cast<size_t>(std::ceil(values.size() * quantile)) - 1];
    }

    xr_deque<VulkanFrameSample> m_samples;
    uint64_t m_total_frames{}, m_peak_texture_bytes{}, m_peak_geometry_bytes{};
};
} // namespace xray::render::vulkan
