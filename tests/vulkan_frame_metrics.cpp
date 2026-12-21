#include "src/Layers/xrRenderVK/VulkanFrameMetrics.h"

#include <cassert>
#include <cstdio>
#include <fstream>
#include "xrCommon/xr_string.h"

using namespace xray::render::vulkan;

int main()
{
    VulkanFrameMetrics metrics;
    for (int i = 0; i < 100; ++i)
        metrics.record({
            40., i < 94 ? 10. : 60., i % 2 ? std::optional<double>{ 5. }
                        : std::nullopt, static_cast<uint64_t>(i + 1), 200, 3, { 11, 12, 13, 14, 15, 16 }
        });
    const auto summary = metrics.summary();
    assert(summary.frames == 100 && summary.fps == 25.);
    assert(summary.cpu_p95_ms == 60. && summary.gpu_p95_ms.value() == 5.);
    assert(summary.gpu_unavailable_frames == 50);
    assert(summary.cpu_p50_ms == 10. && summary.cpu_p99_ms == 60. && summary.gpu_p99_ms.value() == 5.);
    assert(summary.texture_bytes == 100 && summary.peak_texture_bytes == 100);
    assert(metrics.write_json("vulkan-frame-metrics-test.json"));
    std::ifstream input("vulkan-frame-metrics-test.json");
    const xr_string json((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    assert(json.find("\"gpu_unavailable_frames\": 50") != xr_string::npos);
    assert(json.find("\"water\": 13") != xr_string::npos && summary.pools.history == 14);
    assert(summary.pools.idle_images == 15 && summary.pools.idle_buffers == 16);
    std::remove("vulkan-frame-metrics-test.json");

    VulkanFrameMetrics unsupported;
    unsupported.record({ 33., 5., std::nullopt, 0, 0, 0 });
    assert(!unsupported.summary().gpu_p95_ms);
    assert(unsupported.summary().gpu_unavailable_frames == 1);

    VulkanFrameMetrics stutters;
    stutters.record({ 12., 5., std::nullopt, 0, 0, 0 });
    stutters.record({ 50., 5., std::nullopt, 0, 0, 0 });
    stutters.record({ 80., 5., std::nullopt, 0, 0, 0 });
    const auto slow = stutters.summary();
    assert(slow.frames_over_50_ms == 1 && slow.frame_max_ms == 80.);
}
