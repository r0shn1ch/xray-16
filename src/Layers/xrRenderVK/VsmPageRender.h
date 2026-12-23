#pragma once
#include "VsmAtlas.h"
#include "xrCommon/xr_string.h"
#include "xrCommon/xr_vector.h"
#include <array>
#include <optional>

namespace xray::render::vulkan
{
class GpuLevel;
class DeferredPass;
class BufferResource;

struct VsmPageJob
{
    uint32_t slot{}, level{}, x{}, y{};
};

struct VsmPageProjection
{
    float light_view[16]{}; // column-major world-to-light transform
    float level[6][4]{};    // light-space origin xy, full width, reserved
    float near_depth{}, far_depth{};
    uint32_t axis{}, levels{};
};

using VsmPageMatrix = std::array<float, 16>;

struct VsmCasterScene
{
    struct Node
    {
        std::array<float, 4> sphere{};
        float wind_extent{};
        uint32_t first_child{}, child_count{};
        bool bounded{}, static_caster{};
    };

    xr_vector<Node> nodes;
    xr_vector<uint32_t> roots, children;
};

struct VsmPreparedCasters
{
    xr_vector<std::optional<xr_vector<uint32_t>>> slots;
    uint32_t pages{};
    size_t casters{};
    double milliseconds{};
};

bool build_vsm_page_matrix(const VsmPageProjection& projection, const VsmPageJob& job, VsmPageMatrix& matrix, xr_string& error);
VsmPreparedCasters prepare_vsm_far_casters(const VsmCasterScene& scene, const VsmPageProjection& projection, const xr_vector<VsmPageJob>& jobs, uint32_t slots,
    float wind_amplitude);
using VsmPageDraw = bool (*)(const FrameRecordingContext& frame, const float* light_view_projection, const VsmPageJob& job, void* user, xr_string& error);
using VsmPagePrepare = bool (*)(const FrameRecordingContext& frame, const float* light_view_projection, const VsmPageJob& job, void* user, xr_string& error);

// Caller supplies completed/validated jobs and holds the atlas write lease.
// Pages must only be published if this function and the submission succeed.
bool record_vsm_pages(const VsmAtlas& atlas, const FrameRecordingContext& frame, const VsmPageProjection& projection, const xr_vector<VsmPageJob>& jobs,
    VsmPageDraw draw, void* user, xr_string& error, VsmPagePrepare prepare = nullptr);

// Read after the producing submission's fence has completed. The work buffers
// must remain unchanged until the corresponding pages have been drawn and, for
// static pages, published with the same cache parameters.
bool read_vsm_static_jobs(const BufferResource& work, uint32_t axis, uint32_t levels, uint32_t budget, uint32_t atlas_slots, xr_vector<VsmPageJob>& jobs,
    xr_string& error);
bool read_vsm_dynamic_jobs(const BufferResource& counters, const BufferResource& pages, uint32_t axis, uint32_t levels, uint32_t atlas_slots,
    xr_vector<VsmPageJob>& jobs, xr_string& error);

struct VsmLevelPageContext
{
    const GpuLevel* level{};
    const DeferredPass* pass{};
    bool include_static{ true }, include_trees{ true };
    bool use_cluster_visibility{};
    const VsmPreparedCasters* prepared{};
};

bool prepare_vsm_level_page(const FrameRecordingContext& frame, const float* light_view_projection, const VsmPageJob& job, void* user, xr_string& error);
bool record_vsm_level_page(const FrameRecordingContext& frame, const float* light_view_projection, const VsmPageJob& job, void* user, xr_string& error);
} // namespace xray::render::vulkan
