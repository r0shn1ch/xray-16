#include "xrEngine/stdafx.h"
#include "xrCommon/xr_string.h"
#include "VsmPageRender.h"
#include "GpuLevel.h"
#include "DeferredPass.h"
#include "LevelVisibility.h"
#include "xrCommon/xr_vector.h"
#include <algorithm>
#include <chrono>
#include <iterator>
#include <utility>

namespace xray::render::vulkan
{
VsmPreparedCasters prepare_vsm_far_casters(const VsmCasterScene& scene, const VsmPageProjection& projection, const xr_vector<VsmPageJob>& jobs, uint32_t slots,
    float wind_amplitude)
{
    const auto begin = std::chrono::steady_clock::now();
    VsmPreparedCasters result;
    result.slots.resize(slots);
    xr_vector<uint8_t> visited(scene.nodes.size());
    xr_vector<uint32_t> todo;
    for (const auto& job : jobs)
    {
        // The finest clipmap stays on the immediate recording path.
        if (!job.level || job.slot >= slots)
            continue;
        VsmPageMatrix matrix;
        xr_string error;
        if (!build_vsm_page_matrix(projection, job, matrix, error))
            continue;
        float mvp[16];
        std::copy(matrix.begin(), matrix.end(), mvp);
        const LevelSphereFrustum frustum(mvp);
        std::fill(visited.begin(), visited.end(), uint8_t{ 0 });
        todo.assign(scene.roots.rbegin(), scene.roots.rend());
        auto& casters = result.slots[job.slot].emplace();
        bool valid = true;
        while (!todo.empty())
        {
            const uint32_t index = todo.back();
            todo.pop_back();
            if (index >= scene.nodes.size())
            {
                valid = false;
                break;
            }
            if (std::exchange(visited[index], uint8_t{ 1 }))
                continue;
            const auto& node = scene.nodes[index];
            const auto& sphere = node.sphere;
            if (node.bounded && !frustum.visible(sphere[0], sphere[1], sphere[2], wind_expanded_radius(sphere[3], node.wind_extent, wind_amplitude)))
                continue;
            if (node.static_caster)
                casters.push_back(index);
            if (node.first_child > scene.children.size() || node.child_count > scene.children.size() - node.first_child)
            {
                valid = false;
                break;
            }
            const auto first = scene.children.begin() + node.first_child;
            const auto last = first + node.child_count;
            todo.insert(todo.end(), std::make_reverse_iterator(last), std::make_reverse_iterator(first));
        }
        if (!valid)
            result.slots[job.slot].reset();
        else
        {
            ++result.pages;
            result.casters += casters.size();
        }
    }
    result.milliseconds = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
    return result;
}

bool prepare_vsm_level_page(const FrameRecordingContext& frame, const float* light_view_projection, const VsmPageJob&, void* user, xr_string& error)
{
    auto* context = static_cast<VsmLevelPageContext*>(user);
    if (!context || !context->level || !light_view_projection)
    {
        error = "VSM page visibility needs level geometry";
        return false;
    }
    context->use_cluster_visibility = context->include_static && context->level->has_cluster_visibility();
    if (!context->use_cluster_visibility)
    {
        error.clear();
        return true;
    }
    float matrix[16];
    std::copy_n(light_view_projection, 16, matrix);
    return context->level->record_cluster_shadow_visibility(frame, matrix, error);
}

bool record_vsm_level_page(const FrameRecordingContext& frame, const float* light_view_projection, const VsmPageJob& job, void* user, xr_string& error)
{
    const auto* context = static_cast<const VsmLevelPageContext*>(user);
    if (!context || !context->level || !context->pass || !light_view_projection)
    {
        error = "VSM level page needs level geometry and a shadow pipeline";
        return false;
    }
    float matrix[16];
    std::copy_n(light_view_projection, 16, matrix);
    const xr_vector<uint32_t>* casters = nullptr;
    if (context->prepared && !context->use_cluster_visibility && !frame.geometry_scissor && job.slot < context->prepared->slots.size())
        if (const auto& slot = context->prepared->slots[job.slot])
            casters = &*slot;
    if (!context->level->record_sun_shadow(frame, *context->pass, matrix, context->include_static, context->include_trees, context->use_cluster_visibility,
            nullptr, casters))
    {
        error = "VSM level shadow geometry recording failed";
        return false;
    }
    error.clear();
    return true;
}
} // namespace xray::render::vulkan
