#include "xrEngine/stdafx.h"
#include "VulkanLevelRender.h"
#include "VulkanGameDevice.h"
#include "VulkanModelVisual.h"
#include "ParticleVisual.h"
#include "xrCommon/xr_vector.h"
#include "xrCommon/xr_smart_pointers.h"
#include <algorithm>
#include <functional>

namespace xray::render::vulkan
{
namespace
{
bool retirement_idle(VkDevice device, PFN_vkDeviceWaitIdle wait)
{
    const VkResult result = wait(device);
    return result == VK_SUCCESS || result == VK_ERROR_DEVICE_LOST;
}
} // namespace

IRenderVisual* VulkanLevelRender::model_Duplicate(IRenderVisual* visual)
{
    auto found = m_models.find(visual);
    const VulkanModelVisual* source = found == m_models.end() ? nullptr : found->second.get();
    if (!source)
        for (const auto& entry : m_models)
            if ((source = entry.second->find(visual)))
                break;
    R_ASSERT2(source, "Vulkan duplication requires a live model instance");
    auto copy = xr_make_unique<VulkanModelVisual>(*source);
    IRenderVisual* result = copy.get();
    m_models.emplace(result, std::move(copy));
    m_geometry_models_dirty = true;
    return result;
}

void VulkanLevelRender::model_Delete(IRenderVisual*& visual, bool discard)
{
    if (!visual)
        return;
    if (auto particle = m_particle_effects.find(visual); particle != m_particle_effects.end())
    {
        if (m_game_device)
            m_game_device->discard_model_draws(visual);
        if (m_game_device)
            m_game_device->retire(std::move(particle->second));
        else if (m_device && m_wait_idle)
            R_ASSERT2(retirement_idle(m_device, m_wait_idle), "particle retirement requires a live device");
        m_particle_effects.erase(particle);
        visual = nullptr;
        return;
    }
    if (auto particle = m_particle_groups.find(visual); particle != m_particle_groups.end())
    {
        if (m_game_device)
            m_game_device->discard_model_draws(visual);
        if (m_game_device)
            m_game_device->retire(std::move(particle->second));
        else if (m_device && m_wait_idle)
            R_ASSERT2(retirement_idle(m_device, m_wait_idle), "particle retirement requires a live device");
        m_particle_groups.erase(particle);
        visual = nullptr;
        return;
    }
    auto found = m_models.find(visual);
    R_ASSERT2(found != m_models.end(), "Vulkan model deletion received an unknown visual");
    m_model_visual_index.clear();
    if (m_game_device)
        m_game_device->discard_model_draws(visual);
    const bool pooled = !discard && !found->second->cache_name().empty();
    xr_vector<IKinematics*> doomed_skeletons;
    std::function<void(const VulkanModelVisual&)> collect_skeletons = [&](const VulkanModelVisual& node)
    {
        if (node.skeleton())
            doomed_skeletons.push_back(node.skeleton());
        for (const auto& child : node.children())
            collect_skeletons(*child);
    };
    collect_skeletons(*found->second);
    const auto attached_mark = [&](const Wallmark& mark)
    {
        return std::find(doomed_skeletons.begin(), doomed_skeletons.end(), mark.skeleton) != doomed_skeletons.end();
    };
    // Returning an instance to its pool does not destroy GPU resources.
    // Retain its per-frame pose buffers and descriptors; reuse waits on the
    // normal frame-slot fence before writing them. Attached marks still need
    // retirement because they are actually erased here.
    for (auto it = m_wallmarks.begin(); it != m_wallmarks.end();)
        if (attached_mark(*it))
        {
            if (m_game_device)
                m_game_device->retire(std::move(it->model));
            it = m_wallmarks.erase(it);
        }
        else
            ++it;
    if (pooled)
        m_model_pool.emplace(found->second->cache_name(), std::move(found->second));
    else if (m_game_device)
        m_game_device->retire(std::move(found->second));
    else if (m_device && m_wait_idle)
        R_ASSERT2(retirement_idle(m_device, m_wait_idle), "model retirement requires idle frames");
    m_models.erase(found);
    m_geometry_models_dirty = true;
    visual = nullptr;
}

void VulkanLevelRender::models_Clear(bool)
{
    // The engine calls models_Clear(false) while live objects still hold
    // visuals. As in CModelPool::ClearPool, only unused instances are evicted.
    if (m_model_pool.empty())
        return;
    if (m_game_device)
        for (auto& entry : m_model_pool)
            m_game_device->retire(std::move(entry.second));
    else if (m_device && m_wait_idle)
        R_ASSERT2(retirement_idle(m_device, m_wait_idle), "Vulkan model clear requires idle GPU frames");
    m_model_pool.clear();
    m_geometry_models_dirty = true;
    for (auto it = m_model_gpu_cache.begin(); it != m_model_gpu_cache.end();)
        if (it->second.expired())
            it = m_model_gpu_cache.erase(it);
        else
            ++it;
}

void VulkanLevelRender::destroy_all_models()
{
    m_model_visual_index.clear();
    m_geometry_models.clear();
    m_geometry_models_dirty = true;
    if (m_models.empty() && m_model_pool.empty() && m_model_bases.empty() && m_particle_effects.empty() && m_particle_groups.empty())
    {
        m_particle_catalog.reset();
        return;
    }
    if (m_game_device)
        m_game_device->discard_scene_draws();
    if (m_game_device)
        R_ASSERT2(m_game_device->wait_idle(), "Vulkan model teardown requires completed frames");
    else if (m_device && m_wait_idle)
        R_ASSERT2(retirement_idle(m_device, m_wait_idle), "Vulkan model teardown requires idle GPU frames");
    m_models.clear();
    m_particle_effects.clear();
    m_particle_groups.clear();
    m_particle_catalog.reset();
    m_model_pool.clear();
    m_model_bases.clear();
    m_model_gpu_cache.clear();
}

uint64_t VulkanLevelRender::model_geometry_bytes()
{
    if (m_geometry_models_dirty)
    {
        m_geometry_models.clear();
        xr_set<const GpuModel*> seen;
        const auto append = [&](const GpuModel* model)
        {
            if (model && seen.insert(model).second)
                m_geometry_models.push_back(model);
        };
        const auto visit = [&](const auto& self, const VulkanModelVisual& visual) -> void
        {
            if (visual.has_gpu())
                append(&visual.gpu());
            for (const auto& lod : visual.lod_gpu_handles())
                append(lod.get());
            for (const auto& child : visual.children())
                self(self, *child);
            if (const auto* lod = visual.skeleton_lod())
                self(self, *lod);
        };
        for (const auto& entry : m_models)
            visit(visit, *entry.second);
        for (const auto& entry : m_model_bases)
            visit(visit, *entry.second);
        for (const auto& entry : m_model_pool)
            visit(visit, *entry.second);
        m_geometry_models_dirty = false;
    }

    // Poses and other instance buffers can grow without changing the model
    // registry. Keep the per-frame byte count based on live allocations.
    uint64_t bytes = 0;
    for (const auto* model : m_geometry_models)
        bytes += model->geometry_bytes();
    return bytes;
}
} // namespace xray::render::vulkan
