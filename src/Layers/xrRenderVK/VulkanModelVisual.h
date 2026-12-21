#pragma once

#include "GpuModel.h"
#include "GpuLevel.h"
#include "VulkanKinematics.h"
#include "Include/xrRender/RenderVisual.h"
#include "xrEngine/vis_common.h"
#include "xrCommon/xr_vector.h"
#include "xrCommon/xr_smart_pointers.h"

#include <memory>
#include <array>
#include "xrCommon/xr_string.h"
#include <utility>

namespace xray::render::vulkan
{
// A renderer-owned OGF instance. Embedded children own their instance state;
// linked children belong to the loaded level and are never deleted here.
class VulkanModelVisual final : public IRenderVisual
{
public:
    VulkanModelVisual(const VisualRecord& record, xr_string cache_name, xr_shared_ptr<GpuModel> gpu, GpuLevel* level = nullptr)
        : m_gpu(std::move(gpu)), m_cache_name(std::move(cache_name)), m_type(record.type), m_linked(record.linked_children), m_level(level),
          m_level_revision(level ? level->revision() : 0)
    {
        m_visibility.clear();
        const auto& b = record.bounds;
        m_visibility.box.set(b[0], b[1], b[2], b[3], b[4], b[5]);
        m_visibility.sphere.P.set(b[6], b[7], b[8]);
        m_visibility.sphere.R = b[9];
        m_initial_box = m_visibility.box;
        m_initial_sphere = m_visibility.sphere;
    }

    // Every copy has independent bounds and child identities, while GPU
    // buffers and materials remain alive until the final copy is retired.
    explicit VulkanModelVisual(const VulkanModelVisual& other)
        : m_gpu(other.m_gpu), m_lod_gpu(other.m_lod_gpu), m_lod_normals(other.m_lod_normals), m_cache_name(other.m_cache_name), m_type(other.m_type),
          m_linked(other.m_linked), m_level(other.m_level), m_level_revision(other.m_level_revision)
    {
        m_visibility.clear();
        m_visibility.box = other.m_visibility.box;
        m_visibility.sphere = other.m_visibility.sphere;
        m_initial_box = other.m_initial_box;
        m_initial_sphere = other.m_initial_sphere;
        if (other.m_skeleton)
            m_skeleton = xr_make_unique<VulkanKinematics>(*other.m_skeleton, this);
        for (const auto& child : other.m_children)
            m_children.push_back(xr_make_unique<VulkanModelVisual>(*child));
        if (other.m_skeleton_lod)
            m_skeleton_lod = xr_make_unique<VulkanModelVisual>(*other.m_skeleton_lod);
    }

    ~VulkanModelVisual() override
    {
        release_pose_buffers();
    }

    vis_data& getVisData() override
    {
        return m_visibility;
    }

    const vis_data& visibility() const
    {
        return m_visibility;
    }

    u32 getType() const override
    {
        return m_type;
    }

    IRenderVisual* getSubModel(u8 index) override
    {
        if (index < m_children.size())
            return m_children[index].get();
        const size_t linked_index = size_t(index) - m_children.size();
        return linked_valid() && linked_index < m_linked.size() ? m_level->get_visual(m_linked[linked_index]) : nullptr;
    }

    void add_child(xr_unique_ptr<VulkanModelVisual> child)
    {
        m_children.push_back(std::move(child));
    }

    void reset_instance_state()
    {
        m_visibility.clear();
        m_visibility.reset_object_data();
        m_visibility.box = m_initial_box;
        m_visibility.sphere = m_initial_sphere;
        if (m_skeleton)
            m_skeleton->reset_instance_state();
        for (auto& child : m_children)
            child->reset_instance_state();
        if (m_skeleton_lod)
            m_skeleton_lod->reset_instance_state();
    }

    void release_pose_buffers(IKinematics* owner = nullptr)
    {
        if (m_skeleton)
            owner = m_skeleton.get();
        if (owner && m_gpu)
            m_gpu->release_instance(owner);
        for (auto& child : m_children)
            child->release_pose_buffers(owner);
        if (m_skeleton_lod)
            m_skeleton_lod->release_pose_buffers(owner);
    }

    const auto& children() const
    {
        return m_children;
    }

    const auto& linked() const
    {
        return m_linked;
    }

    bool linked_valid() const
    {
        return m_level && m_level->revision() == m_level_revision;
    }

    bool has_gpu() const
    {
        return !!m_gpu;
    }

    void set_lod(std::array<xr_shared_ptr<GpuModel>, 8> gpu, std::array<std::array<float, 3>, 8> normals)
    {
        m_lod_gpu = std::move(gpu);
        m_lod_normals = normals;
    }

    bool has_lod() const
    {
        return !!m_lod_gpu[0];
    }

    void set_skeleton_lod(xr_unique_ptr<VulkanModelVisual> visual)
    {
        m_skeleton_lod = std::move(visual);
    }

    const VulkanModelVisual* skeleton_lod() const
    {
        return m_skeleton_lod.get();
    }

    GpuModel& lod_gpu(u8 facet) const
    {
        return *m_lod_gpu[facet];
    }

    const auto& lod_gpu_handles() const
    {
        return m_lod_gpu;
    }

    const auto& lod_normals() const
    {
        return m_lod_normals;
    }

    void set_skeleton(xr_unique_ptr<VulkanKinematics> skeleton)
    {
        m_skeleton = std::move(skeleton);
    }

    IKinematics* dcast_PKinematics() override
    {
        return m_skeleton.get();
    }

    // MT_SKELETON_RIGID has bones but no motion table. The OpenGL model
    // exposes only IKinematics for it; advertising animation makes physics
    // objects try to play startup motions that cannot exist.
    IKinematicsAnimated* dcast_PKinematicsAnimated() override
    {
        return m_type == 3 ? m_skeleton.get() : nullptr;
    }

    VulkanKinematics* skeleton() const
    {
        return m_skeleton.get();
    }

    const VulkanModelVisual* find(const IRenderVisual* visual) const
    {
        if (this == visual)
            return this;
        for (const auto& child : m_children)
            if (const auto* found = child->find(visual))
                return found;
        return nullptr;
    }

    GpuModel& gpu()
    {
        return *m_gpu;
    }

    GpuModel& gpu() const
    {
        return *m_gpu;
    }

    const xr_string& cache_name() const
    {
        return m_cache_name;
    }

    void set_cache_name(xr_string name)
    {
        m_cache_name = std::move(name);
    }
#ifdef DEBUG
    shared_str getDebugName() override
    {
        return "vulkan_static_ogf";
    }
#endif

private:
    vis_data m_visibility;
    Fbox m_initial_box;
    Fsphere m_initial_sphere;
    xr_shared_ptr<GpuModel> m_gpu;
    std::array<xr_shared_ptr<GpuModel>, 8> m_lod_gpu{};
    std::array<std::array<float, 3>, 8> m_lod_normals{};
    xr_unique_ptr<VulkanKinematics> m_skeleton;
    xr_unique_ptr<VulkanModelVisual> m_skeleton_lod;
    xr_string m_cache_name;
    u32 m_type{};
    xr_vector<xr_unique_ptr<VulkanModelVisual>> m_children;
    xr_vector<u32> m_linked;
    GpuLevel* m_level{};
    u64 m_level_revision{};
};
} // namespace xray::render::vulkan
