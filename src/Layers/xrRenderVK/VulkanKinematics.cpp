#include "xrEngine/stdafx.h"
#include "xrCommon/xr_string.h"
#include "xrCore/FMesh.hpp"
#include "xrCore/Animation/Motion.hpp"
#include "Layers/xrRender/KinematicAnimatedDefs.h"
#include "VulkanKinematics.h"
#include "xrCore/FS.h"
#include "xrCore/Threading/ScopeLock.hpp"
#include "xrCore/xr_ini.h"
#include "xrEngine/EnnumerateVertices.h"
#include "xrEngine/vis_common.h"
#include "Include/xrRender/DrawUtils.h"
#include "xrCommon/xr_vector.h"
#include "xrCommon/xr_allocator.h"
#include "xrCommon/xr_smart_pointers.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace xray::render::vulkan
{
namespace
{
u64 low_bone_visibility_mask(size_t bone_count)
{
    return bone_count >= 64 ? ~u64(0) : bone_count ? (u64(1) << bone_count) - 1 : 0;
}
}

struct VulkanMotionSet
{
    struct MotionContainer : motions_container
    {
        ~MotionContainer()
        {
            clean(false);
        }
    };

    xr_vector<MotionSlot> motions;
    // Legacy motion objects back the low-level IKinematicsAnimated queries.
    // Release handles before cleaning unused entries in their private cache.
    xr_unique_ptr<MotionContainer> motion_container;
    xr_vector<shared_motions> legacy_motions;

    enum class Kind
    {
        Any,
        Cycle,
        Effect
    };

    MotionID find(LPCSTR name, Kind kind) const
    {
        if (!name || !*name || motions.empty())
            return {};
        // The OMF loader already indexes lower-case names. Later slots override
        // earlier ones independently for cycles and effects.
        xr_string normalized(name);
        const shared_str key(xr_strlwr(normalized.data()));
        for (size_t slot = motions.size(); slot-- > 0;)
        {
            const auto& legacy = legacy_motions[slot];
            if (!(legacy == shared_motions{}))
            {
                const auto& index = *(kind == Kind::Cycle ? legacy.cycle() : kind == Kind::Effect ? legacy.fx() : legacy.motion_map());
                const auto it = index.find(key);
                if (it != index.end())
                    return MotionID(static_cast<u16>(slot), it->second);
                continue;
            }

            // In-memory clips can be supplied without an OMF reader.
            const auto& definitions = motions[slot].definitions;
            for (size_t i = 0; i < definitions.size(); ++i)
            {
                const auto& def = definitions[i];
                if (kind != Kind::Any && (kind == Kind::Effect) != bool(def.flags & esmFX))
                    continue;
                if (xr_stricmp(def.name.c_str(), name) == 0)
                    return MotionID(static_cast<u16>(slot), static_cast<u16>(i));
            }
        }
        return {};
    }
};

struct VulkanKinematics::Data
{
    xr_shared_ptr<VulkanMotionSet> animation;
    xr_vector<xr_unique_ptr<CBoneData>> owned;
    vecBones bones;
    accel names;
    u16 root = BI_NONE;
    xr_unique_ptr<CInifile> user_data;
    xr_vector<ModelGeometry> meshes;
    // OGF meshes can contain more than 65535 faces. The legacy CBoneData
    // index is u16; Vulkan picking and enumeration need the full face index.
    xr_vector<xr_vector<xr_vector<u32>>> child_faces;
};

#ifdef DEBUG
void VulkanKinematics::DebugRender(Fmatrix& world)
{
    if (!GEnv.DU || m_root == BI_NONE || m_root >= m_data->bones.size())
        return;
    CalculateBones();

    CBoneData::BoneDebug lines;
    m_data->bones[m_root]->DebugQuery(lines);
    const Fvector origin{ 0.f, 0.f, 0.f };
    for (size_t i = 0; i + 1 < lines.size(); i += 2)
    {
        if (lines[i] < 0 || lines[i + 1] < 0 || static_cast<size_t>(lines[i]) >= m_instances.size() || static_cast<size_t>(lines[i + 1]) >= m_instances.size())
            continue;
        Fvector start, end, local;
        m_instances[lines[i]].mTransform.transform_tiny(local, origin);
        world.transform_tiny(start, local);
        m_instances[lines[i + 1]].mTransform.transform_tiny(local, origin);
        world.transform_tiny(end, local);
        GEnv.DU->DrawLine(start, end, color_xrgb(0, 255, 0));
    }
    for (size_t i = 0; i < m_data->bones.size(); ++i)
    {
        if (!LL_GetBoneVisible(static_cast<u16>(i)))
            continue;
        Fmatrix bone_world;
        bone_world.mul_43(world, m_instances[i].mTransform);
        GEnv.DU->DrawOBB(bone_world, m_data->bones[i]->obb, color_xrgb(0, 0, 255), color_xrgb(0, 0, 255));
    }
}
#endif

xr_shared_ptr<VulkanMotionSet> VulkanKinematics::motion_set() const
{
    return m_data->animation;
}

void VulkanKinematics::initialize_partitions()
{
    m_partitions = CPartition{};
    if (m_data->animation->motions.empty())
        return;
    const auto& first = m_data->animation->motions.front();
    for (size_t part = 0; part < first.partitions.size(); ++part)
    {
        m_partitions[static_cast<u16>(part)].Name = first.partition_names[part].c_str();
        for (u16 bone : first.partitions[part])
            m_partitions[static_cast<u16>(part)].bones.push_back(bone);
    }
}

void VulkanKinematics::set_motions(xr_vector<MotionSlot> motions)
{
    m_data->animation->motions = std::move(motions);
    m_playback.reset();
    m_data->animation->legacy_motions.clear();
    m_data->animation->motion_container.reset();
    initialize_partitions();
    if (m_data->animation->motions.empty())
        return;
    m_data->animation->motion_container = xr_make_unique<VulkanMotionSet::MotionContainer>();
    for (size_t index = 0; index < m_data->animation->motions.size(); ++index)
    {
        auto& slot = m_data->animation->motions[index];
        if (slot.raw.empty())
        {
            m_data->animation->legacy_motions.emplace_back();
            continue;
        }
        IReader reader(const_cast<u8*>(slot.raw.data()), slot.raw.size());
        shared_motions legacy;
        const bool loaded = legacy.create(*m_data->animation->motion_container, slot.source.c_str(), &reader, &m_data->bones);
        R_ASSERT2(loaded, "validated Vulkan motion source failed legacy interface loading");
        m_data->animation->legacy_motions.push_back(std::move(legacy));
        // motions_value::load copies track keys into its own storage. Keeping
        // the source OMF as well as both decoded representations multiplied
        // memory usage by every model referencing the same animation set.
        xr_vector<u8>().swap(slot.raw);
    }
}

const xr_vector<MotionSlot>& VulkanKinematics::motions() const
{
    return m_data->animation->motions;
}

bool VulkanKinematics::play_motion(const xr_string& name, bool fx, bool mixing, float power, MotionPlayback::Finished finished)
{
    MotionPlayback::Handle id;
    if (!m_playback.find(name, fx, id) || !m_playback.play(id, fx, mixing, power, std::move(finished)))
        return false;
    m_dirty = true;
    return true;
}

void VulkanKinematics::advance_motions(float seconds)
{
    if (!m_playback.active_count())
        return;
    m_playback.advance(seconds);
    m_dirty = true;
}

void VulkanKinematics::stop_motions(u16 part)
{
    m_playback.stop_cycles(part);
    m_dirty = true;
}

VulkanKinematics::VulkanKinematics(xr_shared_ptr<Data> data, IRenderVisual* owner)
    : m_data(std::move(data)), m_owner(owner), m_instances(m_data->bones.size()),
      m_playback(xr_shared_ptr<const xr_vector<MotionSlot>>(m_data, &m_data->animation->motions),
          [&]
          {
              xr_vector<u16> parents;
              parents.reserve(m_data->bones.size());
              for (const auto* bone : m_data->bones)
                  parents.push_back(bone->GetParentID());
              return parents;
          }()),
      m_visible(low_bone_visibility_mask(m_data->bones.size())), m_extended_visibility(m_data->bones.size() > 64 ? m_data->bones.size() - 64 : 0, 1)
{
    for (auto& instance : m_instances)
        instance.construct();
    initialize_partitions();
}

VulkanKinematics::VulkanKinematics(const VulkanKinematics& source, IRenderVisual* owner)
    : m_data(source.m_data), m_owner(owner), m_instances(source.m_instances), m_offsets(source.m_offsets), m_playback(source.m_playback),
      m_partitions(source.m_partitions), m_root(source.m_root), m_visible(source.m_visible), m_extended_visibility(source.m_extended_visibility), m_dirty(source.m_dirty)
{
    // Callbacks commonly carry a pointer into the old model instance. Copies
    // start without it and may install their own callback after creation.
    for (auto& instance : m_instances)
        instance.reset_callback();
    m_playback.clear_callbacks();
    for (const auto& old : source.m_blends)
        if (old->blend_state() != CBlend::eFREE_SLOT)
        {
            auto blend = xr_make_unique<CBlend>(*old);
            blend->Callback = nullptr;
            blend->CallbackParam = nullptr;
            m_playback.rebind_track(old.get(), blend.get());
            m_blends.push_back(std::move(blend));
        }
}

xr_unique_ptr<VulkanKinematics> VulkanKinematics::create(const SkeletonBones& source, IRenderVisual* owner, xr_string& error,
    xr_shared_ptr<VulkanMotionSet> animation)
{
    if (!owner || source.bones.empty() || source.bones.size() > MAX_VULKAN_SKELETON_BONES || source.root >= source.bones.size())
    {
        error = "Vulkan skeleton needs a visual and a valid bone table";
        return nullptr;
    }
    auto data = std::allocate_shared<Data>(xr_allocator<Data>{});
    data->animation = animation ? std::move(animation) : std::allocate_shared<VulkanMotionSet>(xr_allocator<VulkanMotionSet>{});
    data->root = source.root;
    if (!source.user_data.empty())
    {
        IReader reader(const_cast<u8*>(source.user_data.data()), source.user_data.size());
        data->user_data = xr_make_unique<CInifile>(&reader, FS.get_path("$game_config$") ? FS.get_path("$game_config$")->m_Path : nullptr);
    }
    data->owned.reserve(source.bones.size());
    data->bones.reserve(source.bones.size());
    for (u16 i = 0; i < source.bones.size(); ++i)
    {
        const auto& source_bone = source.bones[i];
        auto bone = xr_make_unique<CBoneData>(i);
        bone->name = source_bone.name.c_str();
        bone->SetParentID(source_bone.parent);
        static_assert(sizeof(Fobb) == 60, "OGF bone OBB layout changed");
        std::memcpy(&bone->obb, source_bone.obb.data(), sizeof(Fobb));
        bone->bind_transform.identity();
        bone->m2b_transform.identity();
        bone->shape.Reset();
        bone->IK_data.Reset();
        bone->game_mtl_name = "default_object";
        bone->game_mtl_idx = u16(-1);
        bone->mass = 0.f;
        bone->center_of_mass.set(0.f, 0.f, 0.f);
        if (!source_bone.ik_data.empty())
        {
            IReader reader(const_cast<u8*>(source_bone.ik_data.data()), source_bone.ik_data.size());
            const u16 version = static_cast<u16>(reader.r_u32());
            reader.r_stringZ(bone->game_mtl_name);
            reader.r(&bone->shape, sizeof(SBoneShape));
            bone->IK_data.Import(reader, version);
            Fvector rotation, translation;
            reader.r_fvector3(rotation);
            reader.r_fvector3(translation);
            bone->bind_transform.setXYZi(rotation);
            bone->bind_transform.translate_over(translation);
            bone->mass = reader.r_float();
            reader.r_fvector3(bone->center_of_mass);
        }
        data->names.emplace_back(bone->name, i);
        data->bones.push_back(bone.get());
        data->owned.push_back(std::move(bone));
    }
    std::sort(data->names.begin(), data->names.end(),
        [](const auto& a, const auto& b)
        {
            return xr_strcmp(a.first, b.first) < 0;
        });
    for (auto* bone : data->bones)
        if (bone->GetParentID() != BI_NONE)
            data->bones[bone->GetParentID()]->children.push_back(bone);
    data->bones[source.root]->CalculateM2B(Fidentity);
    auto result = xr_make_unique<VulkanKinematics>(std::move(data), owner);
    result->m_root = source.root;
    result->CalculateBones(TRUE);
    error.clear();
    return result;
}

bool VulkanKinematics::attach_geometry(const ModelGeometry& geometry, xr_string& error)
{
    if (!m_data->meshes.empty() || (geometry.type != MT_SKELETON_ANIM && geometry.type != MT_SKELETON_RIGID))
    {
        error = "Vulkan skeleton has invalid or duplicate child geometry";
        return false;
    }
    xr_vector<ModelGeometry> meshes = geometry.children;
    bool has_skinned = false;
    for (const auto& child : meshes)
    {
        if (child.type != MT_SKELETON_GEOMDEF_PM && child.type != MT_SKELETON_GEOMDEF_ST)
            continue;
        has_skinned = true;
        if (child.indices.size() % 3)
        {
            error = "Vulkan skeletal child has incomplete triangles";
            return false;
        }
    }
    if (!has_skinned)
    {
        error = "Vulkan skeleton has no skinned child geometry";
        return false;
    }
    m_data->child_faces.resize(m_data->bones.size());
    for (size_t bone = 0; bone < m_data->bones.size(); ++bone)
    {
        m_data->child_faces[bone].resize(meshes.size());
        m_data->bones[bone]->child_faces.resize(meshes.size());
    }
    for (size_t child = 0; child < meshes.size(); ++child)
    {
        const auto& mesh = meshes[child];
        if (mesh.type != MT_SKELETON_GEOMDEF_PM && mesh.type != MT_SKELETON_GEOMDEF_ST)
            continue;
        for (size_t face = 0; face < mesh.indices.size() / 3; ++face)
        {
            for (size_t corner = 0; corner < 3; ++corner)
            {
                const auto index = mesh.indices[face * 3 + corner];
                if (index >= mesh.vertices.size())
                {
                    error = "Vulkan skeletal child references an unknown vertex";
                    m_data->child_faces.clear();
                    for (auto* bone : m_data->bones)
                        bone->child_faces.clear();
                    return false;
                }
                const auto& vertex = mesh.vertices[index];
                for (size_t link = 0; link < std::size(vertex.weights); ++link)
                {
                    if (vertex.weights[link] == 0.f)
                        continue;
                    const u16 id = vertex.bones[link];
                    if (id >= m_data->bones.size() || vertex.weights[link] < 0.f || !std::isfinite(vertex.weights[link]))
                    {
                        error = "Vulkan skeletal child references an invalid bone or weight";
                        m_data->child_faces.clear();
                        for (auto* bone : m_data->bones)
                            bone->child_faces.clear();
                        return false;
                    }
                    // Faces arrive in order, even when several corners share a bone.
                    auto& faces = m_data->child_faces[id][child];
                    if (!faces.empty() && faces.back() == face)
                        continue;
                    faces.push_back(static_cast<u32>(face));
                    if (face <= UINT16_MAX)
                        m_data->bones[id]->child_faces[child].push_back(static_cast<u16>(face));
                }
            }
        }
    }
    m_data->meshes = std::move(meshes);
    error.clear();
    return true;
}

void VulkanKinematics::reset_instance_state()
{
    for (auto& instance : m_instances)
        instance.construct();
    m_offsets.clear();
    m_playback.reset();
    m_blends.clear();
    m_last_motion_frame = UINT32_MAX;
    m_last_bones_frame = UINT32_MAX;
    m_root = m_data->root;
    m_visible = low_bone_visibility_mask(m_instances.size());
    std::fill(m_extended_visibility.begin(), m_extended_visibility.end(), u8(1));
    m_update = nullptr;
    m_update_param = nullptr;
    // Pooled NPC/HUD instances must never call listeners owned by the
    // previous game object after respawn or returning to the menu.
    m_blend_destroy = nullptr;
    m_tracks_update = nullptr;
    m_dirty = true;
    CalculateBones(TRUE);
}

void VulkanKinematics::Bone_Calculate(CBoneData* bone, Fmatrix* parent)
{
    ScopeLock guard(&m_pose_lock);
    if (!bone || !parent)
        return;
    // Collision probes restore CBlend clocks and call Bone_Calculate directly.
    // Sample the restored pose before deriving ragdoll velocities.
    for (const auto& blend : m_blends)
        if (blend->blend_state() != CBlend::eFREE_SLOT)
            m_playback.sync_track(blend.get(), blend->timeCurrent, blend->blendAmount);
    calculate_subtree(bone, parent);
}

void VulkanKinematics::calculate_subtree(CBoneData* bone, Fmatrix* parent)
{
    auto& instance = LL_GetBoneInstance(bone->GetSelfID());
    if (LL_GetBoneVisible(bone->GetSelfID()))
    {
        if (instance.callback_overwrite())
        {
            if (instance.callback())
                instance.callback()(&instance);
        }
        else
        {
            MotionKey key;
            if (m_playback.sample(bone->GetSelfID(), key))
            {
                Fquaternion rotation;
                rotation.x = key.rotation[0];
                rotation.y = key.rotation[1];
                rotation.z = key.rotation[2];
                rotation.w = key.rotation[3];
                Fvector translation;
                translation.set(key.translation[0], key.translation[1], key.translation[2]);
                Fmatrix local;
                local.mk_xform(rotation, translation);
                instance.mTransform.mul_43(*parent, local);
            }
            else
                instance.mTransform.mul_43(*parent, bone->bind_transform);
            for (const auto& offset : m_offsets)
                if (offset.m_bone_id == bone->GetSelfID())
                {
                    const Fvector original = instance.mTransform.c;
                    instance.mTransform.mulB_43(offset.m_transform);
                    instance.mTransform.c.add(original, offset.m_transform.c);
                }
            if (instance.callback())
                instance.callback()(&instance);
        }
        instance.mRenderTransform.mul_43(instance.mTransform, bone->m2b_transform);
    }
    for (auto* child : bone->children)
        calculate_subtree(child, &instance.mTransform);
}

void VulkanKinematics::Bone_GetAnimPos(Fmatrix& pos, u16 id, u8, bool ignore_callbacks)
{
    ScopeLock guard(&m_pose_lock);
    R_ASSERT2(id < m_instances.size(), "invalid Vulkan animation bone ID");
    // IK asks for the unmodified animation goal while it is changing the
    // current bone transforms. Returning LL_GetTransform feeds the previous
    // foot correction back into the next step and can sink walking actors.
    UpdateTracks();
    const auto bone_pose = [&](const auto& self, u16 bone_id) -> Fmatrix
    {
        const auto* bone = m_data->bones[bone_id];
        const u16 parent_id = bone->GetParentID();
        const Fmatrix parent = parent_id == BI_NONE ? Fidentity : self(self, parent_id);
        CBoneInstance instance = m_instances[bone_id];
        if (!ignore_callbacks && instance.callback_overwrite())
        {
            if (instance.callback())
                instance.callback()(&instance);
        }
        else
        {
            MotionKey key;
            if (m_playback.sample(bone_id, key))
            {
                Fquaternion rotation;
                rotation.x = key.rotation[0];
                rotation.y = key.rotation[1];
                rotation.z = key.rotation[2];
                rotation.w = key.rotation[3];
                Fvector translation;
                translation.set(key.translation[0], key.translation[1], key.translation[2]);
                Fmatrix local;
                local.mk_xform(rotation, translation);
                instance.mTransform.mul_43(parent, local);
            }
            else
                instance.mTransform.mul_43(parent, bone->bind_transform);
            for (const auto& offset : m_offsets)
                if (offset.m_bone_id == bone_id)
                {
                    const Fvector original = instance.mTransform.c;
                    instance.mTransform.mulB_43(offset.m_transform);
                    instance.mTransform.c.add(original, offset.m_transform.c);
                }
            if (!ignore_callbacks && instance.callback())
                instance.callback()(&instance);
        }
        return instance.mTransform;
    };
    pos = bone_pose(bone_pose, id);
}

bool VulkanKinematics::export_collision_triangles(xr_vector<xr_vector<GpuParticleCollisionTriangle>>& result, xr_string& error)
{
    CalculateBones();
    xr_vector<xr_vector<GpuParticleCollisionTriangle>> exported(m_data->bones.size());
    xr_vector<float> pose(m_instances.size() * 16);
    for (size_t bone = 0; bone < m_instances.size(); ++bone)
        std::memcpy(pose.data() + bone * 16, &m_instances[bone].mRenderTransform, sizeof(Fmatrix));
    for (size_t child = 0; child < m_data->meshes.size(); ++child)
    {
        const auto& mesh = m_data->meshes[child];
        if (mesh.type != MT_SKELETON_GEOMDEF_PM && mesh.type != MT_SKELETON_GEOMDEF_ST)
            continue;
        xr_vector<LevelVertex> vertices;
        if (!skin_model_mesh(mesh, pose.data(), m_instances.size(), vertices, error))
            return false;
        for (size_t bone = 0; bone < m_data->bones.size(); ++bone)
        {
            if (!LL_GetBoneVisible(static_cast<u16>(bone)))
                continue;
            for (u32 face : m_data->child_faces[bone][child])
            {
                if (u64(face) * 3 + 2 >= mesh.indices.size())
                {
                    error = "invalid GPU particle dynamic collision face";
                    return false;
                }
                GpuParticleCollisionTriangle triangle{};
                float* points[]{ triangle.a, triangle.b, triangle.c };
                for (size_t corner = 0; corner < 3; ++corner)
                {
                    const auto index = mesh.indices[size_t(face) * 3 + corner];
                    if (index >= vertices.size())
                    {
                        error = "invalid GPU particle dynamic collision vertex";
                        return false;
                    }
                    std::copy_n(vertices[index].position, 3, points[corner]);
                }
                exported[bone].push_back(triangle);
            }
        }
    }
    result = std::move(exported);
    error.clear();
    return true;
}

xr_vector<Fmatrix> VulkanKinematics::capture_render_pose()
{
    ScopeLock guard(&m_pose_lock);
    CalculateBones();
    xr_vector<Fmatrix> pose;
    pose.reserve(m_instances.size());
    for (const auto& instance : m_instances)
        pose.push_back(instance.mRenderTransform);
    return pose;
}

namespace
{
// IK and picking only need positions on faces attached to the queried bone.
// All corner and influence indices were validated when attaching the mesh.
bool skin_face(const ModelGeometry& mesh, u32 face, const xr_vector<Fmatrix>& pose, Fvector (&triangle)[3])
{
    for (size_t corner = 0; corner < 3; ++corner)
    {
        const auto& vertex = mesh.vertices[mesh.indices[size_t(face) * 3 + corner]];
        const Fvector source{ vertex.position[0], vertex.position[1], vertex.position[2] };
        Fvector& position = triangle[corner];
        position.set(0.f, 0.f, 0.f);
        for (size_t link = 0; link < std::size(vertex.weights); ++link)
        {
            if (vertex.weights[link] == 0.f)
                continue;
            Fvector transformed;
            pose[vertex.bones[link]].transform_tiny(transformed, source);
            position.mad(transformed, vertex.weights[link]);
        }
        if (!std::isfinite(position.x) || !std::isfinite(position.y) || !std::isfinite(position.z))
            return false;
    }
    return true;
}
} // namespace

bool VulkanKinematics::PickBone(const Fmatrix& parent, pick_result& result, float range, const Fvector& start, const Fvector& direction, u16 id)
{
    R_ASSERT2(id < m_data->bones.size(), "invalid Vulkan pick bone ID");
    if (!LL_GetBoneVisible(id))
        return false;
    const auto pose = capture_render_pose();
    Fmatrix inverse;
    inverse.invert(parent);
    Fvector origin, ray;
    inverse.transform_tiny(origin, start);
    inverse.transform_dir(ray, direction);
    bool hit = false;
    for (size_t child = 0; child < m_data->meshes.size(); ++child)
    {
        const auto& mesh = m_data->meshes[child];
        for (u32 face : m_data->child_faces[id][child])
        {
            Fvector tri[3];
            if (!skin_face(mesh, face, pose, tri))
                continue;
            Fvector edge1, edge2, cross, from;
            edge1.sub(tri[1], tri[0]);
            edge2.sub(tri[2], tri[0]);
            cross.crossproduct(ray, edge2);
            const float determinant = edge1.dotproduct(cross);
            if (std::abs(determinant) < 0.000001f)
                continue;
            const float inv_det = 1.f / determinant;
            from.sub(origin, tri[0]);
            const float u = from.dotproduct(cross) * inv_det;
            if (u < 0.f || u > 1.f)
                continue;
            Fvector q;
            q.crossproduct(from, edge1);
            const float v = ray.dotproduct(q) * inv_det;
            if (v < 0.f || u + v > 1.f)
                continue;
            const float distance = edge2.dotproduct(q) * inv_det;
            if (distance < 0.f || distance >= range)
                continue;
            range = distance;
            result.dist = distance;
            for (size_t corner = 0; corner < 3; ++corner)
                parent.transform_tiny(result.tri[corner], tri[corner]);
            result.normal.mknormal(result.tri[0], result.tri[1], result.tri[2]);
            hit = true;
        }
    }
    return hit;
}

void VulkanKinematics::EnumBoneVertices(SEnumVerticesCallback& callback, u16 id)
{
    R_ASSERT2(id < m_data->bones.size(), "invalid Vulkan bone enumeration ID");
    const auto pose = capture_render_pose();
    for (size_t child = 0; child < m_data->meshes.size(); ++child)
    {
        for (u32 face : m_data->child_faces[id][child])
        {
            Fvector triangle[3];
            if (skin_face(m_data->meshes[child], face, pose, triangle))
                for (const auto& position : triangle)
                    callback(position);
        }
    }
}

CInifile* VulkanKinematics::LL_UserData()
{
    return m_data->user_data.get();
}

u16 VulkanKinematics::LL_BoneID(LPCSTR name)
{
    if (name)
        for (const auto& bone : m_data->names)
            if (xr_stricmp(bone.first.c_str(), name) == 0)
                return bone.second;
    return BI_NONE;
}

u16 VulkanKinematics::LL_BoneID(const shared_str& name)
{
    return LL_BoneID(name.c_str());
}

LPCSTR VulkanKinematics::LL_BoneName_dbg(u16 id)
{
    return LL_GetData(id).name.c_str();
}

IKinematics::accel* VulkanKinematics::LL_Bones()
{
    return &m_data->names;
}

CBoneInstance& VulkanKinematics::LL_GetBoneInstance(u16 id)
{
    R_ASSERT2(id < m_instances.size(), "invalid Vulkan bone instance ID");
    return m_instances[id];
}

CBoneData& VulkanKinematics::LL_GetData(u16 id)
{
    R_ASSERT2(id < m_data->bones.size(), "invalid Vulkan bone data ID");
    return *m_data->bones[id];
}

const IBoneData& VulkanKinematics::GetBoneData(u16 id) const
{
    R_ASSERT2(id < m_data->bones.size(), "invalid Vulkan bone data ID");
    return *m_data->bones[id];
}

u16 VulkanKinematics::LL_BoneCount() const
{
    return static_cast<u16>(m_instances.size());
}

u16 VulkanKinematics::LL_VisibleBoneCount()
{
    u16 count = 0;
    for (u64 bits = m_visible; bits; bits &= bits - 1)
        ++count;
    count += static_cast<u16>(std::count_if(m_extended_visibility.begin(), m_extended_visibility.end(),
        [](u8 visible)
        {
            return visible != 0;
        }));
    return count;
}

Fmatrix& VulkanKinematics::LL_GetTransform(u16 id)
{
    return LL_GetBoneInstance(id).mTransform;
}

const Fmatrix& VulkanKinematics::LL_GetTransform(u16 id) const
{
    R_ASSERT2(id < m_instances.size(), "invalid Vulkan bone transform ID");
    return m_instances[id].mTransform;
}

Fmatrix& VulkanKinematics::LL_GetTransform_R(u16 id)
{
    return LL_GetBoneInstance(id).mRenderTransform;
}

Fobb& VulkanKinematics::LL_GetBox(u16 id)
{
    return LL_GetData(id).obb;
}

const Fbox& VulkanKinematics::GetBox() const
{
    return m_owner->getVisData().box;
}

void VulkanKinematics::bind_transform(u16 id, const Fmatrix& parent, xr_vector<Fmatrix>& matrices)
{
    auto* bone = m_data->bones[id];
    matrices[id].mul_43(parent, bone->bind_transform);
    for (auto* child : bone->children)
        bind_transform(child->GetSelfID(), matrices[id], matrices);
}

void VulkanKinematics::LL_GetBindTransform(xr_vector<Fmatrix>& matrices)
{
    matrices.resize(m_instances.size());
    bind_transform(m_root, Fidentity, matrices);
}

int VulkanKinematics::LL_GetBoneGroups(xr_vector<xr_vector<u16>>& groups)
{
    groups.clear();
    groups.resize(m_data->meshes.size());
    for (size_t child = 0; child < groups.size(); ++child)
        for (u16 id = 0; id < m_data->bones.size(); ++id)
            if (!m_data->child_faces[id][child].empty())
                groups[child].push_back(id);
    return static_cast<int>(groups.size());
}

void VulkanKinematics::LL_SetBoneRoot(u16 id)
{
    R_ASSERT2(id < m_instances.size(), "invalid Vulkan skeleton root");
    m_root = id;
    m_dirty = true;
}

BOOL VulkanKinematics::LL_GetBoneVisible(u16 id)
{
    R_ASSERT2(id < m_instances.size(), "invalid Vulkan bone visibility ID");
    return id < 64 ? (m_visible & (u64(1) << id)) != 0 : m_extended_visibility[id - 64] != 0;
}

u64 VulkanKinematics::LL_GetBonesVisibleSignature()
{
    u64 signature = m_visible;
    for (size_t i = 0; i < m_extended_visibility.size(); ++i)
    {
        signature ^= (u64(i + 64) << 1) | (m_extended_visibility[i] ? 1u : 0u);
        signature *= 1099511628211ull;
    }
    return signature;
}

void VulkanKinematics::set_visible(u16 id, BOOL visible, BOOL recursive)
{
    if (id < 64)
    {
        const u64 flag = u64(1) << id;
        if (visible)
            m_visible |= flag;
        else
            m_visible &= ~flag;
    }
    else
        m_extended_visibility[id - 64] = visible ? 1 : 0;
    // A hidden bone skips Bone_Calculate, but skinning still reads its matrix.
    if (!visible)
    {
        auto& instance = m_instances[id];
        // Physics and child bones still need an invertible local transform.
        instance.mRenderTransform.scale(0.f, 0.f, 0.f);
    }
    if (recursive)
        for (auto* child : m_data->bones[id]->children)
            set_visible(child->GetSelfID(), visible, TRUE);
}

void VulkanKinematics::LL_SetBoneVisible(u16 id, BOOL visible, BOOL recursive)
{
    R_ASSERT2(id < m_instances.size(), "invalid Vulkan bone visibility ID");
    set_visible(id, visible, recursive);
    m_dirty = true;
}

void VulkanKinematics::LL_SetBonesVisible(u64 mask)
{
    // Partial legacy masks leave bones beyond bit 63 unchanged.
    const size_t count = mask == 0 || mask == ~u64(0) ? m_instances.size() : std::min<size_t>(m_instances.size(), 64);
    for (size_t id = 0; id < count; ++id)
        set_visible(static_cast<u16>(id), id < 64 ? (mask & (u64(1) << id)) != 0 : mask != 0, FALSE);
    m_dirty = true;
}

void VulkanKinematics::LL_AddTransformToBone(KinematicsABT::additional_bone_transform& transform)
{
    R_ASSERT2(transform.m_bone_id < m_instances.size(), "invalid Vulkan bone offset ID");
    m_offsets.push_back(transform);
    m_dirty = true;
}

void VulkanKinematics::LL_ClearAdditionalTransform(u16 id)
{
    m_offsets.erase(std::remove_if(m_offsets.begin(), m_offsets.end(),
                       [id](const auto& transform)
                       {
                           return id == BI_NONE || transform.m_bone_id == id;
                       }),
        m_offsets.end());
    m_dirty = true;
}

void VulkanKinematics::CalculateBones(BOOL force)
{
    ScopeLock guard(&m_pose_lock);
    if (m_playback.active_count())
        UpdateTracks();
    // Bone callbacks also animate doors and other rigid objects without a
    // playing motion. As in CKinematics, run them once each rendered frame.
    if (!m_dirty && !force && m_last_bones_frame == Device.dwFrame)
        return;
    Fmatrix identity = Fidentity;
    Bone_Calculate(m_data->bones[m_root], &identity);
    m_dirty = false;
    m_last_bones_frame = Device.dwFrame;
    Fbox box;
    box.invalidate();
    bool has_visible = false;
    for (size_t index = 0; index < m_instances.size(); ++index)
    {
        if (!LL_GetBoneVisible(static_cast<u16>(index)))
            continue;
        Fobb& obb = m_data->bones[index]->obb;
        Fmatrix local, transformed;
        obb.xform_get(local);
        transformed.mul_43(m_instances[index].mTransform, local);
        for (int sx : { -1, 1 })
            for (int sy : { -1, 1 })
                for (int sz : { -1, 1 })
                {
                    Fvector corner, point;
                    corner.set(sx * obb.m_halfsize.x, sy * obb.m_halfsize.y, sz * obb.m_halfsize.z);
                    transformed.transform_tiny(point, corner);
                    box.modify(point);
                }
        has_visible = true;
    }
    if (has_visible)
    {
        auto& visibility = m_owner->getVisData();
        visibility.box = box;
        box.getsphere(visibility.sphere.P, visibility.sphere.R);
    }
    if (m_update)
        m_update(this);
}

void VulkanKinematics::Callback(UpdateCallback callback, void* param)
{
    m_update = callback;
    m_update_param = param;
}
} // namespace xray::render::vulkan

#include "xrEngine/stdafx.h"
#include "VulkanKinematics.h"
#include "xrEngine/device.h"

#include <algorithm>
#include <cmath>

namespace xray::render::vulkan
{
bool VulkanKinematics::valid_motion(MotionID id) const
{
    return id.valid() &&
        id.slot < m_data->animation->motions.size() &&
        id.idx < m_data->animation->motions[id.slot].definitions.size() &&
        m_data->animation->motions[id.slot].definitions[id.idx].motion < m_data->animation->motions[id.slot].clips.size();
}

u16 VulkanKinematics::LL_MotionsSlotCount()
{
    return static_cast<u16>(m_data->animation->motions.size());
}

const shared_motions& VulkanKinematics::LL_MotionsSlot(u16 index)
{
    R_ASSERT2(index < m_data->animation->legacy_motions.size(), "invalid Vulkan motion slot");
    return m_data->animation->legacy_motions[index];
}

CMotionDef* VulkanKinematics::LL_GetMotionDef(MotionID id)
{
    if (!valid_motion(id) || id.slot >= m_data->animation->legacy_motions.size())
        return nullptr;
    return m_data->animation->legacy_motions[id.slot].motion_def(id.idx);
}

CMotion* VulkanKinematics::LL_GetMotion(MotionID id, u16 bone)
{
    if (!valid_motion(id) || bone >= LL_BoneCount() || id.slot >= m_data->animation->legacy_motions.size())
        return nullptr;
    MotionVec* tracks = m_data->animation->legacy_motions[id.slot].bone_motions(LL_GetData(bone).name);
    const auto* def = LL_GetMotionDef(id);
    return tracks && def && def->motion < tracks->size() ? &(*tracks)[def->motion] : nullptr;
}

CMotion* VulkanKinematics::LL_GetRootMotion(MotionID id)
{
    return LL_GetMotion(id, m_root);
}

MotionID VulkanKinematics::LL_MotionID(LPCSTR name)
{
    return m_data->animation->find(name, VulkanMotionSet::Kind::Any);
}

u16 VulkanKinematics::LL_PartID(LPCSTR name)
{
    if (name && !m_data->animation->motions.empty())
        for (size_t index = 0; index < m_data->animation->motions[0].partition_names.size(); ++index)
            if (xr_stricmp(m_data->animation->motions[0].partition_names[index].c_str(), name) == 0)
                return static_cast<u16>(index);
    return BI_NONE;
}

MotionID VulkanKinematics::ID_Cycle_Safe(LPCSTR name)
{
    return m_data->animation->find(name, VulkanMotionSet::Kind::Cycle);
}

MotionID VulkanKinematics::ID_Cycle(LPCSTR name)
{
    MotionID id = ID_Cycle_Safe(name);
    R_ASSERT2(id.valid(), "Vulkan skeleton has no requested cycle");
    return id;
}

MotionID VulkanKinematics::ID_Cycle(shared_str name)
{
    return ID_Cycle(name.c_str());
}

MotionID VulkanKinematics::ID_Cycle_Safe(shared_str name)
{
    return ID_Cycle_Safe(name.c_str());
}

MotionID VulkanKinematics::ID_FX_Safe(LPCSTR name)
{
    return m_data->animation->find(name, VulkanMotionSet::Kind::Effect);
}

MotionID VulkanKinematics::ID_FX(LPCSTR name)
{
    MotionID id = ID_FX_Safe(name);
    R_ASSERT2(id.valid(), "Vulkan skeleton has no requested FX");
    return id;
}

CBlend* VulkanKinematics::create_blend(u16 part, MotionID id, bool fx, bool mixing, float accrue, float falloff, float speed, float power, bool noloop,
    PlayCallback callback, LPVOID param, u8 channel)
{
    if (!valid_motion(id) || channel >= MAX_CHANNELS || !std::isfinite(power) || power < 0.f)
        return nullptr;
    const auto& definition = m_data->animation->motions[id.slot].definitions[id.idx];
    if (bool(definition.flags & esmFX) != fx)
        return nullptr;
    if (!fx && part != BI_NONE && part >= m_data->animation->motions[0].partitions.size())
        return nullptr;
    if (fx && part == BI_NONE)
        part = m_root;
    // The original renderer keeps a fixed pool and reuses eFREE_SLOT blends.
    // Growing this vector forever eventually returns null to the movement
    // controller, which dereferences its controlling cycle during creation.
    auto free = std::find_if(m_blends.begin(), m_blends.end(),
        [](const auto& blend)
        {
            return blend->blend_state() == CBlend::eFREE_SLOT;
        });
    if (free == m_blends.end() && m_blends.size() >= MAX_BLENDED_POOL)
    {
        // A new cycle must be able to replace an old one even if the pool
        // filled before this frame's track update retired fading cycles.
        // Notify the movement controller before recycling its CBlend slot.
        free = std::find_if(m_blends.begin(), m_blends.end(),
            [](const auto& old)
            {
                return old->blend_state() == CBlend::eFalloff && old->blendAmount <= EPS;
            });
        if (free == m_blends.end() && !fx)
            free = std::find_if(m_blends.begin(), m_blends.end(),
                [&](const auto& old)
                {
                    return old->blend_state() == CBlend::eFalloff && old->channel == channel && old->bone_or_part == part;
                });
        if (free != m_blends.end())
        {
            if (m_blend_destroy)
                m_blend_destroy->BlendDestroy(**free);
            (*free)->set_free_state();
        }
        else
        {
            Msg("! [renderer-vulkan] animation blend pool exhausted part=%u channel=%u motion=%u", part, channel, id.val);
            return nullptr;
        }
    }
    auto blend = free == m_blends.end() ? xr_make_unique<CBlend>() : nullptr;
    CBlend* result = free == m_blends.end() ? blend.get() : free->get();
    result->motionID = id;
    result->bone_or_part = part;
    result->channel = channel;
    result->blendAccrue = accrue;
    result->blendFalloff = falloff;
    result->blendPower = fx ? power : 1.f;
    result->speed = speed;
    result->timeCurrent = 0.f;
    result->timeTotal = get_animation_length(id);
    // Keep the first sample live before the first track update, as in IBlendSetup.
    result->blendAmount = mixing ? EPS_S : result->blendPower;
    result->playing = true;
    result->stop_at_end = !fx && noloop;
    result->stop_at_end_callback = true;
    result->fall_at_end = result->stop_at_end && channel > 1;
    result->Callback = callback;
    result->CallbackParam = param;
    result->dwFrame = UINT32_MAX;
    result->set_accrue_state();
    MotionPlayback::Handle handle{ id.slot, id.idx };
    if (!m_playback.play(handle, fx, mixing, 1.f, {}, accrue, falloff, speed, noloop, channel, part, result))
    {
        result->set_free_state();
        return nullptr;
    }
    m_playback.sync_track(result, result->timeCurrent, result->blendAmount);
    // A hit can start several directional cycles on the same additive channel.
    if (!fx && channel == 0)
        for (auto& old : m_blends)
            if (old->blend_state() != CBlend::eFREE_SLOT &&
                old->channel == channel &&
                old->bone_or_part == part &&
                old.get() != result &&
                valid_motion(old->motionID) &&
                !(m_data->animation->motions[old->motionID.slot].definitions[old->motionID.idx].flags & esmFX))
            {
                if (!mixing || falloff <= 0.f)
                {
                    if (m_blend_destroy)
                        m_blend_destroy->BlendDestroy(*old);
                    m_playback.remove_track(old.get());
                    old->set_free_state();
                }
                else
                {
                    old->blendFalloff = falloff;
                    old->stop_at_end_callback = false;
                    old->set_falloff_state();
                }
            }
    if (blend)
        m_blends.push_back(std::move(blend));
    else
    {
        // Newest cycles must come first when the 16 root-motion key slots are
        // filled. Moving the owning pointer keeps CBlend* identities stable.
        auto reused = std::move(*free);
        m_blends.erase(free);
        m_blends.push_back(std::move(reused));
    }
    m_dirty = true;
    return result;
}

CBlend* VulkanKinematics::LL_PlayCycle(u16 part, MotionID id, BOOL mixing, float accrue, float falloff, float speed, BOOL noloop, PlayCallback callback,
    LPVOID param, u8 channel)
{
    if (!valid_motion(id))
        return nullptr;
    if (part == BI_NONE)
    {
        CBlend* result = nullptr;
        for (u16 index = 0; index < m_data->animation->motions[0].partitions.size(); ++index)
            if (CBlend* cycle = LL_PlayCycle(index, id, mixing, accrue, falloff, speed, noloop, callback, param, channel))
                result = cycle;
        return result;
    }
    return create_blend(part, id, false, mixing, accrue, falloff, speed, 1.f, noloop, callback, param, channel);
}

CBlend* VulkanKinematics::LL_PlayCycle(u16 part, MotionID id, BOOL mixing, PlayCallback callback, LPVOID param, u8 channel)
{
    if (!valid_motion(id))
        return nullptr;
    const auto* def = LL_GetMotionDef(id);
    if (!def)
        return nullptr;
    return LL_PlayCycle(part, id, mixing, def->Accrue(), def->Falloff(), def->Speed(), (def->flags & esmStopAtEnd) != 0, callback, param, channel);
}

CBlend* VulkanKinematics::PlayCycle(LPCSTR name, BOOL mixing, PlayCallback callback, LPVOID param, u8 channel)
{
    return PlayCycle(ID_Cycle_Safe(name), mixing, callback, param, channel);
}

CBlend* VulkanKinematics::PlayCycle(MotionID id, BOOL mixing, PlayCallback callback, LPVOID param, u8 channel)
{
    if (!valid_motion(id))
        return nullptr;
    return LL_PlayCycle(m_data->animation->motions[id.slot].definitions[id.idx].bone_or_part, id, mixing, callback, param, channel);
}

CBlend* VulkanKinematics::PlayCycle(u16 part, MotionID id, BOOL mixing, PlayCallback callback, LPVOID param, u8 channel)
{
    return LL_PlayCycle(part, id, mixing, callback, param, channel);
}

CBlend* VulkanKinematics::PlayFX(MotionID id, float power)
{
    if (!valid_motion(id))
        return nullptr;
    const auto* def = LL_GetMotionDef(id);
    if (!def)
        return nullptr;
    return create_blend(def->bone_or_part, id, true, true, def->Accrue(), def->Falloff(), def->Speed(), def->Power() * power, false, nullptr, nullptr, 0);
}

CBlend* VulkanKinematics::PlayFX(LPCSTR name, float power)
{
    return PlayFX(ID_FX_Safe(name), power);
}

CBlend* VulkanKinematics::PlayFX_Safe(cpcstr name, float power)
{
    return PlayFX(ID_FX_Safe(name), power);
}

void VulkanKinematics::LL_CloseCycle(u16 part, u8 mask)
{
    if (part == BI_NONE || part >= MAX_PARTS)
        return;

    m_playback.stop_cycles(part, mask);
    for (auto& blend : m_blends)
    {
        if (blend->blend_state() == CBlend::eFREE_SLOT || blend->bone_or_part != part || blend->channel >= MAX_CHANNELS || !(mask & (1u << blend->channel)))
            continue;
        const auto& slot = m_data->animation->motions[blend->motionID.slot];
        if (slot.definitions[blend->motionID.idx].flags & esmFX)
            continue;

        if (m_blend_destroy)
            m_blend_destroy->BlendDestroy(*blend);
        m_playback.remove_track(blend.get());
        blend->set_free_state();
    }
    m_dirty = true;
}

void VulkanKinematics::LL_SetChannelFactor(u16 channel, float factor)
{
    if (channel < MAX_CHANNELS && std::isfinite(factor))
    {
        m_channel_factors[channel] = std::clamp(factor, 0.f, 1.f);
        m_playback.set_channel_factor(static_cast<u8>(channel), factor);
        m_dirty = true;
    }
}

void VulkanKinematics::LL_UpdateTracks(float dt, bool force, bool leave_blends)
{
    ScopeLock guard(&m_pose_lock);
    xr_vector<std::pair<CBlend*, PlayCallback>> completed_cycles;
    for (auto& blend : m_blends)
    {
        if (blend->blend_state() == CBlend::eFREE_SLOT)
            continue;
        const bool fx = (m_data->animation->motions[blend->motionID.slot].definitions[blend->motionID.idx].flags & esmFX) != 0;
        if (!fx)
        {
            // Game scripts can pause, reverse or seek this CBlend. Use the
            // same cursor and completion rules for both gameplay and the pose.
            if (force || blend->dwFrame != Device.dwFrame)
            {
                blend->dwFrame = Device.dwFrame;
                const bool callback_pending = blend->stop_at_end_callback;
                blend->update(dt, nullptr);
                if (callback_pending && !blend->stop_at_end_callback && blend->Callback)
                    completed_cycles.emplace_back(blend.get(), blend->Callback);
            }
            m_playback.sync_track(blend.get(), blend->timeCurrent, blend->blendAmount);
            continue;
        }
        // A hit is a pulse, not a held cycle. Physics can rewind the same
        // CBlend while probing a death pose, so keep a single playback cursor.
        blend->update_time(dt);
        const float step = dt * blend->speed * blend->blendPower;
        if (blend->blend_state() == CBlend::eFalloff)
            blend->blendAmount = std::max(0.f, blend->blendAmount - step * blend->blendFalloff);
        else
        {
            blend->blendAmount += step * blend->blendAccrue;
            if (blend->blendAmount >= blend->blendPower)
            {
                blend->blendAmount = blend->blendPower;
                blend->set_falloff_state();
            }
        }
        m_playback.sync_track(blend.get(), blend->timeCurrent, blend->blendAmount);
    }
    // Completion callbacks inspect CBlend's clock (doors distinguish the
    // beginning from the end). Publish the new time before dispatch, and
    // keep completed blends alive until their callbacks have returned.
    m_playback.advance(dt);
    for (const auto& [blend, callback] : completed_cycles)
        if (blend->blend_state() != CBlend::eFREE_SLOT && blend->Callback == callback && !blend->stop_at_end_callback)
            callback(blend);
    for (auto& blend : m_blends)
    {
        if (blend->blend_state() == CBlend::eFREE_SLOT)
            continue;
        if (!leave_blends && blend->blendAmount <= 0.f && blend->blend_state() == CBlend::eFalloff)
        {
            if (m_blend_destroy)
                m_blend_destroy->BlendDestroy(*blend);
            m_playback.remove_track(blend.get());
            blend->set_free_state();
        }
    }
    m_dirty = true;
}

void VulkanKinematics::UpdateTracks()
{
    ScopeLock guard(&m_pose_lock);
    if (m_last_motion_frame == Device.dwFrame)
        return;
    m_last_motion_frame = Device.dwFrame;
    // Interactive motions drive LL_UpdateTracks themselves, including when
    // stepping a death animation against physics.
    if (m_tracks_update)
    {
        (*m_tracks_update)(Device.fTimeDelta, *this);
        return;
    }
    LL_UpdateTracks(Device.fTimeDelta, false, false);
}

u32 VulkanKinematics::LL_PartBlendsCount(u32 part)
{
    u32 count = 0;
    for (const auto& blend : m_blends)
        if (blend->blend_state() != CBlend::eFREE_SLOT &&
            blend->bone_or_part == part &&
            !(m_data->animation->motions[blend->motionID.slot].definitions[blend->motionID.idx].flags & esmFX))
            ++count;
    return count;
}

CBlend* VulkanKinematics::LL_PartBlend(u32 part, u32 index)
{
    for (const auto& blend : m_blends)
        if (blend->blend_state() != CBlend::eFREE_SLOT &&
            blend->bone_or_part == part &&
            !(m_data->animation->motions[blend->motionID.slot].definitions[blend->motionID.idx].flags & esmFX))
        {
            if (!index--)
                return blend.get();
        }
    return nullptr;
}

void VulkanKinematics::LL_IterateBlends(IterateBlendsCallback& callback)
{
    for (const auto& blend : m_blends)
        if (blend->blend_state() != CBlend::eFREE_SLOT)
            callback(*blend);
}

void VulkanKinematics::LL_BuldBoneMatrixDequatize(const CBoneData* bone, u8 mask, SKeyTable& keys)
{
    if (!bone || !(mask & 1))
        return;
    // The animation movement controller locates its control blend by pointer
    // in this table. A key sampled from the aggregate playback has no blend
    // identity and makes the controller fall back to the current bone pose,
    // which can move an actor between animation and world coordinates.
    const u16 id = bone->GetSelfID();
    // SKeyTable has only 16 entries per channel while the Vulkan playback
    // pool can hold many more. The movement controller's controlling cycle is
    // normally the most recently started one; keep those first so its key is
    // still available when older falloff blends fill the pool.
    for (auto it = m_blends.rbegin(); it != m_blends.rend(); ++it)
    {
        const auto& blend = *it;
        if (blend->blend_state() == CBlend::eFREE_SLOT || blend->channel != 0 || !valid_motion(blend->motionID) ||
            keys.chanel_blend_conts[0] >= static_cast<int>(MAX_BLENDED))
            continue;
        const auto& slot = m_data->animation->motions[blend->motionID.slot];
        const auto& definition = slot.definitions[blend->motionID.idx];
        if (definition.flags & esmFX)
        {
            if (blend->bone_or_part != id)
                continue;
        }
        else if (blend->bone_or_part != BI_NONE)
        {
            if (blend->bone_or_part >= slot.partitions.size())
                continue;
            const auto& part = slot.partitions[blend->bone_or_part];
            if (std::find(part.begin(), part.end(), id) == part.end())
                continue;
        }
        MotionKey sampled;
        if (!sample_motion_key(slot.clips[definition.motion], id, blend->timeCurrent, sampled))
            continue;
        const int index = keys.chanel_blend_conts[0]++;
        CKey& out = keys.keys[0][index];
        out.Q.x = sampled.rotation[0];
        out.Q.y = sampled.rotation[1];
        out.Q.z = sampled.rotation[2];
        out.Q.w = sampled.rotation[3];
        out.T.set(sampled.translation[0], sampled.translation[1], sampled.translation[2]);
        keys.blends[0][index] = blend.get();
    }
    if (keys.chanel_blend_conts[0])
        return;
    MotionKey key;
    if (!m_playback.sample(id, key))
        return;
    CKey& out = keys.keys[0][0];
    out.Q.x = key.rotation[0];
    out.Q.y = key.rotation[1];
    out.Q.z = key.rotation[2];
    out.Q.w = key.rotation[3];
    out.T.set(key.translation[0], key.translation[1], key.translation[2]);
    keys.chanel_blend_conts[0] = 1;
    keys.blends[0][0] = nullptr;
}

void VulkanKinematics::LL_BoneMatrixBuild(CBoneInstance& instance, const Fmatrix* parent, const SKeyTable& keys)
{
    R_ASSERT2(parent, "Vulkan bone matrix requires a parent");
    if (!keys.chanel_blend_conts[0])
    {
        instance.mTransform = *parent;
        return;
    }
    Fmatrix local;
    // Interactive death motions can edit a key other than the newest one.
    CKey pose = keys.keys[0][0];
    float weight = keys.blends[0][0] ? keys.blends[0][0]->blendAmount : 1.f;
    for (int i = 1; i < keys.chanel_blend_conts[0]; ++i)
    {
        const float amount = keys.blends[0][i]->blendAmount;
        if (amount <= 0.f)
            continue;
        weight += amount;
        const float t = amount / weight;
        const CKey previous = pose;
        pose.Q.slerp(previous.Q, keys.keys[0][i].Q, t);
        pose.T.lerp(previous.T, keys.keys[0][i].T, t);
    }
    local.mk_xform(pose.Q, pose.T);
    instance.mTransform.mul_43(*parent, local);
}

float VulkanKinematics::get_animation_length(MotionID id)
{
    if (!valid_motion(id))
        return 0.f;
    const auto& slot = m_data->animation->motions[id.slot];
    return slot.clips[slot.definitions[id.idx].motion].frames / SAMPLE_FPS;
}

#ifdef DEBUG
std::pair<LPCSTR, LPCSTR> VulkanKinematics::LL_MotionDefName_dbg(MotionID id)
{
    if (!valid_motion(id))
        return { nullptr, nullptr };
    return { m_data->animation->motions[id.slot].definitions[id.idx].name.c_str(), m_data->animation->motions[id.slot].source.c_str() };
}

void VulkanKinematics::LL_DumpBlends_dbg()
{
    Msg("* Vulkan skeleton: %zu active blend slots", m_blends.size());
}
#endif
} // namespace xray::render::vulkan
