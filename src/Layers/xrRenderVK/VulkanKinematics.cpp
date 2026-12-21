#include "xrEngine/stdafx.h"
#include "xrCommon/xr_string.h"
#include "xrCore/FMesh.hpp"
#include "xrCore/Animation/Motion.hpp"
#include "Layers/xrRender/KinematicAnimatedDefs.h"
#include "VulkanKinematics.h"
#include "xrCore/FS.h"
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
#include <functional>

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
    if (!GEnv.DU || root_ == BI_NONE || root_ >= data_->bones.size())
        return;
    CalculateBones();

    CBoneData::BoneDebug lines;
    data_->bones[root_]->DebugQuery(lines);
    const Fvector origin{ 0.f, 0.f, 0.f };
    for (size_t i = 0; i + 1 < lines.size(); i += 2)
    {
        if (lines[i] < 0 || lines[i + 1] < 0 || static_cast<size_t>(lines[i]) >= instances_.size() || static_cast<size_t>(lines[i + 1]) >= instances_.size())
            continue;
        Fvector start, end, local;
        instances_[lines[i]].mTransform.transform_tiny(local, origin);
        world.transform_tiny(start, local);
        instances_[lines[i + 1]].mTransform.transform_tiny(local, origin);
        world.transform_tiny(end, local);
        GEnv.DU->DrawLine(start, end, color_xrgb(0, 255, 0));
    }
    for (size_t i = 0; i < data_->bones.size(); ++i)
    {
        if (!LL_GetBoneVisible(static_cast<u16>(i)))
            continue;
        Fmatrix bone_world;
        bone_world.mul_43(world, instances_[i].mTransform);
        GEnv.DU->DrawOBB(bone_world, data_->bones[i]->obb, color_xrgb(0, 0, 255), color_xrgb(0, 0, 255));
    }
}
#endif

xr_shared_ptr<VulkanMotionSet> VulkanKinematics::motion_set() const
{
    return data_->animation;
}

void VulkanKinematics::initialize_partitions()
{
    partitions_ = CPartition{};
    if (data_->animation->motions.empty())
        return;
    const auto& first = data_->animation->motions.front();
    for (size_t part = 0; part < first.partitions.size(); ++part)
    {
        partitions_[static_cast<u16>(part)].Name = first.partition_names[part].c_str();
        for (u16 bone : first.partitions[part])
            partitions_[static_cast<u16>(part)].bones.push_back(bone);
    }
}

void VulkanKinematics::set_motions(xr_vector<MotionSlot> motions)
{
    data_->animation->motions = std::move(motions);
    playback_.reset();
    data_->animation->legacy_motions.clear();
    data_->animation->motion_container.reset();
    initialize_partitions();
    if (data_->animation->motions.empty())
        return;
    data_->animation->motion_container = xr_make_unique<VulkanMotionSet::MotionContainer>();
    for (size_t index = 0; index < data_->animation->motions.size(); ++index)
    {
        auto& slot = data_->animation->motions[index];
        if (slot.raw.empty())
        {
            data_->animation->legacy_motions.emplace_back();
            continue;
        }
        IReader reader(const_cast<u8*>(slot.raw.data()), slot.raw.size());
        shared_motions legacy;
        const bool loaded = legacy.create(*data_->animation->motion_container, slot.source.c_str(), &reader, &data_->bones);
        R_ASSERT2(loaded, "validated Vulkan motion source failed legacy interface loading");
        data_->animation->legacy_motions.push_back(std::move(legacy));
        // motions_value::load copies track keys into its own storage. Keeping
        // the source OMF as well as both decoded representations multiplied
        // memory usage by every model referencing the same animation set.
        xr_vector<u8>().swap(slot.raw);
    }
}

const xr_vector<MotionSlot>& VulkanKinematics::motions() const
{
    return data_->animation->motions;
}

bool VulkanKinematics::play_motion(const xr_string& name, bool fx, bool mixing, float power, MotionPlayback::Finished finished)
{
    MotionPlayback::Handle id;
    if (!playback_.find(name, fx, id) || !playback_.play(id, fx, mixing, power, std::move(finished)))
        return false;
    dirty_ = true;
    return true;
}

void VulkanKinematics::advance_motions(float seconds)
{
    if (!playback_.active_count())
        return;
    playback_.advance(seconds);
    dirty_ = true;
}

void VulkanKinematics::stop_motions(u16 part)
{
    playback_.stop_cycles(part);
    dirty_ = true;
}

VulkanKinematics::VulkanKinematics(xr_shared_ptr<Data> data, IRenderVisual* owner)
    : data_(std::move(data)), owner_(owner), instances_(data_->bones.size()),
      playback_(xr_shared_ptr<const xr_vector<MotionSlot>>(data_, &data_->animation->motions),
          [&]
          {
              xr_vector<u16> parents;
              parents.reserve(data_->bones.size());
              for (const auto* bone : data_->bones)
                  parents.push_back(bone->GetParentID());
              return parents;
          }()),
      visible_(low_bone_visibility_mask(data_->bones.size())), extended_visibility_(data_->bones.size() > 64 ? data_->bones.size() - 64 : 0, 1)
{
    for (auto& instance : instances_)
        instance.construct();
    initialize_partitions();
}

VulkanKinematics::VulkanKinematics(const VulkanKinematics& source, IRenderVisual* owner)
    : data_(source.data_), owner_(owner), instances_(source.instances_), offsets_(source.offsets_), playback_(source.playback_),
      partitions_(source.partitions_), root_(source.root_), visible_(source.visible_), extended_visibility_(source.extended_visibility_), dirty_(source.dirty_)
{
    // Callbacks commonly carry a pointer into the old model instance. Copies
    // start without it and may install their own callback after creation.
    for (auto& instance : instances_)
        instance.reset_callback();
    playback_.clear_callbacks();
    for (const auto& old : source.blends_)
        if (old->blend_state() != CBlend::eFREE_SLOT)
        {
            auto blend = xr_make_unique<CBlend>(*old);
            blend->Callback = nullptr;
            blend->CallbackParam = nullptr;
            playback_.rebind_track(old.get(), blend.get());
            blends_.push_back(std::move(blend));
        }
}

xr_unique_ptr<VulkanKinematics> VulkanKinematics::create(const SkeletonBones& source, IRenderVisual* owner, xr_string& error,
    xr_shared_ptr<VulkanMotionSet> animation)
{
    if (!owner || source.bones.empty() || source.bones.size() > MaxVulkanSkeletonBones || source.root >= source.bones.size())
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
    result->root_ = source.root;
    result->CalculateBones(TRUE);
    error.clear();
    return result;
}

bool VulkanKinematics::attach_geometry(const ModelGeometry& geometry, xr_string& error)
{
    if (!data_->meshes.empty() || (geometry.type != MT_SKELETON_ANIM && geometry.type != MT_SKELETON_RIGID))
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
    data_->child_faces.resize(data_->bones.size());
    for (size_t bone = 0; bone < data_->bones.size(); ++bone)
    {
        data_->child_faces[bone].resize(meshes.size());
        data_->bones[bone]->child_faces.resize(meshes.size());
    }
    for (size_t child = 0; child < meshes.size(); ++child)
    {
        const auto& mesh = meshes[child];
        if (mesh.type != MT_SKELETON_GEOMDEF_PM && mesh.type != MT_SKELETON_GEOMDEF_ST)
            continue;
        for (size_t face = 0; face < mesh.indices.size() / 3; ++face)
        {
            u16 face_bones[12]{};
            size_t face_bone_count = 0;
            for (size_t corner = 0; corner < 3; ++corner)
            {
                if (mesh.indices[face * 3 + corner] >= mesh.vertices.size())
                {
                    error = "Vulkan skeletal child references an unknown vertex";
                    data_->child_faces.clear();
                    for (auto* bone : data_->bones)
                        bone->child_faces.clear();
                    return false;
                }
                const auto& vertex = mesh.vertices[mesh.indices[face * 3 + corner]];
                for (size_t link = 0; link < 4; ++link)
                    if (vertex.weights[link] > 0.f)
                    {
                        if (vertex.bones[link] >= data_->bones.size())
                        {
                            error = "Vulkan skeletal child references an unknown bone";
                            data_->child_faces.clear();
                            for (auto* bone : data_->bones)
                                bone->child_faces.clear();
                            return false;
                        }
                        const u16 bone_id = vertex.bones[link];
                        if (std::find(face_bones, face_bones + face_bone_count, bone_id) == face_bones + face_bone_count)
                            face_bones[face_bone_count++] = bone_id;
                    }
            }
            for (size_t i = 0; i < face_bone_count; ++i)
            {
                const size_t bone = face_bones[i];
                data_->child_faces[bone][child].push_back(static_cast<u32>(face));
                if (face <= UINT16_MAX)
                    data_->bones[bone]->child_faces[child].push_back(static_cast<u16>(face));
            }
        }
    }
    data_->meshes = std::move(meshes);
    error.clear();
    return true;
}

void VulkanKinematics::reset_instance_state()
{
    for (auto& instance : instances_)
        instance.construct();
    offsets_.clear();
    playback_.reset();
    blends_.clear();
    last_motion_frame_ = UINT32_MAX;
    last_bones_frame_ = UINT32_MAX;
    root_ = data_->root;
    visible_ = low_bone_visibility_mask(instances_.size());
    std::fill(extended_visibility_.begin(), extended_visibility_.end(), u8(1));
    update_ = nullptr;
    update_param_ = nullptr;
    // Pooled NPC/HUD instances must never call listeners owned by the
    // previous game object after respawn or returning to the menu.
    blend_destroy_ = nullptr;
    tracks_update_ = nullptr;
    dirty_ = true;
    CalculateBones(TRUE);
}

void VulkanKinematics::Bone_Calculate(CBoneData* bone, Fmatrix* parent)
{
    if (!bone || !parent)
        return;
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
            if (playback_.sample(bone->GetSelfID(), key))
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
            for (const auto& offset : offsets_)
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
        Bone_Calculate(child, &instance.mTransform);
}

void VulkanKinematics::Bone_GetAnimPos(Fmatrix& pos, u16 id, u8, bool ignore_callbacks)
{
    R_ASSERT2(id < instances_.size(), "invalid Vulkan animation bone ID");
    // IK asks for the unmodified animation goal while it is changing the
    // current bone transforms. Returning LL_GetTransform feeds the previous
    // foot correction back into the next step and can sink walking actors.
    UpdateTracks();
    std::function<Fmatrix(u16)> bone_pose = [&](u16 bone_id) -> Fmatrix
    {
        const auto* bone = data_->bones[bone_id];
        const u16 parent_id = bone->GetParentID();
        const Fmatrix parent = parent_id == BI_NONE ? Fidentity : bone_pose(parent_id);
        CBoneInstance instance = instances_[bone_id];
        if (!ignore_callbacks && instance.callback_overwrite())
        {
            if (instance.callback())
                instance.callback()(&instance);
        }
        else
        {
            MotionKey key;
            if (playback_.sample(bone_id, key))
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
            for (const auto& offset : offsets_)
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
    pos = bone_pose(id);
}

bool VulkanKinematics::export_collision_triangles(xr_vector<xr_vector<GpuParticleCollisionTriangle>>& result, xr_string& error)
{
    CalculateBones();
    xr_vector<xr_vector<GpuParticleCollisionTriangle>> exported(data_->bones.size());
    xr_vector<float> pose(instances_.size() * 16);
    for (size_t bone = 0; bone < instances_.size(); ++bone)
        std::memcpy(pose.data() + bone * 16, &instances_[bone].mRenderTransform, sizeof(Fmatrix));
    for (size_t child = 0; child < data_->meshes.size(); ++child)
    {
        const auto& mesh = data_->meshes[child];
        if (mesh.type != MT_SKELETON_GEOMDEF_PM && mesh.type != MT_SKELETON_GEOMDEF_ST)
            continue;
        xr_vector<LevelVertex> vertices;
        if (!skin_model_mesh(mesh, pose.data(), instances_.size(), vertices, error))
            return false;
        for (size_t bone = 0; bone < data_->bones.size(); ++bone)
        {
            if (!LL_GetBoneVisible(static_cast<u16>(bone)))
                continue;
            for (u32 face : data_->child_faces[bone][child])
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

bool VulkanKinematics::PickBone(const Fmatrix& parent, pick_result& result, float range, const Fvector& start, const Fvector& direction, u16 id)
{
    R_ASSERT2(id < data_->bones.size(), "invalid Vulkan pick bone ID");
    if (!LL_GetBoneVisible(id))
        return false;
    CalculateBones();
    Fmatrix inverse;
    inverse.invert(parent);
    Fvector origin, ray;
    inverse.transform_tiny(origin, start);
    inverse.transform_dir(ray, direction);
    bool hit = false;
    for (size_t child = 0; child < data_->meshes.size(); ++child)
    {
        const auto& mesh = data_->meshes[child];
        if (mesh.type != MT_SKELETON_GEOMDEF_PM && mesh.type != MT_SKELETON_GEOMDEF_ST)
            continue;
        xr_vector<float> pose(instances_.size() * 16);
        for (size_t bone = 0; bone < instances_.size(); ++bone)
            std::memcpy(pose.data() + bone * 16, &instances_[bone].mRenderTransform, sizeof(Fmatrix));
        xr_vector<LevelVertex> vertices;
        xr_string error;
        if (!skin_model_mesh(mesh, pose.data(), instances_.size(), vertices, error))
            continue;
        for (u32 face : data_->child_faces[id][child])
        {
            Fvector tri[3];
            for (size_t corner = 0; corner < 3; ++corner)
            {
                const auto& vertex = vertices[mesh.indices[size_t(face) * 3 + corner]];
                tri[corner].set(vertex.position[0], vertex.position[1], vertex.position[2]);
            }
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
    R_ASSERT2(id < data_->bones.size(), "invalid Vulkan bone enumeration ID");
    CalculateBones();
    xr_vector<float> pose(instances_.size() * 16);
    for (size_t bone = 0; bone < instances_.size(); ++bone)
        std::memcpy(pose.data() + bone * 16, &instances_[bone].mRenderTransform, sizeof(Fmatrix));
    for (size_t child = 0; child < data_->meshes.size(); ++child)
    {
        const auto& mesh = data_->meshes[child];
        if (mesh.type != MT_SKELETON_GEOMDEF_PM && mesh.type != MT_SKELETON_GEOMDEF_ST)
            continue;
        xr_vector<LevelVertex> vertices;
        xr_string error;
        if (!skin_model_mesh(mesh, pose.data(), instances_.size(), vertices, error))
            continue;
        for (u32 face : data_->child_faces[id][child])
            for (size_t corner = 0; corner < 3; ++corner)
            {
                const auto& vertex = vertices[mesh.indices[size_t(face) * 3 + corner]];
                Fvector position;
                position.set(vertex.position[0], vertex.position[1], vertex.position[2]);
                callback(position);
            }
    }
}

CInifile* VulkanKinematics::LL_UserData()
{
    return data_->user_data.get();
}

u16 VulkanKinematics::LL_BoneID(LPCSTR name)
{
    if (name)
        for (const auto& bone : data_->names)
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
    return &data_->names;
}

CBoneInstance& VulkanKinematics::LL_GetBoneInstance(u16 id)
{
    R_ASSERT2(id < instances_.size(), "invalid Vulkan bone instance ID");
    return instances_[id];
}

CBoneData& VulkanKinematics::LL_GetData(u16 id)
{
    R_ASSERT2(id < data_->bones.size(), "invalid Vulkan bone data ID");
    return *data_->bones[id];
}

const IBoneData& VulkanKinematics::GetBoneData(u16 id) const
{
    R_ASSERT2(id < data_->bones.size(), "invalid Vulkan bone data ID");
    return *data_->bones[id];
}

u16 VulkanKinematics::LL_BoneCount() const
{
    return static_cast<u16>(instances_.size());
}

u16 VulkanKinematics::LL_VisibleBoneCount()
{
    u16 count = 0;
    for (u64 bits = visible_; bits; bits &= bits - 1)
        ++count;
    count += static_cast<u16>(std::count_if(extended_visibility_.begin(), extended_visibility_.end(),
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
    R_ASSERT2(id < instances_.size(), "invalid Vulkan bone transform ID");
    return instances_[id].mTransform;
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
    return owner_->getVisData().box;
}

void VulkanKinematics::bind_transform(u16 id, const Fmatrix& parent, xr_vector<Fmatrix>& matrices)
{
    auto* bone = data_->bones[id];
    matrices[id].mul_43(parent, bone->bind_transform);
    for (auto* child : bone->children)
        bind_transform(child->GetSelfID(), matrices[id], matrices);
}

void VulkanKinematics::LL_GetBindTransform(xr_vector<Fmatrix>& matrices)
{
    matrices.resize(instances_.size());
    bind_transform(root_, Fidentity, matrices);
}

int VulkanKinematics::LL_GetBoneGroups(xr_vector<xr_vector<u16>>& groups)
{
    groups.clear();
    groups.resize(data_->meshes.size());
    for (size_t child = 0; child < groups.size(); ++child)
        for (u16 id = 0; id < data_->bones.size(); ++id)
            if (!data_->child_faces[id][child].empty())
                groups[child].push_back(id);
    return static_cast<int>(groups.size());
}

void VulkanKinematics::LL_SetBoneRoot(u16 id)
{
    R_ASSERT2(id < instances_.size(), "invalid Vulkan skeleton root");
    root_ = id;
    dirty_ = true;
}

BOOL VulkanKinematics::LL_GetBoneVisible(u16 id)
{
    R_ASSERT2(id < instances_.size(), "invalid Vulkan bone visibility ID");
    return id < 64 ? (visible_ & (u64(1) << id)) != 0 : extended_visibility_[id - 64] != 0;
}

u64 VulkanKinematics::LL_GetBonesVisibleSignature()
{
    u64 signature = visible_;
    for (size_t i = 0; i < extended_visibility_.size(); ++i)
    {
        signature ^= (u64(i + 64) << 1) | (extended_visibility_[i] ? 1u : 0u);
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
            visible_ |= flag;
        else
            visible_ &= ~flag;
    }
    else
        extended_visibility_[id - 64] = visible ? 1 : 0;
    if (recursive)
        for (auto* child : data_->bones[id]->children)
            set_visible(child->GetSelfID(), visible, TRUE);
}

void VulkanKinematics::LL_SetBoneVisible(u16 id, BOOL visible, BOOL recursive)
{
    R_ASSERT2(id < instances_.size(), "invalid Vulkan bone visibility ID");
    set_visible(id, visible, recursive);
    dirty_ = true;
}

void VulkanKinematics::LL_SetBonesVisible(u64 mask)
{
    visible_ = mask & low_bone_visibility_mask(std::min<size_t>(instances_.size(), 64));
    // The legacy bulk API carries only 64 bits. Preserve upper-bone visibility
    // for partial masks, while all-ones and zero retain their usual reset uses.
    if (mask == ~u64(0))
        std::fill(extended_visibility_.begin(), extended_visibility_.end(), u8(1));
    else if (!mask)
        std::fill(extended_visibility_.begin(), extended_visibility_.end(), u8(0));
    dirty_ = true;
}

void VulkanKinematics::LL_AddTransformToBone(KinematicsABT::additional_bone_transform& transform)
{
    R_ASSERT2(transform.m_bone_id < instances_.size(), "invalid Vulkan bone offset ID");
    offsets_.push_back(transform);
    dirty_ = true;
}

void VulkanKinematics::LL_ClearAdditionalTransform(u16 id)
{
    offsets_.erase(std::remove_if(offsets_.begin(), offsets_.end(),
                       [id](const auto& transform)
                       {
                           return id == BI_NONE || transform.m_bone_id == id;
                       }),
        offsets_.end());
    dirty_ = true;
}

void VulkanKinematics::CalculateBones(BOOL force)
{
    if (playback_.active_count())
        UpdateTracks();
    // Bone callbacks also animate doors and other rigid objects without a
    // playing motion. As in CKinematics, run them once each rendered frame.
    if (!dirty_ && !force && last_bones_frame_ == Device.dwFrame)
        return;
    for (const auto& blend : blends_)
        if (blend->blend_state() != CBlend::eFREE_SLOT)
            playback_.sync_track(blend.get(), blend->timeCurrent, blend->blendAmount);
    Fmatrix identity = Fidentity;
    Bone_Calculate(data_->bones[root_], &identity);
    dirty_ = false;
    last_bones_frame_ = Device.dwFrame;
    Fbox box;
    box.invalidate();
    bool has_visible = false;
    for (size_t index = 0; index < instances_.size(); ++index)
    {
        if (!LL_GetBoneVisible(static_cast<u16>(index)))
            continue;
        Fobb& obb = data_->bones[index]->obb;
        Fmatrix local, transformed;
        obb.xform_get(local);
        transformed.mul_43(instances_[index].mTransform, local);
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
        auto& visibility = owner_->getVisData();
        visibility.box = box;
        box.getsphere(visibility.sphere.P, visibility.sphere.R);
    }
    if (update_)
        update_(this);
}

void VulkanKinematics::Callback(UpdateCallback callback, void* param)
{
    update_ = callback;
    update_param_ = param;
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
        id.slot < data_->animation->motions.size() &&
        id.idx < data_->animation->motions[id.slot].definitions.size() &&
        data_->animation->motions[id.slot].definitions[id.idx].motion < data_->animation->motions[id.slot].clips.size();
}

u16 VulkanKinematics::LL_MotionsSlotCount()
{
    return static_cast<u16>(data_->animation->motions.size());
}

const shared_motions& VulkanKinematics::LL_MotionsSlot(u16 index)
{
    R_ASSERT2(index < data_->animation->legacy_motions.size(), "invalid Vulkan motion slot");
    return data_->animation->legacy_motions[index];
}

CMotionDef* VulkanKinematics::LL_GetMotionDef(MotionID id)
{
    if (!valid_motion(id) || id.slot >= data_->animation->legacy_motions.size())
        return nullptr;
    return data_->animation->legacy_motions[id.slot].motion_def(id.idx);
}

CMotion* VulkanKinematics::LL_GetMotion(MotionID id, u16 bone)
{
    if (!valid_motion(id) || bone >= LL_BoneCount() || id.slot >= data_->animation->legacy_motions.size())
        return nullptr;
    MotionVec* tracks = data_->animation->legacy_motions[id.slot].bone_motions(LL_GetData(bone).name);
    const auto* def = LL_GetMotionDef(id);
    return tracks && def && def->motion < tracks->size() ? &(*tracks)[def->motion] : nullptr;
}

CMotion* VulkanKinematics::LL_GetRootMotion(MotionID id)
{
    return LL_GetMotion(id, root_);
}

MotionID VulkanKinematics::LL_MotionID(LPCSTR name)
{
    if (!name)
        return {};
    for (size_t slot = data_->animation->motions.size(); slot > 0; --slot)
        for (size_t index = 0; index < data_->animation->motions[slot - 1].definitions.size(); ++index)
            if (xr_stricmp(data_->animation->motions[slot - 1].definitions[index].name.c_str(), name) == 0)
                return MotionID(static_cast<u16>(slot - 1), static_cast<u16>(index));
    return {};
}

u16 VulkanKinematics::LL_PartID(LPCSTR name)
{
    if (name && !data_->animation->motions.empty())
        for (size_t index = 0; index < data_->animation->motions[0].partition_names.size(); ++index)
            if (xr_stricmp(data_->animation->motions[0].partition_names[index].c_str(), name) == 0)
                return static_cast<u16>(index);
    return BI_NONE;
}

MotionID VulkanKinematics::ID_Cycle_Safe(LPCSTR name)
{
    if (!name)
        return {};
    for (size_t slot = data_->animation->motions.size(); slot > 0; --slot)
        for (size_t index = 0; index < data_->animation->motions[slot - 1].definitions.size(); ++index)
        {
            const auto& def = data_->animation->motions[slot - 1].definitions[index];
            if (!(def.flags & esmFX) && xr_stricmp(def.name.c_str(), name) == 0)
                return MotionID(static_cast<u16>(slot - 1), static_cast<u16>(index));
        }
    return {};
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
    if (!name)
        return {};
    for (size_t slot = data_->animation->motions.size(); slot > 0; --slot)
        for (size_t index = 0; index < data_->animation->motions[slot - 1].definitions.size(); ++index)
        {
            const auto& def = data_->animation->motions[slot - 1].definitions[index];
            if ((def.flags & esmFX) && xr_stricmp(def.name.c_str(), name) == 0)
                return MotionID(static_cast<u16>(slot - 1), static_cast<u16>(index));
        }
    return {};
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
    const auto& definition = data_->animation->motions[id.slot].definitions[id.idx];
    if (bool(definition.flags & esmFX) != fx)
        return nullptr;
    if (!fx && part != BI_NONE && part >= data_->animation->motions[0].partitions.size())
        return nullptr;
    if (fx && part == BI_NONE)
        part = root_;
    // The original renderer keeps a fixed pool and reuses eFREE_SLOT blends.
    // Growing this vector forever eventually returns null to the movement
    // controller, which dereferences its controlling cycle during creation.
    auto free = std::find_if(blends_.begin(), blends_.end(),
        [](const auto& blend)
        {
            return blend->blend_state() == CBlend::eFREE_SLOT;
        });
    if (free == blends_.end() && blends_.size() >= MAX_BLENDED_POOL)
    {
        // A new cycle must be able to replace an old one even if the pool
        // filled before this frame's track update retired fading cycles.
        // Notify the movement controller before recycling its CBlend slot.
        free = std::find_if(blends_.begin(), blends_.end(),
            [](const auto& old)
            {
                return old->blend_state() == CBlend::eFalloff && old->blendAmount <= EPS;
            });
        if (free == blends_.end() && !fx)
            free = std::find_if(blends_.begin(), blends_.end(),
                [&](const auto& old)
                {
                    return old->blend_state() == CBlend::eFalloff && old->channel == channel && old->bone_or_part == part;
                });
        if (free != blends_.end())
        {
            if (blend_destroy_)
                blend_destroy_->BlendDestroy(**free);
            (*free)->set_free_state();
        }
        else
        {
            Msg("! [renderer-vulkan] animation blend pool exhausted part=%u channel=%u motion=%u", part, channel, id.val);
            return nullptr;
        }
    }
    auto blend = free == blends_.end() ? xr_make_unique<CBlend>() : nullptr;
    CBlend* result = free == blends_.end() ? blend.get() : free->get();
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
    if (!playback_.play(handle, fx, mixing, 1.f, {}, accrue, falloff, speed, noloop, channel, part, result))
    {
        result->set_free_state();
        return nullptr;
    }
    playback_.sync_track(result, result->timeCurrent, result->blendAmount);
    // A hit can start several directional cycles on the same additive channel.
    if (!fx && channel == 0)
        for (auto& old : blends_)
            if (old->blend_state() != CBlend::eFREE_SLOT &&
                old->channel == channel &&
                old->bone_or_part == part &&
                old.get() != result &&
                valid_motion(old->motionID) &&
                !(data_->animation->motions[old->motionID.slot].definitions[old->motionID.idx].flags & esmFX))
            {
                if (!mixing || falloff <= 0.f)
                {
                    if (blend_destroy_)
                        blend_destroy_->BlendDestroy(*old);
                    playback_.remove_track(old.get());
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
        blends_.push_back(std::move(blend));
    else
    {
        // Newest cycles must come first when the 16 root-motion key slots are
        // filled. Moving the owning pointer keeps CBlend* identities stable.
        auto reused = std::move(*free);
        blends_.erase(free);
        blends_.push_back(std::move(reused));
    }
    dirty_ = true;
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
        for (u16 index = 0; index < data_->animation->motions[0].partitions.size(); ++index)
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
    return LL_PlayCycle(data_->animation->motions[id.slot].definitions[id.idx].bone_or_part, id, mixing, callback, param, channel);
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

    playback_.stop_cycles(part, mask);
    for (auto& blend : blends_)
    {
        if (blend->blend_state() == CBlend::eFREE_SLOT || blend->bone_or_part != part || blend->channel >= MAX_CHANNELS || !(mask & (1u << blend->channel)))
            continue;
        const auto& slot = data_->animation->motions[blend->motionID.slot];
        if (slot.definitions[blend->motionID.idx].flags & esmFX)
            continue;

        if (blend_destroy_)
            blend_destroy_->BlendDestroy(*blend);
        playback_.remove_track(blend.get());
        blend->set_free_state();
    }
    dirty_ = true;
}

void VulkanKinematics::LL_SetChannelFactor(u16 channel, float factor)
{
    if (channel < MAX_CHANNELS && std::isfinite(factor))
    {
        channel_factors_[channel] = std::clamp(factor, 0.f, 1.f);
        playback_.set_channel_factor(static_cast<u8>(channel), factor);
        dirty_ = true;
    }
}

void VulkanKinematics::LL_UpdateTracks(float dt, bool force, bool leave_blends)
{
    xr_vector<std::pair<CBlend*, PlayCallback>> completed_cycles;
    for (auto& blend : blends_)
    {
        if (blend->blend_state() == CBlend::eFREE_SLOT)
            continue;
        const bool fx = (data_->animation->motions[blend->motionID.slot].definitions[blend->motionID.idx].flags & esmFX) != 0;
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
            playback_.sync_track(blend.get(), blend->timeCurrent, blend->blendAmount);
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
        playback_.sync_track(blend.get(), blend->timeCurrent, blend->blendAmount);
    }
    // Completion callbacks inspect CBlend's clock (doors distinguish the
    // beginning from the end). Publish the new time before dispatch, and
    // keep completed blends alive until their callbacks have returned.
    playback_.advance(dt);
    for (const auto& [blend, callback] : completed_cycles)
        if (blend->blend_state() != CBlend::eFREE_SLOT && blend->Callback == callback && !blend->stop_at_end_callback)
            callback(blend);
    for (auto& blend : blends_)
    {
        if (blend->blend_state() == CBlend::eFREE_SLOT)
            continue;
        if (!leave_blends && blend->blendAmount <= 0.f && blend->blend_state() == CBlend::eFalloff)
        {
            if (blend_destroy_)
                blend_destroy_->BlendDestroy(*blend);
            playback_.remove_track(blend.get());
            blend->set_free_state();
        }
    }
    dirty_ = true;
}

void VulkanKinematics::UpdateTracks()
{
    if (last_motion_frame_ == Device.dwFrame)
        return;
    last_motion_frame_ = Device.dwFrame;
    // Interactive motions drive LL_UpdateTracks themselves, including when
    // stepping a death animation against physics.
    if (tracks_update_)
    {
        (*tracks_update_)(Device.fTimeDelta, *this);
        return;
    }
    LL_UpdateTracks(Device.fTimeDelta, false, false);
}

u32 VulkanKinematics::LL_PartBlendsCount(u32 part)
{
    u32 count = 0;
    for (const auto& blend : blends_)
        if (blend->blend_state() != CBlend::eFREE_SLOT &&
            blend->bone_or_part == part &&
            !(data_->animation->motions[blend->motionID.slot].definitions[blend->motionID.idx].flags & esmFX))
            ++count;
    return count;
}

CBlend* VulkanKinematics::LL_PartBlend(u32 part, u32 index)
{
    for (const auto& blend : blends_)
        if (blend->blend_state() != CBlend::eFREE_SLOT &&
            blend->bone_or_part == part &&
            !(data_->animation->motions[blend->motionID.slot].definitions[blend->motionID.idx].flags & esmFX))
        {
            if (!index--)
                return blend.get();
        }
    return nullptr;
}

void VulkanKinematics::LL_IterateBlends(IterateBlendsCallback& callback)
{
    for (const auto& blend : blends_)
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
    for (auto it = blends_.rbegin(); it != blends_.rend(); ++it)
    {
        const auto& blend = *it;
        if (blend->blend_state() == CBlend::eFREE_SLOT || blend->channel != 0 || !valid_motion(blend->motionID) || keys.chanel_blend_conts[0] >= MAX_BLENDED)
            continue;
        const auto& slot = data_->animation->motions[blend->motionID.slot];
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
    if (!playback_.sample(id, key))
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
    const auto& slot = data_->animation->motions[id.slot];
    return slot.clips[slot.definitions[id.idx].motion].frames / SAMPLE_FPS;
}

#ifdef DEBUG
std::pair<LPCSTR, LPCSTR> VulkanKinematics::LL_MotionDefName_dbg(MotionID id)
{
    if (!valid_motion(id))
        return { nullptr, nullptr };
    return { data_->animation->motions[id.slot].definitions[id.idx].name.c_str(), data_->animation->motions[id.slot].source.c_str() };
}

void VulkanKinematics::LL_DumpBlends_dbg()
{
    Msg("* Vulkan skeleton: %zu active blend slots", blends_.size());
}
#endif
} // namespace xray::render::vulkan
