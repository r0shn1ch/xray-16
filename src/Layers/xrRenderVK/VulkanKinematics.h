#pragma once

#include "Include/xrRender/Kinematics.h"
#include "xrCommon/xr_string.h"
#include "Include/xrRender/KinematicsAnimated.h"
#include "ModelGeometry.h"
#include "SkeletonBones.h"
#include "SkeletonMotions.h"
#include "MotionPlayback.h"
#include "GpuParticleCollisionData.h"
#include "xrCore/Animation/Bone.hpp"
#include "xrCore/Threading/Lock.hpp"
#include "xrCommon/xr_vector.h"
#include "xrCommon/xr_smart_pointers.h"

#include <memory>

namespace xray::render::vulkan
{
struct VulkanMotionSet;

class VulkanKinematics final : public IKinematics,
                               public IKinematicsAnimated
{
public:
    static xr_unique_ptr<VulkanKinematics> create(const SkeletonBones& source, IRenderVisual* owner, xr_string& error,
        xr_shared_ptr<VulkanMotionSet> animation = {});
    xr_shared_ptr<VulkanMotionSet> motion_set() const;
    VulkanKinematics(const VulkanKinematics& source, IRenderVisual* owner);
    bool attach_geometry(const ModelGeometry& geometry, xr_string& error);
    bool export_collision_triangles(xr_vector<xr_vector<GpuParticleCollisionTriangle>>& result, xr_string& error);
    void set_motions(xr_vector<MotionSlot> motions);
    const xr_vector<MotionSlot>& motions() const;
    bool play_motion(const xr_string& name, bool fx = false, bool mixing = true, float power = 1.f, MotionPlayback::Finished finished = {});
    void advance_motions(float seconds);
    void stop_motions(u16 part = UINT16_MAX);
    void reset_instance_state();

    Lock& LL_GetPoseLock() override { return m_pose_lock; }
    void Bone_Calculate(CBoneData* bone, Fmatrix* parent) override;
    void Bone_GetAnimPos(Fmatrix& pos, u16 id, u8, bool) override;
    bool PickBone(const Fmatrix&, pick_result&, float, const Fvector&, const Fvector&, u16) override;
    void EnumBoneVertices(SEnumVerticesCallback&, u16) override;
    u16 LL_BoneID(LPCSTR name) override;
    u16 LL_BoneID(const shared_str& name) override;
    LPCSTR LL_BoneName_dbg(u16 id) override;
    CInifile* LL_UserData() override;
    accel* LL_Bones() override;
    CBoneInstance& LL_GetBoneInstance(u16 id) override;
    CBoneData& LL_GetData(u16 id) override;
    const IBoneData& GetBoneData(u16 id) const override;
    u16 LL_BoneCount() const override;
    u16 LL_VisibleBoneCount() override;
    Fmatrix& LL_GetTransform(u16 id) override;
    const Fmatrix& LL_GetTransform(u16 id) const override;
    Fmatrix& LL_GetTransform_R(u16 id) override;
    Fobb& LL_GetBox(u16 id) override;
    const Fbox& GetBox() const override;
    void LL_GetBindTransform(xr_vector<Fmatrix>& matrices) override;
    int LL_GetBoneGroups(xr_vector<xr_vector<u16>>& groups) override;

    u16 LL_GetBoneRoot() override
    {
        return m_root;
    }

    void LL_SetBoneRoot(u16 id) override;
    BOOL LL_GetBoneVisible(u16 id) override;
    void LL_SetBoneVisible(u16 id, BOOL visible, BOOL recursive) override;

    u64 LL_GetBonesVisible() override
    {
        return m_visible;
    }

    u64 LL_GetBonesVisibleSignature() override;
    void LL_SetBonesVisible(u64 mask) override;
    void LL_AddTransformToBone(KinematicsABT::additional_bone_transform& transform) override;
    void LL_ClearAdditionalTransform(u16 id) override;
    void CalculateBones(BOOL force = FALSE) override;

    void CalculateBones_Invalidate() override
    {
        m_dirty = true;
    }

    void Callback(UpdateCallback callback, void* param) override;

    void SetUpdateCallback(UpdateCallback callback) override
    {
        m_update = callback;
    }

    void SetUpdateCallbackParam(void* param) override
    {
        m_update_param = param;
    }

    UpdateCallback GetUpdateCallback() override
    {
        return m_update;
    }

    void* GetUpdateCallbackParam() override
    {
        return m_update_param;
    }

    IRenderVisual* dcast_RenderVisual() override
    {
        return m_owner;
    }

    IKinematicsAnimated* dcast_PKinematicsAnimated() override
    {
        return this;
    }

    IKinematics* dcast_PKinematics() override
    {
        return this;
    }

    void OnCalculateBones() override
    {
        UpdateTracks();
    }
#ifdef DEBUG
    std::pair<LPCSTR, LPCSTR> LL_MotionDefName_dbg(MotionID id) override;
    void LL_DumpBlends_dbg() override;
#endif
    u32 LL_PartBlendsCount(u32 part) override;
    CBlend* LL_PartBlend(u32 part, u32 index) override;
    void LL_IterateBlends(IterateBlendsCallback& callback) override;
    u16 LL_MotionsSlotCount() override;
    const shared_motions& LL_MotionsSlot(u16 index) override;
    CMotionDef* LL_GetMotionDef(MotionID id) override;
    CMotion* LL_GetRootMotion(MotionID id) override;
    CMotion* LL_GetMotion(MotionID id, u16 bone) override;
    void LL_BuldBoneMatrixDequatize(const CBoneData* bone, u8 mask, SKeyTable& keys) override;
    void LL_BoneMatrixBuild(CBoneInstance& instance, const Fmatrix* parent, const SKeyTable& keys) override;

    IBlendDestroyCallback* GetBlendDestroyCallback() override
    {
        return m_blend_destroy;
    }

    void SetBlendDestroyCallback(IBlendDestroyCallback* callback) override
    {
        m_blend_destroy = callback;
    }

    void SetUpdateTracksCalback(IUpdateTracksCallback* callback) override
    {
        m_tracks_update = callback;
    }

    IUpdateTracksCallback* GetUpdateTracksCalback() override
    {
        return m_tracks_update;
    }

    MotionID LL_MotionID(LPCSTR name) override;
    u16 LL_PartID(LPCSTR name) override;
    CBlend* LL_PlayCycle(u16 part, MotionID id, BOOL mixing, float accrue, float falloff, float speed, BOOL noloop, PlayCallback callback, LPVOID param,
        u8 channel) override;
    CBlend* LL_PlayCycle(u16 part, MotionID id, BOOL mixing, PlayCallback callback, LPVOID param, u8 channel) override;
    void LL_CloseCycle(u16 part, u8 mask) override;
    void LL_SetChannelFactor(u16 channel, float factor) override;
    void UpdateTracks() override;
    void LL_UpdateTracks(float dt, bool force, bool leave_blends) override;
    MotionID ID_Cycle(LPCSTR name) override;
    MotionID ID_Cycle_Safe(LPCSTR name) override;
    MotionID ID_Cycle(shared_str name) override;
    MotionID ID_Cycle_Safe(shared_str name) override;
    CBlend* PlayCycle(LPCSTR name, BOOL mixing, PlayCallback callback, LPVOID param, u8 channel) override;
    CBlend* PlayCycle(MotionID id, BOOL mixing, PlayCallback callback, LPVOID param, u8 channel) override;
    CBlend* PlayCycle(u16 part, MotionID id, BOOL mixing, PlayCallback callback, LPVOID param, u8 channel) override;
    MotionID ID_FX(LPCSTR name) override;
    MotionID ID_FX_Safe(LPCSTR name) override;
    CBlend* PlayFX(LPCSTR name, float power) override;
    CBlend* PlayFX(MotionID id, float power) override;
    CBlend* PlayFX_Safe(cpcstr name, float power) override;

    const CPartition& partitions() const override
    {
        return m_partitions;
    }

    float get_animation_length(MotionID id) override;
#ifdef DEBUG
    void DebugRender(Fmatrix& world) override;

    shared_str getDebugName() override
    {
        return "vulkan_kinematics";
    }
#endif

private:
    void calculate_subtree(CBoneData* bone, Fmatrix* parent);
    void initialize_partitions();
    struct Data;
    CBlend* create_blend(u16 part, MotionID id, bool fx, bool mixing, float accrue, float falloff, float speed, float power, bool noloop, PlayCallback callback,
        LPVOID param, u8 channel);
    bool valid_motion(MotionID id) const;
    xr_vector<Fmatrix> capture_render_pose();
    template <class T, class... Args>
    friend T* ::xr_new(Args&&... args);
    VulkanKinematics(xr_shared_ptr<Data> data, IRenderVisual* owner);
    void bind_transform(u16 id, const Fmatrix& parent, xr_vector<Fmatrix>& matrices);
    void set_visible(u16 id, BOOL visible, BOOL recursive);
    xr_shared_ptr<Data> m_data;
    IRenderVisual* m_owner{};
    Lock m_pose_lock
#ifdef CONFIG_PROFILE_LOCKS
        { MUTEX_PROFILE_ID(VulkanKinematics) }
#endif
        ;
    xr_vector<CBoneInstance> m_instances;
    xr_vector<KinematicsABT::additional_bone_transform> m_offsets;
    MotionPlayback m_playback;
    CPartition m_partitions;
    xr_vector<xr_unique_ptr<CBlend>> m_blends;
    IBlendDestroyCallback* m_blend_destroy{};
    IUpdateTracksCallback* m_tracks_update{};
    u32 m_last_motion_frame{ UINT32_MAX };
    u32 m_last_bones_frame{ UINT32_MAX };
    float m_channel_factors[4]{ 1.f, 1.f, 1.f, 1.f };
    u16 m_root = BI_NONE;
    u64 m_visible{};
    xr_vector<u8> m_extended_visibility;
    bool m_dirty{ true };
    UpdateCallback m_update{};
    void* m_update_param{};
};
} // namespace xray::render::vulkan
