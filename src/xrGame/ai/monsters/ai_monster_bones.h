#pragma once

class CBoneInstance;

#define AXIS_X (1 << 0)
#define AXIS_Y (1 << 1)
#define AXIS_Z (1 << 2)

// Traffic parameters characteristic of a given boon axle
struct bonesAxis
{
    float cur_yaw;
    float target_yaw;
    float r_speed;
    float dist_yaw; // only required to determine the current speed on the axle
};

// Bon with axle traffic parameters
struct bonesBone
{
    CBoneInstance* bone;
    bonesAxis params;
    u8 axis;

    bonesBone() { bone = 0; }
    void Set(CBoneInstance* b, u8 a, float ty, float cy, float r_s);
    bool NeedTurn(); // Do you need a p_axis spin?
    void Turn(u32 dt); // turn on the p_axis axis
    void Apply(); // Set angles to the bon
};

// Bone motion management
class bonesManipulation
{
    xr_vector<bonesBone> m_Bones;
    u32 freeze_time;

    bool in_return_state; // if there is a return to the original position
    u32 time_started;
    u32 time_last_update;
    u32 time_last_delta;

    bool bActive;

public:
    void Reset();

    void AddBone(CBoneInstance* bone, u8 axis_used);
    void SetMotion(CBoneInstance* bone, u8 axis_used, float target_yaw, float r_speed, u32 t);

    void Update(CBoneInstance* bone, u32 cur_time);
    bool IsActive() { return bActive; }
    bool IsReturn() { return in_return_state; }
    bonesAxis& GetBoneParams(CBoneInstance* bone, u8 axis_used);
};
