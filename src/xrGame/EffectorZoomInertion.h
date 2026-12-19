#pragma once

#include "CameraEffector.h"
#include "xrEngine/CameraManager.h"
#include "WeaponMagazined.h"

class CEffectorZoomInertion : public CEffectorCam
{
    //"swing" velocity coefficient of the target
    float m_fFloatSpeed;
    float m_fDispRadius;

    float m_fEpsilon;
    Fvector m_vCurrentPoint;
    Fvector m_vLastPoint;
    Fvector m_vTargetPoint;
    Fvector m_vTargetVel;

    Fvector m_vOldCameraDir;

    u32 m_dwTimePassed;

    //Actor settings
    float m_fCameraMoveEpsilon;
    float m_fDispMin;
    float m_fSpeedMin;
    float m_fZoomAimingDispK;
    float m_fZoomAimingSpeedK;
    //time over which the effector changes direction
    u32 m_dwDeltaTime;

    CRandom m_Random;

    void CalcNextPoint();
    void LoadParams(LPCSTR Section, LPCSTR Prefix);

public:
    CEffectorZoomInertion();
    virtual ~CEffectorZoomInertion();

    void Load();
    void SetParams(float disp);

    virtual bool ProcessCam(SCamEffectorInfo& info);
    virtual void SetRndSeed(s32 Seed) { m_Random.seed(Seed); };
    virtual void Init(CWeaponMagazined* pWeapon);

    virtual CEffectorZoomInertion* cast_effector_zoom_inertion() { return this; }
};
