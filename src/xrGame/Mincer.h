/////////////////////////////////////////////////////
// Anomalous area: "meat cutter"
// When a living object enters the zone,
// Electrical discharge
// The zone restores the charge at a certain time.
// (through m_dwPeriod charged from 0 to m_fMaxPower)
//
/////////////////////////////////////////////////////
#pragma once

#include "GraviZone.h"
#include "TeleWhirlwind.h"
#include "PhysicsShellHolder.h"
#include "PHDestroyable.h"

class CMincer : public CBaseGraviZone, public CPHDestroyableNotificator
{
private:
    typedef CBaseGraviZone inherited;
    CTeleWhirlwind m_telekinetics;
    shared_str m_torn_particles;
    ref_sound m_tearing_sound;
    float m_fActorBlowoutRadiusPercent;

public:
    virtual CTelekinesis& Telekinesis() { return m_telekinetics; }
public:
    CMincer();
    virtual ~CMincer();
    //	virtual void	SwitchZoneState				(EZoneState new_state);
    virtual void OnStateSwitch(EZoneState new_state);
    virtual bool feel_touch_contact(IGameObject* O);
    virtual void feel_touch_new(IGameObject* O);
    virtual void Load(LPCSTR section);
    virtual bool BlowoutState();
    virtual void AffectPullDead(CPhysicsShellHolder* GO, const Fvector& throw_in_dir, float dist) {}
    virtual void AffectPullAlife(CEntityAlive* EA, const Fvector& throw_in_dir, float dist);
    virtual void AffectThrow(SZoneObjectInfo* O, CPhysicsShellHolder* GO, const Fvector& throw_in_dir, float dist);
    virtual void ThrowInCenter(Fvector& C);
    virtual bool net_Spawn(CSE_Abstract* DC);
    virtual void net_Destroy();
    virtual void Center(Fvector& C) const;
    virtual void NotificateDestroy(CPHDestroyableNotificate* dn);
    virtual float BlowoutRadiusPercent(CPhysicsShellHolder* GO);

private:
    DECLARE_SCRIPT_REGISTER_FUNCTION(CGameObject);
};
