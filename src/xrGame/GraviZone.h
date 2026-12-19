//////////////////////////////////////////////////////////////////////////
// GraviZone.h: Gravity anomaly
//////////////////////////////////////////////////////////////////////////
//					It consists of two zones.
//					One pulls the object, the other blows up and
//					all non-living objects (items and corpses)
//					He's up in the air and he's rocking something.
//					time
//////////////////////////////////////////////////////////////////////////

#pragma once
#include "CustomZone.h"
#include "ai/monsters/telekinesis.h"

class CBaseGraviZone : public CCustomZone
{
    typedef CCustomZone inherited;

public:
    CBaseGraviZone(void);

    virtual void Load(LPCSTR section);

    virtual bool net_Spawn(CSE_Abstract* DC);
    virtual void net_Destroy();
    virtual void net_Relcase(IGameObject* O);

    //Impact of the zone on the site
    virtual void Affect(SZoneObjectInfo* O);
    virtual void AffectPull(CPhysicsShellHolder* GO, const Fvector& throw_in_dir, float dist);
    virtual void AffectPullAlife(CEntityAlive* EA, const Fvector& throw_in_dir, float dist);
    virtual void AffectPullDead(CPhysicsShellHolder* GO, const Fvector& throw_in_dir, float dist);
    virtual void AffectThrow(SZoneObjectInfo* O, CPhysicsShellHolder* GO, const Fvector& throw_in_dir, float dist);
    virtual void ThrowInCenter(Fvector& C);
    virtual bool CheckAffectField(CPhysicsShellHolder* GO, float dist_to_radius);
    virtual void shedule_Update(u32 dt);
    virtual bool BlowoutState();
    virtual bool IdleState();

    virtual float BlowoutRadiusPercent(CPhysicsShellHolder* /*GO*/) { return m_fBlowoutRadiusPercent; }
protected:
    virtual CTelekinesis& Telekinesis() = 0;

protected:
    //Pulse force to the zone (100 kg weight)
    float m_fThrowInImpulse;
    //Pulse force of re-entry into the living species zone
    float m_fThrowInImpulseAlive;
    //Coffe. lengthening (the less smoother it takes)
    float m_fThrowInAtten;
    //Emission range (percentage of total)
    float m_fBlowoutRadiusPercent;

    //Telekinesis parameters
    float m_fTeleHeight;
    u32 m_dwTimeToTele;
    u32 m_dwTelePause;
    u32 m_dwTeleTime{};

    //The name of the telekinesis bits
    void PlayTeleParticles(CGameObject* pObject);
    void StopTeleParticles(CGameObject* pObject);

    shared_str m_sTeleParticlesBig;
    shared_str m_sTeleParticlesSmall;
};

class CGraviZone : public CBaseGraviZone
{
    typedef CBaseGraviZone inherited;
    CTelekinesis m_telekinesis;

protected:
    virtual CTelekinesis& Telekinesis() { return m_telekinesis; }
public:
    CGraviZone(void) {}
    virtual ~CGraviZone(void) {}
};
