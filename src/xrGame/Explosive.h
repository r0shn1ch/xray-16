// Explosive.h: Interface for exploding objects
//
//////////////////////////////////////////////////////////////////////

#pragma once

#include "xrEngine/Render.h"
#include "xrEngine/Feel_Touch.h"
#include "inventory_item.h"
#include "ai_sounds.h"
#include "xrPhysics/DamageSource.h"
#include "wallmark_manager.h"
#include "ParticlesObject.h"
#include "xrCDB/xr_collide_defs.h"

class IRender_Light;
using BLASTED_OBJECTS_V = xr_vector<CPhysicsShellHolder*>;

class CExplosive : public IDamageSource
{
private:
    collide::rq_results rq_storage;

public:
    CExplosive(void);
    virtual ~CExplosive(void);

    virtual void Load(LPCSTR section);
    virtual void Load(CInifile const* ini, LPCSTR section);

    virtual void net_Destroy();
    virtual void net_Relcase(IGameObject* O);
    virtual void UpdateCL();
    virtual void Explode();
    virtual void ExplodeParams(const Fvector& pos, const Fvector& dir);

    static float ExplosionEffect(collide::rq_results& storage, CExplosive* exp_obj, CPhysicsShellHolder* blasted_obj,
        const Fvector& expl_centre, const float expl_radius);

    virtual void OnEvent(NET_Packet& P, u16 type); //{inherited::OnEvent( P, type);}
    virtual void OnAfterExplosion();
    virtual void OnBeforeExplosion();
    virtual void SetCurrentParentID(u16 parent_id) { m_iCurrentParentID = parent_id; }
    IC u16 CurrentParentID() const { return m_iCurrentParentID; }
    virtual void SetInitiator(u16 id) { SetCurrentParentID(id); }
    virtual u16 Initiator();

    virtual void UpdateExplosionPos() {}
    virtual void GetExplVelocity(Fvector& v);
    virtual void GetExplPosition(Fvector& p);
    virtual void GetExplDirection(Fvector& d);
    virtual void GenExplodeEvent(const Fvector& pos, const Fvector& normal);
    virtual void FindNormal(Fvector& normal);
    virtual CGameObject* cast_game_object() = 0;
    virtual CExplosive* cast_explosive() { return this; }
    virtual IDamageSource* cast_IDamageSource() { return this; }
    virtual void GetRayExplosionSourcePos(Fvector& pos);
    virtual void GetExplosionBox(Fvector& size);
    virtual void ActivateExplosionBox(const Fvector& size, Fvector& in_out_pos);
    void SetExplosionSize(const Fvector& new_size);
    virtual bool Useful() const;

protected:
    bool IsSoundPlaying() { return !!sndExplode._feedback(); }
    bool IsExploded() { return !!m_explosion_flags.test(flExploded); }
public:
    bool IsExploding() { return !!m_explosion_flags.test(flExploding); }
private:
    void PositionUpdate();
    static void GetRaySourcePos(CExplosive* exp_obj, const Fvector& expl_centre, Fvector& p);

    void ExplodeWaveProcessObject(collide::rq_results& storage, CPhysicsShellHolder* sh);
    void ExplodeWaveProcess();
    static float TestPassEffect(const Fvector& source_p, const Fvector& dir, float range, float ef_radius,
        collide::rq_results& storage, IGameObject* blasted_obj);
    void LightCreate();
    void LightDestroy();

protected:

    //Alundaio: LAYERED_SND_SHOOT
    HUD_SOUND_COLLECTION_LAYERED m_layered_sounds;
    //-Alundaio

    CWalmarkManager m_wallmark_manager;
    // ID character who initiated action
    u16 m_iCurrentParentID;

    // bool						m_bReadyToExplode;
    Fvector m_vExplodePos;
    Fvector m_vExplodeSize;
    Fvector m_vExplodeDir;

    //Explosion parameters
    float m_fBlastHit;
    float m_fBlastHitImpulse;
    float m_fBlastRadius;

    //Parameters and number of fragments
    float m_fFragsRadius;
    float m_fFragHit;
    float m_fFragHitImpulse;
    int m_iFragsNum;

    //Type of hits applied
    ALife::EHitType m_eHitTypeBlast;
    ALife::EHitType m_eHitTypeFrag;

    //Explosion factor of an object &apos; s demand
    float m_fUpThrowFactor;

    //List of affected objects
    BLASTED_OBJECTS_V m_blasted_objects;

    //Current duration of explosion
    float m_fExplodeDuration;
    //Total time of explosion
    float m_fExplodeDurationMax;
    //Time to make the explosives invincible if it doesn't become invisible during the explosion.
    float m_fExplodeHideDurationMax;
    //Explosion flag
    enum : u8
    {
        flExploding       = 1 << 0,
        flExplodEventSent = 1 << 1,
        flReadyToExplode  = 1 << 2,
        flExploded        = 1 << 3,
    };
    Flags8 m_explosion_flags;
    ///////////////////////////////////////////////
    //Should the object be hidden after the explosion: trie for everyone except a smoke grenade
    BOOL m_bHideInExplosion;
    bool m_bAlreadyHidden;
    virtual void HideExplosive();
    // bool						m_bExploding;
    // bool						m_bExplodeEventSent;

    //////////////////////////////////////////////
    //for the fragmentation of fragments
    float m_fFragmentSpeed;

    //Sounds
    ref_sound sndExplode;
    ESoundTypes m_eSoundExplode;

    //Size of marks on walls
    float fWallmarkSize;

    //effects and lighting
    shared_str m_sExplodeParticles;

    //Explosion lighting
    ref_light m_pLight;
    Fcolor m_LightColor;
    float m_fLightRange;
    float m_fLightTime;

    virtual void StartLight();
    virtual void StopLight();

    BOOL m_bDynamicParticles;
    CParticlesObject* m_pExpParticle;
    virtual void UpdateExplosionParticles();

    // Actor
    struct
    {
        shared_str effect_sect_name;
    } effector;

private:
    DECLARE_SCRIPT_REGISTER_FUNCTION();
};

void random_point_in_object_box(Fvector& out_pos, IGameObject* obj);
