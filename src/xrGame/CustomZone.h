#pragma once

#include "space_restrictor.h"
#include "xrEngine/Feel_Touch.h"

class CActor;
class CLAItem;
class CArtefact;
class CParticlesObject;
class CZoneEffector;

#define SMALL_OBJECT_RADIUS 0.6f

//Information on the site in the zone
struct SZoneObjectInfo
{
    SZoneObjectInfo() : f_time_affected(Device.fTimeGlobal)
    {
    }
    CGameObject* object{};
    bool small_object{};
    bool nonalive_object{};
    //Ignorance of an object in the zone
    bool zone_ignore{};
    //Flats attached
    xr_vector<CParticlesObject*> particles_vector;
    //Time of arrival in the zone
    u32 dw_time_in_zone{};
    float f_time_affected;

    bool operator==(const CGameObject* O) const { return object == O; }
};

class CCustomZone : public CSpaceRestrictor, public Feel::Touch
{
    typedef CSpaceRestrictor inherited;

public:
    CZoneEffector* m_actor_effector;

    CCustomZone();
    virtual ~CCustomZone();

    virtual bool net_Spawn(CSE_Abstract* DC);
    virtual void net_Import(NET_Packet& P);
    virtual void net_Export(NET_Packet& P);
    virtual void Load(LPCSTR section);
    virtual void net_Destroy();

    virtual void save(NET_Packet& output_packet);
    virtual void load(IReader& input_packet);

    virtual void UpdateCL();
    virtual void UpdateWorkload(u32 dt);
    virtual void shedule_Update(u32 dt);
    virtual void enter_Zone(SZoneObjectInfo& io);
    virtual void exit_Zone(SZoneObjectInfo& io);
    virtual void feel_touch_new(IGameObject* O);
    virtual void feel_touch_delete(IGameObject* O);
    virtual bool feel_touch_contact(IGameObject* O);
    virtual bool feel_touch_on_contact(IGameObject* O);

    float effective_radius(float nearest_shape_radius);
    virtual void net_Relcase(IGameObject* O);
    virtual void OnEvent(NET_Packet& P, u16 type);

    float GetMaxPower() { return m_fMaxPower; }
    void SetMaxPower(float p) { m_fMaxPower = p; }
    //Calculation of the force of the whale, depending on the distance to the centre of the zone
    //relative strength (from 0 to 1)
    float RelativePower(float dist, float nearest_shape_radius);
    //absolute size
    float Power(float dist, float nearest_shape_radius);

    virtual CCustomZone* cast_custom_zone() { return this; }
    //different conditions in which the zone may be located
    typedef enum
    {
        eZoneStateIdle = 0, //state of the zone where there are no active objects inside
        eZoneStateAwaking, //Resurrection of the zone (infested in the zone)
        eZoneStateBlowout, //Emission
        eZoneStateAccumulate, //Energy storage after release
        eZoneStateDisabled,
        eZoneStateMax
    } EZoneState;

    IC ALife::EHitType GetHitType() { return m_eHitTypeBlowout; }
protected:
    enum EZoneFlags
    {
        eIgnoreNonAlive = (1 << 0),
        eIgnoreSmall = (1 << 1),
        eIgnoreArtefact = (1 << 2),
        eZoneIsActive = (1 << 3),
        eBlowoutWind = (1 << 4),
        eBlowoutLight = (1 << 5),
        eIdleLight = (1 << 6),
        eBlowoutWindActive = (1 << 7),
        eUseOnOffTime = (1 << 8),
        eIdleLightVolumetric = (1 << 9),
        eIdleLightShadow = (1 << 10),
        eAlwaysFastmode = (1 << 11),
        eFastMode = (1 << 12),
        eIdleObjectParticlesDontStop = (1 << 13),
        eAffectPickDOF = (1 << 14),
        eIdleLightR1 = (1 << 15),
        eBoltEntranceParticles = (1 << 16),
        eUseSecondaryHit = (1 << 17),
        eVisibleByDetector = (1 << 18),
        eSpawnBlowoutArtefacts = (1 << 19),
    };

    u32 m_owner_id;
    u32 m_ttl;
    Flags32 m_zone_flags;

    //maximum charge force of the zone
    float m_fMaxPower;
    //Force of permanent small demadge (for fire and poisonous mines)
    float m_fSecondaryHitPower;

    //Linear extinct ratio according to distance
    float m_fAttenuation;
    //% impact of area that will be physically pulsed
    float m_fHitImpulseScale;
    //The size of the radius as a percentage of the original,
    //where the zone operates
    float m_fEffectiveRadius;

    //Type of hit
    ALife::EHitType m_eHitTypeBlowout;

    EZoneState m_eZoneState;

    //Current time of stay of the zone in a certain condition
    int m_iStateTime;
    int m_iPreviousStateTime;

    u32 m_TimeToDisable;
    u32 m_TimeToEnable;
    u32 m_TimeShift;
    u32 m_StartTime;

    //A array with times how much each state should
    //length (if 0 then instantaneous -1 is infinity,
    //-2 - not at all)
    typedef svector<int, eZoneStateMax> StateTimeSVec;
    StateTimeSVec m_StateTime;

    virtual void SwitchZoneState(EZoneState new_state);
    virtual void OnStateSwitch(EZoneState new_state);
    virtual void CheckForAwaking();
    //Treatment of the area in different states
    virtual bool IdleState();
    virtual bool AwakingState();
    virtual bool BlowoutState();
    virtual bool AccumulateState();

    virtual void UpdateSecondaryHit(){};

    virtual bool Enable();
    virtual bool Disable();
    void UpdateOnOffState();
    virtual void GoEnabledState();
    virtual void GoDisabledState();

public:
    bool IsEnabled() { return m_eZoneState != eZoneStateDisabled; };
    void ZoneEnable();
    void ZoneDisable();
    EZoneState ZoneState() { return m_eZoneState; }

protected:
    //Impact of the zone on the site
    virtual void Affect(SZoneObjectInfo* O) {}
    //Act on all objects in the zone
    void AffectObjects();

    u32 m_dwAffectFrameNum;

    //parameters for release, with what delay
    //include effects and logic
    u32 m_dwBlowoutParticlesTime;
    u32 m_dwBlowoutLightTime;
    u32 m_dwBlowoutSoundTime;
    u32 m_dwBlowoutExplosionTime;
    void UpdateBlowout();

    //wind
    u32 m_dwBlowoutWindTimeStart;
    u32 m_dwBlowoutWindTimePeak;
    u32 m_dwBlowoutWindTimeEnd;
    //Wind strength (increase current) (0.1) when an actor enters the anomaly
    float m_fBlowoutWindPowerMax;
    float m_fStoreWindPower;

    void StartWind();
    void StopWind();
    void UpdateWind();

    //The time over which the zone ceases to react
    //a dead object (-1 if not specified)
    int m_iDisableHitTime;
    //The same for small objects.
    int m_iDisableHitTimeSmall;
    int m_iDisableIdleTime;

    ////////////////////////////////
    // The names of the area &apos; s members
    //normal state of the zone
    shared_str m_sIdleParticles;
    //Release of the zone
    shared_str m_sBlowoutParticles;
    BOOL m_bBlowoutOnce;
    shared_str m_sAccumParticles;
    shared_str m_sAwakingParticles;

    //the appearance of a large and small object in the zone
    shared_str m_sEntranceParticlesSmall;
    shared_str m_sEntranceParticlesBig;
    //Shooting of a large and small object in the zone
    shared_str m_sHitParticlesSmall;
    shared_str m_sHitParticlesBig;
    //location of the large and small object in the zone
    shared_str m_sIdleObjectParticlesSmall;
    shared_str m_sIdleObjectParticlesBig;
    shared_str m_sBoltEntranceParticles;

    ref_sound m_idle_sound;
    ref_sound m_awaking_sound;
    ref_sound m_accum_sound;
    ref_sound m_blowout_sound;
    ref_sound m_hit_sound;
    ref_sound m_entrance_sound;

    //object of the regular state of the zone
    CParticlesObject* m_pIdleParticles;

    //////////////////////////////
    //Illumination of the anomaly

    //idle state illumination
    ref_light m_pIdleLight;
    Fcolor m_IdleLightColor;
    float m_fIdleLightRange;
    float m_fIdleLightRangeDelta;
    float m_fIdleLightHeight;
    CLAItem* m_pIdleLAnim;

    void StartIdleLight();
    void StopIdleLight();
    void UpdateIdleLight();

    //Emission lighting
    ref_light m_pLight;
    float m_fLightRange;
    Fcolor m_LightColor;
    float m_fLightTime;
    float m_fLightTimeLeft;
    float m_fLightHeight;

    void StartBlowoutLight();
    void StopBlowoutLight();
    void UpdateBlowoutLight();

    //A list of inside-area floorings
    using OBJECT_INFO_VEC = xr_vector<SZoneObjectInfo>;
    OBJECT_INFO_VEC m_ObjectInfoMap;

    void CreateHit(u16 id_to, u16 id_from, const Fvector& hit_dir, float hit_power, s16 bone_id,
        const Fvector& pos_in_bone, float hit_impulse, ALife::EHitType hit_type);

    virtual void Hit(SHit* pHDS);

    //for the visualization of the zone
    virtual void PlayIdleParticles(bool bIdleLight = true);
    virtual void StopIdleParticles(bool bIdleLight = true);
    void PlayAccumParticles();
    void PlayAwakingParticles();
    void PlayBlowoutParticles();
    void PlayEntranceParticles(CGameObject* pObject);
    void PlayBulletParticles(Fvector& pos);
    void PlayBoltEntranceParticles();

    void PlayHitParticles(CGameObject* pObject);

    void PlayObjectIdleParticles(CGameObject* pObject);
    void StopObjectIdleParticles(CGameObject* pObject);

    virtual bool IsVisibleForZones() { return false; }

    //update if the area is moved
    virtual void OnMove();
    Fvector m_vPrevPos;
    u32 m_dwLastTimeMoved;

    //visibility of the area by detector
public:
    bool VisibleByDetector() const
    {
        return m_zone_flags.test(eVisibleByDetector);
    }

    //////////////////////////////////////////////////////////////////////////
    // Artifact list
protected:
    //Artifact birth in the area, at the time of its activation
    //and its accession to the zone
    void BornArtefact();
    //Artefacts released from the zone
    void ThrowOutArtefact(CArtefact* pArtefact);

    void PrefetchArtefacts() const;
    void SpawnArtefact() const;

protected:
    xr_vector<CArtefact*> m_SpawnedArtefacts;

    //Probability of an artifact flashing in a single
    //Anomalia activation
    float m_fArtefactSpawnProbability;
    //Pulse of the artifact out of the zone
    float m_fThrowOutPower;
    //height above the centre of the area where the artifact will appear
    float m_fArtefactSpawnHeight;

    //The name of the members that are lost during and at the time of the artifact &apos; s birth
    shared_str m_sArtefactSpawnParticles;
    //The sound of the birth of the artifact
    ref_sound m_ArtefactBornSound;

    struct ARTEFACT_SPAWN
    {
        shared_str section;
        float      probability;
    };

    xr_vector<ARTEFACT_SPAWN> m_ArtefactSpawn;

    //Distance from Zone to Current Actor
    float m_fDistanceToCurEntity;

protected:
    u32 m_ef_anomaly_type;
    u32 m_ef_weapon_type;

public:
    void CalcDistanceTo(const Fvector& P, float& dist, float& radius);
    virtual u32 ef_anomaly_type() const;
    virtual u32 ef_weapon_type() const;
    virtual bool register_schedule() const { return true; }
    // optimization FAST/SLOW mode
public:
    virtual bool AlwaysTheCrow();
    void o_switch_2_fast();
    void o_switch_2_slow();

    // Lain: added
private:
    virtual bool light_in_slow_mode() { return true; }
};
