#pragma once

#include "Weapon.h"
#include "HudSound.h"
#include "ai_sounds.h"

class ENGINE_API CMotionDef;

//the size of the turn is considered infinity
//We're gonna stop shooting unless we run out of ammo.
#define WEAPON_ININITE_QUEUE -1

class CWeaponMagazined : public CWeapon
{
private:
    typedef CWeapon inherited;

protected:
    //Current shot sound
    shared_str m_sSndShotCurrent;

    //additional information on the silencer
    LPCSTR m_sSilencerFlameParticles;
    LPCSTR m_sSilencerSmokeParticles;

    ESoundTypes m_eSoundShow;
    ESoundTypes m_eSoundHide;
    ESoundTypes m_eSoundShot;
    ESoundTypes m_eSoundEmptyClick;
    ESoundTypes m_eSoundReload;
    ESoundTypes m_eSoundReloadEmpty;
    ESoundTypes m_eSoundReloadMisfire;

    bool m_sounds_enabled;
    // General
    //Recosting time frame UpdateSounds
    u32 dwUpdateSounds_Frame;

protected:
    virtual void OnMagazineEmpty();

    virtual void switch2_Idle();
    virtual void switch2_Fire();
    virtual void switch2_Empty();
    virtual void switch2_Reload();
    virtual void switch2_Hiding();
    virtual void switch2_Hidden();
    virtual void switch2_Showing();

    virtual void OnShot();

    virtual void OnEmptyClick();

    virtual void OnAnimationEnd(u32 state);
    virtual void OnStateSwitch(u32 S, u32 oldState);

    virtual void UpdateSounds();

    bool TryReload();

protected:
    virtual void ReloadMagazine();
    void ApplySilencerKoeffs();
    void ResetSilencerKoeffs();

    virtual void state_Fire(float dt);
    virtual void state_MagEmpty(float dt);
    virtual void state_Misfire(float dt);

public:
    CWeaponMagazined(ESoundTypes eSoundType = SOUND_TYPE_WEAPON_SUBMACHINEGUN);
    virtual ~CWeaponMagazined();

    virtual void Load(LPCSTR section);
    void LoadSilencerKoeffs();
    virtual CWeaponMagazined* cast_weapon_magazined() { return this; }
    virtual void SetDefaults();
    virtual void FireStart();
    virtual void FireEnd();
    virtual void Reload();

    virtual void UpdateCL();
    virtual void net_Destroy();
    virtual void net_Export(NET_Packet& P);
    virtual void net_Import(NET_Packet& P);

    virtual void OnH_A_Chield();

    virtual bool Attach(PIItem pIItem, bool b_send_event);
    virtual bool Detach(const char* item_section_name, bool b_spawn_item);
    bool DetachScope(const char* item_section_name, bool b_spawn_item);
    virtual bool CanAttach(PIItem pIItem);
    virtual bool CanDetach(const char* item_section_name);

    virtual void InitAddons();

    virtual bool Action(u16 cmd, u32 flags);
    bool IsAmmoAvailable();
    virtual void UnloadMagazine(bool spawn_ammo = true);

    virtual bool GetBriefInfo(II_BriefInfo& info);

public:
    virtual bool SwitchMode();
    virtual bool SingleShotMode() { return 1 == m_iQueueSize; }
    virtual void SetQueueSize(int size);
    IC int GetQueueSize() const { return m_iQueueSize; };
    virtual bool StopedAfterQueueFired() { return m_bStopedAfterQueueFired; }
    virtual void StopedAfterQueueFired(bool value) { m_bStopedAfterQueueFired = value; }
    virtual float GetFireDispersion(float cartridge_k, bool for_crosshair = false);

protected:
    //maximum size of line to be shot at
    int m_iQueueSize;
    //Number of actually fired rounds
    int m_iShotNum;
    //After which time the bullet, when the shooting is continuous, starts the return (made for Abakan)
    int m_iBaseDispersionedBulletsCount;
    //Explosion rate of rounds not affected by impact (made because of Abakan)
    float m_fBaseDispersionedBulletsSpeed;
    //Flight speed of the remaining rounds
    float m_fOldBulletSpeed;
    Fvector m_vStartPos, m_vStartDir;
    //The flag that we stopped after we fired.
    //Exactly as many rounds as was given in m_iQuueSize
    bool m_bStopedAfterQueueFired;
    //The flag that at least one shot we have to make.
    //(even if they pulled the trigger very quickly and called FireEnd)
    bool m_bFireSingleShot;
    //Shooting regimes
    bool m_bHasDifferentFireModes;
    xr_vector<s8> m_aFireModes;
    int m_iCurFireMode;
    int m_iPrefferedFireMode;

    //The variable blocks the use
    //Different types of ammunition only
    bool m_bLockType;

public:
    virtual void OnZoomIn();
    virtual void OnZoomOut();
    void OnNextFireMode();
    void OnPrevFireMode();
    bool HasFireModes() { return m_bHasDifferentFireModes; }

    int GetCurrentFireMode() override
    {
        //AVO: fixed crash due to original GSC assumption that CWeaponMagazined will always have firemodes specified in configs.
        if (HasFireModes())
            return m_aFireModes[m_iCurFireMode];
        return 1;
    }

    virtual void save(NET_Packet& output_packet);
    virtual void load(IReader& input_packet);

protected:
    virtual bool install_upgrade_impl(LPCSTR section, bool test);

    virtual bool AllowFireWhileWorking() { return false; }
    //Virtual HUD Animation Functions
    virtual void PlayAnimShow();
    virtual void PlayAnimHide();
    virtual void PlayAnimReload();
    virtual void PlayAnimIdle();
    virtual void PlayAnimShoot();
    virtual void PlayReloadSound();
    virtual void PlayAnimAim();

    virtual int ShotsFired() { return m_iShotNum; }
    virtual float GetWeaponDeterioration();

    virtual void FireBullet(const Fvector& pos, const Fvector& dir, float fire_disp, const CCartridge& cartridge,
        u16 parent_id, u16 weapon_id, bool send_hit);

    //AVO: for custom added sounds check if sound exists
    bool WeaponSoundExist(pcstr section, pcstr sound_name) const;

    //Alundaio: LAYERED_SND_SHOOT
    HUD_SOUND_COLLECTION_LAYERED m_layered_sounds;
    //-Alundaio

private:
    DECLARE_SCRIPT_REGISTER_FUNCTION(CWeapon);
};
