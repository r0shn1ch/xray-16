#pragma once
#include "ai/monsters/state.h"
#include "Grenade.h"

template <typename Object>
class CStateBurerAttackTele : public CState<Object>
{
    static constexpr u32 MAX_TIME_CHECK_FAILURE = 6000;
    //static constexpr float GOOD_DISTANCE_FOR_TELE = 15.f;
    //static constexpr float HEAD_OFFSET_INDOOR = 1.f;
    //static constexpr float HEAD_OFFSET_OUTDOOR = 5.f;

private:
    typedef CState<Object> inherited;

    xr_vector<CPhysicsShellHolder*> tele_objects;
    CPhysicsShellHolder* selected_object;
    xr_vector<IGameObject*> m_nearest;

    u32 time_started;

    enum
    {
        ACTION_TELE_STARTED,
        ACTION_TELE_CONTINUE,
        ACTION_TELE_FIRE,
        ACTION_WAIT_FIRE_END,
        ACTION_COMPLETED,
    } m_action;

public:
    CStateBurerAttackTele(Object* obj);

    virtual void initialize();
    virtual void execute();
    virtual void finalize();
    virtual void critical_finalize();
    virtual void remove_links(IGameObject* object) { inherited::remove_links(object); }
    virtual bool check_start_conditions();
    virtual bool check_completion();

private:
    // Searching for objects for telekinesis
    void FindObjects();

    void HandleGrenades();

    // to fulfil the condition
    void ExecuteTeleContinue();
    void ExecuteTeleFire();

    // Checking if there is any facility under control
    bool IsActiveObjects();

    // Check if telekinesis can start.
    bool CheckTeleStart();
    // Select appropriate objects for telekinesis
    void SelectObjects();

    // internal for FindObjects
    void FindFreeObjects(xr_vector<IGameObject*>& tpObjects, const Fvector& pos);
    void OnGrenadeDestroyed(CGrenade* const grenade);

    void FireAllToEnemy();
    void deactivate();

private:
    TTime m_last_grenade_scan;
    TTime m_anim_end_tick;
    TTime m_end_tick;
    float m_initial_health;
};

#include "burer_state_attack_tele_inline.h"
