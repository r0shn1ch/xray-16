// Level_Bullet_Manager.h: to support the flight of the bullet along the trajectory
//							All bullets and fragments are transferred here.
//////////////////////////////////////////////////////////////////////

#pragma once

#include "WeaponAmmo.h"
#include "Tracer.h"
#include "xrCDB/xr_collide_defs.h"
#include "xrCommon/xr_vector.h"
#include "xrSound/Sound.h"

//Coefficients and parameters of the holder
struct SBullet_Hit
{
    float power; // power          * cartridge
    float impulse; // impulse        * cartridge
};

//Structure describing the bullet and its properties in flight
struct SBullet
{
    u64 trail_id{};
    u32 init_frame_num; //The frame number on which the bullet was launched
    union
    {
        struct
        {
            u16 ricochet_was : 1; //The bullet ricocheted.
            u16 explosive : 1; // special explosive mode for particles
            u16 allow_tracer : 1;
            u16 allow_ricochet : 1; //Let the ricochet
            u16 allow_sendhit : 1; // statistics
            //.			u16			skipped_frame	: 1	;			// u16 skipped_frame : 1 ; / / pass of first drawing
            u16 aim_bullet : 1; //Stabbed bullet (the first weapon to fly after long silence (1-3 sec))
            u16 magnetic_beam : 1; //Magnetic beam (no deviation after penetration, no drop in speed after
                                   //(broadcasting)
        };
        u16 _storage{};
    } flags;
    u16 bullet_material_idx;

    Fvector bullet_pos; //Current position
    Fvector dir;
    float speed; //Current speed

    u16 parent_id; // ID character who initiated action
    u16 weapon_id; // I.D. of which the bullet was fired

    float fly_dist{}; //The distance the bullet flew
    Fvector tracer_start_position;

    Fvector start_position;
    Fvector start_velocity;
    u32 born_time;
    float life_time{};
    u32 change_rajectory_count;

    //Coefficients and parameters of the holder
    SBullet_Hit hit_param;
    //-------------------------------------------------------------------
    float air_resistance;
    //-------------------------------------------------------------------
    float max_speed; // maxspeed*cartridge
    float max_dist; // maxdist*cartridge
    float material_piercing;
    float armor_piercing;
    float wallmark_size;
    //-------------------------------------------------------------------

    //Type of hit
    ALife::EHitType hit_type;
    //---------------------------------
    u32 m_dwID;
    //---------------------------------
    u16 targetID{};
    u8 m_u8ColorID;
    //---------------------------------
    bool density_mode{};
    float density;
    Fvector begin_density;

    ref_sound m_whine_snd;
    ref_sound m_mtl_snd;

    [[nodiscard]]
    bool operator==(const u32 id) const { return id == m_dwID; }

public:
    SBullet(const Fvector& position, const Fvector& direction, float starting_speed, float power,
        float impulse, u16 sender_id, u16 sendersweapon_id, ALife::EHitType e_hit_type, float maximum_distance,
        const CCartridge& cartridge, float const air_resistance_factor, bool SendHit, int iShotNum = 0);

    [[nodiscard]]
    bool CanBeRenderedNow() const { return Device.dwFrame > init_frame_num; }
};

class CLevel;

class CBulletManager
{
    static float const parent_ignore_distance;

    collide::rq_results rq_storage;
    collide::rq_results m_rq_results;

    friend CLevel;

    enum EventType
    {
        EVENT_HIT = u8(0),
        EVENT_REMOVE,

        EVENT_DUMMY = u8(-1),
    };
    struct _event
    {
        EventType Type;
        BOOL dynamic;
        BOOL Repeated; // Sequential re-entry into a dynamic object
        SBullet_Hit hit_result;
        SBullet bullet;
        Fvector normal;
        Fvector point;
        collide::rq_result R;
        u16 tgt_material;

        _event(EventType t, const SBullet& b) : Type(t), bullet(b) {}
    };
    static void CalculateNewVelocity(Fvector& dest_new_vel, Fvector const& old_velocity, float ar, float life_time);

protected:
    xr_vector<ref_sound> m_WhineSounds;
    xr_vector<shared_str> m_ExplodeParticles;

    //List of bullets currently at level
    //.	Lock		m_Lock				;

    xr_vector<SBullet> m_Bullets; // working set, locked
    xr_vector<SBullet> m_BulletsRendered; // copy for rendering
    xr_vector<_event> m_Events;

#ifdef DEBUG
    std::thread::id m_thread_id;

    typedef xr_vector<Fvector> BulletPoints;
    BulletPoints m_bullet_points;
#endif // #ifdef DEBUG

    //Drawing of tracks from bullets
    CTracer tracers;

    //Minimum speed at which the bullet is still counted
    static float m_fMinBulletSpeed;

    float m_fHPMaxDist;

    //constant G
    float m_fGravityConst;
    //air resistance, percentage of speed taken
    //Bullet flight
    float m_fAirResistanceK;
    // How many percent of the energy will lose a bullet in a collision with a material (in the event of a drop at right angles)
    float m_fCollisionEnergyMin;
    //How many percent of the energy will get to the bullet in any collision?
    float m_fCollisionEnergyMax;

    //Traffic diagram parameters
    float m_fTracerWidth;
    float m_fTracerLengthMax;
    float m_fTracerLengthMin;

protected:
    void PlayWhineSound(SBullet* bullet, IGameObject* object, const Fvector& pos);
    void PlayExplodePS(const Fmatrix& xf);
    //The object &apos; s whale processing function
    static bool test_callback(const collide::ray_defs& rd, IGameObject* object, LPVOID params);
    static bool firetrace_callback(collide::rq_result& result, LPVOID params);

    // Deffer event
    void RegisterEvent(EventType Type, BOOL _dynamic, SBullet* bullet, const Fvector& end_point, collide::rq_result& R,
        u16 target_material);

    //dynamic object hit
    void DynamicObjectHit(_event& E);

    //static object hit
    void StaticObjectHit(_event& E);

    //Any object hit, output pulse and force transmitted by a bullet to an object
    bool ObjectHit(SBullet_Hit* hit_res, SBullet* bullet, const Fvector& end_point, collide::rq_result& R,
        u16 target_material, Fvector& hit_normal);
    //mark on the affected object
    void FireShotmark(SBullet* bullet, const Fvector& vDir, const Fvector& vEnd, collide::rq_result& R,
        u16 target_material, const Fvector& vNormal, bool ShowMark = true);
    //the bullet's miscalculation for a certain period of time
    //It's assumed that the bullet is moving straight in this area.
    //and evenly, and after miscalculation also changes the current
    //speed and position, taking into account gravity and wind
    //We return the line if the bullet continues to fly.
    bool trajectory_check_error(Fvector& previous_position, collide::rq_results& rq_storage, SBullet& bullet,
        float& low, float& high, Fvector const& gravity, float const air_resistance);
    void add_bullet_point(Fvector const& start_position, Fvector& previous_position, Fvector const& start_velocity,
        Fvector const& gravity, float const ait_resistance, float const current_time);
    bool process_bullet(collide::rq_results& rq_storage, SBullet& bullet, float delta_time);
    void UpdateWorkload();

public:
    CBulletManager();
    virtual ~CBulletManager();

    void Load();
    void Clear();
    void AddBullet(const Fvector& position, const Fvector& direction, float starting_speed, float power,
        float impulse, u16 sender_id, u16 sendersweapon_id, ALife::EHitType e_hit_type,
        float maximum_distance, const CCartridge& cartridge, float const air_resistance_factor, bool SendHit,
        bool AimBullet = false, int iShotNum = 0);

    void CommitEvents(); // @ the start of frame
    void CommitRenderSet(); // @ the end of frame
    void Render();
};

struct bullet_test_callback_data
{
    Fvector collide_position;
    SBullet* pBullet;
    float collide_time;
#if 1 // def DEBUG
    float high_time;
#endif // #ifdef DEBUG
};
