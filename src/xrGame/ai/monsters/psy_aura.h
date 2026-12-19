#pragma once
#include "xrEngine/Feel_Touch.h"
#include "energy_holder.h"

class CBaseMonster;

class CPsyAura : public Feel::Touch, public CEnergyHolder
{
    typedef CEnergyHolder inherited;

    // Field owner
    CBaseMonster* m_object;

    // field radius
    float m_radius;

public:
    CPsyAura();
    virtual ~CPsyAura();

    void init_external(CBaseMonster* obj) { m_object = obj; }
    virtual bool feel_touch_contact(IGameObject* O) { return FALSE; }
    virtual void schedule_update();
    virtual void process_objects_in_aura() {}
    // Field properties
    void set_radius(float R) { m_radius = R; }
    float get_radius() { return m_radius; }
    CBaseMonster* get_object() { return m_object; }
};
