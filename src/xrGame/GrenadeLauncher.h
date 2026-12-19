///////////////////////////////////////////////////////////////
// GrenadeLauncher.h
// GrenadeLauncher is a rocket-propelled rocket-propelled weapon
///////////////////////////////////////////////////////////////

#pragma once
#include "inventory_item_object.h"

class CGrenadeLauncher : public CInventoryItemObject
{
private:
    typedef CInventoryItemObject inherited;

public:
    CGrenadeLauncher(void);
    virtual ~CGrenadeLauncher(void);

    virtual bool net_Spawn(CSE_Abstract* DC);
    virtual void Load(LPCSTR section);
    virtual void net_Destroy();

    virtual void OnH_A_Chield();
    virtual void OnH_B_Independent(bool just_before_destroy);

    virtual void UpdateCL();

    float GetGrenadeVel() { return m_fGrenadeVel; }
protected:
    //Launch speed of the rocket-propelled grenade
    float m_fGrenadeVel;
};
