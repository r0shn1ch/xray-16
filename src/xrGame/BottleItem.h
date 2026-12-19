///////////////////////////////////////////////////////////////
// BottleItem.h
// BottleItem is a bottle of beverage that can be broken.
///////////////////////////////////////////////////////////////

#pragma once

#include "FoodItem.h"

class CBottleItem : public CFoodItem
{
private:
    typedef CFoodItem inherited;

public:
    CBottleItem();
    virtual ~CBottleItem();

    virtual void Load(LPCSTR section);

    void OnEvent(NET_Packet& P, u16 type);

    virtual void Hit(SHit* pHDS);

    void BreakToPieces();

protected:
    //Bottle breakers
    shared_str m_sBreakParticles;
    ref_sound sndBreaking;
};
