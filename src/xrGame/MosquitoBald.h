#pragma once

#include "CustomZone.h"

class CMosquitoBald : public CCustomZone
{
private:
    typedef CCustomZone inherited;

public:
    CMosquitoBald();
    virtual ~CMosquitoBald();

    virtual void Load(LPCSTR section);

    virtual void Affect(SZoneObjectInfo* O);

protected:
    virtual bool BlowoutState();
    virtual void UpdateSecondaryHit();
    //so that blowout can be updated once
    //after the zone was switched to another state
    bool m_bLastBlowoutUpdate;

private:
    DECLARE_SCRIPT_REGISTER_FUNCTION(CGameObject);
};
