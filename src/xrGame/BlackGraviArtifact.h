///////////////////////////////////////////////////////////////
// BlackGraviArtifact.h
// BlackGraviArtefact is a gravitational artifact,
// Same as the usual one, but when you get a hit,
///////////////////////////////////////////////////////////////

#pragma once
#include "GraviArtifact.h"
#include "xrEngine/Feel_Touch.h"
#include "PhysicsShellHolder.h"
#include "xrCDB/xr_collide_defs.h"

using GAME_OBJECT_LIST = xr_vector<CPhysicsShellHolder*>;

class CBlackGraviArtefact : public CGraviArtefact, public Feel::Touch
{
private:
    collide::rq_results rq_storage;

private:
    typedef CGraviArtefact inherited;

public:
    CBlackGraviArtefact(void);
    virtual ~CBlackGraviArtefact(void);

    virtual bool net_Spawn(CSE_Abstract* DC);

    virtual void Load(LPCSTR section);

    virtual void Hit(SHit* pHDS);

    virtual void feel_touch_new(IGameObject* O);
    virtual void feel_touch_delete(IGameObject* O);
    virtual bool feel_touch_contact(IGameObject* O);

protected:
    virtual void net_Relcase(IGameObject* O);
    virtual void UpdateCLChild();

    //Gravity strike on all objects within range
    void GraviStrike();

    GAME_OBJECT_LIST m_GameObjectList;

    //where the artifact is activated
    float m_fImpulseThreshold;
    //Artifact range
    float m_fRadius;
    //a pulse transmitted to surrounding objects
    float m_fStrikeImpulse;

    //The flag that the artifact got hit.
    //And now he can make a shot.
    bool m_bStrike;

    shared_str m_sParticleName;
};
