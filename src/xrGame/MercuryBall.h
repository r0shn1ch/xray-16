///////////////////////////////////////////////////////////////
// MercuryBall.h
// MercuryBall is a spilling and puncturing ball
// Rolling from place to place
///////////////////////////////////////////////////////////////

#pragma once
#include "Artefact.h"

class CMercuryBall : public CArtefact
{
private:
    typedef CArtefact inherited;

public:
    CMercuryBall(void);
    virtual ~CMercuryBall(void);

    virtual void Load(LPCSTR section);

protected:
    virtual void UpdateCLChild();

    //time of the last update of the ball behaviour
    ALife::_TIME_ID m_timeLastUpdate;
    //Time between ramps
    ALife::_TIME_ID m_timeToUpdate;

    //The ball &apos; s rolling pulse range
    float m_fImpulseMin;
    float m_fImpulseMax;
};

/*

#pragma once
#include "GameObject.h"
#include "PhysicsShell.h"

///////////////////////////////////////////////////////////////////////////////////////////////////
// Mercury ball
// It shows up after it's out, it doesn't last long, then it's gone.
// Prices: 50 to 200 roubles, depending on size
// Specifics: Dangerous abnormal education, stored only in a secure container,
// For example, in the capsule R1.
class CMercuryBall : public CGameObject {
typedef	CGameObject	inherited;
public:
    CMercuryBall(void);
    virtual ~CMercuryBall(void);

    virtual void OnH_A_Chield();
    virtual void OnH_B_Independent(bool just_before_destroy);


    virtual BOOL			net_Spawn			(CSE_Abstract* DC);
};
*/
