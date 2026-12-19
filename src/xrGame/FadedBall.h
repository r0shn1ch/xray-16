///////////////////////////////////////////////////////////////
// FadedBall.h
// FadedBall is an artifact of a black ball
///////////////////////////////////////////////////////////////

#pragma once
#include "Artefact.h"

class CFadedBall : public CArtefact
{
private:
    typedef CArtefact inherited;

public:
    CFadedBall(void);
    virtual ~CFadedBall(void);

    virtual void Load(LPCSTR section);

protected:
};
