///////////////////////////////////////////////////////////////
// BlackDrops.h
// BlackDrops - Blackdrops
///////////////////////////////////////////////////////////////

#pragma once
#include "Artefact.h"

class CBlackDrops : public CArtefact
{
private:
    typedef CArtefact inherited;

public:
    CBlackDrops(void);
    virtual ~CBlackDrops(void);

    virtual void Load(LPCSTR section);

protected:
};
