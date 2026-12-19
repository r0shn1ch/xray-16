///////////////////////////////////////////////////////////////
// ThornArtifact.h
// ThornArtefact is an artifact of a bar
///////////////////////////////////////////////////////////////

#pragma once
#include "Artefact.h"

class CThornArtefact : public CArtefact
{
private:
    typedef CArtefact inherited;

public:
    CThornArtefact(void);
    virtual ~CThornArtefact(void);

    virtual void Load(LPCSTR section);

protected:
};
