///////////////////////////////////////////////////////////////
// GraviArtifact.h
// GraviArtefact is a gravitational artifact, jumps in place
// And it is floating over the earth,
///////////////////////////////////////////////////////////////

#pragma once
#include "Artefact.h"

class CGraviArtefact : public CArtefact
{
private:
    typedef CArtefact inherited;

public:
    CGraviArtefact(void);
    virtual ~CGraviArtefact(void);

    virtual void Load(LPCSTR section);

protected:
    virtual void UpdateCLChild();
    //Artifact parameters
    float m_fJumpHeight;
    float m_fEnergy;
};
