///////////////////////////////////////////////////////////////
// ScientificOutfit.h
// ScientificOutfit is a student's protective suit.
///////////////////////////////////////////////////////////////

#pragma once

#include "CustomOutfit.h"

class CScientificOutfit : public CCustomOutfit
{
private:
    typedef CCustomOutfit inherited;

public:
    CScientificOutfit(void);
    virtual ~CScientificOutfit(void);
};
