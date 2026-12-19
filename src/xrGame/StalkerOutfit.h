///////////////////////////////////////////////////////////////
// StalkerOutfit.cpp
// StalkerOutfit is a stalker's protective suit.
///////////////////////////////////////////////////////////////

#pragma once

#include "CustomOutfit.h"

class CStalkerOutfit : public CCustomOutfit
{
protected:
    using inherited = CCustomOutfit;

private:
    DECLARE_SCRIPT_REGISTER_FUNCTION(CGameObject);
};
