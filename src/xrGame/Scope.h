///////////////////////////////////////////////////////////////
// Scope.h
// Scope is a sniper weapon upgrade.
///////////////////////////////////////////////////////////////

#pragma once

#include "inventory_item_object.h"

class CScope final : public CInventoryItemObject
{
protected:
    typedef CInventoryItemObject inherited;

private:
    DECLARE_SCRIPT_REGISTER_FUNCTION(CGameObject);
};
