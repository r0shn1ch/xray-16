///////////////////////////////////////////////////////////////
// InfoDocument.h
// InfoDocument - a document containing the narrative information
///////////////////////////////////////////////////////////////

#pragma once

#include "inventory_item_object.h"
#include "InfoPortionDefs.h"

class CInfoDocument : public CInventoryItemObject
{
private:
    typedef CInventoryItemObject inherited;

public:
    CInfoDocument();

    virtual bool net_Spawn(CSE_Abstract* DC);
    virtual void Load(LPCSTR section);
    virtual void net_Destroy();
    virtual void shedule_Update(u32 dt);
    virtual void UpdateCL();

    virtual void OnH_A_Chield();
    virtual void OnH_B_Independent(bool just_before_destroy);

protected:
    //index of the information contained in the document
    shared_str m_Info;
};
