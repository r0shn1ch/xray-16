//////////////////////////////////////////////////////////////////////
// Inventory_owner_info.h: to work with plot information
//
//////////////////////////////////////////////////////////////////////

#include "pch_script.h"
#include "InventoryOwner.h"
#include "GameObject.h"
#include "xrMessages.h"
#include "ai_space.h"
#include "ai_debug.h"
#include "alife_simulator.h"
#include "alife_registry_container.h"
#include "script_game_object.h"
#include "Level.h"
#include "InfoPortion.h"
#include "alife_registry_wrappers.h"
#include "xrScriptEngine/script_callback_ex.h"
#include "game_object_space.h"

void CInventoryOwner::OnEvent(NET_Packet& P, u16 type)
{
    switch (type)
    {
    case GE_INFO_TRANSFER:
    {
        u16 id;
        shared_str info_id;
        u8 add_info;

        P.r_u16(id); //sender
        P.r_stringZ(info_id); //Number of information received
        P.r_u8(add_info); //Adding or removing information

        if (add_info)
            OnReceiveInfo(info_id);
        else
            OnDisableInfo(info_id);
    }
    break;
    }
}

bool CInventoryOwner::OnReceiveInfo(shared_str info_id) const
{
    VERIFY(info_id.size());
    //Add a entry to the register
    KNOWN_INFO_VECTOR& known_info = m_known_info_registry->registry().objects();
    auto it = std::find_if(known_info.begin(), known_info.end(), CFindByIDPred(info_id));
    if (known_info.end() == it)
        known_info.emplace_back(info_id, Level().GetGameTime());
    else
        return false;

#ifdef DEBUG
    if (psAI_Flags.test(aiInfoPortion))
        Msg("[%s] Received Info [%s]", Name(), info_id.c_str());
#endif

    //Run script callback
    const CGameObject* pThisGameObject = smart_cast<const CGameObject*>(this);
    VERIFY(pThisGameObject);

    //	SCRIPT_CALLBACK_EXECUTE_2(*m_pInfoCallback, pThisGameObject->lua_game_object(), info_index);
    //	pThisGameObject->callback(GameObject::eInventoryInfo)(pThisGameObject->lua_game_object(), *info_id);

    CInfoPortion info_portion;
    info_portion.Load(info_id);

    //start script functions
    info_portion.RunScriptActions(pThisGameObject);

    //Throw out those infoportions that have become irrelevant
    for (const shared_str& name : info_portion.DisableInfos())
        TransferInfo(name, false);

    return true;
}
#ifdef DEBUG
void CInventoryOwner::DumpInfo() const
{
    KNOWN_INFO_VECTOR& known_info = m_known_info_registry->registry().objects();

    Msg("------------------------------------------");
    Msg("Start KnownInfo dump for [%s]", Name());
    auto it = known_info.begin();
    for (int i = 0; it != known_info.end(); ++it, ++i)
    {
        Msg("known info[%d]:%s", i, (*it).info_id.c_str());
    }
    Msg("------------------------------------------");
}
#endif

void CInventoryOwner::OnDisableInfo(shared_str info_id) const
{
    VERIFY(info_id.size());
//Delete the entry from the register

#ifdef DEBUG
    if (psAI_Flags.test(aiInfoPortion))
        Msg("[%s] Disabled Info [%s]", Name(), info_id.c_str());
#endif

    KNOWN_INFO_VECTOR& known_info = m_known_info_registry->registry().objects();

    auto it = std::find_if(known_info.begin(), known_info.end(), CFindByIDPred(info_id));
    if (known_info.end() == it)
        return;
    known_info.erase(it);
}

void CInventoryOwner::TransferInfo(shared_str info_id, bool add_info) const
{
    VERIFY(info_id.size());
    const IGameObject* pThisObject = smart_cast<const IGameObject*>(this);
    VERIFY(pThisObject);

    //Sending a package of information from our PDA with a number.
    NET_Packet P;
    CGameObject::u_EventGen(P, GE_INFO_TRANSFER, pThisObject->ID());
    P.w_u16(pThisObject->ID()); //sender
    P.w_stringZ(info_id); //communication
    P.w_u8(add_info ? 1 : 0); //Add/delete information
    CGameObject::u_EventSend(P);

    CInfoPortion info_portion;
    info_portion.Load(info_id);
    {
        if (add_info)
            OnReceiveInfo(info_id);
        else
            OnDisableInfo(info_id);
    }
}

bool CInventoryOwner::HasInfo(shared_str info_id) const
{
    VERIFY(info_id.size());
    const KNOWN_INFO_VECTOR* known_info = m_known_info_registry->registry().objects_ptr();
    if (!known_info)
        return false;

    if (std::find_if(known_info->begin(), known_info->end(), CFindByIDPred(info_id)) == known_info->end())
        return false;

    return true;
}

bool CInventoryOwner::GetInfo(shared_str info_id, INFO_DATA& info_data) const
{
    VERIFY(info_id.size());
    const KNOWN_INFO_VECTOR* known_info = m_known_info_registry->registry().objects_ptr();
    if (!known_info)
        return false;

    auto it = std::find_if(known_info->cbegin(), known_info->cend(), CFindByIDPred(info_id));
    if (known_info->cend() == it)
        return false;

    info_data = *it;
    return true;
}

