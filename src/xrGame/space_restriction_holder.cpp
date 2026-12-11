////////////////////////////////////////////////////////////////////////////
//	Module 		: space_restriction_holder.cpp
//	Created 	: 17.08.2004
//  Modified 	: 27.08.2004
//	Author		: Dmitriy Iassenev
//	Description : Space restriction holder
////////////////////////////////////////////////////////////////////////////

#include "StdAfx.h"
#include "space_restriction_holder.h"
#include "Common/object_broker.h"
#include "space_restrictor.h"
#include "space_restriction_bridge.h"
#include "space_restriction_shape.h"
#include "space_restriction_composition.h"
#include "restriction_space.h"
#include <string_view>

CSpaceRestrictionHolder::~CSpaceRestrictionHolder() { clear(); }
void CSpaceRestrictionHolder::clear()
{
    // Compositions hold intrusive references to other bridges in this map.
    // Drop those references while every bridge is still alive.
    for (const auto& entry : m_restrictions)
        entry.second->object().release_dependencies();
    delete_data(m_restrictions);
    m_default_out_restrictions = "";
    m_default_in_restrictions = "";
}

shared_str CSpaceRestrictionHolder::normalize_string(shared_str space_restrictors)
{
    if (!xr_strlen(space_restrictors))
        return "";

    std::string_view remaining(space_restrictors.c_str());
    auto comma = remaining.find(',');
    if (comma == std::string_view::npos)
        return space_restrictors;

    xr_vector<std::string_view> names;
    do
    {
        names.push_back(remaining.substr(0, comma));
        remaining.remove_prefix(comma + 1);
        comma = remaining.find(',');
    } while (comma != std::string_view::npos);
    names.push_back(remaining);
    std::sort(names.begin(), names.end());

    xr_string normalized;
    normalized.reserve(xr_strlen(space_restrictors));
    normalized.append(names.front().data(), names.front().size());
    for (size_t i = 1; i < names.size(); ++i)
    {
        normalized.push_back(',');
        normalized.append(names[i].data(), names[i].size());
    }
    return normalized.c_str();
}

SpaceRestrictionHolder::CBaseRestrictionPtr CSpaceRestrictionHolder::restriction(shared_str space_restrictors)
{
    if (!xr_strlen(space_restrictors))
        return (0);

    space_restrictors = normalize_string(space_restrictors);

    RESTRICTIONS::const_iterator I = m_restrictions.find(space_restrictors);
    if (I != m_restrictions.end())
        return ((*I).second);

    collect_garbage();

    CSpaceRestrictionBase* composition = xr_new<CSpaceRestrictionComposition>(this, space_restrictors);
    CSpaceRestrictionBridge* bridge = xr_new<CSpaceRestrictionBridge>(composition);
    m_restrictions.insert(std::make_pair(space_restrictors, bridge));
    return (bridge);
}

void CSpaceRestrictionHolder::register_restrictor(
    CSpaceRestrictor* space_restrictor, const RestrictionSpace::ERestrictorTypes& restrictor_type)
{
    string4096 m_temp_string;
    shared_str space_restrictors = space_restrictor->cName();
    if (restrictor_type != RestrictionSpace::eDefaultRestrictorTypeNone)
    {
        shared_str *temp = 0, temp1;
        if (restrictor_type == RestrictionSpace::eDefaultRestrictorTypeOut)
            temp = &m_default_out_restrictions;
        else if (restrictor_type == RestrictionSpace::eDefaultRestrictorTypeIn)
            temp = &m_default_in_restrictions;
        else
            NODEFAULT;
        temp1 = *temp;

        if (xr_strlen(*temp) && xr_strlen(space_restrictors))
            strconcat(sizeof(m_temp_string), m_temp_string, (*temp).c_str(), ",", space_restrictors.c_str());
        else
            strconcat(sizeof(m_temp_string), m_temp_string, (*temp).c_str(), space_restrictors.c_str());

        *temp = normalize_string(m_temp_string);

        if (xr_strcmp(*temp, temp1))
            on_default_restrictions_changed();
    }

    CSpaceRestrictionShape* shape =
        xr_new<CSpaceRestrictionShape>(space_restrictor, restrictor_type != RestrictionSpace::eDefaultRestrictorTypeNone);
    RESTRICTIONS::iterator I = m_restrictions.find(space_restrictors);
    if (I == m_restrictions.end())
    {
        CSpaceRestrictionBridge* bridge = xr_new<CSpaceRestrictionBridge>(shape);
        m_restrictions.insert(std::make_pair(space_restrictors, bridge));
        return;
    }

    (*I).second->change_implementation(shape);
}

bool try_remove_string(shared_str& search_string, const shared_str& string_to_search)
{
    bool found = false;
    string256 temp;
    string4096 temp1;
    *temp1 = 0;
    for (int i = 0, j = 0, n = _GetItemCount(search_string.c_str()); i < n; ++i, ++j)
    {
        if (xr_strcmp(string_to_search, _GetItem(search_string.c_str(), i, temp)))
        {
            if (j)
                xr_strcat(temp1, ",");
            xr_strcat(temp1, temp);
            continue;
        }

        found = true;
        --j;
    }

    if (!found)
        return (false);

    search_string = temp1;
    return (true);
}

void CSpaceRestrictionHolder::unregister_restrictor(CSpaceRestrictor* space_restrictor)
{
    shared_str restrictor_id = space_restrictor->cName();
    RESTRICTIONS::iterator I = m_restrictions.find(restrictor_id);
    VERIFY(I != m_restrictions.end());

    CSpaceRestrictionBridge* bridge = (*I).second;
    CSpaceRestrictionBase* composition = xr_new<CSpaceRestrictionComposition>(this, restrictor_id);
    bridge->change_implementation(composition);
    // Clients may look up this ID again while default restrictions are updated.
    // Existing handles and new lookups must see the same bridge.
    if (try_remove_string(m_default_out_restrictions, restrictor_id) ||
        try_remove_string(m_default_in_restrictions, restrictor_id))
        on_default_restrictions_changed();

    collect_garbage();
}

IC void CSpaceRestrictionHolder::collect_garbage()
{
    RESTRICTIONS::iterator I = m_restrictions.begin(), J;
    RESTRICTIONS::iterator E = m_restrictions.end();
    for (; I != E;)
    {
        if (!(*I).second->shape() && (*I).second->released() &&
            (Device.dwTimeGlobal >= (*I).second->m_last_time_dec + TIME_TO_REMOVE_GARBAGE))
        {
            J = I;
            ++I;
            xr_delete((*J).second);
            m_restrictions.erase(J);
        }
        else
            ++I;
    }
}
