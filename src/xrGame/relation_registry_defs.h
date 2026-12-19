//////////////////////////////////////////////////////////////////////////
// regulation_registry_defs.h: character-to-person data repository
//								to other characters
//////////////////////////////////////////////////////////////////////////

#pragma once

#include "Common/object_interfaces.h"

//Structure describing the relationship of one character to another or to a grouping
struct SRelation
{
    SRelation();
    ~SRelation();
    CHARACTER_GOODWILL Goodwill() const { return m_iGoodwill; };
    void SetGoodwill(CHARACTER_GOODWILL new_goodwill) { m_iGoodwill = new_goodwill; };
private:
    //favors
    CHARACTER_GOODWILL m_iGoodwill;
};

using PERSONAL_RELATION_MAP = xr_map<u16, SRelation>;
using COMMUNITY_RELATION_MAP = xr_map<CHARACTER_COMMUNITY_INDEX, SRelation>;

//structure, exists for every character in the game.
struct RELATION_DATA : public ISerializable
{
    virtual void clear();

    virtual void load(IReader&);
    virtual void save(IWriter&);

    //personal relationships
    PERSONAL_RELATION_MAP personal;
    //Relations with factions
    COMMUNITY_RELATION_MAP communities;
};
