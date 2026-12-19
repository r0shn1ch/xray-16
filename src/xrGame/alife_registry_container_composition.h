////////////////////////////////////////////////////////////////////////////
//	Module 		: alife_registry_container_composition.h
//	Created 	: 01.07.2004
//  Modified 	: 01.07.2004
//	Author		: Dmitriy Iassenev
//	Description : ALife registry container class, composition of the registries
////////////////////////////////////////////////////////////////////////////

#pragma once

#include "InfoPortionDefs.h"
#include "PdaMsg.h"
#include "encyclopedia_article_defs.h"

#include "character_info_defs.h"
#include "relation_registry_defs.h"

#include "GameTaskDefs.h"
#include "game_news.h"
#include "map_location_defs.h"

#include "actor_statistic_defs.h"

#pragma warning(push)
#pragma warning(disable : 4005)

template <typename _index_type, typename _data_type>
class CALifeAbstractRegistry;

    //For all characters, those portions of information they remember.
    typedef CALifeAbstractRegistry<u16, KNOWN_INFO_VECTOR> CInfoPortionRegistry;
add_to_registry_type_list(CInfoPortionRegistry)
#define info_portions define_constant(CInfoPortionRegistry)
#undef registry_type_list
#define registry_type_list save_registry_type_list(CInfoPortionRegistry)

    //For all characters, relationships with other characters
    typedef CALifeAbstractRegistry<u16, RELATION_DATA> CRelationRegistry;
add_to_registry_type_list(CRelationRegistry)
#define character_relations define_constant(CRelationRegistry)
#undef registry_type_list
#define registry_type_list save_registry_type_list(CRelationRegistry)

//For actors with a list of characters to talk to.
typedef CALifeAbstractRegistry<u16, TALK_CONTACT_VECTOR> CKnownContactsRegistry;
add_to_registry_type_list(CKnownContactsRegistry)
#define known_contacts define_constant(CKnownContactsRegistry)
#undef registry_type_list
#define registry_type_list save_registry_type_list(CKnownContactsRegistry)

//List of encyclopedia articles that the actor knows
typedef CALifeAbstractRegistry<u16, ARTICLE_VECTOR> CEncyclopediaRegistry;
add_to_registry_type_list(CEncyclopediaRegistry)
#define encyclopedia_articles define_constant(CEncyclopediaRegistry)
#undef registry_type_list
#define registry_type_list save_registry_type_list(CEncyclopediaRegistry)

    //The list of news received by the actor consists of the news of simulations and stories (scripted)
    typedef CALifeAbstractRegistry<u16, GAME_NEWS_VECTOR> CGameNewsRegistry;
add_to_registry_type_list(CGameNewsRegistry)
#define game_news define_constant(CGameNewsRegistry)
#undef registry_type_list
#define registry_type_list save_registry_type_list(CGameNewsRegistry)

    //List of characters already involved in the game
    typedef CALifeAbstractRegistry<shared_str, int> CSpecificCharacterRegistry;
add_to_registry_type_list(CSpecificCharacterRegistry)
#define specific_characters define_constant(CSpecificCharacterRegistry)
#undef registry_type_list
#define registry_type_list save_registry_type_list(CSpecificCharacterRegistry)

    // map locations for actor
    add_to_registry_type_list(CMapLocationRegistry)
#define map_locations define_constant(CMapLocationRegistry)
#undef registry_type_list
#define registry_type_list save_registry_type_list(CMapLocationRegistry)

    // game tasks for actor
    add_to_registry_type_list(CGameTaskRegistry)
#undef map_locations
#define map_locations define_constant(CGameTaskRegistry)
#undef registry_type_list
#define registry_type_list save_registry_type_list(CGameTaskRegistry)

    // ActorStatistics
    add_to_registry_type_list(CActorStatisticRegistry)
#undef map_locations
#define map_locations define_constant(CActorStatisticRegistry)
#undef registry_type_list
#define registry_type_list save_registry_type_list(CActorStatisticRegistry)

#pragma warning(pop)
