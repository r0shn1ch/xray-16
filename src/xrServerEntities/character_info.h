//////////////////////////////////////////////////////////////////////////
// character_info.h template to present abstract song
//
//////////////////////////////////////////////////////////////////////////

#pragma once

#include "character_info_defs.h"
#include "shared_data.h"
#include "xml_str_id_loader.h"

#ifndef AI_COMPILER
#include "specific_character.h"
#endif

#include "PhraseDialogDefs.h"
#include "character_community.h"
#include "character_rank.h"
#include "character_reputation.h"

class NET_Packet;
class CSE_ALifeTraderAbstract;

//////////////////////////////////////////////////////////////////////////
// SCharacterProfile: character profile data
//////////////////////////////////////////////////////////////////////////
struct SCharacterProfile : CSharedResource
{
    //If specified, this is the profile selected,
    //Otherwise, you're looking for an accident that's satisfied with the pattern.
    shared_str m_CharacterId;

    //The required character parameters
    CHARACTER_CLASS m_Class;
    CHARACTER_RANK_VALUE m_Rank;
    CHARACTER_REPUTATION_VALUE m_Reputation;
};

class CInventoryOwner;
class CSE_ALifeTraderAbstract;

class CCharacterInfo : public CSharedClass<SCharacterProfile, shared_str, false>, public CXML_IdToIndex<CCharacterInfo>
{
private:
    typedef CSharedClass<SCharacterProfile, shared_str, false> inherited_shared;
    typedef CXML_IdToIndex<CCharacterInfo> id_to_index;

    friend id_to_index;
    friend CInventoryOwner;
    friend CSE_ALifeTraderAbstract;

public:
    virtual void Load(shared_str id);

    void load(IReader&);
    void save(NET_Packet&);

    //Initialization of the profile implies
    //loading of the corresponding CSPECICCharacter, by
    //the specified index
    void Init(CSE_ALifeTraderAbstract* trader);
    void InitSpecificCharacter(shared_str new_id);

protected:
    const SCharacterProfile* data() const
    {
        VERIFY(inherited_shared::get_sd());
        return inherited_shared::get_sd();
    }
    SCharacterProfile* data()
    {
        VERIFY(inherited_shared::get_sd());
        return inherited_shared::get_sd();
    }

    static void InitXmlIdToIndex();

    //load from XML file
    virtual void load_shared(LPCSTR);

    //Upload profile index
    shared_str m_ProfileId;

    //The index of a particular character, which
    //is used in this copy of the class
    shared_str m_SpecificCharacterId;

    shared_str m_StartDialog;

    //up-to-date character-specific information
    CSpecificCharacter m_SpecificCharacter;

public:
    shared_str Profile() const;
    LPCSTR Name() const;
    shared_str Bio() const;

    const CHARACTER_COMMUNITY& Community() const { return m_CurrentCommunity; }
    const CHARACTER_RANK& Rank() const { return m_CurrentRank; }
    const CHARACTER_REPUTATION& Reputation() const { return m_CurrentReputation; }
    float Sympathy() const { return m_Sympathy; }
    void SetSympathy(float sympathy) { m_Sympathy = sympathy; }
    //only available at InventoryOnner
protected:
    void SetRank(CHARACTER_RANK_VALUE rank);
    void SetReputation(CHARACTER_REPUTATION_VALUE reputation);
    void SetCommunity(CHARACTER_COMMUNITY_INDEX community);

public:
    const shared_str& IconName() const;

    shared_str StartDialog() const;
    const DIALOG_ID_VECTOR& ActorDialogs() const;

protected:
    CHARACTER_RANK m_CurrentRank;
    CHARACTER_REPUTATION m_CurrentReputation;
    CHARACTER_COMMUNITY m_CurrentCommunity;
    float m_Sympathy{}; // % influence on grouping
};
