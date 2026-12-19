//////////////////////////////////////////////////////////////////////////
// specific_character.h: game information for specific
//							characters in the game
//////////////////////////////////////////////////////////////////////////

#pragma once

#include "character_info_defs.h"
#include "shared_data.h"
#include "xml_str_id_loader.h"

#include "PhraseDialogDefs.h"
#include "character_community.h"

//////////////////////////////////////////////////////////////////////////
// SSspecticCharacterData: character-specific data
//////////////////////////////////////////////////////////////////////////
struct SSpecificCharacterData : CSharedResource
{
    //character's game name
    xr_string m_sGameName;
    //text with character's biography (string table)
    shared_str m_sBioText;
    //Line containing items to be infused
    xr_string m_sSupplySpawn;
    //NPC configuration section name for character
    xr_string m_sNpcConfigSect;
    //Sound configuration section name for NPC character
    xr_string m_sound_voice_prefix;

    float m_fPanic_threshold{};
    float m_fHitProbabilityFactor{ 1.f };
    int m_crouch_type{};
    bool m_upgrade_mechanic{};

    xr_string m_critical_wound_weights;

    shared_str m_terrain_sect;

    //Model name
    xr_string m_sVisual;

    //Initial dialogue
    shared_str m_StartDialog;
    //Actor dialogues that will only be available when meeting this character
    DIALOG_ID_VECTOR m_ActorDialogs;

    shared_str m_icon_name;
    //Command
    CHARACTER_COMMUNITY m_Community;

    //rank
    CHARACTER_RANK_VALUE m_Rank{ NO_RANK };
    //reputation
    CHARACTER_REPUTATION_VALUE m_Reputation{ NO_REPUTATION };

    //character classes (war veterans, scientists, etc.)
    //to which he belongs
    xr_vector<CHARACTER_CLASS> m_Classes;

    //indicates that the character is not intended for random choice
    //and is only asked with the explicit indication ID
    bool m_bNoRandom{};
    //If the character is a default-set character for its command
    bool m_bDefaultForCommunity{};

    struct SMoneyDef
    {
        u32 min_money;
        u32 max_money;
        bool inf_money;
    };
    SMoneyDef money_def;
};

class CInventoryOwner;
class CCharacterInfo;
class CSE_ALifeTraderAbstract;

class CSpecificCharacter : public CSharedClass<SSpecificCharacterData, shared_str, false>,
                           public CXML_IdToIndex<CSpecificCharacter>
{
private:
    typedef CSharedClass<SSpecificCharacterData, shared_str, false> inherited_shared;
    typedef CXML_IdToIndex<CSpecificCharacter> id_to_index;

    friend id_to_index;
    friend CInventoryOwner;
    friend CCharacterInfo;
    friend CSE_ALifeTraderAbstract;

public:
    virtual void Load(shared_str id);

protected:
    const SSpecificCharacterData* data() const
    {
        VERIFY(inherited_shared::get_sd());
        return inherited_shared::get_sd();
    }
    SSpecificCharacterData* data()
    {
        VERIFY(inherited_shared::get_sd());
        return inherited_shared::get_sd();
    }

    //load from XML file
    virtual void load_shared(LPCSTR);
    static void InitXmlIdToIndex();

    shared_str m_OwnId;

public:
    LPCSTR Name() const;
    shared_str Bio() const;
    const CHARACTER_COMMUNITY& Community() const;
    SSpecificCharacterData::SMoneyDef& MoneyDef() { return data()->money_def; }

    CHARACTER_RANK_VALUE Rank() const;
    CHARACTER_REPUTATION_VALUE Reputation() const;
    LPCSTR Visual() const;

    LPCSTR SupplySpawn() const;
    LPCSTR NpcConfigSect() const;
    LPCSTR sound_voice_prefix() const;
    float panic_threshold() const;
    float hit_probability_factor() const;
    int crouch_type() const;
    bool upgrade_mechanic() const;
    LPCSTR critical_wound_weights() const;

    const shared_str& IconName() const { return data()->m_icon_name; };

    shared_str terrain_sect() const;
};

//////////////////////////////////////////////////////////////////////////
