#pragma once

#include "shared_data.h"
#include "PhraseScript.h"

#include "xml_str_id_loader.h"
#include "encyclopedia_article_defs.h"

#include "PhraseDialogDefs.h"

struct SInfoPortionData : CSharedResource
{
    //A set of names of dialogues that can be initiated
    //from this InfoPortion
    DIALOG_ID_VECTOR m_DialogNames;

    //List of articles in the encyclopedia that become known
    ARTICLE_ID_VECTOR m_Articles;
    //List of articles in the encyclopedia that become unknown (in the event of
    //One article should be replaced with another)
    ARTICLE_ID_VECTOR m_ArticlesDisable;

    //Acceded tasks
    TASK_ID_VECTOR m_GameTasks;

    //script actions that are activated after
    //The character gets the information.
    CDialogScriptHelper m_InfoScriptHelper;

    //A range with indices of those portions of information that
    //Disappeared after receiving this info_portion
    using INFO_ID_VECTOR = xr_vector<shared_str>;
    INFO_ID_VECTOR m_DisableInfo;
};

//Quantum - a portion of information
class CInfoPortion final : public CSharedClass<SInfoPortionData, shared_str, false>,
                     public CXML_IdToIndex<CInfoPortion>
{
private:
    using inherited_shared = CSharedClass<SInfoPortionData, shared_str, false>;
    using id_to_index = CXML_IdToIndex<CInfoPortion>;

    friend id_to_index;

public:
    //Injection of Info Data
    //if info with such id has not previously been used
    //It will be loaded from the file.
    void Load(const shared_str& info_id)
    {
        m_InfoId = info_id;
        inherited_shared::load_shared(m_InfoId, nullptr);
    }

    const ARTICLE_ID_VECTOR& Articles() const { return info_data()->m_Articles; }
    const ARTICLE_ID_VECTOR& ArticlesDisable() const { return info_data()->m_ArticlesDisable; }
    const TASK_ID_VECTOR& GameTasks() const { return info_data()->m_GameTasks; }
    const DIALOG_ID_VECTOR& DialogNames() const { return info_data()->m_DialogNames; }
    const SInfoPortionData::INFO_ID_VECTOR& DisableInfos() const { return info_data()->m_DisableInfo; }

    void RunScriptActions(const CGameObject* pOwner)
    {
        info_data()->m_InfoScriptHelper.Action(pOwner, nullptr, nullptr);
    }

    //textual presentation of information
    shared_str GetText() const;

protected:
    shared_str m_InfoId;

    void load_shared(LPCSTR) override;

    SInfoPortionData* info_data()
    {
        VERIFY(inherited_shared::get_sd());
        return inherited_shared::get_sd();
    }

    const SInfoPortionData* info_data() const
    {
        VERIFY(inherited_shared::get_sd());
        return inherited_shared::get_sd();
    }

    static void InitXmlIdToIndex();
};
