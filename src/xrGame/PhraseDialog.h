#pragma once

#include "shared_data.h"
#include "Phrase.h"
#include "xrAICore/Navigation/graph_abstract.h"
#include "PhraseDialogDefs.h"
#include "xml_str_id_loader.h"

typedef CGraphAbstract<CPhrase*, float, shared_str> CPhraseGraph;

struct SPhraseDialogData : CSharedResource
{
    SPhraseDialogData();
    virtual ~SPhraseDialogData();

    //The title of the dialogue, if NULL, is taken as the starting phrase
    shared_str m_sCaption;

    //single-directed graph of phrases
    //Describes all possible options for promoting dialogue
    CPhraseGraph m_PhraseGraph;

    //List of scripts required for implementation
    //to initiate the dialogue
    CDialogScriptHelper m_ScriptDialogHelper;

    //Arbitrary number - default dialogue priority (0 default) may be negative
    //in the selection window of the actor &apos; s dialogs will be sorted by this value from lower (down) to higher (up)
    int m_iPriority;
};

using PHRASE_VECTOR = xr_vector<CPhrase*>;

class CPhraseDialog;
class CPhraseDialogManager;

class CPhraseDialog : public CSharedClass<SPhraseDialogData, shared_str, false>,
                      public CXML_IdToIndex<CPhraseDialog>,
                      public intrusive_base
{
    typedef CSharedClass<SPhraseDialogData, shared_str, false> inherited_shared;
    typedef CXML_IdToIndex<CPhraseDialog> id_to_index;

    friend id_to_index;

public:
    CPhraseDialog();
    virtual ~CPhraseDialog();

    CPhraseDialog(const CPhraseDialog& pharase_dialog) { *this = pharase_dialog; }
    CPhraseDialog& operator=(const CPhraseDialog& pharase_dialog)
    {
        *this = pharase_dialog;
        return *this;
    }

    virtual void Load(shared_str dialog_id);

    //The connection of the dialogue between the two DialogManager
    virtual void Init(CPhraseDialogManager* speaker_first, CPhraseDialogManager* speaker_second);

    IC bool IsInited() const { return ((FirstSpeaker() != NULL) && (SecondSpeaker() != NULL)); }
    //Re-initiativeization of dialogue
    virtual void Reset();

    //List of pre-decrees for the start of the dialogue
    virtual bool Precondition(const CGameObject* pSpeaker1, const CGameObject* pSpeaker2);

    //List of phrases currently available
    virtual const PHRASE_VECTOR& PhraseList() const { return m_PhraseVector; }
    bool allIsDummy();
    //say phrase and move on to the next phase of the dialogue
    //If you return the false, we think the dialogue is over.
    //(made static, because we have to transmit by name DIALOG_SHARED_PTR&,
    //rather than the usual index)
    static bool SayPhrase(DIALOG_SHARED_PTR& phrase_dialog, const shared_str& phrase_id);

    LPCSTR GetPhraseText(const shared_str& phrase_id, bool current_speaking = true);
    LPCSTR GetLastPhraseText() { return GetPhraseText(m_SaidPhraseID, false); }
    const shared_str& GetDialogID() const { return m_DialogId; }
    //title, dialogue, if not specified, 0th sentence
    const shared_str& GetLastPhraseID() { return m_SaidPhraseID; }
    LPCSTR DialogCaption();
    int Priority();

    bool IsFinished() const { return m_bFinished; }
    IC CPhraseDialogManager* FirstSpeaker() const { return m_pSpeakerFirst; }
    IC CPhraseDialogManager* SecondSpeaker() const { return m_pSpeakerSecond; }
    //Who is going to talk and who is going to listen
    CPhraseDialogManager* CurrentSpeaker() const;
    CPhraseDialogManager* OtherSpeaker() const;
    //Who's the last person to say the phrase
    CPhraseDialogManager* LastSpeaker() const { return m_bFirstIsSpeaking ? SecondSpeaker() : FirstSpeaker(); }
    IC bool FirstIsSpeaking() const { return m_bFirstIsSpeaking; }
    IC bool SecondIsSpeaking() const { return !m_bFirstIsSpeaking; }
    IC bool IsWeSpeaking(CPhraseDialogManager* dialog_manager) const
    {
        return (FirstSpeaker() == dialog_manager && FirstIsSpeaking()) ||
            (SecondSpeaker() == dialog_manager && SecondIsSpeaking());
    }
    CPhraseDialogManager* OurPartner(CPhraseDialogManager* dialog_manager) const;

protected:
    //dialog identifier
    shared_str m_DialogId;

    // ID last words in the dialogue, "" if not.
    shared_str m_SaidPhraseID;
    //Dialogue is over.
    bool m_bFinished;

    //List of currently available phrases
    PHRASE_VECTOR m_PhraseVector;

    //Contact points in the dialogue
    CPhraseDialogManager* m_pSpeakerFirst;
    CPhraseDialogManager* m_pSpeakerSecond;
    bool m_bFirstIsSpeaking;

    const SPhraseDialogData* data() const
    {
        VERIFY(inherited_shared::get_sd());
        return inherited_shared::get_sd();
    }
    SPhraseDialogData* data()
    {
        VERIFY(inherited_shared::get_sd());
        return inherited_shared::get_sd();
    }

    //Load a dialog from XML
    virtual void load_shared(LPCSTR);

    //recursive addition of phrases under
    void AddPhrase(CUIXml* pXml, XML_NODE phrase_node, const shared_str& phrase_id, const shared_str& prev_phrase_id);

public:
    CPhrase* AddPhrase(LPCSTR text, const shared_str& phrase_id, const shared_str& prev_phrase_id, int goodwil_level);
    void SetCaption(LPCSTR str);
    void SetPriority(int val);
    CPhrase* GetPhrase(const shared_str& phrase_id);

protected:
    static void InitXmlIdToIndex();
};
