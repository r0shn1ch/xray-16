#pragma once

#include "PhraseDialogDefs.h"

class CPhraseDialogManager
{
public:
    CPhraseDialogManager(void);
    virtual ~CPhraseDialogManager(void);

    virtual void InitDialog(CPhraseDialogManager* dialog_partner, DIALOG_SHARED_PTR& phrase_dialog);
    virtual void AddDialog(DIALOG_SHARED_PTR& phrase_dialog);

    //receive phrase, virtual function,
    //must be redefined for stalkers and actors.
    virtual void ReceivePhrase(DIALOG_SHARED_PTR& phrase_dialog);
    //to respond to the phrase in the dialogue
    virtual void SayPhrase(DIALOG_SHARED_PTR& phrase_dialog, const shared_str& phrase_id);

    //virtual function, fills the array with those dialogs that
    //The character can initiate at the moment.
    virtual void UpdateAvailableDialogs(CPhraseDialogManager* partner);

    using DIALOG_VECTOR = xr_vector<DIALOG_SHARED_PTR>;
    const DIALOG_VECTOR& AvailableDialogs() { return m_AvailableDialogs; }
    const DIALOG_SHARED_PTR& GetDialogByID(const shared_str& dialog_id) const;
    bool HaveAvailableDialog(const shared_str& dialog_id) const;

protected:
    virtual bool AddAvailableDialog(shared_str dialog_id, CPhraseDialogManager* partner);

    //Buffer list of dialogues that have been checked
    //during UpdateAvailableDialogs
    DIALOG_ID_VECTOR m_CheckedDialogs;

    //List of active dialogues
    DIALOG_VECTOR m_ActiveDialogs;
    //List of accessible dialogues
    DIALOG_VECTOR m_AvailableDialogs;
};
