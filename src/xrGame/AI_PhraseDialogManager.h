///////////////////////////////////////////////////////////////
// AI_PhraseDialogManager.h
// Class from which NPC characters in dialogue will inherit
// With an actor.
//
///////////////////////////////////////////////////////////////

#pragma once

#include "PhraseDialogManager.h"

class CAI_PhraseDialogManager : public CPhraseDialogManager
{
    typedef CPhraseDialogManager inherited;

public:
    CAI_PhraseDialogManager();

    virtual void ReceivePhrase(DIALOG_SHARED_PTR& phrase_dialog);
    virtual void UpdateAvailableDialogs(CPhraseDialogManager* partner);
    virtual void AnswerPhrase(DIALOG_SHARED_PTR& phrase_dialog);

    virtual void SetStartDialog(shared_str phrase_dialog);
    virtual void SetDefaultStartDialog(shared_str phrase_dialog);
    virtual shared_str GetStartDialog() { return m_sStartDialog; }
    virtual void RestoreDefaultStartDialog();

protected:
    //Dialogue, if not NULL, his character will run.
    //When you meet an actor.
    shared_str m_sStartDialog;
    shared_str m_sDefaultStartDialog;

    using DIALOG_SHARED_VECTOR = xr_vector<DIALOG_SHARED_PTR>;
    //List of dialogs to be answered
    DIALOG_SHARED_VECTOR m_PendingDialogs;
};
