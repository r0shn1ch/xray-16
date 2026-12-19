#pragma once
#include "UIDialogWnd.h"
#include "xrUICore/Static/UIStatic.h"
#include "xrUICore/Buttons/UIButton.h"
#include "xrUICore/EditBox/UIEditBox.h"
#include "xrUICore/Windows/UIFrameWindow.h"
#include "PhraseDialogDefs.h"

class CActor;
class CInventoryOwner;
class CPhraseDialogManager;
class CUITalkDialogWnd;
// class CUITradeWnd;
///////////////////////////////////////
//
///////////////////////////////////////

class CUITalkWnd final : public CUIDialogWnd
{
private:
    typedef CUIDialogWnd inherited;
    ref_sound m_sound;
    void PlaySnd(LPCSTR text);
    void StopSnd();

public:
    CUITalkWnd();

    IC bool playing_sound() { return !!m_sound._feedback(); }
    IC CInventoryOwner* OthersInvOwner() const { return m_pOthersInvOwner; };
    void InitTalkWnd();

    virtual bool StopAnyMove() { return true; }
    virtual void SendMessage(CUIWindow* pWnd, s16 msg, void* pData = NULL);

    virtual void Draw();
    virtual void Update();

    virtual void Show(bool status);

    void Stop(); // deffered
    void StopTalk();

    bool CanStopTalk() const;

    void UpdateQuestions();
    void NeedUpdateQuestions();
    //Initialization of the interviewee &apos; s initial dialogue
    void InitOthersStartDialog();
    virtual bool OnKeyboardAction(int dik, EUIMessages keyboard_action);
    bool OnControllerAction(int axis, const ControllerAxisState& state, EUIMessages controller_action) override;
    void SwitchToTrade();
    void SwitchToUpgrade();
    void AddIconedMessage(pcstr caption, pcstr text, pcstr texture_name, Frect texture_rect, pcstr templ_name);

    pcstr GetDebugType() override { return "CUITalkWnd"; }

protected:
    //dialogue
    void InitTalkDialog();
    void AskQuestion();

    void SayPhrase(const shared_str& phrase_id);

    // Functions of adding rows to question and answer sheets
public:
    void AddQuestion(const shared_str& text, const shared_str& id, int number, bool b_finalizer);
    void AddAnswer(const shared_str& text, LPCSTR SpeakerName);

protected:
    CUITalkDialogWnd* UITalkDialogWnd;

    CActor* m_pActor;
    CInventoryOwner* m_pOurInvOwner;
    CInventoryOwner* m_pOthersInvOwner;

    CPhraseDialogManager* m_pOurDialogManager;
    CPhraseDialogManager* m_pOthersDialogManager;

    bool m_bNeedToUpdateQuestions;

    //The current dialogue, if NULL, will move to topic selection mode
    DIALOG_SHARED_PTR m_pCurrentDialog;
    bool TopicMode();
    void ToTopicMode();
};
