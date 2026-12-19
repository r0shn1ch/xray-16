#pragma once

#include "PhraseScript.h"

class CPhraseDialog;
class CGameObject;

class CPhrase
{
private:
    friend CPhraseDialog;

public:
    CPhrase() = default;
    virtual ~CPhrase() = default;

    void SetText(LPCSTR text) { m_text = text; }
    LPCSTR GetText() const;

    LPCSTR GetScriptText() const;

    void SetID(const shared_str& id) { m_ID = id; }
    const shared_str& GetID() const { return m_ID; }
    bool IsFinalizer() const { return m_b_finalizer; }
    void SetFinalizer(bool b) { m_b_finalizer = b; }
    int GoodwillLevel() const { return m_iGoodwillLevel; }
    bool IsDummy() const;
    CDialogScriptHelper* GetScriptHelper() { return &m_ScriptHelper; };
    int GetGoodwillLevel() const { return m_iGoodwillLevel; }
    void SetGoodwillLevel(int v) { m_iGoodwillLevel = v; }
protected:
    //a unique index in the list of phrases of the dialogue
    shared_str m_ID{ "" };
    //textual presentation of the phrase
    xr_string m_text;
    xr_string m_script_text_id;
    xr_string m_script_text_val;
    //The minimum level of glorification required for this purpose
    //I want you to say it.
    int m_iGoodwillLevel{};
    bool m_b_finalizer{};
    //to call script functions
    CDialogScriptHelper m_ScriptHelper;
};
