#pragma once

#include "xrUICore/Buttons/UIButton.h"

class XRUICORE_API CUIListItem : public CUIButton
{
protected:
    using inherited = CUIButton;

public:
    CUIListItem();
    virtual ~CUIListItem();

    void InitListItem(Fvector2 pos, Fvector2 size);
    virtual void InitTexture(pcstr tex_name);

    void* GetData() { return m_pData; }
    void SetData(void* pData) { m_pData = pData; }

    int GetIndex() { return m_iIndex; }

    void SetIndex(int index)
    {
        m_iIndex = index;
        m_iGroupID = index;
    }

    int GetValue() { return m_iValue; }
    void SetValue(int value) { m_iValue = value; }

    int GetGroupID() { return m_iGroupID; }
    void SetGroupID(int ID) { m_iGroupID = ID; }

    virtual void MarkSelected(bool b) {}

    // Re-defined the criterion for lighting the text
    virtual bool IsHighlightText();
    virtual void SetHighlightText(bool Highlight) { m_bHighlightText = Highlight; }

    pcstr GetDebugType() override { return "CUIListItem"; }

protected:
    //Index of arbitrary data that may
    //Affiliates to the element
    void* m_pData;

    //Arbitrary number assigned to the object
    int m_iValue;

    //index in list
    int m_iIndex;

    // Group identifier
    int m_iGroupID;

    // Is the button glowing or not?
    bool m_bHighlightText;

private:
    DECLARE_SCRIPT_REGISTER_FUNCTION(CUIButton);
};
