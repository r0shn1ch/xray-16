#pragma once

#include "xrUICore/Windows/UIWindow.h"
#include "xrUICore/ScrollBar/UIScrollBar.h"
#include "UIListItem.h"

#define DEFAULT_ITEM_HEIGHT 30

using LIST_ITEM_LIST = xr_list<CUIListItem*>;
using LIST_ITEM_LIST_it = LIST_ITEM_LIST::iterator;
class CUIScrollBar;
class CUIFrameLineWnd;

class XRUICORE_API CUIListWnd final : public CUIWindow
{
private:
    typedef CUIWindow inherited;
    friend class CUIGameLog;

    shared_str m_scrollbar_profile;
    void DrawActiveBackFrame(const Frect& rect, CUIListItem* itm);

public:
    CUIListWnd();
    virtual ~CUIListWnd();

    void InitListWnd(Fvector2 pos, Fvector2 size, float item_height);

    virtual bool OnMouseAction(float x, float y, EUIMessages mouse_action);
    virtual bool OnKeyboardAction(int dik, EUIMessages keyboard_action);

    virtual void SendMessage(CUIWindow* pWnd, s16 msg, void* pData);
    virtual void Draw();
    virtual void Update();
    virtual void DetachChild(CUIWindow* pChild);
    void SetScrollBarProfile(LPCSTR profile) { m_scrollbar_profile = profile; };

    // Adding elements to the sheetbox
    template <class Element>
    bool AddItem(const char* str, const float shift = 0.0f, void* pData = NULL,
                 int value = 0, int insertBeforeIdx = -1);

    template <class Element>
    bool AddItem(Element* pItem, int insertBeforeIdx = -1);

    void RemoveItem(int index);
    void RemoveAll();
    //Finds the first element with a given pData, otherwise -1
    int FindItem(void* pData);
    int FindItemWithValue(int iValue);
    CUIListItem* GetItem(int index);
    // Get an element index to the address. Or -1 if not.
    int GetItemPos(CUIListItem* pItem);

    void SetItemWidth(float iItemWidth);
    float GetItemWidth() { return m_iItemWidth; }

    void SetItemHeight(float iItemHeight);
    float GetItemHeight() { return m_iItemHeight; }
    virtual void SetHeight(float height);

    void SetAlwaysShowScroll(bool flag = true) { m_bAlwaysShowScroll = flag; }
    void EnableAlwaysShowScroll(bool flag) { m_bAlwaysShowScroll_enable = flag; }


    int GetItemsCount() { return m_ItemList.size(); }

    //prepare all elements again
    void Reset();

    void EnableScrollBar(bool enable);
    bool IsScrollBarEnabled();
    void UpdateScrollBar();

    void ScrollToBegin();
    void ScrollToEnd();
    void ScrollToPos(int position, float center_y_ratio = 0.5f);

    IC bool IsActiveBackgroundEnabled() { return m_bActiveBackground; }
    void EnableActiveBackground(bool enable);

    virtual void SetWidth(float width);

    void SetTextColor(u32 color) { m_dwFontColor = color; }
    u32 GetTextColor() { return m_dwFontColor; }

    //Makes the list elements active (as buttons)
    void ActivateList(bool activity);
    bool IsListActive() { return m_bListActivity; }

    void SetVertFlip(bool vert_flip) { m_bVertFlip = vert_flip; }
    bool GetVertFlip() { return m_bVertFlip; }

    // Force focus set
    void SetFocusedItem(int iNewFocusedItem);
    int GetFocusedItem() { return m_iFocusedItem; }
    int GetSelectedItem() { return m_iSelectedItem; }
    void SetSelectedItem(int sel) { m_iSelectedItem = sel; }
    void ShowSelectedItem(bool show = true);

    void ResetFocusCapture() { m_bForceFocusedItem = false; }

    int GetListPosition() const { return m_iFirstShownIndex; }

    pcstr GetDebugType() override { return "CUIListWnd"; }

protected:
    void create_active_back();
    void destroy_active_back();

    CUIScrollBar* m_ScrollBar;

    //Updates of the list &apos; s cells, called
    //if changes have occurred
    void UpdateList();

    //List items
    LIST_ITEM_LIST m_ItemList;

    //size of list element
    float m_iItemHeight;
    float m_iItemWidth;

    //Number of rows for elements
    int m_iRowNum;

    //Index of the first element shown
    int m_iFirstShownIndex;

    //an element above which the italics is at the moment or -1 if not
    int m_iFocusedItem;
    int m_iFocusedItemGroupID;
    int m_iSelectedItem;
    int m_iSelectedItemGroupID;

    bool m_bShowSelectedItem;
    bool m_bAlwaysShowScroll_enable;
    bool m_bAlwaysShowScroll;
    bool m_bActiveBackground;
    // If we're gonna force a trick, raise that flag.
    bool m_bForceFocusedItem;

    //Lighting of the active element
    CUIFrameLineWnd* m_ActiveBackgroundFrame;

    //current text color
    u32 m_dwFontColor;
    bool m_bListActivity;

    //The vertical turn of the list
    bool m_bVertFlip;

    // Sign that the mouse has been moved
    bool m_bUpdateMouseMove;

    // Current unique identifier
    int m_iLastUniqueID;

private:
    DECLARE_SCRIPT_REGISTER_FUNCTION(CUIWindow);
};

#include "UIListWnd_inline.h"
