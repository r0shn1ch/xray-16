//=============================================================================
//  Filename:   UIListWnd_inline.h
//	Created by Roman E. Marchenko, vortex@gsc-game.kiev.ua
//	Copyright 2004. GSC Game World
//	---------------------------------------------------------------------------
//  Implementation of leafbox temperamental functions
//=============================================================================

#pragma once

template <class Element>
bool CUIListWnd::AddItem(const char* str, const float shift, void* pData,
                         int value, int insertBeforeIdx)
{
    //Create a new element and add it to the list
    Element* pItem = nullptr;
    pItem = xr_new<Element>();

    VERIFY(pItem);

    pItem->Init(str, shift, m_bVertFlip
                                ? GetHeight() - GetItemsCount() * m_iItemHeight - m_iItemHeight
                                : GetItemsCount() * m_iItemHeight,
                m_iItemWidth, m_iItemHeight);

    pItem->SetData(pData);
    pItem->SetValue(value);
    pItem->SetTextColor(m_dwFontColor);

    return AddItem<Element>(pItem, insertBeforeIdx);
}

template <class Element>
bool CUIListWnd::AddItem(Element* pItem, int insertBeforeIdx)
{
    AttachChild(pItem);

    pItem->InitListItem(Fvector2().set(pItem->GetWndRect().left,
                                       m_bVertFlip
                                           ? GetHeight() - GetItemsCount() * m_iItemHeight - m_iItemHeight
                                           : GetItemsCount() * m_iItemHeight),
                        Fvector2().set(m_iItemWidth, m_iItemHeight));

    //Adding to the end or beginning of the list
    if (-1 == insertBeforeIdx)
    {
        m_ItemList.push_back(pItem);
        pItem->SetIndex(m_ItemList.size() - 1);
    }
    else
    {
        //change the values of the indices already added
        if (!m_ItemList.empty())
            R_ASSERT(static_cast<u32>(insertBeforeIdx) <= m_ItemList.size());

        LIST_ITEM_LIST_it it2 = m_ItemList.begin();
        std::advance(it2, insertBeforeIdx);
        for (LIST_ITEM_LIST_it it = it2; m_ItemList.end() != it; ++it)
        {
            (*it)->SetIndex((*it)->GetIndex() + 1);
        }
        m_ItemList.insert(it2, pItem);
        pItem->SetIndex(insertBeforeIdx);
    }

    UpdateList();

    //Update the scroll lane
    m_ScrollBar->SetRange(0, s16(m_ItemList.size() - 1));
    m_ScrollBar->SetPageSize((m_iRowNum < (int)m_ItemList.size()) ? m_iRowNum : (int)m_ItemList.size());
    m_ScrollBar->SetScrollPos(s16(m_iFirstShownIndex));
    //	m_ScrollBar.Refresh();

    UpdateScrollBar();

    return true;
}
