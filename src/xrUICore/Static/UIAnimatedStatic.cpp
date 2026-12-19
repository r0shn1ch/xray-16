//=============================================================================
//  Filename:   UIAnimatedStatic.cpp
//	Created by Roman E. Marchenko, vortex@gsc-game.kiev.ua
//	Copyright 2004. GSC Game World
//	---------------------------------------------------------------------------
//  Static to display an animated icon
//=============================================================================

#include "pch.hpp"
#include "UIAnimatedStatic.h"

//////////////////////////////////////////////////////////////////////////

CUIAnimatedStatic::CUIAnimatedStatic() : CUIStatic("CUIAnimatedStatic")
{
    //.	ClipperOn();
}

//////////////////////////////////////////////////////////////////////////

void CUIAnimatedStatic::Update()
{
    if (!m_bPlaying)
        return;

    static u32 oneFrameDuration = 0;

    // Let's count the animation parameters.
    if (m_bParamsChanged && 0 != m_uFrameCount)
    {
        // Let's count the time of one frame.
        oneFrameDuration = iCeil(m_uAnimationDuration / static_cast<float>(m_uFrameCount));

        SetFrame(0);

        m_bParamsChanged = false;
    }

    // Add frame time.
    m_uTimeElapsed += Device.dwTimeContinual - m_prevTime;
    m_prevTime = Device.dwTimeContinual;

    // If the animation is over
    if (m_uTimeElapsed > m_uAnimationDuration)
    {
        Rewind(0);
        if (!m_bCyclic)
            Stop();
    }

    // Now we compute the footage according to time.
    u32 curFrame = m_uTimeElapsed / oneFrameDuration;

    if (curFrame != m_uCurFrame)
    {
        m_uCurFrame = curFrame;
        SetFrame(m_uCurFrame);
    }
}

//////////////////////////////////////////////////////////////////////////

void CUIAnimatedStatic::SetFrame(const u32 frameNum)
{
    const int currRow = frameNum / m_uAnimRows;
    const int currCol = frameNum % m_uAnimCols;
    Frect texture_rect;

    texture_rect.lt.set(m_pos.x + currCol * m_uFrameWidth, m_pos.y + currRow * m_uFrameHeight);
    texture_rect.rb.set(m_uFrameWidth, m_uFrameHeight);
    texture_rect.rb.add(texture_rect.lt);
    GetUIStaticItem().SetTextureRect(texture_rect);
}

void CUIAnimatedStatic::SetAnimPos(float pos)
{
    R_ASSERT(pos >= 0 && pos <= 1);

    u32 curFrame = u32(m_uFrameCount * pos);

    if (curFrame != m_uCurFrame)
    {
        m_uCurFrame = curFrame;
        SetFrame(m_uCurFrame);
    }
}
