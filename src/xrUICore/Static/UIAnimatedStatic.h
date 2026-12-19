#pragma once
#include "UIStatic.h"

class XRUICORE_API CUIAnimatedStatic final : public CUIStatic
{
    typedef CUIStatic inherited;

    // Animation personnel
    u32 m_uFrameCount{};
    // Current frame
    u32 m_uCurFrame{ 0xFFFFFFFF };
    // Texture dimensions with animation in frame
    u32 m_uAnimRows{ 0xFFFFFFFF };
    u32 m_uAnimCols{ 0xFFFFFFFF };
    // Dimensions of the frame on the tectual
    float m_uFrameWidth{};
    float m_uFrameHeight{};
    // It's time to show all the animations in ms.
    u32 m_uAnimationDuration{};
    // Time elapsed since the beginning of the animation
    u32 m_uTimeElapsed{};
    // Cyclic losing flag
    bool m_bCyclic{ true };
    // A recognition of the need to convert static animation parameters
    bool m_bParamsChanged{ true };
    // Animation loss sign
    bool m_bPlaying{};

    Fvector2 m_pos{};

    u32 m_prevTime{};

    // Initialization of the first frame
    // Params: frameNumber - frame number: [0.m_uFrameCont]
    void SetFrame(const u32 frameNum);

public:
    CUIAnimatedStatic();

    // Set Options
    void SetOffset(float x, float y) { m_pos.set(x, y); };
    void SetFramesCount(u32 frameCnt)
    {
        m_uFrameCount = frameCnt;
        m_bParamsChanged = true;
    }
    void SetAnimCols(u32 animCols)
    {
        m_uAnimCols = animCols;
        m_bParamsChanged = true;
    }
    void SetAnimationDuration(u32 animDur)
    {
        m_uAnimationDuration = animDur;
        m_bParamsChanged = true;
    }
    void SetFrameDimentions(float frameW, float frameH)
    {
        m_uFrameHeight = frameH;
        m_uFrameWidth = frameW;
        m_bParamsChanged = true;
    }
    // Management
    void Play()
    {
        m_bPlaying = true;
        m_prevTime = Device.dwTimeContinual;
    }
    void Stop() { m_bPlaying = false; }
    void Rewind(u32 delta = 0)
    {
        m_uCurFrame = 0xffffffff;
        m_uTimeElapsed = delta;
    }
    void SetAnimPos(float pos);

    void SetCyclic(bool cyclic)
    {
        m_bCyclic = cyclic;
    }

    virtual void Update();

    pcstr GetDebugType() override { return "CUIAnimatedStatic"; }
};
