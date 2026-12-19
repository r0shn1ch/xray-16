//=============================================================================
//  Filename:   UIColorAnimatorWrapper.h
//	Created by Roman E. Marchenko, vortex@gsc-game.kiev.ua
//	Copyright 2004. GSC Game World
//	---------------------------------------------------------------------------
//  The LightAnimLibriary, which is more convenient
//	Animation work, and time clips are specific to UI:
//	How UI improves not on frame, then feed interpolation functions
//	Device.fTimeDelta is not allowed - animation slows down.
//	Always count the time between the amphibians.
//=============================================================================
#pragma once

//////////////////////////////////////////////////////////////////////////

class CLAItem;

//////////////////////////////////////////////////////////////////////////

class CUIColorAnimatorWrapper
{
public:
    // Animation is played immediately after the object is created.
    // To start again, use Reset()
    // To play only one cycle, call Cyclic(false);

    CUIColorAnimatorWrapper();
    ~CUIColorAnimatorWrapper(){};
    // ColorToModiphy is the index to color that we change
    // Animation - Color Animation Name
    explicit CUIColorAnimatorWrapper(const shared_str& animationName);
    //						CUIColorAnimatorWrapper	(const shared_str &animationName, u32 *colorToModify);
    CUIColorAnimatorWrapper(u32* colorToModify);

    // Set New Color Animation
    void SetColorAnimation(const shared_str& animationName);
    void SetColorToModify(u32* colorToModify);
    // The function that has to be placed in the Update dialog to update the animation
    void Update();
    void Cyclic(bool cyclic) { isCyclic = cyclic; }
    void Reset();
    u32 GetColor() const { return currColor; }
    int LastFrame() const { return currFrame; }
    int TotalFrames() const;
    bool Done() const { return isDone; }
    void SetDone(bool value) { isDone = value; }
    void Reverese(bool value);
    void GoToEnd();

private:
    // Animation itself
    CLAItem* colorAnimation;
    // Previous global game time memorized value
    float prevGlobalTime;
    // Time elapsed since the beginning of the animation
    float animationTime;
    // Cyclic endless loss
    bool isCyclic;
    // The color that we can change from the outside.
    u32* color;
    // Current Animation Color
    u32 currColor;
    // Current animation frame
    int currFrame;
    // Is the animation over?
    bool isDone;
    // Animation is going reverse? Not applicable for endless animation.
    bool reverse;
    // Time conversion cough for reverse playback
    float kRev;

public:
    CLAItem* GetAnimation() const { return colorAnimation; }
};
