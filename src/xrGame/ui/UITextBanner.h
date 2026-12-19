//=============================================================================
//  Beautiful text banner with multiple animation styles.
//=============================================================================

#ifndef UI_TEXT_BANNER_H_
#define UI_TEXT_BANNER_H_

// #pragma once;

#include "UIStatic.h"

//-----------------------------------------------------------------------------/
//  Impact category
//-----------------------------------------------------------------------------/

struct EffectParams
{
    friend class CUITextBanner;
    float fPeriod;
    bool bCyclic;
    bool bOn;
    int iAdditionalParam;
    float fAdditionalParam;
    int iEffectStage;

    // Constructor
    EffectParams()
        : fPeriod(0.0f), fTimePassed(0.0f), iEffectStage(0), fAdditionalParam(0.0f), iAdditionalParam(0), bCyclic(true),
          bOn(true)
    {
    }

private:
    float fTimePassed;
};

//-----------------------------------------------------------------------------/
//  Animiroan banner class
//-----------------------------------------------------------------------------/

class CUITextBanner
{
public:
    enum TextBannerStyles
    {
        tbsNone = 0,
        tbsFlicker = 1,
        tbsFade = 1 << 1
    };
    // Ctor and Dtor
    CUITextBanner();
    ~CUITextBanner();

    virtual void Update();
    void Out(float x, float y, const char* fmt, ...);

    // Set the options for visualizing the banner. For flags see the list of TextBannerStyles.
    EffectParams* SetStyleParams(const TextBannerStyles styleName);
    void ResetAnimation(const TextBannerStyles styleName);

    // Font
    void SetFont(CGameFont* pFont) { m_pFont = pFont; }
    CGameFont* GetFont() const { return m_pFont; }
    void SetFontSize(float sz) { fontSize = sz; }
    void SetFontAlignment(CGameFont::EAligment al) { aligment = al; }
    // Color
    void SetTextColor(u32 cl);
    u32 GetTextColor();

    // Including/absorbing animation
    void PlayAnimation() { m_bAnimate = true; }
    void StopAnimation() { m_bAnimate = false; }
protected:
    // Changing time for each of the styles.
    // In pair: first is the control period of the effect (set by the user)
    //			Second is the time since the current upgrade
    typedef xr_map<TextBannerStyles, EffectParams> StyleParams;
    typedef StyleParams::iterator StyleParams_it;
    StyleParams m_StyleParams;

    // Procedures for changing the characterization for effects
    void EffectFade();
    void EffectFlicker();

    // Flag which determines the state of animation
    bool m_bAnimate;

    // Font
    CGameFont* m_pFont;
    float fontSize;
    CGameFont::EAligment aligment;

    // Letters color
    u32 m_Cl;
};

#endif
