#pragma once

#include "xrUICore/Static/UIStatic.h"

class XRUICORE_API CUIButton : public CUIStatic
{
protected:
    using inherited = CUIStatic;

public:
    CUIButton();
    ~CUIButton() override;

    virtual bool OnMouseAction(float x, float y, EUIMessages mouse_action);
    virtual void OnClick();

    //Drawing of the window
    virtual void DrawTexture();
    virtual void DrawText();

    virtual void Update();
    virtual void Enable(bool status);
    virtual bool OnKeyboardAction(int dik, EUIMessages keyboard_action);
    virtual void OnFocusLost();

    //state of the button
    enum E_BUTTON_STATE : u8
    {
        BUTTON_NORMAL, //The button is not affected.
        BUTTON_PUSHED, //in a pressed chamber
        BUTTON_UP //with the mouse button held
    };

    //Reinitialize state
    virtual void Reset();

    // Setting button condition: drowned, not drowned
    void SetButtonState(E_BUTTON_STATE eBtnState) { m_eButtonState = eBtnState; }
    E_BUTTON_STATE GetButtonState() const { return m_eButtonState; }
    // The switch behaviour is only implemented so far in NORMAL_PRESS mode
    void SetButtonAsSwitch(bool bAsSwitch) { m_bIsSwitch = bAsSwitch; }
    // Working with the accelerator
    // Accelerator code is taken from the SDL_scancode.h file from SDL2.
    // For example: button A - code 4 (SDL_SCANCODE_A)
    void SetAccelerator(int iAccel, bool isKey, size_t idx);
    int GetAccelerator(size_t idx) const;
    bool IsAccelerator(int iAccel) const;

    shared_str m_hint_text;

    pcstr GetDebugType() override { return "CUIButton"; }

protected:
    struct alignas(2) ButtonAccelerator
    {
        s16  accel : 15;
        bool isKey : 1;
    };

    ButtonAccelerator m_accelerators[4]{};
    E_BUTTON_STATE m_eButtonState;
    bool m_bIsSwitch;

private:
    DECLARE_SCRIPT_REGISTER_FUNCTION(CUIStatic, CUIWindow);
};
