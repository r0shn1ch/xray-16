#include "stdafx.h"

#if defined(XR_PLATFORM_ANDROID)

#    include "android_touch_controls.h"

#    include <SDL.h>
#    include <jni.h>

#    include <algorithm>
#    include <atomic>
#    include <cmath>

namespace
{
// Keep held buttons and pending down edges in one atomic snapshot.
static_assert(AndroidTouchControlCount <= 32);
constexpr unsigned PressShift = 32;
constexpr std::uint64_t HeldMask = (std::uint64_t(1) << AndroidTouchControlCount) - 1;
std::atomic<std::uint64_t> g_touchControls{};

Uint32 touch_window_id()
{
    SDL_Window* window = SDL_GetMouseFocus();
    if (!window)
        window = SDL_GetKeyboardFocus();
    return window ? SDL_GetWindowID(window) : 0;
}

void push_touch_mouse_button(bool pressed)
{
    SDL_Event event{};
    event.type = pressed ? SDL_MOUSEBUTTONDOWN : SDL_MOUSEBUTTONUP;
    event.button.type = event.type;
    event.button.timestamp = SDL_GetTicks();
    event.button.windowID = touch_window_id();
    event.button.which = SDL_TOUCH_MOUSEID;
    event.button.button = SDL_BUTTON_LEFT;
    event.button.state = pressed ? SDL_PRESSED : SDL_RELEASED;
    event.button.clicks = 1;
    SDL_GetMouseState(&event.button.x, &event.button.y);
    SDL_PushEvent(&event);
}
} // namespace

AndroidTouchState ConsumeAndroidTouchState() noexcept
{
    const auto state = g_touchControls.fetch_and(HeldMask, std::memory_order_acq_rel);
    return { static_cast<u32>(state & HeldMask), static_cast<u32>(state >> PressShift) };
}

extern "C" JNIEXPORT void JNICALL Java_org_openxray_app_XRayActivity_nativeSetTouchControl(JNIEnv*, jclass, jint control, jboolean pressed)
{
    if (control < 0 || static_cast<unsigned>(control) >= AndroidTouchControlCount)
        return;

    const std::uint64_t bit = std::uint64_t(1) << control;
    if (pressed)
    {
        g_touchControls.fetch_or(bit | (bit << PressShift), std::memory_order_release);
    }
    else
        g_touchControls.fetch_and(~bit, std::memory_order_release);
}

extern "C" JNIEXPORT void JNICALL Java_org_openxray_app_XRayActivity_nativeMoveTouchMouse(JNIEnv*, jclass, jfloat deltaX, jfloat deltaY)
{
    SDL_Event event{};
    event.type = SDL_MOUSEMOTION;
    event.motion.type = SDL_MOUSEMOTION;
    event.motion.timestamp = SDL_GetTicks();
    event.motion.windowID = touch_window_id();
    event.motion.which = SDL_TOUCH_MOUSEID;
    event.motion.xrel = static_cast<Sint32>(deltaX);
    event.motion.yrel = static_cast<Sint32>(deltaY);

    int x = 0;
    int y = 0;
    SDL_GetMouseState(&x, &y);
    event.motion.x = x + event.motion.xrel;
    event.motion.y = y + event.motion.yrel;
    SDL_PushEvent(&event);
}

extern "C" JNIEXPORT void JNICALL Java_org_openxray_app_XRayActivity_nativeClickTouchMouse(JNIEnv*, jclass, jboolean pressed)
{
    push_touch_mouse_button(pressed == JNI_TRUE);
}

extern "C" JNIEXPORT void JNICALL Java_org_openxray_app_XRayActivity_nativeClickTouchMouseAt(JNIEnv*, jclass, jfloat x, jfloat y, jint viewWidth, jint viewHeight)
{
    if (viewWidth <= 0 || viewHeight <= 0)
        return;

    const float normalizedX = std::clamp(x / static_cast<float>(viewWidth), 0.f, 1.f);
    const float normalizedY = std::clamp(y / static_cast<float>(viewHeight), 0.f, 1.f);

    SDL_Event position{};
    position.type = SDL_MOUSEMOTION;
    position.motion.type = SDL_MOUSEMOTION;
    position.motion.timestamp = SDL_GetTicks();
    position.motion.windowID = touch_window_id();
    position.motion.which = SDL_TOUCH_MOUSEID;
    position.motion.state = AndroidTouchMousePositionState;
    position.motion.x = static_cast<Sint32>(std::lround(normalizedX * 65535.f));
    position.motion.y = static_cast<Sint32>(std::lround(normalizedY * 65535.f));
    SDL_PushEvent(&position);

    push_touch_mouse_button(true);
    push_touch_mouse_button(false);
}

#endif
