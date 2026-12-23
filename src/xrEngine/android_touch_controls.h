#pragma once

#if defined(XR_PLATFORM_ANDROID)

#    include <cstdint>

// Tagged SDL_MOUSEMOTION used to carry a normalized absolute tap position.
// The high bit is outside SDL's mouse-button state mask.
constexpr std::uint32_t AndroidTouchMousePositionState = 1u << 31;

constexpr unsigned AndroidTouchControlCount = 31;

struct AndroidTouchState
{
    std::uint32_t held;
    std::uint32_t pressed;
};

AndroidTouchState ConsumeAndroidTouchState() noexcept;

#endif
