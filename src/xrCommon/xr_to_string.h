#pragma once
#include "xr_string.h"
#include <charconv>
#include <limits>
#include <type_traits>

template <typename T>
inline xr_string xr_to_string(T value)
{
    static_assert(std::is_integral_v<T> || std::is_enum_v<T>);
    // Unary plus promotes small integer types and unscoped enums.
    char buffer[std::numeric_limits<decltype(+value)>::digits10 + 3];
    const auto result = std::to_chars(buffer, buffer + sizeof(buffer), +value);
    return xr_string(buffer, result.ptr);
}
