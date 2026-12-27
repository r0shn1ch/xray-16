#pragma once

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cwchar>
#include <limits>
#include <locale>

#define sprintf_s std::snprintf

#ifndef _countof
#define _countof(array) (sizeof(array) / sizeof((array)[0]))
#endif

inline int wcscpy_s(wchar_t* dest, size_t capacity, const wchar_t* text)
{
    if (!dest || !capacity)
        return EINVAL;
    if (!text || std::wcslen(text) >= capacity)
    {
        dest[0] = 0;
        return text ? ERANGE : EINVAL;
    }
    std::wcscpy(dest, text);
    return 0;
}

template <size_t Size>
inline int wcscpy_s(wchar_t (&dest)[Size], const wchar_t* text)
{
    return wcscpy_s(dest, Size, text);
}

inline int strcpy_s(char* dest, size_t capacity, const char* text)
{
    if (!dest || !capacity)
        return EINVAL;
    if (!text || std::strlen(text) >= capacity)
    {
        dest[0] = 0;
        return text ? ERANGE : EINVAL;
    }
    std::strcpy(dest, text);
    return 0;
}

inline int wcstombs_s(size_t* written, char* dest, size_t capacity, const wchar_t* text, size_t count)
{
    if (written)
        *written = 0;
    if (!text || !dest || !capacity)
        return EINVAL;
    size_t size = std::wcstombs(dest, text, std::min(capacity - 1, count));
    if (size == size_t(-1))
    {
        dest[0] = 0;
        return EILSEQ;
    }
    dest[size] = 0;
    if (written)
        *written = size + 1;
    return 0;
}
