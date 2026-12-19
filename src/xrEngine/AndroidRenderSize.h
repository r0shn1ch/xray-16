#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>

inline bool android_render_size_is_auto(const char* params)
{
    return params && std::strstr(params, "-android-render-auto");
}

inline unsigned android_render_scale_percent(const char* params)
{
    constexpr char option[] = "-android-render-scale ";
    const char* argument = params ? std::strstr(params, option) : nullptr;
    if (!argument)
        return 0;
    unsigned percent = 100;
    if (std::sscanf(argument + sizeof(option) - 1, "%u", &percent) != 1)
        return 100;
    return std::clamp(percent, 35u, 100u);
}

inline unsigned android_scaled_dimension(unsigned native, unsigned percent)
{
    const auto scaled = static_cast<unsigned>((uint64_t(native) * percent + 50u) / 100u);
    return percent == 100 ? native : std::min(native, std::max(320u, scaled & ~1u));
}

inline bool android_render_size(const char* params, unsigned& width, unsigned& height)
{
    const auto read = [params](const char* option, unsigned& dimension)
    {
        const char* argument = params ? std::strstr(params, option) : nullptr;
        unsigned value = 0;
        if (!argument || std::sscanf(argument + std::strlen(option), "%u", &value) != 1 || value < 320)
            return false;
        dimension = value & ~1u;
        return true;
    };
    return read("-android-render-width ", width) && read("-android-render-height ", height);
}

inline bool android_render_size_requested(const char* params)
{
    unsigned width = 0;
    unsigned height = 0;
    return android_render_scale_percent(params) || android_render_size(params, width, height);
}
