#pragma once

#include <cstring>

namespace xray::render
{
inline unsigned GetTextureMipSkip(int lod, bool reduceFirst = false)
{
    const int firstLevel = reduceFirst ? 1 : 2;
    return (lod >= firstLevel) + (lod >= firstLevel + 2);
}

template <typename Entries>
inline unsigned GetTextureMipSkip(int lod, const char* name, const Entries& entries)
{
    for (const auto& entry : entries)
        if (std::strstr(name, entry.first.c_str()))
            return GetTextureMipSkip(lod, true);

    return GetTextureMipSkip(lod);
}
} // namespace xray::render
