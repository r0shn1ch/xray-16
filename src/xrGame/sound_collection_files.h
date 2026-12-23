#pragma once

#include <charconv>
#include <cstdint>
#include <string_view>

namespace xray::sound
{
// A collection can have an unnumbered sound followed by sparse, numerically ordered variants.
template <typename Files, typename Indices>
bool collect_variants(const Files& files, std::string_view stem, std::uint32_t maxCount, Indices& variants)
{
    constexpr std::string_view extension = ".ogg";
    bool plain = false;
    for (const auto& file : files)
    {
        std::string_view name = file.name;
        if (name.size() < stem.size() + extension.size() || name.substr(0, stem.size()) != stem ||
            name.substr(name.size() - extension.size()) != extension)
            continue;
        name.remove_prefix(stem.size());
        name.remove_suffix(extension.size());
        if (name.empty())
        {
            plain = true;
            continue;
        }
        if (name.size() > 1 && name.front() == '0')
            continue;

        std::uint32_t index;
        const auto end = name.data() + name.size();
        const auto result = std::from_chars(name.data(), end, index);
        if (result.ec == std::errc{} && result.ptr == end && index < maxCount)
            variants.insert(index);
    }
    return plain;
}
} // namespace xray::sound
