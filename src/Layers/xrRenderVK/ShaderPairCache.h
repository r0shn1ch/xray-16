#pragma once
#include <array>
#include <cstdint>
#include "xrCommon/xr_string.h"

namespace xray::render::vulkan
{
// Borrowed unordered_map values survive rehashes. Invalidate before replacing
// or destroying the registry. Exact names and variant guard hash collisions.
template <class Value> class ShaderPairCache
{
    struct Entry { xr_string vertex, fragment; uint64_t variant{}; const Value* value{}; };
    std::array<Entry,128> m_entries{};
    mutable size_t m_last_hit{};
    static size_t slot(const char* vertex, const char* fragment, uint64_t variant)
    {
        uint64_t hash=14695981039346656037ull;
        for (const char* name : {vertex,fragment})
        {
            for (const unsigned char* p=reinterpret_cast<const unsigned char*>(name);*p;++p)
                hash=(hash^*p)*1099511628211ull;
            hash=(hash^0xffu)*1099511628211ull;
        }
        for (unsigned shift = 0; shift < 64; shift += 8)
            hash=(hash^static_cast<uint8_t>(variant >> shift))*1099511628211ull;
        return size_t(hash)%128;
    }
    static bool matches(const Entry& item, const char* vertex, const char* fragment, uint64_t variant)
    {
        return item.value && item.variant == variant && item.vertex == vertex && item.fragment == fragment;
    }
public:
    const Value* find(const char* vertex, const char* fragment, uint64_t variant = 0) const
    {
        // Adjacent draws often use the same shader pair. Compare that key
        // before hashing both names again.
        const auto& last = m_entries[m_last_hit];
        if (matches(last, vertex, fragment, variant))
            return last.value;
        const size_t index = slot(vertex, fragment, variant);
        const auto& item = m_entries[index];
        if (!matches(item, vertex, fragment, variant))
            return nullptr;
        m_last_hit = index;
        return item.value;
    }
    void remember(const char* vertex, const char* fragment, const Value* value, uint64_t variant = 0)
    {
        if (!value) return;
        m_last_hit = slot(vertex, fragment, variant);
        auto& item = m_entries[m_last_hit];
        item.vertex=vertex;item.fragment=fragment;item.variant=variant;item.value=value;
    }
    void clear() { for(auto& item:m_entries)item.value=nullptr; }
};
}
