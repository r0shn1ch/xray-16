#pragma once
#include "xrCommon/xr_vector.h"
#include <cstdint>

namespace xray::render::vulkan
{
// CPU copy of the exact mask consumed by both depth and ID rasterization.
// Each range belongs to one fixed mesh.
class VisibilitySelection
{
public:
    void reset(uint32_t count = 0)
    {
        m_ready = false;
        m_count = count;
        m_words.assign((uint64_t(count) + 31) / 32, 0);
    }

    void select(uint32_t first, uint32_t count)
    {
        if (m_ready || !valid(first, count))
            return;
        for (uint32_t i = first; i < first + count; ++i)
            m_words[i / 32] |= 1u << (i % 32);
    }

    const xr_vector<uint32_t>& words() const
    {
        return m_words;
    }

    void publish()
    {
        m_ready = true;
    }

    bool ready() const
    {
        return m_ready;
    }

    bool owns(uint32_t first, uint32_t count) const
    {
        if (!m_ready || !valid(first, count))
            return false;
        const uint32_t last = first + count - 1;
        for (uint32_t i = first / 32; i <= last / 32; ++i)
        {
            uint32_t mask = UINT32_MAX;
            if (i == first / 32)
                mask <<= first % 32;
            if (i == last / 32)
                mask &= UINT32_MAX >> (31 - last % 32);
            if ((m_words[i] & mask) != mask)
                return false;
        }
        return true;
    }

private:
    bool valid(uint32_t first, uint32_t count) const
    {
        return count && first < m_count && count <= m_count - first;
    }

    xr_vector<uint32_t> m_words;
    uint32_t m_count{};
    bool m_ready{};
};
} // namespace xray::render::vulkan
