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
        ready_ = false;
        count_ = count;
        words_.assign((uint64_t(count) + 31) / 32, 0);
    }

    void select(uint32_t first, uint32_t count)
    {
        if (ready_ || !valid(first, count))
            return;
        for (uint32_t i = first; i < first + count; ++i)
            words_[i / 32] |= 1u << (i % 32);
    }

    const xr_vector<uint32_t>& words() const
    {
        return words_;
    }

    void publish()
    {
        ready_ = true;
    }

    bool ready() const
    {
        return ready_;
    }

    bool owns(uint32_t first, uint32_t count) const
    {
        if (!ready_ || !valid(first, count))
            return false;
        const uint32_t last = first + count - 1;
        for (uint32_t i = first / 32; i <= last / 32; ++i)
        {
            uint32_t mask = UINT32_MAX;
            if (i == first / 32)
                mask <<= first % 32;
            if (i == last / 32)
                mask &= UINT32_MAX >> (31 - last % 32);
            if ((words_[i] & mask) != mask)
                return false;
        }
        return true;
    }

private:
    bool valid(uint32_t first, uint32_t count) const
    {
        return count && first < count_ && count <= count_ - first;
    }

    xr_vector<uint32_t> words_;
    uint32_t count_{};
    bool ready_{};
};
} // namespace xray::render::vulkan
