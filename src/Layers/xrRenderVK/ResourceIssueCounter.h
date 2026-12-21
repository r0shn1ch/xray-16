#pragma once

#include "xrCommon/xr_unordered_map.h"
#include <cstdint>
#include "xrCommon/xr_string.h"

namespace xray::render::vulkan
{
// A generation is a level or asset catalog load. The first occurrence keeps
// its full resource context in the log; retirement reports its total count.
class ResourceIssueCounter
{
public:
    bool record(const xr_string& context)
    {
        return ++m_counts[context] == 1;
    }

    template <typename Report>
    void report_repeats(Report report) const
    {
        for (const auto& [context, count] : m_counts)
            if (count > 1)
                report(context, count);
    }

    void clear()
    {
        m_counts.clear();
    }

private:
    xr_unordered_map<xr_string, uint64_t> m_counts;
};
} // namespace xray::render::vulkan
