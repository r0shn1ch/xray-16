#pragma once

#include "xrCommon/xr_vector.h"
#include "xrCommon/xr_smart_pointers.h"
#include <algorithm>
#include <cstdint>
#include <memory>
#include <utility>

namespace xray::render::framegraph
{
template <typename Descriptor, typename Resource>
class ResourcePool
{
public:
    template <typename Compatible, typename Create>
    Resource* acquire(const Descriptor& descriptor, Compatible&& compatible, Create&& create)
    {
        Entry* fallback = nullptr;
        for (auto& entry : m_entries)
        {
            if (entry.in_use)
                continue;
            if (entry.descriptor == descriptor)
            {
                entry.in_use = true;
                return entry.resource.get();
            }
            if (!fallback && compatible(entry.descriptor, descriptor))
                fallback = &entry;
        }
        if (fallback)
        {
            fallback->in_use = true;
            return fallback->resource.get();
        }

        auto resource = create();
        if (!resource)
            return nullptr;
        m_entries.push_back({ descriptor, std::move(resource), m_frame, true });
        return m_entries.back().resource.get();
    }

    // The backend must establish GPU completion for every queue using the resource.
    bool release(Resource* resource)
    {
        for (auto& entry : m_entries)
        {
            if (entry.resource.get() == resource && entry.in_use)
            {
                entry.in_use = false;
                entry.last_used = m_frame;
                return true;
            }
        }
        return false;
    }

    void tick()
    {
        ++m_frame;
        m_entries.erase(std::remove_if(m_entries.begin(), m_entries.end(),
                           [this](const Entry& entry)
                           {
                               return !entry.in_use && m_frame - entry.last_used >= EVICT_AFTER_FRAMES;
                           }),
            m_entries.end());
    }

    template <class Visitor>
    void visit_idle(Visitor visit) const
    {
        for (const auto& entry : m_entries)
            if (!entry.in_use)
                visit(*entry.resource);
    }

    bool evict_idle()
    {
        const auto before = m_entries.size();
        m_entries.erase(std::remove_if(m_entries.begin(), m_entries.end(),
                           [](const Entry& entry)
                           {
                               return !entry.in_use;
                           }),
            m_entries.end());
        return m_entries.size() != before;
    }

    void reset()
    {
        m_entries.clear();
        m_frame = 0;
    }

private:
    struct Entry
    {
        Descriptor descriptor;
        xr_unique_ptr<Resource> resource;
        uint64_t last_used;
        bool in_use;
    };

    static constexpr uint64_t EVICT_AFTER_FRAMES = 4;
    xr_vector<Entry> m_entries;
    uint64_t m_frame{};
};
} // namespace xray::render::framegraph
