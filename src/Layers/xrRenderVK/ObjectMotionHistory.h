#pragma once

#include "xrCommon/xr_unordered_map.h"
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <iterator>
#include <utility>

namespace xray::render::vulkan
{
// CPU-side previous-MVP history for render instances. Only submitted world
// frames advance it; a missed or failed frame leaves the last visible pose.
class ObjectMotionHistory
{
public:
    enum class Kind : uint8_t
    {
        Model,
        LevelVisual
    };

    struct Key
    {
        Kind kind{};
        const void* instance{};
        const void* resource{};
        uint32_t visual{};

        bool operator==(const Key& other) const
        {
            return kind == other.kind && instance == other.instance && resource == other.resource && visual == other.visual;
        }
    };

    using Matrix = std::array<float, 16>;

    void begin_frame()
    {
        m_pending.clear();
    }

    bool stage(Key key, const Matrix& current, Matrix& previous, const Matrix* world = nullptr, bool* moved = nullptr)
    {
        if (!key.instance || !valid(current))
            return false;
        const auto found = m_submitted.find(key);
        if (found != m_submitted.end())
            previous = found->second.mvp;
        if (moved)
            *moved = found != m_submitted.end() && (!world || found->second.world != *world);
        // A visual may be submitted through more than one sector. Keep its
        // first transform for the next frame and never use this frame's pose
        // as its own previous pose.
        m_pending.emplace(key, Entry{ current, world ? *world : Matrix{} });
        return found != m_submitted.end();
    }

    void commit_frame()
    {
        m_submitted = std::move(m_pending);
        m_pending.clear();
    }

    void discard_frame()
    {
        m_pending.clear();
    }

    void reset()
    {
        m_pending.clear();
        m_submitted.clear();
    }

    void forget_instance(const void* instance)
    {
        if (!instance)
            return;
        for (auto* entries : { &m_pending, &m_submitted })
            for (auto it = entries->begin(); it != entries->end();)
                it = it->first.instance == instance ? entries->erase(it) : std::next(it);
    }

private:
    struct Entry
    {
        Matrix mvp{}, world{};
    };

    struct Hash
    {
        size_t operator()(const Key& key) const
        {
            size_t value = std::hash<const void*>{}(key.instance);
            value ^= std::hash<const void*>{}(key.resource) + size_t{ 0x9e3779b9 } + (value << 6) + (value >> 2);
            value ^= std::hash<uint32_t>{}(key.visual) + size_t{ 0x9e3779b9 } + (value << 6) + (value >> 2);
            return value ^ static_cast<size_t>(key.kind);
        }
    };

    static bool valid(const Matrix& matrix)
    {
        for (float value : matrix)
            if (!std::isfinite(value))
                return false;
        return true;
    }

    xr_unordered_map<Key, Entry, Hash> m_submitted;
    xr_unordered_map<Key, Entry, Hash> m_pending;
};
} // namespace xray::render::vulkan
