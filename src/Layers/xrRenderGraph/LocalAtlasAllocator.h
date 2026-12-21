#pragma once

#include "xrCommon/xr_vector.h"
#include <array>
#include <cstdint>

namespace xray::render::framegraph
{
// Quad-tree allocator shared by static and dynamic local shadow atlas views.
constexpr uint32_t LOCAL_SHADOW_ATLAS = 4096;
constexpr uint32_t LOCAL_ATLAS_LEVELS = 6;
// A complete quadtree has 1 + 4 + ... + 4^(levels - 1) nodes.
constexpr uint32_t LOCAL_ATLAS_NODES = ((1u << (2 * LOCAL_ATLAS_LEVELS)) - 1) / 3;
static_assert(LOCAL_ATLAS_NODES <= UINT16_MAX && LOCAL_SHADOW_ATLAS <= UINT16_MAX);

struct LocalAtlasAllocator
{
    uint16_t nodeX[LOCAL_ATLAS_NODES] = {};
    uint16_t nodeY[LOCAL_ATLAS_NODES] = {};
    uint8_t nodeLevel[LOCAL_ATLAS_NODES] = {};
    uint8_t nodeState[LOCAL_ATLAS_NODES] = {};
    uint16_t nodeSlot[LOCAL_ATLAS_NODES] = {};
    xr_vector<uint32_t> freeList[LOCAL_ATLAS_LEVELS];
    uint32_t usedTexels = 0;
    bool built = false;

    void Reset(uint32_t width = LOCAL_SHADOW_ATLAS, uint32_t height = LOCAL_SHADOW_ATLAS);
    uint32_t Alloc(uint32_t level);
    bool AllocateFaces(uint32_t level, uint32_t count, std::array<uint32_t, 6>& faces);
    void Free(uint32_t node);
    void Rect(uint32_t node, uint32_t& x, uint32_t& y, uint32_t& size) const;

    uint32_t UsedTexels() const
    {
        return usedTexels;
    }

    static uint32_t SizeOf(uint32_t level)
    {
        return LOCAL_SHADOW_ATLAS >> level;
    }

    static uint32_t LevelOf(uint32_t size);

private:
    void Build();
    void AddFreeRegion(uint32_t node, uint32_t width, uint32_t height);
    void ListPush(uint32_t node);
    void ListRemove(uint32_t node);
    uint32_t Take(uint32_t level);
};

inline uint32_t LocalAtlasAllocator::LevelOf(uint32_t size)
{
    uint32_t level = 0;
    uint32_t s = LOCAL_SHADOW_ATLAS;
    while (s > size && level + 1 < LOCAL_ATLAS_LEVELS)
    {
        s >>= 1;
        ++level;
    }
    return level;
}

inline void LocalAtlasAllocator::Build()
{
    nodeX[0] = 0;
    nodeY[0] = 0;
    nodeLevel[0] = 0;
    uint32_t base = 0;
    uint32_t count = 1;
    for (uint32_t level = 1; level < LOCAL_ATLAS_LEVELS; ++level)
    {
        const uint32_t childBase = base + count;
        const uint32_t size = SizeOf(level);
        for (uint32_t p = 0; p < count; ++p)
        {
            const uint32_t parent = base + p;
            for (uint32_t k = 0; k < 4; ++k)
            {
                const uint32_t child = childBase + p * 4 + k;
                nodeX[child] = uint16_t(nodeX[parent] + (k & 1u) * size);
                nodeY[child] = uint16_t(nodeY[parent] + (k >> 1) * size);
                nodeLevel[child] = uint8_t(level);
            }
        }
        base = childBase;
        count *= 4;
    }
    built = true;
}

inline void LocalAtlasAllocator::ListPush(uint32_t node)
{
    xr_vector<uint32_t>& list = freeList[nodeLevel[node]];
    nodeSlot[node] = uint16_t(list.size());
    list.push_back(node);
}

inline void LocalAtlasAllocator::ListRemove(uint32_t node)
{
    xr_vector<uint32_t>& list = freeList[nodeLevel[node]];
    const uint32_t pos = nodeSlot[node];
    const uint32_t last = list.back();
    list[pos] = last;
    nodeSlot[last] = uint16_t(pos);
    list.pop_back();
}

inline void LocalAtlasAllocator::AddFreeRegion(uint32_t node, uint32_t width, uint32_t height)
{
    const uint32_t x = nodeX[node], y = nodeY[node];
    if (x >= width || y >= height)
        return;
    const uint32_t level = nodeLevel[node], size = SizeOf(level);
    if (size <= width - x && size <= height - y)
    {
        nodeState[node] = 0;
        ListPush(node);
        return;
    }
    if (level + 1 == LOCAL_ATLAS_LEVELS)
        return;
    nodeState[node] = 1;
    for (uint32_t child = node * 4 + 4; child > node * 4; --child)
        AddFreeRegion(child, width, height);
}

inline void LocalAtlasAllocator::Reset(uint32_t width, uint32_t height)
{
    if (!built)
        Build();
    for (uint32_t i = 0; i < LOCAL_ATLAS_NODES; ++i)
    {
        nodeState[i] = 3;
        nodeSlot[i] = 0;
    }
    for (uint32_t l = 0; l < LOCAL_ATLAS_LEVELS; ++l)
        freeList[l].clear();
    usedTexels = 0;
    AddFreeRegion(0, width, height);
}

inline uint32_t LocalAtlasAllocator::Take(uint32_t level)
{
    uint32_t available = level;
    while (freeList[available].empty())
    {
        if (!available)
            return UINT32_MAX;
        --available;
    }

    auto& list = freeList[available];
    uint32_t node = list.back();
    list.pop_back();
    while (available < level)
    {
        nodeState[node] = 1;
        node = node * 4 + 1;
        for (uint32_t k = 3; k > 0; --k)
        {
            nodeState[node + k] = 0;
            ListPush(node + k);
        }
        ++available;
    }
    return node;
}

inline uint32_t LocalAtlasAllocator::Alloc(uint32_t level)
{
    if (!built)
        Reset();
    if (level >= LOCAL_ATLAS_LEVELS)
        return uint32_t(-1);
    const uint32_t node = Take(level);
    if (node == uint32_t(-1))
        return uint32_t(-1);
    nodeState[node] = 2;
    const uint32_t size = SizeOf(level);
    usedTexels += size * size;
    return node;
}

inline void LocalAtlasAllocator::Free(uint32_t node)
{
    if (node >= LOCAL_ATLAS_NODES || nodeState[node] != 2)
        return;
    uint32_t level = nodeLevel[node];
    const uint32_t size = SizeOf(level);
    usedTexels -= size * size;
    nodeState[node] = 0;
    ListPush(node);
    while (level > 0)
    {
        const uint32_t parent = (node - 1) / 4;
        const uint32_t sibBase = parent * 4 + 1;
        bool all = true;
        for (uint32_t k = 0; k < 4; ++k)
            if (nodeState[sibBase + k] != 0)
                all = false;
        if (!all)
            break;
        for (uint32_t k = 0; k < 4; ++k)
        {
            ListRemove(sibBase + k);
            nodeState[sibBase + k] = 3;
        }
        node = parent;
        --level;
        nodeState[node] = 0;
        ListPush(node);
    }
}

inline void LocalAtlasAllocator::Rect(uint32_t node, uint32_t& x, uint32_t& y, uint32_t& size) const
{
    x = nodeX[node];
    y = nodeY[node];
    size = SizeOf(nodeLevel[node]);
}

inline bool LocalAtlasAllocator::AllocateFaces(uint32_t level, uint32_t count, std::array<uint32_t, 6>& faces)
{
    if (!count || count > faces.size())
        return false;
    std::array<uint32_t, 6> allocated;
    allocated.fill(UINT32_MAX);
    for (uint32_t face = 0; face < count; ++face)
    {
        allocated[face] = Alloc(level);
        if (allocated[face] == UINT32_MAX)
        {
            while (face)
                Free(allocated[--face]);
            return false;
        }
    }
    faces = allocated;
    return true;
}
} // namespace xray::render::framegraph
