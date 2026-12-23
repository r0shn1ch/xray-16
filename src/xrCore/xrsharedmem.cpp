#include "stdafx.h"
#pragma hdrstop // huh?
#include "Threading/Lock.hpp"
#include <limits>

XRCORE_API smem_container* g_pSharedMemoryContainer = nullptr;

smem_container::smem_container()
#ifdef CONFIG_PROFILE_LOCKS
    : lock(MUTEX_PROFILE_ID(smem_container))
#endif // CONFIG_PROFILE_LOCKS
{
}

smem_container::~smem_container()
{
    clean();
}

smem_value* smem_container::dock(u32 dwCRC, u32 dwLength, void* ptr)
{
    VERIFY(dwCRC && dwLength && ptr);

    ScopeLock scope(&lock);
    const u64 key = (u64(dwLength) << std::numeric_limits<u32>::digits) | dwCRC;
    const auto range = container.equal_range(key);
    for (auto it = range.first; it != range.second; ++it)
        if (memcmp(it->second->value, ptr, dwLength) == 0)
            return it->second;

    // CRC and size identify candidates, while the bytes decide sharing.
    auto* result = static_cast<smem_value*>(xr_malloc(sizeof(smem_value) + dwLength));
    result->dwReference = 0;
    result->dwCRC = dwCRC;
    result->dwLength = dwLength;
    CopyMemory(result->value, ptr, dwLength);
    container.emplace(key, result);
    return result;
}

void smem_container::clean()
{
    ScopeLock scope(&lock);
    for (auto it = container.begin(); it != container.end();)
    {
        if (it->second->dwReference == 0)
        {
            xr_free(it->second);
            it = container.erase(it);
        }
        else
            ++it;
    }
    if (container.empty())
        container.rehash(0);
}

void smem_container::dump()
{
    ScopeLock scope(&lock);
    FILE* F = fopen("x:\\$smem_dump$.txt", "w");
    for (const auto& entry : container)
    {
        const auto* v = entry.second;
        fprintf(F, "%4u : crc[%6x], %u bytes\n", v->dwReference, v->dwCRC, v->dwLength);
    }
    fclose(F);
}

size_t smem_container::stat_economy() const
{
    ptrdiff_t counter = 0;
    {
        ScopeLock scope(&lock);
        counter -= sizeof(*this);
        counter -= ptrdiff_t(container.bucket_count() * sizeof(void*));
        // Account for the key, block pointer and node link. Allocator
        // overhead is implementation dependent.
        constexpr ptrdiff_t node_size = sizeof(BlockIndex::value_type) + sizeof(void*);
        for (const auto& entry : container)
        {
            const auto* v = entry.second;
            counter -= sizeof(smem_value);
            counter -= node_size;
            counter += ptrdiff_t((ptrdiff_t(v->dwReference) - 1) * ptrdiff_t(v->dwLength));
        }
    }

    return counter > 0 ? size_t(counter / ptrdiff_t(1024)) : 0;
}
