#pragma once
#ifndef xrsharedmemH
#define xrsharedmemH

#include "xrCommon/xr_unordered_map.h"
#include "Common/Noncopyable.hpp"

// fwd. decl.
class Lock;

#pragma pack(push, 4)
//////////////////////////////////////////////////////////////////////////
#pragma warning(push)
#pragma warning(disable : 4200)
struct XRCORE_API smem_value
{
    u32 dwReference;
    u32 dwCRC;
    u32 dwLength; // XXX: make size_t
    u32 _align_16;
    u8 value[];
};
#pragma warning(pop)
#pragma pack(pop)

//////////////////////////////////////////////////////////////////////////
class XRCORE_API smem_container : Noncopyable
{

public:
    smem_container();
    ~smem_container();

    smem_value* dock(u32 dwCRC, u32 dwLength, void* ptr);
    void clean();
    void dump();

    [[nodiscard]]
    size_t stat_economy() const;

private:
    using BlockIndex = std::unordered_multimap<u64, smem_value*, std::hash<u64>,
        std::equal_to<u64>, xr_allocator<std::pair<const u64, smem_value*>>>;
    mutable Lock lock;
    BlockIndex container;
};
XRCORE_API extern smem_container* g_pSharedMemoryContainer;

//////////////////////////////////////////////////////////////////////////
#pragma pack(push, 4)
template <class T>
class ref_smem
{
private:
    smem_value* p_;

protected:
    // ref-counting
    void _dec()
    {
        if (0 == p_)
            return;
        p_->dwReference--;
        if (0 == p_->dwReference)
            p_ = 0;
    }

public:
    void _set(ref_smem const& rhs)
    {
        smem_value* v = rhs.p_;
        if (0 != v)
            ++v->dwReference;
        _dec();
        p_ = v;
    }

    [[nodiscard]]
    const smem_value* _get() const { return p_; }
public:
    // construction
    ref_smem() { p_ = 0; }
    ref_smem(ref_smem<T> const& rhs)
    {
        p_ = 0;
        _set(rhs);
    }
    ~ref_smem() { _dec(); }
    void create(u32 dwCRC, u32 dwLength, T* ptr)
    {
        smem_value* v = g_pSharedMemoryContainer->dock(dwCRC, dwLength * sizeof(T), ptr);
        if (0 != v)
            ++v->dwReference;
        _dec();
        p_ = v;
    }

    // assignment & accessors
    ref_smem<T>& operator=(ref_smem<T> const& rhs)
    {
        _set(rhs);
        return (ref_smem<T>&)*this;
    }
    T* operator*() const { return p_ ? (T*)p_->value : 0; }
    bool operator!() const { return p_ == 0; }
    T& operator[](size_t id) { return ((T*)(p_->value))[id]; }
    const T& operator[](size_t id) const { return ((T*)(p_->value))[id]; }

    // misc func
    [[nodiscard]]
    u32 size() const
    {
        if (0 == p_)
            return 0;

        return p_->dwLength / sizeof(T);
    }

    void swap(ref_smem<T>& rhs)
    {
        smem_value* tmp = p_;
        p_ = rhs.p_;
        rhs.p_ = tmp;
    }
    bool equal(ref_smem<T>& rhs) { return p_ == rhs.p_; }

    [[nodiscard]]
    u32 ref_count() const
    {
        if (0 == p_)
            return 0;

        return p_->dwReference;
    }
};

// res_ptr == res_ptr
// res_ptr != res_ptr
// const res_ptr == ptr
// const res_ptr != ptr
// ptr == const res_ptr
// ptr != const res_ptr
// res_ptr < res_ptr
// res_ptr > res_ptr
// XXX: Make these comparison operators complete (if they are even required). Missing <= and >=.
template <class T>
IC bool operator==(ref_smem<T> const& a, ref_smem<T> const& b)
{
    return a._get() == b._get();
}
template <class T>
IC bool operator!=(ref_smem<T> const& a, ref_smem<T> const& b)
{
    return !(a==b);
}
template <class T>
IC bool operator<(ref_smem<T> const& a, ref_smem<T> const& b)
{
    return a._get() < b._get();
}
template <class T>
IC bool operator>(ref_smem<T> const& a, ref_smem<T> const& b)
{
    return a._get() > b._get();
}

// externally visible standard functionality
template <class T>
IC void swap(ref_smem<T>& lhs, ref_smem<T>& rhs)
{
    lhs.swap(rhs);
}

#pragma pack(pop)

#endif
