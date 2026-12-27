#pragma once

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cwchar>
#include <mutex>
#include <pthread.h>
#include <thread>

using CRITICAL_SECTION = pthread_mutex_t;

inline void InitializeCriticalSection(CRITICAL_SECTION* section)
{
    pthread_mutexattr_t attr;
    pthread_mutexattr_init(&attr);
    pthread_mutexattr_settype(&attr, PTHREAD_MUTEX_RECURSIVE);
    pthread_mutex_init(section, &attr);
    pthread_mutexattr_destroy(&attr);
}

inline void DeleteCriticalSection(CRITICAL_SECTION* section) { pthread_mutex_destroy(section); }
inline void EnterCriticalSection(CRITICAL_SECTION* section) { pthread_mutex_lock(section); }
inline void LeaveCriticalSection(CRITICAL_SECTION* section) { pthread_mutex_unlock(section); }

using LARGE_INTEGER = int64_t;
inline void QueryPerformanceFrequency(LARGE_INTEGER* frequency) { *frequency = 1000000000; }

inline void QueryPerformanceCounter(LARGE_INTEGER* value)
{
    using namespace std::chrono;
    *value = duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
}

struct FfxHandle
{
    std::mutex mutex;
    std::condition_variable ready;
    bool signaled{};
    std::thread thread;
};

using HANDLE = FfxHandle*;
using UINT64 = uint64_t;
using DWORD = uint32_t;
using LPVOID = void*;
#define WINAPI
#define INFINITE UINT32_MAX

inline HANDLE CreateEvent(bool initial)
{
    auto* handle = new FfxHandle;
    handle->signaled = initial;
    return handle;
}

inline void SetEvent(HANDLE handle)
{
    std::lock_guard lock(handle->mutex);
    handle->signaled = true;
    handle->ready.notify_one();
}

inline HANDLE CreateThread(void*, size_t, DWORD (*entry)(void*), void* arg, DWORD, DWORD*)
{
    auto* handle = new FfxHandle;
    handle->thread = std::thread(entry, arg);
    return handle;
}

inline void SetThreadDescription(HANDLE handle, const wchar_t* name)
{
    pthread_setname_np(handle->thread.native_handle(), std::wcsstr(name, L"Presenter") ? "FSR present" : "FSR interpolate");
}

inline void WaitForSingleObject(HANDLE handle, DWORD)
{
    if (handle->thread.joinable())
    {
        handle->thread.join();
        return;
    }
    std::unique_lock lock(handle->mutex);
    handle->ready.wait(lock, [handle] { return handle->signaled; });
    handle->signaled = false;
}

inline void CloseHandle(HANDLE handle)
{
    if (handle->thread.joinable())
        handle->thread.join();
    delete handle;
}
