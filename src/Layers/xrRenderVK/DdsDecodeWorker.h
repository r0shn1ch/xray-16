#pragma once

#include "DdsTexture.h"
#include "xrCommon/xr_string.h"
#include "xrCommon/xr_smart_pointers.h"
#include <condition_variable>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>

namespace xray::render::vulkan
{
// One persistent decoder per level load. Only the owner calls submit/take.
// The worker reads immutable pinned bytes, never the VFS or a Vulkan pool.
class DdsDecodeWorker
{
public:
    // Bound the one speculative reader, GLI source copy and expanded pixels.
    // BC1 -> RGBA8 and BC6H -> RGBA16F both expand by at most 8x. Reserve
    // alignment and copy records for the decoder's largest DX10 cube array.
    static constexpr size_t BUDGET = 32u * 1024u * 1024u;
    static constexpr size_t METADATA = 2048u * 6u * 15u * (sizeof(VkBufferImageCopy) + 3u);
    static_assert(BUDGET > METADATA);
    static constexpr size_t max_input = (BUDGET - METADATA) / 10u;

    static bool fits(size_t bytes)
    {
        return bytes && bytes <= max_input;
    }

    struct Job
    {
        xr_string key;
        xr_shared_ptr<const void> bytes;
        size_t size{};
        bool bc{};
        uint32_t limit{}, skip{};
    };

    struct Result
    {
        DdsTexture texture;
        xr_string error;
        bool ok{};
    };

    DdsDecodeWorker()
        : m_worker(
              [this]
              {
                  run();
              })
    {}

    ~DdsDecodeWorker()
    {
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_stopping = true;
        }
        m_changed.notify_one();
        m_worker.join();
    }

    bool submit(Job job)
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        if (m_state != State::Empty || !job.bytes || !fits(job.size))
            return false;
        m_job = std::move(job);
        m_state = State::Queued;
        m_changed.notify_one();
        return true;
    }

    // A skipped optional binding must not stall a later visible request.
    // Never wait on an unrelated decode. Release it once the worker is done.
    bool discard_ready()
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        if (m_state != State::Ready)
            return false;
        m_result = {};
        m_job = {};
        m_state = State::Empty;
        return true;
    }

    bool take(const xr_string& key, Result& result, bool wait = true)
    {
        std::unique_lock<std::mutex> lock(m_mutex);
        if (m_state == State::Empty || m_job.key != key)
            return false;
        if (!wait && m_state != State::Ready)
            return false;
        m_changed.wait(lock,
            [this]
            {
                return m_state == State::Ready;
            });
        result = std::move(m_result);
        m_result = {};
        m_job = {}; // Release the reader on the VFS owner thread.
        m_state = State::Empty;
        return true;
    }

private:
    void run()
    {
        std::unique_lock<std::mutex> lock(m_mutex);
        for (;;)
        {
            m_changed.wait(lock,
                [this]
                {
                    return m_stopping || m_state == State::Queued;
                });
            if (m_stopping)
                return;
            lock.unlock();
            try
            {
                m_result.ok = decode_dds(m_job.bytes.get(), m_job.size, m_job.bc, m_result.texture, m_result.error, m_job.limit, m_job.skip);
            }
            catch (...)
            {
                m_result.ok = false;
                m_result.texture = {};
            }
            lock.lock();
            m_state = State::Ready;
            m_changed.notify_one();
        }
    }

    enum class State
    {
        Empty,
        Queued,
        Ready
    };
    State m_state{};
    bool m_stopping{};
    Job m_job;
    Result m_result;
    std::mutex m_mutex;
    std::condition_variable m_changed;
    std::thread m_worker;
};
} // namespace xray::render::vulkan
