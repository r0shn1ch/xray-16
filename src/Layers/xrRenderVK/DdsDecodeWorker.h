#pragma once

#include "DdsTexture.h"
#include "xrCommon/xr_smart_pointers.h"
#include <chrono>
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
    static constexpr size_t budget = 32u * 1024u * 1024u;
    static constexpr size_t metadata = 2048u * 6u * 15u * (sizeof(VkBufferImageCopy) + 3u);
    static_assert(budget > metadata);
    static constexpr size_t max_input = (budget - metadata) / 10u;

    static bool fits(size_t bytes)
    {
        return bytes && bytes <= max_input;
    }

    struct Job
    {
        std::string key;
        xr_shared_ptr<const void> bytes;
        size_t size{};
        bool bc{};
        uint32_t limit{}, skip{};
    };

    struct Result
    {
        DdsTexture texture;
        std::string error;
        double milliseconds{};
        bool ok{};
    };

    DdsDecodeWorker()
        : worker_(
              [this]
              {
                  run();
              })
    {}

    ~DdsDecodeWorker()
    {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
        }
        changed_.notify_one();
        worker_.join();
    }

    bool submit(Job job)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (state_ != State::Empty || !job.bytes || !fits(job.size))
            return false;
        job_ = std::move(job);
        state_ = State::Queued;
        changed_.notify_one();
        return true;
    }

    // A skipped optional binding must not stall a later visible request.
    // Never wait on an unrelated decode. Release it once the worker is done.
    bool discard_ready()
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (state_ != State::Ready)
            return false;
        result_ = {};
        job_ = {};
        state_ = State::Empty;
        return true;
    }

    bool take(const std::string& key, Result& result, bool wait = true)
    {
        std::unique_lock<std::mutex> lock(mutex_);
        if (state_ == State::Empty || job_.key != key)
            return false;
        if (!wait && state_ != State::Ready)
            return false;
        changed_.wait(lock,
            [this]
            {
                return state_ == State::Ready;
            });
        result = std::move(result_);
        result_ = {};
        job_ = {}; // Release the reader on the VFS owner thread.
        state_ = State::Empty;
        return true;
    }

private:
    void run()
    {
        std::unique_lock<std::mutex> lock(mutex_);
        for (;;)
        {
            changed_.wait(lock,
                [this]
                {
                    return stopping_ || state_ == State::Queued;
                });
            if (stopping_)
                return;
            lock.unlock();
            using Clock = std::chrono::steady_clock;
            const auto start = Clock::now();
            try
            {
                result_.ok = decode_dds(job_.bytes.get(), job_.size, job_.bc, result_.texture, result_.error, job_.limit, job_.skip);
            }
            catch (...)
            {
                result_.ok = false;
                result_.texture = {};
            }
            result_.milliseconds = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
            lock.lock();
            state_ = State::Ready;
            changed_.notify_one();
        }
    }

    enum class State
    {
        Empty,
        Queued,
        Ready
    };
    State state_{};
    bool stopping_{};
    Job job_;
    Result result_;
    std::mutex mutex_;
    std::condition_variable changed_;
    std::thread worker_;
};
} // namespace xray::render::vulkan
