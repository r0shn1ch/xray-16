#pragma once

#include "ClusterLodBuilder.h"
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace xray::render::vulkan
{
struct ClusterPageSource
{
    std::vector<unsigned char> bytes;
    uint32_t count{};
    static std::shared_ptr<const ClusterPageSource> encode(const uint32_t* indices, uint32_t count);
};

// One worker per streaming level. Jobs own their compressed payload, never
// pointers into the level or its mapped Vulkan buffers.
class ClusterPageStream
{
public:
    struct Result
    {
        uint32_t batch, page;
        std::vector<uint32_t> indices;
    };
    ClusterPageStream();
    ~ClusterPageStream();
    bool request(uint32_t batch, uint32_t page, std::shared_ptr<const ClusterPageSource> source);
    bool take(Result& result);
    void cancel();

private:
    struct Job
    {
        uint32_t batch, page;
        std::shared_ptr<const ClusterPageSource> source;
    };
    void run();
    std::mutex mutex_;
    std::condition_variable signal_;
    std::deque<Job> jobs_;
    std::deque<Result> ready_;
    bool stopping_{};
    std::thread worker_;
};

// Index units. Retired subranges remain reserved until every frame slot
// that could have submitted a draw against the old page has completed.
class ClusterPagePool
{
public:
    explicit ClusterPagePool(uint32_t capacity);
    uint32_t reserve(uint32_t count);
    void retire(uint32_t first, uint32_t count, uint32_t readers);
    void complete(uint32_t slot);
private:
    struct Range { uint32_t first, count, readers; };
    std::vector<Range> free_, pending_;
    void release(Range range);
};

// Matrices are borrowed only during the frame's single residency update.
struct ClusterPageView
{
    const float* projection;
    float scale, w_scale;
    ClusterPageView(const float* matrix, uint32_t width, uint32_t height);
    float projected_error(const ClusterLodGroup& group) const;
};

class ClusterPageCache
{
public:
    explicit ClusterPageCache(uint32_t capacity) : pool_(capacity), capacity_(capacity) {}
    bool add(ClusterLodData& data, const uint32_t* indices, std::vector<uint32_t>& roots);
    void update(uint32_t slot, uint32_t batch, const std::vector<ClusterPageView>& views, ClusterPageStream& stream);
    bool accept(const ClusterPageStream::Result& result, uint32_t* mapped);
    void publish(uint32_t slot);
private:
    struct Hierarchy
    {
        ClusterLodData* data;
        std::vector<uint8_t> resident;
        uint32_t first;
        bool dirty{};
    };
    struct Page
    {
        uint32_t hierarchy, group;
        std::shared_ptr<const ClusterPageSource> source;
        uint32_t offset{UINT32_MAX}, readers{};
        bool pending{}, wanted{};
        float priority{};
    };
    void locate(Page& page, uint32_t offset);
    ClusterPagePool pool_;
    uint32_t capacity_;
    std::vector<Hierarchy> hierarchies_;
    std::vector<Page> pages_;
    std::vector<uint32_t> order_;
};
}
