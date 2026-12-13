#include "xrEngine/stdafx.h"
#include "ClusterPageStream.h"
#include "ClusterLodSelection.h"
#include <meshoptimizer.h>
#include <algorithm>

namespace xray::render::vulkan
{
std::shared_ptr<const ClusterPageSource> ClusterPageSource::encode(const uint32_t* indices, uint32_t count)
{
    if (!indices || !count || count % 3)
        return {};
    auto source = std::make_shared<ClusterPageSource>();
    // Sequence encoding preserves triangle order and provoking vertices.
    const auto maximum = *std::max_element(indices, indices + count);
    if (maximum >= (1u << 30))
        return {};
    source->count = count;
    source->bytes.resize(meshopt_encodeIndexSequenceBound(count, size_t(maximum) + 1));
    const auto size = meshopt_encodeIndexSequence(source->bytes.data(), source->bytes.size(), indices, count);
    if (!size)
        return {};
    source->bytes.resize(size);
    source->bytes.shrink_to_fit();
    return source;
}

ClusterPageStream::ClusterPageStream() : worker_(&ClusterPageStream::run, this) {}
ClusterPageStream::~ClusterPageStream() { cancel(); }

void ClusterPageStream::cancel()
{
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stopping_ = true;
        jobs_.clear();
        ready_.clear();
    }
    signal_.notify_one();
    if (worker_.joinable())
        worker_.join();
}

bool ClusterPageStream::request(uint32_t batch, uint32_t page, std::shared_ptr<const ClusterPageSource> source)
{
    if (!source)
        return false;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (stopping_)
            return false;
        jobs_.push_back({batch, page, std::move(source)});
    }
    signal_.notify_one();
    return true;
}

bool ClusterPageStream::take(Result& result)
{
    std::lock_guard<std::mutex> lock(mutex_);
    if (ready_.empty())
        return false;
    result = std::move(ready_.front());
    ready_.pop_front();
    return true;
}

void ClusterPageStream::run()
{
    std::unique_lock<std::mutex> lock(mutex_);
    for (;;)
    {
        signal_.wait(lock, [&] { return stopping_ || !jobs_.empty(); });
        if (stopping_)
            return;
        auto job = std::move(jobs_.front());
        jobs_.pop_front();
        lock.unlock();
        const auto& source = *job.source;
        Result result{job.batch, job.page, std::vector<uint32_t>(source.count)};
        if (meshopt_decodeIndexSequence(result.indices.data(), source.count, sizeof(uint32_t),
                source.bytes.data(), source.bytes.size()) != 0)
            result.indices.clear();
        lock.lock();
        if (!stopping_)
            ready_.push_back(std::move(result));
    }
}

ClusterPagePool::ClusterPagePool(uint32_t capacity)
{
    if (capacity)
        free_.push_back({0, capacity, 0});
}

uint32_t ClusterPagePool::reserve(uint32_t count)
{
    if (!count)
        return UINT32_MAX;
    auto best = free_.end();
    for (auto it = free_.begin(); it != free_.end(); ++it)
        if (it->count >= count && (best == free_.end() || it->count < best->count))
            best = it;
    if (best == free_.end())
        return UINT32_MAX;
    const auto first = best->first;
    best->first += count;
    best->count -= count;
    if (!best->count)
        free_.erase(best);
    return first;
}

void ClusterPagePool::release(Range range)
{
    auto it = std::lower_bound(free_.begin(), free_.end(), range.first,
        [](const Range& a, uint32_t first) { return a.first < first; });
    if (it != free_.end() && range.first + range.count == it->first)
    {
        range.count += it->count;
        it = free_.erase(it);
    }
    if (it != free_.begin() && (it - 1)->first + (it - 1)->count == range.first)
        (it - 1)->count += range.count;
    else
        free_.insert(it, range);
}

void ClusterPagePool::retire(uint32_t first, uint32_t count, uint32_t readers)
{
    if (readers)
        pending_.push_back({first, count, readers});
    else
        release({first, count, 0});
}

void ClusterPagePool::complete(uint32_t slot)
{
    for (size_t i = pending_.size(); i-- > 0;)
    {
        auto& range = pending_[i];
        range.readers &= ~(1u << slot);
        if (!range.readers)
        {
            release(range);
            range = pending_.back();
            pending_.pop_back();
        }
    }
}

void ClusterPageCache::locate(Page& page, uint32_t offset)
{
    auto& h = hierarchies_[page.hierarchy];
    const auto& group = h.data->groups[page.group];
    page.offset = offset;
    h.resident[page.group] = offset != UINT32_MAX;
    h.dirty = true;
    if (offset == UINT32_MAX)
        return;
    for (uint32_t j = 0; j < group.cluster_count; ++j)
    {
        const auto id = group.first_cluster + j;
        h.data->physical_indices[id] = offset;
        offset += h.data->clusters[id].index_count;
    }
}

bool ClusterPageCache::add(ClusterLodData& data, const uint32_t* indices, std::vector<uint32_t>& roots)
{
    if (data.pages.empty())
        return data.groups.empty();
    const auto hierarchy = uint32_t(hierarchies_.size());
    hierarchies_.push_back({&data, std::vector<uint8_t>(data.pages.size()), uint32_t(pages_.size())});
    data.physical_indices.resize(data.clusters.size());
    for (uint32_t i = 0; i < data.pages.size(); ++i)
    {
        const auto& range = data.pages[i];
        const auto* begin = indices + range.first_index;
        pages_.push_back({hierarchy, i, {}});
        auto& page = pages_.back();
        if (range.parent_count)
        {
            page.source = ClusterPageSource::encode(begin, range.index_count);
            if (!page.source)
                return false;
            order_.push_back(uint32_t(pages_.size() - 1));
        }
        else
        {
            const auto offset = pool_.reserve(range.index_count);
            if (offset != roots.size())
                return false;
            locate(page, offset);
            roots.insert(roots.end(), begin, begin + range.index_count);
            page.wanted = true;
        }
    }
    return data.publish_residency(hierarchies_.back().resident);
}

ClusterPageView::ClusterPageView(const float* matrix, uint32_t width, uint32_t height) : projection(matrix)
{
    const auto length = [&](int row) {
        return std::hypot(matrix[row], matrix[row + 4], matrix[row + 8]);
    };
    scale = .5f * std::max(width * length(0), height * length(1));
    w_scale = length(3);
}

float ClusterPageView::projected_error(const ClusterLodGroup& group) const
{
    if (!cluster_lod_sphere_visible(projection, group.center, group.radius))
        return 0.f;
    float w = projection[15];
    for (unsigned i = 0; i < 3; ++i)
        w += projection[4 * i + 3] * group.center[i];
    const float error = scale * group.error / std::max(w - group.radius * w_scale, 0.05f);
    return std::isfinite(error) && error >= 0.f ? error : FLT_MAX;
}

void ClusterPageCache::update(uint32_t slot, uint32_t batch, const std::vector<ClusterPageView>& views,
    ClusterPageStream& stream)
{
    pool_.complete(slot);
    uint32_t remaining = capacity_;
    for (auto& page : pages_)
    {
        if (!page.source)
        {
            remaining -= hierarchies_[page.hierarchy].data->pages[page.group].index_count;
            continue;
        }
        page.readers &= ~(1u << slot);
        page.wanted = false;
        const auto& group = hierarchies_[page.hierarchy].data->groups[page.group];
        page.priority = 0.f;
        for (const auto& view : views)
            page.priority = std::max(page.priority, view.projected_error(group));
    }
    // A refinement's parents must precede it even when bounding spheres
    // project to very different sizes. Equal scores prefer coarser IDs.
    for (const auto& page : pages_)
    {
        if (!page.source) continue;
        const auto& h = hierarchies_[page.hierarchy];
        const auto& range = h.data->pages[page.group];
        for (uint32_t j = 0; j < range.parent_count; ++j)
        {
            auto& parent = pages_[h.first + h.data->page_parents[range.first_parent + j]];
            parent.priority = std::max(parent.priority, page.priority);
        }
    }
    std::sort(order_.begin(), order_.end(), [&](uint32_t a, uint32_t b) {
        return pages_[a].priority == pages_[b].priority ? a > b : pages_[a].priority > pages_[b].priority;
    });
    for (auto id : order_)
    {
        auto& page = pages_[id];
        if (page.source->count > remaining || page.priority <= 1.f) continue;
        const auto& h = hierarchies_[page.hierarchy];
        const auto& range = h.data->pages[page.group];
        bool eligible = true;
        for (uint32_t j = 0; j < range.parent_count; ++j)
            eligible &= pages_[h.first + h.data->page_parents[range.first_parent + j]].wanted;
        if (!eligible) continue;
        remaining -= page.source->count;
        page.wanted = true;
    }
    for (auto id : order_)
    {
        auto& page = pages_[id];
        if (!page.wanted && page.offset != UINT32_MAX && !page.pending)
        {
            pool_.retire(page.offset, page.source->count, page.readers);
            page.readers = 0;
            locate(page, UINT32_MAX);
        }
    }
    for (auto id : order_)
    {
        auto& page = pages_[id];
        if (!page.wanted || page.offset != UINT32_MAX) continue;
        page.offset = pool_.reserve(page.source->count);
        if (page.offset == UINT32_MAX) continue;
        page.pending = stream.request(batch, id, page.source);
        if (!page.pending)
        {
            pool_.retire(page.offset, page.source->count, 0);
            page.offset = UINT32_MAX;
        }
    }
}

bool ClusterPageCache::accept(const ClusterPageStream::Result& result, uint32_t* mapped)
{
    if (result.page >= pages_.size()) return false;
    auto& page = pages_[result.page];
    if (!page.pending) return false;
    page.pending = false;
    if (!page.wanted || !mapped || result.indices.size() != page.source->count)
    {
        pool_.retire(page.offset, page.source->count, 0);
        page.offset = UINT32_MAX;
        return false;
    }
    std::copy(result.indices.begin(), result.indices.end(), mapped + page.offset);
    locate(page, page.offset);
    return true;
}

void ClusterPageCache::publish(uint32_t slot)
{
    for (auto& h : hierarchies_)
    {
        if (h.dirty)
            h.data->publish_residency(h.resident);
        h.dirty = false;
    }
    for (auto id : order_)
    {
        auto& page = pages_[id];
        if (!page.pending && page.offset != UINT32_MAX)
            page.readers |= 1u << slot;
    }
}
}
