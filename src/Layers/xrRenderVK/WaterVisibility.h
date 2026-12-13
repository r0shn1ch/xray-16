#pragma once

#include "FrameContext.h"
#include <algorithm>

namespace xray::render::vulkan
{
// Each slot is read and reset only after FrameContext has retired its GPU work.
// A query encloses the actual depth-tested water draw, never glass or the HUD.
class WaterVisibility
{
    struct Slot
    {
        VkQueryPool pool{};
        uint32_t capacity{}, used{};
        bool complete{};
        uint64_t revision{};
        std::vector<uint32_t> surfaces;
    };
    std::array<Slot, FrameContext::FramesInFlight> slots_{};
    std::vector<uint32_t> samples_;
    std::vector<uint32_t> visible_surfaces_;
    bool known_{};
    Slot* current_{};
    bool unavailable_{};
    PFN_vkCmdBeginQuery begin_{};
    PFN_vkCmdEndQuery end_{};

public:
    bool visible(uint32_t surface) const
    {
        return !known_ || std::binary_search(visible_surfaces_.begin(), visible_surfaces_.end(), surface);
    }

    bool prepare(VkDevice device, const FrameDispatch& vk, const FrameRecordingContext& frame, size_t surfaces,
        uint64_t revision = 0)
    {
        current_ = nullptr;
        visible_surfaces_.clear();
        known_ = false;
        if (unavailable_ || !surfaces || surfaces > UINT32_MAX || frame.frame_index >= slots_.size() ||
            !vk.create_query_pool || !vk.destroy_query_pool || !vk.cmd_reset_query_pool ||
            !vk.cmd_begin_query || !vk.cmd_end_query || !vk.get_query_pool_results)
            return true;
        auto& slot = slots_[frame.frame_index];
        bool visible = true;
        if (slot.complete && slot.revision == revision)
        {
            // Zero draws means the scene traversal itself rejected all water.
            // Never wait on a query or interpret an unreadable result as hidden.
            visible = false;
            if (slot.used)
            {
                samples_.resize(slot.used);
                const auto status = vk.get_query_pool_results(device, slot.pool, 0, slot.used,
                    samples_.size() * sizeof(uint32_t), samples_.data(), sizeof(uint32_t), 0);
                visible = status != VK_SUCCESS;
                if (!visible)
                {
                    for (uint32_t i = 0; i < slot.used; ++i)
                        if (samples_[i]) visible_surfaces_.push_back(slot.surfaces[i]);
                    std::sort(visible_surfaces_.begin(), visible_surfaces_.end());
                    visible = !visible_surfaces_.empty();
                }
                known_ = status == VK_SUCCESS;
            }
            else
                known_ = true;
        }
        if (slot.capacity < surfaces)
        {
            if (slot.pool)
                vk.destroy_query_pool(device, slot.pool, nullptr);
            slot = {};
            known_ = false;
            VkQueryPoolCreateInfo info{};
            info.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
            info.queryType = VK_QUERY_TYPE_OCCLUSION;
            info.queryCount = static_cast<uint32_t>(surfaces);
            VkQueryPool pool{};
            if (vk.create_query_pool(device, &info, nullptr, &pool) != VK_SUCCESS)
            {
                // Allocation is optional. Retry only when recreating the targets.
                unavailable_ = true;
                return true;
            }
            slot.pool = pool;
            slot.capacity = info.queryCount;
            visible = true;
        }
        // Unused queries stay reset. Only reset the prefix submitted on the
        // previous use of this frame slot, except after allocation or discard.
        const auto reset = slot.complete ? slot.used : slot.capacity;
        if (reset) vk.cmd_reset_query_pool(frame.command_buffer, slot.pool, 0, reset);
        slot.revision = revision;
        slot.surfaces.resize(slot.capacity);
        slot.used = 0;
        slot.complete = true;
        current_ = &slot;
        begin_ = vk.cmd_begin_query;
        end_ = vk.cmd_end_query;
        return visible;
    }

    void begin(VkCommandBuffer command, uint32_t surface = 0)
    {
        if (!current_) return;
        if (current_->used == current_->capacity)
        {
            // A repeated visual can produce more draws than the level inventory.
            current_->complete = false;
            current_ = nullptr;
            return;
        }
        current_->surfaces[current_->used] = surface;
        begin_(command, current_->pool, current_->used, 0);
    }

    void end(VkCommandBuffer command)
    {
        if (current_)
            end_(command, current_->pool, current_->used++);
    }

    void invalidate()
    {
        current_ = nullptr;
        known_ = false;
        for (auto& slot : slots_) slot.complete = false;
    }

    void destroy(VkDevice device, const FrameDispatch& vk)
    {
        invalidate();
        unavailable_ = false;
        for (auto& slot : slots_)
        {
            if (slot.pool) vk.destroy_query_pool(device, slot.pool, nullptr);
            slot = {};
        }
    }
};
}
