#pragma once

#include "FrameContext.h"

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
    };
    std::array<Slot, FrameContext::FramesInFlight> slots_{};
    std::vector<uint32_t> samples_;
    Slot* current_{};
    bool unavailable_{};
    PFN_vkCmdBeginQuery begin_{};
    PFN_vkCmdEndQuery end_{};

public:
    bool prepare(VkDevice device, const FrameDispatch& vk, const FrameRecordingContext& frame, size_t surfaces)
    {
        current_ = nullptr;
        if (unavailable_ || !surfaces || surfaces > UINT32_MAX || frame.frame_index >= slots_.size() ||
            !vk.create_query_pool || !vk.destroy_query_pool || !vk.cmd_reset_query_pool ||
            !vk.cmd_begin_query || !vk.cmd_end_query || !vk.get_query_pool_results)
            return true;
        auto& slot = slots_[frame.frame_index];
        bool visible = true;
        if (slot.complete)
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
                    for (uint32_t count : samples_)
                        visible |= count != 0;
            }
        }
        if (slot.capacity < surfaces)
        {
            if (slot.pool)
                vk.destroy_query_pool(device, slot.pool, nullptr);
            slot = {};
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
        slot.used = 0;
        slot.complete = true;
        current_ = &slot;
        begin_ = vk.cmd_begin_query;
        end_ = vk.cmd_end_query;
        return visible;
    }

    void begin(VkCommandBuffer command)
    {
        if (!current_) return;
        if (current_->used == current_->capacity)
        {
            // A repeated visual can produce more draws than the level inventory.
            current_->complete = false;
            current_ = nullptr;
            return;
        }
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
