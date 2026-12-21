#pragma once

#include "ScenePass.h"
#include "NvrhiCommands.h"
#include "OpaqueWorkerPools.h"
#include "xrCommon/xr_vector.h"
#include <cassert>
#include <cstring>
#include <type_traits>
#include <utility>
#include <variant>

namespace xray::render::vulkan
{
// Recorded in final draw order. Only Vulkan resources owned by the frame
// outlive the producer. No command keeps a pointer into game or stack data.
class OpaquePacket
{
    struct Pipeline
    {
        VkPipeline value;
    };

    struct Vertices
    {
        uint32_t first, count, start;
    };

    struct Indices
    {
        VkBuffer buffer;
        VkDeviceSize offset;
        VkIndexType type;
    };

    struct Sets
    {
        VkPipelineLayout layout;
        uint32_t first, count, start, dynamic_count, dynamic_start;
    };

    struct Push
    {
        VkPipelineLayout layout;
        VkShaderStageFlags stages;
        uint32_t offset, size, start;
    };

    struct Indirect
    {
        VkBuffer buffer;
        VkDeviceSize offset;
        VkBuffer counter;
        VkDeviceSize counter_offset;
        uint32_t count, stride;
    };

    struct Draw
    {
        uint32_t count, instances, first, base;
    };

    struct Marker
    {
        FrameRecordingContext::TimestampRange timestamp;
        PFN_vkCmdSetCheckpointNV checkpoint;
        uintptr_t tag;
        uint32_t boundary;
        VkPipelineStageFlagBits stage;
    };

    using Command = std::variant<Marker, Pipeline, VkViewport, VkRect2D, Vertices, Indices, Sets, Push, VkDrawIndexedIndirectCommand, Indirect, Draw>;
    xr_vector<Command> commands_;
    xr_vector<VkBuffer> vertices_;
    xr_vector<VkDeviceSize> offsets_;
    xr_vector<VkDescriptorSet> sets_;
    xr_vector<uint32_t> dynamic_, constants_;
    uint32_t order_{}, draws_{};
    ScenePassDispatch dispatch_{};

    explicit OpaquePacket(uint32_t order, const ScenePassDispatch& vk) : order_(order), dispatch_(vk) {}
    friend class OpaqueCapture;

public:
    uint32_t order() const
    {
        return order_;
    }

    uint32_t draws() const
    {
        return draws_;
    }

    size_t command_count() const
    {
        return commands_.size();
    }

    void replay(VkCommandBuffer command) const
    {
        OpaqueReplayState state{};
        replay(command, state);
    }

    void replay(VkCommandBuffer command, OpaqueReplayState& state) const
    {
        const auto& vk = dispatch_;
        constexpr auto graphics = VK_PIPELINE_BIND_POINT_GRAPHICS;
        for (const auto& entry : commands_)
            std::visit(
                [&](const auto& op)
                {
                    using T = std::decay_t<decltype(op)>;
                    if constexpr (std::is_same_v<T, Marker>)
                    {
                        if (op.checkpoint)
                            op.checkpoint(command, reinterpret_cast<const void*>(op.tag));
                        op.timestamp.mark(command, op.boundary, op.stage);
                    }
                    else if (!draws_)
                        return;
                    else if constexpr (std::is_same_v<T, Pipeline>)
                    {
                        if (state.pipeline != op.value)
                            rhi_commands::pipeline(vk.cmd_bind_pipeline, command, graphics, op.value, vk.deferred_pipelines.get());
                        state.pipeline = op.value;
                    }
                    else if constexpr (std::is_same_v<T, VkViewport>)
                        rhi_commands::rasterRegion(vk.cmd_set_viewport, nullptr, command, &op, nullptr);
                    else if constexpr (std::is_same_v<T, VkRect2D>)
                        rhi_commands::rasterRegion(nullptr, vk.cmd_set_scissor, command, nullptr, &op);
                    else if constexpr (std::is_same_v<T, Vertices>)
                        rhi_commands::vertices(vk.cmd_bind_vertex_buffers, command, op.first, op.count, vertices_.data() + op.start, offsets_.data() + op.start);
                    else if constexpr (std::is_same_v<T, Indices>)
                        rhi_commands::indices(vk.cmd_bind_index_buffer, command, op.buffer, op.offset, op.type);
                    else if constexpr (std::is_same_v<T, Sets>)
                        rhi_commands::sets(vk.cmd_bind_descriptor_sets, command, graphics, op.layout, op.first, op.count, sets_.data() + op.start,
                            op.dynamic_count, op.dynamic_count ? dynamic_.data() + op.dynamic_start : nullptr);
                    else if constexpr (std::is_same_v<T, Push>)
                        rhi_commands::constantRange(vk.cmd_push_constants, command, op.layout, op.stages, op.offset, op.size, constants_.data() + op.start);
                    else if constexpr (std::is_same_v<T, VkDrawIndexedIndirectCommand>)
                        rhi_commands::indexed(vk.cmd_draw_indexed, command, op.indexCount, op.instanceCount, op.firstIndex, op.vertexOffset, op.firstInstance);
                    else if constexpr (std::is_same_v<T, Indirect>)
                    {
                        if (op.counter)
                            rhi_commands::indexedCount(vk.cmd_draw_indexed_indirect_count, command, op.buffer, op.offset, op.counter, op.counter_offset,
                                op.count, op.stride);
                        else
                            rhi_commands::indexedIndirect(vk.cmd_draw_indexed_indirect, command, op.buffer, op.offset, op.count, op.stride);
                    }
                    else
                        rhi_commands::draw(vk.cmd_draw, command, op.count, op.instances, op.first, op.base);
                },
                entry);
    }
};

// Scoped on the render thread only. The command cache must be flushed and
// invalidated at each boundary, including the first draw of the next packet.
class OpaqueCapture
{
    using Packet = OpaquePacket;
    inline static thread_local Packet* active_{};
    inline static thread_local xr_vector<Packet>* output_{};

    static void split()
    {
        const auto next = active_->order_ + 1;
        const auto dispatch = active_->dispatch_;
        output_->push_back(std::move(*active_));
        *active_ = Packet(next, dispatch);
    }

    static void marker(const FrameRecordingContext& frame, FrameRecordingContext::SampledPass pass, uint32_t boundary, VkPipelineStageFlagBits stage)
    {
        const auto& range = frame.pass_timestamps[static_cast<size_t>(pass)];
        if (!range.pool && !frame.cmd_set_checkpoint)
            return;
        const uintptr_t tag = (uintptr_t{ frame.checkpoint_frame } << FrameRecordingContext::CheckpointPassBits) | (static_cast<uintptr_t>(pass) * 2 + boundary);
        active_->commands_.emplace_back(Packet::Marker{ range, frame.cmd_set_checkpoint, tag, boundary, stage });
    }

    ScenePassDispatch& vk_;
    Packet packet_;
    rhi_commands::Cache* previous_{};

    static void VKAPI_PTR pipeline(VkCommandBuffer, VkPipelineBindPoint point, VkPipeline value)
    {
        assert(point == VK_PIPELINE_BIND_POINT_GRAPHICS);
        active_->commands_.emplace_back(Packet::Pipeline{ value });
    }

    static void VKAPI_PTR viewport(VkCommandBuffer, uint32_t first, uint32_t count, const VkViewport* value)
    {
        assert(!first && count == 1);
        active_->commands_.emplace_back(*value);
    }

    static void VKAPI_PTR scissor(VkCommandBuffer, uint32_t first, uint32_t count, const VkRect2D* value)
    {
        assert(!first && count == 1);
        active_->commands_.emplace_back(*value);
    }

    static void VKAPI_PTR vertices(VkCommandBuffer, uint32_t first, uint32_t count, const VkBuffer* buffers, const VkDeviceSize* offsets)
    {
        auto& p = *active_;
        p.commands_.emplace_back(Packet::Vertices{ first, count, uint32_t(p.vertices_.size()) });
        p.vertices_.insert(p.vertices_.end(), buffers, buffers + count);
        p.offsets_.insert(p.offsets_.end(), offsets, offsets + count);
    }

    static void VKAPI_PTR indices(VkCommandBuffer, VkBuffer buffer, VkDeviceSize offset, VkIndexType type)
    {
        active_->commands_.emplace_back(Packet::Indices{ buffer, offset, type });
    }

    static void VKAPI_PTR sets(VkCommandBuffer, VkPipelineBindPoint point, VkPipelineLayout layout, uint32_t first, uint32_t count,
        const VkDescriptorSet* values, uint32_t dynamic_count, const uint32_t* offsets)
    {
        assert(point == VK_PIPELINE_BIND_POINT_GRAPHICS);
        auto& p = *active_;
        p.commands_.emplace_back(Packet::Sets{ layout, first, count, uint32_t(p.sets_.size()), dynamic_count, uint32_t(p.dynamic_.size()) });
        p.sets_.insert(p.sets_.end(), values, values + count);
        if (dynamic_count)
            p.dynamic_.insert(p.dynamic_.end(), offsets, offsets + dynamic_count);
    }

    static void VKAPI_PTR push(VkCommandBuffer, VkPipelineLayout layout, VkShaderStageFlags stages, uint32_t offset, uint32_t size, const void* data)
    {
        auto& p = *active_;
        const auto start = uint32_t(p.constants_.size());
        p.commands_.emplace_back(Packet::Push{ layout, stages, offset, size, start });
        p.constants_.resize(start + size / 4);
        std::memcpy(p.constants_.data() + start, data, size);
    }

    static void VKAPI_PTR indexed(VkCommandBuffer, uint32_t count, uint32_t instances, uint32_t first, int32_t vertex, uint32_t base)
    {
        active_->commands_.emplace_back(VkDrawIndexedIndirectCommand{ count, instances, first, vertex, base });
        ++active_->draws_;
    }

    static void VKAPI_PTR indirect_count(VkCommandBuffer, VkBuffer buffer, VkDeviceSize offset, VkBuffer counter, VkDeviceSize counter_offset, uint32_t count,
        uint32_t stride)
    {
        active_->commands_.emplace_back(Packet::Indirect{ buffer, offset, counter, counter_offset, count, stride });
        ++active_->draws_;
    }

    static void VKAPI_PTR indirect(VkCommandBuffer command, VkBuffer buffer, VkDeviceSize offset, uint32_t count, uint32_t stride)
    {
        indirect_count(command, buffer, offset, VK_NULL_HANDLE, 0, count, stride);
    }

    static void VKAPI_PTR draw(VkCommandBuffer, uint32_t count, uint32_t instances, uint32_t first, uint32_t base)
    {
        active_->commands_.emplace_back(Packet::Draw{ count, instances, first, base });
        ++active_->draws_;
    }

    void restore()
    {
        if (active_ != &packet_)
            return;
        rhi_commands::resume(previous_);
        vk_ = packet_.dispatch_;
        active_ = nullptr;
        output_ = nullptr;
    }

public:
    OpaqueCapture(ScenePassDispatch& vk, uint32_t order) : vk_(vk), packet_(order, vk)
    {
        assert(!active_);
        previous_ = rhi_commands::suspend();
        active_ = &packet_;
        vk.cmd_bind_pipeline = pipeline;
        vk.cmd_set_viewport = viewport;
        vk.cmd_set_scissor = scissor;
        vk.cmd_bind_vertex_buffers = vertices;
        vk.cmd_bind_index_buffer = indices;
        vk.cmd_push_constants = push;
        vk.cmd_bind_descriptor_sets = sets;
        vk.cmd_draw_indexed = indexed;
        if (vk.cmd_draw_indexed_indirect)
            vk.cmd_draw_indexed_indirect = indirect;
        if (vk.cmd_draw_indexed_indirect_count)
            vk.cmd_draw_indexed_indirect_count = indirect_count;
        if (vk.cmd_draw)
            vk.cmd_draw = draw;
    }

    void collect(FrameRecordingContext& frame, xr_vector<Packet>& packets)
    {
        output_ = &packets;
        frame.opaque_marker = marker;
        frame.opaque_boundary = split;
    }

    OpaqueCapture(const OpaqueCapture&) = delete;

    ~OpaqueCapture()
    {
        restore();
    }

    Packet finish()
    {
        restore();
        return std::move(packet_);
    }
};
} // namespace xray::render::vulkan
