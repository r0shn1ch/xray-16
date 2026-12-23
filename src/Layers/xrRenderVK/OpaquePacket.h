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
    xr_vector<Command> m_commands;
    xr_vector<VkBuffer> m_vertices;
    xr_vector<VkDeviceSize> m_offsets;
    xr_vector<VkDescriptorSet> m_sets;
    xr_vector<uint32_t> m_dynamic, m_constants;
    uint32_t m_order{}, m_draws{};
    ScenePassDispatch m_dispatch{};

    explicit OpaquePacket(uint32_t order, const ScenePassDispatch& vk) : m_order(order), m_dispatch(vk) {}
    friend class OpaqueCapture;

public:
    uint32_t order() const
    {
        return m_order;
    }

    uint32_t draws() const
    {
        return m_draws;
    }

    size_t command_count() const
    {
        return m_commands.size();
    }

    void replay(VkCommandBuffer command) const
    {
        OpaqueReplayState state{};
        replay(command, state);
    }

    void replay(VkCommandBuffer command, OpaqueReplayState& state) const
    {
        const auto& vk = m_dispatch;
        constexpr auto graphics = VK_PIPELINE_BIND_POINT_GRAPHICS;
        for (const auto& entry : m_commands)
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
                    else if (!m_draws)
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
                        rhi_commands::vertices(vk.cmd_bind_vertex_buffers, command, op.first, op.count, m_vertices.data() + op.start, m_offsets.data() + op.start);
                    else if constexpr (std::is_same_v<T, Indices>)
                        rhi_commands::indices(vk.cmd_bind_index_buffer, command, op.buffer, op.offset, op.type);
                    else if constexpr (std::is_same_v<T, Sets>)
                        rhi_commands::sets(vk.cmd_bind_descriptor_sets, command, graphics, op.layout, op.first, op.count, m_sets.data() + op.start,
                            op.dynamic_count, op.dynamic_count ? m_dynamic.data() + op.dynamic_start : nullptr);
                    else if constexpr (std::is_same_v<T, Push>)
                        rhi_commands::constantRange(vk.cmd_push_constants, command, op.layout, op.stages, op.offset, op.size, m_constants.data() + op.start);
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
    inline static thread_local Packet* s_active{};
    inline static thread_local xr_vector<Packet>* s_output{};

    static void split()
    {
        const auto next = s_active->m_order + 1;
        const auto dispatch = s_active->m_dispatch;
        s_output->push_back(std::move(*s_active));
        *s_active = Packet(next, dispatch);
    }

    static void marker(const FrameRecordingContext& frame, FrameRecordingContext::SampledPass pass, uint32_t boundary, VkPipelineStageFlagBits stage)
    {
        const auto& range = frame.pass_timestamps[static_cast<size_t>(pass)];
        if (!range.pool && !frame.cmd_set_checkpoint)
            return;
        const uintptr_t tag = (uintptr_t{ frame.checkpoint_frame } << FrameRecordingContext::CHECKPOINT_PASS_BITS) | (static_cast<uintptr_t>(pass) * 2 + boundary);
        s_active->m_commands.emplace_back(Packet::Marker{ range, frame.cmd_set_checkpoint, tag, boundary, stage });
    }

    ScenePassDispatch& m_vk;
    Packet m_packet;
    rhi_commands::Cache* m_previous{};

    static void VKAPI_PTR pipeline(VkCommandBuffer, VkPipelineBindPoint point, VkPipeline value)
    {
        assert(point == VK_PIPELINE_BIND_POINT_GRAPHICS);
        s_active->m_commands.emplace_back(Packet::Pipeline{ value });
    }

    static void VKAPI_PTR viewport(VkCommandBuffer, uint32_t first, uint32_t count, const VkViewport* value)
    {
        assert(!first && count == 1);
        s_active->m_commands.emplace_back(*value);
    }

    static void VKAPI_PTR scissor(VkCommandBuffer, uint32_t first, uint32_t count, const VkRect2D* value)
    {
        assert(!first && count == 1);
        s_active->m_commands.emplace_back(*value);
    }

    static void VKAPI_PTR vertices(VkCommandBuffer, uint32_t first, uint32_t count, const VkBuffer* buffers, const VkDeviceSize* offsets)
    {
        auto& p = *s_active;
        p.m_commands.emplace_back(Packet::Vertices{ first, count, uint32_t(p.m_vertices.size()) });
        p.m_vertices.insert(p.m_vertices.end(), buffers, buffers + count);
        p.m_offsets.insert(p.m_offsets.end(), offsets, offsets + count);
    }

    static void VKAPI_PTR indices(VkCommandBuffer, VkBuffer buffer, VkDeviceSize offset, VkIndexType type)
    {
        s_active->m_commands.emplace_back(Packet::Indices{ buffer, offset, type });
    }

    static void VKAPI_PTR sets(VkCommandBuffer, VkPipelineBindPoint point, VkPipelineLayout layout, uint32_t first, uint32_t count,
        const VkDescriptorSet* values, uint32_t dynamic_count, const uint32_t* offsets)
    {
        assert(point == VK_PIPELINE_BIND_POINT_GRAPHICS);
        auto& p = *s_active;
        p.m_commands.emplace_back(Packet::Sets{ layout, first, count, uint32_t(p.m_sets.size()), dynamic_count, uint32_t(p.m_dynamic.size()) });
        p.m_sets.insert(p.m_sets.end(), values, values + count);
        if (dynamic_count)
            p.m_dynamic.insert(p.m_dynamic.end(), offsets, offsets + dynamic_count);
    }

    static void VKAPI_PTR push(VkCommandBuffer, VkPipelineLayout layout, VkShaderStageFlags stages, uint32_t offset, uint32_t size, const void* data)
    {
        auto& p = *s_active;
        const auto start = uint32_t(p.m_constants.size());
        p.m_commands.emplace_back(Packet::Push{ layout, stages, offset, size, start });
        p.m_constants.resize(start + size / 4);
        std::memcpy(p.m_constants.data() + start, data, size);
    }

    static void VKAPI_PTR indexed(VkCommandBuffer, uint32_t count, uint32_t instances, uint32_t first, int32_t vertex, uint32_t base)
    {
        s_active->m_commands.emplace_back(VkDrawIndexedIndirectCommand{ count, instances, first, vertex, base });
        ++s_active->m_draws;
    }

    static void VKAPI_PTR indirect_count(VkCommandBuffer, VkBuffer buffer, VkDeviceSize offset, VkBuffer counter, VkDeviceSize counter_offset, uint32_t count,
        uint32_t stride)
    {
        s_active->m_commands.emplace_back(Packet::Indirect{ buffer, offset, counter, counter_offset, count, stride });
        ++s_active->m_draws;
    }

    static void VKAPI_PTR indirect(VkCommandBuffer command, VkBuffer buffer, VkDeviceSize offset, uint32_t count, uint32_t stride)
    {
        indirect_count(command, buffer, offset, VK_NULL_HANDLE, 0, count, stride);
    }

    static void VKAPI_PTR draw(VkCommandBuffer, uint32_t count, uint32_t instances, uint32_t first, uint32_t base)
    {
        s_active->m_commands.emplace_back(Packet::Draw{ count, instances, first, base });
        ++s_active->m_draws;
    }

    void restore()
    {
        if (s_active != &m_packet)
            return;
        rhi_commands::resume(m_previous);
        m_vk = m_packet.m_dispatch;
        s_active = nullptr;
        s_output = nullptr;
    }

public:
    OpaqueCapture(ScenePassDispatch& vk, uint32_t order) : m_vk(vk), m_packet(order, vk)
    {
        assert(!s_active);
        m_previous = rhi_commands::suspend();
        s_active = &m_packet;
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
        s_output = &packets;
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
        return std::move(m_packet);
    }
};
} // namespace xray::render::vulkan
