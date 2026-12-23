#pragma once
#include "GameDrawConstants.hpp"

#include "ScenePass.h"
#include "NvrhiCommands.h"
#include <array>
#include <functional>
#include <chrono>
#include <cstdint>
#include <cstring>

namespace xray::render::vulkan
{
// Shared by the scene and object velocity passes. Each image owns its
// uniform pages until Vulkan signals completion of its last submission.
struct DrawUniformBinding
{
    VkDescriptorSetLayout layout{};
    std::function<bool(const FrameRecordingContext&, VkPipelineLayout, uint32_t, const void*)> bind;
};

struct IndexBufferBinding
{
    VkBuffer buffer{};
    VkIndexType type{ VK_INDEX_TYPE_UINT32 };

    IndexBufferBinding() = default;

    IndexBufferBinding(VkBuffer handle, VkIndexType index_type = VK_INDEX_TYPE_UINT32) : buffer(handle), type(index_type) {}

    explicit operator bool() const
    {
        return buffer != VK_NULL_HANDLE;
    }

    bool operator!=(const IndexBufferBinding& other) const
    {
        return buffer != other.buffer || type != other.type;
    }
};

// Opt-in scope for consecutive geometry draws. Other recorders invalidate
// cached state without disabling the surrounding batch.
class GeometryCommandCache
{
public:
    struct BindingTimings
    {
        double viewport_ms{}, pipeline_ms{}, vertex_ms{}, index_ms{};
        uint32_t pipelines{};
    };

    struct IndirectBuffer
    {
        VkBuffer handle{};
        VkDrawIndexedIndirectCommand* mapped{};
        size_t capacity{};
    };

    void end()
    {
        flush_draws();
        m_indirect = {};
        m_enabled = false;
    }

    void invalidate()
    {
        forget_draw_state();
        m_auxiliary_sets = {};
    }

    class Batch
    {
    public:
        explicit Batch(GeometryCommandCache& cache) : Batch(cache, {}) {}

        Batch(GeometryCommandCache& cache, IndirectBuffer indirect) : m_cache(cache)
        {
            m_cache.invalidate();
            m_cache.m_indirect = indirect;
            m_cache.m_indirect_used = 0;
            m_cache.m_merged_draws = 0;
            m_cache.m_enabled = true;
        }

        ~Batch()
        {
            m_cache.end();
        }

        Batch(const Batch&) = delete;
        Batch& operator=(const Batch&) = delete;

        uint32_t finish_indirect()
        {
            m_cache.flush_draws();
            m_cache.m_indirect = {};
            return m_cache.m_merged_draws;
        }

    private:
        GeometryCommandCache& m_cache;
    };

    void draw_indexed(const ScenePassDispatch& vk, VkCommandBuffer command, uint32_t index_count, uint32_t instance_count, uint32_t first_index,
        int32_t vertex_base, bool batchable, uint32_t first_instance = 0)
    {
        if (!batchable ||
            !m_indirect.handle ||
            !vk.multi_draw_indirect ||
            !vk.cmd_draw_indexed_indirect ||
            vk.max_draw_indirect_count < 2 ||
            (first_instance && !vk.draw_indirect_first_instance))
        {
            flush_draws();
            rhi_commands::indexed(vk.cmd_draw_indexed, command, index_count, instance_count, first_index, vertex_base, first_instance);
            return;
        }
        if (m_pending_count == m_pending.size() || m_pending_count == vk.max_draw_indirect_count)
            flush_draws();
        m_draw_dispatch = &vk;
        m_pending[m_pending_count++] = { index_count, instance_count, first_index, vertex_base, first_instance };
    }

    void flush_draws()
    {
        if (!m_pending_count)
            return;
        if (m_pending_count > 1 && m_pending_count <= m_indirect.capacity - m_indirect_used)
        {
            std::memcpy(m_indirect.mapped + m_indirect_used, m_pending.data(), m_pending_count * sizeof(m_pending[0]));
            rhi_commands::indexedIndirect(m_draw_dispatch->cmd_draw_indexed_indirect, m_command, m_indirect.handle, m_indirect_used * sizeof(m_pending[0]),
                m_pending_count, sizeof(m_pending[0]));
            m_indirect_used += m_pending_count;
            m_merged_draws += m_pending_count - 1;
        }
        else
        {
            for (uint32_t i = 0; i < m_pending_count; ++i)
            {
                const auto& draw = m_pending[i];
                rhi_commands::indexed(m_draw_dispatch->cmd_draw_indexed, m_command, draw.indexCount, draw.instanceCount, draw.firstIndex, draw.vertexOffset,
                    draw.firstInstance);
            }
        }
        m_pending_count = 0;
    }

    void bind(const ScenePassDispatch& vk, const FrameRecordingContext& frame, VkPipeline pipeline, VkPipelineLayout layout, VkBuffer vertices,
        IndexBufferBinding indices, VkDescriptorSet material, VkBuffer secondary_vertices = VK_NULL_HANDLE, BindingTimings* timings = nullptr)
    {
        const auto& clip = frame.geometry_scissor;
        const bool scissor_changed = clip.has_value() != m_scissor.has_value() ||
            (clip &&
                (clip->offset.x != m_scissor->offset.x ||
                    clip->offset.y != m_scissor->offset.y ||
                    clip->extent.width != m_scissor->extent.width ||
                    clip->extent.height != m_scissor->extent.height));
        const bool fresh = !m_enabled ||
            m_command != frame.command_buffer ||
            m_layout != layout ||
            m_extent.width != frame.extent.width ||
            m_extent.height != frame.extent.height ||
            m_offset.x != frame.viewport_offset.x ||
            m_offset.y != frame.viewport_offset.y ||
            scissor_changed;
        if (fresh)
        {
            forget_draw_state();
            const VkViewport viewport{ float(frame.viewport_offset.x), float(frame.viewport_offset.y), float(frame.extent.width), float(frame.extent.height), 0,
                1 };
            const auto scissor = clip.value_or(VkRect2D{ frame.viewport_offset, frame.extent });
            record_binding(timings, &BindingTimings::viewport_ms,
                [&]
                {
                    rhi_commands::rasterRegion(vk.cmd_set_viewport, vk.cmd_set_scissor, frame.command_buffer, &viewport, &scissor);
                });
            m_extent = frame.extent;
            m_offset = frame.viewport_offset;
            m_scissor = clip;
        }
        bind_buffers(vk, frame, pipeline, layout, vertices, indices, material, secondary_vertices, timings);
    }

    // Passes that set their viewport in begin() only need the draw bindings.
    void bind_buffers(const ScenePassDispatch& vk, const FrameRecordingContext& frame, VkPipeline pipeline, VkPipelineLayout layout, VkBuffer vertices,
        IndexBufferBinding indices, VkDescriptorSet material, VkBuffer previous_vertices = VK_NULL_HANDLE, BindingTimings* timings = nullptr)
    {
        if (m_enabled && (m_command != frame.command_buffer || m_layout != layout))
            forget_draw_state();
        const bool fresh = !m_enabled || !m_command;
        if (m_pending_count &&
            (fresh || m_pipeline != pipeline || m_vertices != vertices || m_previous_vertices != previous_vertices || m_indices != indices || m_material != material))
            flush_draws();
        if (fresh || m_pipeline != pipeline)
        {
            if (timings)
                ++timings->pipelines;
            record_binding(timings, &BindingTimings::pipeline_ms,
                [&]
                {
                    rhi_commands::pipeline(vk.cmd_bind_pipeline, frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline, vk.deferred_pipelines.get());
                });
        }
        if (fresh || m_vertices != vertices || m_previous_vertices != previous_vertices)
        {
            const VkBuffer buffers[]{ vertices, previous_vertices };
            const VkDeviceSize offsets[]{ 0, 0 };
            record_binding(timings, &BindingTimings::vertex_ms,
                [&]
                {
                    rhi_commands::vertices(vk.cmd_bind_vertex_buffers, frame.command_buffer, 0, previous_vertices ? 2u : 1u, buffers, offsets);
                });
        }
        if (fresh || m_indices != indices)
            record_binding(timings, &BindingTimings::index_ms,
                [&]
                {
                    rhi_commands::indices(vk.cmd_bind_index_buffer, frame.command_buffer, indices.buffer, 0, indices.type);
                });
        if (material && (fresh || m_material != material))
        {
            if (layout != m_auxiliary_layout && layout != m_auxiliary_compatible_prefix)
                m_auxiliary_sets = {};
            rhi_commands::sets(vk.cmd_bind_descriptor_sets, frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &material, 0, nullptr);
        }
        if (m_enabled)
        {
            m_command = frame.command_buffer;
            m_layout = layout;
            m_pipeline = pipeline;
            m_vertices = vertices;
            m_previous_vertices = previous_vertices;
            m_indices = indices;
            m_material = material;
        }
    }

    void push_draw(const ScenePassDispatch& vk, VkCommandBuffer command, VkPipelineLayout layout, VkShaderStageFlags stages, uint32_t offset, uint32_t size,
        const void* data)
    {
        if (!vk.buffered_draws)
            return push(vk, command, layout, stages, offset, size, data);
        if (offset > m_draw_constants.size() || size > m_draw_constants.size() - offset)
        {
            m_invalid_draw = true;
            return;
        }
        std::memcpy(m_draw_constants.data() + offset, data, size);
    }

    bool bind_draw(const DrawUniformBinding* stream, const FrameRecordingContext& frame, VkPipelineLayout layout, uint32_t set)
    {
        if (!stream)
            return true;
        if (m_invalid_draw)
        {
            m_invalid_draw = false;
            return false;
        }
        flush_draws();
        // Set 3 in the velocity pass leaves both skeletal poses intact.
        if (set <= 2 || layout != m_auxiliary_layout)
            m_auxiliary_sets = {};
        return stream->bind(frame, layout, set, m_draw_constants.data());
    }

    void push(const ScenePassDispatch& vk, VkCommandBuffer command, VkPipelineLayout layout, VkShaderStageFlags stages, uint32_t offset, uint32_t size,
        const void* data)
    {
        if (!m_enabled ||
            m_command != command ||
            m_layout != layout ||
            offset > m_values.size() ||
            size > m_values.size() - offset ||
            !size ||
            ((offset | size) & 3u) ||
            !stages ||
            (stages & ~VkShaderStageFlags(VK_SHADER_STAGE_ALL_GRAPHICS)))
        {
            flush_draws();
            rhi_commands::constantRange(vk.cmd_push_constants, command, layout, stages, offset, size, data);
            // A different layout may invalidate compatibility of previously pushed values.
            m_valid = {};
            return;
        }
        // Vulkan push constant offsets and lengths are multiples of four.
        const uint64_t words = (~uint64_t{ 0 } >> (64 - size / 4)) << (offset / 4);
        // The usual draw pushes the same data to all active stages. Keep
        // one copy, invalidating overlapping words for omitted stages.
        bool valid = true;
        for (size_t stage = 0; stage < m_valid.size(); ++stage)
            if (stages & (1u << stage))
                valid &= (m_valid[stage] & words) == words;
        if (valid && std::memcmp(m_values.data() + offset, data, size) == 0)
            return;
        flush_draws();
        rhi_commands::constantRange(vk.cmd_push_constants, command, layout, stages, offset, size, data);
        std::memcpy(m_values.data() + offset, data, size);
        for (size_t stage = 0; stage < m_valid.size(); ++stage)
            m_valid[stage] = (stages & (1u << stage)) ? m_valid[stage] | words : m_valid[stage] & ~words;
    }

    bool bind_auxiliary_sets(const ScenePassDispatch& vk, VkCommandBuffer command, VkPipelineLayout layout, VkPipelineLayout compatible_prefix,
        VkDescriptorSet first, VkDescriptorSet second, nvrhi::IBindingSet* table = nullptr)
    {
        const std::array<VkDescriptorSet, 2> sets{ first, second };
        if (m_enabled && m_auxiliary_command == command && m_auxiliary_layout == layout && m_auxiliary_sets == sets)
            return false;
        flush_draws();
        nvrhi::IBindingSet* owners[]{ nullptr, table };
        rhi_commands::sets(vk.cmd_bind_descriptor_sets, command, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 1, second ? 2u : 1u, sets.data(), 0, nullptr, owners);
        m_auxiliary_command = command;
        m_auxiliary_sets = sets;
        m_auxiliary_layout = layout;
        m_auxiliary_compatible_prefix = compatible_prefix;
        return true;
    }

private:
    template <typename Record>
    static void record_binding(BindingTimings* timings, double BindingTimings::* field, Record&& record)
    {
        if (!timings)
        {
            record();
            return;
        }
        const auto begin = std::chrono::steady_clock::now();
        record();
        timings->*field += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
    }

    void forget_draw_state()
    {
        flush_draws();
        m_command = {};
        m_valid = {};
    }

    std::array<uint8_t, sizeof(GameDrawConstants)> m_draw_constants{};
    IndirectBuffer m_indirect;
    size_t m_indirect_used{};
    uint32_t m_merged_draws{};
    uint32_t m_pending_count{};
    const ScenePassDispatch* m_draw_dispatch{};
    std::array<VkDrawIndexedIndirectCommand, 64> m_pending;
    bool m_enabled{};
    bool m_invalid_draw{};
    VkCommandBuffer m_command{};
    VkPipelineLayout m_layout{};
    VkExtent2D m_extent{};
    VkOffset2D m_offset{};
    std::optional<VkRect2D> m_scissor;
    VkPipeline m_pipeline{};
    VkBuffer m_vertices{}, m_previous_vertices{};
    IndexBufferBinding m_indices{};
    VkDescriptorSet m_material{};
    VkCommandBuffer m_auxiliary_command{};
    VkPipelineLayout m_auxiliary_layout{}, m_auxiliary_compatible_prefix{};
    std::array<VkDescriptorSet, 2> m_auxiliary_sets{};
    // The five core graphics stages occupy bits 0 through 4.
    std::array<uint8_t, sizeof(GameDrawConstants)> m_values;
    std::array<uint64_t, 5> m_valid{};
};
} // namespace xray::render::vulkan
