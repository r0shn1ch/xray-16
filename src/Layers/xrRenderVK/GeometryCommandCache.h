#pragma once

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
        indirect_ = {};
        enabled_ = false;
    }

    void invalidate()
    {
        forget_draw_state();
        auxiliary_sets_ = {};
    }

    class Batch
    {
    public:
        explicit Batch(GeometryCommandCache& cache) : Batch(cache, {}) {}

        Batch(GeometryCommandCache& cache, IndirectBuffer indirect) : cache_(cache)
        {
            cache_.invalidate();
            cache_.indirect_ = indirect;
            cache_.indirect_used_ = 0;
            cache_.merged_draws_ = 0;
            cache_.enabled_ = true;
        }

        ~Batch()
        {
            cache_.end();
        }

        Batch(const Batch&) = delete;
        Batch& operator=(const Batch&) = delete;

        uint32_t finish_indirect()
        {
            cache_.flush_draws();
            cache_.indirect_ = {};
            return cache_.merged_draws_;
        }

    private:
        GeometryCommandCache& cache_;
    };

    void draw_indexed(const ScenePassDispatch& vk, VkCommandBuffer command, uint32_t index_count, uint32_t instance_count, uint32_t first_index,
        int32_t vertex_base, bool batchable, uint32_t first_instance = 0)
    {
        if (!batchable ||
            !indirect_.handle ||
            !vk.multi_draw_indirect ||
            !vk.cmd_draw_indexed_indirect ||
            vk.max_draw_indirect_count < 2 ||
            (first_instance && !vk.draw_indirect_first_instance))
        {
            flush_draws();
            rhi_commands::indexed(vk.cmd_draw_indexed, command, index_count, instance_count, first_index, vertex_base, first_instance);
            return;
        }
        if (pending_count_ == pending_.size() || pending_count_ == vk.max_draw_indirect_count)
            flush_draws();
        draw_dispatch_ = &vk;
        pending_[pending_count_++] = { index_count, instance_count, first_index, vertex_base, first_instance };
    }

    void flush_draws()
    {
        if (!pending_count_)
            return;
        if (pending_count_ > 1 && pending_count_ <= indirect_.capacity - indirect_used_)
        {
            std::memcpy(indirect_.mapped + indirect_used_, pending_.data(), pending_count_ * sizeof(pending_[0]));
            rhi_commands::indexedIndirect(draw_dispatch_->cmd_draw_indexed_indirect, command_, indirect_.handle, indirect_used_ * sizeof(pending_[0]),
                pending_count_, sizeof(pending_[0]));
            indirect_used_ += pending_count_;
            merged_draws_ += pending_count_ - 1;
        }
        else
        {
            for (uint32_t i = 0; i < pending_count_; ++i)
            {
                const auto& draw = pending_[i];
                rhi_commands::indexed(draw_dispatch_->cmd_draw_indexed, command_, draw.indexCount, draw.instanceCount, draw.firstIndex, draw.vertexOffset,
                    draw.firstInstance);
            }
        }
        pending_count_ = 0;
    }

    void bind(const ScenePassDispatch& vk, const FrameRecordingContext& frame, VkPipeline pipeline, VkPipelineLayout layout, VkBuffer vertices,
        IndexBufferBinding indices, VkDescriptorSet material, VkBuffer secondary_vertices = VK_NULL_HANDLE, BindingTimings* timings = nullptr)
    {
        const auto& clip = frame.geometry_scissor;
        const bool scissor_changed = clip.has_value() != scissor_.has_value() ||
            (clip &&
                (clip->offset.x != scissor_->offset.x ||
                    clip->offset.y != scissor_->offset.y ||
                    clip->extent.width != scissor_->extent.width ||
                    clip->extent.height != scissor_->extent.height));
        const bool fresh = !enabled_ ||
            command_ != frame.command_buffer ||
            layout_ != layout ||
            extent_.width != frame.extent.width ||
            extent_.height != frame.extent.height ||
            offset_.x != frame.viewport_offset.x ||
            offset_.y != frame.viewport_offset.y ||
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
            extent_ = frame.extent;
            offset_ = frame.viewport_offset;
            scissor_ = clip;
        }
        bind_buffers(vk, frame, pipeline, layout, vertices, indices, material, secondary_vertices, timings);
    }

    // Passes that set their viewport in begin() only need the draw bindings.
    void bind_buffers(const ScenePassDispatch& vk, const FrameRecordingContext& frame, VkPipeline pipeline, VkPipelineLayout layout, VkBuffer vertices,
        IndexBufferBinding indices, VkDescriptorSet material, VkBuffer previous_vertices = VK_NULL_HANDLE, BindingTimings* timings = nullptr)
    {
        if (enabled_ && (command_ != frame.command_buffer || layout_ != layout))
            forget_draw_state();
        const bool fresh = !enabled_ || !command_;
        if (pending_count_ &&
            (fresh || pipeline_ != pipeline || vertices_ != vertices || previous_vertices_ != previous_vertices || indices_ != indices || material_ != material))
            flush_draws();
        if (fresh || pipeline_ != pipeline)
        {
            if (timings)
                ++timings->pipelines;
            record_binding(timings, &BindingTimings::pipeline_ms,
                [&]
                {
                    rhi_commands::pipeline(vk.cmd_bind_pipeline, frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline, vk.deferred_pipelines.get());
                });
        }
        if (fresh || vertices_ != vertices || previous_vertices_ != previous_vertices)
        {
            const VkBuffer buffers[]{ vertices, previous_vertices };
            const VkDeviceSize offsets[]{ 0, 0 };
            record_binding(timings, &BindingTimings::vertex_ms,
                [&]
                {
                    rhi_commands::vertices(vk.cmd_bind_vertex_buffers, frame.command_buffer, 0, previous_vertices ? 2u : 1u, buffers, offsets);
                });
        }
        if (fresh || indices_ != indices)
            record_binding(timings, &BindingTimings::index_ms,
                [&]
                {
                    rhi_commands::indices(vk.cmd_bind_index_buffer, frame.command_buffer, indices.buffer, 0, indices.type);
                });
        if (material && (fresh || material_ != material))
        {
            if (layout != auxiliary_layout_ && layout != auxiliary_compatible_prefix_)
                auxiliary_sets_ = {};
            rhi_commands::sets(vk.cmd_bind_descriptor_sets, frame.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &material, 0, nullptr);
        }
        if (enabled_)
        {
            command_ = frame.command_buffer;
            layout_ = layout;
            pipeline_ = pipeline;
            vertices_ = vertices;
            previous_vertices_ = previous_vertices;
            indices_ = indices;
            material_ = material;
        }
    }

    void push_draw(const ScenePassDispatch& vk, VkCommandBuffer command, VkPipelineLayout layout, VkShaderStageFlags stages, uint32_t offset, uint32_t size,
        const void* data)
    {
        if (!vk.buffered_draws)
            return push(vk, command, layout, stages, offset, size, data);
        if (offset > draw_constants_.size() || size > draw_constants_.size() - offset)
        {
            invalid_draw_ = true;
            return;
        }
        std::memcpy(draw_constants_.data() + offset, data, size);
    }

    bool bind_draw(const DrawUniformBinding* stream, const FrameRecordingContext& frame, VkPipelineLayout layout, uint32_t set)
    {
        if (!stream)
            return true;
        if (invalid_draw_)
        {
            invalid_draw_ = false;
            return false;
        }
        flush_draws();
        // Set 3 in the velocity pass leaves both skeletal poses intact.
        if (set <= 2 || layout != auxiliary_layout_)
            auxiliary_sets_ = {};
        return stream->bind(frame, layout, set, draw_constants_.data());
    }

    void push(const ScenePassDispatch& vk, VkCommandBuffer command, VkPipelineLayout layout, VkShaderStageFlags stages, uint32_t offset, uint32_t size,
        const void* data)
    {
        if (!enabled_ ||
            command_ != command ||
            layout_ != layout ||
            offset > 256 ||
            size > 256 - offset ||
            !size ||
            ((offset | size) & 3u) ||
            !stages ||
            (stages & ~VkShaderStageFlags(VK_SHADER_STAGE_ALL_GRAPHICS)))
        {
            flush_draws();
            rhi_commands::constantRange(vk.cmd_push_constants, command, layout, stages, offset, size, data);
            // A different layout may invalidate compatibility of previously pushed values.
            valid_ = {};
            return;
        }
        // Vulkan push constant offsets and lengths are multiples of four.
        const uint64_t words = (~uint64_t{ 0 } >> (64 - size / 4)) << (offset / 4);
        // The usual draw pushes the same data to all active stages. Keep
        // one copy, invalidating overlapping words for omitted stages.
        bool valid = true;
        for (size_t stage = 0; stage < valid_.size(); ++stage)
            if (stages & (1u << stage))
                valid &= (valid_[stage] & words) == words;
        if (valid && std::memcmp(values_.data() + offset, data, size) == 0)
            return;
        flush_draws();
        rhi_commands::constantRange(vk.cmd_push_constants, command, layout, stages, offset, size, data);
        std::memcpy(values_.data() + offset, data, size);
        for (size_t stage = 0; stage < valid_.size(); ++stage)
            valid_[stage] = (stages & (1u << stage)) ? valid_[stage] | words : valid_[stage] & ~words;
    }

    bool bind_auxiliary_sets(const ScenePassDispatch& vk, VkCommandBuffer command, VkPipelineLayout layout, VkPipelineLayout compatible_prefix,
        VkDescriptorSet first, VkDescriptorSet second, nvrhi::IBindingSet* table = nullptr)
    {
        const std::array<VkDescriptorSet, 2> sets{ first, second };
        if (enabled_ && auxiliary_command_ == command && auxiliary_layout_ == layout && auxiliary_sets_ == sets)
            return false;
        flush_draws();
        nvrhi::IBindingSet* owners[]{ nullptr, table };
        rhi_commands::sets(vk.cmd_bind_descriptor_sets, command, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 1, second ? 2u : 1u, sets.data(), 0, nullptr, owners);
        auxiliary_command_ = command;
        auxiliary_sets_ = sets;
        auxiliary_layout_ = layout;
        auxiliary_compatible_prefix_ = compatible_prefix;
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
        command_ = {};
        valid_ = {};
    }

    std::array<uint8_t, 256> draw_constants_{};
    IndirectBuffer indirect_;
    size_t indirect_used_{};
    uint32_t merged_draws_{};
    uint32_t pending_count_{};
    const ScenePassDispatch* draw_dispatch_{};
    std::array<VkDrawIndexedIndirectCommand, 64> pending_;
    bool enabled_{};
    bool invalid_draw_{};
    VkCommandBuffer command_{};
    VkPipelineLayout layout_{};
    VkExtent2D extent_{};
    VkOffset2D offset_{};
    std::optional<VkRect2D> scissor_;
    VkPipeline pipeline_{};
    VkBuffer vertices_{}, previous_vertices_{};
    IndexBufferBinding indices_{};
    VkDescriptorSet material_{};
    VkCommandBuffer auxiliary_command_{};
    VkPipelineLayout auxiliary_layout_{}, auxiliary_compatible_prefix_{};
    std::array<VkDescriptorSet, 2> auxiliary_sets_{};
    // The five core graphics stages occupy bits 0 through 4.
    std::array<uint8_t, 256> values_;
    std::array<uint64_t, 5> valid_{};
};
} // namespace xray::render::vulkan
