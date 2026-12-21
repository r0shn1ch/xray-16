#include "xrEngine/stdafx.h"
#include "xrCommon/xr_string.h"
#include "CommandBarriers.h"
#include "ClusterVisibility.h"
#include "ClusterVisibilityShaders.h"
#include "LocalShadowTargets.h"
#include "FrameImageGraph.h"
#include "xrCommon/xr_vector.h"
#include "xrCommon/xr_map.h"
#include "xrCommon/xr_smart_pointers.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <utility>

namespace xray::render::vulkan
{
namespace
{
template <typename T>
T procedure(VkDevice device, PFN_vkGetDeviceProcAddr get, pcstr name)
{
    return reinterpret_cast<T>(get(device, name));
}

constexpr uint32_t LocalSize = 64;
static_assert(ClusterVisibility::MaxBatch == 65535u * LocalSize);
} // namespace

ClusterVisibility::ClusterVisibility(ClusterVisibility&& other) noexcept
{
    *this = std::move(other);
}

ClusterVisibility& ClusterVisibility::operator=(ClusterVisibility&& other) noexcept
{
    if (this == &other)
        return *this;
    destroy();
    device_ = std::exchange(other.device_, nullptr);
    clusters_ = std::move(other.clusters_);
    commands_ = std::move(other.commands_);
    previous_mvp_ = std::move(other.previous_mvp_);
    kernel_ = std::move(other.kernel_);
    destroy_sampler_ = std::exchange(other.destroy_sampler_, nullptr);
    destroy_image_ = std::exchange(other.destroy_image_, nullptr);
    free_memory_ = std::exchange(other.free_memory_, nullptr);
    destroy_image_view_ = std::exchange(other.destroy_image_view_, nullptr);
    clear_color_image_ = std::exchange(other.clear_color_image_, nullptr);
    update_sets_ = std::exchange(other.update_sets_, nullptr);
    barrier_ = std::exchange(other.barrier_, nullptr);
    fallback_hiz_image_ = std::exchange(other.fallback_hiz_image_, VK_NULL_HANDLE);
    fallback_hiz_memory_ = std::exchange(other.fallback_hiz_memory_, VK_NULL_HANDLE);
    fallback_hiz_view_ = std::exchange(other.fallback_hiz_view_, VK_NULL_HANDLE);
    fallback_hiz_sampler_ = std::exchange(other.fallback_hiz_sampler_, VK_NULL_HANDLE);
    fallback_hiz_initialized_ = std::exchange(other.fallback_hiz_initialized_, false);
    command_count_ = std::exchange(other.command_count_, 0);
    spans_ = std::move(other.spans_);
    compact_spans_ = std::move(other.compact_spans_);
    shadow_views_ = other.shadow_views_;
    compact_base_ = other.compact_base_;
    packet_table_ = other.packet_table_;
    table_ready_ = other.table_ready_;
    count_limit_ = other.count_limit_;
    policy_sampled_ = other.policy_sampled_;
    sampled_ = std::exchange(other.sampled_, {});
    cluster_count_ = std::exchange(other.cluster_count_, 0);
    return *this;
}

bool ClusterVisibility::initialize(VkDevice device, PFN_vkGetDeviceProcAddr get, VkPipelineCache cache, const VkPhysicalDeviceMemoryProperties& memory,
    const BufferResourceDispatch& buffers, const xr_vector<ClusterCullRecord>& clusters, const xr_vector<ClusterCullSpan>& spans, uint32_t command_count,
    VkDeviceSize max_storage_buffer_range, xr_string& error, uint32_t count_limit, nvrhi::IDevice* rhi)
{
    destroy();
    if (!device ||
        !get ||
        clusters.empty() ||
        spans.empty() ||
        !command_count ||
        clusters.size() > std::numeric_limits<uint32_t>::max() ||
        clusters.size() > std::numeric_limits<VkDeviceSize>::max() / sizeof(ClusterCullRecord))
    {
        error = "Draw visibility compute culling needs valid metadata and Vulkan procedures";
        return false;
    }
    const VkDeviceSize cluster_bytes = clusters.size() * sizeof(ClusterCullRecord);
    const VkDeviceSize command_bytes = VkDeviceSize(command_count) * 2u * sizeof(VkDrawIndexedIndirectCommand);
    if (!max_storage_buffer_range || cluster_bytes > max_storage_buffer_range || command_bytes > max_storage_buffer_range)
    {
        error = "Draw visibility metadata exceeds the Vulkan storage-buffer range";
        return false;
    }

    for (const auto& span : spans)
    {
        if (!span.cluster_count ||
            span.cluster_first > clusters.size() ||
            span.cluster_count > clusters.size() - span.cluster_first ||
            span.command_first > command_count ||
            span.cluster_count > command_count - span.command_first)
        {
            error = "Draw visibility culling span is outside packed metadata";
            return false;
        }
    }
    device_ = device;
    command_count_ = command_count;
    cluster_count_ = static_cast<uint32_t>(clusters.size());
    spans_ = spans;
    auto create_image = procedure<PFN_vkCreateImage>(device, get, "vkCreateImage");
    destroy_image_ = procedure<PFN_vkDestroyImage>(device, get, "vkDestroyImage");
    auto get_image_requirements = procedure<PFN_vkGetImageMemoryRequirements>(device, get, "vkGetImageMemoryRequirements");
    auto allocate_memory = procedure<PFN_vkAllocateMemory>(device, get, "vkAllocateMemory");
    free_memory_ = procedure<PFN_vkFreeMemory>(device, get, "vkFreeMemory");
    auto bind_image_memory = procedure<PFN_vkBindImageMemory>(device, get, "vkBindImageMemory");
    auto create_image_view = procedure<PFN_vkCreateImageView>(device, get, "vkCreateImageView");
    destroy_image_view_ = procedure<PFN_vkDestroyImageView>(device, get, "vkDestroyImageView");
    auto create_sampler = procedure<PFN_vkCreateSampler>(device, get, "vkCreateSampler");
    destroy_sampler_ = procedure<PFN_vkDestroySampler>(device, get, "vkDestroySampler");
    clear_color_image_ = procedure<PFN_vkCmdClearColorImage>(device, get, "vkCmdClearColorImage");
    update_sets_ = procedure<PFN_vkUpdateDescriptorSets>(device, get, "vkUpdateDescriptorSets");
    barrier_ = procedure<PFN_vkCmdPipelineBarrier>(device, get, "vkCmdPipelineBarrier");
    const auto fail = [&](pcstr reason)
    {
        error = reason;
        destroy();
        return false;
    };
    if (!update_sets_ ||
        !create_image ||
        !destroy_image_ ||
        !get_image_requirements ||
        !allocate_memory ||
        !free_memory_ ||
        !bind_image_memory ||
        !create_image_view ||
        !destroy_image_view_ ||
        !create_sampler ||
        !destroy_sampler_ ||
        !clear_color_image_ ||
        !barrier_)
        return fail("Draw visibility compute procedures are unavailable");

    VkImageCreateInfo fallback_image{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
    fallback_image.imageType = VK_IMAGE_TYPE_2D;
    fallback_image.format = VK_FORMAT_R8G8B8A8_UNORM;
    fallback_image.extent = { 1, 1, 1 };
    fallback_image.mipLevels = fallback_image.arrayLayers = 1;
    fallback_image.samples = VK_SAMPLE_COUNT_1_BIT;
    fallback_image.tiling = VK_IMAGE_TILING_OPTIMAL;
    fallback_image.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    fallback_image.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (create_image(device_, &fallback_image, nullptr, &fallback_hiz_image_) != VK_SUCCESS)
        return fail("Draw visibility Hi-Z fallback image creation failed");
    VkMemoryRequirements fallback_requirements{};
    get_image_requirements(device_, fallback_hiz_image_, &fallback_requirements);
    uint32_t fallback_memory_type = UINT32_MAX;
    for (uint32_t i = 0; i < memory.memoryTypeCount; ++i)
        if ((fallback_requirements.memoryTypeBits & (1u << i)) && (memory.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
        {
            fallback_memory_type = i;
            break;
        }
    if (fallback_memory_type == UINT32_MAX)
        return fail("Draw visibility Hi-Z fallback needs device-local image memory");
    VkMemoryAllocateInfo fallback_allocation{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
    fallback_allocation.allocationSize = fallback_requirements.size;
    fallback_allocation.memoryTypeIndex = fallback_memory_type;
    if (allocate_memory(device_, &fallback_allocation, nullptr, &fallback_hiz_memory_) != VK_SUCCESS ||
        bind_image_memory(device_, fallback_hiz_image_, fallback_hiz_memory_, 0) != VK_SUCCESS)
        return fail("Draw visibility Hi-Z fallback image allocation failed");
    VkImageViewCreateInfo fallback_view{ VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
    fallback_view.image = fallback_hiz_image_;
    fallback_view.viewType = VK_IMAGE_VIEW_TYPE_2D;
    fallback_view.format = VK_FORMAT_R8G8B8A8_UNORM;
    fallback_view.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
    if (create_image_view(device_, &fallback_view, nullptr, &fallback_hiz_view_) != VK_SUCCESS)
        return fail("Draw visibility Hi-Z fallback image view creation failed");
    VkSamplerCreateInfo fallback_sampler{ VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
    fallback_sampler.magFilter = fallback_sampler.minFilter = VK_FILTER_NEAREST;
    fallback_sampler.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    fallback_sampler.addressModeU = fallback_sampler.addressModeV = fallback_sampler.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    if (create_sampler(device_, &fallback_sampler, nullptr, &fallback_hiz_sampler_) != VK_SUCCESS)
        return fail("Draw visibility Hi-Z fallback sampler creation failed");

    if (!clusters_.initialize(device_, cluster_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, memory, buffers, error, true) ||
        !clusters_.write(0, clusters.data(), static_cast<size_t>(cluster_bytes), error))
    {
        destroy();
        return false;
    }
    const VkDeviceSize view_bytes = command_bytes / 2;
    const auto max_faces = (std::min)(VkDeviceSize(LocalShadowFaces), max_storage_buffer_range / view_bytes - 1);
    VkDeviceSize compact_bytes = 0;
    count_limit_ = (std::min)(count_limit, MaxBatch);
    for (size_t i = 0; i < spans_.size(); ++i)
    {
        auto& span = spans_[i];
        span.compact_offset = VK_WHOLE_SIZE;
        if (!span.opaque || count_limit_ < 2 || span.cluster_count < 2 || span.command_first >= command_count || span.cluster_count > command_count - span.command_first)
            continue;
        const auto batches = 1u + (span.cluster_count - 1u) / count_limit_;
        const auto bytes = CompactEntryBytes * span.cluster_count + VkDeviceSize(batches) * sizeof(uint32_t);
        if (bytes > max_storage_buffer_range - view_bytes * (max_faces + 1) - compact_bytes)
            continue;
        span.compact_offset = compact_bytes;
        span.compact_active.fill(true);
        compact_spans_.emplace(span.command_first, i);
        compact_bytes += bytes;
    }
    // A table after the packets lets adjacent meshes share a workgroup even
    // when they have separate counters. Keep the per-packet path for small
    // storage limits, sparse inputs and allocation failures.
    const auto packet_end = view_bytes * (max_faces + 1) + compact_bytes;
    const auto table_bytes = VkDeviceSize(cluster_count_) * 2 * sizeof(uint32_t);
    uint32_t next = 0;
    for (const auto& span : spans_)
    {
        if (span.cluster_first != next || span.command_first != next)
        {
            next = 0;
            break;
        }
        next += span.cluster_count;
    }
    const bool packed = next == cluster_count_ &&
        table_bytes <= max_storage_buffer_range - packet_end &&
        (packet_end + table_bytes) / sizeof(uint32_t) <= std::numeric_limits<uint32_t>::max();
    for (size_t slot = 0; slot < commands_.size(); ++slot)
    {
        auto& output = commands_[slot];
        const auto allocate_packets = [&](VkDeviceSize bytes)
        {
            if (output.initialize(device_, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, memory, buffers, error, true))
                return true;
            output.destroy();
            return false;
        };
        if (compact_bytes && packed && allocate_packets(packet_end + table_bytes))
            packet_table_[slot] = packet_end;
        if (compact_bytes && (packet_table_[slot] || allocate_packets(packet_end)))
        {
            compact_base_[slot] = view_bytes * (max_faces + 1);
            shadow_views_[slot] = uint32_t(max_faces);
            continue;
        }
        for (auto faces = max_faces;; faces /= 2)
        {
            if (output.initialize(device_, view_bytes * (faces + 1),
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, memory, buffers, error, true))
            {
                shadow_views_[slot] = uint32_t(faces);
                break;
            }
            output.destroy();
            if (faces == 1)
            {
                destroy();
                return false;
            }
        }
    }
    std::array<float, 16> initial_mvp{};
    initial_mvp[0] = initial_mvp[5] = initial_mvp[10] = initial_mvp[15] = 1.f;
    for (BufferResource& previous : previous_mvp_)
        if (!previous.initialize(device_, sizeof(initial_mvp), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, memory, buffers, error, true) ||
            !previous.write(0, initial_mvp.data(), sizeof(initial_mvp), error))
        {
            destroy();
            return false;
        }

    const VkDescriptorSetLayoutBinding bindings[]{
        { 1,         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        { 2,         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        { 3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        { 4,         VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr }
    };
    VkDescriptorSetLayoutCreateInfo set_info{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    set_info.bindingCount = 4;
    set_info.pBindings = bindings;
    kernel_ = xr_make_unique<VisibilityKernel>();
    if (!kernel_->sets.initialize(rhi, device_, get, set_info, FrameContext::FramesInFlight, sizeof(PushConstants)))
        return fail("Draw visibility descriptor-set allocation failed");

    for (uint32_t frame = 0; frame < kernel_->sets.size(); ++frame)
    {
        const VkDescriptorBufferInfo infos[]{
            {        clusters_.handle(), 0,        clusters_.size() },
            { commands_[frame].handle(), 0, commands_[frame].size() }
        };
        const VkDescriptorImageInfo fallback_info{ fallback_hiz_sampler_, fallback_hiz_view_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
        const VkDescriptorBufferInfo previous_info{ previous_mvp_[frame].handle(), 0, previous_mvp_[frame].size() };
        kernel_->sets.write(update_sets_, frame,
            {
                { 1, infos[0], VK_DESCRIPTOR_TYPE_STORAGE_BUFFER },
                { 2, infos[1], VK_DESCRIPTOR_TYPE_STORAGE_BUFFER },
                { 3, fallback_info },
                { 4, previous_info }
        });
    }

    if (!kernel_->pipeline.initialize(rhi, device_, get, cache, kernel_->sets, sizeof(PushConstants), cluster_visibility_shaders::Cull,
            sizeof(cluster_visibility_shaders::Cull), error))
    {
        destroy();
        return false;
    }
    error.clear();
    return true;
}

bool ClusterVisibility::record_view(VkCommandBuffer command, FrameBinding set, const float (&mvp)[16], uint32_t output_view, xr_string& error,
    VkExtent2D hiz_source_extent, VkDeviceSize compact_base, uint32_t slot) const
{
    if (!command || !set.set)
    {
        error = "Draw visibility culling received an invalid frame or projection";
        return false;
    }
    bool bind = true;
    const auto table = compact_base ? packet_table_[slot] : 0;
    const auto compact_enabled = [&](const ClusterCullSpan& span)
    {
        return !table && compact_base && span.compact_active[slot] && span.compact_offset != VK_WHOLE_SIZE;
    };
    for (size_t i = 0; i < spans_.size();)
    {
        const auto& span = spans_[i++];
        const bool compact = compact_enabled(span);
        // Ordinary commands have no shared counter. Adjacent input and output
        // ranges can share a dispatch even across mesh and material boundaries.
        uint32_t count = span.cluster_count;
        if (table)
        {
            count = cluster_count_;
            i = spans_.size();
        }
        while (!compact && i < spans_.size())
        {
            const auto& next = spans_[i];
            if (compact_enabled(next) || next.cluster_first != span.cluster_first + count || next.command_first != span.command_first + count)
                break;
            count += next.cluster_count;
            ++i;
        }
        auto packet = compact ? compact_base + span.compact_offset : 0;
        for (uint32_t chunk = 0; chunk < count;)
        {
            const uint32_t chunk_count = std::min(count - chunk, compact ? count_limit_ : MaxBatch);
            PushConstants push{};
            std::copy_n(mvp, 16, push.mvp);
            push.ranges[2] = span.cluster_first + chunk;
            push.ranges[3] = chunk_count;
            push.draw[1] = uint32_t(table / sizeof(uint32_t));
            push.draw[0] = output_view * command_count_ + span.command_first + chunk;
            if (compact)
            {
                push.draw[3] = uint32_t(packet / sizeof(uint32_t));
                packet += sizeof(uint32_t) + CompactEntryBytes * chunk_count;
            }
            push.ranges[0] = hiz_source_extent.width;
            push.ranges[1] = hiz_source_extent.height;
            kernel_->pipeline.record(command, set, &push, (chunk_count + LocalSize - 1) / LocalSize, 1, bind);
            bind = false;
            chunk += chunk_count;
        }
    }
    error.clear();
    return true;
}

VkDeviceSize ClusterVisibility::compact_offset(uint32_t slot, uint32_t first) const
{
    if (slot >= compact_base_.size() || !compact_base_[slot])
        return VK_WHOLE_SIZE;
    const auto found = compact_spans_.find(first);
    return found == compact_spans_.end() || !spans_[found->second].compact_active[slot] ? VK_WHOLE_SIZE :
                                                                                          compact_base_[slot] + spans_[found->second].compact_offset;
}

bool ClusterVisibility::record(const FrameRecordingContext& frame, const float (&camera_mvp)[16], const float (&sun_mvp)[16], xr_string& error,
    const float* previous_mvp, VkImage previous_hiz_image, VkImageView previous_hiz, VkSampler hiz_sampler, const FrameImageSharing* previous_hiz_sharing,
    uint32_t previous_hiz_levels, bool hiz_valid) const
{
    if (!ready() || frame.frame_index >= kernel_->sets.size() || frame.extent.height == 0)
    {
        error = "Draw visibility culling is unavailable for this frame";
        return false;
    }
    if (!previous_mvp_[frame.frame_index].write(0, previous_mvp ? previous_mvp : camera_mvp, sizeof(float) * 16, error))
        return false;

    const bool use_hiz = hiz_valid && previous_mvp && previous_hiz_image && previous_hiz && hiz_sampler && previous_hiz_sharing && previous_hiz_levels;
    const VkDescriptorImageInfo hiz_info{ use_hiz ? hiz_sampler : fallback_hiz_sampler_, use_hiz ? previous_hiz : fallback_hiz_view_,
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
    kernel_->sets.write(update_sets_, frame.frame_index,
        {
            { 3, hiz_info }
    });

    FrameImageGraph graph(FrameSubmissionGraph::Queue::Graphics);
    FrameImageGraph::BufferResource clusters, previous_mvp_resource, commands;
    FrameImageGraph::Resource fallback_hiz;
    FrameImageGraph::Resource previous_hiz_resource;
    const VkDeviceSize cluster_bytes = VkDeviceSize(cluster_count_) * sizeof(ClusterCullRecord);
    const VkDeviceSize matrix_bytes = sizeof(float) * 16;
    // FrameContext has completed this slot. Update only its counters and
    // table entries whose compact policy changed since the last use.
    const auto compact_base = compact_base_[frame.frame_index];
    auto& output = commands_[frame.frame_index];
    if (compact_base)
    {
        const auto slot = frame.frame_index;
        auto* table = packet_table_[slot] ? static_cast<uint32_t*>(output.mapped_data()) + packet_table_[slot] / sizeof(uint32_t) : nullptr;
        if (table && !table_ready_[slot])
            std::fill_n(table, size_t(cluster_count_) * 2, 0u);
        const uint32_t zero = 0;
        for (const auto& entry : compact_spans_)
        {
            const auto& span = spans_[entry.second];
            const bool update = table && (!table_ready_[slot] || span.compact_active[slot] != span.prefer_compact);
            if (!span.prefer_compact)
            {
                if (update)
                    std::fill_n(table + size_t(span.cluster_first) * 2, size_t(span.cluster_count) * 2, 0u);
                span.compact_active[slot] = false;
                continue;
            }
            auto offset = compact_base + span.compact_offset;
            for (uint32_t remaining = span.cluster_count; remaining;)
            {
                if (!output.write(offset, &zero, sizeof(zero), error))
                    return false;
                const auto count = (std::min)(remaining, count_limit_);
                if (update)
                {
                    auto* entry = table + size_t(span.cluster_first + span.cluster_count - remaining) * 2;
                    for (uint32_t j = 0; j < count; ++j)
                    {
                        *entry++ = uint32_t(offset / sizeof(uint32_t));
                        *entry++ = count;
                    }
                }
                offset += sizeof(zero) + CompactEntryBytes * count;
                remaining -= count;
            }
            span.compact_active[slot] = true;
        }
        table_ready_[slot] = true;
    }
    const VkDeviceSize command_bytes = compact_base ? output.size() : command_offset(2, 0);
    ImageStateTracker image_states;
    if (!graph.import_buffer(clusters_.handle(), 0, cluster_bytes, BufferUse::HostWrite, clusters, error) ||
        !graph.import_buffer(previous_mvp_[frame.frame_index].handle(), 0, matrix_bytes, BufferUse::HostWrite, previous_mvp_resource, error) ||
        !graph.import_buffer(commands_[frame.frame_index].handle(), 0, command_bytes, compact_base ? BufferUse::HostWrite : BufferUse::Undefined, commands, error))
        return false;

    const bool initialize_fallback_hiz = !use_hiz && !fallback_hiz_initialized_;
    if (!use_hiz)
    {
        const VkImageSubresourceRange range{ VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        const ImageUse initial_use = fallback_hiz_initialized_ ? ImageUse::ComputeSampled : ImageUse::Undefined;
        if (!image_states.register_image(fallback_hiz_image_, range, initial_use, error))
            return false;
        if (!graph.import_image(fallback_hiz_image_, range, fallback_hiz, error, FrameSubmissionGraph::Queue::Graphics, 0, VK_SHARING_MODE_EXCLUSIVE, {},
                initial_use))
            return false;
        if (initialize_fallback_hiz)
        {
            const auto clear = graph.add_command_pass("visibility fallback Hi-Z clear",
                [this](VkCommandBuffer command)
                {
                    VkClearColorValue color{};
                    color.float32[0] = color.float32[1] = color.float32[2] = color.float32[3] = 1.f;
                    const VkImageSubresourceRange clear_range{ VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
                    clear_color_image_(command, fallback_hiz_image_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &color, 1, &clear_range);
                });
            FrameImageGraph::Resource cleared_fallback_hiz;
            if (!graph.write(clear, fallback_hiz, ImageUse::TransferDestination, cleared_fallback_hiz, error))
                return false;
            fallback_hiz = cleared_fallback_hiz;
        }
    }
    else
    {
        const VkImageSubresourceRange range{ VK_IMAGE_ASPECT_COLOR_BIT, 0, previous_hiz_levels, 0, 1 };
        const bool previous_hiz_was_generated_compute = frame.compute_command_buffer && frame.submission_graph;
        const ImageUse previous_hiz_initial_use = previous_hiz_was_generated_compute ? ImageUse::ComputeSampled : ImageUse::SampledGraphicsCompute;
        if (!image_states.register_image(previous_hiz_image, range, previous_hiz_initial_use, error) ||
            !graph.import_image(previous_hiz_image, range, previous_hiz_resource, error, FrameSubmissionGraph::Queue::Graphics, 0, previous_hiz_sharing->mode,
                previous_hiz_sharing->queue_families, previous_hiz_initial_use))
            return false;
    }

    const auto cull = graph.add_checked_command_pass("visibility camera and sun culling",
        [&, use_hiz](VkCommandBuffer command, xr_string& record_error)
        {
            if (!record_view(command, kernel_->sets.binding(frame.frame_index), camera_mvp, 0, record_error, use_hiz ? frame.extent : VkExtent2D{},
                    compact_base, frame.frame_index) ||
                !record_view(command, kernel_->sets.binding(frame.frame_index), sun_mvp, 1, record_error))
                return false;
            record_error.clear();
            return true;
        });
    FrameImageGraph::BufferResource written_commands;
    if (!graph.read_buffer(cull, clusters, BufferUse::ComputeRead, error) ||
        !graph.read_buffer(cull, previous_mvp_resource, BufferUse::ComputeRead, error) ||
        !(compact_base ? graph.read_write_buffer(cull, commands, BufferUse::ComputeReadWrite, written_commands, error) :
                         graph.write_buffer(cull, commands, BufferUse::ComputeWrite, written_commands, error)))
        return false;
    if (!use_hiz && !graph.read(cull, fallback_hiz, ImageUse::ComputeSampled, error))
        return false;
    if (use_hiz && !graph.read(cull, previous_hiz_resource, ImageUse::ComputeSampled, error))
        return false;

    // This no-op consumer represents the first shadow draw, which is recorded
    // immediately after culling returns. Its indirect read makes the graph
    // emit the barrier for indirect draws and for compute reading the camera commands.
    const auto draw_consumer = graph.add_pass("visibility draw command consumers", [] {});
    if (!graph.read_buffer(draw_consumer, written_commands, BufferUse::IndirectAndComputeRead, error))
        return false;

    if (!graph.execute(frame.command_buffer, image_states, { barrier_ }, error, frame.command_queue_flags, frame.semaphore_handoff,
            FrameSubmissionGraph::Queue::Graphics))
        return false;
    if (initialize_fallback_hiz)
        fallback_hiz_initialized_ = true;
    error.clear();
    return true;
}

void ClusterVisibility::sample_camera_commands(const FrameRecordingContext& frame, uint32_t serial) const
{
    if (!ready() || frame.frame_index >= commands_.size() || !frame.command_buffer)
        return;
    VkBufferMemoryBarrier barrier{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER };
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.buffer = command_buffer(frame.frame_index);
    barrier.size = command_offset(1, 0);
    rhi_commands::barriers(barrier_, frame.command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 0, nullptr, 1, &barrier, 0,
        nullptr);
    sampled_[frame.frame_index] = serial;
}

bool ClusterVisibility::prefer_compact(uint32_t total, uint32_t selected, uint32_t limit)
{
    if (limit < 2 || total < 2 || selected > total)
        return false;
    // Both paths retain the original output. Compare the saved indirect reads
    // with an extra packet write, its draw read, atomic read/modify/write and count traffic.
    const uint64_t batches = 1 + (total - 1) / limit;
    const uint64_t sparse = uint64_t(total) * sizeof(VkDrawIndexedIndirectCommand);
    const uint64_t packed = selected * (CompactEntryBytes + sizeof(VkDrawIndexedIndirectCommand) + 2 * sizeof(uint32_t)) + batches * 2 * sizeof(uint32_t);
    return packed < sparse;
}

xr_vector<ClusterVisibility::MaterialStats> ClusterVisibility::consume_camera_sample(uint32_t slot, uint32_t& serial, bool report, bool tune,
    xr_vector<uint8_t>* selected_commands) const
{
    if (slot >= sampled_.size() || !sampled_[slot])
        return {};
    serial = *sampled_[slot];
    sampled_[slot].reset();
    xr_map<uint32_t, MaterialStats> groups;
    const auto* mapped = static_cast<const unsigned char*>(commands_[slot].mapped_data());
    if (!mapped)
        return {};
    if (selected_commands)
        selected_commands->assign(command_count_, 0);
    for (const auto& span : spans_)
    {
        if (!report && !selected_commands && span.compact_offset == VK_WHOLE_SIZE)
            continue;
        uint32_t selected = 0;
        for (uint32_t i = 0; i < span.cluster_count; ++i)
        {
            VkDrawIndexedIndirectCommand draw;
            std::memcpy(&draw, mapped + command_offset(0, span.command_first + i), sizeof(draw));
            const bool active = draw.indexCount && draw.instanceCount;
            selected += active;
            if (selected_commands)
                (*selected_commands)[span.command_first + i] = uint8_t(active);
        }
        if (tune && span.compact_offset != VK_WHOLE_SIZE)
            span.prefer_compact = prefer_compact(span.cluster_count, selected, count_limit_);
        if (report)
        {
            auto& stats = groups[span.material_id];
            stats.material = span.material_id;
            stats.total += span.cluster_count;
            stats.selected += selected;
        }
    }
    policy_sampled_ |= tune;
    xr_vector<MaterialStats> result;
    result.reserve(groups.size());
    for (const auto& entry : groups)
        result.push_back(entry.second);
    return result;
}

bool ClusterVisibility::record_shadow_view(const FrameRecordingContext& frame, const float (&shadow_mvp)[16], xr_string& error) const
{
    if (!ready() ||
        frame.frame_index >= kernel_->sets.size() ||
        frame.extent.height == 0 ||
        !frame.shadow_command_view ||
        frame.shadow_command_view > shadow_capacity(frame.frame_index))
    {
        error = "Draw visibility shadow culling is unavailable for this frame";
        return false;
    }
    FrameImageGraph graph(FrameSubmissionGraph::Queue::Graphics);
    FrameImageGraph::BufferResource clusters, previous_mvp_resource, commands;
    const VkDeviceSize cluster_bytes = VkDeviceSize(cluster_count_) * sizeof(ClusterCullRecord);
    const VkDeviceSize matrix_bytes = sizeof(float) * 16;
    const VkDeviceSize command_offset_bytes = command_offset(frame.shadow_command_view, 0);
    const VkDeviceSize command_bytes = VkDeviceSize(command_count_) * sizeof(VkDrawIndexedIndirectCommand);
    if (!graph.import_buffer(clusters_.handle(), 0, cluster_bytes, BufferUse::HostWrite, clusters, error) ||
        !graph.import_buffer(previous_mvp_[frame.frame_index].handle(), 0, matrix_bytes, BufferUse::HostWrite, previous_mvp_resource, error) ||
        // View 1 is reused after each shadow draw. Treat the prior segment as
        // read/write so graph execution orders both the previous indirect draw
        // and the previous compute write before this overwrite.
        !graph.import_buffer(commands_[frame.frame_index].handle(), command_offset_bytes, command_bytes, BufferUse::AllCommandsReadWrite, commands, error))
        return false;

    const auto cull = graph.add_checked_command_pass("visibility local shadow culling",
        [&](VkCommandBuffer command, xr_string& record_error)
        {
            return record_view(command, kernel_->sets.binding(frame.frame_index), shadow_mvp, frame.shadow_command_view, record_error);
        });
    FrameImageGraph::BufferResource written_commands;
    if (!graph.read_buffer(cull, clusters, BufferUse::ComputeRead, error) ||
        !graph.read_buffer(cull, previous_mvp_resource, BufferUse::ComputeRead, error) ||
        !graph.write_buffer(cull, commands, BufferUse::ComputeWrite, written_commands, error))
        return false;

    const auto shadow_indirect_consumer = graph.add_pass("visibility local shadow indirect draw", [] {});
    if (!graph.read_buffer(shadow_indirect_consumer, written_commands, BufferUse::IndirectRead, error))
        return false;

    ImageStateTracker image_states;
    if (!graph.execute(frame.command_buffer, image_states, { barrier_ }, error, frame.command_queue_flags, frame.semaphore_handoff,
            FrameSubmissionGraph::Queue::Graphics))
        return false;
    error.clear();
    return true;
}

void ClusterVisibility::destroy()
{
    kernel_.reset();
    if (device_ && fallback_hiz_sampler_ && destroy_sampler_)
        destroy_sampler_(device_, fallback_hiz_sampler_, nullptr);
    if (device_ && fallback_hiz_view_ && destroy_image_view_)
        destroy_image_view_(device_, fallback_hiz_view_, nullptr);
    if (device_ && fallback_hiz_image_ && destroy_image_)
        destroy_image_(device_, fallback_hiz_image_, nullptr);
    if (device_ && fallback_hiz_memory_ && free_memory_)
        free_memory_(device_, fallback_hiz_memory_, nullptr);
    spans_.clear();
    compact_spans_.clear();
    shadow_views_ = {};
    compact_base_ = {};
    packet_table_ = {};
    table_ready_ = {};
    count_limit_ = 0;
    policy_sampled_ = false;
    sampled_ = {};
    cluster_count_ = 0;
    clusters_.destroy();
    for (BufferResource& output : commands_)
        output.destroy();
    for (BufferResource& previous : previous_mvp_)
        previous.destroy();
    command_count_ = 0;
    device_ = VK_NULL_HANDLE;
    destroy_sampler_ = nullptr;
    destroy_image_ = nullptr;
    free_memory_ = nullptr;
    destroy_image_view_ = nullptr;
    clear_color_image_ = nullptr;
    update_sets_ = nullptr;
    barrier_ = nullptr;
    fallback_hiz_image_ = VK_NULL_HANDLE;
    fallback_hiz_memory_ = VK_NULL_HANDLE;
    fallback_hiz_view_ = VK_NULL_HANDLE;
    fallback_hiz_sampler_ = VK_NULL_HANDLE;
    fallback_hiz_initialized_ = false;
}
} // namespace xray::render::vulkan
