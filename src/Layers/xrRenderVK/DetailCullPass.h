#pragma once

#include "DetailInstance.h"
#include "xrCommon/xr_string.h"
#include "DetailCullShaders.h"
#include "StorageComputePass.h"
#include "xrCommon/xr_vector.h"
#include <algorithm>
#include <array>
#include <cmath>

namespace xray::render::vulkan
{
struct DetailCullInput
{
    float x{}, y{}, z{}, yaw{}, scale{};
    float hemisphere{ 1.f };
};

static_assert(sizeof(DetailCullInput) == 24);

struct GeneratedDetail
{
    float position_scale[4]{};
    float yaw{};
    uint32_t model{ UINT32_MAX };
    float hemisphere{ 1.f };
    uint32_t padding{};
};

static_assert(sizeof(GeneratedDetail) == 32);

class DetailCullPass
{
public:
    bool initialize(VkDevice device, PFN_vkGetDeviceProcAddr get, const VkPhysicalDeviceLimits& limits, uint32_t slots, VkPipelineCache cache,
        xr_string& error, nvrhi::IDevice* rhi = nullptr)
    {
        m_cached_bindings.clear();
        m_update = reinterpret_cast<PFN_vkCmdUpdateBuffer>(get(device, "vkCmdUpdateBuffer"));
        m_barrier = reinterpret_cast<PFN_vkCmdPipelineBarrier>(get(device, "vkCmdPipelineBarrier"));
        m_max_groups_x = std::min(limits.maxComputeWorkGroupCount[0], 65535u);
        m_max_groups_y = std::min(limits.maxComputeWorkGroupCount[1], 65535u);
        if (!m_update || !m_barrier)
        {
            if (error.empty())
                error = "invalid GPU detail culling shader or procedures";
            return false;
        }
        if (!m_compute.initialize(device, get, slots, 4, sizeof(Parameters), limits.maxStorageBufferRange, cache, detail_cull_shaders::Compute,
                sizeof(detail_cull_shaders::Compute), error, rhi))
            return false;
        m_cached_bindings.resize(slots);
        return true;
    }

    struct Batch
    {
        uint32_t descriptor_slot;
        const BufferResource& input;
        const BufferResource& instances;
        const BufferResource& arguments;
        uint32_t count, capacity, index_count;
        float model_radius;
        uint32_t generated_model = UINT32_MAX;
    };

    struct CellSelection
    {
        const BufferResource& visible_cells;
        const BufferResource& dispatch;
        uint32_t candidates_per_cell;
        float camera_x{}, camera_z{}, inverse_radius_squared{};
    };

    // Each prototype has a distinct descriptor slot, instance and draw argument buffer.
    bool record(VkCommandBuffer command, const xr_vector<Batch>& batches, const float (&mvp)[16], xr_string& error, const CellSelection* selection = nullptr) const
    {
        if (batches.empty())
            return true;
        if (!command ||
            !m_update ||
            !m_barrier ||
            (selection &&
                (!selection->visible_cells.handle() ||
                    selection->visible_cells.size() < sizeof(uint32_t) ||
                    !selection->dispatch.handle() ||
                    selection->dispatch.size() < sizeof(VkDispatchIndirectCommand) ||
                    !selection->candidates_per_cell)))
        {
            error = "invalid GPU detail culling buffers";
            return false;
        }
        for (const auto& batch : batches)
        {
            if (!batch.arguments.handle() ||
                batch.arguments.size() < sizeof(VkDrawIndexedIndirectCommand) ||
                !batch.index_count ||
                batch.descriptor_slot >= m_cached_bindings.size())
            {
                error = "invalid GPU detail draw arguments";
                return false;
            }
            const VkDrawIndexedIndirectCommand initial{ batch.index_count, 0, 0, 0, 0 };
            m_update(command, batch.arguments.handle(), 0, sizeof(initial), &initial);
        }
        VkMemoryBarrier dependency{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
        dependency.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        dependency.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        m_barrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &dependency, 0, nullptr, 0, nullptr);

        Parameters constants{};
        // Normalize the column-major projection planes once for all prototypes.
        for (unsigned component = 0; component < 4; ++component)
        {
            const float* column = mvp + component * 4;
            constants.planes[0][component] = column[3] + column[0];
            constants.planes[1][component] = column[3] - column[0];
            constants.planes[2][component] = column[3] + column[1];
            constants.planes[3][component] = column[3] - column[1];
            constants.planes[4][component] = column[2];
            constants.planes[5][component] = column[3] - column[2];
        }
        for (auto& plane : constants.planes)
        {
            const float length = std::hypot(plane[0], plane[1], plane[2]);
            if (length > 0.f && std::isfinite(length))
                for (float& component : plane)
                    component /= length;
            else
                plane[3] = plane[3] < 0.f ? -INFINITY : INFINITY;
        }
        if (selection)
        {
            constants.candidates_per_cell = selection->candidates_per_cell;
            constants.camera_x = selection->camera_x;
            constants.camera_z = selection->camera_z;
            constants.inverse_radius_squared = selection->inverse_radius_squared;
        }
        for (const auto& batch : batches)
            if (!record_batch(command, batch, selection, constants, error))
                return false;

        // The culling dispatches share read-only inputs and publish their
        // disjoint outputs together for interaction, vertex fetch and draws.
        dependency.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        dependency.dstAccessMask =
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT;
        m_barrier(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_VERTEX_INPUT_BIT, 0, 1, &dependency, 0, nullptr, 0,
            nullptr);
        return true;
    }

private:
    struct BufferBinding
    {
        uint64_t allocation_id{};
        VkDeviceSize range{};

        bool operator==(const BufferBinding& other) const
        {
            return allocation_id == other.allocation_id && range == other.range;
        }
    };

    struct Parameters
    {
        float planes[6][4];
        float radius;
        uint32_t model, candidates_per_cell;
        float camera_x, camera_z, inverse_radius_squared;
    };

    static_assert(sizeof(Parameters) == 120);

    bool record_batch(VkCommandBuffer command, const Batch& batch, const CellSelection* selection, Parameters& constants, xr_string& error) const
    {
        const uint64_t groups = (uint64_t(batch.count) + 63) / 64;
        const uint32_t groups_x = static_cast<uint32_t>(std::min<uint64_t>(groups, m_max_groups_x));
        const uint64_t groups_y = groups_x ? (groups - 1) / groups_x + 1 : 0;
        const auto source_stride = batch.generated_model == UINT32_MAX ? sizeof(DetailCullInput) : sizeof(GeneratedDetail);
        const VkDeviceSize input_bytes = VkDeviceSize(batch.count) * source_stride;
        const VkDeviceSize output_bytes = VkDeviceSize(batch.capacity) * sizeof(DetailInstance);
        if (!batch.count ||
            !batch.capacity ||
            !groups_y ||
            groups_y > m_max_groups_y ||
            !batch.input.handle() ||
            !batch.instances.handle() ||
            input_bytes > batch.input.size() ||
            output_bytes > batch.instances.size() ||
            (selection && (batch.generated_model == UINT32_MAX || batch.count % constants.candidates_per_cell != 0)))
        {
            error = "invalid GPU detail culling buffers";
            return false;
        }
        constants.radius = batch.model_radius;
        constants.model = batch.generated_model;
        const auto& cells = selection ? selection->visible_cells : batch.input;
        const VkDeviceSize cell_bytes = selection ? cells.size() : input_bytes;
        const std::array<BufferBinding, 4> key{
            { { batch.input.allocation_id(), input_bytes }, { batch.instances.allocation_id(), output_bytes },
             { batch.arguments.allocation_id(), sizeof(VkDrawIndexedIndirectCommand) }, { cells.allocation_id(), cell_bytes } }
        };
        auto& cached = m_cached_bindings[batch.descriptor_slot];
        const std::array<VkDescriptorBufferInfo, 4> bindings{
            { { batch.input.handle(), 0, input_bytes }, { batch.instances.handle(), 0, output_bytes },
             { batch.arguments.handle(), 0, sizeof(VkDrawIndexedIndirectCommand) }, { cells.handle(), 0, cell_bytes } }
        };
        const bool update_descriptors = cached != key;
        if (!m_compute.record_dispatch(command, batch.descriptor_slot, bindings.data(), bindings.size(), nullptr, 0, &constants, selection ? 1u : groups_x,
                selection ? 1u : static_cast<uint32_t>(groups_y), error, VK_NULL_HANDLE, VK_NULL_HANDLE,
                selection ? selection->dispatch.handle() : VK_NULL_HANDLE, 0, StorageComputePass::OutputBarrier::Caller, update_descriptors))
            return false;
        if (update_descriptors)
            cached = key;
        return true;
    }

    StorageComputePass m_compute;
    mutable xr_vector<std::array<BufferBinding, 4>> m_cached_bindings;
    PFN_vkCmdUpdateBuffer m_update{};
    PFN_vkCmdPipelineBarrier m_barrier{};
    uint32_t m_max_groups_x{}, m_max_groups_y{};
};
} // namespace xray::render::vulkan
