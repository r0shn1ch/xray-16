#pragma once
#include "BufferResource.h"
#include "FrameKernel.h"
#include "xrCommon/xr_vector.h"
#include <cstdint>
#include "xrCommon/xr_string.h"

namespace xray::render::vulkan
{
class DetailCullPass;

// Simple storage-buffer compute dispatch with separately synchronized frame slots.
class StorageComputePass
{
public:
    struct Binding
    {
        uint32_t number;
        VkDescriptorType type;
    };
    // A caller that batches independent dispatches must publish their writes before use.
    enum class OutputBarrier
    {
        Immediate,
        Caller
    };

    ~StorageComputePass()
    {
        destroy();
    }

    StorageComputePass() = default;
    StorageComputePass(const StorageComputePass&) = delete;
    StorageComputePass& operator=(const StorageComputePass&) = delete;
    bool initialize(VkDevice device, PFN_vkGetDeviceProcAddr get, uint32_t slots, uint32_t bindings, uint32_t push_size, VkDeviceSize max_storage_range,
        VkPipelineCache cache, const uint32_t* code, size_t code_size, xr_string& error, nvrhi::IDevice* rhi = nullptr);
    // Descriptor sets are per frame slot; the caller must wait for the slot
    // before updating it. Bindings and buffers use matching vector order.
    bool initialize(VkDevice device, PFN_vkGetDeviceProcAddr get, uint32_t slots, const xr_vector<Binding>& bindings, uint32_t push_size,
        VkDeviceSize max_storage_range, VkDeviceSize max_uniform_range, VkPipelineCache cache, const uint32_t* code, size_t code_size, xr_string& error,
        VkDescriptorSetLayout external_layout = VK_NULL_HANDLE, nvrhi::IDevice* rhi = nullptr);
    bool record(VkCommandBuffer command, uint32_t slot, const xr_vector<VkDescriptorBufferInfo>& buffers, const void* constants, uint32_t groups_x,
        uint32_t groups_y, xr_string& error, TableBinding external_set = VK_NULL_HANDLE, OutputBarrier output = OutputBarrier::Immediate) const;
    bool record_indirect(VkCommandBuffer command, uint32_t slot, const xr_vector<VkDescriptorBufferInfo>& buffers, const void* constants,
        const BufferResource& arguments, VkDeviceSize offset, xr_string& error, OutputBarrier output = OutputBarrier::Immediate) const;
    bool record_mixed(VkCommandBuffer command, uint32_t slot, const xr_vector<VkDescriptorBufferInfo>& buffers, const xr_vector<VkDescriptorImageInfo>& images,
        const void* constants, uint32_t groups_x, uint32_t groups_y, xr_string& error, TableBinding external_set = VK_NULL_HANDLE,
        VkBufferView uniform_texels = VK_NULL_HANDLE, VkBuffer indirect_arguments = VK_NULL_HANDLE, VkDeviceSize indirect_offset = 0,
        OutputBarrier output = OutputBarrier::Immediate) const;

    bool uses_update_template() const
    {
        return m_sets.compiled();
    }

    void destroy();

private:
    friend class DetailCullPass;
    bool record_dispatch(VkCommandBuffer command, uint32_t slot, const VkDescriptorBufferInfo* buffers, size_t buffer_count, const VkDescriptorImageInfo* images,
        size_t image_count, const void* constants, uint32_t groups_x, uint32_t groups_y, xr_string& error, TableBinding external_set,
        VkBufferView uniform_texels, VkBuffer indirect_arguments, VkDeviceSize indirect_offset, OutputBarrier output, bool update_descriptors) const;
    VkDeviceSize m_max_storage_range{};
    VkDeviceSize m_max_uniform_range{};
    uint32_t m_push_size{};
    bool m_external_layout{};
    xr_vector<Binding> m_bindings;
    size_t m_buffer_count{}, m_image_count{};
    bool m_expects_texels{};
    StreamingBindings m_sets;
    FrameKernel m_pipeline;
    PFN_vkCmdPipelineBarrier m_barrier{};
};
} // namespace xray::render::vulkan
