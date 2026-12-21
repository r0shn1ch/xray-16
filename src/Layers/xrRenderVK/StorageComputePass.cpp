#include "StorageComputePass.h"
#include "xrCommon/xr_to_string.h"
#include "CommandBarriers.h"
#include "xrCommon/xr_vector.h"

namespace xray::render::vulkan
{
namespace
{
constexpr size_t MAX_STORAGE_BINDINGS = rhi_commands::StorageWriter::CAPACITY;

template <class T>
T proc(VkDevice d, PFN_vkGetDeviceProcAddr get, pcstr name)
{
    return reinterpret_cast<T>(get(d, name));
}
}

bool StorageComputePass::initialize(VkDevice device, PFN_vkGetDeviceProcAddr get, uint32_t slots, uint32_t bindings, uint32_t push_size,
    VkDeviceSize max_storage_range, VkPipelineCache cache, const uint32_t* code, size_t code_size, xr_string& error, nvrhi::IDevice* rhi)
{
    if (!bindings || bindings > 8)
    {
        destroy();
        error = "invalid storage compute configuration";
        return false;
    }
    xr_vector<Binding> layout;
    for (uint32_t i = 0; i < bindings; ++i)
        layout.push_back({ i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER });
    return initialize(device, get, slots, layout, push_size, max_storage_range, 0, cache, code, code_size, error, {}, rhi);
}

bool StorageComputePass::initialize(VkDevice device, PFN_vkGetDeviceProcAddr get, uint32_t slots, const xr_vector<Binding>& bindings, uint32_t push_size,
    VkDeviceSize max_storage_range, VkDeviceSize max_uniform_range, VkPipelineCache cache, const uint32_t* code, size_t code_size, xr_string& error,
    VkDescriptorSetLayout external_layout, nvrhi::IDevice* rhi)
{
    destroy();
    if (!device ||
        !get ||
        !slots ||
        slots > 1024 ||
        bindings.empty() ||
        bindings.size() > MAX_STORAGE_BINDINGS ||
        push_size > 128 ||
        push_size % 4 ||
        !max_storage_range ||
        !code ||
        !code_size)
    {
        error = "invalid storage compute configuration";
        return false;
    }
    uint32_t storage_count = 0, uniform_count = 0, sampled_image_count = 0, storage_image_count = 0;
    uint32_t texel_count = 0;
    for (size_t i = 0; i < bindings.size(); ++i)
    {
        if (bindings[i].type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
            ++storage_count;
        else if (bindings[i].type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER && max_uniform_range)
            ++uniform_count;
        else if (bindings[i].type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
            ++sampled_image_count;
        else if (bindings[i].type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE)
            ++storage_image_count;
        else if (bindings[i].type == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER && !texel_count)
            ++texel_count;
        else
        {
            error = "invalid storage compute descriptor type";
            return false;
        }
        for (size_t j = 0; j < i; ++j)
            if (bindings[j].number == bindings[i].number)
            {
                error = "duplicate storage compute binding";
                return false;
            }
    }
    m_bindings = bindings;
    m_push_size = push_size;
    m_external_layout = external_layout != VK_NULL_HANDLE;
    m_max_storage_range = max_storage_range;
    m_max_uniform_range = max_uniform_range;
    m_buffer_count = storage_count + uniform_count;
    m_image_count = sampled_image_count + storage_image_count;
    m_expects_texels = texel_count != 0;
    m_barrier = proc<PFN_vkCmdPipelineBarrier>(device, get, "vkCmdPipelineBarrier");
    auto fail = [&](pcstr why)
    {
        error = why;
        destroy();
        return false;
    };
    if (!m_barrier)
        return fail("storage compute Vulkan procedures unavailable");
    xr_vector<VkDescriptorSetLayoutBinding> set_bindings(bindings.size());
    for (size_t i = 0; i < bindings.size(); ++i)
        set_bindings[i] = { bindings[i].number, bindings[i].type, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr };
    VkDescriptorSetLayoutCreateInfo set_info{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    set_info.bindingCount = static_cast<uint32_t>(bindings.size());
    set_info.pBindings = set_bindings.data();
    if (!m_sets.initialize(rhi, device, get, set_info, slots, push_size))
        return fail("storage compute descriptor allocation failed");
    if (!m_pipeline.initialize(rhi, device, get, cache, m_sets, push_size, code, code_size, error, {}, external_layout))
    {
        destroy();
        return false;
    }
    error.clear();
    return true;
}

bool StorageComputePass::record(VkCommandBuffer command, uint32_t slot, const xr_vector<VkDescriptorBufferInfo>& buffers, const void* constants,
    uint32_t groups_x, uint32_t groups_y, xr_string& error, TableBinding external_set, OutputBarrier output) const
{
    return record_mixed(command, slot, buffers, {}, constants, groups_x, groups_y, error, external_set, VK_NULL_HANDLE, VK_NULL_HANDLE, 0, output);
}

bool StorageComputePass::record_mixed(VkCommandBuffer command, uint32_t slot, const xr_vector<VkDescriptorBufferInfo>& buffers,
    const xr_vector<VkDescriptorImageInfo>& images, const void* constants, uint32_t groups_x, uint32_t groups_y, xr_string& error, TableBinding external_set,
    VkBufferView uniform_texels, VkBuffer indirect_arguments, VkDeviceSize indirect_offset, OutputBarrier output) const
{
    return record_dispatch(command, slot, buffers.data(), buffers.size(), images.data(), images.size(), constants, groups_x, groups_y, error, external_set,
        uniform_texels, indirect_arguments, indirect_offset, output, true);
}

bool StorageComputePass::record_dispatch(VkCommandBuffer command, uint32_t slot, const VkDescriptorBufferInfo* buffers, size_t buffer_count,
    const VkDescriptorImageInfo* images, size_t image_count, const void* constants, uint32_t groups_x, uint32_t groups_y, xr_string& error,
    TableBinding external_set, VkBufferView uniform_texels, VkBuffer indirect_arguments, VkDeviceSize indirect_offset, OutputBarrier output,
    bool update_descriptors) const
{
    if (!m_pipeline ||
        !command ||
        slot >= m_sets.size() ||
        buffer_count != m_buffer_count ||
        image_count != m_image_count ||
        m_expects_texels != (uniform_texels != VK_NULL_HANDLE) ||
        (m_push_size && !constants) ||
        !groups_x ||
        !groups_y ||
        groups_x > 65535 ||
        groups_y > 65535 ||
        (indirect_arguments && (!m_pipeline.supportsIndirect() || indirect_offset % 4)) ||
        (!indirect_arguments && indirect_offset) ||
        m_external_layout != (bool(external_set)))
    {
        error = "invalid storage compute dispatch";
        return false;
    }
    if (update_descriptors)
    {
        size_t buffer_index = 0, image_index = 0;
        for (size_t i = 0; i < m_bindings.size(); ++i)
        {
            if (m_bindings[i].type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER || m_bindings[i].type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER)
            {
                const VkDeviceSize limit = m_bindings[i].type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER ? m_max_uniform_range : m_max_storage_range;
                if (!buffers[buffer_index].buffer || !buffers[buffer_index].range || buffers[buffer_index].range > limit)
                {
                    error = "invalid storage compute buffer range at binding " +
                        xr_to_string(m_bindings[i].number) +
                        " (" +
                        xr_to_string(buffers[buffer_index].range) +
                        " bytes; limit " +
                        xr_to_string(limit) +
                        ")";
                    return false;
                }
                ++buffer_index;
            }
            else if (m_bindings[i].type != VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER)
            {
                const auto& image = images[image_index++];
                const bool storage = m_bindings[i].type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                if (!image.imageView ||
                    (storage ? image.imageLayout != VK_IMAGE_LAYOUT_GENERAL : !image.sampler || image.imageLayout == VK_IMAGE_LAYOUT_UNDEFINED))
                {
                    error = "invalid storage compute image descriptor";
                    return false;
                }
            }
        }
        m_sets.update(slot, buffers, buffer_count, images, image_count, uniform_texels);
    }
    m_pipeline
        .record(command, m_sets.binding(slot), m_push_size ? constants : nullptr, groups_x, groups_y, true, external_set, {}, indirect_arguments, indirect_offset);
    if (output == OutputBarrier::Immediate)
    {
        VkMemoryBarrier barrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
        barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT;
        rhi_commands::barriers(m_barrier, command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            0, 1, &barrier, 0, nullptr, 0, nullptr);
    }
    error.clear();
    return true;
}

bool StorageComputePass::record_indirect(VkCommandBuffer command, uint32_t slot, const xr_vector<VkDescriptorBufferInfo>& buffers, const void* constants,
    const BufferResource& arguments, VkDeviceSize offset, xr_string& error, OutputBarrier output) const
{
    if (!arguments.handle() || offset > arguments.size() || sizeof(VkDispatchIndirectCommand) > arguments.size() - offset)
    {
        error = "invalid storage compute indirect range";
        return false;
    }
    return record_mixed(command, slot, buffers, {}, constants, 1, 1, error, VK_NULL_HANDLE, VK_NULL_HANDLE, arguments.handle(), offset, output);
}

void StorageComputePass::destroy()
{
    m_pipeline.destroy();
    m_max_storage_range = m_max_uniform_range = 0;
    m_buffer_count = m_image_count = 0;
    m_expects_texels = false;
    m_bindings.clear();
    m_push_size = 0;
    m_external_layout = false;
    m_sets.clear();
}
} // namespace xray::render::vulkan
