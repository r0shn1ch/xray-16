#include "RayGeneratePass.h"
#include "xrCommon/xr_string.h"
#include "CommandBarriers.h"
#include "RayGenerateShaders.h"
#include "xrCommon/xr_vector.h"
#include <algorithm>
#include <array>
#include <cstring>

namespace xray::render::vulkan
{
namespace
{
template <class T>
T proc(VkDevice d, PFN_vkGetDeviceProcAddr get, pcstr n)
{
    return reinterpret_cast<T>(get(d, n));
}
}

bool RayGeneratePass::initialize(VkDevice device, PFN_vkGetDeviceProcAddr get, VkExtent2D extent, const xr_vector<VkImageView>& depth,
    const xr_vector<VkImageView>& normal, VkSampler sampler, const xr_vector<BufferResource*>& outputs, VkPipelineCache cache, xr_string& error, Mode mode,
    const xr_vector<BufferResource*>& primary_surface_outputs, nvrhi::IDevice* rhi, bool reconstruct_normals)
{
    destroy();
    const uint64_t pixels = uint64_t(extent.width) * extent.height;
    if (!device ||
        !get ||
        !sampler ||
        !pixels ||
        pixels > UINT32_MAX ||
        depth.empty() ||
        depth.size() > 16 ||
        normal.size() != depth.size() ||
        outputs.size() != depth.size() ||
        (mode == Mode::Indirect && primary_surface_outputs.size() != depth.size()) ||
        (mode != Mode::Indirect && !primary_surface_outputs.empty()) ||
        (extent.width + uint64_t(7)) / 8 > 65535 ||
        (extent.height + uint64_t(7)) / 8 > 65535)
    {
        error = "invalid ray generation extent or resources";
        return false;
    }
    for (size_t i = 0; i < depth.size(); ++i)
    {
        if (!depth[i] || !normal[i] || !outputs[i] || !outputs[i]->handle() || outputs[i]->size() < pixels * sizeof(RayQueryInput))
        {
            error = "ray generation input or output is unavailable";
            return false;
        }
        if (mode == Mode::Indirect &&
            (!primary_surface_outputs[i] || !primary_surface_outputs[i]->handle() || primary_surface_outputs[i]->size() < pixels * sizeof(uint32_t) * 2))
        {
            error = "indirect primary-surface output is unavailable";
            return false;
        }
    }
    device_ = device;
#define LOAD(field, type, name) field = proc<type>(device, get, name)
    auto update = proc<PFN_vkUpdateDescriptorSets>(device, get, "vkUpdateDescriptorSets");
    LOAD(barrier_, PFN_vkCmdPipelineBarrier, "vkCmdPipelineBarrier");
#undef LOAD
    const auto fail = [&](pcstr why)
    {
        error = why;
        destroy();
        return false;
    };
    if (!update || !barrier_)
        return fail("ray generation Vulkan procedures unavailable");
    const VkDescriptorSetLayoutBinding bindings[] = {
        { 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        { 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        { 2,         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        { 3,         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr }
    };
    const uint32_t binding_count = mode == Mode::Indirect ? 4 : 3;
    VkDescriptorSetLayoutCreateInfo set_info{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    set_info.bindingCount = binding_count;
    set_info.pBindings = bindings;
    uint32_t count = static_cast<uint32_t>(depth.size());
    if (!sets_.initialize(rhi, device, get, set_info, count, 80))
        return fail("ray generation descriptor allocation failed");
    for (uint32_t i = 0; i < count; ++i)
    {
        const VkDescriptorImageInfo images[]{
            { sampler,  depth[i], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
            { sampler, normal[i], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL }
        };
        const VkDescriptorBufferInfo buffers[]{
            {                                                           outputs[i]->handle(), 0,                             pixels * sizeof(RayQueryInput) },
            { mode == Mode::Indirect ? primary_surface_outputs[i]->handle() : VK_NULL_HANDLE, 0, mode == Mode::Indirect ? pixels * sizeof(uint32_t) * 2 : 0 }
        };
        if (binding_count == 4)
            sets_.write(update, i,
                {
                    { 0, images[0] },
                    { 1, images[1] },
                    { 2, buffers[0], VK_DESCRIPTOR_TYPE_STORAGE_BUFFER },
                    { 3, buffers[1], VK_DESCRIPTOR_TYPE_STORAGE_BUFFER }
            });
        else
            sets_.write(update, i,
                {
                    { 0, images[0] },
                    { 1, images[1] },
                    { 2, buffers[0], VK_DESCRIPTOR_TYPE_STORAGE_BUFFER }
            });
    }
    const uint32_t* code = mode == Mode::Indirect ? ray_generate_shaders::Indirect : ray_generate_shaders::Generate;
    size_t code_size = mode == Mode::Indirect ? sizeof(ray_generate_shaders::Indirect) : sizeof(ray_generate_shaders::Generate);
    // Equal handles can also refer to packed depth and normals.
    if (reconstruct_normals)
    {
        code = mode == Mode::Indirect ? ray_generate_shaders::ForwardIndirect : ray_generate_shaders::Forward;
        code_size = mode == Mode::Indirect ? sizeof(ray_generate_shaders::ForwardIndirect) : sizeof(ray_generate_shaders::Forward);
    }
    if (!kernel_.initialize(rhi, device, get, cache, sets_, 80, code, code_size, error))
    {
        destroy();
        return false;
    }
    extent_ = extent;
    error.clear();
    return true;
}

bool RayGeneratePass::record(const FrameRecordingContext& frame, const float* inverse, const float* direction) const
{
    if (!kernel_ ||
        !frame.command_buffer ||
        frame.image_index >= sets_.size() ||
        !inverse ||
        !direction ||
        frame.extent.width != extent_.width ||
        frame.extent.height != extent_.height)
        return false;
    std::array<float, 20> constants{};
    std::copy_n(inverse, 16, constants.begin());
    std::copy_n(direction, 4, constants.begin() + 16);
    kernel_.record(frame.command_buffer, sets_.binding(frame.image_index), constants.data(), (extent_.width + 7) / 8, (extent_.height + 7) / 8);
    VkMemoryBarrier sync{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
    sync.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    sync.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    rhi_commands::barriers(barrier_, frame.command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &sync, 0, nullptr,
        0, nullptr);
    return true;
}

void RayGeneratePass::destroy()
{
    kernel_.destroy();
    device_ = VK_NULL_HANDLE;
    extent_ = {};
    sets_.clear();
}
} // namespace xray::render::vulkan
