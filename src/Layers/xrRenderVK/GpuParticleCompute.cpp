#include "GpuParticleCompute.h"
#include "GpuParticleBuffers.h"
#include "xrCommon/xr_vector.h"
#include <algorithm>
#include <cstring>

namespace xray::render::vulkan
{
static bool supports_particles(const VkPhysicalDeviceLimits& limits)
{
    return !(limits.maxPerStageDescriptorStorageBuffers < 13 ||
        limits.maxDescriptorSetStorageBuffers < 13 ||
        limits.maxPerStageDescriptorUniformBuffers < 2 ||
        limits.maxDescriptorSetUniformBuffers < 2 ||
        limits.maxPerStageResources < 14 ||
        limits.maxComputeWorkGroupInvocations < 64 ||
        limits.maxComputeWorkGroupSize[0] < 64 ||
        !limits.maxComputeWorkGroupCount[0]);
}

bool GpuParticleCompute::initialize_from_source(VkDevice device, PFN_vkGetDeviceProcAddr get, const VkPhysicalDeviceLimits& limits, uint32_t slots,
    VkPipelineCache cache, const Source& source, std::string& error, nvrhi::IDevice* nvrhi_device)
{
    destroy();
    if (!source)
    {
        error = "GPU particle shader source unavailable";
        return false;
    }
    const char* names[]{ "vk/gpu_particle_init.cs.spv", "vk/gpu_particle_simulate.cs.spv", "vk/gpu_particle_compact.cs.spv",
        "vk/gpu_particle_motion_capture.cs.spv" };
    std::array<xr_vector<uint32_t>, 4> words;
    std::array<Shader, 4> shaders{};
    for (size_t i = 0; i < words.size(); ++i)
    {
        xr_vector<uint8_t> bytes;
        if (!source(names[i], bytes, error))
            return false;
        if (bytes.size() < 20 || bytes.size() % 4 || bytes.size() > 16 * 1024 * 1024)
        {
            error = "invalid GPU particle shader asset: " + std::string(names[i]);
            return false;
        }
        words[i].resize(bytes.size() / 4);
        std::memcpy(words[i].data(), bytes.data(), bytes.size());
        if (words[i][0] != 0x07230203u)
        {
            error = "invalid GPU particle SPIR-V magic: " + std::string(names[i]);
            return false;
        }
        shaders[i] = { words[i].data(), bytes.size() };
    }
    if (!nvrhi_device)
        return initialize(device, get, limits, slots, cache, shaders, error);
    if (!slots || slots > UINT32_MAX / 2 || !supports_particles(limits))
    {
        error = "invalid NVRHI particle dispatch limits";
        return false;
    }
    try
    {
        const auto uniform = [&](size_t bytes, const char* name)
        {
            nvrhi::BufferDesc desc;
            desc.byteSize = bytes;
            desc.isConstantBuffer = true;
            desc.isVolatile = true;
            // Each frame reserves three compaction slots and at most
            // three more writes for initialization, motion and simulation.
            desc.maxVersions = slots * 2;
            desc.debugName = name;
            return nvrhi_device->createBuffer(desc);
        };
        constants_ = uniform(32, "Particle parameters");
        planes_ = uniform(96, "Particle visibility");
        if (!constants_ || !planes_)
        {
            error = "NVRHI particle constants unavailable";
            destroy();
            return false;
        }
        for (size_t i = 0; i < kernels_.size(); ++i)
        {
            const auto pass = static_cast<Pass>(i);
            auto& kernel = kernels_[i];
            nvrhi::ShaderDesc desc;
            desc.shaderType = nvrhi::ShaderType::Compute;
            desc.debugName = names[i];
            auto shader = nvrhi_device->createShader(desc, shaders[i].code, shaders[i].bytes);
            nvrhi::BindingLayoutDesc layout;
            layout.visibility = nvrhi::ShaderType::Compute;
            layout.bindingOffsets =
                nvrhi::VulkanBindingOffsets{}.setShaderResourceOffset(0).setSamplerOffset(0).setConstantBufferOffset(0).setUnorderedAccessViewOffset(0);
            layout.addItem(nvrhi::BindingLayoutItem::VolatileConstantBuffer(0));
            uint32_t slot = 1;
            if (pass == Pass::Compact)
                layout.addItem(nvrhi::BindingLayoutItem::VolatileConstantBuffer(slot++));
            for (const auto& item : GpuParticleBuffers::bindings(pass))
            {
                layout.addItem(item.writable ? nvrhi::BindingLayoutItem::RawBuffer_UAV(slot) : nvrhi::BindingLayoutItem::RawBuffer_SRV(slot));
                ++slot;
            }
            kernel.layout = nvrhi_device->createBindingLayout(layout);
            if (shader && kernel.layout)
                kernel.pipeline = nvrhi_device->createComputePipeline(nvrhi::ComputePipelineDesc().setComputeShader(shader).addBindingLayout(kernel.layout));
            if (!kernel.pipeline)
            {
                error = std::string("NVRHI pipeline failed for ") + names[i];
                destroy();
                return false;
            }
        }
        nvrhi_device_ = nvrhi_device;
        max_groups_ = std::min(limits.maxComputeWorkGroupCount[0], 65535u);
    }
    catch (const std::exception& exception)
    {
        error = exception.what();
        destroy();
        return false;
    }
    error.clear();
    return true;
}

bool GpuParticleCompute::initialize(VkDevice device, PFN_vkGetDeviceProcAddr get, const VkPhysicalDeviceLimits& limits, uint32_t slots, VkPipelineCache cache,
    const std::array<Shader, 4>& shaders, std::string& error)
{
    destroy();
    if (!supports_particles(limits))
    {
        error = "device limits do not support GPU particle compute shaders";
        return false;
    }
    using Binding = StorageComputePass::Binding;
    const auto layout = [](uint32_t count, uint32_t uniforms)
    {
        xr_vector<Binding> bindings;
        for (uint32_t i = 0; i < count; ++i)
            bindings.push_back({ i, i < uniforms ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER });
        return bindings;
    };
    if (!init_.initialize(device, get, slots, layout(5, 1), 0, limits.maxStorageBufferRange, limits.maxUniformBufferRange, cache, shaders[0].code,
            shaders[0].bytes, error) ||
        !simulate_.initialize(device, get, slots, layout(14, 1), 0, limits.maxStorageBufferRange, limits.maxUniformBufferRange, cache, shaders[1].code,
            shaders[1].bytes, error) ||
        !compact_.initialize(device, get, slots, layout(10, 2), 0, limits.maxStorageBufferRange, limits.maxUniformBufferRange, cache, shaders[2].code,
            shaders[2].bytes, error) ||
        !capture_motion_.initialize(device, get, slots, layout(3, 1), 0, limits.maxStorageBufferRange, limits.maxUniformBufferRange, cache, shaders[3].code,
            shaders[3].bytes, error))
    {
        destroy();
        return false;
    }
    max_groups_ = std::min(limits.maxComputeWorkGroupCount[0], 65535u);
    error.clear();
    return true;
}

bool GpuParticleCompute::record(Pass pass, VkCommandBuffer command, uint32_t slot, const xr_vector<VkDescriptorBufferInfo>& buffers, uint32_t groups,
    std::string& error) const
{
    if (!groups || groups > max_groups_)
    {
        error = "invalid GPU particle compute group count";
        return false;
    }
    switch (pass)
    {
    case Pass::Initialize:    return init_.record(command, slot, buffers, nullptr, groups, 1, error);
    case Pass::Simulate:      return simulate_.record(command, slot, buffers, nullptr, groups, 1, error);
    case Pass::Compact:       return compact_.record(command, slot, buffers, nullptr, groups, 1, error);
    case Pass::CaptureMotion: return capture_motion_.record(command, slot, buffers, nullptr, groups, 1, error);
    }
    error = "invalid GPU particle compute pass";
    return false;
}

bool GpuParticleCompute::record_nvrhi(Pass pass, nvrhi::ICommandList& command, const void* constants, size_t constant_bytes, const float* planes,
    const GpuParticleBuffers& buffers, uint32_t groups, std::string& error)
{
    const auto& items = GpuParticleBuffers::bindings(pass);
    if (!uses_nvrhi() || items.empty() || !constants || constant_bytes != 32 || !groups || groups > max_groups_ || (pass == Pass::Compact && !planes))
    {
        error = "invalid NVRHI particle dispatch";
        return false;
    }
    auto& kernel = kernels_[static_cast<size_t>(pass)];
    std::array<nvrhi::IBuffer*, 13> handles{};
    try
    {
        for (size_t i = 0; i < items.size(); ++i)
        {
            auto* buffer = buffers.get(items[i].resource).nvrhi_buffer();
            if (!buffer)
            {
                error = "missing NVRHI particle buffer";
                return false;
            }
            handles[i] = buffer;
            // FrameImageGraph already emitted transitions for this dispatch.
            command.beginTrackingBufferState(buffer, items[i].writable ? nvrhi::ResourceStates::UnorderedAccess : nvrhi::ResourceStates::ShaderResource);
        }
        if (!kernel.bindings || handles != kernel.bound)
        {
            nvrhi::BindingSetDesc descriptor;
            descriptor.addItem(nvrhi::BindingSetItem::ConstantBuffer(0, constants_));
            uint32_t slot = 1;
            if (pass == Pass::Compact)
                descriptor.addItem(nvrhi::BindingSetItem::ConstantBuffer(slot++, planes_));
            for (size_t i = 0; i < items.size(); ++i, ++slot)
                descriptor.addItem(items[i].writable ? nvrhi::BindingSetItem::RawBuffer_UAV(slot, handles[i]) :
                                                       nvrhi::BindingSetItem::RawBuffer_SRV(slot, handles[i]));
            kernel.bindings = nvrhi_device_->createBindingSet(descriptor, kernel.layout);
            if (!kernel.bindings)
            {
                error = "NVRHI particle binding creation failed";
                return false;
            }
            kernel.bound = handles;
        }
        command.writeBuffer(constants_, constants, constant_bytes);
        if (pass == Pass::Compact)
            command.writeBuffer(planes_, planes, 96);
        command.setComputeState(nvrhi::ComputeState().setPipeline(kernel.pipeline).addBindingSet(kernel.bindings));
        command.dispatch(groups);
    }
    catch (const std::exception& exception)
    {
        error = std::string("NVRHI particle dispatch failed: ") + exception.what();
        return false;
    }
    error.clear();
    return true;
}

void GpuParticleCompute::destroy()
{
    kernels_ = {};
    constants_ = nullptr;
    planes_ = nullptr;
    nvrhi_device_ = nullptr;
    capture_motion_.destroy();
    compact_.destroy();
    simulate_.destroy();
    init_.destroy();
    max_groups_ = 0;
}
} // namespace xray::render::vulkan
