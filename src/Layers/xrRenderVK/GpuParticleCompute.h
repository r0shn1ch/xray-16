#pragma once
#include "StorageComputePass.h"
#include "xrCommon/xr_string.h"
#include "xrCommon/xr_vector.h"
#include <nvrhi/nvrhi.h>
#include <array>
#include <functional>

namespace xray::render::vulkan
{
class GpuParticleBuffers;

// Owns the four upstream PAPI compute pipelines. The caller owns all buffers
// and supplies one descriptor-set slot per in-flight dispatch of each pass.
class GpuParticleCompute
{
public:
    struct Shader
    {
        const uint32_t* code{};
        size_t bytes{};
    };
    enum class Pass
    {
        Initialize,
        Simulate,
        Compact,
        CaptureMotion
    };
    bool initialize(VkDevice device, PFN_vkGetDeviceProcAddr get, const VkPhysicalDeviceLimits& limits, uint32_t slots, VkPipelineCache cache,
        const std::array<Shader, 4>& shaders, xr_string& error);
    using Source = std::function<bool(const xr_string&, xr_vector<uint8_t>&, xr_string&)>;
    bool initialize_from_source(VkDevice device, PFN_vkGetDeviceProcAddr get, const VkPhysicalDeviceLimits& limits, uint32_t slots, VkPipelineCache cache,
        const Source& source, xr_string& error, nvrhi::IDevice* nvrhi_device = nullptr);
    bool record(Pass pass, VkCommandBuffer command, uint32_t slot, const xr_vector<VkDescriptorBufferInfo>& buffers, uint32_t groups, xr_string& error) const;

    bool uses_nvrhi() const
    {
        return m_nvrhi_device != nullptr;
    }

    bool record_nvrhi(Pass pass, nvrhi::ICommandList& command, const void* constants, size_t constant_bytes, const float* planes,
        const GpuParticleBuffers& buffers, uint32_t groups, xr_string& error);
    void destroy();

private:
    StorageComputePass m_init, m_simulate, m_compact, m_capture_motion;

    struct Kernel
    {
        nvrhi::BindingLayoutHandle layout;
        nvrhi::ComputePipelineHandle pipeline;
        nvrhi::BindingSetHandle bindings;
        std::array<nvrhi::IBuffer*, 13> bound{};
    };

    nvrhi::IDevice* m_nvrhi_device{};
    std::array<Kernel, 4> m_kernels;
    nvrhi::BufferHandle m_constants, m_planes;
    uint32_t m_max_groups{};
};
} // namespace xray::render::vulkan
