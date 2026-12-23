#pragma once
#include "ComputePipeline.h"
#include "xrCommon/xr_string.h"
#include "FrameBindings.h"
#include "ShaderModule.h"
#include <cstring>

namespace xray::render::vulkan
{
// Ray passes can follow the frame set with material and projection tables.
// Light culling reserves set 0 for
// the shared G-buffer layout and binds its buffers at set 1. The graph
// synchronizes the images, including history slots.
class FrameKernel
{
public:
    FrameKernel() = default;
    FrameKernel(const FrameKernel&) = delete;
    FrameKernel& operator=(const FrameKernel&) = delete;

    ~FrameKernel()
    {
        destroy();
    }

    explicit operator bool() const
    {
        return m_pipeline != VK_NULL_HANDLE;
    }

    bool supportsIndirect() const
    {
        return m_dispatch_indirect != nullptr;
    }

    bool initialize(nvrhi::IDevice* rhi, VkDevice device, PFN_vkGetDeviceProcAddr get, VkPipelineCache cache, const FrameBindings& sets, uint32_t bytes,
        const uint32_t* code, size_t size, xr_string& error, VkDescriptorSetLayout prefix = {}, VkDescriptorSetLayout materials = {},
        VkDescriptorSetLayout projection = {})
    {
        destroy();
        m_device = device;
        m_bytes = bytes;
        m_first_set = prefix ? 1u : 0u;
        m_bind = reinterpret_cast<PFN_vkCmdBindPipeline>(get(device, "vkCmdBindPipeline"));
        m_sets = reinterpret_cast<PFN_vkCmdBindDescriptorSets>(get(device, "vkCmdBindDescriptorSets"));
        m_push = reinterpret_cast<PFN_vkCmdPushConstants>(get(device, "vkCmdPushConstants"));
        m_dispatch = reinterpret_cast<PFN_vkCmdDispatch>(get(device, "vkCmdDispatch"));
        m_dispatch_indirect = reinterpret_cast<PFN_vkCmdDispatchIndirect>(get(device, "vkCmdDispatchIndirect"));
        if (!m_bind || !m_sets || (bytes && !m_push) || !m_dispatch)
        {
            error = "frame compute commands unavailable";
            return false;
        }
        if (rhi)
        {
            m_owned = rhi_commands::createKernel(*rhi, sets.ownedLayout(), code, size, prefix, materials, projection);
            if (m_owned)
            {
                const auto pso = m_owned->getNativeObject(nvrhi::ObjectTypes::VK_Pipeline);
                const auto layout = m_owned->getNativeObject(nvrhi::ObjectTypes::VK_PipelineLayout);
                std::memcpy(&m_pipeline, &pso.integer, sizeof(m_pipeline));
                std::memcpy(&m_layout, &layout.integer, sizeof(m_layout));
                if (m_pipeline && m_layout)
                    return true;
            }
            error = "NVRHI frame compute pipeline creation failed";
            destroy();
            return false;
        }

        const auto createLayout = reinterpret_cast<PFN_vkCreatePipelineLayout>(get(device, "vkCreatePipelineLayout"));
        const auto create = reinterpret_cast<PFN_vkCreateComputePipelines>(get(device, "vkCreateComputePipelines"));
        m_destroy_layout = reinterpret_cast<PFN_vkDestroyPipelineLayout>(get(device, "vkDestroyPipelineLayout"));
        m_destroy_pipeline = reinterpret_cast<PFN_vkDestroyPipeline>(get(device, "vkDestroyPipeline"));
        const VkPushConstantRange range{ VK_SHADER_STAGE_COMPUTE_BIT, 0, bytes };
        VkPipelineLayoutCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        const VkDescriptorSetLayout layouts[]{ prefix, sets.nativeLayout(), materials, projection };
        info.setLayoutCount = m_first_set + (projection ? 3u : materials ? 2u : 1u);
        info.pSetLayouts = prefix ? layouts : layouts + 1;
        info.pushConstantRangeCount = bytes ? 1u : 0u;
        info.pPushConstantRanges = &range;
        if (!createLayout || !m_destroy_layout || !create || !m_destroy_pipeline || createLayout(device, &info, nullptr, &m_layout) != VK_SUCCESS)
        {
            error = "frame compute pipeline layout creation failed";
            return false;
        }
        ShaderModule shader;
        const ShaderModuleDispatch modules{ reinterpret_cast<PFN_vkCreateShaderModule>(get(device, "vkCreateShaderModule")),
            reinterpret_cast<PFN_vkDestroyShaderModule>(get(device, "vkDestroyShaderModule")) };
        return shader.initialize(device, modules, code, size, error) &&
            create_compute_pipeline(device, cache, m_layout, shader.handle(), "main", create, m_destroy_pipeline, m_pipeline, error);
    }

    void record(VkCommandBuffer cmd, FrameBinding slot, const void* constants, uint32_t x, uint32_t y, bool bind = true, TableBinding materials = {},
        TableBinding projection = {}, VkBuffer indirect = {}, VkDeviceSize offset = 0) const
    {
        // Contiguous chunks of one dispatch share a pipeline and set.
        if (m_owned && rhi_commands::runKernel(cmd, m_owned, slot.owner, constants, m_bytes, x, y, bind, m_first_set, materials, projection, indirect, offset))
            return;
        if (bind)
        {
            rhi_commands::pipeline(m_bind, cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipeline);
            const VkDescriptorSet tables[]{ slot.set, materials.set, projection.set };
            nvrhi::IBindingSet* owners[]{ slot.owner, materials.owner, projection.owner };
            rhi_commands::sets(m_sets, cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_layout, m_first_set,
                projection    ? 3u :
                    materials ? 2u :
                                1u,
                tables, 0, nullptr, owners);
        }
        if (constants)
            m_push(cmd, m_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, m_bytes, constants);
        if (indirect)
            rhi_commands::dispatchIndirect(m_dispatch_indirect, cmd, indirect, offset);
        else
            rhi_commands::dispatch(m_dispatch, cmd, x, y, 1);
    }

    void destroy()
    {
        if (!m_owned)
        {
            if (m_pipeline)
                m_destroy_pipeline(m_device, m_pipeline, nullptr);
            if (m_layout)
                m_destroy_layout(m_device, m_layout, nullptr);
        }
        m_owned = nullptr;
        m_pipeline = VK_NULL_HANDLE;
        m_layout = VK_NULL_HANDLE;
    }

private:
    nvrhi::ComputePipelineHandle m_owned;
    VkDevice m_device{};
    VkPipeline m_pipeline{};
    VkPipelineLayout m_layout{};
    uint32_t m_bytes{}, m_first_set{};
    PFN_vkCmdBindPipeline m_bind{};
    PFN_vkCmdBindDescriptorSets m_sets{};
    PFN_vkCmdPushConstants m_push{};
    PFN_vkCmdDispatch m_dispatch{};
    PFN_vkCmdDispatchIndirect m_dispatch_indirect{};
    PFN_vkDestroyPipeline m_destroy_pipeline{};
    PFN_vkDestroyPipelineLayout m_destroy_layout{};
};
} // namespace xray::render::vulkan
