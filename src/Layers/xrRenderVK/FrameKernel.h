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
        return pipeline_ != VK_NULL_HANDLE;
    }

    bool supportsIndirect() const
    {
        return dispatchIndirect_ != nullptr;
    }

    bool initialize(nvrhi::IDevice* rhi, VkDevice device, PFN_vkGetDeviceProcAddr get, VkPipelineCache cache, const FrameBindings& sets, uint32_t bytes,
        const uint32_t* code, size_t size, xr_string& error, VkDescriptorSetLayout prefix = {}, VkDescriptorSetLayout materials = {},
        VkDescriptorSetLayout projection = {})
    {
        destroy();
        device_ = device;
        bytes_ = bytes;
        firstSet_ = prefix ? 1u : 0u;
        bind_ = reinterpret_cast<PFN_vkCmdBindPipeline>(get(device, "vkCmdBindPipeline"));
        sets_ = reinterpret_cast<PFN_vkCmdBindDescriptorSets>(get(device, "vkCmdBindDescriptorSets"));
        push_ = reinterpret_cast<PFN_vkCmdPushConstants>(get(device, "vkCmdPushConstants"));
        dispatch_ = reinterpret_cast<PFN_vkCmdDispatch>(get(device, "vkCmdDispatch"));
        dispatchIndirect_ = reinterpret_cast<PFN_vkCmdDispatchIndirect>(get(device, "vkCmdDispatchIndirect"));
        if (!bind_ || !sets_ || (bytes && !push_) || !dispatch_)
        {
            error = "frame compute commands unavailable";
            return false;
        }
        if (rhi)
        {
            owned_ = rhi_commands::createKernel(*rhi, sets.ownedLayout(), code, size, prefix, materials, projection);
            if (owned_)
            {
                const auto pso = owned_->getNativeObject(nvrhi::ObjectTypes::VK_Pipeline);
                const auto layout = owned_->getNativeObject(nvrhi::ObjectTypes::VK_PipelineLayout);
                std::memcpy(&pipeline_, &pso.integer, sizeof(pipeline_));
                std::memcpy(&layout_, &layout.integer, sizeof(layout_));
                if (pipeline_ && layout_)
                    return true;
            }
            error = "NVRHI frame compute pipeline creation failed";
            destroy();
            return false;
        }

        const auto createLayout = reinterpret_cast<PFN_vkCreatePipelineLayout>(get(device, "vkCreatePipelineLayout"));
        const auto create = reinterpret_cast<PFN_vkCreateComputePipelines>(get(device, "vkCreateComputePipelines"));
        destroyLayout_ = reinterpret_cast<PFN_vkDestroyPipelineLayout>(get(device, "vkDestroyPipelineLayout"));
        destroyPipeline_ = reinterpret_cast<PFN_vkDestroyPipeline>(get(device, "vkDestroyPipeline"));
        const VkPushConstantRange range{ VK_SHADER_STAGE_COMPUTE_BIT, 0, bytes };
        VkPipelineLayoutCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        const VkDescriptorSetLayout layouts[]{ prefix, sets.nativeLayout(), materials, projection };
        info.setLayoutCount = firstSet_ + (projection ? 3u : materials ? 2u : 1u);
        info.pSetLayouts = prefix ? layouts : layouts + 1;
        info.pushConstantRangeCount = bytes ? 1u : 0u;
        info.pPushConstantRanges = &range;
        if (!createLayout || !destroyLayout_ || !create || !destroyPipeline_ || createLayout(device, &info, nullptr, &layout_) != VK_SUCCESS)
        {
            error = "frame compute pipeline layout creation failed";
            return false;
        }
        ShaderModule shader;
        const ShaderModuleDispatch modules{ reinterpret_cast<PFN_vkCreateShaderModule>(get(device, "vkCreateShaderModule")),
            reinterpret_cast<PFN_vkDestroyShaderModule>(get(device, "vkDestroyShaderModule")) };
        return shader.initialize(device, modules, code, size, error) &&
            create_compute_pipeline(device, cache, layout_, shader.handle(), "main", create, destroyPipeline_, pipeline_, error);
    }

    void record(VkCommandBuffer cmd, FrameBinding slot, const void* constants, uint32_t x, uint32_t y, bool bind = true, TableBinding materials = {},
        TableBinding projection = {}, VkBuffer indirect = {}, VkDeviceSize offset = 0) const
    {
        // Contiguous chunks of one dispatch share a pipeline and set.
        if (owned_ && rhi_commands::runKernel(cmd, owned_, slot.owner, constants, bytes_, x, y, bind, firstSet_, materials, projection, indirect, offset))
            return;
        if (bind)
        {
            rhi_commands::pipeline(bind_, cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_);
            const VkDescriptorSet tables[]{ slot.set, materials.set, projection.set };
            nvrhi::IBindingSet* owners[]{ slot.owner, materials.owner, projection.owner };
            rhi_commands::sets(sets_, cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout_, firstSet_,
                projection    ? 3u :
                    materials ? 2u :
                                1u,
                tables, 0, nullptr, owners);
        }
        if (constants)
            push_(cmd, layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, bytes_, constants);
        if (indirect)
            rhi_commands::dispatchIndirect(dispatchIndirect_, cmd, indirect, offset);
        else
            rhi_commands::dispatch(dispatch_, cmd, x, y, 1);
    }

    void destroy()
    {
        if (!owned_)
        {
            if (pipeline_)
                destroyPipeline_(device_, pipeline_, nullptr);
            if (layout_)
                destroyLayout_(device_, layout_, nullptr);
        }
        owned_ = nullptr;
        pipeline_ = VK_NULL_HANDLE;
        layout_ = VK_NULL_HANDLE;
    }

private:
    nvrhi::ComputePipelineHandle owned_;
    VkDevice device_{};
    VkPipeline pipeline_{};
    VkPipelineLayout layout_{};
    uint32_t bytes_{}, firstSet_{};
    PFN_vkCmdBindPipeline bind_{};
    PFN_vkCmdBindDescriptorSets sets_{};
    PFN_vkCmdPushConstants push_{};
    PFN_vkCmdDispatch dispatch_{};
    PFN_vkCmdDispatchIndirect dispatchIndirect_{};
    PFN_vkDestroyPipeline destroyPipeline_{};
    PFN_vkDestroyPipelineLayout destroyLayout_{};
};
} // namespace xray::render::vulkan
