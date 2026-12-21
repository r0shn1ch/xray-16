#pragma once
#include "FrameBindings.h"

#include "GBufferReads.h"
#include "NvrhiCommands.h"
#include "ScenePass.h"
#include "SunShadowTargets.h"
#include <vulkan/vulkan.h>
#include <array>

namespace xray::render::vulkan
{
// The geometry subpass writes attachments 0..3. Lighting reads them in
// that order, retaining the sampled shader's binding numbers, and writes 4.
struct GBufferInput
{
    static constexpr uint32_t bindings[4]{ 0, 1, 5, 2 };
    VkFormat output = VK_FORMAT_UNDEFINED;
    VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
    GBufferReads reads{};
    bool diagnostics{};

    static GBufferInput describe(VkFormat format, VkSampleCountFlagBits samples, uint32_t consumers, const SunShadowUniform& shadow, const float* sun)
    {
        if (shadow.options[3] > 0.f)
            consumers |= GBufferReads::AmbientOcclusion;
        if (shadow.hemi_color[3] > 0.f)
            consumers |= GBufferReads::IndirectUpsample;
        if (shadow.ambient_color[3] > .5f)
            consumers |= GBufferReads::RayVisibility;
        if (!sun || !(sun[0] <= .0001f && sun[1] <= .0001f && sun[2] <= .0001f))
            consumers |= GBufferReads::SunReceiver;
        return { format, samples, GBufferReads::for_consumers(consumers), shadow.options[1] > .5f };
    }

    bool compatible() const
    {
        return output != VK_FORMAT_UNDEFINED && samples == VK_SAMPLE_COUNT_1_BIT && !diagnostics && reads.pixel_local() && reads.current == GBufferReads::All;
    }

    VkAttachmentStoreOp store(uint32_t index) const
    {
        // Only a completed local combine can retire geometry data. The lit
        // output and every attachment observed outside the pass must survive.
        if (!compatible() || index >= 4 || (reads.later & (1u << index)))
            return VK_ATTACHMENT_STORE_OP_STORE;
        return VK_ATTACHMENT_STORE_OP_DONT_CARE;
    }

    static constexpr VkImageLayout layout(uint32_t index)
    {
        return index == 3 ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }

    static constexpr std::array<VkDescriptorSetLayoutBinding, 6> descriptors()
    {
        std::array<VkDescriptorSetLayoutBinding, 6> result{};
        for (uint32_t i = 0; i < 4; ++i)
            result[i] = { bindings[i], VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr };
        result[4] = { 4, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr };
        result[5] = { 10, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr };
        return result;
    }

    static bool record(const ScenePassDispatch& vk, PFN_vkCmdNextSubpass next, VkCommandBuffer command, VkExtent2D extent, VkPipeline pipeline,
        VkPipelineLayout layout, FrameBinding inputs, VkDescriptorSet weather, const void* constants, uint32_t bytes)
    {
        if (!next ||
            !command ||
            !extent.width ||
            !extent.height ||
            !pipeline ||
            !layout ||
            !inputs.set ||
            !constants ||
            !bytes ||
            !vk.cmd_bind_pipeline ||
            !vk.cmd_set_viewport ||
            !vk.cmd_set_scissor ||
            !vk.cmd_bind_descriptor_sets ||
            !vk.cmd_push_constants ||
            !vk.cmd_draw)
            return false;
        rhi_commands::nextSubpass(next, command, VK_SUBPASS_CONTENTS_INLINE);
        const VkViewport viewport{ 0, 0, float(extent.width), float(extent.height), 0, 1 };
        const VkRect2D rect{
            { 0, 0 },
            extent
        };
        rhi_commands::rasterRegion(vk.cmd_set_viewport, vk.cmd_set_scissor, command, &viewport, &rect);
        rhi_commands::pipeline(vk.cmd_bind_pipeline, command, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline, vk.deferred_pipelines.get());
        const VkDescriptorSet sets[]{ inputs.set, weather };
        nvrhi::IBindingSet* owners[]{ inputs.owner, nullptr };
        rhi_commands::sets(vk.cmd_bind_descriptor_sets, command, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, weather ? 2 : 1, sets, 0, nullptr, owners);
        rhi_commands::constantRange(vk.cmd_push_constants, command, layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, bytes, constants);
        rhi_commands::draw(vk.cmd_draw, command, 3, 1, 0, 0);
        return true;
    }

    static void update(VkDevice device, PFN_vkUpdateDescriptorSets write, VkDescriptorSet set, const VkImageView* views,
        const VkDescriptorBufferInfo& constants, const VkDescriptorImageInfo& rain)
    {
        const auto entries = descriptors();
        VkDescriptorImageInfo images[4]{};
        VkWriteDescriptorSet writes[6]{};
        for (uint32_t i = 0; i < entries.size(); ++i)
        {
            auto& w = writes[i];
            w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w.dstSet = set;
            w.dstBinding = entries[i].binding;
            w.descriptorType = entries[i].descriptorType;
            w.descriptorCount = 1;
            if (i < 4)
            {
                images[i] = { VK_NULL_HANDLE, views[i], layout(i) };
                w.pImageInfo = &images[i];
            }
            else if (i == 4)
                w.pBufferInfo = &constants;
            else
                w.pImageInfo = &rain;
        }
        write(device, 6, writes, 0, nullptr);
    }
};
} // namespace xray::render::vulkan
