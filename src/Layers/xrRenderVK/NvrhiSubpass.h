#pragma once
#include <nvrhi/vulkan.h>
#include "CommandBarriers.h"

namespace nvrhi::ObjectTypes
{
// NVRHI reserves layer 02 for user-defined backends. These objects belong to our subpass implementation.
constexpr ObjectType XRay_VK_RenderPass = 0x00030201;
constexpr ObjectType XRay_VK_Framebuffer = 0x00030202;
}

namespace nvrhi::vulkan
{
// Parameters required by Vulkan render passes that have no equivalent in
// NVRHI's dynamic rendering interface. Only valid during pipeline creation.
struct SubpassInfo
{
    VkRenderPass pass{};
    uint32_t index{};
    float depthBias{};
    VkPipelineCache cache{};
    const VkPipelineLayoutCreateInfo* splitConstants{};
};

// Draw uniform pages use one dynamic offset per set. The resource pages
// remain owned by the frame until its submission fence signals.
struct SubpassBindings
{
    // The frame graph owns the native allocations. A single reference
    // keeps every imported buffer wrapper alive until this list retires.
    IResource* bufferTable{};
    bool retained{};

    // Only valid within a single command list. Every cached pointer is
    // owned by that list's referencedResources until its submission retires.
    struct PipelineEntry
    {
        VkPipeline key{};
        IGraphicsPipeline* pipeline{};
    };

    static constexpr unsigned CACHE_BITS = 5;
    PipelineEntry pipelines[1u << CACHE_BITS]{};

    PipelineEntry& entry(VkPipeline pipeline)
    {
        const auto key = uint64_t(pipeline);
        return pipelines[(key * 0x9e3779b97f4a7c15ull) >> (64 - CACHE_BITS)];
    }

    // Only sets retained by this command list may be cached. Their Vulkan
    // handles cannot be recycled until the corresponding list is retired.
    struct SetEntry
    {
        VkDescriptorSet key{};
        IBindingSet* binding{};
    };

    SetEntry sets[1u << CACHE_BITS]{};

    SetEntry& setEntry(VkDescriptorSet set)
    {
        const auto key = uint64_t(set);
        return sets[(key * 0x9e3779b97f4a7c15ull) >> (64 - CACHE_BITS)];
    }

    uint32_t dynamicMask{};
    uint32_t offsets[c_MaxBindingLayouts]{};
};

// Bulk DDS and persistent UI uploads keep images in GENERAL. Cached host
// allocations may be external to NVRHI and remain owned by the upload slot.
enum class TextureUploadMode
{
    Initialize,
    ReplaceBase
};
void uploadGeneralTexture(ICommandList&, ITexture&, IBuffer* staging, VkBuffer external, uint32_t count, const VkBufferImageCopy*, TextureUploadMode,
    bool fenceAfterCopy);

void buildExternalAccelerationStructure(ICommandList&, const VkAccelerationStructureBuildGeometryInfoKHR&, const VkAccelerationStructureBuildRangeInfoKHR*);
void copyDepthAspect(ICommandList&, VkImage source, VkImage destination, const VkImageCopy&);
void copyReadback(ICommandList&, ITexture&, IBuffer&, const VkBufferImageCopy&);
void copyVolume(ICommandList&, IBuffer&, ITexture&, const VkBufferImageCopy&);
void setRasterRegion(ICommandList&, const VkViewport*, const VkRect2D*);
void setConstantRange(ICommandList&, VkPipelineLayout, VkShaderStageFlags, uint32_t, uint32_t, const void*);
void clearRegion(ICommandList&, const VkClearAttachment&, const VkClearRect&);
void blitRegion(ICommandList&, VkImage, VkImage, const VkImageBlit&, VkFilter);
void commitGraphBarriers(ICommandList&, const GraphBarriers&);
void beginSubpasses(ICommandList&, const VkRenderPassBeginInfo&, VkSubpassContents, uint32_t count, IFramebuffer*, IResource*);
bool nextSubpass(ICommandList&, VkSubpassContents);
bool executeSecondary(ICommandList&, uint32_t count, const VkCommandBuffer*);
bool endSubpasses(ICommandList&);
void openSecondary(ICommandList&, VkCommandBuffer);
void setSubpassState(ICommandList&, const GraphicsState&, SubpassBindings&);

GraphicsPipelineHandle createSubpassPipeline(nvrhi::IDevice&, const SubpassInfo&, const GraphicsPipelineDesc&, const FramebufferInfo&);
} // namespace nvrhi::vulkan
