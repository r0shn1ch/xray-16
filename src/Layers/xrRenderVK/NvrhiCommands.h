#pragma once
#include "xrCommon/xr_vector.h"
#include "xrCommon/xr_smart_pointers.h"
#include <memory>
#include <nvrhi/nvrhi.h>
#include <vulkan/vulkan.h>

namespace xray::render::vulkan
{
// Tables live with the level or frame slot until all consumers have retired.
struct TableBinding
{
    VkDescriptorSet set;
    nvrhi::IDescriptorTable* owner;

    TableBinding(VkDescriptorSet handle = {}, nvrhi::IDescriptorTable* table = nullptr) : set(handle), owner(table) {}

    explicit operator bool() const
    {
        return set != VK_NULL_HANDLE;
    }
};
} // namespace xray::render::vulkan

namespace xray::render::vulkan::rhi_commands
{
class Cache;
class Targets;
class DeferredPipelines;

// One descriptor update plan per streaming layout. The frame graph owns the
// input resources and only rewrites a binding set after its slot fence.
class StorageWriter
{
public:
    static constexpr size_t CAPACITY = 32;
    StorageWriter() = default;
    StorageWriter(const StorageWriter&) = delete;
    StorageWriter& operator=(const StorageWriter&) = delete;

    ~StorageWriter()
    {
        clear();
    }

    bool initialize(VkDevice, PFN_vkGetDeviceProcAddr, nvrhi::IBindingLayout*, const VkDescriptorSetLayoutCreateInfo&);
    void update(nvrhi::IBindingSet*, VkDescriptorSet, const VkDescriptorBufferInfo*, size_t, const VkDescriptorImageInfo*, size_t, VkBufferView) const;
    void clear();

    bool compiled() const
    {
        return m_plan != VK_NULL_HANDLE;
    }

private:
    VkDevice m_device{};
    VkDescriptorUpdateTemplate m_plan{};
    PFN_vkDestroyDescriptorUpdateTemplate m_destroy{};
    PFN_vkUpdateDescriptorSetWithTemplate m_apply{};
    PFN_vkUpdateDescriptorSets m_write{};
    xr_vector<VkWriteDescriptorSet> m_fallback;
};

struct Stats
{
    uint32_t direct{}, indirect{}, compute{}, graphicsStates{}, computeStates{};
    uint32_t dynamicSets{}, stateClears{}, kernels{}, reusedSets{};
    uint32_t passes{}, passEnds{}, subpassChanges{}, secondaryBuffers{}, ownedTargets{};
};

// One scope per recording thread. Capture of reusable opaque packets is
// independent of command list recording and can temporarily suspend it.
class Frame
{
public:
    explicit Frame(xr_shared_ptr<Cache>& storage, nvrhi::IDevice* device);
    ~Frame();
    Frame(const Frame&) = delete;
    Frame& operator=(const Frame&) = delete;
    void attach(VkCommandBuffer cmd, nvrhi::ICommandList* list);
    static nvrhi::IDevice* recordingDevice(VkCommandBuffer primary);
    bool attachSecondary(VkCommandBuffer cmd, nvrhi::CommandListHandle& list);
    Stats stats() const;

private:
    Cache* m_previous{};
    Cache* m_cache{};
};

Cache* suspend();
void resume(Cache* cache);
void invalidate(VkCommandBuffer cmd);
void beginPass(PFN_vkCmdBeginRenderPass, VkCommandBuffer, const VkRenderPassBeginInfo*, VkSubpassContents, uint32_t subpasses = 1,
    const Targets* owners = nullptr);
void nextSubpass(PFN_vkCmdNextSubpass, VkCommandBuffer, VkSubpassContents);
void executeSecondary(PFN_vkCmdExecuteCommands, VkCommandBuffer, uint32_t, const VkCommandBuffer*);
void endPass(PFN_vkCmdEndRenderPass, VkCommandBuffer);

bool drawScene(VkCommandBuffer cmd, nvrhi::IGraphicsPipeline* pipeline, const VkViewport& viewport, const VkRect2D& scissor, VkBuffer vertices,
    VkDeviceSize vertexOffset, VkBuffer indices, VkDeviceSize indexOffset, VkIndexType indexType, uint32_t count, const void* constants, uint32_t bytes,
    VkDescriptorSet texture, VkDescriptorSet scene, const DeferredPipelines* owner = nullptr);
void buildAcceleration(PFN_vkCmdBuildAccelerationStructuresKHR fallback, VkCommandBuffer, const VkAccelerationStructureBuildGeometryInfoKHR&,
    const VkAccelerationStructureBuildRangeInfoKHR*);
void readback(PFN_vkCmdCopyImageToBuffer fallback, VkCommandBuffer cmd, VkImage src, VkFormat format, VkBuffer dst, VkDeviceSize bytes,
    const VkBufferImageCopy& region);
void copyNoiseVolume(PFN_vkCmdCopyBufferToImage fallback, VkCommandBuffer cmd, VkBuffer src, VkImage dst, const VkBufferImageCopy& region);
void resetCounter(PFN_vkCmdFillBuffer fallback, VkCommandBuffer cmd, VkBuffer buffer, VkDeviceSize offset);
void rasterRegion(PFN_vkCmdSetViewport, PFN_vkCmdSetScissor, VkCommandBuffer, const VkViewport*, const VkRect2D*);
void constantRange(PFN_vkCmdPushConstants, VkCommandBuffer, VkPipelineLayout, VkShaderStageFlags, uint32_t offset, uint32_t size, const void* values);
void clearRegion(PFN_vkCmdClearAttachments, VkCommandBuffer, const VkClearAttachment&, const VkClearRect&);
void blit(PFN_vkCmdBlitImage, VkCommandBuffer, VkImage, VkImage, const VkImageBlit&, VkFilter);
void clearBuffer(PFN_vkCmdFillBuffer fallback, VkCommandBuffer cmd, VkBuffer buffer, VkDeviceSize bytes);
void copyBuffer(PFN_vkCmdCopyBuffer fallback, VkCommandBuffer cmd, VkBuffer src, VkBuffer dst, VkDeviceSize bytes, VkDeviceSize sourceOffset = 0,
    VkDeviceSize destinationOffset = 0);
void copyDepth(PFN_vkCmdCopyImage fallback, VkCommandBuffer cmd, VkImage src, VkImage dst, VkFormat format, VkExtent2D extent, VkSampleCountFlagBits samples);
void copyColor(PFN_vkCmdCopyImage fallback, VkCommandBuffer cmd, VkImage src, VkImage dst, VkFormat format, VkExtent2D extent, uint32_t destinationMips = 1);
bool copyUploadBuffer(nvrhi::IDevice& device, nvrhi::ICommandList& list, VkBuffer source, VkBuffer destination, nvrhi::IBuffer* target, VkDeviceSize bytes);
nvrhi::DescriptorTableHandle createTextureTable(nvrhi::IDevice& device, VkDescriptorSetLayout& layout, VkDescriptorSet& set, uint32_t images,
    uint32_t secondary, bool separate);
void writeTextureTable(nvrhi::IDescriptorTable& table, const VkWriteDescriptorSet* writes, uint32_t count);
nvrhi::BindingLayoutHandle importLayout(nvrhi::IDevice& device, VkDescriptorSetLayout layout, uint32_t pushBytes,
    nvrhi::ShaderType visibility = nvrhi::ShaderType::Vertex | nvrhi::ShaderType::Pixel);
// Allocate synchronized graphics or compute slots from a single NVRHI Vulkan pool.
nvrhi::BindingLayoutHandle createFrameBindings(nvrhi::IDevice&, const VkDescriptorSetLayoutCreateInfo&, uint32_t pushBytes, xr_vector<VkDescriptorSet>& slots,
    xr_vector<nvrhi::BindingSetHandle>& handles);
nvrhi::ComputePipelineHandle createKernel(nvrhi::IDevice& device, nvrhi::IBindingLayout* bindings, const uint32_t* code, size_t size,
    VkDescriptorSetLayout prefix, VkDescriptorSetLayout extra, VkDescriptorSetLayout projection = {});
bool runKernel(VkCommandBuffer cmd, nvrhi::IComputePipeline* pipeline, nvrhi::IBindingSet* set, const void* constants, uint32_t bytes, uint32_t x, uint32_t y,
    bool bind, uint32_t firstSet, TableBinding extra = {}, TableBinding projection = {}, VkBuffer indirect = {}, VkDeviceSize offset = 0);
nvrhi::GraphicsPipelineHandle createSubpass(nvrhi::IDevice& device, VkRenderPass pass, const nvrhi::GraphicsPipelineDesc& desc, VkFormat color, VkFormat depth,
    uint32_t samples);
void pipeline(PFN_vkCmdBindPipeline fallback, VkCommandBuffer cmd, VkPipelineBindPoint point, VkPipeline pipeline, const DeferredPipelines* owner = nullptr);
void sets(PFN_vkCmdBindDescriptorSets fallback, VkCommandBuffer cmd, VkPipelineBindPoint point, VkPipelineLayout layout, uint32_t first, uint32_t count,
    const VkDescriptorSet* sets, uint32_t dynamics, const uint32_t* offsets, nvrhi::IBindingSet* const* owners = nullptr);
void vertices(PFN_vkCmdBindVertexBuffers fallback, VkCommandBuffer cmd, uint32_t first, uint32_t count, const VkBuffer* buffers, const VkDeviceSize* offsets);
void indices(PFN_vkCmdBindIndexBuffer fallback, VkCommandBuffer cmd, VkBuffer buffer, VkDeviceSize offset, VkIndexType type);
void draw(PFN_vkCmdDraw fallback, VkCommandBuffer cmd, uint32_t count, uint32_t instances, uint32_t first, uint32_t base);
void indexed(PFN_vkCmdDrawIndexed fallback, VkCommandBuffer cmd, uint32_t count, uint32_t instances, uint32_t first, int32_t vertex, uint32_t base);
void indirect(PFN_vkCmdDrawIndirect fallback, VkCommandBuffer cmd, VkBuffer buffer, VkDeviceSize offset, uint32_t count, uint32_t stride);
void indexedIndirect(PFN_vkCmdDrawIndexedIndirect fallback, VkCommandBuffer cmd, VkBuffer buffer, VkDeviceSize offset, uint32_t count, uint32_t stride);
void indexedCount(PFN_vkCmdDrawIndexedIndirectCount fallback, VkCommandBuffer cmd, VkBuffer buffer, VkDeviceSize offset, VkBuffer counter,
    VkDeviceSize counterOffset, uint32_t count, uint32_t stride);
void dispatch(PFN_vkCmdDispatch fallback, VkCommandBuffer cmd, uint32_t x, uint32_t y, uint32_t z);
void dispatchIndirect(PFN_vkCmdDispatchIndirect fallback, VkCommandBuffer cmd, VkBuffer buffer, VkDeviceSize offset);
} // namespace xray::render::vulkan::rhi_commands
