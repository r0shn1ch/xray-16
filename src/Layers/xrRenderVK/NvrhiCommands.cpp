#include "NvrhiCommands.h"
#include "CommandBarriers.h"
#include "NvrhiTargets.h"
#include "NvrhiDeferred.h"
#include "xrCommon/xr_vector.h"
#include "xrCommon/xr_unordered_map.h"
#include "xrCommon/xr_deque.h"
#include "xrCommon/xr_allocator.h"
#include "xrCommon/xr_smart_pointers.h"
#include <cstring>

#if defined(XRAY_HAS_NVRHI_VULKAN)
#    include <deque>
#    include <unordered_map>
#    include <utility>
#    include <vector>
#    include "NvrhiImports.h"
#endif

namespace xray::render::vulkan::rhi_commands
{
#if defined(XRAY_HAS_NVRHI_VULKAN)
template <typename Base>
struct Pipeline final : Lifetime,
                        Base
{
    Pipeline(const xr_shared_ptr<Imports>& imports, VkPipeline p, VkPipelineLayout layout) : Lifetime{ imports }, Base(imports->context)
    {
        this->pipeline = p;
        this->pipelineLayout = layout;
    }

    ~Pipeline() override
    {
        this->pipeline = nullptr;
        this->pipelineLayout = nullptr;
    }
};

struct Set final : Lifetime,
                   nv::BindingSet
{
    Set(const xr_shared_ptr<Imports>& imports, VkDescriptorSet value) : Lifetime{ imports }, nv::BindingSet(imports->context)
    {
        descriptorSet = value;
        desc.trackLiveness = false;
    }
};

// The external buffers may be slices of shared pools created without
// SHADER_DEVICE_ADDRESS. Never query their addresses during import.
struct Buffer final : Lifetime,
                      nv::Buffer
{
    Buffer(const xr_shared_ptr<Imports>& imports, VkBuffer handle) : Lifetime{ imports }, nv::Buffer(imports->context, imports->allocator)
    {
        managed = false;
        buffer = handle;
    }
};

struct List
{
    VkCommandBuffer cmd{};
    nvrhi::ICommandList* commands{};
    VkPipeline graphics{}, compute{};
    VkPipeline appliedGraphics{};
    const DeferredPipelines* graphicsOwner{};
    VkPipelineLayout appliedLayout{};
    VkPipelineLayout graphicsLayout{}, computeLayout{};
    nv::SubpassBindings bindings;
    nvrhi::GraphicsState draw;
    nvrhi::ComputeState dispatch;
    bool graphicsDirty{};
    // A graphics bind can disturb other slots when layouts are incompatible.
    // Reuse only within an uninterrupted sequence of identical layouts.
    VkPipelineLayout boundLayout{};
    VkDescriptorSet boundSets[nvrhi::c_MaxBindingLayouts]{};
    uint32_t boundDynamic{};
    uint32_t boundOffsets[nvrhi::c_MaxBindingLayouts]{};

    bool reuseSets(VkPipelineLayout layout, uint32_t first, uint32_t count, const VkDescriptorSet* sets, const uint32_t* offset)
    {
        if (boundLayout != layout)
        {
            boundLayout = layout;
            std::memset(boundSets, 0, sizeof(boundSets));
            boundDynamic = 0;
        }
        const uint32_t mask = ((1u << count) - 1u) << first;
        bool same = (boundDynamic & mask) == (offset ? mask : 0u);
        if (offset)
        {
            same &= boundOffsets[first] == *offset;
            boundOffsets[first] = *offset;
            boundDynamic |= mask;
        }
        else
            boundDynamic &= ~mask;
        for (uint32_t i = 0; i < count; ++i)
        {
            same &= boundSets[first + i] == sets[i];
            boundSets[first + i] = sets[i];
        }
        return same;
    }
};

class Cache
{
public:
    explicit Cache(nvrhi::IDevice& owner) : device(&owner), imports(std::allocate_shared<Imports>(xr_allocator<Imports>{}, owner)) {}

    nvrhi::IDevice* device;

    xr_shared_ptr<Imports> imports;
    xr_unordered_map<VkPipeline, nvrhi::GraphicsPipelineHandle> graphics;
    xr_unordered_map<VkPipeline, nvrhi::ComputePipelineHandle> compute;

    // Thousands of vertex/index buffers may be visited in a frame. Keep
    // imports adjacent and grow with the working set, avoiding a node lookup
    // after each collision. Entries are never individually removed.
    template <class Key, class Handle>
    class ImportTable
    {
        struct Entry
        {
            Key key{};
            Handle value;
        };

        xr_vector<Entry> m_entries;
        unsigned m_bits{};
        size_t m_used{};

        Entry& find(Key key)
        {
            // Vulkan handles may be aligned pointers or integer IDs.
            uint64_t word = 0;
            static_assert(sizeof(key) <= sizeof(word));
            std::memcpy(&word, &key, sizeof(key));
            size_t index = size_t((word * 0x9e3779b97f4a7c15ull) >> (64 - m_bits));
            while (m_entries[index].key && m_entries[index].key != key)
                index = (index + 1) & (m_entries.size() - 1);
            return m_entries[index];
        }

        void grow()
        {
            m_bits = m_bits ? m_bits + 1 : 8;
            xr_vector<Entry> old(size_t{ 1 } << m_bits);
            m_entries.swap(old);
            for (auto& entry : old)
                if (entry.key)
                    find(entry.key) = std::move(entry);
        }

    public:
        size_t size() const
        {
            return m_used;
        }

        void clear()
        {
            m_entries.clear();
            m_bits = 0;
            m_used = 0;
        }

        Handle& operator[](Key key)
        {
            if (m_used * 2 >= m_entries.size())
                grow();
            auto& entry = find(key);
            if (!entry.key)
            {
                entry.key = key;
                ++m_used;
            }
            return entry.value;
        }
    };

    struct BufferTable final : nvrhi::RefCounter<nvrhi::IResource>
    {
        ImportTable<VkBuffer, nvrhi::BufferHandle> handles;
    };

    using BufferTableHandle = nvrhi::RefCountPtr<BufferTable>;
    BufferTableHandle buffers = BufferTableHandle::Create(new BufferTable);
    ImportTable<VkDescriptorSet, nvrhi::BindingSetHandle> descriptorSets;
    xr_unordered_map<VkBuffer, nvrhi::BufferHandle> transferBuffers;
    xr_unordered_map<VkImage, nvrhi::TextureHandle> transfers;

    nvrhi::ITexture* transfer(VkImage image, VkFormat format, VkExtent2D extent, uint32_t mips, uint32_t samples = 1, uint32_t volumeDepth = 0)
    {
        const auto dimension = volumeDepth ? nvrhi::TextureDimension::Texture3D :
            samples > 1                    ? nvrhi::TextureDimension::Texture2DMS :
                                             nvrhi::TextureDimension::Texture2D;
        const uint32_t depth = volumeDepth ? volumeDepth : 1;
        auto& handle = transfers[image];
        if (handle)
        {
            const auto& desc = handle->getDesc();
            if (desc.width == extent.width &&
                desc.height == extent.height &&
                desc.depth == depth &&
                desc.dimension == dimension &&
                desc.mipLevels == mips &&
                desc.sampleCount == samples &&
                nv::convertFormat(desc.format) == format)
                return handle.Get();
        }
        nvrhi::TextureDesc desc;
        desc.width = extent.width;
        desc.height = extent.height;
        desc.mipLevels = mips;
        desc.sampleCount = samples;
        desc.dimension = dimension;
        desc.depth = depth;
        desc.format = attachmentFormat(format);
        if (desc.format == nvrhi::Format::UNKNOWN)
            return nullptr;
        // Transfer-only import. The frame graph owns the allocation and barriers.
        handle = device->createHandleForNativeTexture(nvrhi::ObjectTypes::VK_Image, nvrhi::Object(uint64_t(image)), desc);
        return handle.Get();
    }

    xr_deque<List> lists;
    List* current{};
    Stats counters{};

    void begin()
    {
        current = nullptr;
        lists.clear();
        counters = {};
        // Bound memory use across level changes. Imports contain no
        // mutable information about the underlying image or allocation.
        if (descriptorSets.size() > 16384)
        {
            descriptorSets.clear();
        }
        // A submitted list may still own the old table. Never clear it
        // in place, even if a new level has replaced all native handles.
        if (buffers->handles.size() > 16384)
            buffers = BufferTableHandle::Create(new BufferTable);
        if (transferBuffers.size() > 512)
            transferBuffers.clear();
        if (graphics.size() > 4096)
            graphics.clear();
        if (compute.size() > 512)
            compute.clear();
    }

    nvrhi::IBuffer* buffer(VkBuffer handle, VkDeviceSize bytes = 0)
    {
        if (!handle)
            return nullptr;
        auto& b = bytes ? transferBuffers[handle] : buffers->handles[handle];
        // An allocator may recycle a handle with a different extent. Never
        // change the descriptor of a view still referenced by a submitted list.
        if (!b || (bytes && b->getDesc().byteSize != bytes))
        {
            auto* view = new Buffer(imports, handle);
            view->desc.byteSize = bytes;
            b = nvrhi::BufferHandle::Create(view);
        }
        return b;
    }

    nvrhi::IBindingSet* binding(VkDescriptorSet handle)
    {
        if (!handle)
            return nullptr;
        auto& set = descriptorSets[handle];
        if (!set)
            set = nvrhi::BindingSetHandle::Create(new Set(imports, handle));
        return set;
    }

    List* find(VkCommandBuffer cmd)
    {
        if (current && current->cmd == cmd)
            return current;
        for (auto& list : lists)
            if (list.cmd == cmd)
                return current = &list;
        return nullptr;
    }

    void applyGraphics(List& list, VkBuffer indirect = {}, VkBuffer count = {})
    {
        auto& state = list.draw;
        // A direct draw ignores indirect arguments. Retain the last buffer
        // until another state change or a draw from a different buffer.
        if (!list.graphicsDirty && (!indirect || (state.indirectParams == buffer(indirect) && state.indirectCountBuffer == buffer(count))))
            return;
        if (list.graphics != list.appliedGraphics || (list.graphicsLayout && list.graphicsLayout != list.appliedLayout))
        {
            list.appliedGraphics = list.graphics;
            list.appliedLayout = list.graphicsLayout;
            state.pipeline = nullptr;
            if (list.graphicsOwner)
            {
                const auto& retained = list.bindings.entry(list.graphics);
                state.pipeline = retained.key == list.graphics ? retained.pipeline : findDeferred(*list.graphicsOwner, list.graphics);
            }
            if (!state.pipeline)
            {
                auto& pipeline = graphics[list.graphics];
                if (!pipeline ||
                    (list.graphicsLayout && static_cast<nv::GraphicsPipeline*>(pipeline.Get())->pipelineLayout != vk::PipelineLayout(list.graphicsLayout)))
                    pipeline = nvrhi::GraphicsPipelineHandle::Create(new Pipeline<nv::GraphicsPipeline>(imports, list.graphics, list.graphicsLayout));
                state.pipeline = pipeline;
            }
        }
        state.indirectParams = buffer(indirect);
        state.indirectCountBuffer = buffer(count);
        // The graph began a compatible Vulkan render pass. A null
        // framebuffer leaves its subpass and attachment lifetime intact.
        list.bindings.bufferTable = buffers.Get();
        nv::setSubpassState(*list.commands, state, list.bindings);
        list.bindings.dynamicMask = 0;
        list.graphicsDirty = false;
        state.bindings.resize(0);
        ++counters.graphicsStates;
    }

    void applyCompute(List& list, VkBuffer indirect = {})
    {
        auto& state = list.dispatch;
        auto& pipeline = compute[list.compute];
        if (!pipeline || (list.computeLayout && static_cast<nv::ComputePipeline*>(pipeline.Get())->pipelineLayout != vk::PipelineLayout(list.computeLayout)))
            pipeline = nvrhi::ComputePipelineHandle::Create(new Pipeline<nv::ComputePipeline>(imports, list.compute, list.computeLayout));
        state.pipeline = pipeline;
        state.indirectParams = buffer(indirect);
        list.commands->setComputeState(state);
        list.graphicsDirty = true;
        state.bindings.resize(0);
        ++counters.computeStates;
    }
};

static thread_local Cache* s_active;

Cache* suspend()
{
    return std::exchange(s_active, nullptr);
}

void resume(Cache* cache)
{
    s_active = cache;
}

Frame::Frame(xr_shared_ptr<Cache>& storage, nvrhi::IDevice* device) : m_previous(s_active)
{
    if (device && !storage)
        storage = std::allocate_shared<Cache>(xr_allocator<Cache>{}, *device);
    m_cache = device ? storage.get() : nullptr;
    if (m_cache)
        m_cache->begin();
    s_active = m_cache;
}

Frame::~Frame()
{
    s_active = m_previous;
}

Stats Frame::stats() const
{
    return m_cache ? m_cache->counters : Stats{};
}

void Frame::attach(VkCommandBuffer cmd, nvrhi::ICommandList* list)
{
    if (!m_cache || !cmd || !list)
        return;
    auto* entry = m_cache->find(cmd);
    if (!entry)
        entry = &m_cache->lists.emplace_back();
    *entry = List{};
    entry->cmd = cmd;
    entry->commands = list;
    // The existing graph tracks transitions across async queues and
    // subpasses, including resources shared with FSR.
    list->setEnableAutomaticBarriers(false);
}

static inline List* get(VkCommandBuffer cmd)
{
    return s_active ? s_active->find(cmd) : nullptr;
}

nvrhi::IDevice* Frame::recordingDevice(VkCommandBuffer primary)
{
    return get(primary) ? s_active->device : nullptr;
}

bool Frame::attachSecondary(VkCommandBuffer cmd, nvrhi::CommandListHandle& list)
{
    if (!m_cache || !cmd || list)
        return false;
    list = m_cache->device->createCommandList();
    if (!list)
        return false;
    nv::openSecondary(*list, cmd);
    attach(cmd, list.Get());
    return true;
}

void invalidate(VkCommandBuffer cmd)
{
    if (auto* list = get(cmd))
    {
        auto* commands = list->commands;
        commands->clearState();
        ++s_active->counters.stateClears;
        *list = List{};
        list->commands = commands;
        list->cmd = cmd;
    }
}
#else
Cache* suspend()
{
    return nullptr;
}

void resume(Cache*) {}

Frame::Frame(xr_shared_ptr<Cache>&, nvrhi::IDevice*) {}

Frame::~Frame() = default;

void Frame::attach(VkCommandBuffer, nvrhi::ICommandList*) {}

Stats Frame::stats() const
{
    return {};
}

nvrhi::IDevice* Frame::recordingDevice(VkCommandBuffer)
{
    return nullptr;
}

bool Frame::attachSecondary(VkCommandBuffer, nvrhi::CommandListHandle&)
{
    return false;
}

void invalidate(VkCommandBuffer) {}
#endif

void beginPass(PFN_vkCmdBeginRenderPass fallback, VkCommandBuffer cmd, const VkRenderPassBeginInfo* info, VkSubpassContents contents, uint32_t subpasses,
    const Targets* owners)
{
#if defined(XRAY_HAS_NVRHI_VULKAN)
    if (auto* list = get(cmd))
    {
        auto* target = owners ? owners->framebuffer(info->framebuffer) : nullptr;
        auto* pass = owners ? owners->pass(info->renderPass) : nullptr;
        nv::beginSubpasses(*list->commands, *info, contents, subpasses, target, pass);
        if (target && pass)
            ++s_active->counters.ownedTargets;
        ++s_active->counters.passes;
        return;
    }
#endif
    fallback(cmd, info, contents);
}

void nextSubpass(PFN_vkCmdNextSubpass fallback, VkCommandBuffer cmd, VkSubpassContents contents)
{
#if defined(XRAY_HAS_NVRHI_VULKAN)
    if (auto* list = get(cmd); list && nv::nextSubpass(*list->commands, contents))
    {
        ++s_active->counters.subpassChanges;
        return;
    }
#endif
    fallback(cmd, contents);
}

void executeSecondary(PFN_vkCmdExecuteCommands fallback, VkCommandBuffer cmd, uint32_t count, const VkCommandBuffer* commands)
{
    // Executing secondaries invalidates graphics state on the primary.
    invalidate(cmd);
#if defined(XRAY_HAS_NVRHI_VULKAN)
    if (auto* list = get(cmd); list && nv::executeSecondary(*list->commands, count, commands))
    {
        s_active->counters.secondaryBuffers += count;
        return;
    }
#endif
    fallback(cmd, count, commands);
}

void endPass(PFN_vkCmdEndRenderPass fallback, VkCommandBuffer cmd)
{
#if defined(XRAY_HAS_NVRHI_VULKAN)
    if (auto* list = get(cmd); list && nv::endSubpasses(*list->commands))
    {
        ++s_active->counters.passEnds;
        return;
    }
#endif
    fallback(cmd);
}

#if defined(XRAY_HAS_NVRHI_VULKAN)
struct TextureTable final : Lifetime,
                            nv::DescriptorTable
{
    explicit TextureTable(const xr_shared_ptr<Imports>& owner) : Lifetime{ owner }, nv::DescriptorTable(owner->context) {}
};
#endif

bool submitBarriers(VkCommandBuffer command, const nvrhi::vulkan::GraphBarriers& batch)
{
#if defined(XRAY_HAS_NVRHI_VULKAN)
    if (auto* list = get(command))
    {
        nvrhi::vulkan::commitGraphBarriers(*list->commands, batch);
        return true;
    }
#endif
    return false;
}

void buildAcceleration(PFN_vkCmdBuildAccelerationStructuresKHR fallback, VkCommandBuffer cmd, const VkAccelerationStructureBuildGeometryInfoKHR& build,
    const VkAccelerationStructureBuildRangeInfoKHR* ranges)
{
#if defined(XRAY_HAS_NVRHI_VULKAN)
    if (auto* list = get(cmd))
    {
        nvrhi::vulkan::buildExternalAccelerationStructure(*list->commands, build, ranges);
        return;
    }
#endif
    fallback(cmd, 1, &build, &ranges);
}

void readback(PFN_vkCmdCopyImageToBuffer fallback, VkCommandBuffer cmd, VkImage src, VkFormat format, VkBuffer dst, VkDeviceSize bytes,
    const VkBufferImageCopy& region)
{
#if defined(XRAY_HAS_NVRHI_VULKAN)
    if (auto* list = get(cmd))
    {
        const VkExtent2D extent{ region.imageExtent.width, region.imageExtent.height };
        if (auto* image = s_active->transfer(src, format, extent, 1))
            return nvrhi::vulkan::copyReadback(*list->commands, *image, *s_active->buffer(dst, bytes), region);
    }
#endif
    fallback(cmd, src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst, 1, &region);
}

void copyNoiseVolume(PFN_vkCmdCopyBufferToImage fallback, VkCommandBuffer cmd, VkBuffer src, VkImage dst, const VkBufferImageCopy& region)
{
#if defined(XRAY_HAS_NVRHI_VULKAN)
    if (auto* list = get(cmd))
    {
        const auto extent = region.imageExtent;
        auto* volume = s_active->transfer(dst, VK_FORMAT_R8G8B8A8_UNORM, { extent.width, extent.height }, 1, 1, extent.depth);
        if (volume)
        {
            auto* buffer = s_active->buffer(src, VkDeviceSize(extent.width) * extent.height * extent.depth * 4);
            nvrhi::vulkan::copyVolume(*list->commands, *buffer, *volume, region);
            return;
        }
    }
#endif
    fallback(cmd, src, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
}

void resetCounter(PFN_vkCmdFillBuffer fallback, VkCommandBuffer cmd, VkBuffer buffer, VkDeviceSize offset)
{
#if defined(XRAY_HAS_NVRHI_VULKAN)
    if (auto* list = get(cmd))
    {
        const uint32_t zero = 0;
        list->commands->writeBuffer(s_active->buffer(buffer, offset + sizeof(zero)), &zero, sizeof(zero), offset);
        return;
    }
#endif
    fallback(cmd, buffer, offset, sizeof(uint32_t), 0);
}

void rasterRegion(PFN_vkCmdSetViewport setViewport, PFN_vkCmdSetScissor setScissor, VkCommandBuffer cmd, const VkViewport* viewport, const VkRect2D* scissor)
{
#if defined(XRAY_HAS_NVRHI_VULKAN)
    if (auto* list = get(cmd))
        return nvrhi::vulkan::setRasterRegion(*list->commands, viewport, scissor);
#endif
    if (viewport)
        setViewport(cmd, 0, 1, viewport);
    if (scissor)
        setScissor(cmd, 0, 1, scissor);
}

void constantRange(PFN_vkCmdPushConstants fallback, VkCommandBuffer cmd, VkPipelineLayout layout, VkShaderStageFlags stages, uint32_t offset, uint32_t size,
    const void* values)
{
#if defined(XRAY_HAS_NVRHI_VULKAN)
    if (auto* list = get(cmd))
        return nvrhi::vulkan::setConstantRange(*list->commands, layout, stages, offset, size, values);
#endif
    fallback(cmd, layout, stages, offset, size, values);
}

void clearRegion(PFN_vkCmdClearAttachments fallback, VkCommandBuffer cmd, const VkClearAttachment& attachment, const VkClearRect& rect)
{
#if defined(XRAY_HAS_NVRHI_VULKAN)
    if (auto* list = get(cmd))
        return nvrhi::vulkan::clearRegion(*list->commands, attachment, rect);
#endif
    fallback(cmd, 1, &attachment, 1, &rect);
}

void blit(PFN_vkCmdBlitImage fallback, VkCommandBuffer cmd, VkImage src, VkImage dst, const VkImageBlit& region, VkFilter filter)
{
#if defined(XRAY_HAS_NVRHI_VULKAN)
    if (auto* list = get(cmd))
        return nvrhi::vulkan::blitRegion(*list->commands, src, dst, region, filter);
#endif
    fallback(cmd, src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region, filter);
}

void clearBuffer(PFN_vkCmdFillBuffer fallback, VkCommandBuffer cmd, VkBuffer buffer, VkDeviceSize bytes)
{
#if defined(XRAY_HAS_NVRHI_VULKAN)
    if (auto* list = get(cmd))
    {
        list->commands->clearBufferUInt(s_active->buffer(buffer, bytes), 0);
        return;
    }
#endif
    fallback(cmd, buffer, 0, bytes, 0);
}

void copyBuffer(PFN_vkCmdCopyBuffer fallback, VkCommandBuffer cmd, VkBuffer src, VkBuffer dst, VkDeviceSize bytes, VkDeviceSize sourceOffset,
    VkDeviceSize destinationOffset)
{
#if defined(XRAY_HAS_NVRHI_VULKAN)
    if (auto* list = get(cmd))
    {
        auto* source = s_active->buffer(src, sourceOffset + bytes);
        auto* destination = s_active->buffer(dst, destinationOffset + bytes);
        list->commands->copyBuffer(destination, destinationOffset, source, sourceOffset, bytes);
        return;
    }
#endif
    const VkBufferCopy copy{ sourceOffset, destinationOffset, bytes };
    fallback(cmd, src, dst, 1, &copy);
}

void copyDepth(PFN_vkCmdCopyImage fallback, VkCommandBuffer cmd, VkImage src, VkImage dst, VkFormat format, VkExtent2D extent, VkSampleCountFlagBits samples)
{
#if defined(XRAY_HAS_NVRHI_VULKAN)
    // NVRHI copies every aspect. Packed depth/stencil targets must preserve stencil.
    if (format == VK_FORMAT_D32_SFLOAT || format == VK_FORMAT_D16_UNORM)
    {
        if (auto* list = get(cmd))
        {
            auto* source = s_active->transfer(src, format, extent, 1, samples);
            auto* destination = s_active->transfer(dst, format, extent, 1, samples);
            if (source && destination)
            {
                list->commands->copyTexture(destination, {}, source, {});
                return;
            }
        }
    }
#endif
    VkImageCopy region{};
    region.srcSubresource = region.dstSubresource = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1 };
    region.extent = { extent.width, extent.height, 1 };
#if defined(XRAY_HAS_NVRHI_VULKAN)
    if (auto* list = get(cmd))
        return nv::copyDepthAspect(*list->commands, src, dst, region);
#endif
    fallback(cmd, src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
}

void copyColor(PFN_vkCmdCopyImage fallback, VkCommandBuffer cmd, VkImage src, VkImage dst, VkFormat format, VkExtent2D extent, uint32_t destinationMips)
{
#if defined(XRAY_HAS_NVRHI_VULKAN)
    if (auto* list = get(cmd))
    {
        auto* source = s_active->transfer(src, format, extent, 1);
        auto* destination = s_active->transfer(dst, format, extent, destinationMips);
        if (source && destination)
        {
            list->commands->copyTexture(destination, {}, source, {});
            return;
        }
    }
#endif
    VkImageCopy region{};
    region.srcSubresource = region.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
    region.extent = { extent.width, extent.height, 1 };
    fallback(cmd, src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
}

bool copyUploadBuffer(nvrhi::IDevice& device, nvrhi::ICommandList& list, VkBuffer source, VkBuffer destination, nvrhi::IBuffer* target, VkDeviceSize bytes)
{
#if defined(XRAY_HAS_NVRHI_VULKAN)
    // Upload buffers can share a memory block and lack device-address usage.
    // These views only participate in a transfer. Their native storage stays
    // with PendingBufferUpload and the destination until timeline completion.
    auto imports = std::allocate_shared<Imports>(xr_allocator<Imports>{}, device);
    const auto view = [&](VkBuffer handle)
    {
        auto* buffer = new Buffer(imports, handle);
        buffer->desc.byteSize = bytes;
        return nvrhi::BufferHandle::Create(buffer);
    };
    auto staging = view(source);
    auto output = target ? nvrhi::BufferHandle(target) : view(destination);
    list.copyBuffer(output, 0, staging, 0, bytes);
    return true;
#else
    return false;
#endif
}

nvrhi::DescriptorTableHandle createTextureTable(nvrhi::IDevice& device, VkDescriptorSetLayout& layout, VkDescriptorSet& set, uint32_t images,
    uint32_t secondary, bool separate)
{
#if defined(XRAY_HAS_NVRHI_VULKAN)
    struct Layout final : Lifetime,
                          nv::BindingLayout
    {
        Layout(const xr_shared_ptr<Imports>& owner, const nvrhi::BindlessLayoutDesc& desc) : Lifetime{ owner }, nv::BindingLayout(owner->context, desc) {}
    };

    // Preserve independent sampler limits and the exact enabled indexing flags.
    // Baking a generic bindless layout would size both arrays like the image array.
    nvrhi::BindlessLayoutDesc desc;
    desc.visibility = nvrhi::ShaderType::Pixel | nvrhi::ShaderType::Compute;
    desc.maxCapacity = images;
    desc.registerSpaces.push_back(nvrhi::BindingLayoutItem::Texture_SRV(0));
    if (secondary)
        desc.registerSpaces.push_back(separate ? nvrhi::BindingLayoutItem::Sampler(1) : nvrhi::BindingLayoutItem::Texture_SRV(1));
    auto imports = std::allocate_shared<Imports>(xr_allocator<Imports>{}, device);
    auto* native = new Layout(imports, desc);
    auto owner = nvrhi::BindingLayoutHandle::Create(native);
    auto& bindings = native->vulkanLayoutBindings;
    if (secondary)
        bindings[1].descriptorCount = secondary;
    if (separate)
        native->descriptorPoolSizeInfo = {
            { vk::DescriptorType::eSampledImage,    images },
            {      vk::DescriptorType::eSampler, secondary }
        };
    else
    {
        for (auto& binding : bindings)
            binding.descriptorType = vk::DescriptorType::eCombinedImageSampler;
        native->descriptorPoolSizeInfo = {
            { vk::DescriptorType::eCombinedImageSampler, images + secondary }
        };
    }
    const auto flags = vk::DescriptorBindingFlagBits::eUpdateAfterBind | vk::DescriptorBindingFlagBits::ePartiallyBound;
    const vk::DescriptorBindingFlags entries[]{ flags, flags };
    vk::DescriptorSetLayoutBindingFlagsCreateInfo indexing(uint32_t(bindings.size()), entries);
    vk::DescriptorSetLayoutCreateInfo info;
    info.setBindings(bindings).setPNext(&indexing).setFlags(vk::DescriptorSetLayoutCreateFlagBits::eUpdateAfterBindPool);
    auto& context = imports->context;
    if (context.device.createDescriptorSetLayout(&info, context.allocationCallbacks, &native->descriptorSetLayout) != vk::Result::eSuccess)
        return {};
    auto* table = new TextureTable(imports);
    table->layout = owner;
    table->capacity = images;
    auto result = nvrhi::DescriptorTableHandle::Create(table);
    vk::DescriptorPoolCreateInfo pool;
    pool.setFlags(vk::DescriptorPoolCreateFlagBits::eUpdateAfterBind).setMaxSets(1).setPoolSizes(native->descriptorPoolSizeInfo);
    if (context.device.createDescriptorPool(&pool, context.allocationCallbacks, &table->descriptorPool) != vk::Result::eSuccess)
        return {};
    vk::DescriptorSetAllocateInfo alloc;
    alloc.setDescriptorPool(table->descriptorPool).setSetLayouts(native->descriptorSetLayout);
    if (context.device.allocateDescriptorSets(&alloc, &table->descriptorSet) != vk::Result::eSuccess)
        return {};
    layout = native->descriptorSetLayout;
    set = table->descriptorSet;
    return result;
#else
    return {};
#endif
}

void writeTextureTable(nvrhi::IDescriptorTable& table, const VkWriteDescriptorSet* writes, uint32_t count)
{
#if defined(XRAY_HAS_NVRHI_VULKAN)
    auto& native = static_cast<nv::DescriptorTable&>(table);
    auto& layout = static_cast<nv::BindingLayout&>(*native.layout.Get());
    vk::WriteDescriptorSet updates[2];
    assert(count <= 2);
    for (uint32_t i = 0; i < count; ++i)
    {
        const auto& binding = layout.vulkanLayoutBindings[writes[i].dstBinding];
        assert(writes[i].dstArrayElement < binding.descriptorCount);
        updates[i] = writes[i];
        updates[i].dstSet = native.descriptorSet;
        updates[i].descriptorType = binding.descriptorType;
    }
    static_cast<TextureTable&>(native).owner->context.device.updateDescriptorSets(count, updates, 0, nullptr);
#endif
}

nvrhi::BindingLayoutHandle importLayout(nvrhi::IDevice& device, VkDescriptorSetLayout layout, uint32_t pushBytes, nvrhi::ShaderType visibility)
{
#if defined(XRAY_HAS_NVRHI_VULKAN)
    // Existing UI textures use combined samplers, which have no NVRHI binding type.
    struct Layout final : Lifetime,
                          nv::BindingLayout
    {
        Layout(const xr_shared_ptr<Imports>& owner, const nvrhi::BindingLayoutDesc& desc, VkDescriptorSetLayout handle)
            : Lifetime{ owner }, nv::BindingLayout(owner->context, desc)
        {
            descriptorSetLayout = handle;
        }

        ~Layout() override
        {
            descriptorSetLayout = nullptr;
        }
    };

    nvrhi::BindingLayoutDesc desc;
    desc.visibility = visibility;
    if (pushBytes)
        desc.addItem(nvrhi::BindingLayoutItem::PushConstants(0, pushBytes));
    return nvrhi::BindingLayoutHandle::Create(new Layout(std::allocate_shared<Imports>(xr_allocator<Imports>{}, device), desc, layout));
#else
    return {};
#endif
}

nvrhi::GraphicsPipelineHandle createSubpass(nvrhi::IDevice& device, VkRenderPass pass, const nvrhi::GraphicsPipelineDesc& desc, VkFormat color, VkFormat depth,
    uint32_t samples)
{
#if defined(XRAY_HAS_NVRHI_VULKAN)
    const auto format = [](VkFormat value)
    {
        for (int i = 1; i < int(nvrhi::Format::COUNT); ++i)
            if (nv::convertFormat(nvrhi::Format(i)) == value)
                return nvrhi::Format(i);
        return nvrhi::Format::UNKNOWN;
    };
    nvrhi::FramebufferInfo info;
    info.colorFormats.push_back(format(color));
    if (depth != VK_FORMAT_UNDEFINED)
        info.depthFormat = format(depth);
    info.sampleCount = samples;
    return nv::createSubpassPipeline(device, { pass }, desc, info);
#else
    return {};
#endif
}

bool drawScene(VkCommandBuffer cmd, nvrhi::IGraphicsPipeline* pipeline, const VkViewport& viewport, const VkRect2D& scissor, VkBuffer vertices,
    VkDeviceSize vertexOffset, VkBuffer indices, VkDeviceSize indexOffset, VkIndexType indexType, uint32_t count, const void* constants, uint32_t bytes,
    VkDescriptorSet texture, VkDescriptorSet scene, const DeferredPipelines* owner)
{
#if defined(XRAY_HAS_NVRHI_VULKAN)
    auto* list = get(cmd);
    if (!list || !pipeline || indexOffset > UINT32_MAX)
        return false;
    auto& state = list->draw;
    state.pipeline = pipeline;
    state.indirectParams = nullptr;
    state.indirectCountBuffer = nullptr;
    state.vertexBuffers.resize(1);
    state.vertexBuffers[0] = { s_active->buffer(vertices), 0, vertexOffset };
    state.indexBuffer = { s_active->buffer(indices), indexType == VK_INDEX_TYPE_UINT16 ? nvrhi::Format::R16_UINT : nvrhi::Format::R32_UINT, uint32_t(indexOffset) };
    state.bindings.resize(0);
    if (texture)
    {
        auto* image = owner ? findDeferredSet(*owner, texture) : nullptr;
        auto* background = texture == scene ? image : owner ? findDeferredSet(*owner, scene) : nullptr;
        state.bindings.push_back(image ? image : s_active->binding(texture));
        state.bindings.push_back(background ? background : s_active->binding(scene));
    }
    // NVRHI flips Vulkan viewports for D3D coordinates. Scene shaders
    // already use Vulkan coordinates, so supply the inverse Y transform.
    state.viewport.viewports
        .push_back({ viewport.x, viewport.x + viewport.width, viewport.y + viewport.height, viewport.y, viewport.minDepth, viewport.maxDepth });
    state.viewport.scissorRects
        .push_back({ scissor.offset.x, scissor.offset.x + int(scissor.extent.width), scissor.offset.y, scissor.offset.y + int(scissor.extent.height) });
    list->boundLayout = {};
    list->commands->setGraphicsState(state);
    list->commands->setPushConstants(constants, bytes);
    list->commands->drawIndexed({ count, 1, 0, 0, 0 });
    ++s_active->counters.direct;
    ++s_active->counters.graphicsStates;
    state.viewport.viewports.resize(0);
    state.viewport.scissorRects.resize(0);
    state.bindings.resize(0);
    list->appliedGraphics = list->graphics = {};
    list->graphicsLayout = {};
    list->graphicsDirty = true;
    return true;
#else
    return false;
#endif
}

void pipeline(PFN_vkCmdBindPipeline fallback, VkCommandBuffer cmd, VkPipelineBindPoint point, VkPipeline pipeline, const DeferredPipelines* owner)
{
#if defined(XRAY_HAS_NVRHI_VULKAN)
    if (auto* l = get(cmd))
    {
        if (point == VK_PIPELINE_BIND_POINT_GRAPHICS)
        {
            l->graphicsDirty |= l->graphics != pipeline;
            l->graphics = pipeline;
            l->graphicsOwner = owner;
            if (l->draw.bindings.empty())
                l->graphicsLayout = {};
            return;
        }
        if (point == VK_PIPELINE_BIND_POINT_COMPUTE)
        {
            l->compute = pipeline;
            if (l->dispatch.bindings.empty())
                l->computeLayout = {};
            return;
        }
    }
#endif
    fallback(cmd, point, pipeline);
}

void sets(PFN_vkCmdBindDescriptorSets fallback, VkCommandBuffer cmd, VkPipelineBindPoint point, VkPipelineLayout layout, uint32_t first, uint32_t count,
    const VkDescriptorSet* sets, uint32_t dynamics, const uint32_t* offsets, nvrhi::IBindingSet* const* owners)
{
#if defined(XRAY_HAS_NVRHI_VULKAN)
    auto* l = get(cmd);
    if (l && first + count <= nvrhi::c_MaxBindingLayouts)
    {
        const bool graphics = point == VK_PIPELINE_BIND_POINT_GRAPHICS;
        auto& pending = graphics ? l->draw.bindings : l->dispatch.bindings;
        auto& current = graphics ? l->graphicsLayout : l->computeLayout;
        // A draw uniform page contributes one dynamic offset. More complex
        // layouts must preserve the order of the original Vulkan call.
        const bool page = graphics && dynamics == 1 && count == 1;
        if ((dynamics && !page) || (current && current != layout && !pending.empty()))
        {
            if (!pending.empty())
            {
                if (graphics)
                    s_active->applyGraphics(*l);
                else
                    s_active->applyCompute(*l);
            }
            l->commands->clearState();
            ++s_active->counters.stateClears;
            l->graphicsDirty = true;
        }
        else
        {
            current = layout;
            if (graphics && l->reuseSets(layout, first, count, sets, page ? offsets : nullptr))
            {
                s_active->counters.reusedSets += count;
                return;
            }
            while (pending.size() < first + count)
                pending.push_back(nullptr);
            for (uint32_t i = 0; i < count; ++i)
            {
                auto* binding = owners ? owners[i] : nullptr;
                if (!binding && graphics && l->graphicsOwner)
                {
                    const auto& retained = l->bindings.setEntry(sets[i]);
                    binding = retained.key == sets[i] ? retained.binding : findDeferredSet(*l->graphicsOwner, sets[i]);
                }
                pending[first + i] = binding ? binding : s_active->binding(sets[i]);
            }
            if (graphics)
            {
                l->graphicsDirty = true;
                l->bindings.dynamicMask &= ~(((1u << count) - 1u) << first);
                if (page)
                {
                    l->bindings.dynamicMask |= 1u << first;
                    l->bindings.offsets[first] = offsets[0];
                    ++s_active->counters.dynamicSets;
                }
            }
            return;
        }
    }
    if (l && point == VK_PIPELINE_BIND_POINT_GRAPHICS)
        l->boundLayout = {};
#endif
    fallback(cmd, point, layout, first, count, sets, dynamics, offsets);
}

void vertices(PFN_vkCmdBindVertexBuffers fallback, VkCommandBuffer cmd, uint32_t first, uint32_t count, const VkBuffer* buffers, const VkDeviceSize* offsets)
{
#if defined(XRAY_HAS_NVRHI_VULKAN)
    if (auto* l = get(cmd); l && first <= l->draw.vertexBuffers.size() && first + count <= nvrhi::c_MaxVertexAttributes)
    {
        auto& v = l->draw.vertexBuffers;
        // vkCmdBindVertexBuffers only replaces the requested interval.
        // Preserve higher slots when a draw updates just the first stream.
        for (uint32_t i = 0; i < count; ++i)
        {
            nvrhi::VertexBufferBinding binding{ s_active->buffer(buffers[i]), first + i, offsets[i] };
            if (v.size() == first + i)
                v.push_back(binding);
            else if (v[first + i] != binding)
                v[first + i] = binding;
            else
                continue;
            l->graphicsDirty = true;
        }
        return;
    }
#endif
    fallback(cmd, first, count, buffers, offsets);
}

void indices(PFN_vkCmdBindIndexBuffer fallback, VkCommandBuffer cmd, VkBuffer buffer, VkDeviceSize offset, VkIndexType type)
{
#if defined(XRAY_HAS_NVRHI_VULKAN)
    if (auto* l = get(cmd); l && offset <= UINT32_MAX && (type == VK_INDEX_TYPE_UINT16 || type == VK_INDEX_TYPE_UINT32))
    {
        const nvrhi::IndexBufferBinding binding{ s_active->buffer(buffer), type == VK_INDEX_TYPE_UINT16 ? nvrhi::Format::R16_UINT : nvrhi::Format::R32_UINT,
            uint32_t(offset) };
        if (!l->draw.indexBuffer.buffer || l->draw.indexBuffer != binding)
        {
            l->draw.indexBuffer = binding;
            l->graphicsDirty = true;
        }
        return;
    }
#endif
    fallback(cmd, buffer, offset, type);
}

void draw(PFN_vkCmdDraw fallback, VkCommandBuffer cmd, uint32_t count, uint32_t instances, uint32_t first, uint32_t base)
{
#if defined(XRAY_HAS_NVRHI_VULKAN)
    if (auto* l = get(cmd); l && l->graphics)
    {
        s_active->applyGraphics(*l);
        l->commands->draw({ count, instances, 0, first, base });
        ++s_active->counters.direct;
        return;
    }
#endif
    fallback(cmd, count, instances, first, base);
}

void indexed(PFN_vkCmdDrawIndexed fallback, VkCommandBuffer cmd, uint32_t count, uint32_t instances, uint32_t first, int32_t vertex, uint32_t base)
{
#if defined(XRAY_HAS_NVRHI_VULKAN)
    if (auto* l = get(cmd); l && l->graphics)
    {
        s_active->applyGraphics(*l);
        l->commands->drawIndexed({ count, instances, first, uint32_t(vertex), base });
        ++s_active->counters.direct;
        return;
    }
#endif
    fallback(cmd, count, instances, first, vertex, base);
}

void indirect(PFN_vkCmdDrawIndirect fallback, VkCommandBuffer cmd, VkBuffer buffer, VkDeviceSize offset, uint32_t count, uint32_t stride)
{
#if defined(XRAY_HAS_NVRHI_VULKAN)
    if (auto* l = get(cmd); l && l->graphics)
    {
        s_active->applyGraphics(*l, buffer);
        if (offset <= UINT32_MAX && stride == sizeof(VkDrawIndirectCommand))
        {
            l->commands->drawIndirect(uint32_t(offset), count);
            ++s_active->counters.indirect;
            return;
        }
    }
#endif
    fallback(cmd, buffer, offset, count, stride);
}

void indexedIndirect(PFN_vkCmdDrawIndexedIndirect fallback, VkCommandBuffer cmd, VkBuffer buffer, VkDeviceSize offset, uint32_t count, uint32_t stride)
{
#if defined(XRAY_HAS_NVRHI_VULKAN)
    if (auto* l = get(cmd); l && l->graphics)
    {
        s_active->applyGraphics(*l, buffer);
        if (offset <= UINT32_MAX && stride == sizeof(VkDrawIndexedIndirectCommand))
        {
            l->commands->drawIndexedIndirect(uint32_t(offset), count);
            ++s_active->counters.indirect;
            return;
        }
    }
#endif
    fallback(cmd, buffer, offset, count, stride);
}

void indexedCount(PFN_vkCmdDrawIndexedIndirectCount fallback, VkCommandBuffer cmd, VkBuffer buffer, VkDeviceSize offset, VkBuffer counter,
    VkDeviceSize counterOffset, uint32_t count, uint32_t stride)
{
#if defined(XRAY_HAS_NVRHI_VULKAN)
    if (auto* l = get(cmd); l && l->graphics)
    {
        s_active->applyGraphics(*l, buffer, counter);
        if (VULKAN_HPP_DEFAULT_DISPATCHER.vkCmdDrawIndexedIndirectCount &&
            offset <= UINT32_MAX &&
            counterOffset <= UINT32_MAX &&
            stride == sizeof(VkDrawIndexedIndirectCommand))
        {
            l->commands->drawIndexedIndirectCount(uint32_t(offset), uint32_t(counterOffset), count);
            ++s_active->counters.indirect;
            return;
        }
    }
#endif
    fallback(cmd, buffer, offset, counter, counterOffset, count, stride);
}

#if defined(XRAY_HAS_NVRHI_VULKAN)
nvrhi::BindingLayoutHandle createShaderLayout(nvrhi::IDevice& device, const xr_shared_ptr<Imports>& imports, const VkDescriptorSetLayoutCreateInfo& info,
    uint32_t pushBytes, bool readOnlyBuffers)
{
    if (!info.bindingCount || !info.pBindings || info.flags || info.pNext)
        return {};
    nvrhi::BindingLayoutDesc desc;
    desc.visibility = nvrhi::ShaderType::None;
    desc.bindingOffsets = { 0, 0, 0, 0 };
    using Item = nvrhi::BindingLayoutItem;
    bool customTypes = false;
    VkShaderStageFlags stages{};
    for (uint32_t i = 0; i < info.bindingCount; ++i)
    {
        const auto& b = info.pBindings[i];
        if (!b.descriptorCount ||
            b.descriptorCount > UINT16_MAX ||
            !b.stageFlags ||
            b.pImmutableSamplers ||
            (b.stageFlags & ~(VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_ALL_GRAPHICS)))
            return {};
        stages |= b.stageFlags;
        switch (b.descriptorType)
        {
        case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR: desc.addItem(Item::RayTracingAccelStruct(b.binding)); break;
        case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:             desc.addItem(readOnlyBuffers ? Item::RawBuffer_SRV(b.binding) : Item::RawBuffer_UAV(b.binding)); break;
        case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
            if (b.descriptorCount != 1)
                return {};
            desc.addItem(Item::VolatileConstantBuffer(b.binding));
            break;
        case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:       desc.addItem(Item::ConstantBuffer(b.binding)); break;
        case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER: desc.addItem(Item::TypedBuffer_SRV(b.binding)); break;
        case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:        desc.addItem(Item::Texture_UAV(b.binding)); break;
        case VK_DESCRIPTOR_TYPE_SAMPLER:              desc.addItem(Item::Sampler(b.binding)); break;
        case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:        desc.addItem(Item::Texture_SRV(b.binding)); break;
        case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
        case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
            desc.addItem(Item::Texture_SRV(b.binding));
            customTypes = true;
            break;
        default: return {};
        }
        desc.bindings.back().setSize(b.descriptorCount);
    }
    const bool shared = (stages & (stages - 1)) != 0;
    if (pushBytes && stages != VK_SHADER_STAGE_COMPUTE_BIT)
        return {};
    // The pinned backend uses Vulkan bit values for core graphics and compute stages.
    desc.visibility = nvrhi::ShaderType(stages);
    if (pushBytes)
        desc.addItem(Item::PushConstants(0, pushBytes));

    nvrhi::BindingLayoutHandle layout;
    if (customTypes || shared)
    {
        // Apply Vulkan-specific types before NVRHI computes pool sizes.
        struct FrameLayout final : Lifetime,
                                   nv::BindingLayout
        {
            FrameLayout(const xr_shared_ptr<Imports>& owner, const nvrhi::BindingLayoutDesc& d) : Lifetime{ owner }, nv::BindingLayout(owner->context, d) {}
        };

        auto* native = new FrameLayout(imports, desc);
        layout = nvrhi::BindingLayoutHandle::Create(native);
        // Preserve the individual stage masks declared by the shaders.
        if (native->vulkanLayoutBindings.size() != info.bindingCount)
            return {};
        for (uint32_t i = 0; i < info.bindingCount; ++i)
        {
            auto& b = native->vulkanLayoutBindings[i];
            if (b.binding != info.pBindings[i].binding)
                return {};
            b.stageFlags = vk::ShaderStageFlags(info.pBindings[i].stageFlags);
            const auto type = info.pBindings[i].descriptorType;
            if (type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER || type == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT)
                b.descriptorType = vk::DescriptorType(type);
        }
        if (native->bake() != vk::Result::eSuccess)
            return {};
    }
    else
        layout = device.createBindingLayout(desc);
    return layout;
}
#endif

#if defined(XRAY_HAS_NVRHI_VULKAN)
bool allocateBindingPage(const xr_shared_ptr<Imports>& imports, nvrhi::IBindingLayout* layout, xr_vector<VkDescriptorSet>& slots,
    xr_vector<nvrhi::BindingSetHandle>& handles, bool recyclable)
{
    if (slots.empty() || !handles.empty() || slots.size() > UINT32_MAX)
        return false;
    auto* native = static_cast<nv::BindingLayout*>(layout);
    if (!native || !native->descriptorSetLayout)
        return false;

    // NVRHI normally allocates a separate pool for each binding set.
    // Recyclable sets need an independent pool owner so the only reference
    // left on an idle slot is the one held by the allocator.
    struct Page final : Lifetime,
                        nv::BindingSet
    {
        explicit Page(const xr_shared_ptr<Imports>& owner) : Lifetime{ owner }, nv::BindingSet(owner->context) {}
    };

    auto* page = new Page(imports);
    auto owner = nvrhi::BindingSetHandle::Create(page);
    page->layout = layout;
    auto sizes = native->descriptorPoolSizeInfo;
    const auto count = uint32_t(slots.size());
    for (auto& size : sizes)
    {
        if (size.descriptorCount > UINT32_MAX / count)
            return false;
        size.descriptorCount *= count;
    }
    vk::DescriptorPoolCreateInfo pool;
    pool.setMaxSets(count).setPoolSizes(sizes);
    auto& context = imports->context;
    vk::DescriptorPool allocated;
    if (context.device.createDescriptorPool(&pool, context.allocationCallbacks, &allocated) != vk::Result::eSuccess)
        return false;
    page->descriptorPool = allocated;
    xr_vector<vk::DescriptorSetLayout> layouts(count, native->descriptorSetLayout);
    xr_vector<vk::DescriptorSet> sets(count);
    vk::DescriptorSetAllocateInfo alloc;
    alloc.setDescriptorPool(page->descriptorPool).setSetLayouts(layouts);
    if (context.device.allocateDescriptorSets(&alloc, sets.data()) != vk::Result::eSuccess)
        return false;
    handles.reserve(count);
    for (uint32_t i = 0; i < count; ++i)
    {
        const bool separate = recyclable || i != 0;
        auto* binding = separate ? new Page(imports) : page;
        auto handle = separate ? nvrhi::BindingSetHandle::Create(binding) : owner;
        if (separate)
            binding->resources.push_back(owner);
        binding->layout = layout;
        binding->descriptorSet = sets[i];
        binding->desc.trackLiveness = true;
        slots[i] = sets[i];
        handles.push_back(std::move(handle));
    }
    return true;
}
#endif

namespace
{
struct StoragePayload
{
    VkDescriptorBufferInfo buffers[StorageWriter::CAPACITY];
    VkDescriptorImageInfo images[StorageWriter::CAPACITY];
    VkBufferView texels;
};
} // namespace

void StorageWriter::clear()
{
    if (m_plan)
        m_destroy(m_device, m_plan, nullptr);
    m_plan = VK_NULL_HANDLE;
    m_fallback.clear();
}

bool StorageWriter::initialize(VkDevice device, PFN_vkGetDeviceProcAddr get, nvrhi::IBindingLayout* layout, const VkDescriptorSetLayoutCreateInfo& desc)
{
    clear();
    const auto* bindings = desc.pBindings;
    if (!device || !get || !bindings || !desc.bindingCount || desc.bindingCount > CAPACITY)
        return false;
    bool texels = false;
    for (uint32_t i = 0; i < desc.bindingCount; ++i)
    {
        if (bindings[i].descriptorCount != 1)
            return false;
        switch (bindings[i].descriptorType)
        {
        case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
        case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
        case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
        case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:          break;
        case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
            if (texels)
                return false;
            texels = true;
            break;
        default: return false;
        }
    }
    m_device = device;
#if defined(XRAY_HAS_NVRHI_VULKAN)
    if (layout)
    {
        const auto create = reinterpret_cast<PFN_vkCreateDescriptorUpdateTemplate>(get(device, "vkCreateDescriptorUpdateTemplate"));
        m_destroy = reinterpret_cast<PFN_vkDestroyDescriptorUpdateTemplate>(get(device, "vkDestroyDescriptorUpdateTemplate"));
        m_apply = reinterpret_cast<PFN_vkUpdateDescriptorSetWithTemplate>(get(device, "vkUpdateDescriptorSetWithTemplate"));
        if (create && m_destroy && m_apply)
        {
            VkDescriptorUpdateTemplateEntry entries[CAPACITY];
            size_t buffers = 0, images = 0;
            for (size_t i = 0; i < desc.bindingCount; ++i)
            {
                const auto& b = bindings[i];
                size_t offset;
                switch (b.descriptorType)
                {
                case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
                case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:       offset = offsetof(StoragePayload, buffers) + buffers++ * sizeof(VkDescriptorBufferInfo); break;
                case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER: offset = offsetof(StoragePayload, texels); break;
                default:                                      offset = offsetof(StoragePayload, images) + images++ * sizeof(VkDescriptorImageInfo); break;
                }
                entries[i] = { b.binding, 0, 1, b.descriptorType, offset, 0 };
            }
            VkDescriptorUpdateTemplateCreateInfo info{};
            info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_UPDATE_TEMPLATE_CREATE_INFO;
            info.descriptorUpdateEntryCount = desc.bindingCount;
            info.pDescriptorUpdateEntries = entries;
            info.templateType = VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_DESCRIPTOR_SET;
            info.descriptorSetLayout = static_cast<nv::BindingLayout*>(layout)->descriptorSetLayout;
            VkDescriptorUpdateTemplate plan{};
            if (create(device, &info, nullptr, &plan) == VK_SUCCESS)
            {
                m_plan = plan;
                return true;
            }
        }
    }
#endif
    m_write = reinterpret_cast<PFN_vkUpdateDescriptorSets>(get(device, "vkUpdateDescriptorSets"));
    if (!m_write)
        return false;
    for (uint32_t i = 0; i < desc.bindingCount; ++i)
    {
        const auto& b = bindings[i];
        VkWriteDescriptorSet item{};
        item.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        item.dstBinding = b.binding;
        item.descriptorCount = 1;
        item.descriptorType = b.descriptorType;
        m_fallback.push_back(item);
    }
    return true;
}

void StorageWriter::update(nvrhi::IBindingSet* owner, VkDescriptorSet set, const VkDescriptorBufferInfo* buffers, size_t bufferCount,
    const VkDescriptorImageInfo* images, size_t imageCount, VkBufferView texels) const
{
#if defined(XRAY_HAS_NVRHI_VULKAN)
    if (owner)
        set = static_cast<nv::BindingSet*>(owner)->descriptorSet;
    if (m_plan)
    {
        // Buffer-only kernels can pass their original contiguous array directly.
        if (!imageCount && !texels)
            return m_apply(m_device, set, m_plan, buffers);
        StoragePayload data;
        if (bufferCount)
            std::memcpy(data.buffers, buffers, bufferCount * sizeof(*buffers));
        if (imageCount)
            std::memcpy(data.images, images, imageCount * sizeof(*images));
        data.texels = texels;
        return m_apply(m_device, set, m_plan, &data);
    }
#endif
    VkWriteDescriptorSet writes[CAPACITY];
    for (size_t i = 0; i < m_fallback.size(); ++i)
    {
        auto& item = writes[i];
        item = m_fallback[i];
        item.dstSet = set;
        switch (item.descriptorType)
        {
        case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
        case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:       item.pBufferInfo = buffers++; break;
        case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER: item.pTexelBufferView = &texels; break;
        default:                                      item.pImageInfo = images++; break;
        }
    }
    m_write(m_device, uint32_t(m_fallback.size()), writes, 0, nullptr);
}

nvrhi::BindingLayoutHandle createFrameBindings(nvrhi::IDevice& device, const VkDescriptorSetLayoutCreateInfo& info, uint32_t pushBytes,
    xr_vector<VkDescriptorSet>& slots, xr_vector<nvrhi::BindingSetHandle>& handles)
{
#if defined(XRAY_HAS_NVRHI_VULKAN)
    if (slots.empty() || !handles.empty() || slots.size() > UINT32_MAX)
        return {};
    auto imports = std::allocate_shared<Imports>(xr_allocator<Imports>{}, device);
    auto layout = createShaderLayout(device, imports, info, pushBytes, false);
    if (!allocateBindingPage(imports, layout.Get(), slots, handles, false))
        return {};
    return layout;
#else
    return {};
#endif
}

nvrhi::ComputePipelineHandle createKernel(nvrhi::IDevice& device, nvrhi::IBindingLayout* bindings, const uint32_t* code, size_t size,
    VkDescriptorSetLayout prefix, VkDescriptorSetLayout extra, VkDescriptorSetLayout projection)
{
    nvrhi::ShaderDesc desc;
    desc.shaderType = nvrhi::ShaderType::Compute;
    auto shader = device.createShader(desc, code, size);
    if (!shader)
        return nullptr;
    // Keep shader set numbers intact, including a reserved G-buffer prefix
    // or an external material table following the per-frame storage set.
    nvrhi::ComputePipelineDesc pipeline;
    if (prefix)
    {
        auto reserved = importLayout(device, prefix, 0, desc.shaderType);
        if (!reserved)
            return nullptr;
        pipeline.addBindingLayout(reserved);
    }
    if (!bindings)
        return nullptr;
    pipeline.addBindingLayout(bindings);
    if (extra)
    {
        auto table = importLayout(device, extra, 0, desc.shaderType);
        if (!table)
            return nullptr;
        pipeline.addBindingLayout(table);
    }
    if (projection)
    {
        auto table = importLayout(device, projection, 0, desc.shaderType);
        if (!table)
            return nullptr;
        pipeline.addBindingLayout(table);
    }
    return device.createComputePipeline(pipeline.setComputeShader(shader));
}

bool runKernel(VkCommandBuffer cmd, nvrhi::IComputePipeline* pipeline, nvrhi::IBindingSet* set, const void* constants, uint32_t bytes, uint32_t x, uint32_t y,
    bool bind, uint32_t firstSet, TableBinding extra, TableBinding projection, VkBuffer indirect, VkDeviceSize offset)
{
#if defined(XRAY_HAS_NVRHI_VULKAN)
    if (indirect && offset > UINT32_MAX)
        return false;
    if (auto* list = get(cmd))
    {
        if (bind)
        {
            auto& state = list->dispatch;
            state.pipeline = pipeline;
            state.indirectParams = s_active->buffer(indirect);
            state.bindings.resize(firstSet + (projection ? 3 : extra ? 2 : 1));
            if (firstSet)
                state.bindings[0] = nullptr;
            state.bindings[firstSet] = set;
            if (extra)
                state.bindings[firstSet + 1] = extra.owner ? extra.owner : s_active->binding(extra.set);
            if (projection)
                state.bindings[firstSet + 2] = projection.owner ? projection.owner : s_active->binding(projection.set);
            list->commands->setComputeState(state);
            state.bindings.resize(0);
            list->compute = {};
            list->computeLayout = {};
            list->graphicsDirty = true;
            ++s_active->counters.computeStates;
        }
        if (constants)
            list->commands->setPushConstants(constants, bytes);
        if (indirect)
            list->commands->dispatchIndirect(static_cast<uint32_t>(offset));
        else
            list->commands->dispatch(x, y, 1);
        ++s_active->counters.compute;
        ++s_active->counters.kernels;
        return true;
    }
#endif
    return false;
}

void dispatch(PFN_vkCmdDispatch fallback, VkCommandBuffer cmd, uint32_t x, uint32_t y, uint32_t z)
{
#if defined(XRAY_HAS_NVRHI_VULKAN)
    if (auto* l = get(cmd); l && l->compute)
    {
        s_active->applyCompute(*l);
        l->commands->dispatch(x, y, z);
        ++s_active->counters.compute;
        return;
    }
#endif
    fallback(cmd, x, y, z);
}

void dispatchIndirect(PFN_vkCmdDispatchIndirect fallback, VkCommandBuffer cmd, VkBuffer buffer, VkDeviceSize offset)
{
#if defined(XRAY_HAS_NVRHI_VULKAN)
    if (auto* l = get(cmd); l && l->compute)
    {
        s_active->applyCompute(*l, buffer);
        if (offset <= UINT32_MAX)
        {
            l->commands->dispatchIndirect(uint32_t(offset));
            ++s_active->counters.compute;
            return;
        }
    }
#endif
    fallback(cmd, buffer, offset);
}
} // namespace xray::render::vulkan::rhi_commands
