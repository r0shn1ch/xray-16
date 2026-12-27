// Included inside nvrhi::vulkan, immediately before Device::createCommandList.
// Unlike dynamic rendering, a tile-local render pass must stay open across
// state clears, secondary execution and transitions to input attachments.
class RenderCommandList final : public CommandList
{
public:
    using CommandList::CommandList;

    // Recording already owns the tracked buffer. Avoid copying a shared_ptr
    // for every shader constant update and every graph barrier.
    vk::CommandBuffer recordingBuffer()
    {
        return vk::CommandBuffer(static_cast<VkCommandBuffer>(
            CommandList::getNativeObject(ObjectTypes::VK_CommandBuffer).pointer));
    }

    void beginPass(const VkRenderPassBeginInfo& info, VkSubpassContents contents, uint32_t count)
    {
        assert(!remaining && count && info.renderPass && info.framebuffer);
        commitBarriers();
        const auto cmd = recordingBuffer();
        cmd.beginRenderPass(vk::RenderPassBeginInfo(info), vk::SubpassContents(contents));
        remaining = count;
        mode = contents;
    }

    bool advance(VkSubpassContents contents)
    {
        if (!remaining) return false;
        assert(remaining > 1);
        recordingBuffer().nextSubpass(vk::SubpassContents(contents));
        --remaining;
        mode = contents;
        return true;
    }

    bool execute(uint32_t count, const VkCommandBuffer* commands)
    {
        if (!remaining) return false;
        assert(mode == VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS);
        recordingBuffer().executeCommands(count, reinterpret_cast<const vk::CommandBuffer*>(commands));
        return true;
    }

    bool finishPass()
    {
        if (!remaining) return false;
        // A cancelled frame may have stopped before its lighting subpass.
        // Vulkan still requires traversal of every remaining subpass.
        while (remaining > 1) advance(VK_SUBPASS_CONTENTS_INLINE);
        recordingBuffer().endRenderPass();
        remaining = 0;
        return true;
    }

    void close() override
    {
        finishPass();
        CommandList::close();
    }

private:
    uint32_t remaining{};
    VkSubpassContents mode{};
};

// The engine suballocates scratch and geometry by device address. Keep
// its exact build flags, offsets and refit ranges on the recording list.
void buildExternalAccelerationStructure(ICommandList& list, const VkAccelerationStructureBuildGeometryInfoKHR& build,
    const VkAccelerationStructureBuildRangeInfoKHR* ranges)
{
    auto& commands = static_cast<RenderCommandList&>(list);
    commands.commitBarriers();
    const auto* range = reinterpret_cast<const vk::AccelerationStructureBuildRangeInfoKHR*>(ranges);
    commands.recordingBuffer().buildAccelerationStructuresKHR(1,
        reinterpret_cast<const vk::AccelerationStructureBuildGeometryInfoKHR*>(&build), &range);
}

void copyDepthAspect(ICommandList& list, VkImage source, VkImage destination, const VkImageCopy& region)
{
    auto& commands = static_cast<RenderCommandList&>(list);
    commands.commitBarriers();
    commands.recordingBuffer().copyImage(vk::Image(source), vk::ImageLayout::eTransferSrcOptimal,
        vk::Image(destination), vk::ImageLayout::eTransferDstOptimal, vk::ImageCopy(region));
}

void copyReadback(ICommandList& list, ITexture& source, IBuffer& destination, const VkBufferImageCopy& region)
{
    auto& commands = static_cast<RenderCommandList&>(list);
    commands.commitBarriers();
    auto tracked = commands.getCurrentCmdBuf();
    tracked->referencedResources.push_back(&source);
    tracked->referencedResources.push_back(&destination);
    tracked->cmdBuf.copyImageToBuffer(static_cast<Texture&>(source).image, vk::ImageLayout::eTransferSrcOptimal,
        static_cast<Buffer&>(destination).buffer, 1, reinterpret_cast<const vk::BufferImageCopy*>(&region));
}

void copyVolume(ICommandList& list, IBuffer& source, ITexture& destination, const VkBufferImageCopy& region)
{
    auto& commands = static_cast<RenderCommandList&>(list);
    commands.commitBarriers();
    auto tracked = commands.getCurrentCmdBuf();
    tracked->referencedResources.push_back(&source);
    tracked->referencedResources.push_back(&destination);
    tracked->cmdBuf.copyBufferToImage(static_cast<Buffer&>(source).buffer,
        static_cast<Texture&>(destination).image, vk::ImageLayout::eTransferDstOptimal,
        1, reinterpret_cast<const vk::BufferImageCopy*>(&region));
}

// Imported shaders use Vulkan coordinates and disjoint stage ranges.
// Do not flip the viewport or overwrite constants belonging to other stages.
void setRasterRegion(ICommandList& list, const VkViewport* viewport, const VkRect2D* scissor)
{
    const auto cmd = static_cast<RenderCommandList&>(list).recordingBuffer();
    if (viewport) cmd.setViewport(0, vk::Viewport(*viewport));
    if (scissor) cmd.setScissor(0, vk::Rect2D(*scissor));
}

void setConstantRange(ICommandList& list, VkPipelineLayout layout, VkShaderStageFlags stages,
    uint32_t offset, uint32_t size, const void* values)
{
    static_cast<RenderCommandList&>(list).recordingBuffer().pushConstants(
        vk::PipelineLayout(layout), vk::ShaderStageFlags(stages), offset, size, values);
}

void clearRegion(ICommandList& list, const VkClearAttachment& attachment, const VkClearRect& region)
{
    static_cast<RenderCommandList&>(list).recordingBuffer().clearAttachments(
        vk::ClearAttachment(attachment), vk::ClearRect(region));
}

void blitRegion(ICommandList& list, VkImage src, VkImage dst, const VkImageBlit& region, VkFilter filter)
{
    auto& commands = static_cast<RenderCommandList&>(list);
    commands.commitBarriers();
    commands.recordingBuffer().blitImage(vk::Image(src), vk::ImageLayout::eTransferSrcOptimal,
        vk::Image(dst), vk::ImageLayout::eTransferDstOptimal, vk::ImageBlit(region), vk::Filter(filter));
}

void commitGraphBarriers(ICommandList& list, const GraphBarriers& batch)
{
    auto& commands = static_cast<RenderCommandList&>(list);
    commands.commitBarriers();
    const auto cmd = commands.recordingBuffer();
    cmd.pipelineBarrier(vk::PipelineStageFlags(batch.source), vk::PipelineStageFlags(batch.destination),
        vk::DependencyFlags(batch.flags),
        batch.memoryCount, reinterpret_cast<const vk::MemoryBarrier*>(batch.memory),
        batch.bufferCount, reinterpret_cast<const vk::BufferMemoryBarrier*>(batch.buffers),
        batch.imageCount, reinterpret_cast<const vk::ImageMemoryBarrier*>(batch.images));
}

void uploadGeneralTexture(ICommandList& list, ITexture& dest, IBuffer* staging, VkBuffer external,
    uint32_t count, const VkBufferImageCopy* regions, TextureUploadMode mode, bool fenceAfterCopy)
{
    auto& commands = static_cast<RenderCommandList&>(list);
    auto& texture = static_cast<Texture&>(dest);
    auto tracked = commands.getCurrentCmdBuf();
    tracked->referencedResources.push_back(&dest);
    if (staging) tracked->referencedResources.push_back(staging);
    const auto source = staging ? static_cast<Buffer*>(staging)->buffer : vk::Buffer(external);
    const bool replace = mode == TextureUploadMode::ReplaceBase;
    const auto cmd = tracked->cmdBuf;
    vk::ImageMemoryBarrier barrier;
    barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = texture.image;
    barrier.subresourceRange = vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eColor, 0,
        replace ? 1u : texture.desc.mipLevels, 0, replace ? 1u : texture.desc.arraySize);
    barrier.newLayout = vk::ImageLayout::eGeneral;
    barrier.dstAccessMask = vk::AccessFlagBits::eTransferWrite;
    if (replace)
    {
        barrier.srcAccessMask = vk::AccessFlagBits::eShaderRead;
        barrier.oldLayout = vk::ImageLayout::eGeneral;
    }
    const auto shaderStage = replace ? vk::PipelineStageFlagBits::eFragmentShader :
        vk::PipelineStageFlagBits::eAllCommands;
    cmd.pipelineBarrier(replace ? shaderStage : vk::PipelineStageFlagBits::eTopOfPipe,
        vk::PipelineStageFlagBits::eTransfer, {}, 0, nullptr, 0, nullptr, 1, &barrier);
    cmd.copyBufferToImage(source, texture.image, vk::ImageLayout::eGeneral,
        count, reinterpret_cast<const vk::BufferImageCopy*>(regions));
    // On affected Adreno drivers the owner waits for completion instead.
    if (fenceAfterCopy) return;
    if (replace)
    {
        barrier.srcAccessMask = vk::AccessFlagBits::eTransferWrite;
        barrier.dstAccessMask = vk::AccessFlagBits::eShaderRead;
        cmd.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, shaderStage, {},
            0, nullptr, 0, nullptr, 1, &barrier);
    }
    else
    {
        vk::MemoryBarrier ready(vk::AccessFlagBits::eTransferWrite, vk::AccessFlagBits::eShaderRead);
        cmd.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, shaderStage, {},
            1, &ready, 0, nullptr, 0, nullptr);
    }
}

void beginSubpasses(ICommandList& list, const VkRenderPassBeginInfo& info, VkSubpassContents contents, uint32_t count,
    IFramebuffer* target, IResource* pass)
{
    auto& commands = static_cast<RenderCommandList&>(list);
    // The creation pass and the compatible recording pass may differ (e.g. overlays).
    auto tracked = commands.getCurrentCmdBuf();
    if (target) tracked->referencedResources.push_back(target);
    if (pass && (!target || target->getNativeObject(ObjectTypes::XRay_VK_RenderPass).integer != uint64_t(info.renderPass)))
        tracked->referencedResources.push_back(pass);
    commands.beginPass(info, contents, count);
}

bool nextSubpass(ICommandList& list, VkSubpassContents contents)
{
    return static_cast<RenderCommandList&>(list).advance(contents);
}

bool executeSecondary(ICommandList& list, uint32_t count, const VkCommandBuffer* commands)
{
    return static_cast<RenderCommandList&>(list).execute(count, commands);
}

bool endSubpasses(ICommandList& list)
{
    return static_cast<RenderCommandList&>(list).finishPass();
}
