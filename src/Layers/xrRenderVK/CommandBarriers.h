#pragma once
#include <vulkan/vulkan.h>

namespace nvrhi::vulkan
{
// Range and ownership transfers are produced by the frame graph. They
// cannot be expressed as whole-resource state changes on imported handles.
struct GraphBarriers
{
    VkPipelineStageFlags source, destination;
    VkDependencyFlags flags;
    uint32_t memoryCount;
    const VkMemoryBarrier* memory;
    uint32_t bufferCount;
    const VkBufferMemoryBarrier* buffers;
    uint32_t imageCount;
    const VkImageMemoryBarrier* images;
};
} // namespace nvrhi::vulkan

namespace xray::render::vulkan::rhi_commands
{
#if defined(XRAY_VK_COMMAND_LISTS)
bool submitBarriers(VkCommandBuffer command, const nvrhi::vulkan::GraphBarriers& batch);
#endif

inline void barriers(PFN_vkCmdPipelineBarrier fallback, VkCommandBuffer command, VkPipelineStageFlags source, VkPipelineStageFlags destination,
    VkDependencyFlags flags, uint32_t memoryCount, const VkMemoryBarrier* memory, uint32_t bufferCount, const VkBufferMemoryBarrier* buffers,
    uint32_t imageCount, const VkImageMemoryBarrier* images)
{
#if defined(XRAY_VK_COMMAND_LISTS)
    if (submitBarriers(command, { source, destination, flags, memoryCount, memory, bufferCount, buffers, imageCount, images }))
        return;
#endif
    fallback(command, source, destination, flags, memoryCount, memory, bufferCount, buffers, imageCount, images);
}
} // namespace xray::render::vulkan::rhi_commands
