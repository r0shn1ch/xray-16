#pragma once
#include "UploadTimeline.h"
#include "xrCommon/xr_vector.h"

#include "DdsTexture.h"
#include "TextureMip.h"
#include "ImageStateTracker.h"

#include <nvrhi/vulkan.h>

#include <array>

namespace xray::render::vulkan
{
struct TextureStagingCache;

struct TextureUploadDispatch
{
    PFN_vkCreateBuffer create_buffer{};
    PFN_vkDestroyBuffer destroy_buffer{};
    PFN_vkGetBufferMemoryRequirements get_buffer_memory_requirements{};
    PFN_vkCreateImage create_image{};
    PFN_vkDestroyImage destroy_image{};
    PFN_vkGetImageMemoryRequirements get_image_memory_requirements{};
    PFN_vkAllocateMemory allocate_memory{};
    PFN_vkFreeMemory free_memory{};
    PFN_vkBindBufferMemory bind_buffer_memory{};
    PFN_vkBindImageMemory bind_image_memory{};
    PFN_vkMapMemory map_memory{};
    PFN_vkUnmapMemory unmap_memory{};
    PFN_vkCreateImageView create_image_view{};
    PFN_vkDestroyImageView destroy_image_view{};
    PFN_vkAllocateCommandBuffers allocate_command_buffers{};
    PFN_vkFreeCommandBuffers free_command_buffers{};
    PFN_vkResetCommandBuffer reset_command_buffer{};
    PFN_vkBeginCommandBuffer begin_command_buffer{};
    PFN_vkEndCommandBuffer end_command_buffer{};
    PFN_vkCmdPipelineBarrier cmd_pipeline_barrier{};
    PFN_vkCmdCopyBufferToImage cmd_copy_buffer_to_image{};
    PFN_vkQueueSubmit queue_submit{};
    PFN_vkCreateFence create_fence{};
    PFN_vkDestroyFence destroy_fence{};
    PFN_vkGetFenceStatus get_fence_status{};
    PFN_vkResetFences reset_fences{};
    PFN_vkWaitForFences wait_for_fences{};
    nvrhi::IDevice* nvrhi_device{};
    // Some Adreno drivers fault when recording the post-copy memory barrier.
    // A completed upload fence provides the transfer-to-sampling dependency.
    bool fence_after_copy = false;
    // Owner must prepare texture reads before submitting draws using these images.
    bool defer_fence_wait = false;
    TextureStagingCache* staging_cache{};
    mutable bool device_lost{};
    UploadTimeline timeline{};
};

struct UploadedTexture
{
    VkImage image = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    nvrhi::TextureHandle nvrhi_texture;
    VkDeviceSize required_bytes = 0;
    uint64_t generation{};
    MipChain mips{};
    uint32_t heap{ VK_MAX_MEMORY_HEAPS };
};

struct TextureStagingBuffer
{
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    nvrhi::BufferHandle nvrhi_buffer;
    void* mapped = nullptr;
    VkDeviceSize capacity = 0;
    bool preferred_cached = false;
};

struct TextureStagingCache
{
    static constexpr std::array<VkDeviceSize, 4> capacities{
        256u * 1024u,
        1024u * 1024u,
        2u * 1024u * 1024u,
        8u * 1024u * 1024u,
    };
    std::array<TextureStagingBuffer, capacities.size()> idle;
};

enum class TextureConsumer : uint32_t
{
    Material = 1,
    Bindless = 2,
    UI = 4,
    Compute = 8,
    Environment = 16
};

// Keep staging and commands alive until the submission fence signals.
struct PendingTextureUpload
{
    TextureStagingBuffer staging;
    VkCommandBuffer command = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkImage image{};
    VkImageView view{};
    uint64_t generation{};
    VkPipelineStageFlags first_read{};
    uint32_t consumers{};
    bool prefetch{ true };
    UploadedTexture cancelled{};
    VkQueue copy_queue{};
    bool fence_after_copy{};
    uint64_t serial{};

    bool needs_host_wait(VkQueue graphics, VkQueue compute) const
    {
        if (prefetch)
            return false;
        // The post-copy barrier covers subsequent commands on the uploading queue.
        if (fence_after_copy || !copy_queue || copy_queue != graphics || !first_read)
            return true;
        return (first_read & VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT) && compute && compute != copy_queue;
    }

    bool matches(const UploadedTexture& texture) const
    {
        return generation && generation == texture.generation && image == texture.image && view == texture.view;
    }

    void request(TextureConsumer consumer, VkPipelineStageFlags stages, bool required)
    {
        consumers |= static_cast<uint32_t>(consumer);
        // Graphics and compute can be independent first readers on separate queues.
        first_read |= stages;
        if (required)
            prefetch = false;
    }
};

// Only publish a complete view after its copy has retired. A replacement
// must be newer than the live generation, even when native handles are reused.
inline bool texture_ready_for_publication(const UploadedTexture& candidate, const xr_vector<PendingTextureUpload>& pending, uint64_t live_generation = 0)
{
    if (!candidate.image || !candidate.view || candidate.generation <= live_generation)
        return false;
    for (const auto& upload : pending)
        if (upload.matches(candidate))
            return false;
    return true;
}

// Reused by one persistent dynamic image (currently each OGM frame slot).
// The staging allocation remains mapped and the command buffer/fence are
// recycled only after the previous copy has completed.
struct PersistentTextureUpload
{
    VkBuffer staging = VK_NULL_HANDLE;
    VkDeviceMemory staging_memory = VK_NULL_HANDLE;
    nvrhi::BufferHandle nvrhi_staging;
    void* mapped = nullptr;
    VkCommandBuffer command = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkDeviceSize capacity = 0;
    bool command_recorded = false;
    bool submitted = false;
    uint64_t serial{};
};

struct TextureUploadTimings
{
    double retire_ms{};
    double prepare_ms{};
    double submit_ms{};
    bool detailed{};
    double staging_ms{};
    double staging_write_ms{};
    double image_ms{};
    double commands_ms{};
    double view_ms{};
    double fence_ms{};
    bool staging_reused{};
    bool staging_preferred_cached{};
};

bool upload_texture(VkDevice device, VkQueue queue, VkCommandPool pool, const VkPhysicalDeviceMemoryProperties& memory_types, const TextureUploadDispatch& vk,
    const DdsTexture& source, UploadedTexture& result, xr_vector<PendingTextureUpload>& pending_uploads, ImageStateTracker& image_states, std::string& error,
    TextureUploadTimings* timings = nullptr);
// Replaces the base level of a persistent, GENERAL-layout UI image. The caller
// must only update an image whose previous frame-slot fence has completed.
bool update_texture_pixels(VkDevice device, VkQueue queue, VkCommandPool pool, const VkPhysicalDeviceMemoryProperties& memory_types,
    const TextureUploadDispatch& vk, const UploadedTexture& texture, uint32_t width, uint32_t height, const uint8_t* rgba, PersistentTextureUpload& upload,
    std::string& error);
void destroy_persistent_texture_upload(VkDevice device, VkCommandPool pool, const TextureUploadDispatch& vk, PersistentTextureUpload& upload);
VkResult retire_texture_copy(VkDevice device, VkCommandPool pool, const TextureUploadDispatch& vk, xr_vector<PendingTextureUpload>& pending,
    const UploadedTexture& texture);
void collect_completed_uploads(VkDevice device, VkCommandPool pool, const TextureUploadDispatch& vk, xr_vector<PendingTextureUpload>& pending_uploads);
VkResult prepare_texture_reads(VkDevice device, VkCommandPool pool, const TextureUploadDispatch& vk, xr_vector<PendingTextureUpload>& pending, VkQueue graphics,
    VkQueue compute);
bool wait_for_uploads(VkDevice device, VkCommandPool pool, const TextureUploadDispatch& vk, xr_vector<PendingTextureUpload>& pending_uploads);
void destroy_texture_staging_cache(VkDevice device, const TextureUploadDispatch& vk, TextureStagingCache& cache);
void destroy_texture(VkDevice device, const TextureUploadDispatch& vk, UploadedTexture& texture);
} // namespace xray::render::vulkan
