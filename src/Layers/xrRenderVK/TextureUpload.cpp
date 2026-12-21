#include "TextureUpload.h"
#include "CommandBarriers.h"
#include "UploadCommands.h"
#include "NvrhiSubpass.h"
#include "Common/Platform.hpp"
#include "xrCommon/xr_vector.h"
#if defined(XR_PLATFORM_ANDROID)
// This translation unit does not include the engine precompiled header.
// Keep the crash breadcrumbs available without pulling in engine globals.
extern void android_set_load_context(const char* context);
extern void android_set_vulkan_stage(const char* stage);
#endif

#include <algorithm>
#include <chrono>
#include <atomic>
#include <cstring>
#include <exception>
#include <limits>
#include <utility>

namespace xray::render::vulkan
{
namespace
{
uint32_t memory_index(const VkPhysicalDeviceMemoryProperties& types, uint32_t allowed, VkMemoryPropertyFlags required)
{
    for (uint32_t index = 0; index < types.memoryTypeCount; ++index)
        if ((allowed & (1u << index)) && (types.memoryTypes[index].propertyFlags & required) == required)
            return index;
    return VK_MAX_MEMORY_TYPES;
}

#if defined(XRAY_HAS_NVRHI_VULKAN)
nvrhi::Format nvrhi_format(VkFormat format)
{
    for (uint32_t i = 1; i < static_cast<uint32_t>(nvrhi::Format::COUNT); ++i)
    {
        const auto candidate = static_cast<nvrhi::Format>(i);
        if (nvrhi::vulkan::convertFormat(candidate) == format)
            return candidate;
    }
    return nvrhi::Format::UNKNOWN;
}

VkImage native_image(nvrhi::ITexture* texture)
{
    if (!texture)
        return VK_NULL_HANDLE;
    const nvrhi::Object object = texture->getNativeObject(nvrhi::ObjectTypes::VK_Image);
#    if defined(VK_USE_64_BIT_PTR_DEFINES) && VK_USE_64_BIT_PTR_DEFINES
    return static_cast<VkImage>(object.pointer);
#    else
    return static_cast<VkImage>(object.integer);
#    endif
}
#endif

VkBuffer native_buffer(nvrhi::IBuffer* buffer)
{
    if (!buffer)
        return VK_NULL_HANDLE;
    const nvrhi::Object object = buffer->getNativeObject(nvrhi::ObjectTypes::VK_Buffer);
#if defined(VK_USE_64_BIT_PTR_DEFINES) && VK_USE_64_BIT_PTR_DEFINES
    return static_cast<VkBuffer>(object.pointer);
#else
    return static_cast<VkBuffer>(object.integer);
#endif
}

bool nvrhi_buffer_is_host_coherent(VkBuffer buffer, VkDevice device, const VkPhysicalDeviceMemoryProperties& memory_types, const TextureUploadDispatch& vk)
{
    if (!buffer || !device || !vk.get_buffer_memory_requirements)
        return false;
    VkMemoryRequirements requirements{};
    vk.get_buffer_memory_requirements(device, buffer, &requirements);
    const uint32_t type = memory_index(memory_types, requirements.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
    return type != VK_MAX_MEMORY_TYPES && (memory_types.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
}

bool create_nvrhi_staging_buffer(nvrhi::IDevice* nvrhi_device, VkDevice device, const VkPhysicalDeviceMemoryProperties& memory_types,
    const TextureUploadDispatch& vk, VkDeviceSize size, const char* debug_name, nvrhi::BufferHandle& handle, VkBuffer& buffer, void*& mapped)
{
    handle = nullptr;
    buffer = VK_NULL_HANDLE;
    mapped = nullptr;
    if (!nvrhi_device || !device || !size)
        return false;

    try
    {
        nvrhi::BufferDesc desc{};
        desc.byteSize = size;
        desc.cpuAccess = nvrhi::CpuAccessMode::Write;
        desc.initialState = nvrhi::ResourceStates::CopySource;
        desc.keepInitialState = true;
        desc.debugName = debug_name;
        handle = nvrhi_device->createBuffer(desc);
        buffer = native_buffer(handle);
        if (!handle || !nvrhi_buffer_is_host_coherent(buffer, device, memory_types, vk))
        {
            handle = nullptr;
            buffer = VK_NULL_HANDLE;
            return false;
        }
        mapped = nvrhi_device->mapBuffer(handle, nvrhi::CpuAccessMode::Write);
        if (!mapped)
        {
            handle = nullptr;
            buffer = VK_NULL_HANDLE;
            return false;
        }
        return true;
    }
    catch (...)
    {
        if (handle && mapped)
            nvrhi_device->unmapBuffer(handle);
        handle = nullptr;
        buffer = VK_NULL_HANDLE;
        mapped = nullptr;
        return false;
    }
}

TextureStagingBuffer* staging_slot(TextureStagingCache* cache, VkDeviceSize size)
{
    if (!cache)
        return nullptr;
    const auto& capacities = TextureStagingCache::capacities;
    const auto capacity = std::lower_bound(capacities.begin(), capacities.end(), size);
    return capacity == capacities.end() ? nullptr : &cache->idle[capacity - capacities.begin()];
}

void unmap_staging(VkDevice device, const TextureUploadDispatch& vk, TextureStagingBuffer& staging)
{
    if (!staging.mapped)
        return;
    if (staging.nvrhi_buffer)
        vk.nvrhi_device->unmapBuffer(staging.nvrhi_buffer);
    else
        vk.unmap_memory(device, staging.memory);
    staging.mapped = nullptr;
}

void release_staging(VkDevice device, const TextureUploadDispatch& vk, TextureStagingBuffer& staging)
{
    unmap_staging(device, vk, staging);
    if (!staging.nvrhi_buffer && staging.buffer)
        vk.destroy_buffer(device, staging.buffer, nullptr);
    if (staging.memory)
        vk.free_memory(device, staging.memory, nullptr);
    staging = {};
}

constexpr VkMemoryPropertyFlags coherent_staging = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
constexpr VkMemoryPropertyFlags cached_staging = coherent_staging | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;

const char* allocate_native_staging(VkDevice device, const TextureUploadDispatch& vk, const VkPhysicalDeviceMemoryProperties& memory_types, VkDeviceSize bytes,
    VkMemoryPropertyFlags properties, TextureStagingBuffer& staging)
{
    VkBufferCreateInfo buffer_info{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
    buffer_info.size = bytes;
    buffer_info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vk.create_buffer(device, &buffer_info, nullptr, &staging.buffer) != VK_SUCCESS)
        return "Vulkan staging buffer creation failed";
    VkMemoryRequirements requirements{};
    vk.get_buffer_memory_requirements(device, staging.buffer, &requirements);
    const uint32_t type = memory_index(memory_types, requirements.memoryTypeBits, properties);
    if (type == VK_MAX_MEMORY_TYPES)
        return "Vulkan staging memory type is unavailable";
    VkMemoryAllocateInfo allocate{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
    allocate.allocationSize = requirements.size;
    allocate.memoryTypeIndex = type;
    if (vk.allocate_memory(device, &allocate, nullptr, &staging.memory) != VK_SUCCESS ||
        vk.bind_buffer_memory(device, staging.buffer, staging.memory, 0) != VK_SUCCESS)
        return "Vulkan staging memory allocation failed";
    if (vk.map_memory(device, staging.memory, 0, bytes, 0, &staging.mapped) != VK_SUCCESS)
        return "Vulkan staging memory mapping failed";
    return nullptr;
}

void release_upload(VkDevice device, VkCommandPool pool, const TextureUploadDispatch& vk, PendingTextureUpload& upload, bool completed = false)
{
    if (upload.fence)
        vk.destroy_fence(device, upload.fence, nullptr);
    if (upload.command)
        vk.free_command_buffers(device, pool, 1, &upload.command);
    if (upload.cancelled.image)
        destroy_texture(device, vk, upload.cancelled);
    auto* slot = completed && upload.staging.mapped ? staging_slot(vk.staging_cache, upload.staging.capacity) : nullptr;
    if (slot && upload.staging.capacity > slot->capacity)
    {
        release_staging(device, vk, *slot);
        *slot = std::move(upload.staging);
    }
    else
        release_staging(device, vk, upload.staging);
    upload = {};
}

void lose_uploads(VkDevice device, VkCommandPool pool, const TextureUploadDispatch& vk, xr_vector<PendingTextureUpload>& pending)
{
    vk.device_lost = true;
    for (auto& upload : pending)
        release_upload(device, pool, vk, upload);
    pending.clear();
}
} // namespace

void destroy_texture_staging_cache(VkDevice device, const TextureUploadDispatch& vk, TextureStagingCache& cache)
{
    for (auto& staging : cache.idle)
        release_staging(device, vk, staging);
}

void destroy_texture(VkDevice device, const TextureUploadDispatch& vk, UploadedTexture& texture)
{
    if (texture.view)
        vk.destroy_image_view(device, texture.view, nullptr);
    if (texture.nvrhi_texture)
    {
        texture.nvrhi_texture = nullptr;
    }
    else
    {
        if (texture.image)
            vk.destroy_image(device, texture.image, nullptr);
        if (texture.memory)
            vk.free_memory(device, texture.memory, nullptr);
    }
    texture = {};
}

bool upload_texture(VkDevice device, VkQueue queue, VkCommandPool pool, const VkPhysicalDeviceMemoryProperties& memory_types, const TextureUploadDispatch& vk,
    const DdsTexture& source, UploadedTexture& result, xr_vector<PendingTextureUpload>& pending_uploads, ImageStateTracker& image_states, std::string& error,
    TextureUploadTimings* timings)
{
    using Clock = std::chrono::steady_clock;
    const auto retire_begin = timings ? Clock::now() : Clock::time_point{};
    collect_completed_uploads(device, pool, vk, pending_uploads);
    result = {};
    if (vk.device_lost)
    {
        error = "Vulkan device lost during texture upload";
        return false;
    }
    if (source.format == VK_FORMAT_UNDEFINED ||
        source.pixels.empty() ||
        source.copies.empty() ||
        !source.mip_levels ||
        !source.extent.width ||
        !source.extent.height ||
        !source.extent.depth ||
        !source.layers ||
        (source.cube && (source.layers < 6 || source.layers % 6 != 0)) ||
        (source.volume && (source.cube || source.layers != 1)) ||
        (!source.volume && source.extent.depth != 1))
    {
        error = "texture data is empty";
        return false;
    }
    if (!vk.get_image_memory_requirements)
    {
        error = "Vulkan image memory requirements procedure is unavailable";
        return false;
    }

    // Each outstanding copy owns host-visible staging memory and a command
    // buffer. A level can request hundreds of DDS files before the GPU retires
    // them; bound both the number of submissions and their total staging size.
    constexpr size_t max_pending_uploads = 8;
    constexpr VkDeviceSize max_pending_bytes = 32u * 1024u * 1024u;
    VkDeviceSize pending_bytes = 0;
    for (const auto& entry : pending_uploads)
        pending_bytes += entry.staging.capacity;
    const VkDeviceSize source_bytes = source.pixels.size();
    auto* idle_staging = staging_slot(vk.staging_cache, source_bytes);
    const auto staging_capacity = [idle_staging, source_bytes]
    {
        return idle_staging ? std::max(source_bytes, idle_staging->capacity) : source_bytes;
    };
    VkDeviceSize next_bytes = staging_capacity();
    while (!pending_uploads.empty() &&
        (pending_uploads.size() >= max_pending_uploads || next_bytes > max_pending_bytes || pending_bytes > max_pending_bytes - next_bytes))
    {
#if defined(XR_PLATFORM_ANDROID)
        android_set_load_context("vulkan texture: waiting for staging memory");
#endif
        PendingTextureUpload& oldest = pending_uploads.front();
        const VkResult waited = wait_upload(device, vk, oldest);
        if (waited != VK_SUCCESS)
        {
            if (waited == VK_ERROR_DEVICE_LOST)
                lose_uploads(device, pool, vk, pending_uploads);
            error = "Vulkan texture upload fence wait failed: " + std::to_string(waited);
            return false;
        }
        pending_bytes -= oldest.staging.capacity;
        release_upload(device, pool, vk, oldest, true);
        pending_uploads.erase(pending_uploads.begin());
        next_bytes = staging_capacity();
    }
    const auto prepare_begin = timings ? Clock::now() : Clock::time_point{};
    if (timings)
        timings->retire_ms = std::chrono::duration<double, std::milli>(prepare_begin - retire_begin).count();
    const bool detailed = timings && timings->detailed;
    const auto sample_time = [detailed]
    {
        return detailed ? Clock::now() : Clock::time_point{};
    };

    PendingTextureUpload upload;
    auto& staging = upload.staging;
    auto cleanup = [&]
    {
        release_upload(device, pool, vk, upload);
    };
    auto fail = [&](const char* why)
    {
        error = why;
        cleanup();
        if (result.image)
            image_states.forget_image(result.image);
        destroy_texture(device, vk, result);
        return false;
    };

    const bool reused_staging = idle_staging && idle_staging->capacity >= source_bytes;
    if (reused_staging)
        staging = std::exchange(*idle_staging, {});
    else
    {
        // The staging cache is used for Android DDS uploads. Prefer a cached
        // coherent mapping for CPU writes when the buffer's memory mask allows it.
        if (idle_staging && memory_index(memory_types, UINT32_MAX, cached_staging) != VK_MAX_MEMORY_TYPES)
        {
            if (allocate_native_staging(device, vk, memory_types, next_bytes, cached_staging, staging))
                release_staging(device, vk, staging);
            else
                staging.preferred_cached = true;
        }
        if (!staging.buffer &&
            !create_nvrhi_staging_buffer(vk.nvrhi_device, device, memory_types, vk, next_bytes, "xrRenderVK DDS upload staging", staging.nvrhi_buffer,
                staging.buffer, staging.mapped))
        {
            if (const char* reason = allocate_native_staging(device, vk, memory_types, next_bytes, coherent_staging, staging))
                return fail(reason);
        }
    }
    staging.capacity = next_bytes;
    const auto write_begin = sample_time();
    std::memcpy(staging.mapped, source.pixels.data(), source.pixels.size());
    const auto write_end = sample_time();
    if (!idle_staging)
        unmap_staging(device, vk, staging);

    const auto staging_ready = sample_time();
    VkImageCreateInfo image_info{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
    image_info.imageType = source.volume ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D;
    image_info.format = source.format;
    image_info.extent = source.extent;
    image_info.mipLevels = source.mip_levels;
    image_info.arrayLayers = source.volume ? 1 : source.layers;
    image_info.flags = source.cube ? VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT : 0;
    image_info.samples = VK_SAMPLE_COUNT_1_BIT;
    image_info.tiling = VK_IMAGE_TILING_OPTIMAL;
    image_info.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    image_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    image_info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
#if defined(XRAY_HAS_NVRHI_VULKAN)
    const nvrhi::Format format = nvrhi_format(source.format);
    if (vk.nvrhi_device && format != nvrhi::Format::UNKNOWN)
    {
        nvrhi::TextureDesc texture_desc{};
        texture_desc.width = source.extent.width;
        texture_desc.height = source.extent.height;
        texture_desc.depth = source.extent.depth;
        texture_desc.arraySize = source.volume ? 1 : source.layers;
        texture_desc.mipLevels = source.mip_levels;
        texture_desc.sampleCount = 1;
        texture_desc.format = format;
        texture_desc.dimension = source.volume ? nvrhi::TextureDimension::Texture3D :
            source.cube                        ? (source.layers > 6 ? nvrhi::TextureDimension::TextureCubeArray : nvrhi::TextureDimension::TextureCube) :
            source.layers > 1                  ? nvrhi::TextureDimension::Texture2DArray :
                                                 nvrhi::TextureDimension::Texture2D;
        texture_desc.isShaderResource = true;
        texture_desc.debugName = "xrRenderVK game DDS";
        try
        {
            result.nvrhi_texture = vk.nvrhi_device->createTexture(texture_desc);
            if (result.nvrhi_texture)
                result.image = native_image(result.nvrhi_texture);
            if (!result.image)
                result.nvrhi_texture = nullptr;
        }
        catch (const std::exception&)
        {
            result.nvrhi_texture = nullptr;
        }
        catch (...)
        {
            result.nvrhi_texture = nullptr;
        }
    }
#endif
    if (!result.image && vk.create_image(device, &image_info, nullptr, &result.image) != VK_SUCCESS)
        return fail("Vulkan texture image creation failed");
    VkMemoryRequirements requirements{};
    vk.get_image_memory_requirements(device, result.image, &requirements);
    result.required_bytes = requirements.size;
    if (result.nvrhi_texture)
    {
        // NVRHI owns the allocation. Attribute it only if all compatible
        // device-local memory types point at the same heap.
        for (uint32_t i = 0; i < memory_types.memoryTypeCount; ++i)
        {
            const auto& type = memory_types.memoryTypes[i];
            if (!(requirements.memoryTypeBits & (1u << i)) || !(type.propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
                continue;
            if (result.heap != VK_MAX_MEMORY_HEAPS && result.heap != type.heapIndex)
            {
                result.heap = VK_MAX_MEMORY_HEAPS;
                break;
            }
            result.heap = type.heapIndex;
        }
    }
    VkImageSubresourceRange image_range{};
    image_range.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    image_range.levelCount = source.mip_levels;
    image_range.layerCount = source.layers;
    if (!result.nvrhi_texture)
    {
        VkMemoryAllocateInfo allocate{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
        uint32_t image_type = memory_index(memory_types, requirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (image_type == VK_MAX_MEMORY_TYPES)
            image_type = memory_index(memory_types, requirements.memoryTypeBits, 0);
        if (image_type == VK_MAX_MEMORY_TYPES)
            return fail("Vulkan texture memory type is unavailable");
        allocate.allocationSize = requirements.size;
        allocate.memoryTypeIndex = image_type;
        result.heap = memory_types.memoryTypes[image_type].heapIndex;
        if (vk.allocate_memory(device, &allocate, nullptr, &result.memory) != VK_SUCCESS ||
            vk.bind_image_memory(device, result.image, result.memory, 0) != VK_SUCCESS)
            return fail("Vulkan texture image memory allocation failed");
    }

    const auto image_ready = sample_time();
    UploadCommands commands;
    VkCommandBuffer command{};
    if (!commands.begin(device, queue, pool, vk, upload.command, command))
        return fail("Vulkan upload command recording failed");
#if defined(XRAY_HAS_NVRHI_VULKAN)
    const bool managed = commands.list() && result.nvrhi_texture;
#else
    constexpr bool managed = false;
#endif
    if (!image_states.register_image(result.image, image_range, managed ? ImageUse::TransferDestinationGeneral : ImageUse::Undefined, error))
    {
        cleanup();
        destroy_texture(device, vk, result);
        return false;
    }
#if defined(XRAY_HAS_NVRHI_VULKAN)
    if (managed)
    {
        nvrhi::vulkan::uploadGeneralTexture(*commands.list(), *result.nvrhi_texture, staging.nvrhi_buffer.Get(), staging.buffer,
            static_cast<uint32_t>(source.copies.size()), source.copies.data(), nvrhi::vulkan::TextureUploadMode::Initialize, vk.fence_after_copy);
    }
    else
#endif
    {
        const ImageStateDispatch image_state_dispatch{ vk.cmd_pipeline_barrier };
#if defined(XR_PLATFORM_ANDROID)
        android_set_load_context("vulkan texture: undefined -> general for transfer");
#endif
        if (!image_states.transition(command, result.image, ImageUse::TransferDestinationGeneral, image_state_dispatch, error))
        {
            cleanup();
            image_states.forget_image(result.image);
            destroy_texture(device, vk, result);
            return false;
        }
        vk.cmd_copy_buffer_to_image(command, staging.buffer, result.image, VK_IMAGE_LAYOUT_GENERAL, static_cast<uint32_t>(source.copies.size()),
            source.copies.data());
#if defined(XR_PLATFORM_ANDROID)
        android_set_vulkan_stage("texture transfer write to shader read");
        android_set_load_context("vulkan texture: transfer write -> shader read in general layout");
#endif
        // Keep immutable game textures in GENERAL. The affected Adreno driver
        // faults here even for a memory-only barrier. Complete the copy fences
        // before any draw samples the image: either here or at the owner's frame
        // boundary. This makes writes visible to later submissions. Other drivers
        // retain the asynchronous upload and explicit memory barrier.
        if (!vk.fence_after_copy)
        {
            VkMemoryBarrier ready{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
            ready.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            ready.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            // Immutable textures also feed compute passes, including material resolve.
            rhi_commands::barriers(vk.cmd_pipeline_barrier, command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &ready, 0,
                nullptr, 0, nullptr);
        }
    }
    const VkResult ended = commands.end(vk, command);
    if (ended != VK_SUCCESS)
    {
        const std::string reason = "Vulkan upload command finalization failed: " + std::to_string(ended);
        return fail(reason.c_str());
    }

    const auto commands_ready = sample_time();
    VkImageViewCreateInfo view_info{ VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
    view_info.image = result.image;
    view_info.viewType = source.volume ? VK_IMAGE_VIEW_TYPE_3D :
        source.cube                    ? (source.layers > 6 ? VK_IMAGE_VIEW_TYPE_CUBE_ARRAY : VK_IMAGE_VIEW_TYPE_CUBE) :
        source.layers > 1              ? VK_IMAGE_VIEW_TYPE_2D_ARRAY :
                                         VK_IMAGE_VIEW_TYPE_2D;
    view_info.format = source.format;
    view_info.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    view_info.subresourceRange.levelCount = image_info.mipLevels;
    view_info.subresourceRange.layerCount = source.layers;
    if (vk.create_image_view(device, &view_info, nullptr, &result.view) != VK_SUCCESS || !result.view)
        return fail("Vulkan texture view creation failed");

    static std::atomic<uint64_t> next_generation{ 1 };
    result.mips = {
        source.source_width ? source.source_width : source.extent.width, source.source_height ? source.source_height : source.extent.height,
        { source.first_mip, source.first_mip + source.mip_levels }
    };
    upload.generation = result.generation = next_generation.fetch_add(1, std::memory_order_relaxed);
    upload.copy_queue = queue;
    upload.fence_after_copy = vk.fence_after_copy;
    upload.image = result.image;
    upload.view = result.view;
    const auto view_ready = sample_time();
    VkFenceCreateInfo fence_info{ VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    if (!commands.list() && vk.create_fence(device, &fence_info, nullptr, &upload.fence) != VK_SUCCESS)
        return fail("Vulkan upload fence creation failed");
    try
    {
        if (pending_uploads.size() == pending_uploads.max_size())
            return fail("Vulkan pending upload queue is full");
        if (pending_uploads.size() == pending_uploads.capacity())
        {
            const size_t capacity = pending_uploads.capacity();
            const size_t next = capacity > pending_uploads.max_size() / 2 ? capacity + 1 : capacity ? capacity * 2 : 1;
            pending_uploads.reserve(next);
        }
    }
    catch (...)
    {
        return fail("Vulkan pending upload queue allocation failed");
    }
#if defined(XR_PLATFORM_ANDROID)
    android_set_vulkan_stage("texture upload queue submit");
    android_set_load_context("vulkan texture: queue submit");
#endif
    const auto submit_begin = timings ? Clock::now() : Clock::time_point{};
    const auto submitted = commands.submit(queue, vk, command, upload.fence, upload.serial);
    if (timings)
    {
        timings->prepare_ms = std::chrono::duration<double, std::milli>(submit_begin - prepare_begin).count();
        timings->submit_ms = std::chrono::duration<double, std::milli>(Clock::now() - submit_begin).count();
    }
    if (detailed)
    {
        using Milliseconds = std::chrono::duration<double, std::milli>;
        timings->staging_ms = Milliseconds(staging_ready - prepare_begin).count();
        timings->staging_write_ms = Milliseconds(write_end - write_begin).count();
        timings->image_ms = Milliseconds(image_ready - staging_ready).count();
        timings->commands_ms = Milliseconds(commands_ready - image_ready).count();
        timings->view_ms = Milliseconds(view_ready - commands_ready).count();
        timings->fence_ms = Milliseconds(submit_begin - view_ready).count();
        timings->staging_reused = reused_staging;
        timings->staging_preferred_cached = staging.preferred_cached;
    }
    if (submitted == VK_ERROR_DEVICE_LOST)
        lose_uploads(device, pool, vk, pending_uploads);
    if (submitted != VK_SUCCESS)
        return fail("Vulkan texture upload submission failed");
#if defined(XR_PLATFORM_ANDROID)
    android_set_vulkan_stage(nullptr);
    android_set_load_context(nullptr);
#endif
    if (vk.fence_after_copy && !vk.defer_fence_wait)
    {
#if defined(XR_PLATFORM_ANDROID)
        android_set_vulkan_stage("texture upload fence wait");
        android_set_load_context("vulkan texture: waiting for copy fence");
#endif
        const VkResult waited = wait_upload(device, vk, upload);
        if (waited != VK_SUCCESS)
        {
            error = "Vulkan texture copy fence wait failed: " + std::to_string(waited);
            // The caller cannot publish this image. Both sides of the submitted
            // copy must stay alive until its fence signals or the device is lost.
            image_states.forget_image(result.image);
            upload.cancelled = std::exchange(result, {});
            pending_uploads.push_back(upload);
            if (waited == VK_ERROR_DEVICE_LOST)
                lose_uploads(device, pool, vk, pending_uploads);
            return false;
        }
#if defined(XR_PLATFORM_ANDROID)
        android_set_vulkan_stage(nullptr);
        android_set_load_context(nullptr);
#endif
        release_upload(device, pool, vk, upload, true);
        error.clear();
        return true;
    }
    pending_uploads.push_back(upload);
    upload = {};
    error.clear();
    return true;
}

bool update_texture_pixels(VkDevice device, VkQueue queue, VkCommandPool pool, const VkPhysicalDeviceMemoryProperties& memory_types,
    const TextureUploadDispatch& vk, const UploadedTexture& texture, uint32_t width, uint32_t height, const uint8_t* rgba, PersistentTextureUpload& upload,
    std::string& error)
{
    const VkImage image = texture.image;
    if (!device ||
        !queue ||
        !pool ||
        !image ||
        !rgba ||
        !width ||
        !height ||
        width > std::numeric_limits<size_t>::max() / 4 / height ||
        !vk.create_buffer ||
        !vk.destroy_buffer ||
        !vk.get_buffer_memory_requirements ||
        !vk.allocate_memory ||
        !vk.free_memory ||
        !vk.bind_buffer_memory ||
        !vk.map_memory ||
        !vk.unmap_memory ||
        !vk.allocate_command_buffers ||
        !vk.free_command_buffers ||
        !vk.reset_command_buffer ||
        !vk.begin_command_buffer ||
        !vk.end_command_buffer ||
        !vk.cmd_pipeline_barrier ||
        !vk.cmd_copy_buffer_to_image ||
        !vk.create_fence ||
        !vk.destroy_fence ||
        !vk.get_fence_status ||
        !vk.reset_fences ||
        !vk.queue_submit ||
        !vk.wait_for_fences)
    {
        error = "invalid persistent Vulkan texture update";
        return false;
    }
    const VkDeviceSize bytes = VkDeviceSize(width) * height * 4;
    constexpr VkDeviceSize max_staging_bytes = 32u * 1024u * 1024u;
    if (bytes > max_staging_bytes)
    {
        error = "persistent Vulkan texture update exceeds the per-image staging budget";
        return false;
    }

    const auto wait_for_previous = [&]() -> bool
    {
        if (!upload.submitted)
            return true;
        UploadPoll poll;
        VkResult completed = poll.status(device, vk, upload);
        if (completed == VK_NOT_READY)
            completed = wait_upload(device, vk, upload);
        if (completed != VK_SUCCESS)
        {
            error = "persistent Vulkan texture update fence wait failed: " + std::to_string(completed);
            return false;
        }
        upload.submitted = false;
        return true;
    };

    const bool tracked = vk.timeline.owner && queue == vk.timeline.queue;
    const bool complete = upload.staging &&
        (upload.staging_memory || upload.nvrhi_staging) &&
        upload.mapped &&
        (tracked ? !upload.command && !upload.fence : upload.command && upload.fence) &&
        upload.capacity >= bytes;
    if (!complete)
    {
        if (!wait_for_previous())
            return false;
        destroy_persistent_texture_upload(device, pool, vk, upload);

        const bool use_nvrhi_staging = create_nvrhi_staging_buffer(vk.nvrhi_device, device, memory_types, vk, bytes, "xrRenderVK OGM frame staging",
            upload.nvrhi_staging, upload.staging, upload.mapped);
        if (!use_nvrhi_staging)
        {
            VkBufferCreateInfo buffer_info{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
            buffer_info.size = bytes;
            buffer_info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
            buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            if (vk.create_buffer(device, &buffer_info, nullptr, &upload.staging) != VK_SUCCESS)
            {
                error = "persistent Vulkan texture staging buffer creation failed";
                destroy_persistent_texture_upload(device, pool, vk, upload);
                return false;
            }
            VkMemoryRequirements requirements{};
            vk.get_buffer_memory_requirements(device, upload.staging, &requirements);
            const uint32_t staging_type =
                memory_index(memory_types, requirements.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
            if (staging_type == VK_MAX_MEMORY_TYPES)
            {
                error = "persistent Vulkan texture update needs host-visible coherent memory";
                destroy_persistent_texture_upload(device, pool, vk, upload);
                return false;
            }
            VkMemoryAllocateInfo allocation{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
            allocation.allocationSize = requirements.size;
            allocation.memoryTypeIndex = staging_type;
            if (vk.allocate_memory(device, &allocation, nullptr, &upload.staging_memory) != VK_SUCCESS ||
                vk.bind_buffer_memory(device, upload.staging, upload.staging_memory, 0) != VK_SUCCESS)
            {
                error = "persistent Vulkan texture staging allocation failed";
                destroy_persistent_texture_upload(device, pool, vk, upload);
                return false;
            }
            if (vk.map_memory(device, upload.staging_memory, 0, requirements.size, 0, &upload.mapped) != VK_SUCCESS)
            {
                error = "persistent Vulkan texture staging map failed";
                upload.mapped = nullptr;
                destroy_persistent_texture_upload(device, pool, vk, upload);
                return false;
            }
        }

        VkFenceCreateInfo fence_info{ VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
        if (!tracked && vk.create_fence(device, &fence_info, nullptr, &upload.fence) != VK_SUCCESS)
        {
            error = "persistent Vulkan texture update fence creation failed";
            destroy_persistent_texture_upload(device, pool, vk, upload);
            return false;
        }
        upload.capacity = bytes;
    }

    if (!wait_for_previous())
        return false;
    if (upload.command_recorded)
    {
        const VkResult reset = vk.reset_command_buffer(upload.command, 0);
        if (reset != VK_SUCCESS)
        {
            error = "persistent Vulkan texture update command reset failed: " + std::to_string(reset);
            return false;
        }
        upload.command_recorded = false;
    }
    std::memcpy(upload.mapped, rgba, static_cast<size_t>(bytes));
    UploadCommands commands;
    VkCommandBuffer command{};
    const bool began = commands.begin(device, queue, pool, vk, upload.command, command);
    upload.command_recorded = upload.command != VK_NULL_HANDLE;
    if (!began)
    {
        error = "persistent Vulkan texture update command recording failed";
        return false;
    }

    VkBufferImageCopy copy{};
    copy.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
    copy.imageExtent = { width, height, 1 };
#if defined(XRAY_HAS_NVRHI_VULKAN)
    if (commands.list() && texture.nvrhi_texture)
    {
        nvrhi::vulkan::uploadGeneralTexture(*commands.list(), *texture.nvrhi_texture, upload.nvrhi_staging.Get(), upload.staging, 1, &copy,
            nvrhi::vulkan::TextureUploadMode::ReplaceBase, vk.fence_after_copy);
    }
    else
#endif
    {
        VkImageMemoryBarrier to_transfer{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER };
        to_transfer.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
        to_transfer.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        to_transfer.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        to_transfer.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        to_transfer.srcQueueFamilyIndex = to_transfer.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_transfer.image = image;
        to_transfer.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        rhi_commands::barriers(vk.cmd_pipeline_barrier, command, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
            nullptr, 1, &to_transfer);
        vk.cmd_copy_buffer_to_image(command, upload.staging, image, VK_IMAGE_LAYOUT_GENERAL, 1, &copy);
        if (!vk.fence_after_copy)
        {
            VkImageMemoryBarrier to_sample{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER };
            to_sample.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            to_sample.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            to_sample.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
            to_sample.newLayout = VK_IMAGE_LAYOUT_GENERAL;
            to_sample.srcQueueFamilyIndex = to_sample.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            to_sample.image = image;
            to_sample.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
            rhi_commands::barriers(vk.cmd_pipeline_barrier, command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0,
                nullptr, 1, &to_sample);
        }
    }
    const VkResult ended = commands.end(vk, command);
    if (ended != VK_SUCCESS)
    {
        error = "persistent Vulkan texture update command finalization failed: " + std::to_string(ended);
        return false;
    }
    if (!tracked && vk.reset_fences(device, 1, &upload.fence) != VK_SUCCESS)
    {
        error = "persistent Vulkan texture update fence reset failed";
        return false;
    }
    const VkResult submitted = commands.submit(queue, vk, command, upload.fence, upload.serial);
    if (submitted != VK_SUCCESS)
    {
        error = "persistent Vulkan texture update submission failed: " + std::to_string(submitted);
        return false;
    }
    upload.submitted = true;
    if (vk.fence_after_copy)
    {
        const VkResult waited = wait_upload(device, vk, upload);
        if (waited != VK_SUCCESS)
        {
            error = "persistent Vulkan texture copy fence wait failed: " + std::to_string(waited);
            return false;
        }
        upload.submitted = false;
    }
    error.clear();
    return true;
}

void destroy_persistent_texture_upload(VkDevice device, VkCommandPool pool, const TextureUploadDispatch& vk, PersistentTextureUpload& upload)
{
    const bool nvrhi_owned_staging = bool(upload.nvrhi_staging);
    if (upload.nvrhi_staging)
    {
        if (upload.mapped && vk.nvrhi_device)
            vk.nvrhi_device->unmapBuffer(upload.nvrhi_staging);
        upload.nvrhi_staging = nullptr;
    }
    else if (upload.mapped && upload.staging_memory && vk.unmap_memory)
        vk.unmap_memory(device, upload.staging_memory);
    if (upload.command && vk.free_command_buffers)
        vk.free_command_buffers(device, pool, 1, &upload.command);
    if (upload.fence && vk.destroy_fence)
        vk.destroy_fence(device, upload.fence, nullptr);
    if (!nvrhi_owned_staging && upload.staging && vk.destroy_buffer)
        vk.destroy_buffer(device, upload.staging, nullptr);
    if (upload.staging_memory && vk.free_memory)
        vk.free_memory(device, upload.staging_memory, nullptr);
    upload = {};
}

VkResult retire_texture_copy(VkDevice device, VkCommandPool pool, const TextureUploadDispatch& vk, xr_vector<PendingTextureUpload>& pending,
    const UploadedTexture& texture)
{
    if (vk.device_lost)
        return VK_ERROR_DEVICE_LOST;
    for (auto it = pending.begin(); it != pending.end(); ++it)
    {
        if (!it->matches(texture))
            continue;
        const auto result = wait_upload(device, vk, *it);
        if (result == VK_ERROR_DEVICE_LOST)
            lose_uploads(device, pool, vk, pending);
        else if (result == VK_SUCCESS)
        {
            release_upload(device, pool, vk, *it, true);
            pending.erase(it);
        }
        return result;
    }
    return VK_SUCCESS;
}

void collect_completed_uploads(VkDevice device, VkCommandPool pool, const TextureUploadDispatch& vk, xr_vector<PendingTextureUpload>& pending_uploads)
{
    UploadPoll poll;
    auto it = pending_uploads.begin();
    while (it != pending_uploads.end())
    {
        const auto status = poll.status(device, vk, *it);
        if (status == VK_ERROR_DEVICE_LOST)
        {
            lose_uploads(device, pool, vk, pending_uploads);
            return;
        }
        if (status == VK_SUCCESS)
        {
            release_upload(device, pool, vk, *it, true);
            it = pending_uploads.erase(it);
        }
        else
            ++it;
    }
}

VkResult prepare_texture_reads(VkDevice device, VkCommandPool pool, const TextureUploadDispatch& vk, xr_vector<PendingTextureUpload>& pending, VkQueue graphics,
    VkQueue compute)
{
    if (vk.device_lost)
        return VK_ERROR_DEVICE_LOST;
    const auto result = wait_upload_batch(device, vk, pending,
        [&](const PendingTextureUpload& upload)
        {
            return upload.needs_host_wait(graphics, compute);
        });
    if (result == VK_ERROR_DEVICE_LOST)
        lose_uploads(device, pool, vk, pending);
    if (result != VK_SUCCESS)
        return result;
    for (auto it = pending.begin(); it != pending.end();)
    {
        if (it->needs_host_wait(graphics, compute))
        {
            release_upload(device, pool, vk, *it, true);
            it = pending.erase(it);
        }
        else
            ++it;
    }
    return result;
}

bool wait_for_uploads(VkDevice device, VkCommandPool pool, const TextureUploadDispatch& vk, xr_vector<PendingTextureUpload>& pending_uploads)
{
    if (pending_uploads.empty())
        return !vk.device_lost;
    const VkResult waited = wait_upload_batch(device, vk, pending_uploads,
        [](const PendingTextureUpload&)
        {
            return true;
        });
    const bool device_lost = waited == VK_ERROR_DEVICE_LOST;
    if (device_lost)
        vk.device_lost = true;
    if (waited != VK_SUCCESS && !device_lost)
        return false;
    for (auto& upload : pending_uploads)
        release_upload(device, pool, vk, upload, !device_lost);
    pending_uploads.clear();
    return !device_lost;
}
} // namespace xray::render::vulkan
