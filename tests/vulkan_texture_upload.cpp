#include "vulkan_mock_device.h"
#include "xrCommon/xr_vector.h"
#include <iostream>

namespace
{
unsigned waits{}, waited_fences{};
bool reject_cached_staging{};
VkResult fence_status = VK_NOT_READY;

VkResult VKAPI_PTR poll_copy(VkDevice, VkFence)
{
    return fence_status;
}

VkResult VKAPI_PTR fail_wait(VkDevice, uint32_t, const VkFence*, VkBool32, uint64_t)
{
    return VK_ERROR_OUT_OF_HOST_MEMORY;
}

VkResult VKAPI_PTR pending_fence(VkDevice, VkFence)
{
    return VK_NOT_READY;
}

VkResult VKAPI_PTR wait_batch(VkDevice, uint32_t count, const VkFence* fences, VkBool32 all, uint64_t)
{
    assert(count && fences && all);
    ++waits;
    waited_fences += count;
    return VK_SUCCESS;
}

void VKAPI_PTR staging_requirements(VkDevice device, VkBuffer buffer, VkMemoryRequirements* requirements)
{
    vk_mock::requirements(device, buffer, requirements);
    requirements->memoryTypeBits |= 2;
}

VkResult VKAPI_PTR allocate_staging(VkDevice device, const VkMemoryAllocateInfo* info, const VkAllocationCallbacks* callbacks, VkDeviceMemory* memory)
{
    if (reject_cached_staging && info->memoryTypeIndex == 1)
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    return vk_mock::allocate(device, info, callbacks, memory);
}
} // namespace

int main()
{
    const auto device = vk_mock::handle<VkDevice>(1);
    const auto queue = vk_mock::handle<VkQueue>(2);
    const auto pool = vk_mock::handle<VkCommandPool>(3);
    VkPhysicalDeviceMemoryProperties memory{};
    memory.memoryTypeCount = 1;
    memory.memoryTypes[0].propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    DdsTexture data;
    data.format = VK_FORMAT_R8G8B8A8_UNORM;
    data.extent = { 2, 2, 1 };
    data.mip_levels = 1;
    data.pixels.resize(16, 255);
    VkBufferImageCopy copy{};
    copy.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
    copy.imageExtent = { 2, 2, 1 };
    data.copies.push_back(copy);
    for (auto terminal : { VK_SUCCESS, VK_ERROR_DEVICE_LOST })
    {
        auto vk = vk_mock::texture_dispatch();
        vk.fence_after_copy = true;
        vk.defer_fence_wait = false;
        vk.get_fence_status = poll_copy;
        vk.wait_for_fences = fail_wait;
        xr_vector<PendingTextureUpload> pending;
        ImageStateTracker states;
        UploadedTexture texture{};
        std::string error;
        const auto destroyed = vk_mock::images_destroyed;
        fence_status = VK_NOT_READY;
        assert(!upload_texture(device, queue, pool, memory, vk, data, texture, pending, states, error));
        assert(!texture.image && !texture.view && pending.size() == 1 && pending.front().cancelled.image);
        collect_completed_uploads(device, pool, vk, pending);
        assert(pending.size() == 1 && vk_mock::images_destroyed == destroyed);
        fence_status = terminal;
        collect_completed_uploads(device, pool, vk, pending);
        collect_completed_uploads(device, pool, vk, pending);
        assert(pending.empty() && vk_mock::images_destroyed == destroyed + 1);
        assert(prepare_texture_reads(device, pool, vk, pending, queue, queue) == terminal);
        assert(wait_for_uploads(device, pool, vk, pending) == (terminal == VK_SUCCESS));
    }
    data.source_width = 8;
    data.source_height = 8;
    data.first_mip = 2;
    for (bool deferred : { false, true })
    {
        waits = waited_fences = 0;
        auto vk = vk_mock::texture_dispatch();
        vk.fence_after_copy = true;
        vk.defer_fence_wait = deferred;
        vk.get_fence_status = pending_fence;
        vk.wait_for_fences = wait_batch;
        xr_vector<PendingTextureUpload> pending;
        ImageStateTracker states;
        std::string error;
        std::array<UploadedTexture, 4> textures;
        for (auto& texture : textures)
            assert(upload_texture(device, queue, pool, memory, vk, data, texture, pending, states, error));
        for (const auto& texture : textures)
            assert(texture.heap == memory.memoryTypes[0].heapIndex &&
                texture.mips.width == 8 &&
                texture.mips.height == 8 &&
                texture.mips.resident.first == 2 &&
                texture.mips.resident.end == 3);
        assert(waits == (deferred ? 0u : 4u) && pending.size() == (deferred ? 4u : 0u));
        if (deferred)
        {
            for (size_t i = 0; i < pending.size(); ++i)
            {
                assert(pending[i].matches(textures[i]) && pending[i].prefetch);
                auto stale = textures[i];
                stale.generation = textures[(i + 1) % textures.size()].generation;
                assert(!pending[i].matches(stale));
            }
            pending[0].request(TextureConsumer::Material, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, false);
            assert(pending[0].prefetch);
            pending[0].request(TextureConsumer::Bindless, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, true);
            pending[0].request(TextureConsumer::Compute, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, true);
            pending[0].request(TextureConsumer::Material, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, false);
            pending[1].request(TextureConsumer::UI, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, true);
            assert(!pending[0].prefetch && !pending[1].prefetch && pending[2].prefetch);
            assert(pending[0].first_read == (VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT));
            assert(pending[0].consumers == (uint32_t(TextureConsumer::Material) | uint32_t(TextureConsumer::Bindless) | uint32_t(TextureConsumer::Compute)));
            assert(pending[1].consumers == uint32_t(TextureConsumer::UI));
        }
        assert(!texture_ready_for_publication({}, pending));
        assert(texture_ready_for_publication(textures[0], pending) == !deferred);
        assert(wait_for_uploads(device, pool, vk, pending));
        assert(texture_ready_for_publication(textures[0], pending));
        assert(texture_ready_for_publication(textures[1], pending, textures[0].generation));
        assert(!texture_ready_for_publication(textures[1], pending, textures[1].generation));
        assert(!texture_ready_for_publication(textures[0], pending, textures[1].generation));
        assert(waits == (deferred ? 1u : 4u) && waited_fences == 4 && pending.empty());
        for (auto& texture : textures)
            destroy_texture(device, vk, texture);
    }
    for (bool workaround : { false, true })
    {
        waits = waited_fences = 0;
        auto vk = vk_mock::texture_dispatch();
        vk.fence_after_copy = workaround;
        vk.defer_fence_wait = true;
        vk.get_fence_status = pending_fence;
        vk.wait_for_fences = wait_batch;
        xr_vector<PendingTextureUpload> pending;
        std::array<UploadedTexture, 3> textures;
        ImageStateTracker states;
        std::string error;
        for (auto& texture : textures)
            assert(upload_texture(device, queue, pool, memory, vk, data, texture, pending, states, error));
        pending[0].request(TextureConsumer::Material, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, true);
        pending[1].request(TextureConsumer::Compute, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, true);
        pending[2].request(TextureConsumer::Bindless, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, false);
        assert(prepare_texture_reads(device, pool, vk, pending, queue, queue) == VK_SUCCESS);
        assert(waits == (workaround ? 1u : 0u) && waited_fences == (workaround ? 2u : 0u));
        const auto compute = vk_mock::handle<VkQueue>(90);
        assert(prepare_texture_reads(device, pool, vk, pending, queue, compute) == VK_SUCCESS);
        assert(waits == 1 && waited_fences == (workaround ? 2u : 1u));
        assert(pending.back().matches(textures[2]) && pending.back().prefetch);
        const auto before = pending.size();
        assert(retire_texture_copy(device, pool, vk, pending, textures[2]) == VK_SUCCESS);
        assert(pending.size() == before - 1);
        assert(retire_texture_copy(device, pool, vk, pending, textures[2]) == VK_SUCCESS);
        assert(pending.size() == before - 1);
        assert(wait_for_uploads(device, pool, vk, pending));
        assert(waited_fences == 3);
        for (auto& texture : textures)
            destroy_texture(device, vk, texture);
    }
    for (bool workaround : { false, true })
    {
        auto vk = vk_mock::texture_dispatch();
        vk.fence_after_copy = workaround;
        vk.defer_fence_wait = true;
        vk.get_fence_status = poll_copy;
        vk.wait_for_fences = wait_batch;
        waits = 0;
        ImageStateTracker states;
        xr_vector<PendingTextureUpload> pending;
        UploadedTexture live, replacement;
        std::string error;
        fence_status = VK_SUCCESS;
        assert(upload_texture(device, queue, pool, memory, vk, data, live, pending, states, error));
        collect_completed_uploads(device, pool, vk, pending);
        const auto old_view = live.view;
        auto finer = data;
        finer.extent = { 4, 4, 1 };
        finer.first_mip = 1;
        finer.mip_levels = 2;
        finer.pixels.resize(80);
        finer.copies[0].imageExtent = finer.extent;
        finer.copies.push_back(copy);
        finer.copies.back().bufferOffset = 64;
        finer.copies.back().imageSubresource.mipLevel = 1;
        fence_status = VK_NOT_READY;
        assert(upload_texture(device, queue, pool, memory, vk, finer, replacement, pending, states, error));
        for (unsigned frame = 0; frame < 4; ++frame)
        {
            collect_completed_uploads(device, pool, vk, pending);
            assert(!texture_ready_for_publication(replacement, pending, live.generation));
            assert(live.view == old_view && live.mips.resident.first == 2 && pending.size() == 1);
        }
        fence_status = VK_SUCCESS;
        collect_completed_uploads(device, pool, vk, pending);
        assert(texture_ready_for_publication(replacement, pending, live.generation));
        assert(replacement.mips.resident.first == 1 && replacement.mips.resident.end == 3 && !waits);
        destroy_texture(device, vk, replacement);
        destroy_texture(device, vk, live);
    }
    for (bool reject_cached : { false, true })
    {
        reject_cached_staging = reject_cached;
        auto staging_memory = memory;
        staging_memory.memoryTypeCount = 2;
        staging_memory.memoryTypes[1].propertyFlags = memory.memoryTypes[0].propertyFlags | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        TextureStagingCache cache;
        auto vk = vk_mock::texture_dispatch();
        vk.fence_after_copy = true;
        vk.defer_fence_wait = true;
        vk.staging_cache = &cache;
        vk.get_fence_status = pending_fence;
        vk.wait_for_fences = wait_batch;
        vk.get_buffer_memory_requirements = staging_requirements;
        vk.allocate_memory = allocate_staging;
        ImageStateTracker states;
        xr_vector<PendingTextureUpload> pending;
        std::array<UploadedTexture, 3> textures;
        TextureUploadTimings timings;
        timings.detailed = true;
        std::string error;
        assert(upload_texture(device, queue, pool, staging_memory, vk, data, textures[0], pending, states, error, &timings));
        assert(!timings.staging_reused && !cache.idle[0].buffer);
        assert(timings.staging_preferred_cached == !reject_cached);
        const auto first_staging = pending.front().staging.buffer;
        assert(upload_texture(device, queue, pool, staging_memory, vk, data, textures[1], pending, states, error, &timings));
        assert(!timings.staging_reused && pending.back().staging.buffer != first_staging);
        assert(wait_for_uploads(device, pool, vk, pending) && cache.idle[0].buffer == first_staging);
        data.pixels.assign(data.pixels.size(), 73);
        assert(upload_texture(device, queue, pool, staging_memory, vk, data, textures[2], pending, states, error, &timings));
        assert(timings.staging_reused && pending.front().staging.buffer == first_staging && !cache.idle[0].buffer);
        assert(timings.staging_preferred_cached == !reject_cached);
        assert(std::memcmp(pending.front().staging.mapped, data.pixels.data(), data.pixels.size()) == 0);
        assert(wait_for_uploads(device, pool, vk, pending));
        for (auto& texture : textures)
            destroy_texture(device, vk, texture);
        destroy_texture_staging_cache(device, vk, cache);
    }
    assert(vk_mock::allocations.empty() && vk_mock::buffers.empty() && vk_mock::images.empty());
    std::cout << "Adreno workaround retained: four uploads wait once before sampling, rather than after each copy\n";
}
