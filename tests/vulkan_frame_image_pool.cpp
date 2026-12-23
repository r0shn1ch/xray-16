#include "src/Layers/xrRenderVK/FrameImagePool.h"
#include "xrCommon/xr_string.h"
#include "xrCommon/xr_vector.h"

#include <cassert>
#include <algorithm>
#include <cstdint>
#include <type_traits>
#include <utility>

using namespace xray::render::vulkan;

namespace
{
template <class T>
T handle(uintptr_t id)
{
    if constexpr (std::is_pointer_v<T>)
        return reinterpret_cast<T>(id);
    else
        return static_cast<T>(id);
}

uintptr_t next_image = 10, next_memory = 100;
unsigned created{}, destroyed{}, allocated{}, freed{};
bool fail_next_allocation{};
uint32_t selected_memory_type{};
xr_vector<std::pair<VkSharingMode, xr_vector<uint32_t>>> image_sharing;

VkResult VKAPI_CALL create_image(VkDevice, const VkImageCreateInfo* info, const VkAllocationCallbacks*, VkImage* image)
{
    xr_vector<uint32_t> families;
    if (info->pQueueFamilyIndices)
        families.assign(info->pQueueFamilyIndices, info->pQueueFamilyIndices + info->queueFamilyIndexCount);
    image_sharing.emplace_back(info->sharingMode, std::move(families));
    *image = handle<VkImage>(next_image++);
    ++created;
    return VK_SUCCESS;
}

void VKAPI_CALL destroy_image(VkDevice, VkImage, const VkAllocationCallbacks*)
{
    ++destroyed;
}

void VKAPI_CALL requirements(VkDevice, VkImage, VkMemoryRequirements* result)
{
    result->size = 4096;
    result->alignment = 256;
    result->memoryTypeBits = 3;
}

VkResult VKAPI_CALL allocate(VkDevice, const VkMemoryAllocateInfo* info, const VkAllocationCallbacks*, VkDeviceMemory* memory)
{
    if (std::exchange(fail_next_allocation, false))
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    selected_memory_type = info->memoryTypeIndex;
    *memory = handle<VkDeviceMemory>(next_memory++);
    ++allocated;
    return VK_SUCCESS;
}

void VKAPI_CALL free_memory(VkDevice, VkDeviceMemory, const VkAllocationCallbacks*)
{
    ++freed;
}

VkResult VKAPI_CALL bind(VkDevice, VkImage, VkDeviceMemory, VkDeviceSize)
{
    return VK_SUCCESS;
}
} // namespace

int main()
{
    FrameImagePool pool;
    VkPhysicalDeviceMemoryProperties memory{};
    memory.memoryTypeCount = 1;
    memory.memoryTypes[0].propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    assert(pool.initialize(handle<VkDevice>(1), memory, { create_image, destroy_image, requirements, allocate, free_memory, bind }));
    VkImageCreateInfo description{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
    description.imageType = VK_IMAGE_TYPE_2D;
    description.format = VK_FORMAT_R8G8B8A8_UNORM;
    description.extent = { 64, 64, 1 };
    description.mipLevels = description.arrayLayers = 1;
    description.samples = VK_SAMPLE_COUNT_1_BIT;
    description.tiling = VK_IMAGE_TILING_OPTIMAL;
    description.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    description.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    xr_string error;
    VkImage first{}, second{}, reused{}, incompatible{};
    assert(pool.acquire(description, first, error, ImageOwner::Shadow));
    assert(pool.allocation_bytes(first) == 4096);
    assert(pool.usage().shadows == 4096 && !pool.usage().frame);
    assert(pool.acquire(description, second, error) && second != first);
    assert(created == 2 && allocated == 2);
    MemoryForecast forecast;
    forecast.add(0, 257, 256);
    forecast.add(0, 512, 64);
    forecast.add(1, 100, 4);
    MemoryBudget budget{};
    assert(forecast.fits(budget));
    budget[0] = { 2048, 1024 };
    assert(forecast.fits(budget) && forecast.additional[0] == 1024);
    budget[0].usage += 64;
    assert(forecast.deficit(budget, 0) == 64 && !forecast.fits(budget));
    forecast.add(1, UINT64_MAX, 16);
    assert(forecast.additional[1] == UINT64_MAX);
    const VkExtent2D before{ description.extent.width, description.extent.height };
    const VkExtent2D after{ before.width * 2, before.height * 2 };
    assert(pool.forecast_resize(before, after, before, after, VK_SAMPLE_COUNT_1_BIT).additional[0] == 32768);
    assert(!pool.release(handle<VkImage>(999)));
    assert(pool.release(first));
    assert(!pool.release(first));
    assert(pool.usage().idle_images == 4096 && !pool.usage().shadows && pool.usage().frame == 4096);
    assert(pool.acquire(description, reused, error, ImageOwner::History) && reused == first);
    assert(pool.usage().history == 4096 && !pool.usage().idle_images);
    assert(created == 2);
    assert(pool.release(reused));
    description.extent.width = 128;
    assert(pool.acquire(description, incompatible, error) && incompatible != first && incompatible != second);
    assert(created == 3);
    // The unused first image is evicted after four successful frame ticks;
    // the second and the differently sized image are still in use.
    for (int i = 0; i < 3; ++i)
        pool.tick();
    assert(destroyed == 0 && freed == 0);
    pool.tick();
    assert(destroyed == 1 && freed == 1);
    description.extent.width = 64;
    VkImage new_image{};
    assert(pool.acquire(description, new_image, error) && new_image != first);
    assert(created == 4);

    FrameImageSharing sharing = frame_image_sharing(5, 2);
    assert(sharing.mode == VK_SHARING_MODE_CONCURRENT && sharing.queue_families == xr_vector<uint32_t>({ 2, 5 }));
    VkImageCreateInfo concurrent = description;
    sharing.apply(concurrent);
    // Vulkan accepts any ordering, while the pool canonicalizes it for reuse.
    uint32_t reversed_families[]{ 5, 2 };
    concurrent.queueFamilyIndexCount = 2;
    concurrent.pQueueFamilyIndices = reversed_families;
    VkImage concurrent_image{}, concurrent_reused{};
    assert(pool.acquire(concurrent, concurrent_image, error));
    assert(image_sharing.back().first == VK_SHARING_MODE_CONCURRENT && image_sharing.back().second == xr_vector<uint32_t>({ 5, 2 }));
    assert(pool.release(concurrent_image));
    concurrent.queueFamilyIndexCount = 2;
    concurrent.pQueueFamilyIndices = sharing.queue_families.data();
    assert(pool.acquire(concurrent, concurrent_reused, error) && concurrent_reused == concurrent_image);
    assert(created == 5);
    assert(pool.release(concurrent_reused));
    uint32_t invalid_families[]{ 2, 2 };
    concurrent.pQueueFamilyIndices = invalid_families;
    assert(!pool.acquire(concurrent, concurrent_reused, error));
    invalid_families[0] = VK_QUEUE_FAMILY_IGNORED;
    assert(!pool.acquire(concurrent, concurrent_reused, error));
    std::swap(invalid_families[0], invalid_families[1]);
    assert(!pool.acquire(concurrent, concurrent_reused, error));

    auto sampled = description;
    sampled.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
    VkImage exact{};
    assert(pool.acquire(sampled, exact, error) && exact != new_image && exact != second);
    assert(pool.release(new_image));
    assert(pool.acquire(sampled, reused, error) && reused == new_image);
    assert(pool.release(reused) && pool.release(exact));
    assert(pool.acquire(sampled, reused, error) && reused == exact);

    const auto freed_before_pressure = freed;
    sampled.extent.width = 256;
    fail_next_allocation = true;
    VkImage recovered{};
    assert(pool.acquire(sampled, recovered, error));
    assert(freed == freed_before_pressure + 2);
    assert(pool.release(second) && pool.release(incompatible) && pool.release(exact));
    assert(pool.trim(forecast, {}) == 0);
    assert(pool.trim(forecast, budget) == 4096);
    assert(pool.usage().idle_images == 8192);
    forecast.add(0, 16384, 256);
    assert(pool.trim(forecast, budget) == 8192 && pool.usage().idle_images == 0);
    assert(pool.release(recovered));

    pool.reset();
    memory.memoryTypeCount = 2;
    memory.memoryTypes[1].propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT;
    assert(pool.initialize(handle<VkDevice>(1), memory, { create_image, destroy_image, requirements, allocate, free_memory, bind }));
    assert(pool.acquire(description, first, error) && selected_memory_type == 0);
    description.usage = VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    assert(pool.acquire(description, second, error) && selected_memory_type == 1);
    fail_next_allocation = true;
    assert(pool.acquire(description, reused, error) && selected_memory_type == 0);
    pool.reset();
    assert(destroyed == created && freed == allocated);
}
