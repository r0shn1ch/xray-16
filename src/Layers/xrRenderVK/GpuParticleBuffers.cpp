#include "xrEngine/stdafx.h"
#include "xrCommon/xr_string.h"
#include "GpuParticleBuffers.h"
#include "gpu_particles/gpu_particle_types.h"
#include "xrCommon/xr_vector.h"
#include "xrCommon/xr_smart_pointers.h"
#include <algorithm>

namespace xray::render::vulkan
{
bool GpuParticleBuffers::initialize(VkDevice device, const VkPhysicalDeviceLimits& limits, const VkPhysicalDeviceMemoryProperties& memory,
    const BufferResourceDispatch& dispatch, const Capacity& capacity, xr_string& error, FrameBufferPool* pool)
{
    destroy();
    if (!capacity.particles ||
        capacity.particles >= 0x80000000u ||
        capacity.action_states >= 0x80000000u ||
        !capacity.emitters ||
        !capacity.programs ||
        capacity.programs > UINT32_MAX / 28 ||
        !capacity.roots ||
        capacity.roots > capacity.emitters / 2 ||
        capacity.collision_bytes < 48 ||
        capacity.collision_bytes % 4 ||
        capacity.noise_values < 514)
    {
        error = "invalid GPU particle buffer capacity";
        return false;
    }
    m_device = device;
    m_memory = memory;
    m_dispatch = dispatch;
    m_pool = pool;
    using namespace xray::render::fg;
    const VkDeviceSize sizes[Count]{ VkDeviceSize(capacity.particles) * sizeof(GpuPapiParticle), VkDeviceSize(capacity.emitters) * sizeof(GpuPapiEmitter),
        VkDeviceSize(std::max(capacity.action_states, 1u)) * 16, VkDeviceSize(capacity.programs) * sizeof(GpuPapiProgram),
        VkDeviceSize(std::max(capacity.actions, 1u)) * sizeof(GpuPapiAction), VkDeviceSize(std::max(capacity.commands, 1u)) * sizeof(GpuPapiCommand),
        VkDeviceSize(capacity.roots) * 8, VkDeviceSize(capacity.noise_values) * 16, VkDeviceSize(capacity.particles) * 4,
        VkDeviceSize(std::max(capacity.action_states, 1u)) * 4, 4, VkDeviceSize(capacity.roots) * sizeof(GpuPapiStatus), capacity.collision_bytes,
        VkDeviceSize(capacity.roots) * 4, VkDeviceSize(capacity.particles) * 4, VkDeviceSize(capacity.programs) * 28 * 16,
        VkDeviceSize(capacity.programs) * 28 * 4, VkDeviceSize(capacity.programs) * 28 * 4 };
    for (size_t i = 0; i < Count; ++i)
    {
        if (!sizes[i] || sizes[i] > limits.maxStorageBufferRange)
        {
            error = "GPU particle buffer exceeds maxStorageBufferRange";
            destroy();
            return false;
        }
        VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        if (i == DrawArguments)
            usage |= VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
        xr_unique_ptr<BufferResource> owned;
        BufferResource* buffer = nullptr;
        if (!create_buffer(sizes[i], usage, true, owned, buffer, error))
        {
            destroy();
            return false;
        }
        m_buffers[i] = buffer;
        m_owned_buffers[i] = std::move(owned);
    }
    m_root_slots = capacity.roots;
    error.clear();
    return true;
}

bool GpuParticleBuffers::create_buffer(VkDeviceSize size, VkBufferUsageFlags usage, bool pooled_memory, xr_unique_ptr<BufferResource>& owned,
    BufferResource*& result, xr_string& error)
{
    result = nullptr;
    // Prefer NVRHI for compatible particle buffers. Preserve shared Vulkan
    // pooling on direct-Vulkan devices; BufferResource handles NVRHI failures.
    const bool use_vulkan_memory_pool = pooled_memory && !m_dispatch.nvrhi_device;
    if (m_pool)
        return m_pool->acquire(size, usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, use_vulkan_memory_pool, result, error,
            VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT);
    auto resource = xr_make_unique<BufferResource>();
    if (!resource->initialize(m_device, size, usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, m_memory, m_dispatch, error, use_vulkan_memory_pool,
            VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT))
        return false;
    result = resource.get();
    owned = std::move(resource);
    error.clear();
    return true;
}

void GpuParticleBuffers::replace_buffer(Resource resource, xr_unique_ptr<BufferResource> owned, BufferResource* buffer)
{
    if (m_pool && m_buffers[resource] && !m_owned_buffers[resource])
        m_pool->release(m_buffers[resource]);
    m_owned_buffers[resource].reset();
    m_owned_buffers[resource] = std::move(owned);
    m_buffers[resource] = buffer;
}

void GpuParticleBuffers::destroy()
{
    for (size_t i = 0; i < Count; ++i)
    {
        if (m_pool && m_buffers[i] && !m_owned_buffers[i])
            m_pool->release(m_buffers[i]);
        m_owned_buffers[i].reset();
        m_buffers[i] = nullptr;
    }
    m_pool = nullptr;
    m_root_slots = 0;
    m_device = VK_NULL_HANDLE;
    m_memory = {};
    m_dispatch = {};
}

bool GpuParticleBuffers::resize_collision(VkDevice device, VkDeviceSize bytes, VkDeviceSize max_range, const VkPhysicalDeviceMemoryProperties& memory,
    const BufferResourceDispatch& dispatch, xr_string& error)
{
    if (!get(Collision).handle() || bytes < 48 || bytes % 4 || bytes > max_range)
    {
        error = "invalid GPU particle collision buffer size";
        return false;
    }
    if (bytes <= get(Collision).size())
    {
        error.clear();
        return true;
    }
    m_device = device;
    m_memory = memory;
    m_dispatch = dispatch;
    xr_unique_ptr<BufferResource> owned;
    BufferResource* replacement = nullptr;
    const VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (!create_buffer(bytes, usage, true, owned, replacement, error))
        return false;
    replace_buffer(Collision, std::move(owned), replacement);
    error.clear();
    return true;
}

bool GpuParticleBuffers::resize_draw_buckets(VkDevice device, uint32_t buckets, VkDeviceSize max_range, const VkPhysicalDeviceMemoryProperties& memory,
    const BufferResourceDispatch& dispatch, xr_string& error)
{
    const VkDeviceSize bytes = VkDeviceSize(buckets) * 16;
    if (!buckets || !get(DrawArguments).handle() || bytes > max_range)
    {
        error = "GPU particle draw buckets exceed device limits";
        return false;
    }
    if (bytes <= get(DrawArguments).size())
    {
        error.clear();
        return true;
    }
    m_device = device;
    m_memory = memory;
    m_dispatch = dispatch;
    xr_unique_ptr<BufferResource> arguments_owned, offsets_owned, cursors_owned;
    BufferResource* arguments = nullptr;
    BufferResource* offsets = nullptr;
    BufferResource* cursors = nullptr;
    const auto usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    const auto discard = [&](BufferResource*& buffer, xr_unique_ptr<BufferResource>& owned)
    {
        if (m_pool && buffer && !owned)
            m_pool->release(buffer);
        owned.reset();
        buffer = nullptr;
    };
    if (!create_buffer(bytes, usage | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, true, arguments_owned, arguments, error) ||
        !create_buffer(VkDeviceSize(buckets) * 4, usage, true, offsets_owned, offsets, error) ||
        !create_buffer(VkDeviceSize(buckets) * 4, usage, true, cursors_owned, cursors, error))
    {
        discard(arguments, arguments_owned);
        discard(offsets, offsets_owned);
        discard(cursors, cursors_owned);
        return false;
    }
    replace_buffer(DrawArguments, std::move(arguments_owned), arguments);
    replace_buffer(BucketOffsets, std::move(offsets_owned), offsets);
    replace_buffer(BucketCursors, std::move(cursors_owned), cursors);
    error.clear();
    return true;
}

bool GpuParticleBuffers::descriptors(GpuParticleCompute::Pass pass, VkDescriptorBufferInfo params, VkDescriptorBufferInfo visibility,
    xr_vector<VkDescriptorBufferInfo>& output, xr_string& error) const
{
    if (!params.buffer ||
        params.range < sizeof(fg::GpuPapiConstants) ||
        (pass == GpuParticleCompute::Pass::Compact && (!visibility.buffer || visibility.range < 6 * 16)))
    {
        error = "invalid GPU particle uniform buffer";
        return false;
    }
    const auto& selected = bindings(pass);
    if (selected.empty())
    {
        error = "invalid GPU particle compute pass";
        return false;
    }
    xr_vector<VkDescriptorBufferInfo> result{ params };
    if (pass == GpuParticleCompute::Pass::Compact)
        result.push_back(visibility);
    for (const auto& binding : selected)
    {
        const auto& buffer = get(binding.resource);
        if (!buffer.handle() || !buffer.size())
        {
            error = "GPU particle buffers are not initialized";
            return false;
        }
        result.push_back({ buffer.handle(), 0, buffer.size() });
    }
    output = std::move(result);
    error.clear();
    return true;
}
} // namespace xray::render::vulkan
