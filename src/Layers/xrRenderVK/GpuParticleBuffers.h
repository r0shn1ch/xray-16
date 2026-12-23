#pragma once
#include "BufferResource.h"
#include "FrameBufferPool.h"
#include "GpuParticleCompute.h"
#include "xrCommon/xr_vector.h"
#include "xrCommon/xr_smart_pointers.h"
#include <array>
#include <cstdint>
#include <memory>
#include "xrCommon/xr_string.h"

namespace xray::render::vulkan
{
// Persistent device-local resources shared by the PAPI compute and draw passes.
// Upload, readback and per-dispatch uniforms are owned separately by the caller.
class GpuParticleBuffers
{
public:
    enum Resource : size_t
    {
        Particles,
        Emitters,
        ActionState,
        Programs,
        Actions,
        Commands,
        RootCommands,
        Noise,
        ParticleAllocation,
        StateAllocation,
        Errors,
        Status,
        Collision,
        VisibleRoots,
        Indices,
        DrawArguments,
        BucketOffsets,
        BucketCursors,
        Count
    };

    struct Capacity
    {
        uint32_t particles{}, emitters{}, action_states{}, programs{}, actions{}, commands{}, roots{}, noise_values{};
        VkDeviceSize collision_bytes{};
    };

    bool initialize(VkDevice device, const VkPhysicalDeviceLimits& limits, const VkPhysicalDeviceMemoryProperties& memory,
        const BufferResourceDispatch& dispatch, const Capacity& capacity, xr_string& error, FrameBufferPool* pool = nullptr);
    // Requires all GPU uses of the previous collision buffer to be complete.
    bool resize_collision(VkDevice device, VkDeviceSize bytes, VkDeviceSize max_range, const VkPhysicalDeviceMemoryProperties& memory,
        const BufferResourceDispatch& dispatch, xr_string& error);
    bool resize_draw_buckets(VkDevice device, uint32_t buckets, VkDeviceSize max_range, const VkPhysicalDeviceMemoryProperties& memory,
        const BufferResourceDispatch& dispatch, xr_string& error);
    void destroy();

    // Shared by native descriptors and NVRHI binding layouts, in SPIR-V order.
    struct Binding
    {
        Resource resource;
        bool writable;
    };

    static const xr_vector<Binding>& bindings(GpuParticleCompute::Pass pass)
    {
        static const xr_vector<Binding> init{
            {           Emitters, true },
            { ParticleAllocation, true },
            {    StateAllocation, true },
            {             Errors, true }
        };
        static const xr_vector<Binding> simulation{
            {          Particles,  true },
            {           Emitters,  true },
            {        ActionState,  true },
            {           Programs, false },
            {            Actions, false },
            {           Commands, false },
            {       RootCommands, false },
            {              Noise, false },
            { ParticleAllocation,  true },
            {    StateAllocation,  true },
            {             Errors,  true },
            {             Status,  true },
            {          Collision, false }
        };
        static const xr_vector<Binding> compact{
            {  VisibleRoots, false },
            {     Particles, false },
            {      Emitters, false },
            {      Programs, false },
            {       Indices,  true },
            { DrawArguments,  true },
            { BucketOffsets,  true },
            { BucketCursors,  true }
        };
        static const xr_vector<Binding> motion{
            { Particles,  true },
            {  Emitters, false }
        };
        static const xr_vector<Binding> empty;
        switch (pass)
        {
        case GpuParticleCompute::Pass::Initialize:    return init;
        case GpuParticleCompute::Pass::Simulate:      return simulation;
        case GpuParticleCompute::Pass::Compact:       return compact;
        case GpuParticleCompute::Pass::CaptureMotion: return motion;
        default:                                      return empty;
        }
    }

    bool supports_nvrhi() const
    {
        for (auto* buffer : m_buffers)
            if (!buffer || !buffer->nvrhi_buffer())
                return false;
        return true;
    }

    // Builds descriptor vectors in the exact order declared by each shader.
    // The caller keeps the supplied uniform buffers alive until completion.
    bool descriptors(GpuParticleCompute::Pass pass, VkDescriptorBufferInfo params, VkDescriptorBufferInfo visibility, xr_vector<VkDescriptorBufferInfo>& output,
        xr_string& error) const;

    const BufferResource& get(Resource resource) const
    {
        return m_buffers[resource] ? *m_buffers[resource] : m_empty_buffers[resource];
    }

    uint32_t root_slots() const
    {
        return m_root_slots;
    }

private:
    bool create_buffer(VkDeviceSize size, VkBufferUsageFlags usage, bool pooled_memory, xr_unique_ptr<BufferResource>& owned, BufferResource*& result,
        xr_string& error);
    void replace_buffer(Resource resource, xr_unique_ptr<BufferResource> owned, BufferResource* buffer);
    VkDevice m_device{};
    VkPhysicalDeviceMemoryProperties m_memory{};
    BufferResourceDispatch m_dispatch{};
    FrameBufferPool* m_pool{};
    uint32_t m_root_slots{};
    std::array<BufferResource*, Count> m_buffers{};
    std::array<xr_unique_ptr<BufferResource>, Count> m_owned_buffers{};
    std::array<BufferResource, Count> m_empty_buffers{};
};
} // namespace xray::render::vulkan
