#pragma once

#include "DeferredPass.h"
#include "xrCommon/xr_string.h"
#include "GBufferInput.h"
#include "xrCommon/xr_vector.h"
#include <tuple>

namespace xray::render::vulkan
{
struct GBufferPassKey
{
    std::array<VkFormat, 4> geometry{};
    VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
    VkResolveModeFlagBits depth = VK_RESOLVE_MODE_NONE;
    VkResolveModeFlagBits stencil = VK_RESOLVE_MODE_NONE;
    VkAttachmentLoadOp load = VK_ATTACHMENT_LOAD_OP_CLEAR;
    VkFormat lighting = VK_FORMAT_UNDEFINED;
    uint32_t subpasses = 1;
    uint32_t stores = GBufferReads::All;
    bool depth_only{};

    bool operator==(const GBufferPassKey& other) const
    {
        return std::tie(geometry, samples, depth, stencil, load, lighting, subpasses, stores, depth_only) ==
            std::tie(other.geometry, other.samples, other.depth, other.stencil, other.load, other.lighting, other.subpasses, other.stores, other.depth_only);
    }

    GBufferPassKey combined(const GBufferInput& input) const
    {
        auto key = *this;
        key.lighting = input.output;
        key.subpasses = 2;
        key.stores = input.reads.later & GBufferReads::All;
        return key;
    }
};

// A paired measurement is valid only for the device lifetime, workload and
// resolution it was collected on. Zero means no usable counter reading.
struct GBufferPassMeasurement
{
    VkDevice device{};
    GBufferPassKey candidate{};
    VkExtent2D extent{};
    uint64_t workload{};

    struct Counters
    {
        uint64_t gpu_ticks{}, external_bytes{};
    };

    Counters sampled{}, combined{};

    bool allows(VkDevice current, const GBufferPassKey& base, const GBufferInput& input, VkExtent2D size, uint64_t workload_id) const
    {
        return device &&
            device == current &&
            workload &&
            workload == workload_id &&
            extent.width &&
            extent.height &&
            extent.width == size.width &&
            extent.height == size.height &&
            base.subpasses == 1 &&
            base.samples == input.samples &&
            input.compatible() &&
            candidate == base.combined(input) &&
            combined.gpu_ticks &&
            combined.external_bytes &&
            combined.gpu_ticks < sampled.gpu_ticks &&
            combined.external_bytes < sampled.external_bytes;
    }
};

// Handles are borrowed until clear(), after all dependent framebuffers retire.
class GBufferPassCache
{
public:
    GBufferPassCache() = default;
    GBufferPassCache(const GBufferPassCache&) = delete;
    GBufferPassCache& operator=(const GBufferPassCache&) = delete;

    ~GBufferPassCache()
    {
        clear();
    }

    void clear()
    {
        for (const auto& entry : m_entries)
            m_owners.destroy(m_destroy, m_device, entry.second);
        m_entries.clear();
        m_owners = {};
        m_device = VK_NULL_HANDLE;
    }

    bool acquire(VkDevice device, const FrameDispatch& vk, PFN_vkCreateRenderPass2 create_msaa, const GBufferPassKey& key, const GBufferInput* input,
        VkRenderPass& pass, xr_string& error)
    {
        pass = VK_NULL_HANDLE;
        const bool msaa = key.samples != VK_SAMPLE_COUNT_1_BIT;
        if (!device ||
            (m_device && m_device != device) ||
            !vk.destroy_render_pass ||
            (key.depth_only && input) ||
            (msaa && key.load != VK_ATTACHMENT_LOAD_OP_CLEAR) ||
            (!msaa && (key.depth || key.stencil)) ||
            (input ? (!input->compatible() || key.samples != input->samples || !(key == key.combined(*input))) :
                     (key.subpasses != 1 || key.lighting != VK_FORMAT_UNDEFINED || key.stores != GBufferReads::All)))
        {
            error = "Incompatible G-buffer pass cache request";
            return false;
        }
        for (const auto& entry : m_entries)
            if (entry.first == key)
            {
                pass = entry.second;
                error.clear();
                return true;
            }
        const auto& f = key.geometry;
        if (!(msaa ? create_msaa_gbuffer_render_pass(device, f[0], f[1], f[2], f[3], key.samples, key.depth, key.stencil, create_msaa, pass, error, vk.targets,
                         key.depth_only) :
                     create_gbuffer_render_pass(device, f[0], f[1], f[2], f[3], vk, pass, error, key.load, input, key.depth_only)))
            return false;
        m_device = device;
        m_destroy = vk.destroy_render_pass;
        m_owners = vk.targets;
        m_entries.emplace_back(key, pass);
        return true;
    }

private:
    VkDevice m_device{};
    PFN_vkDestroyRenderPass m_destroy{};
    rhi_commands::Targets m_owners;
    xr_vector<std::pair<GBufferPassKey, VkRenderPass>> m_entries;
};
} // namespace xray::render::vulkan
