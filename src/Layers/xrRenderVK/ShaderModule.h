#pragma once

#include "xrCommon/xr_vector.h"
#include "xrCommon/xr_unordered_map.h"
#include "xrCommon/xr_smart_pointers.h"
#include <vulkan/vulkan.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include "xrCommon/xr_string.h"

namespace xray::render::vulkan
{
struct ShaderModuleDispatch
{
    PFN_vkCreateShaderModule create{};
    PFN_vkDestroyShaderModule destroy{};
    // Only graphics modules whose draw constants are supplied by the
    // per-image uniform stream opt in. Set zero always holds materials.
    uint32_t draw_uniform_set{};
    uint32_t api_version{ VK_API_VERSION_1_1 };
};

// Reject malformed binaries before creating a Vulkan shader module. SPIR-V
// execution models 0..5 cover vertex, tessellation, geometry, fragment and compute.
// Drop only standalone outputs written exclusively by direct OpStore.
bool strip_vertex_output(xr_vector<uint32_t>& code, uint32_t location);
bool move_draw_constants_to_uniform(xr_vector<uint32_t>& code, uint32_t set);
bool has_spirv_entry(const void* bytes, size_t size, uint32_t stage, pcstr entry, uint32_t api_version = VK_API_VERSION_1_1);

class ShaderModule
{
public:
    ShaderModule() = default;
    ~ShaderModule();
    ShaderModule(const ShaderModule&) = delete;
    ShaderModule& operator=(const ShaderModule&) = delete;
    ShaderModule(ShaderModule&& other) noexcept;
    ShaderModule& operator=(ShaderModule&& other) noexcept;

    bool initialize(VkDevice device, const ShaderModuleDispatch& dispatch, const uint32_t* code, size_t size, xr_string& error);
    // IReader::pointer() is byte-aligned; copy to aligned words before Vulkan.
    bool initialize_bytes(VkDevice device, const ShaderModuleDispatch& dispatch, const void* bytes, size_t size, xr_string& error);
    void destroy();

    VkShaderModule handle() const
    {
        return m_module;
    }

private:
    VkDevice m_device = VK_NULL_HANDLE;
    VkShaderModule m_module = VK_NULL_HANDLE;
    PFN_vkDestroyShaderModule m_destroy{};
};

// Device-scoped SPIR-V modules. Call clear only after submitted frames have
// completed; callers keep borrowed pointers until the next level/reload.
class ShaderModuleCache
{
public:
    ShaderModule* find(const xr_string& key) const;
    bool load(const xr_string& key, VkDevice device, const ShaderModuleDispatch& dispatch, const void* bytes, size_t size, uint32_t stage, pcstr entry,
        ShaderModule*& result, xr_string& error);

    void clear()
    {
        m_modules.clear();
    }

    size_t size() const
    {
        return m_modules.size();
    }

private:
    struct Entry
    {
        xr_unique_ptr<ShaderModule> module;
        uint64_t fingerprint{};
        VkDevice device{};
    };

    xr_unordered_map<xr_string, Entry> m_modules;
};

uint64_t shader_bytes_fingerprint(const void* bytes, size_t size);
} // namespace xray::render::vulkan
