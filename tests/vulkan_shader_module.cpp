#include "src/Layers/xrRenderVK/ShaderModule.h"
#include "xrCommon/xr_string.h"
#include "xrCommon/xr_vector.h"

#include <cassert>
#include <cstdint>
#include <cstring>
#include <utility>

namespace
{
uint32_t create_count = 0;
uint32_t destroy_count = 0;

VkShaderModule test_module_handle()
{
#if VK_USE_64_BIT_PTR_DEFINES
    return reinterpret_cast<VkShaderModule>(static_cast<uintptr_t>(1));
#else
    return static_cast<VkShaderModule>(1);
#endif
}

VkResult VKAPI_CALL create_module(VkDevice, const VkShaderModuleCreateInfo* info, const VkAllocationCallbacks*, VkShaderModule* module)
{
    assert(info->codeSize >= 5 * sizeof(uint32_t));
    assert(info->pCode[0] == 0x07230203);
    *module = test_module_handle();
    ++create_count;
    return VK_SUCCESS;
}

void VKAPI_CALL destroy_module(VkDevice, VkShaderModule, const VkAllocationCallbacks*)
{
    ++destroy_count;
}
} // namespace

int main()
{
    using xray::render::vulkan::move_draw_constants_to_uniform;
    using xray::render::vulkan::strip_vertex_output;
    // The lightmap input and the unused hemi output share location 5.
    const xr_vector<uint32_t> vertex{ 0x07230203, 0x00010000, 0, 100, 0, 0x0007000f, 0, 1, 0x6e69616d, 0, 20, 42, 0x00040047, 20, 30, 5, 0x00040047, 42, 30, 5,
        0x0004003b, 2, 20, 1, 0x0004003b, 3, 42, 3, 0x0003003e, 42, 7 };
    auto linked = vertex;
    assert(strip_vertex_output(linked, 5));
    const xr_vector<uint32_t> expected{ 0x07230203, 0x00010000, 0, 100, 0, 0x0006000f, 0, 1, 0x6e69616d, 0, 20, 0x00040047, 20, 30, 5, 0x0004003b, 2, 20, 1 };
    assert(linked == expected);
    auto read_back = vertex;
    read_back.insert(read_back.end(), { 0x0004003d, 2, 11, 42 });
    const auto original = read_back;
    assert(!strip_vertex_output(read_back, 5) && read_back == original);

    const xr_vector<uint32_t> draws{ 0x07230203, 0x00010000, 0, 7, 0, 0x00030047, 1, 2, // OpDecorate Block
        0x00040020, 2, 9, 1,                                                            // pointer to the push block
        0x0004003b, 2, 3, 9,                                                            // OpVariable
        0x00040020, 4, 9, 5,                                                            // pointer to a member
        0x00040020, 6, 1, 5 };                                                          // unrelated input
    for (uint32_t set : { 1u, 2u, 3u })
    {
        auto words = draws;
        assert(move_draw_constants_to_uniform(words, set));
        assert(words[9] == 3 && words[10] == 34 && words[11] == set);
        assert(words[13] == 3 && words[14] == 33 && words[15] == 1);
        assert(words[18] == 2 && words[23] == 2 && words[26] == 2 && words[30] == 1);
    }
    auto invalid = draws;
    invalid.pop_back();
    assert(!move_draw_constants_to_uniform(invalid, 1));
    const VkDevice device = reinterpret_cast<VkDevice>(static_cast<uintptr_t>(1));
    const xray::render::vulkan::ShaderModuleDispatch dispatch{ create_module, destroy_module };
    const uint32_t code[] = { 0x07230203, 0x00010000, 0, 1, 0 };
    const uint32_t vertex_entry[] = { 0x07230203, 0x00010000, 0, 2, 0, 0x0005000f, 0, 1, 0x6e69616d, 0 };
    assert(xray::render::vulkan::has_spirv_entry(vertex_entry, sizeof(vertex_entry), 0, "main"));
    assert(!xray::render::vulkan::has_spirv_entry(vertex_entry, sizeof(vertex_entry), 4, "main"));
    assert(!xray::render::vulkan::has_spirv_entry(vertex_entry, sizeof(vertex_entry), 0, "other"));
    uint32_t malformed[10]{};
    std::memcpy(malformed, vertex_entry, sizeof(vertex_entry));
    using xray::render::vulkan::has_spirv_entry;
    assert(has_spirv_entry(malformed, sizeof(malformed), 0, "main", VK_API_VERSION_1_0));
    malformed[1] = 0x00010300;
    assert(!has_spirv_entry(malformed, sizeof(malformed), 0, "main", VK_API_VERSION_1_0));
    assert(has_spirv_entry(malformed, sizeof(malformed), 0, "main", VK_API_VERSION_1_1));
    malformed[5] = 0x000b000f;
    assert(!xray::render::vulkan::has_spirv_entry(malformed, sizeof(malformed), 0, "main"));
    xr_string error;
    xray::render::vulkan::ShaderModule module;

    assert(!module.initialize(device, dispatch, code, sizeof(code) - 1, error));
    assert(!module.handle());
    assert(module.initialize(device, dispatch, code, sizeof(code), error));
    assert(module.handle());
    assert(create_count == 1);

    uint8_t unaligned[sizeof(code) + 1]{};
    std::memcpy(unaligned + 1, code, sizeof(code));
    assert(module.initialize_bytes(device, dispatch, unaligned + 1, sizeof(code), error));
    assert(create_count == 2);
    assert(destroy_count == 1);

    xray::render::vulkan::ShaderModule moved(std::move(module));
    assert(!module.handle());
    assert(moved.handle());
    moved.destroy();
    assert(destroy_count == 2);

    xray::render::vulkan::ShaderModuleCache cache;
    xray::render::vulkan::ShaderModule* first = nullptr;
    assert(cache.load("vk/level_opaque.vs.spv", device, dispatch, vertex_entry, sizeof(vertex_entry), 0, "main", first, error));
    assert(first && cache.size() == 1 && create_count == 3);
    xray::render::vulkan::ShaderModule* again = nullptr;
    assert(cache.load("vk/level_opaque.vs.spv", device, dispatch, vertex_entry, sizeof(vertex_entry), 0, "main", again, error));
    assert(first == again && create_count == 3);
    uint32_t changed_entry[10]{};
    std::memcpy(changed_entry, vertex_entry, sizeof(changed_entry));
    changed_entry[2] = 1;
    assert(!cache.load("vk/level_opaque.vs.spv", device, dispatch, changed_entry, sizeof(changed_entry), 0, "main", again, error));
    assert(!again && error.find("changed") != xr_string::npos && create_count == 3);
    assert(!cache.load("vk/invalid.ps.spv", device, dispatch, vertex_entry, sizeof(vertex_entry), 4, "main", again, error));
    assert(!again && cache.size() == 1 && create_count == 3);
    cache.clear();
    assert(destroy_count == 3 && !cache.size());
    assert(cache.load("vk/level_opaque.vs.spv", device, dispatch, vertex_entry, sizeof(vertex_entry), 0, "main", again, error));
    assert(again && create_count == 4);
    cache.clear();
    assert(destroy_count == 4);
}
