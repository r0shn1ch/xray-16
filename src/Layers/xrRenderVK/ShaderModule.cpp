#include "ShaderModule.h"
#include "xrCommon/xr_vector.h"
#include "xrCommon/xr_smart_pointers.h"

#include <algorithm>
#include <cstring>
#include <utility>

namespace xray::render::vulkan
{
namespace
{
constexpr uint32_t SpirvMagic = 0x07230203;
}

uint64_t shader_bytes_fingerprint(const void* bytes, size_t size)
{
    uint64_t value = 14695981039346656037ull;
    const auto* data = static_cast<const uint8_t*>(bytes);
    for (size_t i = 0; i < size; ++i)
        value = (value ^ data[i]) * 1099511628211ull;
    for (unsigned i = 0; i < 8; ++i)
        value = (value ^ uint8_t(uint64_t(size) >> (i * 8))) * 1099511628211ull;
    return value;
}

bool has_spirv_entry(const void* bytes, size_t size, uint32_t stage, const char* entry, uint32_t api_version)
{
    if (!bytes || !entry || !*entry || size < 20 || size % sizeof(uint32_t))
        return false;
    xr_vector<uint32_t> words(size / sizeof(uint32_t));
    std::memcpy(words.data(), bytes, size);
    if (words[0] != SpirvMagic || !words[3] || words[4])
        return false;
    if (api_version < VK_API_VERSION_1_1 && words[1] != 0x00010000)
        return false;
    bool found = false;
    for (size_t offset = 5; offset < words.size();)
    {
        const uint32_t count = words[offset] >> 16;
        const uint32_t opcode = words[offset] & 0xffffu;
        if (!count || count > words.size() - offset)
            return false;
        if (opcode == 15 && count >= 4 && words[offset + 1] == stage)
        {
            const char* name = reinterpret_cast<const char*>(words.data() + offset + 3);
            const size_t capacity = (count - 3) * sizeof(uint32_t);
            const void* terminator = std::memchr(name, 0, capacity);
            if (terminator &&
                std::strlen(entry) == static_cast<size_t>(static_cast<const char*>(terminator) - name) &&
                std::memcmp(name, entry, std::strlen(entry)) == 0)
                found = true;
        }
        offset += count;
    }
    return found;
}

bool strip_vertex_output(xr_vector<uint32_t>& code, uint32_t location)
{
    if (code.size() < 5 || code[0] != SpirvMagic)
        return false;
    // Only handle the single-entry, flat interface emitted by the game
    // compiler. Inputs may share the same location as outputs.
    xr_vector<uint32_t> candidates;
    uint32_t id = 0;
    size_t entry = 0, first_interface = 0;
    for (size_t i = 5; i < code.size();)
    {
        const auto count = code[i] >> 16, op = code[i] & 0xffffu;
        if (!count || count > code.size() - i)
            return false;
        if (op == 15) // OpEntryPoint
        {
            if (entry || count < 4 || code[i + 1] != 0)
                return false;
            entry = i;
            first_interface = i + 3;
            while (first_interface < i + count && code[first_interface++] >> 24)
            {}
        }
        if (op == 71 && count == 4 && code[i + 2] == 30 && code[i + 3] == location)
            candidates.push_back(code[i + 1]);
        if (op == 59 && count == 4 && code[i + 3] == 3 && std::find(candidates.begin(), candidates.end(), code[i + 2]) != candidates.end())
        {
            if (id)
                return false;
            id = code[i + 2];
        }
        i += count;
    }
    if (!entry || !id)
        return false;
    xr_vector<uint32_t> result(code.begin(), code.begin() + 5);
    result.reserve(code.size());
    for (size_t i = 5; i < code.size();)
    {
        const auto count = code[i] >> 16, op = code[i] & 0xffffu;
        const auto begin = code.begin() + i, end = begin + count;
        if (i == entry)
        {
            const auto field = std::find(code.begin() + first_interface, end, id);
            if (field == end)
                return false;
            result.push_back(code[i] - (1u << 16));
            result.insert(result.end(), begin + 1, field);
            result.insert(result.end(), field + 1, end);
        }
        else if (!((op == 5 || op == 71 || op == 62) && count >= 3 && code[i + 1] == id) && !(op == 59 && count == 4 && code[i + 2] == id))
        {
            // Access chains, loads, or unknown uses require the original
            // interface. A literal matching the ID is a safe false positive.
            // OpMemberDecorate addresses a struct type, never a variable.
            // Its literal byte offset can equal the output ID.
            if (op != 72 && std::find(begin + 1, end, id) != end)
                return false;
            result.insert(result.end(), begin, end);
        }
        i += count;
    }
    code.swap(result);
    return true;
}

// The engine's draw blocks use explicit offsets and std140-compatible rows.
// Keep the original module for reflection and disk caching. Adapt only the
// copy handed to Vulkan, including pointers used by OpAccessChain.
bool move_draw_constants_to_uniform(xr_vector<uint32_t>& code, uint32_t set)
{
    if (code.size() < 5 || code[0] != SpirvMagic || !set)
        return false;
    constexpr uint32_t push = 9, uniform = 2;
    uint32_t variable = 0;
    size_t annotations_end = 0;
    for (size_t i = 5; i < code.size();)
    {
        const auto count = code[i] >> 16;
        const auto op = code[i] & 0xffffu;
        if (!count || count > code.size() - i)
            return false;
        if (op == 71 || op == 72) // OpDecorate / OpMemberDecorate
            annotations_end = i + count;
        if (op == 32 && count == 4 && code[i + 2] == push) // OpTypePointer
            code[i + 2] = uniform;
        if (op == 59 && count >= 4 && code[i + 3] == push) // OpVariable
        {
            if (variable || !code[i + 2] || code[i + 2] >= code[3])
                return false;
            variable = code[i + 2];
            code[i + 3] = uniform;
        }
        i += count;
    }
    if (variable)
    {
        if (!annotations_end)
            return false;
        constexpr uint32_t decorate = (4u << 16) | 71u;
        code.insert(code.begin() + annotations_end,
            {
                decorate, variable, 34u, set, // DescriptorSet
                decorate, variable, 33u, 1u   // Binding
            });
    }
    return true;
}

ShaderModule::~ShaderModule()
{
    destroy();
}

ShaderModule::ShaderModule(ShaderModule&& other) noexcept
{
    *this = std::move(other);
}

ShaderModule& ShaderModule::operator=(ShaderModule&& other) noexcept
{
    if (this != &other)
    {
        destroy();
        m_device = other.m_device;
        m_module = other.m_module;
        m_destroy = other.m_destroy;
        other.m_device = VK_NULL_HANDLE;
        other.m_module = VK_NULL_HANDLE;
        other.m_destroy = nullptr;
    }
    return *this;
}

bool ShaderModule::initialize(VkDevice device, const ShaderModuleDispatch& dispatch, const uint32_t* code, size_t size, std::string& error)
{
    destroy();
    if (!device || !dispatch.create || !dispatch.destroy || !code || size < 5 * sizeof(uint32_t) || size % sizeof(uint32_t) != 0 || code[0] != SpirvMagic)
    {
        error = "invalid SPIR-V shader module input";
        return false;
    }

    xr_vector<uint32_t> adapted;
    if (dispatch.draw_uniform_set)
    {
        adapted.assign(code, code + size / sizeof(uint32_t));
        if (!move_draw_constants_to_uniform(adapted, dispatch.draw_uniform_set))
        {
            error = "cannot adapt SPIR-V draw constants to a uniform buffer";
            return false;
        }
        code = adapted.data();
        size = adapted.size() * sizeof(uint32_t);
    }

    VkShaderModuleCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    info.codeSize = size;
    info.pCode = code;
    const VkResult result = dispatch.create(device, &info, nullptr, &m_module);
    if (result != VK_SUCCESS)
    {
        m_module = VK_NULL_HANDLE;
        error = "vkCreateShaderModule failed: VkResult=" + std::to_string(static_cast<int>(result));
        return false;
    }

    m_device = device;
    m_destroy = dispatch.destroy;
    error.clear();
    return true;
}

bool ShaderModule::initialize_bytes(VkDevice device, const ShaderModuleDispatch& dispatch, const void* bytes, size_t size, std::string& error)
{
    if (!bytes || size < 5 * sizeof(uint32_t) || size % sizeof(uint32_t))
    {
        destroy();
        error = "invalid SPIR-V shader module input";
        return false;
    }
    xr_vector<uint32_t> words(size / sizeof(uint32_t));
    std::memcpy(words.data(), bytes, size);
    return initialize(device, dispatch, words.data(), size, error);
}

void ShaderModule::destroy()
{
    if (m_device && m_module && m_destroy)
        m_destroy(m_device, m_module, nullptr);
    m_device = VK_NULL_HANDLE;
    m_module = VK_NULL_HANDLE;
    m_destroy = nullptr;
}

ShaderModule* ShaderModuleCache::find(const std::string& key) const
{
    const auto it = modules_.find(key);
    return it == modules_.end() ? nullptr : it->second.module.get();
}

bool ShaderModuleCache::load(const std::string& key, VkDevice device, const ShaderModuleDispatch& dispatch, const void* bytes, size_t size, uint32_t stage,
    const char* entry, ShaderModule*& result, std::string& error)
{
    result = nullptr;
    if (key.empty() || !has_spirv_entry(bytes, size, stage, entry, dispatch.api_version))
    {
        error = "invalid SPIR-V stage or entry for '" + key + "'";
        return false;
    }
    const uint64_t fingerprint = shader_bytes_fingerprint(bytes, size);
    if (const auto found = modules_.find(key); found != modules_.end())
    {
        if (found->second.fingerprint != fingerprint || found->second.device != device)
        {
            error = "cached SPIR-V changed for '" + key + "'; rebuild after GPU idle";
            return false;
        }
        result = found->second.module.get();
        error.clear();
        return true;
    }
    auto module = xr_make_unique<ShaderModule>();
    if (!module->initialize_bytes(device, dispatch, bytes, size, error))
        return false;
    result = module.get();
    modules_.emplace(key, Entry{ std::move(module), fingerprint, device });
    return true;
}
} // namespace xray::render::vulkan
