#pragma once
#include "xrCommon/xr_vector.h"
#include <cstdint>
#include <cstring>
#include <string_view>
#include <vulkan/vulkan.h>

namespace xray::render::vulkan
{
class PipelineCacheFingerprint
{
public:
    explicit PipelineCacheFingerprint(std::string_view build)
    {
        constexpr std::string_view format = "vulkan-shader-assets-v1";
        append("format", format.data(), format.size());
        append("build", build.data(), build.size());
    }

    void append(std::string_view name, const void* bytes, size_t size)
    {
        append_size(name.size());
        append_bytes(name.data(), name.size());
        append_size(size);
        append_bytes(bytes, size);
    }

    uint64_t value() const
    {
        return m_value;
    }

private:
    void append_size(size_t size)
    {
        for (unsigned i = 0; i < 8; ++i)
            append_byte(uint8_t(uint64_t(size) >> (i * 8)));
    }

    void append_bytes(const void* bytes, size_t size)
    {
        const auto* data = static_cast<const uint8_t*>(bytes);
        for (size_t i = 0; i < size; ++i)
            append_byte(data[i]);
    }

    void append_byte(uint8_t byte)
    {
        m_value = (m_value ^ byte) * 1099511628211ull;
    }

    uint64_t m_value{ 14695981039346656037ull };
};

// The disk wrapper rejects partial writes before the driver sees its opaque
// data. Vulkan's header then limits reuse to a compatible physical device.
class PipelineCache
{
public:
    static constexpr size_t MAXIMUM_BYTES = 64u * 1024u * 1024u;
    static constexpr size_t WRAPPER_BYTES = 40;
    static constexpr size_t MAXIMUM_DISK_BYTES = MAXIMUM_BYTES + WRAPPER_BYTES;

    ~PipelineCache()
    {
        destroy();
    }

    PipelineCache() = default;
    PipelineCache(const PipelineCache&) = delete;
    PipelineCache& operator=(const PipelineCache&) = delete;

    bool initialize(VkDevice device, PFN_vkGetDeviceProcAddr get, const VkPhysicalDeviceProperties& properties, const xr_vector<uint8_t>& disk,
        uint64_t shader_fingerprint)
    {
        destroy();
        auto create = reinterpret_cast<PFN_vkCreatePipelineCache>(get(device, "vkCreatePipelineCache"));
        m_destroy = reinterpret_cast<PFN_vkDestroyPipelineCache>(get(device, "vkDestroyPipelineCache"));
        m_data = reinterpret_cast<PFN_vkGetPipelineCacheData>(get(device, "vkGetPipelineCacheData"));
        if (!create || !m_destroy || !m_data)
            return false;
        m_device = device;
        m_properties = properties;
        VkPipelineCacheCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
        if (compatible(disk, properties, shader_fingerprint))
        {
            info.initialDataSize = disk.size() - WRAPPER_BYTES;
            info.pInitialData = disk.data() + WRAPPER_BYTES;
        }
        m_loaded_bytes = info.initialDataSize;
        if (create(m_device, &info, nullptr, &m_handle) != VK_SUCCESS)
        {
            m_handle = VK_NULL_HANDLE;
            info.initialDataSize = 0;
            info.pInitialData = nullptr;
            m_loaded_bytes = 0;
            if (create(m_device, &info, nullptr, &m_handle) != VK_SUCCESS)
            {
                m_handle = VK_NULL_HANDLE;
                destroy();
                return false;
            }
        }
        return true;
    }

    VkPipelineCache handle() const
    {
        return m_handle;
    }

    size_t loaded_bytes() const
    {
        return m_loaded_bytes;
    }

    xr_vector<uint8_t> snapshot(uint64_t shader_fingerprint) const
    {
        if (!m_handle)
            return {};
        size_t size = 0;
        if (m_data(m_device, m_handle, &size, nullptr) != VK_SUCCESS || size > MAXIMUM_BYTES || size < 32)
            return {};
        xr_vector<uint8_t> result(size + WRAPPER_BYTES);
        if (m_data(m_device, m_handle, &size, result.data() + WRAPPER_BYTES) != VK_SUCCESS || size > MAXIMUM_BYTES || size < 32)
            return {};
        result.resize(size + WRAPPER_BYTES);
        std::memcpy(result.data(), "XRAYVKC3", 8);
        store(result.data() + 8, size);
        store(result.data() + 16, hash(result.data() + WRAPPER_BYTES, size));
        store(result.data() + 24, (uint64_t(m_properties.apiVersion) << 32) | m_properties.driverVersion);
        store(result.data() + 32, shader_fingerprint);
        return result;
    }

    static bool compatible(const xr_vector<uint8_t>& disk, const VkPhysicalDeviceProperties& p, uint64_t shader_fingerprint)
    {
        if (disk.size() < WRAPPER_BYTES + 32 || disk.size() > MAXIMUM_DISK_BYTES || std::memcmp(disk.data(), "XRAYVKC3", 8) != 0)
            return false;
        const size_t size = disk.size() - WRAPPER_BYTES;
        const auto* b = disk.data() + WRAPPER_BYTES;
        if (load(disk.data() + 8) != size ||
            load(disk.data() + 16) != hash(b, size) ||
            load(disk.data() + 24) != ((uint64_t(p.apiVersion) << 32) | p.driverVersion) ||
            load(disk.data() + 32) != shader_fingerprint)
            return false;
        uint32_t header[4];
        for (unsigned field = 0; field < 4; ++field)
            header[field] = uint32_t(load(b + field * 4));
        return header[0] >= 32 &&
            header[0] <= size &&
            header[1] == VK_PIPELINE_CACHE_HEADER_VERSION_ONE &&
            header[2] == p.vendorID &&
            header[3] == p.deviceID &&
            std::memcmp(b + 16, p.pipelineCacheUUID, VK_UUID_SIZE) == 0;
    }

    void destroy()
    {
        if (m_handle && m_destroy)
            m_destroy(m_device, m_handle, nullptr);
        m_handle = VK_NULL_HANDLE;
        m_device = VK_NULL_HANDLE;
        m_loaded_bytes = 0;
        m_properties = {};
    }

private:
    static uint64_t hash(const uint8_t* bytes, size_t size)
    {
        uint64_t h = 14695981039346656037ull;
        for (size_t i = 0; i < size; ++i)
        {
            h ^= bytes[i];
            h *= 1099511628211ull;
        }
        return h;
    }

    static uint64_t load(const uint8_t* bytes)
    {
        uint64_t n = 0;
        for (unsigned i = 0; i < 8; ++i)
            n |= uint64_t(bytes[i]) << (8 * i);
        return n;
    }

    static void store(uint8_t* bytes, uint64_t n)
    {
        for (unsigned i = 0; i < 8; ++i)
            bytes[i] = uint8_t(n >> (8 * i));
    }

    VkDevice m_device{};
    VkPipelineCache m_handle{};
    PFN_vkDestroyPipelineCache m_destroy{};
    PFN_vkGetPipelineCacheData m_data{};
    size_t m_loaded_bytes{};
    VkPhysicalDeviceProperties m_properties{};
};
} // namespace xray::render::vulkan
