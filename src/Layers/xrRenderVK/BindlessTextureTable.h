#pragma once

#include "xrCommon/xr_unordered_map.h"
#include <vulkan/vulkan.h>
#include "NvrhiCommands.h"
#include <cstdint>
#include "xrCommon/xr_string.h"
#include <array>
#include <optional>

namespace xray::render::vulkan
{
// A level-scoped sampled-texture table. Call write() before submitting commands
// that use the slot, and keep every image and sampler alive until those commands
// complete. The owner waits for the device before destroy().
class BindlessTextureTable
{
public:
    ~BindlessTextureTable()
    {
        destroy();
    }

    BindlessTextureTable() = default;
    BindlessTextureTable(const BindlessTextureTable&) = delete;
    BindlessTextureTable& operator=(const BindlessTextureTable&) = delete;

    bool initialize(VkDevice device, PFN_vkGetDeviceProcAddr get, uint32_t capacity, xr_string& error, uint32_t cube_capacity = 0,
        nvrhi::IDevice* rhi = nullptr);
    // Sampled images and samplers have independent limits and can be
    // shared independently across materials and texture roles.
    bool initialize_separate(VkDevice device, PFN_vkGetDeviceProcAddr get, uint32_t image_capacity, uint32_t sampler_capacity, xr_string& error,
        nvrhi::IDevice* rhi = nullptr);
    bool write(uint32_t index, VkImageView view, VkSampler sampler, xr_string& error, VkImageLayout layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    bool write_cube(uint32_t index, VkImageView view, VkSampler sampler, xr_string& error, VkImageLayout layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    // Separate table entries are append-only for the lifetime of the table.
    // The returned shader index stores the image in bits 0..15 and the sampler in 16..31.
    std::optional<uint32_t> intern(const VkDescriptorImageInfo& image, xr_string& error, bool* full = nullptr);
    // Called after retirement of all consumers. Preserve shader indices
    // and sampler slots when only the backing image view changes.
    bool replace_view(VkImageView previous, VkImageView next);
    void destroy();

    VkDescriptorSetLayout layout() const
    {
        return m_layout;
    }

    TableBinding binding() const
    {
        return { m_set, m_table.Get() };
    }

    nvrhi::IDescriptorTable* table() const
    {
        return m_table.Get();
    }

    VkDescriptorSet set() const
    {
        return m_set;
    }

    uint32_t capacity() const
    {
        return m_capacity;
    }

    uint32_t cube_capacity() const
    {
        return m_separate ? 0 : m_secondary_capacity;
    }

    uint32_t sampler_capacity() const
    {
        return m_separate ? m_secondary_capacity : 0;
    }

    uint32_t interned_images() const
    {
        return static_cast<uint32_t>(m_images[0].size() + m_images[1].size());
    }

private:
    nvrhi::DescriptorTableHandle m_table;
    VkDevice m_device = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_layout = VK_NULL_HANDLE;
    VkDescriptorPool m_pool = VK_NULL_HANDLE;
    VkDescriptorSet m_set = VK_NULL_HANDLE;
    uint32_t m_capacity{};
    uint32_t m_secondary_capacity{};
    bool m_separate{};
    std::array<xr_unordered_map<VkImageView, uint32_t>, 2> m_images;
    xr_unordered_map<VkSampler, uint32_t> m_samplers;
    bool initialize_layout(VkDevice device, PFN_vkGetDeviceProcAddr get, uint32_t capacity, uint32_t secondary_capacity, bool separate, xr_string& error,
        nvrhi::IDevice* rhi);
    void update(const VkWriteDescriptorSet* writes, uint32_t count);
    bool write_binding(uint32_t binding, uint32_t index, VkDescriptorType type, const VkDescriptorImageInfo& image, xr_string& error);
    PFN_vkDestroyDescriptorSetLayout m_destroy_layout{};
    PFN_vkDestroyDescriptorPool m_destroy_pool{};
    PFN_vkUpdateDescriptorSets m_update_sets{};
};
} // namespace xray::render::vulkan
