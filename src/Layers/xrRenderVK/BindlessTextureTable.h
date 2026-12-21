#pragma once

#include "xrCommon/xr_unordered_map.h"
#include <vulkan/vulkan.h>
#include "NvrhiCommands.h"
#include <cstdint>
#include <string>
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

    bool initialize(VkDevice device, PFN_vkGetDeviceProcAddr get, uint32_t capacity, std::string& error, uint32_t cube_capacity = 0,
        nvrhi::IDevice* rhi = nullptr);
    // Sampled images and samplers have independent limits and can be
    // shared independently across materials and texture roles.
    bool initialize_separate(VkDevice device, PFN_vkGetDeviceProcAddr get, uint32_t image_capacity, uint32_t sampler_capacity, std::string& error,
        nvrhi::IDevice* rhi = nullptr);
    bool write(uint32_t index, VkImageView view, VkSampler sampler, std::string& error, VkImageLayout layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    bool write_cube(uint32_t index, VkImageView view, VkSampler sampler, std::string& error, VkImageLayout layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    // Separate table entries are append-only for the lifetime of the table.
    // The returned shader index stores the image in bits 0..15 and the sampler in 16..31.
    std::optional<uint32_t> intern(const VkDescriptorImageInfo& image, std::string& error, bool* full = nullptr);
    // Called after retirement of all consumers. Preserve shader indices
    // and sampler slots when only the backing image view changes.
    bool replace_view(VkImageView previous, VkImageView next);
    void destroy();

    VkDescriptorSetLayout layout() const
    {
        return layout_;
    }

    TableBinding binding() const
    {
        return { set_, table_.Get() };
    }

    nvrhi::IDescriptorTable* table() const
    {
        return table_.Get();
    }

    VkDescriptorSet set() const
    {
        return set_;
    }

    uint32_t capacity() const
    {
        return capacity_;
    }

    uint32_t cube_capacity() const
    {
        return separate_ ? 0 : secondary_capacity_;
    }

    uint32_t sampler_capacity() const
    {
        return separate_ ? secondary_capacity_ : 0;
    }

    uint32_t interned_images() const
    {
        return static_cast<uint32_t>(images_[0].size() + images_[1].size());
    }

private:
    nvrhi::DescriptorTableHandle table_;
    VkDevice device_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout layout_ = VK_NULL_HANDLE;
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    VkDescriptorSet set_ = VK_NULL_HANDLE;
    uint32_t capacity_{};
    uint32_t secondary_capacity_{};
    bool separate_{};
    std::array<xr_unordered_map<VkImageView, uint32_t>, 2> images_;
    xr_unordered_map<VkSampler, uint32_t> samplers_;
    bool initialize_layout(VkDevice device, PFN_vkGetDeviceProcAddr get, uint32_t capacity, uint32_t secondary_capacity, bool separate, std::string& error,
        nvrhi::IDevice* rhi);
    void update(const VkWriteDescriptorSet* writes, uint32_t count);
    bool write_binding(uint32_t binding, uint32_t index, VkDescriptorType type, const VkDescriptorImageInfo& image, std::string& error);
    PFN_vkDestroyDescriptorSetLayout destroy_layout_{};
    PFN_vkDestroyDescriptorPool destroy_pool_{};
    PFN_vkUpdateDescriptorSets update_sets_{};
};
} // namespace xray::render::vulkan
