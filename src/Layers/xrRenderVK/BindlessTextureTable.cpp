#include "BindlessTextureTable.h"
#include "xrCommon/xr_string.h"
#include <limits>

namespace xray::render::vulkan
{
namespace
{
template <typename T>
T procedure(VkDevice device, PFN_vkGetDeviceProcAddr get, const char* name)
{
    return reinterpret_cast<T>(get(device, name));
}
}

bool BindlessTextureTable::initialize(VkDevice device, PFN_vkGetDeviceProcAddr get, uint32_t capacity, xr_string& error, uint32_t cube_capacity,
    nvrhi::IDevice* rhi)
{
    return initialize_layout(device, get, capacity, cube_capacity, false, error, rhi);
}

bool BindlessTextureTable::initialize_separate(VkDevice device, PFN_vkGetDeviceProcAddr get, uint32_t image_capacity, uint32_t sampler_capacity,
    xr_string& error, nvrhi::IDevice* rhi)
{
    return initialize_layout(device, get, image_capacity, sampler_capacity, true, error, rhi);
}

bool BindlessTextureTable::initialize_layout(VkDevice device, PFN_vkGetDeviceProcAddr get, uint32_t capacity, uint32_t secondary_capacity, bool separate,
    xr_string& error, nvrhi::IDevice* rhi)
{
    destroy();
    constexpr uint32_t max_packed_capacity = 1u << 16;
    if (!device ||
        !get ||
        !capacity ||
        (separate && (!secondary_capacity || capacity > max_packed_capacity || secondary_capacity > max_packed_capacity)) ||
        (!separate && secondary_capacity > std::numeric_limits<uint32_t>::max() - capacity))
    {
        error = "bindless texture table needs a device and nonzero capacity";
        return false;
    }
    device_ = device;
    capacity_ = capacity;
    secondary_capacity_ = secondary_capacity;
    separate_ = separate;
    if (rhi)
    {
        table_ = rhi_commands::createTextureTable(*rhi, layout_, set_, capacity, secondary_capacity, separate);
        if (!table_)
        {
            error = "NVRHI texture table allocation failed";
            destroy();
            return false;
        }
        error.clear();
        return true;
    }
    const auto create_layout = procedure<PFN_vkCreateDescriptorSetLayout>(device, get, "vkCreateDescriptorSetLayout");
    destroy_layout_ = procedure<PFN_vkDestroyDescriptorSetLayout>(device, get, "vkDestroyDescriptorSetLayout");
    const auto create_pool = procedure<PFN_vkCreateDescriptorPool>(device, get, "vkCreateDescriptorPool");
    destroy_pool_ = procedure<PFN_vkDestroyDescriptorPool>(device, get, "vkDestroyDescriptorPool");
    const auto allocate = procedure<PFN_vkAllocateDescriptorSets>(device, get, "vkAllocateDescriptorSets");
    update_sets_ = procedure<PFN_vkUpdateDescriptorSets>(device, get, "vkUpdateDescriptorSets");
    const auto fail = [&](const char* message)
    {
        error = message;
        destroy();
        return false;
    };
    if (!create_layout || !destroy_layout_ || !create_pool || !destroy_pool_ || !allocate || !update_sets_)
        return fail("bindless texture descriptor procedures unavailable");

    constexpr auto combined = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    constexpr VkShaderStageFlags stages = VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    const VkDescriptorSetLayoutBinding bindings[]{
        { 0, separate ? VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE : combined,           capacity, stages, nullptr },
        { 1,       separate ? VK_DESCRIPTOR_TYPE_SAMPLER : combined, secondary_capacity, stages, nullptr }
    };
    const VkDescriptorBindingFlags flags[2]{ VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT | VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT,
        VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT | VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT };
    VkDescriptorSetLayoutBindingFlagsCreateInfo binding_flags{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO };
    binding_flags.bindingCount = secondary_capacity ? 2u : 1u;
    binding_flags.pBindingFlags = flags;
    VkDescriptorSetLayoutCreateInfo layout_info{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    layout_info.pNext = &binding_flags;
    layout_info.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;
    layout_info.bindingCount = binding_flags.bindingCount;
    layout_info.pBindings = bindings;
    if (create_layout(device, &layout_info, nullptr, &layout_) != VK_SUCCESS)
        return fail("bindless texture descriptor layout creation failed");

    const VkDescriptorPoolSize pool_sizes[]{
        { bindings[0].descriptorType, separate ? capacity : capacity + secondary_capacity },
        { bindings[1].descriptorType,                                  secondary_capacity }
    };
    VkDescriptorPoolCreateInfo pool_info{ VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    pool_info.flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT;
    pool_info.maxSets = 1;
    pool_info.poolSizeCount = separate ? 2u : 1u;
    pool_info.pPoolSizes = pool_sizes;
    if (create_pool(device, &pool_info, nullptr, &pool_) != VK_SUCCESS)
        return fail("bindless texture descriptor pool creation failed");

    VkDescriptorSetAllocateInfo allocate_info{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
    allocate_info.descriptorPool = pool_;
    allocate_info.descriptorSetCount = 1;
    allocate_info.pSetLayouts = &layout_;
    if (allocate(device, &allocate_info, &set_) != VK_SUCCESS)
        return fail("bindless texture descriptor allocation failed");
    error.clear();
    return true;
}

bool BindlessTextureTable::write(uint32_t index, VkImageView view, VkSampler sampler, xr_string& error, VkImageLayout layout)
{
    return write_binding(0, index, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, { sampler, view, layout }, error);
}

bool BindlessTextureTable::write_cube(uint32_t index, VkImageView view, VkSampler sampler, xr_string& error, VkImageLayout layout)
{
    return write_binding(1, index, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, { sampler, view, layout }, error);
}

std::optional<uint32_t> BindlessTextureTable::intern(const VkDescriptorImageInfo& image, xr_string& error, bool* full)
{
    if (full)
        *full = false;
    if (!separate_ ||
        !set_ ||
        !image.imageView ||
        !image.sampler ||
        (image.imageLayout != VK_IMAGE_LAYOUT_GENERAL && image.imageLayout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL))
    {
        error = "separate bindless texture descriptor is invalid";
        return std::nullopt;
    }

    auto& views = images_[image.imageLayout == VK_IMAGE_LAYOUT_GENERAL ? 0 : 1];
    const auto view = views.find(image.imageView);
    const auto sampler = samplers_.find(image.sampler);
    const auto image_index = view == views.end() ? uint32_t(images_[0].size() + images_[1].size()) : view->second;
    const auto sampler_index = sampler == samplers_.end() ? uint32_t(samplers_.size()) : sampler->second;
    if (image_index >= capacity_ || sampler_index >= secondary_capacity_)
    {
        if (full)
            *full = true;
        error = "separate bindless texture table is full";
        return std::nullopt;
    }

    VkWriteDescriptorSet writes[2];
    uint32_t count = 0;
    const auto append = [&](uint32_t binding, uint32_t index, VkDescriptorType type)
    {
        auto& write = writes[count++];
        write = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
        write.dstSet = set_;
        write.dstBinding = binding;
        write.dstArrayElement = index;
        write.descriptorCount = 1;
        write.descriptorType = type;
        write.pImageInfo = &image;
    };
    if (view == views.end())
    {
        append(0, image_index, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE);
        views.emplace(image.imageView, image_index);
    }
    if (sampler == samplers_.end())
    {
        append(1, sampler_index, VK_DESCRIPTOR_TYPE_SAMPLER);
        samplers_.emplace(image.sampler, sampler_index);
    }
    error.clear();
    if (count)
        update(writes, count);
    return image_index | (sampler_index << 16);
}

bool BindlessTextureTable::write_binding(uint32_t binding, uint32_t index, VkDescriptorType type, const VkDescriptorImageInfo& image, xr_string& error)
{
    const auto combined = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    const auto expected = !separate_ ? combined : binding ? VK_DESCRIPTOR_TYPE_SAMPLER : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    const auto capacity = binding ? secondary_capacity_ : capacity_;
    const bool valid_view = image.imageView && (image.imageLayout == VK_IMAGE_LAYOUT_GENERAL || image.imageLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    if (!set_ ||
        index >= capacity ||
        type != expected ||
        (type != VK_DESCRIPTOR_TYPE_SAMPLER && !valid_view) ||
        (type != VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE && !image.sampler))
    {
        error = "bindless texture descriptor write is invalid";
        return false;
    }
    VkWriteDescriptorSet write{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
    write.dstSet = set_;
    write.dstBinding = binding;
    write.dstArrayElement = index;
    write.descriptorCount = 1;
    write.descriptorType = type;
    write.pImageInfo = &image;
    update(&write, 1);
    error.clear();
    return true;
}

void BindlessTextureTable::update(const VkWriteDescriptorSet* writes, uint32_t count)
{
    if (table_)
        rhi_commands::writeTextureTable(*table_, writes, count);
    else
        update_sets_(device_, count, writes, 0, nullptr);
}

bool BindlessTextureTable::replace_view(VkImageView previous, VkImageView next)
{
    if (!separate_ || !previous || !next || previous == next)
        return false;
    // A cached native handle may have been reused after another asset was
    // released. In that case the caller must rebuild the page from scratch.
    for (const auto& map : images_)
        if (map.count(next))
            return false;
    for (size_t i = 0; i < images_.size(); ++i)
    {
        auto& map = images_[i];
        auto entry = map.extract(previous);
        if (entry.empty())
            continue;
        const VkDescriptorImageInfo image{ VK_NULL_HANDLE, next, i ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_GENERAL };
        VkWriteDescriptorSet write{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
        write.dstSet = set_;
        write.dstArrayElement = entry.mapped();
        write.descriptorCount = 1;
        write.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        write.pImageInfo = &image;
        update(&write, 1);
        entry.key() = next;
        map.insert(std::move(entry));
    }
    return true;
}

void BindlessTextureTable::destroy()
{
    if (table_)
        table_ = nullptr;
    else
    {
        if (device_ && pool_ && destroy_pool_)
            destroy_pool_(device_, pool_, nullptr);
        if (device_ && layout_ && destroy_layout_)
            destroy_layout_(device_, layout_, nullptr);
    }
    device_ = VK_NULL_HANDLE;
    layout_ = VK_NULL_HANDLE;
    pool_ = VK_NULL_HANDLE;
    set_ = VK_NULL_HANDLE;
    capacity_ = 0;
    secondary_capacity_ = 0;
    separate_ = false;
    for (auto& images : images_)
        images.clear();
    samplers_.clear();
    destroy_layout_ = nullptr;
    destroy_pool_ = nullptr;
    update_sets_ = nullptr;
}
} // namespace xray::render::vulkan
