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
    m_device = device;
    m_capacity = capacity;
    m_secondary_capacity = secondary_capacity;
    m_separate = separate;
    if (rhi)
    {
        m_table = rhi_commands::createTextureTable(*rhi, m_layout, m_set, capacity, secondary_capacity, separate);
        if (!m_table)
        {
            error = "NVRHI texture table allocation failed";
            destroy();
            return false;
        }
        error.clear();
        return true;
    }
    const auto create_layout = procedure<PFN_vkCreateDescriptorSetLayout>(device, get, "vkCreateDescriptorSetLayout");
    m_destroy_layout = procedure<PFN_vkDestroyDescriptorSetLayout>(device, get, "vkDestroyDescriptorSetLayout");
    const auto create_pool = procedure<PFN_vkCreateDescriptorPool>(device, get, "vkCreateDescriptorPool");
    m_destroy_pool = procedure<PFN_vkDestroyDescriptorPool>(device, get, "vkDestroyDescriptorPool");
    const auto allocate = procedure<PFN_vkAllocateDescriptorSets>(device, get, "vkAllocateDescriptorSets");
    m_update_sets = procedure<PFN_vkUpdateDescriptorSets>(device, get, "vkUpdateDescriptorSets");
    const auto fail = [&](const char* message)
    {
        error = message;
        destroy();
        return false;
    };
    if (!create_layout || !m_destroy_layout || !create_pool || !m_destroy_pool || !allocate || !m_update_sets)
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
    if (create_layout(device, &layout_info, nullptr, &m_layout) != VK_SUCCESS)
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
    if (create_pool(device, &pool_info, nullptr, &m_pool) != VK_SUCCESS)
        return fail("bindless texture descriptor pool creation failed");

    VkDescriptorSetAllocateInfo allocate_info{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
    allocate_info.descriptorPool = m_pool;
    allocate_info.descriptorSetCount = 1;
    allocate_info.pSetLayouts = &m_layout;
    if (allocate(device, &allocate_info, &m_set) != VK_SUCCESS)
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
    if (!m_separate ||
        !m_set ||
        !image.imageView ||
        !image.sampler ||
        (image.imageLayout != VK_IMAGE_LAYOUT_GENERAL && image.imageLayout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL))
    {
        error = "separate bindless texture descriptor is invalid";
        return std::nullopt;
    }

    auto& views = m_images[image.imageLayout == VK_IMAGE_LAYOUT_GENERAL ? 0 : 1];
    const auto view = views.find(image.imageView);
    const auto sampler = m_samplers.find(image.sampler);
    const auto image_index = view == views.end() ? uint32_t(m_images[0].size() + m_images[1].size()) : view->second;
    const auto sampler_index = sampler == m_samplers.end() ? uint32_t(m_samplers.size()) : sampler->second;
    if (image_index >= m_capacity || sampler_index >= m_secondary_capacity)
    {
        if (full)
            *full = true;
        error = "separate bindless texture table is full";
        return std::nullopt;
    }

    // gfxstream can read ignored handles that the Vulkan validation layer leaves wrapped.
    const VkDescriptorImageInfo descriptors[2]{
        { VK_NULL_HANDLE, image.imageView, image.imageLayout },
        { image.sampler, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED },
    };
    VkWriteDescriptorSet writes[2];
    uint32_t count = 0;
    const auto append = [&](uint32_t binding, uint32_t index, VkDescriptorType type)
    {
        auto& write = writes[count++];
        write = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
        write.dstSet = m_set;
        write.dstBinding = binding;
        write.dstArrayElement = index;
        write.descriptorCount = 1;
        write.descriptorType = type;
        write.pImageInfo = &descriptors[binding];
    };
    if (view == views.end())
    {
        append(0, image_index, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE);
        views.emplace(image.imageView, image_index);
    }
    if (sampler == m_samplers.end())
    {
        append(1, sampler_index, VK_DESCRIPTOR_TYPE_SAMPLER);
        m_samplers.emplace(image.sampler, sampler_index);
    }
    error.clear();
    if (count)
        update(writes, count);
    return image_index | (sampler_index << 16);
}

bool BindlessTextureTable::write_binding(uint32_t binding, uint32_t index, VkDescriptorType type, const VkDescriptorImageInfo& image, xr_string& error)
{
    const auto combined = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    const auto expected = !m_separate ? combined : binding ? VK_DESCRIPTOR_TYPE_SAMPLER : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    const auto capacity = binding ? m_secondary_capacity : m_capacity;
    const bool valid_view = image.imageView && (image.imageLayout == VK_IMAGE_LAYOUT_GENERAL || image.imageLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    if (!m_set ||
        index >= capacity ||
        type != expected ||
        (type != VK_DESCRIPTOR_TYPE_SAMPLER && !valid_view) ||
        (type != VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE && !image.sampler))
    {
        error = "bindless texture descriptor write is invalid";
        return false;
    }
    VkWriteDescriptorSet write{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
    write.dstSet = m_set;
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
    if (m_table)
        rhi_commands::writeTextureTable(*m_table, writes, count);
    else
        m_update_sets(m_device, count, writes, 0, nullptr);
}

bool BindlessTextureTable::replace_view(VkImageView previous, VkImageView next)
{
    if (!m_separate || !previous || !next || previous == next)
        return false;
    // A cached native handle may have been reused after another asset was
    // released. In that case the caller must rebuild the page from scratch.
    for (const auto& map : m_images)
        if (map.count(next))
            return false;
    for (size_t i = 0; i < m_images.size(); ++i)
    {
        auto& map = m_images[i];
        auto entry = map.extract(previous);
        if (entry.empty())
            continue;
        const VkDescriptorImageInfo image{ VK_NULL_HANDLE, next, i ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_GENERAL };
        VkWriteDescriptorSet write{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
        write.dstSet = m_set;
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
    if (m_table)
        m_table = nullptr;
    else
    {
        if (m_device && m_pool && m_destroy_pool)
            m_destroy_pool(m_device, m_pool, nullptr);
        if (m_device && m_layout && m_destroy_layout)
            m_destroy_layout(m_device, m_layout, nullptr);
    }
    m_device = VK_NULL_HANDLE;
    m_layout = VK_NULL_HANDLE;
    m_pool = VK_NULL_HANDLE;
    m_set = VK_NULL_HANDLE;
    m_capacity = 0;
    m_secondary_capacity = 0;
    m_separate = false;
    for (auto& images : m_images)
        images.clear();
    m_samplers.clear();
    m_destroy_layout = nullptr;
    m_destroy_pool = nullptr;
    m_update_sets = nullptr;
}
} // namespace xray::render::vulkan
