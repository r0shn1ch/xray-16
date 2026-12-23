#pragma once

#include "DetailGroundHeightPass.h"
#include "xrCommon/xr_string.h"
#include "DetailInteractionPass.h"
#include "FrameContext.h"
#include "xrCommon/xr_vector.h"
#include "xrCommon/xr_smart_pointers.h"

#include <array>
#include <memory>

namespace xray::render::vulkan
{
// Owns the terrain and spring-field images independently of the swapchain.
// Record, submit and consume them on the same graphics+compute queue. The
// caller fences each descriptor/upload slot, commits only submitted work and
// waits for all users before destruction. The pool must outlive this object.
class DetailInteractionField
{
public:
    struct Ground
    {
        const BufferResource* cells{};
        const BufferResource* triangles{};
        uint32_t count{}, width{}, height{};
        int32_t offset_x{}, offset_z{};
        // Must change whenever cell or triangle contents change, regardless of
        // which fenced upload buffer holds the same logical ground stream.
        uint64_t revision{};
    };

    struct Output
    {
        VkImage image{};
        VkImageView view{};
        VkImage previous_image{};
        VkImageView previous_view{};
        VkSampler sampler{};
        float origin[2]{}, texel_size{};
        float previous_origin[2]{};
        uint32_t size{};
        bool previous_valid{};
    };

    DetailInteractionField() = default;

    ~DetailInteractionField()
    {
        destroy();
    }

    DetailInteractionField(const DetailInteractionField&) = delete;
    DetailInteractionField& operator=(const DetailInteractionField&) = delete;

    bool initialize(VkPhysicalDevice physical, VkDevice device, PFN_vkGetDeviceProcAddr get, const VkPhysicalDeviceLimits& limits,
        const VkPhysicalDeviceMemoryProperties& memory, const BufferResourceDispatch& buffers, const FrameDispatch& vk, FrameImagePool& pool,
        uint32_t frame_slots, VkPipelineCache cache, xr_string& error, uint32_t size = 1024, float texel_size = .0625f, float height_texel_size = .5f)
    {
        destroy();
        if (!physical ||
            !device ||
            !get ||
            !pool.initialized() ||
            !vk.get_format_properties ||
            !vk.create_image_view ||
            !vk.destroy_image_view ||
            !vk.cmd_pipeline_barrier ||
            !size ||
            size > 1024 ||
            !frame_slots ||
            !std::isfinite(texel_size) ||
            texel_size <= 0.f ||
            !std::isfinite(height_texel_size) ||
            height_texel_size <= 0.f)
        {
            error = "invalid detail interaction field configuration";
            return false;
        }
        const double height_size = std::ceil(double(size) * texel_size / height_texel_size) + 2.;
        if (height_size > limits.maxImageDimension2D || height_size > 16384 || size > limits.maxImageDimension2D)
        {
            error = "detail interaction image dimensions exceed device limits";
            return false;
        }
        for (VkFormat format : { VK_FORMAT_R32_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT })
        {
            VkFormatProperties properties{};
            vk.get_format_properties(physical, format, &properties);
            const auto required = VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
            if ((properties.optimalTilingFeatures & required) != required)
            {
                error = "detail interaction image format lacks storage or sampling support";
                return false;
            }
        }
        m_device = device;
        m_vk = vk;
        m_pool = &pool;
        m_size = size;
        m_texel_size = texel_size;
        m_height_texel_size = height_texel_size;
        m_height_size = static_cast<uint32_t>(height_size);
        auto create_sampler = reinterpret_cast<PFN_vkCreateSampler>(get(device, "vkCreateSampler"));
        m_destroy_sampler = reinterpret_cast<PFN_vkDestroySampler>(get(device, "vkDestroySampler"));
        m_clear = reinterpret_cast<PFN_vkCmdClearColorImage>(get(device, "vkCmdClearColorImage"));
        const auto fail = [&]
        {
            destroy();
            return false;
        };
        if (!create_sampler || !m_destroy_sampler || !m_clear)
        {
            error = "detail interaction image procedures unavailable";
            return fail();
        }
        VkSamplerCreateInfo sampler{ VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
        sampler.magFilter = sampler.minFilter = VK_FILTER_NEAREST;
        sampler.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sampler.addressModeU = sampler.addressModeV = sampler.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        if (create_sampler(m_device, &sampler, nullptr, &m_sampler) != VK_SUCCESS)
        {
            error = "cannot create detail interaction sampler";
            return fail();
        }
        for (unsigned i = 0; i < m_images.size(); ++i)
        {
            VkImageCreateInfo info{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
            info.imageType = VK_IMAGE_TYPE_2D;
            info.format = i == 2 ? VK_FORMAT_R32_SFLOAT : VK_FORMAT_R16G16B16A16_SFLOAT;
            const uint32_t dimension = i == 2 ? m_height_size : m_size;
            info.extent = { dimension, dimension, 1 };
            info.mipLevels = info.arrayLayers = 1;
            info.samples = VK_SAMPLE_COUNT_1_BIT;
            info.tiling = VK_IMAGE_TILING_OPTIMAL;
            info.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
            if (!m_pool->acquire(info, m_images[i], error))
                return fail();
            VkImageViewCreateInfo view{ VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
            view.image = m_images[i];
            view.viewType = VK_IMAGE_VIEW_TYPE_2D;
            view.format = info.format;
            view.subresourceRange = color_range();
            if (m_vk.create_image_view(m_device, &view, nullptr, &m_views[i]) != VK_SUCCESS ||
                !m_states.register_image(m_images[i], color_range(), ImageUse::Undefined, error))
            {
                if (error.empty())
                    error = "cannot create detail interaction image view";
                return fail();
            }
        }
        m_entities.resize(frame_slots);
        for (auto& entity : m_entities)
            if (!entity.initialize(m_device, 64 * sizeof(DetailInteractionEntity), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, memory, buffers, error))
                return fail();
        m_ground = xr_make_unique<DetailGroundHeightPass>();
        m_interaction = xr_make_unique<DetailInteractionPass>();
        if (!m_ground->initialize(m_device, get, limits, frame_slots, cache, error, buffers.nvrhi_device) ||
            !m_interaction->initialize(m_device, get, limits, frame_slots, cache, error, buffers.nvrhi_device))
            return fail();
        return true;
    }

    bool record(const FrameRecordingContext& frame, const Ground& source, const xr_vector<DetailInteractionEntity>& entities, const float camera[2],
        float delta, float frequency, float damping, Output& output, xr_string& error)
    {
        output = {};
        if (!m_interaction ||
            !frame.command_buffer ||
            frame.frame_index >= m_entities.size() ||
            m_pending ||
            (frame.command_queue_flags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) != (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT) ||
            entities.size() > 64 ||
            (source.count && (!source.cells || !source.triangles)))
        {
            error = "invalid detail interaction frame";
            return false;
        }
        DetailInteractionParameters params{};
        const float dummy_origin[2]{};
        if (!detail_interaction_parameters(params, camera, m_previous_origin.data(), m_valid, delta, frequency, damping, static_cast<uint32_t>(entities.size()),
                dummy_origin, m_height_texel_size, m_size, m_texel_size))
        {
            error = "invalid detail interaction parameters";
            return false;
        }
        DetailGroundHeightParameters ground{};
        ground.size = m_height_size;
        ground.texel_size = m_height_texel_size;
        ground.level_size[0] = source.width;
        ground.level_size[1] = source.height;
        ground.offset[0] = source.offset_x;
        ground.offset[1] = source.offset_z;
        ground.cell_count = source.count;
        for (unsigned axis = 0; axis < 2; ++axis)
        {
            ground.origin[axis] = std::floor(params.origin[axis] / m_height_texel_size) * m_height_texel_size - m_height_texel_size;
            params.height_origin[axis] = ground.origin[axis];
        }
        if (!entities.empty() && !m_entities[frame.frame_index].write(0, entities.data(), entities.size() * sizeof(DetailInteractionEntity), error))
            return false;
        m_pending_states = m_states;
        const uint32_t previous = m_last, current = m_last ^ 1u;
        const ImageStateDispatch dispatch{ m_vk.cmd_pipeline_barrier };
        auto transition = [&](unsigned i, ImageUse use)
        {
            return m_pending_states.transition(frame.command_buffer, m_images[i], use, dispatch, error, frame.command_queue_flags);
        };
        GroundKey key{};
        if (source.count)
        {
            key.revision = source.revision;
            key.count = source.count;
            key.width = source.width;
            key.height = source.height;
            key.offset_x = source.offset_x;
            key.offset_z = source.offset_z;
            key.origin = { ground.origin[0], ground.origin[1] };
        }
        const bool update_ground = !m_ground_valid || !(key == m_ground_key);
        if (update_ground && source.count)
        {
            if (!transition(2, ImageUse::StorageWrite) ||
                !m_ground->record(frame.command_buffer, frame.frame_index, *source.cells, *source.triangles, m_views[2], ground, error))
                return false;
        }
        else if (update_ground)
        {
            if (!transition(2, ImageUse::TransferDestination))
                return false;
            VkClearColorValue empty{};
            empty.float32[0] = -1e10f;
            const auto range = color_range();
            m_clear(frame.command_buffer, m_images[2], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &empty, 1, &range);
        }
        if (!transition(2, ImageUse::ComputeSampled) ||
            !transition(previous, ImageUse::StorageRead) ||
            !transition(current, ImageUse::StorageWrite) ||
            !m_interaction->record(frame.command_buffer, frame.frame_index, m_entities[frame.frame_index], m_views[previous], m_views[2], m_sampler, m_views[current],
                params, error) ||
            !transition(previous, ImageUse::ComputeSampled) ||
            !transition(current, ImageUse::ComputeSampled))
            return false;
        m_pending = true;
        m_pending_last = current;
        m_pending_ground_key = key;
        m_pending_origin = { params.origin[0], params.origin[1] };
        output.image = m_images[current];
        output.view = m_views[current];
        output.previous_image = m_images[previous];
        output.previous_view = m_views[previous];
        output.sampler = m_sampler;
        output.origin[0] = params.origin[0];
        output.origin[1] = params.origin[1];
        output.previous_origin[0] = params.previous_origin[0];
        output.previous_origin[1] = params.previous_origin[1];
        output.texel_size = m_texel_size;
        output.size = m_size;
        output.previous_valid = params.previous_valid != 0;
        return true;
    }

    // Commit after successful queue submission, not merely after recording.
    void commit()
    {
        if (!m_pending)
            return;
        m_states = std::move(m_pending_states);
        m_last = m_pending_last;
        m_previous_origin = m_pending_origin;
        m_ground_key = m_pending_ground_key;
        m_ground_valid = true;
        m_valid = true;
        m_pending = false;
    }

    void discard()
    {
        m_pending = false;
    }

    void reset_history()
    {
        m_valid = false;
        m_pending = false;
    }

    void destroy()
    {
        m_interaction.reset();
        m_ground.reset();
        m_entities.clear();
        if (m_device && m_destroy_sampler && m_sampler)
            m_destroy_sampler(m_device, m_sampler, nullptr);
        for (unsigned i = 0; i < m_images.size(); ++i)
        {
            if (m_device && m_vk.destroy_image_view && m_views[i])
                m_vk.destroy_image_view(m_device, m_views[i], nullptr);
            if (m_pool && m_images[i])
                m_pool->release(m_images[i]);
        }
        m_images = {};
        m_views = {};
        m_sampler = {};
        m_device = {};
        m_pool = nullptr;
        m_states = {};
        m_pending_states = {};
        m_previous_origin = {};
        m_valid = m_pending = false;
        m_last = 0;
        m_ground_key = {};
        m_pending_ground_key = {};
        m_ground_valid = false;
    }

private:
    struct GroundKey
    {
        uint64_t revision{};
        uint32_t count{}, width{}, height{};
        int32_t offset_x{}, offset_z{};
        std::array<float, 2> origin{};

        bool operator==(const GroundKey& other) const
        {
            return revision == other.revision &&
                count == other.count &&
                width == other.width &&
                height == other.height &&
                offset_x == other.offset_x &&
                offset_z == other.offset_z &&
                origin == other.origin;
        }
    };

    static VkImageSubresourceRange color_range()
    {
        return { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
    }

    VkDevice m_device{};
    FrameDispatch m_vk{};
    FrameImagePool* m_pool{};
    PFN_vkDestroySampler m_destroy_sampler{};
    PFN_vkCmdClearColorImage m_clear{};
    std::array<VkImage, 3> m_images{};
    std::array<VkImageView, 3> m_views{};
    VkSampler m_sampler{};
    xr_vector<BufferResource> m_entities;
    xr_unique_ptr<DetailGroundHeightPass> m_ground;
    xr_unique_ptr<DetailInteractionPass> m_interaction;
    ImageStateTracker m_states, m_pending_states;
    uint32_t m_size{}, m_height_size{}, m_last{}, m_pending_last{};
    float m_texel_size{}, m_height_texel_size{};
    std::array<float, 2> m_previous_origin{}, m_pending_origin{};
    GroundKey m_ground_key{}, m_pending_ground_key{};
    bool m_ground_valid{};
    bool m_valid{}, m_pending{};
};
} // namespace xray::render::vulkan
