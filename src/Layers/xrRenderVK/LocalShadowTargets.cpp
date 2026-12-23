#include "LocalShadowTargets.h"
#include "xrCommon/xr_string.h"
#include "NvrhiCommands.h"
#include "ShadowRenderPass.h"
#include "../xrRenderGraph/LocalAtlasAllocator.h"

namespace xray::render::vulkan
{
bool LocalShadowTargets::initialize(VkDevice device, VkFormat format, uint32_t count, const VkPhysicalDeviceMemoryProperties& memory,
    const FrameDispatch& dispatch, const BufferResourceDispatch& buffers, PFN_vkCreateSampler create_sampler, PFN_vkDestroySampler destroy_sampler,
    xr_string& error, VkDeviceSize uniform_alignment, FrameImagePool* image_pool)
{
    destroy();
    if (!device ||
        format == VK_FORMAT_UNDEFINED ||
        !count ||
        count > 16 ||
        !dispatch.create_image ||
        !dispatch.destroy_image ||
        !dispatch.get_image_memory_requirements ||
        !dispatch.allocate_memory ||
        !dispatch.free_memory ||
        !dispatch.bind_image_memory ||
        !dispatch.create_image_view ||
        !dispatch.destroy_image_view ||
        !dispatch.create_framebuffer ||
        !dispatch.destroy_framebuffer ||
        !dispatch.create_render_pass ||
        !dispatch.destroy_render_pass ||
        !dispatch.cmd_begin_render_pass ||
        !dispatch.cmd_end_render_pass ||
        !create_sampler ||
        !destroy_sampler)
    {
        error = "local shadow targets need complete image procedures";
        return false;
    }
    m_barrier_aspects = VK_IMAGE_ASPECT_DEPTH_BIT;
    if (format == VK_FORMAT_D24_UNORM_S8_UINT || format == VK_FORMAT_D32_SFLOAT_S8_UINT || format == VK_FORMAT_D16_UNORM_S8_UINT)
        m_barrier_aspects |= VK_IMAGE_ASPECT_STENCIL_BIT;
    m_device = device;
    m_vk = dispatch;
    m_memory = memory;
    m_buffers = buffers;
    m_image_pool = image_pool;
    const VkDeviceSize alignment = uniform_alignment ? uniform_alignment : 1;
    m_uniform_stride = (sizeof(LocalLightUniform) + alignment - 1) / alignment * alignment;
    m_destroy_sampler = destroy_sampler;
    VkAttachmentDescription depth{};
    depth.format = format;
    depth.samples = VK_SAMPLE_COUNT_1_BIT;
    depth.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    depth.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    depth.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    depth.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    depth.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    depth.finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
    const VkAttachmentReference reference{ 0, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL };
    VkSubpassDescription subpass{};
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.pDepthStencilAttachment = &reference;
    VkRenderPassCreateInfo pass{ VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO };
    pass.attachmentCount = 1;
    pass.pAttachments = &depth;
    pass.subpassCount = 1;
    pass.pSubpasses = &subpass;
    pass.dependencyCount = static_cast<uint32_t>(SHADOW_SUBPASS_DEPENDENCIES.size());
    pass.pDependencies = SHADOW_SUBPASS_DEPENDENCIES.data();
    if (m_vk.targets.create(m_vk.create_render_pass, device, pass, &m_pass) != VK_SUCCESS)
    {
        error = "cannot create local shadow render pass";
        destroy();
        return false;
    }
    depth.initialLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
    if (m_vk.targets.create(m_vk.create_render_pass, device, pass, &m_tile_pass) != VK_SUCCESS)
    {
        error = "cannot create local shadow tile pass";
        destroy();
        return false;
    }
    depth.initialLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    if (m_vk.targets.create(m_vk.create_render_pass, device, pass, &m_graph_pass) != VK_SUCCESS)
    {
        error = "cannot create graph-managed local shadow pass";
        destroy();
        return false;
    }
    if (m_vk.cmd_clear_attachments)
    {
        depth.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        if (m_vk.targets.create(m_vk.create_render_pass, device, pass, &m_cache_pass) != VK_SUCCESS)
        {
            error = "cannot create local shadow cache pass";
            destroy();
            return false;
        }
    }
    m_image_count = count;
    m_cache_index = count;
    VkSamplerCreateInfo sampler{ VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
    sampler.magFilter = sampler.minFilter = VK_FILTER_NEAREST;
    sampler.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sampler.addressModeU = sampler.addressModeV = sampler.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sampler.maxLod = VK_LOD_CLAMP_NONE;
    sampler.maxAnisotropy = 1.f;
    if (create_sampler(device, &sampler, nullptr, &m_sampler) != VK_SUCCESS)
    {
        error = "cannot create local shadow sampler";
        destroy();
        return false;
    }
    framegraph::LocalAtlasAllocator atlas;
    // Keep the original atlas dimensions. The extra slots use smaller tiles.
    constexpr uint32_t full_size_faces = LOCAL_SHADOW_LARGE_SLOTS * LOCAL_SHADOW_FACES;
    for (uint32_t face = 0; face < full_size_faces; ++face)
    {
        const auto node = atlas.Alloc(atlas.LevelOf(LOCAL_SHADOW_SIZE));
        if (node == UINT32_MAX)
        {
            error = "local shadow atlas cannot fit the configured faces";
            destroy();
            return false;
        }
        uint32_t x{}, y{}, size{};
        atlas.Rect(node, x, y, size);
        m_tiles[face] = {
            { int32_t(x), int32_t(y) },
            {       size,       size }
        };
        m_atlas_extent.width = std::max(m_atlas_extent.width, x + size);
        m_atlas_extent.height = std::max(m_atlas_extent.height, y + size);
    }
    atlas.Reset(m_atlas_extent.width, m_atlas_extent.height);
    for (uint32_t face = 0; face < m_fixed_tiles.size(); ++face)
    {
        const uint32_t resolution = face < full_size_faces ? LOCAL_SHADOW_SIZE : LOCAL_SHADOW_MIN_SIZE;
        const auto node = atlas.Alloc(atlas.LevelOf(resolution));
        if (node == UINT32_MAX)
        {
            error = "local shadow atlas cannot reserve the minimum-size faces";
            destroy();
            return false;
        }
        uint32_t x{}, y{}, size{};
        atlas.Rect(node, x, y, size);
        m_fixed_tiles[face] = {
            { int32_t(x), int32_t(y) },
            {       size,       size }
        };
    }
    m_targets.resize(count + (caching() ? 1 : 0));
    for (Target& target : m_targets)
    {
        VkImageCreateInfo image{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
        image.imageType = VK_IMAGE_TYPE_2D;
        image.format = format;
        image.extent = { m_atlas_extent.width, m_atlas_extent.height, 1 };
        image.mipLevels = 1;
        image.arrayLayers = 1;
        image.samples = VK_SAMPLE_COUNT_1_BIT;
        image.tiling = VK_IMAGE_TILING_OPTIMAL;
        image.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        image.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (m_image_pool)
        {
            if (!m_image_pool->acquire(image, target.image, error, ImageOwner::Shadow))
            {
                error = "local shadow array: " + error;
                destroy();
                return false;
            }
        }
        else
        {
            if (m_vk.create_image(device, &image, nullptr, &target.image) != VK_SUCCESS)
            {
                error = "cannot create local shadow array";
                destroy();
                return false;
            }
            VkMemoryRequirements requirements{};
            m_vk.get_image_memory_requirements(device, target.image, &requirements);
            uint32_t type = UINT32_MAX;
            for (uint32_t i = 0; i < memory.memoryTypeCount; ++i)
                if ((requirements.memoryTypeBits & (1u << i)) && (memory.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
                {
                    type = i;
                    break;
                }
            if (type == UINT32_MAX)
            {
                error = "no device-local memory for local shadows";
                destroy();
                return false;
            }
            VkMemoryAllocateInfo allocation{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
            allocation.allocationSize = requirements.size;
            allocation.memoryTypeIndex = type;
            if (m_vk.allocate_memory(device, &allocation, nullptr, &target.memory) != VK_SUCCESS ||
                m_vk.bind_image_memory(device, target.image, target.memory, 0) != VK_SUCCESS)
            {
                error = "cannot bind local shadow array";
                destroy();
                return false;
            }
        }
        VkImageViewCreateInfo view{ VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
        view.image = target.image;
        view.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
        view.format = format;
        view.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
        view.subresourceRange.levelCount = 1;
        view.subresourceRange.layerCount = 1;
        if (m_vk.create_image_view(device, &view, nullptr, &target.array_view) != VK_SUCCESS)
        {
            error = "cannot create local shadow array view";
            destroy();
            return false;
        }
        VkFramebufferCreateInfo framebuffer{ VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO };
        framebuffer.renderPass = m_pass;
        framebuffer.attachmentCount = 1;
        framebuffer.pAttachments = &target.array_view;
        framebuffer.width = m_atlas_extent.width;
        framebuffer.height = m_atlas_extent.height;
        framebuffer.layers = 1;
        if (m_vk.targets.create(m_vk.create_framebuffer, device, framebuffer, &target.framebuffer) != VK_SUCCESS)
        {
            error = "cannot create local shadow atlas framebuffer";
            destroy();
            return false;
        }
        if (!target.constants.initialize(device, m_uniform_stride * LOCAL_LIGHT_CAPACITY, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, memory, buffers, error))
        {
            destroy();
            return false;
        }
    }
    error.clear();
    return true;
}

bool LocalShadowTargets::reserve_lights(uint32_t image, size_t count, xr_string& error)
{
    if (image >= m_image_count)
        return false;
    auto& constants = m_targets[image].constants;
    if (count <= constants.size() / m_uniform_stride)
        return true;
    const size_t capacity = std::max(count, size_t(constants.size() / m_uniform_stride) * 2);
    BufferResource replacement;
    if (!replacement.initialize(m_device, m_uniform_stride * capacity, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, m_memory, m_buffers, error))
        return false;
    constants = std::move(replacement);
    return true;
}

void LocalShadowTargets::layout_tiles(const std::array<TileRequest, LOCAL_SHADOW_SLOTS>& requests)
{
    if (m_tile_layout_valid &&
        std::equal(requests.begin(), requests.end(), m_last_tile_requests.begin(),
            [](const TileRequest& a, const TileRequest& b)
            {
                return a.resolution == b.resolution && a.faces == b.faces;
            }))
        return;
    // Keep every face at a stable address. An unrelated light appearing at
    // the screen edge must not relocate and rerasterize cached shadow faces.
    for (uint32_t slot = 0; slot < requests.size(); ++slot)
        for (uint32_t face = 0; face < LOCAL_SHADOW_FACES; ++face)
        {
            const uint32_t index = slot * LOCAL_SHADOW_FACES + face;
            const auto& reserved = m_fixed_tiles[index];
            const uint32_t size = face < requests[slot].faces ? std::min(requests[slot].resolution, reserved.extent.width) : 0u;
            auto& current = m_tiles[index];
            // The static layer has fixed tile addresses. Hiding a face only
            // disables sampling. Its contents survive until overwritten.
            // Animated casters are drawn separately in the dynamic atlas.
            current = {
                reserved.offset, { size, size }
            };
        }
    m_last_tile_requests = requests;
    m_tile_layout_valid = true;
}

VkExtent2D LocalShadowTargets::face_extent(uint32_t slot, uint32_t face) const
{
    if (slot >= LOCAL_SHADOW_SLOTS || face >= LOCAL_SHADOW_FACES)
        return {};
    return m_tiles[slot * LOCAL_SHADOW_FACES + face].extent;
}

bool LocalShadowTargets::light_tiles(const LocalLightUniform& light, int32_t (&tiles)[LOCAL_SHADOW_FACES][4], const FaceMasks& dynamic_faces) const
{
    const float requested_base = light.shadow_params[0];
    if (!(light.shadow_params[2] > .5f && requested_base >= 0.f && requested_base <= static_cast<float>(m_tiles.size() - LOCAL_SHADOW_FACES)))
        return false;
    const uint32_t base = static_cast<uint32_t>(requested_base);
    if (requested_base != static_cast<float>(base) || base % LOCAL_SHADOW_FACES != 0)
        return false;
    for (uint32_t face = 0; face < LOCAL_SHADOW_FACES; ++face)
    {
        const auto& tile = m_tiles[base + face];
        tiles[face][0] = tile.offset.x;
        tiles[face][1] = tile.offset.y;
        tiles[face][2] = int32_t(tile.extent.width);
        tiles[face][3] = (dynamic_faces[base / LOCAL_SHADOW_FACES] & (1u << face)) ? 0 : ~0;
    }
    return true;
}

bool LocalShadowTargets::write_light(uint32_t image, uint32_t index, const LocalLightUniform& value, const FaceMasks& dynamic_faces, xr_string& error)
{
    if (image >= m_image_count || index >= m_targets[image].constants.size() / m_uniform_stride)
        return false;
    LocalLightUniform uniform = value;
    if (!light_tiles(value, uniform.shadow_tiles, dynamic_faces))
        uniform.shadow_params[2] = 0.f;
    return m_targets[image].constants.write(VkDeviceSize(index) * m_uniform_stride, &uniform, sizeof(uniform), error);
}

bool LocalShadowTargets::initialize_layers(const FrameRecordingContext& frame, bool graph_managed_layouts)
{
    if (!frame.command_buffer || frame.image_index >= m_image_count)
        return false;
    const auto initialize = [&](Target& target)
    {
        if (target.initialized)
            return true;
        VkRenderPassBeginInfo begin{ VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO };
        begin.renderPass = graph_managed_layouts ? m_graph_pass : m_pass;
        begin.framebuffer = target.framebuffer;
        begin.renderArea.extent = m_atlas_extent;
        VkClearValue clear{};
        clear.depthStencil = { 1.f, 0 };
        begin.clearValueCount = 1;
        begin.pClearValues = &clear;
        rhi_commands::beginPass(m_vk.cmd_begin_render_pass, frame.command_buffer, &begin, VK_SUBPASS_CONTENTS_INLINE, 1, &m_vk.targets);
        rhi_commands::endPass(m_vk.cmd_end_render_pass, frame.command_buffer);
        target.initialized = true;
        return true;
    };
    if (!initialize(m_targets[frame.image_index]))
        return false;
    if (caching() && !initialize(m_targets[m_cache_index]))
        return false;
    return true;
}

bool LocalShadowTargets::begin_face(const FrameRecordingContext& frame, uint32_t slot, uint32_t face, FrameRecordingContext& shadow_frame, bool cached,
    bool graph_managed_layouts) const
{
    if (!frame.command_buffer ||
        frame.image_index >= m_image_count ||
        slot >= LOCAL_SHADOW_SLOTS ||
        face >= LOCAL_SHADOW_FACES ||
        (cached && !caching()) ||
        !face_extent(slot, face).width)
        return false;
    const VkFramebuffer framebuffer = m_targets[cached ? m_cache_index : frame.image_index].framebuffer;
    VkRenderPassBeginInfo begin{ VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO };
    begin.renderPass = graph_managed_layouts ? m_graph_pass : m_tile_pass;
    begin.framebuffer = framebuffer;
    begin.renderArea = m_tiles[slot * LOCAL_SHADOW_FACES + face];
    VkClearValue clear{};
    clear.depthStencil = { 1.f, 0 };
    begin.clearValueCount = 1;
    begin.pClearValues = &clear;
    rhi_commands::beginPass(m_vk.cmd_begin_render_pass, frame.command_buffer, &begin, VK_SUBPASS_CONTENTS_INLINE, 1, &m_vk.targets);
    shadow_frame = frame;
    shadow_frame.render_pass = begin.renderPass;
    shadow_frame.framebuffer = framebuffer;
    shadow_frame.extent = begin.renderArea.extent;
    shadow_frame.viewport_offset = begin.renderArea.offset;
    return true;
}

bool LocalShadowTargets::begin_dynamic_atlas(const FrameRecordingContext& frame, const std::array<uint32_t, LOCAL_SHADOW_SLOTS>& face_counts,
    FrameRecordingContext& atlas) const
{
    std::array<uint32_t, LOCAL_SHADOW_SLOTS> masks{};
    for (size_t slot = 0; slot < masks.size(); ++slot)
    {
        if (face_counts[slot] > LOCAL_SHADOW_FACES)
            return false;
        masks[slot] = (1u << face_counts[slot]) - 1;
    }
    return begin_dynamic_faces(frame, masks, atlas);
}

bool LocalShadowTargets::begin_dynamic_faces(const FrameRecordingContext& frame, const FaceMasks& face_masks, FrameRecordingContext& atlas) const
{
    return frame.image_index < m_image_count && begin_faces(frame, face_masks, frame.image_index, m_graph_pass, atlas);
}

bool LocalShadowTargets::begin_cached_faces(const FrameRecordingContext& frame, const FaceMasks& face_masks, FrameRecordingContext& atlas) const
{
    return caching() && cache_layers_initialized() && begin_faces(frame, face_masks, m_cache_index, m_cache_pass, atlas);
}

bool LocalShadowTargets::begin_faces(const FrameRecordingContext& frame, const FaceMasks& face_masks, uint32_t target, VkRenderPass render_pass,
    FrameRecordingContext& atlas) const
{
    if (!frame.command_buffer || !render_pass)
        return false;
    int32_t left = int32_t(m_atlas_extent.width), top = int32_t(m_atlas_extent.height);
    int32_t right = 0, bottom = 0;
    for (uint32_t slot = 0; slot < face_masks.size(); ++slot)
    {
        for (uint32_t face = 0; face < LOCAL_SHADOW_FACES; ++face)
        {
            if (!(face_masks[slot] & (1u << face)))
                continue;
            const auto& tile = m_tiles[slot * LOCAL_SHADOW_FACES + face];
            if (!tile.extent.width)
                return false;
            left = std::min(left, tile.offset.x);
            top = std::min(top, tile.offset.y);
            right = std::max(right, tile.offset.x + int32_t(tile.extent.width));
            bottom = std::max(bottom, tile.offset.y + int32_t(tile.extent.height));
        }
    }
    if (left >= right || top >= bottom)
        return false;
    VkRenderPassBeginInfo pass{ VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO };
    pass.renderPass = render_pass;
    pass.framebuffer = m_targets[target].framebuffer;
    pass.renderArea = {
        {                   left,                    top },
        { uint32_t(right - left), uint32_t(bottom - top) }
    };
    VkClearValue clear{};
    clear.depthStencil = { 1.f, 0 };
    pass.clearValueCount = 1;
    pass.pClearValues = &clear;
    rhi_commands::beginPass(m_vk.cmd_begin_render_pass, frame.command_buffer, &pass, VK_SUBPASS_CONTENTS_INLINE, 1, &m_vk.targets);
    atlas = frame;
    atlas.render_pass = render_pass;
    atlas.framebuffer = pass.framebuffer;
    return true;
}

bool LocalShadowTargets::clear_cached_face(const FrameRecordingContext& atlas, uint32_t slot, uint32_t face, FrameRecordingContext& recording) const
{
    if (!dynamic_face(atlas, slot, face, recording))
        return false;
    VkClearAttachment clear{};
    clear.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
    clear.clearValue.depthStencil = { 1.f, 0 };
    const VkClearRect tile{
        { recording.viewport_offset, recording.extent },
        0, 1
    };
    rhi_commands::clearRegion(m_vk.cmd_clear_attachments, atlas.command_buffer, clear, tile);
    return true;
}

bool LocalShadowTargets::dynamic_face(const FrameRecordingContext& atlas, uint32_t slot, uint32_t face, FrameRecordingContext& recording) const
{
    if (!face_extent(slot, face).width)
        return false;
    const auto& tile = m_tiles[slot * LOCAL_SHADOW_FACES + face];
    recording = atlas;
    recording.extent = tile.extent;
    recording.viewport_offset = tile.offset;
    return true;
}

namespace
{
uint64_t shadow_signature(const float* matrix, uint32_t size)
{
    const auto* bytes = reinterpret_cast<const uint8_t*>(matrix);
    uint64_t hash = 14695981039346656037ull;
    for (unsigned i = 0; i < 64; ++i)
        hash = (hash ^ bytes[i]) * 1099511628211ull;
    hash = (hash ^ size) * 1099511628211ull;
    return hash ? hash : 1;
}
} // namespace

bool LocalShadowTargets::cached_face(uint32_t slot, uint32_t face, const float* matrix) const
{
    return caching() &&
        matrix &&
        face_extent(slot, face).width &&
        m_cache_signatures[slot * LOCAL_SHADOW_FACES + face] == shadow_signature(matrix, face_extent(slot, face).width);
}

void LocalShadowTargets::remember_face(uint32_t slot, uint32_t face, const float* matrix)
{
    if (matrix && face_extent(slot, face).width)
        m_pending_cache_signatures[slot * LOCAL_SHADOW_FACES + face] = shadow_signature(matrix, face_extent(slot, face).width);
}

void LocalShadowTargets::commit_cache()
{
    for (size_t index = 0; index < m_cache_signatures.size(); ++index)
        if (m_pending_cache_signatures[index])
            m_cache_signatures[index] = m_pending_cache_signatures[index];
    m_pending_cache_signatures.fill(0);
}

void LocalShadowTargets::end(VkCommandBuffer command) const
{
    if (command && m_pass)
        rhi_commands::endPass(m_vk.cmd_end_render_pass, command);
}

VkImageView LocalShadowTargets::view(uint32_t image) const
{
    return image < m_image_count ? m_targets[image].array_view : VK_NULL_HANDLE;
}

VkBuffer LocalShadowTargets::uniform(uint32_t image) const
{
    return image < m_image_count ? m_targets[image].constants.handle() : VK_NULL_HANDLE;
}

void LocalShadowTargets::destroy()
{
    m_tile_layout_valid = false;
    if (m_device)
    {
        for (Target& target : m_targets)
        {
            target.constants.destroy();
            if (target.framebuffer)
                m_vk.targets.destroyFramebuffer(m_vk.destroy_framebuffer, m_device, target.framebuffer);
            if (target.array_view)
                m_vk.destroy_image_view(m_device, target.array_view, nullptr);
            if (target.image)
            {
                if (m_image_pool)
                    m_image_pool->release(target.image);
                else
                    m_vk.destroy_image(m_device, target.image, nullptr);
            }
            if (target.memory)
                m_vk.free_memory(m_device, target.memory, nullptr);
        }
        if (m_sampler)
            m_destroy_sampler(m_device, m_sampler, nullptr);
        if (m_pass)
            m_vk.targets.destroy(m_vk.destroy_render_pass, m_device, m_pass);
        if (m_tile_pass)
            m_vk.targets.destroy(m_vk.destroy_render_pass, m_device, m_tile_pass);
        if (m_graph_pass)
            m_vk.targets.destroy(m_vk.destroy_render_pass, m_device, m_graph_pass);
        if (m_cache_pass)
            m_vk.targets.destroy(m_vk.destroy_render_pass, m_device, m_cache_pass);
    }
    m_targets.clear();
    m_device = VK_NULL_HANDLE;
    m_pass = m_tile_pass = m_graph_pass = m_cache_pass = VK_NULL_HANDLE;
    m_atlas_extent = {};
    m_image_count = 0;
    m_cache_index = UINT32_MAX;
    invalidate_cache();
    m_sampler = VK_NULL_HANDLE;
    m_destroy_sampler = nullptr;
    m_vk = {};
    m_image_pool = nullptr;
    m_uniform_stride = sizeof(LocalLightUniform);
}
} // namespace xray::render::vulkan
