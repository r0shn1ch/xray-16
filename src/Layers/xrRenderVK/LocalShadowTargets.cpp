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
    barrier_aspects_ = VK_IMAGE_ASPECT_DEPTH_BIT;
    if (format == VK_FORMAT_D24_UNORM_S8_UINT || format == VK_FORMAT_D32_SFLOAT_S8_UINT || format == VK_FORMAT_D16_UNORM_S8_UINT)
        barrier_aspects_ |= VK_IMAGE_ASPECT_STENCIL_BIT;
    device_ = device;
    vk_ = dispatch;
    memory_ = memory;
    buffers_ = buffers;
    image_pool_ = image_pool;
    const VkDeviceSize alignment = uniform_alignment ? uniform_alignment : 1;
    uniform_stride_ = (sizeof(LocalLightUniform) + alignment - 1) / alignment * alignment;
    destroy_sampler_ = destroy_sampler;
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
    pass.dependencyCount = static_cast<uint32_t>(ShadowSubpassDependencies.size());
    pass.pDependencies = ShadowSubpassDependencies.data();
    if (vk_.targets.create(vk_.create_render_pass, device, pass, &pass_) != VK_SUCCESS)
    {
        error = "cannot create local shadow render pass";
        destroy();
        return false;
    }
    depth.initialLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
    if (vk_.targets.create(vk_.create_render_pass, device, pass, &tile_pass_) != VK_SUCCESS)
    {
        error = "cannot create local shadow tile pass";
        destroy();
        return false;
    }
    depth.initialLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    if (vk_.targets.create(vk_.create_render_pass, device, pass, &graph_pass_) != VK_SUCCESS)
    {
        error = "cannot create graph-managed local shadow pass";
        destroy();
        return false;
    }
    if (vk_.cmd_clear_attachments)
    {
        depth.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        if (vk_.targets.create(vk_.create_render_pass, device, pass, &cache_pass_) != VK_SUCCESS)
        {
            error = "cannot create local shadow cache pass";
            destroy();
            return false;
        }
    }
    image_count_ = count;
    cache_index_ = count;
    VkSamplerCreateInfo sampler{ VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
    sampler.magFilter = sampler.minFilter = VK_FILTER_NEAREST;
    sampler.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sampler.addressModeU = sampler.addressModeV = sampler.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sampler.maxLod = VK_LOD_CLAMP_NONE;
    sampler.maxAnisotropy = 1.f;
    if (create_sampler(device, &sampler, nullptr, &sampler_) != VK_SUCCESS)
    {
        error = "cannot create local shadow sampler";
        destroy();
        return false;
    }
    framegraph::LocalAtlasAllocator atlas;
    // Keep the original atlas dimensions. The extra slots use smaller tiles.
    constexpr uint32_t full_size_faces = LocalShadowLargeSlots * LocalShadowFaces;
    for (uint32_t face = 0; face < full_size_faces; ++face)
    {
        const auto node = atlas.Alloc(atlas.LevelOf(LocalShadowSize));
        if (node == UINT32_MAX)
        {
            error = "local shadow atlas cannot fit the configured faces";
            destroy();
            return false;
        }
        uint32_t x{}, y{}, size{};
        atlas.Rect(node, x, y, size);
        tiles_[face] = {
            { int32_t(x), int32_t(y) },
            {       size,       size }
        };
        atlas_extent_.width = std::max(atlas_extent_.width, x + size);
        atlas_extent_.height = std::max(atlas_extent_.height, y + size);
    }
    atlas.Reset(atlas_extent_.width, atlas_extent_.height);
    for (uint32_t face = 0; face < fixed_tiles_.size(); ++face)
    {
        const uint32_t resolution = face < full_size_faces ? LocalShadowSize : LocalShadowMinSize;
        const auto node = atlas.Alloc(atlas.LevelOf(resolution));
        if (node == UINT32_MAX)
        {
            error = "local shadow atlas cannot reserve the minimum-size faces";
            destroy();
            return false;
        }
        uint32_t x{}, y{}, size{};
        atlas.Rect(node, x, y, size);
        fixed_tiles_[face] = {
            { int32_t(x), int32_t(y) },
            {       size,       size }
        };
    }
    targets_.resize(count + (caching() ? 1 : 0));
    for (Target& target : targets_)
    {
        VkImageCreateInfo image{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
        image.imageType = VK_IMAGE_TYPE_2D;
        image.format = format;
        image.extent = { atlas_extent_.width, atlas_extent_.height, 1 };
        image.mipLevels = 1;
        image.arrayLayers = 1;
        image.samples = VK_SAMPLE_COUNT_1_BIT;
        image.tiling = VK_IMAGE_TILING_OPTIMAL;
        image.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        image.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (image_pool_)
        {
            if (!image_pool_->acquire(image, target.image, error, ImageOwner::Shadow))
            {
                error = "local shadow array: " + error;
                destroy();
                return false;
            }
        }
        else
        {
            if (vk_.create_image(device, &image, nullptr, &target.image) != VK_SUCCESS)
            {
                error = "cannot create local shadow array";
                destroy();
                return false;
            }
            VkMemoryRequirements requirements{};
            vk_.get_image_memory_requirements(device, target.image, &requirements);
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
            if (vk_.allocate_memory(device, &allocation, nullptr, &target.memory) != VK_SUCCESS ||
                vk_.bind_image_memory(device, target.image, target.memory, 0) != VK_SUCCESS)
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
        if (vk_.create_image_view(device, &view, nullptr, &target.array_view) != VK_SUCCESS)
        {
            error = "cannot create local shadow array view";
            destroy();
            return false;
        }
        VkFramebufferCreateInfo framebuffer{ VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO };
        framebuffer.renderPass = pass_;
        framebuffer.attachmentCount = 1;
        framebuffer.pAttachments = &target.array_view;
        framebuffer.width = atlas_extent_.width;
        framebuffer.height = atlas_extent_.height;
        framebuffer.layers = 1;
        if (vk_.targets.create(vk_.create_framebuffer, device, framebuffer, &target.framebuffer) != VK_SUCCESS)
        {
            error = "cannot create local shadow atlas framebuffer";
            destroy();
            return false;
        }
        if (!target.constants.initialize(device, uniform_stride_ * LocalLightCapacity, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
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
    if (image >= image_count_)
        return false;
    auto& constants = targets_[image].constants;
    if (count <= constants.size() / uniform_stride_)
        return true;
    const size_t capacity = std::max(count, size_t(constants.size() / uniform_stride_) * 2);
    BufferResource replacement;
    if (!replacement.initialize(device_, uniform_stride_ * capacity, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, memory_, buffers_, error))
        return false;
    constants = std::move(replacement);
    return true;
}

void LocalShadowTargets::layout_tiles(const std::array<TileRequest, LocalShadowSlots>& requests)
{
    if (tile_layout_valid_ &&
        std::equal(requests.begin(), requests.end(), last_tile_requests_.begin(),
            [](const TileRequest& a, const TileRequest& b)
            {
                return a.resolution == b.resolution && a.faces == b.faces;
            }))
        return;
    // Keep every face at a stable address. An unrelated light appearing at
    // the screen edge must not relocate and rerasterize cached shadow faces.
    for (uint32_t slot = 0; slot < requests.size(); ++slot)
        for (uint32_t face = 0; face < LocalShadowFaces; ++face)
        {
            const uint32_t index = slot * LocalShadowFaces + face;
            const auto& reserved = fixed_tiles_[index];
            const uint32_t size = face < requests[slot].faces ? std::min(requests[slot].resolution, reserved.extent.width) : 0u;
            auto& current = tiles_[index];
            // The static layer has fixed tile addresses. Hiding a face only
            // disables sampling. Its contents survive until overwritten.
            // Animated casters are drawn separately in the dynamic atlas.
            current = {
                reserved.offset, { size, size }
            };
        }
    last_tile_requests_ = requests;
    tile_layout_valid_ = true;
}

VkExtent2D LocalShadowTargets::face_extent(uint32_t slot, uint32_t face) const
{
    if (slot >= LocalShadowSlots || face >= LocalShadowFaces)
        return {};
    return tiles_[slot * LocalShadowFaces + face].extent;
}

bool LocalShadowTargets::light_tiles(const LocalLightUniform& light, int32_t (&tiles)[LocalShadowFaces][4], const FaceMasks& dynamic_faces) const
{
    const float requested_base = light.shadow_params[0];
    if (!(light.shadow_params[2] > .5f && requested_base >= 0.f && requested_base <= static_cast<float>(tiles_.size() - LocalShadowFaces)))
        return false;
    const uint32_t base = static_cast<uint32_t>(requested_base);
    if (requested_base != static_cast<float>(base) || base % LocalShadowFaces != 0)
        return false;
    for (uint32_t face = 0; face < LocalShadowFaces; ++face)
    {
        const auto& tile = tiles_[base + face];
        tiles[face][0] = tile.offset.x;
        tiles[face][1] = tile.offset.y;
        tiles[face][2] = int32_t(tile.extent.width);
        tiles[face][3] = (dynamic_faces[base / LocalShadowFaces] & (1u << face)) ? 0 : ~0;
    }
    return true;
}

bool LocalShadowTargets::write_light(uint32_t image, uint32_t index, const LocalLightUniform& value, const FaceMasks& dynamic_faces, xr_string& error)
{
    if (image >= image_count_ || index >= targets_[image].constants.size() / uniform_stride_)
        return false;
    LocalLightUniform uniform = value;
    if (!light_tiles(value, uniform.shadow_tiles, dynamic_faces))
        uniform.shadow_params[2] = 0.f;
    return targets_[image].constants.write(VkDeviceSize(index) * uniform_stride_, &uniform, sizeof(uniform), error);
}

bool LocalShadowTargets::initialize_layers(const FrameRecordingContext& frame, bool graph_managed_layouts)
{
    if (!frame.command_buffer || frame.image_index >= image_count_)
        return false;
    const auto initialize = [&](Target& target)
    {
        if (target.initialized)
            return true;
        VkRenderPassBeginInfo begin{ VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO };
        begin.renderPass = graph_managed_layouts ? graph_pass_ : pass_;
        begin.framebuffer = target.framebuffer;
        begin.renderArea.extent = atlas_extent_;
        VkClearValue clear{};
        clear.depthStencil = { 1.f, 0 };
        begin.clearValueCount = 1;
        begin.pClearValues = &clear;
        rhi_commands::beginPass(vk_.cmd_begin_render_pass, frame.command_buffer, &begin, VK_SUBPASS_CONTENTS_INLINE, 1, &vk_.targets);
        rhi_commands::endPass(vk_.cmd_end_render_pass, frame.command_buffer);
        target.initialized = true;
        return true;
    };
    if (!initialize(targets_[frame.image_index]))
        return false;
    if (caching() && !initialize(targets_[cache_index_]))
        return false;
    return true;
}

bool LocalShadowTargets::begin_face(const FrameRecordingContext& frame, uint32_t slot, uint32_t face, FrameRecordingContext& shadow_frame, bool cached,
    bool graph_managed_layouts) const
{
    if (!frame.command_buffer ||
        frame.image_index >= image_count_ ||
        slot >= LocalShadowSlots ||
        face >= LocalShadowFaces ||
        (cached && !caching()) ||
        !face_extent(slot, face).width)
        return false;
    const VkFramebuffer framebuffer = targets_[cached ? cache_index_ : frame.image_index].framebuffer;
    VkRenderPassBeginInfo begin{ VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO };
    begin.renderPass = graph_managed_layouts ? graph_pass_ : tile_pass_;
    begin.framebuffer = framebuffer;
    begin.renderArea = tiles_[slot * LocalShadowFaces + face];
    VkClearValue clear{};
    clear.depthStencil = { 1.f, 0 };
    begin.clearValueCount = 1;
    begin.pClearValues = &clear;
    rhi_commands::beginPass(vk_.cmd_begin_render_pass, frame.command_buffer, &begin, VK_SUBPASS_CONTENTS_INLINE, 1, &vk_.targets);
    shadow_frame = frame;
    shadow_frame.render_pass = begin.renderPass;
    shadow_frame.framebuffer = framebuffer;
    shadow_frame.extent = begin.renderArea.extent;
    shadow_frame.viewport_offset = begin.renderArea.offset;
    return true;
}

bool LocalShadowTargets::begin_dynamic_atlas(const FrameRecordingContext& frame, const std::array<uint32_t, LocalShadowSlots>& face_counts,
    FrameRecordingContext& atlas) const
{
    std::array<uint32_t, LocalShadowSlots> masks{};
    for (size_t slot = 0; slot < masks.size(); ++slot)
    {
        if (face_counts[slot] > LocalShadowFaces)
            return false;
        masks[slot] = (1u << face_counts[slot]) - 1;
    }
    return begin_dynamic_faces(frame, masks, atlas);
}

bool LocalShadowTargets::begin_dynamic_faces(const FrameRecordingContext& frame, const FaceMasks& face_masks, FrameRecordingContext& atlas) const
{
    return frame.image_index < image_count_ && begin_faces(frame, face_masks, frame.image_index, graph_pass_, atlas);
}

bool LocalShadowTargets::begin_cached_faces(const FrameRecordingContext& frame, const FaceMasks& face_masks, FrameRecordingContext& atlas) const
{
    return caching() && cache_layers_initialized() && begin_faces(frame, face_masks, cache_index_, cache_pass_, atlas);
}

bool LocalShadowTargets::begin_faces(const FrameRecordingContext& frame, const FaceMasks& face_masks, uint32_t target, VkRenderPass render_pass,
    FrameRecordingContext& atlas) const
{
    if (!frame.command_buffer || !render_pass)
        return false;
    int32_t left = int32_t(atlas_extent_.width), top = int32_t(atlas_extent_.height);
    int32_t right = 0, bottom = 0;
    for (uint32_t slot = 0; slot < face_masks.size(); ++slot)
    {
        for (uint32_t face = 0; face < LocalShadowFaces; ++face)
        {
            if (!(face_masks[slot] & (1u << face)))
                continue;
            const auto& tile = tiles_[slot * LocalShadowFaces + face];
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
    pass.framebuffer = targets_[target].framebuffer;
    pass.renderArea = {
        {                   left,                    top },
        { uint32_t(right - left), uint32_t(bottom - top) }
    };
    VkClearValue clear{};
    clear.depthStencil = { 1.f, 0 };
    pass.clearValueCount = 1;
    pass.pClearValues = &clear;
    rhi_commands::beginPass(vk_.cmd_begin_render_pass, frame.command_buffer, &pass, VK_SUBPASS_CONTENTS_INLINE, 1, &vk_.targets);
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
    rhi_commands::clearRegion(vk_.cmd_clear_attachments, atlas.command_buffer, clear, tile);
    return true;
}

bool LocalShadowTargets::dynamic_face(const FrameRecordingContext& atlas, uint32_t slot, uint32_t face, FrameRecordingContext& recording) const
{
    if (!face_extent(slot, face).width)
        return false;
    const auto& tile = tiles_[slot * LocalShadowFaces + face];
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
        cache_signatures_[slot * LocalShadowFaces + face] == shadow_signature(matrix, face_extent(slot, face).width);
}

void LocalShadowTargets::remember_face(uint32_t slot, uint32_t face, const float* matrix)
{
    if (matrix && face_extent(slot, face).width)
        pending_cache_signatures_[slot * LocalShadowFaces + face] = shadow_signature(matrix, face_extent(slot, face).width);
}

void LocalShadowTargets::commit_cache()
{
    for (size_t index = 0; index < cache_signatures_.size(); ++index)
        if (pending_cache_signatures_[index])
            cache_signatures_[index] = pending_cache_signatures_[index];
    pending_cache_signatures_.fill(0);
}

void LocalShadowTargets::end(VkCommandBuffer command) const
{
    if (command && pass_)
        rhi_commands::endPass(vk_.cmd_end_render_pass, command);
}

VkImageView LocalShadowTargets::view(uint32_t image) const
{
    return image < image_count_ ? targets_[image].array_view : VK_NULL_HANDLE;
}

VkBuffer LocalShadowTargets::uniform(uint32_t image) const
{
    return image < image_count_ ? targets_[image].constants.handle() : VK_NULL_HANDLE;
}

void LocalShadowTargets::destroy()
{
    tile_layout_valid_ = false;
    if (device_)
    {
        for (Target& target : targets_)
        {
            target.constants.destroy();
            if (target.framebuffer)
                vk_.targets.destroyFramebuffer(vk_.destroy_framebuffer, device_, target.framebuffer);
            if (target.array_view)
                vk_.destroy_image_view(device_, target.array_view, nullptr);
            if (target.image)
            {
                if (image_pool_)
                    image_pool_->release(target.image);
                else
                    vk_.destroy_image(device_, target.image, nullptr);
            }
            if (target.memory)
                vk_.free_memory(device_, target.memory, nullptr);
        }
        if (sampler_)
            destroy_sampler_(device_, sampler_, nullptr);
        if (pass_)
            vk_.targets.destroy(vk_.destroy_render_pass, device_, pass_);
        if (tile_pass_)
            vk_.targets.destroy(vk_.destroy_render_pass, device_, tile_pass_);
        if (graph_pass_)
            vk_.targets.destroy(vk_.destroy_render_pass, device_, graph_pass_);
        if (cache_pass_)
            vk_.targets.destroy(vk_.destroy_render_pass, device_, cache_pass_);
    }
    targets_.clear();
    device_ = VK_NULL_HANDLE;
    pass_ = tile_pass_ = graph_pass_ = cache_pass_ = VK_NULL_HANDLE;
    atlas_extent_ = {};
    image_count_ = 0;
    cache_index_ = UINT32_MAX;
    invalidate_cache();
    sampler_ = VK_NULL_HANDLE;
    destroy_sampler_ = nullptr;
    vk_ = {};
    image_pool_ = nullptr;
    uniform_stride_ = sizeof(LocalLightUniform);
}
} // namespace xray::render::vulkan
