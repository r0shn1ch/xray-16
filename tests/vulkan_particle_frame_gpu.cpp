#include "xrEngine/stdafx.h"
#include "VulkanKernelQueue.h"
#include "src/Layers/xrRenderVK/BufferUpload.h"
#include "src/Layers/xrRenderVK/TextureUpload.h"
#include "src/Layers/xrRenderVK/UploadCommands.h"
#include "src/Layers/xrRenderVK/ParticleVisual.h"
#include "src/Layers/xrRenderVK/OpaqueSecondary.h"
#include "src/Layers/xrRenderVK/FrameImageGraph.h"
#include "src/Layers/xrRenderVK/FrameImagePool.h"
#include "src/Layers/xrRenderVK/DeferredShaders.h"
#include "src/Layers/xrRenderVK/DeferredPass.h"
#include "src/Layers/xrRenderVK/SunShadowTargets.h"
#include "src/Layers/xrRenderVK/DetailInstance.h"
#include "src/Layers/xrRenderVK/ShadowShaders.h"
#include "src/Layers/xrRenderVK/ShaderModule.h"
#include "src/Layers/xrRenderVK/DeferredAlphaTestShaders.h"
#include "src/Layers/xrRenderVK/VulkanGameShaders.h"
#include "src/Layers/xrRenderVK/WeatherShaders.h"
#include "src/Layers/xrRenderVK/VisibilityPasses.h"
#include "src/Layers/xrRenderVK/VisibilityTerrain.h"
#include "src/Layers/xrRenderVK/VisibilitySelection.h"
#include "src/Layers/xrRenderVK/VisibilityMaterialAnimation.h"
#include "src/Layers/xrRenderVK/LevelModels.h"
#include "src/Layers/xrRenderVK/SkyProbeReducePass.h"
#include "src/Layers/xrRenderVK/SkyProbeBakePass.h"
#include "src/Layers/xrRenderVK/DetailCullPass.h"
#include "src/Layers/xrRenderVK/DetailGeneratePass.h"
#include "src/Layers/xrRenderVK/DetailCellCullPass.h"
#include "src/Layers/xrRenderVK/DetailInteractionPass.h"
#include "src/Layers/xrRenderVK/DetailGroundHeightPass.h"
#include "src/Layers/xrRenderVK/DetailInteractionField.h"
#include "src/Layers/xrRenderVK/DetailBendPass.h"
#include "src/Layers/xrRenderVK/GpuParticleBuffers.h"
#include "src/Layers/xrRenderVK/GpuParticleCompute.h"
#include "src/Layers/xrRenderVK/GpuParticleFrame.h"
#include "src/Layers/xrRenderVK/GpuParticleFrameInput.h"
#include "src/Layers/xrRenderVK/GpuParticleReadback.h"
#include "src/Layers/xrRenderVK/GpuParticleRuntime.h"
#include "src/Layers/xrRenderVK/GpuParticleGraphics.h"
#include "src/Layers/xrRenderVK/ScenePass.h"
#include "src/Layers/xrRenderVK/SceneShaders.h"
#include "src/Layers/xrRenderVK/NvrhiCommands.h"
#include "src/Layers/xrRenderVK/FrameBindings.h"
#include "src/Layers/xrRenderVK/NvrhiSubpass.h"
#include "src/Layers/xrRenderVK/NvrhiDeferred.h"
#include "src/Layers/xrRenderVK/FsrMaskPass.h"
#include "src/Layers/xrRenderVK/SmokeTrailCompute.h"
#include "src/Layers/xrRenderVK/SmokeTrailDrawPass.h"
#include "src/Layers/xrRenderVK/SmokeTrailNoise.h"
#include "src/Layers/xrRenderVK/GpuParticleEmitters.h"
#include "src/Layers/xrRenderVK/GpuParticleDrawPass.h"
#include "src/Layers/xrRenderVK/ParticleCatalog.h"
#include "src/Layers/xrRenderVK/GpuParticleUniforms.h"
#include "src/Layers/xrRenderVK/GpuParticleUpload.h"
#include "xrCommon/xr_vector.h"
#include "xrCommon/xr_smart_pointers.h"
#include <vulkan/vulkan.h>
#include <nvrhi/vulkan.h>
#include <algorithm>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include "xrCommon/xr_string.h"

namespace xray::render::vulkan
{
nvrhi::vulkan::DeviceHandle create_nvrhi_vulkan_device(const nvrhi::vulkan::DeviceDesc&, PFN_vkGetInstanceProcAddr);
}

using namespace xray::render;
using namespace xray::render::vulkan;

struct Fixture
{
    VkInstance instance{};
    VkDevice device{};
    VkCommandPool pool{};

    ~Fixture()
    {
        if (device)
        {
            vkDeviceWaitIdle(device);
            if (pool)
                vkDestroyCommandPool(device, pool, nullptr);
            vkDestroyDevice(device, nullptr);
        }
        if (instance)
            vkDestroyInstance(instance, nullptr);
    }
};

static void require(bool condition, std::string_view message)
{
    if (!condition)
        throw std::runtime_error(std::string(message));
}

static unsigned detail_descriptor_updates;

static void VKAPI_PTR count_detail_descriptor_updates(VkDevice device, uint32_t write_count, const VkWriteDescriptorSet* writes, uint32_t copy_count,
    const VkCopyDescriptorSet* copies)
{
    ++detail_descriptor_updates;
    vkUpdateDescriptorSets(device, write_count, writes, copy_count, copies);
}

static PFN_vkVoidFunction VKAPI_PTR detail_cull_proc(VkDevice device, const char* name)
{
    if (std::strcmp(name, "vkUpdateDescriptorSets") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(count_detail_descriptor_updates);
    return vkGetDeviceProcAddr(device, name);
}

// Submit the same readback fixtures through either native Vulkan or an
// attached NVRHI list. Reject silent fallback to the native dispatch path.
struct ComputeSubmission
{
    VkDevice device;
    VkQueue queue;
    VkCommandPool pool;
    VulkanKernelQueue kernels;
    VkCommandBuffer cmd{};

    VkCommandBuffer begin()
    {
        if (!kernels.enabled)
        {
            VkCommandBufferAllocateInfo ai{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
            ai.commandPool = pool;
            ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            ai.commandBufferCount = 1;
            require(vkAllocateCommandBuffers(device, &ai, &cmd) == VK_SUCCESS, "allocate compute commands");
        }
        VkCommandBufferBeginInfo info{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        require(kernels.begin(cmd, info) == VK_SUCCESS, "begin compute");
        return cmd;
    }

    void finish(uint32_t expected)
    {
        const auto count = kernels.stats().kernels;
        require(kernels.submit(cmd, queue, expected != 0) == VK_SUCCESS, "submit compute");
        if (kernels.enabled)
            require(count == expected, "unexpected NVRHI kernel count");
        else
        {
            require(vkQueueWaitIdle(queue) == VK_SUCCESS, "wait for native compute");
            vkFreeCommandBuffers(device, pool, 1, &cmd);
        }
    }
};

static VKAPI_ATTR VkResult VKAPI_CALL reject_upload_wait(VkDevice, const VkSemaphoreWaitInfo*, uint64_t)
{
    return VK_ERROR_OUT_OF_HOST_MEMORY;
}

static void exercise_queue_uploads(VkDevice device, VkQueue queue, VkCommandPool pool, const VkPhysicalDeviceMemoryProperties& memory,
    const BufferResourceDispatch& vk)
{
    const auto timeline = upload_timeline(vk.nvrhi_device, device, vkGetDeviceProcAddr);
    require(timeline.owner && timeline.queue == queue, "missing NVRHI graphics upload timeline");
    BufferUploadDispatch buffers{ vk, vkAllocateCommandBuffers, vkFreeCommandBuffers, vkBeginCommandBuffer, vkEndCommandBuffer, vkCmdCopyBuffer,
        vkCmdPipelineBarrier, vkQueueSubmit, vkCreateFence, vkDestroyFence, vkGetFenceStatus, vkWaitForFences, timeline };
    xr_vector<PendingBufferUpload> pending;
    xr_string error;
    BufferResource first, second, readback;
    const uint8_t bytes[]{ 11, 12, 13, 14, 15, 16, 17, 18 };
    constexpr auto usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    require(upload_buffer(device, queue, pool, memory, buffers, bytes, 8, usage, first, pending, error), error);
    require(pending.size() == 1 && pending.back().serial && !pending.back().command_buffer && !pending.back().fence && !pending.back().staging.handle(),
        "inline NVRHI upload");
    const auto serial = pending.back().serial;
    auto cached = timeline.lists->take();
    require(cached && !timeline.lists->take(), "upload recorder must be checked out exclusively");
    timeline.lists->recycle(cached);
    require(upload_buffer(device, queue, pool, memory, buffers, bytes, 7, usage, second, pending, error, true), error);
    require(!pending.empty() && pending.back().serial > serial && !pending.back().fence && pending.back().staging.handle(), "padded pooled NVRHI upload");
    require(timeline.lists->take().Get() == cached.Get(), "buffer upload recorder was not reused");
    timeline.lists->recycle(cached);
    buffers.timeline.wait = reject_upload_wait;
    require(!wait_for_buffer_uploads(device, pool, buffers, pending) && !pending.empty() && pending.back().staging.handle(),
        "failed wait released upload staging");
    buffers.timeline = timeline;
    require(wait_for_buffer_uploads(device, pool, buffers, pending) && pending.empty(), "buffer upload retirement");

    TextureUploadDispatch textures{};
    textures.create_buffer = vkCreateBuffer;
    textures.destroy_buffer = vkDestroyBuffer;
    textures.get_buffer_memory_requirements = vkGetBufferMemoryRequirements;
    textures.create_image = vkCreateImage;
    textures.destroy_image = vkDestroyImage;
    textures.get_image_memory_requirements = vkGetImageMemoryRequirements;
    textures.allocate_memory = vkAllocateMemory;
    textures.free_memory = vkFreeMemory;
    textures.bind_buffer_memory = vkBindBufferMemory;
    textures.bind_image_memory = vkBindImageMemory;
    textures.map_memory = vkMapMemory;
    textures.unmap_memory = vkUnmapMemory;
    textures.create_image_view = vkCreateImageView;
    textures.destroy_image_view = vkDestroyImageView;
    textures.allocate_command_buffers = vkAllocateCommandBuffers;
    textures.free_command_buffers = vkFreeCommandBuffers;
    textures.reset_command_buffer = vkResetCommandBuffer;
    textures.reset_fences = vkResetFences;
    textures.begin_command_buffer = vkBeginCommandBuffer;
    textures.end_command_buffer = vkEndCommandBuffer;
    textures.cmd_pipeline_barrier = vkCmdPipelineBarrier;
    textures.cmd_copy_buffer_to_image = [](VkCommandBuffer, VkBuffer, VkImage, VkImageLayout, uint32_t, const VkBufferImageCopy*)
    {
        require(false, "NVRHI upload bypassed its command list");
    };
    textures.queue_submit = vkQueueSubmit;
    textures.create_fence = vkCreateFence;
    textures.destroy_fence = vkDestroyFence;
    textures.get_fence_status = vkGetFenceStatus;
    textures.wait_for_fences = vkWaitForFences;
    textures.nvrhi_device = vk.nvrhi_device;
    textures.timeline = timeline;
    textures.fence_after_copy = true;
    textures.defer_fence_wait = true;
    ImageStateTracker states;
    xr_vector<PendingTextureUpload> copies;
    DdsTexture data;
    data.format = VK_FORMAT_R8G8B8A8_UNORM;
    data.extent = { 2, 1, 1 };
    data.mip_levels = 2;
    data.pixels.assign(bytes, bytes + 8);
    const uint8_t tail[]{ 71, 72, 73, 74 };
    data.pixels.insert(data.pixels.end(), tail, tail + sizeof(tail));
    VkBufferImageCopy region{};
    region.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
    region.imageExtent = data.extent;
    data.copies.push_back(region);
    auto mip = region;
    mip.bufferOffset = 8;
    mip.imageExtent.width = 1;
    mip.imageSubresource.mipLevel = 1;
    data.copies.push_back(mip);
    UploadedTexture texture;
    require(upload_texture(device, queue, pool, memory, textures, data, texture, copies, states, error), error);
    require(timeline.lists->take().Get() == cached.Get(), "texture upload did not reuse the buffer recorder");
    timeline.lists->recycle(cached);
    require(texture.nvrhi_texture && copies.size() == 1 && copies[0].serial > serial && !copies[0].command && !copies[0].fence, "NVRHI texture submission");
    require(prepare_texture_reads(device, pool, textures, copies, queue, {}) == VK_SUCCESS && copies.size() == 1, "prefetch should not force a wait");
    copies[0].request(TextureConsumer::Material, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, true);
    textures.timeline.wait = reject_upload_wait;
    require(prepare_texture_reads(device, pool, textures, copies, queue, {}) == VK_ERROR_OUT_OF_HOST_MEMORY && copies.size() == 1 && copies[0].staging.buffer,
        "failed wait published a texture");
    textures.timeline = timeline;
    require(prepare_texture_reads(device, pool, textures, copies, queue, {}) == VK_SUCCESS && copies.empty(), "required texture must retire before sampling");

    require(readback.initialize(device, 24, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                memory, vk, error),
        error);
    ComputeSubmission submission{ device, queue, pool, VulkanKernelQueue(vk.nvrhi_device) };
    auto command = submission.begin();
    VkMemoryBarrier barrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
    VkBufferCopy copy{ 0, 0, 8 };
    vkCmdCopyBuffer(command, first.handle(), readback.handle(), 1, &copy);
    copy.dstOffset = 8;
    vkCmdCopyBuffer(command, second.handle(), readback.handle(), 1, &copy);
    region.bufferOffset = 16;
    vkCmdCopyImageToBuffer(command, texture.image, VK_IMAGE_LAYOUT_GENERAL, readback.handle(), 1, &region);
    barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
    submission.finish(0);
    uint8_t output[24]{};
    require(readback.read(0, output, sizeof(output), error), error);
    require(!std::memcmp(output, bytes, 8) && !std::memcmp(output + 8, bytes, 7) && !output[15] && !std::memcmp(output + 16, bytes, 8),
        "NVRHI buffer or texture upload contents");
    UploadedTexture prefetched;
    require(upload_texture(device, queue, pool, memory, textures, data, prefetched, copies, states, error), error);
    require(vkQueueWaitIdle(queue) == VK_SUCCESS, "prefetch completion");
    collect_completed_uploads(device, pool, textures, copies);
    require(copies.empty(), "completed timeline upload did not retire on poll");
    states.forget_image(prefetched.image);
    destroy_texture(device, textures, prefetched);

    PersistentTextureUpload video;
    textures.fence_after_copy = false;
    require(update_texture_pixels(device, queue, pool, memory, textures, texture, 2, 1, bytes, video, error), error);
    const auto firstVideo = video.serial;
    const auto staging = video.staging;
    require(firstVideo && video.submitted && !video.command && !video.fence, "persistent graphics upload");
    textures.fence_after_copy = true;
    const uint8_t replacement[]{ 101, 102, 103, 104, 105, 106, 107, 108 };
    require(update_texture_pixels(device, queue, pool, memory, textures, texture, 2, 1, replacement, video, error), error);
    require(!video.submitted && video.serial > firstVideo && video.staging == staging, "persistent upload reuse");
    command = submission.begin();
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
    vkCmdCopyImageToBuffer(command, texture.image, VK_IMAGE_LAYOUT_GENERAL, readback.handle(), 1, &region);
    vkCmdCopyImageToBuffer(command, texture.image, VK_IMAGE_LAYOUT_GENERAL, readback.handle(), 1, &mip);
    barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
    submission.finish(0);
    require(readback.read(8, output, sizeof(tail), error) && !std::memcmp(output, tail, sizeof(tail)), "bulk mip upload survives persistent base replacement");
    require(readback.read(16, output, 8, error) && !std::memcmp(output, replacement, 8), "video frame readback");
    destroy_persistent_texture_upload(device, pool, textures, video);
    states.forget_image(texture.image);
    destroy_texture(device, textures, texture);
    std::cout << "NVRHI inline, staged, deferred and persistent texture upload readback passed\n";
}

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL without_update_templates(VkDevice device, const char* name)
{
    if (!std::strcmp(name, "vkCreateDescriptorUpdateTemplate"))
        return nullptr;
    return vkGetDeviceProcAddr(device, name);
}

static void exercise_visibility_raster(VkDevice device, VkQueue queue, VkCommandPool pool, const VkPhysicalDeviceLimits& limits,
    const VkPhysicalDeviceMemoryProperties& memory, const BufferResourceDispatch& vk, const VisibilityPasses::Source& source, bool bindless, bool steep = false,
    float alpha_cutoff = -1.f, bool parallax_cutout = false, bool shift_cutout = true, uint32_t detail_mode = UINT32_MAX, bool detail_scale_test = false,
    bool transformed_cutout = false, bool clamp_cutout = false, bool cube_test = false,
    VisibilityTerrain::Variant terrain = VisibilityTerrain::Variant::Unsupported, bool force_fallback = false)
{
    xr_string error;
    xr_vector<uint8_t> shader;
    require(source("vk/visibility_software_raster.cs.spv", shader, error), error);
    require(shader.size() % sizeof(uint32_t) == 0, "invalid raster shader size");
    xr_vector<uint32_t> code(shader.size() / sizeof(uint32_t));
    std::memcpy(code.data(), shader.data(), shader.size());
    StorageComputePass raster;
    constexpr auto image = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    constexpr auto storage = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    require(raster.initialize(device, force_fallback ? without_update_templates : vkGetDeviceProcAddr, 4,
                {
                    { 0,                                   image },
                    { 1,                                 storage },
                    { 2,                                 storage },
                    { 3,                                 storage },
                    { 4,                                   image },
                    { 5,                                 storage },
                    { 6, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER }
    },
                sizeof(visibility::SoftwareRasterParameters), limits.maxStorageBufferRange, limits.maxUniformBufferRange, VK_NULL_HANDLE, code.data(),
                shader.size(), error, {}, vk.nvrhi_device),
        error);

    require(raster.uses_update_template() == (vk.nvrhi_device && !force_fallback), "mixed descriptor update path");
    xr_vector<visibility::DrawEntry> entries{
        { 0, 3, 0, 1, 0, UINT32_MAX, 1.f / 3.f, 0, UINT32_MAX, 0, UINT32_MAX, UINT32_MAX, UINT32_MAX, 0, 0.3f, 0 },
        { 3, 3, 0, 0, 1, 0, 0.625f, UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX, 0, 0, UINT32_MAX, 0.05f },
        { 6, 3, 0, 0, 1 },
        { 9, 3, 0, 0, 1 }
    };
    using Variant = VisibilityTerrain::Variant;
    const bool terrain_mip = terrain == Variant::FlatBase && steep;
    if (terrain != Variant::Unsupported)
    {
        VisibilityTerrainRow row{};
        row.variant = uint32_t(terrain);
        row.flags = terrain == Variant::Full ? 0xffffffu : terrain == Variant::Legacy ? 15u : 0u;
        row.slots.fill(0);
        if (terrain_mip)
            row.slots[VisibilityTerrain::DIFFUSE] = 1;
        entries.emplace_back();
        row.store(entries.back());
        VisibilityTerrainRow::link(entries[1], 4);
        if (terrain == Variant::FlatBase)
            entries[1].bump_slot = entries[1].bump_aux_slot = UINT32_MAX;
    }
    entries[1].alpha_cutoff = alpha_cutoff;
    entries[0].emission = 1.f; // PBR stores emission in surface alpha.
    entries[1].emission = 1.f; // Legacy materials store it in surface blue.
    if (cube_test)
        entries[1].environment_cube = 0;
    if (detail_mode != UINT32_MAX)
    {
        entries[1].detail_slot = detail_scale_test ? 1 : 0;
        entries[1].detail_scale = detail_scale_test ? 1.4f : 1.f;
        entries[1].detail_mode = detail_mode;
        if (detail_mode)
            entries[1].detail_bump_slot = entries[1].detail_bump_aux_slot = 0;
    }
    if (parallax_cutout)
    {
        entries[1].material_slot = 1;
        entries[1].bump_height = 0.3f;
        entries[1].parallax_slot = shift_cutout ? 0 : UINT32_MAX;
    }
    if (transformed_cutout)
    {
        TextureMatrixSet animated{};
        animated.enabled[0] = true;
        animated.values[0].mode = 1;
        animated.values[0].tcm = 4;
        animated.values[0].waves[3].arg[0] = -.25f;
        require(update_visibility_material_matrices(entries,
                    {
                        { 1, 1, animated }
        },
                    1.f, nullptr),
            "animated material transform preparation");
    }
    if (clamp_cutout)
        entries[1].base_u_offset = -1.f;
    const VkDrawIndexedIndirectCommand commands[]{
        { 3, 1, 0, 0, 0 },
        { 3, 1, 3, 0, 0 },
        { 3, 1, 6, 0, 0 },
        { 3, 1, 9, 0, 0 }
    };
    const uint32_t indices[]{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 };
    LevelVertex vertices[12]{};
    for (uint32_t draw = 0; draw < 3; ++draw)
    {
        const float depths[]{ 0.75f, 0.5f, 0.0625f };
        const float depth = depths[draw];
        const float apex_depth = draw == 1 ? -0.25f : depth;
        const float points[3][3]{
            { -0.75f, -0.75f,      depth },
            {  0.75f, -0.75f,      depth },
            {    0.f,  0.75f, apex_depth }
        };
        for (uint32_t vertex = 0; vertex < 3; ++vertex)
        {
            std::copy_n(points[vertex], 3, vertices[3 * draw + vertex].position);
            vertices[3 * draw + vertex].normal[1] = 1.f;
        }
    }
    const float far_points[][3]{
        {  .5f,  -.9f, 1.f },
        { .89f, -.85f, 1.f },
        { .91f,   .5f, 1.f }
    };
    for (uint32_t vertex = 0; vertex < 3; ++vertex)
    {
        std::copy_n(far_points[vertex], 3, vertices[9 + vertex].position);
        vertices[9 + vertex].normal[1] = 1.f;
    }
    for (auto& vertex : vertices)
    {
        vertex.tangent[0] = 127;
        vertex.bitangent[2] = 127;
        vertex.uv[0] = vertex.uv[1] = .5f;
    }
    if (parallax_cutout)
        for (uint32_t vertex = 3; vertex < 6; ++vertex)
            vertices[vertex].uv[0] = .54f;
    if (terrain_mip)
    {
        // A second draw shares the left edge of the clipped triangle.
        vertices[6] = vertices[3];
        vertices[7] = vertices[5];
        vertices[8] = vertices[5];
        vertices[8].position[0] = -.75f;
        entries[2] = entries[1];
        entries[2].first_index = 6;
        for (uint32_t i = 3; i < 9; ++i)
            vertices[i].uv[0] = vertices[i].position[0] * 2.f;
    }
    VisibilitySelection selection;
    selection.reset(4);
    selection.select(0, 2);
    selection.select(3, 1);
    if (terrain_mip)
        selection.select(2, 1);
    require(!selection.owns(1, 1), "premature visibility ownership");
    const uint32_t visible_draws = selection.words().front();
    constexpr auto host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    BufferResource geometry[4], mask, readback, gradient;
    const auto upload = [&](BufferResource& buffer, const void* data, size_t bytes, VkBufferUsageFlags usage)
    {
        require(buffer.initialize(device, bytes, usage, host, memory, vk, error) && buffer.write(0, data, bytes, error), error);
    };
    upload(geometry[0], entries.data(), entries.size() * sizeof(entries[0]), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    upload(geometry[1], indices, sizeof(indices), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    upload(geometry[2], vertices, sizeof(vertices), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    upload(geometry[3], commands, sizeof(commands), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    upload(mask, &visible_draws, sizeof(visible_draws), VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT);
    uint16_t gradient_pixels[8 * 8 * 4]{};
    for (uint32_t y = 0; y < 8; ++y)
        for (uint32_t x = 0; x < 8; ++x)
        {
            constexpr uint16_t red[]{ 0, 0x3000, 0x3400, 0x3600, 0x3800, 0x3900, 0x3a00, 0x3b00 };
            gradient_pixels[(y * 8 + x) * 4] = red[x];
            gradient_pixels[(y * 8 + x) * 4 + 3] = parallax_cutout ? (x < 4 ? 0x3400 : 0x3a00) : 0x3c00;
        }
    if (bindless)
        upload(gradient, gradient_pixels, sizeof(gradient_pixels), VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    constexpr VkDeviceSize raster_bytes = 2 * 8 * 8 * sizeof(uint32_t);
    constexpr VkDeviceSize resolved_bytes = 8 * 8 * 4 * sizeof(uint16_t);
    require(readback.initialize(device, raster_bytes + (bindless ? 3 * resolved_bytes : 0), VK_BUFFER_USAGE_TRANSFER_DST_BIT, host, memory, vk, error), error);

    FrameImagePool images;
    require(images.initialize(device, memory, { vkCreateImage, vkDestroyImage, vkGetImageMemoryRequirements, vkAllocateMemory, vkFreeMemory, vkBindImageMemory },
                static_cast<nvrhi::vulkan::IDevice*>(vk.nvrhi_device)),
        "visibility image pool");

    struct Views
    {
        VkDevice device;
        VkBufferView mask{};
        VkImageView images[7]{};
        VkImageView cube{};
        VkSampler sampler{};
        VkSampler clamp_sampler{};

        ~Views()
        {
            if (mask)
                vkDestroyBufferView(device, mask, nullptr);
            if (sampler)
                vkDestroySampler(device, sampler, nullptr);
            if (clamp_sampler)
                vkDestroySampler(device, clamp_sampler, nullptr);
            if (cube)
                vkDestroyImageView(device, cube, nullptr);
            for (auto image : images)
                if (image)
                    vkDestroyImageView(device, image, nullptr);
        }
    } views{ device };

    VkBufferViewCreateInfo mask_info{ VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO };
    mask_info.buffer = mask.handle();
    mask_info.format = VK_FORMAT_R32_UINT;
    mask_info.range = sizeof(visible_draws);
    require(vkCreateBufferView(device, &mask_info, nullptr, &views.mask) == VK_SUCCESS, "visibility mask view");
    FrameImageGraph graph;
    ImageStateTracker states;
    VkImage targets[7]{};
    FrameImageGraph::Resource resources[7];
    const size_t target_count = bindless ? 7 : 2;
    constexpr VkImageSubresourceRange color{ VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
    for (size_t i = 0; i < target_count; ++i)
    {
        VkImageCreateInfo info{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
        info.imageType = VK_IMAGE_TYPE_2D;
        info.format = i < 2 ? VK_FORMAT_R32_UINT : VK_FORMAT_R16G16B16A16_SFLOAT;
        info.extent = { 8, 8, 1 };
        info.mipLevels = i == 6 && terrain_mip ? 2 : 1;
        info.arrayLayers = 1;
        info.samples = VK_SAMPLE_COUNT_1_BIT;
        info.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        require(images.acquire(info, targets[i], error), error);
        VkImageViewCreateInfo view_info{ VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
        view_info.image = targets[i];
        view_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
        view_info.format = info.format;
        view_info.subresourceRange = color;
        view_info.subresourceRange.levelCount = info.mipLevels;
        require(vkCreateImageView(device, &view_info, nullptr, &views.images[i]) == VK_SUCCESS, "visibility image view");
        require(graph.import_image(targets[i], view_info.subresourceRange, resources[i], error) &&
                states.register_image(targets[i], view_info.subresourceRange, ImageUse::Undefined, error),
            error);
    }
    BindlessTextureTable materials;
    VisibilityPasses visibility_passes;
    VkImage cube{};
    FrameImageGraph::Resource cube_resource;
    const VkImageSubresourceRange cube_range{ VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 6 };
    if (bindless)
    {
        VkImageCreateInfo cube_info{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
        cube_info.flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
        cube_info.imageType = VK_IMAGE_TYPE_2D;
        cube_info.format = VK_FORMAT_R8G8B8A8_UNORM;
        cube_info.extent = { 1, 1, 1 };
        cube_info.mipLevels = 1;
        cube_info.arrayLayers = 6;
        cube_info.samples = VK_SAMPLE_COUNT_1_BIT;
        cube_info.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        require(images.acquire(cube_info, cube, error), error);
        require(graph.import_image(cube, cube_range, cube_resource, error) && states.register_image(cube, cube_range, ImageUse::Undefined, error), error);
        VkImageViewCreateInfo cube_view{ VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
        cube_view.image = cube;
        cube_view.viewType = VK_IMAGE_VIEW_TYPE_CUBE;
        cube_view.format = cube_info.format;
        cube_view.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 6 };
        require(vkCreateImageView(device, &cube_view, nullptr, &views.cube) == VK_SUCCESS, "visibility cubemap view");
        VkSamplerCreateInfo sampler_info{ VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
        if (terrain_mip)
            sampler_info.maxLod = 1.f;
        require(vkCreateSampler(device, &sampler_info, nullptr, &views.sampler) == VK_SUCCESS, "visibility test sampler");
        if (clamp_cutout)
        {
            sampler_info.addressModeU = sampler_info.addressModeV = sampler_info.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            require(vkCreateSampler(device, &sampler_info, nullptr, &views.clamp_sampler) == VK_SUCCESS, "visibility clamp sampler");
        }
        require(materials.initialize(device, vkGetDeviceProcAddr, 2, error, 1) &&
                materials.write(0, views.images[5], views.sampler, error, VK_IMAGE_LAYOUT_GENERAL) &&
                materials.write(1, views.images[6], clamp_cutout ? views.clamp_sampler : views.sampler, error, VK_IMAGE_LAYOUT_GENERAL) &&
                materials.cube_capacity() == 1 &&
                materials.write_cube(0, views.cube, views.sampler, error, VK_IMAGE_LAYOUT_GENERAL),
            error);
        require(!materials.write_cube(1, views.cube, views.sampler, error, VK_IMAGE_LAYOUT_GENERAL), "cubemap descriptor capacity must be enforced");
        require(visibility_passes.initialize(device, vkGetDeviceProcAddr, limits, 1, 2, VK_NULL_HANDLE, materials, source, error, vk.nvrhi_device), error);
    }
    const auto clear = graph.add_command_pass("clear visibility test",
        [&](VkCommandBuffer command)
        {
            VkClearColorValue value{};
            vkCmdClearColorImage(command, targets[0], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &value, 1, &color);
            value.uint32[0] = 0x3f800000u;
            vkCmdClearColorImage(command, targets[1], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &value, 1, &color);
            if (bindless)
            {
                VkClearColorValue zero{};
                VkClearColorValue material{
                    { 0.25f, 0.5f, 1.f, alpha_cutoff >= 0.f || cube_test ? 0.5f : 1.f }
                };
                VkClearColorValue environment{
                    { 1.f, 0.f, 0.f, 1.f }
                };
                vkCmdClearColorImage(command, cube, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &environment, 1, &cube_range);
                vkCmdClearColorImage(command, targets[2], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1, &color);
                vkCmdClearColorImage(command, targets[3], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1, &color);
                vkCmdClearColorImage(command, targets[4], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1, &color);
                vkCmdClearColorImage(command, targets[5], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &material, 1, &color);
                VkBufferImageCopy gradient_copy{
                    0, 0, 0, { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
                       { 0, 0, 0 },
                       { 8, 8, 1 }
                };
                vkCmdCopyBufferToImage(command, gradient.handle(), targets[6], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &gradient_copy);
                if (terrain_mip)
                {
                    const VkImageSubresourceRange second{ VK_IMAGE_ASPECT_COLOR_BIT, 1, 1, 0, 1 };
                    const VkClearColorValue green{
                        { 0.f, 1.f, 0.f, 1.f }
                    };
                    vkCmdClearColorImage(command, targets[6], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &green, 1, &second);
                }
            }
        });
    for (size_t i = 0; i < target_count; ++i)
        require(graph.write(clear, resources[i], ImageUse::TransferDestination, resources[i], error), error);
    if (bindless)
        require(graph.write(clear, cube_resource, ImageUse::TransferDestination, cube_resource, error), error);

    xr_vector<VkDescriptorBufferInfo> buffers;
    for (const auto& buffer : geometry)
        buffers.push_back({ buffer.handle(), 0, buffer.size() });
    const xr_vector<VkDescriptorImageInfo> descriptors{
        { VK_NULL_HANDLE, views.images[0], VK_IMAGE_LAYOUT_GENERAL },
        { VK_NULL_HANDLE, views.images[1], VK_IMAGE_LAYOUT_GENERAL }
    };
    for (uint32_t phase = 0; phase < 2; ++phase)
    {
        const auto pass = graph.add_checked_command_pass("raster visibility test",
            [&, phase](VkCommandBuffer cb, xr_string& why)
            {
                visibility::SoftwareRasterParameters params{};
                for (size_t i = 0; i < 16; i += 5)
                    params.camera.view_projection[i] = 1.f;
                params.camera.viewport.extent[0] = params.camera.viewport.extent[1] = 8.f;
                params.write_ids = phase;
                params.eye_and_steep[0] = params.eye_and_steep[1] = 5.f;
                params.eye_and_steep[3] = steep ? 1.f : 0.f;
                for (uint32_t batch = 0; batch < 2; ++batch)
                {
                    params.first_draw = batch;
                    params.draw_count = batch ? 3 : 1;
                    params.geometry_batch = batch;
                    params.material_count = 2;
                    const VisibilityPasses::Geometry geometry_input{ buffers[0], buffers[1], buffers[2] };
                    const bool recorded = alpha_cutoff >= 0.f ?
                        visibility_passes.rasterize(cb, 0, batch, phase == 0 ? VisibilityPasses::RasterPhase::Depth : VisibilityPasses::RasterPhase::Id,
                            geometry_input, buffers[3], views.mask, materials, params, views.images[0], views.images[1], why) :
                        raster.record_mixed(cb, 2 * phase + batch, buffers, descriptors, &params, params.draw_count, 1, why, VK_NULL_HANDLE, views.mask);
                    if (!recorded)
                        return false;
                }
                return true;
            });
        for (size_t i = 0; i < 2; ++i)
            require(graph.read_write(pass, resources[i], resources[i], error), error);
        if (alpha_cutoff >= 0.f)
            require(graph.read(pass, resources[5], ImageUse::StorageRead, error) && graph.read(pass, resources[6], ImageUse::StorageRead, error), error);
    }
    if (bindless)
    {
        const auto resolve = graph.add_checked_command_pass("resolve visibility test",
            [&](VkCommandBuffer cb, xr_string& why)
            {
                const VisibilityPasses::Geometry input{ buffers[0], buffers[1], buffers[2] };
                const VkDescriptorImageInfo ids{ views.sampler, views.images[0], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
                visibility::MaterialResolveParameters params{};
                for (size_t i = 0; i < 16; i += 5)
                    params.camera.view_projection[i] = 1.f;
                params.camera.viewport.extent[0] = params.camera.viewport.extent[1] = 8.f;
                params.material_count = 2;
                params.eye_and_steep[0] = 5.f;
                params.eye_and_steep[1] = 5.f;
                params.eye_and_steep[3] = steep ? 1.f : 0.f;
                for (uint32_t batch = 0; batch < 2; ++batch)
                {
                    params.first_draw = batch;
                    params.draw_count = batch ? 3 : 1;
                    params.geometry_batch = batch;
                    if (!visibility_passes.resolve(cb, 0, batch, input, ids, materials, views.images[2], views.images[3], views.images[4], { 8, 8 }, params, why))
                        return false;
                }
                return true;
            });
        require(graph.read(resolve, resources[0], ImageUse::ComputeSampled, error) &&
                graph.read(resolve, cube_resource, ImageUse::StorageRead, error) &&
                graph.read(resolve, resources[5], ImageUse::StorageRead, error) &&
                graph.read(resolve, resources[6], ImageUse::StorageRead, error),
            error);
        for (size_t i = 2; i < 5; ++i)
            require(graph.read_write(resolve, resources[i], resources[i], error), error);
    }
    const auto copy = graph.add_command_pass("read visibility test",
        [&](VkCommandBuffer cb)
        {
            for (size_t i = 0; i < (bindless ? 5u : 2u); ++i)
            {
                const auto offset = i < 2 ? i * 8 * 8 * sizeof(uint32_t) : raster_bytes + (i - 2) * resolved_bytes;
                VkBufferImageCopy region{
                    offset, 0, 0, { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
                       { 0, 0, 0 },
                       { 8, 8, 1 }
                };
                vkCmdCopyImageToBuffer(cb, targets[i], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readback.handle(), 1, &region);
            }
            VkMemoryBarrier barrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
            barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
        });
    for (size_t i = 0; i < (bindless ? 5u : 2u); ++i)
        require(graph.read(copy, resources[i], ImageUse::TransferSource, error), error);
    ComputeSubmission submission{ device, queue, pool, VulkanKernelQueue(vk.nvrhi_device) };
    auto cb = submission.begin();
    require(graph.execute(cb, states, { vkCmdPipelineBarrier }, error), error);
    submission.finish(bindless ? 6 : 4);
    selection.publish();
    require(selection.owns(1, 1) && selection.owns(2, 1) == terrain_mip, "visibility ownership disagrees with rasterized windows");
    uint32_t pixels[2][64]{};
    require(readback.read(0, pixels, sizeof(pixels), error), error);
    const bool rejected = alpha_cutoff > 0.5f || (parallax_cutout && (shift_cutout || transformed_cutout || clamp_cutout));
    require(pixels[0][36] == visibility::pack_id(rejected ? 0 : 1, 0),
        "alpha visibility: id=" +
            std::to_string(pixels[0][36]) +
            " cutoff=" +
            std::to_string(alpha_cutoff) +
            " parallax=" +
            std::to_string(parallax_cutout) +
            " shift=" +
            std::to_string(shift_cutout) +
            " steep=" +
            std::to_string(steep));
    float depth{};
    std::memcpy(&depth, &pixels[1][36], sizeof(depth));
    require(std::abs(depth - (rejected ? 0.75f : 0.1875f)) < 1e-6f, "visibility depth after alpha test and near clipping");
    require(pixels[0][20] == visibility::pack_id(0, 0), "near clipping must expose the triangle behind it");
    require(pixels[0][0] == visibility::BACKGROUND && pixels[1][0] == 0x3f800000u, "visibility background clear");
    require(pixels[0][23] == visibility::pack_id(3, 0) && pixels[1][23] == 0x3f800000u, "far-plane triangle must retain its ID at an interior pixel");
    if (bindless && alpha_cutoff < 0.f)
    {
        uint16_t output[3][64][4]{};
        require(readback.read(raster_bytes, output, sizeof(output), error), error);
        if (terrain != Variant::Unsupported)
        {
            const auto close = [](uint16_t value, int expected)
            {
                return std::abs(int(value) - expected) <= 1;
            };
            // The red mask weight is 1/11. Only that layer samples green mip 1.
            require(close(output[0][36][0], terrain_mip ? 0x2f46 : 0x3000) &&
                    close(output[0][36][1], terrain_mip ? 0x385d : 0x3800) &&
                    close(output[0][36][2], terrain_mip ? 0x3f46 : 0x4000) &&
                    close(output[0][36][3], 0x3800),
                "terrain RGBA detail blend and lightmap");
            if (terrain_mip)
            {
                require(pixels[0][33] == visibility::pack_id(2, 0) && pixels[0][34] == visibility::pack_id(1, 0), "terrain triangle boundary");
                for (uint32_t channel = 0; channel < 4; ++channel)
                    require(close(output[0][33][channel], output[0][34][channel]) && close(output[0][34][channel], output[0][36][channel]), "terrain mip seam");
            }
            require(close(output[1][36][3], terrain == Variant::Full ? 0x3a7b : 0x3a00), "terrain hemisphere encoding");
            if (terrain == Variant::Full)
                require(close(output[2][36][0], 0x3400) && close(output[2][36][1], 0x3400) && close(output[2][36][2], 0x3400) && close(output[2][36][3], 0x3c00),
                    "terrain PBR channel overrides");
            else
                require(close(output[2][36][0], terrain == Variant::Legacy ? 0x3000 : 0) && close(output[2][36][1], 0x3900), "terrain layer gloss and class");
            require(close(output[1][36][0], terrain == Variant::FlatBase ? 0 : 0x36fc) && close(output[1][36][1], terrain == Variant::FlatBase ? 0x3c00 : 0x32fc),
                "terrain tangent normal blend");
            require(output[0][20][3] == 0x3c00 && output[2][20][1] == 0x3400, "terrain row overlapped ordinary draw");
            return;
        }
        const bool detail_color = detail_mode == 0 || detail_mode == 2;
        require(output[0][36][0] ==
                    (cube_test                ? 0x3900 :
                            detail_scale_test ? 0x3500 :
                            detail_color      ? 0x3000 :
                                                0x3400) &&
                output[0][36][1] ==
                    (cube_test                ? 0x3400 :
                            detail_scale_test ? 0 :
                                                0x3800) &&
                output[0][36][2] ==
                    (cube_test                ? 0x3800 :
                            detail_scale_test ? 0 :
                            detail_color      ? 0x4000 :
                                                0x3c00),
            "visibility resolve material color");
        const uint16_t normal_x = detail_mode == 1 || detail_mode == 2 ? 0x36fc : 0x3555;
        const uint16_t normal_y = detail_mode == 1 || detail_mode == 2 ? 0x32fc : 0x3955;
        require(output[0][36][3] == 0x3800 &&
                (cube_test ||
                    (output[1][36][0] >= normal_x - 1 && output[1][36][0] <= normal_x + 1 && output[1][36][1] >= normal_y - 1 && output[1][36][1] <= normal_y + 1)) &&
                output[1][36][3] == (cube_test ? 0x3600 : 0x3a00),
            "visibility resolve baked sunlight and hemisphere");
        require(output[0][20][3] == 0x3c00 && (output[1][20][3] == 0x3af6 || output[1][20][3] == 0x3af5), "visibility resolve unlightmapped PBR hemisphere");
        require(output[0][20][0] < 0x3800, "visibility parallax must shift sampled color: " + std::to_string(output[0][20][0]) + (steep ? " steep" : " regular"));
        const uint16_t gloss = detail_mode == 0 ? 0x3000 : detail_mode == 1 || detail_mode == 2 ? 0x2800 : 0x2c00;
        require(output[2][36][0] == gloss &&
                output[2][36][1] == 0x3900 &&
                output[1][20][0] >= 0xb727 &&
                output[1][20][0] <= 0xb729 &&
                output[2][20][0] == 0x3400 &&
                output[2][20][1] == 0x3400 &&
                output[2][20][2] == 0x3c00 &&
                output[2][20][3] == 0x3c00 &&
                output[2][36][2] == 0x3c00,
            "visibility resolve material class and PBR channel override");
        require(output[0][0][0] == 0 && output[1][0][3] == 0, "visibility resolve background");
    }
}

static void exercise_collision_shader(VkPhysicalDevice physical, VkDevice device, VkQueue queue, VkCommandPool pool, const VkPhysicalDeviceLimits& limits,
    const VkPhysicalDeviceMemoryProperties& memory, const BufferResourceDispatch& vk, const char* shader_path)
{
    std::ifstream file(shader_path, std::ios::binary | std::ios::ate);
    const auto size = file.tellg();
    require(file && size > 0 && size % 4 == 0, "collision test shader");
    xr_vector<uint32_t> code(size_t(size) / 4);
    file.seekg(0);
    file.read(reinterpret_cast<char*>(code.data()), size);
    require(bool(file), "collision shader read");
    GpuParticleCollisionInput input;
    input.nodes.resize(1);
    auto& node = input.nodes[0];
    node.minimum[0] = node.minimum[1] = -1.f;
    node.minimum[2] = node.maximum[2] = 2.f;
    node.maximum[0] = node.maximum[1] = 1.f;
    node.escape = 1;
    node.count = 1;
    input.static_triangles.resize(1);
    auto& tri = input.static_triangles[0];
    tri.a[0] = -1.f;
    tri.a[1] = -1.f;
    tri.a[2] = 2.f;
    tri.b[1] = 1.f;
    tri.b[2] = 2.f;
    tri.c[0] = 1.f;
    tri.c[1] = -1.f;
    tri.c[2] = 2.f;
    input.shapes.resize(2);
    input.objects.resize(2);
    input.blocks.resize(1);
    for (uint32_t i = 0; i < 2; ++i)
    {
        auto& shape = input.shapes[i];
        shape.type = 2;
        shape.data0[0] = float(i * 2);
        shape.data0[2] = 1.f;
        shape.data0[3] = .4f;
        auto& object = input.objects[i];
        object.first = i;
        object.count = 1;
        std::memcpy(object.spatial_sphere, shape.data0, sizeof(shape.data0));
        std::memcpy(object.sphere, shape.data0, sizeof(shape.data0));
    }
    input.objects[1].mesh = 1;
    input.objects[1].row0[0] = input.objects[1].row1[1] = input.objects[1].row2[2] = 1.f;
    input.shapes[1].triangle_count = 1;
    input.dynamic_triangles.resize(1);
    auto& mesh = input.dynamic_triangles[0];
    mesh.a[0] = 1.75f;
    mesh.a[1] = -.25f;
    mesh.a[2] = 1.f;
    mesh.b[0] = 2.f;
    mesh.b[1] = .25f;
    mesh.b[2] = 1.f;
    mesh.c[0] = 2.25f;
    mesh.c[1] = -.25f;
    mesh.c[2] = 1.f;
    auto& block = input.blocks[0];
    block.first = 0;
    block.count = 2;
    block.minimum[0] = -1.f;
    block.minimum[1] = -1.f;
    block.minimum[2] = 0.f;
    block.maximum[0] = 3.f;
    block.maximum[1] = 1.f;
    block.maximum[2] = 3.f;
    xr_vector<uint8_t> packed;
    xr_string error;
    require(pack_gpu_particle_collision(input, limits.maxStorageBufferRange, packed, error), error);
    BufferResource collision, output;
    require(collision.initialize(device, packed.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, memory, vk, error) &&
            collision.write(0, packed.data(), packed.size(), error),
        error);
    require(output.initialize(device, 8 * 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                memory, vk, error),
        error);
    StorageComputePass pass;
    const xr_vector<StorageComputePass::Binding> layout{
        {  0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER },
        { 13, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER }
    };
    require(pass.initialize(device, vkGetDeviceProcAddr, 1, layout, 0, limits.maxStorageBufferRange, limits.maxUniformBufferRange, VK_NULL_HANDLE, code.data(),
                size_t(size), error, {}, vk.nvrhi_device),
        error);
    require(pass.uses_update_template() == (vk.nvrhi_device != nullptr), "collision descriptor update path");
    ComputeSubmission submission{ device, queue, pool, VulkanKernelQueue(vk.nvrhi_device) };
    auto cb = submission.begin();
    const xr_vector<VkDescriptorBufferInfo> descriptors{
        {    output.handle(), 0,    output.size() },
        { collision.handle(), 0, collision.size() }
    };
    require(pass.record(cb, 0, descriptors, nullptr, 1, 1, error), error);
    VkMemoryBarrier barrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
    submission.finish(1);
    float result[32]{};
    require(output.read(0, result, sizeof(result), error), error);
    require(result[0] == 1.f &&
            result[1] == 1.f &&
            result[2] < -.99f &&
            result[4] == 1.f &&
            result[5] == 2.f &&
            result[8] == 1.f &&
            result[9] == 1.f &&
            result[12] == 1.f &&
            result[13] == 2.f &&
            result[16] == 0.f &&
            result[20] == 1.f &&
            result[21] == 0.f &&
            result[22] == -3.f &&
            result[23] == -3.f &&
            result[24] == 1.f &&
            result[25] == 1.f,
        "GPU collision ray or response results");
    require(result[28] == 255.f && result[29] == 255.f && result[30] == 0.f && result[31] == 123.f, "GPU particle animation wrapping");
    std::cout << "GPU particle collision shader passed\n";
    (void)physical;
}

static void exercise_smoke_shader(VkDevice device, VkQueue queue, VkCommandPool pool, const VkPhysicalDeviceLimits& limits,
    const VkPhysicalDeviceMemoryProperties& memory, const BufferResourceDispatch& vk, const GpuParticleCompute::Source& source)
{
    xr_string error;
    SmokeTrailCompute smoke;
    require(smoke.initialize(device, vkGetDeviceProcAddr, limits, memory, vk, 1, VK_NULL_HANDLE, source, error), error);
    BufferResource readback;
    require(readback.initialize(device, 160, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                memory, vk, error),
        error);
    SmokeTrailEmitParams emit{};
    emit.current_x = 1.f;
    emit.lifetime = 2.f;
    emit.count = 2;
    emit.max_points = 256;
    SmokeTrailSimParams sim{};
    sim.dt = .1f;
    sim.max_points = 256;
    sim.heat = 1.f;
    SmokeTrailCompactParams compact{};
    compact.max_points = 256;
    compact.subdivisions = 1;
    ComputeSubmission submission{ device, queue, pool, VulkanKernelQueue(vk.nvrhi_device) };
    auto cb = submission.begin();
    require(smoke.record(cb, 0, emit, sim, compact, true, error), error);
    const VkBufferCopy state{ 0, 0, 16 }, args{ 0, 16, 16 }, points{ 0, 32, 128 };
    vkCmdCopyBuffer(cb, smoke.get(SmokeTrailCompute::State).handle(), readback.handle(), 1, &state);
    vkCmdCopyBuffer(cb, smoke.get(SmokeTrailCompute::DrawArguments).handle(), readback.handle(), 1, &args);
    vkCmdCopyBuffer(cb, smoke.get(SmokeTrailCompute::ControlPoints).handle(), readback.handle(), 1, &points);
    VkMemoryBarrier barrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
    submission.finish(3);
    uint32_t words[40]{};
    require(readback.read(0, words, sizeof(words), error), error);
    float first_x{}, second_x{}, distance{};
    std::memcpy(&first_x, &words[8], 4);
    std::memcpy(&second_x, &words[16], 4);
    std::memcpy(&distance, &words[3], 4);
    require(words[0] == 2 &&
            words[1] == 2 &&
            words[2] == 2 &&
            words[4] == 6 &&
            words[5] == 128 &&
            std::abs(first_x - .25f) < .001f &&
            std::abs(second_x - .75f) < .001f &&
            std::abs(distance - .5f) < .001f,
        "smoke trail ordered emission, simulation and compaction");
    emit.previous_x = 10.f;
    emit.current_x = 11.f;
    emit.restart = 1;
    cb = submission.begin();
    require(smoke.record(cb, 0, emit, sim, compact, false, error), error);
    vkCmdCopyBuffer(cb, smoke.get(SmokeTrailCompute::State).handle(), readback.handle(), 1, &state);
    vkCmdCopyBuffer(cb, smoke.get(SmokeTrailCompute::ControlPoints).handle(), readback.handle(), 1, &points);
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
    submission.finish(3);
    require(readback.read(0, words, sizeof(words), error), error);
    std::memcpy(&first_x, &words[8], 4);
    std::memcpy(&second_x, &words[16], 4);
    require(words[0] == 2 && words[1] == 2 && words[2] == 2 && std::abs(first_x - 10.25f) < .001f && std::abs(second_x - 10.75f) < .001f,
        "restarted smoke ribbon retained control points from before the gap");
    // Force the monotonically increasing head across uint32 wrap. The ring is
    // full, but only the two points from the preceding restart are alive.
    emit.restart = 0;
    emit.previous_x = 20.f;
    emit.current_x = 21.f;
    cb = submission.begin();
    vkCmdFillBuffer(cb, smoke.get(SmokeTrailCompute::State).handle(), 0, 4, 0xfffffffeu);
    vkCmdFillBuffer(cb, smoke.get(SmokeTrailCompute::State).handle(), 4, 4, 256);
    VkMemoryBarrier seed_barrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
    seed_barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    seed_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &seed_barrier, 0, nullptr, 0, nullptr);
    require(smoke.record(cb, 0, emit, sim, compact, false, error), error);
    vkCmdCopyBuffer(cb, smoke.get(SmokeTrailCompute::State).handle(), readback.handle(), 1, &state);
    vkCmdCopyBuffer(cb, smoke.get(SmokeTrailCompute::ControlPoints).handle(), readback.handle(), 1, &points);
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
    submission.finish(3);
    require(readback.read(0, words, sizeof(words), error), "smoke wrap submit");
    float third_x{}, fourth_x{};
    std::memcpy(&first_x, &words[8], 4);
    std::memcpy(&second_x, &words[16], 4);
    std::memcpy(&third_x, &words[24], 4);
    std::memcpy(&fourth_x, &words[32], 4);
    require(words[0] == 0 &&
            words[1] == 256 &&
            words[2] == 4 &&
            std::abs(first_x - 10.25f) < .001f &&
            std::abs(second_x - 10.75f) < .001f &&
            std::abs(third_x - 20.25f) < .001f &&
            std::abs(fourth_x - 20.75f) < .001f,
        "smoke ring lost ordered points after head counter wrapped");
    smoke.destroy();
    FrameImagePool noise_images;
    require(noise_images
                .initialize(device, memory, { vkCreateImage, vkDestroyImage, vkGetImageMemoryRequirements, vkAllocateMemory, vkFreeMemory, vkBindImageMemory },
                    static_cast<nvrhi::vulkan::IDevice*>(vk.nvrhi_device)),
        "smoke noise image pool");
    SmokeTrailNoise noise;
    require(noise.initialize(device, vkGetDeviceProcAddr, limits, memory, vk, 8, 1, VK_NULL_HANDLE, source, error, UINT32_MAX, UINT32_MAX, &noise_images), error);
    BufferResource noise_readback;
    require(noise_readback.initialize(device, 8 * 8 * 8 * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, memory, vk, error),
        error);
    cb = submission.begin();
    require(noise.record(cb, 0, .25f, 4.f, true, error), error);
    VkBufferCopy noise_copy{ 0, 0, 8 * 8 * 8 * 4 };
    vkCmdCopyBuffer(cb, noise.buffer().handle(), noise_readback.handle(), 1, &noise_copy);
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
    submission.finish(1);
    uint32_t voxels[8 * 8 * 8]{};
    require(noise_readback.read(0, voxels, sizeof(voxels), error), error);
    bool varied = false;
    for (uint32_t voxel : voxels)
    {
        require((voxel >> 24) == 255, "smoke noise missing voxel");
        varied |= voxel != voxels[0];
    }
    require(varied && voxels[0] != voxels[7 * 8 * 8], "smoke noise did not span all volume slices");
    const uint32_t old_value = voxels[0];
    cb = submission.begin();
    require(noise.record(cb, 0, .75f, 4.f, false, error), error);
    vkCmdCopyBuffer(cb, noise.buffer().handle(), noise_readback.handle(), 1, &noise_copy);
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
    submission.finish(1);
    require(noise_readback.read(0, voxels, sizeof(voxels), error) && voxels[0] != old_value, "smoke noise temporal update");
    noise.destroy();
    SkyProbeReducePass sky;
    require(sky.initialize(device, vkGetDeviceProcAddr, limits, 1, VK_NULL_HANDLE, source, error, vk.nvrhi_device), error);
    xray::render::framegraph::SkyProbeLayout layout;
    xr_vector<RayQueryInput> generated_rays;
    require(layout.initialize({ 0, 2, 4 }, { 2, 4, 6 }, 2, 8) &&
            generate_sky_probe_rays(layout, 1, 1, 100, generated_rays) &&
            generated_rays.size() == 6 * SKY_PROBE_RAYS_PER_FACE,
        "sky probe ray layout");
    xr_vector<SkyProbeVisibility> grid(layout.count);
    for (size_t i = 0; i < grid.size(); ++i)
        grid[i].faces.fill((i & 1) ? 1.f : 0.f);
    std::array<float, 6> sampled{};
    require(sample_sky_probes(layout, grid, { 1.f, 3.f, 5.f }, sampled) &&
            sampled == std::array<float, 6>{ .5f, .5f, .5f, .5f, .5f, .5f } &&
            !sample_sky_probes(layout, grid, { -1.f, 3.f, 5.f }, sampled),
        "sky probe interpolation");
    xray::render::framegraph::SkyProbeLayout translated_grid;
    std::array<float, 3> endpoint{};
    require(translated_grid.initialize({ 1000000.f, 2.f, 4.f }, { 1000000.f, 2.f, 4.f }, .3f, 8) &&
            translated_grid.position(7, endpoint) &&
            sample_sky_probes(translated_grid, grid, endpoint, sampled) &&
            sampled == grid.back().faces,
        "sky probe interpolation at a rounded grid endpoint");
    const xr_vector<SkyProbeVisibility> baked_prefix(grid.begin(), grid.begin() + 2);
    require(sample_sky_probes(layout, baked_prefix, { 1.f, 2.f, 4.f }, sampled) &&
            sampled == std::array<float, 6>{ .5f, .5f, .5f, .5f, .5f, .5f } &&
            !sample_sky_probes(layout, baked_prefix, { 1.f, 3.f, 5.f }, sampled) &&
            sampled == std::array<float, 6>{ .5f, .5f, .5f, .5f, .5f, .5f },
        "partially baked sky probe interpolation");
    grid.back().faces[0] = std::numeric_limits<float>::quiet_NaN();
    require(!sample_sky_probes(layout, grid, { 1.f, 3.f, 5.f }, sampled) && sampled == std::array<float, 6>{ .5f, .5f, .5f, .5f, .5f, .5f },
        "invalid sky probe changed lighting output");
    for (size_t i = 0; i < generated_rays.size(); ++i)
    {
        const auto& ray = generated_rays[i];
        const auto face = i / SKY_PROBE_RAYS_PER_FACE;
        const float squared_length =
            ray.direction_max[0] * ray.direction_max[0] + ray.direction_max[1] * ray.direction_max[1] + ray.direction_max[2] * ray.direction_max[2];
        require(ray.origin_min[0] == 2.f &&
                ray.origin_min[1] == 2.f &&
                ray.origin_min[2] == 4.f &&
                ray.direction_max[3] == 100.f &&
                std::abs(squared_length - 1.f) < .001f &&
                (ray.direction_max[face / 2] > 0.f) == (face % 2 == 0),
            "sky probe ray direction");
    }
    const auto host_memory = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    BufferResource hits, probes;
    std::array<RayQueryHit, 12> rays{};
    rays[0].found = rays[2].found = rays[3].found = 1;
    require(hits.initialize(device, sizeof(rays), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_memory, memory, vk, error) &&
            probes.initialize(device, 2 * sizeof(SkyProbeVisibility), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_memory, memory, vk, error) &&
            hits.write(0, rays.data(), sizeof(rays), error),
        error);
    cb = submission.begin();
    require(sky.record(cb, 0, hits, probes, 1, 1, 2, error), error);
    VkMemoryBarrier probe_barrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
    probe_barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    probe_barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &probe_barrier, 0, nullptr, 0, nullptr);
    submission.finish(1);
    SkyProbeVisibility sky_result{};
    require(probes.read(sizeof(sky_result), &sky_result, sizeof(sky_result), error) && sky_result.faces == std::array<float, 6>{ .5f, 0.f, 1.f, 1.f, 1.f, 1.f },
        "sky probe face visibility");
    if (vk.nvrhi_device)
        std::cout << "NVRHI smoke emission, restart, wrap, noise and sky probe reduction passed\n";
}

static void exercise_native_grass(VkDevice device, VkQueue queue, VkCommandPool pool, const VkPhysicalDeviceLimits& limits,
    const VkPhysicalDeviceMemoryProperties& memory, const BufferResourceDispatch& vk, const GpuParticleCompute::Source& source)
{
    xr_string error;
    const auto host_memory = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    VkCommandBufferAllocateInfo ai{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
    ai.commandPool = pool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    VkCommandBufferBeginInfo begin{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    VkCommandBuffer cb{};
    VkSubmitInfo submit{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
    submit.commandBufferCount = 1;
    VkMemoryBarrier probe_barrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
    probe_barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    DetailCullPass grass;
    require(grass.initialize(device, detail_cull_proc, limits, 2, VK_NULL_HANDLE, error), error);
    BufferResource placements, instances, detail_args, second_instances, second_args;
    const std::array<DetailCullInput, 2> planted{
        { { 2.5f, 0, .5f, 0, 2, .4f }, { 3.5f, 0, .5f, 0, 1 } }
    };
    constexpr auto detail_instance_usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
    constexpr auto detail_argument_usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
    require(placements.initialize(device, sizeof(planted), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_memory, memory, vk, error) &&
            instances.initialize(device, 2 * sizeof(DetailInstance), detail_instance_usage, host_memory, memory, vk, error) &&
            second_instances.initialize(device, 2 * sizeof(DetailInstance), detail_instance_usage, host_memory, memory, vk, error) &&
            detail_args.initialize(device, sizeof(VkDrawIndexedIndirectCommand), detail_argument_usage, host_memory, memory, vk, error) &&
            second_args.initialize(device, sizeof(VkDrawIndexedIndirectCommand), detail_argument_usage, host_memory, memory, vk, error) &&
            placements.write(0, planted.data(), sizeof(planted), error),
        error);
    // Uniform clip-space scaling leaves the frustum and world-space radius unchanged.
    const float identity[16]{ 2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 2 };
    require(vkAllocateCommandBuffers(device, &ai, &cb) == VK_SUCCESS &&
            vkBeginCommandBuffer(cb, &begin) == VK_SUCCESS &&
            grass.record(cb,
                {
                    { 0, placements,        instances, detail_args, 2, 2, 12, 1.f },
                    { 1, placements, second_instances, second_args, 2, 2, 24, 3.f }
    },
                identity, error),
        error);
    probe_barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &probe_barrier, 0,
        nullptr, 0, nullptr);
    require(vkEndCommandBuffer(cb) == VK_SUCCESS, "detail cull end");
    submit.pCommandBuffers = &cb;
    require(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE) == VK_SUCCESS && vkQueueWaitIdle(queue) == VK_SUCCESS, "detail cull submit");
    VkDrawIndexedIndirectCommand draw{};
    DetailInstance grass_instance{};
    require(detail_args.read(0, &draw, sizeof(draw), error) &&
            draw.indexCount == 12 &&
            draw.instanceCount == 1 &&
            instances.read(0, &grass_instance, sizeof(grass_instance), error) &&
            grass_instance.position_scale[3] == 2.f &&
            grass_instance.rotation[0] == 1.f &&
            std::abs(grass_instance.hemisphere - .4f) < 1e-6f,
        "compacted GPU grass");
    require(second_args.read(0, &draw, sizeof(draw), error) && draw.indexCount == 24 && draw.instanceCount == 2,
        "independent indirect draw arguments for the second grass batch");
    vkFreeCommandBuffers(device, pool, 1, &cb);
    require(detail_descriptor_updates == 2, "one descriptor update per new grass slot");
    const auto recull = [&](uint32_t count, uint32_t expected_updates, uint32_t expected_instances)
    {
        require(vkAllocateCommandBuffers(device, &ai, &cb) == VK_SUCCESS &&
                vkBeginCommandBuffer(cb, &begin) == VK_SUCCESS &&
                grass.record(cb,
                    {
                        { 0, placements, instances, detail_args, count, 2, 18, 3.f }
        },
                    identity, error),
            error);
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &probe_barrier, 0,
            nullptr, 0, nullptr);
        require(vkEndCommandBuffer(cb) == VK_SUCCESS, "cached detail cull end");
        submit.pCommandBuffers = &cb;
        require(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE) == VK_SUCCESS && vkQueueWaitIdle(queue) == VK_SUCCESS, "cached detail cull submit");
        require(detail_descriptor_updates == expected_updates &&
                detail_args.read(0, &draw, sizeof(draw), error) &&
                draw.indexCount == 18 &&
                draw.instanceCount == expected_instances,
            "cached detail descriptors and draw arguments");
        vkFreeCommandBuffers(device, pool, 1, &cb);
    };
    recull(2, 2, 2);
    recull(1, 3, 1);
    const auto previous_allocation = placements.allocation_id();
    const DetailCullInput offscreen{ 20.f, 0, 0, 0, 1.f };
    require(placements.initialize(device, sizeof(planted), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_memory, memory, vk, error) &&
            placements.allocation_id() != previous_allocation &&
            placements.write(0, &offscreen, sizeof(offscreen), error),
        "replace grass input allocation");
    recull(1, 4, 0);
    DetailGeneratePass generate;
    require(generate.initialize(device, vkGetDeviceProcAddr, limits, 1, VK_NULL_HANDLE, source, error), error);
    const std::array<DetailGenerateSlot, 2> cells{
        { { { 0, 0, 0, 2 }, { 0, 0x3f3f3f00u, 0, 3 }, { 0x0f0f0f0fu | (6u << 28) } }, { { 0, 0, 0, 2 }, { 0, 0x3f3f3f00u, 0, 0 }, { 0x0f0f0f0fu | (9u << 28) } } }
    };
    const DetailGroundTriangle triangles[]{
        { { 0, .75f, 0, 0 }, { 0, .75f, 2, 0 }, { 2, .75f, 0, 0 } },
        {  { 0, .5f, 0, 0 }, { 0, 1.5f, 2, 0 }, { 2, 1.5f, 0, 0 } },
        {    { 0, 2, 0, 0 },    { 2, 2, 0, 0 },    { 0, 2, 2, 0 } }
    };
    const std::array<float, 2> scales{ 2, 3 };
    BufferResource cell_data, ground, prototype, generated;
    const auto upload_data = [&](BufferResource& buffer, const void* data, size_t bytes)
    {
        return buffer.initialize(device, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_memory, memory, vk, error) && buffer.write(0, data, bytes, error);
    };
    require(upload_data(cell_data, cells.data(), sizeof(cells)) &&
            upload_data(ground, triangles, sizeof(triangles)) &&
            upload_data(prototype, scales.data(), sizeof(scales)) &&
            generated.initialize(device, 2 * sizeof(GeneratedDetail), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_memory, memory, vk, error),
        error);
    require(vkAllocateCommandBuffers(device, &ai, &cb) == VK_SUCCESS &&
            vkBeginCommandBuffer(cb, &begin) == VK_SUCCESS &&
            generate.record(cb, 0, cell_data, ground, prototype, generated, { 2, 1, 2.f, 1.f }, error),
        error);
    require(grass.record(cb,
                {
                    { 0, generated, instances, detail_args, 2, 2, 12, 1.f, 0 }
    },
                identity, error),
        error);
    probe_barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &probe_barrier, 0,
        nullptr, 0, nullptr);
    require(vkEndCommandBuffer(cb) == VK_SUCCESS, "detail generation end");
    submit.pCommandBuffers = &cb;
    require(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE) == VK_SUCCESS && vkQueueWaitIdle(queue) == VK_SUCCESS, "detail generation submit");
    std::array<GeneratedDetail, 2> grass_results{};
    require(generated.read(0, grass_results.data(), sizeof(grass_results), error) &&
            grass_results[0].model == 0 &&
            grass_results[0].position_scale[0] == .5f &&
            grass_results[0].position_scale[1] == 1.f &&
            grass_results[0].position_scale[3] == 2.f &&
            std::abs(grass_results[0].hemisphere - .4f) < 1e-6f &&
            grass_results[1].model == UINT32_MAX,
        "GPU ground placement");
    require(detail_args.read(0, &draw, sizeof(draw), error) &&
            draw.instanceCount == 1 &&
            instances.read(0, &grass_instance, sizeof(grass_instance), error) &&
            grass_instance.position_scale[1] == 1.f &&
            std::abs(grass_instance.hemisphere - .4f) < 1e-6f,
        "GPU generated grass draw arguments and hemisphere");
    vkFreeCommandBuffers(device, pool, 1, &cb);
    {
        // Limit X to one group so two visible cells also exercise the 2D
        // indirect generation path without requiring a huge placement buffer.
        auto compact_limits = limits;
        compact_limits.maxComputeWorkGroupCount[0] = 1;
        DetailCellCullPass cell_cull;
        DetailGeneratePass compact_generate;
        require(cell_cull.initialize(device, vkGetDeviceProcAddr, compact_limits, 1, VK_NULL_HANDLE, error) &&
                compact_generate.initialize(device, vkGetDeviceProcAddr, compact_limits, 1, VK_NULL_HANDLE, source, error),
            error);
        std::array<DetailGenerateSlot, 4> neighborhood{ cells[0], cells[0], cells[0], cells[0] };
        neighborhood[1].bounds[0] = 100.f;
        neighborhood[2].bounds[2] = 100.f;
        neighborhood[3].data[3] = 0; // A resident cell with no solid ground.
        require(upload_data(cell_data, neighborhood.data(), sizeof(neighborhood)) &&
                generated.initialize(device, 4 * 64 * sizeof(GeneratedDetail), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_memory, memory, vk, error),
            error);
        BufferResource visible_cells, generation_dispatch;
        require(visible_cells.initialize(device, 5 * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, host_memory,
                    memory, vk, error) &&
                generation_dispatch.initialize(device, sizeof(VkDispatchIndirectCommand),
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, host_memory, memory, vk, error),
            error);
        for (unsigned scenario = 0; scenario < 8; ++scenario)
        {
            const bool two_dimensional = scenario == 5;
            const bool cached = scenario >= 6;
            const uint32_t grid = two_dimensional ? 8 : 1;
            const uint32_t candidate_count = 4 * grid * grid;
            DetailGeneratePass::Parameters params{ 4, grid, 2.f / grid, 1.f, 1 };
            // Keep stale, drawable placements in the tail. The GPU cull must
            // use the current visible count, not rely on clearing capacity.
            xr_vector<GeneratedDetail> stale(candidate_count);
            for (auto& placement : stale)
            {
                placement.position_scale[2] = .5f;
                placement.position_scale[3] = 1.f;
                placement.model = 0;
            }
            if (scenario != 7)
                require(generated.write(0, stale.data(), stale.size() * sizeof(GeneratedDetail), error), error);
            float camera[4]{ 1.f, 0.f, 1.f, 10.f };
            float projection[16];
            std::copy_n(identity, 16, projection);
            if (scenario == 1)
            {
                camera[0] = camera[2] = 20.f;
                camera[3] = 1.f;
            }
            if (scenario == 2)
                projection[12] = 2000.f;
            if (scenario == 3)
                camera[1] = -100.f;
            if (scenario == 4 || scenario == 6)
            {
                camera[0] = 6.f;
                camera[3] = std::sqrt(32.f);
                if (!cached)
                {
                    params.camera_x = camera[0];
                    params.camera_z = camera[2];
                    params.inverse_radius_squared = 1.f / 32.f;
                }
            }
            if (two_dimensional)
            {
                neighborhood[1] = cells[0];
                require(cell_data.write(0, neighborhood.data(), sizeof(neighborhood), error), error);
            }
            if (scenario == 6)
            {
                neighborhood[0].bounds[0] = 100.f;
                require(cell_data.write(0, neighborhood.data(), sizeof(neighborhood), error), error);
            }
            require(vkAllocateCommandBuffers(device, &ai, &cb) == VK_SUCCESS && vkBeginCommandBuffer(cb, &begin) == VK_SUCCESS, "detail cell cull begin");
            require(cell_cull.record(cb, 0, cell_data, visible_cells, generation_dispatch, projection, camera, 0.f, params, error), error);
            if (cached)
            {
                params.compact_cells = 0;
                if (scenario == 6)
                    require(compact_generate.record(cb, 0, cell_data, ground, prototype, generated, params, error), error);
            }
            else
                require(compact_generate.record(cb, 0, cell_data, ground, prototype, generated, params, error, &visible_cells, &generation_dispatch), error);
            const DetailCullPass::CellSelection selection{ visible_cells, generation_dispatch, grid * grid, camera[0], camera[2],
                cached ? 1.f / (camera[3] * camera[3]) : 0.f };
            require(grass.record(cb,
                        {
                            { 0, generated, instances, detail_args, candidate_count, 2, 12, 1.f, 0 }
            },
                        identity, error, &selection),
                error);
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &probe_barrier, 0,
                nullptr, 0, nullptr);
            require(vkEndCommandBuffer(cb) == VK_SUCCESS, "detail cell cull end");
            submit.pCommandBuffers = &cb;
            require(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE) == VK_SUCCESS && vkQueueWaitIdle(queue) == VK_SUCCESS, "detail cell cull submit");
            std::array<uint32_t, 5> selected{};
            VkDispatchIndirectCommand dispatch{};
            xr_vector<GeneratedDetail> compacted(candidate_count);
            require(visible_cells.read(0, selected.data(), sizeof(selected), error) &&
                    generation_dispatch.read(0, &dispatch, sizeof(dispatch), error) &&
                    generated.read(0, compacted.data(), compacted.size() * sizeof(GeneratedDetail), error) &&
                    detail_args.read(0, &draw, sizeof(draw), error),
                error);
            const uint32_t visible_count = scenario == 0 || scenario == 4 || cached ? 1 : two_dimensional ? 2 : 0;
            require(selected[0] == visible_count && dispatch.x == (visible_count ? 1u : 0u) && dispatch.y == (two_dimensional ? 2u : 1u) && dispatch.z == 1,
                "GPU detail cell selection/dispatch");
            for (uint32_t i = 0; i < visible_count; ++i)
                require(selected[1 + i] < (two_dimensional || cached ? 2u : 1u), "GPU detail cell ID");
            if (two_dimensional)
                require(selected[1] != selected[2], "duplicate GPU detail cell ID");
            if (!cached)
                for (size_t i = size_t(visible_count) * grid * grid; i < compacted.size(); ++i)
                    require(compacted[i].model == 0, "unselected placement capacity should remain untouched");
            require(draw.instanceCount == (visible_count ? (two_dimensional ? 2u : 1u) : 0u), "GPU selected grass draw count");
            if (scenario == 4)
                require(std::abs(compacted[0].position_scale[3] - 1.f) < 1e-5f, "GPU grass fades to half scale near the distance limit");
            if (cached)
                require(selected[1] == 1 &&
                        compacted[1].position_scale[3] == 2.f &&
                        instances.read(0, &grass_instance, sizeof(grass_instance), error) &&
                        std::abs(grass_instance.position_scale[3] - (scenario == 6 ? 1.f : 2.f)) < 1e-5f,
                    "world-cell detail placements are reused while the camera updates their fade");
            vkFreeCommandBuffers(device, pool, 1, &cb);
        }
    }
    std::cout << "GPU smoke trail, cell selection, indirect detail generation and culling passed\n";
}

static void exercise_owned_grass(VkDevice device, const VkPhysicalDeviceLimits& limits, const VkPhysicalDeviceMemoryProperties& memory,
    const BufferResourceDispatch& buffers, nvrhi::IDevice* rhi)
{
    xr_string error;
    DetailCullPass grass;
    require(grass.initialize(device, vkGetDeviceProcAddr, limits, 1, VK_NULL_HANDLE, error, rhi), error);
    BufferResource input, instances, args, cells, dispatch;
    const auto host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    auto allocate = [&](BufferResource& dst, size_t size, VkBufferUsageFlags usage = 0)
    {
        require(dst.initialize(device, size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | usage, host, memory, buffers, error), error);
    };
    const GeneratedDetail planted{
        { .25f, 0, .5f, 2.f },
        0, 7, .4f
    };
    const uint32_t visible = 1;
    allocate(input, sizeof(planted));
    allocate(instances, sizeof(DetailInstance), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    allocate(args, sizeof(VkDrawIndexedIndirectCommand), VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
    allocate(cells, sizeof(visible));
    allocate(dispatch, sizeof(VkDispatchIndirectCommand), VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
    require(input.write(0, &planted, sizeof(planted), error) && cells.write(0, &visible, sizeof(visible), error), error);
    const float identity[16]{ 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1 };
    const DetailCullPass::CellSelection selection{ cells, dispatch, 1 };
    xr_shared_ptr<rhi_commands::Cache> cache;
    // A zero indirect dispatch resets the draw count without executing the shader.
    for (int groups : { -1, 0, 1, -1 })
    {
        const VkDispatchIndirectCommand counts{ groups == 0 ? 0u : 1u, 1, 1 };
        require(dispatch.write(0, &counts, sizeof(counts), error), error);
        auto list = rhi->createCommandList();
        list->open();
        auto cmd = static_cast<VkCommandBuffer>(list->getNativeObject(nvrhi::ObjectTypes::VK_CommandBuffer).pointer);
        rhi_commands::Frame frame(cache, rhi);
        frame.attach(cmd, list);
        require(grass.record(cmd,
                    {
                        { 0, input, instances, args, 1, 1, 12, 1.f, 7 }
        },
                    identity, error, groups < 0 ? nullptr : &selection),
            error);
        require(frame.stats().kernels == 1, "grass bypassed NVRHI compute");
        VkMemoryBarrier barrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
        barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0, nullptr,
            0, nullptr);
        list->close();
        rhi->executeCommandList(list);
        require(rhi->waitForIdle(), "grass completion");
        rhi->runGarbageCollection();
        VkDrawIndexedIndirectCommand result{};
        DetailInstance instance{};
        require(args.read(0, &result, sizeof(result), error) && result.indexCount == 12 && result.instanceCount == counts.x, "grass indirect group count");
        if (counts.x)
            require(instances.read(0, &instance, sizeof(instance), error) && instance.position_scale[3] == 2.f && std::abs(instance.hemisphere - .4f) < 1e-6f,
                "NVRHI grass instance");
    }
    std::cout << "NVRHI grass direct, empty indirect and populated indirect passed\n";
}

static void exercise_detail_interaction(VkPhysicalDevice physical, VkDevice device, VkQueue queue, VkCommandPool pool, const VkPhysicalDeviceLimits& limits,
    const VkPhysicalDeviceMemoryProperties& memory, const BufferResourceDispatch& buffers)
{
    xr_string error;
    DetailInteractionPass interaction;
    require(interaction.initialize(device, vkGetDeviceProcAddr, limits, 1, VK_NULL_HANDLE, error, buffers.nvrhi_device), error);
    FrameImagePool images;
    require(images.initialize(device, memory, { vkCreateImage, vkDestroyImage, vkGetImageMemoryRequirements, vkAllocateMemory, vkFreeMemory, vkBindImageMemory },
                static_cast<nvrhi::vulkan::IDevice*>(buffers.nvrhi_device)),
        "interaction image pool");

    struct Views
    {
        VkDevice device;
        VkImageView views[3]{};
        VkSampler sampler{};

        ~Views()
        {
            if (sampler)
                vkDestroySampler(device, sampler, nullptr);
            for (auto view : views)
                if (view)
                    vkDestroyImageView(device, view, nullptr);
        }
    } views{ device };

    VkImage targets[3]{};
    ImageStateTracker states;
    constexpr VkImageSubresourceRange color{ VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
    for (unsigned i = 0; i < 3; ++i)
    {
        VkImageCreateInfo info{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
        info.imageType = VK_IMAGE_TYPE_2D;
        info.extent = { 8, 8, 1 };
        info.mipLevels = info.arrayLayers = 1;
        info.samples = VK_SAMPLE_COUNT_1_BIT;
        info.format = i == 2 ? VK_FORMAT_R32_SFLOAT : VK_FORMAT_R16G16B16A16_SFLOAT;
        info.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        require(images.acquire(info, targets[i], error), error);
        VkImageViewCreateInfo view{ VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
        view.image = targets[i];
        view.viewType = VK_IMAGE_VIEW_TYPE_2D;
        view.format = info.format;
        view.subresourceRange = color;
        require(vkCreateImageView(device, &view, nullptr, &views.views[i]) == VK_SUCCESS, "interaction image view");
        require(states.register_image(targets[i], color, ImageUse::Undefined, error), error);
    }
    VkSamplerCreateInfo sampler{ VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
    sampler.magFilter = sampler.minFilter = VK_FILTER_NEAREST;
    sampler.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sampler.addressModeU = sampler.addressModeV = sampler.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    require(vkCreateSampler(device, &sampler, nullptr, &views.sampler) == VK_SUCCESS, "interaction sampler");
    BufferResource entity_buffer, readback;
    constexpr auto host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    require(entity_buffer.initialize(device, 64 * sizeof(DetailInteractionEntity), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host, memory, buffers, error) &&
            readback.initialize(device, 8 * 8 * 8, VK_BUFFER_USAGE_TRANSFER_DST_BIT, host, memory, buffers, error),
        error);
    DetailInteractionEntity entity{
        { 3.5f, 0.f, 3.5f },
        2.f, {  2.f, 0.f,  0.f },
        1.f
    };
    DetailInteractionParameters base;
    const float camera[]{ 4.f, 4.f }, origin[]{ 0.f, 0.f };
    require(detail_interaction_parameters(base, camera, origin, false, .04f, 1.f, .5f, 1, origin, 1.f, 8, 1.f), "interaction parameters");
    std::array<uint16_t, 8 * 8 * 4> previous{}, output{};
    const auto half = [](uint16_t value)
    {
        const float sign = value & 0x8000u ? -1.f : 1.f;
        const int exponent = (value >> 10) & 31;
        return exponent ? sign * std::ldexp(1.f + float(value & 1023) / 1024.f, exponent - 15) : sign * std::ldexp(float(value & 1023), -24);
    };
    constexpr size_t center = (3 * 8 + 3) * 4;
    {
        DetailGroundHeightPass ground;
        require(ground.initialize(device, vkGetDeviceProcAddr, limits, 1, VK_NULL_HANDLE, error), error);
        DetailGenerateSlot slots[2]{};
        slots[0].bounds[2] = -1.f;
        slots[0].bounds[3] = 4.f;
        slots[0].data[3] = 5;
        slots[1].bounds[0] = 4.f;
        slots[1].bounds[2] = -1.f;
        slots[1].bounds[3] = 4.f;
        slots[1].data[0] = 2;
        slots[1].data[2] = 5;
        slots[1].data[3] = 2;
        const DetailGroundTriangle triangles[]{
            { { 0, 0, 0, 0 }, { 0, 0, 2, 0 }, { 2, 0, 0, 0 } },
            { { 2, 0, 0, 0 }, { 0, 0, 2, 0 }, { 2, 0, 2, 0 } },
            { { 0, 1, 0, 0 }, { 0, 1, 2, 0 }, { 2, 1, 0, 0 } },
            { { 2, 1, 0, 0 }, { 0, 1, 2, 0 }, { 2, 1, 2, 0 } },
            { { 0, 2, 0, 0 }, { 2, 2, 0, 0 }, { 0, 2, 2, 0 } }, // Back-facing: never terrain.
            { { 4, 2, 0, 0 }, { 4, 2, 2, 0 }, { 6, 2, 0, 0 } },
            { { 6, 2, 0, 0 }, { 4, 2, 2, 0 }, { 6, 2, 2, 0 } }
        };
        BufferResource cell_buffer, triangle_buffer;
        require(cell_buffer.initialize(device, sizeof(slots), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host, memory, buffers, error) &&
                triangle_buffer.initialize(device, sizeof(triangles), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host, memory, buffers, error) &&
                cell_buffer.write(0, slots, sizeof(slots), error) &&
                triangle_buffer.write(0, triangles, sizeof(triangles), error),
            error);
        DetailGroundHeightParameters invalid;
        invalid.level_size[0] = 0x80000000u;
        invalid.level_size[1] = 1;
        error.clear();
        require(!ground.record(VK_NULL_HANDLE, 0, cell_buffer, triangle_buffer, views.views[2], invalid, error) && error == "invalid GPU detail heightmap inputs",
            "oversized signed ground dimension rejected");
        for (unsigned test = 0; test < 4; ++test)
        {
            DetailGroundHeightParameters params;
            params.size = 8;
            params.level_size[0] = 3;
            params.level_size[1] = 1;
            params.cell_count = test == 3 ? 0 : 2;
            params.minimum_normal_y = .7f;
            params.select_lowest = test == 1;
            if (test == 2)
                params.origin[0] = 4.f;
            VkCommandBufferAllocateInfo allocate{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
            allocate.commandPool = pool;
            allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            allocate.commandBufferCount = 1;
            VkCommandBuffer command{};
            require(vkAllocateCommandBuffers(device, &allocate, &command) == VK_SUCCESS, "ground height command");
            VkCommandBufferBeginInfo begin{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
            require(vkBeginCommandBuffer(command, &begin) == VK_SUCCESS, "ground height begin");
            require(states.transition(command, targets[2], ImageUse::StorageWrite, { vkCmdPipelineBarrier }, error), error);
            require(ground.record(command, 0, cell_buffer, triangle_buffer, views.views[2], params, error), error);
            require(states.transition(command, targets[2], ImageUse::TransferSource, { vkCmdPipelineBarrier }, error), error);
            VkBufferMemoryBarrier barrier{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER };
            barrier.srcAccessMask = VK_ACCESS_HOST_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
            barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.buffer = readback.handle();
            barrier.size = VK_WHOLE_SIZE;
            vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 1,
                &barrier, 0, nullptr);
            VkBufferImageCopy copy{
                0, 0, 0, { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
                   { 0, 0, 0 },
                   { 8, 8, 1 }
            };
            vkCmdCopyImageToBuffer(command, targets[2], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readback.handle(), 1, &copy);
            barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
            vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 0, nullptr, 1, &barrier, 0, nullptr);
            require(vkEndCommandBuffer(command) == VK_SUCCESS, "ground height end");
            VkSubmitInfo submit{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
            submit.commandBufferCount = 1;
            submit.pCommandBuffers = &command;
            require(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE) == VK_SUCCESS && vkQueueWaitIdle(queue) == VK_SUCCESS, "ground height submit");
            float heights[64]{};
            require(readback.read(0, heights, sizeof(heights), error), error);
            vkFreeCommandBuffers(device, pool, 1, &command);
            for (unsigned y = 0; y < 8; ++y)
                for (unsigned x = 0; x < 8; ++x)
                    if (test < 3 && y < 4 && x < 4)
                        require(heights[y * 8 + x] == (test == 0 ? 1.f : test == 1 ? 0.f : 2.f), "GPU terrain surface selection");
                    else
                        require(heights[y * 8 + x] < -1e9f, "GPU terrain hole/outside/empty clearing");
        }
        std::cout << "GPU detail heightmap surfaces, binary cell lookup, scrolling and holes passed\n";
    }
    for (unsigned step = 0; step < 9; ++step)
    {
        auto params = base;
        params.previous_valid = step > 0;
        if (step >= 1 && step <= 4)
            params.entity_count = 0;
        if (step >= 2 && step <= 4)
            params.delta = 0;
        if (step == 3)
        {
            params.origin[0] = 1.f;
            params.shift[0] = 1;
        }
        if (step == 4)
        {
            params.origin[0] = 1000.f;
            params.previous_valid = 0;
        }
        if (step >= 5 && step <= 6)
        {
            params.previous_valid = 0;
            entity.position[1] = 5.f;
        }
        if (step == 6)
        {
            entity.position[1] = 0.f;
            entity.position[0] = std::numeric_limits<float>::quiet_NaN();
        }
        if (step >= 7)
        {
            params.previous_valid = 0;
            params.entity_count = 64;
            std::array<DetailInteractionEntity, 64> many{};
            for (auto& other : many)
                other = {
                    { 100.f, 0.f, 100.f },
                    1.f, {   0.f, 0.f,   0.f },
                    1.f
                };
            const DetailInteractionEntity contact{
                { 3.5f, 0.f, 3.5f },
                2.f, {  2.f, 0.f,  0.f },
                1.f
            };
            if (step == 7)
            {
                many[0] = contact;
                many[32] = contact;
                many[32].velocity[0] = -2.f;
            }
            else
                many[63] = contact;
            require(entity_buffer.write(0, many.data(), sizeof(many), error), error);
        }
        else
            require(entity_buffer.write(0, &entity, sizeof(entity), error), error);
        VkCommandBufferAllocateInfo allocate{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
        allocate.commandPool = pool;
        allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocate.commandBufferCount = 1;
        VkCommandBuffer command{};
        require(vkAllocateCommandBuffers(device, &allocate, &command) == VK_SUCCESS, "interaction command allocation");
        VkCommandBufferBeginInfo begin{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        require(vkBeginCommandBuffer(command, &begin) == VK_SUCCESS, "interaction command begin");
        if (step == 0)
            for (auto target : targets)
            {
                require(states.transition(command, target, ImageUse::TransferDestination, { vkCmdPipelineBarrier }, error), error);
                VkClearColorValue zero{};
                vkCmdClearColorImage(command, target, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1, &color);
            }
        const unsigned source = step % 2, destination = source ^ 1u;
        require(states.transition(command, targets[source], ImageUse::StorageRead, { vkCmdPipelineBarrier }, error) &&
                states.transition(command, targets[destination], ImageUse::StorageWrite, { vkCmdPipelineBarrier }, error) &&
                states.transition(command, targets[2], ImageUse::ComputeSampled, { vkCmdPipelineBarrier }, error),
            error);
        require(interaction.record(command, 0, entity_buffer, views.views[source], views.views[2], views.sampler, views.views[destination], params, error),
            error);
        require(states.transition(command, targets[destination], ImageUse::TransferSource, { vkCmdPipelineBarrier }, error), error);
        VkBufferMemoryBarrier copy{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER };
        copy.srcAccessMask = VK_ACCESS_HOST_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        copy.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        copy.srcQueueFamilyIndex = copy.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        copy.buffer = readback.handle();
        copy.size = VK_WHOLE_SIZE;
        vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 1, &copy, 0,
            nullptr);
        VkBufferImageCopy region{
            0, 0, 0, { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
               { 0, 0, 0 },
               { 8, 8, 1 }
        };
        vkCmdCopyImageToBuffer(command, targets[destination], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readback.handle(), 1, &region);
        copy.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        copy.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 0, nullptr, 1, &copy, 0, nullptr);
        require(vkEndCommandBuffer(command) == VK_SUCCESS, "interaction command end");
        VkSubmitInfo submit{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &command;
        require(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE) == VK_SUCCESS && vkQueueWaitIdle(queue) == VK_SUCCESS, "interaction submit");
        require(readback.read(0, output.data(), sizeof(output), error), error);
        vkFreeCommandBuffers(device, pool, 1, &command);
        if (step == 0)
            require(std::abs(half(output[center]) - base.contact_rate) < .001f &&
                    half(output[center + 1]) == 0.f &&
                    std::abs(half(output[center + 2]) - 12.f) < .001f &&
                    output[0] == 0,
                "interaction contact and velocity limit");
        if (step == 1)
            require(std::abs(half(output[center]) - (base.spring[0] * half(previous[center]) + base.spring[1] * half(previous[center + 2]))) < .003f &&
                    std::abs(half(output[center + 2]) - (base.spring[2] * half(previous[center]) + base.spring[3] * half(previous[center + 2]))) < .01f,
                "interaction analytic spring recovery");
        if (step == 2)
            require(output == previous, "interaction pause must preserve position and velocity");
        if (step == 3)
        {
            for (size_t channel = 0; channel < 4; ++channel)
                require(output[(3 * 8 + 2) * 4 + channel] == previous[center + channel], "interaction window scroll");
            for (size_t row = 0; row < 8; ++row)
                for (size_t channel = 0; channel < 4; ++channel)
                    require(output[(row * 8 + 7) * 4 + channel] == 0, "interaction exposed strip must clear");
        }
        if (step >= 4 && step <= 6)
            for (uint16_t value : output)
                require((value & 0x7fffu) == 0, "interaction teleport, height and invalid entity rejection");
        if (step >= 7)
            require(std::abs(half(output[center]) - base.contact_rate) < .001f &&
                    half(output[center + 1]) == 0.f &&
                    std::abs(half(output[center + 2]) - 12.f) < .001f,
                "tile contact selection or deterministic tie ordering failed");
        previous = output;
    }
    {
        // A contact straddling the boundary between two 8x8 workgroups must
        // influence both tiles. The heightmap covers 16 m at 2 m/texel.
        VkImage big[2]{};
        VkImageView big_views[2]{};
        ImageStateTracker big_states;
        for (unsigned i = 0; i < 2; ++i)
        {
            VkImageCreateInfo info{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
            info.imageType = VK_IMAGE_TYPE_2D;
            info.format = VK_FORMAT_R16G16B16A16_SFLOAT;
            info.extent = { 16, 16, 1 };
            info.mipLevels = info.arrayLayers = 1;
            info.samples = VK_SAMPLE_COUNT_1_BIT;
            info.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
            require(images.acquire(info, big[i], error), error);
            VkImageViewCreateInfo view{ VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
            view.image = big[i];
            view.viewType = VK_IMAGE_VIEW_TYPE_2D;
            view.format = info.format;
            view.subresourceRange = color;
            require(vkCreateImageView(device, &view, nullptr, &big_views[i]) == VK_SUCCESS && big_states.register_image(big[i], color, ImageUse::Undefined, error),
                error);
        }
        BufferResource big_readback;
        require(big_readback.initialize(device, 16 * 16 * 8, VK_BUFFER_USAGE_TRANSFER_DST_BIT, host, memory, buffers, error), error);
        DetailInteractionEntity boundary{
            { 8.f, 0.f, 3.5f },
            1.f, { 0.f, 0.f,  0.f },
            1.f
        };
        require(entity_buffer.write(0, &boundary, sizeof(boundary), error), error);
        DetailInteractionParameters params{};
        const float center16[]{ 8.f, 8.f };
        require(detail_interaction_parameters(params, center16, origin, false, .04f, 1.f, .5f, 1, origin, 2.f, 16, 1.f), "boundary interaction parameters");
        VkCommandBufferAllocateInfo allocation{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
        allocation.commandPool = pool;
        allocation.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocation.commandBufferCount = 1;
        VkCommandBuffer command{};
        require(vkAllocateCommandBuffers(device, &allocation, &command) == VK_SUCCESS, "boundary command allocation");
        VkCommandBufferBeginInfo begin{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        require(vkBeginCommandBuffer(command, &begin) == VK_SUCCESS &&
                big_states.transition(command, big[0], ImageUse::StorageRead, { vkCmdPipelineBarrier }, error) &&
                big_states.transition(command, big[1], ImageUse::StorageWrite, { vkCmdPipelineBarrier }, error) &&
                interaction.record(command, 0, entity_buffer, big_views[0], views.views[2], views.sampler, big_views[1], params, error) &&
                big_states.transition(command, big[1], ImageUse::TransferSource, { vkCmdPipelineBarrier }, error),
            error);
        VkBufferImageCopy copy{
            0, 0, 0, { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
               { 0, 0, 0 },
               { 16, 16, 1 }
        };
        vkCmdCopyImageToBuffer(command, big[1], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, big_readback.handle(), 1, &copy);
        VkMemoryBarrier host_barrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
        host_barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        host_barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &host_barrier, 0, nullptr, 0, nullptr);
        require(vkEndCommandBuffer(command) == VK_SUCCESS, "boundary command end");
        VkSubmitInfo submit{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &command;
        require(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE) == VK_SUCCESS && vkQueueWaitIdle(queue) == VK_SUCCESS, "boundary command submit");
        std::array<uint16_t, 16 * 16 * 4> result{};
        require(big_readback.read(0, result.data(), sizeof(result), error), error);
        const float expected = base.contact_rate * std::pow(.5f, .75f);
        require(std::abs(half(result[(3 * 16 + 7) * 4]) + expected) < .001f &&
                std::abs(half(result[(3 * 16 + 8) * 4]) - expected) < .001f &&
                half(result[(3 * 16 + 6) * 4]) == 0.f &&
                half(result[(3 * 16 + 9) * 4]) == 0.f,
            "tile boundary contact was lost or leaked");
        vkFreeCommandBuffers(device, pool, 1, &command);
        for (unsigned i = 0; i < 2; ++i)
        {
            vkDestroyImageView(device, big_views[i], nullptr);
            require(images.release(big[i]), "release boundary image");
        }
    }
    {
        FrameDispatch image_dispatch{};
        image_dispatch.get_format_properties = vkGetPhysicalDeviceFormatProperties;
        image_dispatch.create_image_view = vkCreateImageView;
        image_dispatch.destroy_image_view = vkDestroyImageView;
        image_dispatch.cmd_pipeline_barrier = vkCmdPipelineBarrier;
        DetailInteractionField field;
        require(field.initialize(physical, device, vkGetDeviceProcAddr, limits, memory, buffers, image_dispatch, images, 2, VK_NULL_HANDLE, error, 8, 1.f, 1.f),
            error);
        DetailBendPass bend;
        require(bend.initialize(device, vkGetDeviceProcAddr, limits, 2, VK_NULL_HANDLE, error, buffers.nvrhi_device), error);
        BufferResource bend_instances, indirect_instances, indirect_args;
        require(bend_instances.initialize(device, 2 * sizeof(DetailInstance), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, host,
                    memory, buffers, error) &&
                indirect_instances.initialize(device, 2 * sizeof(DetailInstance), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, host,
                    memory, buffers, error) &&
                indirect_args.initialize(device, sizeof(VkDrawIndexedIndirectCommand), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
                    host, memory, buffers, error),
            error);
        DetailGenerateSlot ground_slot{};
        ground_slot.bounds[2] = -1.f;
        ground_slot.bounds[3] = 2.f;
        ground_slot.data[3] = 2;
        const DetailGroundTriangle ground_triangles[]{
            { { 0, 0, 0, 0 }, { 0, 0, 2, 0 }, { 2, 0, 0, 0 } },
            { { 2, 0, 0, 0 }, { 0, 0, 2, 0 }, { 2, 0, 2, 0 } }
        };
        BufferResource cells, triangles;
        require(cells.initialize(device, sizeof(ground_slot), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host, memory, buffers, error) &&
                triangles.initialize(device, sizeof(ground_triangles), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host, memory, buffers, error) &&
                cells.write(0, &ground_slot, sizeof(ground_slot), error) &&
                triangles.write(0, ground_triangles, sizeof(ground_triangles), error),
            error);
        DetailInteractionField::Ground ground{ &cells, &triangles, 1, 4, 4, 0, 0, 1 };
        xr_vector<DetailInteractionEntity> contacts{
            { { .5f, 0.f, .5f }, 1.f, { 1.f, 0.f, 0.f }, 1.f }
        };
        float field_camera[]{ 4.f, 4.f };
        float last_bend = 0.f;
        uint32_t field_slot = 0;
        const auto record = [&](bool discard, bool empty_ground, bool contact)
        {
            VkCommandBufferAllocateInfo allocate{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
            allocate.commandPool = pool;
            allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            allocate.commandBufferCount = 1;
            VkCommandBuffer command{};
            require(vkAllocateCommandBuffers(device, &allocate, &command) == VK_SUCCESS, "field command allocation");
            VkCommandBufferBeginInfo begin{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
            require(vkBeginCommandBuffer(command, &begin) == VK_SUCCESS, "field command begin");
            FrameRecordingContext frame{};
            frame.command_buffer = command;
            frame.frame_index = field_slot;
            field_slot ^= 1u;
            frame.command_queue_flags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
            DetailInteractionField::Output output{};
            const DetailInteractionField::Ground no_ground{};
            const xr_vector<DetailInteractionEntity> no_contacts;
            require(field.record(frame, empty_ground ? no_ground : ground, contact ? contacts : no_contacts, field_camera, .04f, 1.f, .5f, output, error), error);
            if (discard)
            {
                field.discard();
                require(vkEndCommandBuffer(command) == VK_SUCCESS, "discarded field end");
                vkFreeCommandBuffers(device, pool, 1, &command);
                return 0.f;
            }
            const DetailInstance blades[]{ detail_instance(contacts[0].position[0], 0.f, .5f, 0.f, 1.f), detail_instance(7.5f, 0.f, 7.5f, 0.f, 1.f) };
            DetailInstance indirect_blades[]{ blades[0], blades[1] };
            indirect_blades[1].interaction[0] = 9.f;
            const VkDrawIndexedIndirectCommand draw_args{ 3, 1, 0, 0, 0 };
            require(bend_instances.write(0, blades, sizeof(blades), error) &&
                    indirect_instances.write(0, indirect_blades, sizeof(indirect_blades), error) &&
                    indirect_args.write(0, &draw_args, sizeof(draw_args), error),
                error);
            bend.begin(command);
            require(bend.record(command, 0, bend_instances, nullptr, 2, output, error) &&
                    bend.record(command, 1, indirect_instances, &indirect_args, 2, output, error),
                error);
            bend.end(command);
            VkMemoryBarrier bend_host{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
            bend_host.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            bend_host.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
            vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &bend_host, 0, nullptr, 0, nullptr);
            VkImageMemoryBarrier image_barrier{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER };
            image_barrier.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
            image_barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            image_barrier.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            image_barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            image_barrier.srcQueueFamilyIndex = image_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            image_barrier.image = output.image;
            image_barrier.subresourceRange = color;
            vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &image_barrier);
            VkBufferMemoryBarrier buffer_barrier{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER };
            buffer_barrier.srcAccessMask = VK_ACCESS_HOST_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
            buffer_barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            buffer_barrier.srcQueueFamilyIndex = buffer_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            buffer_barrier.buffer = readback.handle();
            buffer_barrier.size = VK_WHOLE_SIZE;
            vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 1,
                &buffer_barrier, 0, nullptr);
            VkBufferImageCopy copy{
                0, 0, 0, { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
                   { 0, 0, 0 },
                   { 8, 8, 1 }
            };
            vkCmdCopyImageToBuffer(command, output.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readback.handle(), 1, &copy);
            image_barrier.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            image_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            image_barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            image_barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &image_barrier);
            buffer_barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            buffer_barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
            vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 0, nullptr, 1, &buffer_barrier, 0, nullptr);
            require(vkEndCommandBuffer(command) == VK_SUCCESS, "field end");
            VkSubmitInfo submit{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
            submit.commandBufferCount = 1;
            submit.pCommandBuffers = &command;
            require(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE) == VK_SUCCESS, "field submit");
            field.commit();
            require(vkQueueWaitIdle(queue) == VK_SUCCESS, "field completion");
            std::array<uint16_t, 8 * 8 * 4> value{};
            require(readback.read(0, value.data(), sizeof(value), error), error);
            DetailInstance sampled[2]{};
            require(bend_instances.read(0, sampled, sizeof(sampled), error), error);
            require(std::abs(sampled[0].interaction[0] - half(value[0])) < .001f && sampled[1].interaction[0] == 0.f && sampled[1].interaction[1] == 0.f,
                "detail instance field sampling");
            if (!output.previous_valid)
                require(sampled[0].previous_interaction[0] == sampled[0].interaction[0], "invalid history must not create a false detail velocity");
            else
                require(std::abs(sampled[0].previous_interaction[0] - last_bend) < .001f, "previous detail displacement did not follow submitted field history");
            last_bend = sampled[0].interaction[0];
            require(indirect_instances.read(0, indirect_blades, sizeof(indirect_blades), error) &&
                    indirect_blades[0].interaction[0] == sampled[0].interaction[0] &&
                    indirect_blades[1].interaction[0] == 9.f,
                "indirect detail count was ignored while sampling the field");
            vkFreeCommandBuffers(device, pool, 1, &command);
            return half(value[0]);
        };
        record(true, false, true); // A discarded recording cannot advance image layouts/history.
        const float initial = record(false, false, true);
        require(initial > .1f, "terrain and contact field were not composed");
        auto raised = std::array<DetailGroundTriangle, 2>{ ground_triangles[0], ground_triangles[1] };
        for (auto& triangle : raised)
            triangle.a[1] = triangle.b[1] = triangle.c[1] = 4.f;
        require(triangles.write(0, raised.data(), sizeof(raised), error), error);
        field.reset_history();
        require(record(false, false, true) > .1f, "unchanged terrain revision did not reuse its heightmap");
        ++ground.revision;
        record(true, false, true); // A discarded rebuild cannot publish its terrain revision.
        field.reset_history();
        require(record(false, false, true) == 0.f, "changed terrain revision or discarded rebuild was lost");
        require(triangles.write(0, ground_triangles, sizeof(ground_triangles), error), error);
        ++ground.revision;
        field.reset_history();
        require(record(false, false, true) > .1f, "terrain did not recover after a second revision");
        require(triangles.write(0, raised.data(), sizeof(raised), error), error);
        field_camera[0] = 5.f;
        contacts[0].position[0] = 1.5f;
        field.reset_history();
        require(record(false, false, true) == 0.f, "moving the terrain window did not rebuild the heightmap");
        require(triangles.write(0, ground_triangles, sizeof(ground_triangles), error), error);
        ++ground.revision;
        field_camera[0] = 4.f;
        contacts[0].position[0] = .5f;
        field.reset_history();
        require(record(false, false, true) > .1f, "terrain did not recover after moving the window");
        const float recovering = record(false, true, false);
        require(recovering > 0.f, "spring history was not carried across submissions");
        field.reset_history();
        require(record(false, true, true) == 0.f, "empty terrain or reset history produced contact");
        std::cout << "GPU detail field terrain, history, empty ground and discarded recording passed\n";
    }
    std::cout << "GPU detail interaction contact, spring recovery, pause, scrolling and history reset passed\n";
}

xr_vector<uint8_t> exercise_deferred_startup(VkQueue queue, VkCommandPool pool, const VkPhysicalDeviceMemoryProperties& memory, const BufferResourceDispatch& vk,
    VkDevice device, const VkPhysicalDeviceLimits& limits, const xr_string& shader_directory, float shadow_coverage, nvrhi::IDevice* rhi = nullptr)
{
    if (limits.maxPushConstantsSize < 256)
        return {};
    xr_vector<uint8_t> readback;
    xr_string error;
    ScenePassDispatch dispatch;
    require(load_scene_pass_dispatch(device, vkGetDeviceProcAddr, dispatch, error), error);
    dispatch.scene_device = rhi;
    dispatch.scene_color = VK_FORMAT_R8G8B8A8_UNORM;
    dispatch.scene_depth = dispatch.shadow_depth = VK_FORMAT_D32_SFLOAT;
    std::array<VkAttachmentDescription, 4> attachments{};
    for (size_t i = 0; i < attachments.size(); ++i)
    {
        attachments[i].format = i == 3 ? VK_FORMAT_D32_SFLOAT : VK_FORMAT_R8G8B8A8_UNORM;
        attachments[i].samples = VK_SAMPLE_COUNT_1_BIT;
        attachments[i].loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        attachments[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        attachments[i].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        attachments[i].finalLayout = i == 3 ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    }
    const VkAttachmentReference colors[]{
        { 0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL },
        { 1, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL },
        { 2, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL }
    };
    VkAttachmentReference depth{ 3, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL };
    VkSubpassDescription subpass{};
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.colorAttachmentCount = 3;
    subpass.pColorAttachments = colors;
    subpass.pDepthStencilAttachment = &depth;
    VkRenderPassCreateInfo info{ VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO };
    info.attachmentCount = 4;
    info.pAttachments = attachments.data();
    info.subpassCount = 1;
    info.pSubpasses = &subpass;
    VkRenderPass geometry{}, forward{};
    require(vkCreateRenderPass(device, &info, nullptr, &geometry) == VK_SUCCESS, "startup G-buffer pass");
    attachments[1] = attachments[3];
    attachments[0].loadOp = attachments[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    depth.attachment = 1;
    subpass.colorAttachmentCount = 1;
    info.attachmentCount = 2;
    require(vkCreateRenderPass(device, &info, nullptr, &forward) == VK_SUCCESS, "startup forward pass");
    {
        std::array<ShaderModule, 7> shaders;
        const ShaderModuleDispatch modules{ vkCreateShaderModule, vkDestroyShaderModule };
        const auto load = [&](size_t index, const auto& words)
        {
            return shaders[index].initialize(device, modules, words, sizeof(words), error);
        };
        require(load(0, deferred_shaders::GBufferVertex) &&
                load(1, deferred_shaders::GBufferFragment) &&
                load(2, deferred_shaders::GBufferAlphaTestFragment) &&
                load(3, game_shaders::TransparentFragment) &&
                load(4, deferred_shaders::LightVertex) &&
                load(5, deferred_shaders::LightFragment) &&
                load(6, weather_shaders::Fragment),
            error);
        FrameDispatch fd{};
        fd.allocate_memory = vkAllocateMemory;
        fd.bind_image_memory = vkBindImageMemory;
        fd.cmd_begin_render_pass = vkCmdBeginRenderPass;
        fd.cmd_end_render_pass = vkCmdEndRenderPass;
        fd.create_framebuffer = vkCreateFramebuffer;
        fd.create_image = vkCreateImage;
        fd.create_image_view = vkCreateImageView;
        fd.create_render_pass = vkCreateRenderPass;
        fd.destroy_framebuffer = vkDestroyFramebuffer;
        fd.destroy_image = vkDestroyImage;
        fd.destroy_image_view = vkDestroyImageView;
        fd.destroy_render_pass = vkDestroyRenderPass;
        fd.free_memory = vkFreeMemory;
        fd.get_image_memory_requirements = vkGetImageMemoryRequirements;

        SunShadowTargets caster;
        require(caster.initialize(device, VK_FORMAT_D32_SFLOAT, 1, memory, fd, vk, vkCreateSampler, vkDestroySampler, error, nullptr, 8), error);
        std::array<ShaderModule, 5> depth_modules;
        const auto depth_shader = [&](size_t i, const auto& words)
        {
            require(depth_modules[i].initialize(device, modules, words, sizeof(words), error), error);
        };
        depth_shader(0, shadow_shaders::Vertex);
        depth_shader(1, shadow_shaders::Opaque);
        depth_shader(2, shadow_shaders::Cutout);
        depth_shader(3, shadow_shaders::DetailVertex);
        depth_shader(4, shadow_shaders::DetailCutout);
        DeferredPass pass;
        require(pass.initialize(device, geometry, forward, shaders[0].handle(), shaders[1].handle(), shaders[2].handle(), shaders[3].handle(), shaders[4].handle(),
                    shaders[5].handle(), shaders[6].handle(), dispatch, error, caster.render_pass(), depth_modules[0].handle(), depth_modules[1].handle(),
                    depth_modules[2].handle(), {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, depth_modules[3].handle(), depth_modules[4].handle()),
            error);
        const auto load_game_shader = [&](ShaderModule& shader, const char* name)
        {
            std::ifstream file((shader_directory + "/" + name).c_str(), std::ios::binary | std::ios::ate);
            require(bool(file), xr_string("missing game shader: ") + name);
            const auto bytes = file.tellg();
            require(bytes > 0 && bytes % 4 == 0, xr_string("invalid SPIR-V size: ") + name);
            xr_vector<uint32_t> words(static_cast<size_t>(bytes) / 4);
            file.seekg(0);
            file.read(reinterpret_cast<char*>(words.data()), bytes);
            require(bool(file) && shader.initialize(device, modules, words.data(), static_cast<size_t>(bytes), error), error);
        };
        {
            GpuParticleDrawBindings particles;
            require(particles.initialize(device, vkGetDeviceProcAddr, limits, 2, error, rhi), error);
            require(pass.prepare_particle_gbuffer(), "particle material layout");
            ShaderModule vs, depth_ps, direct_ps;
            load_game_shader(vs, "vk/gpu_particle_draw.vs.spv");
            load_game_shader(depth_ps, "vk/gpu_particle_world_deferred_depth.ps.spv");
            load_game_shader(direct_ps, "vk/gpu_particle_world_deferred_direct.ps.spv");
            GpuParticleDrawPass prepass, color;
            require(prepass.initialize(device, vkGetDeviceProcAddr, limits, caster.render_pass(), pass.particle_gbuffer_layout(), particles.layout(),
                        vs.handle(), depth_ps.handle(), dispatch, 0, false, true, error, {}, VK_SAMPLE_COUNT_1_BIT, false, false, particles.ownedLayout(),
                        ParticleTarget::Depth),
                error);
            require(color.initialize(device, vkGetDeviceProcAddr, limits, forward, pass.particle_gbuffer_layout(), particles.layout(), vs.handle(),
                        direct_ps.handle(), dispatch, 0, false, true, error, pass.forward_environment_layout(), VK_SAMPLE_COUNT_1_BIT, false, false,
                        particles.ownedLayout(), ParticleTarget::Direct),
                error);
        }
        std::array<ShaderModule, 3> detail_shaders;
        const char* names[]{ "vk/level_detail_instanced.vs.spv", "vk/level_vegetation_blended.ps.spv", "vk/level_vegetation_detail_blended.ps.spv" };
        for (size_t i = 0; i < detail_shaders.size(); ++i)
            load_game_shader(detail_shaders[i], names[i]);
        for (size_t i = 1; i < detail_shaders.size(); ++i)
            require(pass.create_game_pipeline("vk\\level_detail_instanced.vs",
                        i == 1 ? "vk\\level_vegetation_blended.ps" : "vk\\level_vegetation_detail_blended.ps", detail_shaders[0].handle(),
                        detail_shaders[i].handle(), SurfaceMode::Transparent, false, error),
                error);

        ShaderModule rigid, skin, fragment;
        load_game_shader(rigid, "vk/hud_shadow.vs.spv");
        load_game_shader(skin, "vk/hud_shadow_skin.vs.spv");
        load_game_shader(fragment, "vk/hud_shadow.ps.spv");
        require(pass.prepare_hud_shadow(caster.render_pass(), caster.sampler(), { caster.view(0) }, rigid.handle(), skin.handle(), fragment.handle(), error),
            error);

        FrameImagePool images;
        require(images.initialize(device, memory,
                    { vkCreateImage, vkDestroyImage, vkGetImageMemoryRequirements, vkAllocateMemory, vkFreeMemory, vkBindImageMemory }),
            "HUD image pool");
        VkImage targets[2]{};
        VkImageView views[2]{};
        for (unsigned i = 0; i < 2; ++i)
        {
            VkImageCreateInfo image{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
            image.imageType = VK_IMAGE_TYPE_2D;
            image.format = attachments[i].format;
            image.extent = { 8, 8, 1 };
            image.mipLevels = image.arrayLayers = 1;
            image.samples = VK_SAMPLE_COUNT_1_BIT;
            image.usage = i ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
            require(images.acquire(image, targets[i], error), error);
            VkImageViewCreateInfo view{ VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
            view.image = targets[i];
            view.viewType = VK_IMAGE_VIEW_TYPE_2D;
            view.format = image.format;
            view.subresourceRange = { VkImageAspectFlags(i ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT), 0, 1, 0, 1 };
            require(vkCreateImageView(device, &view, nullptr, &views[i]) == VK_SUCCESS, "HUD attachment");
        }
        VkFramebufferCreateInfo fi{ VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO };
        fi.renderPass = forward;
        fi.attachmentCount = 2;
        fi.pAttachments = views;
        fi.width = fi.height = 8;
        fi.layers = 1;
        VkFramebuffer fb{};
        require(vkCreateFramebuffer(device, &fi, nullptr, &fb) == VK_SUCCESS, "HUD framebuffer");
        constexpr auto host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        BufferResource vb, ib, result;
        LevelVertex vertices[3]{};
        for (int i = 0; i < 3; ++i)
        {
            vertices[i].position[0] = i == 1 ? 3.f : -1.f;
            vertices[i].position[1] = i == 2 ? 3.f : -1.f;
            vertices[i].position[2] = .5f;
            vertices[i].uv[0] = i == 2 ? 2.f : 0.f;
            vertices[i].uv[1] = .5f;
        }
        const uint32_t indices[]{ 0, 1, 2 };
        uint8_t pixels[8][8][4]{};
        require(vb.initialize(device, sizeof(vertices), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, host, memory, vk, error) &&
                vb.write(0, vertices, sizeof(vertices), error) &&
                ib.initialize(device, sizeof(indices), VK_BUFFER_USAGE_INDEX_BUFFER_BIT, host, memory, vk, error) &&
                ib.write(0, indices, sizeof(indices), error) &&
                result.initialize(device, sizeof(pixels), VK_BUFFER_USAGE_TRANSFER_DST_BIT, host, memory, vk, error),
            error);
        VkCommandBufferAllocateInfo alloc{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
        alloc.commandPool = pool;
        alloc.commandBufferCount = 1;
        VkCommandBuffer cb{};
        VkCommandBufferBeginInfo begin{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        require(vkAllocateCommandBuffers(device, &alloc, &cb) == VK_SUCCESS && vkBeginCommandBuffer(cb, &begin) == VK_SUCCESS, "HUD command buffer");
        FrameRecordingContext frame{
            cb, forward, fb, { 8, 8 },
               0, 0
        },
            shadow{};
        // A two-texel leaf mask must only cast on one half of the receiver.
        const uint32_t mask[]{ 0x00ffffffu, 0xffffffffu };
        const auto instance = detail_instance(0, 0, -.25f, 0, 1, shadow_coverage);
        BufferResource upload, instances;
        require(upload.initialize(device, sizeof(mask), VK_BUFFER_USAGE_TRANSFER_SRC_BIT, host, memory, vk, error) &&
                upload.write(0, mask, sizeof(mask), error) &&
                instances.initialize(device, sizeof(instance), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, host, memory, vk, error) &&
                instances.write(0, &instance, sizeof(instance), error),
            error);
        VkImageCreateInfo leaf{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
        leaf.imageType = VK_IMAGE_TYPE_2D;
        leaf.format = VK_FORMAT_R8G8B8A8_UNORM;
        leaf.extent = { 2, 1, 1 };
        leaf.mipLevels = leaf.arrayLayers = 1;
        leaf.samples = VK_SAMPLE_COUNT_1_BIT;
        leaf.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        VkImage texture{};
        require(images.acquire(leaf, texture, error), error);
        VkImageViewCreateInfo vi{ VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
        vi.image = texture;
        vi.format = leaf.format;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        VkImageView leaf_view{};
        require(vkCreateImageView(device, &vi, nullptr, &leaf_view) == VK_SUCCESS, "leaf view");
        VkImageMemoryBarrier transition{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER };
        transition.srcQueueFamilyIndex = transition.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        transition.image = texture;
        transition.subresourceRange = vi.subresourceRange;
        transition.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        transition.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &transition);
        VkBufferImageCopy region{};
        region.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
        region.imageExtent = leaf.extent;
        vkCmdCopyBufferToImage(cb, upload.handle(), texture, transition.newLayout, 1, &region);
        transition.oldLayout = transition.newLayout;
        transition.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        transition.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        transition.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &transition);
        VkDescriptorSet material{};
        require(pass.material(leaf_view, caster.sampler(), material, error), error);
        const float identity[]{ 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1 };
        require(caster.begin(frame, caster.region(0, std::nullopt), shadow, error), error);
        require(pass.record_sun_shadow(shadow, vb.handle(), ib.handle(), 3, identity, material, true, 0, .5f, 0, {}, false, nullptr, {}, 0, 0, 0,
                    instances.handle()),
            "detail cutout draw");
        caster.end(shadow, true);

        VkClearValue values[2]{};
        values[0].color = {
            { 1, 1, 1, 1 }
        };
        values[1].depthStencil.depth = .5f;
        VkRenderPassBeginInfo render{ VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO };
        render.renderPass = forward;
        render.framebuffer = fb;
        render.renderArea.extent = { 8, 8 };
        render.clearValueCount = 2;
        render.pClearValues = values;
        vkCmdBeginRenderPass(cb, &render, VK_SUBPASS_CONTENTS_INLINE);
        // An unrelated foreground surface occludes the right half of the receiver.
        VkClearAttachment clear{};
        clear.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
        clear.clearValue.depthStencil.depth = .125f;
        VkClearRect rect{
            { { 4, 0 }, { 4, 8 } },
            0, 1
        };
        vkCmdClearAttachments(cb, 1, &clear, 1, &rect);
        pass.set_hud_receiver(identity);
        pass.shade_hud_receiver(frame, vb.handle(), ib.handle(), 3, 0, identity, VK_NULL_HANDLE);
        pass.set_hud_receiver(nullptr);
        vkCmdEndRenderPass(cb);
        VkImageMemoryBarrier barrier{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER };
        barrier.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        barrier.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.image = targets[0];
        barrier.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &barrier);
        VkBufferImageCopy copy{};
        copy.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
        copy.imageExtent = { 8, 8, 1 };
        vkCmdCopyImageToBuffer(cb, targets[0], barrier.newLayout, result.handle(), 1, &copy);
        VkSubmitInfo submit{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &cb;
        require(vkEndCommandBuffer(cb) == VK_SUCCESS && vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE) == VK_SUCCESS && vkQueueWaitIdle(queue) == VK_SUCCESS,
            "HUD submit");
        require(result.read(0, pixels, sizeof(pixels), error), error);
        vkFreeCommandBuffers(device, pool, 1, &cb);
        vkDestroyFramebuffer(device, fb, nullptr);
        for (auto view : views)
            vkDestroyImageView(device, view, nullptr);
        vkDestroyImageView(device, leaf_view, nullptr);
        pass.release_hud_shadow();
        const auto* base = &pixels[0][0][0];
        readback.assign(base, base + sizeof(pixels));
        const int intensity = pixels[1][2][0];
        const bool expected = shadow_coverage == 1.f ? intensity >= 139 && intensity <= 141 :
            shadow_coverage == 0.f                   ? intensity == 255 :
                                                       intensity >= 190 && intensity <= 205;
        require(expected && pixels[1][2][3] == 255 && pixels[1][6][0] == 255 && pixels[6][2][0] == 255, "HUD shadow receiver visibility");
        std::cout << "HUD shadow receiver depth and alpha passed with instanced detail cutout\n";
    }
    vkDestroyRenderPass(device, forward, nullptr);
    vkDestroyRenderPass(device, geometry, nullptr);
    std::cout << "Deferred startup and instanced transparent detail pipelines passed\n";
    return readback;
}

int main(int argc, char** argv)
{
    if (argc < 2)
    {
        std::cerr << "shader directory is required\n";
        return 1;
    }
    const xr_string shader_directory = argv[1];
    const char* collision_shader = nullptr;
    int requested_device = -1;
    for (int argument = 2; argument < argc; ++argument)
    {
        if (xr_string(argv[argument]) == "--device-index")
        {
            if (++argument >= argc)
            {
                std::cerr << "--device-index requires an adapter index\n";
                return 1;
            }
            try
            {
                size_t parsed = 0;
                requested_device = std::stoi(argv[argument], &parsed);
                if (parsed != xr_string(argv[argument]).size() || requested_device < 0)
                    throw std::invalid_argument("invalid adapter index");
            }
            catch (const std::exception&)
            {
                std::cerr << "invalid --device-index value\n";
                return 1;
            }
        }
        else if (!collision_shader)
            collision_shader = argv[argument];
        else
        {
            std::cerr << "unexpected argument: " << argv[argument] << '\n';
            return 1;
        }
    }
    Core.Initialize("vulkan_particle_frame_gpu_test", nullptr, false);

    struct CoreGuard
    {
        ~CoreGuard()
        {
            Core._destroy();
        }
    } core_guard;

    try
    {
        Fixture f;
        uint32_t loader_version = VK_API_VERSION_1_1;
        vkEnumerateInstanceVersion(&loader_version);
        VkApplicationInfo app{ VK_STRUCTURE_TYPE_APPLICATION_INFO };
        app.apiVersion = std::min(loader_version, uint32_t(VK_API_VERSION_1_2));
        VkInstanceCreateInfo instance_info{ VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
        instance_info.pApplicationInfo = &app;
        require(vkCreateInstance(&instance_info, nullptr, &f.instance) == VK_SUCCESS, "instance");
        uint32_t count = 0;
        vkEnumeratePhysicalDevices(f.instance, &count, nullptr);
        require(count != 0, "no Vulkan devices");
        xr_vector<VkPhysicalDevice> devices(count);
        vkEnumeratePhysicalDevices(f.instance, &count, devices.data());
        require(requested_device < 0 || static_cast<uint32_t>(requested_device) < count, "selected Vulkan physical device index is out of range");
        VkPhysicalDevice physical{};
        uint32_t family = UINT32_MAX;
        VkPhysicalDeviceProperties props{};
        for (size_t device_index = 0; device_index < devices.size(); ++device_index)
        {
            if (requested_device >= 0 && device_index != static_cast<size_t>(requested_device))
                continue;
            const auto candidate = devices[device_index];
            VkPhysicalDeviceProperties p{};
            vkGetPhysicalDeviceProperties(candidate, &p);
            if (p.limits.maxPerStageDescriptorStorageBuffers < 13 || p.limits.maxDescriptorSetStorageBuffers < 13)
                continue;
            uint32_t n = 0;
            vkGetPhysicalDeviceQueueFamilyProperties(candidate, &n, nullptr);
            xr_vector<VkQueueFamilyProperties> queues(n);
            vkGetPhysicalDeviceQueueFamilyProperties(candidate, &n, queues.data());
            for (uint32_t i = 0; i < n; ++i)
                if (queues[i].queueCount && (queues[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) && (queues[i].queueFlags & VK_QUEUE_COMPUTE_BIT))
                {
                    physical = candidate;
                    family = i;
                    props = p;
                    break;
                }
            if (physical)
                break;
        }
        if (!physical)
        {
            std::cout << "no suitable GPU particle device\n";
            return 77;
        }
        std::cout << "GPU particle device: " << props.deviceName << '\n';
        const float priority = 1.f;
        VkDeviceQueueCreateInfo q{ VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO };
        q.queueFamilyIndex = family;
        q.queueCount = 1;
        q.pQueuePriorities = &priority;
        VkDeviceCreateInfo di{ VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO };
        di.queueCreateInfoCount = 1;
        di.pQueueCreateInfos = &q;
        VkPhysicalDeviceDescriptorIndexingFeatures indexing{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES };
        VkPhysicalDeviceTimelineSemaphoreFeatures timeline{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES };
        VkPhysicalDeviceBufferDeviceAddressFeatures address{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES };
        VkPhysicalDeviceSynchronization2Features sync2{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES };
        bool bindless = false;
        bool timeline_available = false;
        bool address_available = false;
        bool sync2_available = false;
        uint32_t extension_count = 0;
        vkEnumerateDeviceExtensionProperties(physical, nullptr, &extension_count, nullptr);
        xr_vector<VkExtensionProperties> extensions(extension_count);
        vkEnumerateDeviceExtensionProperties(physical, nullptr, &extension_count, extensions.data());
        const bool sync2_extension = std::any_of(extensions.begin(), extensions.end(),
            [](const auto& extension)
            {
                return std::strcmp(extension.extensionName, VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME) == 0;
            });
        if (app.apiVersion >= VK_API_VERSION_1_2 && props.apiVersion >= VK_API_VERSION_1_2)
        {
            VkPhysicalDeviceFeatures2 features{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 };
            features.pNext = &timeline;
            timeline.pNext = &address;
            address.pNext = sync2_extension ? static_cast<void*>(&sync2) : static_cast<void*>(&indexing);
            sync2.pNext = &indexing;
            vkGetPhysicalDeviceFeatures2(physical, &features);
            timeline_available = timeline.timelineSemaphore;
            address_available = address.bufferDeviceAddress;
            sync2_available = sync2_extension && sync2.synchronization2;
            bindless = indexing.runtimeDescriptorArray &&
                indexing.shaderSampledImageArrayNonUniformIndexing &&
                indexing.descriptorBindingSampledImageUpdateAfterBind &&
                indexing.descriptorBindingPartiallyBound;
            sync2.pNext = bindless ? &indexing : nullptr;
            address.pNext = sync2_available ? static_cast<void*>(&sync2) : bindless ? static_cast<void*>(&indexing) : nullptr;
            timeline.pNext = address_available ? static_cast<void*>(&address) :
                sync2_available                ? static_cast<void*>(&sync2) :
                bindless                       ? static_cast<void*>(&indexing) :
                                                 nullptr;
            di.pNext = timeline_available ? static_cast<void*>(&timeline) :
                address_available         ? static_cast<void*>(&address) :
                sync2_available           ? static_cast<void*>(&sync2) :
                bindless                  ? static_cast<void*>(&indexing) :
                                            nullptr;
        }
        const char* device_extensions[]{ VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME };
        if (std::getenv("XRAY_TEST_NVRHI") && (!timeline_available || !sync2_available))
            return 77;
        if (sync2_available)
        {
            di.enabledExtensionCount = 1;
            di.ppEnabledExtensionNames = device_extensions;
        }
        require(vkCreateDevice(physical, &di, nullptr, &f.device) == VK_SUCCESS, "device");
        VkQueue queue{};
        vkGetDeviceQueue(f.device, family, 0, &queue);
        VkCommandPoolCreateInfo pi{ VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
        pi.queueFamilyIndex = family;
        require(vkCreateCommandPool(f.device, &pi, nullptr, &f.pool) == VK_SUCCESS, "pool");
        VkPhysicalDeviceMemoryProperties memory{};
        vkGetPhysicalDeviceMemoryProperties(physical, &memory);
        BufferResourceDispatch vk{ vkCreateBuffer, vkDestroyBuffer, vkGetBufferMemoryRequirements, vkAllocateMemory, vkFreeMemory, vkBindBufferMemory,
            vkMapMemory, vkUnmapMemory };
        xr_vector<xr_vector<uint8_t>> referenceShadows;
        for (float coverage : { 1.f, .5f, 0.f })
            referenceShadows.push_back(exercise_deferred_startup(queue, f.pool, memory, vk, f.device, props.limits, shader_directory, coverage));
        exercise_detail_interaction(physical, f.device, queue, f.pool, props.limits, memory, vk);
        if (collision_shader)
            exercise_collision_shader(physical, f.device, queue, f.pool, props.limits, memory, vk, collision_shader);
        xr_string error;
        {
            ParticleForwardUpload upload;
            ParticleForwardUpload::MotionSlice a, b, c;
            upload.begin();
            require(!upload.append_motion(f.device, memory, vk, 0, a, error) && !a.indices && !upload.append_motion(f.device, memory, vk, UINT32_MAX, a, error),
                "invalid particle count");
            auto* first = upload.append_motion(f.device, memory, vk, 2, a, error);
            require(first && a.base == 0 && a.history && a.history_data, "first motion slice");
            first[0].position[0] = 17.f;
            const auto* second = upload.append_motion(f.device, memory, vk, 3, b, error);
            require(second == first + 8 &&
                    b.base == 8 &&
                    a.vertices == b.vertices &&
                    a.history == b.history &&
                    static_cast<unsigned char*>(b.history_data) == static_cast<unsigned char*>(a.history_data) + 8 * sizeof(ParticleHistoryVertex),
                "motion and color strides diverged");
            require(upload.append_motion(f.device, memory, vk, 4096, c, error) &&
                    c.vertices != a.vertices &&
                    c.history != a.history &&
                    !c.base &&
                    first[0].position[0] == 17.f &&
                    upload.pages_used() == 2 &&
                    upload.motion_count() == 3,
                "motion page rollover");
            require(upload.finish_upload(f.device, memory, vk, error) && a.indices == b.indices && b.indices == c.indices && a.indices->handle(),
                "shared motion indices");
            uint32_t last[6]{};
            require(a.indices->read(4095 * sizeof(last), last, sizeof(last), error) && last[0] == 16380 && last[5] == 16383, "motion index range");
            upload.begin();
            require(!upload.pages_used() &&
                    !upload.motion_count() &&
                    upload.append_motion(f.device, memory, vk, 1, c, error) == first &&
                    !c.base &&
                    c.history == a.history &&
                    c.history_data == a.history_data,
                "motion slot reuse");
            std::cout << "Shared particle color and motion pages passed\n";
        }
        GpuParticleCompute compute;
        const auto source = [&](const xr_string& name, xr_vector<uint8_t>& bytes, xr_string& why)
        {
            std::ifstream file((shader_directory + "/" + name).c_str(), std::ios::binary | std::ios::ate);
            const auto size = file.tellg();
            if (!file || size <= 0)
            {
                why = "shader file unavailable: " + name;
                return false;
            }
            bytes.resize(size_t(size));
            file.seekg(0);
            file.read(reinterpret_cast<char*>(bytes.data()), size);
            if (!file)
            {
                why = "shader read failed: " + name;
                return false;
            }
            return true;
        };
        exercise_smoke_shader(f.device, queue, f.pool, props.limits, memory, vk, source);
        exercise_native_grass(f.device, queue, f.pool, props.limits, memory, vk, source);
        exercise_visibility_raster(f.device, queue, f.pool, props.limits, memory, vk, source, bindless);
        if (bindless)
        {
            for (auto variant : { VisibilityTerrain::Variant::FlatBase, VisibilityTerrain::Variant::Legacy, VisibilityTerrain::Variant::Full })
                for (bool steep : { false, true })
                    exercise_visibility_raster(f.device, queue, f.pool, props.limits, memory, vk, source, true, steep, -1.f, false, true, UINT32_MAX, false,
                        false, false, false, variant);
            exercise_visibility_raster(f.device, queue, f.pool, props.limits, memory, vk, source, true, true);
            exercise_visibility_raster(f.device, queue, f.pool, props.limits, memory, vk, source, true, false, 0.75f);
            exercise_visibility_raster(f.device, queue, f.pool, props.limits, memory, vk, source, true, false, 0.5f);
            exercise_visibility_raster(f.device, queue, f.pool, props.limits, memory, vk, source, true, false, 0.5f, true, false);
            exercise_visibility_raster(f.device, queue, f.pool, props.limits, memory, vk, source, true, false, 0.5f, true, true);
            exercise_visibility_raster(f.device, queue, f.pool, props.limits, memory, vk, source, true, true, 0.5f, true, true);
            for (uint32_t detail_mode = 0; detail_mode < 3; ++detail_mode)
                exercise_visibility_raster(f.device, queue, f.pool, props.limits, memory, vk, source, true, false, -1.f, false, true, detail_mode);
            exercise_visibility_raster(f.device, queue, f.pool, props.limits, memory, vk, source, true, false, -1.f, false, true, 0, true);
            exercise_visibility_raster(f.device, queue, f.pool, props.limits, memory, vk, source, true, false, 0.5f, true, false, UINT32_MAX, false, true);
            exercise_visibility_raster(f.device, queue, f.pool, props.limits, memory, vk, source, true, false, 0.5f, true, false, UINT32_MAX, false, false, true);
            exercise_visibility_raster(f.device, queue, f.pool, props.limits, memory, vk, source, true, false, -1.f, false, true, UINT32_MAX, false, false,
                false, true);
        }
        std::cout << "Visibility material resolve " << (bindless ? "passed" : "skipped (no descriptor indexing)") << '\n';
        require(compute.initialize_from_source(f.device, vkGetDeviceProcAddr, props.limits, 3, VK_NULL_HANDLE, source, error), error);
        GpuParticleBuffers buffers;
        GpuParticleBuffers::Capacity capacity{ 8, 5, 2, 2, 1, 1, 2, 514, 48 };
        require(buffers.initialize(f.device, props.limits, memory, vk, capacity, error), error);
        GpuParticleUniforms uniforms;
        require(uniforms.initialize(f.device, props.limits, memory, vk, 8, error), error);
        GpuParticleUpload upload;
        require(upload.initialize(f.device, vkGetDeviceProcAddr, 16384, memory, vk, error), error);
        GpuParticleFrame frame;
        require(frame.initialize(f.device, vkGetDeviceProcAddr, error), error);
        GpuParticleReadback readback;
        require(readback.initialize(f.device, vkGetDeviceProcAddr, 2, memory, vk, error), error);
        BufferResource draw;
        require(draw.initialize(f.device, 112 * 16, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, memory, vk, error),
            error);
        ParticleEffectDef definition;
        definition.name = "gpu_test";
        definition.max_particles = 2;
        definition.actions = { 0, 0, 0, 0 };
        GpuParticlePrograms programs;
        uint32_t program_id{};
        require(programs.intern(definition, program_id, error), error);
        fg::GpuPapiProgram program = programs.programs()[program_id];
        GpuParticleCommands commands(2);
        GpuParticleCommands::Batch batch;
        require(commands.begin_generation(0, error) && commands.enqueue(0, fg::GpuPapiCommand{}, error) && commands.snapshot(batch, error), error);
        const xr_vector<uint32_t> visible_roots{ 0 };
        GpuParticleCollisionInput collision;
        VkCommandBufferAllocateInfo ai{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
        ai.commandPool = f.pool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
        VkCommandBuffer cb{};
        require(vkAllocateCommandBuffers(f.device, &ai, &cb) == VK_SUCCESS, "command buffer");
        VkCommandBufferBeginInfo begin{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        require(vkBeginCommandBuffer(cb, &begin) == VK_SUCCESS, "begin");
        GpuParticleFrameInputResult inputs;
        auto invalid_batch = batch;
        invalid_batch.ranges[0][1] = 2;
        require(!upload_gpu_particle_frame(cb, buffers, upload, programs, invalid_batch, visible_roots, &collision, true, true,
                    VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT, inputs, error),
            "invalid command range accepted");
        require(!upload_gpu_particle_frame(cb, buffers, upload, programs, batch, { 0, 0 }, &collision, true, true, VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT,
                    inputs, error),
            "duplicate visible root accepted");
        const uint32_t tail_child = capacity.roots * 2;
        invalid_batch = batch;
        invalid_batch.commands[0].emitter = tail_child;
        require(!upload_gpu_particle_frame(cb, buffers, upload, programs, invalid_batch, visible_roots, &collision, true, true,
                    VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT, inputs, error),
            "command accepted for a child slot beyond the root range");
        require(!upload_gpu_particle_frame(cb, buffers, upload, programs, batch, { tail_child }, &collision, true, true,
                    VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT, inputs, error),
            "child slot beyond the root range accepted as a visible root");
        require(upload_gpu_particle_frame(cb, buffers, upload, programs, batch, visible_roots, &collision, true, true,
                    VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT, inputs, error, VK_NULL_HANDLE, 0, FrameSubmissionGraph::Queue::Compute,
                    FrameSubmissionGraph::Queue::Copy, true),
            error);
        fg::GpuPapiConstants constants{};
        constants.particleCapacity = 8;
        constants.emitterCapacity = capacity.emitters;
        constants.rootCapacity = capacity.roots;
        constants.actionStateCapacity = capacity.action_states;
        constants.commandCount = inputs.command_count;
        constants.programCount = inputs.program_count;
        const float planes[24]{};
        require(frame.record(cb, compute, buffers, uniforms, 0, constants, inputs.pending_roots, inputs.visible_roots, planes, true, error,
                    VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT, false, nullptr, FrameSubmissionGraph::INVALID_PASS, FrameSubmissionGraph::INVALID_PASS, 0,
                    VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, FrameSubmissionGraph::Queue::Compute, VK_QUEUE_GRAPHICS_BIT, {},
                    {}, &upload, &inputs.uploads, false),
            error);
        require(readback.record(cb, buffers, VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT, error, FrameSubmissionGraph::Queue::Compute), error);
        VkBufferCopy copy{ 0, 0, 28 * 16 };
        vkCmdCopyBuffer(cb, buffers.get(GpuParticleBuffers::DrawArguments).handle(), draw.handle(), 1, &copy);
        VkMemoryBarrier barrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
        require(vkEndCommandBuffer(cb) == VK_SUCCESS, "end");
        VkSubmitInfo submit{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &cb;
        require(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE) == VK_SUCCESS && vkQueueWaitIdle(queue) == VK_SUCCESS, "submit");
        uint32_t draw_words[112 * 4]{};
        GpuParticleReadback::Result result;
        require(readback.read(result, error) && draw.read(0, draw_words, 28 * 16, error), error);
        require(result.statuses[0].generation == 1 && result.statuses[0].serial == 1 && result.errors == 0, "simulation status");
        require(commands.acknowledge(result.statuses, error) && commands.snapshot(batch, error) && batch.commands.empty(), error);
        for (size_t i = 0; i < 28; ++i)
            require(draw_words[i * 4] == 6 && draw_words[i * 4 + 1] == 0, "draw arguments");
        if (timeline_available && sync2_available)
        {
            // Exercise the real NVRHI clear on the same software Vulkan device,
            // then consume its result through the existing native graph path.
            nvrhi::vulkan::DeviceDesc description{};
            description.instance = f.instance;
            description.physicalDevice = physical;
            description.device = f.device;
            description.graphicsQueue = queue;
            description.graphicsQueueIndex = static_cast<int>(family);
            description.bufferDeviceAddressSupported = address_available;
            auto device = create_nvrhi_vulkan_device(description, vkGetInstanceProcAddr);
            require(bool(device), "NVRHI particle test device");
            {
                // A surviving nonzero slot owns its pool even after the
                // original slot vector and layout references are released.
                const VkDescriptorSetLayoutBinding bindings[] = {
                    {  3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
                    { 13,         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr }
                };
                VkDescriptorSetLayoutCreateInfo info{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
                info.bindingCount = 2;
                info.pBindings = bindings;
                FrameBindings frames;
                require(frames.initialize(nullptr, f.device, vkGetDeviceProcAddr, info, 3, 16) &&
                        frames.size() == 3 &&
                        frames.nativeLayout() &&
                        !frames.ownedLayout() &&
                        frames[1] &&
                        frames[1] != frames[2] &&
                        !frames.binding(1).owner,
                    "native frame descriptor slots");
                require(frames.initialize(device.Get(), f.device, vkGetDeviceProcAddr, info, 3, 16) &&
                        frames.size() == 3 &&
                        !frames.nativeLayout() &&
                        frames.ownedLayout() &&
                        frames.binding(2).owner &&
                        frames.binding(2).owner->getLayout() == frames.ownedLayout() &&
                        frames.binding(2).owner->getNativeObject(nvrhi::ObjectTypes::VK_DescriptorSet).integer == uint64_t(frames[2]),
                    "owned frame descriptor slots");
                require(!frames.initialize(device.Get(), f.device, vkGetDeviceProcAddr, info, 0, 16) &&
                        !frames.size() &&
                        !frames.nativeLayout() &&
                        !frames.ownedLayout(),
                    "failed frame slot rebuild");
                xr_vector<VkDescriptorSet> slots(3);
                xr_vector<nvrhi::BindingSetHandle> handles;
                auto layout = rhi_commands::createFrameBindings(*device, info, 16, slots, handles);
                require(layout &&
                        handles.size() == slots.size() &&
                        slots[0] != slots[2] &&
                        handles[0]->getNativeObject(nvrhi::ObjectTypes::VK_DescriptorPool).integer &&
                        handles[2]->getLayout() == layout.Get() &&
                        handles[2]->getDesc()->trackLiveness &&
                        layout->getDesc()->bindings.size() == 3,
                    "NVRHI shared compute binding layout");
                const VkDescriptorSetLayoutBinding graphics[] = {
                    {  3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr },
                    { 13,         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,   VK_SHADER_STAGE_VERTEX_BIT, nullptr }
                };
                info.pBindings = graphics;
                require(frames.initialize(device.Get(), f.device, vkGetDeviceProcAddr, info, 3, 0) &&
                        frames.binding(1).owner &&
                        frames.binding(1).owner->getLayout() == frames.ownedLayout() &&
                        frames.ownedLayout()->getDesc()->visibility == (nvrhi::ShaderType::Vertex | nvrhi::ShaderType::Pixel),
                    "mixed-stage graphics slot ownership");
                auto retained = handles[2];
                handles.clear();
                layout = nullptr;
                VkDescriptorBufferInfo buffer{ buffers.get(GpuParticleBuffers::DrawArguments).handle(), 0, 16 };
                VkWriteDescriptorSet write{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
                write.dstSet = slots[2];
                write.dstBinding = 13;
                write.descriptorCount = 1;
                write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                write.pBufferInfo = &buffer;
                vkUpdateDescriptorSets(f.device, 1, &write, 0, nullptr);
            }
            auto nvrhi_dispatch = vk;
            nvrhi_dispatch.nvrhi_device = device.Get();
            nvrhi_dispatch.buffer_device_address_enabled = address_available;
            nvrhi_dispatch.graphics_queue_family = nvrhi_dispatch.compute_queue_family = nvrhi_dispatch.transfer_queue_family = family;
            nvrhi_dispatch.nvrhi_synchronization2_enabled = true;
            exercise_queue_uploads(f.device, queue, f.pool, memory, nvrhi_dispatch);
            if (collision_shader)
                exercise_collision_shader(physical, f.device, queue, f.pool, props.limits, memory, nvrhi_dispatch, collision_shader);
            exercise_detail_interaction(physical, f.device, queue, f.pool, props.limits, memory, nvrhi_dispatch);
            exercise_owned_grass(f.device, props.limits, memory, vk, device.Get());
            exercise_smoke_shader(f.device, queue, f.pool, props.limits, memory, nvrhi_dispatch, source);
            exercise_visibility_raster(f.device, queue, f.pool, props.limits, memory, nvrhi_dispatch, source, bindless);
            exercise_visibility_raster(f.device, queue, f.pool, props.limits, memory, nvrhi_dispatch, source, bindless, false, -1.f, false, true, UINT32_MAX,
                false, false, false, false, VisibilityTerrain::Variant::Unsupported, true);
            if (bindless)
                exercise_visibility_raster(f.device, queue, f.pool, props.limits, memory, nvrhi_dispatch, source, true, false, .5f);
            std::cout << "NVRHI visibility raster passed, bindless=" << bindless << '\n';
            uint32_t family_count{};
            vkGetPhysicalDeviceQueueFamilyProperties(physical, &family_count, nullptr);
            xr_vector<VkQueueFamilyProperties> families(family_count);
            vkGetPhysicalDeviceQueueFamilyProperties(physical, &family_count, families.data());
            for (uint32_t i = 0; i < family_count; ++i)
                if (i != family && families[i].queueCount && (families[i].queueFlags & VK_QUEUE_TRANSFER_BIT))
                {
                    nvrhi_dispatch.transfer_queue_family = i;
                    break;
                }
            const auto test_storage = [&](uint32_t transfer_family)
            {
                nvrhi_dispatch.transfer_queue_family = transfer_family;
                const bool concurrent = transfer_family != family;
                GpuParticleBuffers nvrhi_buffers;
                require(nvrhi_buffers.initialize(f.device, props.limits, memory, nvrhi_dispatch, capacity, error), error);
                require(nvrhi_buffers.supports_nvrhi(), "incomplete NVRHI particle buffer set");
                require(nvrhi_buffers.get(GpuParticleBuffers::Status).sharing_mode() == (concurrent ? VK_SHARING_MODE_CONCURRENT : VK_SHARING_MODE_EXCLUSIVE),
                    "particle sharing mode");
                std::cout << "NVRHI particle storage " << (concurrent ? "concurrent" : "exclusive") << '\n';
                GpuParticleCompute nvrhi_compute;
                require(nvrhi_compute.initialize_from_source(f.device, vkGetDeviceProcAddr, props.limits, 3, VK_NULL_HANDLE, source, error, device.Get()) &&
                        nvrhi_compute.uses_nvrhi(),
                    "NVRHI particle compute pipeline");
                GpuParticleReadback nvrhi_readback;
                require(nvrhi_readback.initialize(f.device, vkGetDeviceProcAddr, 2, memory, vk, error), error);
                GpuParticleUpload nvrhi_upload;
                require(nvrhi_upload.initialize(f.device, vkGetDeviceProcAddr, upload.capacity(), memory, nvrhi_dispatch, error) &&
                        nvrhi_upload.nvrhi_staging_buffer(),
                    "NVRHI particle staging wrapper");
                fg::GpuPapiProgram uploaded_program{};
                uploaded_program.maxParticles = 0x12345678u;
                const xr_vector<GpuParticleUpload::Update> nvrhi_updates{
                    { &nvrhi_buffers.get(GpuParticleBuffers::Programs), 0, &uploaded_program, sizeof(uploaded_program) }
                };
                require(nvrhi_upload.prepare(nvrhi_updates, error), error);
                BufferResource program_copy;
                require(program_copy.initialize(f.device, sizeof(uploaded_program), VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, memory, vk, error),
                    error);
                BufferResource emitter_copy;
                require(emitter_copy.initialize(f.device, sizeof(fg::GpuPapiEmitter), VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, memory, vk, error),
                    error);
                auto list = device->createCommandList();
                require(bool(list), "NVRHI particle test command list");
                list->open();
                auto native = static_cast<VkCommandBuffer>(list->getNativeObject(nvrhi::ObjectTypes::VK_CommandBuffer).pointer);
                require(native != VK_NULL_HANDLE, "NVRHI particle native command buffer");
                vkCmdFillBuffer(native, nvrhi_buffers.get(GpuParticleBuffers::Status).handle(), 0, nvrhi_buffers.get(GpuParticleBuffers::Status).size(),
                    0xffffffffu);
                vkCmdFillBuffer(native, nvrhi_buffers.get(GpuParticleBuffers::Emitters).handle(), 0, nvrhi_buffers.get(GpuParticleBuffers::Emitters).size(),
                    0xffffffffu);
                uint32_t resolved = 0;
                const auto resolve = [&](VkCommandBuffer candidate) -> nvrhi::ICommandList*
                {
                    if (candidate != native)
                        return nullptr;
                    ++resolved;
                    return list.Get();
                };
                uniforms.reset();
                auto nvrhi_constants = constants;
                nvrhi_constants.commandCount = 0;
                require(frame.record(native, nvrhi_compute, nvrhi_buffers, uniforms, 0, nvrhi_constants, 0, 0, planes, true, error,
                            VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT, false, nullptr, FrameSubmissionGraph::INVALID_PASS, FrameSubmissionGraph::INVALID_PASS,
                            0, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, FrameSubmissionGraph::Queue::Graphics,
                            VK_QUEUE_GRAPHICS_BIT, {}, {}, &nvrhi_upload, &nvrhi_updates, false, resolve),
                    error);
                require(resolved >= 2, "NVRHI particle clear and upload were not recorded");
                require(nvrhi_readback.record(native, nvrhi_buffers, VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT, error), error);
                VkBufferMemoryBarrier program_barrier{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER };
                program_barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                program_barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                program_barrier.srcQueueFamilyIndex = program_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                program_barrier.buffer = nvrhi_buffers.get(GpuParticleBuffers::Programs).handle();
                program_barrier.offset = 0;
                program_barrier.size = sizeof(uploaded_program);
                vkCmdPipelineBarrier(native, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 1, &program_barrier, 0, nullptr);
                const VkBufferCopy program_region{ 0, 0, sizeof(uploaded_program) };
                vkCmdCopyBuffer(native, program_barrier.buffer, program_copy.handle(), 1, &program_region);
                VkBufferMemoryBarrier emitter_barrier{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER };
                emitter_barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                emitter_barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                emitter_barrier.srcQueueFamilyIndex = emitter_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                emitter_barrier.buffer = nvrhi_buffers.get(GpuParticleBuffers::Emitters).handle();
                emitter_barrier.offset = 0;
                emitter_barrier.size = sizeof(fg::GpuPapiEmitter);
                vkCmdPipelineBarrier(native, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 1, &emitter_barrier, 0,
                    nullptr);
                const VkBufferCopy emitter_region{ 0, 0, sizeof(fg::GpuPapiEmitter) };
                vkCmdCopyBuffer(native, emitter_barrier.buffer, emitter_copy.handle(), 1, &emitter_region);
                vkCmdPipelineBarrier(native, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
                list->close();
                device->executeCommandList(list);
                require(device->waitForIdle(), "NVRHI particle clear completion");
                // Mirror FrameContext after its frame fence. NVRHI refreshes
                // the completed queue IDs for volatile versions during collection.
                device->runGarbageCollection();
                require(nvrhi_readback.read(result, error) && result.errors == 0 && result.statuses[0].count == 0, "NVRHI particle clear/readback");
                fg::GpuPapiProgram copied_program{};
                require(program_copy.read(0, &copied_program, sizeof(copied_program), error) && copied_program.maxParticles == uploaded_program.maxParticles,
                    "NVRHI particle upload/readback");
                fg::GpuPapiEmitter cleared_emitter{};
                require(emitter_copy.read(0, &cleared_emitter, sizeof(cleared_emitter), error) && cleared_emitter.active == 0 && cleared_emitter.capacity == 0,
                    "NVRHI particle initialization/readback");
                // Exercise the remaining three kernels with the same inputs as
                // the Vulkan reference. No native compute pipelines exist here.
                GpuParticleCommands again(2);
                GpuParticleCommands::Batch one;
                require(again.begin_generation(0, error) && again.enqueue(0, fg::GpuPapiCommand{}, error) && again.snapshot(one, error), error);
                list->open();
                list->setEnableAutomaticBarriers(false);
                native = static_cast<VkCommandBuffer>(list->getNativeObject(nvrhi::ObjectTypes::VK_CommandBuffer).pointer);
                GpuParticleFrameInputResult next;
                require(upload_gpu_particle_frame(native, nvrhi_buffers, nvrhi_upload, programs, one, visible_roots, &collision, true, true,
                            VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT, next, error, VK_NULL_HANDLE, 0, FrameSubmissionGraph::Queue::Graphics,
                            FrameSubmissionGraph::Queue::Copy, true),
                    error);
                GpuParticleUniforms unused;
                require(frame.record(native, nvrhi_compute, nvrhi_buffers, unused, 0, constants, next.pending_roots, next.visible_roots, planes, true, error,
                            VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT, false, nullptr, FrameSubmissionGraph::INVALID_PASS, FrameSubmissionGraph::INVALID_PASS,
                            0, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, FrameSubmissionGraph::Queue::Graphics,
                            VK_QUEUE_GRAPHICS_BIT, {}, {}, &nvrhi_upload, &next.uploads, false, resolve),
                    error);
                require(nvrhi_readback.record(native, nvrhi_buffers, VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT, error), error);
                VkMemoryBarrier to_copy{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
                to_copy.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                to_copy.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                vkCmdPipelineBarrier(native, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &to_copy, 0, nullptr, 0, nullptr);
                vkCmdCopyBuffer(native, nvrhi_buffers.get(GpuParticleBuffers::DrawArguments).handle(), draw.handle(), 1, &copy);
                vkCmdPipelineBarrier(native, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
                list->close();
                device->executeCommandList(list);
                require(device->waitForIdle(), "NVRHI particle simulation completion");
                device->runGarbageCollection();
                require(nvrhi_readback.read(result, error) && result.errors == 0 && result.statuses[0].generation == 1 && result.statuses[0].serial == 1,
                    "NVRHI simulation status");
                uint32_t compacted[28 * 4]{};
                require(draw.read(0, compacted, sizeof(compacted), error), error);
                for (size_t i = 0; i < 28 * 4; ++i)
                    require(compacted[i] == draw_words[i], "NVRHI draw argument mismatch");
                // Reallocate the indirect buffers after the first compact dispatch.
                // A stale set would write the previous allocation instead.
                require(nvrhi_buffers.resize_draw_buckets(f.device, 112, props.limits.maxStorageBufferRange, memory, nvrhi_dispatch, error), error);
                fg::GpuPapiEmitter emitter{};
                emitter.active = emitter.count = emitter.capacity = 1;
                emitter.flags = GPU_PAPI_HUD | GPU_PAPI_LOCAL;
                emitter.pad0 = GPU_PAPI_INVALID;
                emitter.origin.set(2.f, 3.f, 4.f, 1.f);
                emitter.basisX.set(1.f, 0.f, 0.f, 0.f);
                fg::GpuPapiParticle particle{};
                particle.position.set(.5f, 0.f, 0.f);
                auto visible_program = program;
                visible_program.materialID = visible_program.blendMode = visible_program.shaderVariant = 0;
                visible_program.flags = 1;
                const uint32_t root = 0;
                const xr_vector<GpuParticleUpload::Update> live{
                    {     &nvrhi_buffers.get(GpuParticleBuffers::Programs), 0, &visible_program, sizeof(visible_program) },
                    {     &nvrhi_buffers.get(GpuParticleBuffers::Emitters), 0,         &emitter,         sizeof(emitter) },
                    {    &nvrhi_buffers.get(GpuParticleBuffers::Particles), 0,        &particle,        sizeof(particle) },
                    { &nvrhi_buffers.get(GpuParticleBuffers::VisibleRoots), 0,            &root,            sizeof(root) }
                };
                require(nvrhi_upload.prepare(live, error), error);
                BufferResource motion;
                require(motion.initialize(f.device, sizeof(particle), VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, memory, vk, error),
                    error);
                list->open();
                list->setEnableAutomaticBarriers(false);
                native = static_cast<VkCommandBuffer>(list->getNativeObject(nvrhi::ObjectTypes::VK_CommandBuffer).pointer);
                require(frame.record(native, nvrhi_compute, nvrhi_buffers, unused, 0, nvrhi_constants, 0, 1, planes, false, error,
                            VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT, false, nullptr, FrameSubmissionGraph::INVALID_PASS, FrameSubmissionGraph::INVALID_PASS,
                            0, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, FrameSubmissionGraph::Queue::Graphics,
                            VK_QUEUE_GRAPHICS_BIT, {}, {}, &nvrhi_upload, &live, false, resolve),
                    error);
                vkCmdPipelineBarrier(native, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &to_copy, 0, nullptr, 0, nullptr);
                const VkBufferCopy motion_region{ 0, 0, sizeof(particle) };
                vkCmdCopyBuffer(native, nvrhi_buffers.get(GpuParticleBuffers::Particles).handle(), motion.handle(), 1, &motion_region);
                vkCmdCopyBuffer(native, nvrhi_buffers.get(GpuParticleBuffers::DrawArguments).handle(), draw.handle(), 1, &copy);
                vkCmdPipelineBarrier(native, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
                list->close();
                device->executeCommandList(list);
                require(device->waitForIdle(), "NVRHI particle motion completion");
                require(motion.read(0, &particle, sizeof(particle), error) &&
                        particle.renderMotionValid == 1 &&
                        particle.renderPreviousWorldPosition.x == 2.5f &&
                        particle.renderPreviousWorldPosition.y == 3.f &&
                        particle.renderPreviousWorldPosition.z == 4.f,
                    "NVRHI previous particle world position");
                require(draw.read(0, compacted, sizeof(compacted), error) && compacted[6 * 4 + 1] == 1, "NVRHI live particle missing after bucket resize");
                std::cout << "NVRHI particle simulation, motion and compaction passed\n";
                list = nullptr;
                nvrhi_buffers.destroy();
                device->runGarbageCollection();
                std::cout << "NVRHI particle upload, clear, initialization and native readback passed (device address "
                          << (address_available ? "enabled" : "unavailable") << ")\n";
            };
            const auto transfer = nvrhi_dispatch.transfer_queue_family;
            test_storage(family);
            if (transfer != family)
                test_storage(transfer);
        }
        else
            std::cout << "NVRHI particle initialization skipped (timeline semaphore or synchronization2 unavailable)\n";
        {
            // Exercise more than two workgroup-width batches, both predicate
            // directions, and the swap-with-last order used by removal.
            constexpr uint32_t count = 130;
            GpuParticleBuffers age_buffers;
            GpuParticleBuffers::Capacity age_capacity{ count, 2, 1, 1, 1, 1, 1, 514, 48 };
            require(age_buffers.initialize(f.device, props.limits, memory, vk, age_capacity, error), error);
            GpuParticleUpload age_upload;
            require(age_upload.initialize(f.device, vkGetDeviceProcAddr, 65536, memory, vk, error), error);
            GpuParticleReadback age_readback;
            require(age_readback.initialize(f.device, vkGetDeviceProcAddr, 1, memory, vk, error), error);
            BufferResource particle_copy;
            require(particle_copy.initialize(f.device, count * sizeof(fg::GpuPapiParticle), VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, memory, vk, error),
                error);
            for (uint32_t scenario = 0; scenario < 10; ++scenario)
            {
                const bool sink = scenario >= 2;
                const uint32_t predicate = scenario % 2;
                const bool velocity_sink = sink && ((scenario - 2) % 4 >= 2);
                const bool translated = scenario >= 6;
                const float domain_offset = translated && !velocity_sink ? 10.f : 0.f;
                xr_vector<fg::GpuPapiParticle> particles(count);
                for (uint32_t i = 0; i < count; ++i)
                {
                    particles[i].age = float(i % 3);
                    particles[i].position.x = float(i);
                    particles[i].velocity.x = float(count - 1 - i);
                    particles[i].child = GPU_PAPI_INVALID;
                }
                auto expected = particles;
                for (size_t i = expected.size(); i > 0; --i)
                    if ((sink ? ((velocity_sink ? expected[i - 1].velocity.x : expected[i - 1].position.x) >= 30.f + domain_offset &&
                                    (velocity_sink ? expected[i - 1].velocity.x : expected[i - 1].position.x) <= 100.f + domain_offset) :
                                (expected[i - 1].age < 1.f)) == (predicate != 0))
                    {
                        expected[i - 1] = expected.back();
                        expected.pop_back();
                    }
                fg::GpuPapiEmitter root{};
                root.active = root.generation = 1;
                root.completedSerial = 1;
                root.flags = GPU_PAPI_PLAYING;
                root.capacity = root.count = count;
                if (translated)
                {
                    root.flags |= GPU_PAPI_PARENT_SET;
                    root.actionOrigin.x = 10.f;
                }
                root.childBirth = root.childPlay = root.childDead = root.pad0 = GPU_PAPI_INVALID;
                fg::GpuPapiProgram age_program{};
                age_program.maxParticles = count;
                age_program.actionCount = 1;
                fg::GpuPapiAction action{};
                action.type = sink ? (velocity_sink ? 20 : 19) : 10;
                action.p0.x = sink ? float(predicate) : 1.f;
                action.p0.y = float(predicate);
                action.domains[0].type = 4;
                action.domains[0].p1.set(30.f, -1.f, -1.f, 0.f);
                action.domains[0].p2.set(100.f, 1.f, 1.f, 0.f);
                fg::GpuPapiCommand tick{};
                tick.type = 6;
                tick.generation = 1;
                tick.serial = 2;
                tick.p0 = 33;
                const uint32_t range[]{ 0, 1 };
                const xr_vector<GpuParticleUpload::Update> updates{
                    {     &age_buffers.get(GpuParticleBuffers::Programs), 0,     &age_program,                     sizeof(age_program) },
                    {      &age_buffers.get(GpuParticleBuffers::Actions), 0,          &action,                          sizeof(action) },
                    {     &age_buffers.get(GpuParticleBuffers::Emitters), 0,            &root,                            sizeof(root) },
                    {    &age_buffers.get(GpuParticleBuffers::Particles), 0, particles.data(), particles.size() * sizeof(particles[0]) },
                    {     &age_buffers.get(GpuParticleBuffers::Commands), 0,            &tick,                            sizeof(tick) },
                    { &age_buffers.get(GpuParticleBuffers::RootCommands), 0,            range,                           sizeof(range) }
                };
                require(vkAllocateCommandBuffers(f.device, &ai, &cb) == VK_SUCCESS && vkBeginCommandBuffer(cb, &begin) == VK_SUCCESS, "particle age tick begin");
                require(age_upload.record(cb, updates, VK_QUEUE_TRANSFER_BIT, error, FrameSubmissionGraph::Queue::Copy), error);
                auto age_constants = constants;
                age_constants.particleCapacity = count;
                age_constants.emitterCapacity = 2;
                age_constants.rootCapacity = age_constants.actionStateCapacity = 1;
                uniforms.reset();
                require(frame.record(cb, compute, age_buffers, uniforms, 0, age_constants, 1, 0, planes, false, error), error);
                require(age_readback.record(cb, age_buffers, VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT, error), error);
                VkMemoryBarrier copy_barrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
                copy_barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                copy_barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &copy_barrier, 0, nullptr, 0, nullptr);
                VkBufferCopy particle_region{ 0, 0, count * sizeof(fg::GpuPapiParticle) };
                vkCmdCopyBuffer(cb, age_buffers.get(GpuParticleBuffers::Particles).handle(), particle_copy.handle(), 1, &particle_region);
                vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
                submit.pCommandBuffers = &cb;
                require(vkEndCommandBuffer(cb) == VK_SUCCESS &&
                        vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE) == VK_SUCCESS &&
                        vkQueueWaitIdle(queue) == VK_SUCCESS,
                    "particle age tick submit");
                require(age_readback.read(result, error) && particle_copy.read(0, particles.data(), particles.size() * sizeof(particles[0]), error), error);
                require(result.statuses[0].count == expected.size() && result.errors == 0, "particle removal count");
                for (size_t i = 0; i < expected.size(); ++i)
                    require(particles[i].position.x == expected[i].position.x, "particle removal order");
                vkFreeCommandBuffers(f.device, f.pool, 1, &cb);
            }
        }
        for (const uint32_t scenario : { 0u, 1u, 2u })
        {
            // Test a full parent, then a parent that can emit two particles
            // with zero free child slots and a single free slot beyond the root range.
            fg::GpuPapiEmitter full_emitters[5]{};
            auto& root = full_emitters[0];
            root.active = root.generation = 1;
            root.completedSerial = 1;
            root.flags = GPU_PAPI_PLAYING;
            root.capacity = 2;
            root.count = scenario == 0 ? 2 : 0;
            root.childBirth = 0;
            root.childPlay = root.childDead = root.pad0 = GPU_PAPI_INVALID;
            full_emitters[1].active = 1;
            full_emitters[3].active = 1;
            full_emitters[4].active = scenario == 2 ? 0 : 1;
            fg::GpuPapiProgram source_program = program;
            source_program.actionCount = 1;
            fg::GpuPapiAction source_action{};
            source_action.type = 21;
            source_action.stateIndex = GPU_PAPI_INVALID;
            source_action.p0.y = 100.f;
            fg::GpuPapiCommand tick{};
            tick.type = 6;
            tick.generation = 1;
            tick.serial = 2;
            tick.p0 = 33;
            const uint32_t tick_range[]{ 0, 1 };
            const xr_vector<GpuParticleUpload::Update> tick_updates{
                {     &buffers.get(GpuParticleBuffers::Programs), 0, &source_program, sizeof(source_program) },
                {      &buffers.get(GpuParticleBuffers::Actions), 0,  &source_action,  sizeof(source_action) },
                {     &buffers.get(GpuParticleBuffers::Emitters), 0,   full_emitters,  sizeof(full_emitters) },
                {     &buffers.get(GpuParticleBuffers::Commands), 0,           &tick,           sizeof(tick) },
                { &buffers.get(GpuParticleBuffers::RootCommands), 0,      tick_range,     sizeof(tick_range) }
            };
            require(vkAllocateCommandBuffers(f.device, &ai, &cb) == VK_SUCCESS && vkBeginCommandBuffer(cb, &begin) == VK_SUCCESS, "full emitter tick begin");
            require(upload.record(cb, tick_updates, VK_QUEUE_TRANSFER_BIT, error, FrameSubmissionGraph::Queue::Copy), error);
            uniforms.reset();
            require(frame.record(cb, compute, buffers, uniforms, 0, constants, 1, 0, planes, false, error), error);
            require(readback.record(cb, buffers, VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT, error), error);
            submit.pCommandBuffers = &cb;
            require(vkEndCommandBuffer(cb) == VK_SUCCESS && vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE) == VK_SUCCESS && vkQueueWaitIdle(queue) == VK_SUCCESS,
                "full emitter tick submit");
            require(readback.read(result, error), error);
            require(result.statuses[0].serial == 2 &&
                    !result.statuses[0].retired &&
                    result.statuses[0].playing &&
                    result.statuses[0].count == (scenario == 2 ? 4 : 2),
                "child pressure interrupted the root tick or lost an allocatable child");
            require(result.errors == (scenario == 0 ? 0u : 2u), "unexpected child allocation diagnostics");
        }
        for (bool exhausted : { true, false })
        {
            // A rejected root must publish retirement and release its command
            // queue. Once the pool has room, its next generation must allocate.
            fg::GpuPapiEmitter empty_emitters[5]{};
            uint32_t allocation_stamps[8]{};
            if (exhausted)
                std::fill(std::begin(allocation_stamps), std::end(allocation_stamps), 8u);
            else
                // A concurrent allocator owns only cell 0 so far. Its pending
                // end must not hide the free range beginning at cell 1.
                allocation_stamps[0] = 0x80000008u;
            fg::GpuPapiCommand create{};
            create.generation = exhausted ? 2 : 3;
            create.serial = 1;
            const uint32_t create_range[]{ 0, 1 };
            xr_vector<GpuParticleUpload::Update> create_updates{
                {           &buffers.get(GpuParticleBuffers::Programs), 0,          &program,           sizeof(program) },
                { &buffers.get(GpuParticleBuffers::ParticleAllocation), 0, allocation_stamps, sizeof(allocation_stamps) },
                {           &buffers.get(GpuParticleBuffers::Commands), 0,           &create,            sizeof(create) },
                {       &buffers.get(GpuParticleBuffers::RootCommands), 0,      create_range,      sizeof(create_range) }
            };
            if (exhausted)
                create_updates.push_back({ &buffers.get(GpuParticleBuffers::Emitters), 0, empty_emitters, sizeof(empty_emitters) });
            require(vkAllocateCommandBuffers(f.device, &ai, &cb) == VK_SUCCESS && vkBeginCommandBuffer(cb, &begin) == VK_SUCCESS, "root allocation begin");
            require(upload.record(cb, create_updates, VK_QUEUE_TRANSFER_BIT, error, FrameSubmissionGraph::Queue::Copy), error);
            uniforms.reset();
            require(frame.record(cb, compute, buffers, uniforms, 0, constants, 1, 0, planes, false, error), error);
            require(readback.record(cb, buffers, VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT, error), error);
            submit.pCommandBuffers = &cb;
            require(vkEndCommandBuffer(cb) == VK_SUCCESS && vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE) == VK_SUCCESS && vkQueueWaitIdle(queue) == VK_SUCCESS,
                "root allocation submit");
            require(readback.read(result, error), error);
            require(result.statuses[0].generation == create.generation &&
                    result.statuses[0].serial == 1 &&
                    result.statuses[0].retired == uint32_t(exhausted) &&
                    result.statuses[0].error == uint32_t(exhausted) &&
                    result.errors == uint32_t(exhausted),
                "root reservation failure or recovery status");
        }
        for (bool exhausted : { true, false })
        {
            // State allocation fails after claiming the entire particle pool.
            // The next generation must be able to reclaim that full range.
            fg::GpuPapiProgram state_program = program;
            state_program.maxParticles = 8;
            state_program.stateCount = 1;
            fg::GpuPapiEmitter empty_emitters[5]{};
            uint32_t particle_stamps[8]{};
            const uint32_t state_stamps[2]{ exhausted ? 2u : 0x80000002u, exhausted ? 2u : 0u };
            fg::GpuPapiCommand create{};
            create.generation = exhausted ? 4 : 5;
            create.serial = 1;
            const uint32_t range[]{ 0, 1 };
            xr_vector<GpuParticleUpload::Update> updates{
                {        &buffers.get(GpuParticleBuffers::Programs), 0, &state_program, sizeof(state_program) },
                { &buffers.get(GpuParticleBuffers::StateAllocation), 0,   state_stamps,  sizeof(state_stamps) },
                {        &buffers.get(GpuParticleBuffers::Commands), 0,        &create,        sizeof(create) },
                {    &buffers.get(GpuParticleBuffers::RootCommands), 0,          range,         sizeof(range) }
            };
            if (exhausted)
            {
                updates.push_back({ &buffers.get(GpuParticleBuffers::ParticleAllocation), 0, particle_stamps, sizeof(particle_stamps) });
                updates.push_back({ &buffers.get(GpuParticleBuffers::Emitters), 0, empty_emitters, sizeof(empty_emitters) });
            }
            require(vkAllocateCommandBuffers(f.device, &ai, &cb) == VK_SUCCESS && vkBeginCommandBuffer(cb, &begin) == VK_SUCCESS, "state allocation begin");
            require(upload.record(cb, updates, VK_QUEUE_TRANSFER_BIT, error, FrameSubmissionGraph::Queue::Copy), error);
            uniforms.reset();
            require(frame.record(cb, compute, buffers, uniforms, 0, constants, 1, 0, planes, false, error), error);
            require(readback.record(cb, buffers, VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT, error), error);
            submit.pCommandBuffers = &cb;
            require(vkEndCommandBuffer(cb) == VK_SUCCESS &&
                    vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE) == VK_SUCCESS &&
                    vkQueueWaitIdle(queue) == VK_SUCCESS &&
                    readback.read(result, error),
                "state allocation submit");
            require(result.statuses[0].generation == create.generation &&
                    result.statuses[0].serial == 1 &&
                    result.statuses[0].retired == uint32_t(exhausted) &&
                    result.statuses[0].error == uint32_t(exhausted) &&
                    result.errors == (exhausted ? 4u : 0u),
                "state reservation failure did not roll back particles or recover past a tentative claim");
            vkFreeCommandBuffers(f.device, f.pool, 1, &cb);
        }
        std::cout << "GPU particle root rejection/recovery and child pool pressure passed\n";
        uniforms.reset();
        require(buffers.resize_draw_buckets(f.device, 112, props.limits.maxStorageBufferRange, memory, vk, error), error);
        fg::GpuPapiEmitter emitters[3]{};
        emitters[0].active = 1;
        emitters[0].flags = GPU_PAPI_HUD;
        emitters[0].pad0 = 1;
        emitters[0].count = 1;
        emitters[2] = emitters[0];
        emitters[2].program = 1;
        emitters[2].particleFirst = 1;
        emitters[2].pad0 = GPU_PAPI_INVALID;
        emitters[1] = emitters[0];
        emitters[1].pad0 = GPU_PAPI_INVALID;
        emitters[1].particleFirst = 2;
        program.flags = 1;
        program.materialID = 0;
        fg::GpuPapiProgram draw_programs[]{ program, program };
        draw_programs[1].materialID = 1;
        draw_programs[1].flags |= 1u << 10;
        draw_programs[1].frameCount = 2;
        draw_programs[1].frameDimX = 2;
        draw_programs[1].frameSize.set(.5f, 1.f);
        fg::GpuPapiParticle particles[3]{};
        // This root is outside the clip volume until projected onto water.
        particles[0].position.set(-.5f, 0.f, 2.f);
        particles[0].size.set(.5f, .5f, 0.f);
        particles[0].color = 0xffff0000u;
        particles[1].position.set(.5f, 0.f, .5f);
        particles[1].size.set(.5f, .5f, 0.f);
        particles[1].color = 0xff00ff00u;
        particles[1].emitter = 2;
        particles[1].program = 1;
        particles[1].frame = 510;
        particles[2] = particles[0];
        particles[2].emitter = 1;
        particles[2].position.set(0.f, .6f, .5f);
        particles[2].color = 0xff0000ffu;
        const uint32_t two_visible_roots[]{ 0, 2 };
        const xr_vector<GpuParticleUpload::Update> compact_updates{
            {     &buffers.get(GpuParticleBuffers::Programs), 0,     draw_programs,     sizeof(draw_programs) },
            {     &buffers.get(GpuParticleBuffers::Emitters), 0,          emitters,          sizeof(emitters) },
            {    &buffers.get(GpuParticleBuffers::Particles), 0,         particles,         sizeof(particles) },
            { &buffers.get(GpuParticleBuffers::VisibleRoots), 0, two_visible_roots, sizeof(two_visible_roots) }
        };
        BufferResource index;
        require(index.initialize(f.device, 12, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                    memory, vk, error),
            error);
        require(vkAllocateCommandBuffers(f.device, &ai, &cb) == VK_SUCCESS, "second command buffer");
        require(vkBeginCommandBuffer(cb, &begin) == VK_SUCCESS &&
                upload.record(cb, compact_updates, VK_QUEUE_TRANSFER_BIT, error, FrameSubmissionGraph::Queue::Copy),
            error);
        constants.programCount = 2;
        require(frame.record(cb, compute, buffers, uniforms, 0, constants, 0, 2, planes, false, error), error);
        copy.size = 112 * 16;
        vkCmdCopyBuffer(cb, buffers.get(GpuParticleBuffers::DrawArguments).handle(), draw.handle(), 1, &copy);
        copy.size = 12;
        vkCmdCopyBuffer(cb, buffers.get(GpuParticleBuffers::Indices).handle(), index.handle(), 1, &copy);
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
        require(vkEndCommandBuffer(cb) == VK_SUCCESS, "second end");
        submit.pCommandBuffers = &cb;
        require(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE) == VK_SUCCESS && vkQueueWaitIdle(queue) == VK_SUCCESS, "second submit");
        uint32_t index_values[]{ UINT32_MAX, UINT32_MAX, UINT32_MAX };
        require(draw.read(0, draw_words, sizeof(draw_words), error) && index.read(0, index_values, sizeof(index_values), error), error);
        for (size_t i = 0; i < 112; ++i)
            require(draw_words[i * 4] == 6 && draw_words[i * 4 + 1] == (i == 6 || i == 20 || i == 90 ? 1u : 0u), "compacted draw arguments");
        require(index_values[0] == 0 && index_values[1] == 2 && index_values[2] == 1, "root and child particle indices");
        {
            // Exercise the prefix across a workgroup boundary and deliberately
            // exceed capacity, including a count that would overflow uint32.
            uint32_t counts[112 * 4]{};
            counts[0 * 4 + 1] = 2;
            counts[63 * 4 + 1] = 3;
            counts[64 * 4 + 1] = 2;
            counts[90 * 4 + 1] = UINT32_MAX;
            BufferResource offsets;
            require(offsets.initialize(f.device, 112 * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, memory, vk, error),
                error);
            uniforms.reset();
            fg::GpuPapiConstants prefix = constants;
            prefix.phase = 1;
            prefix.rootCapacity = 2;
            prefix.programCount = 2;
            VkDescriptorBufferInfo prefix_params{}, visibility_params{};
            xr_vector<VkDescriptorBufferInfo> prefix_descriptors;
            require(uniforms.append(&prefix, sizeof(prefix), prefix_params, error) &&
                    uniforms.append(planes, sizeof(planes), visibility_params, error) &&
                    buffers.descriptors(GpuParticleCompute::Pass::Compact, prefix_params, visibility_params, prefix_descriptors, error),
                error);
            require(vkAllocateCommandBuffers(f.device, &ai, &cb) == VK_SUCCESS && vkBeginCommandBuffer(cb, &begin) == VK_SUCCESS, "prefix command begin");
            const xr_vector<GpuParticleUpload::Update> count_update{
                { &buffers.get(GpuParticleBuffers::DrawArguments), 0, counts, sizeof(counts) }
            };
            require(upload.record(cb, count_update, VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT, error), error);
            VkMemoryBarrier to_compute{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
            to_compute.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            to_compute.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &to_compute, 0, nullptr, 0, nullptr);
            require(compute.record(GpuParticleCompute::Pass::Compact, cb, 0, prefix_descriptors, 1, error), error);
            VkMemoryBarrier to_copy{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
            to_copy.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            to_copy.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &to_copy, 0, nullptr, 0, nullptr);
            copy.size = sizeof(counts);
            vkCmdCopyBuffer(cb, buffers.get(GpuParticleBuffers::DrawArguments).handle(), draw.handle(), 1, &copy);
            copy.size = 112 * 4;
            vkCmdCopyBuffer(cb, buffers.get(GpuParticleBuffers::BucketOffsets).handle(), offsets.handle(), 1, &copy);
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
            require(vkEndCommandBuffer(cb) == VK_SUCCESS, "prefix command end");
            submit.pCommandBuffers = &cb;
            require(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE) == VK_SUCCESS && vkQueueWaitIdle(queue) == VK_SUCCESS, "prefix submit");
            uint32_t prefix_offsets[112]{};
            require(draw.read(0, draw_words, sizeof(draw_words), error) && offsets.read(0, prefix_offsets, sizeof(prefix_offsets), error), error);
            for (uint32_t i = 0; i < 112; ++i)
            {
                const uint32_t expected_offset = i == 0 ? 0 : i <= 63 ? 2 : i == 64 ? 5 : i <= 90 ? 7 : 8;
                const uint32_t expected_count = i == 0 ? 2 : i == 63 ? 3 : i == 64 ? 2 : i == 90 ? 1 : 0;
                require(prefix_offsets[i] == expected_offset && draw_words[i * 4] == 6 && draw_words[i * 4 + 1] == expected_count,
                    "saturated particle bucket prefix");
            }
            // Later graphics checks consume the original compacted scene.
            uniforms.reset();
            require(vkAllocateCommandBuffers(f.device, &ai, &cb) == VK_SUCCESS && vkBeginCommandBuffer(cb, &begin) == VK_SUCCESS,
                "restore compact command begin");
            require(frame.record(cb, compute, buffers, uniforms, 0, constants, 0, 2, planes, false, error), error);
            require(vkEndCommandBuffer(cb) == VK_SUCCESS, "restore compact command end");
            submit.pCommandBuffers = &cb;
            require(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE) == VK_SUCCESS && vkQueueWaitIdle(queue) == VK_SUCCESS, "restore compact submit");
        }
        FrameBufferPool buffer_pool;
        require(buffer_pool.initialize(f.device, memory, vk), "particle frame buffer pool");
        {
            constexpr auto memory_flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            BufferResource* broad{};
            BufferResource* narrow{};
            const auto broad_usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            require(buffer_pool.acquire(256, broad_usage, memory_flags, false, broad, error), error);
            require(buffer_pool.acquire(256, VK_BUFFER_USAGE_TRANSFER_DST_BIT, memory_flags, false, narrow, error), error);
            require(broad != narrow && buffer_pool.release(broad) && buffer_pool.release(narrow), "pool releases");
            BufferResource* reused{};
            require(buffer_pool.acquire(256, VK_BUFFER_USAGE_TRANSFER_DST_BIT, memory_flags, false, reused, error), error);
            require(reused == narrow, "pool prefers exact usage");
            require(buffer_pool.acquire(256, VK_BUFFER_USAGE_TRANSFER_DST_BIT, memory_flags, false, reused, error), error);
            require(reused == broad, "pool reuses available compatible usage");
            require(buffer_pool.release(narrow) && buffer_pool.release(broad), "pool releases reused buffers");
        }
        GpuParticleRuntime runtime;
        require(!runtime.initialize(f.device, vkGetDeviceProcAddr, props.limits, memory, vk, capacity, 1, 16384, VK_NULL_HANDLE, source, error, &buffer_pool),
            "runtime accepted fewer command slots than roots");
        auto runtime_capacity = capacity;
        runtime_capacity.commands = runtime_capacity.roots;
        require(runtime.initialize(f.device, vkGetDeviceProcAddr, props.limits, memory, vk, runtime_capacity, 1, 16384, VK_NULL_HANDLE, source, error,
                    &buffer_pool),
            error);
        GpuParticleEmitters emitter_manager(runtime.programs(), runtime.commands(), capacity.roots);
        GpuParticleEmitters::Handle handle{};
        require(emitter_manager.create(definition, handle, error), error);
        require(vkAllocateCommandBuffers(f.device, &ai, &cb) == VK_SUCCESS && vkBeginCommandBuffer(cb, &begin) == VK_SUCCESS, "runtime begin");
        const VkQueueFlags frame_queue_flags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
        {
            FrameImagePool image_pool;
            require(image_pool.initialize(f.device, memory,
                        { vkCreateImage, vkDestroyImage, vkGetImageMemoryRequirements, vkAllocateMemory, vkFreeMemory, vkBindImageMemory }),
                "transient image pool");
            FrameImageGraph graph;
            FrameImageGraph::BufferResource transient, written, unused;
            const FrameImageGraph::BufferDescription readback_description{ 64, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, false };
            require(graph.declare_buffer(readback_description, transient, error) && graph.declare_buffer(128, VK_BUFFER_USAGE_TRANSFER_DST_BIT, unused, error),
                error);
            VkImageCreateInfo image_info{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
            image_info.imageType = VK_IMAGE_TYPE_2D;
            image_info.format = VK_FORMAT_R8G8B8A8_UNORM;
            image_info.extent = { 4, 4, 1 };
            image_info.mipLevels = image_info.arrayLayers = 1;
            image_info.samples = VK_SAMPLE_COUNT_1_BIT;
            image_info.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            FrameImageGraph::Resource image, cleared;
            require(graph.declare_image(image_info, VK_IMAGE_ASPECT_COLOR_BIT, image, error), error);
            const VkImageSubresourceRange color_range{ VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
            auto clear = graph.add_command_pass("clear transient image",
                [&](VkCommandBuffer command)
                {
                    VkClearColorValue red{
                        { 1.f, 0.f, 0.f, 1.f }
                    };
                    vkCmdClearColorImage(command, graph.image_handle(cleared), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &red, 1, &color_range);
                });
            auto fill = graph.add_command_pass("copy transient image to buffer",
                [&](VkCommandBuffer command)
                {
                    const VkBufferImageCopy region{
                        0, 0, 0, { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
                           { 0, 0, 0 },
                           { 4, 4, 1 }
                    };
                    vkCmdCopyImageToBuffer(command, graph.image_handle(cleared), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, graph.buffer_handle(written), 1, &region);
                });
            auto host = graph.add_pass("read transient buffer", {});
            require(graph.write(clear, image, ImageUse::TransferDestination, cleared, error) &&
                    graph.read(fill, cleared, ImageUse::TransferSource, error) &&
                    graph.write_buffer(fill, transient, BufferUse::TransferDestination, written, error) &&
                    graph.read_buffer(host, written, BufferUse::HostRead, error),
                error);
            require(graph.materialize_images(image_pool, error), error);
            const VkImage materialized_image = graph.image_handle(image);
            require(graph.materialize_buffers(buffer_pool, error), error);
            const VkBuffer materialized = graph.buffer_handle(written);
            require(materialized && !graph.buffer_handle(unused), "unexpected transient buffer allocation");
            VkCommandBuffer transient_command{};
            require(vkAllocateCommandBuffers(f.device, &ai, &transient_command) == VK_SUCCESS && vkBeginCommandBuffer(transient_command, &begin) == VK_SUCCESS,
                "transient buffer begin");
            ImageStateTracker states;
            require(graph.execute(transient_command, states, { vkCmdPipelineBarrier }, error, frame_queue_flags), error);
            require(!states.has_image(graph.image_handle(image)), "transient image leaked into imported image state");
            require(vkEndCommandBuffer(transient_command) == VK_SUCCESS, "transient buffer end");
            xray::render::framegraph::ResourceRetirement retirement(2);
            graph.retire_allocations(retirement, 1u << 1);
            retirement.complete(0);
            // Buffer and image owners are retired as one fence-bound batch.
            require(retirement.size() == 1 && !graph.buffer_handle(written) && !graph.image_handle(image), "transient resource ownership handoff");
            VkImage other_image{};
            require(image_pool.acquire(image_info, other_image, error), error);
            require(other_image != materialized_image, "transient image recycled before frame completion");
            VkSubmitInfo transient_submit{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
            transient_submit.commandBufferCount = 1;
            transient_submit.pCommandBuffers = &transient_command;
            require(vkQueueSubmit(queue, 1, &transient_submit, VK_NULL_HANDLE) == VK_SUCCESS && vkQueueWaitIdle(queue) == VK_SUCCESS, "transient buffer submit");
            vkFreeCommandBuffers(f.device, f.pool, 1, &transient_command);
            retirement.complete(1);
            require(retirement.size() == 0, "transient buffer retirement");
            VkImage reused_image{};
            require(image_pool.acquire(image_info, reused_image, error), error);
            require(reused_image == materialized_image && image_pool.release(reused_image), "transient image was not recycled after frame completion");
            require(image_pool.release(other_image), "release second pooled image");
            BufferResource* physical = nullptr;
            require(buffer_pool.acquire(readback_description.size, readback_description.usage, readback_description.memory_properties,
                        readback_description.pooled_memory, physical, error),
                error);
            uint32_t result{};
            require(physical->handle() == materialized && physical->read(0, &result, sizeof(result), error) && result == 0xff0000ffu, "transient image result");
            require(buffer_pool.release(physical), "release transient readback buffer");
        }
        FrameSubmissionGraph runtime_submission_graph;
        const auto runtime_continuation = runtime_submission_graph.add_pass("runtime graphics continuation", FrameSubmissionGraph::Queue::Graphics, family);

        struct GeneratedCommandList
        {
            FrameSubmissionGraph::Pass pass{};
            FrameSubmissionGraph::Queue queue{};
            VkCommandBuffer command{};
        };

        xr_vector<GeneratedCommandList> runtime_command_lists;
        const GpuParticleFrame::RequestSubmissionCommandBuffer request_generated =
            [&](FrameSubmissionGraph::Pass pass, FrameSubmissionGraph::Queue command_queue, VkCommandBuffer& command_buffer, xr_string& request_error)
        {
            command_buffer = VK_NULL_HANDLE;
            VkCommandBuffer generated{};
            if (vkAllocateCommandBuffers(f.device, &ai, &generated) != VK_SUCCESS)
            {
                request_error = "could not allocate GPU-particle graph command buffer";
                return false;
            }
            if (vkBeginCommandBuffer(generated, &begin) != VK_SUCCESS)
            {
                request_error = "could not begin GPU-particle graph command buffer";
                return false;
            }
            runtime_command_lists.push_back({ pass, command_queue, generated });
            command_buffer = generated;
            request_error.clear();
            return true;
        };
        require(runtime.record(0, cb, visible_roots, &collision, planes, error, frame_queue_flags, false, &runtime_submission_graph,
                    FrameSubmissionGraph::INVALID_PASS, FrameSubmissionGraph::INVALID_PASS, runtime_continuation, 0, true, family, family, family,
                    FrameSubmissionGraph::Queue::Compute, frame_queue_flags, request_generated),
            error);
        for (const GeneratedCommandList& generated : runtime_command_lists)
            require(runtime_submission_graph.depends_on(runtime_continuation, generated.pass, error), error);
        require(std::any_of(runtime_command_lists.begin(), runtime_command_lists.end(),
                    [](const GeneratedCommandList& generated)
                    {
                        return generated.queue == FrameSubmissionGraph::Queue::Copy;
                    }),
            "GPU-particle runtime omitted its generated Copy upload group");
        require(std::any_of(runtime_command_lists.begin(), runtime_command_lists.end(),
                    [](const GeneratedCommandList& generated)
                    {
                        return generated.queue == FrameSubmissionGraph::Queue::Compute;
                    }),
            "GPU-particle runtime omitted its generated Compute group");
        require(!runtime.record(0, cb, visible_roots, &collision, planes, error), "busy frame slot accepted");
        uint32_t recorded_bucket = UINT32_MAX;
        require(runtime.draw_bucket(0, 0, 0, 0, 0, false, recorded_bucket) && recorded_bucket == 0 && !runtime.draw_bucket(0, 2, 0, 0, 0, false, recorded_bucket),
            "recorded root mapping");
        auto another_definition = definition;
        another_definition.name = "gpu_test_second";
        uint32_t another_program{};
        require(runtime.programs().intern(another_definition, another_program, error) &&
                another_program == 1 &&
                !runtime.draw_bucket(0, 0, 1, 0, 0, false, recorded_bucket),
            "frame program table must remain stable");
        require(runtime.programs().set_material(0, 0, 0, 0, error), error);
        require(vkEndCommandBuffer(cb) == VK_SUCCESS, "runtime end");
        xr_vector<VkCommandBuffer> runtime_submit_commands;
        xr_vector<FrameSubmissionGraph::Pass> runtime_submission_order;
        require(runtime_submission_graph.execution_order(runtime_submission_order, error), error);
        for (FrameSubmissionGraph::Pass submission : runtime_submission_order)
        {
            const auto generated = std::find_if(runtime_command_lists.begin(), runtime_command_lists.end(),
                [submission](const GeneratedCommandList& item)
                {
                    return item.pass == submission;
                });
            if (generated == runtime_command_lists.end())
                continue; // The final continuation is represented by the game renderer.
            require(vkEndCommandBuffer(generated->command) == VK_SUCCESS, "GPU-particle generated command end");
            runtime_submit_commands.push_back(generated->command);
        }
        require(runtime_submit_commands.size() == runtime_command_lists.size(), "GPU-particle generated submission order is incomplete");
        submit.commandBufferCount = 1;
        for (VkCommandBuffer generated : runtime_submit_commands)
        {
            submit.pCommandBuffers = &generated;
            require(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE) == VK_SUCCESS, "GPU-particle generated queue submit");
            require(vkQueueWaitIdle(queue) == VK_SUCCESS, "GPU-particle generated queue wait");
        }
        require(runtime.submitted(0, error) && runtime.programs().dirty(), "lost program update");
        require(vkQueueWaitIdle(queue) == VK_SUCCESS, "runtime wait");
        require(runtime.complete(0, result, error) && result.statuses[0].serial == 1 && result.errors == 0, error);
        require(!runtime.draw_bucket(0, 0, 0, 0, 0, false, recorded_bucket), "completed frame retained draw mapping");
        fg::GpuPapiStatus snapshot{};
        require(emitter_manager.apply(result.statuses, error) && emitter_manager.snapshot(handle, snapshot), error);
        require(runtime.commands().snapshot(batch, error) && batch.commands.empty(), "runtime command acknowledgement");
        require(runtime.draw_resize_needed(2), "ordered buckets must grow for another program");
        require(runtime.reserve_draw_buckets(f.device, props.limits, memory, vk, 2, error) && !runtime.draw_resize_needed(2), error);
        collision.nodes.resize(1);
        collision.nodes[0].escape = 1;
        collision.nodes[0].count = 1;
        collision.static_triangles.resize(1);
        require(runtime.collision_resize_needed(144) &&
                runtime.reserve_collision(f.device, vkGetDeviceProcAddr, props.limits, memory, vk, 144, error) &&
                !runtime.collision_resize_needed(144),
            error);
        require(emitter_manager.destroy(handle, error) && !emitter_manager.snapshot(handle, snapshot), error);
        require(vkAllocateCommandBuffers(f.device, &ai, &cb) == VK_SUCCESS && vkBeginCommandBuffer(cb, &begin) == VK_SUCCESS, "retire begin");
        require(runtime.record(0, cb, {}, &collision, planes, error) && vkEndCommandBuffer(cb) == VK_SUCCESS, error);
        submit.pCommandBuffers = &cb;
        require(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE) == VK_SUCCESS &&
                runtime.submitted(0, error) &&
                vkQueueWaitIdle(queue) == VK_SUCCESS &&
                runtime.complete(0, result, error) &&
                emitter_manager.apply(result.statuses, error),
            error);
        require(result.statuses[0].retired == 1, "emitter retirement");
        GpuParticleEmitters::Handle next_handle{};
        require(emitter_manager.create(definition, next_handle, error) && next_handle != handle && !emitter_manager.play(handle, error), "stale emitter handle");
        runtime.destroy();
        if (props.limits.maxPushConstantsSize >= 64)
        {
            VkDescriptorSetLayout material_layout{};
            VkDescriptorSetLayoutBinding material_binding{ 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr };
            VkDescriptorSetLayoutBinding material_bindings[]{ material_binding, material_binding };
            material_bindings[1].binding = 36; // material_parallax
            VkDescriptorSetLayoutCreateInfo layout_info{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
            layout_info.bindingCount = 2;
            layout_info.pBindings = material_bindings;
            require(vkCreateDescriptorSetLayout(f.device, &layout_info, nullptr, &material_layout) == VK_SUCCESS, "material layout");
            VkDescriptorSetLayout scene_layout{};
            VkDescriptorSetLayoutBinding scene_bindings[]{ material_binding, material_binding };
            scene_bindings[1].binding = 2;
            layout_info.bindingCount = 2;
            layout_info.pBindings = scene_bindings;
            require(vkCreateDescriptorSetLayout(f.device, &layout_info, nullptr, &scene_layout) == VK_SUCCESS, "scene layout");
            VkAttachmentDescription attachments[2]{};
            attachments[0].format = VK_FORMAT_R8G8B8A8_UNORM;
            attachments[1].format = VK_FORMAT_D32_SFLOAT;
            for (auto& attachment : attachments)
            {
                attachment.samples = VK_SAMPLE_COUNT_1_BIT;
                attachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
                attachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                attachment.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            }
            attachments[0].finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            attachments[1].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            VkAttachmentReference color{ 0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL }, depth{ 1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL };
            VkSubpassDescription subpass{};
            subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
            subpass.colorAttachmentCount = 1;
            subpass.pColorAttachments = &color;
            subpass.pDepthStencilAttachment = &depth;
            VkSubpassDependency readback_dependency{};
            readback_dependency.srcSubpass = 0;
            readback_dependency.dstSubpass = VK_SUBPASS_EXTERNAL;
            readback_dependency.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
            readback_dependency.dstStageMask = VK_PIPELINE_STAGE_TRANSFER_BIT;
            readback_dependency.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
            readback_dependency.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            VkRenderPassCreateInfo rp{ VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO };
            rp.attachmentCount = 2;
            rp.pAttachments = attachments;
            rp.subpassCount = 1;
            rp.pSubpasses = &subpass;
            rp.dependencyCount = 1;
            rp.pDependencies = &readback_dependency;
            VkRenderPass render_pass{};
            require(vkCreateRenderPass(f.device, &rp, nullptr, &render_pass) == VK_SUCCESS, "particle render pass");
            nvrhi::vulkan::DeviceHandle particleDevice;
            ScenePassDispatch particleApi{};
            require(load_scene_pass_dispatch(f.device, vkGetDeviceProcAddr, particleApi, error), error);
            particleApi.scene_color = attachments[0].format;
            particleApi.scene_depth = attachments[1].format;
            if (std::getenv("XRAY_TEST_NVRHI"))
            {
                nvrhi::vulkan::DeviceDesc description{};
                description.instance = f.instance;
                description.physicalDevice = physical;
                description.device = f.device;
                description.graphicsQueue = queue;
                description.graphicsQueueIndex = static_cast<int>(family);
                description.bufferDeviceAddressSupported = address_available;
                particleDevice = create_nvrhi_vulkan_device(description, vkGetInstanceProcAddr);
                require(bool(particleDevice), "NVRHI particle graphics device");
                particleApi.deferred_pipelines = rhi_commands::makeDeferredPipelines(*particleDevice);
            }
            VulkanKernelQueue particleQueue(particleDevice.Get());
            GpuParticleGraphics graphics;
            auto mobile_limits = props.limits;
            mobile_limits.maxPushConstantsSize = 128; // Vulkan's guaranteed minimum
            require(graphics.initialize(f.device, vkGetDeviceProcAddr, mobile_limits, memory, vk, material_layout,
                        // One draw per page forces descriptor growth twice before the pixel checks.
                        particleApi, 1, 1, source, error, VK_SAMPLE_COUNT_1_BIT, render_pass) &&
                    graphics.begin_frame(0, error),
                error);
            SmokeTrailCompute smoke_graph;
            SmokeTrailDrawPass smoke_draw;
            SmokeTrailDrawPass trail_draw;
            SmokeTrailNoise noise_graph;
            require(smoke_graph.initialize(f.device, vkGetDeviceProcAddr, mobile_limits, memory, vk, 1, VK_NULL_HANDLE, source, error) &&
                    smoke_draw.initialize(f.device, vkGetDeviceProcAddr, mobile_limits, memory, vk, render_pass, particleApi, 1, source, error) &&
                    trail_draw.initialize(f.device, vkGetDeviceProcAddr, mobile_limits, memory, vk, render_pass, particleApi, 1, source, error, true) &&
                    noise_graph.initialize(f.device, vkGetDeviceProcAddr, mobile_limits, memory, vk, 8, 1, VK_NULL_HANDLE, source, error),
                error);

            struct Images
            {
                VkDevice device{};
                xr_vector<VkImage> images;
                xr_vector<VkDeviceMemory> memory;
                xr_vector<VkImageView> views;
                VkSampler sampler{};
                VkDescriptorPool pool{};
                VkFramebuffer framebuffer{};

                ~Images()
                {
                    if (framebuffer)
                        vkDestroyFramebuffer(device, framebuffer, nullptr);
                    if (pool)
                        vkDestroyDescriptorPool(device, pool, nullptr);
                    if (sampler)
                        vkDestroySampler(device, sampler, nullptr);
                    for (auto view : views)
                        vkDestroyImageView(device, view, nullptr);
                    for (auto image : images)
                        vkDestroyImage(device, image, nullptr);
                    for (auto allocation : memory)
                        vkFreeMemory(device, allocation, nullptr);
                }
            } images;

            images.device = f.device;
            const auto create_image = [&](VkFormat format, uint32_t width, uint32_t height, VkImageUsageFlags usage, VkImageAspectFlags aspect)
            {
                VkImageCreateInfo ii{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
                ii.imageType = VK_IMAGE_TYPE_2D;
                ii.format = format;
                ii.extent = { width, height, 1 };
                ii.mipLevels = ii.arrayLayers = 1;
                ii.samples = VK_SAMPLE_COUNT_1_BIT;
                ii.tiling = VK_IMAGE_TILING_OPTIMAL;
                ii.usage = usage;
                VkImage image{};
                require(vkCreateImage(f.device, &ii, nullptr, &image) == VK_SUCCESS, "particle image");
                images.images.push_back(image);
                VkMemoryRequirements req{};
                vkGetImageMemoryRequirements(f.device, image, &req);
                uint32_t type = 0;
                while (type < memory.memoryTypeCount &&
                    (!(req.memoryTypeBits & (1u << type)) || !(memory.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)))
                    ++type;
                require(type < memory.memoryTypeCount, "particle image memory type");
                VkMemoryAllocateInfo mi{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
                mi.allocationSize = req.size;
                mi.memoryTypeIndex = type;
                VkDeviceMemory allocation{};
                require(vkAllocateMemory(f.device, &mi, nullptr, &allocation) == VK_SUCCESS, "particle image memory");
                images.memory.push_back(allocation);
                require(vkBindImageMemory(f.device, image, allocation, 0) == VK_SUCCESS, "particle image bind");
                VkImageViewCreateInfo vi{ VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
                vi.image = image;
                vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
                vi.format = format;
                vi.subresourceRange = { aspect, 0, 1, 0, 1 };
                VkImageView view{};
                require(vkCreateImageView(f.device, &vi, nullptr, &view) == VK_SUCCESS, "particle image view");
                images.views.push_back(view);
                return image;
            };
            VkImage color_image =
                create_image(VK_FORMAT_R8G8B8A8_UNORM, 32, 32, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
            create_image(VK_FORMAT_D32_SFLOAT, 32, 32, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_ASPECT_DEPTH_BIT);
            VkImage texture =
                create_image(VK_FORMAT_R8G8B8A8_UNORM, 2, 1, VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
            VkImage trail_texture =
                create_image(VK_FORMAT_R8G8B8A8_UNORM, 1, 1, VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
            VkFramebufferCreateInfo fi{ VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO };
            fi.renderPass = render_pass;
            fi.attachmentCount = 2;
            fi.pAttachments = images.views.data();
            fi.width = fi.height = 32;
            fi.layers = 1;
            require(vkCreateFramebuffer(f.device, &fi, nullptr, &images.framebuffer) == VK_SUCCESS, "particle framebuffer");
            VkSamplerCreateInfo si{ VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
            si.magFilter = si.minFilter = VK_FILTER_NEAREST;
            si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
            si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            require(vkCreateSampler(f.device, &si, nullptr, &images.sampler) == VK_SUCCESS, "particle sampler");
            VkDescriptorPoolSize pool_size{ VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 4 };
            VkDescriptorPoolCreateInfo dpi{ VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
            dpi.maxSets = 2;
            dpi.poolSizeCount = 1;
            dpi.pPoolSizes = &pool_size;
            require(vkCreateDescriptorPool(f.device, &dpi, nullptr, &images.pool) == VK_SUCCESS, "particle material pool");
            VkDescriptorSetAllocateInfo dai{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
            dai.descriptorPool = images.pool;
            dai.descriptorSetCount = 1;
            dai.pSetLayouts = &material_layout;
            VkDescriptorSet material{};
            require(vkAllocateDescriptorSets(f.device, &dai, &material) == VK_SUCCESS, "particle material set");
            VkDescriptorImageInfo dii{ images.sampler, images.views[2], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
            VkWriteDescriptorSet dw{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
            dw.dstSet = material;
            dw.dstBinding = 0;
            dw.descriptorCount = 1;
            dw.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            dw.pImageInfo = &dii;
            VkWriteDescriptorSet material_writes[]{ dw, dw };
            material_writes[1].dstBinding = material_bindings[1].binding;
            vkUpdateDescriptorSets(f.device, 2, material_writes, 0, nullptr);
            dai.pSetLayouts = &scene_layout;
            VkDescriptorSet scene{};
            require(vkAllocateDescriptorSets(f.device, &dai, &scene) == VK_SUCCESS, "particle scene set");
            VkWriteDescriptorSet scene_writes[]{ dw, dw };
            for (auto& write : scene_writes)
                write.dstSet = scene;
            scene_writes[1].dstBinding = 2;
            vkUpdateDescriptorSets(f.device, 2, scene_writes, 0, nullptr);
            BufferResource white, image_readback;
            require(white.initialize(f.device, 12, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                        memory, vk, error),
                error);
            const uint32_t atlas_pixels[]{ 0xffffffffu, 0xff0000ffu, 0xff004080u };
            require(white.write(0, atlas_pixels, sizeof(atlas_pixels), error), error);
            require(image_readback.initialize(f.device, 32 * 32 * 5, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, memory, vk, error),
                error);
            FrameImagePool mask_pool;
            require(mask_pool.initialize(f.device, memory,
                        { vkCreateImage, vkDestroyImage, vkGetImageMemoryRequirements, vkAllocateMemory, vkFreeMemory, vkBindImageMemory }, particleDevice.Get()),
                "particle mask pool");
            ShaderModule mask_vertex;
            xr_vector<uint8_t> vertex_code;
            require(source("vk/gpu_particle_draw.vs.spv", vertex_code, error) &&
                    mask_vertex.initialize_bytes(f.device, { vkCreateShaderModule, vkDestroyShaderModule }, vertex_code.data(), vertex_code.size(), error),
                error);
            FsrMaskPass mask;
            require(mask.initialize(f.device, vkGetDeviceProcAddr, { 32, 32 }, mask_pool, {}, VK_FORMAT_D32_SFLOAT, { images.views[1] }, material_layout, {},
                        error, graphics.particle_layout(), mask_vertex.handle(), {}, particleApi.deferred_pipelines),
                error);
            FsrMaskSources mask_sources;
            mask_sources.begin(true, true);
            GpuParticleDrawParams draw_params{};
            draw_params.camera_top[1] = 1.f;
            draw_params.camera_right[0] = 1.f;
            draw_params.camera_direction[2] = 1.f;
            draw_params.eye_position[2] = -1.f;
            draw_params.bucket = 6;
            draw_params.screen = { 1.f / 32, 1.f / 32, 0.f, 0.f };
            draw_params.water_origin = { 0.f, 0.f, .5f, 1.f };
            draw_params.water_normal = { 0.f, 0.f, 1.f, 0.f };
            float material_data[64]{};
            material_data[32] = 1.f;
            material_data[37] = 1.f;
            const float mvp[]{ 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1 };
            require(vkAllocateCommandBuffers(f.device, &ai, &cb) == VK_SUCCESS && particleQueue.begin(cb, begin) == VK_SUCCESS, "particle draw begin");
            VkImageMemoryBarrier image_barrier{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER };
            image_barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            image_barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            image_barrier.srcQueueFamilyIndex = image_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            image_barrier.image = texture;
            image_barrier.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
            image_barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &image_barrier);
            VkBufferImageCopy pixel{};
            pixel.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
            pixel.imageExtent = { 2, 1, 1 };
            vkCmdCopyBufferToImage(cb, white.handle(), texture, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &pixel);
            image_barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            image_barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            image_barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            image_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &image_barrier);
            image_barrier.image = trail_texture;
            image_barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            image_barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            image_barrier.srcAccessMask = 0;
            image_barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &image_barrier);
            pixel.bufferOffset = 8;
            pixel.imageExtent = { 1, 1, 1 };
            vkCmdCopyBufferToImage(cb, white.handle(), trail_texture, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &pixel);
            image_barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            image_barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            image_barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            image_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &image_barrier);
            require(noise_graph.record(cb, 0, .25f, 4.f, true, error), error);
            SmokeTrailEmitParams smoke_emit{};
            smoke_emit.previous_y = -.6f;
            smoke_emit.previous_z = .2f;
            smoke_emit.current_y = -.2f;
            smoke_emit.current_z = .8f;
            smoke_emit.lifetime = 2.f;
            smoke_emit.count = 2;
            smoke_emit.max_points = 256;
            SmokeTrailSimParams smoke_sim{};
            smoke_sim.dt = .1f;
            smoke_sim.heat = 1.f;
            smoke_sim.max_points = 256;
            SmokeTrailCompactParams smoke_compact{};
            smoke_compact.max_points = 256;
            smoke_compact.subdivisions = 12;
            require(smoke_graph.record(cb, 0, smoke_emit, smoke_sim, smoke_compact, true, error), error);
            VkClearValue clears[2]{};
            clears[1].depthStencil = { 1.f, 0 };
            VkRenderPassBeginInfo rb{ VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO };
            rb.renderPass = render_pass;
            rb.framebuffer = images.framebuffer;
            rb.renderArea.extent = { 32, 32 };
            rb.clearValueCount = 2;
            rb.pClearValues = clears;
            vkCmdBeginRenderPass(cb, &rb, VK_SUBPASS_CONTENTS_INLINE);
            FrameRecordingContext draw_frame{};
            draw_frame.command_buffer = cb;
            draw_frame.render_pass = render_pass;
            draw_frame.fsr_mask_sources = &mask_sources;
            draw_frame.framebuffer = images.framebuffer;
            draw_frame.extent = { 32, 32 };
            require(graphics.record(draw_frame, buffers, material, "vk/gpu_particle_distortion.ps", 1, false, false, draw_params, material_data, mvp, error),
                error);
            draw_params.bucket = 90;
            draw_params.water_origin[3] = 0.f;
            require(graphics.record(draw_frame, buffers, material, "vk/gpu_particle_world_blended.ps", 1, false, false, draw_params, material_data, mvp, error),
                error);
            mask_sources.seal();
            require(mask_sources.particles().size() == 2, "GPU particle mask source capture");
            draw_params.bucket = 20;
            require(graphics.record(draw_frame, buffers, material, "vk/gpu_particle_hud_distortion.ps", 1, false, false, draw_params, material_data, mvp, error,
                        scene_layout, scene),
                error);
            SmokeTrailDrawParams smoke_params{};
            smoke_params.texcoord_factor = 1.f;
            smoke_params.edge_policy = 1;
            smoke_params.sphere_radius = 3.f;
            smoke_params.turbulence = .00001f;
            smoke_params.frequency = 2.f;
            const float smoke_mvp[]{ 100, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1 };
            require(smoke_draw.record(draw_frame, smoke_graph, noise_graph.view(), noise_graph.sampler(), smoke_params, smoke_mvp, error), error);
            xr_vector<TrailState::Group> trail_groups(2);
            const auto make_point = [](float x, float y, float distance)
            {
                TrailControlPoint point{};
                point.position[0] = x;
                point.position[1] = y;
                point.position[2] = .5f;
                point.direction[1] = .15f;
                point.age = .5f;
                point.distance = distance;
                return point;
            };
            trail_groups[0].points = { make_point(.5f, -.6f, 0.f), make_point(.9f, -.6f, .4f) };
            trail_groups[1].points = { make_point(-.9f, .4f, 0.f), make_point(-.5f, .4f, .4f) };
            trail_groups[0].color = 0xffff0000u;
            trail_groups[1].color = 0xff00ff00u;
            SmokeTrailDrawParams trail_params{};
            trail_params.subdivisions = 12;
            trail_params.texcoord_factor = 1.f;
            trail_params.edge_policy = 1;
            trail_params.smoothing = 1;
            trail_params.use_gpu_state = 0;
            trail_params.camera_z = 3.f;
            trail_params.camera_facing = 1;
            require(trail_draw.record_trail(draw_frame, trail_groups, trail_params, mvp, images.views[3], images.sampler, error), error);
            vkCmdEndRenderPass(cb);
            VkMemoryBarrier color_barrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
            color_barrier.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
            color_barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &color_barrier, 0, nullptr, 0, nullptr);
            VkBufferImageCopy region{};
            region.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
            region.imageExtent = { 32, 32, 1 };
            vkCmdCopyImageToBuffer(cb, color_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, image_readback.handle(), 1, &region);

            // Replay both world draws after descriptor page growth, with the original depth.
            VkImageMemoryBarrier transitions[2]{ image_barrier, image_barrier };
            transitions[0].image = images.images[1];
            transitions[0].subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
            transitions[0].oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            transitions[0].newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
            transitions[0].srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
            transitions[0].dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
            auto& coverage = transitions[1];
            coverage.image = mask.image(0);
            coverage.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            coverage.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            coverage.srcAccessMask = 0;
            coverage.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0, 0,
                nullptr, 0, nullptr, 2, transitions);
            require(mask.record(cb, 0, mask_sources), "indirect particle mask");
            coverage.oldLayout = coverage.newLayout;
            coverage.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            coverage.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
            coverage.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &coverage);
            VkBufferImageCopy mask_region = region;
            mask_region.bufferOffset = 32 * 32 * 4;
            vkCmdCopyImageToBuffer(cb, mask.image(0), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, image_readback.handle(), 1, &mask_region);
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
            if (particleDevice)
            {
                const auto stats = particleQueue.stats();
                require(stats.indirect == 6 && stats.direct == 2 && stats.ownedTargets == 1, "particle graphics bypassed NVRHI");
                std::cout << "NVRHI particle graphics draws=" << stats.direct + stats.indirect << '\n';
            }
            require(particleQueue.submit(cb, queue, false) == VK_SUCCESS && vkQueueWaitIdle(queue) == VK_SUCCESS, "particle draw submit");
            xr_vector<uint8_t> pixels(32 * 32 * 4);
            require(image_readback.read(0, pixels.data(), pixels.size(), error), error);
            const auto pixel_a = (16 * 32 + 7) * 4, pixel_b = (16 * 32 + 24) * 4;
            const auto pixel_child = (6 * 32 + 15) * 4;
            std::array<uint8_t, 32 * 32> reactive{};
            require(image_readback.read(mask_region.bufferOffset, reactive.data(), reactive.size(), error), error);
            require(reactive[pixel_a / 4] == 255 && reactive[pixel_b / 4] == 255 && reactive[pixel_child / 4] == 0 && reactive.front() == 0,
                "FSR indirect water and world coverage, excluded HUD");
            mask.destroy();
            const auto pixel_smoke = (22 * 32 + 16) * 4;
            const auto pixel_trail_a = (26 * 32 + 27) * 4, pixel_trail_b = (9 * 32 + 4) * 4;
            require(pixels[pixel_a] >= 75 &&
                    pixels[pixel_a] <= 95 &&
                    pixels[pixel_a + 1] >= 75 &&
                    pixels[pixel_a + 1] <= 95 &&
                    pixels[pixel_b] < 20 &&
                    pixels[pixel_b + 1] > 200 &&
                    pixels[pixel_child] >= 75 &&
                    pixels[pixel_child] <= 95 &&
                    pixels[pixel_child + 2] < 20,
                "GPU water projection, world/HUD distortion and particle colors");
            require(pixels[pixel_smoke] > 80 && pixels[pixel_smoke + 1] > 80 && pixels[pixel_smoke + 2] > 80, "GPU smoke ribbon draw");
            require(pixels[pixel_trail_a] >= 55 &&
                    pixels[pixel_trail_a] <= 70 &&
                    pixels[pixel_trail_a + 1] < 10 &&
                    pixels[pixel_trail_b] < 10 &&
                    pixels[pixel_trail_b + 1] >= 25 &&
                    pixels[pixel_trail_b + 1] <= 38,
                "GPU camera-facing textured trail draws");
            // Reuse the color/depth target and texture to compare legacy subpasses
            // against NVRHI pipelines without requiring dynamic rendering.
            if (timeline_available && sync2_available)
            {
                nvrhi::vulkan::DeviceDesc description{};
                description.instance = f.instance;
                description.physicalDevice = physical;
                description.device = f.device;
                description.graphicsQueue = queue;
                description.graphicsQueueIndex = static_cast<int>(family);
                description.bufferDeviceAddressSupported = address_available;
                auto device = create_nvrhi_vulkan_device(description, vkGetInstanceProcAddr);
                require(bool(device), "NVRHI UI device");
                if (!referenceShadows.front().empty())
                {
                    size_t sample = 0;
                    for (float coverage : { 1.f, .5f, 0.f })
                        require(referenceShadows.at(sample++) ==
                                exercise_deferred_startup(queue, f.pool, memory, vk, f.device, props.limits, shader_directory, coverage, device.Get()),
                            "NVRHI deferred shadow pixels differ");
                    std::cout << "NVRHI deferred shadow pixels matched all three coverage values\n";
                }
                const UiVertex quad[] = {
                    {   { 0, 0 }, { .25f, .5f }, 0x804080c0u },
                    {  { 32, 0 }, { .25f, .5f }, 0x804080c0u },
                    {  { 0, 23 }, { .25f, .5f }, 0x804080c0u },
                    { { 32, 23 }, { .25f, .5f }, 0x804080c0u }
                };
                const uint16_t order[]{ 0, 1, 2, 2, 1, 3 };
                const SceneVertex triangle[]{
                    { { .5f, -1, .4f }, { 0, 0, 1 }, { 0, 1, 0, 1 } },
                    {   { 1, -1, .4f }, { 0, 0, 1 }, { 0, 1, 0, 1 } },
                    {  { .5f, 1, .4f }, { 0, 0, 1 }, { 0, 1, 0, 1 } }
                };
                SceneConstants lighting{};
                std::copy_n(mvp, 16, lighting.model_view_projection);
                lighting.light_direction_ambient[2] = -1.f;
                lighting.light_direction_ambient[3] = 1.f;
                BufferResource vb, ib, geometry;
                const auto host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
                require(geometry.initialize(f.device, sizeof(triangle), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, host, memory, vk, error) &&
                        geometry.write(0, triangle, sizeof(triangle), error),
                    error);
                require(vb.initialize(f.device, sizeof(quad), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, host, memory, vk, error) &&
                        ib.initialize(f.device, sizeof(order), VK_BUFFER_USAGE_INDEX_BUFFER_BIT, host, memory, vk, error) &&
                        vb.write(0, quad, sizeof(quad), error) &&
                        ib.write(0, order, sizeof(order), error),
                    error);
                const auto render = [&](bool owned)
                {
                    ScenePassDispatch api;
                    require(load_scene_pass_dispatch(f.device, vkGetDeviceProcAddr, api, error), error);
                    ShaderModule sv, sf, uv, uf;
                    if (owned)
                    {
                        api.scene_device = device.Get();
                        api.scene_color = attachments[0].format;
                        api.scene_depth = attachments[1].format;
                    }
                    else
                    {
                        const ShaderModuleDispatch modules{ vkCreateShaderModule, vkDestroyShaderModule };
                        const auto load = [&](ShaderModule& module, const auto& code)
                        {
                            require(module.initialize(f.device, modules, code, sizeof(code), error), error);
                        };
                        load(sv, scene_shaders::SceneVertex);
                        load(sf, scene_shaders::SceneFragment);
                        load(uv, scene_shaders::UiVertex);
                        load(uf, scene_shaders::UiFragment);
                    }
                    ScenePass pass;
                    require(pass.initialize(f.device, render_pass, sv.handle(), sf.handle(), uv.handle(), uf.handle(), api, error, true), error);
                    require(pass.rebuild_scene_pipelines(render_pass, sv.handle(), sf.handle(), uv.handle(), uf.handle(), VK_SAMPLE_COUNT_1_BIT, true, error),
                        error);
                    VkDescriptorSet texture_set{};
                    require(pass.create_ui_texture_set(images.views[2], images.sampler, texture_set, error, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL), error);
                    auto list = device->createCommandList();
                    require(bool(list), "NVRHI UI list");
                    list->open();
                    auto cmd = static_cast<VkCommandBuffer>(list->getNativeObject(nvrhi::ObjectTypes::VK_CommandBuffer).pointer);
                    xr_shared_ptr<rhi_commands::Cache> storage;
                    rhi_commands::Frame recording(storage, owned ? device.Get() : nullptr);
                    recording.attach(cmd, list);
                    auto frame = draw_frame;
                    frame.command_buffer = cmd;
                    clears[0].color = {
                        { .1f, .3f, .7f, 1.f }
                    };
                    vkCmdBeginRenderPass(cmd, &rb, VK_SUBPASS_CONTENTS_INLINE);
                    require(pass.record_geometry(frame, geometry.handle(), ib.handle(), VK_INDEX_TYPE_UINT16, 3, lighting), "NVRHI geometry draw");
                    for (int mode = 0; mode < 11; ++mode)
                    {
                        VkRect2D clip{
                            { mode * 2,  0 },
                            {        2, 32 }
                        };
                        require(pass.record_ui(frame, vb.handle(), ib.handle(), VK_INDEX_TYPE_UINT16, 6, texture_set, &clip, 0, 0, 0.f, {}, mode),
                            "UI blend draw");
                    }
                    vkCmdEndRenderPass(cmd);
                    VkDescriptorSet retained{};
                    if (owned)
                    {
                        require(recording.stats().direct == 12, "UI commands bypassed NVRHI");
                        // The recorded list must retain both bindings even when the
                        // UI cache releases the texture before queue submission.
                        retained = texture_set;
                        pass.release_ui_texture_set(texture_set);
                        require(!texture_set, "released UI slot still visible");
                        require(pass.create_ui_texture_set(images.views[2], images.sampler, texture_set, error, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL), error);
                        require(texture_set != retained, "reused a pending NVRHI UI slot");
                    }
                    vkCmdCopyImageToBuffer(cmd, color_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, image_readback.handle(), 1, &region);
                    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
                    list->close();
                    device->executeCommandList(list);
                    require(device->waitForIdle(), "NVRHI UI completion");
                    device->runGarbageCollection();
                    if (owned)
                    {
                        VkDescriptorSet recycled{};
                        require(pass.create_ui_texture_set(images.views[2], images.sampler, recycled, error, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL), error);
                        require(recycled == retained, "retired NVRHI UI slot was not recycled");
                        pass.release_ui_texture_set(recycled);
                    }
                    xr_vector<uint8_t> result(pixels.size());
                    require(image_readback.read(0, result.data(), result.size(), error), error);
                    pass.release_ui_texture_set(texture_set);
                    return result;
                };
                const auto reference = render(false);
                require(reference[0] != reference[28 * 4] && reference[0] != reference[2 * 4], "UI reference is empty");
                require(reference[(28 * 32 + 25) * 4 + 1] == 255, "scene triangle missing");
                require(render(true) == reference, "NVRHI scene, UI blend or scissor mismatch");
                std::cout << "NVRHI inherited UI pass matched all 11 Vulkan blend modes\n";
                // The same descriptor at set 1 addresses two matrices. Losing the
                // offset change leaves one triangle missing, even if the set is valid.
                const uint32_t alignment = std::max(1u, uint32_t(props.limits.minUniformBufferOffsetAlignment));
                const uint32_t stride = (sizeof(lighting) + alignment - 1) / alignment * alignment;
                BufferResource page;
                auto shifted = lighting;
                shifted.model_view_projection[12] = -.5f;
                require(page.initialize(f.device, 2 * stride, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, host, memory, vk, error) &&
                        page.write(0, &lighting, sizeof(lighting), error) &&
                        page.write(stride, &shifted, sizeof(shifted), error),
                    error);
                VkDescriptorSetLayoutBinding uniform{ 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1,
                    VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr };
                VkDescriptorSetLayoutCreateInfo layoutInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
                layoutInfo.bindingCount = 1;
                layoutInfo.pBindings = &uniform;
                VkDescriptorSetLayout drawLayout{};
                ScenePassDispatch pages{};
                pages.deferred_pipelines = rhi_commands::makeDeferredPipelines(*device);
                pages.create_descriptor_set_layout = [](VkDevice, const VkDescriptorSetLayoutCreateInfo*, const VkAllocationCallbacks*,
                                                         VkDescriptorSetLayout*) -> VkResult
                {
                    return VK_ERROR_UNKNOWN;
                };
                require(rhi_commands::createSetLayout(pages, f.device, layoutInfo, &drawLayout) == VK_SUCCESS, "NVRHI dynamic page layout");
                // The native layout procedure above always fails. Exercise
                // mixed stage masks, a sparse material array and subpass input.
                const VkDescriptorSetLayoutBinding materialBindings[] = {
                    {  0,       VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, 1,                              VK_SHADER_STAGE_FRAGMENT_BIT, nullptr },
                    { 36, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 3, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr }
                };
                VkDescriptorSetLayoutCreateInfo materialInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
                materialInfo.bindingCount = 2;
                materialInfo.pBindings = materialBindings;
                VkDescriptorSetLayout materialLayout{};
                require(rhi_commands::createSetLayout(pages, f.device, materialInfo, &materialLayout) == VK_SUCCESS && materialLayout,
                    "NVRHI sparse material layout");
                auto& allocator = *pages.deferred_pipelines;
                VkDescriptorSet first{}, second{}, recycled{};
                require(rhi_commands::allocateDeferredSet(allocator, materialLayout, first) && first, "deferred material page allocation");
                // Force the compiled path. This layout has a hole before the sampler array
                // and an unrelated input attachment that must remain untouched.
                pages.update_descriptor_sets = [](VkDevice, uint32_t, const VkWriteDescriptorSet*, uint32_t, const VkCopyDescriptorSet*)
                {
                    throw std::runtime_error("unexpected native update fallback");
                };
                const VkDescriptorImageInfo sampled{ images.sampler, images.views[2], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
                const VkDescriptorImageInfo sparseImages[]{ {}, sampled, sampled, sampled };
                const uint32_t sparseCounts[]{ 0, 3, 0, 0 };
                rhi_commands::writeDeferredImages(pages, f.device, first, 35, 4, sparseImages, sparseCounts);
                nvrhi::BindingSetHandle retained = rhi_commands::findDeferredSet(allocator, first);
                require(retained &&
                        retained->getLayout()->getDesc()->bindings.back().getArraySize() == 3 &&
                        rhi_commands::releaseDeferredSet(allocator, first) &&
                        !rhi_commands::releaseDeferredSet(allocator, first) &&
                        !rhi_commands::findDeferredSet(allocator, first),
                    "released material binding still active");
                require(rhi_commands::allocateDeferredSet(allocator, materialLayout, second) && second != first, "overwrote a referenced descriptor");
                retained = nullptr;
                require(rhi_commands::allocateDeferredSet(allocator, materialLayout, recycled) && recycled == first, "retired descriptor was not reused");
                rhi_commands::writeDeferredImages(pages, f.device, second, 36, 1, &sampled);
                rhi_commands::writeDeferredImages(pages, f.device, recycled, 35, 4, sparseImages, sparseCounts);
                retained = rhi_commands::findDeferredSet(allocator, second);
                rhi_commands::destroySetLayout(pages, f.device, materialLayout);
                require(!rhi_commands::findDeferredSet(allocator, second) &&
                        !rhi_commands::findDeferredSet(allocator, recycled) &&
                        !rhi_commands::allocateDeferredSet(allocator, materialLayout, recycled) &&
                        retained &&
                        retained->getNativeObject(nvrhi::ObjectTypes::VK_DescriptorSet).integer == uint64_t(second),
                    "destroyed layout leaked slots or invalidated submitted bindings");
                retained = nullptr;
                VkDescriptorSet drawSet{};
                require(rhi_commands::allocateDeferredSet(allocator, drawLayout, drawSet), "dynamic page set");
                VkDescriptorBufferInfo range{ page.handle(), 0, sizeof(lighting) };
                rhi_commands::writeDeferred(pages, f.device, drawSet,
                    {
                        { uniform.binding, range, uniform.descriptorType }
                });
                std::cout << "NVRHI sparse descriptor arrays and dynamic updates passed\n";
                {
                    nvrhi::GraphicsPipelineDesc desc;
                    const auto shader = [&](const auto& words, nvrhi::ShaderType type)
                    {
                        xr_vector<uint32_t> code(std::begin(words), std::end(words));
                        require(move_draw_constants_to_uniform(code, 1), "adapt scene uniform");
                        nvrhi::ShaderDesc stage;
                        stage.shaderType = type;
                        return device->createShader(stage, code.data(), code.size() * sizeof(uint32_t));
                    };
                    desc.VS = shader(scene_shaders::SceneVertex, nvrhi::ShaderType::Vertex);
                    desc.PS = shader(scene_shaders::SceneFragment, nvrhi::ShaderType::Pixel);
                    require(desc.VS && desc.PS, "page shaders");
                    nvrhi::VertexAttributeDesc attrs[3];
                    for (uint32_t i = 0; i < 3; ++i)
                    {
                        attrs[i].format = i == 2 ? nvrhi::Format::RGBA32_FLOAT : nvrhi::Format::RGB32_FLOAT;
                        attrs[i].offset = i * 3 * sizeof(float);
                        attrs[i].elementStride = sizeof(SceneVertex);
                    }
                    desc.inputLayout = device->createInputLayout(attrs, 3, desc.VS);
                    desc.renderState.rasterState.cullMode = nvrhi::RasterCullMode::None;
                    desc.renderState.depthStencilState.depthTestEnable = false;
                    desc.renderState.depthStencilState.depthWriteEnable = false;
                    desc.bindingLayouts.push_back(device->createBindingLayout(nvrhi::BindingLayoutDesc{}));
                    desc.bindingLayouts.push_back(rhi_commands::importLayout(*device, drawLayout, 0));
                    auto pso = rhi_commands::createSubpass(*device, render_pass, desc, attachments[0].format, attachments[1].format, 1);
                    require(bool(pso), "page pipeline");
                    VkPipeline pipeline{};
                    VkPipelineLayout layout{};
                    auto native = pso->getNativeObject(nvrhi::ObjectTypes::VK_Pipeline);
                    std::memcpy(&pipeline, &native.integer, sizeof(pipeline));
                    native = pso->getNativeObject(nvrhi::ObjectTypes::VK_PipelineLayout);
                    std::memcpy(&layout, &native.integer, sizeof(layout));
                    auto list = device->createCommandList();
                    list->open();
                    auto cmd = static_cast<VkCommandBuffer>(list->getNativeObject(nvrhi::ObjectTypes::VK_CommandBuffer).pointer);
                    xr_shared_ptr<rhi_commands::Cache> storage;
                    rhi_commands::Frame recording(storage, device.Get());
                    recording.attach(cmd, list);
                    vkCmdBeginRenderPass(cmd, &rb, VK_SUBPASS_CONTENTS_INLINE);
                    VkViewport viewport{ 0, 0, 32, 32, 0, 1 };
                    VkRect2D clip{
                        {  0,  0 },
                        { 32, 32 }
                    };
                    vkCmdSetViewport(cmd, 0, 1, &viewport);
                    vkCmdSetScissor(cmd, 0, 1, &clip);
                    const auto point = VK_PIPELINE_BIND_POINT_GRAPHICS;

                    // Retain a whole import table once, even when bindings change.
                    // The native allocation and the wrapper have separate owners.
                    struct Table final : nvrhi::RefCounter<nvrhi::IResource>
                    {
                        nvrhi::BufferHandle vertices;
                    };

                    auto table = nvrhi::RefCountPtr<Table>::Create(new Table);
                    nvrhi::BufferDesc bufferDesc;
                    bufferDesc.byteSize = 256;
                    bufferDesc.isVertexBuffer = true;
                    table->vertices = device->createBuffer(bufferDesc);
                    require(bool(table->vertices), "grouped vertex buffer");
                    const auto references = table->vertices->GetRefCount();
                    nvrhi::vulkan::SubpassBindings group{};
                    group.bufferTable = table.Get();
                    nvrhi::GraphicsState grouped;
                    grouped.pipeline = pso;
                    const auto pipelineRefs = pso->GetRefCount();
                    grouped.vertexBuffers.push_back({ table->vertices.Get(), 0, 0 });
                    for (uint32_t i = 0; i < 16; ++i)
                    {
                        // Rebinding on the same list needs no additional lifetime reference.
                        if (i == 8)
                            list->clearState();
                        grouped.vertexBuffers[0].offset = i * 4;
                        nvrhi::vulkan::setSubpassState(*list, grouped, group);
                    }
                    require(group.entry(pipeline).pipeline == pso.Get() && pso->GetRefCount() == pipelineRefs + 1, "duplicate subpass pipeline references");
                    require(group.retained && table->GetRefCount() == 2 && table->vertices->GetRefCount() == references, "duplicate subpass buffer references");
                    rhi_commands::pipeline(vkCmdBindPipeline, cmd, point, pipeline, &allocator);
                    VkBuffer vertices = geometry.handle();
                    VkDeviceSize zero{};
                    rhi_commands::vertices(vkCmdBindVertexBuffers, cmd, 0, 1, &vertices, &zero);
                    auto* dynamicBinding = rhi_commands::findDeferredSet(allocator, drawSet);
                    require(dynamicBinding && dynamicBinding->GetRefCount() == 1, "initial dynamic set lifetime");
                    for (uint32_t offset : { 0u, 0u, stride, stride })
                    {
                        rhi_commands::sets(vkCmdBindDescriptorSets, cmd, point, layout, 1, 1, &drawSet, 1, &offset);
                        rhi_commands::draw(vkCmdDraw, cmd, 3, 1, 0, 0);
                    }
                    vkCmdEndRenderPass(cmd);
                    require(dynamicBinding->GetRefCount() == 2, "duplicate retained dynamic set on one list");
                    require(recording.stats().dynamicSets == 2 &&
                            recording.stats().reusedSets == 2 &&
                            recording.stats().graphicsStates == 2 &&
                            !recording.stats().stateClears,
                        "page bind reuse");
                    vkCmdCopyImageToBuffer(cmd, color_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, image_readback.handle(), 1, &region);
                    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
                    list->close();
                    VkDescriptorSet replacement{};
                    require(rhi_commands::releaseDeferredSet(allocator, drawSet) &&
                            rhi_commands::allocateDeferredSet(allocator, drawLayout, replacement) &&
                            replacement != drawSet,
                        "recorded dynamic descriptor recycled before execution");
                    device->executeCommandList(list);
                    require(table->GetRefCount() == 2, "subpass buffer table retired before collection");
                    require(device->waitForIdle(), "page completion");
                    device->runGarbageCollection();
                    require(table->GetRefCount() == 1, "subpass buffer table leaked after collection");
                    require(rhi_commands::allocateDeferredSet(allocator, drawLayout, recycled) &&
                            recycled == drawSet &&
                            rhi_commands::releaseDeferredSet(allocator, replacement),
                        "submitted descriptor did not retire");
                    require(image_readback.read(0, pixels.data(), pixels.size(), error), error);
                    const auto green = [&](int x)
                    {
                        return pixels[(28 * 32 + x) * 4 + 1];
                    };
                    require(green(25) == 255 && green(17) == 255 && green(9) != 255, "dynamic matrix offset");
                    std::cout << "NVRHI sparse dynamic uniform offsets passed without state clears\n";

                    // Replay both offsets in independent secondary command buffers.
                    // A worker can run inline without disturbing the primary's TLS.
                    OpaquePoolDispatch poolApi{};
                    poolApi.create = vkCreateCommandPool;
                    poolApi.destroy = vkDestroyCommandPool;
                    poolApi.reset = vkResetCommandPool;
                    poolApi.allocate = vkAllocateCommandBuffers;
                    poolApi.begin = vkBeginCommandBuffer;
                    poolApi.end = vkEndCommandBuffer;
                    poolApi.execute = vkCmdExecuteCommands;
                    OpaqueFramePools workers;
                    workers.retire(f.device, family, poolApi);
                    ScenePassDispatch replay{};
                    require(load_scene_pass_dispatch(f.device, vkGetDeviceProcAddr, replay, error), error);
                    replay.deferred_pipelines = pages.deferred_pipelines;
                    xr_vector<OpaquePacket> packets;
                    for (uint32_t offset : { 0u, stride })
                    {
                        OpaqueCapture capture(replay, uint32_t(packets.size()));
                        replay.cmd_set_viewport(cmd, 0, 1, &viewport);
                        replay.cmd_set_scissor(cmd, 0, 1, &clip);
                        replay.cmd_bind_pipeline(cmd, point, pipeline);
                        replay.cmd_bind_vertex_buffers(cmd, 0, 1, &vertices, &zero);
                        replay.cmd_bind_descriptor_sets(cmd, point, layout, 1, 1, &drawSet, 1, &offset);
                        replay.cmd_draw(cmd, 3, 1, 0, 0);
                        packets.push_back(capture.finish());
                    }
                    const auto reference = pixels;
                    for (int iteration = 0; iteration < 2; ++iteration)
                    {
                        list->open();
                        cmd = static_cast<VkCommandBuffer>(list->getNativeObject(nvrhi::ObjectTypes::VK_CommandBuffer).pointer);
                        recording.attach(cmd, list);
                        FrameRecordingContext context{};
                        context.command_buffer = cmd;
                        context.render_pass = render_pass;
                        context.framebuffer = rb.framebuffer;
                        context.opaque_pools = &workers;
                        OpaqueSecondary batch(packets, context);
                        require(batch.prepare() == 2, "secondary worker allocation");
                        batch.record(1);
                        batch.record(0);
                        workers.seal();
                        require(batch.ready() && batch.recordedDraws() == 2 && rhi_commands::Frame::recordingDevice(cmd) == device.Get(),
                            "secondary draw bypassed NVRHI or lost primary");
                        const auto before = recording.stats();
                        rhi_commands::beginPass(vkCmdBeginRenderPass, cmd, &rb, VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS);
                        batch.execute(cmd);
                        rhi_commands::endPass(vkCmdEndRenderPass, cmd);
                        const auto after = recording.stats();
                        require(after.passes == before.passes + 1 && after.passEnds == before.passEnds + 1 && after.secondaryBuffers == before.secondaryBuffers + 2,
                            "secondary render pass escaped NVRHI");
                        vkCmdCopyImageToBuffer(cmd, color_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, image_readback.handle(), 1, &region);
                        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
                        list->close();
                        device->executeCommandList(list);
                        require(device->waitForIdle(), "secondary completion");
                        device->runGarbageCollection();
                        require(dynamicBinding->GetRefCount() == 3, "secondary descriptor retired early");
                        workers.retire(f.device, family, poolApi);
                        require(dynamicBinding->GetRefCount() == 1, "secondary descriptor was not retired");
                        require(image_readback.read(0, pixels.data(), pixels.size(), error) && pixels == reference,
                            "secondary output differs from inline rendering");
                    }
                    std::cout << "NVRHI secondary workers passed pixel comparison and retirement\n";
                }
                require(rhi_commands::releaseDeferredSet(allocator, drawSet), "recycled draw set");
                rhi_commands::destroySetLayout(pages, f.device, drawLayout);
            }
            trail_draw.destroy();
            smoke_draw.destroy();
            smoke_graph.destroy();
            noise_graph.destroy();
            graphics.destroy();
            vkDestroyFramebuffer(f.device, images.framebuffer, nullptr);
            images.framebuffer = VK_NULL_HANDLE;
            vkDestroyRenderPass(f.device, render_pass, nullptr);
            vkDestroyDescriptorSetLayout(f.device, scene_layout, nullptr);
            vkDestroyDescriptorSetLayout(f.device, material_layout, nullptr);
            std::cout << props.deviceName << ": GPU particle graphics pipeline passed\n";
        }
        else
            std::cout << props.deviceName << ": GPU particle graphics pipeline skipped (push constants)\n";
        std::cout << props.deviceName << ": GPU particle frame passed\n";
    }
    catch (const std::exception& ex)
    {
        std::cerr << ex.what() << '\n';
        return 1;
    }
}
