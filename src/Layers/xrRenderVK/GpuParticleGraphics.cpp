#include "xrEngine/stdafx.h"
#include "GameDrawConstants.hpp"
#include "xrCommon/xr_to_string.h"
#include "GpuParticleGraphics.h"
#include "NvrhiDeferred.h"
#include "ShaderModule.h"
#include "xrCommon/xr_vector.h"
#include "xrCommon/xr_smart_pointers.h"
#include <cstring>

namespace xray::render::vulkan
{
bool GpuParticleGraphics::initialize(VkDevice device, PFN_vkGetDeviceProcAddr get, const VkPhysicalDeviceLimits& limits,
    const VkPhysicalDeviceMemoryProperties& memory, const BufferResourceDispatch& dispatch, VkDescriptorSetLayout material_layout,
    const ScenePassDispatch& scene_api, uint32_t frames, uint32_t draws, GpuParticleCompute::Source source, xr_string& error,
    VkSampleCountFlagBits gbuffer_samples, VkRenderPass velocity_render_pass, VkDescriptorSetLayout gbuffer_layout)
{
    destroy();
    const uint32_t sample_count = static_cast<uint32_t>(gbuffer_samples);
    if (!device ||
        !get ||
        !material_layout ||
        !velocity_render_pass ||
        !source ||
        !frames ||
        !draws ||
        !sample_count ||
        (sample_count & (sample_count - 1)) ||
        sample_count > 64 ||
        uint64_t(frames) * draws > 4096 ||
        draws > UINT32_MAX / 2)
    {
        error = "invalid GPU particle graphics configuration";
        return false;
    }
    if (!m_bindings.initialize(device, get, limits, frames * draws, error, rhi_commands::deferredDevice(scene_api)))
        return false;
    m_device = device;
    m_get = get;
    m_limits = limits;
    m_material_layout = material_layout;
    m_gbuffer_layout = gbuffer_layout ? gbuffer_layout : material_layout;
    m_memory = memory;
    m_dispatch = dispatch;
    m_api = scene_api;
    m_draws_per_frame = draws;
    m_gbuffer_samples = gbuffer_samples;
    m_source = std::move(source);
    for (uint32_t i = 0; i < frames; ++i)
    {
        auto slot = xr_make_unique<Slot>();
        if (!slot->uniforms.initialize(device, limits, memory, dispatch, draws * 2, error))
        {
            destroy();
            return false;
        }
        m_slots.push_back(std::move(slot));
    }
    ShaderModule velocity_vertex, velocity_fragment;
    ShaderModuleDispatch shader_dispatch{ reinterpret_cast<PFN_vkCreateShaderModule>(m_get(m_device, "vkCreateShaderModule")),
        reinterpret_cast<PFN_vkDestroyShaderModule>(m_get(m_device, "vkDestroyShaderModule")) };
    xr_vector<uint8_t> bytes;
    if (!m_source("vk/gpu_particle_draw.vs.spv", bytes, error) ||
        !has_spirv_entry(bytes.data(), bytes.size(), 0, "main") ||
        !velocity_vertex.initialize_bytes(m_device, shader_dispatch, bytes.data(), bytes.size(), error))
    {
        if (error.empty())
            error = "GPU particle motion vertex shader unavailable";
        destroy();
        return false;
    }
    bytes.clear();
    if (!m_source("vk/gpu_particle_velocity.ps.spv", bytes, error) ||
        !has_spirv_entry(bytes.data(), bytes.size(), 4, "main") ||
        !velocity_fragment.initialize_bytes(m_device, shader_dispatch, bytes.data(), bytes.size(), error))
    {
        if (error.empty())
            error = "GPU particle motion fragment shader unavailable";
        destroy();
        return false;
    }
    if (!m_velocity_opaque.initialize(m_device, m_get, m_limits, velocity_render_pass, m_material_layout, m_bindings.layout(), velocity_vertex.handle(),
            velocity_fragment.handle(), m_api, 0, false, false, error, VK_NULL_HANDLE, VK_SAMPLE_COUNT_1_BIT, true, false, m_bindings.ownedLayout()) ||
        !m_velocity_transparent.initialize(m_device, m_get, m_limits, velocity_render_pass, m_material_layout, m_bindings.layout(), velocity_vertex.handle(),
            velocity_fragment.handle(), m_api, 0, false, false, error, VK_NULL_HANDLE, VK_SAMPLE_COUNT_1_BIT, true, true, m_bindings.ownedLayout()))
    {
        destroy();
        return false;
    }
    error.clear();
    return true;
}

bool GpuParticleGraphics::begin_frame(uint32_t frame, xr_string& error)
{
    if (frame >= m_slots.size())
    {
        error = "invalid GPU particle graphics frame";
        return false;
    }
    auto& slot = *m_slots[frame];
    slot.uniforms.reset();
    for (auto& page : slot.overflow)
        page->uniforms.reset();
    slot.draws = 0;
    error.clear();
    return true;
}

bool GpuParticleGraphics::allocate_draw(uint32_t frame, const GpuParticleDrawParams& camera, const float* constants, Draw& draw, xr_string& error)
{
    auto& slot = *m_slots[frame];
    auto* uniforms = &slot.uniforms;
    draw.bindings = &m_bindings;
    draw.descriptor = frame * m_draws_per_frame + slot.draws;
    // Keep previously recorded descriptor sets and FSR mask references alive.
    // Extra pages have identical layouts and are recycled only after this slot's fence.
    const auto page = slot.draws / m_draws_per_frame;
    if (page)
    {
        if (page > slot.overflow.size())
        {
            auto next = xr_make_unique<Page>();
            if (!next->bindings.initialize(m_device, m_get, m_limits, m_draws_per_frame, error, rhi_commands::deferredDevice(m_api)) ||
                !next->uniforms.initialize(m_device, m_limits, m_memory, m_dispatch, m_draws_per_frame * 2, error))
                return false;
            slot.overflow.push_back(std::move(next));
        }
        auto& extra = *slot.overflow[page - 1];
        uniforms = &extra.uniforms;
        draw.bindings = &extra.bindings;
        draw.descriptor = slot.draws % m_draws_per_frame;
    }
    if (!uniforms->append(&camera, sizeof(camera), draw.camera, error) || !uniforms->append(constants, sizeof(GameDrawConstants), draw.material, error))
        return false;
    ++slot.draws;
    return true;
}

bool GpuParticleGraphics::record(const FrameRecordingContext& frame, const GpuParticleBuffers& buffers, VkDescriptorSet material, const xr_string& fragment,
    uint32_t blend, bool hud, bool gbuffer, const GpuParticleDrawParams& camera, const float* constants, const float* mvp, xr_string& error,
    VkDescriptorSetLayout scene_layout, VkDescriptorSet scene, ParticleTarget target, VkDescriptorBufferInfo lighting)
{
    if (!m_device ||
        frame.frame_index >= m_slots.size() ||
        !frame.render_pass ||
        !material ||
        (target == ParticleTarget::Direct && !lighting.buffer) ||
        fragment.empty() ||
        !constants ||
        !mvp ||
        (!!scene_layout != !!scene))
    {
        error = "invalid GPU particle graphics frame or material";
        return false;
    }
    uint64_t render_pass_key{};
    static_assert(sizeof(frame.render_pass) <= sizeof(render_pass_key));
    std::memcpy(&render_pass_key, &frame.render_pass, sizeof(frame.render_pass));
    uint64_t scene_layout_key{};
    static_assert(sizeof(scene_layout) <= sizeof(scene_layout_key));
    std::memcpy(&scene_layout_key, &scene_layout, sizeof(scene_layout));
    const xr_string key = xr_to_string(render_pass_key) +
        ":" +
        xr_to_string(scene_layout_key) +
        ":" +
        xr_to_string(blend) +
        ":" +
        xr_to_string(hud) +
        ":" +
        xr_to_string(gbuffer) +
        ":" +
        xr_to_string(m_gbuffer_samples) +
        ":" +
        xr_to_string(static_cast<unsigned>(target)) +
        ":" +
        fragment;
    auto found = m_pipelines.find(key);
    if (found == m_pipelines.end())
    {
        ShaderModuleDispatch shader_dispatch{ reinterpret_cast<PFN_vkCreateShaderModule>(m_get(m_device, "vkCreateShaderModule")),
            reinterpret_cast<PFN_vkDestroyShaderModule>(m_get(m_device, "vkDestroyShaderModule")) };
        ShaderModule modules[2];
        xr_vector<uint8_t> bytes;
        const xr_string names[]{ "vk/gpu_particle_draw.vs.spv", fragment + ".spv" };
        for (uint32_t i = 0; i < 2; ++i)
        {
            bytes.clear();
            if (!m_source(names[i], bytes, error) ||
                !has_spirv_entry(bytes.data(), bytes.size(), i ? 4 : 0, "main") ||
                !modules[i].initialize_bytes(m_device, shader_dispatch, bytes.data(), bytes.size(), error))
            {
                if (error.empty())
                    error = "invalid GPU particle graphics shader: " + names[i];
                return false;
            }
        }
        auto pipeline = xr_make_unique<GpuParticleDrawPass>();
        if (!pipeline
                ->initialize(m_device, m_get, m_limits, frame.render_pass, gbuffer ? m_gbuffer_layout : m_material_layout, m_bindings.layout(), modules[0].handle(),
                    modules[1].handle(), m_api, blend, hud, gbuffer, error, scene_layout, m_gbuffer_samples, false, false, m_bindings.ownedLayout(), target))
            return false;
        found = m_pipelines.emplace(key, std::move(pipeline)).first;
    }
    Draw draw;
    if (!allocate_draw(frame.frame_index, camera, constants, draw, error))
        return false;
    float matrices[32];
    std::memcpy(matrices, mvp, sizeof(float) * 16);
    std::memcpy(matrices + 16, mvp, sizeof(float) * 16);
    if (!found->second
            ->record(frame, *draw.bindings, buffers, material, draw.camera, draw.material, draw.descriptor, camera.bucket, matrices, error, scene, lighting))
        return false;
    if (!hud && !gbuffer && frame.fsr_mask_sources && frame.fsr_mask_sources->capturing())
    {
        FsrMaskDraw mask(mvp, material);
        mask.auxiliary = draw.bindings->set(draw.descriptor);
        mask.indirect = buffers.get(GpuParticleBuffers::DrawArguments).handle();
        mask.indirect_offset = VkDeviceSize(camera.bucket) * sizeof(VkDrawIndirectCommand);
        std::copy_n(constants + 32, 8, mask.constants.begin() + 16);
        frame.fsr_mask_sources->particle(mask);
    }
    return true;
}

bool GpuParticleGraphics::record_velocity(const FrameRecordingContext& frame, const GpuParticleBuffers& buffers, VkDescriptorSet material,
    const GpuParticleDrawParams& camera, const float* constants, const float* current_mvp, const float* previous_mvp, bool transparent, xr_string& error)
{
    if (!m_device || frame.frame_index >= m_slots.size() || !material || !constants || !current_mvp || !previous_mvp)
    {
        error = "invalid GPU particle velocity frame";
        return false;
    }
    Draw draw;
    if (!allocate_draw(frame.frame_index, camera, constants, draw, error))
        return false;
    float matrices[32];
    std::memcpy(matrices, current_mvp, sizeof(float) * 16);
    std::memcpy(matrices + 16, previous_mvp, sizeof(float) * 16);
    GpuParticleDrawPass& pipeline = transparent ? m_velocity_transparent : m_velocity_opaque;
    return pipeline.record(frame, *draw.bindings, buffers, material, draw.camera, draw.material, draw.descriptor, camera.bucket, matrices, error);
}

void GpuParticleGraphics::clear_pipelines()
{
    m_pipelines.clear();
}

void GpuParticleGraphics::rebind_gbuffer_samples(VkSampleCountFlagBits samples)
{
    if (m_gbuffer_samples == samples)
        return;
    clear_pipelines();
    m_gbuffer_samples = samples;
}

void GpuParticleGraphics::destroy()
{
    m_velocity_transparent.destroy();
    m_velocity_opaque.destroy();
    m_dispatch = {};
    m_memory = {};
    clear_pipelines();
    m_slots.clear();
    m_bindings.destroy();
    m_source = {};
    m_device = VK_NULL_HANDLE;
    m_get = nullptr;
    m_material_layout = m_gbuffer_layout = VK_NULL_HANDLE;
    m_api = {};
    m_draws_per_frame = 0;
    m_gbuffer_samples = VK_SAMPLE_COUNT_1_BIT;
}
} // namespace xray::render::vulkan
