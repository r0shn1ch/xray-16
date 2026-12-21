#include "xrEngine/stdafx.h"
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
    if (!bindings_.initialize(device, get, limits, frames * draws, error, rhi_commands::deferredDevice(scene_api)))
        return false;
    device_ = device;
    get_ = get;
    limits_ = limits;
    material_layout_ = material_layout;
    gbuffer_layout_ = gbuffer_layout ? gbuffer_layout : material_layout;
    memory_ = memory;
    dispatch_ = dispatch;
    api_ = scene_api;
    draws_per_frame_ = draws;
    gbuffer_samples_ = gbuffer_samples;
    source_ = std::move(source);
    for (uint32_t i = 0; i < frames; ++i)
    {
        auto slot = xr_make_unique<Slot>();
        if (!slot->uniforms.initialize(device, limits, memory, dispatch, draws * 2, error))
        {
            destroy();
            return false;
        }
        slots_.push_back(std::move(slot));
    }
    ShaderModule velocity_vertex, velocity_fragment;
    ShaderModuleDispatch shader_dispatch{ reinterpret_cast<PFN_vkCreateShaderModule>(get_(device_, "vkCreateShaderModule")),
        reinterpret_cast<PFN_vkDestroyShaderModule>(get_(device_, "vkDestroyShaderModule")) };
    xr_vector<uint8_t> bytes;
    if (!source_("vk/gpu_particle_draw.vs.spv", bytes, error) ||
        !has_spirv_entry(bytes.data(), bytes.size(), 0, "main") ||
        !velocity_vertex.initialize_bytes(device_, shader_dispatch, bytes.data(), bytes.size(), error))
    {
        if (error.empty())
            error = "GPU particle motion vertex shader unavailable";
        destroy();
        return false;
    }
    bytes.clear();
    if (!source_("vk/gpu_particle_velocity.ps.spv", bytes, error) ||
        !has_spirv_entry(bytes.data(), bytes.size(), 4, "main") ||
        !velocity_fragment.initialize_bytes(device_, shader_dispatch, bytes.data(), bytes.size(), error))
    {
        if (error.empty())
            error = "GPU particle motion fragment shader unavailable";
        destroy();
        return false;
    }
    if (!velocity_opaque_.initialize(device_, get_, limits_, velocity_render_pass, material_layout_, bindings_.layout(), velocity_vertex.handle(),
            velocity_fragment.handle(), api_, 0, false, false, error, VK_NULL_HANDLE, VK_SAMPLE_COUNT_1_BIT, true, false, bindings_.ownedLayout()) ||
        !velocity_transparent_.initialize(device_, get_, limits_, velocity_render_pass, material_layout_, bindings_.layout(), velocity_vertex.handle(),
            velocity_fragment.handle(), api_, 0, false, false, error, VK_NULL_HANDLE, VK_SAMPLE_COUNT_1_BIT, true, true, bindings_.ownedLayout()))
    {
        destroy();
        return false;
    }
    error.clear();
    return true;
}

bool GpuParticleGraphics::begin_frame(uint32_t frame, xr_string& error)
{
    if (frame >= slots_.size())
    {
        error = "invalid GPU particle graphics frame";
        return false;
    }
    auto& slot = *slots_[frame];
    slot.uniforms.reset();
    for (auto& page : slot.overflow)
        page->uniforms.reset();
    slot.draws = 0;
    error.clear();
    return true;
}

bool GpuParticleGraphics::allocate_draw(uint32_t frame, const GpuParticleDrawParams& camera, const float* constants, Draw& draw, xr_string& error)
{
    auto& slot = *slots_[frame];
    auto* uniforms = &slot.uniforms;
    draw.bindings = &bindings_;
    draw.descriptor = frame * draws_per_frame_ + slot.draws;
    // Keep previously recorded descriptor sets and FSR mask references alive.
    // Extra pages have identical layouts and are recycled only after this slot's fence.
    const auto page = slot.draws / draws_per_frame_;
    if (page)
    {
        if (page > slot.overflow.size())
        {
            auto next = xr_make_unique<Page>();
            if (!next->bindings.initialize(device_, get_, limits_, draws_per_frame_, error, rhi_commands::deferredDevice(api_)) ||
                !next->uniforms.initialize(device_, limits_, memory_, dispatch_, draws_per_frame_ * 2, error))
                return false;
            slot.overflow.push_back(std::move(next));
        }
        auto& extra = *slot.overflow[page - 1];
        uniforms = &extra.uniforms;
        draw.bindings = &extra.bindings;
        draw.descriptor = slot.draws % draws_per_frame_;
    }
    if (!uniforms->append(&camera, sizeof(camera), draw.camera, error) || !uniforms->append(constants, 256, draw.material, error))
        return false;
    ++slot.draws;
    return true;
}

bool GpuParticleGraphics::record(const FrameRecordingContext& frame, const GpuParticleBuffers& buffers, VkDescriptorSet material, const xr_string& fragment,
    uint32_t blend, bool hud, bool gbuffer, const GpuParticleDrawParams& camera, const float* constants, const float* mvp, xr_string& error,
    VkDescriptorSetLayout scene_layout, VkDescriptorSet scene, ParticleTarget target, VkDescriptorBufferInfo lighting)
{
    if (!device_ ||
        frame.frame_index >= slots_.size() ||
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
        xr_to_string(gbuffer_samples_) +
        ":" +
        xr_to_string(static_cast<unsigned>(target)) +
        ":" +
        fragment;
    auto found = pipelines_.find(key);
    if (found == pipelines_.end())
    {
        ShaderModuleDispatch shader_dispatch{ reinterpret_cast<PFN_vkCreateShaderModule>(get_(device_, "vkCreateShaderModule")),
            reinterpret_cast<PFN_vkDestroyShaderModule>(get_(device_, "vkDestroyShaderModule")) };
        ShaderModule modules[2];
        xr_vector<uint8_t> bytes;
        const xr_string names[]{ "vk/gpu_particle_draw.vs.spv", fragment + ".spv" };
        for (uint32_t i = 0; i < 2; ++i)
        {
            bytes.clear();
            if (!source_(names[i], bytes, error) ||
                !has_spirv_entry(bytes.data(), bytes.size(), i ? 4 : 0, "main") ||
                !modules[i].initialize_bytes(device_, shader_dispatch, bytes.data(), bytes.size(), error))
            {
                if (error.empty())
                    error = "invalid GPU particle graphics shader: " + names[i];
                return false;
            }
        }
        auto pipeline = xr_make_unique<GpuParticleDrawPass>();
        if (!pipeline
                ->initialize(device_, get_, limits_, frame.render_pass, gbuffer ? gbuffer_layout_ : material_layout_, bindings_.layout(), modules[0].handle(),
                    modules[1].handle(), api_, blend, hud, gbuffer, error, scene_layout, gbuffer_samples_, false, false, bindings_.ownedLayout(), target))
            return false;
        found = pipelines_.emplace(key, std::move(pipeline)).first;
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
    if (!device_ || frame.frame_index >= slots_.size() || !material || !constants || !current_mvp || !previous_mvp)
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
    GpuParticleDrawPass& pipeline = transparent ? velocity_transparent_ : velocity_opaque_;
    return pipeline.record(frame, *draw.bindings, buffers, material, draw.camera, draw.material, draw.descriptor, camera.bucket, matrices, error);
}

void GpuParticleGraphics::clear_pipelines()
{
    pipelines_.clear();
}

void GpuParticleGraphics::rebind_gbuffer_samples(VkSampleCountFlagBits samples)
{
    if (gbuffer_samples_ == samples)
        return;
    clear_pipelines();
    gbuffer_samples_ = samples;
}

void GpuParticleGraphics::destroy()
{
    velocity_transparent_.destroy();
    velocity_opaque_.destroy();
    dispatch_ = {};
    memory_ = {};
    clear_pipelines();
    slots_.clear();
    bindings_.destroy();
    source_ = {};
    device_ = VK_NULL_HANDLE;
    get_ = nullptr;
    material_layout_ = gbuffer_layout_ = VK_NULL_HANDLE;
    api_ = {};
    draws_per_frame_ = 0;
    gbuffer_samples_ = VK_SAMPLE_COUNT_1_BIT;
}
} // namespace xray::render::vulkan
