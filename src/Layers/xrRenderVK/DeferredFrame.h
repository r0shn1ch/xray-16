#pragma once

#include "GBufferTargets.h"
#include "xrCommon/xr_string.h"
#include "GpuLevel.h"
#include "SunShadowTargets.h"
#include "LocalShadowTargets.h"
#include "WaterTargets.h"
#include "HiZPyramid.h"
#include "MotionVectors.h"
#include "xrCommon/xr_vector.h"

namespace xray::render::vulkan
{
using LocalLightRecorder = void (*)(const FrameRecordingContext&, const LocalShadowTargets::FaceMasks&, void*);
using ShadowRecorder = void (*)(const FrameRecordingContext&, const float (&)[16], const SunShadowReceivers*, void*);
using ShadowCasterQuery = bool (*)(const float (&)[16], VkRect2D, VkExtent2D, void*);

// Connects the offscreen G-buffer, level draws, fullscreen lighting, and an
// optional UI recorder to a single FrameContext submission and present.
class DeferredFrame
{
public:
    void set_distortion_recorder(FrameRecorder recorder, void* user)
    {
        m_distortion = recorder;
        m_distortion_data = user;
    }

    void set_rain_recorder(FrameRecorder recorder, void* user)
    {
        m_rain = recorder;
        m_rain_data = user;
    }

    void set_hud_depth_recorder(FrameRecorder recorder)
    {
        m_hud_depth = recorder;
    }

    void set_shadow_recorder(ShadowRecorder recorder, ShadowCasterQuery has_casters, void* user)
    {
        m_shadow_models = recorder;
        m_has_shadow_models = has_casters;
        m_shadow_models_data = user;
    }

    const LocalShadowTargets::FaceMasks& dynamic_shadow_faces() const
    {
        return m_dynamic_shadow_faces;
    }

    void set_light_grid_recorder(FrameRecorder recorder, void* user)
    {
        m_light_grid = recorder;
        m_light_grid_data = user;
    }

    void set_hiz_pyramid(HiZPyramid* pyramid)
    {
        m_hiz = pyramid;
    }

    void set_motion_vectors(MotionVectors* vectors)
    {
        m_motion = vectors;
    }

    void set_camera_motion_enabled(bool enabled)
    {
        m_camera_motion_enabled = enabled;
    }

    void set_hiz_dynamic_mask_enabled(bool enabled, const HiZExclusions* exclusions = nullptr)
    {
        m_hiz_dynamic_mask_enabled = enabled;
        m_hiz_exclusions = enabled ? exclusions : nullptr;
    }

    using VisibilityRecorder = void (*)(const FrameRecordingContext&, const GpuLevel&, const float (&)[16], void*);

    void set_visibility_recorder(VisibilityRecorder recorder, void* user)
    {
        m_visibility = recorder;
        m_visibility_data = user;
    }

    void set_visibility_gbuffer_recorder(FrameRecorder recorder)
    {
        m_visibility_gbuffer = recorder;
    }

    using ComputeRecorder = bool (*)(const FrameRecordingContext&, void*, xr_string&);

    void set_compute_recorder(ComputeRecorder recorder, void* user)
    {
        m_compute = recorder;
        m_compute_data = user;
    }

    void set_object_velocity_recorder(FrameCheckedRecorder recorder, void* user)
    {
        m_object_velocity = recorder;
        m_object_velocity_data = user;
    }

    using RayRecorder = bool (*)(const FrameRecordingContext&, const GpuLevel&, const SunShadowUniform&, const DeferredLight&, void*);

    void set_ray_recorder(RayRecorder recorder, void* user)
    {
        m_ray = recorder;
        m_ray_data = user;
    }

    using VsmRecorder = bool (*)(const FrameRecordingContext&, void*);

    void set_vsm_recorder(VsmRecorder recorder, void* user)
    {
        m_vsm = recorder;
        m_vsm_data = user;
    }

    bool render(FrameContext& frame, GBufferTargets& targets, const GpuLevel& level, DeferredPass& pass, const float (&mvp)[16], const DeferredLight& light,
        FrameStatus& status, xr_string& error, FrameRecorder ui = nullptr, void* ui_data = nullptr, FrameRecorder hud = nullptr, void* hud_data = nullptr,
        FrameRecorder models = nullptr, void* models_data = nullptr, FrameRecorder transparent = nullptr, void* transparent_data = nullptr,
        FrameRecorder level_visuals = nullptr, void* level_data = nullptr, bool render_world = true, bool clear_target = false,
        VkDescriptorSet weather_set = VK_NULL_HANDLE, const WeatherLighting* weather = nullptr, FrameReadbackRecorder readback = nullptr,
        void* readback_data = nullptr, FrameRecorder compositor = nullptr, void* compositor_data = nullptr, SunShadowTargets* shadows = nullptr,
        const SunShadowUniform* shadow_uniform = nullptr, LocalShadowTargets* local_shadows = nullptr, const xr_vector<LocalLightUniform>* local_lights = nullptr,
        LocalLightRecorder local_lighting = nullptr, void* local_data = nullptr, WaterTargets* water = nullptr, SunShadowTargets* rain_shadows = nullptr,
        const WaterSceneUniform* water_uniform = nullptr, FrameInterpassRecorder final_capture = nullptr, void* final_capture_data = nullptr,
        FrameRecorder final_overlay = nullptr, void* final_overlay_data = nullptr, FrameInterpassRecorder display_capture = nullptr,
        void* display_capture_data = nullptr, FrameRecorder display_grade = nullptr, void* display_grade_data = nullptr,
        FrameRecordValidation validate_recording = nullptr, void* validation_data = nullptr);

private:
    static bool validate_recording(void* user_data, xr_string& error);
    FrameRecordValidation m_external_validation{};
    void* m_external_validation_data{};
    ComputeRecorder m_compute{};
    VisibilityRecorder m_visibility{};
    FrameRecorder m_visibility_gbuffer{};
    void* m_visibility_data{};
    void* m_compute_data{};
    RayRecorder m_ray{};
    VsmRecorder m_vsm{};
    void* m_vsm_data{};
    void* m_ray_data{};
    HiZPyramid* m_hiz{};
    MotionVectors* m_motion{};
    bool m_camera_motion_enabled{};
    bool m_hiz_dynamic_mask_enabled{};
    const HiZExclusions* m_hiz_exclusions{};
    FrameCheckedRecorder m_object_velocity{};
    void* m_object_velocity_data{};
    void* m_light_grid_data{};
    FrameRecorder m_hud_depth{};
    ShadowRecorder m_shadow_models{};
    ShadowCasterQuery m_has_shadow_models{};
    void* m_shadow_models_data{};
    static void geometry(const FrameRecordingContext& frame, void* user_data);
    static void record_motion(DeferredFrame& context, const FrameRecordingContext& frame, FrameRecordingContext& geometry_consumers, bool gbuffer_depth);
    static void lighting(const FrameRecordingContext& frame, void* user_data);
    static bool lighting_inputs(uint32_t image_index, const FrameSampledImageSink& sink, void* user_data, xr_string& error);
    static void overlay(const FrameRecordingContext& frame, void* user_data);
    static void foreground(const FrameRecordingContext& frame, void* user_data);
    static void distortion_overlay(const FrameRecordingContext& frame, void* user_data);
    static bool capture_distortion(VkCommandBuffer command, VkImage image, uint32_t index, void* user_data, xr_string& error);
    static bool capture(VkCommandBuffer command, VkImage image, uint32_t index, void* user_data, xr_string& error);
    GBufferTargets* m_targets{};
    SunShadowTargets* m_shadows{};
    SunShadowTargets* m_rain_shadows{};
    SunShadowUniform m_shadow_uniform{};
    FrameSubmissionGraph::Pass m_gbuffer_input_producer_pass = FrameSubmissionGraph::INVALID_PASS;
    FrameSubmissionGraph::Pass m_depth_input_producer_pass = FrameSubmissionGraph::INVALID_PASS;
    LocalShadowTargets* m_local_shadows{};
    const xr_vector<LocalLightUniform>* m_local_lights{};
    LocalLightRecorder m_local_lighting{};
    LocalShadowTargets::FaceMasks m_dynamic_shadow_faces{};
    void* m_local_data{};
    WaterTargets* m_water{};
    WaterSceneUniform m_water_uniform{};
    FrameContext* m_frame{};
    const GpuLevel* m_level{};
    DeferredPass* m_pass{};
    const float* m_mvp{};
    DeferredLight m_light{};
    VkDescriptorSet m_weather_set{};
    WeatherLighting m_weather{};
    FrameRecorder m_ui{};
    void* m_ui_data{};
    FrameRecorder m_hud{};
    void* m_hud_data{};
    FrameRecorder m_models{};
    void* m_models_data{};
    FrameRecorder m_transparent{};
    FrameRecorder m_distortion{};
    FrameRecorder m_rain{};
    void* m_rain_data{};
    void* m_distortion_data{};
    void* m_transparent_data{};
    FrameRecorder m_level_visuals{};
    FrameRecorder m_light_grid{};
    void* m_level_data{};
    bool m_render_world{ true };
    bool m_recorded{};
    FrameRecorder m_compositor{};
    void* m_compositor_data{};
};
} // namespace xray::render::vulkan
