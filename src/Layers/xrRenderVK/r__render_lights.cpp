#include "xrEngine/stdafx.h"
#include "VulkanGameDevice.h"
#include "VulkanSettings.h"
#include "VulkanGameLightingMath.h"
#include <algorithm>
#include <cmath>
#include <cstring>
namespace xray::render::vulkan
{
void VulkanGameDevice::render_lights(const float (&mvp)[16], bool render_world, const DeferredLight &light,
                                     const SunShadowUniform &sun_uniform)
{
    local_uniforms_.clear();
    local_scissors_.clear();
    local_projection_views_.clear();
    shadow_candidates_.clear();
    light_candidates_.clear();
    if (render_world && effective_local_lights())
    {
        Fmatrix camera, inverse;
        std::memcpy(&camera, mvp, sizeof(camera));
        inverse.invert_44(camera);
        const LightScreenProjection screen_projection(mvp);
        LocalShadowBudget shadows{LocalShadowSlots, unsigned(std::max(effective_local_shadow_budget(point_shadow_budget), 0)),
                                  unsigned(std::max(effective_local_shadow_budget(spot_shadow_budget), 0))};
        std::array<LocalShadowTargets::TileRequest, LocalShadowSlots> shadow_tiles{};
        const bool diagnose_shadow_selection = vulkan_detailed_diagnostics() || sun_uniform.options[1] > .5f;
        const bool sample_shadow_selection = vulkan_diagnostic_sample(Device.dwFrame);
        const bool track_shadow_selection = diagnose_shadow_selection || sample_shadow_selection;
        std::array<DiagnosticShadowSlot, LocalShadowSlots> diagnostic_slots{};
        const VkExtent2D extent = window_.frame().extent();
        for (const auto &snapshot : light_snapshots_)
        {
            if (!snapshot.active || !std::isfinite(snapshot.range) || snapshot.range <= .1f ||
                (snapshot.type != VulkanLightType::Point && snapshot.type != VulkanLightType::Spot &&
                 snapshot.type != VulkanLightType::OmniPart) ||
                !std::all_of(snapshot.position.begin(), snapshot.position.end(),
                             [](float value) { return std::isfinite(value); }))
                continue;
            const float dx = snapshot.position[0] - Device.vCameraPosition.x;
            const float dy = snapshot.position[1] - Device.vCameraPosition.y;
            const float dz = snapshot.position[2] - Device.vCameraPosition.z;
            light_candidates_.push_back({&snapshot, dx * dx + dy * dy + dz * dz});
        }
        std::sort(light_candidates_.begin(), light_candidates_.end(), [](const LightCandidate &a, const LightCandidate &b) {
            return a.distance == b.distance ? a.light->id < b.light->id : a.distance < b.distance;
        });
        for (auto& candidate : light_candidates_)
        {
            const auto& scoped_light = *candidate.light;
            if (!scoped_light.shadow || !(scoped_light.type == VulkanLightType::Spot ? shadows.spot_limit : shadows.point_limit))
                continue;
            const bool retained = std::find(local_shadow_slot_lights_.begin(), local_shadow_slot_lights_.end(),
                scoped_light.id) != local_shadow_slot_lights_.end();
            shadow_candidates_.emplace_back(local_shadow_rank_distance(candidate.distance, retained), &candidate);
        }
        std::sort(shadow_candidates_.begin(), shadow_candidates_.end(), [](const auto& a, const auto& b) {
            return a.first == b.first ? a.second->light->id < b.second->light->id : a.first < b.first;
        });
        std::array<uint64_t, LocalShadowSlots> shadow_lights{};
        for (const auto& ranked : shadow_candidates_)
        {
            auto& candidate = *ranked.second;
            const auto& scoped_light = *candidate.light;
            candidate.shadow_rank = shadows.reserve(true, scoped_light.type == VulkanLightType::Spot,
                candidate.distance, scoped_light.range);
            if (candidate.shadow_rank >= 0)
                shadow_lights[candidate.shadow_rank] = scoped_light.id;
        }
        const auto shadow_slots = retain_local_shadow_slots(local_shadow_slot_lights_, shadow_lights);
        for (const auto &candidate : light_candidates_)
        {
            const auto &light_snapshot = *candidate.light;
            const bool spot = light_snapshot.type == VulkanLightType::Spot;
            const bool volumetric = effective_volumetric_lights() && light_snapshot.volumetric;
            const float light_radius = volumetric ?
                std::min(1000.f, light_snapshot.range * std::max(1.f, light_snapshot.volumetric_distance)) :
                light_snapshot.range;
            const auto bounds = screen_projection.bounds(light_snapshot.position, light_radius, extent.width, extent.height);
            const VkRect2D scissor{{int32_t(bounds.left), int32_t(bounds.top)},
                {bounds.right - bounds.left, bounds.bottom - bounds.top}};
            const int slot = candidate.shadow_rank >= 0 ? shadow_slots[candidate.shadow_rank] : -1;
            if (slot >= 0)
            {
                // Keep the atlas layout stable as the camera turns too. An
                // offscreen reserved light still needs its tile reservation;
                // otherwise every visible light after it can move in the atlas.
                const uint32_t resolution = local_shadow_resolution(candidate.distance, light_snapshot.range,
                    std::abs(Device.mProject._22), extent.height, LocalShadowSize);
                shadow_tiles[slot] = {resolution, spot ? 1u : LocalShadowFaces};
                if (track_shadow_selection)
                    diagnostic_slots[slot] = {light_snapshot.id, 0, shadow_tiles[slot].faces,
                        scissor.extent.width != 0 && scissor.extent.height != 0};
                if (sample_shadow_selection && vulkan_detailed_diagnostics())
                    Msg("[renderer-vulkan] local-shadow.reservation frame=%u rank=%d slot=%d id=%llu "
                        "position=(%.3f,%.3f,%.3f) range=%.3f request=%u", Device.dwFrame, candidate.shadow_rank,
                        slot, static_cast<unsigned long long>(light_snapshot.id), light_snapshot.position[0],
                        light_snapshot.position[1], light_snapshot.position[2], light_snapshot.range, resolution);
            }
            if (!scissor.extent.width || !scissor.extent.height)
                continue;
            LocalLightUniform local{};
            local.debug_mode[0] = sun_uniform.options[1];
            if (volumetric)
            {
                local.debug_mode[1] = std::min(light_snapshot.volumetric_intensity, 1000.f);
                local.debug_mode[2] = std::min(light_snapshot.volumetric_quality, 4.f);
                local.debug_mode[3] = std::min(light_snapshot.volumetric_distance, 1000.f / std::max(light_snapshot.range, .2f));
            }
            std::memcpy(local.inverse_view_projection, &inverse, sizeof(inverse));
            const auto &position = light_snapshot.position;
            local.position_range[0] = position[0];
            local.position_range[1] = position[1];
            local.position_range[2] = position[2];
            local.position_range[3] = std::clamp(light_snapshot.range, .2f, 1000.f);
            for (uint32_t axis = 0; axis < 3; ++axis)
            {
                local.direction_cone[axis] = light_snapshot.direction[axis];
                local.color_type[axis] =
                    std::isfinite(light_snapshot.color[axis]) ? std::max(0.f, light_snapshot.color[axis]) : 0.f;
            }
            local.color_type[3] = spot ? 1.f : 0.f;
            const float cone = std::clamp(light_snapshot.cone, .15f, 3.f);
            local.direction_cone[3] = std::cos(cone * .5f);
            const bool cast = slot >= 0;
            local.shadow_params[0] = cast ? float(slot * LocalShadowFaces) : 0.f;
            local.shadow_params[1] = LocalShadowReceiverOffset;
            local.shadow_params[2] = cast ? 1.f : 0.f;
            const bool cookie = spot && !light_snapshot.texture.empty();
            local.shadow_params[3] = cookie ? 1.f : 0.f;
            for (unsigned axis = 0; axis < 3; ++axis)
                local.spot_right[axis] = light_snapshot.right[axis];
            local.spot_right[3] = std::tan(cone * .5f);
            local_projection_views_.push_back(light_projection(cookie ? light_snapshot.texture : std::string{}));
            if (cast)
            {
                const float directions[6][3]{{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
                const float ups[6][3]{{0, -1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}, {0, -1, 0}, {0, -1, 0}};
                const uint32_t faces = spot ? 1 : LocalShadowFaces;
                for (uint32_t face = 0; face < faces; ++face)
                {
                    Fvector origin, direction, up;
                    origin.set(position[0], position[1], position[2]);
                    direction.set(directions[face][0], directions[face][1], directions[face][2]);
                    up.set(ups[face][0], ups[face][1], ups[face][2]);
                    if (spot)
                    {
                        direction
                            .set(light_snapshot.direction[0], light_snapshot.direction[1], light_snapshot.direction[2])
                            .normalize_safe();
                        up.set(0.f, std::abs(direction.y) > .95f ? 0.f : 1.f, std::abs(direction.y) > .95f ? 1.f : 0.f);
                    }
                    Fmatrix view, projection, vp;
                    view.build_camera_dir(origin, direction, up);
                    projection.build_projection(spot ? cone : 1.57079632679f, 1.f, .1f, local.position_range[3]);
                    vp.mul(projection, view);
                    std::memcpy(local.shadow_matrices[face], &vp, sizeof(vp));
                }
            }
            local_uniforms_.push_back(local);
            local_scissors_.push_back(scissor);
        }
        local_shadows_.layout_tiles(shadow_tiles);
        // The atlas can downsize a light while packing it. Match the guard
        // texels to the allocated tile, and leave spot cones and cookies alone.
        for (auto& local : local_uniforms_)
        {
            if (local.color_type[3] >= .5f || local.shadow_params[2] < .5f)
                continue;
            const uint32_t slot = static_cast<uint32_t>(local.shadow_params[0]) / LocalShadowFaces;
            const uint32_t size = local_shadows_.face_extent(slot, 0).width;
            for (auto& matrix : local.shadow_matrices)
                pad_point_shadow_projection(matrix, size);
        }
        if (track_shadow_selection)
        {
            for (unsigned slot = 0; slot < diagnostic_slots.size(); ++slot)
                if (diagnostic_slots[slot].id)
                    diagnostic_slots[slot].size = local_shadows_.face_extent(slot, 0).width;
            if (sample_shadow_selection || diagnostic_slots != diagnostic_shadow_slots_)
            {
                diagnostic_shadow_slots_ = diagnostic_slots;
                std::string slots;
                unsigned visible_slots = 0;
                for (unsigned slot = 0; slot < diagnostic_slots.size(); ++slot)
                {
                    const auto& entry = diagnostic_slots[slot];
                    if (entry.id)
                        slots += " " + std::to_string(slot) + "=" + std::to_string(entry.id) +
                            "(" + std::to_string(entry.faces) + "x" + std::to_string(entry.size) + ")";
                    if (entry.visible)
                        visible_slots |= 1u << slot;
                }
                Msg("[renderer-vulkan] local-shadow.selection frame=%u camera=(%.3f,%.3f,%.3f) slots:%s",
                    Device.dwFrame, Device.vCameraPosition.x, Device.vCameraPosition.y, Device.vCameraPosition.z,
                    slots.c_str());
                if (vulkan_detailed_diagnostics())
                    Msg("[renderer-vulkan] local-shadow.detail frame=%u visible-slots=0x%x look=(%.4f,%.4f,%.4f)",
                        Device.dwFrame, visible_slots, Device.vCameraDirection.x, Device.vCameraDirection.y,
                        Device.vCameraDirection.z);
            }
        }
        if (sample_shadow_selection && vulkan_detailed_diagnostics())
        {
            uint32_t full_scissors = 0;
            uint64_t scissor_pixels = 0;
            for (const auto &scissor : local_scissors_)
            {
                full_scissors += scissor.extent.width == extent.width && scissor.extent.height == extent.height;
                scissor_pixels += uint64_t(scissor.extent.width) * scissor.extent.height;
            }
            Msg("[renderer-vulkan] local-light.scissors frame=%u lights=%zu full=%u pixels=%llu", Device.dwFrame,
                local_scissors_.size(), full_scissors, static_cast<unsigned long long>(scissor_pixels));
            for (const auto& light_uniform : local_uniforms_)
            {
                if (light_uniform.shadow_params[2] < .5f)
                    continue;
                const unsigned slot = unsigned(light_uniform.shadow_params[0]) / LocalShadowFaces;
                const auto& position_range = light_uniform.position_range;
                Msg("[renderer-vulkan] local-shadow.light frame=%u slot=%u faces=%u size=%u pos=(%.3f,%.3f,%.3f) "
                    "range=%.3f volume=%.3f",
                    Device.dwFrame, slot, diagnostic_slots[slot].faces, diagnostic_slots[slot].size,
                    position_range[0], position_range[1], position_range[2], position_range[3], light_uniform.debug_mode[1]);
            }
        }
    }
    std::copy_n(light.direction_ambient, 4, forward_lighting_.sun_direction_ambient);
    std::copy_n(sun_uniform.ambient_color, 4, forward_lighting_.ambient_color);
    std::copy_n(sun_uniform.hemi_color, 4, forward_lighting_.hemi_color);
    std::copy_n(light.color, 3, forward_lighting_.sun_color_count);
    const uint32_t forward_count = std::min<size_t>(local_uniforms_.size(), ForwardLightCapacity);
    forward_lighting_.sun_color_count[3] = static_cast<float>(forward_count);
    const VkExtent2D forward_extent = window_.frame().extent();
    forward_lighting_.viewport[0] = forward_extent.width ? 1.f / forward_extent.width : 0.f;
    forward_lighting_.viewport[1] = forward_extent.height ? 1.f / forward_extent.height : 0.f;
    forward_lighting_.viewport[2] = std::clamp(weather_lighting_.sun_color_blend[3], 0.f, 1.f);
    forward_lighting_.hemi_color[3] = render_world && weather_set_ ? 1.f : 0.f;
    forward_lighting_.ambient_color[3] = (weather_lighting_.shared_textures & WeatherLighting::SharedEnvironment) != 0;
    for (uint32_t i = 0; i < forward_count; ++i)
    {
        std::copy_n(local_uniforms_[i].position_range, 4, forward_lighting_.local[i].position_range);
        std::copy_n(local_uniforms_[i].direction_cone, 4, forward_lighting_.local[i].direction_cone);
        std::copy_n(local_uniforms_[i].color_type, 4, forward_lighting_.local[i].color_type);
    }
}
} // namespace xray::render::vulkan
