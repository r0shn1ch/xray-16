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
        const VkExtent2D extent = window_.frame().extent();
        const bool volumetric_lights = effective_volumetric_lights();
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
            const bool volumetric = volumetric_lights && snapshot.volumetric;
            const float light_radius = volumetric ?
                std::min(1000.f, snapshot.range * std::max(1.f, snapshot.volumetric_distance)) : snapshot.range;
            const auto bounds = screen_projection.bounds(snapshot.position, light_radius, extent.width, extent.height);
            const VkRect2D scissor{{int32_t(bounds.left), int32_t(bounds.top)},
                {bounds.right - bounds.left, bounds.bottom - bounds.top}};
            light_candidates_.push_back({&snapshot, dx * dx + dy * dy + dz * dz, scissor, volumetric});
        }
        std::sort(light_candidates_.begin(), light_candidates_.end(), [](const LightCandidate &a, const LightCandidate &b) {
            return a.distance == b.distance ? a.light->id < b.light->id : a.distance < b.distance;
        });
        for (auto& candidate : light_candidates_)
        {
            const auto& scoped_light = *candidate.light;
            const bool spot = scoped_light.type == VulkanLightType::Spot;
            if (!scoped_light.shadow || !(spot ? shadows.spot_limit : shadows.point_limit))
                continue;
            const bool retained = std::find(local_shadow_slot_lights_.begin(), local_shadow_slot_lights_.end(),
                scoped_light.id) != local_shadow_slot_lights_.end();
            const float range = std::clamp(scoped_light.range, .2f, 1000.f);
            bool inside_light = candidate.distance <= range * range;
            candidate.shadow_visible = candidate.scissor.extent.width && candidate.scissor.extent.height;
            if (spot && !candidate.volumetric)
            {
                Fvector direction, to_camera, center;
                direction.set(scoped_light.direction[0], scoped_light.direction[1], scoped_light.direction[2]);
                direction.normalize_safe();
                center.set(scoped_light.position[0], scoped_light.position[1], scoped_light.position[2]);
                to_camera.sub(Device.vCameraPosition, center);
                const float half_angle = std::clamp(scoped_light.cone, .15f, 3.f) * .5f;
                const float cos_half_angle = std::cos(half_angle);
                if (direction.square_magnitude() > 0.f)
                {
                    inside_light = inside_light && direction.dotproduct(to_camera) >=
                        std::sqrt(candidate.distance) * cos_half_angle;
                    // Bound the spherical sector of the light, including its apex.
                    // Its full influence sphere can cover the screen even when the beam points away.
                    const bool narrow = cos_half_angle >= std::sqrt(.5f);
                    const float offset = range * (narrow ? .5f / cos_half_angle : cos_half_angle);
                    center.mad(direction, offset);
                    const float bound_radius = narrow ? offset : range * std::sin(half_angle);
                    const auto beam = screen_projection.bounds({center.x, center.y, center.z}, bound_radius,
                        extent.width, extent.height);
                    candidate.shadow_visible = candidate.shadow_visible && beam.left < beam.right && beam.top < beam.bottom;
                }
            }
            shadow_candidates_.emplace_back(local_shadow_priority(candidate.shadow_visible, inside_light,
                candidate.distance, retained, scoped_light.id), &candidate);
        }
        std::sort(shadow_candidates_.begin(), shadow_candidates_.end(), [](const auto& a, const auto& b) {
            return a.first < b.first;
        });
        std::array<LightCandidate*, LocalShadowSlots> selected{};
        for (const auto& ranked : shadow_candidates_)
        {
            auto& candidate = *ranked.second;
            const auto& scoped_light = *candidate.light;
            const int rank = shadows.reserve(true, scoped_light.type == VulkanLightType::Spot,
                candidate.distance, scoped_light.range, candidate.shadow_visible);
            if (rank >= 0)
                selected[rank] = &candidate;
        }
        const auto previous_lights = local_shadow_slot_lights_;
        const auto previously_selected = [&previous_lights](const LightCandidate& candidate) {
            return std::find(previous_lights.begin(), previous_lights.end(), candidate.light->id) != previous_lights.end();
        };
        // A visible light losing its budget fades out before a challenger uses
        // the slot. Keep the existing point and spot budgets during the transition.
        constexpr float shadow_transition_seconds = .18f;
        const float strength_step = std::clamp(Device.fTimeDelta / shadow_transition_seconds, 0.f, 1.f);
        std::array<bool, LocalShadowSlots> fading{};
        for (auto& candidate : light_candidates_)
        {
            if (!candidate.shadow_visible || !candidate.light->shadow || !previously_selected(candidate) ||
                std::find(selected.begin(), selected.end(), &candidate) != selected.end())
                continue;
            const auto previous = std::find(previous_lights.begin(), previous_lights.end(), candidate.light->id);
            if (local_shadow_slot_strength_[previous - previous_lights.begin()] <= strength_step)
                continue;
            const bool spot = candidate.light->type == VulkanLightType::Spot;
            const auto challenger = std::find_if(selected.rbegin(), selected.rend(), [&](const LightCandidate* incoming) {
                return incoming && !previously_selected(*incoming) &&
                    (incoming->light->type == VulkanLightType::Spot) == spot;
            });
            if (challenger != selected.rend())
            {
                *challenger = &candidate;
                fading[challenger.base() - selected.begin() - 1] = true;
            }
        }
        std::array<uint64_t, LocalShadowSlots> shadow_lights{};
        for (size_t rank = 0; rank < selected.size(); ++rank)
            if (auto* candidate = selected[rank])
            {
                candidate->shadow_rank = static_cast<int>(rank);
                shadow_lights[rank] = candidate->light->id;
            }
        const auto shadow_slots = retain_local_shadow_slots(local_shadow_slot_lights_, shadow_lights);
        for (size_t rank = 0; rank < selected.size(); ++rank)
        {
            const int slot = shadow_slots[rank];
            if (slot < 0)
                continue;
            auto& strength = local_shadow_slot_strength_[slot];
            const float previous = previous_lights[slot] == shadow_lights[rank] ? strength : 0.f;
            strength = selected[rank]->shadow_visible ?
                std::clamp(previous + (fading[rank] ? -strength_step : strength_step), 0.f, 1.f) : 0.f;
        }
        for (const auto &candidate : light_candidates_)
        {
            const auto &light_snapshot = *candidate.light;
            const bool spot = light_snapshot.type == VulkanLightType::Spot;
            const bool volumetric = candidate.volumetric;
            const VkRect2D& scissor = candidate.scissor;
            const int slot = candidate.shadow_rank >= 0 ? shadow_slots[candidate.shadow_rank] : -1;
            if (slot >= 0)
            {
                // Keep the atlas layout stable as the camera turns too. An
                // offscreen reserved light still needs its tile reservation;
                // otherwise every visible light after it can move in the atlas.
                const uint32_t resolution = local_shadow_resolution(candidate.distance, light_snapshot.range,
                    std::abs(Device.mProject._22), extent.height, LocalShadowSize);
                shadow_tiles[slot] = {resolution, spot ? 1u : LocalShadowFaces};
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
            const float strength = slot >= 0 ? local_shadow_slot_strength_[slot] : 0.f;
            const bool cast = candidate.shadow_visible && strength > 0.f;
            local.shadow_params[0] = cast ? float(slot * LocalShadowFaces) : 0.f;
            local.shadow_params[1] = LocalShadowReceiverOffset;
            // Values above .5 identify a shadowed draw. The rest of the
            // interval through 1 is the fade weight used by the shader.
            local.shadow_params[2] = cast ? .5f + .5f * strength : 0.f;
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
