#include "xrEngine/stdafx.h"
#include "xrCommon/xr_string.h"
#include "xrEngine/IGame_Level.h"
#include "VulkanGameDevice.h"
#include "VulkanSettings.h"
#include "VulkanGameLightingMath.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <optional>

namespace xray::render::vulkan
{
namespace
{
LightScreenBounds local_light_bounds(const VulkanLightSnapshot& light, bool volumetric, const LightScreenProjection& projection, VkExtent2D extent)
{
    float radius = volumetric ? std::min(1000.f, light.range * std::max(1.f, light.volumetric_distance)) : light.range;
    auto center = light.position;
    if (!volumetric && light.type == VulkanLightType::Spot)
    {
        Fvector direction;
        direction.set(light.direction[0], light.direction[1], light.direction[2]);
        direction.normalize_safe();
        if (direction.square_magnitude() > 0.f)
        {
            // Bound the spot's spherical sector, including the apex. A full
            // point-light sphere can shade the whole screen for an offscreen beam.
            const float half_angle = std::clamp(light.cone, .15f, 3.f) * .5f;
            const float cosine = std::cos(half_angle);
            const bool narrow = cosine >= std::sqrt(.5f);
            const float offset = radius * (narrow ? .5f / cosine : cosine);
            center[0] += direction.x * offset;
            center[1] += direction.y * offset;
            center[2] += direction.z * offset;
            radius = narrow ? offset : radius * std::sin(half_angle);
        }
    }
    return projection.bounds(center, radius, extent.width, extent.height);
}
} // namespace

void VulkanGameDevice::render_lights(const float (&mvp)[16], bool render_world, const DeferredLight& light, const SunShadowUniform& sun_uniform)
{
    local_uniforms_.clear();
    local_scissors_.clear();
    local_projection_views_.clear();
    const size_t previous_layers = forward_projection_names_.size();
    shadow_candidates_.clear();
    light_candidates_.clear();
    if (render_world && effective_local_lights())
    {
        Fmatrix camera, inverse;
        std::memcpy(&camera, mvp, sizeof(camera));
        inverse.invert_44(camera);
        const LightScreenProjection screen_projection(mvp);
        LocalShadowBudget shadows{ LocalShadowSlots, unsigned(std::max(effective_local_shadow_budget(point_shadow_budget), 0)),
            unsigned(std::max(effective_local_shadow_budget(spot_shadow_budget), 0)) };
        auto shadow_tiles = local_shadows_.tile_requests();
        const VkExtent2D extent = window_.frame().extent();
        const bool volumetric_lights = effective_volumetric_lights();
        unsigned visible_points = 0, visible_spots = 0;
        float receiver_search_range = 0.f;
        for (const auto& snapshot : light_snapshots_)
        {
            if (!snapshot.active ||
                !std::isfinite(snapshot.range) ||
                snapshot.range <= .1f ||
                (snapshot.type != VulkanLightType::Point && snapshot.type != VulkanLightType::Spot && snapshot.type != VulkanLightType::OmniPart) ||
                !std::all_of(snapshot.position.begin(), snapshot.position.end(),
                    [](float value)
                    {
                        return std::isfinite(value);
                    }))
                continue;
            const float dx = snapshot.position[0] - Device.vCameraPosition.x;
            const float dy = snapshot.position[1] - Device.vCameraPosition.y;
            const float dz = snapshot.position[2] - Device.vCameraPosition.z;
            const bool volumetric = volumetric_lights && snapshot.volumetric;
            const auto bounds = local_light_bounds(snapshot, volumetric, screen_projection, extent);
            const VkRect2D scissor{
                {       int32_t(bounds.left),        int32_t(bounds.top) },
                { bounds.right - bounds.left, bounds.bottom - bounds.top }
            };
            const float distance_squared = dx * dx + dy * dy + dz * dz;
            light_candidates_.push_back({ &snapshot, distance_squared, scissor, volumetric });
            const bool spot = snapshot.type == VulkanLightType::Spot;
            if (snapshot.shadow && scissor.extent.width && scissor.extent.height && (spot ? shadows.spot_limit : shadows.point_limit))
            {
                ++(spot ? visible_spots : visible_points);
                receiver_search_range = std::max(receiver_search_range, std::sqrt(distance_squared) + std::clamp(snapshot.range, .2f, 1000.f));
            }
        }
        std::optional<Fvector> receiver;
        if (g_pGameLevel && (visible_points > shadows.point_limit || visible_spots > shadows.spot_limit || visible_points + visible_spots > shadows.total_limit))
        {
            // Look for a receiver only when lights compete for the atlas.
            // Static collision ignores temporary occlusion by passing actors.
            collide::rq_result hit;
            if (g_pGameLevel->ObjectSpace.RayPick(Device.vCameraPosition, Device.vCameraDirection, receiver_search_range, collide::rqtStatic, hit, nullptr))
                receiver.emplace().mad(Device.vCameraPosition, Device.vCameraDirection, hit.range);
        }
        std::sort(light_candidates_.begin(), light_candidates_.end(),
            [](const LightCandidate& a, const LightCandidate& b)
            {
                return a.distance == b.distance ? a.light->id < b.light->id : a.distance < b.distance;
            });
        for (auto& candidate : light_candidates_)
        {
            const auto& scoped_light = *candidate.light;
            const bool spot = scoped_light.type == VulkanLightType::Spot;
            if (!scoped_light.shadow || !(spot ? shadows.spot_limit : shadows.point_limit))
                continue;
            const bool retained =
                std::find(local_shadow_slot_lights_.begin(), local_shadow_slot_lights_.end(), scoped_light.id) != local_shadow_slot_lights_.end();
            const float range = std::clamp(scoped_light.range, .2f, 1000.f);
            const auto& position = scoped_light.position;
            const float view_depth = (position[0] - Device.vCameraPosition.x) * Device.vCameraDirection.x +
                (position[1] - Device.vCameraPosition.y) * Device.vCameraDirection.y +
                (position[2] - Device.vCameraPosition.z) * Device.vCameraDirection.z;
            Fvector center, to_receiver;
            center.set(position[0], position[1], position[2]);
            bool lights_receiver = receiver && to_receiver.sub(*receiver, center).square_magnitude() < range * range;
            candidate.shadow_visible = candidate.scissor.extent.width && candidate.scissor.extent.height;
            if (spot)
            {
                Fvector direction;
                direction.set(scoped_light.direction[0], scoped_light.direction[1], scoped_light.direction[2]);
                direction.normalize_safe();
                const float half_angle = std::clamp(scoped_light.cone, .15f, 3.f) * .5f;
                const float cos_half_angle = std::cos(half_angle);
                lights_receiver = lights_receiver && direction.dotproduct(to_receiver) > to_receiver.magnitude() * cos_half_angle;
            }
            shadow_candidates_
                .emplace_back(local_shadow_priority(candidate.shadow_visible, lights_receiver, candidate.distance, view_depth, retained, scoped_light.id),
                    &candidate);
        }
        std::sort(shadow_candidates_.begin(), shadow_candidates_.end(),
            [](const auto& a, const auto& b)
            {
                return a.first < b.first;
            });
        // The quality budget controls the large maps. Other visible lights
        // keep smaller maps so a change of priority does not remove a shadow.
        std::array<uint64_t, LocalShadowSlots> shadow_lights{};
        std::array<bool, LocalShadowSlots> preferred_resolution{};
        size_t selected = 0;
        const auto assign_shadow = [&](LightCandidate& candidate)
        {
            const auto& scoped_light = *candidate.light;
            candidate.shadow_rank = static_cast<int>(selected);
            shadow_lights[selected] = scoped_light.id;
            preferred_resolution[selected] = shadows.reserve(true, scoped_light.type == VulkanLightType::Spot, candidate.distance, scoped_light.range, true) >= 0;
            ++selected;
        };
        const auto visible = std::count_if(shadow_candidates_.begin(), shadow_candidates_.end(),
            [](const auto& ranked)
            {
                return ranked.second->shadow_visible;
            });
        if (static_cast<size_t>(visible) > shadow_lights.size())
        {
            for (const auto& ranked : shadow_candidates_)
            {
                auto& candidate = *ranked.second;
                if (!candidate.shadow_visible || selected == shadow_lights.size())
                    break;
                if (std::find(local_shadow_slot_lights_.begin(), local_shadow_slot_lights_.end(), candidate.light->id) != local_shadow_slot_lights_.end())
                    assign_shadow(candidate);
            }
        }
        for (const auto& ranked : shadow_candidates_)
        {
            auto& candidate = *ranked.second;
            if (!candidate.shadow_visible || selected == shadow_lights.size())
                break;
            if (candidate.shadow_rank < 0)
                assign_shadow(candidate);
        }
        const auto shadow_slots = retain_local_shadow_slots(local_shadow_slot_lights_, shadow_lights, preferred_resolution, LocalShadowLargeSlots);
        if (vulkan_diagnostic_sample(Device.dwFrame) && visible)
            Msg("[renderer-vulkan] local-shadow.coverage frame=%u visible=%zu mapped=%zu preferred=%u", Device.dwFrame, static_cast<size_t>(visible), selected,
                shadows.used);
        for (const auto& candidate : light_candidates_)
        {
            const auto& light_snapshot = *candidate.light;
            const bool spot = light_snapshot.type == VulkanLightType::Spot;
            const bool volumetric = candidate.volumetric;
            const VkRect2D& scissor = candidate.scissor;
            const int slot = candidate.shadow_rank >= 0 ? shadow_slots[candidate.shadow_rank] : -1;
            if (slot >= 0)
            {
                const uint32_t resolution = preferred_resolution[candidate.shadow_rank] ?
                    local_shadow_resolution(candidate.distance, light_snapshot.range, std::abs(Device.mProject._22), extent.height, LocalShadowSize, light_fade,
                        local_shadow_quality) :
                    LocalShadowMinSize;
                shadow_tiles[slot] = { resolution, spot ? 1u : LocalShadowFaces };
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
            const auto& position = light_snapshot.position;
            local.position_range[0] = position[0];
            local.position_range[1] = position[1];
            local.position_range[2] = position[2];
            local.position_range[3] = std::clamp(light_snapshot.range, .2f, 1000.f);
            for (uint32_t axis = 0; axis < 3; ++axis)
            {
                local.direction_cone[axis] = light_snapshot.direction[axis];
                local.color_type[axis] = std::isfinite(light_snapshot.color[axis]) ? std::max(0.f, light_snapshot.color[axis]) : 0.f;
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
            const auto& texture = light_snapshot.texture;
            local_projection_views_.push_back(light_projection(cookie ? texture : xr_string{}));
            if (cookie && targets_.depth_only() && !failed_light_projections_.count(texture))
            {
                const auto layer = uint32_t(forward_projection_names_.size() + 1);
                if (forward_projection_layers_.try_emplace(local_projection_views_.back(), layer).second)
                    forward_projection_names_.push_back(texture);
            }
            if (cast)
            {
                const float directions[6][3]{
                    {  1,  0,  0 },
                    { -1,  0,  0 },
                    {  0,  1,  0 },
                    {  0, -1,  0 },
                    {  0,  0,  1 },
                    {  0,  0, -1 }
                };
                const float ups[6][3]{
                    { 0, -1,  0 },
                    { 0, -1,  0 },
                    { 0,  0,  1 },
                    { 0,  0, -1 },
                    { 0, -1,  0 },
                    { 0, -1,  0 }
                };
                const uint32_t faces = spot ? 1 : LocalShadowFaces;
                for (uint32_t face = 0; face < faces; ++face)
                {
                    Fvector origin, direction, up;
                    origin.set(position[0], position[1], position[2]);
                    direction.set(directions[face][0], directions[face][1], directions[face][2]);
                    up.set(ups[face][0], ups[face][1], ups[face][2]);
                    if (spot)
                    {
                        direction.set(light_snapshot.direction[0], light_snapshot.direction[1], light_snapshot.direction[2]).normalize_safe();
                        const auto basis_up = spot_shadow_up({ direction.x, direction.y, direction.z }, light_snapshot.right);
                        up.set(basis_up[0], basis_up[1], basis_up[2]);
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
        auto& names = forward_projection_names_;
        if (names.size() != previous_layers)
        {
            VkImageView next{};
            xr_string error;
            if (names.size() <= window_.physical().properties.limits.maxImageArrayLayers && textures_.forward_projection(names, next, error))
            {
                if (auto old = forward_projection_view_)
                    retired_.defer(
                        [this, old]
                        {
                            textures_.release_environment(old);
                        });
                forward_projection_view_ = next;
            }
            else
            {
                Msg("! [renderer-vulkan] Forward+ projection array failed (%zu layers): %s", names.size(), error.c_str());
                // Keep older layers and the individual images used for volumetric lighting.
                for (auto& entry : forward_projection_layers_)
                    if (entry.second > previous_layers)
                        entry.second = 0;
                names.resize(previous_layers);
            }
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
    forward_lighting_.viewport[3] = 0.f;
    forward_lighting_.opaque_points[0] = forward_lighting_.opaque_points[1] = 0;
    std::copy_n(sun_uniform.rain_view_projection, 16, forward_lighting_.rain_projection);
    std::copy_n(sun_uniform.rain_params, 4, forward_lighting_.rain_params);
    forward_lighting_.rain_offset[0] = sun_uniform.rain_receiver_offset;
    std::copy_n(sun_uniform.sun_view_projection, 16, forward_lighting_.sun_projection);
    std::copy_n(sun_uniform.options, 4, forward_lighting_.receiver_options);
    std::copy_n(sun_uniform.ao_settings, 4, forward_lighting_.ao_settings);
    forward_lighting_.ao_offsets = sun_uniform.ao_tap_offsets;
    const bool shadowed_sun = sun_uniform.options[2] >= 0.f && (light.color[0] > 1e-4f || light.color[1] > 1e-4f || light.color[2] > 1e-4f);
    forward_lighting_.receiver_effects = (shadowed_sun ? XRAY_VK_FORWARD_SUN_SHADOW : 0u) | (sun_uniform.options[3] > 0.f ? XRAY_VK_FORWARD_AO : 0u);
    forward_lighting_.extra_blocks = 0;
    forward_extra_.clear();
    deferred_.enable_forward_points(false);
    if (targets_.depth_only() && forward_extent.width && forward_extent.height)
    {
        const auto tile = ForwardLightTiles::tile_size(forward_extent.width, forward_extent.height);
        forward_lighting_.tiles = {};
        const auto count = local_uniforms_.size();
        forward_extra_.resize(count ? (count - 1) / ForwardLightCapacity : 0);
        forward_lighting_.extra_blocks = static_cast<uint32_t>(forward_extra_.size());
        for (size_t i = 0; i < count; ++i)
        {
            const uint32_t slot = i % ForwardLightCapacity;
            const size_t block = i / ForwardLightCapacity;
            auto& tiles = block ? forward_extra_[block - 1].tiles : forward_lighting_.tiles;
            if (!block)
                forward_lighting_.opaque_points[slot / 32] |= 1u << (slot % 32);
            const auto& bounds = local_scissors_[i];
            const uint32_t x = static_cast<uint32_t>(bounds.offset.x);
            const uint32_t y = static_cast<uint32_t>(bounds.offset.y);
            tiles.rectangle(slot, tile, x, y, x + bounds.extent.width, y + bounds.extent.height);
            const auto& sphere = local_uniforms_[i].position_range;
            const auto& eye = forward_lighting_.fog_end_camera;
            const float dx = sphere[0] - eye[1], dy = sphere[1] - eye[2], dz = sphere[2] - eye[3];
            tiles.sphere(slot, std::sqrt(dx * dx + dy * dy + dz * dz), sphere[3]);
        }
        forward_lighting_.tiles.finish();
        for (auto& block : forward_extra_)
            block.tiles.finish();
        forward_lighting_.viewport[3] = 1.f / tile;
    }
    forward_lighting_.viewport[2] = std::clamp(weather_lighting_.sun_color_blend[3], 0.f, 1.f);
    forward_lighting_.hemi_color[3] = render_world && weather_set_ ? 1.f : 0.f;
    forward_lighting_.ambient_color[3] = (weather_lighting_.shared_textures & WeatherLighting::SharedEnvironment) != 0;
    const size_t copied = forward_extra_.empty() ? forward_count : local_uniforms_.size();
    for (size_t i = 0; i < copied; ++i)
    {
        auto& dst = i < ForwardLightCapacity ? forward_lighting_.local[i] : forward_extra_[i / ForwardLightCapacity - 1].lights[i % ForwardLightCapacity];
        std::copy_n(local_uniforms_[i].position_range, 4, dst.position_range);
        std::copy_n(local_uniforms_[i].direction_cone, 4, dst.direction_cone);
        std::copy_n(local_uniforms_[i].color_type, 4, dst.color_type);
        const auto& params = local_uniforms_[i].shadow_params;
        if (targets_.depth_only() && dst.color_type[3] >= .5f)
        {
            float* projection =
                i < ForwardLightCapacity ? forward_lighting_.projectors[i] : forward_extra_[i / ForwardLightCapacity - 1].projectors[i % ForwardLightCapacity];
            projection[3] = 0.f;
            const auto layer = forward_projection_layers_.find(local_projection_views_[i]);
            if (params[3] > 0.f && layer != forward_projection_layers_.end() && layer->second)
            {
                const auto& axis = dst.direction_cone;
                const auto& right = local_uniforms_[i].spot_right;
                const float length2 = axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2];
                const float along = (right[0] * axis[0] + right[1] * axis[1] + right[2] * axis[2]) / std::max(length2, 1e-12f);
                for (unsigned j = 0; j < 3; ++j)
                    projection[j] = right[j] - axis[j] * along;
                const float length = std::hypot(projection[0], projection[1], projection[2]);
                if (length > 1e-6f)
                {
                    const float scale = 1.f / (length * right[3]);
                    for (unsigned j = 0; j < 3; ++j)
                        projection[j] *= scale;
                    projection[3] = float(layer->second);
                    forward_lighting_.receiver_effects |= XRAY_VK_FORWARD_PROJECTION;
                }
            }
        }
        if (targets_.depth_only() && params[2] > .5f)
        {
            // Unshadowed point/spot tags are 0/1. Extend away from this interval
            // so transparent shaders can still use their original cone test.
            const float slot = params[0] / LocalShadowFaces + 1.f;
            dst.color_type[3] = dst.color_type[3] >= .5f ? 1.f + slot : -slot;
            forward_lighting_.receiver_effects |= XRAY_VK_FORWARD_LOCAL_SHADOW;
        }
    }
}
} // namespace xray::render::vulkan
