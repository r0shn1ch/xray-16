#version 450
#extension GL_GOOGLE_include_directive : require
#ifdef FORWARD_VOLUME
layout(set = 0, binding = 1) uniform sampler2D depth_buffer;
layout(push_constant) uniform Volume { vec4 fog_plane; } volume_params;
#else
#include "local_light_surface.glsl"
#ifdef GBUFFER_MSAA
layout(set = 0, binding = 0) uniform sampler2DMS albedo_buffer;
layout(set = 0, binding = 1) uniform sampler2DMS normal_buffer;
layout(set = 0, binding = 2) uniform sampler2DMS depth_buffer;
layout(set = 0, binding = 5) uniform sampler2DMS surface_buffer;
#else
layout(set = 0, binding = 0) uniform sampler2D albedo_buffer;
layout(set = 0, binding = 1) uniform sampler2D normal_buffer;
layout(set = 0, binding = 2) uniform sampler2D depth_buffer;
layout(set = 0, binding = 5) uniform sampler2D surface_buffer;
#endif
#endif
layout(set = 1, binding = 0) uniform sampler2DArray shadow_array;
layout(set = 1, binding = 3) uniform sampler2DArray static_shadow_array;
layout(set = 1, binding = 1, std140) uniform LocalLight {
    mat4 inverse_view_projection;
    mat4 shadow_matrices[6];
    vec4 position_range;
    vec4 direction_cone;
    vec4 color_type;
    vec4 shadow_params;
    vec4 spot_right;
    vec4 debug_mode;
    ivec4 shadow_tiles[6];
} light;
layout(set=1,binding=2) uniform sampler2D spot_projection;
layout(location = 0) in vec2 texcoord;
layout(location = 0) out vec4 pixel_color;

#ifndef FORWARD_VOLUME
ivec2 gbuffer_pixel(vec2 uv, ivec2 size)
{
    return clamp(ivec2(uv * vec2(size)), ivec2(0), size - 1);
}

float gbuffer_depth(vec2 uv, int sample_index)
{
#ifdef GBUFFER_MSAA
    return texelFetch(depth_buffer, gbuffer_pixel(uv, textureSize(depth_buffer)), sample_index).r;
#else
    return texture(depth_buffer, uv).r;
#endif
}

float gbuffer_depth_at(ivec2 pixel, int sample_index)
{
#ifdef GBUFFER_MSAA
    return texelFetch(depth_buffer, pixel, sample_index).r;
#else
    return texelFetch(depth_buffer, pixel, 0).r;
#endif
}

vec3 shadow_receiver_plane(vec2 uv, float depth, vec3 world, int sample_index)
{
#ifdef GBUFFER_MSAA
    ivec2 size = textureSize(depth_buffer);
#else
    ivec2 size = textureSize(depth_buffer, 0);
#endif
    ivec2 pixel = gbuffer_pixel(uv, size);
    ivec2 last = size - 1;
    float left = gbuffer_depth_at(ivec2(max(pixel.x - 1, 0), pixel.y), sample_index);
    float right = gbuffer_depth_at(ivec2(min(pixel.x + 1, last.x), pixel.y), sample_index);
    float above = gbuffer_depth_at(ivec2(pixel.x, max(pixel.y - 1, 0)), sample_index);
    float below = gbuffer_depth_at(ivec2(pixel.x, min(pixel.y + 1, last.y)), sample_index);
    // One-sided slopes stay on the receiver at silhouettes. At a viewport
    // edge use the available interior neighbor. A one-texel axis is flat.
    vec2 before = vec2(left, above) - depth;
    vec2 after = vec2(right, below) - depth;
    bool use_left = pixel.x > 0 && (pixel.x == last.x || abs(before.x) < abs(after.x));
    bool use_above = pixel.y > 0 && (pixel.y == last.y || abs(before.y) < abs(after.y));
    vec2 step_ndc = vec2(use_left ? -2.0 : 2.0, use_above ? 2.0 : -2.0) / vec2(size);
    // An isolated receiver can have background on both sides of an axis.
    // Retain the lateral step and ignore the unsupported depth slope.
    vec2 delta = mix(vec2(use_left ? before.x : after.x, use_above ? before.y : after.y),
        vec2(0.0), greaterThan(before * after, vec2(0.0)));
    vec4 depth_column = light.inverse_view_projection[2];
    vec4 x = light.inverse_view_projection[0] * step_ndc.x + depth_column * delta.x;
    vec4 y = light.inverse_view_projection[1] * step_ndc.y + depth_column * delta.y;
    // The homogeneous scale cancels when comparing the normal's direction.
    vec3 dx = x.xyz - world * x.w;
    vec3 dy = y.xyz - world * y.w;
    vec3 plane = cross(dx, dy);
    float area_squared = dot(plane, plane);
    // Test how close the axes are to parallel. Foreshortening can make one
    // step much longer than the other without making the plane degenerate.
    float axis_product = dot(dx, dx) * dot(dy, dy);
    return area_squared > max(1e-24, axis_product * 4e-4)
        ? plane * inversesqrt(area_squared) : vec3(0.0);
}

vec4 gbuffer_albedo(vec2 uv, int sample_index)
{
#ifdef GBUFFER_MSAA
    return texelFetch(albedo_buffer, gbuffer_pixel(uv, textureSize(albedo_buffer)), sample_index);
#else
    return texture(albedo_buffer, uv);
#endif
}

vec4 gbuffer_normal(vec2 uv, int sample_index)
{
#ifdef GBUFFER_MSAA
    return texelFetch(normal_buffer, gbuffer_pixel(uv, textureSize(normal_buffer)), sample_index);
#else
    return texture(normal_buffer, uv);
#endif
}

vec4 gbuffer_surface(vec2 uv, int sample_index)
{
#ifdef GBUFFER_MSAA
    return texelFetch(surface_buffer, gbuffer_pixel(uv, textureSize(surface_buffer)), sample_index);
#else
    return texture(surface_buffer, uv);
#endif
}

#endif
int shadow_layer(ivec4 tile)
{
    return tile.w >= 0 ? tile.w : ~tile.w;
}

bool valid_shadow_tile(ivec4 tile, ivec3 atlas)
{
    return tile.z > 0 && shadow_layer(tile) < atlas.z &&
        all(greaterThanEqual(tile.xy, ivec2(0))) &&
        all(lessThanEqual(tile.xy, atlas.xy - ivec2(tile.z)));
}

float shadow_depth(ivec2 pixel, ivec4 tile)
{
    ivec3 position = ivec3(pixel, shadow_layer(tile));
    float depth = texelFetch(static_shadow_array, position, 0).r;
    if (tile.w >= 0)
        depth = min(depth, texelFetch(shadow_array, position, 0).r);
    return depth;
}

float shadow_tent_block(ivec4 tile, ivec2 first, vec2 atlas_texel, vec2 grid,
    vec2 depth_gradient, float reference_depth, vec2 wx, vec2 wy)
{
    // Gather components are (0,1), (1,1), (1,0), (0,0) in the block.
    vec2 uv = vec2(tile.xy + first + 1) * atlas_texel;
    vec3 position = vec3(uv, float(shadow_layer(tile)));
    vec4 depths = textureGather(static_shadow_array, position);
    if (tile.w >= 0)
        depths = min(depths, textureGather(shadow_array, position));
    float offset = dot(depth_gradient, vec2(first) - grid);
    vec4 correction = offset + depth_gradient.x * vec4(0, 1, 1, 0) +
        depth_gradient.y * vec4(1, 1, 0, 0);
    vec4 receiver = reference_depth + clamp(correction, -.01, .01);
    return dot(step(receiver, depths), wx.xyyx * wy.yyxx);
}

float shadow_tent(ivec4 tile, ivec3 atlas, vec2 uv, vec2 gradient, float reference_depth)
{
    vec2 grid = uv * float(tile.z) - .5;
    ivec2 center = ivec2(floor(grid));
    vec2 f = grid - vec2(center);
    vec4 wx = vec4(1.0 - f.x, 2.0 - f.x, 1.0 + f.x, f.x);
    vec4 wy = vec4(1.0 - f.y, 2.0 - f.y, 1.0 + f.y, f.y);
    vec2 depth_gradient = gradient / float(tile.z);
    if (all(greaterThanEqual(center, ivec2(1))) && all(lessThan(center, ivec2(tile.z - 2))))
    {
        vec2 atlas_texel = 1.0 / vec2(atlas.xy);
        return (shadow_tent_block(tile, center + ivec2(-1, -1), atlas_texel, grid, depth_gradient,
                    reference_depth, wx.xy, wy.xy) +
                shadow_tent_block(tile, center + ivec2(1, -1), atlas_texel, grid, depth_gradient,
                    reference_depth, wx.zw, wy.xy) +
                shadow_tent_block(tile, center + ivec2(-1, 1), atlas_texel, grid, depth_gradient,
                    reference_depth, wx.xy, wy.zw) +
                shadow_tent_block(tile, center + ivec2(1, 1), atlas_texel, grid, depth_gradient,
                    reference_depth, wx.zw, wy.zw)) * (1.0 / 16.0);
    }
    // At atlas tile boundaries each tap must stay on the same light face.
    float lit = 0.0;
    for (int y = 0; y < 4; ++y)
        for (int x = 0; x < 4; ++x)
        {
            ivec2 pixel = clamp(center + ivec2(x - 1, y - 1), ivec2(0), ivec2(tile.z - 1));
            float tap_depth = reference_depth + clamp(dot(depth_gradient, vec2(pixel) - grid), -.01, .01);
            lit += step(tap_depth, shadow_depth(pixel + tile.xy, tile)) * wx[x] * wy[y];
        }
    return lit * (1.0 / 16.0);
}

float shadow_face_visibility(int face, ivec3 atlas, vec3 world, vec3 receiver,
    vec3 plane, vec3 shading_normal, bool volume)
{
    ivec4 tile = light.shadow_tiles[face];
    if (!valid_shadow_tile(tile, atlas)) return -1.0;
    vec4 clip = light.shadow_matrices[face] * vec4(world, 1.0);
    if (clip.w <= 0.0) return -1.0;
    vec3 projected = clip.xyz / clip.w;
    vec2 uv = projected.xy * 0.5 + 0.5;
    if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0))) ||
        projected.z <= 0.0 || projected.z >= 1.0) return -1.0;
    // A perspective shadow map has no coverage before its near plane.
    // With a 0.1 m near plane this transition spans roughly 1.4 cm.
    float coverage = smoothstep(0.0, 0.125, projected.z);
    if (volume)
    {
        ivec2 pixel = clamp(ivec2(uv * float(tile.z)), ivec2(0), ivec2(tile.z - 1));
        float nearest_depth = shadow_depth(tile.xy + pixel, tile);
        return projected.z <= nearest_depth + 0.0001 ? 1.0 : 1.0 - coverage;
    }
    vec4 receiver_clip = light.shadow_matrices[face] * vec4(receiver, 1.0);
    if (receiver_clip.w <= 0.0) return -1.0;
    float reference_depth = receiver_clip.z / receiver_clip.w;
    // Correct each PCF tap to the receiver plane. A single centre depth
    // self-shadows sloped faces when the light texel covers several pixels.
    // At a depth discontinuity fade toward the biased centre comparison.
    // A bump map changes lighting, but does not tilt the shadow receiver.
    float alignment = abs(dot(plane, shading_normal));
    vec2 gradient = vec2(0.0);
    if (alignment > .35)
    {
        vec3 tangent = normalize(cross(plane, abs(plane.y) < .9 ? vec3(0,1,0) : vec3(1,0,0)));
        vec3 bitangent = cross(plane, tangent);
        vec4 tx = light.shadow_matrices[face] * vec4(tangent, 0.0);
        vec4 ty = light.shadow_matrices[face] * vec4(bitangent, 0.0);
        vec3 dx = (tx.xyz - projected * tx.w) / clip.w;
        vec3 dy = (ty.xyz - projected * ty.w) / clip.w;
        vec2 ux = dx.xy * .5, uy = dy.xy * .5;
        float determinant = ux.x * uy.y - ux.y * uy.x;
        if (abs(determinant) > 1e-12)
            gradient = vec2(uy.y * dx.z - ux.y * dy.z, ux.x * dy.z - uy.x * dx.z) *
                (smoothstep(.35, .65, alignment) / determinant);
    }
    return mix(1.0, shadow_tent(tile, atlas, uv, gradient, reference_depth), coverage);
}

float shadow_visibility(vec3 world, vec3 delta, vec3 plane, vec3 shading_normal, bool volume)
{
    if (light.shadow_params.z < 0.5) return 1.0;
    float strength = clamp(2.0 * light.shadow_params.z - 1.0, 0.0, 1.0);
    bool point_light = light.color_type.w < 0.5;
    vec3 axes = abs(delta);
    int axis = axes.x >= axes.y && axes.x >= axes.z ? 0 : axes.y >= axes.z ? 1 : 2;
    int face = point_light ? 2 * axis + (delta[axis] < 0.0 ? 1 : 0) : 0;
    ivec3 atlas = textureSize(shadow_array, 0);
    // Apply the receiver bias in world units before projecting into each face.
    vec3 receiver = volume ? world : world - normalize(delta) * light.shadow_params.y;
    float visibility_sum = shadow_face_visibility(face, atlas, world, receiver, plane, shading_normal, volume);
    if (visibility_sum < 0.0) return 1.0;
    int face_size = light.shadow_tiles[face].z;
    if (!point_light || face_size <= 4) return mix(1.0, visibility_sum, strength);

    // pad_point_shadow_projection shrinks each face by four texels total.
    // A neighbouring face can contribute only inside that projected overlap.
    float edge = axes[axis] * (1.0 - 4.0 / float(face_size));
    bvec3 overlaps = greaterThan(axes, vec3(edge));
    overlaps[axis] = false;
    if (!any(overlaps)) return mix(1.0, visibility_sum, strength);
    float weight_sum = 1.0;
    for (int neighbour = 0; neighbour < 3; ++neighbour)
    {
        if (!overlaps[neighbour]) continue;
        int neighbour_face = 2 * neighbour + (delta[neighbour] < 0.0 ? 1 : 0);
        float sample_visibility = shadow_face_visibility(neighbour_face, atlas, world, receiver, plane, shading_normal, volume);
        if (sample_visibility < 0.0) continue;
        float weight = smoothstep(edge, axes[axis], axes[neighbour]);
        visibility_sum += sample_visibility * weight;
        weight_sum += weight;
    }
    return mix(1.0, visibility_sum / weight_sum, strength);
}

vec3 volumetric_light(vec2 uv, float depth)
{
    if (light.debug_mode.y <= 0.0 || light.debug_mode.z <= 0.0 || light.debug_mode.w <= 0.0)
        return vec3(0.0);
    vec2 clip_xy = vec2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    vec4 near_clip = light.inverse_view_projection * vec4(clip_xy, 0.0, 1.0);
    vec4 far_clip = light.inverse_view_projection * vec4(clip_xy, min(depth, 0.99999), 1.0);
    if (abs(near_clip.w) < 1e-6 || abs(far_clip.w) < 1e-6) return vec3(0.0);
    vec3 origin = near_clip.xyz / near_clip.w;
    vec3 segment = far_clip.xyz / far_clip.w - origin;
    float segment_length = length(segment);
    if (segment_length < 1e-5) return vec3(0.0);
    vec3 ray = segment / segment_length;
    float radius = max(light.position_range.w * light.debug_mode.w, 0.01);
    vec3 from_center = origin - light.position_range.xyz;
    float b = dot(from_center, ray);
    float discriminant = b * b - dot(from_center, from_center) + radius * radius;
    if (discriminant <= 0.0) return vec3(0.0);
    float root = sqrt(discriminant);
    float start = max(-b - root, 0.0);
    float end = min(-b + root, segment_length);
    if (end <= start) return vec3(0.0);
    int steps = int(clamp(ceil(8.0 * light.debug_mode.z), 4.0, 32.0));
    float step_length = (end - start) / float(steps);
    float sum = 0.0;
    for (int i = 0; i < steps; ++i)
    {
        vec3 world = origin + ray * (start + (float(i) + 0.5) * step_length);
        vec3 delta = world - light.position_range.xyz;
        float distance_squared = dot(delta, delta);
        if (distance_squared < 1e-10) continue;
        float attenuation = max(1.0 - distance_squared / (radius * radius), 0.0);
        if (light.color_type.w >= 0.5)
            attenuation *= smoothstep(light.direction_cone.w, min(1.0, light.direction_cone.w + 0.05),
                dot(normalize(delta), normalize(light.direction_cone.xyz)));
        if (light.shadow_params.w > 0.5)
        {
            vec3 direction = normalize(light.direction_cone.xyz);
            vec3 right = normalize(light.spot_right.xyz - direction * dot(light.spot_right.xyz, direction));
            vec3 up = cross(direction, right);
            float z = dot(delta, direction);
            vec2 projection_uv = vec2(dot(delta, right), -dot(delta, up)) /
                max(z * light.spot_right.w, 1e-6) * .5 + .5;
            if (z <= 0.0 || any(lessThan(projection_uv, vec2(0.0))) || any(greaterThan(projection_uv, vec2(1.0))))
                attenuation = 0.0;
            else
                attenuation *= textureLod(spot_projection, projection_uv, 0.0).r;
        }
        sum += attenuation * shadow_visibility(world, delta, vec3(0.0), vec3(0.0), true);
    }
    return light.color_type.rgb * (sum * step_length / radius) * light.debug_mode.y;
}

#ifdef FORWARD_VOLUME
void main()
{
    float depth = texture(depth_buffer, texcoord).r;
    vec3 radiance = volumetric_light(texcoord, depth);
    if (depth < 0.99999)
    {
        vec2 ndc = vec2(texcoord.x * 2.0 - 1.0, 1.0 - texcoord.y * 2.0);
        vec4 clip = light.inverse_view_projection * vec4(ndc, depth, 1.0);
        vec3 world = clip.xyz / max(abs(clip.w), 1e-6) * sign(clip.w);
        radiance *= clamp(dot(vec4(world, 1.0), volume_params.fog_plane), 0.0, 1.0);
    }
    pixel_color = vec4(radiance, 0.0);
}
#else
void shade_local_light_sample(int sample_index, out vec4 output_color)
{
    // Use the base panel's G-buffer coordinates in the four-panel view.
    vec2 screen_uv = light.debug_mode.x > 0.5 && light.debug_mode.x < 1.5 ?
        texcoord * 2.0 : texcoord;
    float depth = gbuffer_depth(screen_uv, sample_index);
    vec2 ndc = vec2(screen_uv.x * 2.0 - 1.0, 1.0 - screen_uv.y * 2.0);
    vec4 world_clip = light.inverse_view_projection * vec4(ndc, depth, 1.0);
    vec3 world = world_clip.xyz / max(abs(world_clip.w), 1e-6) * sign(world_clip.w);
    if (any(greaterThanEqual(screen_uv, vec2(1.0))))
    { output_color = vec4(0.0); return; }
    vec3 volume = volumetric_light(screen_uv, depth);
    if (depth >= 0.99999) { output_color = vec4(volume, 0.0); return; }
    float fog_visibility = clamp(dot(vec4(world, 1.0), shadow.fog_plane), 0.0, 1.0);
    vec3 delta = world - light.position_range.xyz;
    float distance_squared = dot(delta, delta);
    float range = max(light.position_range.w, 0.01);
    float range_squared = range * range;
    if (distance_squared >= range_squared || distance_squared <= 1e-10)
    { output_color = vec4(volume, 0.0); return; }
    vec3 to_light = -delta * inversesqrt(distance_squared);
    float attenuation = max(1.0 - distance_squared / range_squared, 0.0);
    if (light.color_type.w >= 0.5)
        attenuation *= smoothstep(light.direction_cone.w, min(1.0, light.direction_cone.w + 0.05),
            dot(-to_light, normalize(light.direction_cone.xyz)));
    if(light.shadow_params.w>0.5)
    {
        vec3 direction=normalize(light.direction_cone.xyz);
        vec3 right=normalize(light.spot_right.xyz-direction*dot(light.spot_right.xyz,direction));
        vec3 up=cross(direction,right);
        float z=dot(delta,direction);
        vec2 projection_uv=vec2(dot(delta,right),-dot(delta,up))/max(z*light.spot_right.w,1e-6)*.5+.5;
        if(z<=0.0 || any(lessThan(projection_uv,vec2(0))) || any(greaterThan(projection_uv,vec2(1))))
        {output_color=vec4(volume,0);return;}
        attenuation*=texture(spot_projection,projection_uv).r;
    }
    vec3 fogged_volume = volume * fog_visibility;
    if (attenuation <= 0.0 || fog_visibility <= 0.0)
    { output_color = vec4(fogged_volume, 0.0); return; }
    vec4 encoded_normal = gbuffer_normal(screen_uv, sample_index);
    vec3 normal = normalize(encoded_normal.rgb * 2.0 - 1.0);
    float wetness = local_light_wet_surface(light.inverse_view_projection, world, normal);
    if (dot(normal, to_light) <= 0.0)
    { output_color = vec4(fogged_volume, 0.0); return; }
    vec4 surface = gbuffer_surface(screen_uv, sample_index);
    vec3 albedo = gbuffer_albedo(screen_uv, sample_index).rgb * (1.0 - 0.16 * wetness);
    bool is_pbr = pbr_material(encoded_normal.a);
    vec3 view_ray = (is_pbr || surface.r > 0.0)
        ? local_light_view_ray(light.inverse_view_projection, ndc, world) : vec3(0.0);
    vec3 color = local_light_surface(albedo, surface, normal, view_ray, to_light, is_pbr, wetness);
    vec3 shadow_plane = light.shadow_params.z >= .5 ?
        shadow_receiver_plane(screen_uv, depth, world, sample_index) : vec3(0.0);
    color *= light.color_type.rgb * attenuation * shadow_visibility(world, delta, shadow_plane, normal, false) * fog_visibility;
    output_color = vec4(color + fogged_volume, 0.0);
}

void main()
{
#ifdef GBUFFER_MSAA
    int samples = textureSamples(albedo_buffer);
    vec4 resolved = vec4(0.0);
    for (int sample_index = 0; sample_index < samples; ++sample_index)
    {
        vec4 sample_color;
        shade_local_light_sample(sample_index, sample_color);
        resolved += sample_color;
    }
    pixel_color = resolved / float(max(samples, 1));
#else
    shade_local_light_sample(0, pixel_color);
#endif
}
#endif
