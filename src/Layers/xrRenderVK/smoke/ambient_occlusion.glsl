// Screen-space ambient occlusion shared by the plain and weather combine paths.
// The inverse view-projection reconstructs positions in world units, so the
// distance rejection remains stable as the camera moves toward an object.
const int ao_ring_count = 2;
const int maximum_ao_directions = 16;

vec3 ao_world_position(vec2 uv, float depth)
{
    vec4 clip = shadow.inverse_view_projection *
        vec4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    return clip.xyz / clip.w;
}

float ambient_occlusion(float depth, vec2 uv, vec3 normal)
{
    if (!(shadow.options.w > 0.0 && depth >= 0.0 && depth < 1.0) ||
        any(isnan(normal)) || any(isinf(normal)))
        return 1.0;
    ivec2 size = textureSize(resolved_depth_buffer, 0);
    vec2 pixel_center = uv * vec2(size);
    ivec2 center = clamp(ivec2(pixel_center), ivec2(0), size - 1);
    mat4 inverse_vp = shadow.inverse_view_projection;
    vec4 center_clip = inverse_vp * vec4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    vec3 position = center_clip.xyz / center_clip.w;
    if (any(isnan(position)) || any(isinf(position))) return 1.0;
    vec4 pixel_x = inverse_vp[0] * (2.0 / float(size.x));
    vec4 pixel_y = inverse_vp[1] * (-2.0 / float(size.y));
    vec2 center_to_texel = vec2(center) + 0.5 - pixel_center;
    int direction_count = clamp(int(shadow.ao_settings.x + 0.5), 4, maximum_ao_directions);
    float occlusion = 0.0;
    for (int ring = 0; ring < ao_ring_count; ++ring)
    {
        for (int i = 0; i < direction_count; ++i)
        {
            vec4 taps = shadow.ao_tap_offsets[i];
            ivec2 offset = ivec2(round(ring == 0 ? taps.xy : taps.zw));
            if (all(equal(offset, ivec2(0))))
                continue;
            ivec2 pixel = center + offset;
            if (any(lessThan(pixel, ivec2(0))) || any(greaterThanEqual(pixel, size)))
                continue;
            float sample_depth = texelFetch(resolved_depth_buffer, pixel, 0).r;
            if (!(sample_depth >= 0.0 && sample_depth < 1.0))
                continue;
            // Cancel the shared world translation before the perspective divide.
            vec2 move = center_to_texel + vec2(offset);
            vec4 difference = pixel_x * move.x + pixel_y * move.y +
                inverse_vp[2] * (sample_depth - depth);
            vec3 displacement = (difference.xyz - position * difference.w) /
                (center_clip.w + difference.w);
            float distance_squared = dot(displacement, displacement);
            if (!(distance_squared >= 0.01 * 0.01 && distance_squared < 1.25 * 1.25))
                continue;
            float distance_to_sample = sqrt(distance_squared);
            float facing = dot(normal, displacement) / distance_to_sample;
            float range_weight = 1.0 - smoothstep(0.15, 1.25, distance_to_sample);
            occlusion += smoothstep(0.08, 0.35, facing) * range_weight;
        }
    }
    float sample_count = float(ao_ring_count * direction_count);
    return clamp(1.0 - shadow.options.w * occlusion / sample_count, 0.2, 1.0);
}
