#version 450
layout(set = 0, binding = 0) uniform sampler2D water_texture;
layout(set = 0, binding = 15) uniform sampler2D water_normal;
layout(set = 1, binding = 0) uniform sampler2D refraction_scene;
layout(set = 1, binding = 2) uniform sampler2D opaque_depth;
#ifdef WATER_ENVIRONMENT
layout(set = 1, binding = 4) uniform sampler2D planar_reflection;
layout(set = 2, binding = 4) uniform samplerCube environment_a;
layout(set = 2, binding = 5) uniform samplerCube environment_b;
#endif
struct WaveLayer {
    vec4 grid;
    uvec4 slopes[450];
};
layout(set = 1, binding = 3, std140) uniform Scene {
    mat4 view_projection;
    mat4 inverse_view_projection;
    vec4 camera_position;
    vec4 fog_plane;
    vec3 fog_color;
    float environment_blend;
    mat4 reflection_projection;
    vec4 reflection_params;
    uvec4 wave_count;
    WaveLayer waves[2];
} scene;

vec2 wave_slope(int layer, ivec2 cell)
{
    int index = cell.y * 60 + cell.x;
    uint pair = scene.waves[layer].slopes[index >> 3][(index >> 1) & 3];
    vec4 values = unpackSnorm4x8(pair);
    return ((index & 1) == 0 ? values.xy : values.zw) * 0.5;
}

vec2 local_wave(vec3 surface)
{
    for (int layer = 0; layer < int(scene.wave_count.x); ++layer)
    {
        vec4 grid = scene.waves[layer].grid;
        vec2 p = (surface.xz - grid.xy) * grid.w;
        vec2 edge = min(p, 59.0 - p);
        float margin = min(edge.x, edge.y);
        if (margin <= 0.0 || abs(surface.y - grid.z) >= 0.05)
            continue;
        ivec2 cell = ivec2(p);
        vec2 f = fract(p);
        vec2 a = mix(wave_slope(layer, cell), wave_slope(layer, cell + ivec2(1, 0)), f.x);
        vec2 b = mix(wave_slope(layer, cell + ivec2(0, 1)), wave_slope(layer, cell + ivec2(1)), f.x);
        return mix(a, b, f.y) * smoothstep(0.0, 4.0, margin);
    }
    return vec2(0.0);
}
layout(push_constant) uniform Water { layout(offset = 64) vec4 params; float has_normal_map; } water;
layout(location = 0) in vec3 world_normal;
layout(location = 1) in vec2 texcoord;
layout(location = 0) out vec4 pixel_color;

#ifdef WATER_ENVIRONMENT
vec3 reflection_sample(vec4 clip)
{
    vec3 ndc = clip.xyz / clip.w;
    return vec3(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5, ndc.z);
}

vec4 screen_reflection(vec3 surface, vec3 surface_up, vec3 reflected_ray)
{
    if (dot(surface_up, reflected_ray) <= 0.0)
        return vec4(0.0);

    vec4 origin = scene.view_projection * vec4(surface + 0.035 * surface_up, 1.0);
    vec4 direction = scene.view_projection * vec4(reflected_ray, 0.0);
    if (origin.w <= 0.0)
        return vec4(0.0);
    float reach = direction.w < 0.0 ? min(160.0, (origin.w - 0.1) / -direction.w) : 160.0;
    if (reach <= 0.0)
        return vec4(0.0);
    vec4 end = origin + direction * reach;
    vec3 start_point = reflection_sample(origin);
    vec3 ray = reflection_sample(end) - start_point;
    ivec2 size = textureSize(opaque_depth, 0);
    vec2 inset = 0.5 / vec2(size);
    vec2 exit_edge = mix(inset, 1.0 - inset, greaterThan(ray.xy, vec2(0.0)));
    vec2 exit_fraction = (exit_edge - start_point.xy) / mix(vec2(1e-6), ray.xy,
        greaterThan(abs(ray.xy), vec2(1e-6)));
    exit_fraction = mix(vec2(1.0), exit_fraction, greaterThan(abs(ray.xy), vec2(1e-6)));
    float end_fraction = clamp(min(exit_fraction.x, exit_fraction.y), 0.0, 1.0);
    if (end_fraction <= 0.0)
        return vec4(0.0);
    vec2 pixel_distance = abs(ray.xy) * vec2(size);
    float length_pixels = max(pixel_distance.x, pixel_distance.y) * end_fraction;
    int step_count = int(clamp(ceil(length_pixels * 0.5), 1.0, 24.0));
    float step_size = end_fraction / float(step_count);
    float previous = 0.0;
    bool was_in_front = true;
    for (int step_index = 1; step_index <= step_count; ++step_index)
    {
        // Projected depth is linear along the screen segment. Sampling at
        // screen-space intervals keeps close silhouettes from falling between steps.
        float distance_on_screen = step_size * float(step_index);
        vec3 sample_point = start_point + ray * distance_on_screen;
        if (sample_point.z <= 0.0 || sample_point.z >= 1.0)
            break;
        float blocker = textureLod(opaque_depth, sample_point.xy, 0.0).r;
        bool in_front = sample_point.z < blocker;
        if (was_in_front && !in_front)
        {
            float front = previous;
            float back = distance_on_screen;
            for (int refinement = 0; refinement < 5; ++refinement)
            {
                float middle = (front + back) * 0.5;
                vec3 probe = start_point + ray * middle;
                if (probe.z < textureLod(opaque_depth, probe.xy, 0.0).r)
                    front = middle;
                else
                    back = middle;
            }

            sample_point = start_point + ray * back;
            blocker = textureLod(opaque_depth, sample_point.xy, 0.0).r;
            vec4 hit = scene.inverse_view_projection *
                vec4(sample_point.x * 2.0 - 1.0, 1.0 - sample_point.y * 2.0, blocker, 1.0);
            if (hit.w > 0.0 && dot(hit.xyz - surface * hit.w, surface_up) > 0.025 * hit.w)
            {
                // A silhouette can cross the ray in screen space while the
                // geometry remains several meters away from it in depth.
                float hit_depth = 1.0 / hit.w;
                float ray_depth = 1.0 / mix(1.0 / origin.w, 1.0 / end.w, back);
                float thickness = 0.12 + 0.012 * hit_depth;
                float fit = 1.0 - smoothstep(thickness * 0.35, thickness, abs(ray_depth - hit_depth));
                vec2 edge = min(sample_point.xy, 1.0 - sample_point.xy);
                float confidence = fit * smoothstep(0.0, 0.08, min(edge.x, edge.y));
                if (confidence > 0.0)
                {
                    // Weight color taps by depth so a thin hit retains its color
                    // when the rest of the bilinear footprint belongs to the sky.
                    vec2 footprint = sample_point.xy * vec2(size) - 0.5;
                    ivec2 first = ivec2(floor(footprint));
                    vec2 fraction = fract(footprint);
                    vec3 color = vec3(0.0);
                    float weight_sum = 0.0;
                    for (int tap = 0; tap < 4; ++tap)
                    {
                        ivec2 offset = ivec2(tap & 1, tap >> 1);
                        vec2 weight_xy = mix(1.0 - fraction, fraction, vec2(offset));
                        ivec2 pixel = clamp(first + offset, ivec2(0), size - 1);
                        float tap_depth = texelFetch(opaque_depth, pixel, 0).r;
                        float tap_w = hit.w + scene.inverse_view_projection[2].w * (tap_depth - blocker);
                        float depth_weight = 1.0 - smoothstep(thickness, thickness * 3.0,
                            abs(1.0 / max(tap_w, 1e-5) - hit_depth));
                        float weight = weight_xy.x * weight_xy.y * depth_weight;
                        color += texelFetch(refraction_scene, pixel, 0).rgb * weight;
                        weight_sum += weight;
                    }
                    return vec4(color / max(weight_sum, 1e-5), confidence);
                }
            }
        }
        was_in_front = in_front;
        previous = distance_on_screen;
    }
    return vec4(0.0);
}
#endif


void main()
{
    vec2 screen = gl_FragCoord.xy * water.params.yz;
#ifdef WATER_ENVIRONMENT
    const bool glass = false;
#else
    bool glass = water.params.w < 0.0;
#endif
    vec2 ripple = vec2(0.0);
    vec3 surface_normal = vec3(0.0, 0.0, 1.0);
    if (glass)
    {
        vec2 flow = texcoord * 2.0 + water.params.x * vec2(0.035, 0.021);
        ripple = (texture(water_texture, flow).rg - 0.5) * 0.002;
    }
    else if (water.has_normal_map > 0.5)
    {
        float time = water.params.x;
#ifdef WATER_ENVIRONMENT
        vec3 first = texture(water_normal, texcoord * 0.45 + time * vec2(0.019, 0.011)).xyz;
        vec3 second = texture(water_normal, vec2(-texcoord.y, texcoord.x) * 1.37 +
            time * vec2(0.024, -0.035)).xyz;
        vec2 fine = second.xy * 2.0 - 1.0;
        vec2 swell_direction = normalize(vec2(0.87, 0.49));
        float swell = cos(dot(texcoord, swell_direction) * 2.3 - time * 1.25);
        vec2 slope = 0.38 * (first.xy * 2.0 - 1.0) + 0.16 * vec2(fine.y, -fine.x) +
            0.055 * swell * swell_direction;
        surface_normal = vec3(slope, 1.0);
        ripple = slope * 0.013;
#else
        vec3 first = texture(water_normal, texcoord + time * vec2(0.035, 0.021)).xyz;
        vec3 second = texture(water_normal, texcoord * 1.1 - time * vec2(0.027, 0.018)).xyz;
        surface_normal = first + second - 1.0;
        ripple = surface_normal.xy * 0.006;
#endif
    }
    float behind = texture(opaque_depth, screen).r;
    vec4 surface_clip = scene.inverse_view_projection *
        vec4(screen.x * 2.0 - 1.0, 1.0 - screen.y * 2.0, gl_FragCoord.z, 1.0);
#ifdef WATER_ENVIRONMENT
    // The soft-water falloff uses the thickness in view-space units.
    // Raw depth differences compress at distance and expose the lake bed.
    float bottom_w = surface_clip.w + scene.inverse_view_projection[2].w * (behind - gl_FragCoord.z);
    float thickness = max(1.0 / max(bottom_w, 1e-5) - 1.0 / max(surface_clip.w, 1e-5), 0.0);
    float shore = 1.0 - exp(-3.2 * thickness);
#else
    float shore = clamp((behind - gl_FragCoord.z) * 48.0, 0.0, 1.0);
#endif
    vec3 surface = surface_clip.xyz / max(abs(surface_clip.w), 1e-5) * sign(surface_clip.w);
    if (!glass && scene.wave_count.x != 0u)
    {
        vec2 slope = local_wave(surface) * shore;
        surface_normal.xy += slope;
        ripple += slope * 0.013;
    }
    vec2 refracted_uv = clamp(screen + ripple * shore, 0.001, 0.999);
#ifdef WATER_ENVIRONMENT
    if (textureLod(opaque_depth, refracted_uv, 0.0).r < gl_FragCoord.z)
        refracted_uv = screen;
#endif
    vec3 refracted = texture(refraction_scene, refracted_uv).rgb;
    float normal_length_squared = dot(world_normal, world_normal);
    vec3 base_normal = normal_length_squared > 1e-8 ?
        world_normal * inversesqrt(normal_length_squared) : vec3(0, 1, 0);
    vec3 axis = abs(base_normal.y) > 0.9 ? vec3(0, 0, 1) : vec3(0, 1, 0);
    vec3 tangent = normalize(cross(base_normal, axis));
    vec3 bitangent = cross(tangent, base_normal);
    vec3 normal = glass ? normalize(base_normal + vec3(ripple * 12.0, 0.0)) :
        normalize(base_normal * max(surface_normal.z, 0.2) + tangent * surface_normal.x + bitangent * surface_normal.y);
    vec3 to_surface = surface - scene.camera_position.xyz;
    vec3 view_ray = to_surface * inversesqrt(max(dot(to_surface, to_surface), 1e-8));
    vec3 reflected_ray = reflect(view_ray, normal);
    float fresnel = glass ? 0.12 + pow(1.0 - abs(normal.y), 3.0) * 0.65 :
        0.14 + pow(1.0 - clamp(abs(dot(view_ray, normal)), 0.0, 1.0), 5.0) * 0.63;

#ifdef WATER_ENVIRONMENT
    vec3 magnitude = abs(reflected_ray);
    vec3 direction = reflected_ray / max(max(max(magnitude.x, magnitude.y), magnitude.z), 1e-5);
    if (direction.y < 0.999)
        direction.y = direction.y * 2.0 - 1.0;
    vec3 sky = textureLod(environment_a, direction, 0.0).rgb;
    if (scene.environment_blend > 0.0)
        sky = mix(sky, textureLod(environment_b, direction, 0.0).rgb, scene.environment_blend);
    // The cubemap fills misses and fades at screen edges and depth silhouettes.
    vec3 surface_up = dot(base_normal, view_ray) > 0.0 ? -base_normal : base_normal;
    // Trace the reflected silhouette with a smoother normal than the one
    // used for the sky, so fine waves move detail without tearing the shape.
    vec3 trace_ray = reflect(view_ray, normalize(mix(base_normal, normal, 0.28)));
    vec3 reflection = sky;
    float plane_weight = scene.reflection_params.y *
        (1.0 - smoothstep(0.06, 0.22, abs(surface.y - scene.reflection_params.x)));
    if (plane_weight < 1.0)
    {
        vec4 reflected_scene = screen_reflection(surface, surface_up, trace_ray);
        reflection = mix(sky, reflected_scene.rgb, reflected_scene.a);
    }
    if (plane_weight > 0.0)
    {
        vec4 mirror = scene.reflection_projection * vec4(surface.x, scene.reflection_params.x, surface.z, 1.0);
        if (mirror.w > 0.0)
        {
            vec2 mirror_uv = mirror.xy / mirror.w * 0.5 + 0.5 + ripple * vec2(0.68, -0.68);
            vec2 border = min(mirror_uv, 1.0 - mirror_uv);
            float coverage = smoothstep(0.0, 0.06, min(border.x, border.y));
            if (coverage > 0.0)
            {
                vec4 geometry = textureLod(planar_reflection, mirror_uv, 0.0);
                vec3 reflected_geometry = mix(sky, geometry.rgb / max(geometry.a, 1e-4), geometry.a);
                reflection = mix(reflection, reflected_geometry, coverage * plane_weight);
            }
        }
    }
#else
    vec3 reflection = refracted;
    if (glass)
    {
        bool reflected = false;
        vec4 projected_origin = scene.view_projection * vec4(surface, 1.0);
        vec4 projected_ray = scene.view_projection * vec4(reflected_ray, 0.0);
        for (int step_index = 1; step_index <= 16; ++step_index)
        {
            float step_length = 0.7 * float(step_index) * float(step_index);
            vec4 reflected_clip = projected_origin + projected_ray * step_length;
            if (reflected_clip.w <= 0.0) break;
            vec3 projected = reflected_clip.xyz / reflected_clip.w;
            vec2 candidate = vec2(projected.x * 0.5 + 0.5, 0.5 - projected.y * 0.5);
            if (any(lessThan(candidate, vec2(0.002))) || any(greaterThan(candidate, vec2(0.998))) ||
                projected.z <= 0.0 || projected.z >= 1.0) break;
            float blocker = textureLod(opaque_depth, candidate, 0.0).r;
            if (blocker < 0.99999 && projected.z > blocker + 0.0008)
            {
                reflection = textureLod(refraction_scene, candidate, 0.0).rgb;
                reflected = true;
                break;
            }
        }
        if (!reflected)
        {
            vec2 mirrored = clamp(vec2(screen.x, 1.0 - screen.y) + ripple * 2.0, 0.001, 0.999);
            reflection = textureLod(refraction_scene, mirrored, 0.0).rgb;
        }
    }
#endif
    vec3 water_color = mix(refracted, reflection, fresnel);
#ifdef WATER_ENVIRONMENT
    // Keep refracted detail near the bank. In deep water the authored surface
    // texture and reflected environment replace the visible lake bed.
    vec4 surface_color = texture(water_texture, texcoord);
    vec3 deep_tint = mix(vec3(0.025, 0.06, 0.07), surface_color.rgb, surface_color.a);
    vec3 deep_water = mix(deep_tint, reflection, fresnel);
    water_color = mix(water_color, deep_water, shore);
#else
    if (!glass) water_color = mix(water_color, vec3(0.04, 0.16, 0.20), 0.18 * shore);
#endif
    float fog_visibility = clamp(dot(vec4(surface, 1.0), scene.fog_plane), 0.0, 1.0);
    water_color = mix(scene.fog_color, water_color, fog_visibility);
#ifdef WATER_ENVIRONMENT
    float alpha = shore * fog_visibility * fog_visibility;
#else
    float alpha = glass ? clamp(-water.params.w, 0.08, 0.65) :
        clamp(water.params.w * (0.25 + 0.75 * shore), 0.06, 0.88);
#endif
    pixel_color = vec4(water_color, alpha);
}
