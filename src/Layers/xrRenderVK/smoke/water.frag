#version 450
layout(set = 0, binding = 0) uniform sampler2D water_texture;
layout(set = 1, binding = 0) uniform sampler2D refraction_scene;
layout(set = 1, binding = 2) uniform sampler2D opaque_depth;
#ifdef WATER_ENVIRONMENT
layout(set = 2, binding = 4) uniform samplerCube environment_a;
layout(set = 2, binding = 5) uniform samplerCube environment_b;
#endif
layout(set = 1, binding = 3, std140) uniform Scene {
    mat4 view_projection;
    mat4 inverse_view_projection;
    vec4 camera_position;
    vec4 fog_plane;
    vec3 fog_color;
    float environment_blend;
} scene;
layout(push_constant) uniform Water { layout(offset = 64) vec4 params; } water;
layout(location = 0) in vec3 world_normal;
layout(location = 1) in vec2 texcoord;
layout(location = 0) out vec4 pixel_color;

#ifdef WATER_ENVIRONMENT
vec3 reflection_sample(vec4 clip)
{
    vec3 ndc = clip.xyz / clip.w;
    return vec3(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5, ndc.z);
}

vec4 screen_reflection(vec3 surface, vec3 normal, vec3 view_ray, vec3 reflected_ray)
{
    vec3 visible_side = dot(normal, view_ray) > 0.0 ? -normal : normal;
    if (dot(visible_side, reflected_ray) <= 0.0)
        return vec4(0.0);

    vec4 origin = scene.view_projection * vec4(surface, 1.0);
    vec4 direction = scene.view_projection * vec4(reflected_ray, 0.0);
    float previous_distance = 0.0;
    bool was_in_front = true;
    for (int step_index = 1; step_index <= 16; ++step_index)
    {
        float distance_along_ray = 0.7 * float(step_index * step_index);
        vec4 clip = origin + direction * distance_along_ray;
        if (clip.w <= 0.0)
            break;
        vec3 sample_point = reflection_sample(clip);
        if (any(lessThanEqual(sample_point, vec3(0.0))) || any(greaterThanEqual(sample_point, vec3(1.0))))
            break;

        float blocker = textureLod(opaque_depth, sample_point.xy, 0.0).r;
        bool in_front = sample_point.z < blocker;
        if (was_in_front && !in_front)
        {
            float front = previous_distance;
            float back = distance_along_ray;
            for (int refinement = 0; refinement < 4; ++refinement)
            {
                float middle = (front + back) * 0.5;
                vec3 probe = reflection_sample(origin + direction * middle);
                if (probe.z < textureLod(opaque_depth, probe.xy, 0.0).r)
                    front = middle;
                else
                    back = middle;
            }

            clip = origin + direction * back;
            sample_point = reflection_sample(clip);
            blocker = textureLod(opaque_depth, sample_point.xy, 0.0).r;
            vec4 hit = scene.inverse_view_projection *
                vec4(sample_point.x * 2.0 - 1.0, 1.0 - sample_point.y * 2.0, blocker, 1.0);
            if (hit.w > 0.0 && dot(hit.xyz - surface * hit.w, visible_side) > 0.0)
            {
                // A silhouette can cross the ray in screen space while the
                // geometry remains several meters away from it in depth.
                float hit_depth = 1.0 / hit.w;
                float thickness = max(0.06, 0.01 * hit_depth);
                float fit = 1.0 - smoothstep(thickness * 0.25, thickness, abs(clip.w - hit_depth));
                vec2 edge = min(sample_point.xy, 1.0 - sample_point.xy);
                float confidence = fit * smoothstep(0.0, 0.08, min(edge.x, edge.y));
                if (confidence > 0.0)
                {
                    // A bilinear color sample straddling a depth silhouette
                    // contains background that did not intersect the ray.
                    vec4 depths = textureGather(opaque_depth, sample_point.xy);
                    vec4 inverse_depths = hit.w + scene.inverse_view_projection[2].w * (depths - blocker);
                    vec4 footprint = 1.0 / max(inverse_depths, vec4(1e-5));
                    vec4 coverage = 1.0 - smoothstep(thickness, 4.0 * thickness, abs(footprint - hit_depth));
                    confidence *= dot(coverage, vec4(0.25));
                    return vec4(textureLod(refraction_scene, sample_point.xy, 0.0).rgb, confidence);
                }
            }
        }
        was_in_front = in_front;
        previous_distance = distance_along_ray;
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
    vec2 flow_a = texcoord * 2.0 + vec2(water.params.x * 0.035, water.params.x * 0.021);
    vec3 a = texture(water_texture, flow_a).rgb;
    vec2 ripple;
    if (glass)
        ripple = (a.rg - 0.5) * 0.002;
    else
    {
        vec2 flow_b = texcoord * 1.7 - vec2(water.params.x * 0.027, water.params.x * 0.018);
        ripple = (a.rg + texture(water_texture, flow_b).gb - 1.0) * 0.012;
        ripple += vec2(sin(water.params.x * 1.7 + texcoord.y * 18.0),
            cos(water.params.x * 1.3 + texcoord.x * 16.0)) * 0.002;
    }
    float behind = texture(opaque_depth, screen).r;
    vec4 surface_clip = scene.inverse_view_projection *
        vec4(screen.x * 2.0 - 1.0, 1.0 - screen.y * 2.0, gl_FragCoord.z, 1.0);
#ifdef WATER_ENVIRONMENT
    // The soft-water falloff uses the thickness in view-space units.
    // Raw depth differences compress at distance and expose the lake bed.
    float bottom_w = surface_clip.w + scene.inverse_view_projection[2].w * (behind - gl_FragCoord.z);
    float thickness = max(1.0 / max(bottom_w, 1e-5) - 1.0 / max(surface_clip.w, 1e-5), 0.0);
    float shore = 1.0 - exp(-4.0 * thickness);
#else
    float shore = clamp((behind - gl_FragCoord.z) * 48.0, 0.0, 1.0);
#endif
    vec3 refracted = texture(refraction_scene, clamp(screen + ripple * shore, 0.001, 0.999)).rgb;
    vec3 base_normal = normalize(world_normal);
    vec3 axis = abs(base_normal.y) > 0.9 ? vec3(0, 0, 1) : vec3(0, 1, 0);
    vec3 tangent = normalize(cross(base_normal, axis));
    vec3 bitangent = cross(tangent, base_normal);
    vec3 normal = glass ? normalize(world_normal + vec3(ripple * 12.0, 0.0)) :
        normalize(base_normal + 12.0 * (tangent * ripple.x + bitangent * ripple.y));
    vec3 surface = surface_clip.xyz / max(abs(surface_clip.w), 1e-5) * sign(surface_clip.w);
    vec3 view_ray = normalize(surface - scene.camera_position.xyz);
    vec3 reflected_ray = reflect(view_ray, normal);
    float fresnel = glass ? 0.12 + pow(1.0 - abs(normal.y), 3.0) * 0.65 :
        0.12 + pow(1.0 - abs(dot(view_ray, normal)), 5.0) * 0.65;

#ifdef WATER_ENVIRONMENT
    vec3 magnitude = abs(reflected_ray);
    vec3 direction = reflected_ray / max(max(magnitude.x, magnitude.y), magnitude.z);
    if (direction.y < 0.999)
        direction.y = direction.y * 2.0 - 1.0;
    vec3 sky = textureLod(environment_a, direction, 0.0).rgb;
    if (scene.environment_blend > 0.0)
        sky = mix(sky, textureLod(environment_b, direction, 0.0).rgb, scene.environment_blend);
    vec4 screen_hit = screen_reflection(surface, base_normal, view_ray, reflected_ray);
    vec3 reflection = mix(sky, screen_hit.rgb, screen_hit.a);
#else
    vec3 reflection = refracted;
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
        float blocker = texture(opaque_depth, candidate).r;
        if (blocker < 0.99999 && projected.z > blocker + 0.0008)
        {
            reflection = texture(refraction_scene, candidate).rgb;
            reflected = true;
            break;
        }
    }
    if (!reflected && glass)
    {
        vec2 mirrored = clamp(vec2(screen.x, 1.0 - screen.y) + ripple * 2.0, 0.001, 0.999);
        reflection = texture(refraction_scene, mirrored).rgb;
    }
#endif
    vec3 water_color = mix(refracted, reflection, fresnel);
#ifdef WATER_ENVIRONMENT
    // Keep refracted detail near the bank. In deep water the authored surface
    // texture and reflected environment replace the visible lake bed.
    vec4 surface_color = texture(water_texture, texcoord);
    vec3 deep_water = mix(reflection * fresnel, surface_color.rgb, surface_color.a);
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
