#version 450
layout(set = 0, binding = 0) uniform sampler2D water_texture;
layout(set = 0, binding = 15) uniform sampler2D water_normal;
layout(set = 1, binding = 0) uniform sampler2D refraction_scene;
layout(set = 1, binding = 2) uniform sampler2D opaque_depth;
#ifdef WATER_ENVIRONMENT
layout(set = 2, binding = 4) uniform samplerCube environment_a;
layout(set = 2, binding = 5) uniform samplerCube environment_b;
#endif
struct WaveLayer {
    vec4 grid;
    uvec4 slopes[450];
};
layout(set = 1, binding = 3, std140) uniform Scene {
    mat4 inverse_view_projection;
    vec4 camera_position;
    vec4 fog_plane;
    vec3 fog_color;
    float environment_blend;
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
layout(push_constant) uniform Water {
    layout(offset = 64) vec4 params;
    float has_normal_map;
    float soft_water;
} water;
layout(location = 0) in vec3 world_normal;
layout(location = 1) in vec2 texcoord;
layout(location = 0) out vec4 pixel_color;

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
        // Two crossing wave trains. Rotate the detail slope back into the
        // surface basis and let the normal-map mip chain filter distant waves.
        vec2 swell = texture(water_normal, texcoord * 0.72 + time * vec2(0.032, 0.014)).xy * 2.0 - 1.0;
        vec2 fine = texture(water_normal, vec2(-texcoord.y, texcoord.x) * 1.83 +
            time * vec2(-0.027, 0.044)).xy * 2.0 - 1.0;
        vec2 slope = 0.25 * swell + 0.12 * vec2(fine.y, -fine.x);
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
    // The soft-water falloff uses the thickness in view-space units.
    // Raw depth differences compress at distance and expose the lake bed.
    float bottom_w = surface_clip.w + scene.inverse_view_projection[2].w * (behind - gl_FragCoord.z);
    float thickness = max(1.0 / max(bottom_w, 1e-5) - 1.0 / max(surface_clip.w, 1e-5), 0.0);
    float transmission = exp(-4.0 * thickness);
    float shore = water.soft_water > 0.0 ? 1.0 - transmission : 1.0;
#ifndef WATER_ENVIRONMENT
    if (glass)
        shore = clamp((behind - gl_FragCoord.z) * 48.0, 0.0, 1.0);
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
#ifdef WATER_ENVIRONMENT
    float normal_length_squared = dot(world_normal, world_normal);
    vec3 base_normal = normal_length_squared > 1e-8 ?
        world_normal * inversesqrt(normal_length_squared) : vec3(0, 1, 0);
    vec3 axis = abs(base_normal.y) > 0.9 ? vec3(0, 0, 1) : vec3(0, 1, 0);
    vec3 tangent = normalize(cross(base_normal, axis));
    vec3 bitangent = cross(tangent, base_normal);
    vec3 normal = normalize(base_normal * max(surface_normal.z, 0.2) + tangent * surface_normal.x + bitangent * surface_normal.y);
    vec3 to_surface = surface - scene.camera_position.xyz;
    vec3 view_ray = to_surface * inversesqrt(max(dot(to_surface, to_surface), 1e-8));
    vec3 reflected_ray = reflect(view_ray, normal);
    vec3 magnitude = abs(reflected_ray);
    vec3 direction = reflected_ray / max(max(max(magnitude.x, magnitude.y), magnitude.z), 1e-5);
    if (direction.y < 0.999)
        direction.y = direction.y * 2.0 - 1.0;
    vec3 sky = textureLod(environment_a, direction, 0.0).rgb;
    if (scene.environment_blend > 0.0)
        sky = mix(sky, textureLod(environment_b, direction, 0.0).rgb, scene.environment_blend);
    // Evaluate air/water Fresnel in world space. The remapped cube
    // coordinates are not unit vectors and can saturate even at steep angles.
    float grazing = 1.0 - clamp(abs(dot(normal, view_ray)), 0.0, 1.0);
    float g2 = grazing * grazing;
    float g4 = g2 * g2;
    float reflection = 0.15 + 0.25 * g4 * g4 * grazing;
    vec4 base = texture(water_texture, texcoord);
    // Retain the lake bed in shallow water and attenuate it with path length.
    vec3 reflected = 2.0 * sky * sky * reflection;
    vec3 scatter = mix(reflected, base.rgb * scene.fog_color, base.a);
    vec3 water_color = mix(scatter, mix(refracted, reflected, reflection), transmission);
#else
    vec3 water_color = glass ? refracted : mix(vec3(0.04, 0.16, 0.20), refracted, transmission);
#endif
    float fog_visibility = clamp(dot(vec4(surface, 1.0), scene.fog_plane), 0.0, 1.0);
    water_color = mix(scene.fog_color, water_color, fog_visibility);
#ifdef WATER_ENVIRONMENT
    float alpha = shore * fog_visibility * fog_visibility;
#else
    float alpha = glass ? clamp(-water.params.w, 0.08, 0.65) :
        mix(1.0, clamp(water.params.w, 0.0, 1.0), transmission) * shore;
#endif
    pixel_color = vec4(water_color, alpha);
}
