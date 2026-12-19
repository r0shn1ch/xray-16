#include "pbr_material.glsl"
#include "legacy_direct_specular.glsl"

#include "local_light_shadow_uniform.glsl"
layout(set = 0, binding = 10) uniform sampler2D rain_shadow;

#include "rain_wetness.glsl"

float local_light_wet_surface(mat4 inverse_view_projection, vec3 world, inout vec3 normal)
{
    if (shadow.rain_params.x <= 1e-4)
        return 0.0;

    vec4 eye_clip = inverse_view_projection * vec4(0.0, 0.0, 1.0, 0.0);
    if (abs(eye_clip.w) < 1e-6)
        eye_clip = inverse_view_projection * vec4(0.0, 0.0, 0.0, 1.0);
    vec3 camera_position = eye_clip.xyz / max(abs(eye_clip.w), 1e-6) * sign(eye_clip.w);
    float wetness = rain_wetness(world, normal, camera_position);
    normal = rain_perturb_normal(world, normal, wetness);
    return wetness;
}

vec3 local_light_view_ray(mat4 inverse_view_projection, vec2 ndc, vec3 world)
{
    vec4 near_clip = inverse_view_projection * vec4(ndc, 0.0, 1.0);
    return normalize(near_clip.xyz / near_clip.w - world);
}

vec3 local_light_surface(vec3 albedo, vec4 surface, vec3 normal, vec3 view_ray, vec3 to_light,
    bool is_pbr, float wetness)
{
    if (is_pbr)
        return pbr_direct(albedo, surface.g, mix(surface.r, 0.08, wetness * 0.8), normal, view_ray, to_light);

    float incidence = max(dot(normal, to_light), 0.0);
    vec3 color = albedo * incidence;
    if (surface.r > 0.0 && incidence > 0.0)
        color += legacy_direct_specular(normal, view_ray, to_light, surface, incidence, wetness);
    return color;
}
