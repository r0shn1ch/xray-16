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

#include "local_light_brdf.glsl"
