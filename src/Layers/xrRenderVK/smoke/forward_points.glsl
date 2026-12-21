// Reuse the forward material lists for unshadowed point and spot lights.
// All MSAA samples share the tile, but each has its own distance and normal.
#include "../LightingLimits.h"
#include "local_light_brdf.glsl"
struct ForwardPoint
{
    vec4 position_range;
    vec4 direction_cone;
    vec4 color_type;
};
layout(set = 2, binding = 0, std140) uniform ForwardPoints
{
    mat4 inverse_vp;
    vec4 sun_direction_ambient;
    vec4 sun_color_count;
    vec4 viewport;
    vec4 fog_color_start;
    vec4 fog_end_camera;
    vec4 fog_plane;
    vec4 ambient_color;
    vec4 hemi_color;
    ForwardPoint lights[XRAY_VK_MAX_LOCAL_LIGHTS];
    uvec4 flags;
    uvec4 axes[XRAY_VK_FORWARD_AXES];
    uvec4 radial[32];
} points;

uvec2 opaque_tile_mask;
void select_opaque_tile()
{
    uvec2 tile = min(uvec2(gl_FragCoord.xy * points.viewport.w), uvec2(XRAY_VK_FORWARD_AXES - 1));
    opaque_tile_mask = points.axes[tile.x].xy & points.axes[tile.y].zw & points.flags.zw;
}

vec3 opaque_point_lighting(vec2 uv, vec3 world, vec3 normal, vec3 albedo,
    vec4 surface, bool is_pbr, float wetness)
{
    uvec2 mask = opaque_tile_mask;
    if ((mask.x | mask.y) == 0u) return vec3(0);
    vec3 eye_delta = world - points.fog_end_camera.yzw;
    uint shell = clamp(floatBitsToUint(dot(eye_delta, eye_delta)) >> 21, 508u, 571u) - 508u;
    uvec4 pair = points.radial[shell >> 1];
    mask &= (shell & 1u) == 0u ? pair.xy : pair.zw;
    if ((mask.x | mask.y) == 0u) return vec3(0);
    vec2 ndc = vec2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    vec3 view = (is_pbr || surface.r > 0.0) ?
        local_light_view_ray(shadow.inverse_view_projection, ndc, world) : vec3(0);
    vec3 sum = vec3(0);
    for (uint word = 0u; word < 2u; ++word)
    {
        uint bits = mask[word];
        while (bits != 0u)
        {
            uint index = word * 32u + uint(findLSB(bits));
            bits &= bits - 1u;
            vec4 sphere = points.lights[index].position_range;
            vec3 delta = world - sphere.xyz;
            float d2 = dot(delta, delta), r2 = sphere.w * sphere.w;
            if (d2 >= r2 || d2 <= 1e-10 || dot(normal, delta) >= 0.0) continue;
            vec3 to_light = -delta * inversesqrt(d2);
            vec4 source = points.lights[index].color_type;
            float attenuation = max(1.0 - d2 / r2, 0.0);
            if (source.w >= 0.5)
            {
                vec4 cone = points.lights[index].direction_cone;
                float alignment = dot(-to_light, normalize(cone.xyz));
                if (alignment <= cone.w) continue;
                attenuation *= smoothstep(cone.w, min(1.0, cone.w + 0.05), alignment);
            }
            vec3 value = local_light_surface(albedo, surface, normal, view, to_light, is_pbr, wetness);
            sum += value * source.rgb * attenuation;
        }
    }
    return sum;
}
