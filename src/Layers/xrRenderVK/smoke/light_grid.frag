#version 450
#extension GL_GOOGLE_include_directive : require
#include "../LightingLimits.h"
#include "light_grid_depth.glsl"
#include "local_light_surface.glsl"
layout(set = 0, binding = 0) uniform sampler2D albedo_buffer;
layout(set = 0, binding = 1) uniform sampler2D normal_buffer;
layout(set = 0, binding = 2) uniform sampler2D depth_buffer;
layout(set = 0, binding = 5) uniform sampler2D surface_buffer;
struct PointLight
{
    vec4 position_range;
    vec4 color;
    ivec4 rectangle;
};
layout(set = 1, binding = 0, std430) readonly buffer Lights
{
    mat4 inverse_vp;
    uvec4 shape;
    vec4 depth_plane;
    vec4 splits;
    PointLight lights[];
}
data;
layout(set = 1, binding = 1, std430) readonly buffer Tiles
{
    uvec2 masks[];
}
tiles;
#ifdef GRID_PROFILE
layout(set = 1, binding = 2, std430) buffer Counters
{
    uint occupied;
    uint entries;
    uint tested;
    uint contributing;
} counters;
#endif
layout(location = 0) out vec4 color;
void main()
{
    uvec2 pixel = uvec2(gl_FragCoord.xy), tile = pixel / XRAY_VK_LIGHT_TILE_SIZE;
    uint layers = data.splits.w == 4.0 ? 4u : 1u;
    uint base = (tile.y * data.shape.z + tile.x) * layers;
#ifdef GRID_PROFILE
    if (all(equal(pixel % XRAY_VK_LIGHT_TILE_SIZE, uvec2(0))))
    {
        for (uint z = 0u; z < layers; ++z)
        {
            uvec2 cell = tiles.masks[base + z];
            if ((cell.x | cell.y) != 0u)
            {
                atomicAdd(counters.occupied, 1u);
                atomicAdd(counters.entries, uint(bitCount(cell.x) + bitCount(cell.y)));
            }
        }
    }
    uint contributing = 0u;
#endif
    uvec2 mask = uvec2(0);
    if (layers == 1u)
    {
        mask = tiles.masks[base];
        if ((mask.x | mask.y) == 0u)
            discard;
    }
    ivec2 p = ivec2(pixel);
    float depth = texelFetch(depth_buffer, p, 0).r;
    if (depth >= .99999)
        discard;
    vec2 uv = (vec2(pixel) + .5) / vec2(data.shape.xy);
    vec4 clip = vec4(uv.x * 2 - 1, 1 - uv.y * 2, depth, 1);
    vec4 wp = data.inverse_vp * clip;
    vec3 world = wp.xyz / max(abs(wp.w), 1e-6) * sign(wp.w);
    if (layers > 1u)
    {
        float camera_depth = dot(data.depth_plane, vec4(world, 1));
        mask = tiles.masks[base + grid_layer(camera_depth, data.splits)];
        if ((mask.x | mask.y) == 0u)
            discard;
    }
#ifdef GRID_PROFILE
    uint candidates = uint(bitCount(mask.x) + bitCount(mask.y));
#endif
    float fog_visibility = clamp(dot(vec4(world, 1.0), shadow.fog_plane), 0.0, 1.0);
    if (fog_visibility <= 0.0)
        discard;
    bool normal_ready = false, material_ready = false, is_pbr = false;
    vec3 normal, albedo, view_ray;
    vec4 surface;
    float wetness;
    vec3 sum = vec3(0);
    for (uint word = 0; word < 2; ++word)
    {
        uint bits = mask[word];
        while (bits != 0u)
        {
            uint index = 32u * word + uint(findLSB(bits));
            bits &= bits - 1u;
            PointLight light = data.lights[index];
            vec3 delta = world - light.position_range.xyz;
            float d2 = dot(delta, delta), range2 = light.position_range.w * light.position_range.w;
            if (d2 >= range2 || d2 <= 1e-10)
                continue;
            if (!normal_ready)
            {
                vec4 encoded_normal = texelFetch(normal_buffer, p, 0);
                normal = normalize(encoded_normal.rgb * 2 - 1);
                wetness = local_light_wet_surface(data.inverse_vp, world, normal);
                is_pbr = pbr_material(encoded_normal.a);
                normal_ready = true;
            }
            if (dot(normal, delta) >= 0.0)
                continue;
            if (!material_ready)
            {
                albedo = texelFetch(albedo_buffer, p, 0).rgb * (1.0 - 0.16 * wetness);
                surface = texelFetch(surface_buffer, p, 0);
                view_ray = (is_pbr || surface.r > 0)
                    ? local_light_view_ray(data.inverse_vp, clip.xy, world) : vec3(0);
                material_ready = true;
            }
            vec3 to_light = -delta * inversesqrt(d2);
            vec3 value = local_light_surface(albedo, surface, normal, view_ray, to_light, is_pbr, wetness);
            vec3 contribution = value * light.color.rgb * max(1 - d2 / range2, 0);
            sum += contribution;
#ifdef GRID_PROFILE
            if (any(greaterThan(abs(contribution), vec3(0))))
                ++contributing;
#endif
        }
    }
#ifdef GRID_PROFILE
    atomicAdd(counters.tested, candidates);
    atomicAdd(counters.contributing, contributing);
#endif
    color = vec4(sum * fog_visibility, 0);
}
