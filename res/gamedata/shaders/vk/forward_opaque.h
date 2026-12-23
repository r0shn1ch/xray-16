// Opaque materials evaluate visibility and lighting before writing HDR color.
#if !defined(VK_BINDLESS_LEVEL)
#define rain_sampler diffuse_sampler
#define weather_sampler_a diffuse_sampler
#define weather_sampler_b diffuse_sampler
#endif

float3 opaque_environment(float3 direction, float roughness)
{
    uint width, height, levels_a = 1, levels_b = 1;
    if (roughness > 0.0)
        weather_environment_a.GetDimensions(0, width, height, levels_a);
    float3 a = weather_environment_a.SampleLevel(weather_sampler_a, direction, roughness * (levels_a - 1)).rgb;
    if (ambient_color.w > 0.5) return a;
    if (roughness > 0.0)
        weather_environment_b.GetDimensions(0, width, height, levels_b);
    float3 b = weather_environment_b.SampleLevel(weather_sampler_b, direction, roughness * (levels_b - 1)).rgb;
    return lerp(a, b, viewport.z);
}

#include "forward_visibility.h"

// Screen visibility belongs to the nearest opaque receiver, never to blended layers.
float opaque_visibility(ForwardReceiver receiver, float2 pixel)
{
    float visibility = forward_visibility(receiver);
    if (rain_offset.w > 0.0)
        visibility = min(visibility, screen_shadow.SampleLevel(screen_shadow_sampler, pixel * viewport.xy, 0).r);
    return visibility;
}
#include "forward_local_shadow.h"

// Match rain_wetness.glsl, including the depth gather order and the
// horizontal receiver offset. Projection columns use the CPU matrix layout.
float opaque_wetness(float3 world, float3 n, float3 eye)
{
    if (rain_params.x <= 1e-4) return 0.0;
    float start = max(rain_params.y, 0.0);
    float end = max(rain_params.z, start + 0.01);
    float d2 = dot(eye, eye);
    if (d2 >= end * end) return 0.0;
    float3 pos = world + float3(n.x, 0.0, n.z) * rain_offset.x;
    float4 clip = rain_projection[0] * pos.x + rain_projection[1] * pos.y +
        rain_projection[2] * pos.z + rain_projection[3];
    if (clip.w <= 0.0) return 0.0;
    float3 projected = clip.xyz / clip.w;
    float2 uv = projected.xy * 0.5 + 0.5;
    if (any(uv < 0.0) || any(uv > 1.0) || projected.z <= 0.0 || projected.z >= 1.0) return 0.0;
    uint width, height;
    rain_shadow.GetDimensions(width, height);
    float2 f = frac(uv * float2(width, height) - 0.5);
    float4 taps = step(projected.z - 0.00025, rain_shadow.GatherRed(rain_sampler, uv));
    float exposure = lerp(lerp(taps.w, taps.z, f.x), lerp(taps.x, taps.y, f.x), f.y);
    float fade = 1.0 - smoothstep(start, end, sqrt(d2));
    return saturate(exposure * rain_params.x * fade * fade * saturate(0.55 + 0.45 * n.y));
}

float3 opaque_direct(GBuffer data, bool pbr, float3 n, float3 v, float3 l, float wetness)
{
    if (pbr)
        return pbr_direct(data.albedo.rgb, data.surface.g, data.surface.r, n, v, l);
    float incidence = saturate(dot(n, l));
    float3 color = data.albedo.rgb;
    float gloss = saturate(data.surface.r + 0.35 * wetness);
    float3 half_ray = v + l;
    float h2 = dot(half_ray, half_ray);
    if (data.surface.r > 0.0 && h2 > 1e-8)
        color += pow(max(dot(n, half_ray * rsqrt(h2)), 0.0), lerp(4.0, 64.0, gloss)) *
            saturate(data.surface.r + 0.2 * wetness) * lerp(0.04, 0.25, data.surface.g);
    return color * incidence;
}

struct OpaqueLighting
{
    float3 environment;
    float3 sun;
    float3 local_emissive;
    float visibility;
};

float4 fog_opaque(OpaqueLighting light, float alpha)
{
    float3 lit = light.environment + light.local_emissive + light.sun;
    return float4(max(lerp(fog_color_start.rgb, lit, light.visibility), 0.0), alpha);
}


uint2 opaque_sources(float2 position)
{
    uint2 tile = min(uint2(position * viewport.w), uint(XRAY_VK_FORWARD_AXES - 1));
    return forward_axes[tile.x].xy & forward_axes[tile.y].zw;
}

uint2 opaque_candidates(uint2 sources, float3 eye)
{
    uint2 mask = sources & forward_flags.zw;
    if (!any(mask)) return 0u;
    uint shell = clamp(asuint(dot(eye, eye)) >> 21, 508u, 571u) - 508u;
    uint4 pair = forward_radial[shell >> 1];
    return mask & ((shell & 1u) == 0u ? pair.xy : pair.zw);
}

#include "forward_projector.h"

float3 shade_local(LocalLight light, GBuffer data, bool pbr, float3 world, float3 n, float3 v, float wetness,
    ForwardReceiver receiver, uint index, uint group_index)
{
    float4 sphere = light.position_range;
    float3 delta = sphere.xyz - world;
    float d2 = dot(delta, delta), r2 = sphere.w * sphere.w;
    if (d2 >= r2 || d2 <= 1e-10 || dot(n, delta) <= 0.0) return 0.0;
    float3 l = delta * rsqrt(d2);
    float attenuation = saturate(1.0 - d2 / r2);
    float4 source = light.color_type;
    attenuation *= forward_light_visibility(light, world, delta, l, n, receiver, index, group_index);
    if (attenuation <= 0.0) return 0.0;
    return opaque_direct(data, pbr, n, v, l, wetness) * source.rgb * attenuation;
}

// Reconstruct the reduced-resolution GI footprint in the receiver plane.
// Depth rejection prevents indirect light bleeding across foreground edges.
float3 indirect_at(float2 pixel, float3 world, float3 normal)
{
    uint width, height;
    screen_indirect.GetDimensions(width, height);
    float2 size = float2(width, height);
    float2 pos = pixel * viewport.xy * size - 0.5;
    float2 f = frac(pos);
    float3 sum = 0.0;
    float weights = 0.0;
    [unroll] for (int i = 0; i < 4; ++i)
    {
        float2 offset = float2(i & 1, i >> 1);
        float2 uv = (clamp(floor(pos) + offset, 0.0, size - 1.0) + 0.5) / size;
        float2 depth_uv = (floor(uv / viewport.xy) + 0.5) * viewport.xy;
        float z = forward_depth.SampleLevel(forward_depth_sampler, depth_uv, 0).r;
        float4 p = inverse_columns[0] * (depth_uv.x * 2.0 - 1.0) +
            inverse_columns[1] * (1.0 - depth_uv.y * 2.0) + inverse_columns[2] * z + inverse_columns[3];
        if (z >= 1.0 || abs(p.w) < 1e-6) continue;
        float2 bilinear = lerp(1.0 - f, f, offset);
        float weight = bilinear.x * bilinear.y * exp(-32.0 * abs(dot(p.xyz / p.w - world, normal)));
        sum += screen_indirect.SampleLevel(screen_indirect_sampler, uv, 0).rgb * weight;
        weights += weight;
    }
    return weights > 1e-5 ? sum / weights : 0.0;
}

OpaqueLighting shade_opaque(Fragment fragment, GBuffer data, bool pbr, float hemi, uint2 mask, ForwardReceiver receiver)
{
    float3 world = fragment.world_position;
    OpaqueLighting result = (OpaqueLighting)0;
    result.visibility = saturate(dot(float4(world, 1.0), fog_plane));
    if (result.visibility <= 0.0) return result;
    float3 n = normalize(data.normal.xyz * 2.0 - 1.0);
    float3 eye = fog_end_camera.yzw - world;
    float3 v = finite_normal(eye, n);
    result.local_emissive = data.albedo.rgb * (pbr ? data.surface.a : data.surface.b);
    float wetness = opaque_wetness(world, n, eye);
    if (wetness > 1e-4)
    {
        float3 x = float3(0.20, 1.0, 0.07);
        float3 z = float3(-0.06, 1.0, 0.22);
        float3 gradient = x * cos(dot(world, x) * 13.0 + rain_params.w * 3.1) * 0.035 +
            z * cos(dot(world, z) * 19.0 - rain_params.w * 2.3) * 0.022;
        n = normalize(n - (gradient - n * dot(n, gradient)) * wetness);
    }
    data.albedo.rgb *= 1.0 - 0.16 * wetness;
    if (pbr) data.surface.r = lerp(data.surface.r, 0.08, wetness * 0.8);
    if (any(mask))
    {
        for (uint word = 0; word < 2; ++word)
        {
            uint bits = word == 0u ? mask.x : mask.y;
            while (bits != 0u)
            {
                uint index = word * 32u + firstbitlow(bits);
                bits &= bits - 1u;
                result.local_emissive += shade_local(local_lights[index], data, pbr, world, n, v, wetness, receiver, index, 0u);
            }
        }
    }
    // Preserve the uniform-only path for scenes with up to 64 lights.
    if (forward_flags.x != 0u)
    {
        uint2 tile = min(uint2(fragment.position.xy * viewport.w), uint(XRAY_VK_FORWARD_AXES - 1));
        uint shell = clamp(asuint(dot(eye, eye)) >> 21, 508u, 571u) - 508u;
        for (uint block = 0u; block < forward_flags.x; ++block)
        {
            uint2 candidates = extra_blocks[block].axes[tile.x].xy & extra_blocks[block].axes[tile.y].zw;
            if (!any(candidates)) continue;
            uint4 pair = extra_blocks[block].radial[shell >> 1];
            candidates &= (shell & 1u) == 0u ? pair.xy : pair.zw;
            for (uint word = 0; word < 2; ++word)
            {
                uint bits = word == 0u ? candidates.x : candidates.y;
                while (bits != 0u)
                {
                    uint index = word * 32u + firstbitlow(bits);
                    bits &= bits - 1u;
                    result.local_emissive += shade_local(extra_blocks[block].lights[index],
                        data, pbr, world, n, v, wetness, receiver, index, block + 1u);
                }
            }
        }
    }
    float category = pbr ? 1.0 / 3.0 : data.surface.g;
    float3 ambient = ambient_color.rgb;
    float3 specular = 0.0;
    if (receiver_options.y == 7.0)
        ambient += hemi_color.rgb * hemi;
    else if (hemi_color.w > 0.5)
    {
        float3 tint = opaque_environment(n, 0.0) * hemi_color.rgb * 4.0;
        ambient += tint * tint * environment_diffuse_factor(hemi, category);
        if (pbr || data.surface.r > 0.0)
        {
            float3 r = reflect(-v, n);
            float angle = 0.5 - 0.5 * dot(r, v);
            r.y = r.y * 2.0 - 1.0;
            float roughness = pbr ? max(data.surface.r, 0.04) : 1.0 - saturate(data.surface.r + 0.35 * wetness);
            float3 env = opaque_environment(r, roughness) * hemi_color.rgb;
            if (pbr)
                specular = env * hemi * pbr_environment_brdf(data.albedo.rgb, data.surface.g, roughness,
                    max(dot(n, v), 0.0));
            else
                specular = env * env * 16.0 * environment_specular_factor(hemi, angle, category) *
                    saturate(data.surface.r + 0.35 * wetness);
        }
    }
    result.environment = pbr ? (data.albedo.rgb * (1.0 - data.surface.g) * ambient + specular) * data.surface.b :
        data.albedo.rgb * ambient + specular;
    if (use_receiver_effects && receiver_options.y == 0.0 && (forward_flags.y & XRAY_VK_FORWARD_AO) && any(result.environment > 0.0))
        result.environment *= forward_occlusion(fragment.position.xyz, n);
    if (use_receiver_effects && rain_offset.z > 0.0)
        result.environment += data.albedo.rgb * (pbr ? 1.0 - data.surface.g : 1.0) *
            indirect_at(fragment.position.xy, world, n) * rain_offset.z;
    if (dot(n, -sun_direction_ambient.xyz) > 0.0 && any(sun_color_count.rgb > 0.0) &&
        dot(sun_direction_ambient.xyz, sun_direction_ambient.xyz) > 1e-8)
        result.sun = sun_color_count.rgb * opaque_direct(data, pbr, n, v, normalize(-sun_direction_ambient.xyz), wetness);
    return result;
}
