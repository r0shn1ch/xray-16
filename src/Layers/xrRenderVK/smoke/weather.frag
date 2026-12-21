#version 450
#ifdef GBUFFER_INPUT
layout(input_attachment_index = 0, set = 0, binding = 0) uniform subpassInput albedo_buffer;
layout(input_attachment_index = 1, set = 0, binding = 1) uniform subpassInput normal_buffer;
layout(input_attachment_index = 2, set = 0, binding = 5) uniform subpassInput surface_buffer;
layout(input_attachment_index = 3, set = 0, binding = 2) uniform subpassInput depth_buffer;
#elif defined(GBUFFER_MSAA)
layout(set = 0, binding = 0) uniform sampler2DMS albedo_buffer;
layout(set = 0, binding = 1) uniform sampler2DMS normal_buffer;
layout(set = 0, binding = 2) uniform sampler2DMS depth_buffer;
#else
layout(set = 0, binding = 0) uniform sampler2D albedo_buffer;
layout(set = 0, binding = 1) uniform sampler2D normal_buffer;
layout(set = 0, binding = 2) uniform sampler2D depth_buffer;
#endif
#ifndef GBUFFER_INPUT
layout(set = 0, binding = 3) uniform sampler2D sun_shadow;
#endif
layout(set = 0, binding = 4, std140) uniform ShadowConstants {
    mat4 inverse_view_projection;
    mat4 sun_view_projection;
    vec4 options;
    vec4 ambient_color;
    vec4 hemi_color;
    mat4 rain_view_projection;
    vec4 rain_params;
    vec4 fog_plane;
    vec3 fog_color;
    float rain_receiver_offset;
    vec4 ao_settings;
    ivec4 ao_tap_offsets[16];
} shadow;
#ifndef GBUFFER_INPUT
#ifdef GBUFFER_MSAA
layout(set = 0, binding = 5) uniform sampler2DMS surface_buffer;
#else
layout(set = 0, binding = 5) uniform sampler2D surface_buffer;
#endif
layout(set = 0, binding = 6) uniform sampler2D ray_visibility;
layout(set = 0, binding = 7) uniform sampler2D indirect_radiance;
layout(set = 0, binding = 8) uniform sampler2D resolved_depth_buffer;
layout(set = 0, binding = 9) uniform sampler2D resolved_normal_buffer;
#endif
layout(set = 0, binding = 10) uniform sampler2D rain_shadow;
#extension GL_GOOGLE_include_directive : require
#define WEATHER_SKY_SET 1
#include "weather_sky.glsl"
layout(set = 1, binding = 4) uniform samplerCube environment_a;
layout(set = 1, binding = 5) uniform samplerCube environment_b;
layout(location = 0) in vec2 texcoord;
layout(location = 0) out vec4 pixel_color;
#ifndef GBUFFER_INPUT
#include "ambient_occlusion.glsl"
#include "indirect_upsample.glsl"
#endif
#include "pbr_material.glsl"
#include "legacy_direct_specular.glsl"
#include "rain_wetness.glsl"
#ifdef FORWARD_TILES
#include "forward_points.glsl"
#endif
#ifndef GBUFFER_INPUT
#include "sun_shadow.glsl"

// The directional map is orthographic, so interpolate directly in map space.
float sun_scattering(vec3 eye, vec3 receiver, vec3 view_ray, vec3 to_sun)
{
    vec3 start = sun_receiver_coord(shadow.sun_view_projection * vec4(eye, 1.0));
    vec3 stride = (receiver - start) / float(weather.shaft_samples);
    float visible = 0.0;
    for (uint i = 0u; i < weather.shaft_samples; ++i)
    {
        vec3 p = start + (float(i) + 0.5) * stride;
        if (any(lessThan(p, vec3(0.0))) || any(greaterThan(p, vec3(1.0))))
            break;
        visible += step(p.z - shadow.options.x, textureLod(sun_shadow, p.xy, 0.0).r);
    }
    float saturation = 0.6 + 0.4 * dot(view_ray, to_sun);
    return weather.shaft_intensity * saturation * visible / float(weather.shaft_samples);
}
#endif

layout(constant_id = 0) const bool sunless_lighting = false;
const uint shared_environment = 4u;

ivec2 gbuffer_pixel(vec2 uv, ivec2 size)
{
    return clamp(ivec2(uv * vec2(size)), ivec2(0), size - 1);
}

float gbuffer_depth(vec2 uv, int sample_index)
{
#ifdef GBUFFER_INPUT
    return subpassLoad(depth_buffer).r;
#elif defined(GBUFFER_MSAA)
    return texelFetch(depth_buffer, gbuffer_pixel(uv, textureSize(depth_buffer)), sample_index).r;
#else
    return texture(depth_buffer, uv).r;
#endif
}

vec4 gbuffer_albedo(vec2 uv, int sample_index)
{
#ifdef GBUFFER_INPUT
    return subpassLoad(albedo_buffer);
#elif defined(GBUFFER_MSAA)
    return texelFetch(albedo_buffer, gbuffer_pixel(uv, textureSize(albedo_buffer)), sample_index);
#else
    return texture(albedo_buffer, uv);
#endif
}

vec4 gbuffer_normal(vec2 uv, int sample_index)
{
#ifdef GBUFFER_INPUT
    return subpassLoad(normal_buffer);
#elif defined(GBUFFER_MSAA)
    return texelFetch(normal_buffer, gbuffer_pixel(uv, textureSize(normal_buffer)), sample_index);
#else
    return texture(normal_buffer, uv);
#endif
}

vec4 gbuffer_surface(vec2 uv, int sample_index)
{
#ifdef GBUFFER_INPUT
    return subpassLoad(surface_buffer);
#elif defined(GBUFFER_MSAA)
    return texelFetch(surface_buffer, gbuffer_pixel(uv, textureSize(surface_buffer)), sample_index);
#else
    return texture(surface_buffer, uv);
#endif
}

// R2's hmodel samples the weather environment in the world-normal direction,
// then squares the tinted sample for diffuse indirect light. Its material
// table uses h^0.75, h^0.9 and h for diffuse slices 0, 1 and 2/3.
// Reproduce those slices analytically instead of baking a generic hemi tint.
float material_diffuse(float hemi, float material)
{
    float h = clamp(hemi, 0.0, 1.0);
    float category = clamp(material * 3.0, 0.0, 3.0);
    float oren = pow(h, 0.75);
    float blinn = pow(h, 0.90);
    return category < 1.0 ? mix(oren, blinn, category) :
        category < 2.0 ? mix(blinn, h, category - 1.0) : h;
}

vec3 sample_environment(vec3 direction, float roughness)
{
    float lod_a = roughness > 0.0 ? roughness * float(max(textureQueryLevels(environment_a) - 1, 0)) : 0.0;
    vec3 first = textureLod(environment_a, direction, lod_a).rgb;
    if ((weather.shared_textures & shared_environment) != 0u)
        return first;
    float lod_b = roughness > 0.0 ? roughness * float(max(textureQueryLevels(environment_b) - 1, 0)) : 0.0;
    return mix(first, textureLod(environment_b, direction, lod_b).rgb,
        clamp(weather.sun_color_blend.a, 0.0, 1.0));
}

vec3 environment_indirect(vec3 normal, float hemi, float material)
{
    vec3 environment = sample_environment(normal, 0.0);
    // CoP's env_color is 2*hemi_color and the R2 combine pass doubles it.
    vec3 tinted = environment * shadow.hemi_color.rgb * 4.0;
    return tinted * tinted * material_diffuse(hemi, material);
}

// The second channel of R2's 3D material table controls the reflected
// environment. Reproduce its four material slices without another texture
// allocation or a new descriptor on the mobile combine path.
float material_specular(float hemi, float reflection, float material)
{
    float h = clamp(hemi, 0.0, 1.0);
    float ls = clamp(reflection, 0.0, 1.0) * pow(h, 1.0 / 32.0);
    float oren = 0.5 * pow(ls, 16.0);
    float blinn = pow(ls, 24.0);
    float phong = pow(min(ls * 1.01, 1.0), 128.0);
    float metal = max(max(abs(1.0 - abs(0.05 * sin(33.0 * h) + h - ls)),
        abs(1.0 - abs(0.05 * cos(33.0 * h * ls) + h - ls))),
        abs(1.0 - abs(h - ls)));
    metal = pow(clamp(metal, 0.0, 1.0), 24.0) * h;
    float category = clamp(material * 3.0, 0.0, 3.0);
    return category < 1.0 ? mix(oren, blinn, category) :
        category < 2.0 ? mix(blinn, phong, category - 1.0) :
        mix(phong, metal, category - 2.0);
}

void shade_weather_sample(int sample_index, out vec4 output_color)
{
    // The four-pane view repeats one G-buffer; modes 2..5 fill the screen
    // with the corresponding panel at its native resolution. Mode 10 shows
    // rain wetness in grayscale and leaves sky pixels black.
    bool diagnostic = !sunless_lighting && shadow.options.y > 0.5;
    bool comparison = diagnostic && shadow.options.y > 5.5;
    bool four_panes = diagnostic && (shadow.options.y < 1.5 ||
        (comparison && shadow.options.y < 6.5));
    vec2 pane = four_panes ? floor(min(texcoord * 2.0, vec2(1.9999))) : vec2(0.0);
    int panel = four_panes ? int(pane.x) + 2 * int(pane.y) :
        diagnostic && !comparison ? clamp(int(shadow.options.y) - 2, 0, 3) : 0;
    // Comparison panels: normal, full hemisphere, full sun visibility,
    // both overrides. Mode 7 is the previous flat-hemi renderer; 8/9
    // isolate the hemisphere/sun overrides at full resolution.
    int comparison_mode = comparison ? (four_panes ? panel :
        int(shadow.options.y) == 7 ? 4 : int(shadow.options.y) - 7) : 0;
    vec2 screen_uv = four_panes ? fract(texcoord * 2.0) : texcoord;
    float depth = gbuffer_depth(screen_uv, sample_index);
    vec4 world_clip = shadow.inverse_view_projection *
        vec4(screen_uv.x * 2.0 - 1.0, 1.0 - screen_uv.y * 2.0, depth, 1.0);
#ifndef GBUFFER_INPUT
    bool has_sun = !sunless_lighting &&
        max(max(weather.sun_color_blend.r, weather.sun_color_blend.g), weather.sun_color_blend.b) > 0.0001;
    SunShadowReceiver sun_receiver = SunShadowReceiver(vec3(0.0), vec2(0.0));
    if (has_sun || diagnostic)
        sun_receiver = sun_shadow_receiver(world_clip, screen_uv, depth, sample_index);
#endif
    if (depth < 0.99999)
    {
        vec4 albedo = gbuffer_albedo(screen_uv, sample_index);
        vec4 encoded_normal = gbuffer_normal(screen_uv, sample_index);
        vec4 surface = gbuffer_surface(screen_uv, sample_index);
        vec3 world_position = world_clip.xyz / world_clip.w;
        // Perspective eye: clip z is nonzero and clip w is zero at the eye.
        // Using the centre of the near plane shifts close-object reflections.
        vec4 eye_clip = shadow.inverse_view_projection * vec4(0.0, 0.0, 1.0, 0.0);
        if (abs(eye_clip.w) < 1e-6)
            eye_clip = shadow.inverse_view_projection * vec4(0.0, 0.0, 0.0, 1.0);
        vec3 camera_position = eye_clip.xyz / eye_clip.w;
        vec3 normal = normalize(encoded_normal.rgb * 2.0 - 1.0);
        float wetness = rain_wetness(world_position, normal, camera_position);
        normal = rain_perturb_normal(world_position, normal, wetness);
        vec3 wet_albedo = albedo.rgb * (1.0 - 0.16 * wetness);
        vec3 to_sun = normalize(-weather.sun_direction.xyz);
        float diffuse = max(dot(normal, to_sun), 0.0);
        bool is_pbr = pbr_material(encoded_normal.a);
        bool static_lightmap = is_pbr ? pbr_static_lightmap(encoded_normal.a) : encoded_normal.a < 0.8;
        float hemisphere = is_pbr ? pbr_hemisphere(encoded_normal.a) : static_lightmap ? clamp(encoded_normal.a / 0.75, 0.0, 1.0) :
            clamp((encoded_normal.a - 0.875) * 8.0, 0.0, 1.0);
        float sun_scale = 0.0;
        vec3 sunlight = vec3(0.0);
        // Most rainy frames have no sunlight to shadow.
#ifndef GBUFFER_INPUT
        if (diagnostic && !comparison && panel == 1)
        {
            float visibility = sun_visibility(sun_receiver, screen_uv);
            output_color = vec4(vec3(visibility), 1.0);
            return;
        }
#endif
        if (diagnostic && !comparison && panel == 2)
        {
            // R: baked static-sun channel (unused by dynamic sun), G: hemisphere,
            // B: blue denotes an object without a static lightmap.
            output_color = vec4(static_lightmap ? albedo.a : 1.0,
                hemisphere, static_lightmap ? 0.0 : 1.0, 1.0);
            return;
        }
        if (diagnostic && !comparison && panel == 3)
        {
            output_color = vec4(albedo.rgb, 1.0);
            return;
        }
#ifndef GBUFFER_INPUT
        // The wet normal controls incidence. Both direct BRDFs vanish on
        // back faces. Keep the receiver derivatives above the pixel branches.
        if (has_sun && diffuse > 0.0)
        {
            sun_scale = (comparison_mode == 2 || comparison_mode == 3) ? 1.0 :
                sun_visibility(sun_receiver, screen_uv);
            sunlight = diffuse * sun_scale * weather.sun_color_blend.rgb;
        }
#endif
        float tested_hemi = (comparison_mode == 1 || comparison_mode == 3) ? 1.0 : hemisphere;
        vec3 indirect = comparison_mode == 4 ?
            shadow.hemi_color.rgb * tested_hemi :
            environment_indirect(normal, tested_hemi, is_pbr ? 1.0 / 3.0 : surface.g);
#ifdef GBUFFER_INPUT
        const float ao = 1.0;
#else
        float ao = diagnostic ? 1.0 : ambient_occlusion(depth, screen_uv, normal, world_clip);
#endif
        vec3 lit = wet_albedo * ((shadow.ambient_color.rgb + indirect) * ao + sunlight);
        if (is_pbr)
        {
            float wet_roughness = mix(surface.r, 0.08, wetness * 0.8);
            lit = wet_albedo * (1.0 - surface.g) * surface.b * (shadow.ambient_color.rgb + indirect) * ao;
            if (comparison_mode != 4)
            {
                vec3 view = normalize(camera_position - world_position);
                vec3 reflection = reflect(-view, normal);
                reflection.y = reflection.y * 2.0 - 1.0;
                float roughness = clamp(wet_roughness, 0.04, 1.0);
                vec3 environment = sample_environment(reflection, roughness);
                lit += environment * shadow.hemi_color.rgb * tested_hemi * surface.b * ao *
                    pbr_environment_brdf(wet_albedo, surface.g, roughness, max(dot(normal, view), 0.0));
            }
            if (sun_scale > 0.0 && dot(weather.sun_direction.xyz, weather.sun_direction.xyz) > 1e-8)
                lit += pbr_direct(wet_albedo, surface.g, wet_roughness, normal, normalize(camera_position - world_position),
                    to_sun) * weather.sun_color_blend.rgb * sun_scale;
        }
#ifndef GBUFFER_INPUT
        if (shadow.hemi_color.a > 0.0)
            lit += wet_albedo * (is_pbr ? (1.0 - surface.g) : 1.0) *
                sample_indirect_radiance(screen_uv, depth, normal) * shadow.hemi_color.a;
#endif
        if (!is_pbr && surface.r > 0.0 && comparison_mode != 4)
        {
            vec3 incident = normalize(world_position - camera_position);
            vec3 reflection = reflect(incident, normal);
            float angle = 0.5 + 0.5 * dot(reflection, incident);
            reflection.y = reflection.y * 2.0 - 1.0;
            float gloss = clamp(surface.r + wetness * 0.35, 0.0, 1.0);
            vec3 environment = sample_environment(reflection, 1.0 - gloss);
            vec3 tinted = environment * shadow.hemi_color.rgb * 4.0;
            // Legacy combine applies ambient occlusion to both environment terms.
            lit += tinted * tinted * material_specular(tested_hemi, angle, surface.g) *
                (gloss * ao);
        }
        if (!is_pbr && surface.r > 0.0 && sun_scale > 0.0 && diffuse > 0.0)
        {
            vec3 view_ray = normalize(camera_position - world_position);
            lit += legacy_direct_specular(normal, view_ray, to_sun, surface, diffuse, wetness) *
                weather.sun_color_blend.rgb * sun_scale;
        }
        lit += albedo.rgb * (is_pbr ? surface.a : surface.b);
        // The deferred combine uses distance to the eye. A view-plane
        // projection makes the same tree clearer near the screen edges.
        float fog_near = unpackHalf2x16(floatBitsToUint(weather.ray_dx.w)).y;
        float fog_far = unpackHalf2x16(floatBitsToUint(weather.ray_dy.w)).x;
        float fog_visibility = fog_far > fog_near ?
            clamp((fog_far - distance(world_position, camera_position)) / (fog_far - fog_near), 0.0, 1.0) :
            clamp(dot(vec4(world_position, 1.0), shadow.fog_plane), 0.0, 1.0);
        lit = mix(shadow.fog_color.rgb, lit, fog_visibility);
#ifdef FORWARD_TILES
        if (fog_visibility > 0.0)
            lit += fog_visibility * opaque_point_lighting(screen_uv, world_position, normal,
                wet_albedo, surface, is_pbr, wetness);
#endif
        // R2 blends the combine pass over the sky with squared fog opacity.
        if (fog_visibility < 1.0)
        {
            float fog = 1.0 - fog_visibility;
            vec3 sky = weather_background(weather_sky_direction(screen_uv), clamp(weather.sun_color_blend.a, 0.0, 1.0));
            lit = mix(lit, sky, fog * fog);
        }
#ifndef GBUFFER_INPUT
        if (has_sun && weather.shaft_samples > 0u && shadow.options.z >= 0.0 && !diagnostic)
            lit += weather.sun_color_blend.rgb * sun_scattering(camera_position, sun_receiver.coord,
                normalize(world_position - camera_position), to_sun);
#endif
        // Display gamma and grading are applied after lighting.
        output_color = vec4(max(lit, 0.0), albedo.a);
        return;
    }

    if (diagnostic && !comparison && panel != 0)
    {
        output_color = vec4(0.04, 0.08, 0.18, 1.0);
        return;
    }
    output_color = shade_weather_sky(screen_uv);
}

void main()
{
#ifdef FORWARD_TILES
    select_opaque_tile();
#endif
#ifdef GBUFFER_MSAA
    int samples = textureSamples(albedo_buffer);
    vec4 resolved = vec4(0.0);
    for (int sample_index = 0; sample_index < samples; ++sample_index)
    {
        vec4 sample_color;
        shade_weather_sample(sample_index, sample_color);
        resolved += sample_color;
    }
    pixel_color = resolved / float(max(samples, 1));
#else
    shade_weather_sample(0, pixel_color);
#endif
}
