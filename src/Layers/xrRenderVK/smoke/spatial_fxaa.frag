#version 450
#extension GL_GOOGLE_include_directive : require

layout(set = 0, binding = 0) uniform texture2D scene_color;
layout(set = 0, binding = 1) uniform sampler scene_sampler;
layout(set = 0, binding = 4) uniform texture2D bloom_image;
layout(set = 0, binding = 6) uniform sampler2D depth_image;
layout(push_constant) uniform Settings {
    vec4 grade;
    vec4 tint;
    vec4 add;
    vec4 gray_weights;
    vec4 effect;
    vec4 noise;
    vec4 color_map;
    vec4 bloom;
} settings;
layout(location = 0) in vec2 texcoord;
layout(location = 1) flat in float scene_exposure;
layout(location = 0) out vec4 pixel_color;

vec3 aa_sample(vec2 uv)
{
    return textureLod(sampler2D(scene_color, scene_sampler), uv, 0.0).rgb;
}

#include "fxaa.glsl"
#include "depth_of_field.glsl"
#include "sun_shafts.glsl"
#include "postprocess_grade.glsl"

void main()
{
    ivec2 extent = textureSize(sampler2D(scene_color, scene_sampler), 0);
    vec2 pixel = 1.0 / vec2(extent);
    vec3 image = max(fxaa(texcoord, pixel, settings.color_map.w), vec3(0.0));
    image = apply_depth_of_field(image, pixel, settings.color_map.yz, extent == textureSize(depth_image, 0));
    float shafts = sun_shaft_amount(depth_image, texcoord, settings.effect.xy,
        settings.effect.z, settings.noise.w);
    if (settings.color_map.x == 0.0)
    {
        pixel_color = vec4(image, shafts);
        return;
    }

    if (settings.grade.w > 0.0)
        image = apply_tonemap(image, scene_exposure);
    if (settings.bloom.x > 0.0)
        image += textureLod(sampler2D(bloom_image, scene_sampler), texcoord, 0.0).rgb * settings.bloom.x;
    float gray = dot(image, settings.gray_weights.rgb);
    image = mix(image, vec3(gray), settings.effect.w);
    image = finish_color_grade(image, settings.tint.rgb, settings.add.rgb, settings.grade);
    pixel_color = vec4(image + shafts * settings.noise.xyz, 1.0);
}
