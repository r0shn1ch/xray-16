#version 450
#extension GL_GOOGLE_include_directive : require
layout(set = 0, binding = 6) uniform sampler2D depth_image;
layout(push_constant) uniform Settings {
    vec4 grade;
    vec4 tint; // screen-space sun position xy, intensity z
    vec4 add;  // sun color rgb
    vec4 gray_weights;
    vec4 effect;
    vec4 noise;
    vec4 color_map;
    vec4 bloom;
} settings;
layout(location = 0) in vec2 texcoord;
layout(location = 0) out vec4 pixel_color;

#include "sun_shafts.glsl"

void main()
{
    float shafts = sun_shaft_amount(depth_image, texcoord, settings.tint.xy, settings.tint.z,
        settings.effect.x);
    pixel_color = vec4(settings.add.rgb * shafts, 0.0);
}
