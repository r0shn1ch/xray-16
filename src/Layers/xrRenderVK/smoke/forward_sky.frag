#version 450
#extension GL_GOOGLE_include_directive : require
#define WEATHER_SKY_SET 1
#include "weather_sky.glsl"

layout(early_fragment_tests) in;
layout(location = 0) in vec2 texcoord;
layout(location = 0) out vec4 pixel_color;

void main()
{
    pixel_color = shade_weather_sky(texcoord);
}
