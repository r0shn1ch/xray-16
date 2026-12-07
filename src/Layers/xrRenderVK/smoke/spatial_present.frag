#version 450
layout(set = 0, binding = 0) uniform texture2D scene_color;
layout(set = 0, binding = 1) uniform sampler scene_sampler;
layout(location = 0) in vec2 texcoord;
layout(location = 0) out vec4 pixel_color;

void main()
{
    pixel_color = vec4(textureLod(sampler2D(scene_color, scene_sampler), texcoord, 0.0).rgb, 1.0);
}
