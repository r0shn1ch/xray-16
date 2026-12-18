#version 450
layout(location = 0) in vec2 texcoord;
layout(location = 0) out vec4 color;
layout(set = 0, binding = 0) uniform sampler2D rain_texture;
layout(push_constant) uniform Weather { layout(offset = 64) vec4 tint; } weather;

void main()
{
    color = texture(rain_texture, texcoord) * weather.tint;
}
