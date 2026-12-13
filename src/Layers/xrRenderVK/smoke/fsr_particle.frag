#version 450
layout(location = 1) in vec2 texcoord;
layout(location = 3) in vec4 tint;
layout(set = 0, binding = 0) uniform sampler2D diffuse;
layout(push_constant) uniform Material
{
    layout(offset = 64) vec4 base_u;
    vec4 base_v;
};
layout(location = 0) out float reactive;
void main()
{
    vec4 coord = vec4(texcoord, 0.0, 1.0);
    vec2 uv = vec2(dot(base_u, coord), dot(base_v, coord));
    reactive = clamp(texture(diffuse, uv).a * tint.a, 0.0, 1.0);
}
