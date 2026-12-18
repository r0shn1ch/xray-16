#version 450
layout(location = 0) in vec3 position;
layout(location = 1) in vec2 uv;
layout(location = 2) in vec4 color;
layout(location = 1) out vec2 texcoord;
layout(location = 3) out vec4 tint;
layout(push_constant) uniform Transform { mat4 mvp; };
void main()
{
    gl_Position = mvp * vec4(position, 1.0);
    gl_Position.y = -gl_Position.y;
    texcoord = uv;
    tint = color;
}
