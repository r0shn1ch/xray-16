#version 450
layout(push_constant) uniform Camera { mat4 mvp; } camera;
layout(location = 0) in vec3 position;
layout(location = 1) in vec3 normal;
layout(location = 2) in vec2 uv;
#ifdef REFLECTION_SKINNED
layout(set = 1, binding = 0, std430) readonly buffer Pose { mat4 bones[]; } pose;
layout(location = 3) in uvec4 indices;
layout(location = 4) in vec4 weights;
#endif
layout(location = 0) out vec2 texcoord;
layout(location = 1) out vec3 surface_normal;

void main()
{
    vec4 point = vec4(position, 1.0);
    surface_normal = normal;
#ifdef REFLECTION_SKINNED
    mat4 skin = mat4(0.0);
    for (int i = 0; i < 4; ++i)
        if (weights[i] > 0.0)
            skin += pose.bones[indices[i]] * weights[i];
    point = skin * point;
    surface_normal = mat3(skin) * normal;
#endif
    gl_Position = camera.mvp * point;
    texcoord = uv;
}
