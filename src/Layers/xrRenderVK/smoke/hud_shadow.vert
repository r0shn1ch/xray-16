#version 450
layout(push_constant) uniform Hud { mat4 modelToClip; mat4 clipToLight; } hud;
layout(location=0) in vec3 position;
#ifdef SKINNED
layout(set=1,binding=0,std430) readonly buffer Pose { mat4 bones[]; } pose;
layout(location=3) in uvec4 indices;
layout(location=4) in vec4 weights;
#endif
layout(location=0) out vec4 lightClip;
void main()
{
    vec4 local = vec4(position, 1);
#ifdef SKINNED
    vec4 p = vec4(0);
    for (int i = 0; i < 4; ++i)
        if (weights[i] > 0) p += pose.bones[indices[i]] * local * weights[i];
    local = p;
#endif
    vec4 clip = hud.modelToClip * local;
    lightClip = hud.clipToLight * clip;
    gl_Position = vec4(clip.x, -clip.y, clip.zw);
}
