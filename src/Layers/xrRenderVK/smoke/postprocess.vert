#version 450
layout(set = 0, binding = 5) uniform sampler2D exposure_image;
layout(push_constant) uniform Settings {
    vec4 grade;
    vec4 tint;
    vec4 add;
    vec4 gray_weights;
} settings;
layout(location = 0) out vec2 texcoord;
layout(location = 1) flat out float scene_exposure;

void main()
{
    vec2 uv = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2);
    texcoord = uv;
    gl_Position = vec4(uv * 2.0 - 1.0, 0.0, 1.0);
    // Adaptation produces a single texel shared by the whole frame.
    scene_exposure = settings.grade.w > 0.0 && settings.gray_weights.w > 0.5
        ? texelFetch(exposure_image, ivec2(0), 0).r : 1.0;
}
