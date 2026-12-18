#version 450
layout(set = 0, binding = 0) uniform sampler2D diffuse;
layout(push_constant) uniform MaterialCutout {
    mat4 mvp;
    float alpha_ref;
    layout(offset = 80) vec4 base_u;
    vec4 base_v;
} material;
layout(location = 0) in vec2 texcoord;
#ifdef DETAIL_SHADOW
layout(location = 1) flat in float coverage;
#endif
void main()
{
    vec4 coordinate = vec4(texcoord, 0.0, 1.0);
    vec2 uv = vec2(dot(coordinate, material.base_u), dot(coordinate, material.base_v));
    if (texture(diffuse, uv).a < material.alpha_ref) discard;
#ifdef DETAIL_SHADOW
    // Fixed light-space ordering, averaged by the shadow filter. Never
    // advance the pattern with frame number or camera jitter.
    const int bayer[16] = int[16](0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5);
    ivec2 pixel = ivec2(gl_FragCoord.xy) & 3;
    if (coverage * 16.0 < float(bayer[pixel.x + 4 * pixel.y]) + 0.5) discard;
#endif
}
