#version 450
layout(set = 1, binding = 2) uniform sampler2D opaque_depth;
layout(set = 1, binding = 3, std140) uniform Scene {
    mat4 inverse_view_projection;
    vec4 camera_position;
    vec4 fog_plane;
} scene;
layout(push_constant) uniform Surface {
    layout(offset = 64) float opacity;
    float environment;
    float soft_water;
};
layout(location = 0) out float composition;
void main()
{
    // Match the coverage of water.frag using the same depth and fog inputs.
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    float behind = texelFetch(opaque_depth, pixel, 0).r;
    if (gl_FragCoord.z > behind)
        discard;
    if (opacity < 0.0)
    {
        composition = clamp(-opacity, 0.08, 0.65);
        return;
    }
    float delta = behind - gl_FragCoord.z;
    if (environment == 0.0)
    {
        float shore = soft_water > 0.0 ? clamp(delta * 48.0, 0.0, 1.0) : 1.0;
        composition = clamp(opacity * (0.25 + 0.75 * shore), 0.06, 0.88);
        return;
    }
    vec2 screen = gl_FragCoord.xy / vec2(textureSize(opaque_depth, 0));
    vec4 clip = scene.inverse_view_projection *
        vec4(screen.x * 2.0 - 1.0, 1.0 - screen.y * 2.0, gl_FragCoord.z, 1.0);
    float bottom_w = clip.w + scene.inverse_view_projection[2].w * delta;
    float thickness = max(1.0 / max(bottom_w, 1e-5) - 1.0 / max(clip.w, 1e-5), 0.0);
    vec3 surface = clip.xyz / max(abs(clip.w), 1e-5) * sign(clip.w);
    float visibility = clamp(dot(vec4(surface, 1.0), scene.fog_plane), 0.0, 1.0);
    float shore = soft_water > 0.0 ? 1.0 - exp(-3.2 * thickness) : 1.0;
    composition = shore * visibility * visibility;
}
