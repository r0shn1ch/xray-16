#version 450
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 color;
layout(set = 0, binding = 4, std140) uniform Camera { mat4 inverse_view_projection; } camera;
layout(set = 0, binding = 8) uniform sampler2D opaque_depth;
layout(push_constant) uniform Volume
{
    vec4 world_to_local[3];
    vec4 center_radius[4];
    vec4 radiance_density;
} fog;

vec3 local_point(vec4 p)
{
    return vec3(dot(fog.world_to_local[0], p), dot(fog.world_to_local[1], p),
        dot(fog.world_to_local[2], p)) / p.w;
}

// Integral of the radial kernel max(1 - distance^2/radius^2, 0) along
// the visible part of a ray. Both intersections are clipped to opaque depth.
float optical_depth(vec3 origin, vec3 ray, float enter, float leave, vec4 kernel)
{
    if (kernel.w <= 0.0) return 0.0;
    vec3 delta = kernel.xyz - origin;
    float t = dot(delta, ray);
    vec3 lateral = delta - t * ray;
    float r2 = kernel.w * kernel.w;
    float h2 = r2 - dot(lateral, lateral);
    if (h2 <= 0.0) return 0.0;
    float h = sqrt(h2);
    float a = max(enter - t, -h);
    float b = min(leave - t, h);
    if (a >= b) return 0.0;
    return (b - a) * (h2 - (b*b + a*b + a*a) / 3.0) / r2;
}

void main()
{
    vec2 ndc = vec2(uv.x, 1.0 - uv.y) * 2.0 - 1.0;
    float z = textureLod(opaque_depth, uv, 0.0).r;
    vec4 near_clip = camera.inverse_view_projection * vec4(ndc, 0, 1);
    vec4 end_clip = camera.inverse_view_projection * vec4(ndc, z, 1);
    if (abs(near_clip.w) < 1e-8 || abs(end_clip.w) < 1e-8) discard;
    vec3 origin = local_point(near_clip);
    vec3 delta = local_point(end_clip) - origin;
    float distance_to_surface = length(delta);
    if (distance_to_surface < 1e-6) discard;
    vec3 ray = delta / distance_to_surface;
    vec3 inv = mix(vec3(-1), vec3(1), greaterThanEqual(ray, vec3(0))) / max(abs(ray), vec3(1e-7));
    vec3 a = (-0.5 - origin) * inv, b = (0.5 - origin) * inv;
    vec3 lo = min(a, b), hi = max(a, b);
    float enter = max(max(lo.x, lo.y), max(lo.z, 0.0));
    float leave = min(min(hi.x, hi.y), min(hi.z, distance_to_surface));
    if (enter >= leave) discard;
    float total = 0.0;
    for (int i = 0; i < 4; ++i)
        total += optical_depth(origin, ray, enter, leave, fog.center_radius[i]);
    float opacity = 1.0 - exp(-total * fog.radiance_density.w);
    color = vec4(fog.radiance_density.rgb, opacity);
}
