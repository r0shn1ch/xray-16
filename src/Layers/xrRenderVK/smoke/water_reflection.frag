#version 450
layout(set = 0, binding = 0) uniform sampler2D diffuse_map;
layout(push_constant) uniform Reflection {
    layout(offset = 64) float alpha_ref;
    layout(offset = 80) vec4 ambient;
    vec4 light_direction;
    vec4 light_color;
} reflection;
layout(location = 0) in vec2 texcoord;
layout(location = 1) in vec3 surface_normal;
layout(location = 0) out vec4 color;

void main()
{
    vec4 albedo = texture(diffuse_map, texcoord);
    if (albedo.a < reflection.alpha_ref)
        discard;
    float normal_length_squared = dot(surface_normal, surface_normal);
    vec3 n = normal_length_squared > 1e-8 ?
        surface_normal * inversesqrt(normal_length_squared) : vec3(0.0, 1.0, 0.0);
    float sun = max(dot(n, reflection.light_direction.xyz), 0.0);
    color = vec4(albedo.rgb * (reflection.ambient.rgb + sun * reflection.light_color.rgb), 1.0);
}
