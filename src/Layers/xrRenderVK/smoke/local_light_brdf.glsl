vec3 local_light_view_ray(mat4 inverse_view_projection, vec2 ndc, vec3 world)
{
    vec4 near_clip = inverse_view_projection * vec4(ndc, 0.0, 1.0);
    return normalize(near_clip.xyz / near_clip.w - world);
}

vec3 local_light_surface(vec3 albedo, vec4 surface, vec3 normal, vec3 view_ray, vec3 to_light,
    bool is_pbr, float wetness)
{
    if (is_pbr)
        return pbr_direct(albedo, surface.g, mix(surface.r, 0.08, wetness * 0.8), normal, view_ray, to_light);

    float incidence = max(dot(normal, to_light), 0.0);
    vec3 color = albedo * incidence;
    if (surface.r > 0.0 && incidence > 0.0)
        color += legacy_direct_specular(normal, view_ray, to_light, surface, incidence, wetness);
    return color;
}
