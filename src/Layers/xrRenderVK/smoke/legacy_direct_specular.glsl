// The caller supplies positive incident light. The half vector can still
// vanish when the eye and the light are on opposite sides of the surface.
float legacy_direct_specular(vec3 normal, vec3 view_ray, vec3 to_light, vec4 surface,
    float incidence, float wetness)
{
    vec3 half_vector = view_ray + to_light;
    float half_length_squared = dot(half_vector, half_vector);
    if (!(half_length_squared > 1e-8))
        return 0.0;

    vec3 half_direction = half_vector * inversesqrt(half_length_squared);
    float gloss = clamp(surface.r + wetness * 0.35, 0.0, 1.0);
    float specular = pow(max(dot(normal, half_direction), 0.0), mix(4.0, 64.0, gloss));
    return specular * clamp(surface.r + wetness * 0.2, 0.0, 1.0) * mix(0.04, 0.25, surface.g) * incidence;
}
