vec3 apply_tonemap(vec3 image, float exposure)
{
    vec3 exposed = max(image * exposure, 0.0);
    const float white_squared = 1.7 * 1.7;
    vec3 mapped = exposed * (1.0 + exposed / white_squared) / (1.0 + exposed);
    return mapped;
}

vec3 finish_color_grade(vec3 image, vec3 tint, vec3 add, vec4 grade)
{
    image = image * tint + add;
    // Match CGammaControl::GenLUT for DXGI, including its neutral midpoint.
    image = max(image, 0.0);
    if (grade.x != 1.0)
        image = pow(image, vec3(1.0 / max(grade.x, 0.01)));
    return max(image * (0.5 + 0.5 * grade.z) + 0.25 * (grade.y - grade.z), 0.0);
}
