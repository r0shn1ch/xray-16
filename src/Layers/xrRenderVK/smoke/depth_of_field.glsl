float postprocess_depth(vec2 uv)
{
    ivec2 extent = textureSize(depth_image, 0);
    ivec2 pixel = clamp(ivec2(uv * vec2(extent)), ivec2(0), extent - 1);
    return texelFetch(depth_image, pixel, 0).r;
}

// An exact clear value is necessary but insufficient on a partially covered
// silhouette. Keep its one-texel footprint on the original depth path.
bool sky_interior(vec2 uv)
{
    ivec2 extent = textureSize(depth_image, 0);
    ivec2 center = ivec2(uv * vec2(extent));
    for (int y = -1; y <= 1; ++y)
        for (int x = -1; x <= 1; ++x)
            if (texelFetch(depth_image, clamp(center + ivec2(x, y), ivec2(0), extent - 1), 0).r != 1.0)
                return false;
    return true;
}

float depth_of_field_amount(float depth, float focus_disparity)
{
    if (!(depth >= 0.0 && depth <= 1.0)) return 0.0;
    float defocus = abs(depth - settings.tint.w);
    if (settings.bloom.w == 1.0 || settings.bloom.w <= -2.0)
    {
        float limit = depth < settings.tint.w ? settings.bloom.y : settings.bloom.z;
        return smoothstep(0.0, 1.0, defocus / max(abs(limit - settings.tint.w), 0.000001));
    }
    return smoothstep(0.03, 0.7, defocus / focus_disparity);
}

// Keep the kernel in display pixels even when filtering the unscaled scene.
vec3 apply_depth_of_field(vec3 image, vec2 pixel, vec2 output_pixel, bool centered)
{
    float sky_code = floor(abs(settings.bloom.w) / 4096.0);
    float kernel_code = abs(settings.bloom.w) - sky_code * 4096.0;
    if (settings.add.w > 0.0 && kernel_code != 2.0)
    {
        float depth = postprocess_depth(texcoord);
        // Perspective depth packs most of the playable distance range near 1.
        // Normalize by the focus disparity so far focus distances retain blur.
        float focus_disparity = max(1.0 - settings.tint.w, 0.00001);
        bool sky = sky_code > 0.0 && depth == 1.0 && sky_interior(texcoord);
        float defocus = sky ? (sky_code - 1.0) / 4094.0 : depth_of_field_amount(depth, focus_disparity);
        float amount = defocus * settings.add.w;
        if (amount > 0.001)
        {
            const vec2 taps[8] = vec2[8](
                vec2(1.0, 0.0), vec2(0.7071, 0.7071), vec2(0.0, 1.0),
                vec2(-0.7071, 0.7071), vec2(-1.0, 0.0), vec2(-0.7071, -0.7071),
                vec2(0.0, -1.0), vec2(0.7071, -0.7071));
            vec3 blurred = image * 2.0;
            float total = 2.0;
            vec2 spread = kernel_code >= 2.0 ?
                output_pixel * (0.5 * (kernel_code - 2.0) / 409.0 * amount) :
                pixel * (2.0 + 6.0 * amount);
            for (int ring = 0; ring < 2; ++ring)
            {
                vec2 radius = (ring == 0 ? 0.25 : 1.0) * spread;
                float ring_weight = ring == 0 ? 1.0 : 0.5;
                // Inside a single depth texel all eight weights are identical.
                // Four rotated bilinear samples preserve the footprint: match
                // the axis and corner weights of the original eight offsets.
                if (centered && all(lessThan(radius, pixel * 0.5)))
                {
                    const float sum = 0.5 + 0.7071;
                    const float a = 0.5 * (sum + sqrt(sum * sum - 2.0 * 0.7071 * 0.7071));
                    const float b = sum - a;
                    vec2 u = radius * vec2(a, b);
                    vec2 v = radius * vec2(-b, a);
                    blurred += 2.0 * ring_weight * (aa_sample(texcoord + u) + aa_sample(texcoord - u)
                        + aa_sample(texcoord + v) + aa_sample(texcoord - v));
                    total += 8.0 * ring_weight;
                    continue;
                }
                for (int i = 0; i < 8; ++i)
                {
                    vec2 neighbor = clamp(texcoord + taps[i] * radius,
                        pixel * 0.5, 1.0 - pixel * 0.5);
                    float neighbor_depth = postprocess_depth(neighbor);
                    if (sky && neighbor_depth != 1.0) continue;
                    float neighbor_defocus = sky ? defocus : depth_of_field_amount(neighbor_depth, focus_disparity);
                    if (neighbor_defocus <= 0.0) continue;
                    float disparity = max(1.0 - depth, focus_disparity);
                    float weight = ring_weight * (1.0 - smoothstep(0.025, 0.35,
                        abs(neighbor_depth - depth) / disparity)) * min(neighbor_defocus / defocus, 1.0);
                    blurred += aa_sample(neighbor) * weight;
                    total += weight;
                }
            }
            image = mix(image, blurred / total, amount);
        }
    }
    return image;
}
