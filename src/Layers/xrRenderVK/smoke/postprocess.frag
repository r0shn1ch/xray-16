#version 450
#extension GL_GOOGLE_include_directive : require
#include "postprocess_grade.glsl"
layout(set = 0, binding = 0) uniform texture2D frame_image;
layout(set = 0, binding = 1) uniform sampler frame_sampler;
layout(set = 0, binding = 2) uniform texture2D color_map_a;
layout(set = 0, binding = 3) uniform texture2D color_map_b;
layout(set = 0, binding = 4) uniform texture2D bloom_image;
layout(set = 0, binding = 6) uniform sampler2D depth_image;
layout(set = 0, binding = 7) uniform texture2D motion_image;
layout(set = 0, binding = 8) uniform texture2D noise_image;

layout(push_constant) uniform Settings {
    vec4 grade;
    vec4 tint;
    vec4 add;
    vec4 gray_weights;
    vec4 effect;
    vec4 noise;
    vec4 color_map;
    vec4 bloom;
} settings;
layout(location = 0) in vec2 texcoord;
layout(location = 1) flat in float scene_exposure;
layout(location = 0) out vec4 pixel_color;
layout(constant_id = 0) const bool full_reconstruction = true;
layout(constant_id = 1) const bool legacy_effects = true;

float random_noise(uvec2 cell, uint tick)
{
    // Mix time separately so a large animation tick cannot erase pixel coordinates.
    uint seed = cell.x + 65537u * cell.y + 2654435769u * tick;
    seed ^= seed >> 16;
    seed *= 0x7feb352du;
    seed ^= seed >> 15;
    seed *= 0x846ca68bu;
    seed ^= seed >> 16;
    // Average the four bytes of one hash. This keeps unit mean modulation
    // without the frequent black and white outliers of uniform grain.
    return dot(unpackUnorm4x8(seed), vec4(0.25));
}

vec3 sample_source(vec2 uv)
{
    vec2 border = 0.5 / vec2(textureSize(sampler2D(frame_image, frame_sampler), 0));
    return texture(sampler2D(frame_image, frame_sampler), clamp(uv, border, 1.0 - border)).rgb;
}

vec3 aa_sample(vec2 uv)
{
    // The composite uses a linear clamp-to-edge sampler. At mip zero the
    // sampler repeats the edge texel, including for FXAA taps outside the image.
    return textureLod(sampler2D(frame_image, frame_sampler), uv, 0.0).rgb;
}

#include "fxaa.glsl"

float cubic_weight(float x)
{
    x = abs(x);
    if (x < 1.0) return ((1.5 * x - 2.5) * x) * x + 1.0;
    if (x < 2.0) return ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0;
    return 0.0;
}

vec3 cubic_upscale(vec2 uv)
{
    ivec2 size = textureSize(sampler2D(frame_image, frame_sampler), 0);
    vec2 position = uv * vec2(size) - 0.5;
    ivec2 base = ivec2(floor(position));
    vec2 fraction = fract(position);
    vec4 weights_x = vec4(cubic_weight(-1.0 - fraction.x), cubic_weight(-fraction.x),
        cubic_weight(1.0 - fraction.x), cubic_weight(2.0 - fraction.x));
    vec4 weights_y = vec4(cubic_weight(-1.0 - fraction.y), cubic_weight(-fraction.y),
        cubic_weight(1.0 - fraction.y), cubic_weight(2.0 - fraction.y));
    vec3 result = vec3(0.0), minimum_color = vec3(1e20), maximum_color = vec3(-1e20);
    for (int y = -1; y <= 2; ++y)
        for (int x = -1; x <= 2; ++x)
        {
            ivec2 at = clamp(base + ivec2(x, y), ivec2(0), size - 1);
            vec3 value = texelFetch(sampler2D(frame_image, frame_sampler), at, 0).rgb;
            result += value * weights_x[x + 1] * weights_y[y + 1];
            if (x >= 0 && x <= 1 && y >= 0 && y <= 1)
            {
                minimum_color = min(minimum_color, value);
                maximum_color = max(maximum_color, value);
            }
        }
    return clamp(result, minimum_color, maximum_color);
}

vec3 reconstructed(vec2 uv, vec2 pixel)
{
    float upscale_mode = floor(settings.color_map.w + 0.0001);
    float aa_mode = mod(upscale_mode, 2.0);
    if (upscale_mode >= 2.0 && aa_mode == 0.0)
        return max(cubic_upscale(uv), vec3(0.0));
    vec3 filtered = fxaa(uv, pixel, aa_mode);
    if (upscale_mode >= 2.0)
        filtered += cubic_upscale(uv) - aa_sample(uv);
    return max(filtered, vec3(0.0));
}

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

void main()
{
    vec2 pixel = 1.0 / vec2(textureSize(sampler2D(frame_image, frame_sampler), 0));
    // The legacy duality values are normalized screen offsets.
    vec2 dual = settings.effect.yz * 0.5;
    vec4 spatial = full_reconstruction ? vec4(0.0) :
        textureLod(sampler2D(frame_image, frame_sampler), texcoord, 0.0);
    vec3 image = !full_reconstruction ? max(spatial.rgb, vec3(0.0)) :
        any(notEqual(dual, vec2(0.0)))
        ? 0.5 * (reconstructed(texcoord + dual, pixel) + reconstructed(texcoord - dual, pixel))
        : reconstructed(texcoord, pixel);
    float motion_blur = clamp(fract(settings.color_map.w) * 2.0, 0.0, 1.0);
    if (legacy_effects && full_reconstruction && motion_blur > 0.001)
    {
        vec2 velocity = texture(sampler2D(motion_image, frame_sampler), texcoord).rg * motion_blur;
        if (any(isnan(velocity)) || any(isinf(velocity))) velocity = vec2(0.0);
        vec2 motion_pixels = velocity / pixel;
        float pixel_length = length(motion_pixels);
        if (pixel_length > 24.0)
        {
            velocity *= 24.0 / pixel_length;
            pixel_length = 24.0;
        }
        float depth = pixel_length > 0.5 ? postprocess_depth(texcoord) : -1.0;
        if (depth >= 0.0 && depth <= 1.0)
        {
            float disparity = max(1.0 - depth, 0.001);
            vec3 blurred = vec3(0.0);
            float total_weight = 0.0;
            for (int tap = 0; tap < 5; ++tap)
            {
                float position = float(tap) * 0.25 - 0.5;
                vec2 sample_uv = clamp(texcoord + velocity * position,
                    pixel * 0.5, 1.0 - pixel * 0.5);
                float sample_depth = postprocess_depth(sample_uv);
                if (!(sample_depth >= 0.0 && sample_depth <= 1.0)) continue;
                float weight = 1.0 - smoothstep(0.02, 0.15, abs(sample_depth - depth) / disparity);
                blurred += aa_sample(sample_uv) * weight;
                total_weight += weight;
            }
            if (total_weight > 0.0)
                image = mix(image, blurred / total_weight, motion_blur);
        }
    }
    // The source may already be upscaled. UV derivatives measure one output
    // pixel independently of scene resolution and the reconstruction path.
    vec2 output_pixel = abs(vec2(dFdx(texcoord.x), dFdy(texcoord.y)));
    float sky_code = floor(abs(settings.bloom.w) / 4096.0);
    float kernel_code = abs(settings.bloom.w) - sky_code * 4096.0;
    if (legacy_effects && full_reconstruction && settings.add.w > 0.0 && kernel_code != 2.0)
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
    if (settings.grade.w > 0.0 && (settings.gray_weights.w > 0.5 || textureQueryLevels(sampler2D(frame_image, frame_sampler)) > 1))
    {
        // The source image's last mip is the measured scene-wide average.
        // Restrict the gain so a bright sky or dark interior cannot turn a
        // single frame into clipped white or amplify dark UI excessively.
        float exposure;
        if (settings.gray_weights.w > 0.5)
            exposure = scene_exposure;
        else
        {
            int last_mip = textureQueryLevels(sampler2D(frame_image, frame_sampler)) - 1;
            vec3 average = texelFetch(sampler2D(frame_image, frame_sampler), ivec2(0), last_mip).rgb;
            float luminance = dot(average, vec3(0.30, 0.38, 0.22) / 0.90);
            float floor_luminance = max(-settings.gray_weights.w, 0.0001);
            exposure = mix(1.0, settings.color_map.z, settings.grade.w) /
                mix(1.0, luminance + floor_luminance, settings.grade.w);
            exposure = clamp(exposure, 1.0 / 128.0, 20.0);
        }
        image = apply_tonemap(image, exposure);
    }
    int mip_levels = textureQueryLevels(sampler2D(bloom_image, frame_sampler));
    if (settings.bloom.x > 0.0 && mip_levels > 0)
    {
        image += textureLod(sampler2D(bloom_image, frame_sampler), texcoord, 0.0).rgb * settings.bloom.x;
    }
    if (legacy_effects && settings.effect.x > 0.0)
    {
        vec2 radius = pixel * settings.effect.x * 0.5;
        vec3 blurred = image * 4.0;
        blurred += sample_source(texcoord + vec2(radius.x, 0.0));
        blurred += sample_source(texcoord - vec2(radius.x, 0.0));
        blurred += sample_source(texcoord + vec2(0.0, radius.y));
        blurred += sample_source(texcoord - vec2(0.0, radius.y));
        image = blurred * 0.125;
    }
    if (legacy_effects && settings.color_map.x > 0.0)
    {
        float luminance = clamp(dot(image, vec3(0.3333)), 0.001, 0.999);
        vec2 uv = vec2(luminance, 0.5);
        vec3 mapped = mix(texture(sampler2D(color_map_a, frame_sampler), uv).rgb,
                          texture(sampler2D(color_map_b, frame_sampler), uv).rgb,
                          settings.color_map.y);
        image = mix(image, mapped, settings.color_map.x);
    }
    float gray = dot(image, settings.gray_weights.rgb);
    image = mix(image, vec3(gray), settings.effect.w);
    if (legacy_effects && settings.noise.x > 0.0)
    {
        float tick = floor(settings.noise.w * max(settings.noise.z, 0.01));
        uint phase = uint(mod(tick, 65536.0));
        vec3 grain;
        if (settings.noise.y < 0.0)
        {
            // Match R2's integral tile count and frame-dependent texture offset.
            vec2 size = vec2(textureSize(sampler2D(noise_image, frame_sampler), 0));
            vec2 tile = floor(size * -settings.noise.y) + 1.0;
            uint shift = phase * 2654435769u;
            vec2 offset = floor(unpackUnorm2x16(shift) * tile) + 0.5;
            // The fullscreen triangle maps pixel centers to normalized output UVs.
            // Keep grain in display pixels even when the scene is upscaled.
            vec2 extent = round(gl_FragCoord.xy / texcoord);
            vec2 uv = texcoord * (floor(extent / tile) + 1.0) + offset / tile;
            grain = texture(sampler2D(noise_image, frame_sampler), fract(uv)).rgb;
        }
        else
        {
            vec2 cell = floor(gl_FragCoord.xy / max(settings.noise.y, 1.0));
            grain = vec3(random_noise(uvec2(cell), phase));
        }
        image *= mix(vec3(1.0), grain * 2.0, settings.noise.x);
    }
    image = finish_color_grade(image, settings.tint.rgb, settings.add.rgb, settings.grade);
    // A negative DOF strength selects the scene-resolution shaft channel.
    // It is added after grading, as in the native-resolution shaft draw.
    if (!full_reconstruction && settings.add.w < 0.0)
        image += settings.bloom.yzw * spatial.a;
    pixel_color = vec4(image, 1.0);
}
