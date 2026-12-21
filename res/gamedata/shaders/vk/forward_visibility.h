// Direct Forward+ receivers read only depth. The material normal is still
// available here, including its normal map and rain perturbation.
float forward_occlusion(float3 screen, float3 normal)
{
    float depth = screen.z;
    if (receiver_options.w <= 0.0 || depth >= 1.0) return 1.0;
    uint width, height;
    forward_depth.GetDimensions(width, height);
    int2 size = int2(width, height);
    float2 texel = 1.0 / float2(size);
    int2 center = clamp(int2(screen.xy), 0, size - 1);
    float2 center_to_texel = float2(center) + 0.5 - screen.xy;
    float4 pixel_x = inverse_columns[0] * (2.0 * texel.x);
    float4 pixel_y = inverse_columns[1] * (-2.0 * texel.y);
    float4 center_clip = pixel_x * (screen.x - 0.5 * width) + pixel_y * (screen.y - 0.5 * height) +
        inverse_columns[2] * depth + inverse_columns[3];
    if (abs(center_clip.w) < 1e-8) return 1.0;
    float3 position = center_clip.xyz / center_clip.w;
    int direction_count = clamp(int(ao_settings.x + 0.5), 4, 16);
    int mode = int(ao_settings.y);
    float occlusion = 0.0;
    for (int i = 0; i < direction_count; ++i)
    {
        if (mode == 2 && (i & 2) != 0) continue;
        int4 taps = ao_offsets[i];
        float horizon = 0.08;
        for (int ring = 0; ring < 2; ++ring)
        {
            int2 offset = ring == 0 ? taps.xy : taps.zw;
            if (!any(offset))
                continue;
            int2 pixel = center + offset;
            if (any(pixel < 0) || any(pixel >= size))
                continue;
            float sample_depth = forward_depth.SampleLevel(forward_depth_sampler, (float2(pixel) + 0.5) * texel, 0).r;
            if (!(sample_depth >= 0.0 && sample_depth < 1.0))
                continue;
            // Cancel the shared world translation before the perspective divide.
            float2 move = center_to_texel + float2(offset);
            float4 difference = pixel_x * move.x + pixel_y * move.y +
                inverse_columns[2] * (sample_depth - depth);
            float3 displacement = (difference.xyz - position * difference.w) /
                (center_clip.w + difference.w);
            float distance_squared = dot(displacement, displacement);
            if (!(distance_squared >= 0.01 * 0.01 && distance_squared < 1.25 * 1.25))
                continue;
            float distance_to_sample = sqrt(distance_squared);
            float facing = dot(normal, displacement) / distance_to_sample;
            float range_weight = 1.0 - smoothstep(0.15, 1.25, distance_to_sample);
            if (mode == 3)
            {
                // HBAO integrates only the newly occluded part of the horizon
                // along each ray. The inner sample can hide the outer sample.
                occlusion += max(facing - horizon, 0.0) * range_weight;
                horizon = max(horizon, facing);
            }
            else if (mode == 2)
            {
                // HDAO rejects silhouettes by testing a symmetric depth pair.
                // Count each pair once, retaining the original normalization.
                int2 opposite = center - offset;
                if (any(opposite < 0) || any(opposite >= size)) continue;
                float z = forward_depth.SampleLevel(forward_depth_sampler, (float2(opposite) + 0.5) * texel, 0).r;
                if (!(z >= 0.0 && z < 1.0)) continue;
                float2 mirror_move = center_to_texel - float2(offset);
                float4 delta = pixel_x * mirror_move.x + pixel_y * mirror_move.y + inverse_columns[2] * (z - depth);
                float3 other = (delta.xyz - position * delta.w) / (center_clip.w + delta.w);
                float span = length(other);
                if (!(span >= 0.01 && span < 1.25)) continue;
                float pair_height = dot(normal, displacement + other) / (distance_to_sample + span);
                occlusion += 2.0 * smoothstep(0.04, 0.25, pair_height) *
                    (1.0 - smoothstep(0.15, 1.25, max(span, distance_to_sample)));
            }
            else
                occlusion += smoothstep(0.08, 0.35, facing) * range_weight;
        }
    }
    float sample_count = float((mode == 3 ? 1 : 2) * direction_count);
    return clamp(1.0 - receiver_options.w * occlusion / sample_count, 0.2, 1.0);
}

struct ForwardReceiver
{
    float3 coord;
    float2 slope;
    float3 plane;
    float3 world_dx;
    float3 world_dy;
};

// Interpolated triangle positions give a continuous plane even at silhouettes.
// Compute derivatives before alpha testing or branching on individual lights.
ForwardReceiver forward_receiver(float3 world)
{
    ForwardReceiver result = (ForwardReceiver)0;
    if (forward_flags.y & (XRAY_VK_FORWARD_LOCAL_SHADOW | XRAY_VK_FORWARD_PROJECTION))
    {
        result.world_dx = ddx_fine(world);
        result.world_dy = ddy_fine(world);
    }
    if (forward_flags.y & XRAY_VK_FORWARD_LOCAL_SHADOW)
    {
        float3 face = cross(result.world_dx, result.world_dy);
        result.plane = face * rsqrt(max(dot(face, face), 1e-30));
    }
    if (!(forward_flags.y & XRAY_VK_FORWARD_SUN_SHADOW)) return result;
    float4 clip = sun_projection[0] * world.x + sun_projection[1] * world.y +
        sun_projection[2] * world.z + sun_projection[3];
    float3 coord = clip.xyz / max(clip.w, 1e-6);
    coord.xy = coord.xy * 0.5 + 0.5;
    float3 dx = ddx_fine(coord);
    float3 dy = ddy_fine(coord);
    float3 plane = cross(dx, dy);
    // Normalize the projected area by both axis lengths. Camera foreshortening
    // can stretch either axis without changing the receiver's depth gradient.
    float axis_area = sqrt(dot(dx, dx) * dot(dy, dy));
    float2 slope = 0.0;
    float xy_area = abs(plane.z);
    if (xy_area > max(1e-20, 0.02 * axis_area))
    {
        float2 gradient = -plane.xy / plane.z;
        float quad_weight = smoothstep(0.02, 0.05, xy_area / axis_area);
        float slope_weight = 1.0 - smoothstep(3.0, 4.0, max(abs(gradient.x), abs(gradient.y)));
        slope = gradient * (quad_weight * slope_weight);
    }
    result.coord = coord;
    if (clip.w <= 0.0) result.coord.z = 0.0;
    result.slope = slope;
    return result;
}

float shadow_filter(float2 uv, float receiver_depth, float2 slope)
{
    uint width, height;
    forward_sun.GetDimensions(width, height);
    float2 size = float2(width, height);
    float2 texel = 1.0 / size;
    float2 position = uv * size - 0.5;
    float2 base = floor(position);
    float2 f = position - base;
    float4 wx = float4(1.0 - f.x, 2.0 - f.x, 1.0 + f.x, f.x);
    float4 wy = float4(1.0 - f.y, 2.0 - f.y, 1.0 + f.y, f.y);
    float2 lower = base * texel;
    float2 upper = (base + 2.0) * texel;
    // Use the depth of the receiving plane at each sampled texel centre.
    // Clamp the coordinates just as the depth sampler clamps its footprint.
    float4 offsets = float4(-1.0, 0.0, 1.0, 2.0);
    float4 dx = clamp(base.x + offsets, 0.0, size.x - 1.0) - position.x;
    float4 dy = clamp(base.y + offsets, 0.0, size.y - 1.0) - position.y;
    float4 zx = receiver_depth + dx * (slope.x * texel.x);
    float4 zy = dy * (slope.y * texel.y);
    if (ao_settings.z < -0.5)
    {
        float4 visibility = step(zx.yzzy + zy.zzyy, forward_sun.GatherRed(forward_sun_sampler, (base + 1.0) * texel));
        return lerp(lerp(visibility.w, visibility.z, f.x), lerp(visibility.x, visibility.y, f.x), f.y);
    }
    // A gather returns texels in the order (0,1), (1,1), (1,0), (0,0)
    // relative to the footprint origin. The sampler clamps at the map boundary.
    float4 a = step(zx.xyyx + zy.yyxx, forward_sun.GatherRed(forward_sun_sampler, lower));
    float4 b = step(zx.zwwz + zy.yyxx, forward_sun.GatherRed(forward_sun_sampler, float2(upper.x, lower.y)));
    float4 c = step(zx.xyyx + zy.wwzz, forward_sun.GatherRed(forward_sun_sampler, float2(lower.x, upper.y)));
    float4 d = step(zx.zwwz + zy.wwzz, forward_sun.GatherRed(forward_sun_sampler, upper));
    // A circular kernel suppresses the block pattern on diagonal edges.
    // Reuse the same four gathers and evaluate weights before edge clamping.
    if (ao_settings.z > 0.5)
    {
        float4 x2 = (offsets - f.x) * (offsets - f.x);
        float4 y2 = (offsets - f.y) * (offsets - f.y);
        float4 wa = max(4.0 - x2.xyyx - y2.yyxx, 0.0);
        float4 wb = max(4.0 - x2.zwwz - y2.yyxx, 0.0);
        float4 wc = max(4.0 - x2.xyyx - y2.wwzz, 0.0);
        float4 wd = max(4.0 - x2.zwwz - y2.wwzz, 0.0);
        wa *= wa;
        wb *= wb;
        wc *= wc;
        wd *= wd;
        return (dot(a, wa) + dot(b, wb) + dot(c, wc) + dot(d, wd)) /
            dot(wa + wb + wc + wd, float4(1.0, 1.0, 1.0, 1.0));
    }
    // Each axis sums to four for every subtexel position.
    return (dot(a, wx.xyyx * wy.yyxx) + dot(b, wx.zwwz * wy.yyxx) +
        dot(c, wx.xyyx * wy.wwzz) + dot(d, wx.zwwz * wy.wwzz)) * (1.0 / 16.0);
}

float forward_visibility(ForwardReceiver receiver)
{
    float3 coord = receiver.coord;
    float2 uv = coord.xy;
    if (any(uv < 0.0) || any(uv > 1.0) ||
        coord.z <= 0.0 || coord.z >= 1.0) return 1.0;
    float visibility = shadow_filter(uv, coord.z - receiver_options.x, receiver.slope);
    // Fade all faces of the map. A depth margin of 0.03 spans about 9.6 m
    // in the primary map, matching the lateral margin on Medium.
    const float depth_margin = 0.03;
    float lateral_edge = min(min(uv.x, uv.y), min(1.0 - uv.x, 1.0 - uv.y));
    float depth_edge = min(coord.z, 1.0 - coord.z);
    float edge = min(lateral_edge, depth_edge * (receiver_options.z / depth_margin));
    float coverage = receiver_options.z > 0.0 ? smoothstep(0.0, receiver_options.z, edge) : 1.0;
    return lerp(1.0, visibility, coverage);
}
