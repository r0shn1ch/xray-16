struct SunShadowReceiver
{
    vec3 coord;
    vec2 slope;
};

vec3 sun_receiver_coord(vec4 projected)
{
    vec3 ndc = projected.xyz * (sign(projected.w) / max(abs(projected.w), 1e-6));
    return vec3(ndc.xy * 0.5 + 0.5, ndc.z);
}

float sun_receiver_depth_at(ivec2 pixel, int sample_index)
{
#ifdef GBUFFER_MSAA
    return texelFetch(depth_buffer, pixel, sample_index).r;
#else
    return texelFetch(depth_buffer, pixel, 0).r;
#endif
}

vec3 sun_receiver_one_sided(vec4 projected, vec3 coord, ivec2 pixel, ivec2 axis, ivec2 size,
    vec4 screen_step, float depth, int sample_index)
{
    ivec2 previous_pixel = max(pixel - axis, ivec2(0));
    ivec2 next_pixel = min(pixel + axis, size - 1);
    float previous = sun_receiver_depth_at(previous_pixel, sample_index) - depth;
    float next = sun_receiver_depth_at(next_pixel, sample_index) - depth;
    // A steep smooth plane has valid neighbors on both sides. At a silhouette
    // keep the closest depth, or use the interior side at the screen edge.
    bool before = any(notEqual(previous_pixel, pixel)) &&
        (all(equal(next_pixel, pixel)) || abs(previous) < abs(next));
    // Two depths on the same side of the centre cannot establish a planar
    // slope across it. Keep the lateral step for a thin or curved receiver.
    float delta = previous * next > 0.0 ? 0.0 : (before ? previous : next);
    vec4 offset = shadow.inverse_view_projection[2] * delta +
        (before ? -screen_step : screen_step);
    return sun_receiver_coord(projected + shadow.sun_view_projection * offset) - coord;
}

SunShadowReceiver sun_shadow_receiver(vec4 world, vec2 screen_uv, float depth, int sample_index)
{
    if (shadow.options.z < 0.0) return SunShadowReceiver(vec3(0.0), vec2(0.0));
    vec4 projected = shadow.sun_view_projection * world;
    vec3 coord = sun_receiver_coord(projected);
    // The derivative quad must be evaluated before per-pixel branches.
    // A quad viewed edge-on by the light cannot establish a reliable depth plane.
    vec3 dx = dFdxFine(coord);
    vec3 dy = dFdyFine(coord);
    vec2 depth_delta = vec2(dFdxFine(depth), dFdyFine(depth));
    vec2 ndc_step = 2.0 * vec2(dFdxFine(screen_uv.x), -dFdyFine(screen_uv.y));
    // Compare the depth-driven displacement with a two-pixel step at
    // constant depth. The common smooth case keeps the quad derivatives.
    vec4 z = shadow.inverse_view_projection[2];
    vec3 depth_axis = z.xyz * world.w - world.xyz * z.w;
    vec3 x = shadow.inverse_view_projection[0].xyz, y = shadow.inverse_view_projection[1].xyz;
    vec2 lateral = ndc_step * world.w;
    bvec2 suspect = greaterThan(depth_delta * depth_delta * dot(depth_axis, depth_axis),
        4.0 * lateral * lateral * vec2(dot(x, x), dot(y, y)));
    if (depth < 0.99999 && any(suspect))
    {
#ifdef GBUFFER_MSAA
        ivec2 size = textureSize(depth_buffer);
#else
        ivec2 size = textureSize(depth_buffer, 0);
#endif
        ivec2 pixel = clamp(ivec2(screen_uv * vec2(size)), ivec2(0), size - 1);
        if (suspect.x && size.x > 1)
            dx = sun_receiver_one_sided(projected, coord, pixel, ivec2(1, 0), size,
                shadow.inverse_view_projection[0] * (2.0 / float(size.x)), depth, sample_index);
        if (suspect.y && size.y > 1)
            dy = sun_receiver_one_sided(projected, coord, pixel, ivec2(0, 1), size,
                shadow.inverse_view_projection[1] * (-2.0 / float(size.y)), depth, sample_index);
    }
    vec3 plane = cross(dx, dy);
    // Normalize the projected area by both axis lengths. Camera foreshortening
    // can stretch either axis without changing the receiver's depth gradient.
    float axis_area = sqrt(dot(dx, dx) * dot(dy, dy));
    vec2 slope = vec2(0.0);
    float xy_area = abs(plane.z);
    if (xy_area > max(1e-20, 0.02 * axis_area))
    {
        vec2 gradient = -plane.xy / plane.z;
        float quad_weight = smoothstep(0.02, 0.05, xy_area / axis_area);
        float slope_weight = 1.0 - smoothstep(3.0, 4.0, max(abs(gradient.x), abs(gradient.y)));
        slope = gradient * (quad_weight * slope_weight);
    }
    if (abs(world.w) < 1e-6 || projected.w * sign(world.w) <= 0.0)
        coord.z = 0.0;
    return SunShadowReceiver(coord, slope);
}

float shadow_filter(vec2 uv, float receiver_depth, vec2 slope)
{
    vec2 size = vec2(textureSize(sun_shadow, 0));
    vec2 texel = 1.0 / size;
    vec2 position = uv * size - 0.5;
    vec2 base = floor(position);
    vec2 f = position - base;
    vec4 wx = vec4(1.0 - f.x, 2.0 - f.x, 1.0 + f.x, f.x);
    vec4 wy = vec4(1.0 - f.y, 2.0 - f.y, 1.0 + f.y, f.y);
    vec2 lower = base * texel;
    vec2 upper = (base + 2.0) * texel;
    // Use the depth of the receiving plane at each sampled texel centre.
    // Clamp the coordinates just as the depth sampler clamps its footprint.
    vec4 offsets = vec4(-1.0, 0.0, 1.0, 2.0);
    vec4 dx = clamp(base.x + offsets, 0.0, size.x - 1.0) - position.x;
    vec4 dy = clamp(base.y + offsets, 0.0, size.y - 1.0) - position.y;
    vec4 zx = receiver_depth + dx * (slope.x * texel.x);
    vec4 zy = dy * (slope.y * texel.y);
    if (shadow.ao_settings.z < -0.5)
    {
        vec4 visibility = step(zx.yzzy + zy.zzyy, textureGather(sun_shadow, (base + 1.0) * texel));
        return mix(mix(visibility.w, visibility.z, f.x), mix(visibility.x, visibility.y, f.x), f.y);
    }
    // A gather returns texels in the order (0,1), (1,1), (1,0), (0,0)
    // relative to the footprint origin. The sampler clamps at the map boundary.
    vec4 a = step(zx.xyyx + zy.yyxx, textureGather(sun_shadow, lower));
    vec4 b = step(zx.zwwz + zy.yyxx, textureGather(sun_shadow, vec2(upper.x, lower.y)));
    vec4 c = step(zx.xyyx + zy.wwzz, textureGather(sun_shadow, vec2(lower.x, upper.y)));
    vec4 d = step(zx.zwwz + zy.wwzz, textureGather(sun_shadow, upper));
    // A circular kernel suppresses the block pattern on diagonal edges.
    // Reuse the same four gathers and evaluate weights before edge clamping.
    if (shadow.ao_settings.z > 0.5)
    {
        vec4 x2 = (offsets - f.x) * (offsets - f.x);
        vec4 y2 = (offsets - f.y) * (offsets - f.y);
        vec4 wa = max(4.0 - x2.xyyx - y2.yyxx, 0.0);
        vec4 wb = max(4.0 - x2.zwwz - y2.yyxx, 0.0);
        vec4 wc = max(4.0 - x2.xyyx - y2.wwzz, 0.0);
        vec4 wd = max(4.0 - x2.zwwz - y2.wwzz, 0.0);
        wa *= wa;
        wb *= wb;
        wc *= wc;
        wd *= wd;
        return (dot(a, wa) + dot(b, wb) + dot(c, wc) + dot(d, wd)) /
            dot(wa + wb + wc + wd, vec4(1.0, 1.0, 1.0, 1.0));
    }
    // Each axis sums to four for every subtexel position.
    return (dot(a, wx.xyyx * wy.yyxx) + dot(b, wx.zwwz * wy.yyxx) +
        dot(c, wx.xyyx * wy.wwzz) + dot(d, wx.zwwz * wy.wwzz)) * (1.0 / 16.0);
}

float shadow_map_visibility(SunShadowReceiver receiver)
{
    vec3 coord = receiver.coord;
    vec2 uv = coord.xy;
    if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0))) ||
        coord.z <= 0.0 || coord.z >= 1.0) return 1.0;
    float visibility = shadow_filter(uv, coord.z - shadow.options.x, receiver.slope);
    // Fade all faces of the map. A depth margin of 0.03 spans about 9.6 m
    // in the primary map, matching the lateral margin on Medium.
    const float depth_margin = 0.03;
    float lateral_edge = min(min(uv.x, uv.y), min(1.0 - uv.x, 1.0 - uv.y));
    float depth_edge = min(coord.z, 1.0 - coord.z);
    float edge = min(lateral_edge, depth_edge * (shadow.options.z / depth_margin));
    float coverage = shadow.options.z > 0.0 ? smoothstep(0.0, shadow.options.z, edge) : 1.0;
    return mix(1.0, visibility, coverage);
}

float sun_visibility(SunShadowReceiver receiver, vec2 screen_uv)
{
    float visibility = shadow_map_visibility(receiver);
    if (shadow.ambient_color.a > 0.5)
        visibility = min(visibility, texture(ray_visibility, screen_uv).r);
    return visibility;
}
