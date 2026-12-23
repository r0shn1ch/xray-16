// One uniform slot per shadow-casting light. Tile.w is the array layer,
// complemented for faces containing only cached static casters.
struct LocalShadow
{
    float4 columns[24];
    int4 tiles[6];
    float4 parameters;
};

#if defined(VK_BINDLESS_LEVEL)
[[vk::combinedImageSampler]][[vk::binding(7, 3)]] Texture2DArray<float4> local_dynamic;
[[vk::combinedImageSampler]][[vk::binding(7, 3)]] SamplerState local_dynamic_sampler;
[[vk::combinedImageSampler]][[vk::binding(8, 3)]] Texture2DArray<float4> local_static;
[[vk::combinedImageSampler]][[vk::binding(8, 3)]] SamplerState local_static_sampler;
[[vk::binding(9, 3)]]
#else
#define local_dynamic_sampler diffuse_sampler
#define local_static_sampler diffuse_sampler
#if defined(VK_SKINNED)
[[vk::binding(3, 3)]] Texture2DArray<float4> local_dynamic : register(t25);
[[vk::binding(7, 3)]] Texture2DArray<float4> local_static : register(t26);
[[vk::binding(8, 3)]]
#else
[[vk::binding(3, 2)]] Texture2DArray<float4> local_dynamic : register(t25);
[[vk::binding(7, 2)]] Texture2DArray<float4> local_static : register(t26);
[[vk::binding(8, 2)]]
#endif
#endif
cbuffer LocalShadows
{
    LocalShadow local_shadows[XRAY_VK_FORWARD_SHADOW_SLOTS];
};

float4 local_block(float3 position, bool dynamic_face)
{
    float4 depths = local_static.GatherRed(local_static_sampler, position);
    if (dynamic_face)
        depths = min(depths, local_dynamic.GatherRed(local_dynamic_sampler, position));
    return depths;
}

float local_filter(int4 tile, float2 uv, float2 gradient, float depth, float2 texel)
{
    float2 grid = uv * tile.z - 0.5;
    int2 base = int2(floor(grid));
    float2 f = grid - base;
    float4 wx = float4(1.0 - f.x, 2.0 - f.x, 1.0 + f.x, f.x);
    float4 wy = float4(1.0 - f.y, 2.0 - f.y, 1.0 + f.y, f.y);
    float2 slope = gradient / tile.z;
    bool dynamic_face = tile.w >= 0;
    int layer = dynamic_face ? tile.w : ~tile.w;
    float sum = 0.0;
    if (all(base >= 1) && all(base < tile.z - 2))
    {
        float4 dx = (float4(-1, 0, 1, 2) - f.x) * slope.x;
        float4 dy = (float4(-1, 0, 1, 2) - f.y) * slope.y;
        float2 lo = (tile.xy + base) * texel;
        float2 hi = (tile.xy + base + 2) * texel;
        float4 a = local_block(float3(lo, layer), dynamic_face);
        float4 b = local_block(float3(hi.x, lo.y, layer), dynamic_face);
        float4 c = local_block(float3(lo.x, hi.y, layer), dynamic_face);
        float4 d = local_block(float3(hi, layer), dynamic_face);
        sum = dot(step(depth + clamp(dx.xyyx + dy.yyxx, -.01, .01), a), wx.xyyx * wy.yyxx) +
            dot(step(depth + clamp(dx.zwwz + dy.yyxx, -.01, .01), b), wx.zwwz * wy.yyxx) +
            dot(step(depth + clamp(dx.xyyx + dy.wwzz, -.01, .01), c), wx.xyyx * wy.wwzz) +
            dot(step(depth + clamp(dx.zwwz + dy.wwzz, -.01, .01), d), wx.zwwz * wy.wwzz);
    }
    else
    {
        // A filter at the edge must never read another atlas tile.
        for (int y = 0; y < 4; ++y)
            for (int x = 0; x < 4; ++x)
            {
                int2 pixel = clamp(base + int2(x, y) - 1, 0, tile.z - 1);
                int4 address = int4(pixel + tile.xy, layer, 0);
                float sample_depth = local_static.Load(address).r;
                if (dynamic_face) sample_depth = min(sample_depth, local_dynamic.Load(address).r);
                float correction = clamp(dot(slope, pixel - grid), -.01, .01);
                // Evaluate the tent directly so the uncommon border path does not
                // require addressable weight arrays in every fragment.
                float2 weight = 2.0 - abs(float2(x, y) - 1.0 - f);
                sum += step(depth + correction, sample_depth) * weight.x * weight.y;
            }
    }
    return sum * (1.0 / 16.0);
}

float local_face(uint slot, int face, float3 world, float3 bias, float3 plane, float3 normal, float2 texel)
{
    int4 tile = local_shadows[slot].tiles[face];
    if (tile.z <= 0) return -1.0;
    int first = face * 4;
    float4 cx = local_shadows[slot].columns[first];
    float4 cy = local_shadows[slot].columns[first + 1];
    float4 cz = local_shadows[slot].columns[first + 2];
    float4 clip = cx * world.x + cy * world.y + cz * world.z + local_shadows[slot].columns[first + 3];
    if (clip.w <= 0.0) return -1.0;
    float3 projected = clip.xyz / clip.w;
    float2 uv = projected.xy * 0.5 + 0.5;
    if (any(uv < 0.0) || any(uv > 1.0) || projected.z <= 0.0 || projected.z >= 1.0) return -1.0;
    float4 receiver = clip + cx * bias.x + cy * bias.y + cz * bias.z;
    if (receiver.w <= 0.0) return -1.0;
    float2 gradient = 0.0;
    float alignment = abs(dot(plane, normal));
    if (alignment > .35)
    {
        float3 tx = cross(plane, abs(plane.y) < .9 ? float3(0,1,0) : float3(1,0,0));
        float3 ty = cross(plane, tx);
        float4 x = cx * tx.x + cy * tx.y + cz * tx.z;
        float4 y = cx * ty.x + cy * ty.y + cz * ty.z;
        float3 projected_plane = cross(x.xyz - projected * x.w, y.xyz - projected * y.w);
        if (abs(projected_plane.z) > 1e-12)
            gradient = -2.0 * projected_plane.xy * smoothstep(.35, .65, alignment) / projected_plane.z;
    }
    float visibility = local_filter(tile, uv, gradient, receiver.z / receiver.w, texel);
    return lerp(1.0, visibility, smoothstep(0.0, .125, projected.z));
}

float local_visibility(float type, float3 world, float3 l, float3 plane, float3 normal)
{
    // Preserve the spot/point comparison used by transparent materials.
    bool spot = type >= .5;
    uint slot = uint(spot ? type - 1.0 : -type) - 1u;
    if (slot >= XRAY_VK_FORWARD_SHADOW_SLOTS) return 1.0;
    float4 params = local_shadows[slot].parameters;
    float3 bias = l * params.y;
    uint width, height, layers;
    local_static.GetDimensions(width, height, layers);
    float2 texel = 1.0 / float2(width, height);
    float3 axes = abs(l);
    int axis = axes.x >= axes.y && axes.x >= axes.z ? 0 : axes.y >= axes.z ? 1 : 2;
    float primary = axis == 0 ? l.x : (axis == 1 ? l.y : l.z);
    int face = spot ? 0 : 2 * axis + (primary > 0.0 ? 1 : 0);
    float sum = local_face(slot, face, world, bias, plane, normal, texel);
    if (sum < 0.0) return 1.0;
    float weights = 1.0;
    int size = local_shadows[slot].tiles[face].z;
    if (!spot && size > 4)
    {
        // Match the padded overlap of adjacent cube faces in the shadow pass.
        float edge = abs(primary) * (1.0 - 4.0 / float(size));
        for (int i = 0; i < 3; ++i)
        {
            float side = i == 0 ? l.x : (i == 1 ? l.y : l.z);
            if (i == axis || abs(side) <= edge) continue;
            int adjacent = 2 * i + (side > 0.0 ? 1 : 0);
            float neighbour = local_face(slot, adjacent, world, bias, plane, normal, texel);
            if (neighbour < 0.0) continue;
            float weight = smoothstep(edge, abs(primary), abs(side));
            sum += neighbour * weight;
            weights += weight;
        }
    }
    return lerp(1.0, sum / weights, saturate(2.0 * params.z - 1.0));
}
