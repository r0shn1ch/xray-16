// Same binding and stride as DrawEntry, with a separate interpretation
// only for rows after the draw table. See VisibilityTerrainRow.
const uint terrainTag = 0x54455252u;
struct TerrainRow
{
    uint tag, flags, variant, reserved;
    uint slots[41];
};
layout(std430, binding = 1) readonly buffer TerrainRows { TerrainRow terrainRows[]; };

vec4 terrainSample(uint row, uint slot, vec2 uv, vec2 dx, vec2 dy)
{
    uint index = terrainRows[row].slots[slot];
    if (index >= parameters.materialCount) return vec4(0.0);
    return textureGrad(baseColorTextures[nonuniformEXT(index)], uv, dx, dy);
}

vec4 terrainWeights(uint row, vec2 uv, vec2 dx, vec2 dy)
{
    vec4 mask = terrainSample(row, 2u, uv, dx, dy);
    return mask / max(dot(mask, vec4(1.0)), 1e-6);
}

float terrainHeight(uint row, uint flags, vec4 weights, vec2 uv, vec2 dx, vec2 dy, bool normalizeHeight)
{
    float height = 0.0, total = 0.0;
    for (uint i = 0u; i < 4u; ++i)
        if ((flags & (1u << (20u + i))) != 0u)
        {
            height += weights[i] * terrainSample(row, 37u + i, uv, dx, dy).r;
            total += weights[i];
        }
    return normalizeHeight ? (total > 1e-5 ? height / total : 0.5) : height;
}

vec2 terrainParallax(DrawEntry entry, uint flags, vec4 weights, vec2 uv, vec2 dx, vec2 dy,
    vec3 position, vec3 geometric, vec3 inputTangent, vec3 inputBitangent)
{
    uint row = entry.detailSlot;
    vec3 tangent = finiteDirection(inputTangent - geometric * dot(geometric, inputTangent), vec3(1,0,0));
    vec3 bitangent = finiteDirection(inputBitangent - geometric * dot(geometric, inputBitangent) -
        tangent * dot(tangent, inputBitangent), vec3(0,0,1));
    vec3 delta = parameters.eyeAndSteep.xyz - position;
    vec3 view = finiteDirection(delta, geometric);
    vec3 local = vec3(dot(view, tangent), dot(view, bitangent), dot(view, geometric));
    float scale = max(entry.bumpHeight, 0.0) * (1.0 - smoothstep(32.0, 96.0, length(delta)));
    if ((uint(parameters.eyeAndSteep.w) & 1u) == 0u)
        return uv + finiteDirection(local, vec3(0,0,1)).xy *
            (terrainHeight(row, flags, weights, uv, dx, dy, false) - 0.5) * scale;
    if (scale <= 1e-5) return uv;
    int count = int(mix(16.0, 8.0, clamp(abs(local.z), 0.0, 1.0)));
    float layer = 1.0 / float(count);
    vec2 stepUv = local.xy / max(abs(local.z), 0.15) * scale * layer;
    vec2 current = uv;
    float depth = 0.0;
    float sampled = 1.0 - terrainHeight(row, flags, weights, current, dx, dy, true);
    for (int step = 0; step < count && depth < sampled; ++step)
    {
        current -= stepUv;
        depth += layer;
        sampled = 1.0 - terrainHeight(row, flags, weights, current, dx, dy, true);
    }
    if (depth <= 0.0) return uv;
    vec2 previous = current + stepUv;
    float before = 1.0 - terrainHeight(row, flags, weights, previous, dx, dy, true) - (depth - layer);
    float after = sampled - depth;
    return mix(current, previous, clamp(after / max(after - before, 1e-5), 0.0, 1.0));
}

void terrainLayers(DrawEntry entry, uint flags, vec4 weights, vec2 uv, vec2 dx, vec2 dy,
    inout vec3 color, inout vec3 mapped, inout float gloss, inout float height,
    out bool hasPbr, out vec3 pbr)
{
    vec3 details = vec3(0), normal = vec3(0);
    pbr = vec3(0);
    hasPbr = false;
    uint row = entry.detailSlot;
    for (uint i = 0u; i < 4u; ++i)
    {
        float weight = weights[i];
        if (weight <= 0.0) continue;
        uint maps = flags >> i;
        details += weight * terrainSample(row, 3u + i, uv, dx, dy).rgb;
        if ((maps & 1u) != 0u)
        {
            vec4 bump = terrainSample(row, 11u + i, uv, dx, dy);
            vec4 aux = terrainSample(row, 16u + i, uv, dx, dy);
            normal += weight * finiteTangentNormal(bump.wzy + aux.xyz - 1.0);
            gloss += weight * bump.x * bump.x;
            height += weight * aux.z * entry.bumpHeight;
        }
        vec3 layer = vec3(0,1,1);
        if ((maps & 16u) != 0u) layer = terrainSample(row, 20u + i, uv, dx, dy).rgb;
        if ((maps & 256u) != 0u) layer.r = terrainSample(row, 24u + i, uv, dx, dy).r;
        if ((maps & 4096u) != 0u) layer.g = terrainSample(row, 28u + i, uv, dx, dy).r;
        if ((maps & 65536u) != 0u) layer.b = terrainSample(row, 32u + i, uv, dx, dy).r;
        pbr += weight * layer;
        hasPbr = hasPbr || (weight > 1e-5 && (maps & 0x11110u) != 0u);
    }
    color *= 2.0 * details;
    if ((flags & 15u) != 0u)
        mapped = finiteTangentNormal(mapped + normal - vec3(0,0,1));
}
