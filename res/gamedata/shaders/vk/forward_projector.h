#if defined(VK_BINDLESS_LEVEL)
[[vk::combinedImageSampler]][[vk::binding(10, 3)]] Texture2DArray<float4> spot_images;
[[vk::combinedImageSampler]][[vk::binding(10, 3)]] SamplerState spot_sampler;
#else
#define spot_sampler diffuse_sampler
#if defined(VK_SKINNED)
[[vk::binding(9, 3)]] Texture2DArray<float4> spot_images : register(t27);
#else
[[vk::binding(9, 2)]] Texture2DArray<float4> spot_images : register(t27);
#endif
#endif

float spot_projection(float3 delta, float3 axis, float4 projector, ForwardReceiver receiver)
{
    if (projector.w == 0.0) return 1.0;
    float z = dot(delta, axis);
    if (z <= 0.0) return 0.0;
    float3 right = projector.xyz;
    float3 down = cross(right, axis);
    float2 xy = float2(dot(delta, right), dot(delta, down)) / z;
    if (any(abs(xy) > 1.0)) return 0.0;
    // The light list diverges per pixel. Differentiate the perspective divide
    // using the world-space derivatives captured before the alpha test.
    float3 du = (right - axis * xy.x) * (0.5 / z);
    float3 dv = (down - axis * xy.y) * (0.5 / z);
    float2 dx = float2(dot(receiver.world_dx, du), dot(receiver.world_dx, dv));
    float2 dy = float2(dot(receiver.world_dy, du), dot(receiver.world_dy, dv));
    return spot_images.SampleGrad(spot_sampler, float3(xy * 0.5 + 0.5, projector.w - 1.0), dx, dy).r;
}

// Forward+ specializes opaque materials when no shadows, AO or indirect
// lighting are active. Projector textures still modulate unshadowed spots.
#if defined(VK_FORWARD_OPAQUE)
[[vk::constant_id(0)]]
#endif
const bool use_receiver_effects = true;
#if defined(VK_FORWARD_OPAQUE)
[[vk::constant_id(1)]]
#endif
const bool use_local_shadows = true;

float forward_light_visibility(LocalLight light, float3 world, float3 delta, float3 l, float3 n,
    ForwardReceiver receiver, uint index, uint group_index)
{
    float attenuation = 1.0;
    float4 source = light.color_type;
    if (source.w >= 0.5)
    {
        float4 cone = light.direction_cone;
        float3 axis = normalize(cone.xyz);
        float alignment = dot(-l, axis);
        if (alignment <= cone.w) return 0.0;
        attenuation *= smoothstep(cone.w, min(1.0, cone.w + 0.05), alignment);
        if (forward_flags.y & XRAY_VK_FORWARD_PROJECTION)
        {
            float4 projector;
            if (group_index == 0u) projector = spot_projectors[index];
            else projector = extra_blocks[group_index - 1u].projectors[index];
            attenuation *= spot_projection(-delta, axis, projector, receiver);
            if (attenuation <= 0.0) return 0.0;
        }
    }
    if (use_receiver_effects && use_local_shadows && (source.w < 0.0 || source.w > 1.0))
        attenuation *= local_visibility(source.w, world, l, receiver.plane, n);
    return attenuation;
}
