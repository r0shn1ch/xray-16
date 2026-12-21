// Level and object geometry share the Vulkan G-buffer vertex layout.
[[vk::push_constant]] cbuffer Camera {
    float4x4 mvp;
#if defined(VK_BINDLESS_LEVEL) && defined(VK_TREE_WAVE)
    float4 object_rotation;
    float2 wind_direction;
#elif !defined(VK_BINDLESS_LEVEL)
    float4 material_padding[4]; // bytes 64..127 belong to fragment material data
    float4 base_matrix_u;
    float4 base_matrix_v;
    float4 detail_matrix_u;
    float4 detail_matrix_v;
    float4 environment_matrix_u;
    float4 environment_matrix_v;
    float4 environment_matrix_z;
    float4 object_rotation; // bytes 240..255 never alias material data
#endif
};

struct Vertex
{
#if defined(VK_BINDLESS_LEVEL)
    uint material_index : SV_InstanceID;
#endif
#if defined(VK_INSTANCED_DETAIL)
    [[vk::location(9)]] float4 instance_position_scale : TEXCOORD9;
    [[vk::location(10)]] float2 instance_rotation : TEXCOORD10;
#endif
    [[vk::location(0)]] float3 position : POSITION;
    [[vk::location(1)]] float3 normal : NORMAL;
    [[vk::location(2)]] float2 uv : TEXCOORD0;
    [[vk::location(7)]] float3 tangent : TANGENT;
    [[vk::location(8)]] float3 bitangent : BINORMAL;
#if defined(VK_TREE_WAVE) && defined(LEVEL_GEOMETRY)
    [[vk::location(11)]] float2 tree_wind : TEXCOORD11;
#endif
#if defined(LEVEL_GEOMETRY)
    [[vk::location(5)]] float2 lightmap_uv : TEXCOORD1;
    [[vk::location(6)]] float4 baked : COLOR0;
#endif
};

struct Fragment
{
    float4 position : SV_Position;
    [[vk::location(0)]] float3 normal : TEXCOORD0;
    [[vk::location(1)]] float2 uv : TEXCOORD1;
    [[vk::location(4)]] float3 world_position : TEXCOORD4;
    [[vk::location(5)]] float hemi : TEXCOORD5;
    [[vk::location(6)]] float3 tangent : TEXCOORD6;
    [[vk::location(7)]] float3 bitangent : TEXCOORD7;
#if defined(VK_BINDLESS_LEVEL)
    [[vk::location(8)]] nointerpolation uint material_index : TEXCOORD8;
#endif
#if defined(LEVEL_GEOMETRY)
    [[vk::location(2)]] float2 lightmap_uv : TEXCOORD2;
    [[vk::location(3)]] float4 baked : COLOR0;
#endif
};

#if !defined(VK_BINDLESS_LEVEL)
float3 rotate_object(float3 value)
{
    return value + 2.0 * cross(object_rotation.xyz,
        cross(object_rotation.xyz, value) + object_rotation.w * value);
}
#endif

float3 finite_normal(float3 value, float3 fallback)
{
    float length_squared = dot(value, value);
    return length_squared > 1e-12 && length_squared < 1e20 ? value * rsqrt(length_squared) : fallback;
}

Fragment main(Vertex vertex)
{
    Fragment fragment;
#if defined(VK_BINDLESS_LEVEL)
    fragment.material_index = vertex.material_index;
#endif
#if defined(VK_INSTANCED_DETAIL)
    float c = vertex.instance_rotation.x, s = vertex.instance_rotation.y;
    float3 p = vertex.position * vertex.instance_position_scale.w;
    vertex.position = float3(c * p.x + s * p.z, p.y, -s * p.x + c * p.z) + vertex.instance_position_scale.xyz;
    float3 n = vertex.normal, t = vertex.tangent, b = vertex.bitangent;
    vertex.normal = float3(c * n.x + s * n.z, n.y, -s * n.x + c * n.z);
    vertex.tangent = float3(c * t.x + s * t.z, t.y, -s * t.x + c * t.z);
    vertex.bitangent = float3(c * b.x + s * b.z, b.y, -s * b.x + c * b.z);
#endif
    // VK_TREE_STATIC is the D_TREE Object LOD (tree_s) route. Unlike an
    // animated tree, the decoded geometry is already in world space; leave
    // the position, normal and UV untouched for every sliding window.
#if defined(VK_TREE_STATIC) && !defined(LEVEL_GEOMETRY) && !defined(OBJECT_GEOMETRY)
#error VK_TREE_STATIC requires decoded level or object geometry
#endif
#if defined(VK_TREE_WAVE) && defined(LEVEL_GEOMETRY)
    float phase = frac(object_rotation.w + dot(vertex.position, object_rotation.xyz));
    float cyclic = 2.8284271 * phase - 1.4142136;
    float bend = (vertex.position.y - vertex.tree_wind.y) * (cyclic * cyclic - 1.0) * vertex.tree_wind.x;
#if defined(VK_BINDLESS_LEVEL)
    vertex.position.xz += wind_direction * bend;
#else
    vertex.position.xz += float2(base_matrix_u.z, base_matrix_v.z) * bend;
#endif
#endif
    fragment.position = mul(mvp, float4(vertex.position, 1.0));
    // X-Ray's projection is Y-up; a positive-height Vulkan viewport is Y-down.
    fragment.position.y = -fragment.position.y;
#if defined(LEVEL_GEOMETRY)
    fragment.normal = finite_normal(vertex.normal, float3(0.0, 1.0, 0.0));
    fragment.tangent = vertex.tangent;fragment.bitangent=vertex.bitangent;
#else
    fragment.normal = finite_normal(rotate_object(vertex.normal), float3(0.0, 1.0, 0.0));
    fragment.tangent=rotate_object(vertex.tangent);fragment.bitangent=rotate_object(vertex.bitangent);
#endif
    fragment.hemi = saturate(0.5 + 0.5 * fragment.normal.y);
#if defined(LEVEL_GEOMETRY) && (defined(VK_TREE_STATIC) || defined(VK_TREE_WAVE) || defined(VK_TREE))
    fragment.hemi = vertex.baked.a;
#endif
#if !defined(LEVEL_GEOMETRY)
    if (base_matrix_u.z >= 0.0)
    {
        float3 world_normal = normalize(fragment.normal);
        float3 packed = float3(base_matrix_u.z, base_matrix_v.z, detail_matrix_u.z);
        float3 positive = floor(packed) / 1023.0;
        float3 negative = frac(packed) * (1024.0 / 1023.0);
        fragment.hemi = saturate(dot(lerp(positive, negative,
            float3(world_normal.x < 0.0, world_normal.y < 0.0, world_normal.z < 0.0)),
            abs(world_normal)));
    }
#endif
    fragment.uv = vertex.uv;
    fragment.world_position = vertex.position;
#if !defined(LEVEL_GEOMETRY)
    fragment.world_position = rotate_object(vertex.position);
#endif
#if defined(LEVEL_GEOMETRY)
    fragment.lightmap_uv = vertex.lightmap_uv;
    fragment.baked = vertex.baked;
#endif
    return fragment;
}
