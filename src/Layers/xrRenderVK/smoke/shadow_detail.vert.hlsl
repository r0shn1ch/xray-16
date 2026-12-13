#include "../../../../res/gamedata/shaders/vk/detail_wind.hlsli"

[[vk::push_constant]] cbuffer DetailShadow {
    float4x4 mvp;
    float4 material;
    float4 base_u;
    float4 base_v;
    float4 directions;
};
struct Vertex {
    [[vk::location(0)]] float3 position : POSITION;
    [[vk::location(2)]] float2 uv : TEXCOORD0;
    [[vk::location(5)]] float2 wind : TEXCOORD1;
    [[vk::location(9)]] float4 position_scale : TEXCOORD9;
    [[vk::location(10)]] float2 rotation : TEXCOORD10;
    [[vk::location(12)]] float2 interaction : TEXCOORD12;
    [[vk::location(13)]] float coverage : TEXCOORD13;
};
struct Fragment {
    float4 position : SV_Position;
    [[vk::location(0)]] float2 uv : TEXCOORD0;
    [[vk::location(1)]] nointerpolation float coverage : TEXCOORD1;
};
Fragment main(Vertex input) {
    float3 p = detail_world_position(input.position, input.position_scale,
        input.rotation, input.wind.x, directions, base_u.z);
    p.xz += input.interaction * max(p.y - input.position_scale.y, 0.0) * saturate(input.wind.x);
    Fragment output;
    output.position = mul(mvp, float4(p, 1.0));
    output.uv = input.uv;
    output.coverage = input.coverage;
    return output;
}
