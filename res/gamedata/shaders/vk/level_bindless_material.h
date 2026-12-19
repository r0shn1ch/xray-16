// Each material texture reference stores separate image and sampler indices.
// The same image can keep distinct repeating and clamped sampler states.
[[vk::binding(0, 2)]] Texture2D<float4> bindless_textures[];
[[vk::binding(1, 2)]] SamplerState bindless_samplers[];

struct LevelBindlessMaterial
{
    float4 surface_modes;
    float4 surface_factors;
    float4 alpha_threshold_and_scale;
    float4 base_matrix_u;
    float4 base_matrix_v;
    float4 detail_matrix_u;
    float4 detail_matrix_v;
    uint4 base_lightmap_detail_parallax;
    uint4 bump_aux_detail_bump_aux;
    uint4 normal_pbr_metallic_roughness;
    uint4 ao;
};

[[vk::binding(0, 1)]] StructuredBuffer<LevelBindlessMaterial> bindless_materials;
static LevelBindlessMaterial bindless_material;

struct LevelBindlessCamera
{
    [[vk::offset(112)]] float4 position;
};
[[vk::push_constant]] LevelBindlessCamera bindless_camera;
#define matrix_alignment bindless_camera.position

#define surface_modes bindless_material.surface_modes
#define surface_factors bindless_material.surface_factors
#define terrain_alpha_threshold bindless_material.alpha_threshold_and_scale.x
#define terrain_scale bindless_material.alpha_threshold_and_scale.y
#define base_matrix_u bindless_material.base_matrix_u
#define base_matrix_v bindless_material.base_matrix_v
#define detail_matrix_u bindless_material.detail_matrix_u
#define detail_matrix_v bindless_material.detail_matrix_v

float4 sample_level_texture(uint slot, float2 uv)
{
    return bindless_textures[NonUniformResourceIndex(slot & 0xffffu)].Sample(
        bindless_samplers[NonUniformResourceIndex(slot >> 16)], uv);
}

#define SAMPLE_LEVEL_TEXTURE(role, texture, state, uv) sample_level_texture(bindless_material.role, uv)
