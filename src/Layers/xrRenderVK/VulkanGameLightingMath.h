#pragma once

#include "xrCommon/xr_vector.h"
#include <array>
#include <cstdint>
#include "xrCommon/xr_string.h"

namespace xray::render::vulkan
{
enum class VulkanLightType : uint32_t
{
    Direct,
    Point,
    Spot,
    OmniPart,
    Reflected
};

struct VulkanLightSnapshot
{
    VulkanLightType type{ VulkanLightType::Point };
    bool active{};
    bool shadow{};
    bool volumetric{};
    bool indirect{};
    float volumetric_quality{ 1.f };
    float volumetric_intensity{ 1.f };
    float volumetric_distance{ 1.f };
    std::array<float, 3> position{};
    std::array<float, 3> direction{ 0.f, -1.f, 0.f };
    std::array<float, 3> color{ 1.f, 1.f, 1.f };
    float range{ 1.f };
    float cone{ 0.785398163f };
    std::array<float, 3> right{ 1, 0, 0 };
    xr_string texture;
    uint64_t id{};
    float visibility{ 1.f };
    bool hemi_only{};
    std::array<float, 4> attenuation{ 1.f, 0.f, 0.f, 0.f }; // constant, linear, quadratic, falloff
};

std::array<float, 3> spot_shadow_up(const std::array<float, 3>& direction, const std::array<float, 3>& right);

struct LightScreenBounds
{
    uint32_t left{}, top{}, right{}, bottom{};
};

class LightScreenProjection
{
public:
    explicit LightScreenProjection(const float (&column_major_matrix)[16]);
    LightScreenBounds bounds(const std::array<float, 3>& center, float radius, uint32_t width, uint32_t height) const;

private:
    std::array<std::array<double, 4>, 4> m_rows{};
    std::array<double, 6> m_clip_normal_lengths{};
    std::array<double, 3> m_axis_length_squared{};
    std::array<double, 2> m_axis_dot_w{};
    bool m_valid{ true };
};

struct VulkanObjectLighting
{
    float luminocity{};
    float hemi_luminocity{};
    // IRender_ObjectSpecific / CROS_impl order: +X, +Y, +Z, -X, -Y, -Z.
    std::array<float, 6> hemi_cube{};
};

// Vertex shaders consume the positive faces as xyz, followed by negative xyz.
constexpr std::array<unsigned, 6> VULKAN_SHADER_HEMI_FACE_ORDER{ 0, 1, 2, 3, 4, 5 };

enum VulkanObjectLightingMode : uint32_t
{
    VulkanTraceLights = 1u << 0,
    VulkanTraceSun = 1u << 1,
    VulkanTraceHemi = 1u << 2,
    VulkanTraceAll = VulkanTraceLights | VulkanTraceSun | VulkanTraceHemi
};

VulkanObjectLighting evaluate_object_lighting(const std::array<float, 3>& position, const float* ambient, const float* hemi, const float* sun, uint32_t mode,
    const xr_vector<VulkanLightSnapshot>& lights, const std::array<float, 6>* sky_faces = nullptr, float light_scale = .2f, float light_flow = .1f);
} // namespace xray::render::vulkan
