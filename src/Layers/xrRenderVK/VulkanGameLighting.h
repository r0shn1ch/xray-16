#pragma once

#include "xrEngine/IRenderable.h"
#include "xrEngine/Render.h"
#include "VulkanGameLightingMath.h"
#include "ObjectVisibility.h"
#include "xrCommon/xr_vector.h"

#include <array>
#include "xrCommon/xr_string.h"

namespace xray::render::vulkan
{
class VulkanHemiLightGrid;
class VulkanGameDevice;

class VulkanLight final : public IRender_Light
{
public:
    VulkanLight();
    void set_type(LT type) override;

    void set_active(bool active) override
    {
        m_state.active = active;
    }

    bool get_active() override
    {
        return m_state.active;
    }

    void set_shadow(bool value) override
    {
        m_state.shadow = value;
    }

    void set_volumetric(bool value) override
    {
        m_state.volumetric = value;
    }

    void set_volumetric_quality(float value) override;
    void set_volumetric_intensity(float value) override;
    void set_volumetric_distance(float value) override;

    void set_indirect(bool value) override
    {
        m_state.indirect = value;
    }

    void set_position(const Fvector& value) override;
    void set_rotation(const Fvector& direction, const Fvector& right) override;
    void set_cone(float angle) override;
    void set_range(float range) override;

    void set_virtual_size(float size) override
    {
        m_virtual_size = size;
    }

    void set_texture(pcstr name) override
    {
        m_state.texture = name ? name : "";
    }

    void set_color(const Fcolor& color) override;
    void set_color(float r, float g, float b) override;

    void set_hud_mode(bool value) override
    {
        m_hud_mode = value;
    }

    bool get_hud_mode() override
    {
        return m_hud_mode;
    }

    const VulkanLightSnapshot& snapshot() const
    {
        return m_state;
    }

private:
    VulkanLightSnapshot m_state;
    std::array<float, 3> m_right{ 1.f, 0.f, 0.f };
    float m_virtual_size{ 0.05f };
    bool m_hud_mode{};
};

class VulkanGlow final : public IRender_Glow
{
public:
    void set_active(bool active) override
    {
        m_active = active;
    }

    bool get_active() override
    {
        return m_active;
    }

    void set_position(const Fvector& value) override;
    void set_direction(const Fvector& value) override;

    void set_radius(float radius) override
    {
        m_radius = radius;
    }

    void set_texture(pcstr name) override
    {
        m_texture = name ? name : "";
    }

    void set_color(const Fcolor& color) override;
    void set_color(float r, float g, float b) override;

    bool active() const
    {
        return m_active;
    }

    const std::array<float, 3>& direction() const
    {
        return m_direction;
    }

    const std::array<float, 3>& position() const
    {
        return m_position;
    }

    const std::array<float, 4>& color() const
    {
        return m_color;
    }

    const xr_string& texture() const
    {
        return m_texture;
    }

    float radius() const
    {
        return m_radius;
    }

private:
    std::array<float, 3> m_position{};
    std::array<float, 3> m_direction{ 0.f, -1.f, 0.f };
    std::array<float, 4> m_color{ 1.f, 1.f, 1.f, 1.f };
    xr_string m_texture;
    float m_radius{ 1.f };
    bool m_active{};
};

class VulkanObjectSpecific final : public IRender_ObjectSpecific
{
public:
    explicit VulkanObjectSpecific(IRenderable* parent) : m_parent(parent) {}

    void force_mode(u32 mode) override
    {
        if (m_mode != (mode & TRACE_ALL))
            m_next_update = 0;
        m_mode = mode & TRACE_ALL;
    }

    float get_luminocity() override
    {
        return m_luminocity;
    }

    float get_luminocity_hemi() override
    {
        return m_hemi_luminocity;
    }

    float* get_luminocity_hemi_cube() override
    {
        return m_hemi_cube.data();
    }

    void update(const float* ambient, const float* hemi, const float* sun, const VulkanHemiLightGrid& lights, const VulkanHemiLightGrid* baked = nullptr,
        unsigned* ray_budget = nullptr, const VulkanGameDevice* game_device = nullptr, uint64_t static_revision = 0, unsigned* reused_rays = nullptr);

private:
    ObjectVisibility m_visibility;
    bool m_lighting_initialized{};
    uint32_t m_next_update{}, m_last_update{};
    std::array<float, 3> m_last_position{};
    IRenderable* m_parent{};
    u32 m_mode{ TRACE_ALL };
    float m_luminocity{};
    float m_hemi_luminocity{};
    std::array<float, 6> m_hemi_cube{};
    xr_vector<VulkanLightSnapshot> m_lighting_sources;
};
} // namespace xray::render::vulkan
