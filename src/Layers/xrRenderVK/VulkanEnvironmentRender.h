#pragma once

#include "Include/xrRender/EnvironmentRender.h"
#include "Include/xrRender/particles_systems_library_interface.hpp"
#include "ParticleCatalog.h"
#include "DeferredPass.h"
#include "WeatherTextures.h"
#include "VulkanEnvDescriptorRender.h"
#include "Layers/xrRender/ParticleGroupDef.h"
#include "xrCommon/xr_vector.h"
#include "xrCommon/xr_smart_pointers.h"
#include <memory>

namespace xray::render::vulkan
{
class VulkanGameDevice;

class VulkanEnvironmentRender final : public IEnvironmentRender
{
public:
    explicit VulkanEnvironmentRender(VulkanGameDevice& device) : m_device(device) {}

    ~VulkanEnvironmentRender() override
    {
        Clear();
    }

    void Copy(IEnvironmentRender& source) override;
    void RenderSky(CEnvironment& env) override;
    void RenderClouds(CEnvironment& env) override;
    void OnDeviceCreate() override;
    void OnDeviceDestroy() override;
    void Clear() override;
    void lerp(CEnvDescriptorMixer& current, IEnvDescriptorRender* a, IEnvDescriptorRender* b) override;

    particles_systems::library_interface const& particles_systems_library() override
    {
        return m_particles;
    }

public:
    // The game-facing library can also be exercised with a decoded catalog
    // without creating a Vulkan device or mounting a game archive.
    class Library final : public particles_systems::library_interface
    {
    public:
        ~Library();
        particles_systems::PS::CPGDef const* const* particles_group_begin() const override;
        particles_systems::PS::CPGDef const* const* particles_group_end() const override;
        void particles_group_next(particles_systems::PS::CPGDef const* const*&) const override;
        shared_str const& particles_group_id(particles_systems::PS::CPGDef const&) const override;
        void particles_group_ids(xr_vector<shared_str>& ids) const override;
        void load();
        void assign(ParticleCatalog catalog);
        void clear();

    private:
        ParticleCatalog m_catalog;
        xr_vector<shared_str> m_ids;
        xr_vector<xr_unique_ptr<particles_systems::PS::CPGDef>> m_definitions;
        xr_vector<particles_systems::PS::CPGDef const*> m_pointers;
    };

private:
    Library m_particles;
    VulkanGameDevice& m_device;
    bool prepare_weather(const std::array<VkImageView, 6>& views);
    void release_weather();
    WeatherTextures m_requested{};
    WeatherTextures m_weather{};
    VkDescriptorSet m_weather_set{};
    WeatherLighting m_lighting{};
    bool m_weather_error_reported{};
};
} // namespace xray::render::vulkan
