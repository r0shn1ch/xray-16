#pragma once

namespace xray::render::vulkan
{
// Engine device creation calls SetupStates and OnDeviceCreate before loading
// a level. Keep that order explicit so font and UI shader objects can be
// created from device resources without depending on level lifetime.
class VulkanDeviceResourceState
{
public:
    bool device_created()
    {
        if (m_stage != Stage::Empty) return false;
        m_stage = Stage::Device;
        return true;
    }

    bool setup_states()
    {
        if (m_stage == Stage::States || m_stage == Stage::Resources) return true;
        if (m_stage != Stage::Device) return false;
        m_stage = Stage::States;
        return true;
    }

    bool device_resources_created()
    {
        if (m_stage == Stage::Resources) return true;
        if (m_stage != Stage::States) return false;
        m_stage = Stage::Resources;
        return true;
    }

    bool device_resources_destroyed()
    {
        if (m_stage == Stage::States) return true;
        if (m_stage != Stage::Resources) return false;
        m_stage = Stage::States;
        return true;
    }

    bool device_destroyed()
    {
        if (m_stage == Stage::Empty) return true;
        if (m_stage == Stage::Resources) return false;
        m_stage = Stage::Empty;
        return true;
    }

    bool can_create_factory_objects() const { return m_stage == Stage::Resources; }
    bool can_load_level() const { return m_stage == Stage::Resources; }

private:
    enum class Stage
    {
        Empty,
        Device,
        States,
        Resources
    };

    Stage m_stage{Stage::Empty};
};
}
