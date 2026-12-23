#pragma once

namespace xray::render::vulkan
{
// Validates the engine's optional world phase and its menu/UI callback order
// without tying frame recording to an OpenGL context or GPU command state.
class VulkanFramePhaseState
{
public:
    bool begin()
    {
        if (m_active) return false;
        m_active = true;
        m_calculated = false;
        m_rendered = false;
        m_menu_rendered = false;
        return true;
    }

    bool calculate()
    {
        if (!m_active || m_calculated || m_rendered || m_menu_rendered) return false;
        m_calculated = true;
        return true;
    }

    bool render()
    {
        if (!m_active || !m_calculated || m_rendered) return false;
        m_rendered = true;
        return true;
    }

    bool render_menu()
    {
        if (!m_active || m_menu_rendered || (m_calculated && !m_rendered)) return false;
        m_menu_rendered = true;
        return true;
    }

    bool can_end() const
    {
        return m_active && (!m_calculated || m_rendered);
    }

    bool end()
    {
        if (!can_end()) return false;
        reset();
        return true;
    }

    void reset()
    {
        m_active = false;
        m_calculated = false;
        m_rendered = false;
        m_menu_rendered = false;
    }

    bool active() const { return m_active; }
    bool world_calculated() const { return m_calculated; }
    bool world_rendered() const { return m_rendered; }

private:
    bool m_active{};
    bool m_calculated{};
    bool m_rendered{};
    bool m_menu_rendered{};
};
}
