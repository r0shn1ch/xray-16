#pragma once

#include <cstdint>

namespace xray::render::vulkan
{
enum class SurfaceState { Lost, NeedReset, Normal };
// Keep Android app events and drawable availability separate: the surface can
// reappear a few events after foreground notification, including at zero size.
class VulkanSurfaceLifecycle
{
public:
    void reset() { m_suspended = false; m_pending = false; m_replace_surface = false; m_extent = {}; }
    bool change_activity(bool active)
    {
        if (m_suspended == !active) return false;
        m_suspended = !active;
        if (active) { m_pending = true; m_replace_surface = true; }
        return true;
    }
    void request_reset() { m_pending = true; }
    void finish_reset(uint32_t width, uint32_t height)
    {
        if (!width || !height) return;
        m_extent = {width, height};
        m_pending = m_replace_surface = false;
    }
    SurfaceState state(int width, int height, bool device_lost, bool renderer_reset) const
    {
        if (device_lost || m_suspended || width <= 0 || height <= 0) return SurfaceState::Lost;
        if (m_pending || renderer_reset || m_extent.width != static_cast<uint32_t>(width) ||
            m_extent.height != static_cast<uint32_t>(height)) return SurfaceState::NeedReset;
        return SurfaceState::Normal;
    }
    bool replace_surface() const { return m_replace_surface; }

private:
    struct Extent { uint32_t width{}, height{}; } m_extent;
    bool m_suspended{};
    bool m_pending{};
    bool m_replace_surface{};
};
}
