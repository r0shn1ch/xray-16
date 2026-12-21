#pragma once

namespace xray::render::vulkan
{
// Vulkan has one device and one frame-recording context. Engine helper-context
// scopes therefore resolve to that same primary context; no GL context is
// created or switched.
class VulkanRenderContextState
{
public:
    static constexpr int NO_CONTEXT = -1;
    static constexpr int PRIMARY_CONTEXT = 0;
    static constexpr int HELPER_CONTEXT = 1;

    void device_created() noexcept { m_current = PRIMARY_CONTEXT; }
    void device_destroyed() noexcept { m_current = NO_CONTEXT; }

    bool make_current(int context) noexcept
    {
        switch (context)
        {
        case NO_CONTEXT:
            m_current = NO_CONTEXT;
            return true;
        case PRIMARY_CONTEXT:
        case HELPER_CONTEXT:
            m_current = PRIMARY_CONTEXT;
            return true;
        default:
            return false;
        }
    }

    int current() const noexcept { return m_current; }

private:
    int m_current{NO_CONTEXT};
};
}
