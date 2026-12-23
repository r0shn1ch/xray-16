#pragma once

#include <cstdint>

namespace xray::render::vulkan
{
// Throttle repeated capacity diagnostics while immediately reporting new bits.
class GpuParticleDiagnostics
{
public:
    bool should_report(uint32_t flags, uint32_t now_ms)
    {
        if (!flags) return false;
        if (!m_reported || (flags & ~m_last_flags) || uint32_t(now_ms - m_last_ms) >= 5000u)
        {
            m_reported = true;
            m_last_flags = flags;
            m_last_ms = now_ms;
            return true;
        }
        return false;
    }
    void reset() { m_reported = false; m_last_flags = m_last_ms = 0; }
private:
    bool m_reported{};
    uint32_t m_last_flags{}, m_last_ms{};
};
}
