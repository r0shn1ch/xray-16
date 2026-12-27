#pragma once

#include "WaterWaveField.h"
#include "WaterWaveUpload.h"
#include "xrCommon/xr_vector.h"
#include <atomic>
#include <mutex>

namespace xray::render::vulkan
{
class WaterWaves
{
    struct Contact
    {
        float x, y, z, power;
    };

    struct Plane
    {
        float elevation;
        WaterWaveField field;
        double age;
    };

    std::mutex m_guard;
    std::atomic<bool> m_enabled{ false };
    xr_vector<Contact> m_pending, m_incoming;
    xr_vector<Plane> m_planes;

public:
    bool enabled() const
    {
        return m_enabled.load(std::memory_order_relaxed);
    }

    void reset()
    {
        m_enabled = false;
        std::lock_guard<std::mutex> lock(m_guard);
        m_pending.clear();
        m_incoming.clear();
        m_planes.clear();
    }

    void contact(float x, float y, float z, float power)
    {
        if (!std::isfinite(y) || !std::isfinite(power) || power <= 0.f)
            return;
        std::lock_guard<std::mutex> lock(m_guard);
        if (enabled())
            m_pending.push_back({ x, y, z, power });
    }

    const WaterWaveField* field(float elevation) const
    {
        for (const auto& plane : m_planes)
            if (std::abs(plane.elevation - elevation) < 0.01f)
                return &plane.field;
        return nullptr;
    }

    void pack(WaterWaveUpload& out, float eye_y) const
    {
        out.count = 0;
        const Plane* nearest[2]{};
        for (const auto& plane : m_planes)
        {
            const Plane* candidate = &plane;
            for (auto& slot : nearest)
            {
                if (!slot || std::abs(candidate->elevation - eye_y) < std::abs(slot->elevation - eye_y))
                    std::swap(candidate, slot);
                if (!candidate)
                    break;
            }
        }
        for (const Plane* plane : nearest)
        {
            if (!plane)
                break;
            auto& dst = out.layers[out.count++];
            const auto& field = plane->field;
            constexpr float dx = WaterWaveField::SPACING;
            constexpr int side = WaterWaveField::SIDE;
            constexpr int width = WaterWaveUpload::WIDTH;
            // Keep the decimation lattice fixed when the window scrolls by one cell.
            const int ix = 4 + (int(field.origin_x() / dx) & 1);
            const int iz = 4 + (int(field.origin_z() / dx) & 1);
            dst.origin_x = field.origin_x() + (ix + 0.5f) * dx;
            dst.origin_z = field.origin_z() + (iz + 0.5f) * dx;
            dst.elevation = plane->elevation;
            dst.inverse_spacing = 0.5f / dx;
            const auto& cells = field.cells();
            const auto encode = [](float delta)
            {
                return uint32_t(int(std::round(std::clamp(delta * (127.f / WaterWaveField::SPACING), -127.f, 127.f)))) & 255u;
            };
            for (int j = 0; j < width; ++j)
                for (int i = 0; i < width; i += 2)
                {
                    uint32_t pair = 0;
                    for (int k = 0; k < 2; ++k)
                    {
                        const int p = (iz + j * 2) * side + ix + (i + k) * 2;
                        if (!field.wet(p))
                            continue;
                        const auto sx = encode(cells[p - 1].height - cells[p + 1].height);
                        const auto sz = encode(cells[p - side].height - cells[p + side].height);
                        pair |= (sx | (sz << 8)) << (16 * k);
                    }
                    dst.slopes[(j * width + i) / 2] = pair;
                }
        }
    }

    void update(bool water, float x, float z, double dt, bool paused, const WaterSurfaceMask* surface = nullptr)
    {
        if (!water)
        {
            if (enabled())
                reset();
            return;
        }
        m_enabled = true;
        {
            std::lock_guard<std::mutex> lock(m_guard);
            m_incoming.clear();
            m_pending.swap(m_incoming);
        }
        if (paused)
            return;
        if (!(dt >= 0 && dt < WaterWaveField::SIDE / 8 * WaterWaveField::SPACING / WaterWaveField::SPEED))
        {
            m_planes.clear();
            return;
        }
        static constexpr float span = WaterWaveField::SIDE * WaterWaveField::SPACING;
        for (auto& plane : m_planes)
        {
            plane.field.center(0, plane.elevation, x, z, surface);
            plane.field.advance(dt, false);
            plane.age += dt;
        }
        for (const auto& hit : m_incoming)
        {
            if (!(std::abs(hit.x - x) <= span / 2 && std::abs(hit.z - z) <= span / 2))
                continue;
            auto plane = std::find_if(m_planes.begin(), m_planes.end(),
                [&](const Plane& p)
                {
                    return std::abs(p.elevation - hit.y) < 0.01f;
                });
            if (plane == m_planes.end())
            {
                m_planes.push_back({ hit.y, {}, 0 });
                plane = m_planes.end() - 1;
                plane->field.center(0, hit.y, x, z, surface);
                if (!plane->field.impulse(hit.x, hit.z, -hit.power))
                    m_planes.pop_back();
                continue;
            }
            if (plane->field.impulse(hit.x, hit.z, -hit.power))
                plane->age = 0;
        }
        m_planes.erase(std::remove_if(m_planes.begin(), m_planes.end(),
                          [](const Plane& p)
                          {
                              return p.age > span / WaterWaveField::SPEED;
                          }),
            m_planes.end());
    }
};
} // namespace xray::render::vulkan
