#pragma once

#include "WaterSurfaceMask.h"
#include "xrCommon/xr_vector.h"
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace xray::render::vulkan
{
// One window per connected water body. Coordinates are world XZ in metres.
class WaterWaveField
{
public:
    struct Cell
    {
        float height{}, velocity{};
    };

    static constexpr int SIDE = 128;
    static constexpr float SPACING = 0.125f;
    static constexpr float SPEED = 2.f; // metres per second
    // Five-point 2D Laplacian requires speed * dt / spacing <= 1/sqrt(2).
    static constexpr double STEP = 0.5 * SPACING / SPEED;

    bool center(uint64_t body, float elevation, float x, float z, const WaterSurfaceMask* surface = nullptr)
    {
        if (!std::isfinite(elevation) || !(std::abs(x) < 1.e8f && std::abs(z) < 1.e8f))
            return false;
        const int left = index(x) - SIDE / 2, top = index(z) - SIDE / 2;
        const int dx = left - m_left, dz = top - m_top;
        const bool changed = m_cells.empty() || body != m_body || elevation != m_elevation || bool(surface) != !m_wet.empty();
        if (changed || std::abs(dx) >= SIDE || std::abs(dz) >= SIDE)
        {
            m_cells.assign(SIDE * SIDE, Cell{});
            m_scratch.resize(m_cells.size());
            m_remainder = 0;
        }
        else if (dx || dz)
        {
            std::fill(m_scratch.begin(), m_scratch.end(), Cell{});
            const int start = std::max(0, -dx);
            for (int row = std::max(0, -dz); row < std::min(SIDE, SIDE - dz); ++row)
                std::copy_n(m_cells.data() + (row + dz) * SIDE + start + dx, SIDE - std::abs(dx), m_scratch.data() + row * SIDE + start);
            m_cells.swap(m_scratch);
        }
        m_left = left;
        m_top = top;
        m_body = body;
        m_elevation = elevation;
        if (!surface)
            m_wet.clear();
        else if (changed || dx || dz)
            surface->rasterize(m_wet, SIDE, SPACING, origin_x(), origin_z(), elevation);
        return true;
    }

    float origin_x() const
    {
        return m_left * SPACING;
    }

    float origin_z() const
    {
        return m_top * SPACING;
    }

    const xr_vector<Cell>& cells() const
    {
        return m_cells;
    }

    const Cell* sample(float x, float z) const
    {
        if (m_cells.empty() || !(std::abs(x) < 1.e8f && std::abs(z) < 1.e8f))
            return nullptr;
        const int i = index(x) - m_left, j = index(z) - m_top;
        return i >= 0 && i < SIDE && j >= 0 && j < SIDE ? &m_cells[j * SIDE + i] : nullptr;
    }

    bool wet(int p) const
    {
        return m_wet.empty() || m_wet[p];
    }

    bool impulse(float x, float z, float velocity)
    {
        const auto* cell = sample(x, z);
        if (!cell || !wet(int(cell - m_cells.data())) || !std::isfinite(velocity))
            return false;
        m_cells[cell - m_cells.data()].velocity = std::clamp(cell->velocity + velocity, -1.f, 1.f);
        return true;
    }

    void advance(double elapsed, bool paused)
    {
        if (m_cells.empty() || paused || elapsed == 0)
            return;
        // Discard stale history when the missing wavefront spans the absorbing band.
        if (!(elapsed > 0 && elapsed < BAND * SPACING / SPEED))
        {
            std::fill(m_cells.begin(), m_cells.end(), Cell{});
            m_remainder = 0;
            return;
        }
        m_remainder += elapsed;
        while (m_remainder + STEP * 1.e-10 >= STEP)
        {
            integrate();
            m_remainder = std::max(0., m_remainder - STEP);
        }
    }

private:
    static constexpr int BAND = SIDE / 8;

    void integrate()
    {
        constexpr float dt = static_cast<float>(STEP);
        constexpr float k = SPEED * SPEED * dt / (SPACING * SPACING);
        // Smoothly increase dissipation towards a zero outer ring. Both buffers
        // may contain shifted impulses, so explicitly overwrite the entire rim.
        std::fill_n(m_scratch.begin(), SIDE, Cell{});
        std::fill_n(m_scratch.end() - SIDE, SIDE, Cell{});
        for (int j = 1; j < SIDE - 1; ++j)
        {
            const int row = j * SIDE;
            m_scratch[row] = m_scratch[row + SIDE - 1] = {};
            const int edge = std::min(j, SIDE - 1 - j);
            for (int i = 1; i < SIDE - 1; ++i)
            {
                const int p = row + i;
                if (!wet(p))
                {
                    m_scratch[p] = {};
                    continue;
                }
                const auto& c = m_cells[p];
                const float lap = m_cells[p - 1].height + m_cells[p + 1].height + m_cells[p - SIDE].height + m_cells[p + SIDE].height - 4.f * c.height;
                const int distance = std::min(edge, std::min(i, SIDE - 1 - i));
                const float t = float(std::max(0, BAND - distance)) / BAND;
                const float absorb = 1.f - t * t * 0.5f;
                const float v = (c.velocity + k * lap) * (1.f - dt) * absorb;
                m_scratch[p] = { (c.height + dt * v) * absorb, v };
            }
        }
        m_cells.swap(m_scratch);
    }

    static int index(float position)
    {
        return static_cast<int>(std::floor(position / SPACING));
    }

    xr_vector<Cell> m_cells, m_scratch;
    xr_vector<uint8_t> m_wet;
    int m_left{}, m_top{};
    uint64_t m_body{};
    float m_elevation{};
    double m_remainder{};
};
} // namespace xray::render::vulkan
