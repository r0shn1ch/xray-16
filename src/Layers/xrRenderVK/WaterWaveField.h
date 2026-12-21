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

    static constexpr int side = 128;
    static constexpr float spacing = 0.125f;
    static constexpr float speed = 2.f; // metres per second
    // Five-point 2D Laplacian requires speed * dt / spacing <= 1/sqrt(2).
    static constexpr double step = 0.5 * spacing / speed;

    bool center(uint64_t body, float elevation, float x, float z, const WaterSurfaceMask* surface = nullptr)
    {
        if (!std::isfinite(elevation) || !(std::abs(x) < 1.e8f && std::abs(z) < 1.e8f))
            return false;
        const int left = index(x) - side / 2, top = index(z) - side / 2;
        const int dx = left - left_, dz = top - top_;
        const bool changed = cells_.empty() || body != body_ || elevation != elevation_ || bool(surface) != !wet_.empty();
        if (changed || std::abs(dx) >= side || std::abs(dz) >= side)
        {
            cells_.assign(side * side, Cell{});
            scratch_.resize(cells_.size());
            remainder_ = 0;
        }
        else if (dx || dz)
        {
            std::fill(scratch_.begin(), scratch_.end(), Cell{});
            const int start = std::max(0, -dx);
            for (int row = std::max(0, -dz); row < std::min(side, side - dz); ++row)
                std::copy_n(cells_.data() + (row + dz) * side + start + dx, side - std::abs(dx), scratch_.data() + row * side + start);
            cells_.swap(scratch_);
        }
        left_ = left;
        top_ = top;
        body_ = body;
        elevation_ = elevation;
        if (!surface)
            wet_.clear();
        else if (changed || dx || dz)
            surface->rasterize(wet_, side, spacing, origin_x(), origin_z(), elevation);
        return true;
    }

    float origin_x() const
    {
        return left_ * spacing;
    }

    float origin_z() const
    {
        return top_ * spacing;
    }

    const xr_vector<Cell>& cells() const
    {
        return cells_;
    }

    const Cell* sample(float x, float z) const
    {
        if (cells_.empty() || !(std::abs(x) < 1.e8f && std::abs(z) < 1.e8f))
            return nullptr;
        const int i = index(x) - left_, j = index(z) - top_;
        return i >= 0 && i < side && j >= 0 && j < side ? &cells_[j * side + i] : nullptr;
    }

    bool wet(int p) const
    {
        return wet_.empty() || wet_[p];
    }

    bool impulse(float x, float z, float velocity)
    {
        const auto* cell = sample(x, z);
        if (!cell || !wet(int(cell - cells_.data())) || !std::isfinite(velocity))
            return false;
        cells_[cell - cells_.data()].velocity = std::clamp(cell->velocity + velocity, -1.f, 1.f);
        return true;
    }

    void advance(double elapsed, bool paused)
    {
        if (cells_.empty() || paused || elapsed == 0)
            return;
        // Discard stale history when the missing wavefront spans the absorbing band.
        if (!(elapsed > 0 && elapsed < band * spacing / speed))
        {
            std::fill(cells_.begin(), cells_.end(), Cell{});
            remainder_ = 0;
            return;
        }
        remainder_ += elapsed;
        while (remainder_ + step * 1.e-10 >= step)
        {
            integrate();
            remainder_ = std::max(0., remainder_ - step);
        }
    }

private:
    static constexpr int band = side / 8;

    void integrate()
    {
        constexpr float dt = static_cast<float>(step);
        constexpr float k = speed * speed * dt / (spacing * spacing);
        // Smoothly increase dissipation towards a zero outer ring. Both buffers
        // may contain shifted impulses, so explicitly overwrite the entire rim.
        std::fill_n(scratch_.begin(), side, Cell{});
        std::fill_n(scratch_.end() - side, side, Cell{});
        for (int j = 1; j < side - 1; ++j)
        {
            const int row = j * side;
            scratch_[row] = scratch_[row + side - 1] = {};
            const int edge = std::min(j, side - 1 - j);
            for (int i = 1; i < side - 1; ++i)
            {
                const int p = row + i;
                if (!wet(p))
                {
                    scratch_[p] = {};
                    continue;
                }
                const auto& c = cells_[p];
                const float lap = cells_[p - 1].height + cells_[p + 1].height + cells_[p - side].height + cells_[p + side].height - 4.f * c.height;
                const int distance = std::min(edge, std::min(i, side - 1 - i));
                const float t = float(std::max(0, band - distance)) / band;
                const float absorb = 1.f - t * t * 0.5f;
                const float v = (c.velocity + k * lap) * (1.f - dt) * absorb;
                scratch_[p] = { (c.height + dt * v) * absorb, v };
            }
        }
        cells_.swap(scratch_);
    }

    static int index(float position)
    {
        return static_cast<int>(std::floor(position / spacing));
    }

    xr_vector<Cell> cells_, scratch_;
    xr_vector<uint8_t> wet_;
    int left_{}, top_{};
    uint64_t body_{};
    float elevation_{};
    double remainder_{};
};
} // namespace xray::render::vulkan
