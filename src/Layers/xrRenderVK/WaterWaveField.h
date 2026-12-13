#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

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

    bool center(uint64_t body, float elevation, float x, float z)
    {
        if (!std::isfinite(elevation) || !(std::abs(x) < 1.e8f && std::abs(z) < 1.e8f))
            return false;
        const int left = index(x) - side / 2, top = index(z) - side / 2;
        const int dx = left - left_, dz = top - top_;
        if (cells_.empty() || body != body_ || elevation != elevation_ ||
            std::abs(dx) >= side || std::abs(dz) >= side)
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
                std::copy_n(cells_.data() + (row + dz) * side + start + dx, side - std::abs(dx),
                    scratch_.data() + row * side + start);
            cells_.swap(scratch_);
        }
        left_ = left;
        top_ = top;
        body_ = body;
        elevation_ = elevation;
        return true;
    }

    float origin_x() const { return left_ * spacing; }
    float origin_z() const { return top_ * spacing; }
    const std::vector<Cell>& cells() const { return cells_; }

    const Cell* sample(float x, float z) const
    {
        if (cells_.empty() || !(std::abs(x) < 1.e8f && std::abs(z) < 1.e8f))
            return nullptr;
        const int i = index(x) - left_, j = index(z) - top_;
        return i >= 0 && i < side && j >= 0 && j < side ? &cells_[j * side + i] : nullptr;
    }

    bool impulse(float x, float z, float velocity)
    {
        const auto* cell = sample(x, z);
        if (!cell || !std::isfinite(velocity))
            return false;
        cells_[cell - cells_.data()].velocity = std::clamp(cell->velocity + velocity, -1.f, 1.f);
        return true;
    }

private:
    static int index(float position) { return static_cast<int>(std::floor(position / spacing)); }
    std::vector<Cell> cells_, scratch_;
    int left_{}, top_{};
    uint64_t body_{};
    float elevation_{};
    double remainder_{};
};
}
