#pragma once

#include "WaterWaveField.h"
#include <atomic>
#include <mutex>

namespace xray::render::vulkan
{
class WaterWaves
{
    struct Contact { float x, y, z, power; };
    struct Plane
    {
        float elevation;
        WaterWaveField field;
        double age;
    };
    std::mutex guard_;
    std::atomic<bool> enabled_{false};
    std::vector<Contact> pending_, incoming_;
    std::vector<Plane> planes_;

public:
    bool enabled() const { return enabled_.load(std::memory_order_relaxed); }

    void reset()
    {
        enabled_ = false;
        std::lock_guard<std::mutex> lock(guard_);
        pending_.clear();
        incoming_.clear();
        planes_.clear();
    }

    void contact(float x, float y, float z, float power)
    {
        if (!std::isfinite(y) || !std::isfinite(power) || power <= 0.f)
            return;
        std::lock_guard<std::mutex> lock(guard_);
        if (enabled()) pending_.push_back({x, y, z, power});
    }

    const WaterWaveField* field(float elevation) const
    {
        for (const auto& plane : planes_)
            if (std::abs(plane.elevation - elevation) < 0.01f)
                return &plane.field;
        return nullptr;
    }

    void update(bool water, float x, float z, double dt, bool paused)
    {
        if (!water)
        {
            if (enabled()) reset();
            return;
        }
        enabled_ = true;
        {
            std::lock_guard<std::mutex> lock(guard_);
            incoming_.clear();
            pending_.swap(incoming_);
        }
        if (paused) return;
        if (!(dt >= 0 && dt < WaterWaveField::side / 8 * WaterWaveField::spacing / WaterWaveField::speed))
        {
            planes_.clear();
            return;
        }
        constexpr float span = WaterWaveField::side * WaterWaveField::spacing;
        for (auto& plane : planes_)
        {
            plane.field.center(0, plane.elevation, x, z);
            plane.field.advance(dt, false);
            plane.age += dt;
        }
        for (const auto& hit : incoming_)
        {
            if (!(std::abs(hit.x - x) <= span / 2 && std::abs(hit.z - z) <= span / 2))
                continue;
            auto plane = std::find_if(planes_.begin(), planes_.end(), [&](const Plane& p) {
                return std::abs(p.elevation - hit.y) < 0.01f;
            });
            if (plane == planes_.end())
            {
                planes_.push_back({hit.y, {}, 0});
                plane = planes_.end() - 1;
                plane->field.center(0, hit.y, x, z);
            }
            if (plane->field.impulse(hit.x, hit.z, -hit.power))
                plane->age = 0;
        }
        planes_.erase(std::remove_if(planes_.begin(), planes_.end(), [span](const Plane& p) {
            return p.age > span / WaterWaveField::speed;
        }), planes_.end());
    }
};
}
