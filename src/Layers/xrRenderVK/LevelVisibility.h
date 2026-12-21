#pragma once

#include "xrCore/stdafx.h"
#include "LevelModels.h"
#include "xrCore/_matrix.h"
#include "xrCommon/xr_vector.h"

#include <algorithm>
#include <array>
#include <cmath>

namespace xray::render::vulkan
{
class LevelSphereFrustum
{
public:
    explicit LevelSphereFrustum(const float (&mvp)[16], const std::array<float, 4>* opening = nullptr)
    {
        std::copy_n(mvp, matrix_.size(), matrix_.begin());
        if (opening)
        {
            const auto [min_x, min_y, max_x, max_y] = *opening;
            const float width = max_x - min_x;
            const float height = max_y - min_y;
            // Remap the portal rectangle to the ordinary clip planes. This
            // affects culling only; draws still use the full scene projection.
            if (width > 0.f && height > 0.f)
                for (size_t column = 0; column < matrix_.size(); column += 4)
                {
                    matrix_[column] = (2.f * mvp[column] - (min_x + max_x) * mvp[column + 3]) / width;
                    matrix_[column + 1] = (2.f * mvp[column + 1] - (min_y + max_y) * mvp[column + 3]) / height;
                }
        }
        const auto& clip = matrix_;
        const auto length = [](float a, float b, float c) { return std::sqrt(a * a + b * b + c * c); };
        lengths_ = {
            length(clip[0] + clip[3], clip[4] + clip[7], clip[8] + clip[11]),
            length(clip[3] - clip[0], clip[7] - clip[4], clip[11] - clip[8]),
            length(clip[1] + clip[3], clip[5] + clip[7], clip[9] + clip[11]),
            length(clip[3] - clip[1], clip[7] - clip[5], clip[11] - clip[9]),
            length(clip[2], clip[6], clip[10]),
            length(clip[3] - clip[2], clip[7] - clip[6], clip[11] - clip[10]),
        };
    }

    bool visible(float x, float y, float z, float radius) const
    {
        if (!std::isfinite(radius) || radius <= 0.f || !std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z))
            return true;
        const auto clip = [&](size_t column) {
            return matrix_[column] * x + matrix_[column + 4] * y + matrix_[column + 8] * z + matrix_[column + 12];
        };
        const float cx = clip(0), cy = clip(1), cz = clip(2), cw = clip(3);
        const auto outside = [&](float distance, size_t plane) {
            return distance < -radius * lengths_[plane];
        };
        // Keep the test in clip space, including Vulkan's 0 <= z <= w.
        return !outside(cx + cw, 0) && !outside(cw - cx, 1) &&
               !outside(cy + cw, 2) && !outside(cw - cy, 3) &&
               !outside(cz, 4) && !outside(cw - cz, 5);
    }

    bool visible_box(const float* center, const float* extent) const
    {
        const auto axis = [&](unsigned row, float sign, bool w) {
            const float a = sign * matrix_[row] + (w ? matrix_[3] : 0.f);
            const float b = sign * matrix_[row + 4] + (w ? matrix_[7] : 0.f);
            const float c = sign * matrix_[row + 8] + (w ? matrix_[11] : 0.f);
            const float d = sign * matrix_[row + 12] + (w ? matrix_[15] : 0.f);
            return a * center[0] + b * center[1] + c * center[2] + d +
                std::abs(a) * extent[0] + std::abs(b) * extent[1] + std::abs(c) * extent[2] >= 0.f;
        };
        return axis(0, 1.f, true) && axis(0, -1.f, true) && axis(1, 1.f, true) &&
            axis(1, -1.f, true) && axis(2, 1.f, false) && axis(2, -1.f, true);
    }

private:
    std::array<float, 16> matrix_;
    std::array<float, 6> lengths_;
};

// Match detect_sector: a portal nearer than static geometry selects the side
// containing the camera. Actor/feet sectors can belong to the floor below.
size_t camera_sector_from_portals(const xr_vector<LevelPortal> &portals, const Fvector &position,
                                  const Fvector &direction, float geometry_distance, size_t geometry_sector);

// Portal traversal is a conservative optimization: false means the caller
// must submit every level root to avoid losing visible geometry.
// Openings are min-x, min-y, max-x, max-y in NDC, in the same order as roots.
bool select_visible_sector_roots(const xr_vector<LevelSector> &sectors, const xr_vector<LevelPortal> &portals,
                                 size_t visual_count, size_t camera_sector, const Fmatrix &view_projection,
                                 const Fvector &camera_position, xr_vector<uint32_t> &roots,
                                 xr_vector<std::array<float, 4>>* openings = nullptr);

// Sector traversal only accounts for sector-owned roots. Keep independent
// level roots (for example outdoor visual hierarchies) in every valid view.
void append_unsectored_level_roots(const xr_vector<uint32_t> &level_roots, const xr_vector<LevelSector> &sectors,
                                   size_t visual_count, xr_vector<uint32_t> &visible_roots);
} // namespace xray::render::vulkan
