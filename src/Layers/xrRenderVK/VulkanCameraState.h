#pragma once

#include <algorithm>
#include <array>
#include <cstddef>

namespace xray::render::vulkan
{
class VulkanCameraState
{
public:
    using Matrix = std::array<std::array<float, 4>, 4>;

    void reset() noexcept
    {
        for (auto& row : m_view_projection)
            row.fill(0.f);
        m_camera_position.fill(0.f);
        m_has_view_projection = false;
        m_has_camera_position = false;
    }

    void on_camera_updated(const float (&view_projection)[4][4], float x, float y, float z) noexcept
    {
        for (size_t row = 0; row < 4; ++row)
            std::copy_n(view_projection[row], 4, m_view_projection[row].begin());
        m_camera_position = {x, y, z};
        m_has_view_projection = true;
        m_has_camera_position = true;
    }

    void set_cache_xform(const float (&view)[4][4], const float (&project)[4][4]) noexcept
    {
        // Match Fmatrix::mul(project, view), whose row-major storage is used
        // by the engine's row-vector transform convention.
        Matrix combined{};
        for (size_t row = 0; row < 4; ++row)
        {
            for (size_t column = 0; column < 4; ++column)
            {
                for (size_t inner = 0; inner < 4; ++inner)
                    combined[row][column] += project[inner][column] * view[row][inner];
            }
        }
        m_view_projection = combined;
        m_has_view_projection = true;
    }

    bool has_view_projection() const noexcept { return m_has_view_projection; }
    bool has_camera_position() const noexcept { return m_has_camera_position; }
    const Matrix& view_projection() const noexcept { return m_view_projection; }
    const std::array<float, 3>& camera_position() const noexcept { return m_camera_position; }

    void copy_view_projection(float (&target)[4][4]) const noexcept
    {
        for (size_t row = 0; row < 4; ++row)
            std::copy(m_view_projection[row].begin(), m_view_projection[row].end(), target[row]);
    }

private:
    Matrix m_view_projection{};
    std::array<float, 3> m_camera_position{};
    bool m_has_view_projection{};
    bool m_has_camera_position{};
};
}
