#include "LevelVisibility.h"
#include "xrCDB/Frustum.h"

#include <cmath>
#include <algorithm>

namespace xray::render::vulkan
{
namespace
{
struct ScreenBounds
{
    float min_x{1.f}, min_y{1.f}, max_x{-1.f}, max_y{-1.f};

    bool empty() const { return min_x > max_x || min_y > max_y; }

    bool include(const ScreenBounds& other)
    {
        if (empty())
        {
            *this = other;
            return true;
        }
        const bool grew = other.min_x < min_x || other.min_y < min_y || other.max_x > max_x || other.max_y > max_y;
        min_x = std::min(min_x, other.min_x);
        min_y = std::min(min_y, other.min_y);
        max_x = std::max(max_x, other.max_x);
        max_y = std::max(max_y, other.max_y);
        return grew;
    }
};

constexpr ScreenBounds full_screen{-1.f, -1.f, 1.f, 1.f};

ScreenBounds project_portal(const LevelPortal& portal, const CFrustum& frustum, const Fmatrix& projection)
{
    Fvector sphere_center;
    sphere_center.set(portal.center[0], portal.center[1], portal.center[2]);
    if (!frustum.testSphere_dirty(sphere_center, portal.radius))
        return {};

    sPoly source, clipped;
    for (const auto& point : portal.vertices)
    {
        if (!std::isfinite(point[0]) || !std::isfinite(point[1]) || !std::isfinite(point[2]))
            return full_screen;
        Fvector vertex;
        vertex.set(point[0], point[1], point[2]);
        source.push_back(vertex);
    }
    const sPoly* polygon = frustum.ClipPoly(source, clipped);
    if (!polygon || polygon->size() < 3)
        return {};

    ScreenBounds bounds;
    for (const Fvector& p : *polygon)
    {
        const float w = p.x * projection._14 + p.y * projection._24 + p.z * projection._34 + projection._44;
        const float z = p.x * projection._13 + p.y * projection._23 + p.z * projection._33 + projection._43;
        // A doorway may contain the eye or cross the near plane. In that
        // case leave the inherited opening unrestricted by this portal.
        if (!(w > EPS) || !(z > EPS) || !std::isfinite(w) || !std::isfinite(z))
            return full_screen;
        const float x = (p.x * projection._11 + p.y * projection._21 + p.z * projection._31 + projection._41) / w;
        const float y = (p.x * projection._12 + p.y * projection._22 + p.z * projection._32 + projection._42) / w;
        if (!std::isfinite(x) || !std::isfinite(y))
            return full_screen;
        constexpr float margin = 0.0001f;
        bounds.include({x - margin, y - margin, x + margin, y + margin});
    }
    return bounds;
}
}

size_t camera_sector_from_portals(const std::vector<LevelPortal> &portals, const Fvector &position,
                                  const Fvector &direction, float geometry_distance, size_t geometry_sector)
{
    float nearest = geometry_distance + EPS;
    size_t sector = geometry_sector;
    for (const auto &portal : portals)
    {
        if (portal.vertices.size() < 3)
            continue;
        Fvector a, b, c, edge1, edge2, normal;
        const auto vertex = [](const std::array<float, 3> &v) {
            Fvector p;
            p.set(v[0], v[1], v[2]);
            return p;
        };
        a = vertex(portal.vertices[0]);
        b = vertex(portal.vertices[1]);
        c = vertex(portal.vertices[2]);
        edge1.sub(b, a);
        edge2.sub(c, a);
        normal.crossproduct(edge1, edge2);
        const float divisor = normal.dotproduct(direction);
        if (std::abs(divisor) < 1e-8f)
            continue;
        Fvector offset;
        offset.sub(position, a);
        const float side = normal.dotproduct(offset);
        const float distance = -side / divisor;
        if (!std::isfinite(distance) || distance < 0 || distance > nearest)
            continue;
        Fvector hit;
        hit.mad(position, direction, distance);
        bool inside = true;
        for (size_t i = 0; i < portal.vertices.size(); ++i)
        {
            const auto start = vertex(portal.vertices[i]);
            const auto end = vertex(portal.vertices[(i + 1) % portal.vertices.size()]);
            Fvector edge, to_hit, cross;
            edge.sub(end, start);
            to_hit.sub(hit, start);
            cross.crossproduct(edge, to_hit);
            if (normal.dotproduct(cross) < -EPS)
            {
                inside = false;
                break;
            }
        }
        if (inside)
        {
            nearest = distance;
            sector = side > 0 ? portal.sector_front : portal.sector_back;
        }
    }
    return sector;
}

bool select_visible_sector_roots(const std::vector<LevelSector> &sectors, const std::vector<LevelPortal> &portals,
                                 size_t visual_count, size_t camera_sector, const Fmatrix &view_projection,
                                 const Fvector &camera_position, std::vector<uint32_t> &roots,
                                 std::vector<std::array<float, 4>>* openings)
{
    roots.clear();
    if (openings)
        openings->clear();
    if (sectors.empty() || camera_sector >= sectors.size() || portals.empty() || !std::isfinite(camera_position.x) ||
        !std::isfinite(camera_position.y) || !std::isfinite(camera_position.z))
        return false;

    const float *matrix_values = reinterpret_cast<const float *>(&view_projection);
    for (size_t index = 0; index < 16; ++index)
        if (!std::isfinite(matrix_values[index]))
            return false;

    Fmatrix full_transform = view_projection;
    CFrustum camera_frustum;
    camera_frustum.CreateFromMatrix(full_transform, FRUSTUM_P_LRTB | FRUSTUM_P_FAR);
    if (!camera_frustum.p_count || camera_frustum.p_count > FRUSTUM_MAXPLANES)
        return false;
    for (size_t plane = 0; plane < camera_frustum.p_count; ++plane)
    {
        const auto &p = camera_frustum.planes[plane];
        if (!std::isfinite(p.n.x) || !std::isfinite(p.n.y) || !std::isfinite(p.n.z) || !std::isfinite(p.d))
            return false;
    }

    std::vector<uint32_t> pending{static_cast<uint32_t>(camera_sector)};
    std::vector<uint32_t> selected;
    std::vector<ScreenBounds> selected_openings;
    std::vector<ScreenBounds> sector_openings(sectors.size());
    std::vector<uint8_t> queued_sectors(sectors.size(), 0);
    std::vector<ScreenBounds> portal_openings(portals.size());
    std::vector<uint8_t> projected_portals(portals.size(), 0);
    std::vector<uint32_t> root_indices(visual_count, UINT32_MAX);
    sector_openings[camera_sector] = full_screen;
    queued_sectors[camera_sector] = 1;

    while (!pending.empty())
    {
        const uint32_t current = pending.back();
        pending.pop_back();
        queued_sectors[current] = 0;
        const ScreenBounds through_current = sector_openings[current];
        const LevelSector &sector = sectors[current];
        if (sector.root >= visual_count)
            return false;
        auto& root_index = root_indices[sector.root];
        if (root_index == UINT32_MAX)
        {
            root_index = static_cast<uint32_t>(selected.size());
            selected.push_back(sector.root);
            if (openings)
                selected_openings.push_back(through_current);
        }
        else if (openings)
            selected_openings[root_index].include(through_current);

        for (uint16_t portal_id : sector.portals)
        {
            if (portal_id >= portals.size())
                return false;

            const LevelPortal &portal = portals[portal_id];
            if (portal.vertices.size() < 3 || portal.vertices.size() > 6 || portal.sector_front >= sectors.size() ||
                portal.sector_back >= sectors.size() ||
                (portal.sector_front != current && portal.sector_back != current) || !std::isfinite(portal.center[0]) ||
                !std::isfinite(portal.center[1]) || !std::isfinite(portal.center[2]) || !std::isfinite(portal.radius) ||
                portal.radius < 0.f)
                return false;

            if (!projected_portals[portal_id])
            {
                portal_openings[portal_id] = project_portal(portal, camera_frustum, view_projection);
                projected_portals[portal_id] = 1;
            }
            const auto& opening = portal_openings[portal_id];
            const ScreenBounds visible{std::max(through_current.min_x, opening.min_x),
                std::max(through_current.min_y, opening.min_y), std::min(through_current.max_x, opening.max_x),
                std::min(through_current.max_y, opening.max_y)};
            if (visible.empty())
                continue;

            const uint32_t destination = portal.sector_front == current ? portal.sector_back : portal.sector_front;
            // A second entrance can widen the visible region. Revisit on
            // growth; rectangle edges come from the finite portal bounds.
            if (sector_openings[destination].include(visible) && !queued_sectors[destination])
            {
                queued_sectors[destination] = 1;
                pending.push_back(destination);
            }
        }
    }
    roots = std::move(selected);
    if (openings)
        for (const auto& rect : selected_openings)
            openings->push_back({rect.min_x, rect.min_y, rect.max_x, rect.max_y});
    return !roots.empty();
}

void append_unsectored_level_roots(const std::vector<uint32_t> &level_roots, const std::vector<LevelSector> &sectors,
                                   size_t visual_count, std::vector<uint32_t> &visible_roots)
{
    std::vector<uint8_t> sector_owned(visual_count, 0), added(visual_count, 0);
    for (const LevelSector &sector : sectors)
        if (sector.root < visual_count)
            sector_owned[sector.root] = 1;
    for (uint32_t root : visible_roots)
        if (root < visual_count)
            added[root] = 1;
    for (uint32_t root : level_roots)
        if (root < visual_count && !sector_owned[root] && !added[root])
        {
            visible_roots.push_back(root);
            added[root] = 1;
        }
}
} // namespace xray::render::vulkan
