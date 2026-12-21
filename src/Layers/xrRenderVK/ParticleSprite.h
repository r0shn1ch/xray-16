#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
namespace xray::render::vulkan {
// Soften small windblown sprites crossing the camera. Large dust volumes
// must remain visible around the viewer even when their centers pass nearby.
inline float weather_particle_opacity(float depth, float diameter, float near_plane)
{
    if (diameter >= 2.f * near_plane)
        return 1.f;
    const float weight = std::clamp(2.f - diameter / near_plane, 0.f, 1.f);
    // Use the world soft-particle contrast curve from opaque.ps, allowing
    // the whole sprite to clear the near plane before fading in.
    const float t = std::clamp((depth - near_plane - diameter) * 1.3f, 0.f, 1.f);
    const float fade = t < .5f ? 2.f * t * t : 1.f - 2.f * (1.f - t) * (1.f - t);
    return 1.f - weight * (1.f - fade);
}

struct ParticleSpriteCorner { float right, up, u, v; };
inline std::array<float, 2> particle_sprite_uv_origin(uint16_t frame, uint32_t frames,
    uint32_t columns, const std::array<float, 2>& size)
{
    const uint32_t index = frame / 255u % frames;
    return {(index % columns) * size[0], (index / columns) * size[1]};
}
struct ParticleSpriteBasis { std::array<float,3> right,up; };
struct ParticleEmitterBasis
{
    std::array<float, 3> i, j, k;
};
inline std::array<float, 3> particle_water_plane_normal(const ParticleEmitterBasis& basis)
{
    // CBulletManager::FireShotmark stores the contact normal in pos.k.
    // pos.j is a tangent, so using it makes the surface ring stand upright.
    return basis.k;
}
inline ParticleSpriteBasis particle_path_basis(std::array<float,3> direction,
    const std::array<float,3>& camera_direction)
{
    const auto cross=[](const auto& a,const auto& b) { return std::array<float,3>{a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]}; };
    const auto unit=[](auto& v) { const float n=std::sqrt(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]);if(!std::isfinite(n)||n<1e-6f)return false;for(float& x:v)x/=n;return true; };
    if(!unit(direction)) direction={0,1,0};
    auto right=cross(direction,camera_direction);
    if(!unit(right))
    {
        const std::array<float,3> axis=std::abs(direction[2])<.9f?std::array<float,3>{0,0,1}:std::array<float,3>{1,0,0};
        right=cross(direction,axis);unit(right);
    }
    return {right,direction};
}
// Face alignment uses the direction as a surface normal.
// A path billboard instead uses it as its vertical edge.
inline ParticleSpriteBasis particle_face_basis(std::array<float, 3> direction)
{
    const float length =
        std::sqrt(direction[0] * direction[0] + direction[1] * direction[1] + direction[2] * direction[2]);
    if (!std::isfinite(length) || length < 1e-6f)
        direction = {0, 1, 0};
    else
        for (float &value : direction)
            value /= length;
    const auto basis = particle_path_basis(direction, std::abs(direction[1]) > .99f ? std::array<float, 3>{0, 0, 1}
                                                                                    : std::array<float, 3>{0, 1, 0});
    const std::array<float, 3> r{-basis.right[0], -basis.right[1], -basis.right[2]};
    return {r,
            {direction[1] * r[2] - direction[2] * r[1], direction[2] * r[0] - direction[0] * r[2],
             direction[0] * r[1] - direction[1] * r[0]}};
}
inline std::array<float, 3> project_particle_to_water(std::array<float, 3> position,
    const std::array<float, 3>& origin, std::array<float, 3> normal)
{
    const float length = std::sqrt(normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]);
    if (!std::isfinite(length) || length < 1e-6f)
        normal = {0.f, 1.f, 0.f};
    else
        for (float& axis : normal)
            axis /= length;
    if (normal[1] < 0.f)
        for (float& axis : normal)
            axis = -axis;
    const float height = (position[0] - origin[0]) * normal[0] +
                         (position[1] - origin[1]) * normal[1] +
                         (position[2] - origin[2]) * normal[2];
    for (unsigned axis = 0; axis < 3; ++axis)
        position[axis] -= (height - .015f) * normal[axis];
    return position;
}

inline ParticleSpriteCorner particle_sprite_corner(unsigned corner, float sx, float sy, float sine, float cosine)
{
    const float x = corner == 0 || corner == 3 ? -sx : sx;
    const float y = corner < 2 ? -sy : sy;
    // Match FillSprite_fpu: texture V=0 belongs to +CameraTop.
    return {cosine*x-sine*y, sine*x+cosine*y,
        corner == 0 || corner == 3 ? 0.f : 1.f, corner < 2 ? 1.f : 0.f};
}
inline ParticleSpriteCorner particle_sprite_corner(unsigned corner, float sx, float sy, float angle)
{
    return particle_sprite_corner(corner, sx, sy, std::sin(angle), std::cos(angle));
}
}
