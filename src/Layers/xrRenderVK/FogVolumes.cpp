#include "xrEngine/stdafx.h"
#include "FogVolumes.h"
#include "VulkanGameDevice.h"
#include "VulkanGameLightingMath.h"
#include "VulkanSettings.h"
#include "xrEngine/device.h"
#include "xrCore/xr_ini.h"
#include "xrCommon/xr_vector.h"
#include <algorithm>
#include <cmath>

namespace xray::render::vulkan
{
namespace
{
bool read_inverse(IReader& reader, float* rows, Fmatrix& transform)
{
    if (reader.elapsed() < static_cast<ptrdiff_t>(sizeof(Fmatrix)))
        return false;
    reader.r(&transform, sizeof(transform));
    Fmatrix inverse;
    if (!inverse.invert_b(transform))
        return false;
    for (unsigned i = 0; i < 3; ++i)
        for (unsigned j = 0; j < 4; ++j)
        {
            if (!std::isfinite(inverse.m[j][i]))
                return false;
            rows[i * 4 + j] = inverse.m[j][i];
        }
    return true;
}

void parse_profile(FogVolume& volume, pcstr path)
{
    CInifile ini(path, TRUE, TRUE, FALSE);
    if (!ini.section_exist("volume") || !ini.line_exist("volume", "EmittersNum"))
        return;
    const auto get = [&ini](pcstr section, pcstr key, float fallback)
    {
        const float value = ini.line_exist(section, key) ? ini.r_float(section, key) : fallback;
        return std::isfinite(value) ? value : fallback;
    };
    volume.hemi = get("volume", "Hemi", .2f);
    volume.decay = std::clamp(get("volume", "Decay", .994f), 0.f, 1.f);
    volume.confinement = get("volume", "ConfinementScale", .06f);
    volume.buoyancy = get("volume", "GravityBuoyancy", 0.f);
    volume.fire = ini.line_exist("volume", "Type") && !xr_stricmp(ini.r_string("volume", "Type"), "Fire");
    const unsigned count = ini.r_u32("volume", "EmittersNum");
    // OpenXRay defines profile positions on a 70-cubed grid with inverted Y.
    constexpr float grid = 69.f;
    for (unsigned i = 0; i < count; ++i)
    {
        string32 section;
        xr_sprintf(section, "emitter%02u", i);
        if (!ini.section_exist(section))
            break;
        if (ini.line_exist(section, "ApplyDensity") && !ini.r_bool(section, "ApplyDensity"))
            continue;
        FogVolume::Emitter emitter{};
        if (ini.line_exist(section, "Position"))
        {
            const auto v = ini.r_fvector3(section, "Position");
            emitter.origin = {v.x / grid - .5f, .5f - v.y / grid, v.z / grid - .5f};
        }
        else if (ini.line_exist(section, "WorldPosition"))
        {
            const auto v = ini.r_fvector3(section, "WorldPosition");
            for (unsigned axis = 0; axis < 3; ++axis)
            {
                const auto* row = volume.inverse.data() + axis * 4;
                emitter.origin[axis] = v.x * row[0] + v.y * row[1] + v.z * row[2] + row[3];
            }
        }
        else
            continue;
        if (ini.line_exist(section, "FlowDirection") &&
            (!ini.line_exist(section, "ApplyImpulse") || ini.r_bool(section, "ApplyImpulse")))
        {
            const auto v = ini.r_fvector3(section, "FlowDirection");
            const float speed = get(section, "FlowSpeed", 0.f) / grid;
            emitter.velocity = {v.x * speed, -v.y * speed, v.z * speed};
        }
        emitter.radius = std::max(1.f / grid, get(section, "Radius", .1f) * get(section, "Sigma", 1.f));
        emitter.density = get(section, "Density", 0.f);
        emitter.period = get(section, "DraughtPeriod", 0.f);
        emitter.phase = get(section, "DraughtPhase", 0.f);
        emitter.amplitude = get(section, "DraughtAmp", 0.f);
        if (emitter.density > 0.f && std::isfinite(emitter.radius))
            volume.emitters.push_back(emitter);
    }
}
} // namespace

xr_vector<FogVolume> load_fog_volumes()
{
    xr_vector<FogVolume> volumes;
    string_path filename;
    if (!FS.exist(filename, "$level$", "level.fog_vol"))
        return volumes;
    IReader* reader = FS.r_open(filename);
    if (!reader)
        return volumes;
    if (reader->elapsed() >= 6 && reader->r_u16() == 3)
    {
        const auto count = reader->r_u32();
        for (u32 i = 0; i < count && !reader->eof(); ++i)
        {
            FogVolume volume{};
            xr_string profile;
            reader->r_string(profile);
            Fmatrix transform;
            if (!read_inverse(*reader, volume.inverse.data(), transform) || reader->elapsed() < static_cast<ptrdiff_t>(sizeof(u32)))
                break;
            volume.center = {transform.c.x, transform.c.y, transform.c.z};
            volume.radius = .5f * (transform.i.magnitude() + transform.j.magnitude() + transform.k.magnitude());
            const auto obstacles = reader->r_u32();
            if (obstacles > reader->elapsed() / sizeof(Fmatrix))
                break;
            for (u32 j = 0; j < obstacles; ++j)
            {
                Fmatrix obstacle;
                std::array<float, 12> inverse;
                if (read_inverse(*reader, inverse.data(), obstacle))
                {
                    // Stored boxes are in world space. Convert from the local
                    // fluid grid directly into each obstacle's unit cube.
                    std::array<float, 12> local{};
                    for (unsigned row = 0; row < 3; ++row)
                        for (unsigned col = 0; col < 4; ++col)
                            for (unsigned k = 0; k < 4; ++k)
                                local[row * 4 + col] += inverse[row * 4 + k] * transform.m[col][k];
                    volume.obstacles.push_back(local);
                }
            }
            if (profile.size() >= sizeof(filename) / 2 || profile.find("..") != xr_string::npos ||
                !FS.exist(filename, "$game_config$", profile.c_str()))
                continue;
            parse_profile(volume, filename);
            if (!volume.emitters.empty())
                volumes.push_back(std::move(volume));
        }
    }
    FS.r_close(reader);
    Msg("[renderer-vulkan] fog.volumes loaded=%zu", volumes.size());
    return volumes;
}

void VulkanGameDevice::record_fog_volumes(const FrameRecordingContext& frame)
{
    if (!volumetric_smoke || fog_volumes_.empty() || !deferred_.volume_pipeline_ready())
        return;
    const LightScreenProjection projection(fog_mvp_);
    const float time = Device.fTimeGlobal;
    for (const auto& volume : fog_volumes_)
    {
        const auto bounds = projection.bounds(volume.center, volume.radius, frame.extent.width, frame.extent.height);
        if (bounds.left >= bounds.right || bounds.top >= bounds.bottom)
            continue;
        const VkRect2D rect{{int32_t(bounds.left), int32_t(bounds.top)},
            {bounds.right - bounds.left, bounds.bottom - bounds.top}};
        FogVolumeDraw draw{};
        std::memcpy(draw.world_to_local, volume.inverse.data(), sizeof(draw.world_to_local));
        for (const auto& emitter : volume.emitters)
        {
            // Advect a continuous stream of overlapping kernels in the authored
            // grid. Their opacity integrates through the actual volume, including
            // when the eye enters the box or a wall cuts the stream in half.
            constexpr unsigned parcels = 4;
            const float draught = emitter.period > 0.f ?
                1.f + emitter.amplitude * std::sin(PI_MUL_2 * time / emitter.period + emitter.phase) : 1.f;
            // Estimate how long a parcel stays in the box. Include buoyancy so
            // an emitter without initial velocity still starts at the source.
            const float speed = std::sqrt(emitter.velocity[0] * emitter.velocity[0] +
                emitter.velocity[1] * emitter.velocity[1] + emitter.velocity[2] * emitter.velocity[2]);
            const float acceleration = volume.buoyancy / 69.f;
            const float travel = 2.f / std::max(.02f, speed +
                std::sqrt(speed * speed + 2.f * std::abs(acceleration)));
            for (unsigned j = 0; j < parcels; ++j)
            {
                const float along = float(j) / parcels;
                const float age = along * travel;
                auto& p = draw.center_radius[j];
                const float phase = age * .45f - time;
                const float curl = volume.confinement * along;
                p[0] = emitter.origin[0] + emitter.velocity[0] * age * draught + curl * std::sin(phase);
                p[1] = emitter.origin[1] + emitter.velocity[1] * age * draught +
                    .5f * acceleration * age * age;
                p[2] = emitter.origin[2] + emitter.velocity[2] * age * draught + curl * std::cos(phase);
                p[3] = emitter.radius * (1.f + along) * std::pow(volume.decay, age);
                for (const auto& obstacle : volume.obstacles)
                {
                    bool inside = true;
                    for (unsigned k = 0; k < 3; ++k)
                    {
                        const auto* row = obstacle.data() + k * 4;
                        inside &= std::abs(row[0]*p[0] + row[1]*p[1] + row[2]*p[2] + row[3]) < .5f;
                    }
                    if (inside)
                    {
                        p[3] = 0.f;
                        break;
                    }
                }
            }
            for (unsigned channel = 0; channel < 3; ++channel)
            {
                constexpr float fire_color[]{1.f, .33f, .05f};
                draw.radiance_density[channel] = volume.fire ? fire_color[channel] :
                    std::max(.0f, volume.hemi * fog_illumination_[channel]);
            }
            draw.radiance_density[3] = emitter.density / (emitter.radius * parcels);
            if (!deferred_.record_volume(frame, targets_.lighting_set(frame.image_index), draw, rect))
            {
                models_recorded_ = false;
                model_error_ = "could not record fog volume";
                return;
            }
        }
    }
}
} // namespace xray::render::vulkan
