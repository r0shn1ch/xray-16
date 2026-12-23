#pragma once
#include "GameDrawConstants.hpp"
#include "GpuParticlePrograms.h"
#include "xrCommon/xr_string.h"
#include "ShaderMaterialLibrary.h"
#include "xrCommon/xr_vector.h"
#include <vulkan/vulkan.h>

namespace xray::render::vulkan
{
class GameTextureFactory;
class DeferredPass;
struct ParticleCatalog;

// Owns texture leases independently of individual CPU particle visuals.
// Clear only after GPU idle and before destroying the texture factory/pass.
class GpuParticleMaterials
{
public:
    struct Entry
    {
        VkDescriptorSet set{};
        TextureMatrixSet matrices{};
        xr_string name;
        int blend{ -1 }, alpha_ref{ 128 };
        uint8_t priority{ 1 };
        bool screen{}, distortion{}, resolved{};
    };

    bool sync(GpuParticlePrograms& programs, const ParticleCatalog& catalog, GameTextureFactory& textures, DeferredPass& pass, xr_string& error);

    const Entry* get(uint32_t program) const
    {
        return program < m_entries.size() ? &m_entries[program] : nullptr;
    }

    bool fragment(uint32_t program, bool hud, xr_string& name, bool& gbuffer, xr_string& error, bool particle_depth = false) const;
    bool constants(uint32_t program, float time, const float* view, const DeferredPass& pass, GameDrawConstants& output, xr_string& error) const;
    void clear(GameTextureFactory& textures, DeferredPass& pass);

private:
    xr_vector<Entry> m_entries;
};
} // namespace xray::render::vulkan
