#pragma once

#include "LevelModels.h"
#include "xrEngine/WaveForm.h"
#include "xrCommon/xr_vector.h"
#include "xrCommon/xr_unordered_map.h"
#include <array>
#include <string>

class IReader;

namespace xray::render::vulkan
{
struct TerrainMaterialTextures
{
    std::array<std::string, 4> detail;
    bool enabled{};
};

// A property retains its serialized type and value, including token tables.
// Scope distinguishes the two "Name"/"Transform" slots of terrain and
// environment blenders. A parsed definition is not necessarily renderable.
struct BlenderProperty
{
    std::string scope, name;
    u32 type{};
    xr_vector<u8> data;
};

struct MaterialPassState
{
    bool depth_test{ true };
    bool depth_write{ true };
    bool strict_sorting{};
    bool lighting{ true };
    bool fog{ true };
    bool clamp{ true };
};

// Serialized shaders.xr matrix: mode, TCM flags, then five WaveForms.
struct TextureMatrix
{
    u32 mode{}, tcm{};
    std::array<WaveForm, 5> waves{};
    // Two UV rows and a third direction row, for cube reflection.
    std::array<std::array<float, 4>, 3> evaluate(float time, const float* view) const;
};

struct TextureMatrixSet
{
    std::array<TextureMatrix, 3> values{}; // Base, Detail, Environment
    std::array<bool, 3> enabled{};
};

struct MaterialDefinition
{
    enum class Role
    {
        Standard,
        Water,
        WallmarkBlend,
        Lod
    };
    u32 id{};
    std::string shader, class_name;
    u16 version{};
    SurfaceMode mode{ SurfaceMode::Unresolved };
    bool pipeline_supported{};
    std::string unsupported_reason;
    int alpha_ref{ -1 }, blending{ -1 };
    u32 screen_flags{};
    MaterialPassState pass;
    Role role{ Role::Standard };
    TerrainMaterialTextures terrain;
    std::string detail_texture;
    std::string environment_texture, environment_transform, environment_constant;
    TextureMatrixSet matrices;
    std::array<WaveForm, 4> constant_waveforms{};
    bool has_environment_constant{};
    // Mirrors CBlender_Compile::emissive(true) in the shader's Lua program.
    // shaders.xr stores blender properties but not this ShaderElement flag.
    bool emissive{};
    xr_vector<BlenderProperty> properties;
    u8 priority{ 1 };
    bool object_lod{}; // D_TREE's static tree_s vertex path.
    u8 tessellation{}; // Serialized 0=none, 1=PN, 2=HM, 3=PN+HM.
};

// Reads the blender class and saved properties from the engine's shaders.xr.
// This is deliberately independent of the GLES resource manager.
class ShaderMaterialLibrary
{
public:
    bool load(IReader& file, std::string& error);
    bool resolve(const std::string& shader, SurfaceMode& mode, std::string& error, int* alpha_ref = nullptr, int* blend_mode = nullptr,
        bool particle_pipeline = false, bool screen_pipeline = false, bool level_pipeline = false, bool water_pipeline = false, u32* material_flags = nullptr,
        TerrainMaterialTextures* terrain = nullptr, MaterialDefinition* definition = nullptr, bool model_pipeline = false) const;
    const MaterialDefinition* find(const std::string& shader) const;
    bool contains(const std::string& shader) const;

    size_t size() const
    {
        return entries_.size();
    }

    void clear()
    {
        entries_.clear();
    }

private:
    xr_unordered_map<std::string, MaterialDefinition> entries_;
};
} // namespace xray::render::vulkan
