#pragma once

#include "ShaderModule.h"
#include "xrCommon/xr_string.h"
#include "ShaderReflection.h"
#include "DeferredPass.h"
#include "xrCommon/xr_vector.h"
#include "xrCommon/xr_unordered_map.h"
#include "xrCommon/xr_smart_pointers.h"
#include <cstdint>
#include <functional>
#include <memory>

namespace xray::render::vulkan
{
class DeferredPass;
class RuntimeSlangCompiler;
enum class SurfaceMode : uint8_t;
enum class GameShaderStage : uint32_t
{
    Vertex = 0,
    Hull = 1,
    Domain = 2,
    Geometry = 3,
    Pixel = 4,
    Compute = 5
};

// Vulkan counterparts of legacy shader resources. A returned resource is
// borrowed until clear/reload/device teardown.
struct GameShaderResource
{
    xr_string name;
    xr_string entry_point;
    GameShaderStage stage{};
    uint32_t compile_flags{};
    xr_string precompiled_rejection;
    xr_vector<uint8_t> runtime_source;
    xr_vector<xr_string> runtime_defines;
    ShaderModule module;
    xr_vector<uint8_t> draw_code;
    std::array<ShaderModule, 2> uniform_modules;

    struct LinkedVertex
    {
        uint32_t mask, uniform_set;
        ShaderModule module;
    };

    xr_vector<LinkedVertex> linked_vertices;
    ShaderReflection reflection;
    uint64_t content_fingerprint{};
};

class GameShaderResources
{
public:
    using Source = std::function<bool(const xr_string&, xr_vector<uint8_t>&, xr_string&)>;
    using RuntimeCompile = std::function<bool(const xr_string&, GameShaderStage, pcstr, uint32_t, const Source&, const uint8_t*, size_t,
        const xr_vector<xr_string>&, xr_vector<uint8_t>&, xr_string&)>;
    bool linked_vertex(GameShaderResource* vs, const GameShaderResource* pixel, uint32_t uniform_set, VkShaderModule& module, xr_string& error);
    GameShaderResources();
    ~GameShaderResources();
    void configure(VkDevice device, const ShaderModuleDispatch& dispatch, Source source, bool geometry_supported = false, bool tessellation_supported = false,
        Source bundled_source = {}, RuntimeCompile runtime_compile = {});

    void set_engine_defines(const xr_vector<xr_string>& defines)
    {
        m_engine_defines = defines;
    }

    static bool merge_defines(const xr_vector<xr_string>& base, const xr_vector<xr_string>& overrides, xr_vector<xr_string>& result, xr_string& error);
    bool pipeline_defines(const xr_string& name, GameShaderStage stage, pcstr entry, const xr_vector<xr_string>& overrides, xr_vector<xr_string>& result,
        xr_string& error) const;
    bool shader(const xr_string& name, GameShaderStage stage, pcstr entry, uint32_t flags, GameShaderResource*& result, xr_string& error,
        const uint8_t* source_override = nullptr, size_t source_override_size = 0, bool force_runtime_compile = false,
        const xr_vector<xr_string>& defines = {});
    bool compute_pipeline(const xr_string& name, VkPipelineCache cache, VkPipelineLayout layout, PFN_vkCreateComputePipelines create,
        PFN_vkDestroyPipeline destroy, VkPipeline& result, xr_string& error, const VkSpecializationInfo* specialization = nullptr);
    bool pipeline(DeferredPass& pass, const xr_string& svs, const xr_string& sps, SurfaceMode mode, bool hud, bool skinned, xr_string& error,
        const xr_string& shs = {}, const xr_string& sds = {}, const xr_string& sgs = {}, const VkSpecializationInfo* vertex_specialization = nullptr,
        const VkSpecializationInfo* hull_specialization = nullptr, const VkSpecializationInfo* domain_specialization = nullptr,
        const VkSpecializationInfo* geometry_specialization = nullptr, const VkSpecializationInfo* pixel_specialization = nullptr,
        const xr_vector<xr_string>& defines = {}, uint64_t* variant_hash = nullptr);

    void clear()
    {
        m_pipeline_recipes.clear();
        m_resources.clear();
    }

    bool rebuild_pipelines(DeferredPass& pass, xr_string& error);
    void destroy();

    size_t size() const
    {
        return m_resources.size();
    }

    static bool canonical_name(const xr_string& name, GameShaderStage stage, xr_string& result, xr_string& error);
    static bool has_manifest_variant(const xr_string& name, GameShaderStage stage, pcstr entry);
    static bool stage_from_target(pcstr target, GameShaderStage& stage);

private:
    struct PipelineRecipe
    {
        xr_string vertex_name, fragment_name;
        VkShaderModule vertex{}, fragment{};
        SurfaceMode mode{};
        bool hud{}, skinned{};
        DeferredPass::GamePipelineStages stages;

        struct Specialization
        {
            xr_vector<VkSpecializationMapEntry> entries;
            xr_vector<uint8_t> bytes;
        };

        std::array<Specialization, 5> specialization;
        xr_vector<xr_string> defines;
        bool direct{};
    };

    VkDevice m_device{};
    ShaderModuleDispatch m_dispatch{};
    Source m_source;
    Source m_bundled_source;
    RuntimeCompile m_runtime_compile;
    xr_unique_ptr<RuntimeSlangCompiler> m_runtime_compiler;
    bool m_geometry_supported{};
    bool m_tessellation_supported{};
    xr_vector<xr_string> m_engine_defines;
    xr_unordered_map<xr_string, xr_unique_ptr<GameShaderResource>> m_resources;
    xr_unordered_map<xr_string, PipelineRecipe> m_pipeline_recipes;
};
} // namespace xray::render::vulkan
