#pragma once

#include "GameShaderResources.h"
#include "xrCommon/xr_string.h"
#include "xrCommon/xr_vector.h"
#include "xrCommon/xr_smart_pointers.h"
#include <memory>

namespace xray::render::vulkan
{
// Runtime HLSL-to-SPIR-V compilation for game shaders that do not have a
// matching precompiled module. Includes are resolved through the same game
// shader VFS used by the renderer.
class RuntimeSlangCompiler
{
public:
    explicit RuntimeSlangCompiler(uint32_t api_version = VK_API_VERSION_1_1);
    ~RuntimeSlangCompiler();
    RuntimeSlangCompiler(const RuntimeSlangCompiler&) = delete;
    RuntimeSlangCompiler& operator=(const RuntimeSlangCompiler&) = delete;

    bool compile(const xr_string& path, GameShaderStage stage, pcstr entry, uint32_t flags, const GameShaderResources::Source& source,
        const uint8_t* source_override, size_t source_override_size, const xr_vector<xr_string>& defines, xr_vector<uint8_t>& spirv, xr_string& error);

private:
    struct Impl;
    xr_unique_ptr<Impl> m_impl;
    [[maybe_unused]] cpcstr m_profile;
};
} // namespace xray::render::vulkan
