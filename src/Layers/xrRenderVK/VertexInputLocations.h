#pragma once

#include "ShaderReflection.h"

namespace xray::render::vulkan::vertex_inputs
{
// The built-in passes use fixed vertex interfaces. vulkan_shader_reflection
// checks these against the embedded modules whenever the shaders change.
constexpr uint32_t location(uint32_t index) { return 1u << index; }
constexpr uint32_t Reflection = location(0) | location(1) | location(2);
constexpr uint32_t ReflectionSkin = Reflection | location(3) | location(4);
constexpr uint32_t GBuffer = Reflection | location(7) | location(8);
constexpr uint32_t Shadow = location(0) | location(2) | location(11);
constexpr uint32_t ShadowSkin = location(0) | location(2) | location(3) | location(4);
constexpr uint32_t Distortion = location(0) | location(2) | location(6);

inline uint32_t declared(const ShaderReflection& shader)
{
    // Keep the entire layout if any location cannot be represented.
    if (!shader.interface_complete || shader.stage != 0)
        return UINT32_MAX;
    uint32_t mask = 0;
    for (const auto& input : shader.inputs)
    {
        if (input.location >= 32 || !input.type_known || input.width > 32)
            return UINT32_MAX;
        mask |= location(input.location);
    }
    return mask;
}
}
