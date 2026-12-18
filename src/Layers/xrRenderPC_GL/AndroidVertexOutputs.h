#pragma once

#include <string_view>

namespace xray::render::gles
{
// In ES 3.10 without shader_io_blocks gl_Position is available implicitly.
// Keep unfamiliar declarations intact so mods never silently lose outputs.
inline size_t implicit_vertex_block_size(std::string_view source, bool volumetric)
{
    size_t pos = 0;
    auto match = [&](std::string_view token)
    {
        const auto start = source.find_first_not_of(" \t\r\n", pos);
        if (start == std::string_view::npos || source.substr(start, token.size()) != token)
            return false;
        pos = start + token.size();
        return true;
    };

    if (!match("out") || !match("gl_PerVertex") || !match("{") || !match("vec4") ||
        !match("gl_Position") || !match(";"))
        return 0;

    // The stock volumetric vertex shader guards its clip writes with !GL_ES.
    if (volumetric && match("float") &&
        !(match("gl_ClipDistance") && match("[") && match("6") && match("]") && match(";")))
        return 0;

    return match("}") && match(";") ? pos : 0;
}
} // namespace xray::render::gles
