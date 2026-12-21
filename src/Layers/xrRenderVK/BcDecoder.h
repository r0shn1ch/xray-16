#pragma once

#include <cstddef>
#include <cstdint>

namespace xray::render::vulkan
{
// Decodes one BC6H block into sixteen RGB half-float texels. destination_pitch
// is the number of uint16_t elements between rows and must be at least 12.
void decode_bc6h_block(const uint8_t* source, uint16_t* destination, int destination_pitch, bool is_signed);

// Expands one 16-byte BC7 block into a 4x4 RGBA8 block. The destination
// pitch is expressed in bytes and must accommodate four RGBA pixels.
void decode_bc7_block(const uint8_t* source, uint8_t* destination, size_t destination_pitch);
} // namespace xray::render::vulkan
