#include "src/Layers/xrRenderVK/DdsTexture.h"
#include "xrCommon/xr_string.h"
#include "src/Layers/xrRenderVK/ForwardProjection.h"
#include "src/Layers/xrRenderVK/TextureMip.h"
#include "src/Layers/xrRenderVK/DdsDecodeWorker.h"
#include "xrCommon/xr_vector.h"
#include "xrCommon/xr_smart_pointers.h"
#include <gli/texture.hpp>
#include <gli/save_dds.hpp>
#include <vector>
#include <gli/convert.hpp>
#include <array>
#include <cassert>
#include <cstring>
#include <cstdio>
using namespace xray::render::vulkan;

namespace
{
void set32(xr_vector<char>& bytes, size_t offset, uint32_t value)
{
    for (unsigned i = 0; i < 4; ++i)
        bytes[offset + i] = static_cast<char>(value >> (8 * i));
}

xr_vector<char> legacy_dds(uint32_t flags, uint32_t bits, uint32_t red, uint32_t green, uint32_t blue, uint32_t alpha, const xr_vector<uint8_t>& pixels)
{
    xr_vector<char> bytes(128 + pixels.size());
    std::memcpy(bytes.data(), "DDS ", 4);
    set32(bytes, 4, 124);
    set32(bytes, 8, 0x100fu);
    set32(bytes, 12, 1);
    set32(bytes, 16, static_cast<uint32_t>(pixels.size() * 8 / bits));
    set32(bytes, 76, 32);
    set32(bytes, 80, flags);
    set32(bytes, 88, bits);
    set32(bytes, 92, red);
    set32(bytes, 96, green);
    set32(bytes, 100, blue);
    set32(bytes, 104, alpha);
    std::memcpy(bytes.data() + 128, pixels.data(), pixels.size());
    return bytes;
}

std::array<uint8_t, 16> solid_bc7_mode6(uint8_t red, uint8_t green, uint8_t blue, uint8_t alpha)
{
    assert(!(red & 1) && !(green & 1) && !(blue & 1) && !(alpha & 1));
    std::array<uint8_t, 16> block{};
    unsigned bit = 0;
    auto write = [&](uint32_t value, unsigned count)
    {
        for (unsigned i = 0; i < count; ++i, ++bit)
            block[bit / 8] |= uint8_t(((value >> i) & 1u) << (bit % 8));
    };
    write(1u << 6, 7); // Mode 6 prefix.
    for (const uint8_t component : { red, red, green, green, blue, blue, alpha, alpha })
        write(component >> 1, 7);
    write(0, 2); // One P-bit per endpoint; all selected components are even.
    write(0, 3); // Fix-up texel has one fewer index bit.
    for (unsigned i = 1; i < 16; ++i)
        write(0, 4);
    assert(bit == 128);
    return block;
}
} // namespace

int main()
{
    {
        DdsTexture first;
        first.format = VK_FORMAT_B8G8R8A8_UNORM;
        first.extent = { 2, 1, 1 };
        first.mip_levels = 2;
        first.pixels = { 0, 0, 32, 255, 0, 0, 224, 255, 0, 0, 128, 255 };
        VkBufferImageCopy copy{};
        copy.imageExtent = first.extent;
        first.copies.push_back(copy);
        copy.imageExtent.width = 1;
        copy.bufferOffset = 8;
        first.copies.push_back(copy);
        DdsTexture second;
        second.format = VK_FORMAT_R8G8B8A8_SRGB;
        second.extent = { 1, 1, 1 };
        second.pixels = { 128, 64, 32, 255 };
        second.mip_levels = 1;
        copy.bufferOffset = 0;
        second.copies.push_back(copy);
        DdsTexture array;
        assert(make_forward_projection({ first, second }, array));
        assert(array.format == VK_FORMAT_R8_UNORM && array.layers == 2 && array.mip_levels == 2);
        assert(array.copies.size() == 4 && array.copies[2].imageSubresource.baseArrayLayer == 1);
        assert(array.pixels[0] == 32 && array.pixels[1] == 224 && array.pixels[4] == 128);
        assert(array.pixels[8] == 55 && array.pixels[9] == 55 && array.pixels[12] == 55);
        assert(make_forward_projection({ first }, array) && array.layers == 2 && array.pixels[8] == 32);
        first.pixels.pop_back();
        assert(!make_forward_projection({ first }, array));
        assert(!make_forward_projection({}, array));
    }
    {
        const auto owner = std::this_thread::get_id();
        const auto file = legacy_dds(0x40, 24, 0xff0000, 0x00ff00, 0x0000ff, 0, { 0x30, 0x20, 0x10 });
        unsigned released = 0;
        auto pin = [&]
        {
            return xr_shared_ptr<const void>(file.data(),
                [&](const void*)
                {
                    assert(std::this_thread::get_id() == owner);
                    ++released;
                });
        };
        {
            DdsDecodeWorker worker;
            assert(DdsDecodeWorker::fits(DdsDecodeWorker::max_input));
            assert(!DdsDecodeWorker::fits(DdsDecodeWorker::max_input + 1));
            assert(!DdsDecodeWorker::fits(0));
            assert(!worker.discard_ready());
            DdsDecodeWorker::Result result;
            assert(worker.submit({ "a", pin(), file.size(), true }));
            assert(!worker.take("b", result));
            assert(!worker.submit({ "second", pin(), file.size(), true }));
            assert(worker.take("a", result) && result.ok && released == 2);
            DdsTexture expected;
            xr_string error;
            assert(decode_dds(file.data(), file.size(), true, expected, error));
            assert(result.texture.pixels == expected.pixels && result.texture.format == expected.format);
            assert(worker.submit({ "b", pin(), 3, false }));
            assert(worker.take("b", result) && !result.ok && !result.error.empty());
            assert(worker.submit({ "same.dds|1", pin(), file.size(), false }));
            assert(!worker.take("same.dds|2", result));
        }
        assert(released == 4);
        {
            DdsDecodeWorker replacement;
            DdsDecodeWorker::Result result;
            assert(replacement.submit({ "same.dds|2", pin(), 3, true }));
            assert(!replacement.take("same.dds|1", result));
            assert(replacement.take("same.dds|2", result) && !result.ok && result.texture.pixels.empty());
        }
        assert(released == 5);
    }
    // BC7 is uploaded without conversion when textureCompressionBC is
    // available and expanded to RGBA8 otherwise. Exercise partial blocks too.
    for (const bool srgb : { false, true })
    {
        const auto format = srgb ? gli::FORMAT_RGBA_BP_SRGB_BLOCK16 : gli::FORMAT_RGBA_BP_UNORM_BLOCK16;
        gli::texture input(gli::TARGET_2D, format, { 3, 2, 1 }, 1, 1, 1);
        const auto block = solid_bc7_mode6(64, 128, 192, 254);
        assert(input.size() == block.size());
        std::memcpy(input.data(), block.data(), block.size());
        std::vector<char> file;
        assert(gli::save_dds(input, file));

        DdsTexture native;
        xr_string error;
        assert(decode_dds(file.data(), file.size(), true, native, error));
        assert(native.format == (srgb ? VK_FORMAT_BC7_SRGB_BLOCK : VK_FORMAT_BC7_UNORM_BLOCK));
        assert(native.extent.width == 3 && native.extent.height == 2 && native.pixels.size() == 16);
        assert(!std::memcmp(native.pixels.data(), block.data(), block.size()));

        DdsTexture fallback;
        assert(decode_dds(file.data(), file.size(), false, fallback, error));
        assert(fallback.format == (srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM));
        assert(fallback.pixels.size() == 3 * 2 * 4);
        for (size_t pixel = 0; pixel < 6; ++pixel)
            assert(!std::memcmp(fallback.pixels.data() + pixel * 4, std::array<uint8_t, 4>{ 64, 128, 192, 254 }.data(), 4));
        assert(!decode_dds(file.data(), file.size() - 1, false, fallback, error));
    }

    // Compare complete BC fallback payloads against the independent texel
    // conversion path, including small/partial blocks, faces and mip tails.
    for (unsigned dimension : { 7u, 8u })
        for (bool cube : { false, true })
            for (auto unorm : { gli::FORMAT_RGBA_DXT1_UNORM_BLOCK8, gli::FORMAT_RGBA_DXT3_UNORM_BLOCK16, gli::FORMAT_RGBA_DXT5_UNORM_BLOCK16 })
                for (bool srgb : { false, true })
                {
                    const auto format = gli::format(int(unorm) + (srgb ? 1 : 0));
                    gli::texture input(cube ? gli::TARGET_CUBE : gli::TARGET_2D, format, { int(dimension), int(dimension), 1 }, 1, cube ? 6 : 1, 3);
                    auto* bytes = static_cast<uint8_t*>(input.data());
                    uint32_t random = 357;
                    for (size_t i = 0; i < input.size(); ++i)
                    {
                        random = random * 1664525 + 1013904223;
                        bytes[i] = uint8_t(random >> 24);
                    }
                    std::vector<char> file;
                    assert(gli::save_dds(input, file));
                    DdsTexture decoded;
                    xr_string error;
                    if (!decode_dds(file.data(), file.size(), false, decoded, error))
                    {
                        std::fprintf(stderr, "BC fixture cube=%d format=%d bytes=%zu: %s\n", cube, int(format), file.size(), error.c_str());
                        assert(false);
                    }
                    // Compressed sRGB blocks hold the same encoded bytes as UNORM.
                    // Decode palettes without adding another sRGB encoding operation.
                    for (const auto& copy : decoded.copies)
                    {
                        const auto level = copy.imageSubresource.mipLevel, face = copy.imageSubresource.baseArrayLayer;
                        // GLI's per-texel path rounds block strides down for NPOT. Use
                        // an equivalent padded source to compare every visible texel.
                        const size_t w = copy.imageExtent.width, h = copy.imageExtent.height;
                        const size_t pw = (w + 3) / 4 * 4, ph = (h + 3) / 4 * 4;
                        gli::texture padded(gli::TARGET_2D, unorm, { int(pw), int(ph), 1 }, 1, 1, 1);
                        assert(padded.size() == input.size(level));
                        std::memcpy(padded.data(), input.data(0, face, level), input.size(level));
                        const auto reference = gli::convert(gli::texture2d(padded), gli::FORMAT_RGBA8_UNORM_PACK8);
                        const auto* expected = static_cast<const uint8_t*>(reference.data());
                        const auto* actual = decoded.pixels.data() + copy.bufferOffset;
                        for (size_t y = 0; y < h; ++y)
                            for (size_t x = 0; x < w; ++x)
                                for (size_t c = 0; c < 4; ++c)
                                    assert(actual[(y * w + x) * 4 + c] == expected[(y * pw + x) * 4 + c]);
                        assert(decoded.format == (srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM));
                    }
                }
    for (bool cube : { false, true })
        for (auto format : { gli::FORMAT_RGBA8_UNORM_PACK8, gli::FORMAT_RGBA8_SRGB_PACK8, gli::FORMAT_BGRA8_UNORM_PACK8, gli::FORMAT_RGBA_DXT5_UNORM_BLOCK16,
                 gli::FORMAT_RGBA_DXT5_SRGB_BLOCK16 })
        {
            gli::texture original(cube ? gli::TARGET_CUBE : gli::TARGET_2D, format, { 8, 8, 1 }, 1, cube ? 6 : 1, 4);
            for (size_t face = 0; face < original.faces(); ++face)
                for (size_t level = 0; level < 4; ++level)
                    std::memset(original.data(0, face, level), int(face * 16 + level), original.size(level));
            std::vector<char> bytes;
            assert(gli::save_dds(original, bytes));
            DdsTexture decoded;
            xr_string error;
            assert(decode_dds(bytes.data(), bytes.size(), true, decoded, error));
            assert(decoded.cube == cube && decoded.mip_levels == 4 && decoded.layers == original.faces());
            assert(decoded.copies.size() == original.faces() * 4);
            for (const auto& copy : decoded.copies)
            {
                const auto level = copy.imageSubresource.mipLevel, face = copy.imageSubresource.baseArrayLayer;
                assert(!std::memcmp(decoded.pixels.data() + copy.bufferOffset, original.data(0, face, level), original.size(level)));
            }
            DdsTexture reduced;
            assert(decode_dds(bytes.data(), bytes.size(), true, reduced, error, 2));
            DdsTexture menu_lod;
            assert(decode_dds(bytes.data(), bytes.size(), true, menu_lod, error, 0, 1));
            assert(menu_lod.source_width == 8 && menu_lod.first_mip == (cube ? 0u : 1u));
            assert(menu_lod.extent.width == (cube ? 8u : 4u) && menu_lod.mip_levels == (cube ? 4u : 3u));
            assert(reduced.extent.width == (cube ? 8u : 2u) && reduced.mip_levels == (cube ? 4u : 2u));
            for (const auto& copy : reduced.copies)
            {
                const unsigned mip = copy.imageSubresource.mipLevel + (cube ? 0 : 2);
                const unsigned face = copy.imageSubresource.baseArrayLayer;
                assert(!std::memcmp(reduced.pixels.data() + copy.bufferOffset, original.data(0, face, mip), original.size(mip)));
            }
            assert(decode_dds(bytes.data(), bytes.size(), false, reduced, error, 2));
            assert(reduced.extent.width == (cube ? 8u : 2u) && reduced.mip_levels == (cube ? 4u : 2u));
            assert(!decode_dds(bytes.data(), bytes.size() - 1, true, decoded, error));
            if (format == gli::FORMAT_RGBA_DXT5_UNORM_BLOCK16 || format == gli::FORMAT_RGBA_DXT5_SRGB_BLOCK16)
            {
                assert(decode_dds(bytes.data(), bytes.size(), false, decoded, error));
                assert(decoded.format == (format == gli::FORMAT_RGBA_DXT5_SRGB_BLOCK16 ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM));
                assert(decoded.copies.size() == original.faces() * 4);
            }
        }
    for (const auto& sample : { legacy_dds(0x41, 16, 0x0f00, 0x00f0, 0x000f, 0xf000, { 0x0f, 0xf0 }),
             legacy_dds(0x40, 16, 0xf800, 0x07e0, 0x001f, 0, { 0x00, 0xf8 }), legacy_dds(0x40, 24, 0xff0000, 0x00ff00, 0x0000ff, 0, { 0x30, 0x20, 0x10 }),
             legacy_dds(0x2, 8, 0, 0, 0, 0xff, { 0x80 }), legacy_dds(0x20000, 8, 0xff, 0, 0, 0, { 0x80 }) })
    {
        DdsTexture decoded;
        xr_string error;
        assert(decode_dds(sample.data(), sample.size(), true, decoded, error));
        assert(decoded.format == VK_FORMAT_R8G8B8A8_UNORM && decoded.copies.size() == 1);
        assert(decoded.pixels.size() == 4);
        assert(!decode_dds(sample.data(), sample.size() - 1, true, decoded, error));
    }
    // Real-sized BC fallback: trimming happens before expansion to RGBA.
    gli::texture large(gli::TARGET_2D, gli::FORMAT_RGBA_DXT5_UNORM_BLOCK16, { 1024, 1024, 1 }, 1, 1, 11);
    std::memset(large.data(), 0, large.size());
    std::vector<char> large_bytes;
    assert(gli::save_dds(large, large_bytes));
    DdsTexture large_full, large_small;
    xr_string large_error;
    assert(decode_dds(large_bytes.data(), large_bytes.size(), false, large_full, large_error));
    assert(decode_dds(large_bytes.data(), large_bytes.size(), false, large_small, large_error, 256));
    assert(large_small.extent.width == 256 && large_small.mip_levels == 9);
    assert(large_small.pixels.size() * 15 < large_full.pixels.size());
    assert(large_small.source_width == 1024 && large_small.source_height == 1024 && large_small.first_mip == 2);
    {
        const MipChain full{
            1024, 1024, { 0, 11 }
        };
        MipDemand moving;
        moving.reset(full.resident);
        assert(moving.trim_first(full, 0) == 0);
        moving.include(full, 0, 1000, MipRole::Color);
        const auto period = MipDemand::WINDOW;
        for (uint32_t frame = 1; frame < 2 * period; ++frame)
        {
            moving.include(full, frame, 120 + frame % 3, MipRole::Color);
            assert(!moving.trim_first(full, frame));
        }
        moving.include(full, 2 * period, 120, MipRole::Color);
        assert(moving.requested.first == 3 && moving.trim_first(full, 2 * period) == 2);
        const MipChain trimmed{
            1024, 1024, { 2, 11 }
        };
        for (uint32_t frame = 2 * period + 1; frame < 4 * period; ++frame)
        {
            moving.include(trimmed, frame, 126 + frame % 5, MipRole::Color);
            assert(moving.prefetch_first(trimmed) >= trimmed.resident.first);
            assert(moving.trim_first(trimmed, frame) == trimmed.resident.first);
        }
        moving.include(trimmed, 4 * period, 224, MipRole::Color);
        assert(moving.prefetch_first(trimmed) == 1);
        assert(moving.trim_first(trimmed, 4 * period) == 2);
        assert(moving.trim_first(trimmed, 6 * period) == 3);
        moving.include(trimmed, 6 * period + 1, 900, MipRole::Color);
        assert(!moving.prefetch_first(trimmed));
        moving.pin();
        assert(moving.trim_first(trimmed, 20 * period) == trimmed.resident.first);
    }
    {
        // The projected footprint will cross the current 256px level next
        // frame. Start decoding before the current demand crosses that edge.
        MipDemand demand;
        demand.reset({ 0, 11 });
        const MipChain live{
            1024, 1024, { 2, 11 }
        };
        demand.include(live, 100, 160, MipRole::Color);
        assert(demand.prefetch_first(live) == 2);
        demand.include(live, 101, 240, MipRole::Color);
        assert(demand.requested.first == 2 && demand.prefetch_first(live) == 1);
        DdsDecodeWorker worker;
        const auto key = xr_string("stone|generation=1");
        auto bytes = xr_shared_ptr<const void>(large_bytes.data(), [](const void*) {});
        const auto job = DdsDecodeWorker::Job{ key, bytes, large_bytes.size(), false, 0, demand.prefetch_first(live) };
        assert(worker.submit(job));
        DdsDecodeWorker::Result ready;
        assert(!worker.take("stone|generation=2", ready, false));
        for (unsigned repeat = 0; repeat < 16; ++repeat)
            assert(!worker.submit(job));
        while (!worker.take(key, ready, false))
            std::this_thread::yield();
        assert(ready.ok && ready.texture.first_mip == 1 && ready.texture.mip_levels == 10);
        assert(ready.texture.extent.width == 512 && large_small.extent.width == 256);
        assert(!worker.take(key, ready, false));
        demand.include(live, 103, 250, MipRole::Color);
        assert(demand.prefetch_first(live) == 2);
        demand.include(live, 104, 512, MipRole::Color);
        assert(demand.prefetch_first(live) == 0);
        demand.reset({ 1, 11 });
        demand.include(live, 105, 256, MipRole::Color);
        demand.include(live, 106, UINT32_MAX, MipRole::Fixed);
        assert(demand.prefetch_first(live) == 1);
    }
    {
        const MipChain chain{
            1024, 1024, { 4, 11 }
        };
        MipDemand demand;
        demand.reset({ 2, 11 });
        demand.include(chain, 10, 32, MipRole::Lightmap);
        assert(demand.requested.first == 5 && demand.requested.end == 11);
        demand.include(chain, 10, 100, MipRole::Color);
        demand.include(chain, 10, 16, MipRole::Lightmap);
        assert(demand.requested.first == 3 && demand.pixels == 100 && chain.resident.first == 4);
        demand.include(chain, 11, 16, MipRole::Color);
        assert(demand.requested.first == 6 && demand.pixels == 16);
        demand.include(chain, 11, 16, MipRole::Surface);
        assert(demand.requested.first == 2);
        demand.include(chain, 12, 4096, MipRole::Color);
        assert(demand.requested.first == 2);
        demand.include(chain, 13, 0, MipRole::Color);
        assert(demand.frame == 12);
        demand.include(chain, 13, 1, MipRole::Fixed);
        assert(demand.requested.first == 2);
        float mvp[16]{ 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1 };
        float center[3]{};
        assert(mip_screen_span(center, .25f, mvp, 1024, 512) == 256);
        center[0] = 1;
        assert(mip_screen_span(center, .25f, mvp, 1024, 512) == 128);
        center[0] = 2;
        assert(!mip_screen_span(center, .25f, mvp, 1024, 512));
        mvp[15] = 0;
        assert(mip_screen_span(center, .25f, mvp, 1024, 512) == UINT32_MAX);
    }
    {
        for (const char* name :
            { "UI\\hud", "Fonts/letters", "map/level", "$user$screen", "ed/ed_dummy_bump", "particles/smoke", "fx/rain", "trees/OAK_ATLAS", "lmap#1" })
            assert(fixed_mip_source(name, true, false, false, 1));
        assert(!fixed_mip_source("act/coat", true, false, false, 1));
        assert(fixed_mip_source("act/coat", false, false, false, 1));
        assert(fixed_mip_source("act/coat", true, true, false, 1));
        assert(fixed_mip_source("act/coat", true, false, true, 1));
        assert(fixed_mip_source("act/coat", true, false, false, 6));
        MipDemand shared;
        const MipChain source{
            1024, 1024, { 0, 11 }
        };
        shared.reset(source.resident);
        assert(shared.replaceable());
        shared.include(source, 1, 16, MipRole::Color);
        assert(shared.requested.first == 6);
        // A second consumer registers the same texture as an alpha mask or
        // UI atlas after a request has already been made by the world.
        shared.pin();
        assert(!shared.replaceable() && shared.requested.first == 0);
        shared.include(source, 2, 1, MipRole::Color);
        assert(shared.requested.first == 0 && shared.requested.end == 11);
        shared.reset({ 2, 11 });
        shared.include(source, 3, 32, MipRole::Lightmap);
        assert(!shared.replaceable() && shared.requested.first == 2 && shared.requested.end == 11);
        MipDemand single;
        single.reset({ 3, 4 });
        assert(!single.replaceable());
    }
    auto font = legacy_dds(0x2, 8, 0, 0, 0, 0xff, { 0x80 });
    DdsTexture decoded;
    xr_string error;
    assert(decode_dds(font.data(), font.size(), true, decoded, error));
    assert((decoded.pixels == xr_vector<uint8_t>{ 255, 255, 255, 128 }));
    auto rgb565 = legacy_dds(0x40, 16, 0xf800, 0x07e0, 0x001f, 0, { 0x00, 0xf8 });
    assert(decode_dds(rgb565.data(), rgb565.size(), true, decoded, error));
    assert((decoded.pixels == xr_vector<uint8_t>{ 255, 0, 0, 255 }));
    auto padded = legacy_dds(0x20000, 8, 0xff, 0, 0, 0, { 10, 20, 30, 0 });
    set32(padded, 16, 3);
    assert(decode_dds(padded.data(), padded.size(), true, decoded, error));
    assert(decoded.pixels.size() == 12 && decoded.pixels[0] == 10 && decoded.pixels[8] == 30);
    set32(rgb565, 104, 0xf800); // Overlapping color and alpha masks are invalid.
    assert(!decode_dds(rgb565.data(), rgb565.size(), true, decoded, error));
}
