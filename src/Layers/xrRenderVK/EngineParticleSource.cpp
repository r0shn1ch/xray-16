#include "xrEngine/stdafx.h"
#include "xrCommon/xr_string.h"
#include "EngineParticleSource.h"
#include "xrCommon/xr_vector.h"

namespace xray::render::vulkan
{
namespace
{
void particle_chunk(xr_vector<u8>& out, u32 id, const void* data, size_t size)
{
    for (unsigned shift = 0; shift < 32; shift += 8)
        out.push_back(u8(id >> shift));
    for (unsigned shift = 0; shift < 32; shift += 8)
        out.push_back(u8(size >> shift));
    if (size)
    {
        const auto* bytes = static_cast<const u8*>(data);
        out.insert(out.end(), bytes, bytes + size);
    }
}

bool copy_editor_chunks(IReader& source, unsigned depth, xr_vector<u8>& result)
{
    if (source.length() > EDITOR_LIBRARY_LIMIT)
        return false;
    source.rewind();
    while (source.elapsed())
    {
        if (source.elapsed() < 8)
            return false;
        const u32 id = source.r_u32();
        const u32 size = source.r_u32();
        if (size > static_cast<size_t>(source.elapsed()))
            return false;
        if (id & CFS_CompressMark)
        {
            if (size < 4)
                return false;
            const auto* header = static_cast<const u8*>(source.pointer());
            const u32 decoded = u32(header[0]) | u32(header[1]) << 8 | u32(header[2]) << 16 | u32(header[3]) << 24;
            if (!decoded || decoded > EDITOR_LIBRARY_LIMIT)
                return false;
        }
        source.advance(size);
    }

    u32 tagged_id{};
    for (IReader* child = source.open_chunk_iterator(tagged_id); child; child = source.open_chunk_iterator(tagged_id, child))
    {
        const u32 id = tagged_id & ~CFS_CompressMark;
        xr_vector<u8> descendants;
        const bool container = (depth == 0 && (id == 3 || id == 4)) || depth == 1;
        if (container && !copy_editor_chunks(*child, depth + 1, descendants))
        {
            child->close();
            return false;
        }
        const size_t size = container ? descendants.size() : child->length();
        if (result.size() > EDITOR_LIBRARY_LIMIT - 8 || size > EDITOR_LIBRARY_LIMIT - 8 - result.size())
        {
            child->close();
            return false;
        }
        particle_chunk(result, id, container ? descendants.data() : child->pointer(), size);
    }
    return true;
}
} // namespace

bool editable_particle_library_bytes(IReader& source, xr_vector<u8>& bytes, xr_string& error)
{
    xr_vector<u8> expanded;
    if (!copy_editor_chunks(source, 0, expanded))
    {
        error = "invalid or oversized particle library";
        return false;
    }
    bytes = std::move(expanded);
    error.clear();
    return true;
}

// IReader::open_chunk transparently decompresses CFS_CompressMark chunks.
// Reassemble only the particle library fields used by the portable decoder.
xr_vector<u8> particle_library_bytes(IReader& source)
{
    xr_vector<u8> library;
    if (IReader* version = source.open_chunk(1))
    {
        particle_chunk(library, 1, version->pointer(), version->length());
        version->close();
    }
    for (u32 kind : { 3u, 4u })
    {
        IReader* container = source.open_chunk(kind);
        if (!container)
            continue;
        xr_vector<u8> definitions;
        // Particle effect records store optional fields above the small
        // sequential range too: collision, velocity scale and path alignment
        // use their PED_CHUNK_* ids (0x21, 0x22 and 0x25). Preserve those
        // fields while rebuilding the portable chunk table.
        for (u32 index = 0; index < 100000; ++index)
        {
            IReader* definition = container->open_chunk(index);
            if (!definition)
                break;
            xr_vector<u8> fields;
            const auto append_field = [&](u32 field)
            {
                if (IReader* value = definition->open_chunk(field))
                {
                    particle_chunk(fields, field, value->pointer(), value->length());
                    value->close();
                }
            };
            if (kind == 3)
                for (u32 field : PARTICLE_EFFECT_CHUNK_IDS)
                    append_field(field);
            else
                for (u32 field : PARTICLE_GROUP_CHUNK_IDS)
                    append_field(field);
            particle_chunk(definitions, index, fields.data(), fields.size());
            definition->close();
        }
        particle_chunk(library, kind, definitions.data(), definitions.size());
        container->close();
    }
    return library;
}
} // namespace xray::render::vulkan
