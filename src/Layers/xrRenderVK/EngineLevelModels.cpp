#include "xrEngine/stdafx.h"
#include "xrCommon/xr_to_string.h"
#include "EngineLevelModels.h"
#include "Layers/xrRender/DetailFormat.h"
#include "xrCommon/xr_vector.h"
#include "xrCommon/xr_unordered_set.h"
#include "xrCommon/xr_allocator.h"

#include "Common/LevelStructure.hpp"
#include "xrCore/FMesh.hpp"
#include "xrCore/stream_reader.h"
#include "xrCore/lzhuf.h"
#include "xrEngine/defines.h"

#include <algorithm>
#include <memory>

namespace xray::render::vulkan
{
bool load_engine_detail_assets(DetailAssets& result, xr_string& error)
{
    if (!FS.exist("$level$", "level.details"))
    {
        result = {};
        error.clear();
        return true;
    }
    IReader* file = FS.r_open("$level$", "level.details");
    if (!file)
    {
        error = "cannot open level.details";
        return false;
    }
    using RENDER_NAMESPACE::DetailHeader;
    IReader* header = file->open_chunk(0);
    IReader* models = file->open_chunk(1);
    IReader* slots = file->open_chunk(2);
    bool valid = header && models && slots && header->length() == sizeof(DetailHeader);
    xr_vector<LevelBytes> objects;
    xr_vector<IReader*> object_readers;
    if (valid)
    {
        DetailHeader info;
        std::memcpy(&info, header->pointer(), sizeof(info));
        const u32 count = info.object_count();
        valid = info.version() == DETAIL_VERSION && count <= DETAIL_EMPTY_ID + 1;
        for (u32 id = 0; valid && id < count; ++id)
        {
            IReader* object = models->open_chunk(id);
            if (!object)
            {
                valid = false;
                break;
            }
            // The decoder needs stable payloads until every object has been
            // checked; retain the readers rather than borrowing closed chunks.
            objects.push_back({ static_cast<const u8*>(object->pointer()), object->length() });
            object_readers.push_back(object);
        }
    }
    if (!valid)
        error = "invalid level.details chunk table";
    else
        valid = decode_detail_assets({ static_cast<const u8*>(header->pointer()), header->length() }, objects,
            { static_cast<const u8*>(slots->pointer()), slots->length() }, result, error);
    for (IReader* reader : object_readers)
        reader->close();
    if (header)
        header->close();
    if (models)
        models->close();
    if (slots)
        slots->close();
    FS.r_close(file);
    if (!valid)
        error = "level.details: " + error;
    return valid;
}

namespace
{
void append_chunk(xr_vector<u8>& bytes, u32 id, const u8* data, size_t size);

void store_chunk_size(xr_vector<u8>& bytes, size_t payload, u32 size)
{
    for (unsigned i = 0; i < sizeof(size); ++i)
        bytes[payload - sizeof(size) + i] = static_cast<u8>(size >> (8 * i));
}

bool ordered_motion_chunks(IReader& motions, u32 clip_count)
{
    IReader table(motions.pointer(), motions.length());
    for (u32 expected = 0; expected <= clip_count; ++expected)
    {
        if (table.elapsed() < static_cast<intptr_t>(2 * sizeof(u32)))
            return false;
        const u32 id = table.r_u32();
        const u32 size = table.r_u32();
        if (id != expected || !size || size > static_cast<size_t>(table.elapsed()) || (!id && size != sizeof(u32)))
            return false;
        table.advance(size);
    }
    return table.eof();
}

bool normalize_chunks(IReader& reader, bool table, xr_vector<u8>& output, xr_string& error, unsigned depth)
{
    if (depth > 64 || reader.length() > 64 * 1024 * 1024)
    {
        error = "OGF chunk nesting or size limit exceeded";
        return false;
    }
    reader.rewind();
    xr_unordered_set<u32> seen;
    while (!reader.eof())
    {
        if (reader.elapsed() < 8)
        {
            error = "truncated OGF chunk header";
            return false;
        }
        const u32 encoded = reader.r_u32(), size = reader.r_u32();
        const u32 id = encoded & ~CFS_CompressMark;
        if (size > static_cast<size_t>(reader.elapsed()) || !seen.insert(id).second || ((encoded & CFS_CompressMark) && size < 4))
        {
            error = "invalid OGF chunk id=" + xr_to_string(id);
            return false;
        }
        const size_t end = reader.tell() + size;
        if (!size)
        {
            append_chunk(output, id, nullptr, 0);
            continue;
        }
        const auto free_decoded = [](u8* bytes)
        {
            xr_free(bytes);
        };
        std::unique_ptr<u8, decltype(free_decoded)> unpacked(nullptr, free_decoded);
        auto* body_data = static_cast<u8*>(reader.pointer());
        size_t body_size = size;
        if (encoded & CFS_CompressMark)
        {
            const u32 decoded_size = u32(body_data[0]) | (u32(body_data[1]) << 8) | (u32(body_data[2]) << 16) | (u32(body_data[3]) << 24);
            if (!decoded_size || decoded_size > 64 * 1024 * 1024)
            {
                error = "invalid compressed OGF size id=" + xr_to_string(id);
                return false;
            }
            u8* decoded = nullptr;
            size_t length = 0;
            // Use the engine codec, but check its result before constructing
            // a reader. IReader::open_chunk assumes decompression succeeds.
            const bool valid = _decompressLZ(&decoded, &length, body_data, size, 64 * 1024 * 1024);
            if (!valid || !decoded || length != decoded_size)
            {
                xr_free(decoded);
                error = "cannot decompress OGF chunk id=" + xr_to_string(id);
                return false;
            }
            unpacked.reset(decoded);
            body_data = unpacked.get();
            body_size = length;
        }
        const bool recursive = table || id == OGF_CHILDREN || id == OGF_FASTPATH;
        if (!recursive)
            append_chunk(output, id, body_data, body_size);
        else
        {
            append_chunk(output, id, nullptr, 0);
            const size_t payload = output.size();
            IReader body(body_data, body_size);
            if (!normalize_chunks(body, !table && id == OGF_CHILDREN, output, error, depth + 1))
            {
                error = "chunk id=" + xr_to_string(id) + " / " + error;
                return false;
            }
            if (output.size() - payload > UINT32_MAX)
            {
                error = "normalized OGF chunk exceeds format size";
                return false;
            }
            store_chunk_size(output, payload, static_cast<u32>(output.size() - payload));
        }
        reader.seek(end);
    }
    return true;
}

LevelGameProfile game_profile()
{
    return ShadowOfChernobylMode ? LevelGameProfile::SoC : ClearSkyMode ? LevelGameProfile::CS : LevelGameProfile::CoP;
}
} // namespace

bool normalize_engine_visual_chunks(IReader& reader, bool table, xr_vector<u8>& result, xr_string& error)
{
    const size_t position = reader.tell();
    xr_vector<u8> normalized;
    if (reader.length() <= 64 * 1024 * 1024)
        normalized.reserve(reader.length());
    const bool loaded = normalize_chunks(reader, table, normalized, error, 0);
    reader.seek(position);
    if (loaded)
    {
        result = std::move(normalized);
        error.clear();
    }
    return loaded;
}

bool load_engine_model_reader(IReader& reader, pcstr name, VisualRecord& result, xr_string& error)
{
    xr_vector<u8> bytes;
    if (normalize_engine_visual_chunks(reader, false, bytes, error) && parse_owned_ogf_visual(std::move(bytes), result, error))
        return true;
    error = xr_string(name && *name ? name : "<reader>.ogf") + " / OGF decode: " + error;
    return false;
}

bool load_engine_visual_catalog(IReader& level, xr_vector<VisualRecord>& result, xr_string& error)
{
    IReader* visuals = level.open_chunk(fsL_VISUALS);
    if (!visuals)
    {
        error = "level has no OGF visual table";
        return false;
    }
    xr_vector<u8> bytes;
    const bool loaded = normalize_engine_visual_chunks(*visuals, true, bytes, error) && parse_level_visuals({ bytes.data(), bytes.size() }, result, error);
    visuals->close();
    return loaded;
}

bool load_engine_model_visual(pcstr name, VisualRecord& result, xr_string& error)
{
    if (!name || !*name)
    {
        error = "model name is empty";
        return false;
    }
    string_path filename;
    if (strext(name))
        xr_strcpy(filename, name);
    else
        strconcat(sizeof(filename), filename, name, ".ogf");
    string_path path;
    if (!FS.exist(filename) && !FS.exist(path, "$level$", filename) && !FS.exist(path, "$game_meshes$", filename))
    {
        error = xr_string("model not found: ") + filename;
        return false;
    }
    IReader* reader = FS.r_open(FS.exist(filename) ? filename : path);
    if (!reader)
    {
        error = xr_string("model cannot be opened: ") + path;
        return false;
    }
    const bool loaded = load_engine_model_reader(*reader, filename, result, error);
    FS.r_close(reader);
    return loaded;
}

bool load_engine_model_geometry(pcstr name, IReader* source, ModelGeometry& result, xr_string& error)
{
    VisualRecord visual;
    if (source)
    {
        if (!load_engine_model_reader(*source, name, visual, error))
            return false;
    }
    else if (!load_engine_model_visual(name, visual, error))
        return false;
    if (decode_engine_model_geometry(visual, result, error))
        return true;
    error = xr_string(name && *name ? name : "<reader>.ogf") + " / " + error;
    return false;
}

namespace
{
bool decode_container_geometry(const VisualRecord& visual, pcstr geometry_name, ModelGeometry& result, xr_string& error)
{
    CStreamReader* geometry = FS.rs_open("$level$", geometry_name);
    if (!geometry)
    {
        error = xr_string("container-backed OGF needs ") + geometry_name;
        return false;
    }
    CStreamReader* vb = geometry->open_chunk(fsL_VB);
    CStreamReader* ib = geometry->open_chunk(fsL_IB);
    CStreamReader* swi = geometry->open_chunk(fsL_SWIS);
    bool loaded = false;
    LevelModel model;
    if (vb && ib)
    {
        xr_vector<u8> vb_bytes(vb->length()), ib_bytes(ib->length());
        vb->r(vb_bytes.data(), vb_bytes.size());
        ib->r(ib_bytes.data(), ib_bytes.size());
        xr_vector<u8> swi_bytes;
        if (swi)
        {
            swi_bytes.resize(swi->length());
            swi->r(swi_bytes.data(), swi_bytes.size());
        }
        loaded = load_container_model({ vb_bytes.data(), vb_bytes.size() }, { ib_bytes.data(), ib_bytes.size() }, visual, model, error,
            { swi_bytes.data(), swi_bytes.size() }, std::strcmp(geometry_name, "level.geomX") == 0);
    }
    else
        error = xr_string(geometry_name) + " has no vertex or index buffers";
    if (vb)
        vb->close();
    if (ib)
        ib->close();
    if (swi)
        swi->close();
    FS.r_close(geometry);
    if (!loaded)
        return false;
    ModelGeometry converted;
    converted.type = visual.type;
    converted.shader = visual.shader;
    converted.texture = visual.texture;
    converted.mode = SurfaceMode::Unresolved;
    converted.depth_only = model.depth_only;
    converted.indices = std::move(model.indices);
    converted.windows = std::move(model.windows);
    converted.vertices.reserve(model.vertices.size());
    for (const auto& vertex : model.vertices)
    {
        ModelVertex out;
        std::copy_n(vertex.position, 3, out.position);
        std::copy_n(vertex.normal, 3, out.normal);
        std::copy_n(vertex.uv, 2, out.uv);
        converted.vertices.push_back(out);
    }
    result = std::move(converted);
    error.clear();
    return true;
}

void append_chunk(xr_vector<u8>& bytes, u32 id, const u8* data, size_t size)
{
    for (u32 value : { id, static_cast<u32>(size) })
        for (unsigned i = 0; i < 4; ++i)
            bytes.push_back(static_cast<u8>(value >> (8 * i)));
    if (size)
        bytes.insert(bytes.end(), data, data + size);
}
} // namespace

bool decode_engine_model_geometry(const VisualRecord& visual, ModelGeometry& result, xr_string& error)
{
    ModelGeometry decoded;
    if (!decode_model_geometry(visual, decoded, error))
    {
        if ((visual.type != 0 && visual.type != 2 && visual.type != 7 && visual.type != 11) || visual.source.empty())
            return false;
        IReader source(const_cast<u8*>(visual.source.data()), visual.source.size());
        if (!source.find_chunk(OGF_GCONTAINER) || !decode_container_geometry(visual, "level.geom", decoded, error))
            return false;
    }
    if (visual.type == 0 || visual.type == 2)
    {
        IReader source(const_cast<u8*>(visual.source.data()), visual.source.size());
        IReader* fast = source.open_chunk(OGF_FASTPATH);
        if (fast)
        {
            const auto* fast_bytes = static_cast<const u8*>(fast->pointer());
            const size_t fast_size = fast->length();
            IReader* header = source.open_chunk(OGF_HEADER);
            if (!header || !fast->find_chunk(OGF_GCONTAINER) || (visual.type == 2 && !fast->find_chunk(OGF_SWIDATA)))
            {
                if (header)
                    header->close();
                fast->close();
                error = "progressive OGF fast path is missing its header, geometry or sliding windows";
                return false;
            }
            xr_vector<u8> nested;
            append_chunk(nested, OGF_HEADER, static_cast<const u8*>(header->pointer()), header->length());
            nested.insert(nested.end(), fast_bytes, fast_bytes + fast_size);
            header->close();
            fast->close();
            VisualRecord variant;
            if (!parse_owned_ogf_visual(std::move(nested), variant, error))
                return false;
            variant.texture = visual.texture;
            variant.shader = visual.shader;
            auto fast_geometry = std::allocate_shared<ModelGeometry>(xr_allocator<ModelGeometry>{});
            if (!decode_container_geometry(variant, "level.geomX", *fast_geometry, error))
            {
                Msg("! [renderer-vulkan] OGF visual type=%u shader='%s' file=level.geomX fast geometry unavailable: %s; fallback=embedded/level.geom regular "
                    "geometry",
                    visual.type, visual.shader.c_str(), error.c_str());
                error.clear();
            }
            else
                decoded.fast = std::move(fast_geometry);
        }
    }
    result = std::move(decoded);
    error.clear();
    return true;
}

bool load_engine_motion_files(const xr_string& pattern, xr_vector<MotionFile>& files, xr_string& error)
{
    xr_vector<xr_string> names;
    if (pattern.find('*') != xr_string::npos)
    {
        FS_FileSet found;
        FS.file_list(found, "$game_meshes$", FS_ListFiles, pattern.c_str());
        FS.file_list(found, "$level$", FS_ListFiles, pattern.c_str());
        for (const auto& entry : found)
            names.push_back(entry.name.c_str());
    }
    else
        names.push_back(pattern);

    xr_vector<MotionFile> loaded;
    for (const auto& name : names)
    {
        string_path filename;
        if (!FS.exist(filename, "$level$", name.c_str()) && !FS.exist(filename, "$game_meshes$", name.c_str()))
        {
            error = "motion file not found: " + name;
            return false;
        }
        IReader* reader = FS.r_open(filename);
        if (!reader)
        {
            error = "motion file cannot be opened: " + name;
            return false;
        }
        IReader* params = reader->open_chunk(OGF_S_SMPARAMS);
        IReader* motions = reader->open_chunk(OGF_S_MOTIONS);
        xr_vector<u8> bytes;
        if (params && motions && params->length() <= UINT32_MAX)
        {
            IReader* count = motions->open_chunk(0);
            if (count && count->length() == sizeof(u32))
            {
                const auto* count_data = static_cast<const u8*>(count->pointer());
                const u32 clip_count = count->r_u32();
                if (clip_count > 0 && clip_count < 0x3fff)
                {
                    if (params->length() <= bytes.max_size() - 4 * sizeof(u32) && motions->length() <= bytes.max_size() - 4 * sizeof(u32) - params->length())
                        bytes.reserve(params->length() + motions->length() + 4 * sizeof(u32));
                    append_chunk(bytes, OGF_S_SMPARAMS, static_cast<const u8*>(params->pointer()), params->length());
                    motions->rewind();
                    if (motions->length() <= UINT32_MAX && ordered_motion_chunks(*motions, clip_count))
                        append_chunk(bytes, OGF_S_MOTIONS, static_cast<const u8*>(motions->pointer()), motions->length());
                    else
                    {
                        append_chunk(bytes, OGF_S_MOTIONS, nullptr, 0);
                        const size_t payload = bytes.size();
                        append_chunk(bytes, 0, count_data, count->length());
                        bool valid = true;
                        for (u32 i = 1; i <= clip_count; ++i)
                        {
                            IReader* clip = motions->open_chunk(i);
                            if (!clip || clip->length() > UINT32_MAX)
                                valid = false;
                            else
                                append_chunk(bytes, i, static_cast<const u8*>(clip->pointer()), clip->length());
                            if (clip)
                                clip->close();
                            if (!valid)
                                break;
                        }
                        if (valid && bytes.size() - payload <= UINT32_MAX)
                            store_chunk_size(bytes, payload, static_cast<u32>(bytes.size() - payload));
                        else
                            bytes.clear();
                    }
                }
            }
            if (count)
                count->close();
        }
        if (params)
            params->close();
        if (motions)
            motions->close();
        FS.r_close(reader);
        if (bytes.empty())
        {
            error = "motion file is missing parameters or clips: " + name;
            return false;
        }
        loaded.emplace_back(name, std::move(bytes));
    }
    if (loaded.empty())
    {
        error = "motion file not found: " + pattern;
        return false;
    }
    files = std::move(loaded);
    error.clear();
    return true;
}

bool load_engine_level_models(IReader& level, LevelModelData& result, xr_string& error)
{
    error.clear();
    const auto profile = game_profile();
    IReader* header = level.open_chunk(fsL_HEADER);
    const bool valid = validate_level_header(profile, header ? LevelBytes{ static_cast<const u8*>(header->pointer()), header->length() } : LevelBytes{}, error);
    if (header)
        header->close();
    if (!valid)
        return false;
    IReader* shaders = level.open_chunk(fsL_SHADERS);
    IReader* visuals = level.open_chunk(fsL_VISUALS);
    if (!shaders || !visuals)
    {
        error = xr_string(level_profile_name(profile)) + " $level$/level / shader/visual table: missing chunk";
        if (shaders)
            shaders->close();
        if (visuals)
            visuals->close();
        return false;
    }
    CStreamReader* geometry = FS.rs_open("$level$", "level.geom");
    if (!geometry)
    {
        shaders->close();
        visuals->close();
        error = xr_string(level_profile_name(profile)) + " $level$/level.geom / VFS open: missing resource";
        return false;
    }
    CStreamReader* vb = geometry->open_chunk(fsL_VB);
    CStreamReader* ib = geometry->open_chunk(fsL_IB);
    CStreamReader* swi = geometry->open_chunk(fsL_SWIS);
    if (!vb || !ib)
        error = "level.geom is missing vertex or index chunks";
    else
    {
        // Stream reader mappings can remap on advance; own the bytes before
        // decoding and let the engine handle archive/decompression semantics.
        xr_vector<u8> vb_bytes(vb->length()), ib_bytes(ib->length());
        vb->r(vb_bytes.data(), vb_bytes.size());
        ib->r(ib_bytes.data(), ib_bytes.size());
        xr_vector<u8> swi_bytes;
        if (swi)
        {
            swi_bytes.resize(swi->length());
            swi->r(swi_bytes.data(), swi_bytes.size());
        }
        // Use the original geometry for depth on address-constrained builds.
        CStreamReader* fast = sizeof(void*) == 4 ? nullptr : FS.rs_open("$level$", "level.geomX");
        xr_vector<u8> fast_vb_bytes, fast_ib_bytes;
        bool missing_fast_chunks = false;
        if (fast)
        {
            CStreamReader* fast_vb = fast->open_chunk(fsL_VB);
            CStreamReader* fast_ib = fast->open_chunk(fsL_IB);
            if (fast_vb && fast_ib)
            {
                fast_vb_bytes.resize(fast_vb->length());
                fast_ib_bytes.resize(fast_ib->length());
                fast_vb->r(fast_vb_bytes.data(), fast_vb_bytes.size());
                fast_ib->r(fast_ib_bytes.data(), fast_ib_bytes.size());
            }
            else
                missing_fast_chunks = true;
            if (fast_vb)
                fast_vb->close();
            if (fast_ib)
                fast_ib->close();
            FS.r_close(fast);
        }
        xr_vector<u8> visual_bytes;
        if (error.empty() && normalize_engine_visual_chunks(*visuals, true, visual_bytes, error))
        {
            bool skipped_fast_geometry = false;
            xr_string fast_fallback_reason;
            load_level_models({ static_cast<const u8*>(shaders->pointer()), shaders->length() }, { vb_bytes.data(), vb_bytes.size() },
                { ib_bytes.data(), ib_bytes.size() }, { visual_bytes.data(), visual_bytes.size() }, result, error,
                fast_vb_bytes.empty() ? LevelBytes{} : LevelBytes{ fast_vb_bytes.data(), fast_vb_bytes.size() },
                fast_ib_bytes.empty() ? LevelBytes{} : LevelBytes{ fast_ib_bytes.data(), fast_ib_bytes.size() }, { swi_bytes.data(), swi_bytes.size() },
                &skipped_fast_geometry, &fast_fallback_reason);
            if (error.empty())
                result.profile = profile;
            if (skipped_fast_geometry)
                Msg("! [renderer-vulkan] profile=%s resource=$level$/level.geomX fallback=level.geom reason='%s'", level_profile_name(profile),
                    fast_fallback_reason.c_str());
            else if (missing_fast_chunks && error.empty())
                Msg("! [renderer-vulkan] profile=%s resource=$level$/level.geomX fallback=level.geom reason='missing vertex and/or index chunk'",
                    level_profile_name(profile));
            Msg("[renderer-vulkan] level.decode complete models=%zu visuals=%zu error='%s'", result.models.size(), result.visuals.size(), error.c_str());
        }
    }
    Msg("[renderer-vulkan] level.decode closing geometry streams");
    if (vb)
        vb->close();
    if (ib)
        ib->close();
    if (swi)
        swi->close();
    FS.r_close(geometry);
    shaders->close();
    visuals->close();
    Msg("[renderer-vulkan] level.decode streams closed");
    if (!error.empty())
        error = xr_string(level_profile_name(profile)) + " $level$/level[.geom/.geomX] / resource decode: " + error;
    return error.empty();
}

bool load_engine_level_visibility(IReader& level, LevelModelData& result, xr_string& error)
{
    IReader* portals_chunk = level.open_chunk(fsL_PORTALS);
    IReader* sectors_chunk = level.open_chunk(fsL_SECTORS);
    if (!portals_chunk || !sectors_chunk)
    {
        if (portals_chunk)
            portals_chunk->close();
        if (sectors_chunk)
            sectors_chunk->close();
        error = "level has no complete portal and sector tables";
        return false;
    }
    const bool parsed = parse_level_visibility({ static_cast<const u8*>(portals_chunk->pointer()), portals_chunk->length() },
        { static_cast<const u8*>(sectors_chunk->pointer()), sectors_chunk->length() }, result, error);
    portals_chunk->close();
    sectors_chunk->close();
    return parsed;
}
} // namespace xray::render::vulkan
