#include "Common/Common.hpp"
#include "xrCommon/xr_string.h"
#include "xrCore/xrCore.h"
#include "xrCore/FMesh.hpp"
#include "xrCore/FS.h"
#include "xrCore/Animation/Motion.hpp"
#include "Layers/xrRender/KinematicAnimatedDefs.h"
#include "SkeletonMotions.h"
#include "SkeletonBones.h"
#include "xrCommon/xr_vector.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <limits>
#include <string_view>

namespace xray::render::vulkan
{
namespace
{
constexpr size_t MAX_MOTIONS = 0x3ffe, MAX_FRAMES = 100000;

struct Cursor
{
    LevelBytes bytes;
    size_t at{};

    bool take(size_t size, const uint8_t*& out)
    {
        if (size > bytes.size - at)
            return false;
        out = bytes.data + at;
        at += size;
        return true;
    }

    bool skip(size_t size)
    {
        const uint8_t* ignored;
        return take(size, ignored);
    }

    bool u8(uint8_t& value)
    {
        const uint8_t* p;
        if (!take(1, p))
            return false;
        value = *p;
        return true;
    }

    bool u16(uint16_t& value)
    {
        const uint8_t* p;
        if (!take(2, p))
            return false;
        value = uint16_t(p[0]) | (uint16_t(p[1]) << 8);
        return true;
    }

    bool u32(uint32_t& value)
    {
        const uint8_t* p;
        if (!take(4, p))
            return false;
        value = uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
        return true;
    }

    template <class Key, size_t components>
    bool keys(size_t count, xr_vector<std::array<Key, components>>& result)
    {
        constexpr size_t stride = sizeof(Key) * components;
        const uint8_t* payload;
        if (count > (bytes.size - at) / stride || !take(count * stride, payload))
            return false;
        static_assert(sizeof(std::array<Key, components>) == stride);
        result.resize(count);
#if defined(_WIN32) || (defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
        if (count)
            std::memcpy(result.data(), payload, count * stride);
#else
        for (auto& key : result)
            for (auto& component : key)
            {
                if constexpr (sizeof(Key) == 1)
                    component = static_cast<Key>(*payload++);
                else
                {
                    component = static_cast<Key>(uint16_t(payload[0]) | (uint16_t(payload[1]) << 8));
                    payload += sizeof(Key);
                }
            }
#endif
        return true;
    }

    bool f32(float& value)
    {
        uint32_t bits;
        if (!u32(bits))
            return false;
        std::memcpy(&value, &bits, sizeof(value));
        return std::isfinite(value);
    }

    bool vec3(std::array<float, 3>& value)
    {
        return f32(value[0]) && f32(value[1]) && f32(value[2]);
    }

    bool string_z(xr_string& value)
    {
        const size_t start = at;
        while (at < bytes.size && bytes.data[at])
            ++at;
        if (at == bytes.size || at - start >= 256)
            return false;
        value.assign(reinterpret_cast<pcstr>(bytes.data + start), at - start);
        ++at;
        return true;
    }

    bool string_line(xr_string& value)
    {
        const size_t start = at;
        while (at < bytes.size && bytes.data[at] != '\r' && bytes.data[at] != '\n')
            ++at;
        if (at == bytes.size || at - start >= 256)
            return false;
        value.assign(reinterpret_cast<pcstr>(bytes.data + start), at - start);
        while (at < bytes.size && (bytes.data[at] == '\r' || bytes.data[at] == '\n'))
            ++at;
        return true;
    }

    bool done() const
    {
        return at == bytes.size;
    }
};

bool find_chunk(LevelBytes bytes, uint32_t wanted, LevelBytes& found)
{
    if (!bytes.data || bytes.size > 64 * 1024 * 1024)
        return false;
    Cursor cursor{ bytes };
    while (!cursor.done())
    {
        uint32_t id, size;
        if (!cursor.u32(id) || !cursor.u32(size) || (id & CFS_CompressMark) || size > bytes.size - cursor.at)
            return false;
        if (id == wanted)
        {
            found = { bytes.data + cursor.at, size };
            return true;
        }
        cursor.skip(size);
    }
    return true;
}

void lowercase(xr_string& value)
{
    std::transform(value.begin(), value.end(), value.begin(),
        [](unsigned char c)
        {
            return static_cast<char>(std::tolower(c));
        });
}

bool read_params(LevelBytes bytes, const xr_vector<xr_string>& bones, MotionSlot& slot, xr_vector<uint16_t>& remap)
{
    Cursor r{ bytes };
    uint16_t version, part_count;
    if (!r.u16(version) || version > xrOGF_SMParamsVersion || !r.u16(part_count) || part_count > MAX_PARTS)
        return false;
    remap.assign(bones.size(), UINT16_MAX);
    for (uint16_t p = 0; p < part_count; ++p)
    {
        xr_string name;
        uint16_t count;
        if (!r.string_z(name) || !r.u16(count) || count > bones.size())
            return false;
        lowercase(name);
        slot.partition_names.push_back(std::move(name));
        auto& part = slot.partitions.emplace_back();
        for (uint16_t i = 0; i < count; ++i)
        {
            xr_string bone;
            uint32_t index;
            if (!r.string_z(bone) || !r.u32(index) || index >= bones.size() || remap[index] != UINT16_MAX)
                return false;
            lowercase(bone);
            auto it = std::find(bones.begin(), bones.end(), bone);
            if (it == bones.end())
                return false;
            auto id = static_cast<uint16_t>(it - bones.begin());
            if (std::find(remap.begin(), remap.end(), id) != remap.end())
                return false;
            remap[index] = id;
            part.push_back(id);
        }
    }
    if (std::find(remap.begin(), remap.end(), UINT16_MAX) != remap.end())
        return false;
    uint16_t count;
    if (!r.u16(count) || count > MAX_MOTIONS)
        return false;
    slot.definitions.reserve(count);
    for (uint16_t i = 0; i < count; ++i)
    {
        MotionDefinition def;
        if (!r.string_z(def.name) || def.name.empty() || !r.u32(def.flags) || !r.u16(def.bone_or_part) || !r.u16(def.motion))
            return false;
        lowercase(def.name);
        if (def.bone_or_part != UINT16_MAX && ((def.flags & esmFX) ? def.bone_or_part >= bones.size() : def.bone_or_part >= slot.partitions.size()))
            return false;
        for (auto& param : def.parameters)
            if (!r.f32(param))
                return false;
        if (version >= 4)
        {
            uint32_t marks;
            if (!r.u32(marks) || marks > r.bytes.size - r.at)
                return false;
            for (uint32_t j = 0; j < marks; ++j)
            {
                MotionMark mark;
                uint32_t intervals;
                if (!r.string_line(mark.name) || !r.u32(intervals) || intervals > (r.bytes.size - r.at) / 8)
                    return false;
                for (uint32_t k = 0; k < intervals; ++k)
                {
                    std::array<float, 2> interval;
                    if (!r.f32(interval[0]) || !r.f32(interval[1]) || interval[0] > interval[1])
                        return false;
                    mark.intervals.push_back(interval);
                }
                def.marks.push_back(std::move(mark));
            }
        }
        slot.definitions.push_back(std::move(def));
    }
    if (!r.done())
        return false;

    // Clip indices depend on file order. Sort only the normalized names.
    xr_vector<std::string_view> names;
    names.reserve(slot.definitions.size());
    for (const auto& def : slot.definitions)
        names.emplace_back(def.name);
    std::sort(names.begin(), names.end());
    return std::adjacent_find(names.begin(), names.end()) == names.end();
}

bool read_motions(LevelBytes bytes, const xr_vector<uint16_t>& remap, MotionSlot& slot)
{
    LevelBytes count_bytes;
    if (!find_chunk(bytes, 0, count_bytes) || count_bytes.size != 4)
        return false;
    Cursor header{ count_bytes };
    uint32_t count;
    if (!header.u32(count) || !count || count > MAX_MOTIONS || count != slot.definitions.size())
        return false;
    for (const auto& definition : slot.definitions)
        if (definition.motion >= count)
            return false;
    slot.clips.reserve(count);
    // OMF tracks are normally in chunk ID order. Keep the general lookup
    // for files that store clips in a different order.
    Cursor next_chunk{ bytes };
    bool ordered = next_chunk.skip(8 + count_bytes.size) && count_bytes.data == bytes.data + 8;
    for (uint32_t m = 0; m < count; ++m)
    {
        LevelBytes data;
        if (ordered)
        {
            uint32_t id, size;
            const uint8_t* payload;
            ordered = next_chunk.u32(id) && next_chunk.u32(size) && id == m + 1 && next_chunk.take(size, payload);
            if (ordered)
                data = { payload, size };
        }
        if (!ordered && (!find_chunk(bytes, m + 1, data) || !data.data))
            return false;
        Cursor r{ data };
        MotionClip clip;
        if (!r.string_z(clip.name) || !r.u32(clip.frames) || !clip.frames || clip.frames > MAX_FRAMES)
            return false;
        lowercase(clip.name);
        // Definition lookup indices follow the named motion chunks. The
        // definition's separate motion field selects its playback track.
        if (slot.definitions[m].name != clip.name)
            return false;
        clip.bones.resize(remap.size());
        for (uint16_t id : remap)
        {
            auto& motion = clip.bones[id];
            if (!r.u8(motion.flags) || (motion.flags & ~uint8_t(flTKeyPresent | flRKeyAbsent | flTKey16IsBit)))
                return false;
            const bool constant_rotation = (motion.flags & flRKeyAbsent) != 0;
            const size_t rotations = constant_rotation ? 1 : clip.frames;
            if (!constant_rotation)
            {
                uint32_t crc;
                if (!r.u32(crc))
                    return false;
            }
            if (!r.keys(rotations, motion.rotations))
                return false;
            if (motion.flags & flTKeyPresent)
            {
                uint32_t crc;
                if (!r.u32(crc))
                    return false;
                const bool wide = (motion.flags & flTKey16IsBit) != 0;
                const bool loaded = wide ? r.keys(clip.frames, motion.translations16) : r.keys(clip.frames, motion.translations8);
                if (!loaded)
                    return false;
                if (!r.vec3(motion.translation_size))
                    return false;
            }
            if (!r.vec3(motion.translation_init))
                return false;
        }
        if (!r.done())
            return false;
        slot.clips.push_back(std::move(clip));
    }
    return true;
}

bool read_slot(LevelBytes bytes, const xr_vector<xr_string>& bones, MotionSlot& slot, xr_string& error)
{
    LevelBytes params, motions;
    if (!find_chunk(bytes, OGF_S_SMPARAMS, params) || !find_chunk(bytes, OGF_S_MOTIONS, motions) || !params.data || !motions.data)
    {
        error = "motion source has no valid parameters or clip chunks";
        return false;
    }
    xr_vector<uint16_t> remap;
    if (!read_params(params, bones, slot, remap) || !read_motions(motions, remap, slot))
    {
        error = "motion source has invalid partitions, definitions or tracks: " + slot.source;
        return false;
    }
    return true;
}
} // namespace

xr_string motion_reference_key(LevelBytes ogf, const xr_vector<xr_string>& bones)
{
    LevelBytes refs{}, refs2{};
    if (!find_chunk(ogf, OGF_S_MOTION_REFS, refs) || !find_chunk(ogf, OGF_S_MOTION_REFS2, refs2) || !!refs.data == !!refs2.data)
        return {};
    // Track remapping depends on bone order. Embedded motions are model-specific.
    xr_string key(1, refs.data ? 19 : 24);
    for (const auto& bone : bones)
    {
        key.append(bone);
        key.push_back('\0');
    }
    key.push_back('\0');
    const auto source = refs.data ? refs : refs2;
    key.append(reinterpret_cast<pcstr>(source.data), source.size);
    return key;
}

bool parse_skeleton_motions(LevelBytes ogf, const xr_vector<xr_string>& bone_names, const xr_string& model_name, const MotionResolver& resolve,
    xr_vector<MotionSlot>& result, xr_string& error)
{
    if (!ogf.data || bone_names.empty())
    {
        error = "motion source has no skeleton";
        return false;
    }
    if (bone_names.size() > MAX_VULKAN_SKELETON_BONES)
    {
        error = "motion skeleton exceeds the Vulkan bone limit";
        return false;
    }
    LevelBytes refs, refs2;
    if (!find_chunk(ogf, OGF_S_MOTION_REFS, refs) || !find_chunk(ogf, OGF_S_MOTION_REFS2, refs2) || (refs.data && refs2.data))
    {
        error = "motion references are invalid";
        return false;
    }
    xr_vector<MotionSlot> parsed;
    if (refs.data || refs2.data)
    {
        xr_vector<xr_string> names;
        Cursor r{ refs.data ? refs : refs2 };
        if (refs.data)
        {
            xr_string list;
            if (!r.string_z(list) || !r.done())
            {
                error = "legacy motion reference list is truncated";
                return false;
            }
            size_t start = 0;
            while (start < list.size())
            {
                size_t end = list.find(',', start);
                if (end == xr_string::npos)
                    end = list.size();
                const auto first = list.find_first_not_of(" \t", start);
                const auto last = list.find_last_not_of(" \t", end - 1);
                if (first == xr_string::npos || first >= end)
                {
                    error = "empty motion reference";
                    return false;
                }
                names.push_back(list.substr(first, last - first + 1));
                start = end + 1;
            }
        }
        else
        {
            uint32_t count;
            if (!r.u32(count) || !count || count >= MAX_ANIM_SLOT)
            {
                error = "motion reference count is invalid";
                return false;
            }
            for (uint32_t i = 0; i < count; ++i)
            {
                xr_string name;
                if (!r.string_z(name) || name.empty())
                {
                    error = "motion reference is truncated";
                    return false;
                }
                names.push_back(std::move(name));
            }
            if (!r.done())
            {
                error = "motion references have trailing data";
                return false;
            }
        }
        if (names.empty() || !resolve)
        {
            error = "motion references have no resolver";
            return false;
        }
        for (auto& name : names)
        {
            lowercase(name);
            if (name.size() < 4 || name.compare(name.size() - 4, 4, ".omf") != 0)
                name += ".omf";
            xr_vector<MotionFile> files;
            if (!resolve(name, files, error) || files.empty())
            {
                if (error.empty())
                    error = "motion reference not found: " + name;
                return false;
            }
            for (auto& file : files)
            {
                if (parsed.size() + 1 >= MAX_ANIM_SLOT)
                {
                    error = "too many motion slots";
                    return false;
                }
                MotionSlot slot;
                slot.source = file.first;
                if (!read_slot({ file.second.data(), file.second.size() }, bone_names, slot, error))
                    return false;
                // The resolver owns this buffer. Transfer it for the legacy
                // decoder instead of allocating and copying the entire OMF.
                slot.raw = std::move(file.second);
                parsed.push_back(std::move(slot));
            }
        }
    }
    else
    {
        MotionSlot slot;
        slot.source = model_name;
        if (!read_slot(ogf, bone_names, slot, error))
            return false;
        // Embedded OGF bytes belong to the caller and cannot be moved.
        slot.raw.assign(ogf.data, ogf.data + ogf.size);
        parsed.push_back(std::move(slot));
    }
    result = std::move(parsed);
    error.clear();
    return true;
}
} // namespace xray::render::vulkan
