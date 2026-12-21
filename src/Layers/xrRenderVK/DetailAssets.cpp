#include "Common/Common.hpp"
#include "xrCore/xrCore.h"
#include "Layers/xrRender/DetailFormat.h"
#include "DetailAssets.h"
#include "xrCommon/xr_string.h"
#include "DetailWind.h"
#include "xrCommon/xr_vector.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace xray::render::vulkan
{
namespace
{
uint32_t word(const uint8_t* data)
{
    return uint32_t(data[0]) | uint32_t(data[1]) << 8 | uint32_t(data[2]) << 16 | uint32_t(data[3]) << 24;
}

float scalar(const uint8_t* data)
{
    const uint32_t bits = word(data);
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

bool name(LevelBytes bytes, size_t& offset, xr_string& value)
{
    const size_t begin = offset;
    while (offset < bytes.size && bytes.data[offset])
        ++offset;
    if (offset == bytes.size || offset - begin > 255)
        return false;
    value.assign(reinterpret_cast<pcstr>(bytes.data + begin), offset - begin);
    ++offset;
    return !value.empty();
}
} // namespace

bool decode_detail_prototype(LevelBytes source, DetailPrototype& output)
{
    if (!source.data || source.size < 2)
        return false;
    size_t offset = 0;
    DetailPrototype item;
    if (!name(source, offset, item.shader) || !name(source, offset, item.texture) || offset > source.size || source.size - offset < 20)
        return false;
    item.flags = word(source.data + offset);
    item.min_scale = scalar(source.data + offset + 4);
    item.max_scale = scalar(source.data + offset + 8);
    const uint32_t vertex_count = word(source.data + offset + 12);
    const uint32_t index_count = word(source.data + offset + 16);
    offset += 20;
    if (!std::isfinite(item.min_scale) ||
        !std::isfinite(item.max_scale) ||
        item.min_scale < 0 ||
        item.max_scale <= 0 ||
        item.max_scale < item.min_scale ||
        !vertex_count ||
        vertex_count > 65535 ||
        !index_count ||
        index_count % 3 ||
        index_count > 3'000'000 ||
        source.size - offset != size_t(vertex_count) * 20 + size_t(index_count) * 2)
        return false;
    item.vertices.resize(vertex_count);
    for (size_t i = 0; i < vertex_count; ++i)
    {
        auto& vertex = item.vertices[i];
        const uint8_t* p = source.data + offset + 20 * i;
        for (int axis = 0; axis < 3; ++axis)
            vertex.position[axis] = scalar(p + 4 * axis);
        vertex.uv[0] = scalar(p + 12);
        vertex.uv[1] = scalar(p + 16);
        vertex.normal[1] = 1.f;
        for (float coord : vertex.position)
            if (!std::isfinite(coord))
                return false;
        for (float coord : vertex.uv)
            if (!std::isfinite(coord))
                return false;
    }
    float minimum_y = item.vertices.front().position[1], maximum_y = minimum_y;
    for (const auto& vertex : item.vertices)
    {
        minimum_y = std::min(minimum_y, vertex.position[1]);
        maximum_y = std::max(maximum_y, vertex.position[1]);
    }
    const float height = maximum_y - minimum_y;
    if (!std::isfinite(height))
        return false;
    for (auto& vertex : item.vertices)
    {
        vertex.lightmap_uv[0] = detail_wind_weight(vertex.position[1], height, item.flags);
        if (!std::isfinite(vertex.position[1] * vertex.lightmap_uv[0]))
            return false;
    }
    offset += size_t(vertex_count) * 20;
    item.indices.reserve(index_count);
    for (size_t i = 0; i < index_count; ++i)
    {
        const uint32_t index = uint32_t(source.data[offset + 2 * i]) | uint32_t(source.data[offset + 2 * i + 1]) << 8;
        if (index >= vertex_count)
            return false;
        item.indices.push_back(index);
    }
    output = std::move(item);
    return true;
}

bool decode_detail_assets(LevelBytes header, const xr_vector<LevelBytes>& objects, LevelBytes slots, DetailAssets& result, xr_string& error)
{
    DetailAssets loaded;
    using RENDER_NAMESPACE::DetailHeader;
    using RENDER_NAMESPACE::DetailSlot;
    DetailHeader info;
    if (!header.data || header.size != sizeof(info) || !slots.data)
        goto invalid;
    std::memcpy(&info, header.data, sizeof(info));
    if (info.version() != DETAIL_VERSION || info.object_count() != objects.size() || objects.size() > DetailSlot::ID_Empty + 1)
        goto invalid;
    loaded.offset_x = static_cast<s32>(info.x_offs());
    loaded.offset_z = static_cast<s32>(info.z_offs());
    loaded.width = info.x_size();
    loaded.height = info.z_size();
    if (loaded.offset_x < -1'000'000 ||
        loaded.offset_x > 1'000'000 ||
        loaded.offset_z < -1'000'000 ||
        loaded.offset_z > 1'000'000 ||
        !loaded.width ||
        !loaded.height ||
        uint64_t(loaded.width) * loaded.height > 2'000'000 ||
        slots.size != uint64_t(loaded.width) * loaded.height * sizeof(DetailSlot))
        goto invalid;
    loaded.prototypes.resize(objects.size());
    for (size_t i = 0; i < objects.size(); ++i)
        if (!decode_detail_prototype(objects[i], loaded.prototypes[i]))
            goto invalid;
    loaded.cells.reserve(size_t(loaded.width) * loaded.height);
    for (size_t i = 0; i < size_t(loaded.width) * loaded.height; ++i)
    {
        DetailSlot slot;
        std::memcpy(&slot, slots.data + sizeof(slot) * i, sizeof(slot));
        DetailCell cell;
        cell.ground = slot.r_ybase();
        cell.height = slot.r_yheight();
        cell.baked_hemisphere = static_cast<u8>(slot.c_hemi);
        for (u32 n = 0; n < cell.ids.size(); ++n)
        {
            cell.ids[n] = slot.r_id(n);
            const auto& palette = slot.palette[n];
            cell.palette[n] = { u8(palette.a0), u8(palette.a1), u8(palette.a2), u8(palette.a3) };
            if (cell.ids[n] != DetailSlot::ID_Empty && cell.ids[n] >= objects.size())
                goto invalid;
        }
        loaded.cells.push_back(cell);
    }
    result = std::move(loaded);
    error.clear();
    return true;
invalid:
    error = "invalid level.details header, prototype or slot database";
    return false;
}
} // namespace xray::render::vulkan
