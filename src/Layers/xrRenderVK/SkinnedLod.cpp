#include "SkinnedLod.h"
#include "xrCommon/xr_vector.h"
#include <meshoptimizer.h>

#include <algorithm>
#include <cmath>
#include <limits>

namespace xray::render::vulkan
{
namespace
{
bool can_merge_skin(const ModelVertex& a, const ModelVertex& b, size_t links)
{
    const auto dominant_bone = [links](const ModelVertex& v)
    {
        return v.bones[std::max_element(v.weights, v.weights + links) - v.weights];
    };
    if (dominant_bone(a) != dominant_bone(b))
        return false;
    float overlap = 0.f;
    for (size_t i = 0; i < links; ++i)
    {
        const uint16_t bone = a.bones[i];
        if (std::find(a.bones, a.bones + i, bone) != a.bones + i)
            continue;
        float weight_a = 0.f, weight_b = 0.f;
        for (size_t j = 0; j < links; ++j)
        {
            if (a.bones[j] == bone)
                weight_a += a.weights[j];
            if (b.bones[j] == bone)
                weight_b += b.weights[j];
        }
        overlap += std::min(weight_a, weight_b);
    }
    return overlap >= .75f;
}
} // namespace

SkinnedLodWindows append_skinned_lod_windows(ModelGeometry& mesh)
{
    SkinnedLodWindows windows{};
    const size_t count = mesh.indices.size();
    const size_t links = mesh.skin_weights;
    if ((mesh.type != 4 && mesh.type != 5) ||
        links < 1 ||
        links > 4 ||
        mesh.depth_only ||
        !mesh.windows.empty() ||
        mesh.vertices.empty() ||
        count < 900 ||
        count % 3 != 0 ||
        count > std::numeric_limits<uint32_t>::max() / 3)
        return windows;

    xr_vector<std::array<float, 5>> attributes;
    attributes.reserve(mesh.vertices.size());
    for (const auto& v : mesh.vertices)
    {
        if (!std::all_of(v.position, v.position + 3,
                [](float value)
                {
                    return std::isfinite(value);
                }))
            return windows;
        const std::array<float, 5> attribute{ v.normal[0], v.normal[1], v.normal[2], v.uv[0], v.uv[1] };
        if (!std::all_of(attribute.begin(), attribute.end(),
                [](float value)
                {
                    return std::isfinite(value);
                }))
            return windows;
        attributes.push_back(attribute);
    }

    xr_vector<unsigned char> locked(mesh.vertices.size());
    for (size_t i = 0; i < count; i += 3)
    {
        const uint32_t* triangle = mesh.indices.data() + i;
        for (size_t edge = 0; edge < 3; ++edge)
        {
            const uint32_t a = triangle[edge];
            const uint32_t b = triangle[(edge + 1) % 3];
            if (a >= mesh.vertices.size() || b >= mesh.vertices.size())
                return windows;
            if (!can_merge_skin(mesh.vertices[a], mesh.vertices[b], links))
                locked[a] = locked[b] = meshopt_SimplifyVertex_Lock;
        }
    }

    constexpr float attribute_weights[]{ .5f, .5f, .5f, .5f, .5f };
    constexpr size_t target_percent[]{ 60, 35 };
    constexpr float error_limit[]{ .008f, .015f };
    xr_vector<uint32_t> reduced(count);
    size_t previous = count;
    for (size_t i = 0; i < windows.size(); ++i)
    {
        const size_t target = (count / 3 * target_percent[i] / 100) * 3;
        const size_t size = meshopt_simplifyWithAttributes(reduced.data(), mesh.indices.data(), count, mesh.vertices.front().position, mesh.vertices.size(),
            sizeof(ModelVertex), attributes.front().data(), sizeof(attributes.front()), attribute_weights, attributes.front().size(), locked.data(), target,
            error_limit[i], meshopt_SimplifyLockBorder);
        if (!size || size >= previous - previous / 10)
            continue;
        windows[i] = { static_cast<uint32_t>(mesh.indices.size()), static_cast<uint32_t>(size), 0 };
        mesh.indices.insert(mesh.indices.end(), reduced.begin(), reduced.begin() + size);
        previous = size;
    }
    return windows;
}

SlideWindow select_skinned_lod_window(const SkinnedLodWindows& windows, float lod)
{
    if (!std::isfinite(lod))
        return {};
    if (lod <= .05f && windows[1].index_count)
        return windows[1];
    if (lod <= .20f)
        return windows[0];
    return {};
}
} // namespace xray::render::vulkan
