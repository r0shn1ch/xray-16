#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <vector>

namespace xray::render::vulkan
{
// Scoped to one recording. Mesh storage is immutable until GpuModel::destroy.
// IKinematics has no monotonic pose revision. Compare the actual bone bits,
// including on hash collisions, independently of the TLAS instance transform.
struct ModelRayKey
{
    const void* model{};
    const void* skeleton{};
    const void* geometry{};
    size_t meshes{};
    uint32_t slot{};
    std::vector<float> pose;

    bool operator==(const ModelRayKey& other) const
    {
        return model == other.model && skeleton == other.skeleton && geometry == other.geometry &&
            meshes == other.meshes && slot == other.slot && pose.size() == other.pose.size() &&
            (pose.empty() || !std::memcmp(pose.data(), other.pose.data(), pose.size() * sizeof(float)));
    }

    struct Hash
    {
        size_t operator()(const ModelRayKey& key) const
        {
            size_t value = std::hash<const void*>{}(key.model);
            const auto mix = [&](size_t word) { value = (value ^ word) * 16777619u; };
            mix(std::hash<const void*>{}(key.skeleton));
            mix(std::hash<const void*>{}(key.geometry));
            mix(key.meshes);
            mix(key.slot);
            for (const float& component : key.pose)
            {
                uint32_t bits;
                std::memcpy(&bits, &component, sizeof(bits));
                mix(bits);
            }
            return value;
        }
    };
};
}
