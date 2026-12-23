#pragma once

#include "xrCommon/xr_vector.h"
#include "xrCommon/xr_unordered_map.h"
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <utility>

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
    xr_vector<float> pose;

    bool operator==(const ModelRayKey& other) const
    {
        return model == other.model &&
            skeleton == other.skeleton &&
            geometry == other.geometry &&
            meshes == other.meshes &&
            slot == other.slot &&
            pose.size() == other.pose.size() &&
            (pose.empty() || !std::memcmp(pose.data(), other.pose.data(), pose.size() * sizeof(float)));
    }

    struct Hash
    {
        size_t operator()(const ModelRayKey& key) const
        {
            size_t value = std::hash<const void*>{}(key.model);
            const auto mix = [&](size_t word)
            {
                value = (value ^ word) * 16777619u;
            };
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

// Each recording owns its lookup. A hit copies immutable geometry metadata
// into a fresh TLAS instance without touching vertex buffers or the BLAS.
class ModelRayRecording
{
    struct Prepared
    {
        size_t batch, matrix, count;
    };

    xr_unordered_map<ModelRayKey, Prepared, ModelRayKey::Hash> m_prepared;

public:
    template <class Transform, class Batch, class Matrix, class Prepare>
    bool append(ModelRayKey& key, const Transform& world, xr_vector<Batch>& batches, xr_vector<Matrix>& matrices, bool& refit, Prepare prepare)
    {
        const auto found = m_prepared.find(key);
        if (found != m_prepared.end())
        {
            const auto& source = found->second;
            auto batch = batches[source.batch];
            batch.transform = world;
            batches.push_back(std::move(batch));
            for (size_t i = 0; i < source.count; ++i)
                matrices.push_back(matrices[source.matrix + i]);
            return true;
        }

        Batch batch;
        xr_vector<Matrix> material;
        bool updated = false;
        if (!prepare(batch, material, updated))
            return false;
        if (batch.geometries.empty())
            return true;
        batch.transform = world;
        refit |= updated;
        m_prepared.emplace(std::move(key), Prepared{ batches.size(), matrices.size(), material.size() });
        matrices.insert(matrices.end(), material.begin(), material.end());
        batches.push_back(std::move(batch));
        return true;
    }
};
} // namespace xray::render::vulkan
