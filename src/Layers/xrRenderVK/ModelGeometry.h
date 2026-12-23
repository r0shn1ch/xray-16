#pragma once

#include "VisualCatalog.h"
#include "xrCommon/xr_string.h"
#include "LevelModels.h"
#include "xrCommon/xr_vector.h"
#include "xrCommon/xr_smart_pointers.h"

#include <memory>

namespace xray::render::vulkan
{
// OGF mesh data independent of the rendering API. Skinning weights use the
// engine's 1W/2W/3W/4W conventions; a skeleton pose is supplied separately.
struct ModelVertex
{
    float position[3]{};
    float normal[3]{};
    float uv[2]{};
    uint16_t bones[4]{};
    float weights[4]{ 1, 0, 0, 0 };
    // Authored OGF basis: UV derivatives cannot reproduce smoothed/mirrored
    // tangent frames at character seams.
    float tangent[3]{};
    float bitangent[3]{};
};

struct ModelGeometry
{
    uint8_t type{};
    uint8_t skin_weights{};
    bool depth_only{};
    xr_string shader, texture;
    SurfaceMode mode{ SurfaceMode::Opaque };
    xr_vector<ModelVertex> vertices;
    xr_vector<uint32_t> indices;
    xr_vector<SlideWindow> windows;
    // OGF_FASTPATH has its own index/vertex data and sliding windows.
    xr_shared_ptr<ModelGeometry> fast;
    xr_vector<ModelGeometry> children;
};

// Decodes embedded static/progressive and skinned child meshes of animated
// and rigid skeletons. External motion references and bone transforms belong
// to IKinematicsAnimated and are deliberately not inferred from geometry.
bool decode_model_geometry(const VisualRecord& source, ModelGeometry& result, xr_string& error);

// Matrices have the engine's Fmatrix layout (i, j, k, c columns in memory).
// Their render transforms already include the inverse bind pose. The caller
// owns pose calculation and waits for any GPU use before replacing vertices.
bool skin_model_mesh(const ModelGeometry& source, const float* matrices, size_t bone_count, xr_vector<LevelVertex>& result, xr_string& error);
} // namespace xray::render::vulkan
