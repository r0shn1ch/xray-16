#pragma once

#include "LevelModels.h"
#include "xrCommon/xr_string.h"
#include "ModelGeometry.h"
#include "SkeletonMotions.h"
#include "VisualCatalog.h"
#include "DetailAssets.h"
#include "xrCommon/xr_vector.h"

class IReader;

namespace xray::render::vulkan
{
// The engine opens/decompresses level chunks, including archive-backed files.
// Returns false without changing result when geometry cannot be represented.
bool load_engine_level_models(IReader& level, LevelModelData& result, xr_string& error);
bool load_engine_level_visibility(IReader& level, LevelModelData& result, xr_string& error);
bool load_engine_detail_assets(DetailAssets& result, xr_string& error);
bool load_engine_visual_catalog(IReader& level, xr_vector<VisualRecord>& result, xr_string& error);
bool load_engine_model_visual(pcstr name, VisualRecord& result, xr_string& error);
bool load_engine_model_reader(IReader& reader, pcstr name, VisualRecord& result, xr_string& error);
bool normalize_engine_visual_chunks(IReader& reader, bool table, xr_vector<u8>& result, xr_string& error);
bool load_engine_model_geometry(pcstr name, IReader* source, ModelGeometry& result, xr_string& error);
bool decode_engine_model_geometry(const VisualRecord& visual, ModelGeometry& result, xr_string& error);
bool load_engine_motion_files(const xr_string& pattern, xr_vector<MotionFile>& files, xr_string& error);
} // namespace xray::render::vulkan
