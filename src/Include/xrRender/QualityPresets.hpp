#pragma once

#include "xrCore/xrCoreAPI.h"
#include "xrCore/xr_types.h"
#include "xrCore/xr_token.h"

namespace xray::render
{
inline const xr_token QualityPresets[] =
{
    { "Minimum", 0 },
    { "Low", 1 },
    { "Default", 2 },
    { "High", 3 },
    { "Extreme", 4 },
    { nullptr, 0 }
};
} // namespace xray::render
