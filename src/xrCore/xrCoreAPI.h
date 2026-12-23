#pragma once

#include "Common/Platform.hpp"

#ifdef XRAY_STATIC_BUILD
#   define XRCORE_API
#else
#   ifdef XRCORE_EXPORTS
#      define XRCORE_API XR_EXPORT
#   else
#      define XRCORE_API XR_IMPORT
#      define TRACY_IMPORTS
#   endif
#endif
