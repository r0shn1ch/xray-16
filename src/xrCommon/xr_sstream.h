#pragma once
#include "xr_allocator.h"
#include <sstream>

using xr_istringstream = std::basic_istringstream<char, std::char_traits<char>, xr_allocator<char>>;
using xr_ostringstream = std::basic_ostringstream<char, std::char_traits<char>, xr_allocator<char>>;
