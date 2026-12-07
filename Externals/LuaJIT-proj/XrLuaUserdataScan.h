#pragma once

#ifdef __cplusplus
extern "C" {
#endif
#include "lua.h"

typedef struct XrLuaUserdataScanStats
{
    unsigned long long cycles;
    unsigned long long inspected_in_steps;
    unsigned long long inspected_in_atomic;
    unsigned long long skipped_in_atomic;
} XrLuaUserdataScanStats;

typedef struct XrLuaUserdataScanTiming
{
    unsigned calls;
    double sum_ms, max_ms;
} XrLuaUserdataScanTiming;

/* With enabled=0, collect control counters without splitting the scan. */
LUA_API void xr_luajit_configure_userdata_scan(lua_State *L, int enabled);
LUA_API int xr_luajit_userdata_scan_stats(lua_State *L, XrLuaUserdataScanStats *stats);
/* A non-null snapshot takes the counters since the previous snapshot. */
LUA_API void xr_luajit_record_userdata_gc_timing(lua_State *L, double ms, XrLuaUserdataScanTiming *snapshot);

#ifdef __cplusplus
}
#endif
