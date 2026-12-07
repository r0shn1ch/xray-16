/* Included by lj_gc.c. Keep the userdata list and finalizer order intact. */
#include "XrLuaUserdataScan.h"
#include <stdlib.h>

enum { XR_GC_SCAN_BATCH = 64, XR_GC_SCAN_RUNS = 128, XR_GC_SCAN_MIN_RUN = 4 };

typedef struct XrUserdataRun
{
  GCobj *first, *last;
  size_t count;
} XrUserdataRun;

typedef struct XrUserdataScan
{
  XrLuaUserdataScanStats stats;
  XrLuaUserdataScanTiming timing;
  GCobj *cursor;
  XrUserdataRun runs[XR_GC_SCAN_RUNS];
  XrUserdataRun pending;
  size_t count, visited;
  int enabled, started;
} XrUserdataScan;

LUA_API void xr_luajit_configure_userdata_scan(lua_State *L, int enabled)
{
  GG_State *state = L2GG(L);
  if (!state->xr_userdata_scan)
    state->xr_userdata_scan = (XrUserdataScan *)calloc(1, sizeof(XrUserdataScan));
  if (state->xr_userdata_scan)
    state->xr_userdata_scan->enabled = enabled != 0;
}

LUA_API int xr_luajit_userdata_scan_stats(lua_State *L, XrLuaUserdataScanStats *stats)
{
  XrUserdataScan *scan = L2GG(L)->xr_userdata_scan;
  if (!scan || !stats)
    return 0;
  *stats = scan->stats;
  return 1;
}

LUA_API void xr_luajit_record_userdata_gc_timing(lua_State *L, double ms, XrLuaUserdataScanTiming *snapshot)
{
  XrUserdataScan *scan = L2GG(L)->xr_userdata_scan;
  if (!scan)
    return;
  scan->timing.calls++;
  scan->timing.sum_ms += ms;
  if (ms > scan->timing.max_ms)
    scan->timing.max_ms = ms;
  if (snapshot) {
    *snapshot = scan->timing;
    scan->timing.calls = 0;
    scan->timing.sum_ms = scan->timing.max_ms = 0;
  }
}

static void xr_gc_userdata_reset(global_State *g)
{
  XrUserdataScan *scan = G2GG(g)->xr_userdata_scan;
  if (!scan)
    return;
  scan->cursor = NULL;
  scan->pending.count = scan->count = scan->visited = 0;
  scan->started = 0;
}

static void xr_gc_userdata_release(global_State *g)
{
  GG_State *state = G2GG(g);
  free(state->xr_userdata_scan);
  state->xr_userdata_scan = NULL;
}

static void xr_gc_userdata_close_run(XrUserdataScan *scan)
{
  if (scan->pending.count >= XR_GC_SCAN_MIN_RUN)
    scan->runs[scan->count++] = scan->pending;
  scan->pending.count = 0;
}

static size_t xr_gc_userdata_step(global_State *g)
{
  XrUserdataScan *scan = G2GG(g)->xr_userdata_scan;
  size_t visits = 0;
  if (!scan || !scan->enabled)
    return 0;
  if (!scan->started) {
    scan->started = 1;
    scan->cursor = gcref(mainthread(g)->nextgc);
  }
  /* The mark frontier is empty. Any nonwhite userdata remains live until
  ** atomic flips the whites. New userdata may be prepended in the meantime. */
  while (scan->cursor && visits < XR_GC_SCAN_BATCH && scan->count < XR_GC_SCAN_RUNS) {
    GCobj *o = scan->cursor;
    scan->cursor = gcref(o->gch.nextgc);
    visits++;
    if (iswhite(o)) {
      xr_gc_userdata_close_run(scan);
    } else {
      if (!scan->pending.count)
        scan->pending.first = o;
      scan->pending.last = o;
      scan->pending.count++;
    }
  }
  scan->visited += visits;
  if (scan->count == XR_GC_SCAN_RUNS)
    scan->cursor = NULL;
  if (!scan->cursor && scan->count < XR_GC_SCAN_RUNS)
    xr_gc_userdata_close_run(scan);
  return visits * sizeof(GCRef);
}
