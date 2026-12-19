# Build the patched LuaJIT sources without changing the pinned submodule.
# The generated VM and the runtime must use the same allocation layout.
set(LUAJIT_VENDOR_DIR "${LUAJIT_DIR}")
set(LUAJIT_DIR "${CMAKE_CURRENT_BINARY_DIR}/patched-src")
file(GLOB_RECURSE LUAJIT_SOURCE_FILES CONFIGURE_DEPENDS
    RELATIVE "${LUAJIT_VENDOR_DIR}"
    "${LUAJIT_VENDOR_DIR}/*.c" "${LUAJIT_VENDOR_DIR}/*.h" "${LUAJIT_VENDOR_DIR}/*.hpp"
    "${LUAJIT_VENDOR_DIR}/*.dasc" "${LUAJIT_VENDOR_DIR}/*.lua")
list(REMOVE_ITEM LUAJIT_SOURCE_FILES lj_dispatch.h lj_gc.c)
foreach(source IN LISTS LUAJIT_SOURCE_FILES)
    configure_file("${LUAJIT_VENDOR_DIR}/${source}" "${LUAJIT_DIR}/${source}" COPYONLY)
endforeach()
file(GLOB LUAJIT_DYNASM_HEADERS CONFIGURE_DEPENDS "${LUAJIT_VENDOR_DIR}/../dynasm/*.h")
foreach(header IN LISTS LUAJIT_DYNASM_HEADERS)
    get_filename_component(name "${header}" NAME)
    configure_file("${header}" "${LUAJIT_DIR}/../dynasm/${name}" COPYONLY)
endforeach()

function(xr_luajit_splice anchor replacement)
    string(FIND "${luajit_source}" "${anchor}" offset)
    if(offset EQUAL -1)
        message(FATAL_ERROR "LuaJIT userdata scanning patch no longer matches ${luajit_file}")
    endif()
    string(REPLACE "${anchor}" "${replacement}" luajit_source "${luajit_source}")
    set(luajit_source "${luajit_source}" PARENT_SCOPE)
endfunction()

# Append to the allocation so ARM's dispatch-relative immediates stay intact.
set(luajit_file lj_dispatch.h)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${LUAJIT_VENDOR_DIR}/${luajit_file}")
file(READ "${LUAJIT_VENDOR_DIR}/${luajit_file}" luajit_source)
string(REPLACE "\r\n" "\n" luajit_source "${luajit_source}")
xr_luajit_splice("} GG_State;" [[
  struct XrUserdataScan *xr_userdata_scan;
} GG_State;]])
file(CONFIGURE OUTPUT "${LUAJIT_DIR}/${luajit_file}" CONTENT "@luajit_source@" @ONLY)

set(luajit_file lj_gc.c)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${LUAJIT_VENDOR_DIR}/${luajit_file}")
file(READ "${LUAJIT_VENDOR_DIR}/${luajit_file}" luajit_source)
string(REPLACE "\r\n" "\n" luajit_source "${luajit_source}")
xr_luajit_splice("/* Mark GC roots. */" [[
#include "XrLuaUserdataScan.inc"

/* Mark GC roots. */]])
xr_luajit_splice("  setgcrefnull(g->gc.grayagain);\n  setgcrefnull(g->gc.weak);\n  gc_markobj(g, mainthread(g));" [[
  setgcrefnull(g->gc.grayagain);
  setgcrefnull(g->gc.weak);
  xr_gc_userdata_reset(g);
  gc_markobj(g, mainthread(g));]])
xr_luajit_splice([[  GCRef *p = &mainthread(g)->nextgc;
  GCobj *o;
  while ((o = gcref(*p)) != NULL) {]] [[
  GCRef *p = &mainthread(g)->nextgc;
  GCobj *o;
  XrUserdataScan *scan = all ? NULL : G2GG(g)->xr_userdata_scan;
  size_t inspected = 0, skipped = 0, run = 0;
  const XrUserdataRun *next = scan && scan->count ? scan->runs : NULL;
  while ((o = gcref(*p)) != NULL) {
    if (next && o == next->first) {
      p = &next->last->gch.nextgc;
      skipped += next->count;
      next = ++run < scan->count ? &scan->runs[run] : NULL;
      continue;
    }
    if (scan)
      inspected++;
]])
xr_luajit_splice([[  return m;
}

/* -- Propagation phase]] [[
  if (scan) {
    scan->stats.cycles++;
    scan->stats.inspected_in_steps += scan->visited;
    scan->stats.inspected_in_atomic += inspected;
    scan->stats.skipped_in_atomic += skipped;
  }
  xr_gc_userdata_reset(g);
  return m;
}

/* -- Propagation phase]])
xr_luajit_splice([[  /* Free everything, except super-fixed objects (the main thread). */]] [[
  xr_gc_userdata_release(g);
  /* Free everything, except super-fixed objects (the main thread). */]])
xr_luajit_splice([[    g->gc.state = GCSatomic;  /* End of mark phase. */]] [[
    if (G2GG(g)->xr_userdata_scan) {
      size_t cost = xr_gc_userdata_step(g);
      if (cost)
        return cost;
    }
    g->gc.state = GCSatomic;  /* End of mark phase. */]])
xr_luajit_splice([[  if (g->gc.state <= GCSatomic) {  /* Caught somewhere in the middle. */]] [[
  if (g->gc.state <= GCSatomic) {  /* Caught somewhere in the middle. */
    xr_gc_userdata_reset(g);]])
file(CONFIGURE OUTPUT "${LUAJIT_DIR}/${luajit_file}" CONTENT "@luajit_source@" @ONLY)
