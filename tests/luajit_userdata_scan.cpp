#include "XrLuaUserdataScan.h"
extern "C"
{
#include "lauxlib.h"
#include "lualib.h"
}

#include <algorithm>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <vector>

namespace
{
void require(bool condition, const char* message)
{
    if (!condition)
        throw std::runtime_error(message);
}

void run(lua_State* state, const char* script)
{
    if (luaL_dostring(state, script))
        throw std::runtime_error(lua_tostring(state, -1));
}

int finalize(lua_State* state)
{
    auto& order = *static_cast<std::vector<int>*>(lua_touserdata(state, lua_upvalueindex(1)));
    const int id = *static_cast<int*>(lua_touserdata(state, 1));
    order.push_back(id);
    if (id == 257)
    {
        lua_pushvalue(state, 1);
        lua_setglobal(state, "resurrected");
    }
    return 0;
}

int allocate(lua_State* state)
{
    const int id = static_cast<int>(luaL_checkinteger(state, 1));
    *static_cast<int*>(lua_newuserdata(state, sizeof(int))) = id;
    luaL_getmetatable(state, "test.userdata");
    lua_setmetatable(state, -2);
    return 1;
}

struct TestVm
{
    std::vector<int> order;
    std::unique_ptr<lua_State, decltype(&lua_close)> state{luaL_newstate(), lua_close};

    explicit TestVm(bool enabled)
    {
        require(bool(state), "LuaJIT state allocation failed");
        order.reserve(16000);
        auto* vm = state.get();
        luaL_openlibs(vm);
        lua_gc(vm, LUA_GCCOLLECT, 0);
        xr_luajit_configure_userdata_scan(vm, enabled);
        lua_register(vm, "make_userdata", allocate);
        luaL_newmetatable(vm, "test.userdata");
        lua_pushlightuserdata(vm, &order);
        lua_pushcclosure(vm, finalize, 1);
        lua_setfield(vm, -2, "__gc");
        lua_pop(vm, 1);
        lua_gc(vm, LUA_GCSTOP, 0);
        run(vm, R"(
            live = {}
            weak = setmetatable({}, {__mode = "v"})
            for id = 1, 8192 do
                local u = make_userdata(id)
                if id % 257 ~= 0 then live[id] = u end
                if id == 257 then weak[1] = u end
                if id == 2 then weak[2] = u end
            end
        )");
        lua_gc(vm, LUA_GCSETSTEPMUL, 100);
    }

    bool step() const { return lua_gc(state.get(), LUA_GCSTEP, 0) != 0; }

    XrLuaUserdataScanStats stats() const
    {
        XrLuaUserdataScanStats result{};
        require(xr_luajit_userdata_scan_stats(state.get(), &result) != 0, "Missing GC diagnostics");
        return result;
    }

    void finish()
    {
        run(state.get(), R"(
            assert(weak[1] == nil and weak[2] == live[2] and resurrected ~= nil)
            live = nil
            resurrected = nil
        )");
        for (int step_index = 0; step_index < 20; ++step_index)
            step();
        // Full collection can interrupt an incremental cycle.
        lua_gc(state.get(), LUA_GCCOLLECT, 0);
        lua_gc(state.get(), LUA_GCSTOP, 0);
        run(state.get(), R"(
            live = {}
            for id = 8193, 9216 do live[id] = make_userdata(id) end
        )");
        for (int step_index = 0; step_index < 20; ++step_index)
            step();
        // Closing must finalize even the objects marked live by the prewalk.
        state.reset();
    }
};
}

int main()
{
    try
    {
        TestVm reference(false);
        TestVm candidate(true);
        XrLuaUserdataScanTiming timing{};
        xr_luajit_record_userdata_gc_timing(reference.state.get(), .25, nullptr);
        xr_luajit_record_userdata_gc_timing(candidate.state.get(), .5, nullptr);
        xr_luajit_record_userdata_gc_timing(reference.state.get(), .125, &timing);
        require(timing.calls == 2 && timing.sum_ms == .375 && timing.max_ms == .25,
            "The timing snapshot mixed data from different VMs");
        xr_luajit_record_userdata_gc_timing(reference.state.get(), .125, &timing);
        require(timing.calls == 1 && timing.sum_ms == .125 && timing.max_ms == .125,
            "A timing snapshot did not reset the timing window");
        bool reference_done{}, candidate_done{};
        for (int i = 0; i < 100000 && !(reference_done && candidate_done); ++i)
        {
            if (!reference_done)
                reference_done = reference.step();
            if (!candidate_done)
                candidate_done = candidate.step();
        }
        require(reference_done && candidate_done, "Incremental userdata collection did not finish");
        require(reference.order == candidate.order, "Atomic finalization order changed");
        const auto control = reference.stats();
        const auto scanned = candidate.stats();
        require(scanned.skipped_in_atomic > 7000 && scanned.inspected_in_steps >= scanned.skipped_in_atomic,
            "The incremental scan did not process marked userdata");
        require(scanned.inspected_in_atomic + scanned.skipped_in_atomic == control.inspected_in_atomic,
            "The incremental scan missed or repeated userdata");
        reference.finish();
        candidate.finish();
        require(reference.order == candidate.order, "Finalization order changed after full collection or close");
        require(reference.order.size() == 9216, "A userdata finalizer was lost or repeated");
        std::sort(candidate.order.begin(), candidate.order.end());
        for (size_t i = 0; i < candidate.order.size(); ++i)
            require(candidate.order[i] == static_cast<int>(i + 1), "A userdata finalizer was lost or repeated");
    }
    catch (const std::exception& error)
    {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
