#!/bin/sh
set -eu

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
repo_dir=${1:-$(CDPATH= cd -- "$script_dir/.." && pwd)}

gli_update=
imgui_update=
source_modules()
{
    git -c maintenance.auto=false -C "$repo_dir" ${gli_update:+-c "$gli_update"} ${imgui_update:+-c "$imgui_update"} submodule "$@" -- \
        Externals/GameSpy Externals/LuaJIT Externals/Vulkan-Headers Externals/gli \
        Externals/imgui Externals/luabind Externals/sse2neon Externals/sse2rvv &&
    git -c maintenance.auto=false -C "$repo_dir" submodule "$@" --recursive -- Externals/xrLuaFix
}

source_tree_complete()
{
    [ -f "$repo_dir/Externals/GameSpy/CMakeLists.txt" ] \
        && [ -f "$repo_dir/Externals/LuaJIT/src/lj_arch.h" ] \
        && [ -f "$repo_dir/Externals/Vulkan-Headers/CMakeLists.txt" ] \
        && [ -f "$repo_dir/Externals/imgui/imgui.cpp" ] \
        && [ -f "$repo_dir/Externals/luabind/luabind/luabind.hpp" ] \
        && [ -f "$repo_dir/Externals/gli/gli/gli.hpp" ] \
        && [ -f "$repo_dir/Externals/sse2neon/sse2neon.h" ] \
        && [ -f "$repo_dir/Externals/sse2rvv/sse2rvv.h" ] \
        && [ -f "$repo_dir/Externals/xrLuaFix/lfs/src/lfs.c" ]
}

is_git_checkout=false
if git -C "$repo_dir" rev-parse --is-inside-work-tree >/dev/null 2>&1 \
    && [ -f "$repo_dir/.gitmodules" ]; then
    is_git_checkout=true
fi

submodules_match_checkout()
{
    [ "$is_git_checkout" = true ] || return 0
    status=$(source_modules status) || return 1
    ! printf '%s\n' "$status" | grep -Eq '^[+-U]'
}

if source_tree_complete && submodules_match_checkout; then
    echo "Android source dependencies: ready"
    exit 0
fi

if [ "$is_git_checkout" = true ] && [ "${XRAY_DEPENDENCIES_INSTALLED_ONLY:-OFF}" != ON ]; then
    echo "Android source dependencies: initializing required git submodules"
    source_modules sync
    # Avoid concurrent repacks during shallow fetches on Windows.
    jobs=${CMAKE_BUILD_PARALLEL_LEVEL:-4}
    if [ "$jobs" -gt 6 ]; then jobs=6; fi
    update_modules() {
        if git -C "$repo_dir" submodule -h 2>&1 | grep -q -- '--filter'; then
            set -- --filter=blob:none
            if [ -d "$repo_dir/.git" ] && [ ! -e "$repo_dir/.git/modules/Externals/gli" ] &&
                [ ! -L "$repo_dir/Externals/gli" ] && [ -z "$(ls -A "$repo_dir/Externals/gli" 2>/dev/null)" ]; then
                gli_update="submodule.Externals/gli.update=!git sparse-checkout set --cone gli external && git checkout --detach"
            fi
            if [ -d "$repo_dir/.git" ] && [ ! -e "$repo_dir/.git/modules/Externals/imgui" ] &&
                [ ! -L "$repo_dir/Externals/imgui" ] && [ -z "$(ls -A "$repo_dir/Externals/imgui" 2>/dev/null)" ]; then
                imgui_update="submodule.Externals/imgui.update=!git sparse-checkout set --cone backends misc/debuggers && git checkout --detach"
            fi
        fi
        source_modules update --init "$@" --depth 1 --jobs "$jobs"
    }
    update_modules || update_modules
fi

if ! source_tree_complete || ! submodules_match_checkout; then
    echo "OpenXRay source dependencies are incomplete." >&2
    echo "Use a recursive checkout (git clone --recurse-submodules) or the complete source archive." >&2
    exit 2
fi

echo "Android source dependencies: ready"
