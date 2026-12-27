#!/bin/sh
set -eu

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
repo_dir=$(CDPATH= cd -- "$script_dir/.." && pwd)
android_abi=${1:-${XRAY_ANDROID_ABI:-arm64-v8a}}
case "$android_abi" in
    armeabi-v7a|arm64-v8a) slang_preset=android-arm64 ;;
    x86|x86_64) slang_preset=android-x86_64 ;;
    *) echo "Slang runtime compilation supports Android armeabi-v7a, arm64-v8a, x86 and x86_64" >&2; exit 2 ;;
esac

cache_root=${XRAY_SLANG_BUILD_ROOT:-"$repo_dir/build/slang"}
version=v2026.22
source_dir=${XRAY_SLANG_SOURCE_DIR:-"$cache_root/source/slang-$version"}
install_root=${XRAY_SLANG_INSTALL_ROOT:-"$cache_root/install/$version/android24/$android_abi"}
jobs=${XRAY_SLANG_BUILD_JOBS:-8}

if [ -f "$install_root/lib/cmake/slang/slangConfig.cmake" ] &&
    [ -f "$install_root/lib/libslang-compiler.so" ]; then
    printf '%s\n' "$install_root"
    exit 0
fi

sdk_environment=$(XRAY_ANDROID_ABI="$android_abi" "${XRAY_PYTHON:-python3}" "$script_dir/sdk-environment.py" --native-only)
eval "$sdk_environment"

set --
case "$(uname -s)" in
    MINGW*|MSYS*|CYGWIN*)
        generator_suffix=.exe
        # Use a matched MinGW toolchain for the Windows host programs. A clang
        # found first on PATH can instead belong to a bundled, incomplete SDK.
        host_cc=$(command -v x86_64-w64-mingw32-gcc.exe || true)
        host_cxx=$(command -v x86_64-w64-mingw32-g++.exe || true)
        if [ -z "$host_cc" ] || [ -z "$host_cxx" ]; then
            echo "Install the x86-64 MinGW GCC and G++ toolchain for Slang host tools" >&2
            exit 2
        fi
        set -- "-DCMAKE_C_COMPILER=$(cygpath -am "$host_cc")" \
            "-DCMAKE_CXX_COMPILER=$(cygpath -am "$host_cxx")"
        # Slang reads the Git revision during CMake configuration.
        slang_git_dir=$(cygpath -am "$source_dir")
        git_config_index=${GIT_CONFIG_COUNT:-0}
        export "GIT_CONFIG_KEY_${git_config_index}=safe.directory"
        export "GIT_CONFIG_VALUE_${git_config_index}=$slang_git_dir"
        export GIT_CONFIG_COUNT=$((git_config_index + 1))
        ;;
    *) generator_suffix= ;;
esac
manage_submodules=true
export GIT_HTTP_LOW_SPEED_LIMIT=${GIT_HTTP_LOW_SPEED_LIMIT:-1}
export GIT_HTTP_LOW_SPEED_TIME=${GIT_HTTP_LOW_SPEED_TIME:-90}
if [ ! -f "$source_dir/CMakePresets.json" ]; then
    (
        mkdir -p "$source_dir"
        cd "$source_dir"
        url=https://github.com/shader-slang/slang.git
        if [ -z "$(ls -A)" ]; then
            git init -q
            git remote add origin "$url"
        elif [ ! -d .git ] || [ "$(git config remote.origin.url)" != "$url" ] || git rev-parse --verify -q HEAD; then
            echo "Incomplete Slang sources in $source_dir"
            exit 2
        fi
        set --
        if git clone -h 2>&1 | grep -Eq -- '--(\[no-\])?sparse[[:space:]]'; then
            git sparse-checkout init --cone
            git sparse-checkout set LICENSES cmake docs/user-guide examples external extras include prelude source tools
            set -- --filter=blob:none
        fi
        git -c maintenance.auto=false fetch --depth 1 "$@" origin "refs/tags/$version:refs/tags/$version"
        if [ "$(git rev-parse "$version^{commit}")" != "4f66408b3dee5a1d7e6200326b48eb4603b306e7" ]; then
            echo "Unexpected Slang revision for $version"
            exit 2
        fi
        git -c maintenance.auto=false checkout --detach "$version^{commit}"
    ) >&2
elif [ -n "${XRAY_SLANG_SOURCE_DIR:-}" ]; then
    manage_submodules=false
fi
if [ "$manage_submodules" = true ] && [ -e "$source_dir/.git" ]; then
    git -c maintenance.auto=false -C "$source_dir" submodule update --init --depth 1 --jobs "$jobs" -- \
        external/cmark external/fast_float external/lua external/lz4 external/miniz \
        external/spirv-headers external/unordered_dense external/vulkan >&2
fi
if [ -e "$source_dir/.git" ] && ! git -C "$source_dir" diff --quiet HEAD --; then
    echo "Slang source has tracked changes: $source_dir" >&2
    exit 2
fi
generator="$source_dir/generators/bin/slang-lookup-generator$generator_suffix"
if [ ! -x "$generator" ]; then
    (
        cd "$source_dir"
        cmake --preset generators -DSLANG_ENABLE_DXIL=OFF \
            -DSLANG_ENABLE_GFX=OFF -DSLANG_ENABLE_EXAMPLES=OFF -DSLANG_ENABLE_SLANG_GLSLANG=OFF \
            -DSLANG_ENABLE_SLANGI=OFF -DSLANG_ENABLE_SLANGD=OFF -DSLANG_ENABLE_REPLAYER=OFF \
            "-DCMAKE_CXX_FLAGS_RELEASE=-O1 -DNDEBUG" -DSLANG_ENABLE_RELEASE_DEBUG_INFO=OFF \
            -DSLANG_WEBGPU_DAWN_BINARY_URL= -DSLANG_SLANG_TINT_BINARY_URL= \
            -DSLANG_INSTALL_USER_SKILLS=OFF \
            "-DCMAKE_PROJECT_slang_INCLUDE=$repo_dir/cmake/SlangHost.cmake" "$@" >&2
    )
fi

if [ "$generator_suffix" = .exe ] && [ -f "$source_dir/build/CMakeCache.txt" ]; then
    host_compiler=$(sed -n 's/^CMAKE_CXX_COMPILER:[^=]*=//p' "$source_dir/build/CMakeCache.txt" | tr -d '\r')
    if [ -n "$host_compiler" ]; then
        # Git Bash can otherwise load its own MinGW DLLs into generators built by another GCC.
        PATH="$(dirname -- "$(cygpath -u "$host_compiler")"):$PATH"
        export PATH
    fi
fi

if [ ! -x "$generator" ]; then
    (
        cd "$source_dir"
        cmake --build --preset generators --parallel "$jobs" >&2
        cmake --install build --prefix generators --component generators --config Release >&2
    )
fi

binary_dir="$source_dir/build-android-api24-$android_abi"
if [ ! -f "$binary_dir/Release/lib/libslang-compiler.so" ]; then
    (
        cd "$source_dir"
        cmake --preset "$slang_preset" -B "$binary_dir" "-DANDROID_ABI=$android_abi" -DANDROID_PLATFORM=android-24 "-DCMAKE_PROJECT_INCLUDE=$script_dir/SlangAndroid.cmake" \
            "-DSLANG_GENERATORS_PATH=$source_dir/generators/bin" \
            -DSLANG_ENABLE_RELEASE_DEBUG_INFO=OFF \
            -DSLANG_ENABLE_SLANG_GLSLANG=OFF \
            -DSLANG_WEBGPU_DAWN_BINARY_URL= -DSLANG_SLANG_TINT_BINARY_URL= \
            -DSLANG_ENABLE_SLANGC=OFF \
            -DSLANG_ENABLE_SLANGD=OFF \
            -DSLANG_ENABLE_SLANGI=OFF \
            -DSLANG_ENABLE_REPLAYER=OFF \
            -DSLANG_ENABLE_DXIL=OFF \
            -DSLANG_ENABLE_EXAMPLES=OFF \
            -DSLANG_ENABLE_TESTS=OFF \
            -DSLANG_ENABLE_GFX=OFF \
            -DSLANG_ENABLE_SLANG_RHI=OFF \
            -DSLANG_ENABLE_SLANGRT=OFF \
            -DSLANG_ENABLE_SLANG_PROXY=OFF \
            -DSLANG_INSTALL_USER_SKILLS=OFF \
            -DSLANG_SLANG_LLVM_FLAVOR=DISABLE >&2
        cmake --build "$binary_dir" --config Release --target slang --parallel "$jobs" >&2
    )
fi

if [ ! -f "$binary_dir/Release/lib/libslang-compiler.so" ] || [ ! -d "$binary_dir/Release/include" ]; then
    echo "Slang Android compiler artifacts are missing from $binary_dir" >&2
    exit 1
fi

mkdir -p "$install_root/include" "$install_root/lib/cmake/slang"
cp -R "$binary_dir/Release/include/." "$install_root/include/"
cp "$binary_dir/Release/lib/libslang-compiler.so" "$install_root/lib/libslang-compiler.so"
cat > "$install_root/lib/cmake/slang/slangConfig.cmake" <<'CMAKE'
if(NOT TARGET slang::slang)
    add_library(slang::slang SHARED IMPORTED GLOBAL)
    set_target_properties(slang::slang PROPERTIES
        IMPORTED_LOCATION "${CMAKE_CURRENT_LIST_DIR}/../../../lib/libslang-compiler.so"
        INTERFACE_INCLUDE_DIRECTORIES "${CMAKE_CURRENT_LIST_DIR}/../../../include"
    )
endif()
set(slang_FOUND TRUE)
CMAKE

if [ ! -f "$install_root/lib/cmake/slang/slangConfig.cmake" ] || [ ! -f "$install_root/lib/libslang-compiler.so" ]; then
    echo "Slang Android package was not installed correctly at $install_root" >&2
    exit 1
fi

printf '%s\n' "$install_root"
