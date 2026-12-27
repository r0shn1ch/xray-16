#!/bin/sh
set -eu

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
repo_dir=$(CDPATH= cd -- "$script_dir/.." && pwd)

"$script_dir/prepare-source.sh" "$repo_dir"

sdk_environment=$("${XRAY_PYTHON:-python3}" "$script_dir/sdk-environment.py" --native-only)
eval "$sdk_environment"
ndk_dir=$ANDROID_NDK_HOME
android_abi=${XRAY_ANDROID_ABI:-armeabi-v7a}
case "$android_abi" in
    armeabi-v7a|arm64-v8a|x86|x86_64) ;;
    *) echo "XRAY_ANDROID_ABI must be armeabi-v7a, arm64-v8a, x86 or x86_64" >&2; exit 2 ;;
esac
build_dir=${XRAY_ANDROID_BUILD_DIR:-"$repo_dir/build/android-${android_abi}"}
case "$(uname -s)" in
    MINGW*|MSYS*|CYGWIN*)
        # Git for Windows cannot determine ownership on some filesystems.
        # Scope trust to repositories fetched by this build for this process.
        git_config_index=${GIT_CONFIG_COUNT:-0}
        export "GIT_CONFIG_KEY_${git_config_index}=safe.directory"
        export "GIT_CONFIG_VALUE_${git_config_index}=$(cygpath -am "$build_dir/_deps")/*"
        export GIT_CONFIG_COUNT=$((git_config_index + 1))
        ;;
esac
deps_prefix=${ANDROID_DEPS_PREFIX:-}
if [ -n "$deps_prefix" ]; then
    dependency_environment=$("${XRAY_PYTHON:-python3}" "$script_dir/native-dependencies.py" "$android_abi" --host-shaders --prefix "$deps_prefix")
else
    dependency_environment=$("${XRAY_PYTHON:-python3}" "$script_dir/native-dependencies.py" "$android_abi" --host-shaders)
fi
eval "$dependency_environment"
deps_prefix=$ANDROID_DEPS_PREFIX
android_arm_mode=${XRAY_ANDROID_ARM_MODE:-arm}

arm_mode_option=
if [ "$android_abi" = armeabi-v7a ]; then
    case "$android_arm_mode" in
        arm|thumb) arm_mode_option="-DANDROID_ARM_MODE=$android_arm_mode" ;;
        *) echo "XRAY_ANDROID_ARM_MODE must be arm or thumb" >&2; exit 2 ;;
    esac
fi

if [ -z "$ndk_dir" ] || [ ! -f "$ndk_dir/build/cmake/android.toolchain.cmake" ]; then
    echo "ANDROID_NDK_HOME must point to an installed Android NDK" >&2
    exit 2
fi

if [ -z "${XRAY_SLANG_ROOT:-}" ]; then
    XRAY_SLANG_ROOT=$("$script_dir/build-slang.sh" "$android_abi")
    export XRAY_SLANG_ROOT
fi
if [ ! -f "$XRAY_SLANG_ROOT/lib/cmake/slang/slangConfig.cmake" ]; then
    echo "XRAY_SLANG_ROOT must point to an installed Slang package" >&2
    exit 2
fi

set -- "$@"
if [ -n "$deps_prefix" ]; then
    set -- "$@" "-DCMAKE_PREFIX_PATH=$deps_prefix"
    if [ -f "$deps_prefix/lib/cmake/SDL2/SDL2Config.cmake" ]; then
        set -- "$@" "-DSDL2_DIR=$deps_prefix/lib/cmake/SDL2"
    elif [ -f "$deps_prefix/share/sdl2/SDL2Config.cmake" ]; then
        set -- "$@" "-DSDL2_DIR=$deps_prefix/share/sdl2"
    fi
    if [ -f "$deps_prefix/lib/cmake/OpenAL/OpenALConfig.cmake" ]; then
        set -- "$@" "-DOpenAL_DIR=$deps_prefix/lib/cmake/OpenAL"
    elif [ -f "$deps_prefix/share/openal-soft/OpenALConfig.cmake" ]; then
        set -- "$@" "-DOpenAL_DIR=$deps_prefix/share/openal-soft"
        if [ -f "$deps_prefix/share/fmt/fmt-config.cmake" ]; then
            set -- "$@" "-Dfmt_DIR=$deps_prefix/share/fmt"
        fi
    fi
    set -- "$@" \
        "-DJPEG_INCLUDE_DIR=$deps_prefix/include" \
        "-DJPEG_LIBRARY=$deps_prefix/lib/libjpeg.a" \
        "-DOGG_INCLUDE_DIR=$deps_prefix/include" \
        "-DOGG_LIBRARY=$deps_prefix/lib/libogg.a" \
        "-DVORBIS_INCLUDE_DIR=$deps_prefix/include" \
        "-DVORBIS_LIBRARY=$deps_prefix/lib/libvorbis.a" \
        "-DVORBISENC_LIBRARY=$deps_prefix/lib/libvorbisenc.a" \
        "-DVORBISFILE_LIBRARY=$deps_prefix/lib/libvorbisfile.a" \
        "-DTHEORA_INCLUDE_DIR=$deps_prefix/include" \
        "-DTHEORA_LIBRARY=$deps_prefix/lib/libtheora.a" \
        "-DTHEORADEC_LIBRARY=$deps_prefix/lib/libtheoradec.a" \
        "-DTHEORAENC_LIBRARY=$deps_prefix/lib/libtheoraenc.a" \
        "-DLZO_ROOT_DIR=$deps_prefix" \
        "-DLZO_INCLUDE_DIR=$deps_prefix/include" \
        "-DLZO_LIBRARY=$deps_prefix/lib/liblzo2.a"
fi
if [ -n "${SDL2_DIR:-}" ]; then
    set -- "$@" "-DSDL2_DIR=$SDL2_DIR"
fi
if [ -n "${XRAY_SLANG_ROOT:-}" ]; then
    set -- "$@" "-DXRAY_SLANG_ROOT=$XRAY_SLANG_ROOT"
fi
if [ "${XRAY_ANDROID_SHARED:-ON}" = "ON" ]; then
    set -- "$@" "-DXRAY_ANDROID_SHARED=ON"
    set -- "$@" "-DCMAKE_POSITION_INDEPENDENT_CODE=ON"
fi

# The LuaJIT host helpers need the same pointer size as the target.
luajit_host_compiler=${LUAJIT_HOST_C_COMPILER:-}
if [ -z "$luajit_host_compiler" ] && { [ "$android_abi" = arm64-v8a ] || [ "$android_abi" = x86_64 ]; }; then
    # 64-bit LuaJIT buildvm requires a host compiler with 64-bit pointers.
    luajit_host_compiler=$(command -v cc || command -v gcc || command -v clang || true)
    if [ -n "$luajit_host_compiler" ] && [ -f "${luajit_host_compiler}.exe" ]; then
        luajit_host_compiler="${luajit_host_compiler}.exe"
    fi
elif [ -z "$luajit_host_compiler" ]; then
    case "$(uname -s)" in
        Linux*)
            if printf 'int main(void){return 0;}\n' | cc -m32 -static -x c - -o /dev/null 2>/dev/null; then
                luajit_host_compiler=$(command -v cc)
            else
                luajit_host_compiler="$ndk_dir/toolchains/llvm/prebuilt/linux-x86_64/bin/i686-linux-android26-clang"
            fi
            ;;
    esac
fi
luajit_host_prefix=${LUAJIT_HOST_EXECUTABLE_PREFIX:-}
if [ -z "$luajit_host_prefix" ] && { [ "$android_abi" = armeabi-v7a ] || [ "$android_abi" = x86 ]; } &&
    [ "${luajit_host_compiler#*android}" != "$luajit_host_compiler" ]; then
    luajit_host_prefix=${XRAY_QEMU_I386_STATIC:-}
    if [ -z "$luajit_host_prefix" ]; then
        luajit_host_prefix=$(command -v qemu-i386-static || command -v qemu-i386 || true)
    fi
    # 32-bit Bionic rejects PIDs above 65535. Isolate just the two host tools.
    if [ -z "$luajit_host_prefix" ] && unshare -Urpf -- true 2>/dev/null; then
        luajit_host_prefix="unshare;-Urpf;--"
    fi
fi
luajit_host_extra_ldflags=${LUAJIT_HOST_EXTRA_LDFLAGS:-}
case " $luajit_host_extra_ldflags " in
    *" -lm "*) ;;
    *) luajit_host_extra_ldflags="$luajit_host_extra_ldflags -lm" ;;
esac
if [ -n "$luajit_host_compiler" ]; then
    set -- "$@" "-DLUAJIT_HOST_C_COMPILER=$luajit_host_compiler"
fi
if [ -n "$luajit_host_extra_ldflags" ]; then
    set -- "$@" "-DLUAJIT_HOST_EXTRA_LDFLAGS=$luajit_host_extra_ldflags"
fi
set -- "$@" "-DLUAJIT_HOST_EXECUTABLE_PREFIX:STRING=$luajit_host_prefix"
# Reset opt-in Vulkan diagnostics in reused build directories. Explicit CMake
# arguments below can enable the diagnostics for an individual build.
cmake -S "$repo_dir" -B "$build_dir" -G "${CMAKE_GENERATOR:-Ninja}" \
    -DCMAKE_TOOLCHAIN_FILE="$ndk_dir/build/cmake/android.toolchain.cmake" \
    "-DANDROID_ABI=$android_abi" \
    -DANDROID_PLATFORM=android-24 \
    -DANDROID_STL=c++_shared \
    ${arm_mode_option:+"$arm_mode_option"} \
    -DBUILD_SHARED_LIBS=OFF \
    "-DCMAKE_UNITY_BUILD=${XRAY_ANDROID_UNITY_BUILD:-ON}" \
    -DXRAY_USE_LUAJIT=ON \
    -DXRAY_ENABLE_TRACY=OFF \
    -DXRAY_VK_CAPTURE_DIAGNOSTICS=OFF \
    -DXRAY_VK_PASS_BEGIN_PROBE=OFF \
    -DXRAY_VK_GBUFFER_MATERIAL_PROBE=OFF \
    -DMEMORY_ALLOCATOR=standard \
    "-DXRAY_ENABLE_LTO=${XRAY_ANDROID_ENABLE_LTO:-OFF}" \
    "$@"

cmake --build "$build_dir" --target xr_3da
if [ "${CMAKE_GENERATOR:-Ninja}" = Ninja ]; then
    # A completed link can still leave an archive older than newly compiled
    # objects. Do not package that stale native library as a successful APK.
    # Use the Ninja executable selected by CMake. The SDK may prepend an
    # older Ninja to PATH, which rewrites the build log and makes every
    # object look dirty after an otherwise successful link.
    ninja_program=$(sed -n 's/^CMAKE_MAKE_PROGRAM:FILEPATH=//p' "$build_dir/CMakeCache.txt")
    if [ -z "$ninja_program" ] || [ ! -x "$ninja_program" ]; then
        echo "Could not find the Ninja executable selected by CMake" >&2
        exit 1
    fi
    # Refresh Ninja's recorded output mtimes before checking the graph. On
    # Windows/MinGW builds the log may retain an older timestamp even though
    # the linked files on disk are newer, causing every retry to relink.
    "$ninja_program" -C "$build_dir" -t restat
    # Evaluate CMake's glob check for real. A Ninja dry run assumes the check
    # changed its output and can report pending work even when nothing changed.
    cmake --build "$build_dir" --target xr_3da
    # On Windows exFAT the verification build itself can relink an archive
    # and record its previous mtime. Keep the next invocation incremental.
    case "$(uname -s)" in
        MINGW*|MSYS*|CYGWIN*) "$ninja_program" -C "$build_dir" -t restat ;;
    esac
fi
