#!/bin/sh
set -eu

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
repo_dir=$(CDPATH= cd -- "$script_dir/.." && pwd)

sdk_environment=$("${XRAY_PYTHON:-python3}" "$script_dir/sdk-environment.py")
eval "$sdk_environment"
ndk_dir=$ANDROID_NDK_HOME
sdk_dir=$ANDROID_SDK_ROOT
deps_prefix=${ANDROID_DEPS_PREFIX_ARMV7:-}
deps_prefix64=${ANDROID_DEPS_PREFIX_ARM64:-}
packager=${XRAY_ANDROID_PACKAGER:-gradle}
case "$packager" in
    gradle|sdk) ;;
    *) echo "XRAY_ANDROID_PACKAGER must be gradle or sdk" >&2; exit 2 ;;
esac
gradle_bin=${GRADLE_BIN:-}
android_lto=${XRAY_ANDROID_ENABLE_LTO:-OFF}
case "${XRAY_ANDROID_ABI_FILTER:-}:${XRAY_ANDROID_ARMV7_ONLY:-OFF}:${XRAY_ANDROID_ARM64_ONLY:-OFF}" in
    x86:OFF:OFF|x86_64:OFF:OFF)
        apk_arch=$XRAY_ANDROID_ABI_FILTER; abis=$apk_arch; abi_filters="abiFilters '$apk_arch'" ;;
    :OFF:OFF) apk_arch=universal; abis="arm64-v8a armeabi-v7a"; abi_filters="abiFilters 'armeabi-v7a', 'arm64-v8a'" ;;
    :ON:OFF) apk_arch=armv7; abis=armeabi-v7a; abi_filters="abiFilters 'armeabi-v7a'" ;;
    :OFF:ON) apk_arch=arm64; abis=arm64-v8a; abi_filters="abiFilters 'arm64-v8a'" ;;
    *) echo "Choose one APK ABI mode" >&2; exit 2 ;;
esac
gradle_variant=${XRAY_ANDROID_GRADLE_VARIANT:-debug}
skip_vital_lint=${XRAY_ANDROID_SKIP_VITAL_LINT:-OFF}
native_config=${XRAY_ANDROID_NATIVE_CONFIG:-ReleaseMasterGold}
gradle_task_variant=$(printf '%s' "$gradle_variant" | awk '{ print toupper(substr($0, 1, 1)) substr($0, 2) }')
case "$gradle_variant" in
    debug|release) ;;
    *) echo "XRAY_ANDROID_GRADLE_VARIANT must be debug or release" >&2; exit 2 ;;
esac
case "$skip_vital_lint" in
    ON|OFF) ;;
    *) echo "XRAY_ANDROID_SKIP_VITAL_LINT must be ON or OFF" >&2; exit 2 ;;
esac
case "$native_config" in
    Debug|Mixed|Release|ReleaseMasterGold) ;;
    *) echo "XRAY_ANDROID_NATIVE_CONFIG must be Debug, Mixed, Release or ReleaseMasterGold" >&2; exit 2 ;;
esac
build_dir=${XRAY_ANDROID_APK_BUILD_DIR:-"$repo_dir/build/android-apk-dual"}

native_dependencies()
{
    abi=$1
    prefix=$2
    shift 2
    if [ -n "$prefix" ]; then
        set -- "$@" --prefix "$prefix"
    fi
    "${XRAY_PYTHON:-python3}" "$script_dir/native-dependencies.py" "$abi" "$@"
}

remove_path()
{
    if [ -e "$1" ] || [ -L "$1" ]; then
        find "$1" -depth -delete
    fi
}

if [ -z "$ndk_dir" ] || [ ! -f "$ndk_dir/build/cmake/android.toolchain.cmake" ]; then
    echo "ANDROID_NDK_HOME must point to an installed Android NDK" >&2
    exit 2
fi
case "$(uname -s)" in
    MINGW*|MSYS*|CYGWIN*) ndk_host_tag=windows-x86_64; ndk_exe_suffix=.exe ;;
    Darwin*) ndk_host_tag=darwin-x86_64; ndk_exe_suffix= ;;
    *) ndk_host_tag=linux-x86_64; ndk_exe_suffix= ;;
esac
ndk_host="$ndk_dir/toolchains/llvm/prebuilt/$ndk_host_tag"
if [ ! -d "$ndk_host" ]; then
    echo "Android NDK host tools are unavailable: $ndk_host" >&2
    exit 2
fi
ndk_readelf="$ndk_host/bin/llvm-readelf$ndk_exe_suffix"
ndk_strip="$ndk_host/bin/llvm-strip$ndk_exe_suffix"
if [ -z "$sdk_dir" ] || [ ! -x "$sdk_dir/platform-tools/adb$ndk_exe_suffix" ]; then
    echo "ANDROID_SDK_ROOT must point to an installed Android SDK" >&2
    exit 2
fi
mkdir -p "$build_dir"
if [ "$ndk_host_tag" = linux-x86_64 ]; then
    # Keep temporary native files on the host filesystem. On WSL an in-place
    # llvm-strip can lose its destination on a mounted Windows volume.
    project_dir=$(mktemp -d "${TMPDIR:-/tmp}/openxray-gradle.XXXXXXXX")
else
    project_dir=$(mktemp -d "$build_dir/gradle-project.XXXXXXXX")
fi
trap 'remove_path "$project_dir"' EXIT
select_abi()
{
    case "$1" in
        x86|x86_64)
            native_dir="$build_dir/native-$1"
            layer=
            if [ "$1" = x86 ]; then
                prefix=${ANDROID_DEPS_PREFIX_X86:-}
                slang=${XRAY_SLANG_ROOT_X86:-}
                cpu=i686
            else
                prefix=${ANDROID_DEPS_PREFIX_X86_64:-}
                slang=${XRAY_SLANG_ROOT_X86_64:-}
                cpu=x86_64
            fi
            triple="$cpu-linux-android"
            ;;
        arm64-v8a)
            prefix=$deps_prefix64
            slang=${XRAY_SLANG_ROOT_ARM64:-${XRAY_SLANG_ROOT:-}}
            native_dir=${XRAY_ANDROID_ARM64_NATIVE_BUILD_DIR:-"$build_dir/native-arm64"}
            cpu=aarch64
            triple=aarch64-linux-android
            layer=${XRAY_ANDROID_VALIDATION_LAYER_ARM64:-}
            ;;
        armeabi-v7a)
            prefix=$deps_prefix
            slang=${XRAY_SLANG_ROOT_ARMV7:-}
            native_dir="$build_dir/native"
            cpu=armv7-a
            triple=arm-linux-androideabi
            layer=${XRAY_ANDROID_VALIDATION_LAYER_ARMV7:-}
            ;;
    esac
    if [ "$native_config" != ReleaseMasterGold ]; then
        native_dir="$native_dir-$native_config"
    fi
    binary="$repo_dir/bin/$cpu/$native_config/libmain.so"
    dest="$project_dir/app/src/main/jniLibs/$1"
}

# Prepare the Java project once, using the same SDL sources for every ABI.
sdl_dir=
for abi in $abis; do
    select_abi "$abi"
    if [ -z "$sdl_dir" ]; then
        dependency_environment=$(native_dependencies "$abi" "$prefix" --apk)
    else
        dependency_environment=$(native_dependencies "$abi" "$prefix")
    fi
    eval "$dependency_environment"
    sdl_dir=${sdl_dir:-$SDL2_ANDROID_HOME}
    case "$abi" in
        x86) ANDROID_DEPS_PREFIX_X86=$ANDROID_DEPS_PREFIX ;;
        x86_64) ANDROID_DEPS_PREFIX_X86_64=$ANDROID_DEPS_PREFIX ;;
        arm64-v8a) deps_prefix64=$ANDROID_DEPS_PREFIX ;;
        armeabi-v7a) deps_prefix=$ANDROID_DEPS_PREFIX ;;
    esac
    if [ -z "$slang" ]; then
        slang=$("$script_dir/build-slang.sh" "$abi")
    fi
    if [ "${XRAY_ANDROID_SKIP_NATIVE_BUILD:-OFF}" != ON ]; then
        (
            if [ "$abi" = arm64-v8a ]; then unset LUAJIT_HOST_EXECUTABLE_PREFIX; fi
            XRAY_ANDROID_ABI="$abi" XRAY_SLANG_ROOT="$slang" ANDROID_DEPS_PREFIX="$ANDROID_DEPS_PREFIX" \
                XRAY_ANDROID_BUILD_DIR="$native_dir" XRAY_ANDROID_SHARED=ON \
                "$script_dir/build-android-native.sh" "-DXRAY_ENABLE_LTO=$android_lto" "$@" "-DCMAKE_BUILD_TYPE=$native_config"
        )
    fi
    if [ "$apk_arch" = universal ] && [ "$abi" = arm64-v8a ]; then
        # The second ABI can reuse the downloads. CMake stages SDKs before applying 32-bit fixes.
        for library in xray_bcdec xray_meshoptimizer xray_nvrhi xray_fsr3_android; do
            source_dir="$native_dir/_deps/$library-src"
            [ -d "$source_dir" ] || continue
            key=FETCHCONTENT_SOURCE_DIR_$(printf '%s' "$library" | tr '[:lower:]' '[:upper:]')
            case " $* " in *" -D$key="*|*" -D$key:"*) continue ;; esac
            set -- "$@" "-D$key=$source_dir"
        done
    fi
    for archive in src/Layers/xrRenderVK/xrRenderVK.a src/xrScriptEngine/xrScriptEngine.a; do
        if [ ! -f "$native_dir/$archive" ] || [ "$binary" -ot "$native_dir/$archive" ]; then
            echo "native APK library is older than its dependency $native_dir/$archive: $binary" >&2
            exit 1
        fi
    done
    mkdir -p "$dest"
    cp "$binary" "${binary}.link.d" "${binary}.link.json" "$dest/"
    cp "$slang/lib/libslang-compiler.so" "$ANDROID_DEPS_PREFIX/lib/libopenal.so" \
        "$ndk_host/sysroot/usr/lib/$triple/libc++_shared.so" "$dest/"
    if [ -n "$layer" ]; then
        cp "$layer" "$dest/libVkLayer_khronos_validation.so"
    fi
done

(
    set -- --project "$project_dir" --sdl-source "$sdl_dir"
    if [ "$packager" = gradle ]; then
        set -- --prepare-project "$@"
    fi
    for abi in $abis; do
        select_abi "$abi"
        set -- "$@" --version-header "$prefix/include/SDL2/SDL_version.h" --native-library "$dest/libmain.so"
    done
    "${XRAY_PYTHON:-python3}" "$script_dir/apk/stage_sdl_java.py" "$@"
)
sed "s/abiFilters .armeabi-v7a./$abi_filters/" \
    "$repo_dir/android/apk/app/build.gradle" > "$project_dir/app/build.gradle"
version_file="$project_dir/android-version.txt"
"${XRAY_PYTHON:-python3}" "$script_dir/update-version.py" --output "$version_file"
"${XRAY_PYTHON:-python3}" "$repo_dir/android/apk/generate-options.py" --check
cp "$repo_dir/android/apk/app/src/main/AndroidManifest.xml" "$project_dir/app/src/main/AndroidManifest.xml"
mkdir -p "$project_dir/app/src/main/java/org/openxray/app"
cp "$repo_dir/android/apk/app/src/main/java/org/openxray/app/"*.java \
    "$project_dir/app/src/main/java/org/openxray/app/"
mkdir -p "$project_dir/app/src/main/res"
cp -R "$repo_dir/android/apk/app/src/main/res/." "$project_dir/app/src/main/res/"
asset_root="$project_dir/app/src/main/assets"
remove_path "$asset_root"
mkdir -p "$asset_root/gamedata"
cp "$repo_dir/src/xr_3da/splash_oxr.bmp" "$asset_root/logo.bmp"
cp "$repo_dir/res/fsgame.ltx" "$asset_root/fsgame.ltx"
for abi in $abis; do
    case "$abi" in
        arm64-v8a|x86_64)
            select_abi "$abi"
            cp "$native_dir/BetterFSR3-MIT.txt" "$asset_root/"
            ;;
    esac
done
cp -R "$repo_dir/res/gamedata/." "$asset_root/gamedata/"
# Compiler scratch files and an accidentally nested output directory are not
# engine assets, including after an interrupted local shader build.
find "$asset_root/gamedata/shaders/vk" -maxdepth 1 -type f -name 'tmp????????.spv' -delete
remove_path "$asset_root/gamedata/shaders/vk/vk"
remove_path "$asset_root/gamedata/shaders/compile.py"
"${XRAY_PYTHON:-python3}" "$repo_dir/tools/check_vulkan_shader_assets.py" \
    --shader-root "$asset_root/gamedata/shaders" \
    --manifest "$repo_dir/res/gamedata/shaders/vk/opaque-variants.json" \
    --manifest "$repo_dir/res/gamedata/shaders/vk/level-bindless-vertex-variants.json" \
    --manifest "$repo_dir/res/gamedata/shaders/vk/level-bindless-fragment-variants.json"
cp "$repo_dir"/android/apk/quality_*.ltx "$asset_root/gamedata/configs/"
"${XRAY_PYTHON:-python3}" "$repo_dir/tools/write_android_engine_bundle_marker.py" "$asset_root/gamedata"
if [ -d "$asset_root/gamedata/gamedata" ]; then
    echo "APK asset staging unexpectedly nested gamedata inside itself" >&2
    exit 1
fi

"${XRAY_PYTHON:-python3}" "$script_dir/apk/verify_native_dependencies.py" --readelf "$ndk_readelf" \
    --sysroot "$ndk_host/sysroot" --gradle "$repo_dir/android/apk/app/build.gradle" \
    "$project_dir/app/src/main/jniLibs"
for abi in $abis; do
    unlink "$project_dir/app/src/main/jniLibs/$abi/libmain.so.link.d"
    unlink "$project_dir/app/src/main/jniLibs/$abi/libmain.so.link.json"
done

if [ ! -x "$ndk_strip" ]; then
    echo "Android NDK llvm-strip is required for APK packaging" >&2
    exit 2
fi
for abi in $abis; do
    packaged_main="$project_dir/app/src/main/jniLibs/$abi/libmain.so"
    dest=$(dirname "$packaged_main")
    "$ndk_strip" --strip-unneeded "$packaged_main" "$dest/libopenal.so" "$dest/libslang-compiler.so" "$dest/libc++_shared.so"
    if "$ndk_readelf" -S "$packaged_main" | grep -q '[.]debug_'; then
        echo "Native debug sections must not be packaged in the APK: $packaged_main" >&2
        exit 1
    fi
done

if [ "$packager" = sdk ]; then
    apk="$project_dir/app-sdk-unsigned.apk"
    "${XRAY_PYTHON:-python3}" "$script_dir/apk/package-sdk.py" --project "$project_dir" --output "$apk" \
        --variant "$gradle_variant" --sdk "$sdk_dir" --tools "$XRAY_ANDROID_BUILD_TOOLS" --java "$JAVA_HOME"
else
    chmod +x "$project_dir/gradlew"
    (
        cd "$project_dir"
        set -- --no-daemon --warning-mode all
        if [ -n "${CMAKE_BUILD_PARALLEL_LEVEL:-}" ]; then
            set -- "$@" --max-workers "$CMAKE_BUILD_PARALLEL_LEVEL"
        fi
        if [ "${XRAY_ANDROID_GRADLE_OFFLINE:-OFF}" = "ON" ]; then
            set -- "$@" --offline
        fi
        if [ "$gradle_variant" = release ] && [ "$skip_vital_lint" = ON ]; then
            set -- "$@" -x lintVitalAnalyzeRelease -x lintVitalReportRelease -x lintVitalRelease
        fi
        if [ -n "$gradle_bin" ]; then
            "$gradle_bin" "$@" --build-cache "assemble$gradle_task_variant"
        else
            ./gradlew "$@" --build-cache "assemble$gradle_task_variant"
        fi
    )

    if [ "$gradle_variant" = release ]; then
        apk="$project_dir/app/build/outputs/apk/release/app-release-unsigned.apk"
    else
        apk="$project_dir/app/build/outputs/apk/debug/app-debug.apk"
    fi
fi
"${XRAY_PYTHON:-python3}" "$repo_dir/tools/check_vulkan_shader_assets.py" \
    --shader-root "$asset_root/gamedata/shaders" \
    --manifest "$repo_dir/res/gamedata/shaders/vk/opaque-variants.json" \
    --manifest "$repo_dir/res/gamedata/shaders/vk/level-bindless-vertex-variants.json" \
    --manifest "$repo_dir/res/gamedata/shaders/vk/level-bindless-fragment-variants.json" \
    --apk "$apk"
for abi in $abis; do
    select_abi "$abi"
    "${XRAY_PYTHON:-python3}" "$repo_dir/tools/check_android_vulkan_route.py" \
        --repo "$repo_dir" --sdl-root "$sdl_dir" --native-lib "$binary" --abi "$abi" \
        --readelf "$ndk_readelf" --apk "$apk"
done
mkdir -p "$repo_dir/build"
"${XRAY_PYTHON:-python3}" "$script_dir/update-version.py" --output "$version_file" --check
port_version=$(sed -n '1p' "$version_file" | tr -d '\r')
port_version_code=$(sed -n '2p' "$version_file" | tr -d '\r')
suffix=$gradle_variant
if [ "$native_config" != ReleaseMasterGold ]; then
    suffix=$native_config-$suffix
fi
output_apk="$repo_dir/build/openxray-$apk_arch-launcher-v$port_version-$suffix.apk"

# Align uncompressed native libraries to 16 KiB before signing.
build_tools_dir=$XRAY_ANDROID_BUILD_TOOLS
zipalign_bin="$build_tools_dir/zipalign$ndk_exe_suffix"
aapt_bin="$build_tools_dir/aapt$ndk_exe_suffix"
apksigner_jar="$build_tools_dir/lib/apksigner.jar"
if [ ! -x "$zipalign_bin" ] || [ ! -x "$aapt_bin" ] || [ ! -f "$apksigner_jar" ]; then
    echo "Android SDK build-tools with aapt, zipalign and apksigner are required" >&2
    exit 2
fi

apk_badging=$("$aapt_bin" dump badging "$apk")
if ! printf '%s\n' "$apk_badging" | grep -Fq "versionCode='$port_version_code' versionName='$port_version'"; then
    echo "APK has a stale launcher version (expected $port_version / $port_version_code)" >&2
    exit 1
fi
"${XRAY_PYTHON:-python3}" - "$apk" "$asset_root" "$project_dir/app/src/main/jniLibs" $abis <<'PY'
from collections import Counter
from pathlib import Path
import sys
from zipfile import ZipFile

apk, assets, native_libs = map(Path, sys.argv[1:4])
expected_abis = set(sys.argv[4:])
with ZipFile(apk) as archive:
    entries = archive.namelist()
    duplicates = sorted(name for name, count in Counter(entries).items() if count > 1)
    if duplicates:
        sys.exit("Duplicate APK entries:\n" + "\n".join(duplicates))
    if any(name.startswith("assets/gamedata/gamedata/") for name in entries):
        sys.exit("APK contains a duplicate nested gamedata tree")
    packaged_abis = {name.split("/")[1] for name in entries if name.startswith("lib/") and name.count("/") >= 2}
    if packaged_abis != expected_abis:
        sys.exit("Unexpected APK ABIs: " + ", ".join(sorted(packaged_abis)))

    fingerprint = "gamedata/openxray-bundle.sha256"
    if "assets/" + fingerprint not in entries or archive.read("assets/" + fingerprint) != (assets / fingerprint).read_bytes():
        sys.exit("APK contains stale engine gamedata fingerprint")
    for abi in sorted(expected_abis):
        for staged in sorted((native_libs / abi).glob("*.so")):
            name = f"lib/{abi}/{staged.name}"
            if name not in entries:
                sys.exit(f"APK omits {abi}/{staged.name}")
            with archive.open(name) as packed, staged.open("rb") as source:
                for block in iter(lambda: packed.read(1024 * 1024), b""):
                    if block != source.read(len(block)):
                        sys.exit(f"APK contains a stale {abi}/{staged.name}")
                if source.read(1):
                    sys.exit(f"APK contains a truncated {abi}/{staged.name}")
PY

if [ -n "${ANDROID_DEBUG_KEYSTORE:-}" ]; then
    debug_keystore=$ANDROID_DEBUG_KEYSTORE
elif [ -n "${ANDROID_USER_HOME:-}" ]; then
    debug_keystore="$ANDROID_USER_HOME/debug.keystore"
elif [ -n "${HOME:-}" ]; then
    debug_keystore="$HOME/.android/debug.keystore"
else
    echo "Set ANDROID_DEBUG_KEYSTORE when HOME and ANDROID_USER_HOME are unavailable" >&2
    exit 2
fi
export ANDROID_DEBUG_KEYSTORE_PASS="${ANDROID_DEBUG_KEYSTORE_PASS:-android}"
export ANDROID_DEBUG_KEY_PASS="${ANDROID_DEBUG_KEY_PASS:-android}"
if [ ! -f "$debug_keystore" ]; then
    if [ -n "${ANDROID_DEBUG_KEYSTORE:-}" ]; then
        echo "Android signing keystore does not exist: $debug_keystore" >&2
        exit 2
    fi
    mkdir -p "$(dirname "$debug_keystore")"
    "$JAVA_HOME/bin/keytool$ndk_exe_suffix" -genkeypair -keystore "$debug_keystore" -storetype JKS \
        -storepass:env ANDROID_DEBUG_KEYSTORE_PASS \
        -keypass:env ANDROID_DEBUG_KEY_PASS \
        -alias "${ANDROID_DEBUG_KEY_ALIAS:-androiddebugkey}" \
        -dname "CN=Android Debug,O=Android,C=US" -keyalg RSA -keysize 2048 -validity 10000
fi

aligned_apk="$project_dir/app-16k-aligned.apk"
"$zipalign_bin" -f -P 16 4 "$apk" "$aligned_apk"
"$JAVA_HOME/bin/java$ndk_exe_suffix" -jar "$apksigner_jar" sign \
    --ks "$debug_keystore" \
    --ks-pass env:ANDROID_DEBUG_KEYSTORE_PASS \
    --key-pass env:ANDROID_DEBUG_KEY_PASS \
    --ks-key-alias "${ANDROID_DEBUG_KEY_ALIAS:-androiddebugkey}" \
    --v4-signing-enabled false \
    --out "$output_apk" \
    "$aligned_apk"
unset ANDROID_DEBUG_KEYSTORE_PASS ANDROID_DEBUG_KEY_PASS
unlink "$aligned_apk"
"$zipalign_bin" -c -P 16 4 "$output_apk"
"$JAVA_HOME/bin/java$ndk_exe_suffix" -jar "$apksigner_jar" verify "$output_apk"
"${XRAY_PYTHON:-python3}" "$script_dir/create-update-manifest.py" \
    --apk "$output_apk" --version-file "$version_file" \
    --output "$build_dir/android-update.json"
printf '%s\n' "$output_apk"

manifest="$build_dir/build-manifest.txt"
{
    echo "repo_commit=${XRAY_SOURCE_COMMIT:-$(git -C "$repo_dir" rev-parse HEAD)}"
    echo "native_config=$native_config"
    echo "version=$port_version"
    echo "version_code=$port_version_code"
    echo "ndk=$ndk_dir"
    echo "sdk=$sdk_dir"
    echo "deps_armv7=$deps_prefix"
    echo "deps_arm64=$deps_prefix64"
    echo "sdl=$sdl_dir"
    echo "arm_mode=${XRAY_ANDROID_ARM_MODE:-arm}"
    echo "lto=$android_lto"
} > "$manifest"
echo "Build manifest: $manifest"
echo "Android release update manifest: $build_dir/android-update.json"
