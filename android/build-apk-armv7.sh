#!/bin/sh
set -eu

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
repo_dir=$(CDPATH= cd -- "$script_dir/.." && pwd)

sdk_environment=$(python3 "$script_dir/sdk-environment.py")
eval "$sdk_environment"
ndk_dir=$ANDROID_NDK_HOME
sdk_dir=$ANDROID_SDK_ROOT
deps_prefix=${ANDROID_DEPS_PREFIX:-}
if [ -n "$deps_prefix" ]; then
    dependency_environment=$(python3 "$script_dir/native-dependencies.py" armeabi-v7a --apk --prefix "$deps_prefix")
else
    dependency_environment=$(python3 "$script_dir/native-dependencies.py" armeabi-v7a --apk)
fi
eval "$dependency_environment"
deps_prefix=$ANDROID_DEPS_PREFIX
sdl_dir=$SDL2_ANDROID_HOME
gradle_bin=${GRADLE_BIN:-}
android_lto=${XRAY_ANDROID_ENABLE_LTO:-OFF}
build_dir=${XRAY_ANDROID_APK_BUILD_DIR:-"$repo_dir/build/android-apk-armv7"}
case "$(uname -s)" in
    MINGW*|MSYS*|CYGWIN*) ndk_host_tag=windows-x86_64; executable_suffix=.exe ;;
    Darwin*) ndk_host_tag=darwin-x86_64; executable_suffix= ;;
    *) ndk_host_tag=linux-x86_64; executable_suffix= ;;
esac
ndk_host="$ndk_dir/toolchains/llvm/prebuilt/$ndk_host_tag"
ndk_readelf="$ndk_host/bin/llvm-readelf$executable_suffix"
ndk_strip="$ndk_host/bin/llvm-strip$executable_suffix"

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
if [ -z "$sdk_dir" ] || [ ! -x "$sdk_dir/platform-tools/adb$executable_suffix" ]; then
    echo "ANDROID_SDK_ROOT must point to an installed Android SDK" >&2
    exit 2
fi
if [ ! -f "$deps_prefix/include/SDL2/SDL_version.h" ]; then
    echo "ANDROID_DEPS_PREFIX must contain the Android/armeabi-v7a dependency prefix" >&2
    exit 2
fi
if [ -z "$sdl_dir" ] || [ ! -f "$sdl_dir/android-project/gradlew" ]; then
    echo "SDL2_ANDROID_HOME must point to an SDL2 source tree with android-project" >&2
    exit 2
fi

native_build_dir="$build_dir/native"
ANDROID_NDK_HOME="$ndk_dir" \
ANDROID_DEPS_PREFIX="$deps_prefix" \
XRAY_ANDROID_BUILD_DIR="$native_build_dir" \
XRAY_ANDROID_SHARED=ON \
"$script_dir/build-armv7.sh" "-DXRAY_ENABLE_LTO=$android_lto" "$@"

native_lib="$repo_dir/bin/armv7-a/ReleaseMasterGold/libmain.so"
if [ ! -f "$native_lib" ]; then
    echo "native APK library was not produced: $native_lib" >&2
    exit 1
fi

project_dir=$(mktemp -d "$build_dir/gradle-project.XXXXXXXX")
trap 'remove_path "$project_dir"' EXIT
python3 "$script_dir/apk/stage_sdl_java.py" --prepare-project --project "$project_dir" \
    --version-header "$deps_prefix/include/SDL2/SDL_version.h" --sdl-source "$sdl_dir"

cp "$repo_dir/android/apk/app/build.gradle" "$project_dir/app/build.gradle"
cp "$repo_dir/android/PORT_VERSION" "$project_dir/android-version.txt"
python3 "$repo_dir/android/apk/generate-options.py" --check
cp "$repo_dir/android/apk/app/src/main/AndroidManifest.xml" "$project_dir/app/src/main/AndroidManifest.xml"
mkdir -p "$project_dir/app/src/main/java/org/openxray/app"
cp "$repo_dir/android/apk/app/src/main/java/org/openxray/app/"*.java \
    "$project_dir/app/src/main/java/org/openxray/app/"
mkdir -p "$project_dir/app/src/main/res/values"
cp "$repo_dir/android/apk/app/src/main/res/values/strings.xml" "$project_dir/app/src/main/res/values/strings.xml"
cp "$repo_dir/android/apk/app/src/main/res/values/styles.xml" "$project_dir/app/src/main/res/values/styles.xml"
asset_root="$project_dir/app/src/main/assets"
remove_path "$asset_root"
mkdir -p "$asset_root/gamedata"
cp "$repo_dir/res/fsgame.ltx" "$asset_root/fsgame.ltx"
cp -R "$repo_dir/res/gamedata/." "$asset_root/gamedata/"
# Compiler scratch files and an accidentally nested output directory are not
# engine assets, including after an interrupted local shader build.
find "$asset_root/gamedata/shaders/vk" -maxdepth 1 -type f -name 'tmp????????.spv' -delete
remove_path "$asset_root/gamedata/shaders/vk/vk"
python3 "$repo_dir/tools/check_vulkan_shader_assets.py" \
    --shader-root "$asset_root/gamedata/shaders" \
    --manifest "$repo_dir/res/gamedata/shaders/vk/opaque-variants.json"
cp "$repo_dir"/android/apk/quality_*.ltx "$asset_root/gamedata/configs/"
if [ -d "$asset_root/gamedata/gamedata" ]; then
    echo "APK asset staging unexpectedly nested gamedata inside itself" >&2
    exit 1
fi

native_lib_dir="$project_dir/app/src/main/jniLibs/armeabi-v7a"
mkdir -p "$native_lib_dir"
cp "$native_lib" "$native_lib_dir/libmain.so"
cp "$deps_prefix/lib/libopenal.so" "$native_lib_dir/libopenal.so"
cp "$ndk_host/sysroot/usr/lib/arm-linux-androideabi/libc++_shared.so" \
    "$native_lib_dir/libc++_shared.so"
# Optional official validation binary, supplied by the Android Vulkan SDK.
# Keep it out of release builds and ensure the ELF matches the packaged ABI.
if [ -n "${XRAY_ANDROID_VALIDATION_LAYER_ARMV7:-}" ]; then
    validation_layer=$XRAY_ANDROID_VALIDATION_LAYER_ARMV7
    if [ ! -f "$validation_layer" ]; then
        echo "Android validation layer does not exist: $validation_layer" >&2
        exit 2
    fi
    if ! "$ndk_readelf" -h "$validation_layer" | grep -Eq 'Machine:.*ARM($|[[:space:]])'; then
        echo "Android validation layer must be an ARMv7 ELF" >&2
        exit 2
    fi
    cp "$validation_layer" "$native_lib_dir/libVkLayer_khronos_validation.so"
fi

if [ -x "$ndk_strip" ]; then
    "$ndk_strip" --strip-unneeded \
        "$native_lib_dir/libmain.so" \
        "$native_lib_dir/libopenal.so" \
        "$native_lib_dir/libc++_shared.so"
fi

chmod +x "$project_dir/gradlew"
(
    cd "$project_dir"
    set --
    if [ "${XRAY_ANDROID_GRADLE_OFFLINE:-OFF}" = "ON" ]; then
        set -- --offline
    fi
    if [ -n "$gradle_bin" ]; then
        "$gradle_bin" "$@" --no-daemon --no-build-cache clean assembleDebug
    else
        ./gradlew "$@" --no-daemon --no-build-cache clean assembleDebug
    fi
)

apk="$project_dir/app/build/outputs/apk/debug/app-debug.apk"
python3 "$repo_dir/tools/check_vulkan_shader_assets.py" \
    --shader-root "$asset_root/gamedata/shaders" \
    --manifest "$repo_dir/res/gamedata/shaders/vk/opaque-variants.json" \
    --apk "$apk"
python3 "$repo_dir/tools/check_android_vulkan_route.py" \
    --repo "$repo_dir" --sdl-root "$sdl_dir" --native-lib "$native_lib" \
    --readelf "$ndk_readelf" --apk "$apk"
mkdir -p "$repo_dir/build"
port_version=$(sed -n '1p' "$project_dir/android-version.txt" | tr -d '\r')
port_version_code=$(sed -n '2p' "$project_dir/android-version.txt" | tr -d '\r')
if ! cmp -s "$script_dir/PORT_VERSION" "$project_dir/android-version.txt"; then
    echo "Android version changed during the build; rebuild from a stable commit" >&2
    exit 1
fi
output_apk="$repo_dir/build/openxray-armv7-launcher-v$port_version-debug.apk"

# Align uncompressed native libraries to 16 KiB before signing.
build_tools_dir=$(find "$sdk_dir/build-tools" -mindepth 1 -maxdepth 1 -type d -print | sort -V | tail -1)
zipalign_bin="$build_tools_dir/zipalign$executable_suffix"
aapt_bin="$build_tools_dir/aapt$executable_suffix"
# The JAR exists on both hosts and avoids invoking a batch file from Git Bash.
apksigner_jar="$build_tools_dir/lib/apksigner.jar"
if [ ! -x "$zipalign_bin" ] || [ ! -f "$apksigner_jar" ] || [ ! -x "$aapt_bin" ]; then
    echo "Android SDK build-tools with aapt, zipalign and apksigner are required" >&2
    exit 2
fi

apk_badging=$("$aapt_bin" dump badging "$apk")
if ! printf '%s\n' "$apk_badging" | grep -Fq "versionCode='$port_version_code' versionName='$port_version'"; then
    echo "Gradle produced an APK with a stale launcher version (expected $port_version / $port_version_code)" >&2
    exit 1
fi
if ! unzip -p "$apk" lib/armeabi-v7a/libmain.so | cmp - "$native_lib_dir/libmain.so"; then
    echo "Gradle produced an APK with a stale native engine" >&2
    exit 1
fi
if [ -n "${XRAY_ANDROID_VALIDATION_LAYER_ARMV7:-}" ] &&
    ! unzip -p "$apk" lib/armeabi-v7a/libVkLayer_khronos_validation.so |
        cmp - "$native_lib_dir/libVkLayer_khronos_validation.so"; then
    echo "Gradle did not package the requested Vulkan validation layer" >&2
    exit 1
fi
packaged_abis=$(zipinfo -1 "$apk" | sed -n 's#^lib/\([^/]*\)/.*#\1#p' | sort -u)
if [ "$packaged_abis" != "armeabi-v7a" ]; then
    echo "Gradle produced unexpected APK ABIs: $packaged_abis" >&2
    exit 1
fi
if zipinfo -1 "$apk" | grep -q '^assets/gamedata/gamedata/'; then
    echo "Gradle packaged a duplicate nested gamedata tree" >&2
    exit 1
fi
duplicate_entries=$(zipinfo -1 "$apk" | sort | uniq -d)
if [ -n "$duplicate_entries" ]; then
    echo "Gradle produced duplicate APK entries:" >&2
    echo "$duplicate_entries" >&2
    exit 1
fi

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
if [ ! -f "$debug_keystore" ]; then
    echo "Gradle did not create the debug keystore: $debug_keystore" >&2
    exit 2
fi

aligned_apk="$build_dir/app-debug-16k-aligned.apk"
"$zipalign_bin" -f -P 16 4 "$apk" "$aligned_apk"
"$JAVA_HOME/bin/java$executable_suffix" -jar "$apksigner_jar" sign \
    --ks "$debug_keystore" \
    --ks-pass "pass:${ANDROID_DEBUG_KEYSTORE_PASS:-android}" \
    --key-pass "pass:${ANDROID_DEBUG_KEY_PASS:-android}" \
    --ks-key-alias "${ANDROID_DEBUG_KEY_ALIAS:-androiddebugkey}" \
    --v4-signing-enabled false \
    --out "$output_apk" \
    "$aligned_apk"
unlink "$aligned_apk"
"$zipalign_bin" -c -P 16 4 "$output_apk"
"$JAVA_HOME/bin/java$executable_suffix" -jar "$apksigner_jar" verify "$output_apk"
python3 "$script_dir/create-update-manifest.py" \
    --apk "$output_apk" \
    --output "$build_dir/android-update.json"
printf '%s\n' "$output_apk"

manifest="$build_dir/build-manifest.txt"
{
    echo "repo_commit=$(git -C "$repo_dir" rev-parse HEAD)"
    echo "version=$port_version"
    echo "version_code=$port_version_code"
    echo "ndk=$ndk_dir"
    echo "sdk=$sdk_dir"
    echo "deps=$deps_prefix"
    echo "sdl=$sdl_dir"
    echo "arm_mode=${XRAY_ANDROID_ARM_MODE:-arm}"
    echo "lto=$android_lto"
} > "$manifest"
echo "Build manifest: $manifest"
echo "Android release update manifest: $build_dir/android-update.json"
