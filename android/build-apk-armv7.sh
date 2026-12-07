#!/bin/sh
set -eu

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
repo_dir=$(CDPATH= cd -- "$script_dir/.." && pwd)

export XRAY_ANDROID_ARMV7_ONLY=ON
export XRAY_ANDROID_ARM64_ONLY=OFF
export ANDROID_DEPS_PREFIX_ARMV7=${ANDROID_DEPS_PREFIX_ARMV7:-${ANDROID_DEPS_PREFIX:-}}
export XRAY_ANDROID_APK_BUILD_DIR=${XRAY_ANDROID_APK_BUILD_DIR:-"$repo_dir/build/android-apk-armv7"}
exec "$script_dir/build-apk-dual.sh" "$@"
