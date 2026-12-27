# Building OpenXRay for Android

The Android port is maintained in this fork and is not an upstream OpenXRay
release target. It builds an APK containing the launcher and native engine.
Game data is supplied separately.

Use an ARM64 APK on modern Android devices. The build scripts assemble the launcher
and the native engine, and can package ARMv7 and ARM64 together for devices that
need either ABI. Game assets must come from a separate Call of Pripyat installation.

Both ABIs support Vulkan when the driver passes the runtime probe. Both use
the NVRHI Vulkan backend, runtime Slang compiler and FidelityFX integration.
Individual features still depend on driver capabilities.

On ARM64 and x86_64, FSR 3.1 upscaling uses
[Better FSR3 Android](https://github.com/octavia-23/better-fsr3-android/tree/b272bcbeedfd97508a6c965901c20729f66a9b8c)
when Vulkan 1.2, 16-bit shader arithmetic and the required image formats are
available. ARM builds retain the AMD FidelityFX backend for frame generation
and as a fallback. The x86_64 build falls back to temporal upscaling.
Use `-vk-profile-passes` to see the first Better FSR3 dispatch and its input
and output dimensions in the log.

## Supported configuration

| Component | Value |
|---|---|
| Host | x86-64 Linux and Windows (Git Bash) |
| Android version | API 24 (Android 7.0) or newer |
| ABI | `arm64-v8a`, `armeabi-v7a`, `x86`, `x86_64` |
| Native API level | 24 |
| Compile and target SDK | 37 |
| NDK used by the current scripts | r30 (`30.0.16248370`) |
| CMake | 3.23 or newer |
| Java | JDK 17 |
| Gameplay renderer | OpenGL ES 3.1 or Vulkan; RT features are optional on Vulkan 1.1+ devices with the required extensions |

The Android Vulkan renderer uses Slang for runtime HLSL-to-SPIR-V
fallbacks. `build-android-native.sh` builds the pinned Slang `v2026.22` release
for `armeabi-v7a`, `arm64-v8a`, `x86` or `x86_64` when `XRAY_SLANG_ROOT` is not set. Set `XRAY_SLANG_SOURCE_DIR`
to reuse a local checkout or `XRAY_SLANG_ROOT` to use an existing install.

New launcher profiles select Vulkan by default. An existing saved renderer
choice remains in effect, and OpenGL ES is still selectable in the launcher.

An ARMv7-only APK requires device support for 32-bit applications. The OpenGL
ES driver must expose at least four draw buffers and four color attachments.
The ARMv7 engine remains subject to the 32-bit address-space limit.

Call of Pripyat is the intended game profile. The SoC and CS entries in the
launcher only pass `-soc` or `-cs`; they do not make those games supported by
this port.

## Build from a checkout

For a fresh Windows or Ubuntu host, follow the [release setup guide](../doc/build-release.md).

Install the host development tools for your platform. The scripts use Git,
Python 3.12 or later, CMake, Ninja, a host C/C++ toolchain, and the shell
utilities supplied by Git Bash on Windows or by a Linux distribution.
For builds under WSL, use a checkout on the Linux filesystem so dependency
archives can create symbolic links.
On Ubuntu, install `zip`, `unzip` and `glslang-tools`. An optimizing
`glslangValidator` on PATH avoids building glslang through vcpkg.
ARMv7 and x86 builds run 32-bit LuaJIT tools. On Windows the SDK setup
checks that the host compiler can link a static 32-bit executable. It tries
compilers on PATH and Clang from Visual Studio Build Tools if installed.
If neither is available, it downloads a pinned LLVM-MinGW archive,
verifies its SHA-256 digest and caches the toolchain under `build/`.
Set `LUAJIT_HOST_C_COMPILER` to select a compiler explicitly. Installed-only
builds require a working local compiler or a cached toolchain.
Linux hosts need i386 execution or QEMU user-mode emulation.

```sh
git clone --branch dev https://github.com/r0shn1ch/xray-16.git
cd xray-16
python3 tools/build-release.py android
```

On Windows use `python tools/build-release.py android` from cmd or PowerShell.
Install Git for Windows and the x86-64 MinGW GCC and G++ tools on PATH.
The release command packages ARM64 and ARMv7 in one APK. Use
`--android-abi arm64`, `armv7`, `x86` or `x86_64` for a single architecture.
The default universal APK includes both ARM architectures. To build a 32-bit emulator APK, run
`python tools/build-release.py android --android-abi x86 --config Debug`.
The native configurations are `Debug`, `Mixed`, `Release` and `ReleaseMasterGold` (default).
Debug and Mixed produce a debuggable APK. Gradle is the default packager.
For local builds, `--android-packager sdk` uses AAPT2, javac and D8 directly.
It skips Gradle downloads and Android Lint. Use `XRAY_ANDROID_PACKAGER=sdk`
with `build-apk-dual.sh` for the same option.
The release command downloads missing dependencies by default. Use `--jobs 4` to limit
parallel builds of vcpkg packages, Slang and the engine. A GitHub source
ZIP lacks submodules. Use a Git clone for automatic setup.
After the first successful build, repeat the same command with `--offline`
to reuse the SDK, native dependencies, renderer sources and, when applicable, the Gradle cache.

For a debug launcher use `XRAY_ANDROID_ARM64_ONLY=ON ./android/build-apk-dual.sh` in Bash.

Omit `XRAY_ANDROID_ARM64_ONLY` for a dual-ABI package. For an ARMv7-only
package, run `./android/build-apk-armv7.sh`. All three modes use the same
launcher packaging and verification steps. Set
`XRAY_ANDROID_GRADLE_VARIANT=release` for a release package. The APK and its
update manifest are written under `build/`.

The scripts initialize the Android source submodules and reuse an installed
Android SDK, NDK, JDK and vcpkg when available.
The SDK Manager installs packages that are missing, and the scripts fetch
pinned tooling and build the native libraries when no existing prefix is
specified. Gradle installs its pinned distribution, and SDL's Java classes
are staged from the version matching the native SDL headers. Engine assets
and embedded shaders come from the checkout.

Use `ANDROID_SDK_ROOT`, `ANDROID_NDK_HOME`, `JAVA_HOME`, `VCPKG_ROOT` or
`GRADLE_BIN` to select an existing installation. To use a prepared native prefix, set
`ANDROID_DEPS_PREFIX_ARM64` or `ANDROID_DEPS_PREFIX_ARMV7` for the APK
builder, or `ANDROID_DEPS_PREFIX` for a native build. A custom SDL source
can be selected with `SDL2_ANDROID_HOME`. Its version must match across ABIs.
The FidelityFX shader compiler is reused or built for the host.
When switching between Windows and Linux, keep separate SDKs and NDKs.
You can share the Android native prefix and ABI-specific Slang installs
(`XRAY_SLANG_ROOT_ARMV7` or `XRAY_SLANG_ROOT_ARM64`) across
hosts for matching ABI, toolchain and dependency versions. Pass
`--renderer-sources <previous-build>/_deps` to reuse renderer sources.
The default mode fetches FidelityFX for the current host if the supplied
checkout lacks its shader tools.

To build just the engine for a specific ABI:

```sh
XRAY_ANDROID_ABI=arm64-v8a ./android/build-android-native.sh -DCMAKE_BUILD_TYPE=ReleaseMasterGold
```

## Install and run

```sh
adb devices
adb shell getprop ro.product.cpu.abilist
apk=$(python3 -c 'import json; print(json.load(open("build/android-apk-dual/android-update.json"))["apk_file"])')
adb install -r "build/$apk"
adb shell am start -n org.openxray.stalker/org.openxray.app.LauncherActivity
```

The ARM64 APK needs `arm64-v8a` in the device ABI list. If `adb install -r` reports a
signature mismatch, the installed APK was signed with another key. Uninstall
it before installing the new build; the uninstall removes launcher preferences
but does not remove game data stored outside the app:

```sh
adb uninstall org.openxray.stalker
adb install "build/openxray-arm64-launcher-v$version-debug.apk"
```

On Android 11 and newer, grant **All files access**. On Android 8-10, grant the
requested storage permissions. Select a normal shared-storage directory such
as `/storage/emulated/0/STALKER`; document-provider and cloud URIs are not
supported. The directory must contain `fsgame.ltx` and the original game
resources. The launcher also verifies that `<STALKER>/_appdata_` is writable.

The launcher does not rewrite archives, textures, shaders or `fsgame.ltx`.
Runtime data uses the normal desktop paths:

```text
<STALKER>/_appdata_/user.ltx
<STALKER>/_appdata_/savedgames/
<STALKER>/_appdata_/screenshots/
<STALKER>/_appdata_/logs/
```

## Renderer selection

The launcher can request the separate Vulkan gameplay module. `Auto` selects it
only when the Vulkan probe and required game shaders pass, then selects GLES
otherwise. Explicit Vulkan requests fail if those requirements are missing.

The launcher can run GLES and Vulkan smoke tests without game data. The Vulkan
test draws depth-tested indexed, lit geometry and a textured UI overlay, reads back one pixel
from each draw and presents three frames.
A passing smoke test verifies a small render path only; it does not prove that
a level can be loaded or rendered correctly.

## Diagnostics

Start with a clean logcat, reproduce the problem, then collect Android and game
logs:

```sh
adb logcat -c
adb shell am force-stop org.openxray.stalker
adb shell am start -n org.openxray.stalker/org.openxray.app.LauncherActivity
# Reproduce the problem.
adb logcat -d -b all -v threadtime OpenXRay:I DEBUG:E '*:S' > openxray-logcat.txt
adb logcat -d -b crash -v threadtime > openxray-crash.txt
adb pull /sdcard/STALKER/_appdata_/logs openxray-game-logs
```

Replace `/sdcard/STALKER` with the directory selected in the launcher.
Symbolicate a native crash with the
unstripped `libmain.so` from the exact APK build.

## Maintainer checks

```sh
python3 tests/test_android_version.py
python3 android/apk/generate-options.py --check
```

`android/PORT_VERSION` records the base `versionName` and `versionCode`.
With Git history available, packaging counts first-parent commits since the
last version change and writes the result to the temporary Gradle project.
Gradle, the APK filename and the update manifest use the same snapshot.
Use a full checkout to account for commits beyond a shallow clone boundary.
The nightly workflow overrides only the snapshot's `versionCode` for both ABIs.

To keep the tracked version current on each commit, enable the optional hook
with `git config core.hooksPath .githooks` or run
`python3 android/update-version.py --pending` and stage `android/PORT_VERSION`
before committing. Verify the committed version with
`python3 android/update-version.py --check`.

Launcher behavior is described in [apk/README.md](apk/README.md).
