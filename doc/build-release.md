# Release builds from a fresh machine

These commands build the fork's `dev` branch on x86-64 hosts. Use a short
checkout path such as `C:\src\xray-16` on NTFS. Git can reject checkouts on
exFAT because the filesystem does not record file ownership. Under WSL use
the Linux filesystem.

GitHub source ZIPs omit submodules. The first build needs Internet access
for submodules, native dependencies and renderer sources. Where Git supports
it, the build script uses sparse checkout for new GLI, Dear ImGui and AMD AGS
submodules to skip sample assets and unused libraries. To expand a checkout,
run `git -C Externals/gli sparse-checkout disable` online, substituting
`imgui` or `AGS_SDK` for `gli` as needed.

All targets accept `--config Debug`, `Mixed`, `Release` and
`ReleaseMasterGold` (default). Keep the same configuration for `--code-only`.
For a single Android ABI, use `--android-abi arm64`, `armv7`, `x86` or
`x86_64`. The default `universal` APK contains ARM64 and ARMv7.

## Windows 10 or 11 x64

Install the following using their standalone installers. WinGet and PowerShell 7
are optional. The default x64 build uses Python to download and verify the
pinned vcpkg executable. vcpkg can fetch a portable PowerShell 7 if needed.
Keep [Windows PowerShell 5.1](https://learn.microsoft.com/en-us/powershell/scripting/install/install-powershell-on-windows)
(`powershell.exe`), included with Windows, available for third-party scripts.

1. Install [Git for Windows](https://gitforwindows.org/) with Git Bash and
   command-line access, and [Python 3.12 or newer](https://www.python.org/downloads/windows/)
   with `python.exe` on PATH.
2. In [Visual Studio Build Tools](https://learn.microsoft.com/en-us/cpp/overview/acquire-msvc),
   select Desktop development with C++, MSVC v143 or v145 x64/x86, a Windows
   SDK, C++ Clang tools for Windows and C++ CMake tools for Windows. The script
   looks for CMake and Ninja in Visual Studio if missing from PATH.
   If CMake lacks the generator for your Visual Studio version, install a
   compatible [CMake](https://cmake.org/download/) on PATH.
3. For Android, add an [x64 MinGW-w64 GCC and G++ toolchain](https://www.mingw-w64.org/downloads/)
   to PATH. Check that `gcc`, `x86_64-w64-mingw32-gcc` and
   `x86_64-w64-mingw32-g++` resolve in a new terminal.

Open cmd in the parent directory and run the desired targets.

```bat
git clone --branch dev https://github.com/r0shn1ch/xray-16.git
cd xray-16
python tools/build-release.py windows android --android-abi arm64 --jobs 4
python .github/scripts/nightly.py --windows build/windows build/OpenXRay.Release.Master.Gold.64-bit.zip
```

The CMake build uses the installed toolset selected in a Native Tools
prompt. With both toolsets installed, a regular command prompt defaults to
v143. For v145 the build uses the [official OpenAL Soft 1.25.2 Win64 binaries](https://github.com/kcat/openal-soft/releases/tag/1.25.2)
because that release's source fails to compile with MSVC 14.52. The overlay
port checks the archive's SHA-512. Other targets use the standard port.

For Windows alone use `python tools/build-release.py windows`. The last
command packages the desktop build and checks the ZIP, DLLs and shaders.
The Vulkan renderer needs a Vulkan-capable graphics driver. To run a Debug
build, install the matching [MSVC debug runtime on the development machine](https://learn.microsoft.com/en-us/cpp/windows/preparing-a-test-machine-to-run-a-debug-executable?view=msvc-170).
Debug CRT DLLs are excluded from redistributable packages.

To use Ninja without the Visual Studio IDE or MSBuild for engine compilation,
open an x64 Native Tools command prompt with MSVC, the Windows SDK, Clang,
CMake and Ninja on PATH. With the dependencies already installed, run
`python tools/build-release.py windows --offline --windows-generator ninja`.
Use the same generator for subsequent builds. Both generators write to
the same runtime directory.

For the optional test suite with the Visual Studio generator, use the same
configuration for all three commands. The first command also stages runtime
DLLs for the game.

```bat
python tools/build-release.py windows --windows-tests --config ReleaseMasterGold --jobs 4
cmake --build build/windows-cmake --config ReleaseMasterGold --target xray_tests --parallel 4 -- /nodeReuse:false
ctest --test-dir build/windows-cmake -C ReleaseMasterGold --output-on-failure
```

### Windows x86 and the legacy x64 executable

For the DirectX build of `xrEngine.exe`, install MSVC v143 x64/x86, a
Windows SDK, MSBuild and NuGet support, then run these commands from the
repository root.
The script looks up MSBuild in Visual Studio Build Tools. If
[NuGet CLI](https://www.nuget.org/downloads) is missing from PATH,
it uses [MSBuild package restore](https://learn.microsoft.com/en-us/nuget/reference/msbuild-targets).

```bat
python tools/build-release.py windows --windows-legacy x86 --config Debug --jobs 4
python tools/build-release.py windows --windows-legacy x86 --config Debug --jobs 4 --offline
```

Choose `x86` or `x64`. This route uses MSBuild and the packages specified by
`engine.sln` without CMake, Clang, vcpkg or 7-Zip. `--code-only` skips the
restore and packaging steps. To package an existing solution build separately,
run `misc\windows\xr_pack_build.cmd Debug x86`, using the solution configuration
name (`Debug`, `Mixed`, `Release` or `"Release Master Gold"`). Fresh game,
utilities and symbol ZIPs go to `res`. Only tracked game data goes into the patch.

## Ubuntu 24.04 x64

```sh
sudo apt-get update
sudo apt-get install -y git ca-certificates curl python3 build-essential cmake ninja-build \
    pkg-config zip unzip tar autoconf automake libtool nasm glslang-tools openjdk-17-jdk-headless \
    libsdl2-dev liblzo2-dev libjpeg-dev libopenal-dev libogg-dev libtheora-dev libvorbis-dev
git clone --branch dev https://github.com/r0shn1ch/xray-16.git
cd xray-16
python3 tools/build-release.py linux --jobs 4
python3 tools/build-release.py android --android-abi arm64 --jobs 4
```

The desktop executable is under `bin/x86_64/ReleaseMasterGold/`. Use
`--code-only` on an already configured target to skip packaging. Reduce
`--jobs` on memory-constrained machines.

For a first Linux build with Clang and LLD on Ubuntu 24.04, add
`clang lld libc++-dev libc++abi-dev` and set `CC=clang CXX=clang++`.
To select LLD with CMake, put `set(XRAY_LINKER lld CACHE STRING "")` in
a toolchain file and export its absolute path as `CMAKE_TOOLCHAIN_FILE`.
When moving this build to another Ubuntu 24.04 machine, install the matching
`libc++1-18`, `libc++abi1-18` and `libunwind-18` runtime packages.

For Android ARMv7, x86 or a universal APK on an x86-64 Linux host, install
`gcc-multilib` and `g++-multilib` for the 32-bit LuaJIT host tools.

## Android ARM64 on either host

The default download mode locates or provisions a JDK, Android SDK and NDK,
builds Slang and native dependencies, then runs Gradle. Accept Android SDK
licenses interactively when prompted. The first build can take much longer
than subsequent builds. See the [Android guide](../android/README.md) for
SDK versions, overrides and signing settings.

For a local APK without downloading Gradle and the Android Gradle plugin, run
`python tools/build-release.py android --android-abi arm64 --android-packager sdk`.
This mode uses AAPT2, javac and D8 from the installed Android SDK and JDK.
It runs the same native library checks, asset checks, alignment and signing.
Use the default Gradle mode for Android Lint and Gradle project settings.

Find the APK under `build/openxray-arm64-launcher-v*-release.apk`.
The default signing key is a local debug key. Keep the same key for upgrades.
Gradle uses its build cache and exits after packaging. MSBuild workers and
the private MSVC symbol server are scoped to the Windows build.

## Rebuilding without Internet access

After a successful initial build on the same host, keep the checkout,
submodules and build directory. Keep the Gradle user cache for Gradle builds.
Use the same Android ABI, packager and signing key. Run each command separately,
using `python3` on Linux.

```text
python tools/build-release.py windows --offline --jobs 4
python tools/build-release.py android --android-abi arm64 --offline --jobs 4
python3 tools/build-release.py linux --offline --jobs 4
```

`--offline` selects `--dependencies installed`. If you supplied dependency
paths on the first build, keep the same overrides. Use `--renderer-sources`
for a separate prepared FetchContent directory. After changing dependency
versions, refresh the caches online before building offline again.

The offline flag controls dependency downloads. Windows Error Reporting
and Visual Studio diagnostic tools can still try to reach their services.
The build script leaves the [system diagnostic settings](https://learn.microsoft.com/en-us/visualstudio/ide/visual-studio-experience-improvement-program)
unchanged.

Before sharing engine logs, check the command line, account and computer
names, game paths and save filenames. Use `debug_show_red_text 0` in the
console to hide in-game error messages for a local session.
