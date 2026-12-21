#!/usr/bin/env python3
"""Build OpenXRay release packages from the current checkout."""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"


def usable_source(name, source):
    if name != "xray_fsr3_android":
        return source.is_dir()
    # The sparse FidelityFX checkout contains host-specific shader tools.
    sdk = source / "sdk"
    if not (sdk / "CMakeLists.txt").is_file():
        return False
    if os.name == "nt":
        return all((sdk / "tools/binary_store" / tool).is_file()
                   for tool in ("FidelityFX_SC.exe", "glslangValidator.exe"))
    return bool(shutil.which("FidelityFX_SC")) or (sdk / "tools/ffx_shader_compiler/CMakeLists.txt").is_file()


def source_options(platform, source_roots, installed):
    options = [f"-DFETCHCONTENT_FULLY_DISCONNECTED={'ON' if installed else 'OFF'}",
               "-U", "FETCHCONTENT_SOURCE_DIR_XRAY_*"]
    names = ("xray_bcdec", "xray_meshoptimizer", "xray_nvrhi")
    if platform != "linux":
        names += (f"xray_fsr3_{platform}",)
    for name in names:
        source = next((root / f"{name}-src" for root in source_roots
                       if usable_source(name, root / f"{name}-src")), None)
        if source:
            options.append(f"-DFETCHCONTENT_SOURCE_DIR_{name.upper()}={source.as_posix()}")
        elif installed:
            raise RuntimeError(f"Missing compatible {name}-src for this host. Supply its parent with --renderer-sources.")
    return options


def windows_release(jobs, enable_tests, installed, dependency_root, options, config):
    vswhere = (Path(os.environ["ProgramFiles(x86)"])
               / "Microsoft Visual Studio/Installer/vswhere.exe")
    if not vswhere.is_file():
        raise RuntimeError("Visual Studio Build Tools with the MSVC v143 toolset are required")
    instances = json.loads(subprocess.check_output(
        [vswhere, "-products", "*", "-requires", "Microsoft.Component.MSBuild",
         "-format", "json", "-utf8"], encoding="utf-8-sig"))
    for instance in instances:
        visual_studio = Path(instance["installationPath"])
        toolsets = visual_studio.glob("VC/Tools/MSVC/14.*/bin/Hostx64/x64/cl.exe")
        versions = [path.parents[3].name for path in toolsets
                    if re.match(r"14\.[34]\d\.", path.parents[3].name)]
        if versions:
            break
    else:
        raise RuntimeError("Install the MSVC v143 x64 toolset for the Windows release")

    version = max(versions, key=lambda value: tuple(map(int, value.split("."))))
    major = instance["installationVersion"].split(".")[0]
    generator = re.search(rf"Visual Studio {major} \d{{4}}",
                          subprocess.check_output(["cmake", "--help"], text=True))
    if not generator:
        raise RuntimeError(f"CMake cannot generate projects for Visual Studio {major}")

    clang = visual_studio / "VC/Tools/Llvm/x64/bin/clang.exe"
    if not clang.is_file():
        raise RuntimeError("Install the Visual Studio Clang tools for the LuaJIT architecture probe")

    triplet = "x64-openxray-windows"
    triplets = ROOT / "cmake/triplets"
    dependencies = dependency_root or BUILD / "windows-dependencies"
    environment = dict(os.environ, VCPKG_DEFAULT_VISUAL_STUDIO_PATH=str(visual_studio),
                       VCPKG_MAX_CONCURRENCY=str(jobs))
    if installed:
        vcpkg_root = os.environ.get("VCPKG_ROOT")
        if not vcpkg_root or not (Path(vcpkg_root) / "scripts/buildsystems/vcpkg.cmake").is_file():
            raise RuntimeError("Set VCPKG_ROOT to an existing vcpkg checkout")
        if not (dependencies / "vcpkg/status").is_file():
            raise RuntimeError(f"Missing Windows vcpkg packages in {dependencies}. Supply --windows-deps-root.")
        vcpkg_root = Path(vcpkg_root).resolve()
    else:
        vcpkg = Path(subprocess.check_output(
            [sys.executable, ROOT / "android/native-dependencies.py", "--vcpkg-executable"],
            cwd=ROOT, text=True).strip())
        vcpkg_root = vcpkg.parent
        subprocess.run([vcpkg, "install", "--classic", f"--triplet={triplet}",
                        f"--overlay-triplets={triplets}", f"--x-install-root={dependencies}",
                        "sdl2[vulkan]", "openal-soft", "libogg", "libvorbis", "libtheora",
                        "lzo", "libjpeg-turbo", "vulkan-loader", "directxtex"],
                       cwd=ROOT, env=environment, check=True)

    work = BUILD / "windows-cmake"
    output = BUILD / "windows"
    subprocess.run(["cmake", "-S", ROOT, "-B", work, "-G", generator.group(), "-A", "x64",
                    "-T", f"v143,version={version}",
                    f"-DCMAKE_GENERATOR_INSTANCE={visual_studio.as_posix()}",
                    f"-DCMAKE_TOOLCHAIN_FILE={(vcpkg_root / 'scripts/buildsystems/vcpkg.cmake').as_posix()}",
                    f"-DVCPKG_INSTALLED_DIR={dependencies.as_posix()}",
                    f"-DVCPKG_OVERLAY_TRIPLETS={triplets.as_posix()}", f"-DVCPKG_TARGET_TRIPLET={triplet}",
                    f"-DLUAJIT_ARCH_PROBE_COMPILER={clang.as_posix()}",
                    f"-DXRAY_RUNTIME_OUTPUT_DIRECTORY={output.as_posix()}",
                    f"-DXRAY_BUILD_VULKAN_TESTS={'ON' if enable_tests else 'OFF'}",
                    "-DCMAKE_UNITY_BUILD=ON", *options],
                   cwd=ROOT, env=environment, check=True)
    build_code("windows", jobs, environment, config=config)
    if config != "ReleaseMasterGold":
        output = ROOT / "bin" / "AMD64" / config
    shutil.copytree(ROOT / "res/gamedata", output / "gamedata", dirs_exist_ok=True)
    print(output / "xr_3da.exe", flush=True)


def android_arches(arch):
    return ("arm64", "armv7") if arch == "universal" else (arch,)


def android_release(jobs, installed, options, arch, config="ReleaseMasterGold"):
    if sys.version_info < (3, 12):
        raise RuntimeError("The Android build requires Python 3.12 or newer")
    if not (ROOT / ".git").exists() and not (ROOT / "Externals/LuaJIT/src/lj_arch.h").exists():
        raise RuntimeError("GitHub source ZIPs omit submodules. Clone the repository with Git before building.")
    shell = "sh"
    if os.name == "nt":
        git = shutil.which("git")
        git_bash = Path(git).resolve().parent.parent / "bin/bash.exe" if git else None
        if not git_bash or not git_bash.is_file():
            raise RuntimeError("Git for Windows with Git Bash is required to build the APK on Windows")
        shell = git_bash
    environment = dict(os.environ, XRAY_ANDROID_ARM64_ONLY="ON" if arch == "arm64" else "OFF",
                       XRAY_ANDROID_ARMV7_ONLY="ON" if arch == "armv7" else "OFF",
                       XRAY_ANDROID_NATIVE_CONFIG=config,
                       XRAY_ANDROID_ABI_FILTER=arch if arch in ("x86", "x86_64") else "",
                       XRAY_ANDROID_GRADLE_VARIANT="debug" if config in ("Debug", "Mixed") else "release",
                       XRAY_DEPENDENCIES_INSTALLED_ONLY="ON" if installed else "OFF")
    if installed:
        environment["XRAY_ANDROID_GRADLE_OFFLINE"] = "ON"
        for key in ("SDL2_ANDROID_HOME", "GRADLE_BIN"):
            if not environment.get(key) or not Path(environment[key]).exists():
                raise RuntimeError(f"Set {key} to an installed path")
        for abi in android_arches(arch):
            prefix = "ANDROID_DEPS_PREFIX_" + abi.upper()
            if not environment.get(prefix) or not Path(environment[prefix]).is_dir():
                raise RuntimeError(f"Set {prefix} to the installed native dependencies")
            key = "XRAY_SLANG_ROOT_" + abi.upper()
            slang = environment.get(key) or (abi == "arm64" and environment.get("XRAY_SLANG_ROOT"))
            if not slang or not (Path(slang) / "lib/libslang-compiler.so").is_file():
                raise RuntimeError(f"Set {key} to an installed Android Slang package")
    environment["XRAY_PYTHON"] = Path(sys.executable).as_posix()
    if os.name == "nt" and not shutil.which("ninja"):
        sdk = Path(environment.get("ANDROID_SDK_ROOT") or environment.get("ANDROID_HOME")
                   or Path.home() / "AppData/Local/Android/Sdk")
        candidates = sorted((sdk / "cmake").glob("*/bin/ninja.exe"), reverse=True)
        if candidates:
            environment["PATH"] = str(candidates[0].parent) + os.pathsep + environment["PATH"]
    missing = [tool for tool in ("git", "cmake", "ninja") if not shutil.which(tool, path=environment["PATH"])]
    if missing:
        raise RuntimeError("Missing Android build tools on PATH: " + ", ".join(missing))
    for key in ("CMAKE_BUILD_PARALLEL_LEVEL", "VCPKG_MAX_CONCURRENCY", "XRAY_SLANG_BUILD_JOBS"):
        environment.setdefault(key, str(jobs))
    subprocess.run([shell, "android/build-apk-dual.sh", *options], cwd=ROOT, env=environment, check=True)


def build_code(target, jobs, environment=None, arch=None, config="ReleaseMasterGold"):
    work = BUILD / {"windows": "windows-cmake", "linux": "linux",
                    "android": "android-apk-dual/native" if arch == "armv7" else f"android-apk-dual/native-{arch}"}[target]
    if target != "windows" and config != "ReleaseMasterGold":
        work = work.with_name(f"{work.name}-{config}")
    if not (work / "CMakeCache.txt").is_file():
        raise RuntimeError(f"Run a full {target} build first to configure {work}")
    command = ["cmake", "--build", work, "--config", config,
               "--target", "xr_3da", "--parallel", str(jobs)]
    if target == "windows":
        # Share the compiler budget across projects, including non-unity Vulkan sources.
        command.extend(["--", "/p:UseMultiToolTask=true", "/p:EnforceProcessCountAcrossBuilds=true",
                        f"/p:MultiProcMaxCount={jobs}"])
    subprocess.run(command, cwd=ROOT, env=environment, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("targets", nargs="+", choices=("windows", "linux", "android"))
    parser.add_argument("--config", choices=("Debug", "Mixed", "Release", "ReleaseMasterGold"),
                        default="ReleaseMasterGold", help="native engine build configuration")
    parser.add_argument("--android-abi", choices=("universal", "arm64", "armv7", "x86", "x86_64"), default="universal",
                        help="package both ARM architectures by default")
    parser.add_argument("--code-only", action="store_true",
                        help="incrementally build xr_3da in an existing build tree without packaging")
    parser.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--windows-tests", action="store_true", help="configure the Windows Vulkan test targets")
    parser.add_argument("--dependencies", choices=("installed", "download"), default="download",
                        help="use prepared dependencies only, or download missing dependencies")
    parser.add_argument("--windows-deps-root", type=lambda value: Path(value).resolve(),
                        help="Windows vcpkg install root containing the triplet subdirectory")
    parser.add_argument("--renderer-sources", action="append", default=[], type=lambda value: Path(value).resolve(),
                        help="directory containing prepared FetchContent source trees, repeat for additional directories")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if "windows" in args.targets and os.name != "nt":
        parser.error("the Windows release requires a Windows host")
    if "linux" in args.targets and sys.platform != "linux":
        parser.error("the Linux release requires a Linux host")
    installed = args.dependencies == "installed"
    targets = list(dict.fromkeys(args.targets))
    if args.code_only:
        if args.renderer_sources or args.windows_deps_root or args.windows_tests:
            parser.error("--code-only uses the existing CMake configuration")
        for target in targets:
            for arch in android_arches(args.android_abi) if target == "android" else (None,):
                build_code(target, args.jobs, arch=arch, config=args.config)
        return
    options = {target: source_options(target, args.renderer_sources, installed) for target in targets}
    if installed:
        submodules = subprocess.check_output(["git", "submodule", "status", "--recursive"],
                                             cwd=ROOT, text=True).splitlines()
        if any(line.startswith(("-", "+", "U")) for line in submodules):
            raise RuntimeError("Git submodules are missing or at different revisions. Prepare a recursive checkout.")
    elif "windows" in targets or "linux" in targets:
        subprocess.run(["git", "-c", "maintenance.auto=false", "submodule", "update", "--init", "--recursive",
                        "--jobs", str(min(6, args.jobs))],
                       cwd=ROOT, check=True)
    for target in targets:
        if target == "windows":
            windows_release(args.jobs, args.windows_tests, installed, args.windows_deps_root, options[target], args.config)
        elif target == "linux":
            subprocess.run(["cmake", "-S", ROOT, "-B", BUILD / ("linux" if args.config == "ReleaseMasterGold" else f"linux-{args.config}"), "-G", "Ninja",
                            f"-DCMAKE_BUILD_TYPE={args.config}", "-DCMAKE_UNITY_BUILD=ON",
                            "-DXRAY_ENABLE_LTO=" + ("ON" if args.config in ("Release", "ReleaseMasterGold") else "OFF"),
                            *options[target]], cwd=ROOT, check=True)
            build_code(target, args.jobs, config=args.config)
        else:
            android_release(args.jobs, installed, options[target], args.android_abi, args.config)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        sys.exit(f"Release build failed: {error}")
