#!/usr/bin/env python3
"""Build Android native dependency packages from a pinned vcpkg checkout."""

import argparse
import hashlib
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request


ANDROID = Path(__file__).resolve().parent
BUILD = ANDROID.parent / "build"
VCPKG_REVISION = "8f363bdc11359ede4bc51e5eb32a2617538049c8"
VCPKG_SOURCE_SHA256 = "058b2acdb61d9d775a6cbbfe493e13fbe1b4aa675de97676f114c631fd4d3d3f"
VCPKG_WINDOWS_SHA256 = "191ee64b0887af80aad3eff6c5e888ab733d3ef2182885ed4747b4574c201834"
ARCHITECTURES = {"armeabi-v7a": "arm", "arm64-v8a": "arm64", "x86": "x86", "x86_64": "x64"}
PACKAGES = (
    "sdl2[core,vulkan]", "openal-soft[core]", "libjpeg-turbo", "libogg", "libvorbis", "libtheora", "lzo",
)
INSTALLED_ONLY = os.environ.get("XRAY_DEPENDENCIES_INSTALLED_ONLY") == "ON"


def run(*arguments):
    subprocess.run(arguments, check=True, stdout=sys.stderr)


def download_verified(url, target, digest):
    with urllib.request.urlopen(url, timeout=60) as source, target.open("wb") as stream:
        shutil.copyfileobj(source, stream)
    with target.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise RuntimeError(f"Checksum mismatch: {url}")


def vcpkg_sources(directory):
    archive = directory / "vcpkg.tar.gz"
    print(f"Downloading vcpkg sources {VCPKG_REVISION}", file=sys.stderr, flush=True)
    try:
        download_verified(f"https://codeload.github.com/microsoft/vcpkg/tar.gz/{VCPKG_REVISION}",
                          archive, VCPKG_SOURCE_SHA256)
    except (OSError, RuntimeError) as error:
        print(f"Could not verify the vcpkg archive ({error}), fetching the pinned commit with Git",
              file=sys.stderr, flush=True)
        checkout = directory / "source"
        checkout.mkdir()
        git = ("git", "-c", f"safe.directory={checkout.as_posix()}",
               "-c", "maintenance.auto=false", "-C", checkout)
        run(*git, "init")
        run(*git, "fetch", "--depth=1", "https://github.com/microsoft/vcpkg.git", VCPKG_REVISION)
        run(*git, "checkout", "--detach", "FETCH_HEAD")
        return checkout

    with tarfile.open(archive, "r:gz") as source:
        source.extractall(directory, filter="data")
    return directory / f"vcpkg-{VCPKG_REVISION}"


def bootstrap_windows(root):
    metadata = (root / "scripts/vcpkg-tool-metadata.txt").read_text(encoding="utf-8")
    tag = re.search(r"^VCPKG_TOOL_RELEASE_TAG=(\d{4}-\d{2}-\d{2})$", metadata, re.M)[1]
    url = f"https://github.com/microsoft/vcpkg-tool/releases/download/{tag}/vcpkg.exe"
    print(f"Downloading vcpkg {tag}", file=sys.stderr, flush=True)
    with tempfile.TemporaryDirectory(dir=root) as temp:
        tool = Path(temp) / "vcpkg.exe"
        download_verified(url, tool, VCPKG_WINDOWS_SHA256)
        (root / "vcpkg.disable-metrics").touch()
        tool.replace(root / "vcpkg.exe")


def vcpkg_executable():
    system_root = os.environ.get("VCPKG_ROOT")
    root = Path(system_root).resolve() if system_root else BUILD / "vcpkg"
    executable = root / ("vcpkg.exe" if os.name == "nt" else "vcpkg")
    if INSTALLED_ONLY and not executable.is_file():
        raise RuntimeError(f"Missing local vcpkg executable in {root}")
    if not system_root and not (root / "scripts/buildsystems/vcpkg.cmake").is_file():
        if INSTALLED_ONLY:
            raise RuntimeError(f"Missing local vcpkg scripts in {root}")
        root.parent.mkdir(parents=True, exist_ok=True)
        if root.exists():
            raise RuntimeError(f"Incomplete vcpkg checkout in {root}; move it out of the build directory")
        with tempfile.TemporaryDirectory(prefix="vcpkg-", dir=root.parent) as temp:
            vcpkg_sources(Path(temp)).rename(root)
    if not executable.is_file():
        bootstrap = root / ("bootstrap-vcpkg.bat" if os.name == "nt" else "bootstrap-vcpkg.sh")
        if os.name == "nt" and not system_root and platform.machine().lower() in {"amd64", "x86_64"}:
            bootstrap_windows(root)
        elif os.name == "nt":
            run(bootstrap, "-disableMetrics")
        else:
            run("sh", bootstrap, "-disableMetrics")
    return executable


def install(abi):
    host = "windows" if os.name == "nt" else sys.platform
    install_root = BUILD / "android-dependencies" / host
    triplet = f"openxray-{ARCHITECTURES[abi]}-android"
    if os.name == "nt" and (ninja := shutil.which("ninja.exe")):
        # Exposing the whole MinGW bin directory makes CMake pick host C++ modules for Android.
        tools = BUILD / "android-tools" / "ninja"
        tools.mkdir(parents=True, exist_ok=True)
        target = tools / "ninja.exe"
        if not target.exists() or target.read_bytes() != Path(ninja).read_bytes():
            shutil.copyfile(ninja, target)
        os.environ["OPENXRAY_NINJA_DIR"] = str(tools)
    if os.name == "nt" and shutil.which("x86_64-w64-mingw32-g++"):
        os.environ.setdefault("VCPKG_DEFAULT_HOST_TRIPLET", "x64-mingw-dynamic")
    run(vcpkg_executable(), "install", "--classic", "--recurse", f"--triplet={triplet}",
        f"--overlay-triplets={ANDROID / 'triplets'}", f"--x-install-root={install_root}", *PACKAGES)
    return install_root / triplet


def has_shader_optimizer(executable):
    return executable and subprocess.run([executable, "-Os", "--version"],
                                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0


def install_host_shaders():
    if os.name == "nt" or has_shader_optimizer(shutil.which("glslangValidator")):
        return None
    host = {"linux": "linux", "darwin": "osx"}[sys.platform]
    arch = "arm64" if os.uname().machine in {"aarch64", "arm64"} else "x64"
    triplet = f"{arch}-{host}"
    tool_root = BUILD / "android-dependencies" / sys.platform
    glslang = shutil.which("glslang")
    if not has_shader_optimizer(glslang):
        if not INSTALLED_ONLY:
            run(vcpkg_executable(), "install", "--classic", "--recurse", f"--triplet={triplet}",
                f"--x-install-root={tool_root}", "glslang[tools,opt]")
        tools = tool_root / triplet / "tools/glslang"
        validator = tools / "glslangValidator"
        if validator.is_file() and has_shader_optimizer(validator):
            return tools
        glslang = tools / "glslang"
        if not glslang.is_file() or not has_shader_optimizer(glslang):
            raise RuntimeError(f"No optimizing glslangValidator or glslang on PATH or in {tools}")
    # New glslang packages use the name glslang. FidelityFX_SC still invokes
    # glslangValidator, so expose the same tool under that name for the build.
    commands = tool_root / "host-tools"
    commands.mkdir(parents=True, exist_ok=True)
    wrapper = commands / "glslangValidator"
    wrapper.write_text(f'#!/bin/sh\nexec {shlex.quote(str(glslang))} "$@"\n', encoding="utf-8")
    wrapper.chmod(0o755)
    return commands


def find_sdl_source(prefix):
    explicit = os.environ.get("SDL2_ANDROID_HOME")
    if explicit:
        return Path(explicit).resolve()
    header = (prefix / "include/SDL2/SDL_version.h").read_text(encoding="utf-8")
    version = ".".join(re.search(rf"(?m)^#define\s+{name}\s+(\d+)", header)[1]
                       for name in ("SDL_MAJOR_VERSION", "SDL_MINOR_VERSION", "SDL_PATCHLEVEL"))
    # vcpkg usually retains the matching SDL sources after building the native library.
    vcpkg = Path(os.environ.get("VCPKG_ROOT") or BUILD / "vcpkg")
    for candidate in sorted((vcpkg / "buildtrees/sdl2/src").glob("*.clean")):
        version_header = candidate / "include/SDL_version.h"
        if ((candidate / "android-project/gradlew").is_file() and version_header.is_file()
                and version_header.read_text(encoding="utf-8") == header):
            return candidate.resolve()
    cache = BUILD / "renderer-deps"
    source = cache / f"SDL-{version}"
    if not (source / "android-project/gradlew").is_file():
        if INSTALLED_ONLY:
            raise RuntimeError(f"Missing local SDL {version} sources. Set SDL2_ANDROID_HOME.")
        cache.mkdir(parents=True, exist_ok=True)
        run("git", "clone", "--depth=1", "--branch", f"release-{version}",
            "https://github.com/libsdl-org/SDL.git", source)
    return source


def main():
    os.environ["VCPKG_DISABLE_METRICS"] = "1"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("abi", nargs="?", choices=ARCHITECTURES)
    parser.add_argument("--vcpkg-executable", action="store_true")
    parser.add_argument("--prefix", type=Path)
    parser.add_argument("--apk", action="store_true")
    parser.add_argument("--host-shaders", action="store_true")
    args = parser.parse_args()
    if args.vcpkg_executable:
        print(vcpkg_executable())
        return
    if not args.abi:
        parser.error("an Android ABI is required")
    if INSTALLED_ONLY and not args.prefix:
        parser.error("Supply the installed Android dependency prefix")
    prefix = args.prefix.resolve() if args.prefix else install(args.abi)
    sdl_config = prefix / "include/SDL2/SDL_config.h"
    if not sdl_config.is_file() or not re.search(
        r"(?m)^\s*#\s*define\s+SDL_VIDEO_VULKAN\s+1\b", sdl_config.read_text(encoding="utf-8")
    ):
        parser.error(f"SDL2 in {prefix} was built without Vulkan support; use sdl2[core,vulkan]")
    environment = {"ANDROID_DEPS_PREFIX": prefix}
    if args.apk:
        environment["SDL2_ANDROID_HOME"] = find_sdl_source(prefix)
    if args.host_shaders and args.abi in ("arm64-v8a", "armeabi-v7a"):
        shader_tools = install_host_shaders()
        if shader_tools:
            print(f'export PATH={shlex.quote(shader_tools.as_posix())}:"$PATH"')
    for name, value in environment.items():
        print(f"export {name}={shlex.quote(value.as_posix())}")


if __name__ == "__main__":
    main()
