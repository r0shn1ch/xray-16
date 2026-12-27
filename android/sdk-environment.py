#!/usr/bin/env python3
"""Locate the Android SDK and install the build packages when needed."""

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
import zipfile


NDK = "30.0.16248370"
BUILD_TOOLS = "37.0.0"
TOOLS_BUILD = "15859902"
TOOLS_SHA256 = {
    "linux": "4e4c464f145a7512b57d088ac6c278c03c9eea610886b35a5e0804e74eedf583",
    "win": "90ae805d20434428bffcb699c290860f19bb5f66a67e6b330067e3de801fb04a",
    "mac_x86_64": "c5a6378ab5cf7e0d5701921405115befff13e9ff7417fb588389338f8bd050f3",
    "mac_arm64": "835b62a26162b229b441d1f6d4680383815a270809eb33522c0d480fa5002c4e",
}
JDK_RELEASE = "17.0.21.1+2"
JDK_SHA256 = {
    ("windows", "x64"): "eafba0944f777abdc74d5aad16049c9b5a1275b6ce99e2939ba9f7f3e6f08c87",
    ("linux", "x64"): "0b0ac5eab6db6abaec68c9913bcddb31321e5da411c45073d520d9c125e6f7b4",
    ("linux", "aarch64"): "1d808f4b558e9de63d8ba3ead21ffc8b9de204894eff3c19d52c1480aa17cc58",
    ("mac", "x64"): "63a1469b52a8063a9f70e539f815093f3a33ef71e6f901b5f43545dbe4e72858",
    ("mac", "aarch64"): "2a88ccb044a8fb00957be93245da6357c11b55717511509d147cbcc5d93b2109",
}
BUILD = Path(__file__).resolve().parents[1] / "build"
INSTALLED_ONLY = os.environ.get("XRAY_DEPENDENCIES_INSTALLED_ONLY") == "ON"


def download_archive(url, archive, expected):
    print(f"Downloading {archive.name}", file=sys.stderr, flush=True)
    checksum = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=60) as source, archive.open("wb") as target:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            target.write(block)
            checksum.update(block)
    if checksum.hexdigest() != expected:
        raise RuntimeError(f"Checksum mismatch: {url}")


def extract_zip(archive, directory):
    with zipfile.ZipFile(archive) as package:
        for member in package.infolist():
            filename = Path(package.extract(member, directory))
            mode = (member.external_attr >> 16) & 0o777
            if mode and os.name != "nt":
                filename.chmod(mode)


def links_win32(compiler):
    if not compiler:
        return False
    with tempfile.TemporaryDirectory() as work:
        source = b"typedef char ptr32[sizeof(void*) == 4 ? 1 : -1]; int main(void) { return 0; }"
        try:
            result = subprocess.run([compiler, "-m32", "-static", "-x", "c", "-", "-o", "probe.exe"],
                                    input=source, cwd=work, capture_output=True, timeout=30)
        except (OSError, subprocess.TimeoutExpired):
            return False
        return result.returncode == 0 and (Path(work) / "probe.exe").is_file()


def installed_windows_clang():
    installer = os.environ.get("ProgramFiles(x86)") or os.environ.get("ProgramFiles")
    if not installer:
        return
    vswhere = Path(installer) / "Microsoft Visual Studio/Installer/vswhere.exe"
    if not vswhere.is_file():
        return
    try:
        paths = subprocess.check_output(
            [vswhere, "-products", "*", "-utf8", "-find", "VC/Tools/Llvm/x64/bin/clang.exe"],
            encoding="utf-8-sig", timeout=10)
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return
    for name in paths.splitlines():
        compiler = Path(name)
        if compiler.is_file() and all(compiler.with_name(tool).is_file()
                                      for tool in ("llvm-rc.exe", "llvm-mt.exe", "lld-link.exe")):
            yield compiler


def win32_host_compiler():
    # LuaJIT runs minilua and buildvm on the host with target-sized pointers.
    override = os.environ.get("LUAJIT_HOST_C_COMPILER") or os.environ.get("XRAY_WIN32_HOST_CC")
    if override:
        compiler = shutil.which(override)
        if not links_win32(compiler):
            raise RuntimeError("LUAJIT_HOST_C_COMPILER must link static 32-bit Windows executables")
        return Path(compiler).absolute()
    for name in ("i686-w64-mingw32-gcc", "i686-w64-mingw32-clang", "gcc", "clang"):
        compiler = shutil.which(name)
        if links_win32(compiler):
            return Path(compiler).absolute()

    for compiler in installed_windows_clang():
        if links_win32(compiler):
            return compiler

    version = "20261215"
    package = f"llvm-mingw-{version}-ucrt-x86_64"
    tool = Path(package) / "bin/i686-w64-mingw32-clang.exe"
    if links_win32(BUILD / tool):
        return BUILD / tool
    if INSTALLED_ONLY:
        raise RuntimeError("Install a compiler with 32-bit Windows support or set LUAJIT_HOST_C_COMPILER")
    BUILD.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=BUILD) as work:
        archive = Path(work) / f"{package}.zip"
        download_archive(f"https://github.com/mstorsjo/llvm-mingw/releases/download/{version}/{archive.name}",
                         archive, "3a8a99a53ba23f48e8f9c41214e3170a97aeb1b0b7d9dd2eb4e2c514669a2797")
        extract_zip(archive, work)
        if not links_win32(Path(work) / tool):
            raise RuntimeError("Downloaded LLVM-MinGW cannot link 32-bit LuaJIT host tools")
        (Path(work) / package).rename(BUILD / package)
    return BUILD / tool


def accepts_jdk(home):
    release = home / "release"
    compiler = home / "bin" / ("javac.exe" if os.name == "nt" else "javac")
    if not release.is_file() or not compiler.is_file():
        return False
    version = re.search(r'(?m)^JAVA_VERSION="(\d+)', release.read_text(encoding="utf-8"))
    return bool(version and 17 <= int(version[1]) <= 23)


def java_home():
    candidates = []
    if os.environ.get("JAVA_HOME"):
        candidates.append(Path(os.environ["JAVA_HOME"]))
    if javac := shutil.which("javac"):
        candidates.append(Path(javac).resolve().parent.parent)
    if os.name == "nt":
        programs = Path(os.environ["ProgramFiles"])
        for vendor in ("Microsoft", "Eclipse Adoptium", "Java"):
            candidates.extend(sorted((programs / vendor).glob("jdk-*"), reverse=True))
        candidates.append(programs / "Android/Android Studio/jbr")
    elif sys.platform == "darwin":
        candidates.extend(Path("/Library/Java/JavaVirtualMachines").glob("*/Contents/Home"))
    else:
        candidates.extend(sorted(Path("/usr/lib/jvm").glob("*"), reverse=True))
    for candidate in candidates:
        if accepts_jdk(candidate):
            return candidate.resolve()

    host = {"win32": "windows", "darwin": "mac"}.get(sys.platform, "linux")
    architecture = "aarch64" if platform.machine().lower() in {"arm64", "aarch64"} else "x64"
    if host == "windows":
        architecture = "x64"
    cache = BUILD / "jdk" / f"{host}-{architecture}-{JDK_RELEASE}"
    if accepts_jdk(cache):
        return cache
    if INSTALLED_ONLY:
        raise RuntimeError("No compatible JDK is installed. Set JAVA_HOME to JDK 17–23.")
    cache.parent.mkdir(parents=True, exist_ok=True)
    extension = "zip" if host == "windows" else "tar.gz"
    version = JDK_RELEASE.replace("+", "_")
    package = f"OpenJDK17U-jdk_{architecture}_{host}_hotspot_{version}.{extension}"
    url = f"https://github.com/adoptium/temurin17-binaries/releases/download/jdk-{JDK_RELEASE}/{package}"
    with tempfile.TemporaryDirectory(dir=cache.parent) as directory:
        staging = Path(directory)
        archive = staging / package
        download_archive(url, archive, JDK_SHA256[host, architecture])
        if host == "windows":
            extract_zip(archive, staging)
        else:
            with tarfile.open(archive, "r:gz") as source:
                source.extractall(staging, filter="data")
        java = staging / f"jdk-{JDK_RELEASE}"
        if host == "mac":
            java = java / "Contents/Home"
        if not accepts_jdk(java):
            raise RuntimeError(f"Invalid JDK distribution: {package}")
        java.replace(cache)
    return cache


def sdk_root(host):
    for key in ("ANDROID_SDK_ROOT", "ANDROID_HOME"):
        if os.environ.get(key):
            return Path(os.environ[key]).resolve()
    if os.name == "nt":
        installed = Path(os.environ["LOCALAPPDATA"]) / "Android/Sdk"
    elif sys.platform == "darwin":
        installed = Path.home() / "Library/Android/sdk"
    else:
        installed = Path.home() / "Android/Sdk"
    if installed.is_dir():
        return installed
    return BUILD / "android-sdk" / host


def sdk_manager(root, platform, executable):
    tools = root / "cmdline-tools"
    versions = sorted(tools.glob("*/bin/" + executable), reverse=True)
    if versions:
        return versions[0]

    tools.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=tools) as directory:
        staging = Path(directory)
        name = f"commandlinetools-{platform}-{TOOLS_BUILD}_latest.zip"
        archive = staging / name
        download_archive(f"https://dl.google.com/android/repository/{name}", archive,
                         TOOLS_SHA256[platform])
        extract_zip(archive, staging)
        (staging / "cmdline-tools").replace(tools / TOOLS_BUILD)
    return tools / TOOLS_BUILD / "bin" / executable


def android_environment(native_only):
    windows = os.name == "nt"
    host = {"win32": "win", "darwin": f"mac_{platform.machine()}"}.get(sys.platform, "linux")
    root = sdk_root(host)
    apk_tool = "zipalign.exe" if windows else "zipalign"
    configured_ndk = os.environ.get("ANDROID_NDK_HOME") or os.environ.get("ANDROID_NDK_ROOT")
    ndk = Path(configured_ndk).resolve() if configured_ndk else root / "ndk" / NDK
    if not INSTALLED_ONLY and not (ndk / "build/cmake/android.toolchain.cmake").is_file():
        ndk = root / "ndk" / NDK

    required = {f"ndk;{NDK}": ndk / "build/cmake/android.toolchain.cmake"}
    if not native_only:
        required.update({
            "platform-tools": root / "platform-tools" / ("adb.exe" if windows else "adb"),
            "platforms;android-37.0": root / "platforms/android-37.0/android.jar",
            f"build-tools;{BUILD_TOOLS}": root / "build-tools" / BUILD_TOOLS / apk_tool,
        })
    missing = [package for package, path in required.items() if not path.is_file()]
    if missing and INSTALLED_ONLY:
        raise RuntimeError(f"Missing Android SDK packages in {root}: " + ", ".join(missing))
    environment = {"ANDROID_HOME": root, "ANDROID_SDK_ROOT": root, "ANDROID_NDK_HOME": ndk}
    if not native_only:
        environment["XRAY_ANDROID_BUILD_TOOLS"] = root / "build-tools" / BUILD_TOOLS
    if windows:
        if native_only:
            if os.environ.get("XRAY_ANDROID_ABI", "armeabi-v7a") in ("armeabi-v7a", "x86"):
                environment["LUAJIT_HOST_C_COMPILER"] = win32_host_compiler()
        elif os.environ.get("XRAY_ANDROID_ARM64_ONLY") != "ON" and os.environ.get("XRAY_ANDROID_ABI_FILTER") != "x86_64":
            environment["XRAY_WIN32_HOST_CC"] = win32_host_compiler()
    if missing or not native_only:
        java = java_home()
        environment["JAVA_HOME"] = java
        os.environ["JAVA_HOME"] = str(java)
    if missing:
        manager = sdk_manager(root, host, "sdkmanager.bat" if windows else "sdkmanager")
        # Keep the terminal available for the Android SDK license prompts.
        subprocess.run([str(manager), f"--sdk_root={root}", "--install", *missing],
                       check=True, stdout=sys.stderr)
        absent = [package for package in missing if not required[package].is_file()]
        if absent:
            raise RuntimeError("Android SDK packages could not be installed: " + ", ".join(absent))
    return environment


if __name__ == "__main__":
    try:
        environment = android_environment("--native-only" in sys.argv)
    except RuntimeError as error:
        sys.exit(str(error))
    for name, value in environment.items():
        print(f"export {name}={shlex.quote(value.as_posix())}")
