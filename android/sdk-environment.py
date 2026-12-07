#!/usr/bin/env python3
"""Locate the Android SDK and install the build packages when needed."""

import hashlib
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys
import tempfile
import urllib.request
import zipfile


NDK = "30.0.16248370"
BUILD_TOOLS = "36.0.0"
TOOLS_BUILD = "15859902"
TOOLS_SHA256 = {
    "linux": "4e4c464f145a7512b57d088ac6c278c03c9eea610886b35a5e0804e74eedf583",
    "win": "90ae805d20434428bffcb699c290860f19bb5f66a67e6b330067e3de801fb04a",
    "mac_x86_64": "c5a6378ab5cf7e0d5701921405115befff13e9ff7417fb588389338f8bd050f3",
    "mac_arm64": "835b62a26162b229b441d1f6d4680383815a270809eb33522c0d480fa5002c4e",
}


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
    return Path(__file__).resolve().parents[1] / "build" / "android-sdk" / host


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
        urllib.request.urlretrieve(f"https://dl.google.com/android/repository/{name}", archive)
        with archive.open("rb") as stream:
            checksum = hashlib.sha256()
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                checksum.update(block)
        if checksum.hexdigest() != TOOLS_SHA256[platform]:
            raise RuntimeError(f"Android command-line tools checksum mismatch: {name}")
        with zipfile.ZipFile(archive) as package:
            for member in package.infolist():
                filename = Path(package.extract(member, staging))
                mode = (member.external_attr >> 16) & 0o777
                if mode:
                    filename.chmod(mode)
        (staging / "cmdline-tools").replace(tools / TOOLS_BUILD)
    return tools / TOOLS_BUILD / "bin" / executable


def android_environment(native_only):
    windows = os.name == "nt"
    host = {"win32": "win", "darwin": f"mac_{platform.machine()}"}.get(sys.platform, "linux")
    root = sdk_root(host)
    apk_tool = "zipalign.exe" if windows else "zipalign"
    configured_ndk = os.environ.get("ANDROID_NDK_HOME") or os.environ.get("ANDROID_NDK_ROOT")
    ndk = Path(configured_ndk).resolve() if configured_ndk else root / "ndk" / NDK
    if not (ndk / "build/cmake/android.toolchain.cmake").is_file():
        ndk = root / "ndk" / NDK

    required = {f"ndk;{NDK}": ndk / "build/cmake/android.toolchain.cmake"}
    if not native_only:
        required.update({
            "platform-tools": root / "platform-tools" / ("adb.exe" if windows else "adb"),
            "platforms;android-36": root / "platforms/android-36/android.jar",
            f"build-tools;{BUILD_TOOLS}": root / "build-tools" / BUILD_TOOLS / apk_tool,
        })
    missing = [package for package, path in required.items() if not path.is_file()]
    if missing:
        manager = sdk_manager(root, host, "sdkmanager.bat" if windows else "sdkmanager")
        # Keep the terminal available for the Android SDK license prompts.
        subprocess.run([str(manager), f"--sdk_root={root}", "--install", *missing],
                       check=True, stdout=sys.stderr)
        absent = [package for package in missing if not required[package].is_file()]
        if absent:
            raise RuntimeError("Android SDK packages could not be installed: " + ", ".join(absent))
    return {"ANDROID_HOME": root, "ANDROID_SDK_ROOT": root, "ANDROID_NDK_HOME": ndk}


if __name__ == "__main__":
    for name, value in android_environment("--native-only" in sys.argv).items():
        print(f"export {name}={shlex.quote(value.as_posix())}")
