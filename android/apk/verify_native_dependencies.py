#!/usr/bin/env python3
"""Check ABI, linked inputs and Android ELF dependencies before APK assembly."""
import argparse
from pathlib import Path
import re
import subprocess

from native_link import file_sha256, linked_inputs

ABIS = {
    "arm64-v8a": ("AArch64", "aarch64-linux-android"),
    "armeabi-v7a": ("ARM", "arm-linux-androideabi"),
    "x86": ("Intel 80386", "i686-linux-android"),
    "x86_64": ("Advanced Micro Devices X86-64", "x86_64-linux-android"),
}


def read_elf(readelf, library):
    report = subprocess.check_output(
        [str(readelf), "--file-header", "--dynamic", str(library)], text=True)
    machine = re.search(r"^\s*Machine:\s*(.+)$", report, re.M)
    soname = re.search(r"\(SONAME\).*?\[([^\]]+)\]", report)
    needed = re.findall(r"\(NEEDED\).*?\[([^\]]+)\]", report)
    return machine[1].strip() if machine else "", soname[1] if soname else None, needed


def verify_abi(readelf, directory, sysroot, api, machine, triple):
    libraries = {path.name: path for path in directory.glob("*.so")}
    main = libraries.get("libmain.so")
    if main is None:
        raise ValueError(f"{directory}: missing libmain.so")
    system = sysroot / "usr/lib" / triple / str(api)
    if not system.is_dir():
        raise ValueError(f"Android NDK has no system library stubs at {system}")

    for name, library in sorted(libraries.items()):
        actual, soname, needed = read_elf(readelf, library)
        if actual != machine:
            raise ValueError(f"{library}: expected ELF machine {machine}, found {actual}")
        if soname is not None and soname != name:
            raise ValueError(f"{library}: SONAME {soname} does not match packaged name {name}")
        for dependency in needed:
            if dependency not in libraries and not (system / dependency).is_file():
                raise ValueError(f"{library}: missing runtime dependency {dependency} at Android API {api}")

    # The name and ABI alone are insufficient when a different build of a
    # directly linked shared library happens to use the same SONAME.
    for dependency, expected in linked_inputs(main).items():
        packaged = libraries.get(dependency.name)
        if packaged is not None and packaged != main and file_sha256(packaged) != expected:
            raise ValueError(f"{packaged}: differs from the native link input {dependency}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--readelf", type=Path, required=True)
    parser.add_argument("--sysroot", type=Path, required=True)
    parser.add_argument("--gradle", type=Path, required=True)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    try:
        version = re.search(r"^\s*minSdk\s+(\d+)\b", args.gradle.read_text(encoding="utf-8"), re.M)
        if not version:
            raise ValueError(f"Cannot read minSdk from {args.gradle}")
        found = False
        for directory in sorted(args.root.iterdir()):
            if directory.is_dir():
                found = True
                machine, triple = ABIS[directory.name]
                verify_abi(args.readelf, directory, args.sysroot, version[1], machine, triple)
        if not found:
            raise ValueError(f"No native APK ABIs under {args.root}")
    except (OSError, KeyError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Android native dependency check failed: {error}\n")
    print(f"Android native dependency graph verified for API {version[1]}")


if __name__ == "__main__":
    main()
