"""Collect verified nightly assets from the current workflow run."""
import hashlib
from pathlib import Path
import shutil
import sys
import zipfile


def collect(source, target):
    target.mkdir()
    checksums = []
    names = set()

    def add(pattern, name=None):
        files = [p for p in source.glob(pattern) if p.is_file()]
        if len(files) != 1 or not files[0].stat().st_size:
            raise ValueError(f"Expected one nonempty artifact for {pattern}: {files}")
        path = files[0]
        name = name or path.name
        if name in names:
            raise ValueError(f"Duplicate nightly name: {name}")
        names.add(name)
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        checksums.append(f"{digest}  {name}\n")
        shutil.copyfile(path, target / name)
        return path

    for arch, abi in (("arm64", "arm64-v8a"), ("armv7", "armeabi-v7a")):
        path = add(f"nightly-{arch}/openxray-{arch}-launcher-v*-release.apk",
                   f"OpenXRay-Android-{arch}.apk")
        with zipfile.ZipFile(path) as apk:
            libraries = {p for p in apk.namelist() if p.startswith("lib/") and p.endswith("/libmain.so")}
            if libraries != {f"lib/{abi}/libmain.so"} or "AndroidManifest.xml" not in apk.namelist():
                raise ValueError(f"Unexpected APK contents: {path}")
    for arch in ("amd64", "arm64"):
        add(f"AppImage ReleaseMasterGold {arch} */*.AppImage", f"OpenXRay-Linux-{arch}.AppImage")
    for platform, arch in (("macOS", "arm64"), ("macOS Intel", "x86_64")):
        path = add(f"{platform} ReleaseMasterGold {arch} */*.zip", f"OpenXRay-macOS-{arch}.zip")
        with zipfile.ZipFile(path) as package:
            if not package.namelist() or package.testzip():
                raise ValueError(f"Broken macOS archive: {path}")
    for config in ("Debug", "Mixed", "Release", "Release Master Gold"):
        for arch in ("x64", "x86"):
            path = add(f"OpenXRay.{config} {arch} *.zip/*.zip")
            with zipfile.ZipFile(path) as package:
                files = {name.lower() for name in package.namelist()}
                if ("fsgame.ltx" not in files or
                        not any(name.startswith("bin/") and name.endswith(".exe") for name in files) or
                        not any(name.startswith("patches/") and name.endswith(".db") for name in files) or
                        package.testzip()):
                    raise ValueError(f"Incomplete or corrupt Windows archive: {path}")
    (target / "SHA256SUMS").write_text("".join(sorted(checksums)), encoding="utf-8")


if __name__ == "__main__":
    collect(*map(Path, sys.argv[1:]))
