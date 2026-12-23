"""Package the Windows Vulkan build and collect the current nightly assets."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import zipfile


ROOT = Path(__file__).resolve().parents[2]
WINDOWS_RELEASE = "OpenXRay.Release.Master.Gold.64-bit.zip"


def package_windows(build, target):
    # Keep the engine overlay under bin, separate from the player's gamedata.
    assets = subprocess.check_output(["git", "ls-files", "-z", "res/gamedata"], cwd=ROOT)
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as package:
        for path in (ROOT / "res/fsgame.ltx", ROOT / "License.txt", ROOT / "README.md"):
            package.write(path, path.name)
        for path in (build / "xr_3da.exe", *sorted(build.glob("*.dll"))):
            package.write(path, "bin/" + path.name)
        for name in assets.decode("utf-8").split("\0"):
            if name and not name.endswith((".gitattributes", ".py")):
                relative = Path(name).relative_to("res")
                package.write(ROOT / name, Path("bin") / relative)
    check_windows_vulkan(target)


def check_windows_vulkan(path):
    with zipfile.ZipFile(path) as package:
        required = {"fsgame.ltx", "bin/xr_3da.exe", "bin/xrCore.dll", "bin/xrEngine.dll", "bin/xrGame.dll",
                    "bin/SDL2.dll", "bin/vulkan-1.dll", "bin/msvcp140.dll", "bin/vcruntime140.dll",
                    "bin/gamedata/configs/openxray.ltx", "bin/gamedata/shaders/vk/opaque-variants.json"}
        names = set(package.namelist())
        missing = required - names
        if missing or package.testzip():
            raise ValueError(f"Incomplete or corrupt Windows Vulkan archive: {path}, missing {sorted(missing)}")
        # xrRenderVK is linked into the executable. The loader DLL alone is insufficient.
        exe = package.read("bin/xr_3da.exe")
        pe = int.from_bytes(exe[60:64], "little")
        if exe[:2] != b"MZ" or exe[pe:pe + 6] != b"PE\0\0\x64\x86":
            raise ValueError("Expected an x64 Windows executable")
        if b"renderer_vulkan" not in exe or b"vkCreateDevice" not in exe:
            raise ValueError("The Windows executable does not contain the Vulkan renderer")
        for shader in (ROOT / "res/gamedata/shaders/vk").glob("*.spv*"):
            name = "bin/gamedata/shaders/vk/" + shader.name
            if name not in names or package.read(name) != shader.read_bytes():
                raise ValueError(f"Missing or stale Windows shader: {name}")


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
        return path, digest

    collect_android(target, add, checksums)
    for arch in ("amd64", "arm64"):
        add(f"AppImage ReleaseMasterGold {arch} */*.AppImage", f"OpenXRay-Linux-{arch}.AppImage")
    for platform, arch in (("macOS", "arm64"), ("macOS Intel", "x86_64")):
        path, _ = add(f"{platform} ReleaseMasterGold {arch} */*.zip", f"OpenXRay-macOS-{arch}.zip")
        with zipfile.ZipFile(path) as package:
            if not package.namelist() or package.testzip():
                raise ValueError(f"Broken macOS archive: {path}")
    for config in ("Debug", "Mixed", "Release", "Release Master Gold"):
        for arch in ("x64", "x86"):
            if config == "Release Master Gold" and arch == "x64":
                path, _ = add(f"nightly-windows-x64/{WINDOWS_RELEASE}")
                check_windows_vulkan(path)
                continue
            path, _ = add(f"OpenXRay.{config} {arch} *.zip/*.zip")
            with zipfile.ZipFile(path) as package:
                files = {name.lower() for name in package.namelist()}
                if ("fsgame.ltx" not in files or
                        not any(name.startswith("bin/") and name.endswith(".exe") for name in files) or
                        not any(name.startswith("patches/") and name.endswith(".db") for name in files) or
                        package.testzip()):
                    raise ValueError(f"Incomplete or corrupt Windows archive: {path}")
    (target / "SHA256SUMS").write_text("".join(sorted(checksums)), encoding="utf-8")


def collect_android(target, add, checksums):
    android_version = None
    for arch, abi in (("arm64", "arm64-v8a"), ("armv7", "armeabi-v7a")):
        path, digest = add(f"nightly-{arch}/openxray-{arch}-launcher-v*-release.apk",
                           f"OpenXRay-Android-{arch}.apk")
        with zipfile.ZipFile(path) as apk:
            libraries = {p for p in apk.namelist() if p.startswith("lib/") and p.endswith("/libmain.so")}
            if libraries != {f"lib/{abi}/libmain.so"} or "AndroidManifest.xml" not in apk.namelist():
                raise ValueError(f"Unexpected APK contents: {path}")
        manifest = json.loads((path.parent / "android-update.json").read_text(encoding="utf-8"))
        if (manifest["schema_version"] != 1 or manifest["application_id"] != "org.openxray.stalker"
                or manifest["apk_file"] != path.name or manifest["apk_size_bytes"] != path.stat().st_size
                or manifest["apk_sha256"] != digest or manifest["version_code"] <= 0):
            raise ValueError(f"Invalid Android manifest for {arch}")
        version = manifest["version_code"], manifest["version_name"]
        if android_version is None:
            android_version = version
        elif version != android_version:
            raise ValueError("Android builds must use the same version")
        manifest["apk_file"] = f"OpenXRay-Android-{arch}.apk"
        metadata = target / f"android-update-{arch}.json"
        data = (json.dumps(manifest, indent=2) + "\n").encode()
        metadata.write_bytes(data)
        checksums.append(f"{hashlib.sha256(data).hexdigest()}  {metadata.name}\n")


def replaced_archives(directory, release):
    """Return old Windows asset IDs only after the entire upload is verified."""
    if release["tag_name"] != "latest-nightly" or release["draft"]:
        raise ValueError("Expected the published latest-nightly release")
    assets = {asset["name"]: asset for asset in release["assets"]}
    if not (directory / "SHA256SUMS").is_file():
        raise ValueError("Missing nightly checksums")
    for path in directory.iterdir():
        asset = assets.get(path.name)
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if (not asset or asset["state"] != "uploaded" or asset["size"] != path.stat().st_size
                or asset.get("digest") != f"sha256:{digest}"):
            raise ValueError(f"Missing or incomplete nightly upload: {path.name}")

    # Keep unrelated attachments, including archives without a replacement.
    obsolete = []
    for package in sorted(directory.glob("OpenXRay.*-bit.zip")):
        old = assets.get(package.with_suffix(".7z").name)
        if old:
            obsolete.append(int(old["id"]))
    return obsolete


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--windows", action="store_true", help="package the CMake x64 release")
    mode.add_argument("--replaced", action="store_true", help="verify the uploaded release and list obsolete asset IDs")
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    if args.replaced:
        for asset_id in replaced_archives(args.source, json.loads(args.target.read_bytes())):
            print(asset_id)
    elif args.windows:
        package_windows(args.source, args.target)
    else:
        collect(args.source, args.target)
