"""Package the Windows Vulkan build and collect the current nightly assets."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import zipfile


ROOT = Path(__file__).resolve().parents[2]
WINDOWS_RELEASE = "OpenXRay.Release.Master.Gold.64-bit.zip"


def is_debug_runtime(name):
    return re.fullmatch(
        r"(?:ucrtbased|libomp\d+d\.[a-z0-9_]+|(?:concrt|msvcp|msvcr|vcomp|vcamp|vccorlib|vcruntime|mfc|mfcm)"
        r"\d+(?:_[a-z0-9]+)?u?d(?:_[a-z0-9_]+)?)\.dll",
        Path(name).name, re.IGNORECASE) is not None


def tracked_gamedata():
    paths = subprocess.check_output(["git", "ls-files", "-z", "res/gamedata"], cwd=ROOT)
    for name in paths.decode("utf-8").split("\0"):
        if name and not name.endswith((".gitattributes", ".py")):
            yield Path(name).relative_to("res")


def check_archive(package):
    seen = set()
    for member in package.infolist():
        name = member.filename.rstrip("/").casefold()
        if name.endswith((".gitattributes", "/shaders/compile.py", "/xrluajit.a")):
            raise ValueError(f"Unexpected build files in {package.filename}: {member.filename}")
        if (name in seen or is_debug_runtime(name) or "\\" in name or ":" in name or
                any(part in ("", ".", "..", ".git", ".env", "_appdata_", "user.ltx") for part in name.split("/")) or
                name.endswith((".dmp", ".log", ".pdb", ".jks", ".keystore", ".key", ".pfx", ".p12", ".pem", ".scop"))):
            raise ValueError(f"Unexpected or duplicate entry in {package.filename}: {member.filename}")
        seen.add(name)
    if not seen or package.testzip():
        raise ValueError(f"Empty or corrupt archive: {package.filename}")


def check_windows_exe(exe, arch, name="executable"):
    pe = int.from_bytes(exe[60:64], "little")
    machine = {"x64": b"\x64\x86", "x86": b"\x4c\x01"}[arch]
    if exe[:2] != b"MZ" or pe < 64 or exe[pe:pe + 6] != b"PE\0\0" + machine:
        raise ValueError(f"Expected a {arch} Windows binary: {name}")


def check_windows_dlls(package, arch):
    for name in package.namelist():
        if name.lower().endswith(".dll"):
            check_windows_exe(package.read(name), arch, name)


def check_macos(package, arch):
    check_archive(package)
    executables = [p for p in package.namelist() if p.endswith("/bin/xr_3da") or p == "bin/xr_3da"]
    if len(executables) != 1:
        raise ValueError(f"Expected one macOS engine in {package.filename}")
    with package.open(executables[0]) as stream:
        header = stream.read(16)
    cpu = {"arm64": 0x0100000C, "x86_64": 0x01000007}[arch]
    if (header[:4] != b"\xcf\xfa\xed\xfe" or int.from_bytes(header[4:8], "little") != cpu or
            header[12:16] != b"\x02\0\0\0"):
        raise ValueError(f"Expected a {arch} Mach-O executable in {package.filename}")


def package_windows(build, target):
    libraries = sorted(build.glob("*.dll"))
    manifest = build / "xr_3da.runtime"
    if manifest.is_file():
        required = {name.casefold() for name in manifest.read_text(encoding="utf-8").splitlines()}
        libraries = [path for path in libraries if path.name.casefold() in required]
        missing = required - {path.name.casefold() for path in libraries}
        if missing:
            raise ValueError(f"Missing staged runtime files: {sorted(missing)}")
    # Keep the engine overlay under bin, separate from the player's gamedata.
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as package:
        for path in (ROOT / "res/fsgame.ltx", ROOT / "License.txt", ROOT / "README.md"):
            package.write(path, path.name)
        license_file = build / "OpenAL-Soft.txt"
        if license_file.is_file():
            package.write(license_file, "licenses/OpenAL-Soft.txt")
        for path in (build / "xr_3da.exe", *libraries):
            package.write(path, "bin/" + path.name)
        for relative in tracked_gamedata():
            package.write(ROOT / "res" / relative, Path("bin") / relative)
    check_windows_vulkan(target)


def check_windows_vulkan(path):
    with zipfile.ZipFile(path) as package:
        required = {"fsgame.ltx", "bin/xr_3da.exe", "bin/AnselSDK64.dll", "bin/discord_game_sdk.dll",
                    "bin/SDL2.dll", "bin/vulkan-1.dll", "bin/msvcp140.dll", "bin/vcruntime140.dll", "bin/vcomp140.dll",
                    "bin/gamedata/configs/openxray.ltx", "bin/gamedata/shaders/vk/opaque-variants.json"}
        names = set(package.namelist())
        missing = required - names
        check_archive(package)
        if missing:
            raise ValueError(f"Incomplete or corrupt Windows Vulkan archive: {path}, missing {sorted(missing)}")
        # xrRenderVK is linked into the executable. The loader DLL alone is insufficient.
        exe = package.read("bin/xr_3da.exe")
        check_windows_exe(exe, "x64")
        check_windows_dlls(package, "x64")
        if b"renderer_vulkan" not in exe or b"vkCreateDevice" not in exe:
            raise ValueError("The Windows executable does not contain the Vulkan renderer")
        for shader in (ROOT / "res/gamedata/shaders/vk").glob("*.spv*"):
            name = "bin/gamedata/shaders/vk/" + shader.name
            if name not in names or package.read(name) != shader.read_bytes():
                raise ValueError(f"Missing or stale Windows shader: {name}")


def check_legacy_windows(path, arch):
    with zipfile.ZipFile(path) as package:
        check_archive(package)
        files = {name.lower(): name for name in package.namelist()}
        patches = [name for name in files if name.startswith("patches/") and name.endswith((".db", ".xdb"))]
        if ("fsgame.ltx" not in files or "bin/xrengine.exe" not in files or len(patches) != 1
                or not package.getinfo(files[patches[0]]).file_size):
            raise ValueError(f"Incomplete or corrupt Windows archive: {path}")
        check_windows_exe(package.read(files["bin/xrengine.exe"]), arch)
        check_windows_dlls(package, arch)


def solution_outputs(arch, config):
    build = ROOT / "bin" / arch / config
    paths = set()
    for log in (ROOT / "build/intermediate" / arch / config).rglob("*.write.*.tlog"):
        if log.name.lower().startswith("cl."):
            continue
        data = log.read_bytes()
        encoding = "utf-16" if data.startswith(b"\xff\xfe") else "utf-8-sig"
        for line in data.decode(encoding).splitlines():
            if not line.startswith("^") and line.lower().endswith((".exe", ".dll", ".pdb")):
                path = Path(line)
                if path.is_relative_to(build):
                    paths.add(path)
    return paths


def package_legacy_windows(config, arch, filename):
    if config not in ("Debug", "Mixed", "Release", "Release Master Gold") or arch not in ("x86", "x64"):
        raise ValueError(f"Unknown Windows build: {config} {arch}")
    if not re.fullmatch(r"[\w.-]+\.(?:x?db)", filename, re.IGNORECASE) or len(filename.encode()) >= 64:
        raise ValueError(f"Invalid patch filename: {filename}")
    bits = "32" if arch == "x86" else "64"
    edition = f"{config.replace(' ', '.')}.{bits}-bit"
    res = ROOT / "res"
    build = ROOT / "bin" / arch / config
    utils = build / "utils"

    outputs = solution_outputs(arch, config)

    def products(directory, extensions):
        # The SDL NuGet target copies its runtime outside MSBuild tracking.
        return [p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in extensions
                and (not outputs or p in outputs or p.name.lower() == "sdl2.dll")
                and not (p.name.lower().startswith("mfc") or is_debug_runtime(p.name))]

    with tempfile.TemporaryDirectory(dir=res) as directory:
        stage = Path(directory)
        for relative in tracked_gamedata():
            if relative.parts[:3] == ("gamedata", "shaders", "vk"):
                continue
            (stage / relative).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(res / relative, stage / relative)
        shutil.copyfile(res / "openxray_plus.ltx", stage / "openxray_plus.ltx")
        env = dict(os.environ, PATH=str(build) + os.pathsep + os.environ["PATH"])
        subprocess.run([utils / "xrCompress.exe", "gamedata", "-ltx", "openxray_plus.ltx", "-filename", filename],
                       check=True, cwd=stage, env=env)

        def archive(name, files):
            path = stage / f"{name}.{edition}.zip"
            if not files:
                raise ValueError(f"Missing {name} files in {build}")
            with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as output:
                for doc in (ROOT / "License.txt", ROOT / "README.md"):
                    output.write(doc, doc.name)
                for source in sorted(files):
                    output.write(source, Path("bin") / source.relative_to(build))
                if name == "OpenXRay":
                    output.write(res / "fsgame.ltx", "fsgame.ltx")
                    output.write(stage / filename, "patches/" + filename)
            return path

        game = archive("OpenXRay", products(build, (".exe", ".dll")))
        check_legacy_windows(game, arch)
        symbols = archive("Symbols", products(build, (".pdb",)) + products(utils, (".pdb",)))
        tools = archive("Utils", products(utils, (".exe", ".dll")))
        for path in (game, symbols, tools):
            path.replace(res / path.name)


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
        path, _ = add(f"AppImage ReleaseMasterGold {arch} */*.AppImage", f"OpenXRay-Linux-{arch}.AppImage")
        with path.open("rb") as stream:
            header = stream.read(20)
        machine = 62 if arch == "amd64" else 183
        if (header[:6] != b"\x7fELF\x02\x01" or header[8:11] != b"AI\x02" or
                int.from_bytes(header[18:20], "little") != machine):
            raise ValueError(f"Expected a {arch} AppImage: {path}")
    for platform, arch in (("macOS", "arm64"), ("macOS Intel", "x86_64")):
        path, _ = add(f"{platform} ReleaseMasterGold {arch} */*.zip", f"OpenXRay-macOS-{arch}.zip")
        with zipfile.ZipFile(path) as package:
            check_macos(package, arch)
    for config in ("Debug", "Mixed", "Release", "Release Master Gold"):
        for arch in ("x64", "x86"):
            if config == "Release Master Gold" and arch == "x64":
                path, _ = add(f"nightly-windows-x64/{WINDOWS_RELEASE}")
                check_windows_vulkan(path)
                continue
            path, _ = add(f"OpenXRay.{config} {arch} *.zip/*.zip")
            check_legacy_windows(path, arch)
    (target / "SHA256SUMS").write_text("".join(sorted(checksums)), encoding="utf-8")


def collect_android(target, add, checksums):
    android_version = None
    for arch, abi in (("arm64", "arm64-v8a"), ("armv7", "armeabi-v7a")):
        path, digest = add(f"nightly-{arch}/openxray-{arch}-launcher-v*-release.apk",
                           f"OpenXRay-Android-{arch}.apk")
        with zipfile.ZipFile(path) as apk:
            check_archive(apk)
            libraries = {p for p in apk.namelist() if p.startswith("lib/") and not p.endswith("/")}
            expected = {f"lib/{abi}/lib{name}.so" for name in ("main", "openal", "slang-compiler", "c++_shared")}
            required = {"AndroidManifest.xml", "classes.dex", "assets/gamedata/openxray-bundle.sha256"}
            if arch == "arm64":
                required.add("assets/BetterFSR3-MIT.txt")
            if libraries != expected or not required.issubset(apk.namelist()):
                raise ValueError(f"Unexpected {abi} APK contents: {path}")
            word_size, machine = (2, 183) if arch == "arm64" else (1, 40)
            for name in libraries:
                with apk.open(name) as library:
                    header = library.read(20)
                if header[:6] != b"\x7fELF" + bytes((word_size, 1)) or int.from_bytes(header[18:20], "little") != machine:
                    raise ValueError(f"Expected a {abi} library in {path}: {name}")
        manifest = json.loads((path.parent / "android-update.json").read_text(encoding="utf-8"))
        if (manifest["schema_version"] != 1 or manifest["application_id"] != "org.openxray.stalker"
                or manifest.get("min_sdk") != 24 or not re.fullmatch(r"\d+\.\d+\.\d+", manifest["version_name"])
                or path.name != f"openxray-{arch}-launcher-v{manifest['version_name']}-release.apk"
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


def stage_nightly(directory, repo, revision, run, gh):
    tag = "latest-nightly"
    pending, backup = f"pending-{run}-", f"previous-{run}-"
    paths = sorted(directory.iterdir(), key=lambda p: (p.name == "SHA256SUMS", p.suffix == ".json", p.name))
    staged_names = {pending + path.name for path in paths}

    def release():
        info = json.loads(gh("api", f"{repo}/releases/tags/{tag}"))
        if info["tag_name"] != tag or info["draft"]:
            raise ValueError("Expected the published latest-nightly release")
        return info

    def rename(asset_id, name):
        gh("api", "--method", "PATCH", f"{repo}/releases/assets/{asset_id}", "-f", f"name={name}")

    def check_head():
        if gh("api", f"{repo}/git/ref/heads/dev", "--jq", ".object.sha").strip() != revision:
            raise RuntimeError("Superseded by another dev commit")

    original = release()
    existing = {a["name"]: a["id"] for a in original["assets"]}
    if any(name.startswith((pending, backup)) for name in existing):
        raise ValueError("Staging names already in use")

    moves, superseded = [], []
    try:
        with tempfile.TemporaryDirectory() as temp:
            files = [shutil.copyfile(path, Path(temp) / (pending + path.name)) for path in paths]
            gh("release", "upload", tag, *files)
        staged = release()
        replaced_archives(directory, staged, pending)
        assets = {a["name"]: a["id"] for a in staged["assets"]}
        if staged["id"] != original["id"] or any(assets.get(p.name) != existing.get(p.name) for p in paths):
            raise RuntimeError("Nightly changed during upload")
        check_head()
        for path in paths:
            name = path.name
            if name in existing:
                old_id = existing[name]
                moves.append((old_id, name, backup + name))
                rename(old_id, backup + name)
                superseded.append(old_id)
            new_id = assets[pending + name]
            moves.append((new_id, pending + name, name))
            rename(new_id, name)
        replaced_archives(directory, release())
        check_head()
        return superseded
    except BaseException:
        current = release()
        if current["id"] == original["id"]:
            names = {a["id"]: a["name"] for a in current["assets"]}
            # A failed request may have renamed the asset before the response was lost.
            for asset_id, old, new in reversed(moves):
                if names.get(asset_id) == new:
                    rename(asset_id, old)
                    names[asset_id] = old
            for asset_id, name in names.items():
                if name in staged_names and asset_id not in existing.values():
                    gh("api", "--method", "DELETE", f"{repo}/releases/assets/{asset_id}")
        raise


def gh_command(*args):
    return subprocess.check_output(["gh", *args], text=True)


def replaced_archives(directory, release, prefix=""):
    """Return old Windows asset IDs only after the entire upload is verified."""
    if release["tag_name"] != "latest-nightly" or release["draft"]:
        raise ValueError("Expected the published latest-nightly release")
    assets = {asset["name"]: asset for asset in release["assets"]}
    if not (directory / "SHA256SUMS").is_file():
        raise ValueError("Missing nightly checksums")
    for path in directory.iterdir():
        asset = assets.get(prefix + path.name)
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
    mode.add_argument("--windows-legacy", action="store_true", help="package an engine.sln configuration and platform")
    parser.add_argument("--patch", help="override the legacy game patch filename")
    mode.add_argument("--stage", action="store_true", help="upload and verify assets before replacing the current nightly")
    mode.add_argument("--replaced", action="store_true", help="verify the uploaded release and list obsolete asset IDs")
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    if args.stage:
        run = f"{os.environ['GITHUB_RUN_ID']}-{os.environ['GITHUB_RUN_ATTEMPT']}"
        ids = stage_nightly(args.source, f"repos/{os.environ['GITHUB_REPOSITORY']}", os.environ["GITHUB_SHA"], run, gh_command)
        args.target.write_text("".join(f"{asset_id}\n" for asset_id in ids), encoding="utf-8")
    elif args.replaced:
        for asset_id in replaced_archives(args.source, json.loads(args.target.read_bytes())):
            print(asset_id)
    elif args.windows_legacy:
        package_legacy_windows(str(args.source), str(args.target), args.patch or "xpatch_openxray_plus.db")
    elif args.windows:
        package_windows(args.source, args.target)
    else:
        collect(args.source, args.target)
