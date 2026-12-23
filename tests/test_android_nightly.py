import hashlib
import json
from pathlib import Path
import runpy
import tempfile
import unittest
import zipfile


ROOT = Path(__file__).resolve().parents[1]
nightly = runpy.run_path(str(ROOT / ".github/scripts/nightly.py"))
collect = nightly["collect"]


def archive(path, files):
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as out:
        for name in files:
            out.writestr(name, name)


def desktop_packages(root):
    for arch in ("amd64", "arm64"):
        directory = root / f"AppImage ReleaseMasterGold {arch} (gcc)"
        directory.mkdir()
        (directory / "openxray.AppImage").write_bytes(b"ELF")
    for platform in ("macOS arm64", "macOS Intel x86_64"):
        name, arch = platform.rsplit(" ", 1)
        archive(root / f"{name} ReleaseMasterGold {arch} (clang)/app.zip", ["game"])
    for config in ("Debug", "Mixed", "Release", "Release Master Gold"):
        for arch in ("x64", "x86"):
            archive(root / f"OpenXRay.{config} {arch} (github-1).zip/{config}-{arch}.zip",
                    ["bin/xr_3da.exe", "fsgame.ltx", "patches/x.db"])
    build = root / "windows"
    build.mkdir()
    for dll in ("xrCore", "xrEngine", "xrGame", "SDL2", "vulkan-1", "msvcp140", "vcruntime140"):
        (build / f"{dll}.dll").write_bytes(b"runtime")
    (build / "xr_3da.exe").write_bytes(b"MZ" + bytes(58) + b"\x40\0\0\0PE\0\0\x64\x86renderer_vulkan\0vkCreateDevice")
    (build / "test.exe").write_bytes(b"unit test")
    (build / "user.ltx").write_bytes(b"settings")
    output = root / "nightly-windows-x64" / nightly["WINDOWS_RELEASE"]
    output.parent.mkdir()
    nightly["package_windows"](build, output)


class AndroidNightly(unittest.TestCase):
    def test_release_assets_match_both_architectures(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            desktop_packages(root)
            for arch, abi in (("arm64", "arm64-v8a"), ("armv7", "armeabi-v7a")):
                apk = root / f"nightly-{arch}/openxray-{arch}-launcher-v1.2.3-release.apk"
                archive(apk, ["AndroidManifest.xml", f"lib/{abi}/libmain.so"])
                manifest = apk.parent / "android-update.json"
                metadata = dict(schema_version=1, application_id="org.openxray.stalker", version_code=1000001,
                                version_name="1.2.3", min_sdk=26, apk_file=apk.name, apk_size_bytes=apk.stat().st_size,
                                apk_sha256=hashlib.sha256(apk.read_bytes()).hexdigest())
                manifest.write_text(json.dumps(metadata))
            out = root / "release"
            collect(root, out)
            self.assertFalse((out / "Release Master Gold-x64.zip").exists())
            with zipfile.ZipFile(out / nightly["WINDOWS_RELEASE"]) as windows:
                self.assertIn("bin/gamedata/shaders/vk/forward_opaque.h", windows.namelist())
                self.assertNotIn("bin/test.exe", windows.namelist())
                self.assertNotIn("bin/user.ltx", windows.namelist())
            for arch in ("arm64", "armv7"):
                data = json.loads((out / f"android-update-{arch}.json").read_bytes())
                self.assertEqual(data["apk_file"], f"OpenXRay-Android-{arch}.apk")
                self.assertEqual(data["apk_sha256"], hashlib.sha256((out / data["apk_file"]).read_bytes()).hexdigest())
            for key, value in (("apk_sha256", "0" * 64), ("version_code", 1000002), ("apk_size_bytes", 1)):
                manifest.write_text(json.dumps({**metadata, key: value}))
                with self.assertRaises(ValueError):
                    collect(root, root / key)

            manifest.write_text(json.dumps(metadata))
            (root / "nightly-windows-x64" / nightly["WINDOWS_RELEASE"]).unlink()
            with self.assertRaisesRegex(ValueError, "nightly-windows-x64"):
                collect(root, root / "missing-windows")

    def test_windows_rejects_non_vulkan_executable_even_with_loader(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            desktop_packages(root)
            build = root / "windows"
            exe = build / "xr_3da.exe"
            exe.write_bytes(exe.read_bytes().replace(b"renderer_vulkan", b"renderer_r4"))
            with self.assertRaisesRegex(ValueError, "Vulkan renderer"):
                nightly["package_windows"](build, root / "legacy.zip")


class NightlyPublication(unittest.TestCase):
    def test_only_replaced_windows_archives_are_removed_after_a_complete_upload(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            packages = [f"OpenXRay.{config}.{arch}-bit.zip"
                        for config in ("Debug", "Mixed", "Release", "Release.Master.Gold")
                        for arch in (32, 64)]
            assets = [{"id": number, "name": Path(name).with_suffix(".7z").name}
                      for number, name in enumerate(packages, 1)]
            assets.extend([{"id": 9, "name": "OpenXRay.Other.64-bit.7z"}, {"id": 10, "name": "notes.txt"}])
            for name in packages + ["SHA256SUMS", "OpenXRay-Android-armv7.apk"]:
                data = name.encode()
                (root / name).write_bytes(data)
                assets.append(dict(name=name, state="uploaded", size=len(data),
                                   digest="sha256:" + hashlib.sha256(data).hexdigest()))
            release = dict(tag_name="latest-nightly", draft=False, assets=assets)
            replaced = nightly["replaced_archives"]
            self.assertCountEqual(replaced(root, release), range(1, 9))
            self.assertEqual(replaced(root, dict(release, assets=assets[8:])), [])
            for invalid in (dict(release, tag_name="v1"), dict(release, draft=True),
                            dict(release, assets=assets[:-1])):
                with self.assertRaises(ValueError):
                    replaced(root, invalid)
            for key, value in (("size", 0), ("state", "starter"), ("digest", None), ("digest", "sha256:wrong")):
                damaged = dict(assets[-1], **{key: value})
                with self.assertRaisesRegex(ValueError, "Android-armv7"):
                    replaced(root, dict(release, assets=assets[:-1] + [damaged]))
