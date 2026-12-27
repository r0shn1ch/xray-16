import hashlib
import json
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import patch
import zipfile


ROOT = Path(__file__).resolve().parents[1]
nightly = runpy.run_path(str(ROOT / ".github/scripts/nightly.py"))
collect = nightly["collect"]


def archive(path, files, binaries=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as out:
        for name in files:
            out.writestr(name, (binaries or {}).get(name, name))


def windows_exe(arch):
    machine = b"\x64\x86" if arch == "x64" else b"\x4c\x01"
    return b"MZ" + bytes(58) + b"\x40\0\0\0PE\0\0" + machine


def desktop_packages(root):
    for arch in ("amd64", "arm64"):
        directory = root / f"AppImage ReleaseMasterGold {arch} (gcc)"
        directory.mkdir()
        machine = 62 if arch == "amd64" else 183
        header = b"\x7fELF\x02\x01\x01\0AI\x02" + bytes(7) + machine.to_bytes(2, "little")
        (directory / "openxray.AppImage").write_bytes(header)
    for platform in ("macOS arm64", "macOS Intel x86_64"):
        name, arch = platform.rsplit(" ", 1)
        cpu = b"\x0c" if arch == "arm64" else b"\x07"
        engine = b"\xcf\xfa\xed\xfe" + cpu + b"\0\0\x01" + bytes(4) + b"\x02\0\0\0"
        archive(root / f"{name} ReleaseMasterGold {arch} (clang)/app.zip",
                ["app/bin/xr_3da"], {"app/bin/xr_3da": engine})
    for config in ("Debug", "Mixed", "Release", "Release Master Gold"):
        for arch in ("x64", "x86"):
            archive(root / f"OpenXRay.{config} {arch} (github-1).zip/{config}-{arch}.zip",
                    ["bin/xrEngine.exe", "fsgame.ltx", "patches/x.db"], {"bin/xrEngine.exe": windows_exe(arch)})
    build = root / "windows"
    build.mkdir()
    for dll in ("AnselSDK64", "discord_game_sdk", "SDL2", "vulkan-1", "msvcp140", "vcruntime140", "vcomp140"):
        (build / f"{dll}.dll").write_bytes(windows_exe("x64"))
    (build / "xr_3da.exe").write_bytes(windows_exe("x64") + b"renderer_vulkan\0vkCreateDevice")
    (build / "test.exe").write_bytes(b"unit test")
    (build / "user.ltx").write_bytes(b"settings")
    output = root / "nightly-windows-x64" / nightly["WINDOWS_RELEASE"]
    output.parent.mkdir()
    nightly["package_windows"](build, output)


class AndroidNightly(unittest.TestCase):
    def test_windows_legacy_replaces_stale_files_and_separates_debug_symbols(self):
        def compress(command, *, check, cwd, env):
            self.assertTrue(check)
            self.assertEqual((cwd / "gamedata/test.vs").read_bytes(), b"shader")
            self.assertFalse((cwd / "gamedata/old.log").exists())
            self.assertFalse((cwd / "gamedata/shaders/vk").exists())
            (cwd / command[-1]).write_bytes(b"patch")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            res = root / "res"
            build = root / "bin/x86/Debug"
            (build / "utils").mkdir(parents=True)
            (res / "gamedata").mkdir(parents=True)
            (res / "bin").mkdir()
            (res / "patches").mkdir()
            for name in ("License.txt", "README.md", "res/openxray_plus.ltx", "res/fsgame.ltx",
                         "res/bin/stale.dll", "res/patches/stale.db", "res/gamedata/old.log"):
                (root / name).write_bytes(b"file")
            (res / "gamedata/test.vs").write_bytes(b"shader")
            vk = Path("gamedata/shaders/vk/unneeded.ps.spv")
            (res / vk).parent.mkdir(parents=True)
            (res / vk).write_bytes(b"unused")
            for name in ("xrEngine.exe", "xrCore.dll", "msvcp140d.dll", "vcruntime140.dll",
                         "xrEngine.pdb", "utils/xrCompress.exe", "utils/xrCompress.pdb"):
                (build / name).write_bytes(windows_exe("x86"))
            writes = root / "build/intermediate/x86/Debug/xrEngine.tlog/link.write.1.tlog"
            writes.parent.mkdir(parents=True)
            writes.write_text("\n".join(str(p) for p in build.rglob("*")), encoding="utf-16")
            for name in ("leftover.dll", "stale.pdb", "other.exe", "utils/old.dll", "SDL2.dll"):
                (build / name).write_bytes(windows_exe("x86"))
            game = res / "OpenXRay.Debug.32-bit.zip"
            archive(game, ["stale.txt"])
            package = nightly["package_legacy_windows"]
            with patch.dict(package.__globals__, ROOT=root, tracked_gamedata=lambda: [Path("gamedata/test.vs"), vk]), \
                    patch("subprocess.run", side_effect=compress):
                package("Debug", "x86", "test.db")
            with zipfile.ZipFile(game) as result:
                self.assertEqual(set(result.namelist()), {"License.txt", "README.md", "fsgame.ltx", "patches/test.db",
                                 "bin/xrEngine.exe", "bin/xrCore.dll", "bin/vcruntime140.dll", "bin/SDL2.dll"})
            with zipfile.ZipFile(res / "Symbols.Debug.32-bit.zip") as symbols:
                self.assertIn("bin/utils/xrCompress.pdb", symbols.namelist())
                self.assertNotIn("bin/stale.pdb", symbols.namelist())
            with zipfile.ZipFile(res / "Utils.Debug.32-bit.zip") as utils:
                self.assertEqual(set(utils.namelist()), {"License.txt", "README.md", "bin/utils/xrCompress.exe"})

    def test_windows_rejects_mislabeled_architecture(self):
        for arch in ("x64", "x86"):
            with self.assertRaises(ValueError):
                nightly["check_windows_exe"](windows_exe(arch), "x86" if arch == "x64" else "x64")

    def test_unexpected_archive_entries(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "package.zip"
            for name in ("../file", "C:/file", "bin/test.pdb", "bin/user.log", "BIN/GAME.EXE",
                         "bin/msvcp140d.dll", "bin/UCRTBASED.DLL", "bin/vcruntime140_1d.dll", "bin/libomp140d.i386.dll",
                         "bin/msvcp140d_atomic_wait.dll", "bin/vcruntime140_threadsd.dll",
                         "user.ltx", "game/_appdata_/temp", "save.scop", "keys/private.pem", "sign.p12"):
                with self.subTest(name=name):
                    archive(path, ["bin/game.exe", name])
                    with zipfile.ZipFile(path) as package, self.assertRaises(ValueError):
                        nightly["check_archive"](package)

    def test_release_assets_match_both_architectures(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            desktop_packages(root)
            for arch, abi in (("arm64", "arm64-v8a"), ("armv7", "armeabi-v7a")):
                apk = root / f"nightly-{arch}/openxray-{arch}-launcher-v1.2.3-release.apk"
                elf_class, machine = (2, 183) if arch == "arm64" else (1, 40)
                elf = b"\x7fELF" + bytes((elf_class, 1)) + bytes(12) + machine.to_bytes(2, "little")
                libraries = {f"lib/{abi}/lib{name}.so": elf for name in ("main", "openal", "slang-compiler", "c++_shared")}
                entries = ["AndroidManifest.xml", "classes.dex", "assets/gamedata/openxray-bundle.sha256", *libraries]
                if arch == "arm64":
                    entries.append("assets/BetterFSR3-MIT.txt")
                archive(apk, entries, libraries)
                manifest = apk.parent / "android-update.json"
                metadata = dict(schema_version=1, application_id="org.openxray.stalker", version_code=1000001,
                                version_name="1.2.3", min_sdk=24, apk_file=apk.name, apk_size_bytes=apk.stat().st_size,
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
            for key, value in (("apk_sha256", "0" * 64), ("version_code", 1000002), ("apk_size_bytes", 1),
                               ("min_sdk", 1), ("version_name", "1.2.4")):
                manifest.write_text(json.dumps({**metadata, key: value}))
                with self.assertRaises(ValueError):
                    collect(root, root / key)

            manifest.write_text(json.dumps(metadata))
            archive(apk, entries, {**libraries, f"lib/{abi}/libopenal.so": elf[:18] + b"\xb7\0"})
            with self.assertRaisesRegex(ValueError, "armeabi-v7a"):
                collect(root, root / "wrong-elf")
            archive(apk, entries[:-1], libraries)
            with self.assertRaisesRegex(ValueError, "APK contents"):
                collect(root, root / "missing-lib")
            archive(apk, entries, libraries)
            metadata["apk_sha256"] = hashlib.sha256(apk.read_bytes()).hexdigest()
            manifest.write_text(json.dumps(metadata))
            (root / "nightly-windows-x64" / nightly["WINDOWS_RELEASE"]).unlink()
            with self.assertRaisesRegex(ValueError, "nightly-windows-x64"):
                collect(root, root / "missing-windows")

    def test_macos_rejects_mislabeled_architecture(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "app.zip"
            arm = b"\xcf\xfa\xed\xfe\x0c\0\0\x01" + bytes(4) + b"\x02\0\0\0"
            archive(path, ["bin/xr_3da"], {"bin/xr_3da": arm})
            with zipfile.ZipFile(path) as package, self.assertRaisesRegex(ValueError, "x86_64"):
                nightly["check_macos"](package, "x86_64")

    def test_packages_reject_build_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "app.zip"
            for extra in ("lib/xrLuaJIT.a", "gamedata/.gitattributes", "assets/gamedata/shaders/compile.py"):
                archive(path, [extra])
                with self.subTest(extra=extra), zipfile.ZipFile(path) as package, self.assertRaisesRegex(ValueError, "build"):
                    nightly["check_archive"](package)

    def test_windows_uses_only_staged_libraries(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            desktop_packages(root)
            build = root / "windows"
            names = [path.name.lower() for path in build.glob("*.dll")]
            (build / "xr_3da.runtime").write_text("\n".join(names), encoding="utf-8")
            (build / "old.dll").write_bytes(windows_exe("x64"))
            (build / "OpenAL-Soft.txt").write_bytes(b"OpenAL license")
            nightly["package_windows"](build, root / "clean.zip")
            with zipfile.ZipFile(root / "clean.zip") as package:
                self.assertEqual(package.read("licenses/OpenAL-Soft.txt"), b"OpenAL license")
                self.assertNotIn("bin/old.dll", package.namelist())
                self.assertNotIn("bin/xr_3da.runtime", package.namelist())
            (build / "SDL2.dll").unlink()
            with self.assertRaisesRegex(ValueError, "sdl2.dll"):
                nightly["package_windows"](build, root / "incomplete.zip")

    def test_windows_rejects_non_vulkan_executable_even_with_loader(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            desktop_packages(root)
            build = root / "windows"
            exe = build / "xr_3da.exe"
            exe.write_bytes(exe.read_bytes().replace(b"renderer_vulkan", b"renderer_r4"))
            with self.assertRaisesRegex(ValueError, "Vulkan renderer"):
                nightly["package_windows"](build, root / "legacy.zip")

    def test_windows_requires_openmp_runtime(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            desktop_packages(root)
            (root / "windows/vcomp140.dll").unlink()
            with self.assertRaisesRegex(ValueError, "vcomp140.dll"):
                nightly["package_windows"](root / "windows", root / "incomplete.zip")

    def test_windows_rejects_mixed_architectures(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            desktop_packages(root)
            (root / "windows/SDL2.dll").write_bytes(windows_exe("x86"))
            with self.assertRaisesRegex(ValueError, "SDL2.dll"):
                nightly["package_windows"](root / "windows", root / "mixed.zip")


class NightlyPublication(unittest.TestCase):
    def test_nightly_rolls_back_partial_uploads_and_renames(self):
        for fault in ("upload", "checksum", "superseded", "rename", "lost_response", "superseded_after", None):
            with self.subTest(fault=fault), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                files = ["game.apk", "new.zip", "update.json", "SHA256SUMS"]
                for name in files:
                    (root / name).write_bytes(name.encode())
                original = {1: "game.apk", 2: "old.txt", 3: "update.json", 4: "SHA256SUMS"}
                assets = {i: {"id": i, "name": name} for i, name in original.items()}
                renamed = []
                checked = 0

                def gh(*args):
                    nonlocal checked
                    if args[:2] == ("release", "upload"):
                        self.assertEqual(args[2], "latest-nightly")
                        for i, path in enumerate(args[3:], 5):
                            self.assertTrue(path.name.startswith("pending-42-1-"))
                            data = path.read_bytes()
                            digest = hashlib.sha256(data).hexdigest() if fault != "checksum" else "wrong"
                            assets[i] = dict(id=i, name=path.name, state="uploaded", size=len(data), digest="sha256:" + digest)
                            if fault == "upload":
                                raise RuntimeError(fault)
                    elif args == ("api", "repos/a/b/releases/tags/latest-nightly"):
                        return json.dumps(dict(id=9, tag_name="latest-nightly", draft=False, assets=list(assets.values())))
                    elif args == ("api", "repos/a/b/git/ref/heads/dev", "--jq", ".object.sha"):
                        checked += 1
                        return "other" if fault == "superseded" or (checked == 2 and fault == "superseded_after") else "head"
                    elif args[:2] == ("api", "--method"):
                        self.assertTrue(args[3].startswith("repos/a/b/releases/assets/"))
                        asset_id = int(args[3].rsplit("/", 1)[1])
                        if args[2] == "DELETE":
                            self.assertNotIn(asset_id, original)
                            self.assertTrue(assets[asset_id]["name"].startswith("pending-42-1-"))
                            del assets[asset_id]
                            return
                        self.assertEqual(args[2], "PATCH")
                        name = args[5].removeprefix("name=")
                        self.assertNotIn(name, [a["name"] for a in assets.values()])
                        if name == "update.json" and asset_id not in original and fault == "rename":
                            raise RuntimeError(fault)
                        assets[asset_id]["name"] = name
                        if name in files:
                            renamed.append(name)
                        if name == "update.json" and asset_id not in original and fault == "lost_response":
                            raise RuntimeError(fault)
                    else:
                        self.fail(str(args))

                stage = nightly["stage_nightly"]
                if fault:
                    with self.assertRaises((ValueError, RuntimeError)):
                        stage(root, "repos/a/b", "head", "42-1", gh)
                    self.assertEqual({i: asset["name"] for i, asset in assets.items()}, original)
                    if fault in ("upload", "checksum", "superseded"):
                        self.assertEqual(renamed, [])
                else:
                    self.assertCountEqual(stage(root, "repos/a/b", "head", "42-1", gh), [1, 3, 4])
                    self.assertEqual(renamed, files)
                    self.assertEqual(assets[2]["name"], "old.txt")
                    self.assertTrue(all(assets[i]["name"].startswith("previous-42-1-") for i in [1, 3, 4]))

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
