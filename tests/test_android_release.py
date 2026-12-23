import os
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]


class AndroidRelease(unittest.TestCase):
    def test_release_environment(self):
        release = runpy.run_path(str(ROOT / "tools/build-release.py"))
        with patch.dict(os.environ, {"PATH": os.defpath}, clear=True), patch("shutil.which", return_value=sys.executable), \
                patch("pathlib.Path.is_file", return_value=True), patch("subprocess.run") as run:
            for arch, arm64, armv7 in (("arm64", "ON", "OFF"), ("armv7", "OFF", "ON"),
                                       ("universal", "OFF", "OFF")):
                with self.subTest(arch=arch):
                    release["android_release"](3, False, [], arch)
                    env = run.call_args.kwargs["env"]
                    self.assertEqual(env["XRAY_ANDROID_ARM64_ONLY"], arm64)
                    self.assertEqual(env["XRAY_ANDROID_ARMV7_ONLY"], armv7)
        env = run.call_args.kwargs["env"]
        self.assertEqual(env["XRAY_PYTHON"], Path(sys.executable).as_posix())
        self.assertEqual(env["XRAY_ANDROID_GRADLE_VARIANT"], "release")
        for key in ("CMAKE_BUILD_PARALLEL_LEVEL", "XRAY_SLANG_BUILD_JOBS", "VCPKG_MAX_CONCURRENCY"):
            self.assertEqual(env[key], "3")

    def test_sdl_reuse_requires_matching_version(self):
        find = runpy.run_path(str(ROOT / "android/native-dependencies.py"))["find_sdl_source"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            header = root / "include/SDL2/SDL_version.h"
            header.parent.mkdir(parents=True)
            header.write_text("#define SDL_MAJOR_VERSION 2\n#define SDL_MINOR_VERSION 32\n#define SDL_PATCHLEVEL 10\n")
            for name in ("a-old", "matching"):
                source = root / "buildtrees/sdl2/src" / (name + ".clean")
                (source / "android-project").mkdir(parents=True)
                (source / "android-project/gradlew").touch()
                (source / "include").mkdir()
                (source / "include/SDL_version.h").write_text(header.read_text() if name == "matching" else "old")
            with patch.dict(os.environ, {"VCPKG_ROOT": str(root), "SDL2_ANDROID_HOME": ""}), patch("subprocess.run") as run:
                self.assertEqual(find(root), source)
                run.assert_not_called()
