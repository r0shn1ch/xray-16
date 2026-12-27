import hashlib
import io
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
import xml.etree.ElementTree as ET
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]


class AndroidRelease(unittest.TestCase):
    @unittest.skipUnless(shutil.which("cmake") and shutil.which("git"), "requires CMake and Git")
    def test_pinned_renderer_checkout_reuses_local_revision_without_network(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "origin"
            dest = Path(tmp) / "renderer"
            repo.mkdir()
            env = dict(os.environ, GIT_ALLOW_PROTOCOL="file", GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")

            def git(*args):
                return subprocess.check_output(["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid",
                                                *args], cwd=repo, env=env, text=True, stderr=subprocess.PIPE).strip()

            git("init", "-q")
            git("config", "uploadpack.allowFilter", "true")
            (repo / "src").mkdir()
            header = repo / "src/header.h"
            header.write_text("first")
            git("add", "src/header.h")
            git("commit", "-qm", "first")
            first = git("rev-parse", "HEAD")
            header.write_text("second")
            git("commit", "-qam", "second")
            second = git("rev-parse", "HEAD")

            def prepare(revision):
                subprocess.run(["cmake", f"-Ddestination={dest.as_posix()}", f"-Drepository={repo.as_uri()}",
                                f"-Drevision={revision}", "-Dtree=src", "-P", ROOT / "cmake/FetchGitTree.cmake"],
                               check=True, env=env, capture_output=True)

            prepare(first)
            self.assertEqual((dest / "src/header.h").read_text(), "first")
            env["GIT_ALLOW_PROTOCOL"] = ""
            prepare(first)
            env["GIT_ALLOW_PROTOCOL"] = "file"
            prepare(second)
            self.assertEqual((dest / "src/header.h").read_text(), "second")

    @unittest.skipUnless(shutil.which("git"), "requires Git")
    def test_interrupted_submodule_checkout(self):
        finish = runpy.run_path(str(ROOT / "tools/build-release.py"))["finish_interrupted_checkout"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            module = root / "module"

            def git(*args):
                subprocess.run(["git", *args], cwd=root, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

            git("init", "source")
            (root / "source/header.h").write_text("first")
            git("-C", "source", "add", "header.h")
            git("-C", "source", "-c", "user.name=test", "-c", "user.email=test@example.invalid",
                "-c", "commit.gpgsign=false", "commit", "-m", "source")
            git("clone", "--no-checkout", "--separate-git-dir", str(root / "metadata"), "source", "module")
            (module / "local").touch()
            finish(module)
            self.assertFalse((module / "header.h").exists())
            (module / "local").unlink()
            finish(module)
            self.assertEqual((module / "header.h").read_text(), "first")
            git("-C", "module", "rm", "header.h")
            finish(module)
            self.assertFalse((module / "header.h").exists())

    @unittest.skipUnless(shutil.which("git"), "requires Git")
    def test_sparse_checkout_keeps_the_pinned_imgui_commit(self):
        checkout = runpy.run_path(str(ROOT / "tools/build-release.py"))["checkout_new_module"]
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, GIT_ALLOW_PROTOCOL="file", GIT_NO_LAZY_FETCH="0"):
            root = Path(tmp)
            module = "Externals/imgui"

            def git(*args):
                return subprocess.check_output(["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid",
                                                "-c", "commit.gpgsign=false", *args], cwd=root, stderr=subprocess.PIPE,
                                               text=True).strip()

            git("init")
            if "--filter" not in subprocess.run(["git", "submodule", "-h"], cwd=root, stdout=subprocess.PIPE,
                                                stderr=subprocess.STDOUT, text=True).stdout:
                self.skipTest("Git does not support filtered submodule updates")
            git("init", "source")
            git("-C", "source", "config", "uploadpack.allowFilter", "true")
            for name in ("imgui.cpp", "backends/imgui_impl_opengl3.cpp", "examples/unused"):
                item = root / "source" / name
                item.parent.mkdir(exist_ok=True)
                item.write_text(name)
            git("-C", "source", "add", ".")
            git("-C", "source", "commit", "-m", "pin")
            pin = git("-C", "source", "rev-parse", "HEAD")
            (root / "source/imgui.cpp").write_text("newer")
            git("-C", "source", "commit", "-am", "head")
            (root / ".gitmodules").write_text(f'[submodule "{module}"]\npath = {module}\nurl = {(root / "source").as_uri()}\n')
            git("add", ".gitmodules")
            git("update-index", "--add", "--cacheinfo", f"160000,{pin},{module}")
            git("commit", "-m", "root")
            git("submodule", "init")
            with patch.dict(checkout.__globals__, ROOT=root):
                checkout(["git", "submodule", "update"], f"-{pin} {module}", {module: ["--cone", "backends"]})
                self.assertEqual(git("-C", module, "rev-parse", "HEAD"), pin)
                self.assertTrue((root / module / "backends/imgui_impl_opengl3.cpp").is_file())
                self.assertFalse((root / module / "examples").exists())
                self.assertTrue((root / module / ".git").is_file())

    def test_windows_toolset_selection(self):
        release = runpy.run_path(str(ROOT / "tools/build-release.py"))
        select = release["windows_toolchain"]
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"ProgramFiles(x86)": tmp, "VCToolsVersion": ""}):
            root = Path(tmp)
            for relative in ("Microsoft Visual Studio/Installer/vswhere.exe", "VC/Tools/Llvm/x64/bin/clang.exe"):
                file = root / relative
                file.parent.mkdir(parents=True, exist_ok=True)
                file.touch()
            instance = {"installationPath": tmp, "installationVersion": "18.0"}

            def selected():
                with patch("subprocess.check_output", side_effect=[json.dumps([instance]), "Visual Studio 18 2026"]):
                    return select()[1]

            for version in ("14.52.37025", "14.40.33807"):
                cl = root / "VC/Tools/MSVC" / version / "bin/Hostx64/x64/cl.exe"
                cl.parent.mkdir(parents=True)
                cl.touch()
                self.assertEqual(selected(), version)
            os.environ["VCToolsVersion"] = "14.52.37025"
            self.assertEqual(selected(), "14.52.37025")
            self.assertEqual(release["windows_platform_toolset"](selected()), "v145")
            self.assertEqual(release["windows_platform_toolset"]("14.40.33807"), "v143")

    def test_windows_solution_skips_vulkan_submodule_only_when_built_alone(self):
        prepare = runpy.run_path(str(ROOT / "tools/build-release.py"))["prepare_submodules"]
        skip = ":(exclude)Externals/Vulkan-Headers"
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / ".git").mkdir()
            with patch.dict(prepare.__globals__, ROOT=Path(tmp)), patch("subprocess.check_output", return_value="") as git:
                prepare(["windows"], True, 2, legacy_only=True)
                self.assertIn(skip, git.call_args_list[0].args[0])
                git.reset_mock()
                prepare(["windows", "android"], True, 2)
                self.assertNotIn(skip, git.call_args_list[0].args[0])

    def test_windows_solution_reuses_packages_without_nuget_or_downloads(self):
        build = runpy.run_path(str(ROOT / "tools/build-release.py"))["windows_legacy"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "src").mkdir()
            (root / "src/packages.config").write_text('<packages><package id="sdk" version="1.0"/></packages>')
            package = root / "src/packages/sdk.1.0/sdk.1.0.nupkg"
            with patch.dict(build.__globals__, ROOT=root), \
                    patch("subprocess.check_output", return_value=b"src/packages.config\0"), \
                    patch("shutil.which", side_effect=lambda tool: "msbuild" if tool == "msbuild" else None), \
                    patch("subprocess.run") as run:
                with self.assertRaisesRegex(RuntimeError, "sdk.1.0"):
                    build("x86", 4, "Debug", True, False)
                run.assert_not_called()
                with self.assertRaisesRegex(RuntimeError, "restore incomplete"):
                    build("x86", 4, "Debug", False, False)
                self.assertIn("/p:RestorePackagesConfig=true", run.call_args.args[0])
                self.assertIn("/t:Restore", run.call_args.args[0])
                package.parent.mkdir(parents=True)
                package.touch()
                for installed in (True, False):
                    run.reset_mock()
                    build("x86", 4, "ReleaseMasterGold", installed, False)
                    self.assertEqual(run.call_count, 2)
                    command = run.call_args_list[0].args[0]
                    self.assertIn("/p:Platform=x86", command)
                    self.assertIn("/p:Configuration=Release Master Gold", command)
                    self.assertIn("/nr:false", command)
                    self.assertNotIn("/p:EnableUnitySupport=true", command)
                    build_env = run.call_args_list[0].kwargs["env"]
                    self.assertEqual(build_env["EnableUnitySupport"], "true")
                    self.assertIn("/PDBALTPATH:%_PDB%", build_env["_LINK_"])
                    self.assertIn("/LTCG", build_env["_LINK_"])
                    self.assertIn("/wd5048", build_env["_CL_"])
                    self.assertIn("/pathmap:", build_env["_CL_"])
                    self.assertIn("--windows-legacy", run.call_args_list[1].args[0])

    def test_vcpkg_sources_require_verified_archive_or_pinned_git_commit(self):
        sources = runpy.run_path(str(ROOT / "android/native-dependencies.py"))["vcpkg_sources"]
        revision = sources.__globals__["VCPKG_REVISION"]
        data = io.BytesIO()
        with tarfile.open(fileobj=data, mode="w:gz") as archive:
            archive.addfile(tarfile.TarInfo(f"vcpkg-{revision}/.vcpkg-root"))
        expected = hashlib.sha256(data.getvalue()).hexdigest()
        data.seek(0)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sources.__globals__, VCPKG_SOURCE_SHA256=expected), \
                patch("urllib.request.urlopen", side_effect=[data, io.BytesIO(b"bad")]), \
                patch("subprocess.run") as run:
            root = Path(tmp)
            self.assertTrue((sources(root) / ".vcpkg-root").is_file())
            run.assert_not_called()
            self.assertEqual(sources(root), root / "source")
            self.assertIn(revision, run.call_args_list[1].args[0])

    def test_installed_only_blocks_vcpkg_bootstrap(self):
        get_tool = runpy.run_path(str(ROOT / "android/native-dependencies.py"))["vcpkg_executable"]
        with tempfile.TemporaryDirectory() as tmp, patch.dict(get_tool.__globals__, BUILD=Path(tmp), INSTALLED_ONLY=True), \
                patch.dict(os.environ, VCPKG_ROOT=""), patch("urllib.request.urlopen") as fetch, \
                patch("subprocess.run") as run:
            with self.assertRaisesRegex(RuntimeError, "Missing local vcpkg"):
                get_tool()
            fetch.assert_not_called()
            run.assert_not_called()

    def test_windows_bootstrap_verifies_download_before_install(self):
        bootstrap = runpy.run_path(str(ROOT / "android/native-dependencies.py"))["bootstrap_windows"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "scripts").mkdir()
            (root / "scripts/vcpkg-tool-metadata.txt").write_text("VCPKG_TOOL_RELEASE_TAG=2026-10-29\n")
            tool = root / "vcpkg.exe"
            with patch("urllib.request.urlopen", return_value=io.BytesIO(b"truncated")):
                with self.assertRaisesRegex(RuntimeError, "Checksum mismatch"):
                    bootstrap(root)
            self.assertFalse(tool.exists())
            expected = hashlib.sha256(b"ok").hexdigest()
            with patch.dict(bootstrap.__globals__, VCPKG_WINDOWS_SHA256=expected), \
                    patch("urllib.request.urlopen", return_value=io.BytesIO(b"ok")):
                bootstrap(root)
            self.assertEqual(tool.read_bytes(), b"ok")
            self.assertTrue((root / "vcpkg.disable-metrics").is_file())

    @unittest.skipUnless(shutil.which("cmake"), "requires CMake")
    def test_staged_sdk_preserves_patches_until_input_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source"
            source.mkdir()
            header = source / "test.h"
            header.write_text("before")
            script = root / "stage.cmake"
            script.write_text(f'''cmake_minimum_required(VERSION 3.23)
include("{(ROOT / "cmake/StageSdk.cmake").as_posix()}")
set(FETCHCONTENT_SOURCE_DIR_XRAY_NVRHI ON)
set(xray_nvrhi_SOURCE_DIR "${{CMAKE_CURRENT_BINARY_DIR}}/source")
xray_stage_sdk(xray_nvrhi)
''')
            def stage():
                subprocess.run(["cmake", "-P", script], cwd=root, check=True)
            stage()
            staged = root / "_deps/xray_nvrhi-local/test.h"
            staged.write_text("patched")
            stage()
            self.assertEqual(staged.read_text(), "patched")
            self.assertEqual(header.read_text(), "before")
            header.write_text("update")
            stage()
            self.assertEqual(staged.read_text(), "update")
            staged.unlink()
            stage()
            self.assertEqual(staged.read_text(), "update")

    @staticmethod
    def renderer_sources(deps, abi):
        if abi in ("arm64", "x86_64"):
            for name in ("CMakeLists.txt", "LICENSES/MIT.txt", "include/host/ffxm_fsr3upscaler.h",
                         "src/backends/shared/blob_accessors/prebuilt_shaders/ffxm_fsr3upscaler_prepare_inputs_pass_permutations.h"):
                path = deps / "xray_better_fsr3-src" / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
        nvrhi = "nvrhi-armv7" if abi in ("armv7", "x86") else "xray_nvrhi-src"
        for file in ("xray_bcdec-src/bcdec.h", "xray_meshoptimizer-src/CMakeLists.txt",
                     "xray_meshoptimizer-src/src/meshoptimizer.h", f"{nvrhi}/CMakeLists.txt",
                     f"{nvrhi}/include/nvrhi/nvrhi.h"):
            (deps / file).parent.mkdir(parents=True, exist_ok=True)
            (deps / file).touch()

    def test_offline_renderer_cache(self):
        release = runpy.run_path(str(ROOT / "tools/build-release.py"))
        options = release["source_options"]
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {}, clear=True), \
                patch.dict(options.__globals__, BUILD=Path(tmp)):
            for abi, directory in (("x86", "native-x86-Debug"), ("x86_64", "native-x86_64-Debug")):
                deps = Path(tmp) / "android-apk-dual" / directory / "_deps"
                self.renderer_sources(deps, abi)
                self.assertEqual(options("android", [], True, abi, "Debug"),
                                 ["-DFETCHCONTENT_FULLY_DISCONNECTED=ON", "-U", "FETCHCONTENT_SOURCE_DIR_XRAY_*"])
            (deps / "xray_better_fsr3-src/LICENSES/MIT.txt").unlink()
            with self.assertRaisesRegex(RuntimeError, "xray_better_fsr3"):
                options("android", [], True, "x86_64", "Debug")
            with self.assertRaisesRegex(RuntimeError, "xray_fsr3_android"):
                options("android", [], True, "arm64")

    def test_offline_skips_incomplete_renderer_source(self):
        options = runpy.run_path(str(ROOT / "tools/build-release.py"))["source_options"]
        with tempfile.TemporaryDirectory() as tmp, patch.dict(options.__globals__, BUILD=Path(tmp)):
            first = Path(tmp) / "incomplete"
            self.renderer_sources(first, None)
            (first / "xray_nvrhi-src/include/nvrhi/nvrhi.h").unlink()
            with self.assertRaisesRegex(RuntimeError, "xray_nvrhi"):
                options("linux", [first], True)
            second = Path(tmp) / "complete"
            self.renderer_sources(second, None)
            self.assertIn(f"-DFETCHCONTENT_SOURCE_DIR_XRAY_NVRHI={second.as_posix()}/xray_nvrhi-src",
                          options("linux", [first, second], True))

    def test_offline_build_keeps_its_own_sdk_paths(self):
        release = runpy.run_path(str(ROOT / "tools/build-release.py"))
        options = release["source_options"]
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {}, clear=True), \
                patch.dict(options.__globals__, BUILD=Path(tmp)):
            for target, ninja, abis in (("windows", False, (None,)), ("windows", True, (None,)),
                                        ("linux", False, (None,)), ("android", False, ("arm64", "armv7"))):
                for abi in abis:
                    deps = release["code_directory"](target, abi, "Mixed", ninja) / "_deps"
                    self.renderer_sources(deps, abi)
                    if target in ("windows", "android"):
                        sdk = deps / ("fsr3-armv7" if abi == "armv7" else f"xray_fsr3_{target}-src") / "sdk"
                        for file in ("CMakeLists.txt", "tools/binary_store/FidelityFX_SC.exe",
                                     "tools/binary_store/glslangValidator.exe", "tools/ffx_shader_compiler/CMakeLists.txt"):
                            (sdk / file).parent.mkdir(parents=True, exist_ok=True)
                            (sdk / file).touch()
                    if abi == "arm64":
                        self.assertEqual(options("android", [], True, "universal", "Mixed"),
                                         ["-DFETCHCONTENT_FULLY_DISCONNECTED=ON", "-U", "FETCHCONTENT_SOURCE_DIR_XRAY_*"])
                self.assertEqual(options(target, [], True, config="Mixed", ninja=ninja),
                                 ["-DFETCHCONTENT_FULLY_DISCONNECTED=ON", "-U", "FETCHCONTENT_SOURCE_DIR_XRAY_*"])

    def test_git_bash_from_cmd_and_login_shell(self):
        find = runpy.run_path(str(ROOT / "tools/build-release.py"))["windows_git_bash"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve() / "Portable Git"
            bash = root / "bin/bash.exe"
            bash.parent.mkdir(parents=True)
            bash.touch()
            for directory in ("cmd", "bin", "mingw64/bin", "ucrt64/bin"):
                with self.subTest(directory=directory), patch("shutil.which", return_value=root / directory / "git.exe"):
                    self.assertEqual(find(), bash)
        with patch("shutil.which", return_value=None), self.assertRaisesRegex(RuntimeError, "Git Bash"):
            find()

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
        self.assertEqual(env["XRAY_ANDROID_PACKAGER"], "gradle")
        for key in ("CMAKE_BUILD_PARALLEL_LEVEL", "XRAY_SLANG_BUILD_JOBS", "VCPKG_MAX_CONCURRENCY"):
            self.assertEqual(env[key], "3")

    def test_android_vulkan_commands_require_matching_version_or_extension(self):
        generate = runpy.run_path(str(ROOT / "android/vulkan-commands.py"))["generate"]
        registry = ET.fromstring("""
            <registry>
              <feature api="vulkan,vulkansc" number="1.2">
                <require><command name="vkWaitSemaphores"/></require>
                <require api="vulkansc"><command name="vkGetFaultData"/></require>
              </feature>
              <extensions>
                <extension name="VK_KHR_timeline_semaphore" supported="vulkan">
                  <require><command name="vkWaitSemaphoresKHR"/></require>
                </extension>
                <extension name="VK_VENDOR_disabled" supported="disabled">
                  <require><command name="vkDisabled"/></require>
                </extension>
              </extensions>
            </registry>""")
        core, extension = generate(registry)
        self.assertIn("api_version >= VK_API_VERSION_1_2", core)
        self.assertIn('"vkWaitSemaphores"', core)
        self.assertNotIn("vkGetFaultData", core)
        self.assertIn('extensions.count("VK_KHR_timeline_semaphore")', extension)
        self.assertIn('"vkWaitSemaphoresKHR"', extension)

    def test_android_sdk_packager_needs_no_gradle_cache(self):
        release = runpy.run_path(str(ROOT / "tools/build-release.py"))["android_release"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "lib").mkdir()
            (root / "lib/libslang-compiler.so").touch()
            env = {"PATH": os.defpath, "ANDROID_DEPS_PREFIX_ARM64": tmp, "XRAY_SLANG_ROOT": tmp,
                   "GRADLE_USER_HOME": str(root / "absent")}
            with patch.dict(os.environ, env, clear=True), patch.dict(release.__globals__, windows_git_bash=lambda: "bash"), \
                 patch("shutil.which", return_value=sys.executable), patch("subprocess.run") as run:
                release(2, True, [], "arm64", "Mixed", "sdk")
                settings = run.call_args.kwargs["env"]
                self.assertEqual(settings["XRAY_ANDROID_PACKAGER"], "sdk")
                self.assertEqual(settings["XRAY_ANDROID_GRADLE_VARIANT"], "debug")
                self.assertEqual(settings["XRAY_DEPENDENCIES_INSTALLED_ONLY"], "ON")
                self.assertNotIn("GRADLE_BIN", settings)
                with self.assertRaisesRegex(RuntimeError, "Missing gradle-"):
                    release(2, True, [], "arm64", "Mixed")

    @unittest.skipUnless(sys.platform == "linux", "requires Linux host shader tools")
    def test_offline_shader_compiler_cache(self):
        install = runpy.run_path(str(ROOT / "android/native-dependencies.py"))["install_host_shaders"]
        with tempfile.TemporaryDirectory() as tmp, patch("shutil.which", return_value=None), \
                patch.dict(install.__globals__, BUILD=Path(tmp), INSTALLED_ONLY=True):
            arch = "arm64" if os.uname().machine in {"aarch64", "arm64"} else "x64"
            tools = Path(tmp) / "android-dependencies/linux" / f"{arch}-linux/tools/glslang"
            tools.mkdir(parents=True)
            for name in ("glslangValidator", "glslang"):
                compiler = tools / name
                compiler.write_text('#!/bin/sh\ntest "$1" = -Os\n')
                compiler.chmod(0o755)
                subprocess.run([install() / "glslangValidator", "-Os", "--version"], check=True)
                compiler.unlink()
            with self.assertRaisesRegex(RuntimeError, "glslang"):
                install()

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
