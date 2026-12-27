#!/usr/bin/env python3
"""Build OpenXRay release packages from the current checkout."""

import argparse
from contextlib import contextmanager
import filecmp
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import uuid


ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"


def find_windows_build_tools(legacy=False, cmake=True):
    # Git Bash and cmd do not automatically inherit Visual Studio's tool paths.
    vswhere = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio/Installer/vswhere.exe"
    if not vswhere.is_file():
        return
    tools = {}
    if cmake:
        base = "Common7/IDE/CommonExtensions/Microsoft/CMake/"
        tools.update(cmake=base + "CMake/bin/cmake.exe", ninja=base + "Ninja/ninja.exe")
    if legacy:
        tools["msbuild"] = "MSBuild/Current/Bin/amd64/MSBuild.exe"
    for tool, relative in tools.items():
        if shutil.which(tool):
            continue
        paths = subprocess.check_output(
            [vswhere, "-products", "*", "-utf8", "-find", relative], encoding="utf-8-sig")
        for path in paths.splitlines():
            if Path(path).is_file():
                os.environ["PATH"] += os.pathsep + str(Path(path).parent)
                break


def contain_windows_build():
    import ctypes as ct
    from ctypes import wintypes as wt

    class Limits(ct.Structure):
        _fields_ = [
            ("process_time", ct.c_int64), ("job_time", ct.c_int64), ("flags", wt.DWORD),
            ("min_working_set", ct.c_size_t), ("max_working_set", ct.c_size_t),
            ("processes", wt.DWORD), ("affinity", ct.c_size_t),
            ("priority", wt.DWORD), ("scheduling", wt.DWORD),
            ("io_counters", ct.c_uint64 * 6), ("memory_limits", ct.c_size_t * 4),
        ]

    kernel = ct.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = wt.HANDLE
    kernel.GetCurrentProcess.restype = wt.HANDLE
    job = wt.HANDLE(kernel.CreateJobObjectW(None, None))
    if not job:
        raise ct.WinError(ct.get_last_error())
    job_object_extended_limit_information = 9
    limits = Limits()
    limits.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    current = wt.HANDLE(kernel.GetCurrentProcess())
    if not (kernel.SetInformationJobObject(job, job_object_extended_limit_information, ct.byref(limits),
                                          ct.sizeof(limits))
            and kernel.AssignProcessToJobObject(job, current)):
        error = ct.get_last_error()
        kernel.CloseHandle(job)
        raise ct.WinError(error)
    # Keep the non-inheritable handle until this CLI exits, including on Ctrl+C.


@contextmanager
def windows_build_environment(server):
    # Give this invocation a private PDB server, including MSBuild children.
    # Never stop the default server shared by IDEs and unrelated builds.
    endpoint = "openxray-" + uuid.uuid4().hex
    environment = dict(os.environ, MSBUILDDISABLENODEREUSE="1", _MSPDBSRV_ENDPOINT_=endpoint,
                       MSBUILD_TELEMETRY_OPTOUT="1", DOTNET_CLI_TELEMETRY_OPTOUT="1",
                       VSCMD_SKIP_SENDTELEMETRY="1", VCPKG_DISABLE_METRICS="1")
    try:
        yield environment
    finally:
        if server and server.is_file():
            # Incremental builds may not have started a server.
            result = subprocess.run([server, "-stop", "-endpoint", endpoint], env=environment,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            # MSVC v143 returns 1 for a successful stop and 0 for an absent server.
            if result.stdout.strip() and b"server not found" not in result.stdout.lower():
                print("PDB server cleanup:", result.stdout.decode(errors="replace"), file=sys.stderr)


def usable_source(name, source):
    if name == "xray_bcdec":
        return (source / "bcdec.h").is_file()
    if name == "xray_meshoptimizer":
        return (source / "CMakeLists.txt").is_file() and (source / "src/meshoptimizer.h").is_file()
    if name == "xray_nvrhi":
        return (source / "CMakeLists.txt").is_file() and (source / "include/nvrhi/nvrhi.h").is_file()
    if name == "xray_better_fsr3":
        return all((source / file).is_file() for file in (
            "CMakeLists.txt", "LICENSES/MIT.txt", "include/host/ffxm_fsr3upscaler.h",
            "src/backends/shared/blob_accessors/prebuilt_shaders/ffxm_fsr3upscaler_prepare_inputs_pass_permutations.h"))
    # The sparse FidelityFX checkout contains host-specific shader tools.
    sdk = source / "sdk"
    if not (sdk / "CMakeLists.txt").is_file():
        return False
    if name == "xray_fsr3_windows" or os.name == "nt":
        return all((sdk / "tools/binary_store" / tool).is_file()
                   for tool in ("FidelityFX_SC.exe", "glslangValidator.exe"))
    return bool(shutil.which("FidelityFX_SC")) or (sdk / "tools/ffx_shader_compiler/CMakeLists.txt").is_file()


def renderer_directory(name, abi):
    if abi in ("armv7", "x86"):
        if name == "xray_fsr3_android":
            return "fsr3-armv7"
        if name == "xray_nvrhi":
            return "nvrhi-armv7"
    return f"{name}-src"


def source_options(platform, source_roots, installed, android_abi="universal", config="ReleaseMasterGold", ninja=False):
    options = [f"-DFETCHCONTENT_FULLY_DISCONNECTED={'ON' if installed else 'OFF'}",
               "-U", "FETCHCONTENT_SOURCE_DIR_XRAY_*"]
    names = ("xray_bcdec", "xray_meshoptimizer", "xray_nvrhi")
    if platform == "windows" or (platform == "android" and android_abi not in ("x86", "x86_64")):
        names += (f"xray_fsr3_{platform}",)
    if platform == "android" and android_abi in ("arm64", "x86_64", "universal"):
        names += ("xray_better_fsr3",)
    local = None
    abi = None
    if installed:
        roots = {"windows": "windows-*/_deps", "linux": "linux*/_deps",
                 "android": "android-apk-dual/native*/_deps"}
        if not source_roots:
            if platform != "android":
                local = code_directory(platform, None, config, ninja) / "_deps"
            elif not os.getenv("XRAY_ANDROID_APK_BUILD_DIR") and not os.getenv("XRAY_ANDROID_ARM64_NATIVE_BUILD_DIR"):
                abi = android_arches(android_abi)[0]
                local = code_directory(platform, abi, config) / "_deps"
        source_roots = [*source_roots, *sorted(BUILD.glob(roots[platform]))]
    for name in names:
        if local and usable_source(name, local / renderer_directory(name, abi)):
            continue
        candidates = [root / f"{name}-src" for root in source_roots]
        alternate = renderer_directory(name, android_abi)
        if platform == "android" and alternate != f"{name}-src":
            candidates.extend(root / alternate for root in source_roots)
        source = next((path for path in candidates if usable_source(name, path)), None)
        if source:
            options.append(f"-DFETCHCONTENT_SOURCE_DIR_{name.upper()}={source.as_posix()}")
        elif installed:
            raise RuntimeError(f"Missing compatible {name}-src for this host. Supply its parent with --renderer-sources.")
    return options


def copy_asset(source, destination):
    # Avoid rewriting the entire overlay on incremental builds. Compare bytes
    # even when size and mtime match (e.g. after restoring a build cache).
    if not os.path.isfile(destination) or not filecmp.cmp(source, destination, shallow=False):
        return shutil.copy2(source, destination)
    return destination


def windows_platform_toolset(version):
    if re.fullmatch(r"14\.5\d\.\d+", version):
        return "v145"
    if re.fullmatch(r"14\.[34]\d\.\d+", version):
        return "v143"
    return None


def windows_toolchain():
    vswhere = (Path(os.environ["ProgramFiles(x86)"])
               / "Microsoft Visual Studio/Installer/vswhere.exe")
    if not vswhere.is_file():
        raise RuntimeError("Visual Studio Build Tools with MSVC v143 or v145 are required")
    instances = json.loads(subprocess.check_output(
        [vswhere, "-products", "*", "-requires", "Microsoft.Component.MSBuild",
         "-format", "json", "-utf8"], encoding="utf-8-sig"))
    generators = subprocess.check_output(["cmake", "--help"], text=True)
    for instance in instances:
        major = instance["installationVersion"].split(".")[0]
        generator = re.search(rf"Visual Studio {major} \d{{4}}", generators)
        if not generator:
            continue
        visual_studio = Path(instance["installationPath"])
        toolsets = visual_studio.glob("VC/Tools/MSVC/14.*/bin/Hostx64/x64/cl.exe")
        versions = [path.parents[3].name for path in toolsets if windows_platform_toolset(path.parents[3].name)]
        clang = Path(shutil.which("clang") or visual_studio / "VC/Tools/Llvm/x64/bin/clang.exe")
        if versions and clang.is_file():
            # Keep the existing v143 build directory usable when both toolsets are installed.
            selected = os.environ.get("VCToolsVersion")
            if selected not in versions:
                preferred = [v for v in versions if windows_platform_toolset(v) == "v143"]
                selected = max(preferred or versions, key=lambda v: tuple(map(int, v.split("."))))
            return visual_studio, selected, generator.group(), clang

    raise RuntimeError("Install MSVC v143 or v145 x64, clang and a CMake version supporting your Visual Studio")


def missing_legacy_packages():
    import xml.etree.ElementTree as ET

    packages = ROOT / "src/packages"
    manifests = subprocess.check_output(["git", "ls-files", "-z", "src/*packages.config"], cwd=ROOT)
    missing = set()
    for path in filter(None, manifests.decode("utf-8").split("\0")):
        for entry in ET.parse(ROOT / path).iter("package"):
            name = f"{entry.attrib['id']}.{entry.attrib['version']}"
            if not (packages / name / (name + ".nupkg")).is_file():
                missing.add(name)
    return sorted(missing)


def windows_legacy(arch, jobs, config, installed, code_only):
    msbuild = shutil.which("msbuild")
    if not msbuild:
        raise RuntimeError("Run the Windows solution build in a Developer Command Prompt with MSBuild on PATH")
    configuration = "Release Master Gold" if config == "ReleaseMasterGold" else config
    solution = ["engine.sln", "/nr:false", f"/p:Configuration={configuration}", f"/p:Platform={arch}"]
    server = shutil.which("mspdbsrv")
    with windows_build_environment(Path(server) if server else None) as environment:
        if not code_only:
            missing = missing_legacy_packages()
            if missing:
                if installed:
                    raise RuntimeError("Missing NuGet packages: " + ", ".join(missing))
                restore = (["nuget", "restore", "engine.sln", "-NonInteractive"] if shutil.which("nuget") else
                           [msbuild, *solution, "/t:Restore", "/p:RestorePackagesConfig=true"])
                subprocess.run(restore, cwd=ROOT / "src", env=environment, check=True)
                if missing_legacy_packages():
                    raise RuntimeError("Package restore incomplete. Install NuGet support for MSBuild or add nuget.exe to PATH")
        nodes = min(2, jobs)
        # ODE and the editor must be able to override the unity build default.
        environment.setdefault("EnableUnitySupport", "true")
        environment["_LINK_"] = (environment.get("_LINK_", "") + " /PDBALTPATH:%_PDB%").strip()
        if config in ("Release", "ReleaseMasterGold"):
            # MSVC 14.40 hits C1001 on incremental LTCG with path mapping.
            environment["_LINK_"] += " /LTCG"
            # MSVC requires deterministic mode for /pathmap. xrCore intentionally records __DATE__.
            environment["_CL_"] = (environment.get("_CL_", "") +
                                   f' /experimental:deterministic /wd5048 "/pathmap:{ROOT}=." "/pathmap:{ROOT.as_posix()}=."').strip()
        subprocess.run([msbuild, *solution, f"/m:{nodes}", f"/p:CL_MPCount={jobs // nodes}"],
                       cwd=ROOT / "src", env=environment, check=True)
        if not code_only:
            subprocess.run([sys.executable, ROOT / ".github/scripts/nightly.py", "--windows-legacy", configuration, arch],
                           cwd=ROOT, env=environment, check=True)


def windows_release(jobs, enable_tests, installed, dependency_root, options, config, ninja):
    if ninja:
        compiler = shutil.which("cl")
        probe = shutil.which("clang")
        if not compiler or not probe or not shutil.which("ninja"):
            raise RuntimeError("Ninja requires an x64 MSVC environment with cl, clang and ninja on PATH")
        clang = Path(probe)
        server = Path(compiler).with_name("mspdbsrv.exe")
        toolset = windows_platform_toolset(os.environ.get("VCToolsVersion", ""))
        generator_args = ["-G", "Ninja", f"-DCMAKE_BUILD_TYPE={config}",
                          "-DCMAKE_C_COMPILER=cl", "-DCMAKE_CXX_COMPILER=cl"]
    else:
        visual_studio, version, generator, clang = windows_toolchain()
        server = visual_studio / f"VC/Tools/MSVC/{version}/bin/Hostx64/x64/mspdbsrv.exe"
        toolset = windows_platform_toolset(version)
        generator_args = ["-G", generator, "-A", "x64", "-T", f"{toolset},version={version}",
                          f"-DCMAKE_GENERATOR_INSTANCE={visual_studio.as_posix()}"]
    work = windows_work(config, ninja)
    with windows_build_environment(server) as environment:
        environment["VCPKG_MAX_CONCURRENCY"] = str(jobs)
        if toolset:
            environment["XRAY_MSVC_TOOLSET"] = toolset
        if not ninja:
            environment["VCPKG_DEFAULT_VISUAL_STUDIO_PATH"] = str(visual_studio)
        packages = configure_windows(environment, work, generator_args, clang,
                                     dependency_root, installed, enable_tests, options)
        build_code("windows", jobs, environment, config=config, ninja=ninja)
    output = BUILD / "windows" if config == "ReleaseMasterGold" else ROOT / "bin" / "AMD64" / config
    license_file = packages / "share/openal-soft/copyright"
    if license_file.is_file():
        copy_asset(license_file, output / "OpenAL-Soft.txt")
    shutil.copytree(ROOT / "res/gamedata", output / "gamedata", dirs_exist_ok=True, copy_function=copy_asset)
    print(output / "xr_3da.exe", flush=True)


def windows_work(config, ninja):
    return BUILD / (f"windows-ninja-{config}" if ninja else "windows-cmake")


def configure_windows(environment, work, generator_args, clang,
                      dependency_root, installed, enable_tests, options):
    triplet = "x64-openxray-windows"
    triplets = ROOT / "cmake/triplets"
    dependencies = dependency_root or BUILD / "windows-dependencies"
    if installed:
        vcpkg_root = os.environ.get("VCPKG_ROOT") or BUILD / "vcpkg"
        if not vcpkg_root or not (Path(vcpkg_root) / "scripts/buildsystems/vcpkg.cmake").is_file():
            raise RuntimeError("Set VCPKG_ROOT to an existing vcpkg checkout")
        if not (dependencies / "vcpkg/status").is_file():
            raise RuntimeError(f"Missing Windows vcpkg packages in {dependencies}. Supply --windows-deps-root.")
        vcpkg_root = Path(vcpkg_root).resolve()
    else:
        vcpkg = Path(subprocess.check_output(
            [sys.executable, ROOT / "android/native-dependencies.py", "--vcpkg-executable"],
            cwd=ROOT, text=True).strip())
        vcpkg_root = vcpkg.parent
        overlays = []
        if environment.get("XRAY_MSVC_TOOLSET") == "v145":
            overlays.append(f"--overlay-ports={ROOT / 'cmake/ports/windows-v145'}")
        subprocess.run([vcpkg, "install", "--classic", f"--triplet={triplet}",
                        f"--overlay-triplets={triplets}", *overlays, f"--x-install-root={dependencies}",
                        "sdl2[vulkan]", "openal-soft", "libogg", "libvorbis", "libtheora",
                        "lzo", "libjpeg-turbo", "vulkan-loader", "directxtex"],
                       cwd=ROOT, env=environment, check=True)

    output = BUILD / "windows"
    subprocess.run(["cmake", "-S", ROOT, "-B", work, *generator_args,
                    f"-DCMAKE_TOOLCHAIN_FILE={(vcpkg_root / 'scripts/buildsystems/vcpkg.cmake').as_posix()}",
                    f"-DVCPKG_INSTALLED_DIR={dependencies.as_posix()}",
                    f"-DVCPKG_TARGET_TRIPLET={triplet}",
                    f"-DLUAJIT_ARCH_PROBE_COMPILER={clang.as_posix()}",
                    f"-DXRAY_RUNTIME_OUTPUT_DIRECTORY={output.as_posix()}",
                    f"-DXRAY_BUILD_VULKAN_TESTS={'ON' if enable_tests else 'OFF'}",
                    "-DCMAKE_UNITY_BUILD=ON", *options],
                   cwd=ROOT, env=environment, check=True)
    return dependencies / triplet


def android_arches(arch):
    return ("arm64", "armv7") if arch == "universal" else (arch,)


def offline_android(environment, arch):
    environment["XRAY_ANDROID_GRADLE_OFFLINE"] = "ON"
    host = "windows" if os.name == "nt" else sys.platform
    names = {"arm64": ("arm64", "arm64-v8a"), "armv7": ("arm", "armeabi-v7a"),
             "x86": ("x86", "x86"), "x86_64": ("x64", "x86_64")}
    version = re.search(r"^version=(\S+)$", (ROOT / "android/build-slang.sh").read_text(), re.M)[1]
    for abi in android_arches(arch):
        cpu, target = names[abi]
        prefix = "ANDROID_DEPS_PREFIX_" + abi.upper()
        default = BUILD / "android-dependencies" / host / f"openxray-{cpu}-android"
        environment.setdefault(prefix, default.as_posix())
        if not Path(environment[prefix]).is_dir():
            raise RuntimeError(f"Missing native dependencies for {abi}. Set {prefix} or build once online.")
        key = "XRAY_SLANG_ROOT_" + abi.upper()
        if abi == "arm64" and environment.get("XRAY_SLANG_ROOT"):
            environment.setdefault(key, environment["XRAY_SLANG_ROOT"])
        default = BUILD / "slang/install" / version / "android24" / target
        environment.setdefault(key, default.as_posix())
        if not (Path(environment[key]) / "lib/libslang-compiler.so").is_file():
            raise RuntimeError(f"Missing Slang for {abi}. Set {key} or build once online.")
    if environment.get("XRAY_ANDROID_PACKAGER") == "sdk":
        return
    if not environment.get("GRADLE_BIN"):
        wrapper = (ROOT / "android/apk/gradle-wrapper.properties").read_text()
        dist = re.search(r"/(gradle-[\d.]+-bin)\.zip", wrapper)[1]
        home = Path(environment.get("GRADLE_USER_HOME") or Path.home() / ".gradle")
        cached = sorted((home / "wrapper/dists" / dist).glob(f"*/{dist[:-4]}/bin/gradle"))
        if not cached:
            raise RuntimeError(f"Missing {dist}. Set GRADLE_BIN or build once online.")
        environment["GRADLE_BIN"] = cached[0].as_posix()
    if not Path(environment["GRADLE_BIN"]).is_file():
        raise RuntimeError("Set GRADLE_BIN to an installed Gradle executable")


def windows_git_bash():
    git = shutil.which("git")
    if git:
        base = Path(git).resolve().parent.parent
        for root in (base, base.parent):
            bash = root / "bin/bash.exe"
            if bash.is_file():
                return bash
    raise RuntimeError("Git for Windows with Git Bash is required to build the APK on Windows")


def android_release(jobs, installed, options, arch, config="ReleaseMasterGold", packager="gradle"):
    if sys.version_info < (3, 12):
        raise RuntimeError("The Android build requires Python 3.12 or newer")
    shell = windows_git_bash() if os.name == "nt" else "sh"
    environment = dict(os.environ, XRAY_ANDROID_ARM64_ONLY="ON" if arch == "arm64" else "OFF",
                       XRAY_ANDROID_ARMV7_ONLY="ON" if arch == "armv7" else "OFF",
                       XRAY_ANDROID_NATIVE_CONFIG=config, XRAY_ANDROID_PACKAGER=packager,
                       XRAY_ANDROID_ABI_FILTER=arch if arch in ("x86", "x86_64") else "",
                       XRAY_ANDROID_GRADLE_VARIANT="debug" if config in ("Debug", "Mixed") else "release",
                       XRAY_DEPENDENCIES_INSTALLED_ONLY="ON" if installed else "OFF")
    if installed:
        offline_android(environment, arch)
    environment["XRAY_PYTHON"] = Path(sys.executable).as_posix()
    if os.name == "nt" and not shutil.which("ninja"):
        sdk = Path(environment.get("ANDROID_SDK_ROOT") or environment.get("ANDROID_HOME")
                   or Path.home() / "AppData/Local/Android/Sdk")
        candidates = sorted((sdk / "cmake").glob("*/bin/ninja.exe"), reverse=True)
        if candidates:
            environment["PATH"] = str(candidates[0].parent) + os.pathsep + environment["PATH"]
    missing = [tool for tool in ("git", "cmake", "ninja") if not shutil.which(tool, path=environment["PATH"])]
    if missing:
        raise RuntimeError("Missing Android build tools on PATH: " + ", ".join(missing))
    for key in ("CMAKE_BUILD_PARALLEL_LEVEL", "VCPKG_MAX_CONCURRENCY", "XRAY_SLANG_BUILD_JOBS"):
        environment.setdefault(key, str(jobs))
    subprocess.run([shell, "android/build-apk-dual.sh", *options], cwd=ROOT, env=environment, check=True)


def code_directory(target, arch, config, ninja=False):
    if target == "windows":
        return windows_work(config, ninja)
    work = BUILD / "linux"
    if target == "android":
        work = BUILD / "android-apk-dual" / ("native" if arch == "armv7" else f"native-{arch}")
    if config != "ReleaseMasterGold":
        work = work.with_name(f"{work.name}-{config}")
    return work


def build_code(target, jobs, environment=None, arch=None, config="ReleaseMasterGold", ninja=False):
    work = code_directory(target, arch, config, ninja)
    if not (work / "CMakeCache.txt").is_file():
        raise RuntimeError(f"Run a full {target} build first to configure {work}")
    command = ["cmake", "--build", work, "--config", config,
               "--target", "xr_3da", "--parallel", str(jobs)]
    if target == "windows":
        # Share the compiler budget across projects, including non-unity Vulkan sources.
        if not ninja:
            command.extend(["--", "/nodeReuse:false", "/p:UseMultiToolTask=true", "/p:EnforceProcessCountAcrossBuilds=true",
                            f"/p:MultiProcMaxCount={jobs}"])
        if environment is None:
            cache = (work / "CMakeCache.txt").read_text(encoding="utf-8")
            linker = re.search(r"^CMAKE_LINKER:FILEPATH=(.+)$", cache, re.M)
            server = Path(linker[1]).with_name("mspdbsrv.exe") if linker else None
            with windows_build_environment(server) as environment:
                subprocess.run(command, cwd=ROOT, env=environment, check=True)
            return
    subprocess.run(command, cwd=ROOT, env=environment, check=True)


def finish_interrupted_checkout(module):
    # A parallel clone can stop after HEAD is set but before Git creates the index.
    if not (module / ".git").is_file() or module.is_symlink() or any(p.name != ".git" for p in module.iterdir()):
        return
    index = subprocess.check_output(["git", "rev-parse", "--git-path", "index"], cwd=module, text=True).strip()
    if not (module / index).exists():
        subprocess.run(["git", "checkout", "--detach", "HEAD"], cwd=module, check=True)


def checkout_new_module(update, line, sparse):
    revision, name = line[1:].split()[:2]
    path = ROOT / name
    if (name not in sparse or not (ROOT / ".git").is_dir() or path.is_symlink()
            or (ROOT / ".git/modules" / name).exists()
            or (path.exists() and (not path.is_dir() or any(path.iterdir())))):
        subprocess.run([*update, "--", name], cwd=ROOT, check=True)
        return

    # Fetch the gitlink explicitly. A lazy lookup of a missing commit can pull the entire history.
    url = subprocess.check_output(["git", "config", "--get", f"submodule.{name}.url"], cwd=ROOT, text=True).strip()
    if not re.fullmatch(r"https://github\.com/[\w.-]+/[\w.-]+|file://.+", url):
        subprocess.run([*update, "--", name], cwd=ROOT, check=True)
        return
    env = dict(os.environ, GIT_PROTOCOL_FROM_USER="0")
    git = ["git", "-c", "maintenance.auto=false"]
    shallow = ["--depth=1", "--no-tags", "--filter=blob:none"]
    subprocess.run([*git, "clone", "--no-checkout", *shallow, "--", url, name], cwd=ROOT, env=env, check=True)
    subprocess.run([*git, "submodule", "absorbgitdirs", "--", name], cwd=ROOT, check=True)
    if subprocess.check_output([*git, "rev-parse", "HEAD"], cwd=path, text=True).strip() != revision:
        subprocess.run([*git, "fetch", *shallow, "origin", revision], cwd=path, env=env, check=True)
    subprocess.run([*git, "sparse-checkout", "set", *sparse[name]], cwd=path, check=True)
    subprocess.run([*git, "checkout", "--detach", revision], cwd=path, check=True)


def prepare_submodules(targets, installed, jobs, legacy_only=False):
    if not (ROOT / ".git").exists():
        return
    paths = ["--", ":(exclude)Externals/xrLuaFix"]
    if "windows" not in targets:
        paths.append(":(exclude)Externals/AGS_SDK")
    if legacy_only:
        paths.append(":(exclude)Externals/Vulkan-Headers")
    # Only xrLuaFix needs nested repositories. luabind's Jenkins plugin is for its own tests.
    filters = None
    for group in (paths, ["--recursive", "--", "Externals/xrLuaFix"]):
        status = subprocess.check_output(["git", "submodule", "status", *group], cwd=ROOT, text=True)
        for line in status.splitlines():
            if line.startswith(" "):
                finish_interrupted_checkout(ROOT / line.split()[1])
        if not any(line.startswith(("-", "+", "U")) for line in status.splitlines()):
            continue
        if installed:
            raise RuntimeError("Git submodules are missing or at different revisions. Run once online.")
        if filters is None:
            help_text = subprocess.run(["git", "submodule", "-h"], cwd=ROOT, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT).stdout
            filters = ["--filter=blob:none"] if b"--filter" in help_text else []
        update = ["git", "-c", "maintenance.auto=false", "submodule", "update", "--init", *filters, "--depth", "1"]
        parallel = min(6, jobs)
        modules = [line for line in status.splitlines() if not line.startswith(" ")]
        if filters and group == paths and all(line.startswith("-") for line in modules):
            from concurrent.futures import ThreadPoolExecutor

            sparse = {
                "Externals/gli": ["--cone", "gli", "external"],
                "Externals/imgui": ["--cone", "backends", "misc/debuggers"],
                "Externals/AGS_SDK": ["--no-cone", "/*", "!/*/", "/ags_lib/inc/*", "/ags_lib/lib/amd_ags_x??.dll",
                                      "/ags_lib/lib/amd_ags_x??.lib", "/ags_lib/lib/amd_ags_*_2019_MD*.lib"],
            }
            subprocess.run(["git", "submodule", "init", *group], cwd=ROOT, check=True)
            with ThreadPoolExecutor(max_workers=parallel) as pool:
                list(pool.map(lambda line: checkout_new_module(update, line, sparse), modules))
        else:
            subprocess.run([*update, "--jobs", str(parallel), *group], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("targets", nargs="+", choices=("windows", "linux", "android"))
    parser.add_argument("--config", choices=("Debug", "Mixed", "Release", "ReleaseMasterGold"),
                        default="ReleaseMasterGold", help="native engine build configuration")
    parser.add_argument("--android-abi", choices=("universal", "arm64", "armv7", "x86", "x86_64"), default="universal",
                        help="package both ARM architectures by default")
    parser.add_argument("--android-packager", choices=("gradle", "sdk"), default="gradle",
                        help="package the launcher with Gradle or directly with Android SDK Build Tools")
    parser.add_argument("--code-only", action="store_true",
                        help="build only the code in a prepared tree without packaging")
    parser.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--windows-legacy", choices=("x86", "x64"),
                        help="build engine.sln and package the legacy xrEngine executable")
    parser.add_argument("--windows-tests", action="store_true", help="configure the Windows Vulkan test targets")
    parser.add_argument("--windows-generator", choices=("msbuild", "ninja"), default="msbuild")
    deps = parser.add_mutually_exclusive_group()
    deps.add_argument("--offline", action="store_const", const="installed", dest="dependencies",
                      help="reuse local dependencies without downloads")
    deps.add_argument("--dependencies", choices=("installed", "download"), default="download",
                        help="use prepared dependencies only, or download missing dependencies")
    parser.add_argument("--windows-deps-root", type=lambda value: Path(value).resolve(),
                        help="Windows vcpkg install root containing the triplet subdirectory")
    parser.add_argument("--renderer-sources", action="append", default=[], type=lambda value: Path(value).resolve(),
                        help="directory containing prepared FetchContent source trees, repeat for additional directories")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if "windows" in args.targets and os.name != "nt":
        parser.error("the Windows release requires a Windows host")
    if "linux" in args.targets and sys.platform != "linux":
        parser.error("the Linux release requires a Linux host")
    installed = args.dependencies == "installed"
    targets = list(dict.fromkeys(args.targets))
    if args.windows_legacy and ("windows" not in targets or args.windows_tests or
                                args.windows_deps_root or args.windows_generator != "msbuild"):
        parser.error("--windows-legacy requires the Windows target and its own MSBuild/NuGet dependencies")
    legacy_only = args.windows_legacy and targets == ["windows"]
    if os.name == "nt":
        find_windows_build_tools(legacy=bool(args.windows_legacy), cmake=not legacy_only)
    required = [] if legacy_only else ["cmake"]
    if not args.code_only:
        required.append("git")
    if not args.code_only and os.name != "nt" and ("linux" in targets or "android" in targets):
        required.append("ninja")
    missing = [tool for tool in required if not shutil.which(tool)]
    if missing:
        parser.error("Missing tools on PATH: " + ", ".join(missing) + ". See doc/build-release.md")
    if not args.code_only and not (ROOT / ".git").exists() and not (ROOT / "Externals/LuaJIT/src/lj_arch.h").exists():
        parser.error("Source ZIPs omit submodules. Clone with Git as described in doc/build-release.md")
    if installed:
        os.environ["GIT_ALLOW_PROTOCOL"] = "file"
        os.environ["GIT_NO_LAZY_FETCH"] = "1"
    if args.code_only:
        if args.renderer_sources or args.windows_deps_root or args.windows_tests:
            parser.error("--code-only uses the existing CMake configuration")
        for target in targets:
            if target == "windows" and args.windows_legacy:
                windows_legacy(args.windows_legacy, args.jobs, args.config, installed, True)
                continue
            for arch in android_arches(args.android_abi) if target == "android" else (None,):
                build_code(target, args.jobs, arch=arch, config=args.config, ninja=args.windows_generator == "ninja")
        return
    options = {target: source_options(target, args.renderer_sources, installed, args.android_abi, args.config,
                                      args.windows_generator == "ninja")
               for target in targets if target != "windows" or not args.windows_legacy}
    prepare_submodules(targets, installed, args.jobs, legacy_only=legacy_only)
    for target in targets:
        if target == "windows" and args.windows_legacy:
            windows_legacy(args.windows_legacy, args.jobs, args.config, installed, False)
        elif target == "windows":
            windows_release(args.jobs, args.windows_tests, installed, args.windows_deps_root, options[target], args.config,
                            args.windows_generator == "ninja")
        elif target == "linux":
            subprocess.run(["cmake", "-S", ROOT, "-B", code_directory(target, None, args.config), "-G", "Ninja",
                            f"-DCMAKE_BUILD_TYPE={args.config}", "-DCMAKE_UNITY_BUILD=ON",
                            "-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON", "-DCMAKE_INSTALL_RPATH=$ORIGIN",
                            f"-DXRAY_LTO_JOBS={args.jobs}",
                            "-DXRAY_ENABLE_LTO=" + ("ON" if args.config in ("Release", "ReleaseMasterGold") else "OFF"),
                            *options[target]], cwd=ROOT, check=True)
            build_code(target, args.jobs, config=args.config)
        else:
            android_release(args.jobs, installed, options[target], args.android_abi, args.config, args.android_packager)


if __name__ == "__main__":
    if os.name == "nt":
        try:
            contain_windows_build()
        except OSError as error:
            print(f"Cannot isolate build processes: {error}", file=sys.stderr)
    try:
        main()
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        sys.exit(f"Release build failed: {error}")
