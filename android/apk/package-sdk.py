#!/usr/bin/env python3
"""Package the staged OpenXRay launcher with the Android SDK build tools."""

import argparse
import os
from pathlib import Path
import re
import subprocess
import xml.etree.ElementTree as ET
from zipfile import ZIP_DEFLATED, ZipFile


def setting(config, name):
    match = re.search(rf"(?m)^[ \t]*{name}\s*(?:=\s*)?['\"]?([\w.]+)['\"]?[ \t]*$", config)
    if not match:
        raise ValueError(f"Missing static {name} in app/build.gradle")
    return match[1]


def package(project, output, variant, sdk, tools, java):
    main = project / "app/src/main"
    config = (project / "app/build.gradle").read_text(encoding="utf-8")
    namespace = setting(config, "namespace")
    application = setting(config, "applicationId")
    api = setting(config, "compileSdk")
    minimum = setting(config, "minSdk")
    target = setting(config, "targetSdk")
    version, code = (project / "android-version.txt").read_text(encoding="utf-8").splitlines()
    if not re.fullmatch(r"\d+\.\d+\.\d+", version) or not code.isdecimal():
        raise ValueError("Invalid launcher version")
    android = sdk / f"platforms/android-{api}.0/android.jar"
    if not android.is_file():
        android = sdk / f"platforms/android-{api}/android.jar"
    suffix = ".exe" if os.name == "nt" else ""
    aapt = tools / f"aapt2{suffix}"
    javac = java / f"bin/javac{suffix}"
    vm = java / f"bin/java{suffix}"
    d8 = tools / "lib/d8.jar"
    lambdas = tools / "core-lambda-stubs.jar"
    for tool in (android, aapt, javac, vm, d8, lambdas):
        if not tool.is_file():
            raise FileNotFoundError(f"Missing SDK packaging tool: {tool}")

    work = project / "sdk-package"
    generated = work / "java"
    classes = work / "classes"
    dex = work / "dex"
    for directory in (generated, classes, dex):
        directory.mkdir(parents=True, exist_ok=True)
    resources = work / "res.zip"
    manifest = work / "AndroidManifest.xml"
    tree = ET.parse(main / manifest.name)
    tree.getroot().set("package", application)
    ns = "http://schemas.android.com/apk/res/android"
    ET.register_namespace("android", ns)
    tree.find("application").attrib.setdefault(f"{{{ns}}}extractNativeLibs", "false")
    tree.write(manifest, encoding="utf-8", xml_declaration=True)

    debug = variant == "debug"
    subprocess.run([aapt, "compile", "--dir", main / "res", "-o", resources], check=True)
    subprocess.run([aapt, "link", "-I", android, "--manifest", manifest, "--java", generated,
                    "--custom-package", namespace, "--min-sdk-version", minimum, "--target-sdk-version", target,
                    "--version-code", code, "--version-name", version, *(["--debug-mode"] if debug else []),
                    "-o", output, resources], check=True)

    export = os.environ.get("ORG_GRADLE_PROJECT_xrayExportShadersXr", "").lower() == "true"
    build_config = generated.joinpath(*namespace.split("."), "BuildConfig.java")
    build_config.write_text(f"""package {namespace};
public final class BuildConfig {{
    public static final int VERSION_CODE = {code};
    public static final String VERSION_NAME = "{version}";
    public static final boolean EXPORT_SHADERS_XR = {str(export).lower()};
}}
""", encoding="utf-8")
    sources = sorted(p.relative_to(project) for root in (main / "java", generated) for p in root.rglob("*.java"))
    boot = os.pathsep.join(map(str, (android, lambdas)))
    subprocess.run([javac, "-encoding", "UTF-8", "-source", "8", "-target", "8",
                    "-bootclasspath", boot, "-g" if debug else "-g:lines,source",
                    "-d", classes, *sources], cwd=project, check=True)
    jar = work / "classes.jar"
    with ZipFile(jar, "w") as archive:
        for path in sorted(classes.rglob("*.class")):
            archive.write(path, path.relative_to(classes).as_posix())
    jobs = os.environ.get("CMAKE_BUILD_PARALLEL_LEVEL", "4")
    subprocess.run([vm, f"-XX:ActiveProcessorCount={jobs}", "-cp", d8, "com.android.tools.r8.D8", "--" + variant, "--lib", android,
                    "--min-api", minimum, "--output", dex, jar], check=True)
    with ZipFile(output, "a") as apk:
        for path in sorted((main / "assets").rglob("*")):
            name = path.relative_to(main)
            if path.is_file() and not any(part.startswith(".") for part in name.parts):
                apk.write(path, name.as_posix(), compress_type=ZIP_DEFLATED)
        for path in sorted(dex.glob("classes*.dex")):
            apk.write(path, path.name)
        for path in sorted((main / "jniLibs").glob("*/*.so")):
            apk.write(path, f"lib/{path.parent.name}/{path.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variant", choices=("debug", "release"), required=True)
    parser.add_argument("--sdk", type=Path, required=True)
    parser.add_argument("--tools", type=Path, required=True)
    parser.add_argument("--java", type=Path, required=True)
    args = parser.parse_args()
    package(args.project.resolve(), args.output.resolve(), args.variant,
            args.sdk.resolve(), args.tools.resolve(), args.java.resolve())
