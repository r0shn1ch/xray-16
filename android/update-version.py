#!/usr/bin/env python3
"""Keep the Android version file in sync with commits after the port baseline."""
import argparse
import os
import pathlib
import subprocess

ROOT = pathlib.Path(__file__).resolve().parent.parent
VERSION_FILE = ROOT / "android/PORT_VERSION"


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()


def expected(pending=False):
    # A merge may take the version from its second parent. Count from the
    # commit that introduced it on this branch, using the same history walk.
    baseline = git("log", "--first-parent", "-1", "--format=%H", "--", "android/PORT_VERSION")
    if not baseline:
        raise RuntimeError("Android version file is absent from this branch")
    lines = git("show", f"{baseline}:android/PORT_VERSION").splitlines()
    major, minor, patch = map(int, lines[0].split("."))
    code = int(lines[1]) if len(lines) > 1 else 40
    subjects = git("log", "--first-parent", "--format=%s", f"{baseline}..HEAD").splitlines()
    commits = sum(not subject.startswith("chore(android): bump version") for subject in subjects) + int(pending)
    return f"{major}.{minor}.{patch + commits}\n{code + commits}\n"


def build_version():
    content = VERSION_FILE.read_text(encoding="utf-8")
    # Preserve explicit local versions and support prepared source trees.
    if (ROOT / ".git").exists() and content.strip() == git("show", "HEAD:android/PORT_VERSION"):
        content = expected()
    name, code = content.splitlines()
    code = int(os.environ.get("XRAY_ANDROID_VERSION_CODE", code))
    if code <= 0:
        raise ValueError("Android version code must be positive")
    return f"{name}\n{code}\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pending", action="store_true", help="include the commit being prepared")
    mode.add_argument("--output", type=pathlib.Path, help="write or check a version snapshot for packaging")
    args = parser.parse_args()
    destination = args.output or VERSION_FILE
    content = build_version() if args.output else expected(args.pending)
    if args.check:
        if destination.read_text(encoding="utf-8") != content:
            parser.error(f"Android version is stale; expected {' / '.join(content.splitlines())}")
    else:
        destination.write_text(content, encoding="utf-8", newline="\n")
    print(content.splitlines()[0])


if __name__ == "__main__":
    main()
