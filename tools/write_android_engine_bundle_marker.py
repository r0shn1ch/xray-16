#!/usr/bin/env python3
"""Fingerprint the exact engine gamedata copied into an Android APK."""

import argparse
import hashlib
from pathlib import Path, PurePosixPath


def fingerprint(root: Path) -> str:
    digest = hashlib.sha256()
    marker = root / "openxray-bundle.sha256"
    # Use the APK's case-sensitive path order on every host. Gradle ignores dotfiles.
    entries = (PurePosixPath(path.relative_to(root).as_posix())
               for path in root.rglob("*") if path.is_file() and path != marker)
    for entry in sorted(entries):
        if any(part.startswith(".") for part in entry.parts):
            continue
        relative = entry.as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(4, "big"))
        digest.update(relative)
        content = root.joinpath(*entry.parts).read_bytes()
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = args.root
    if not root.is_dir():
        parser.error(f"missing asset directory: {root}")
    marker = root / "openxray-bundle.sha256"
    marker.write_text(fingerprint(root), encoding="ascii")
    print(f"Android engine gamedata fingerprint: {marker.read_text(encoding='ascii')}")


if __name__ == "__main__":
    main()
