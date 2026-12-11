#!/usr/bin/env python3
"""Record and verify the external inputs of an Android native link."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re


def host_path(value):
    value = str(value).replace(chr(92), "/")
    if os.name == "nt" and re.match(r"^/mnt/[A-Za-z]/", value):
        value = value[5] + ":/" + value[7:]
    elif os.name != "nt" and re.match(r"^[A-Za-z]:/", value):
        value = "/mnt/" + value[0].lower() + value[2:]
    return Path(value)


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dependency_file(library):
    return library.with_name(library.name + ".link.d")


def receipt_file(library):
    return library.with_name(library.name + ".link.json")


def record(library):
    deps = dependency_file(library)
    rule = deps.read_text(encoding="utf-8").replace(chr(92) + "\n", " ").splitlines()[0]
    target = re.search(r":(?=\s|$)", rule)
    if not target:
        raise ValueError(f"Invalid linker dependency file: {deps}")
    tokens = re.findall(r"(?:\\ |[^\s])+", rule[target.end():])
    inputs = {host_path(token.replace(chr(92) + " ", " ")) for token in tokens}
    # Absolute archives and shared objects are prebuilt linker dependencies.
    # Ninja owns the objects and archives it builds by relative target name.
    artifacts = {str(path): file_sha256(path) for path in sorted(inputs)
                 if path.is_absolute() and re.search(r"\.(?:a|so(?:\.\d+)*)$", path.name)}
    receipt_file(library).write_text(json.dumps({
        "library": file_sha256(library), "dependency_file": file_sha256(deps),
        "inputs": artifacts,
    }, indent=2) + "\n", encoding="utf-8")


def linked_inputs(library):
    try:
        receipt = json.loads(receipt_file(library).read_text(encoding="utf-8"))
        if receipt["library"] != file_sha256(library) or receipt["dependency_file"] != file_sha256(dependency_file(library)):
            raise ValueError(f"{library} and its link record differ; rebuild the native library")
        inputs = {host_path(path).resolve(): digest for path, digest in receipt["inputs"].items()}
        for path, digest in inputs.items():
            if file_sha256(path) != digest:
                raise ValueError(f"Link input {path} changed after building {library}; relink the native library")
        return inputs
    except FileNotFoundError as error:
        raise ValueError(f"Missing link record or dependency for {library}: {error.filename}; rebuild the native library") from error


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    args = parser.parse_args()
    try:
        record(args.library)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Could not record Android link: {error}\n")
