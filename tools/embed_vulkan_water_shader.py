#!/usr/bin/env python3
"""Compile the Vulkan water surface shader into a checked C++ header."""

import argparse
from pathlib import Path
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src/Layers/xrRenderVK/smoke/water.frag"
HEADER = ROOT / "src/Layers/xrRenderVK/WaterShaders.h"


def generate(glslc):
    lines = ["#pragma once", "", "#include <cstdint>", "",
             "namespace xray::render::vulkan::water_shaders", "{"]
    with tempfile.TemporaryDirectory() as directory:
        variants = (("Fragment", SOURCE, []), ("EnvironmentFragment", SOURCE, ["-DWATER_ENVIRONMENT"]),
                    ("ReflectionVertex", SOURCE.with_name("water_reflection.vert"), []),
                    ("ReflectionSkinVertex", SOURCE.with_name("water_reflection.vert"), ["-DREFLECTION_SKINNED"]),
                    ("ReflectionFragment", SOURCE.with_name("water_reflection.frag"), []))
        for name, source, defines in variants:
            output = Path(directory) / f"{name}.spv"
            subprocess.run([glslc, "--target-env=vulkan1.0", "-O", *defines, "-o", str(output), str(source)],
                           check=True)
            data = output.read_bytes()
            if len(data) < 20 or len(data) % 4 or data[:4] != b"\x03\x02\x23\x07":
                raise ValueError(f"invalid {name} SPIR-V")
            words = struct.unpack(f"<{len(data) // 4}I", data)
            lines.append(f"inline constexpr uint32_t {name}[] = {{")
            for start in range(0, len(words), 8):
                lines.append("    " + ", ".join(f"0x{word:08x}u" for word in words[start:start + 8]) + ",")
            lines.append("};")
    return "\n".join(lines + ["}", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--glslc", default="glslc")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = generate(args.glslc)
    if args.check:
        if HEADER.read_text() != result:
            parser.error("WaterShaders.h is stale")
    else:
        HEADER.write_text(result)
