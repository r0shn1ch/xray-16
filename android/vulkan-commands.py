#!/usr/bin/env python3
"""Group Vulkan commands by the core version or extension that provides them."""

from pathlib import Path
import sys
import xml.etree.ElementTree as ET


def command_groups(registry):
    for feature in registry.findall("feature"):
        if "vulkan" in feature.get("api", "").split(","):
            yield "api_version >= VK_API_VERSION_" + feature.get("number").replace(".", "_"), feature
    for extension in registry.findall("extensions/extension"):
        if "vulkan" in extension.get("supported", "").split(","):
            yield f'extensions.count("{extension.get("name")}")', extension


def generate(registry):
    for condition, group in command_groups(registry):
        commands = {command.get("name") for required in group.findall("require")
                    if "vulkan" in required.get("api", "vulkan").split(",")
                    for command in required.findall("command")}
        if commands:
            names = ", ".join(f'"{name}"' for name in sorted(commands))
            yield f"if ({condition}) commands.insert({{{names}}});\n"


if __name__ == "__main__":
    xml, output = map(Path, sys.argv[1:])
    output.write_text("".join(generate(ET.parse(xml))), encoding="utf-8")
