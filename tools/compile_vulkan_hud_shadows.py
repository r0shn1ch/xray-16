#!/usr/bin/env python3
"""Build the rigid and skinned first-person shadow receivers."""
from compile_vulkan_visibility_shaders import main

if __name__ == "__main__":
    main((
        ("hud_shadow.vert", "hud_shadow.vs.spv", ()),
        ("hud_shadow.vert", "hud_shadow_skin.vs.spv", ("SKINNED=1",)),
        ("hud_shadow.frag", "hud_shadow.ps.spv", ()),
    ), __doc__)
