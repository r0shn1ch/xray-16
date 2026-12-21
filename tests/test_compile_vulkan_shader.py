import importlib.util
import contextlib
import io
import json
import struct
import subprocess
import sys
from pathlib import Path
import tempfile
import unittest
from unittest import mock


SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "compile_vulkan_shader.py"
spec = importlib.util.spec_from_file_location("compile_vulkan_shader", SCRIPT)
compiler = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compiler)
_subprocess_run = subprocess.run


class CompileVulkanShaderTest(unittest.TestCase):
    def test_level_bindless_interfaces(self):
        root = SCRIPT.parents[1] / "res/gamedata/shaders/vk"
        for stage in ("vertex", "fragment"):
            manifest = root / f"level-bindless-{stage}-variants.json"
            variants = json.loads(manifest.read_text())["variants"]
            self.assertEqual(len(variants), 2 if stage == "vertex" else 40)
            self.assertEqual(len({v["output"] for v in variants}), len(variants))
            if stage == "fragment":
                self.assertEqual(sum("VK_FORWARD_OPAQUE=1" in v["define"] for v in variants), 16)
                self.assertEqual(sum("VK_FORWARD_DEPTH=1" in v["define"] for v in variants), 8)
            for variant in variants:
                with self.subTest(shader=variant["output"]):
                    self.check_level_interface(root.parent / variant["output"], stage, variant["define"])

    def check_level_interface(self, path, stage, defines):
        data = path.read_bytes()
        words = struct.unpack(f"<{len(data) // 4}I", data)
        self.assertEqual(words[0], 0x07230203)
        instructions = {}
        pos = 5
        while pos < len(words):
            size, opcode = divmod(words[pos], 65536)
            self.assertGreater(size, 0)
            instructions.setdefault(opcode, []).append(words[pos + 1:pos + size])
            pos += size
        self.assertEqual(pos, len(words))
        # OpDecorate / OpMemberDecorate. Inspect IDs, independent of debug names.
        decorations = instructions[71]
        offsets = {}
        for target, member, kind, *args in instructions[72]:
            if kind == 35:
                offsets.setdefault(target, {})[member] = args[0]
        pointers = {ptr: target for ptr, storage, target in instructions[32]}
        variables = instructions[59]
        push = [offsets[pointers[ptr]] for ptr, _, storage, *_ in variables if storage == 9]
        vertex = stage == "vertex"
        # Legacy surface maps have no view-dependent parallax and omit the camera.
        expected = [] if "VK_LEGACY_SURFACE_MAPS=1" in defines else [{0: 0 if vertex else 112}]
        if "VK_TREE_WAVE=1" in defines:
            expected = [{0: 0, 1: 64, 2: 80}]
        self.assertEqual(push, expected)
        varying = [var for _, var, storage, *_ in variables
                   if storage == (3 if vertex else 1) and (var, 30, 8) in decorations]
        self.assertEqual(len(varying), 1)
        self.assertIn((varying[0], 14), decorations)  # Flat material index
        if vertex:
            self.assertTrue(any(d[1:] == (11, 43) for d in decorations))  # InstanceIndex
            return
        sets = {d[0]: d[2] for d in decorations if d[1] == 34}
        bindings = {(sets[d[0]], d[2]) for d in decorations if d[1] == 33}
        expected_bindings = {(1, 0), (2, 0), (2, 1)}
        if "VK_FORWARD_OPAQUE=1" in defines:
            expected_bindings.update((3, index) for index in range(13))
        self.assertEqual(bindings, expected_bindings)
        records = [element for array, element in instructions[29] if (array, 6, 176) in decorations]
        self.assertEqual(len(records), 1)
        self.assertEqual(offsets[records[0]], {i: 16 * i for i in range(11)})
        self.assertEqual(252 in instructions, "VK_ALPHA_TEST=1" in defines)  # OpKill
        if "VK_LIGHTMAP=1" in defines:
            uses_lightmap = any(storage == 1 and (var, 30, 2) in decorations
                                for _, var, storage, *_ in variables)
            self.assertEqual(uses_lightmap, "VK_FORWARD_DEPTH=1" not in defines)


    @staticmethod
    def fake_dxc(path, body=""):
        path.write_text("#!/usr/bin/env python3\nimport sys, struct\nfrom pathlib import Path\n"
                        "args = sys.argv[1:]\n" + body +
                        "model = 0 if args[args.index('-T') + 1].startswith('vs') else 4\n"
                        "words = [0x07230203, 0x10000, 0, 2, 0, 0x0005000f, "
                        "model, 1, 0x6e69616d, 0]\n"
                        "Path(args[args.index('-Fo') + 1]).write_bytes(struct.pack('<10I', *words))\n")

    @staticmethod
    def run_fake_dxc(command, **kwargs):
        # Invoke the Python fake compiler through the current interpreter so
        # Windows CreateProcess does not need to execute a shebang script.
        return _subprocess_run([sys.executable, *command], **kwargs)

    def test_compile_preserves_previous_output_on_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "game" / "shader.ps"
            source.parent.mkdir()
            source.write_text("float4 main() : SV_Target { return 1; }")
            output = root / "cache" / "shader.ps.spv"
            dxc = root / "fake-dxc"
            self.fake_dxc(dxc)
            args = ["--dxc", str(dxc), "--source", str(source), "--output", str(output),
                    "--stage", "ps", "--entry", "main", "--define", "TEST=1"]
            with mock.patch.object(compiler.subprocess, "run", side_effect=self.run_fake_dxc):
                self.assertEqual(compiler.compile_shader(args), 0)
                self.assertEqual(output.read_bytes()[:4], bytes.fromhex("03022307"))
                dxc.write_text("#!/usr/bin/env python3\nimport sys\nsys.exit(3)\n")
                self.assertEqual(compiler.compile_shader(args), 3)
                self.assertEqual(output.read_bytes()[:4], bytes.fromhex("03022307"))

    def test_variant_set_is_atomic_and_reports_failing_variant(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "a.vs").write_text("float4 main() : SV_Position { return 0; }")
            (root / "b.ps").write_text("float4 main() : SV_Target { return 1; }")
            manifest = root / "variants.json"
            manifest.write_text(json.dumps({"include": ["."], "variants": [
                {"source": "a.vs", "stage": "vs", "output": "game/a.vs.spv",
                 "define": ["SKIN_NONE=1"]},
                {"source": "b.ps", "stage": "ps", "output": "game/b.ps.spv",
                 "define": ["USE_AREF=1"]}]}))
            output_dir = root / "compiled"
            old = output_dir / "game" / "a.vs.spv"
            old.parent.mkdir(parents=True)
            old.write_bytes(b"old")
            dxc = root / "fake-dxc"
            self.fake_dxc(dxc,
                "if any('b.ps' in x for x in args) and Path(__file__).with_suffix('.fail').exists():\n"
                " print('bad macro', file=sys.stderr); sys.exit(4)\n"
                "Path(__file__).with_suffix('.calls').open('a').write(' '.join(args)+'\\n')\n")
            args = ["--dxc", str(dxc), "--manifest", str(manifest),
                    "--output-dir", str(output_dir)]
            dxc.with_suffix(".fail").touch()
            errors = io.StringIO()
            with mock.patch.object(compiler.subprocess, "run", side_effect=self.run_fake_dxc):
                with contextlib.redirect_stderr(errors):
                    self.assertEqual(compiler.compile_shader(args), 4)
                self.assertIn("b.ps [ps, USE_AREF=1]", errors.getvalue())
                self.assertIn("bad macro", errors.getvalue())
                self.assertEqual(old.read_bytes(), b"old")
                self.assertFalse((output_dir / "game" / "b.ps.spv").exists())
                dxc.with_suffix(".fail").unlink()
                self.assertEqual(compiler.compile_shader(args), 0)
            self.assertEqual(old.read_bytes()[:4], bytes.fromhex("03022307"))
            self.assertIn("-D SKIN_NONE=1", dxc.with_suffix(".calls").read_text())
            self.assertTrue((output_dir / "game" / "b.ps.spv").exists())

    def test_wrong_stage_or_entry_is_rejected_without_overwriting(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "game.ps"
            source.write_text("float4 main() : SV_Target { return 1; }")
            output = root / "game.ps.spv"
            output.write_bytes(b"previous shader")
            dxc = root / "fake-dxc"
            self.fake_dxc(dxc)
            errors = io.StringIO()
            with mock.patch.object(compiler.subprocess, "run", side_effect=self.run_fake_dxc):
                with contextlib.redirect_stderr(errors):
                    self.assertEqual(compiler.compile_shader([
                        "--dxc", str(dxc), "--source", str(source), "--output", str(output),
                        "--stage", "ps", "--entry", "not_main"]), 1)
            self.assertIn("missing ps entry 'not_main'", errors.getvalue())
            self.assertEqual(output.read_bytes(), b"previous shader")


if __name__ == "__main__":
    unittest.main()
