"""Set XRAY_REPLAY_LOGS to os.pathsep-separated engine logs from the rainy
torch replay. Each replay must load a save, play a camera demo, benchmark
the world and exercise both lighting paths with -vk-profile-passes enabled.
"""
import json
import os
from pathlib import Path
import re
import unittest
from collections import defaultdict


class RainReplay(unittest.TestCase):
    def check_replay(self, log):
        self.assertNotRegex(log, r"FATAL ERROR|VK_ERROR_|SYNC-HAZARD|Validation Error|VUID-")
        loaded = self.assertRegexAndEnd(log, r"Game .+ is successfully loaded from file")
        scene = log[loaded:]
        self.assertIn("AF_GODMODE_RT enabled", scene)
        self.assertIn("torch=true", scene)
        scene = scene[self.assertRegexAndEnd(scene, r"Playing demo: .+\.xrdemo"):]
        contexts = [json.loads(s) for s in re.findall(r"benchmark.context (\{.*\})", scene)]
        results = re.findall(r"benchmark\.finished (.*)", scene)
        self.assertTrue(contexts)
        self.assertEqual(len(contexts), len(results))
        for context, result in zip(contexts, results):
            self.assertEqual(context["source_sha"], contexts[0]["source_sha"])
            self.assertEqual(context["scene_extent"], contexts[0]["scene_extent"])
            self.assertGreater(min(context["scene_extent"]), 0)
            for setting in ("point_shadows", "spot_shadows", "volumetric_lights", "sun_shadow_draws"):
                self.assertGreater(context[setting], 0, setting)
            metrics = dict(pair.split("=", 1) for pair in result.split() if "=" in pair)
            self.assertEqual(metrics["complete"], "1")
            self.assertEqual(metrics["saved"], "1")
            self.assertEqual(metrics["frames"], metrics["requested"])
            self.assertGreaterEqual(int(metrics["frames"]), 120)
            times = [float(metrics["frame-p" + p].removesuffix("ms")) for p in ("50", "95", "99")]
            self.assertTrue(0 < times[0] <= times[1] <= times[2] < float("inf"))
            self.assertTrue(0 < float(metrics["fps"]) < float("inf"))

        # Inspect actual submissions, independently of console values. A
        # Forward+ depth pass must cover the same opaque scene as shading.
        frames = defaultdict(lambda: defaultdict(list))
        for frame, name, draws in re.findall(r"pass\.cpu frame=(\d+) pass=(\S+) ms=\S+ draws=(\d+)", scene):
            frames[int(frame)][name].append(int(draws))
        modes = []
        for frame, passes in sorted(frames.items()):
            if "transparent" not in passes:  # an incomplete profiler flush at shutdown
                continue
            self.assertIn("rain-shadow-models", passes, frame)
            self.assertGreater(max(passes["transparent"]), 0, frame)
            forward = "local-lights" not in passes
            if not forward:
                self.assertGreater(max(passes["local-lights"]), 0, frame)
            for name in ("opaque-level", "opaque-models"):
                draws = passes[name]
                self.assertEqual(len(draws), 2 if forward else 1, frame)
                self.assertGreater(min(draws), 0, frame)
                self.assertEqual(min(draws), max(draws), frame)
            if not modes or modes[-1] != forward:
                modes.append(forward)
        self.assertIn((True, False), list(zip(modes, modes[1:])))

    def assertRegexAndEnd(self, text, pattern):
        match = re.search(pattern, text)
        self.assertIsNotNone(match, pattern)
        return match.end()

    @unittest.skipUnless(os.getenv("XRAY_REPLAY_LOGS"), "requires recorded game sessions")
    def test_rain_torch_and_live_path_switch(self):
        for path in os.environ["XRAY_REPLAY_LOGS"].split(os.pathsep):
            with self.subTest(log=path):
                log = Path(path).read_text(encoding="utf-8", errors="replace")
                self.check_replay(log)
                # Reject plausible partial runs even if their FPS remains valid.
                for broken in (
                    log.replace("pass=opaque-models ", "pass=missing-models "),
                    log.replace("pass=local-lights ", "pass=missing-lights "),
                    log.replace("pass=rain-shadow-models ", "pass=missing-weather "),
                    log.replace("benchmark.finished complete=1", "benchmark.finished complete=0"),
                    log + "\nVK_ERROR_DEVICE_LOST",
                ):
                    with self.assertRaises(AssertionError):
                        self.check_replay(broken)
