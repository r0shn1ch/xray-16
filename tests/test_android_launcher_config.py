"""Run the launcher option mapping and config writer without an Android runtime."""
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
JAVA = ROOT / "android/apk/app/src/main/java/org/openxray/app"


class AndroidLauncherConfigTest(unittest.TestCase):
    def test_quality_selections_and_preset_precedence(self):
        option = JAVA / "VulkanQualityOption.java"
        config = JAVA / "LauncherGameConfig.java"
        # Only stub resource lookups used by the labels. Compile the actual
        # selection, conversion, inheritance and session file code.
        strings = sorted(set(re.findall(r"R\.string\.(\w+)", option.read_text(encoding="utf-8"))))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "R.java").write_text(
                "package org.openxray.app; class R { static class string {"
                + "".join(f"static final int {name}={i};" for i, name in enumerate(strings))
                + "} static class array { static final int ao_quality_levels=1, upscale_modes=2; }}")
            (root / "Context.java").write_text("""
                package android.content;
                public class Context {
                    public String getString(int id, Object... args) { return ""; }
                    public Context getResources() { return this; }
                    public String[] getStringArray(int id) { return new String[5]; }
                }
            """)
            (root / "Check.java").write_text(r"""
                package org.openxray.app;
                import java.nio.file.*;
                import java.util.*;
                import static org.openxray.app.VulkanQualityOption.*;

                public class Check {
                    public static void main(String[] args) throws Exception {
                        Path root = Paths.get(args[0]);
                        Path data = Files.createDirectory(root.resolve("_appdata_"));
                        Path file = data.resolve("launcher-session-3.ltx");
                        String[] base = {"-ltx", "custom.ltx", "-nointro"};
                        String source = "r__tf_aniso 2\nr__tf_aniso 8 ; current\nr__detail_radius 30\n";
                        Files.writeString(data.resolve("custom.ltx"), source);
                        Map<VulkanQualityOption,Integer> choices = new EnumMap<>(VulkanQualityOption.class);
                        assert LauncherGameConfig.prepare(root.toFile(), 3, "", "", choices, base) == base;
                        assert RENDER_PATH.selection(GAME) == 0;
                        assert RENDER_PATH.selection(PRESET) == 0;
                        assert Arrays.equals(RENDER_PATH.labels(new android.content.Context()),
                                new String[]{"Deferred", "Forward+"});
                        for (VulkanQualityOption option : values()) {
                            int first = option.supportsInheritedValues() ? 2 : 0;
                            int count = option.labels(new android.content.Context()).length;
                            for (int i = first; i < count; ++i) {
                                int value = option.value(i);
                                assert option.selection(value) == i : option;
                                choices.clear();
                                choices.put(option, value);
                                String[] launch = LauncherGameConfig.prepare(root.toFile(), 3, "High", "", choices, base);
                                assert Arrays.equals(launch, new String[]{"-nointro", "-ltx", "launcher-session-3"});
                                List<String> lines = Files.readAllLines(file);
                                assert lines.get(0).equals("cfg_load custom");
                                assert lines.get(1).equals("_preset High");
                                assert lines.get(lines.size()-1).equals(option.command+" "+option.consoleValue(value));
                                if (option == RTGI)
                                    assert lines.get(lines.size()-2).equals("r_vk_rtgi " + (value > 0 ? "on" : "off"));
                                if (option == RENDER_PATH)
                                    assert lines.get(lines.size()-1).equals("r_vk_forward_plus " + i);
                                assert lines.contains("r_vk_upscaler FSR 3.1") == ((option == FRAME_GENERATION && value == 1)
                                        || (option == UPSCALER && value == FSR));
                            }
                        }
                        choices.clear();
                        for (VulkanQualityOption option : values())
                            if (option.supportsInheritedValues()) choices.put(option, PRESET);
                        choices.put(RENDER_PATH, 1);
                        choices.put(FRAME_GENERATION, 0);
                        LauncherGameConfig.prepare(root.toFile(), 3, "Minimum", "", choices, base);
                        assert Files.readAllLines(file).equals(Arrays.asList("cfg_load custom", "_preset Minimum",
                                "r_vk_forward_plus 1", "r_vk_frame_generation off"));
                        choices.put(UPSCALER, 1);
                        choices.put(FRAME_GENERATION, 1);
                        LauncherGameConfig.prepare(root.toFile(), 3, "Minimum", "", choices, base);
                        assert Files.readAllLines(file).equals(Arrays.asList("cfg_load custom", "_preset Minimum",
                                "r_vk_forward_plus 1", "r_vk_upscaler FSR 3.1", "r_vk_frame_generation on"));
                        assert DOF.canRestoreAfterPreset("1") && DOF.canRestoreAfterPreset("off");
                        Map<String,String> legacy = new HashMap<>();
                        legacy.put("r_vk_rtgi_strength", "1.");
                        assert RTGI.savedCommand(legacy).equals("0");
                        legacy.put("r_vk_rtgi", "1");
                        assert RTGI.savedCommand(legacy).equals("1.");
                        assert !DOF.canRestoreAfterPreset("on;quit") && !BLOOM.canRestoreAfterPreset("NaN");
                        choices.clear();
                        choices.put(ANISOTROPY, GAME);
                        choices.put(GRASS, PRESET);
                        choices.put(VIEW_DISTANCE, 120);
                        choices.put(ANTIALIASING, 1);
                        LauncherGameConfig.prepare(root.toFile(), 3, "Low", "rus", choices, base);
                        List<String> result = Files.readAllLines(file);
                        assert result.contains("g_language rus");
                        assert result.contains("r__tf_aniso 8") && !result.contains("r__detail_radius 30");
                        assert result.contains("rs_vis_distance 1.2") && result.contains("r_vk_aa FXAA");
                        assert Files.readString(data.resolve("custom.ltx")).equals(source);
                        // Reuse a session across launches with conflicting saved settings.
                        // Expected commands are independent of the enum's serializer.
                        String saved = source + "r_vk_forward_plus 1\nr_vk_water_waves off\n"
                                + "r_vk_frame_generation on\nr_vk_point_shadows 0\n";
                        Files.writeString(data.resolve("custom.ltx"), saved);
                        for (int path : new int[]{0, 1, 0}) {
                            for (int waves : new int[]{1, 0}) {
                                for (int generation : new int[]{1, 0}) {
                                    choices.put(RENDER_PATH, path);
                                    choices.put(WATER_WAVES, waves);
                                    choices.put(FRAME_GENERATION, generation);
                                    choices.put(POINT_SHADOWS, 2);
                                    choices.put(SPOT_SHADOWS, 4);
                                    choices.put(VOLUMETRIC, 1);
                                    choices.put(OCCLUSION, 70);
                                    choices.put(AO_QUALITY, 3);
                                    String[] argsIn = {"-ltx", "custom.ltx", "-nosound", "-start",
                                            "server(save/single/alife/load)", "client(localhost)"};
                                    String[] actual = LauncherGameConfig.prepare(root.toFile(), 3,
                                            "Default", "", choices, argsIn);
                                    assert Arrays.equals(actual, new String[]{"-nosound", "-start",
                                            "server(save/single/alife/load)", "client(localhost)",
                                            "-ltx", "launcher-session-3"});
                                    List<String> expected = new ArrayList<>(Arrays.asList(
                                            "cfg_load custom", "_preset Default", "r_vk_forward_plus " + path,
                                            "r_vk_point_shadows 2", "r_vk_spot_shadows 4", "rs_vis_distance 1.2",
                                            "r_vk_water_waves " + (waves == 1 ? "on" : "off"),
                                            "r_vk_ao_strength 0.7", "r_vk_ao_quality High", "r_vk_aa FXAA",
                                            "r__tf_aniso 8", "r2_volumetric_lights on"));
                                    if (generation == 1) expected.add(3, "r_vk_upscaler FSR 3.1");
                                    expected.add("r_vk_frame_generation " + (generation == 1 ? "on" : "off"));
                                    List<String> session = Files.readAllLines(file);
                                    assert session.equals(expected) : session;
                                    assert Files.readString(data.resolve("custom.ltx")).equals(saved);
                                }
                            }
                        }
                    }
                }
            """)
            compiler = ["javac"] if shutil.which("javac") else ["java", "-m", "jdk.compiler/com.sun.tools.javac.Main"]
            subprocess.run([*compiler, "-encoding", "UTF-8", "-d", root, option, config, JAVA / "GameLanguages.java", *root.glob("*.java")],
                           check=True)
            subprocess.run(["java", "-ea", "-cp", root, "org.openxray.app.Check", root], check=True)


if __name__ == "__main__":
    unittest.main()
