"""Check the wiring between the shipped launcher, Lua menus, and engine options."""

from pathlib import Path
import json
import re
import unittest
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
JAVA = ROOT / "android/apk/app/src/main/java/org/openxray/app"
ENGINE = ROOT / "src/Layers/xrRenderVK"


class AndroidMenuContractTest(unittest.TestCase):
    def test_internal_render_paths_are_not_persisted_options(self):
        names = ("direct_composite", "composite_lean", "level_indirect_batch",
                 "level_bindless_materials", "hiz_pair_reduction", "skinned_lod", "vsm_async_casters")
        configs = ROOT / "res/gamedata/configs/ui"
        layouts = list(configs.rglob("ui_mm_opt*.xml"))
        self.assertGreaterEqual(len(layouts), 4)
        for path in [*layouts, JAVA / "VulkanQualityOption.java", ENGINE / "VulkanRendererModule.cpp"]:
            with self.subTest(path=path):
                source = path.read_bytes()
                for name in names:
                    self.assertNotIn(f'"r_vk_{name}"'.encode(), source)

    def test_vulkan_uses_shared_game_controls_and_preserves_launcher_commands(self):
        module = (ENGINE / "VulkanRendererModule.cpp").read_text()
        device = (ENGINE / "VulkanGameDevice.cpp").read_text()
        settings = (ENGINE / "VulkanSettings.h").read_text()
        script = (ROOT / "res/gamedata/scripts/ui_mm_opt_video_adv.script").read_text()
        self.assertIn('aa("r_vk_aa", &g_antialiasing, AA_TOKENS)', module)
        self.assertIn('Console->AddCommand(&aa)', module)
        self.assertRegex(device, r'render_world\s*&&\s*!m_temporal_jitter_active')
        self.assertIn('effective_antialiasing() != 0 || effective_spatial_upscaler() == 2', device)
        self.assertIn('effective_spatial_upscaler() == 3', device)
        self.assertIn('return setting < 0 ? g_antialiasing : uint32_t(setting);', settings)
        self.assertIn('pass->set_constants(frame_postprocess)', device)
        self.assertIn("not (android_launcher_controls_display and android_launcher_controls_display())", script)
        self.assertIn('xml:HasNode(path)', script)
        self.assertIn('get_console():get_string("r_vk_" .. name)', script)
        display = {"r_vk_upscaler", "r_vk_render_scale", "r_vk_forward_plus", "r_vk_frame_generation",
                   "r_vk_aa", "r_vk_hdr10", "r_vk_sun_shadows", "r_vk_point_shadows", "r_vk_spot_shadows",
                   "r_vk_water_waves", "r_vk_detail_shadow_radius", "r_vk_bloom_intensity", "r_vk_motion_blur",
                   "r_vk_ray_shadows", "r_vk_rtgi", "r_vk_rtgi_strength"}
        display_layouts = 0
        for language in (ROOT / "res/gamedata/configs/text").glob("*/openxray.xml"):
            labels = language.read_bytes().decode("latin1")
            for command in display:
                self.assertEqual(labels.count(f'id="st_{command[2:]}"'), 1, (language, command))
        layouts = list((ROOT / "res/gamedata/configs/ui").rglob("ui_mm_opt*.xml"))
        found = 0
        for path in layouts:
            # Legacy layouts have comments rejected by strict XML parsers.
            text = path.read_bytes().decode("latin1")
            if '<combo_ssample ' not in text:
                continue
            entries = set(re.findall(r'entry="(r_vk_\w+)"', text))
            if entries:
                self.assertEqual(entries, display)
                for command in entries:
                    self.assertRegex(text, rf"<(?:combo|track|check)_{command[2:]} ")
                    self.assertEqual(text.count(f'entry="{command}"'), 1)
                    self.assertIn(f'"{command[5:]}"', script)
                    self.assertIn(f'<cap_{command[2:]} ', text)
                    self.assertIn(f'"{command}"', module)
                display_layouts += 1
            for tag in re.findall(r'^[^\n-]*xml:Init\w+\s*\("video_adv:(\w+)"\s*,', script, re.MULTILINE):
                self.assertRegex(text, rf"<{tag}\s", f"{path} lacks {tag}")
            for name in ("r2_smap_size", "r2_ssao", "r2_ssao_mode", "r2_sun_quality",
                         "r2_sun_shafts", "r3_msaa", "r2_dof_enable", "r2_soft_water", "r2_steep_parallax"):
                self.assertIn(f'entry="{name}"', text)
                self.assertIn(f'"{name}"', module)
            found += 1
        self.assertGreaterEqual(found, 4)
        self.assertEqual(display_layouts, found)

    def test_android_window_and_overlay_preferences(self):
        activity = (JAVA / "XRayActivity.java").read_text()
        engine = (ROOT / "src/xrEngine/x_ray.cpp").read_text()
        self.assertIn("getBooleanExtra(LauncherActivity.EXTRA_KEEP_SCREEN_ON, true)", activity)
        self.assertIn("getBooleanExtra(LauncherActivity.EXTRA_SHOW_FPS, false)", activity)
        self.assertIn("getBoolean(PREF_SHOW_FPS, false)", (JAVA / "LauncherActivity.java").read_text())
        self.assertLess(engine.index('SDL_SetHint(SDL_HINT_VIDEO_ALLOW_SCREENSAVER, "1")'),
                        engine.index("SDL_Init(flags)"))
        for flag, value in (("-android-show-fps", "on"), ("-android-hide-fps", "off")):
            self.assertIn(f'args.add("{flag}")', activity)
            self.assertLess(engine.index(flag), engine.index(f'Console->Execute("rs_fps {value}")'))
        self.assertIn('getAssets().open("logo.bmp")', activity)
        self.assertIn('public void dismissStartupLogo()', activity)
        self.assertIn('GetMethodID(type, "dismissStartupLogo", "()V")', engine)
        self.assertIn('"$asset_root/logo.bmp"', (ROOT / "android/build-apk-dual.sh").read_text())

    def test_launcher_restores_display_and_optional_quality_controls(self):
        launcher = (JAVA / "LauncherActivity.java").read_text()
        activity = (JAVA / "XRayActivity.java").read_text()
        for pref in ("PREF_RENDERER_MODE", "PREF_RENDER_RESOLUTION", "PREF_SHOW_FPS", "PREF_GRAPHICS_PRESET"):
            self.assertRegex(launcher, rf"\.put\w+\({pref},")
            self.assertRegex(launcher, rf"preferences\.get\w+\({pref},")
        self.assertIn('intent.putExtra(EXTRA_RENDER_SCALE, resolution.percent)', launcher)
        self.assertIn('args.add("-android-render-scale")', activity)
        self.assertIn('args.add("-android-render-width")', activity)
        self.assertIn('args.add("-android-mobile-preset")', activity)
        self.assertNotIn('args.add("-vk-detail-distance")', activity)
        self.assertNotIn('actionButton("Проверка Vulkan"', launcher)
        catalog = json.loads((ROOT / "android/apk/launcher-options.json").read_text())
        self.assertEqual(catalog["graphics"][0]["preset"], "")
        self.assertEqual(catalog["renderer"][2], {"label": "Vulkan", "arg": "-renderer-vulkan"})

    def test_water_waves_have_explicit_modes_and_no_reflection_selector(self):
        launcher = (JAVA / "LauncherActivity.java").read_text()
        options = (JAVA / "VulkanQualityOption.java").read_text()
        module = (ENGINE / "VulkanRendererModule.cpp").read_text()
        self.assertNotIn("WATER_REFLECTIONS", options)
        self.assertNotIn("r_vk_water_reflections", module)
        # A fresh launcher must let the selected preset control ripples.
        refresh = launcher.split("void refreshSavedGraphics()", 1)[1].split("private void", 1)[0]
        self.assertIn('return this != RENDER_PATH;', options)
        self.assertIn('VulkanQualityOption.WATER_WAVES', launcher)
        self.assertIn('WATER_WAVES("water-waves", "r_vk_water_waves"', options)
        self.assertIn('CCC_Token water_waves("r_vk_water_waves", &g_water_waves_enabled, OFF_ON_TOKENS)', module)
        self.assertRegex(refresh, r'if \(option\.supportsInheritedValues\(\)\)\s+vulkanQuality\[option\.ordinal\(\)\]\.setGameValue')
        self.assertNotIn("option.setGameValue(unavailable)", refresh)
        for folder in ("values", "values-en"):
            strings = ET.parse(ROOT / "android/apk/app/src/main/res" / folder / "strings.xml")
            self.assertTrue(strings.findtext("string[@name='water_waves']"))
            self.assertTrue(strings.findtext("string[@name='water_waves_help']"))

    def test_vulkan_anisotropy_has_persisted_console_value_and_uses_sampler(self):
        module = (ENGINE / "VulkanRendererModule.cpp").read_text()
        device = (ENGINE / "VulkanGameDevice.cpp").read_text()
        settings = (ENGINE / "VulkanSettings.h").read_text()
        self.assertIn('CCC_Integer("r__tf_aniso", &g_texture_anisotropy, 1, MAX_TEXTURE_ANISOTROPY)', module)
        self.assertIn('m_renderer.request_graphics_settings_reset()', module)
        self.assertIn("Console->AddCommand(&anisotropy)", module)
        self.assertIn("float(effective_texture_anisotropy())", device)
        self.assertIn("return setting < 0 ? g_texture_anisotropy : setting;", settings)
        self.assertNotIn("apply_vulkan_launch_settings", device)
        for filename in ("ui_mm_opt.xml", "ui_mm_opt_16.xml"):
            ui = ET.parse(ROOT / "res/gamedata/configs/ui" / filename)
            self.assertEqual(ui.find(".//options_item[@entry='r__tf_aniso']").get("depend"), "restart")

    def test_vulkan_advanced_menu_only_exposes_effective_controls(self):
        script = (ROOT / "res/gamedata/scripts/ui_mm_opt_video_adv.script").read_text()
        functions = {
            name: body
            for name, body in re.findall(r"function (\w+)\(render_id\)\s+(.*?)\s+end", script, re.DOTALL)
        }
        self.assertIn("render_id~=7", functions["desktop_modes"])
        self.assertIn("render_id==7", functions["vulkan_mode"])
        self.assertIn("vulkan_mode(render_id)", functions["mode_ge_25_or_vulkan"])
        for name in ("mode_ge_2a", "mode_ge_2", "mode_ge_25", "mode_ge_3", "mode_ge_4"):
            self.assertIn("render_id~=7", functions[name])

        def precondition(control):
            match = re.search(
                rf'Init\w+\s*\("video_adv:{control}".*?table\.insert\(handler\.m_preconditions, '
                r'{func=(\w+)',
                script,
                re.DOTALL,
            )
            self.assertIsNotNone(match, control)
            return match.group(1)

        visible = {
            "track_vis_dist": "all_modes",
            "track_texture_lod": "all_modes",
            "track_aniso": "all_modes",
            "track_detail_density": "all_modes",
            "track_detail_radius": "all_modes",
            "check_npc_torch": "all_modes",
            "check_always_active": "all_modes",
            "check_volumetric_light": "mode_ge_25_or_vulkan",
            "track_fps_limit": "all_modes",
            "track_fps_limit_in_menu": "all_modes",
        }
        for control, expected in visible.items():
            self.assertEqual(precondition(control), expected, control)

        shared_and_legacy = {
            "track_geometry_lod": "all_modes",
            "track_ssample": "mode_less_3",
            "combo_ssample": "mode_ge_3_or_vulkan",
            "track_light_distance": "mode_ge_2a_or_vulkan",
            "track_particles_distance": "all_modes",
            "list_r2_smap_size": "all_modes",
            "check_r2_detail_bump": "mode_ge_2_or_vulkan",
            "check_r2_steep_parallax": "mode_ge_25_or_vulkan",
            "list_r2_sun_quality": "mode_ge_25_or_vulkan",
            "combo_sun_shafts": "mode_ge_25_or_vulkan",
            "radio_tab_ao_options": "mode_ge_25_or_vulkan",
            "combo_ssao": "mode_ge_25_or_vulkan",
            "check_soft_water": "mode_ge_25_or_vulkan",
            "check_soft_particles": "mode_ge_25_or_vulkan",
            "check_dof": "mode_ge_25_or_vulkan",
            "check_r3_dynamic_wet_surfaces": "mode_ge_3_or_vulkan",
            "check_r3_volumetric_smoke": "mode_ge_3_or_vulkan",
            "check_r3_msaa_opt": "mode_3",
            "check_vsync": "all_modes",
        }
        for control, expected in shared_and_legacy.items():
            self.assertEqual(precondition(control), expected, control)

        self.assertRegex(
            script,
            r'(?s)InitCheck\("video_adv:check_r2_sun".*?return id>=2.*?control=_st',
        )
        self.assertRegex(
            script,
            r'(?s)InitCheck\("video_adv:check_r4_tessellation".*?mode_4\(id\) or id == 7.*?control=_st',
        )

    def test_vulkan_presets_cover_detail_distance_textures_and_shadows(self):
        settings = (ENGINE / "VulkanSettings.h").read_text()
        policy = (ENGINE / "RenderPolicy.h").read_text()
        module = (ENGINE / "VulkanRendererModule.cpp").read_text()
        spacing = re.search(r'PRESET_DETAIL_SPACING\[\]\s*\{([^}]+)\}', settings)
        self.assertIsNotNone(spacing)
        self.assertEqual([float(item.strip().rstrip('f')) for item in spacing.group(1).split(',')],
                         [1.0, .75, .5, .375, .25])
        self.assertIn("visit_vulkan_quality(preset", module)
        self.assertIn("visit_vulkan_quality(g_quality_preset", settings)
        self.assertIn('FS.r_open("$game_config$", file)', module)
        for option in ("r__detail_density", "r__detail_radius", "r_vk_detail_update_cells", "r_vk_point_shadows",
                       "r_vk_spot_shadows", "r__tf_aniso", "r2_dof_enable", "r2_detail_bump", "r3_volumetric_smoke"):
            self.assertIn(f'apply("{option}",', settings)
        self.assertIn("unsigned texture_limit", policy)
        self.assertIn("texture-limit=%u", module)
        self.assertIn("detail-spacing=%.3f", module)
        self.assertIn("point-shadows=%d", module)

    def test_vulkan_preset_preview_executes_lua(self):
        import shutil
        import subprocess
        import tempfile
        candidates = (ROOT / "build").glob("*/Externals/LuaJIT-proj/HostBuildTools/minilua/Release/minilua.exe")
        interpreter = shutil.which("luajit") or shutil.which("lua") or next(map(str, candidates), None)
        if not interpreter:
            self.skipTest("minilua is not built")
        source = (ROOT / "res/gamedata/scripts/ui_mm_opt_main.script").read_text()
        start = source.index("local fsr_upscaler")
        end = source.index("function options_dialog:OnBtnDefGraph()", start)
        harness = """options_dialog = {}
local selected, preview, fallback = 0, nil, false
local manager = {
    PreviewPreset = function(self, name, id)
        assert(name == '_preset')
        preview = id
        return true
    end,
    SetCurrentValues = function(self, group) assert(group == 'mm_opt_video_adv'); fallback = true end
}
function COptionsManager() return manager end
local function combo(value)
    return {value=value, CurrentID=function(self) return self.value end,
            SetCurrentID=function(self, v) self.value = v end}
end
""" + source[start:end] + """
local d={combo_preset=combo(0), vk_generation=combo(1), vk_upscaler=combo(0), OnAOOptionChange=function() end}
for id=0,4 do
    d.combo_preset.value=id
    options_dialog.OnPresetChanged(d)
    assert(preview==id and not fallback)
end
manager.PreviewPreset=function() return false end
options_dialog.OnPresetChanged(d)
assert(fallback)
options_dialog.OnGenerationChanged(d)
assert(d.vk_upscaler.value==3)
d.vk_upscaler.value=1
options_dialog.OnUpscalerChanged(d)
assert(d.vk_generation.value==0)
"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "preset.lua"
            path.write_text(harness)
            subprocess.run([str(interpreter), str(path)], check=True)

    def test_combo_selection_and_restore_use_the_same_token_id(self):
        combo = (ROOT / "src/xrUICore/ComboBox/UIComboBox.cpp").read_text()
        self.assertIn("itm->SetTAG(_data)", combo)
        self.assertIn("get_token_id(tokens, current)", combo)
        self.assertIn("m_list_box.GetIdxByTAG(m_itoken_id)", combo)
        self.assertNotIn("m_list_box.SetSelectedText", combo)

    def test_vulkan_preset_applies_manual_choices_after_preset(self):
        script = (ROOT / "res/gamedata/scripts/ui_mm_opt_main.script").read_text()
        self.assertNotIn("local anisotropy =", script)
        self.assertNotIn("vk_radius_track", script)
        apply = script[script.index("function options_dialog:OnBtnAccept()"):
                       script.index("function options_dialog:OnBtnCancel()")]
        preset = apply.index('opt:SaveValues("mm_opt_video_preset")')
        advanced = apply.index('opt:SaveValues("mm_opt_video_adv")')
        config = apply.index('console:execute("cfg_save")')
        self.assertLess(preset, advanced)
        self.assertLess(advanced, config)


if __name__ == "__main__":
    unittest.main()
