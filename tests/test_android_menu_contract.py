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

    def test_vulkan_fxaa_menu_has_live_persisted_token_in_all_shipped_layouts(self):
        module = (ENGINE / "VulkanRendererModule.cpp").read_text()
        device = (ENGINE / "VulkanGameDevice.cpp").read_text()
        settings = (ENGINE / "VulkanSettings.h").read_text()
        script = (ROOT / "res/gamedata/scripts/ui_mm_opt_video_adv.script").read_text()
        self.assertIn('aa("r_vk_aa", &antialiasing, aa_tokens)', module)
        self.assertIn('Console->AddCommand(&aa)', module)
        self.assertRegex(device, r'render_world\s*&&\s*!temporal_jitter_active_')
        self.assertIn('effective_antialiasing() != 0 || effective_spatial_upscaler() == 2', device)
        self.assertIn('effective_spatial_upscaler() == 3', device)
        self.assertIn('return setting < 0 ? antialiasing : uint32_t(setting);', settings)
        self.assertIn('pass->set_constants(frame_postprocess)', device)
        self.assertIn('xml:HasNode("video_adv:combo_vk_aa")', script)
        layouts = list((ROOT / "res/gamedata/configs/ui").rglob("ui_mm_opt*.xml"))
        found = 0
        for path in layouts:
            # Some legacy style files contain comments that strict XML parsers
            # reject. Check the added control as its own XML fragment.
            text = path.read_bytes().decode("latin1")
            if '<combo_ssample ' not in text:
                continue
            start = text.index('<combo_vk_aa ')
            end = text.index('</combo_vk_aa>', start) + len('</combo_vk_aa>')
            control = ET.fromstring(text[start:end])
            option = control.find("options_item")
            self.assertEqual(option.get("entry"), "r_vk_aa")
            self.assertIsNone(option.get("depend"))
            self.assertEqual(control.get("list_length"), "3")
            start = text.index('<combo_vk_upscale ')
            end = text.index('</combo_vk_upscale>', start) + len('</combo_vk_upscale>')
            upscaler = ET.fromstring(text[start:end])
            self.assertEqual(upscaler.find('options_item').get('entry'), 'r_vk_upscaler')
            self.assertEqual(upscaler.get('list_length'), '4')
            self.assertEqual(upscaler.find('options_item').get('depend'), 'vid')
            start = text.index('<combo_vk_msaa ')
            end = text.index('</combo_vk_msaa>', start) + len('</combo_vk_msaa>')
            msaa = ET.fromstring(text[start:end])
            self.assertEqual(msaa.get('list_length'), '3')
            self.assertEqual(msaa.find('options_item').attrib,
                             {'entry': 'r_vk_msaa', 'group': 'mm_opt_video_adv', 'depend': 'vid'})
            for setting, entry, dependency, choices in (
                ('render_scale', 'r_vk_render_scale', 'vid', '6'),
                ('framegen', 'r_vk_frame_generation', 'restart', '2'),
            ):
                tag = f'combo_vk_{setting}'
                start = text.index(f'<{tag} ')
                closing = f'</{tag}>'
                end = text.index(closing, start) + len(closing)
                control = ET.fromstring(text[start:end])
                self.assertEqual(control.get('list_length'), choices)
                self.assertEqual(control.find('options_item').attrib,
                                 {'entry': entry, 'group': 'mm_opt_video_adv', 'depend': dependency})
            start = text.index('<combo_vk_ao_quality ')
            end = text.index('</combo_vk_ao_quality>', start) + len('</combo_vk_ao_quality>')
            ao_quality = ET.fromstring(text[start:end])
            self.assertEqual(ao_quality.get('list_length'), '5')
            self.assertEqual(ao_quality.find('options_item').attrib,
                             {'entry': 'r_vk_ao_quality', 'group': 'mm_opt_video_adv'})
            start = text.index('<combo_vk_sun_shafts_quality ')
            end = text.index('</combo_vk_sun_shafts_quality>', start) + len('</combo_vk_sun_shafts_quality>')
            shaft_quality = ET.fromstring(text[start:end])
            self.assertEqual(shaft_quality.get('list_length'), '5')
            self.assertEqual(shaft_quality.find('options_item').attrib,
                             {'entry': 'r_vk_sun_shafts_quality', 'group': 'mm_opt_video_adv'})
            for setting, entry in {
                'hdr10': 'r_vk_hdr10',
                'hdr_white': 'r_vk_hdr_paper_white',
                'hdr_peak': 'r_vk_hdr_peak',
                'hdr_black': 'r_vk_hdr_black',
                'hdr_pattern': 'r_vk_hdr_calibration_pattern',
            }.items():
                tag = f'track_vk_{setting}'
                start = text.index(f'<{tag} ')
                closing = f'</{tag}>'
                end = text.index(closing, start) + len(closing)
                control = ET.fromstring(text[start:end])
                self.assertEqual(control.find('options_item').get('entry'), entry)
                self.assertEqual(control.find('options_item').get('depend'),
                                 'restart' if setting == 'hdr10' else None)
            found += 1
        self.assertGreaterEqual(found, 4)
        self.assertIn('get_integer("r_vk_hdr10_available")==1', script)
        self.assertIn('get_integer("r_vk_frame_generation_available")==1', script)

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
        # setGameValue replaces the first choice, which is a real mode for water.
        refresh = launcher.split("void refreshSavedGraphics()", 1)[1].split("private void", 1)[0]
        self.assertIn('return this != WATER_WAVES;', options)
        self.assertIn('VulkanQualityOption.WATER_WAVES', launcher)
        self.assertIn('WATER_WAVES("water-waves", "r_vk_water_waves"', options)
        self.assertIn('CCC_Token water_waves("r_vk_water_waves", &water_waves_enabled, off_on_tokens)', module)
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
        self.assertIn('CCC_Integer("r__tf_aniso", &texture_anisotropy, 1, 16)', module)
        self.assertIn('renderer_.request_graphics_settings_reset()', module)
        self.assertIn("Console->AddCommand(&anisotropy)", module)
        self.assertIn("float(effective_texture_anisotropy())", device)
        self.assertIn("return setting < 0 ? texture_anisotropy : setting;", settings)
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
            "combo_vk_aa": "vulkan_mode",
            "combo_vk_upscale": "vulkan_mode",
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

        hidden = {
            "track_geometry_lod": "all_modes",
            "track_ssample": "mode_less_3",
            "combo_ssample": "mode_ge_3",
            "track_light_distance": "mode_ge_2a",
            "track_particles_distance": "desktop_modes",
            "list_r2_smap_size": "desktop_modes",
            "check_r2_detail_bump": "mode_ge_2",
            "check_r2_steep_parallax": "mode_ge_25_or_vulkan",
            "list_r2_sun_quality": "mode_ge_25",
            "combo_sun_shafts": "mode_ge_25",
            "radio_tab_ao_options": "mode_ge_25",
            "combo_ssao": "mode_ge_25",
            "check_soft_water": "mode_ge_25_or_vulkan",
            "check_soft_particles": "mode_ge_25",
            "check_dof": "mode_ge_25",
            "check_r3_dynamic_wet_surfaces": "mode_ge_3_or_vulkan",
            "check_r3_volumetric_smoke": "mode_ge_3",
            "check_r3_msaa_opt": "mode_3",
            "check_vsync": "all_modes",
        }
        for control, expected in hidden.items():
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
        self.assertIn("PresetDetailSpacing[]{1.f, .75f, .5f, .375f, .25f}", settings)
        self.assertIn("detail_spacing = PresetDetailSpacing[quality_preset]", settings)
        for assignment in (
            "detail_radius = quality.detail_distance",
            "detail_update_cells = quality.detail_updates",
            "point_shadow_budget = quality.point_shadows",
            "spot_shadow_budget = quality.spot_shadows",
            "texture_anisotropy = PresetAnisotropy[quality_preset]",
        ):
            self.assertIn(assignment, settings)
        self.assertIn("unsigned texture_limit", policy)
        self.assertIn("texture-limit=%u", module)
        self.assertIn("detail-spacing=%.3f", module)
        self.assertIn("point-shadows=%d", module)

    def test_vulkan_preset_preview_executes_lua(self):
        import shutil
        import subprocess
        import tempfile
        built = ROOT / "build/windows-vulkan/Externals/LuaJIT-proj/HostBuildTools/minilua/Release/minilua.exe"
        interpreter = shutil.which("luajit") or shutil.which("lua") or (str(built) if built.exists() else None)
        if not interpreter:
            self.skipTest("minilua is not built")
        source = (ROOT / "res/gamedata/scripts/ui_mm_opt_main.script").read_text()
        start = source.index("function options_dialog:OnPresetChanged()")
        end = source.index("function options_dialog:OnBtnDefGraph()", start)
        harness = """options_dialog={}
function COptionsManager() return {SetCurrentValues=function() end} end
local enabled=true
function get_console() return {get_string=function() if enabled then return 'FXAA' end end} end
local function track() return {SetIValue=function(self,v) self.value=v end, SetFValue=function(self,v) self.value=v end} end
""" + source[start:end] + """
local selected=0
local d={combo_renderer={CurrentID=function() return 7 end},combo_preset={CurrentID=function() return selected end},vk_aniso_track=track(),vk_density_track=track(),vk_radius_track=track()}
local a={2,4,8,16,16}; local b={1,0.75,0.5,0.375,0.25}; local c={0,20,40,60,80}
for i=1,5 do selected=i-1; options_dialog.OnPresetChanged(d); assert(d.vk_aniso_track.value==a[i] and d.vk_density_track.value==b[i] and d.vk_radius_track.value==c[i]) end
enabled=false; selected=0; options_dialog.OnPresetChanged(d); assert(d.vk_radius_track.value==80)
"""
        accept_start = source.index("function options_dialog:OnBtnAccept()")
        accept_end = source.index("function options_dialog:OnBtnCancel()", accept_start)
        harness += source[accept_start:accept_end] + """
local saved={}
function COptionsManager() return {SaveValues=function(self,group) if group=='mm_opt_video_preset' then saved.radius=60 end end, NeedVidRestart=function() return false end, OptionsPostAccept=function() end} end
function get_console() return {get_string=function() return 'FXAA' end, execute=function() end} end
d.vk_aniso_track.SaveOptValue=function(self) saved.aniso=self.value end
d.vk_density_track.SaveOptValue=function(self) saved.density=self.value end
d.vk_radius_track.SaveOptValue=function(self) saved.radius=self.value end
d.OnApplyChanges=function() end
d.vk_aniso_track.value=8; d.vk_density_track.value=0.5; d.vk_radius_track.value=40
options_dialog.OnBtnAccept(d)
assert(saved.aniso==8 and saved.density==0.5 and saved.radius==40)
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

    def test_vulkan_preset_saves_displayed_sliders_after_preset(self):
        script = (ROOT / "res/gamedata/scripts/ui_mm_opt_main.script").read_text()
        settings = (ENGINE / "VulkanSettings.h").read_text()
        policy = (ENGINE / "RenderPolicy.h").read_text()
        def values(pattern, source):
            match = re.search(pattern, source, re.DOTALL)
            self.assertIsNotNone(match)
            return [float(value.strip().rstrip('f')) for value in match.group(1).split(',')]
        for lua_name, cpp_name in (("anisotropy", "PresetAnisotropy"),
                                   ("density", "PresetDetailSpacing")):
            self.assertEqual(values(rf'local {lua_name} = \{{([^}}]+)\}}', script),
                             values(rf'{cpp_name}\[\]\{{([^}}]+)\}}', settings))
        quality = re.search(r'RenderQualities\{\{(.*?)\}\};', policy, re.DOTALL)
        self.assertIsNotNone(quality)
        radii = [float(row.split(',')[1]) for row in re.findall(r'\{([^{}]+)\}', '{' + quality.group(1) + '}')]
        self.assertEqual(values(r'local radius = \{([^}]+)\}', script), radii)
        apply = script[script.index("function options_dialog:OnBtnAccept()"):
                       script.index("function options_dialog:OnBtnCancel()")]
        preset = apply.index('opt:SaveValues("mm_opt_video_preset")')
        advanced = apply.index('opt:SaveValues("mm_opt_video_adv")')
        config = apply.index('console:execute("cfg_save")')
        for track in ("vk_aniso_track", "vk_density_track", "vk_radius_track"):
            self.assertLess(preset, advanced)
            self.assertLess(advanced, apply.index(f"self.{track}:SaveOptValue()"))
            self.assertLess(apply.index(f"self.{track}:SaveOptValue()"), config)


if __name__ == "__main__":
    unittest.main()
