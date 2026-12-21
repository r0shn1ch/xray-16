"""Exercise production Android window sizing before/after Vulkan creation."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


def fixture(source):
    sizing = source[source.index('    dwWidth = psDeviceMode.Width;'):
                    source.index('\nSDL_Window* CRenderDevice::GetApplicationWindow()')]
    return r'''
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstring>
#include "AndroidRenderSize.h"
#define XR_PLATFORM_ANDROID
using u32 = unsigned;
using pcstr = const char*;
auto xr_strlen(const char* s) { return std::strlen(s); }
template<class T> void clamp(T& v, T a, T b) { v = std::clamp(v,a,b); }
template<class T> T _min(T a, T b) { return std::min(a,b); }
template<class T> T _max(T a, T b) { return std::max(a,b); }
void Msg(const char*, ...) {}
struct { const char* Params; } Core;
constexpr unsigned SDL_WINDOW_VULKAN = 1;
struct Window { unsigned flags; } window;
unsigned SDL_GetWindowFlags(Window* w) { return w->flags; }
struct { u32 Width=2400, Height=1080; } psDeviceMode;
struct Device {
 bool b_is_Ready = false;
 Window* m_sdlWnd = &window;
 u32 dwWidth=0, dwHeight=0;
 void update();
};
''' + '\nvoid Device::update() {\n' + sizing + r'''
int main() {
 Device device;
 // Auto selection is Vulkan too: command-line spelling is not a renderer ID.
 Core.Params = "-renderer-auto -android-render-width 960 -android-render-height 432";
 window.flags = SDL_WINDOW_VULKAN;
 device.update();
 assert(device.dwWidth==960 && device.dwHeight==432);
 // The renderer supplies native logical dimensions when creation completes.
 device.dwWidth=2400; device.dwHeight=1080; device.b_is_Ready=true;
 for (unsigned i=0; i<20; ++i) {
  device.update();
  assert(device.dwWidth==2400 && device.dwHeight==1080);
 }
 // A later native surface size change also updates the UI coordinate system.
 psDeviceMode.Width=1920; psDeviceMode.Height=1080;
 device.update(); assert(device.dwWidth==1920 && device.dwHeight==1080);
 // GLES still renders the complete frame at the requested size.
 window.flags=0; device.update();
 assert(device.dwWidth==960 && device.dwHeight==432);
 Core.Params="-android-render-scale 75";
 device.update(); assert(device.dwWidth==1440 && device.dwHeight==810);
 // Before Vulkan creation the scale continues to select its scene target.
 window.flags=SDL_WINDOW_VULKAN; device.b_is_Ready=false;
 device.update(); assert(device.dwWidth==1440 && device.dwHeight==810);
 device.b_is_Ready=true; device.update();
 assert(device.dwWidth==1920 && device.dwHeight==1080);
}
'''


def vulkan_fixture(source):
    start = source.index("VkExtent2D scaled_scene_extent(")
    end = source.index("uint32_t rain_shadow_target_size", start)
    android_start = source.index("VkExtent2D android_scene_extent(")
    android_end = source.index("ANativeWindow*", android_start)
    return r'''
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include "AndroidRenderSize.h"
struct VkExtent2D { uint32_t width, height; };
struct { const char* Params; } Core{};
uint32_t g_render_scale_percent = 50;
uint32_t effective_spatial_upscaler() { return 2; }
''' + source[start:end] + source[android_start:android_end] + r'''
int main() {
    const VkExtent2D display{2400, 1080};
    Core.Params = "-android-render-width 960 -android-render-height 432";
    auto scene = android_scene_extent(display);
    assert(scene.width == 960 && scene.height == 432);
    Core.Params = "-android-render-width 1800 -android-render-height 810";
    scene = android_scene_extent(display);
    assert(scene.width == 1800 && scene.height == 810);
    Core.Params = "-android-render-width 1200 -android-render-height 540 -android-render-auto";
    g_render_scale_percent = 75;
    scene = android_scene_extent(display);
    assert(scene.width == 1800 && scene.height == 810);
    g_render_scale_percent = 100;
    scene = android_scene_extent(display);
    assert(scene.width == 2400 && scene.height == 1080);
    g_render_scale_percent = 0;
    scene = android_scene_extent(display);
    assert(scene.width == 1200 && scene.height == 540);

    // The same launcher selection follows the surface after a display resize.
    g_render_scale_percent = 50;
    Core.Params = "-android-render-scale 75";
    assert(android_render_size_requested(Core.Params) && !android_render_size_is_auto(Core.Params));
    scene = android_scene_extent({2712, 1220});
    assert(scene.width == 2034 && scene.height == 914);
    scene = android_scene_extent(display);
    assert(scene.width == 1800 && scene.height == 810);
    Core.Params = "-android-render-scale 40";
    scene = android_scene_extent({2712, 1220});
    assert(scene.width == 1084 && scene.height == 488);
    Core.Params = "-android-render-scale 100";
    scene = android_scene_extent({2401, 1081});
    assert(scene.width == 2401 && scene.height == 1081);
    Core.Params = "-android-render-scale 50 -android-render-auto";
    assert(android_render_size_requested(Core.Params) && android_render_size_is_auto(Core.Params));
    g_render_scale_percent = 75;
    scene = android_scene_extent(display);
    assert(scene.width == 1800 && scene.height == 810);
    g_render_scale_percent = 0;
    scene = android_scene_extent(display);
    assert(scene.width == 1200 && scene.height == 540);
}
'''


class AndroidRenderSizeTest(unittest.TestCase):
    def test_vulkan_uses_launcher_extent_with_explicit_selection(self):
        compiler = shutil.which('g++')
        if not compiler:
            self.skipTest('g++ is required for the production sizing regression')
        source = (ROOT / 'src/Layers/xrRenderVK/VulkanGameDevice.cpp').read_text()
        with tempfile.TemporaryDirectory() as directory:
            cpp, exe = Path(directory) / 'vulkan_sizing.cpp', Path(directory) / 'vulkan_sizing.exe'
            cpp.write_text(vulkan_fixture(source))
            subprocess.run([compiler, '-std=c++17', '-I', str(ROOT / 'src/xrEngine'),
                            str(cpp), '-o', str(exe)], check=True)
            subprocess.run([str(exe)], check=True)

    def test_live_vulkan_window_updates_keep_native_ui_dimensions(self):
        compiler = shutil.which('g++')
        if not compiler:
            self.skipTest('g++ is required for the production sizing regression')
        source = (ROOT / 'src/xrEngine/Device_mode.cpp').read_text()
        with tempfile.TemporaryDirectory() as directory:
            cpp, exe = Path(directory) / 'sizing.cpp', Path(directory) / 'sizing.exe'
            cpp.write_text(fixture(source))
            command = [compiler, '-std=c++17', '-I', str(ROOT / 'src/xrEngine'), str(cpp), '-o', str(exe)]
            subprocess.run(command, check=True)
            subprocess.run([str(exe)], check=True)
            # The old implementation repeatedly replaced native UI dimensions
            # with scene dimensions; this must fail the same runtime assertions.
            old = source.replace(
                '    if (b_is_Ready && (SDL_GetWindowFlags(m_sdlWnd) & SDL_WINDOW_VULKAN))\n'
                '        return;\n', '', 1)
            self.assertNotEqual(old, source)
            cpp.write_text(fixture(old))
            subprocess.run(command, check=True)
            self.assertNotEqual(subprocess.run([str(exe)], capture_output=True).returncode, 0)


if __name__ == '__main__':
    unittest.main()
