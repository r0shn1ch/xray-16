# Vulkan graphics settings contract

DDS encodings and software texture fallback are described in
[the Vulkan texture contract](vulkan-textures.md).

Select `renderer renderer_vulkan` in the configuration passed to `-ltx`.
The desktop video menu and Android launcher expose Vulkan controls separately
from the game's quality preset. On Android the launcher loads the base
configuration, applies the selected preset and then applies individual
overrides. An option set to inherit the preset writes no override.

The renderer reads supported graphics values from the game's
`rspec_*.ltx` files. It supplies defaults for missing values and leaves audio,
physics, key bindings, rendering path and output size alone. The desktop menu
previews a preset before applying it, so individual changes made afterward
take precedence. All presets leave additional Vulkan effects disabled.
Existing options such as depth of field follow the selected game quality.

| Setting | Console value | Application point | Apply/persistence contract |
|---|---|---|---|
| Quality preset | `_preset` | Game quality values, texture and detail budgets, shadow budgets, ambient occlusion and light shafts | Apply changes and restart when prompted. Saved by `cfg_save` |
| Rendering path | `r_vk_forward_plus` | Selects Deferred or Forward+ independently of quality | Restart |
| Shadows | `r_vk_sun_shadows`, `r_vk_point_shadows`, `r_vk_spot_shadows`, `r_vk_detail_shadow_radius` | Sun shadow switch, local shadow budgets and foliage shadow distance | Zero disables the corresponding shadow contribution |
| Extra water waves | `r_vk_water_waves` | Enables the additional wave layer | Off in every preset |
| Ray-traced sun shadows | `r_vk_ray_shadows` | Requests hardware ray queries for sunlight on supported devices | Restart |
| Brightness / contrast / gamma | `rs_c_brightness`, `rs_c_contrast`, `rs_c_gamma` | Vulkan post-process constants | Live; saved by `cfg_save` |
| Visibility distance | `rs_vis_distance` | Environment far plane and particle distance | Next frame; saved by `cfg_save` |
| Texture quality | `texture_lod` | World-texture mip selection during upload; runtime changes stage replacement uploads for resident world textures and refresh material/color-map/weather/ray descriptors | Next safe resource refresh; saved by `cfg_save` |
| Anisotropic filtering | `r__tf_aniso` | Vulkan world sampler creation | Safe renderer reset; saved by `cfg_save` |
| Texture mip bias | `r_vk_texture_mip_bias`, `r1_tf_mipbias`, `r2_tf_mipbias` | World sampler LOD bias, clamped by the physical device; UI sampling keeps zero bias | Safe renderer reset; saved by `cfg_save` |
| Anti-aliasing | `r_vk_aa` | `off`, `FXAA`, or temporal color resolve (`TAA`); falls back to FXAA if temporal resources are unavailable | Next accepted frame; saved by `cfg_save` |
| Bloom strength, threshold, radius and soft knee | `r_vk_bloom_intensity`, `r_vk_bloom_threshold`, `r_vk_bloom_mip`, `r_vk_bloom_knee` | Vulkan scene postprocess; bright pass precedes downsampling and radius controls the upsample filter | Next gameplay frame; saved by `cfg_save` |
| Legacy bloom aliases | `r2_ls_bloom_threshold`, `r2_ls_bloom_kernel_scale`, `r2_ls_bloom_kernel_g`, `r2_ls_bloom_kernel_b`, `r2_ls_bloom_speed`, `r2_ls_bloom_fast` | Map legacy threshold and speed into the Vulkan bloom pass; kernel scale controls intensity, the two kernel values jointly adjust upsample radius, and `fast` selects five-tap upsampling | Next gameplay frame; saved by `cfg_save` |
| Tonemap adaptation rate | `r_vk_tonemap_adaptation`, `r2_tonemap_adaptation`, `r2_tonemap_lowlum` | GPU exposure from a trimmed log-luminance histogram; legacy aliases control adaptation speed and the luminance floor | Next gameplay frame; saved by `cfg_save` |
| Dynamic model detail and culling | `r__ssaDISCARD`, `r__geometry_lod`, `r2_ssa_lod_a` | Uses scene-resolution, FOV-adjusted screen-space area to discard tiny world models and select external `OGF_S_LODS` models for distant skeletons | Next gameplay frame; saved by `cfg_save` |
| Wallmark lifetime, fade and duplicate replacement | `r__wallmark_ttl` | Wallmarks fade in over their lifetime and consume TTL at one tenth speed while inside the camera frustum; a static mark with the same texture within 2 cm replaces the earlier mark | New wallmarks use the current value; saved by `cfg_save` |
| Ambient occlusion strength | `r_vk_ao_strength` | Screen-space depth/normal samples attenuate ambient and diffuse indirect light in both lighting paths; zero disables AO | Next gameplay frame; saved by `cfg_save` |
| Indirect ray lighting | `r_vk_rtgi`, `r_vk_rtgi_strength` | The switch requests ray tracing. Strength scales indirect light and zero skips the dispatch. Legacy profiles with only a strength keep the effect disabled | Restart after toggling. Strength applies on the next frame |
| Depth of field | `r2_dof_enable`, `r_vk_dof_strength` | Depth-aware blur before the 2D interface. Android can filter at scene resolution before spatial scaling | Next frame. Zero strength disables the blur |
| Depth of field focus distance (console) | `r_vk_dof_focus` | World-space distance in metres projected through the current view-projection matrix | Next gameplay frame; saved by `cfg_save` |
| Motion blur strength | `r_vk_motion_blur` | Samples current camera/object motion vectors along a depth-rejected, capped screen-space path; requires the motion-vector pass, and zero disables the extra samples | Next gameplay frame; saved by `cfg_save` |
| Sun shafts strength | `r_vk_sun_shafts_strength` | Additive screen-space rays from the projected sun, masked by copied scene depth; zero skips the pass | Next gameplay frame; saved by `cfg_save` |
| Upscaling | `r_vk_upscaler` | Bilinear, clamped cubic, experimental temporal reconstruction or Android/Vulkan FSR 3.1 when the scene is smaller than the presentation surface; UI remains native resolution | `vid_restart`; saved by `cfg_save` |
| Frame generation | `r_vk_frame_generation` | Requires FSR 3.1, compatible device queues and surface usage. Selecting a different upscaler turns interpolation off | `vid_restart`. Unsupported configurations keep rendering real frames |
| Experimental temporal upscaling launch override | `-vk-temporal-upscale` with `r_vk_aa TAA` | Allocates presentation-resolution TAA history when the scene is smaller; falls back to scene-resolution TAA if allocation fails | Launch flag |
| Volumetric local lights | `r2_volumetric_lights` | Enables scattering for lights marked volumetric; direct light remains when disabled | Next gameplay frame; saved by `cfg_save` |
| Rain-driven wet surfaces | `r3_dynamic_wet_surfaces`, `r3_dynamic_wet_surfaces_near`, `r3_dynamic_wet_surfaces_far`, `r3_dynamic_wet_surfaces_sm_res` | Vulkan samples the stabilized rain shadow map for wet darkening and surface response. Near/far and map resolution controls are available in the advanced menu; resolution changes rebuild rain-shadow targets after waiting for GPU work to finish | Toggle and falloff apply on the next frame; resolution rebuilds at render entry; saved by `cfg_save` |
| Detail density | `r__detail_density` | Detail instance grid spacing | Detail grid rebuild; saved by `cfg_save` |
| Detail distance | `r__detail_radius` | Per-frame detail preparation radius | Next frame; saved by `cfg_save` |
| Sun | `r2_sun` | Sun light intensity and shadow submission | Next frame; saved by `cfg_save` |
| NPC dynamic torches | `ai_use_torch_dynamic_lights` | AI inventory-owner torch light creation | Runtime game state; saved by `cfg_save` |
| Tessellation | `r4_enable_tessellation` | Tessellated level/model geometry selection during loading | Restart; saved by `cfg_save` |
| Always active / FPS limits | `rs_always_active`, `rs_fps_limit`, `rs_fps_limit_in_menu` | Shared engine scheduling | Runtime; saved by `cfg_save` |
| Resolution / window mode | `vid_mode`, `vid_window_mode` | Shared SDL device | Desktop only; launcher owns the Android render size |

GPU detail generation selects resident cells by range and frustum, then builds
an indirect generation dispatch and indirect instance draws without a CPU
counter readback. Empty selections clear stale placements. Each frame slot owns
its selection and dispatch buffers. Ground-triangle streaming and transparent
detail sorting still use the CPU; this does not complete the upstream grass
system, including its wind and interaction paths.

On Android, the launcher resolution selects the 3D scene size. The G-buffer,
world water/refraction targets and post-process input use that size, including
the 3D weapon HUD and world-space UI. The swapchain and engine UI coordinate
system use the native surface size. Ordinary 2D UI is drawn after scene
postprocessing, with its own native-size snapshot for UI distortion. Screenshot
readback includes that final UI and uses the presentation size. The Java touch
controls also use the Android display size.

Tonemapping and scene effects precede native 2D UI. Gamma, brightness and
contrast apply once to the completed scene and UI, after UI distortion and
before screenshot readback. Neutral display correction skips the extra copy
and draw. The shared color-policy review remains open; this rendering split
alone does not validate linear/sRGB behavior or the appearance of every menu,
video, font and UI distortion effect.

Minimum disables dynamic shadow budgets, grass detail, depth of field,
ambient occlusion, volumetric lights and additional post-processing.
Level meshes such as reeds remain visible. Render scale changes the pixel
count independently of the detail radius and the level's authored meshes.
