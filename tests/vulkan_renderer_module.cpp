#include "xrEngine/stdafx.h"
#include "xrCommon/xr_string.h"
#include "Include/xrRender/xrRender.h"
#include "src/Layers/xrRenderVK/VulkanLevelRender.h"
#include "src/Layers/xrRenderVK/VulkanRenderFactory.h"
#include "src/Layers/xrRenderVK/VulkanUIRender.h"
#include "src/Layers/xrRenderVK/VulkanDrawUtils.h"
#include "src/Layers/xrRenderVK/VulkanDebugRender.h"
#include "src/Layers/xrRenderVK/VulkanEnvironmentRender.h"
#include "src/Layers/xrRenderVK/VulkanImGuiRender.h"
#include "src/Layers/xrRenderVK/ResourceIssueCounter.h"
#include "Include/xrRender/RenderFactory.h"
#include "xrEngine/XR_IOConsole.h"
#include "xrEngine/xr_ioc_cmd.h"

#ifdef NDEBUG
#    undef NDEBUG // Keep ABI-compatible Release headers, then enable test assertions.
#endif
#include <cassert>
#include <array>
#include <cmath>
#include <new>

static void check_camera_frustum()
{
    using xray::render::vulkan::VulkanLevelRender;
    // Heap contents must not decide whether a tracer can query the camera
    // before its first update. Static renderer instances can conceal this.
    alignas(VulkanLevelRender) std::array<unsigned char, sizeof(VulkanLevelRender)> storage;
    storage.fill(0xa5);
    auto* renderer = new (storage.data()) VulkanLevelRender;
    IRender& render = *renderer;
    assert(render.ViewBase.p_count == 0);
    Fvector inside, outside, far_sphere;
    inside.set(0.f, 0.f, .5f);
    outside.set(2.f, 0.f, .5f);
    far_sphere.set(0.f, 0.f, 2.f);
    assert(render.ViewBase.testSphere_dirty(outside, .05f));

    const Fmatrix saved_transform = Device.mFullTransform;
    Device.mFullTransform.identity();
    render.OnCameraUpdated();
    assert(render.ViewBase.p_count == 5);
    assert(render.ViewBase.testSphere_dirty(inside, .05f));
    assert(!render.ViewBase.testSphere_dirty(outside, .05f));
    assert(!render.ViewBase.testSphere_dirty(far_sphere, .05f));

    Fmatrix view, project;
    view.translate(-10.f, 0.f, 0.f);
    project.identity();
    render.SetCacheXform(view, project);
    assert(!render.ViewBase.testSphere_dirty(inside, .05f));
    Fvector moved;
    moved.set(10.f, 0.f, .5f);
    assert(render.ViewBase.testSphere_dirty(moved, .05f));

    Fbox box;
    box.vMin.set(9.9f, -.1f, .4f);
    box.vMax.set(10.1f, .1f, .6f);
    assert(render.occ_visible(box));
    box.vMin.set(-.1f, -.1f, .4f);
    box.vMax.set(.1f, .1f, .6f);
    assert(!render.occ_visible(box));

    // A camera callback must replace a previously cached transform.
    render.OnCameraUpdated();
    assert(render.ViewBase.testSphere_dirty(inside, .05f));
    assert(!render.ViewBase.testSphere_dirty(moved, .05f));
    Device.mFullTransform = saved_transform;
    renderer->~VulkanLevelRender();
}

namespace xray::render::vulkan
{
RendererModule* GetRendererModule();
}

static void check_module()
{
    // SetupEnv registers renderer commands in the engine-owned console.
    CConsole console;
    Console = &console;
    {
        xray::render::vulkan::VulkanLight light;
        assert(light.snapshot().indirect);
        light.set_indirect(false);
        assert(!light.snapshot().indirect);
        light.set_indirect(true);
        light.set_volumetric(true);
        light.set_volumetric_quality(.75f);
        light.set_volumetric_intensity(1.5f);
        light.set_volumetric_distance(2.f);
        const auto snapshot = light.snapshot();
        assert(snapshot.indirect && snapshot.volumetric);
        assert(snapshot.volumetric_quality == .75f && snapshot.volumetric_intensity == 1.5f && snapshot.volumetric_distance == 2.f);
        light.set_volumetric_intensity(-1.f);
        assert(light.snapshot().volumetric_intensity == 0.f);
        assert(snapshot.volumetric_intensity == 1.5f); // A queued snapshot owns its values.
    }
    {
        xray::render::vulkan::ResourceIssueCounter issues;
        const xr_string source = "file=$level$/level.geom visual=2 material=7 shader='mod\\plain' reason=missing TEXCOORD1";
        assert(issues.record(source));
        assert(!issues.record(source) && !issues.record(source));
        assert(issues.record("file=other.ogf reason=unsupported vertex format"));
        unsigned reports = 0;
        issues.report_repeats(
            [&](const xr_string& context, uint64_t count)
            {
                assert(context == source && count == 3);
                ++reports;
            });
        assert(reports == 1);
        issues.clear(); // Asset reload starts a new diagnostic generation.
        assert(issues.record(source));
    }
    {
        xray::render::vulkan::VulkanEnvironmentRender::Library groups;
        assert(groups.particles_group_begin() == groups.particles_group_end());
        xray::render::vulkan::ParticleCatalog catalog;
        catalog.groups.push_back({ "mod\\arbitrary_one", 0, 1.f, {} });
        catalog.groups.push_back({ "mod\\arbitrary_two", 0, 2.f, {} });
        groups.assign(std::move(catalog));
        auto cursor = groups.particles_group_begin();
        assert(cursor && cursor != groups.particles_group_end());
        assert(groups.particles_group_id(**cursor) == "mod\\arbitrary_one");
        groups.particles_group_next(cursor);
        assert(cursor != groups.particles_group_end());
        assert(groups.particles_group_id(**cursor) == "mod\\arbitrary_two");
        groups.particles_group_next(cursor);
        assert(cursor == groups.particles_group_end());
        groups.particles_group_next(cursor); // One-past-end stays one-past-end.
        assert(cursor == groups.particles_group_end());
        const particles_systems::PS::CPGDef* foreign_entry = nullptr;
        const particles_systems::PS::CPGDef* const* foreign = &foreign_entry;
        groups.particles_group_next(foreign);
        assert(foreign == &foreign_entry); // A foreign iterator is never advanced.
        xr_vector<shared_str> ids;
        groups.particles_group_ids(ids);
        assert(ids.size() == 2 && ids[0] == "mod\\arbitrary_one" && ids[1] == "mod\\arbitrary_two");
        xray::render::vulkan::ParticleCatalog replacement;
        replacement.groups.push_back({ "mod\\replacement", 0, 3.f, {} });
        groups.assign(std::move(replacement));
        ids.clear();
        groups.particles_group_ids(ids);
        assert(ids.size() == 1 && ids[0] == "mod\\replacement");
        groups.clear();
        assert(groups.particles_group_begin() == groups.particles_group_end());
        groups.particles_group_next(cursor); // A former generation cannot be dereferenced.
        assert(cursor != groups.particles_group_begin());
    }
    auto* module = xray::render::vulkan::GetRendererModule();
    char* saved_params = Core.Params;
    char launch_params[] = "-vk-anisotropy 2";
    Core.Params = launch_params;
    for (int i = 0; i < 2; ++i)
    {
        module->SetupEnv("renderer_vulkan");
        assert(std::strcmp(console.GetToken("r_vk_sun_shadows"), "on") == 0);
        console.Execute("r_vk_sun_shadows off");
        assert(std::strcmp(console.GetToken("r_vk_sun_shadows"), "off") == 0);
        console.Execute("r_vk_sun_shadows on");
        assert(std::strcmp(console.GetToken("r_vk_sun_shadows"), "on") == 0);
        int aniso_min = 0, aniso_max = 0;
        assert(console.GetInteger("r__tf_aniso", aniso_min, aniso_max) == (i == 0 ? 2 : 12));
        console.Execute("r__tf_aniso 12");
        if (i == 0)
        {
            CMemoryWriter omitted;
            for (auto name : { "r2_dof_kernel", "r2_dof_sky" })
            {
                auto* command = console.GetCommand(name);
                assert(command);
                command->Save(&omitted);
            }
            assert(omitted.size() == 0);
            // Exercise the same Save/GetStatus and Execute path as user.ltx,
            // including a token containing whitespace.
            const char* selected[]{ "r2_dof_kernel 0", "r2_dof_sky -3.25", "r_vk_aa TAA", "r_vk_msaa 4x", "r_vk_render_scale 67%", "r_vk_upscaler FSR 3.1",
                "r_vk_ao_strength 0.35", "r_vk_dof_strength 0.45", "r_vk_sun_shafts_strength 0.55", "r2_volumetric_lights off" };
            const char* names[]{ "r2_dof_kernel", "r2_dof_sky", "r_vk_aa", "r3_msaa", "r_vk_render_scale", "r_vk_upscaler", "r_vk_ao_strength",
                "r_vk_dof_strength", "r_vk_sun_shafts_strength", "r2_volumetric_lights" };
            for (const auto* value : selected)
                console.Execute(value);
            CMemoryWriter config;
            for (const auto* name : names)
            {
                auto* command = console.GetCommand(name);
                assert(command);
                command->Save(&config);
            }
            const char* changed[]{ "r2_dof_kernel 5", "r2_dof_sky 30", "r_vk_aa off", "r_vk_msaa 1x", "r_vk_render_scale 100%", "r_vk_upscaler Bilinear",
                "r_vk_ao_strength 0", "r_vk_dof_strength 0", "r_vk_sun_shafts_strength 0", "r2_volumetric_lights on" };
            for (const auto* value : changed)
                console.Execute(value);
            IReader lines(config.pointer(), config.size());
            string1024 line;
            while (!lines.eof())
            {
                lines.r_string(line, sizeof(line));
                console.Execute(line);
            }
            assert(std::strcmp(console.GetToken("r_vk_aa"), "TAA") == 0);
            assert(std::strcmp(console.GetToken("r_vk_msaa"), "4x") == 0);
            assert(std::strcmp(console.GetToken("r_vk_render_scale"), "67%") == 0);
            assert(std::strcmp(console.GetToken("r_vk_upscaler"), "FSR 3.1") == 0);
            float lo = 0.f, hi = 0.f;
            assert(console.GetFloat("r2_dof_kernel", lo, hi) == 0.f);
            assert(console.GetFloat("r2_dof_sky", lo, hi) == -3.25f);
            assert(std::abs(console.GetFloat("r_vk_ao_strength", lo, hi) - .35f) < .001f);
            assert(std::abs(console.GetFloat("r_vk_dof_strength", lo, hi) - .45f) < .001f);
            assert(std::abs(console.GetFloat("r_vk_sun_shafts_strength", lo, hi) - .55f) < .001f);
            assert(!console.GetBool("r2_volumetric_lights"));
            assert(console.GetBool("r2_dof_enable"));
            console.Execute("r2_dof_enable off");
            assert(console.GetFloat("r_vk_dof_strength", lo, hi) == 0.f);
            console.Execute("r2_dof_enable on");
            assert(console.GetFloat("r_vk_dof_strength", lo, hi) > 0.f);
            console.Execute("r3_msaa 8x");
            assert(std::strcmp(console.GetToken("r_vk_msaa"), "8x") == 0);
            console.Execute("r3_msaa st_opt_off");
            assert(std::strcmp(console.GetToken("r_vk_msaa"), "1x") == 0);
            console.Execute("r2_smap_size 1536");
            assert(std::strcmp(console.GetToken("r2_smap_size"), "1536") == 0);
            console.Execute("r2_ssao st_opt_high");
            assert(std::strcmp(console.GetToken("r_vk_ao_quality"), "High") == 0);
            console.Execute("r_vk_ao_quality Ultra");
            assert(std::strcmp(console.GetToken("r2_ssao"), "st_opt_ultra") == 0);
            console.Execute("r2_sun_shafts st_opt_off");
            assert(std::strcmp(console.GetToken("r_vk_sun_shafts_quality"), "off") == 0);
        }
        if (i == 1)
        {
            // Legacy user.ltx is loaded before the Android launcher overrides.
            console.Execute("_preset High");
            console.Execute("r_vk_forward_plus 1");
            console.Execute("r_vk_water_waves on");
            console.Execute("r_vk_upscaler FSR 3.1");
            console.Execute("r_vk_frame_generation on");
            console.Execute("r_vk_aa FXAA");
            console.Execute("r_vk_ray_shadows 1");
            console.Execute("r_vk_rtgi 1");
            console.Execute("r_vk_rtgi_strength 0.7");
            console.Execute("r_vk_detail_shadow_radius 60");
            console.Execute("r_vk_motion_blur 0.5");
            console.Execute("r_vk_bloom_intensity 0.14");
            console.Execute("r4_enable_tessellation on");
            assert(console.GetBool("r2_dof_enable"));

            auto* preset = dynamic_cast<CCC_RenderPreset*>(console.GetCommand("_preset"));
            assert(preset && preset->GetValues(5).empty());
            for (u32 level = 0; level < 5; ++level)
            {
                const auto preview = preset->GetValues(level);
                assert(preview.at("r_vk_upscaler") == "Bilinear");
                assert(preview.at("r_vk_frame_generation") == "off");
                assert(preview.at("r_vk_water_waves") == "off");
                assert(preview.at("r_vk_aa") == "off");
                assert(preview.at("r_vk_detail_shadow_radius") == "0");
                assert(preview.at("r_vk_rtgi") == "0");
                assert(preview.at("r_vk_rtgi_strength") == "1");
                assert(preview.at("r_vk_ray_shadows") == "0");
                assert(preview.at("r_vk_bloom_intensity") == "0");
                assert(preview.at("r_vk_motion_blur") == "0");
            }
            assert(console.GetBool("r2_dof_enable"));
            assert(std::strcmp(console.GetToken("r_vk_aa"), "FXAA") == 0);
            console.Execute("_preset Minimum");
            assert(console.GetBool("r_vk_forward_plus"));
            for (auto name : { "r2_detail_bump", "r2_steep_parallax", "r2_soft_particles", "r2_soft_water", "r3_volumetric_smoke",
                     "r4_enable_tessellation", "r2_volumetric_lights", "r2_dof_enable", "r_vk_ray_shadows", "r_vk_rtgi" })
                assert(console.GetCommand(name) && !console.GetBool(name));
            for (auto name : { "r_vk_sun_shadows", "r_vk_frame_generation", "r_vk_water_waves", "r_vk_aa" })
                assert(std::strcmp(console.GetToken(name), "off") == 0);
            for (auto name : { "r_vk_point_shadows", "r_vk_spot_shadows", "r__detail_radius", "r_vk_detail_shadow_radius" })
                assert(console.GetInteger(name, aniso_min, aniso_max) == 0);
            float lo{}, hi{};
            console.Execute("r_vk_rtgi_strength 1.");
            assert(!console.GetBool("r_vk_rtgi"));
            for (auto name : { "r_vk_ao_strength", "r_vk_dof_strength", "r_vk_bloom_intensity", "r_vk_motion_blur" })
                assert(console.GetFloat(name, lo, hi) == 0.f);
            assert(std::strcmp(console.GetToken("r_vk_upscaler"), "Bilinear") == 0);
            assert(console.GetInteger("r__tf_aniso", aniso_min, aniso_max) == 1);
            console.Execute("r2_dof_enable on");
            assert(console.GetFloat("r_vk_dof_strength", lo, hi) > 0.f);
            console.Execute("r_vk_ao_strength 0.5");
            assert(std::strcmp(console.GetToken("r2_ssao"), "Auto") == 0);
        }
        console.Execute("r_vk_upscaler Cubic");
        assert(std::strcmp(console.GetToken("r_vk_upscaler"), "Cubic") == 0);
        console.Execute("r_vk_upscaler Temporal");
        assert(std::strcmp(console.GetToken("r_vk_upscaler"), "Temporal") == 0);
        console.Execute("r_vk_upscaler Bilinear");
        assert(std::strcmp(console.GetToken("r_vk_upscaler"), "Bilinear") == 0);
        int switch_min = 0, switch_max = 0;
        console.Execute("r2_volumetric_lights off");
        assert(console.GetInteger("r2_volumetric_lights", switch_min, switch_max) == 0);
        console.Execute("r2_volumetric_lights on");
        assert(console.GetInteger("r2_volumetric_lights", switch_min, switch_max) == 1);
        assert(switch_min == 0 && switch_max == 1);
        float min_strength = 0.f, max_strength = 0.f;
        console.Execute("r_vk_rtgi_strength 0.25");
        assert(std::abs(console.GetFloat("r_vk_rtgi_strength", min_strength, max_strength) - .25f) < .001f);
        assert(min_strength == 0.f && max_strength == 2.f);
        console.Execute("r_vk_rtgi_strength 0");
        assert(console.GetFloat("r_vk_rtgi_strength", min_strength, max_strength) == 0.f);
        console.Execute("r_vk_rtgi_strength 1");
        int min_available = 0, max_available = 0;
        assert(console.GetInteger("r_vk_rtgi_available", min_available, max_available) == 0);
        console.Execute("r_vk_rtgi_available 1");
        assert(console.GetInteger("r_vk_rtgi_available", min_available, max_available) == 0);
        assert(dynamic_cast<xray::render::vulkan::VulkanLevelRender*>(GEnv.Render));
        assert(dynamic_cast<xray::render::vulkan::VulkanRenderFactory*>(GEnv.RenderFactory));
        auto* environment = GEnv.RenderFactory->CreateEnvironmentRender();
        auto& groups = environment->particles_systems_library();
        assert(groups.particles_group_begin() == groups.particles_group_end());
        xr_vector<shared_str> ids;
        groups.particles_group_ids(ids);
        assert(ids.empty());
        GEnv.RenderFactory->DestroyEnvironmentRender(environment);
        auto* imgui = GEnv.RenderFactory->CreateImGuiRender();
        ImGuiContext* context = ImGui::CreateContext();
        imgui->OnDeviceCreate(context);
        imgui->OnDeviceResetBegin();
        imgui->OnDeviceResetEnd();
        assert(ImGui::GetCurrentContext() == context);
        assert((ImGui::GetIO().BackendFlags & ImGuiBackendFlags_RendererHasTextures) != 0);
        imgui->OnDeviceDestroy();
        GEnv.RenderFactory->DestroyImGuiRender(imgui);
        ImGui::DestroyContext(context);
        assert(dynamic_cast<xray::render::vulkan::VulkanDrawUtils*>(GEnv.DU));
        assert(dynamic_cast<xray::render::vulkan::VulkanUIRender*>(GEnv.UIRender));
        u32 flags = SDL_WINDOW_HIDDEN | SDL_WINDOW_RESIZABLE;
        GEnv.Render->ObtainRequiredWindowFlags(flags);
        assert((flags & SDL_WINDOW_VULKAN) && !(flags & SDL_WINDOW_OPENGL));
#ifdef DEBUG
        assert(dynamic_cast<xray::render::vulkan::VulkanDebugRender*>(GEnv.DRender));
#endif
        module->ClearEnv();
        assert(!GEnv.Render && !GEnv.RenderFactory && !GEnv.DU && !GEnv.UIRender && !GEnv.DRender);
    }
    Core.Params = saved_params;
    Console = nullptr;
}

int main()
{
    Core.Initialize("vulkan_renderer_module_test", nullptr, false);
    check_camera_frustum();
    check_module();
    Core._destroy();
}
