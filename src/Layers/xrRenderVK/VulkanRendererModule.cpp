#include "xrEngine/stdafx.h"
#include "xrCommon/xr_to_string.h"
#include "Include/xrRender/xrRender.h"
#include "VulkanProbe.h"
#include "VulkanLevelRender.h"
#include "VulkanGameDevice.h"
#include "VulkanRenderFactory.h"
#include "VulkanDrawUtils.h"
#include "VulkanDebugRender.h"
#include "VulkanSettings.h"
#include "xrCommon/xr_vector.h"
#include "xrCommon/xr_unordered_set.h"
#include "xrCommon/xr_allocator.h"
#include "xrCommon/xr_smart_pointers.h"
#if defined(XR_PLATFORM_ANDROID)
#    include "xrEngine/AndroidRenderSize.h"
#endif
#include "EngineParticleSource.h"
#include "GpuParticleTranslate.h"
#include "ParticleCatalog.h"
#include "ParticleVisual.h"
#include "ParticleSprite.h"
#include "xrParticles/psystem.h"
#include "xrEngine/XR_IOConsole.h"
#include "xrEngine/xr_ioc_cmd.h"
#include "xrEngine/editor_base.h"
#include <SDL.h>
#include <cstring>
#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cmath>
#include <charconv>
#include <filesystem>
#include <fstream>
#include <string_view>

namespace xray::render::vulkan
{
namespace
{
const xr_token AA_TOKENS[]{
    {   "off", 0 },
    {  "FXAA", 1 },
    {   "TAA", 2 },
    { nullptr, 0 }
};
const xr_token MSAA_TOKENS[]{
    {    "1x", 1 },
    {    "2x", 2 },
    {    "4x", 4 },
    {    "8x", 8 },
    { nullptr, 0 }
};
const xr_token ORIGINAL_MSAA_TOKENS[]{
    { "st_opt_off", 1 },
    {         "2x", 2 },
    {         "4x", 4 },
    {         "8x", 8 },
    {      nullptr, 0 }
};
const xr_token AO_MODES[]{
    { "disabled", 0 },
    {  "default", 1 },
    {     "hdao", 2 },
    {     "hbao", 3 },
    {    nullptr, 0 }
};
const xr_token AO_QUALITY_TOKENS[]{
    {   "Auto", AUTO_QUALITY },
    {    "off",           0 },
    {    "Low",           1 },
    { "Medium",           2 },
    {   "High",           3 },
    {  "Ultra",           4 },
    {  nullptr,           0 }
};
const xr_token EFFECT_QUALITY_TOKENS[]{
    {    "st_opt_off",           0 },
    {    "st_opt_low",           1 },
    { "st_opt_medium",           2 },
    {   "st_opt_high",           3 },
    {  "st_opt_ultra",           4 },
    {          "Auto", AUTO_QUALITY },
    {         nullptr,           0 }
};
const xr_token SUN_QUALITY_TOKENS[]{
    {    "st_opt_low", 0 },
    { "st_opt_medium", 1 },
    {   "st_opt_high", 2 },
    {         nullptr, 0 }
};
const xr_token SHADOW_SIZES[]{
    {  "Auto",    0 },
    {  "1024", 1024 },
    {  "1032", 1032 },
    {  "1536", 1536 },
    {  "2048", 2048 },
    {  "2560", 2560 },
    {  "3072", 3072 },
    {  "3584", 3584 },
    {  "4096", 4096 },
    { nullptr,    0 }
};

class VulkanTokenAlias : public CCC_Token
{
public:
    using CCC_Token::CCC_Token;

    void Save(IWriter*) override {}
};

class VulkanSsao final : public CCC_Token
{
public:
    VulkanSsao() : CCC_Token("r2_ssao", &g_ao_quality_id, EFFECT_QUALITY_TOKENS) {}

    void Execute(pcstr args) override
    {
        CCC_Token::Execute(args);
        if (!g_ao_quality_id)
            g_ao_strength = 0.f;
        else if (g_ao_strength <= 0.f)
            g_ao_strength = .75f;
    }
};

class VulkanAoStrength final : public CCC_Float
{
public:
    VulkanAoStrength() : CCC_Float("r_vk_ao_strength", &g_ao_strength, 0.f, 2.f) {}

    void Execute(pcstr args) override
    {
        CCC_Float::Execute(args);
        if (g_ao_strength > 0.f && !g_ao_quality_id)
            g_ao_quality_id = AUTO_QUALITY;
    }
};

class VulkanDofStrength final : public CCC_Float
{
public:
    VulkanDofStrength() : CCC_Float("r_vk_dof_strength", &g_dof_strength, 0.f, 1.f) {}

    void Execute(pcstr args) override
    {
        CCC_Float::Execute(args);
        g_dof_enabled = g_dof_strength > 0.f;
    }
};

class VulkanMsaaOption final : public VulkanTokenAlias
{
public:
    VulkanMsaaOption() : VulkanTokenAlias("r_vk_msaa", &g_gbuffer_msaa_samples, MSAA_TOKENS) {}

    void Execute(pcstr args) override
    {
        // Older user.ltx files saved the single-sample choice as "off".
        CCC_Token::Execute(xr_stricmp(args, "off") == 0 ? "1x" : args);
    }
};

const xr_token UPSCALE_TOKENS[]{
    { "Bilinear", 0 },
    {    "Cubic", 1 },
    { "Temporal", 2 },
    {  "FSR 3.1", 3 },
    {    nullptr, 0 }
};
const xr_token RENDER_SCALE_TOKENS[]{
    {  "Auto",   0 },
    {   "50%",  50 },
    {   "67%",  67 },
    {   "75%",  75 },
    {   "83%",  83 },
    {  "100%", 100 },
    { nullptr,   0 }
};
const xr_token OFF_ON_TOKENS[]{
    {   "off", 0 },
    {    "on", 1 },
    { nullptr, 0 }
};

class VulkanPreset final : public CCC_RenderPreset
{
public:
    explicit VulkanPreset(VulkanLevelRender& renderer) : CCC_RenderPreset("_preset", &g_quality_preset, QualityPresets), m_renderer(renderer) {}

    Values GetValues(u32 preset) const override
    {
        Values values;
        if (preset >= RENDER_QUALITIES.size())
            return values;

        const auto format = [](float value)
        {
            string32 text;
            xr_sprintf(text, "%g", value);
            return xr_string(text);
        };
        visit_vulkan_quality(preset, [&](pcstr name, auto&, auto value)
        {
            if (const auto* tokens = Console->GetXRToken(name))
                values[name] = get_token_name(tokens, static_cast<int>(value));
            else
                values[name] = format(static_cast<float>(value));
        });
        values["rs_vis_distance"] = format(std::min(1.f, .5f + .25f * preset));
        values["texture_lod"] = xr_to_string(std::max(0, 3 - static_cast<int>(preset)));

        if (!xr_FS || !FS.path_exist("$game_config$"))
            return values;
        string64 file;
        xr_sprintf(file, "rspec_%s.ltx", get_token_name(QualityPresets, preset));
        xr_strlwr(file);
        if (IReader* config = FS.r_open("$game_config$", file))
        {
            // Only import supported graphics settings. Legacy presets can
            // also contain physics, sound and renderer-specific commands.
            while (!config->eof())
            {
                string1024 line;
                string64 name, value;
                config->r_string(line, sizeof(line));
                if (std::sscanf(line, "%63s %63[^ \t;]", name, value) != 2)
                    continue;
                auto it = values.find(name);
                if (it == values.end() || it->first.compare(0, 5, "r_vk_") == 0)
                    continue;
                if (preset == 0 && it->first == "r3_dynamic_wet_surfaces")
                    continue;
                if (it->first == "r__detail_density" && std::atof(value) < .25)
                    it->second = "0.25";
                else
                    it->second = value;
            }
            FS.r_close(config);
        }
        return values;
    }

    void Execute(pcstr args) override
    {
        const unsigned previous_preset = g_quality_preset;
        const int previous_anisotropy = effective_texture_anisotropy();
        CCC_Token::Execute(args);
        if (get_token_id(QualityPresets, args) >= 0)
        {
            g_dof_strength = 0.f;
            g_ao_strength = 0.f;
            for (const auto& [name, value] : GetValues(g_quality_preset))
            {
                if (auto* command = Console->GetCommand(name.c_str()))
                    command->Execute(value.c_str());
            }
            if (g_quality_preset != previous_preset || effective_texture_anisotropy() != previous_anisotropy)
                m_renderer.request_graphics_settings_reset();
            const auto& quality = render_quality(g_quality_preset);
            Msg("[renderer-vulkan] quality preset=%s texture-limit=%u anisotropy=%d detail-distance=%d "
                "detail-spacing=%.3f detail-updates=%d point-shadows=%d spot-shadows=%d sun-span=%.0f "
                "ao-directions=%u sun-shaft-samples=%u",
                get_token_name(QualityPresets, g_quality_preset), quality.texture_limit, effective_texture_anisotropy(), g_detail_radius, g_detail_spacing,
                g_detail_update_cells, g_point_shadow_budget, g_spot_shadow_budget, quality.sun_span, PRESET_AO_DIRECTIONS[g_quality_preset],
                PRESET_SUN_SHAFT_SAMPLES[g_quality_preset]);
        }
    }

private:
    VulkanLevelRender& m_renderer;
};

class VulkanSceneOption final : public CCC_Token
{
public:
    VulkanSceneOption(pcstr name, u32* setting, const xr_token* choices, VulkanLevelRender& renderer) : CCC_Token(name, setting, choices), m_renderer(renderer)
    {}

    void Execute(pcstr args) override
    {
        const auto previous = *value;
        CCC_Token::Execute(args);
        if (previous == *value)
            return;
#if defined(XR_PLATFORM_ANDROID)
        if (value == &g_render_scale_percent && android_render_size_requested(Core.Params) && !android_render_size_is_auto(Core.Params))
            return;
#endif
        // Both the history extent and the FSR context are selected at scene creation.
        m_renderer.request_graphics_settings_reset();
    }

private:
    VulkanLevelRender& m_renderer;
};

class VulkanSamplerAnisotropy final : public CCC_Integer
{
public:
    explicit VulkanSamplerAnisotropy(VulkanLevelRender& renderer) : CCC_Integer("r__tf_aniso", &g_texture_anisotropy, 1, MAX_TEXTURE_ANISOTROPY), m_renderer(renderer) {}

    void Execute(pcstr args) override
    {
        const int previous = effective_texture_anisotropy();
        CCC_Integer::Execute(args);
        if (effective_texture_anisotropy() != previous)
            m_renderer.request_graphics_settings_reset();
    }

private:
    VulkanLevelRender& m_renderer;
};

class VulkanSamplerMipBias final : public CCC_Float
{
public:
    VulkanSamplerMipBias(pcstr name, VulkanLevelRender& renderer) : CCC_Float(name, &g_texture_mip_bias, -3.f, 3.f), m_renderer(renderer) {}

    void Execute(pcstr args) override
    {
        const float previous = g_texture_mip_bias;
        CCC_Float::Execute(args);
        if (g_texture_mip_bias != previous)
        {
            m_renderer.request_graphics_settings_reset();
        }
    }

private:
    VulkanLevelRender& m_renderer;
};

class VulkanDofValue final : public CCC_Float
{
    OptionalDofValue& m_setting;

public:
    VulkanDofValue(pcstr name, OptionalDofValue& setting, float low, float high) : CCC_Float(name, &setting.value, low, high), m_setting(setting) {}

    void Execute(pcstr args) override
    {
        char* end = nullptr;
        const float parsed = std::strtof(args, &end);
        if (end == args || !std::isfinite(parsed) || parsed < min || parsed > max)
            return InvalidSyntax();
        while (*end == ' ' || *end == '\t')
            ++end;
        if (*end)
            return InvalidSyntax();
        m_setting = { parsed, true };
    }

    void Save(IWriter* writer) override
    {
        if (m_setting.specified)
            CCC_Float::Save(writer);
    }
};

class VulkanLegacyBloomKernel final : public CCC_Float
{
public:
    enum class Parameter
    {
        KernelG,
        KernelB,
        KernelScale
    };

    VulkanLegacyBloomKernel(pcstr name, float* setting, float minimum, float maximum, Parameter parameter)
        : CCC_Float(name, setting, minimum, maximum), m_parameter(parameter)
    {}

    void Execute(pcstr args) override
    {
        CCC_Float::Execute(args);
        switch (m_parameter)
        {
        case Parameter::KernelG:
        case Parameter::KernelB:     g_bloom_mip = std::clamp(4.f * (g_legacy_bloom_kernel_g / 3.f) * (g_legacy_bloom_kernel_b / .7f), 1.f, 12.f); break;
        case Parameter::KernelScale: g_bloom_intensity = std::clamp(.2f * g_legacy_bloom_kernel_scale, 0.f, 2.f); break;
        }
    }

private:
    Parameter m_parameter;
};

class VulkanSwitch : public CCC_Integer
{
public:
    VulkanSwitch(pcstr name, int* state) : CCC_Integer(name, state, 0, 1) {}

    void Execute(pcstr args) override
    {
        if (!xr_stricmp(args, "on") || !xr_strcmp(args, "1"))
            *value = 1;
        else if (!xr_stricmp(args, "off") || !xr_strcmp(args, "0"))
            *value = 0;
        else
            InvalidSyntax();
    }
};

class VulkanDofSwitch final : public VulkanSwitch
{
public:
    VulkanDofSwitch() : VulkanSwitch("r2_dof_enable", &g_dof_enabled) {}

    void Execute(pcstr args) override
    {
        VulkanSwitch::Execute(args);
        if (!g_dof_enabled)
            g_dof_strength = 0.f;
        else if (g_dof_strength <= 0.f)
            g_dof_strength = 1.f;
    }
};

class VulkanSwitchAlias final : public VulkanSwitch
{
public:
    using VulkanSwitch::VulkanSwitch;

    void Save(IWriter*) override {}
};

class VulkanReadonlyState final : public CCC_Integer
{
public:
    VulkanReadonlyState(pcstr name, int* state) : CCC_Integer(name, state, 0, 1) {}

    void Execute(pcstr) override
    {
        InvalidSyntax();
    }

    void Save(IWriter*) override {}
};

class VulkanSceneResolution final : public IConsole_Command
{
public:
    explicit VulkanSceneResolution(VulkanLevelRender& renderer) : IConsole_Command("r_vk_scene_resolution"), m_renderer(renderer) {}

    void Execute(pcstr) override
    {
        InvalidSyntax();
    }

    void GetStatus(TStatus& status) override
    {
        const auto extent = m_renderer.scene_extent();
        if (extent.width && extent.height)
            xr_sprintf(status, "%ux%u", extent.width, extent.height);
        else
            status[0] = '\0';
    }

    void Save(IWriter*) override {}

private:
    VulkanLevelRender& m_renderer;
};

class VulkanScreenshotCommand final : public IConsole_Command
{
public:
    explicit VulkanScreenshotCommand(VulkanLevelRender& renderer) : IConsole_Command("screenshot"), m_renderer(renderer)
    {
        bEmptyArgsHandled = true;
    }

    void Execute(pcstr) override
    {
        m_renderer.Screenshot();
    }

private:
    VulkanLevelRender& m_renderer;
};

class VulkanBenchmarkCommand final : public IConsole_Command
{
public:
    explicit VulkanBenchmarkCommand(VulkanLevelRender& renderer) : IConsole_Command("r_vk_benchmark"), m_renderer(renderer) {}

    void Execute(pcstr args) override
    {
        if (!xr_strcmp(args, "cancel"))
        {
            m_renderer.interrupt_benchmark("cancelled by user");
            return;
        }
        u32 frames = 0;
        if (!VulkanFrameBenchmark::parse_frame_count(args, frames))
        {
            InvalidSyntax();
            return;
        }
        if (!m_renderer.start_benchmark(frames))
            Msg("! [renderer-vulkan] benchmark not armed: capture already active or device unavailable");
    }

    void Info(TInfo& info) override
    {
        xr_strcpy(info, "<1..36000 game frames> | cancel");
    }

private:
    VulkanLevelRender& m_renderer;
};

class VulkanSunShadowCommand final : public CCC_Token
{
public:
    explicit VulkanSunShadowCommand(VulkanLevelRender& renderer) : CCC_Token("r_vk_sun_shadows", &g_sun_shadows_enabled, OFF_ON_TOKENS), m_renderer(renderer) {}

    void Execute(pcstr args) override
    {
        const u32 previous = g_sun_shadows_enabled;
        CCC_Token::Execute(args);
        if (previous != g_sun_shadows_enabled)
        {
            m_renderer.interrupt_benchmark("sun shadow setting changed");
            Msg("[renderer-vulkan] sun shadow draws=%d", sun_shadow_draws_enabled(Core.Params));
        }
    }

private:
    VulkanLevelRender& m_renderer;
};

constexpr pcstr PARTICLE_EXPORT_NAME = "particles_edited";

bool particle_copy_filename(pcstr stem, xr_string& filename, xr_string& error)
{
    const std::string_view name(stem);
    if (name.empty() ||
        name.size() > 63 ||
        !std::all_of(name.begin(), name.end(),
            [](char c)
            {
                return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == '-';
            }))
    {
        error = "Use up to 63 lowercase letters, digits, underscores or hyphens for the copy name.";
        return false;
    }
    filename = xr_string(name) + ".xr";
    return true;
}

bool load_particle_document(xr_vector<u8>& library, xr_string& error, pcstr copy_stem = nullptr)
{
    xr_string filename = "particles.xr";
    if (copy_stem && !particle_copy_filename(copy_stem, filename, error))
        return false;
    string_path path;
    FS.update_path(path, copy_stem ? "$app_data_root$" : _game_data_, filename.c_str());
    if (copy_stem)
    {
        // Copies are created outside the game VFS. Read the current file and
        // length directly even when the VFS index still describes an old copy.
        convert_path_separators(path);
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        const auto length = file.tellg();
        if (length <= 0 || length > static_cast<std::streamoff>(EDITOR_LIBRARY_LIMIT))
        {
            error = xr_string("Could not open particle copy or its size is invalid: ") + path;
            return false;
        }
        xr_vector<u8> bytes(static_cast<size_t>(length));
        file.seekg(0);
        if (!file.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size())))
        {
            error = xr_string("Could not read particle copy: ") + path;
            return false;
        }
        IReader source(bytes.data(), bytes.size());
        return editable_particle_library_bytes(source, library, error);
    }
    IReader* source = FS.r_open(path);
    if (!source)
    {
        error = xr_string("Could not open particle library: ") + path;
        return false;
    }
    const bool loaded = editable_particle_library_bytes(*source, library, error);
    FS.r_close(source);
    return loaded;
}

bool export_particle_document(const xr_vector<u8>& library, xr_string& message, pcstr copy_stem = PARTICLE_EXPORT_NAME, bool replace_copy = false)
{
    xr_string filename;
    if (!particle_copy_filename(copy_stem, filename, message))
        return false;
    string_path path;
    FS.update_path(path, "$app_data_root$", filename.c_str());
    convert_path_separators(path);
    const xr_string output = replace_copy ? xr_string(path) + ".tmp" : path;
    FILE* file = std::fopen(output.c_str(), "wbx");
    if (!file)
    {
        const int error = errno;
        message = xr_string(error == EEXIST ? "Output already exists: " : "Could not create output: ") + output;
        return false;
    }
    const bool wrote = std::fwrite(library.data(), 1, library.size(), file) == library.size();
    const bool closed = std::fclose(file) == 0;
    if (!wrote || !closed)
    {
        std::remove(output.c_str());
        message = xr_string("incomplete particle export: ") + path;
        return false;
    }
    if (replace_copy)
    {
        std::error_code error;
        std::filesystem::rename(output, path, error);
        if (error)
        {
            std::remove(output.c_str());
            message = "Could not save particle copy: " + error.message();
            return false;
        }
    }
    message = xr_string("Exported particle library to ") + path;
    return true;
}

class VulkanParticleEditor final : public xray::editor::ide_tool
{
public:
    explicit VulkanParticleEditor(VulkanLevelRender& renderer) : m_renderer(renderer) {}

    pcstr tool_name() const override
    {
        return "Particle Editor";
    }

    void on_tool_frame() override
    {
        if (ImGui::Begin(tool_name(), &get_open_state(), get_default_window_flags()))
        {
            ImGui::InputText("Copy name", m_copy_name, sizeof(m_copy_name));
            ImGui::BeginDisabled(m_dirty);
            if (ImGui::Button("Open particles.xr"))
                open();
            ImGui::SameLine();
            if (ImGui::Button("Open copy"))
                open(m_copy_name);
            ImGui::EndDisabled();
            ImGui::SameLine();
            ImGui::BeginDisabled(m_library.empty());
            if (ImGui::Button("Export copy") && export_particle_document(m_library, m_message, m_copy_name))
            {
                m_saved_library = m_library;
                m_saved_copy_name = m_copy_name;
                m_dirty = false;
            }
            ImGui::EndDisabled();
            ImGui::SameLine();
            ImGui::BeginDisabled(!m_dirty || m_saved_copy_name.empty());
            if (ImGui::Button("Save opened copy"))
                save_copy();
            ImGui::EndDisabled();
            ImGui::SameLine();
            ImGui::BeginDisabled(!m_dirty);
            if (ImGui::Button("Discard draft changes"))
                discard_draft();
            ImGui::EndDisabled();
            if (!m_message.empty())
                ImGui::TextWrapped("%s", m_message.c_str());

            if (!m_catalog.effects.empty() || !m_catalog.groups.empty())
            {
                m_filter.Draw("Filter effects");
                if (ImGui::BeginListBox("##effects", ImVec2(-1.f, 180.f)))
                {
                    for (size_t i = 0; i < m_catalog.effects.size(); ++i)
                    {
                        const auto& effect = m_catalog.effects[i];
                        if (!m_filter.PassFilter(effect.name.c_str()))
                            continue;
                        ImGui::PushID(static_cast<int>(i));
                        if (ImGui::Selectable(effect.name.c_str(), m_selected == i))
                            select_effect(i);
                        ImGui::PopID();
                    }
                    for (size_t i = 0; i < m_catalog.groups.size(); ++i)
                    {
                        const auto& group = m_catalog.groups[i];
                        if (!m_filter.PassFilter(group.name.c_str()))
                            continue;
                        ImGui::PushID(&group);
                        const auto label = group.name + " (group)";
                        if (ImGui::Selectable(label.c_str(), m_selected_group == i))
                            select_group(i);
                        ImGui::PopID();
                    }
                    ImGui::EndListBox();
                }
                if (m_selected < m_catalog.effects.size())
                {
                    auto& effect = m_catalog.effects[m_selected];
                    const bool sprite = (effect.flags & 1u) != 0;
                    if (sprite)
                    {
                        ImGui::InputText("Sprite shader", m_shader, sizeof(m_shader));
                        ImGui::InputText("Sprite texture", m_texture, sizeof(m_texture));
                    }
                    const bool material_changed = sprite && (effect.shader != m_shader || effect.texture != m_texture);
                    ImGui::InputInt("Particle limit", &m_limit);
                    ImGui::Checkbox("Limit emission duration", &m_duration_enabled);
                    ImGui::BeginDisabled(!m_duration_enabled);
                    ImGui::InputFloat("Emission duration (s)", &m_duration, 0.1f, 1.f, "%.3f");
                    ImGui::EndDisabled();
                    const float duration = m_duration_enabled ? m_duration : -1.f;
                    ImGui::BeginDisabled(m_limit < 1 ||
                        m_limit > 65535 ||
                        (sprite && !m_texture[0]) ||
                        (m_duration_enabled && (!std::isfinite(m_duration) || m_duration < 0.f)) ||
                        (!material_changed && u32(m_limit) == effect.max_particles && duration == effect.time_limit));
                    if (ImGui::Button("Apply to draft"))
                    {
                        ParticleSpriteMaterial material{ m_shader, m_texture };
                        if (edit_particle_effect_limit(m_library, effect.name, static_cast<u32>(m_limit), m_message,
                                duration == effect.time_limit ? std::nullopt : std::optional<float>{ duration }, material_changed ? &material : nullptr))
                        {
                            effect.max_particles = static_cast<u32>(m_limit);
                            effect.time_limit = duration;
                            if (material_changed)
                            {
                                effect.shader = std::move(material.shader);
                                effect.texture = std::move(material.texture);
                            }
                            m_preview.reset();
                            m_dirty = true;
                            update_gpu_compatibility(effect);
                        }
                    }
                    ImGui::EndDisabled();
                    ImGui::InputText("New effect name", m_effect_copy_name, sizeof(m_effect_copy_name));
                    ImGui::BeginDisabled(!m_effect_copy_name[0]);
                    if (ImGui::Button("Duplicate effect"))
                    {
                        auto candidate = m_library;
                        if (duplicate_particle_effect(candidate, effect.name, m_effect_copy_name, m_message) && load_draft(candidate))
                        {
                            m_dirty = true;
                            // Copies are appended to the effect table.
                            select_effect(m_catalog.effects.size() - 1);
                            if (!m_filter.PassFilter(m_catalog.effects[m_selected].name.c_str()))
                                m_filter.Clear();
                            m_effect_copy_name[0] = '\0';
                            m_message = "Effect copied to draft";
                        }
                    }
                    ImGui::EndDisabled();
                    ImGui::SameLine();
                    if (ImGui::Button("Remove effect from draft"))
                    {
                        const auto name = m_catalog.effects[m_selected].name;
                        auto candidate = m_library;
                        if (remove_particle_effect(candidate, name, m_message) && load_draft(candidate))
                        {
                            m_removed_effect = name;
                            m_dirty = true;
                            m_message = "Effect removed from draft";
                        }
                    }
                    ImGui::TextWrapped("%s", m_gpu_compatibility.c_str());
                    draw_preview();
                }
                else if (m_selected_group < m_catalog.groups.size())
                {
                    draw_group_timing();
                    draw_preview();
                }
            }
        }
        ImGui::End();
        if (!get_open_state())
            m_preview.reset();
    }

private:
    void select_group(size_t index)
    {
        if (m_selected_group != index)
        {
            m_preview.reset();
            m_group_item = SIZE_MAX;
            m_adding_group_item = false;
            m_group_duration = std::max(0.f, m_catalog.groups[index].authored_time_limit);
        }
        m_selected = SIZE_MAX;
        m_selected_group = index;
    }

    void discard_draft()
    {
        const xr_string group_name = m_selected_group < m_catalog.groups.size() ? m_catalog.groups[m_selected_group].name : "";
        const xr_string effect_name = m_selected < m_catalog.effects.size() ? m_catalog.effects[m_selected].name : group_name.empty() ? m_removed_effect : "";
        if (!load_draft(m_saved_library))
            return;
        if (const auto* effect = effect_name.empty() ? nullptr : m_catalog.effect(effect_name))
        {
            select_effect(static_cast<size_t>(effect - m_catalog.effects.data()));
            if (!m_filter.PassFilter(effect->name.c_str()))
                m_filter.Clear();
        }
        else if (const auto* group = group_name.empty() ? nullptr : m_catalog.group(group_name))
        {
            select_group(static_cast<size_t>(group - m_catalog.groups.data()));
            if (!m_filter.PassFilter(group->name.c_str()))
                m_filter.Clear();
        }
        m_message = "Draft restored";
    }

    void select_effect(size_t index)
    {
        if (m_selected != index)
            m_preview.reset();
        m_selected_group = SIZE_MAX;
        m_selected = index;
        const auto& effect = m_catalog.effects[index];
        m_limit = static_cast<int>(effect.max_particles);
        m_duration_enabled = effect.time_limit >= 0.f;
        m_duration = m_duration_enabled ? effect.time_limit : 1.f;
        xr_strcpy(m_shader, effect.shader.c_str());
        xr_strcpy(m_texture, effect.texture.c_str());
        update_gpu_compatibility(effect);
    }

    void update_gpu_compatibility(const ParticleEffectDef& effect)
    {
        fg::GpuPapiProgram program{};
        xr_vector<fg::GpuPapiAction> actions;
        xr_string reason;
        if (TranslateGpuParticleDefinition(effect, program, actions, reason))
            m_gpu_compatibility = "Effect supports Vulkan GPU simulation";
        else
            m_gpu_compatibility = xr_string("Effect uses CPU simulation: ") + reason.c_str();
    }

    void choose_effect(pcstr label, xr_string& selected, bool allow_empty = false)
    {
        if (!ImGui::BeginCombo(label, selected.empty() ? "None" : selected.c_str()))
            return;
        if (allow_empty && ImGui::Selectable("None", selected.empty()))
            selected.clear();
        ImGuiListClipper clipper;
        clipper.Begin(static_cast<int>(m_catalog.effects.size()));
        while (clipper.Step())
        {
            for (int i = clipper.DisplayStart; i < clipper.DisplayEnd; ++i)
            {
                const auto& name = m_catalog.effects[i].name;
                ImGui::PushID(i);
                if (ImGui::Selectable(name.c_str(), selected == name))
                    selected = name;
                ImGui::PopID();
            }
        }
        ImGui::EndCombo();
    }

    void draw_group_timing()
    {
        auto& group = m_catalog.groups[m_selected_group];
        ImGui::Text("%zu effects", group.effects.size());
        ImGui::InputFloat("Group duration (s, 0 = automatic)", &m_group_duration, .1f, 1.f, "%.3f");
        ImGui::BeginDisabled(!std::isfinite(m_group_duration) || m_group_duration < 0.f || m_group_duration == std::max(0.f, group.authored_time_limit));
        if (ImGui::Button("Apply group duration") && edit_particle_group_duration(m_library, group.name, m_group_duration, m_message))
        {
            group.authored_time_limit = m_group_duration;
            m_preview.reset();
            m_dirty = true;
        }
        ImGui::EndDisabled();
        ImGui::BeginDisabled(m_catalog.effects.empty());
        if (ImGui::Button("New entry"))
        {
            m_adding_group_item = true;
            m_group_item = SIZE_MAX;
            m_group_effect = m_catalog.effects.front().name;
            m_group_begin = 0.f;
            m_group_end = 1.f;
        }
        ImGui::EndDisabled();
        pcstr selection = m_group_item < group.effects.size() ? group.effects[m_group_item].effect.c_str() : "Select an effect";
        if (ImGui::BeginCombo("Group effect", selection))
        {
            for (size_t i = 0; i < group.effects.size(); ++i)
            {
                const auto& item = group.effects[i];
                ImGui::PushID(&item);
                const auto label = xr_to_string(i + 1) + ". " + item.effect;
                if (ImGui::Selectable(label.c_str(), m_group_item == i))
                {
                    m_group_item = i;
                    m_adding_group_item = false;
                    m_group_begin = item.begin;
                    m_group_end = item.end;
                    m_group_effect = item.effect;
                    const xr_string* children[]{ &item.on_play, &item.on_birth, &item.on_dead };
                    for (size_t child = 0; child < m_group_children.size(); ++child)
                        m_group_children[child] = (item.flags & PARTICLE_GROUP_CHILD_FLAGS[child]) ? *children[child] : xr_string{};
                }
                ImGui::PopID();
            }
            ImGui::EndCombo();
        }
        if (!m_adding_group_item && m_group_item >= group.effects.size())
            return;
        choose_effect("Main effect", m_group_effect);
        ImGui::InputFloat("Start (s)", &m_group_begin, .1f, 1.f, "%.3f");
        ImGui::InputFloat("End (s)", &m_group_end, .1f, 1.f, "%.3f");
        if (m_adding_group_item)
        {
            ImGui::BeginDisabled(!std::isfinite(m_group_begin) || !std::isfinite(m_group_end) || m_group_begin < 0.f || m_group_end <= m_group_begin);
            if (ImGui::Button("Add entry to draft") && add_particle_group_item(m_library, group.name, m_group_effect, m_group_begin, m_group_end, m_message))
            {
                group.effects.push_back({ m_group_effect, {}, {}, {}, m_group_begin, m_group_end, 1u << 2 });
                m_group_item = group.effects.size() - 1;
                m_adding_group_item = false;
                m_preview.reset();
                m_dirty = true;
            }
            ImGui::EndDisabled();
            return;
        }
        const auto& item = group.effects[m_group_item];
        constexpr pcstr labels[]{ "Attached child", "On particle birth", "On particle death" };
        const xr_string* current[]{ &item.on_play, &item.on_birth, &item.on_dead };
        ParticleGroupChildEdits children;
        bool children_changed = false;
        for (size_t child = 0; child < children.size(); ++child)
        {
            choose_effect(labels[child], m_group_children[child], true);
            const bool enabled = (item.flags & PARTICLE_GROUP_CHILD_FLAGS[child]) != 0;
            if ((enabled && *current[child] != m_group_children[child]) || (!enabled && !m_group_children[child].empty()))
            {
                children[child] = m_group_children[child];
                children_changed = true;
            }
        }
        ImGui::BeginDisabled(!std::isfinite(m_group_begin) ||
            !std::isfinite(m_group_end) ||
            m_group_begin < 0.f ||
            m_group_end <= m_group_begin ||
            (!children_changed && m_group_begin == item.begin && m_group_end == item.end && m_group_effect == item.effect));
        if (ImGui::Button("Apply group edit to draft") &&
            edit_particle_group_item(m_library, group.name, m_group_item, m_group_begin, m_group_end, m_message, &m_group_effect, children))
        {
            auto& edited = m_catalog.groups[m_selected_group].effects[m_group_item];
            edited.begin = m_group_begin;
            edited.end = m_group_end;
            edited.effect = m_group_effect;
            xr_string* fields[]{ &edited.on_play, &edited.on_birth, &edited.on_dead };
            for (size_t child = 0; child < children.size(); ++child)
            {
                if (!children[child])
                    continue;
                *fields[child] = *children[child];
                const auto flag = PARTICLE_GROUP_CHILD_FLAGS[child];
                if (fields[child]->empty())
                    edited.flags &= ~flag;
                else
                    edited.flags |= flag;
            }
            m_preview.reset();
            m_dirty = true;
        }
        ImGui::EndDisabled();
        ImGui::SameLine();
        const bool duplicate = ImGui::Button("Duplicate entry");
        ImGui::SameLine();
        const bool remove = ImGui::Button("Remove entry");
        if ((duplicate || remove) &&
            change_particle_group_items(m_library, group.name, m_group_item,
                duplicate ? ParticleGroupItemOperation::Duplicate : ParticleGroupItemOperation::Remove, m_message))
        {
            if (duplicate)
            {
                const ParticleGroupItem copy = item;
                group.effects.insert(group.effects.begin() + m_group_item + 1, copy);
            }
            else
                group.effects.erase(group.effects.begin() + m_group_item);
            m_group_item = SIZE_MAX;
            m_preview.reset();
            m_dirty = true;
        }
    }

    void draw_preview()
    {
        const bool group = m_selected_group < m_catalog.groups.size();
        if (ImGui::Button("Play preview"))
        {
            auto catalog = std::allocate_shared<ParticleCatalog>(xr_allocator<ParticleCatalog>{});
            if (group)
            {
                // Read the serialized draft so group children see the same
                // flags and values as they will after opening the exported copy.
                if (parse_particle_catalog({ m_library.data(), m_library.size() }, *catalog, m_message))
                {
                    const auto* definition = catalog->group(m_catalog.groups[m_selected_group].name);
                    if (definition)
                        m_preview.reset(xr_new<VulkanParticleGroup>(catalog, *definition));
                }
            }
            else
            {
                catalog->effects.push_back(m_catalog.effects[m_selected]);
                m_preview.reset(xr_new<VulkanParticleEffect>(catalog, catalog->effects.front()));
            }
            if (m_preview)
                m_preview->Play();
            m_preview_texture_failures.clear();
        }
        ImGui::SameLine();
        ImGui::BeginDisabled(!m_preview);
        if (ImGui::Button("Stop preview"))
            m_preview.reset();
        ImGui::EndDisabled();
        if (!m_preview)
            return;

        const auto& io = ImGui::GetIO();
        m_preview->OnFrame(static_cast<u32>(std::clamp(io.DeltaTime * 1000.f, 0.f, 100.f)));
        const size_t total = m_preview->ParticlesCount();
        if (group)
            ImGui::Text("%zu particles", total);
        else
            ImGui::Text("%zu / %u particles", total, m_catalog.effects[m_selected].max_particles);
        if (!m_preview_texture_failures.empty())
            ImGui::TextDisabled("Preview texture unavailable");
        ImGui::SliderFloat("Preview zoom", &m_preview_zoom, 4.f, 128.f, "%.0f px/m", ImGuiSliderFlags_Logarithmic);
        const ImVec2 size(std::max(1.f, ImGui::GetContentRegionAvail().x), 180.f);
        ImGui::InvisibleButton("##particle_preview", size);
        const ImVec2 min = ImGui::GetItemRectMin();
        const ImVec2 max = ImGui::GetItemRectMax();
        const ImVec2 center((min.x + max.x) * .5f, (min.y + max.y) * .5f);
        auto* draw = ImGui::GetWindowDrawList();
        draw->AddRectFilled(min, max, ImGui::GetColorU32(ImGuiCol_FrameBg));
        draw->AddLine({ min.x, center.y }, { max.x, center.y }, ImGui::GetColorU32(ImGuiCol_Border));
        draw->AddLine({ center.x, min.y }, { center.x, max.y }, ImGui::GetColorU32(ImGuiCol_Border));
        draw->PushClipRect(min, max, true);
        const ImU32 color = ImGui::GetColorU32(ImGuiCol_Text);
        constexpr size_t max_preview_points = 4096;
        const size_t stride = std::max(size_t{ 1 }, (total + max_preview_points - 1) / max_preview_points);
        size_t sample_offset = 0;
        const auto draw_effect = [&](const VulkanParticleEffect& visual)
        {
            PAPI::Particle* particles = nullptr;
            u32 count = 0;
            visual.particles(particles, count);
            if (!particles || !count)
                return;
            const auto& effect = visual.definition();
            xrImTextureData texture{};
            if ((effect.flags & 1u) && m_preview_texture_failures.find(effect.texture) == m_preview_texture_failures.end())
            {
                texture = m_renderer.GetImGuiTextureId(effect.texture.c_str());
                if (texture.texture == ImTextureID_Invalid)
                    m_preview_texture_failures.insert(effect.texture);
            }
            draw_preview_particles(draw, min, max, center, color, effect, visual, texture.texture, particles, count, sample_offset, stride);
            sample_offset = (sample_offset + stride - count % stride) % stride;
        };
        if (group)
            static_cast<VulkanParticleGroup&>(*m_preview).visit_effects(draw_effect);
        else
            draw_effect(static_cast<VulkanParticleEffect&>(*m_preview));
        draw->PopClipRect();
    }

    void draw_preview_particles(ImDrawList* draw, ImVec2 min, ImVec2 max, ImVec2 center, ImU32 color, const ParticleEffectDef& effect,
        const VulkanParticleEffect& visual, ImTextureID texture, const PAPI::Particle* particles, u32 count, size_t sample_offset, size_t stride) const
    {
        for (size_t i = sample_offset; i < count; i += stride)
        {
            const auto& particle = particles[i];
            const auto pos = visual.particle_world_position(particle);
            const ImVec2 point(center.x + (pos.x - pos.z) * m_preview_zoom * .7071f, center.y - (pos.y - (pos.x + pos.z) * .35f) * m_preview_zoom);
            if (!std::isfinite(point.x) || !std::isfinite(point.y))
                continue;
            if (texture != ImTextureID_Invalid)
            {
                const float half_width = std::abs(particle.size.x) * m_preview_zoom * .5f;
                const float half_height = std::abs(particle.size.y) * m_preview_zoom * .5f;
                if (!std::isfinite(half_width) || !std::isfinite(half_height) || !std::isfinite(particle.rot.x))
                    continue;
                const auto [u, v] = particle_sprite_uv_origin(particle.frame, effect.frame_count, effect.frame_columns, effect.frame_size);
                ImVec2 positions[4], uvs[4];
                constexpr unsigned order[]{ 3, 2, 1, 0 };
                for (unsigned corner = 0; corner < 4; ++corner)
                {
                    const auto sprite = particle_sprite_corner(order[corner], half_width, half_height, particle.rot.x);
                    positions[corner] = { point.x + sprite.right, point.y - sprite.up };
                    uvs[corner] = { u + sprite.u * effect.frame_size[0], v + sprite.v * effect.frame_size[1] };
                }
                const u32 argb = particle.color;
                const ImU32 tint = IM_COL32((argb >> 16) & 255u, (argb >> 8) & 255u, argb & 255u, argb >> 24);
                draw->AddImageQuad(texture, positions[0], positions[1], positions[2], positions[3], uvs[0], uvs[1], uvs[2], uvs[3], tint);
            }
            else if (point.x >= min.x && point.x < max.x && point.y >= min.y && point.y < max.y)
                draw->AddRectFilled({ point.x - 1.f, point.y - 1.f }, { point.x + 1.f, point.y + 1.f }, color);
        }
    }

    void open(pcstr copy_stem = nullptr)
    {
        xr_vector<u8> bytes;
        if (load_particle_document(bytes, m_message, copy_stem) && load_draft(bytes))
        {
            m_saved_library = std::move(bytes);
            m_saved_copy_name = copy_stem ? copy_stem : "";
        }
    }

    void save_copy()
    {
        xr_vector<u8> current;
        if (!load_particle_document(current, m_message, m_saved_copy_name.c_str()))
            return;
        if (current != m_saved_library)
        {
            m_message = "The saved copy changed on disk. Export the draft under a new name.";
            return;
        }
        if (export_particle_document(m_library, m_message, m_saved_copy_name.c_str(), true))
        {
            m_saved_library = m_library;
            m_dirty = false;
        }
    }

    bool load_draft(const xr_vector<u8>& bytes)
    {
        ParticleCatalog catalog;
        if (!parse_particle_catalog({ bytes.data(), bytes.size() }, catalog, m_message))
            return false;
        m_library = bytes;
        m_catalog = std::move(catalog);
        m_selected = SIZE_MAX;
        m_selected_group = SIZE_MAX;
        m_removed_effect.clear();
        m_group_item = SIZE_MAX;
        m_adding_group_item = false;
        m_preview.reset();
        m_dirty = false;
        return true;
    }

    VulkanLevelRender& m_renderer;
    xr_vector<u8> m_library;
    xr_vector<u8> m_saved_library;
    xr_string m_saved_copy_name;
    xr_string m_removed_effect;
    ParticleCatalog m_catalog;
    xr_string m_message;
    xr_string m_gpu_compatibility;
    char m_copy_name[64]{ "particles_edited" };
    char m_effect_copy_name[256]{};
    char m_shader[256]{}, m_texture[256]{};
    ImGuiTextFilter m_filter;
    xr_unique_ptr<IParticleCustom> m_preview;
    xr_unordered_set<xr_string> m_preview_texture_failures;
    float m_preview_zoom{ 32.f };
    size_t m_selected{ SIZE_MAX };
    size_t m_selected_group{ SIZE_MAX };
    size_t m_group_item{ SIZE_MAX };
    bool m_adding_group_item{};
    xr_string m_group_effect;
    std::array<xr_string, 3> m_group_children;
    float m_group_begin{}, m_group_end{};
    float m_group_duration{};
    int m_limit{};
    float m_duration{ 1.f };
    bool m_duration_enabled{};
    bool m_dirty{};
};

class VulkanParticleLimitCommand final : public IConsole_Command
{
public:
    VulkanParticleLimitCommand() : IConsole_Command("r_vk_particle_export_limit") {}

    void Execute(pcstr args) override
    {
        const xr_string input(args);
        const auto end = input.find_last_not_of(" \t");
        const auto separator = end == xr_string::npos ? end : input.find_last_of(" \t", end);
        if (separator == xr_string::npos)
        {
            InvalidSyntax();
            return;
        }
        const auto name_end = separator ? input.find_last_not_of(" \t", separator - 1) : xr_string::npos;
        u32 limit{};
        const auto parsed = std::from_chars(input.data() + separator + 1, input.data() + end + 1, limit);
        if (name_end == xr_string::npos || parsed.ec != std::errc{} || parsed.ptr != input.data() + end + 1)
        {
            InvalidSyntax();
            return;
        }

        xr_vector<u8> library;
        xr_string error;
        if (!load_particle_document(library, error) ||
            !edit_particle_effect_limit(library, input.substr(0, name_end + 1), limit, error) ||
            !export_particle_document(library, error))
            Msg("! [renderer-vulkan] particle export failed: %s", error.c_str());
        else
            Msg("[renderer-vulkan] %s", error.c_str());
    }

    void Info(TInfo& info) override
    {
        xr_strcpy(info, "<effect name> <1..65535> (exports particles_edited.xr)");
    }
};

void register_vulkan_options(VulkanLevelRender& renderer)
{
    static VulkanScreenshotCommand screenshot(renderer);
    static VulkanBenchmarkCommand benchmark(renderer);
    static VulkanSunShadowCommand sun_shadows(renderer);
    static VulkanParticleLimitCommand particle_limit;
    Console->AddCommand(&screenshot);
    Console->AddCommand(&benchmark);
    Console->AddCommand(&sun_shadows);
    Console->AddCommand(&particle_limit);
    static VulkanPreset preset(renderer);
    static CCC_Token aa("r_vk_aa", &g_antialiasing, AA_TOKENS);
    static VulkanMsaaOption msaa;
    static CCC_Token game_msaa("r3_msaa", &g_gbuffer_msaa_samples, ORIGINAL_MSAA_TOKENS);
    static CCC_Token map_size("r2_smap_size", &g_sun_map_size, SHADOW_SIZES);
    static CCC_Token sun_filter("r2_sun_quality", &g_sun_quality, SUN_QUALITY_TOKENS);
    static CCC_Token ssao_mode("r2_ssao_mode", &g_ao_mode, AO_MODES);
    static VulkanSsao ssao;
    static CCC_Token shafts("r2_sun_shafts", &g_shaft_quality_id, EFFECT_QUALITY_TOKENS);
    static VulkanDofSwitch dof_switch;
    Console->AddCommand(&game_msaa);
    Console->AddCommand(&map_size);
    Console->AddCommand(&sun_filter);
    Console->AddCommand(&ssao_mode);
    Console->AddCommand(&ssao);
    Console->AddCommand(&shafts);
    Console->AddCommand(&dof_switch);
    static VulkanSceneOption upscaler("r_vk_upscaler", &g_spatial_upscaler, UPSCALE_TOKENS, renderer);
    static VulkanSceneOption render_scale("r_vk_render_scale", &g_render_scale_percent, RENDER_SCALE_TOKENS, renderer);
    static VulkanSceneResolution scene_resolution(renderer);
    static CCC_Token frame_generation_option("r_vk_frame_generation", &g_frame_generation, OFF_ON_TOKENS);
    Console->AddCommand(&aa);
    Console->AddCommand(&msaa);
    Console->AddCommand(&upscaler);
    Console->AddCommand(&render_scale);
    Console->AddCommand(&scene_resolution);
    Console->AddCommand(&frame_generation_option);
    static CCC_Token water_waves("r_vk_water_waves", &g_water_waves_enabled, OFF_ON_TOKENS);
    Console->AddCommand(&water_waves);
    static CCC_Float detail_time("r_vk_detail_prepare_ms", &g_detail_prepare_ms, 0.1f, 20.f);
    Console->AddCommand(&detail_time);
    static CCC_Integer light_grid("r_vk_light_grid", &g_use_light_grid, 0, 1);
    Console->AddCommand(&light_grid);
    static CCC_Integer forward_plus("r_vk_forward_plus", &g_use_forward_plus, 0, 1);
    Console->AddCommand(&forward_plus);
    static VulkanSwitch steep_parallax_switch("r2_steep_parallax", &g_steep_parallax);
    static VulkanSwitchAlias old_steep_parallax("r_vk_steep_parallax", &g_steep_parallax);
    static VulkanSwitch detail_bump_switch("r2_detail_bump", &g_detail_bump);
    static VulkanSwitch volume_switch("r3_volumetric_smoke", &g_volumetric_smoke);
    Console->AddCommand(&volume_switch);
    static VulkanSwitch soft_particles_switch("r2_soft_particles", &g_soft_particles);
    Console->AddCommand(&detail_bump_switch);
    Console->AddCommand(&soft_particles_switch);
    static VulkanSwitch soft_water_switch("r2_soft_water", &g_soft_water);
    Console->AddCommand(&steep_parallax_switch);
    Console->AddCommand(&old_steep_parallax);
    Console->AddCommand(&soft_water_switch);
    static VulkanSwitch wet_surfaces_switch("r3_dynamic_wet_surfaces", &g_dynamic_wet_surfaces);
    static CCC_Float wet_surfaces_near("r3_dynamic_wet_surfaces_near", &g_dynamic_wet_surfaces_near, 5.f, 70.f);
    static CCC_Float wet_surfaces_far("r3_dynamic_wet_surfaces_far", &g_dynamic_wet_surfaces_far, 20.f, 100.f);
    static CCC_Integer wet_surfaces_resolution("r3_dynamic_wet_surfaces_sm_res", &g_dynamic_wet_surfaces_resolution, 64, 2048);
    Console->AddCommand(&wet_surfaces_switch);
    Console->AddCommand(&wet_surfaces_near);
    Console->AddCommand(&wet_surfaces_far);
    Console->AddCommand(&wet_surfaces_resolution);
    static CCC_Integer detail_shadows("r_vk_detail_shadow_radius", &g_detail_shadow_radius, 0, MAX_DETAIL_RADIUS);
    static CCC_Integer detail_updates("r_vk_detail_update_cells", &g_detail_update_cells, 1, 256);
    static CCC_Integer point_shadows("r_vk_point_shadows", &g_point_shadow_budget, 0, 2);
    static CCC_Integer spot_shadows("r_vk_spot_shadows", &g_spot_shadow_budget, 0, 4);
    static CCC_Integer ros_rays("r_vk_ros_ray_budget", &g_ros_ray_budget, 0, 2048);
    static CCC_Float sky_scale("r2_dhemi_sky_scale", &g_hemi_sky_scale, 0.f, 100.f);
    static CCC_Float light_scale("r2_dhemi_light_scale", &g_hemi_light_scale, 0.f, 100.f);
    static CCC_Float light_flow("r2_dhemi_light_flow", &g_hemi_light_flow, 0.f, 1.f);
    static CCC_Float smooth("r2_dhemi_smooth", &g_hemi_smooth, 0.f, 10.f);
    static CCC_Float detail_density("r__detail_density", &g_detail_spacing, .25f, 1.f);
    static VulkanSwitch tessellation("r4_enable_tessellation", &g_tessellation_enabled);
    static VulkanSwitch legacy_lights("r2_allow_r1_lights", &g_legacy_level_lights);
    static VulkanSamplerAnisotropy anisotropy(renderer);
    static VulkanSamplerMipBias mip_bias("r_vk_texture_mip_bias", renderer);
    static VulkanSamplerMipBias r1_mip_bias("r1_tf_mipbias", renderer);
    static VulkanSamplerMipBias r2_mip_bias("r2_tf_mipbias", renderer);
    static CCC_Integer details("r__detail_radius", &g_detail_radius, 0, MAX_DETAIL_RADIUS);
    static CCC_Float discard_small_objects("r__ssaDISCARD", &g_ssa_discard, 0.f, 20.f);
    static CCC_Float geometry_lod("r__geometry_lod", &g_geometry_lod_scale, .1f, 2.f);
    static CCC_Float skeleton_lod("r2_ssa_lod_a", &g_skeleton_lod_threshold, 16.f, 96.f);
    static CCC_Float ambient("r2_sun_lumscale_amb", &g_ambient_scale, 0.f, 3.f);
    static CCC_Float hemisphere("r2_sun_lumscale_hemi", &g_hemisphere_scale, 0.f, 3.f);
    static CCC_Float sun("r2_sun_lumscale", &g_sun_scale, 0.f, 3.f);
    static CCC_Float light_distance("r2_slight_fade", &g_light_fade, .2f, 1.f);
    static CCC_Float shadow_quality("r2_ls_squality", &g_local_shadow_quality, .5f, 1.f);
    Console->AddCommand(&light_distance);
    Console->AddCommand(&shadow_quality);
    static VulkanSwitch sun_switch("r2_sun", &g_sun_enabled);
    static VulkanSwitch volumetric_switch("r2_volumetric_lights", &g_volumetric_lights_enabled);
    static VulkanSwitch tone_switch("r2_tonemap", &g_tonemap_enabled);
    static VulkanSwitch level_bindless_submission("r_vk_level_bindless_indirect", &g_level_bindless_indirect);
    static VulkanSwitch level_bindless_stable("r_vk_level_bindless_stable_records", &g_level_bindless_stable_records);
    static CCC_Float tone_gray("r2_tonemap_middlegray", &g_tonemap_middlegray, 0.f, 2.f);
    static CCC_Float tone_amount("r2_tonemap_amount", &g_tonemap_amount, 0.f, 1.f);
    static CCC_Float tone_adaptation("r_vk_tonemap_adaptation", &g_tonemap_adaptation_speed, 0.f, 20.f);
    static CCC_Float legacy_tone_adaptation("r2_tonemap_adaptation", &g_tonemap_adaptation_speed, .01f, 10.f);
    static CCC_Float legacy_tone_lowlum("r2_tonemap_lowlum", &g_tonemap_low_luminance, .0001f, 1.f);
    static CCC_Float wallmark_lifetime("r__wallmark_ttl", &g_wallmark_ttl, 1.f, 600.f);
    static CCC_Float bloom_strength("r_vk_bloom_intensity", &g_bloom_intensity, 0.f, 2.f);
    static CCC_Integer hdr10_output("r_vk_hdr10", &g_hdr10_enabled, 0, 1);
    static CCC_Float hdr_paper_white("r_vk_hdr_paper_white", &g_hdr_paper_white_nits, 80.f, 1000.f);
    static CCC_Float hdr_peak("r_vk_hdr_peak", &g_hdr_peak_nits, 80.f, 10000.f);
    static CCC_Float hdr_black("r_vk_hdr_black", &g_hdr_black_nits, 0.f, 10.f);
    static CCC_Integer hdr_pattern("r_vk_hdr_calibration_pattern", &g_hdr_calibration_pattern, 0, 1);
    static CCC_Float bloom_cutoff("r_vk_bloom_threshold", &g_bloom_threshold, 0.f, 4.f);
    static CCC_Float bloom_radius("r_vk_bloom_mip", &g_bloom_mip, 1.f, 12.f);
    static CCC_Float bloom_softness("r_vk_bloom_knee", &g_bloom_knee, 0.f, 2.f);
    static CCC_Float legacy_bloom_cutoff("r2_ls_bloom_threshold", &g_legacy_bloom_threshold, 0.f, 1.f);
    static VulkanLegacyBloomKernel legacy_bloom_scale("r2_ls_bloom_kernel_scale", &g_legacy_bloom_kernel_scale, .5f, 2.f,
        VulkanLegacyBloomKernel::Parameter::KernelScale);
    static VulkanLegacyBloomKernel legacy_bloom_g("r2_ls_bloom_kernel_g", &g_legacy_bloom_kernel_g, 1.f, 7.f, VulkanLegacyBloomKernel::Parameter::KernelG);
    static VulkanLegacyBloomKernel legacy_bloom_b("r2_ls_bloom_kernel_b", &g_legacy_bloom_kernel_b, .01f, 1.f, VulkanLegacyBloomKernel::Parameter::KernelB);
    static CCC_Float legacy_bloom_speed_command("r2_ls_bloom_speed", &g_legacy_bloom_speed, 0.f, 100.f);
    static VulkanSwitch legacy_bloom_fast("r2_ls_bloom_fast", &g_bloom_fast);
    static VulkanAoStrength ao;
    static VulkanTokenAlias ao_quality("r_vk_ao_quality", &g_ao_quality_id, AO_QUALITY_TOKENS);
    static VulkanDofStrength dof;
    static CCC_Float focus("r_vk_dof_focus", &g_dof_focus, .2f, 100.f);
    static CCC_Float motion_blur("r_vk_motion_blur", &g_motion_blur_strength, 0.f, 1.f);
    static CCC_Float sun_shafts("r_vk_sun_shafts_strength", &g_sun_shafts_strength, 0.f, 1.f);
    static VulkanTokenAlias sun_shafts_quality("r_vk_sun_shafts_quality", &g_shaft_quality_id, AO_QUALITY_TOKENS);
    static VulkanSwitch ray_shadows("r_vk_ray_shadows", &g_ray_shadows_enabled);
    static VulkanSwitch rtgi_switch("r_vk_rtgi", &g_rtgi_enabled);
    static CCC_Float rtgi("r_vk_rtgi_strength", &g_rtgi_strength, 0.f, 2.f);
    static VulkanReadonlyState rtgi_support("r_vk_rtgi_available", &g_rtgi_available);
    static VulkanReadonlyState frame_generation_support("r_vk_frame_generation_available", &g_frame_generation_available);
    static VulkanReadonlyState hdr10_support("r_vk_hdr10_available", &g_hdr10_output_available);
    // Launch arguments provide initial defaults. Rebinding the renderer must
    // preserve settings already loaded from the config or changed in the UI.
    static bool launch_settings_applied = false;
    if (!launch_settings_applied)
    {
        set_vulkan_quality(DEFAULT_VULKAN_QUALITY);
        apply_vulkan_launch_settings(Core.Params);
        launch_settings_applied = true;
    }
    IConsole_Command* options[]{ &point_shadows, &spot_shadows, &ros_rays, &sky_scale, &light_scale, &light_flow, &smooth };
    for (auto* option : options)
        Console->AddCommand(option);
    Console->AddCommand(&preset);
    Console->AddCommand(&ao);
    if (vulkan_detailed_diagnostics())
    {
        class LightingDepthIO final : public CCC_Integer
        {
        public:
            LightingDepthIO() : CCC_Integer("r_vk_skip_lighting_depth_io", &g_skip_unused_lighting_depth_io, 0, 1) {}

            void Save(IWriter*) override {}
        };

        static LightingDepthIO lighting_depth_io;
        Console->AddCommand(&lighting_depth_io);
    }
    Console->AddCommand(&ao_quality);
    static VulkanDofValue kernel("r2_dof_kernel", g_dof_kernel, 0.f, 10.f);
    static VulkanDofValue sky_distance("r2_dof_sky", g_dof_sky, -10000.f, 10000.f);
    Console->AddCommand(&kernel);
    Console->AddCommand(&sky_distance);
    Console->AddCommand(&dof);
    Console->AddCommand(&motion_blur);
    Console->AddCommand(&sun_shafts);
    Console->AddCommand(&sun_shafts_quality);
    Console->AddCommand(&ray_shadows);
    Console->AddCommand(&rtgi_switch);
    Console->AddCommand(&rtgi);
    Console->AddCommand(&rtgi_support);
    Console->AddCommand(&frame_generation_support);
    Console->AddCommand(&hdr10_support);
    Console->AddCommand(&focus);
    Console->AddCommand(&details);
    Console->AddCommand(&discard_small_objects);
    Console->AddCommand(&geometry_lod);
    Console->AddCommand(&skeleton_lod);
    Console->AddCommand(&detail_density);
    Console->AddCommand(&tessellation);
    Console->AddCommand(&legacy_lights);
    Console->AddCommand(&anisotropy);
    Console->AddCommand(&mip_bias);
    Console->AddCommand(&r1_mip_bias);
    Console->AddCommand(&r2_mip_bias);
    Console->AddCommand(&detail_shadows);
    Console->AddCommand(&detail_updates);
    Console->AddCommand(&ambient);
    Console->AddCommand(&hemisphere);
    Console->AddCommand(&sun);
    Console->AddCommand(&sun_switch);
    Console->AddCommand(&volumetric_switch);
    Console->AddCommand(&tone_switch);
    Console->AddCommand(&level_bindless_submission);
    Console->AddCommand(&level_bindless_stable);
    Console->AddCommand(&tone_gray);
    Console->AddCommand(&tone_amount);
    Console->AddCommand(&tone_adaptation);
    Console->AddCommand(&legacy_tone_adaptation);
    Console->AddCommand(&legacy_tone_lowlum);
    Console->AddCommand(&wallmark_lifetime);
    Console->AddCommand(&bloom_strength);
    Console->AddCommand(&hdr10_output);
    Console->AddCommand(&hdr_paper_white);
    Console->AddCommand(&hdr_peak);
    Console->AddCommand(&hdr_black);
    Console->AddCommand(&hdr_pattern);
    Console->AddCommand(&bloom_cutoff);
    Console->AddCommand(&bloom_radius);
    Console->AddCommand(&bloom_softness);
    Console->AddCommand(&legacy_bloom_cutoff);
    Console->AddCommand(&legacy_bloom_scale);
    Console->AddCommand(&legacy_bloom_g);
    Console->AddCommand(&legacy_bloom_b);
    Console->AddCommand(&legacy_bloom_speed_command);
    Console->AddCommand(&legacy_bloom_fast);
}

class VulkanRendererModule final : public RendererModule
{
    xr_vector<std::pair<pcstr, int>> m_modes;
    bool m_probe_attempted{};
    bool m_loader_available{};
    xr_string m_probe_error;
    VulkanGameDevice m_device;
    VulkanLevelRender m_renderer{ m_device };
    VulkanRenderFactory m_factory{ m_device };
    VulkanDrawUtils m_draw_utils{ m_device };
    xr_unique_ptr<VulkanParticleEditor> m_particle_editor;
#ifdef DEBUG
    VulkanDebugRender m_debug_render{ m_device };
#endif

public:
    const xr_vector<std::pair<pcstr, int>>& ObtainSupportedModes() override
    {
        if (!m_probe_attempted)
        {
            if (std::strstr(Core.Params, "-vk_validation"))
                SDL_setenv("XRAY_VK_VALIDATION", "1", 1);
            m_probe_attempted = true;
            m_loader_available = probe_vulkan_loader(m_probe_error);
            if (m_loader_available)
            {
                m_modes.emplace_back("renderer_vulkan", 7);
            }
            else
            {
                Msg("! [renderer-vulkan] unavailable: %s", m_probe_error.c_str());
            }
        }
        return m_modes;
    }

    bool CheckGameRequirements() override
    {
        if (!m_probe_attempted)
            ObtainSupportedModes();
        if (!m_loader_available)
            return false;
        // The Vulkan game path owns its model/material resources and does not
        // instantiate the GLES CResourceManager. Check the VFS assets before
        // selecting a Vulkan SDL window; an incomplete install may use GLES
        // in auto mode, while an explicit request will report the failure.
        constexpr pcstr required[]{ "vk\\level_opaque.vs", "vk\\level_opaque.ps", "vk\\object_opaque.vs", "vk\\object_opaque.ps", "vk\\level_cutout.vs",
            "vk\\level_cutout.ps", "vk\\object_cutout.vs", "vk\\object_cutout.ps", "vk\\object_blended.vs", "vk\\object_blended.ps", "vk\\skinned_blended.ps",
            "vk\\hud_blended.ps", "vk\\hud_model_set_set.ps", "vk\\object_double_sided.vs", "vk\\object_double_sided.ps", "vk\\tree_opaque.vs", "vk\\progressive_opaque.vs",
            "vk\\skinned_1.vs", "vk\\skinned_2.vs", "vk\\skinned_3.vs", "vk\\skinned_4.vs", "vk\\hud_skinned_1.vs", "vk\\hud_skinned_2.vs",
            "vk\\hud_skinned_3.vs", "vk\\hud_skinned_4.vs" };
        for (pcstr name : required)
        {
            string_path path;
            if (!FS.exist(path, "$game_shaders$", name, ".spv"))
            {
                Msg("! [renderer-vulkan] missing gameplay shader: %s.spv", name);
                return false;
            }
            IReader* reader = FS.r_open(path);
            const size_t length = xr_strlen(name);
            const u32 stage = length >= 3 && name[length - 2] == 'v' ? 0u : 4u;
            const bool valid = reader && has_spirv_entry(reader->pointer(), reader->length(), stage, "main");
            if (reader)
                FS.r_close(reader);
            if (!valid)
            {
                Msg("! [renderer-vulkan] invalid gameplay shader stage/entry: %s.spv", name);
                return false;
            }
        }
        return true;
    }

    void SetupEnv(pcstr mode) override
    {
        R_ASSERT2(mode && xr_strcmp(mode, "renderer_vulkan") == 0, "Vulkan module received another renderer mode");
        R_ASSERT2(!GEnv.Render || GEnv.Render == &m_renderer, "Another renderer is still bound to GEnv");
        GEnv.Render = &m_renderer;
        register_vulkan_options(m_renderer);
        m_particle_editor = xr_make_unique<VulkanParticleEditor>(m_renderer);
        Msg("[renderer-vulkan] module.selected mode=%s", mode);
        GEnv.RenderFactory = &m_factory;
        GEnv.UIRender = &m_device.ui();
        GEnv.DU = &m_draw_utils;
#ifdef DEBUG
        GEnv.DRender = &m_debug_render;
#endif
    }

    void ClearEnv() override
    {
        if (GEnv.Render != &m_renderer)
            return;
        m_particle_editor.reset();
        m_renderer.Destroy();
        GEnv.DRender = nullptr;
        GEnv.DU = nullptr;
        GEnv.UIRender = nullptr;
        GEnv.RenderFactory = nullptr;
        GEnv.Render = nullptr;
    }
};
} // namespace

RendererModule* GetRendererModule()
{
    // xrCore's logging lock can be destroyed before global renderer objects.
    // The engine explicitly calls ClearEnv during renderer shutdown; keep the
    // module alive until process exit instead of running its destructor after
    // xrCore's static teardown and logging through an invalid lock.
    alignas(VulkanRendererModule) static unsigned char storage[sizeof(VulkanRendererModule)];
    static auto* module = ::new (storage) VulkanRendererModule();
    return module;
}
} // namespace xray::render::vulkan
