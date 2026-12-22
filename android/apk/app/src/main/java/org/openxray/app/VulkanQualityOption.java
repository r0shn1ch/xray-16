package org.openxray.app;

import android.content.Context;

import java.util.Map;

enum VulkanQualityOption {
    RENDER_PATH("render-path", "r_vk_forward_plus", R.string.render_path, R.string.render_path_help, Impact.HIGH, range(0, 1, 1)),
    DETAIL_SHADOW_RADIUS("detail-shadow-radius", "r_vk_detail_shadow_radius", R.string.detail_shadow_radius, R.string.detail_shadow_radius_help, Impact.MEDIUM, range(0, 80, 10)),
    DOF("dof", "r2_dof_enable", R.string.dof, R.string.dof_help, Impact.HIGH, range(0, 1, 1)),
    BLOOM("bloom", "r_vk_bloom_intensity", R.string.bloom, R.string.bloom_help, Impact.MEDIUM, range(0, 100, 10)),
    MOTION_BLUR("motion-blur", "r_vk_motion_blur", R.string.motion_blur, R.string.motion_blur_help, Impact.HIGH, range(0, 100, 10)),
    UPSCALER("upscaler", "r_vk_upscaler", R.string.upscaler, R.string.upscaler_help, Impact.HIGH, range(0, 3, 1)),
    RAY_SHADOWS("ray-shadows", "r_vk_ray_shadows", R.string.ray_shadows, R.string.ray_shadows_help, Impact.HIGH, range(0, 1, 1)),
    RTGI("rtgi", "r_vk_rtgi_strength", R.string.rtgi, R.string.rtgi_help, Impact.HIGH, range(0, 100, 10)),
    HDR10("hdr10", "r_vk_hdr10", R.string.hdr10, R.string.hdr10_help, Impact.VARIABLE, range(0, 1, 1)),
    SUN_SHADOWS("sun-shadows", "r_vk_sun_shadows", R.string.sun_shadows, R.string.sun_shadows_help, Impact.HIGH, range(0, 1, 1)),
    POINT_SHADOWS("point-shadows", "r_vk_point_shadows", R.string.point_shadows, R.string.point_shadows_help, Impact.VARIABLE, range(0, 2, 1)),
    SPOT_SHADOWS("spot-shadows", "r_vk_spot_shadows", R.string.spot_shadows, R.string.spot_shadows_help, Impact.VARIABLE, range(0, 4, 1)),
    VIEW_DISTANCE("view-distance", "rs_vis_distance", R.string.view_distance, R.string.view_distance_help, Impact.HIGH, range(40, 150, 10)),
    WATER_WAVES("water-waves", "r_vk_water_waves", R.string.water_waves, R.string.water_waves_help, Impact.LOW, range(0, 1, 1)),
    GRASS("grass", "r__detail_radius", R.string.grass, R.string.grass_help, Impact.MEDIUM, range(0, 80, 10)),
    OCCLUSION("occlusion", "r_vk_ao_strength", R.string.occlusion, R.string.occlusion_help, Impact.MEDIUM, range(0, 200, 10)),
    AO_QUALITY("ao-quality", "r_vk_ao_quality", R.string.ao_quality, R.string.ao_quality_help, Impact.MEDIUM, range(0, 4, 1)),
    ANTIALIASING("antialiasing", "r_vk_aa", R.string.antialiasing, R.string.antialiasing_help, Impact.HIGH, range(0, 2, 1)),
    ANISOTROPY("anisotropy", "r__tf_aniso", R.string.anisotropy, R.string.anisotropy_help, Impact.MEDIUM, range(1, 16, 1)),
    VOLUMETRIC("volumetric", "r2_volumetric_lights", R.string.volumetric, R.string.volumetric_help, Impact.VARIABLE, range(0, 1, 1)),
    FRAME_GENERATION("frame-generation", "r_vk_frame_generation", R.string.frame_generation, R.string.frame_generation_help, Impact.HIGH, range(0, 1, 1));

    static final int PRESET = -1;
    static final int GAME = -2;

    enum Impact {
        LOW(R.string.impact_low, 0xff286137, 0xffa9d8a8),
        MEDIUM(R.string.impact_medium, 0xff8a4c00, 0xfff9c87d),
        HIGH(R.string.impact_high, 0xffa02b26, 0xffffac9d),
        VARIABLE(R.string.impact_variable, 0xff435a86, 0xffb7c8f2);

        final int label;
        private final int lightColor;
        private final int darkColor;

        Impact(int label, int lightColor, int darkColor) {
            this.label = label;
            this.lightColor = lightColor;
            this.darkColor = darkColor;
        }

        int color(boolean darkTheme) {
            return darkTheme ? darkColor : lightColor;
        }
    }

    private static final String[] UPSCALERS = {"Bilinear", "Cubic", "Temporal", "FSR 3.1"};
    static final int FSR = UPSCALERS.length - 1;
    private static final String[] AO_LEVELS = {"Auto", "Low", "Medium", "High", "Ultra"};
    final String key;
    final String command;
    final int title;
    final int description;
    final Impact impact;
    private final int[] values;

    VulkanQualityOption(String key, String command, int title, int description, Impact impact, int[] values) {
        this.key = key;
        this.command = command;
        this.title = title;
        this.description = description;
        this.impact = impact;
        this.values = values;
    }

    private static int[] range(int min, int max, int step) {
        int[] values = new int[(max - min) / step + 1];
        for (int i = 0; i < values.length; i++)
            values[i] = min + i * step;
        return values;
    }

    String preference() { return "vulkan_quality_" + key; }

    boolean supportsInheritedValues() { return this != RENDER_PATH; }

    int selection(int value) {
        if (!supportsInheritedValues())
            return value == 1 ? 1 : 0;
        if (value == GAME)
            return 0;
        for (int index = 0; index < values.length; ++index)
            if (values[index] == value)
                return index + 2;
        return 1;
    }

    int value(int selection) {
        if (!supportsInheritedValues())
            return selection == 0 ? 0 : 1;
        if (selection == 0)
            return GAME;
        return selection >= 2 && selection < values.length + 2 ? values[selection - 2] : PRESET;
    }

    String[] labels(Context context) {
        if (!supportsInheritedValues())
            return new String[]{label(context, 0), label(context, 1)};
        String[] result = new String[values.length + 2];
        result[0] = context.getString(R.string.as_in_game);
        result[1] = context.getString(R.string.as_in_preset);
        for (int i = 0; i < values.length; i++)
            result[i + 2] = label(context, values[i]);
        return result;
    }

    private boolean percentage() {
        return this == OCCLUSION || this == VIEW_DISTANCE || this == BLOOM || this == MOTION_BLUR || this == RTGI;
    }

    private int savedValue(String saved) {
        if (saved == null)
            return GAME;
        for (int value : values)
            if (consoleValue(value).equalsIgnoreCase(saved))
                return value;
        if (this == DOF || this == VOLUMETRIC || this == RAY_SHADOWS) {
            if ("0".equals(saved)) return 0;
            if ("1".equals(saved)) return 1;
        }
        if (percentage() || this == GRASS || this == DETAIL_SHADOW_RADIUS) {
            if (!saved.matches("[0-9]+(?:[.][0-9]*)?"))
                return GAME;
            float numeric = Float.parseFloat(saved);
            if (percentage())
                numeric *= 100;
            else if (saved.contains("."))
                return GAME;
            if (numeric >= values[0] && numeric <= values[values.length - 1])
                return Math.round(numeric);
        }
        return GAME;
    }

    String savedCommand(Map<String, String> values) {
        String saved = values.get(command);
        if (this == RTGI && saved != null) {
            String enabled = values.get("r_vk_rtgi");
            if (!"1".equals(enabled) && !"on".equalsIgnoreCase(enabled))
                return "0";
        }
        return saved;
    }

    String savedLabel(Context context, Map<String, String> values) {
        int value = savedValue(savedCommand(values));
        return value == GAME ? null : label(context, value);
    }

    private String label(Context context, int value) {
        switch (this) {
            case RENDER_PATH:
                return value == 0 ? "Deferred" : "Forward+";
            case DETAIL_SHADOW_RADIUS:
            case GRASS:
                return value == 0 ? context.getString(R.string.option_off) : context.getString(R.string.metres, value);
            case BLOOM:
            case MOTION_BLUR:
            case RTGI:
            case OCCLUSION:
                return value == 0 ? context.getString(R.string.option_off) : context.getString(R.string.percent, value);
            case VIEW_DISTANCE:
                return context.getString(R.string.percent, value);
            case POINT_SHADOWS:
            case SPOT_SHADOWS:
                return value == 0 ? context.getString(R.string.option_off) : Integer.toString(value);
            case ANISOTROPY:
                return value == 1 ? context.getString(R.string.option_off) : value + "×";
            case UPSCALER:
                return context.getResources().getStringArray(R.array.upscale_modes)[value];
            case ANTIALIASING:
                return value == 0 ? context.getString(R.string.option_off) : consoleValue(value);
            case AO_QUALITY:
                return context.getResources().getStringArray(R.array.ao_quality_levels)[value];
            default:
                return context.getString(value == 0 ? R.string.option_off : R.string.option_on);
        }
    }

    String consoleValue(int value) {
        switch (this) {
            case BLOOM:
            case MOTION_BLUR:
            case RTGI:
            case OCCLUSION:
            case VIEW_DISTANCE: return Float.toString(value / 100f);
            case UPSCALER: return UPSCALERS[value];
            case AO_QUALITY: return AO_LEVELS[value];
            case ANTIALIASING: return value == 0 ? "off" : value == 1 ? "FXAA" : "TAA";
            case RENDER_PATH:
            case HDR10:
            case DETAIL_SHADOW_RADIUS:
            case GRASS:
            case ANISOTROPY:
            case POINT_SHADOWS:
            case SPOT_SHADOWS:
                return Integer.toString(value);
            default: return value == 0 ? "off" : "on";
        }
    }

    boolean canRestoreAfterPreset(String saved) {
        return savedValue(saved) != GAME;
    }
}
