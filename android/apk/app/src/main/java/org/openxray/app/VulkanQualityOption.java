package org.openxray.app;

import android.content.Context;

import java.util.Map;
import java.util.Locale;

enum VulkanQualityOption {
    POINT_SHADOWS("point-shadows", "r_vk_point_shadows", R.string.point_shadows, R.string.point_shadows_help, Impact.HIGH, range(0, 2, 1)),
    SPOT_SHADOWS("spot-shadows", "r_vk_spot_shadows", R.string.spot_shadows, R.string.spot_shadows_help, Impact.HIGH, range(0, 4, 1)),
    VIEW_DISTANCE("view-distance", "rs_vis_distance", R.string.view_distance, R.string.view_distance_help, Impact.VARIABLE, range(40, 150, 10)),
    WATER_REFLECTIONS("water-reflections", "r_vk_water_reflections", R.string.water_reflections, R.string.water_reflections_help, Impact.HIGH, range(0, 1, 1)),
    WATER_WAVES("water-waves", "r_vk_water_waves", R.string.water_waves, R.string.water_waves_help, Impact.VARIABLE, range(0, 1, 1)),
    GRASS("grass", "r__detail_radius", R.string.grass, R.string.grass_help, Impact.MEDIUM, range(0, 80, 10)),
    OCCLUSION("occlusion", "r_vk_ao_strength", R.string.occlusion, R.string.occlusion_help, Impact.HIGH, range(0, 200, 10)),
    AO_QUALITY("ao-quality", "r_vk_ao_quality", R.string.ao_quality, R.string.ao_quality_help, Impact.HIGH, range(0, 4, 1)),
    ANTIALIASING("antialiasing", "r_vk_aa", R.string.antialiasing, R.string.antialiasing_help, Impact.VARIABLE, range(0, 2, 1)),
    ANISOTROPY("anisotropy", "r__tf_aniso", R.string.anisotropy, R.string.anisotropy_help, Impact.LOW, range(1, 16, 1)),
    VOLUMETRIC("volumetric", "r2_volumetric_lights", R.string.volumetric, R.string.volumetric_help, Impact.MEDIUM, range(0, 1, 1)),
    DIRECT_COMPOSITE("direct-composite", "r_vk_direct_composite", R.string.direct_composite, R.string.direct_composite_help, Impact.VARIABLE, range(0, 1, 1)),
    LEAN_COMPOSITE("lean-composite", "r_vk_composite_lean", R.string.lean_composite, R.string.lean_composite_help, Impact.VARIABLE, range(0, 1, 1)),
    LEVEL_INDIRECT_BATCH("level-indirect-batch", "r_vk_level_indirect_batch", R.string.indirect_batch, R.string.indirect_batch_help, Impact.VARIABLE, range(0, 1, 1)),
    FRAME_GENERATION("frame-generation", "r_vk_frame_generation", R.string.frame_generation, R.string.frame_generation_help, Impact.VARIABLE, range(0, 1, 1));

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

    boolean supportsInheritedValues() { return this != WATER_REFLECTIONS && this != WATER_WAVES; }

    int selection(int value) {
        if (!supportsInheritedValues())
            return value == 0 ? 0 : 1;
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

    String savedLabel(Context context, Map<String, String> values) {
        String saved = values.get(command);
        if (saved == null)
            return null;
        switch (this) {
            case ANTIALIASING:
            case AO_QUALITY:
                for (int value : this.values) {
                    if (consoleValue(value).equalsIgnoreCase(saved))
                        return label(context, value);
                }
                return null;
            case GRASS:
            case POINT_SHADOWS:
            case SPOT_SHADOWS:
            case ANISOTROPY:
            case OCCLUSION:
            case VIEW_DISTANCE:
                try {
                    float numeric = Float.parseFloat(saved);
                    if (this == OCCLUSION || this == VIEW_DISTANCE)
                        numeric *= 100;
                    int rounded = Math.round(numeric);
                    return Float.isFinite(numeric) && rounded >= this.values[0]
                            && rounded <= this.values[this.values.length - 1] ? label(context, rounded) : null;
                } catch (NumberFormatException ignored) {
                    return null;
                }
            default:
                switch (saved.toLowerCase(Locale.ROOT)) {
                    case "on":
                    case "1":
                        return label(context, 1);
                    case "off":
                    case "0":
                        return label(context, 0);
                    default:
                        return null;
                }
        }
    }

    private String label(Context context, int value) {
        switch (this) {
            case GRASS:
                return value == 0 ? context.getString(R.string.option_off) : context.getString(R.string.metres, value);
            case OCCLUSION:
                return value == 0 ? context.getString(R.string.option_off) : context.getString(R.string.percent, value);
            case VIEW_DISTANCE:
                return context.getString(R.string.percent, value);
            case WATER_REFLECTIONS:
                return context.getString(value == 0 ? R.string.water_reflections_basic : R.string.water_reflections_advanced);
            case POINT_SHADOWS:
            case SPOT_SHADOWS:
                return value == 0 ? context.getString(R.string.option_off) : Integer.toString(value);
            case ANISOTROPY:
                return value == 1 ? context.getString(R.string.option_off) : value + "×";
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
            case OCCLUSION:
            case VIEW_DISTANCE: return Float.toString(value / 100f);
            case WATER_REFLECTIONS: return value == 0 ? "basic" : "advanced";
            case AO_QUALITY: return AO_LEVELS[value];
            case ANTIALIASING: return value == 0 ? "off" : value == 1 ? "FXAA" : "TAA";
            case GRASS:
            case ANISOTROPY:
            case POINT_SHADOWS:
            case SPOT_SHADOWS:
                return Integer.toString(value);
            default: return value == 0 ? "off" : "on";
        }
    }

    boolean canRestoreAfterPreset(String saved) {
        if (saved == null)
            return false;
        if (this == VIEW_DISTANCE)
            return saved.matches("[0-9]+(?:\\.[0-9]*)?");
        return (this == GRASS || this == ANISOTROPY || this == POINT_SHADOWS || this == SPOT_SHADOWS)
                && saved.matches("[0-9]+");
    }
}
