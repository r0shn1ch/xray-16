package org.openxray.app;

import java.io.File;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.io.BufferedReader;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.InputStreamReader;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

final class LauncherGameConfig {
    private static final String CONFIG = "launcher-session";
    private LauncherGameConfig() {}

    static String[] prepare(File root, int profile, String preset, String language,
                            Map<VulkanQualityOption, Integer> settings, String[] arguments) throws IOException {
        boolean needsConfig = !preset.isEmpty() || !language.isEmpty();
        for (VulkanQualityOption option : settings.keySet())
            needsConfig |= settings.get(option) >= 0;
        if (!needsConfig)
            return arguments;

        File appData = new File(root, "_appdata_");
        String base = baseConfigName(arguments);
        List<String> result = new ArrayList<>();
        for (int i = 0; i < arguments.length; i++) {
            if (arguments[i].equals("-ltx"))
                i++; // Skip the filename already validated by baseConfigName.
            else
                result.add(arguments[i]);
        }

        File saved = baseConfig(root, base);
        Map<String, String> savedOptions = readOptions(saved);

        StringBuilder text = new StringBuilder();
        if (saved.isFile())
            text.append("cfg_load ").append(base).append('\n');
        if (!preset.isEmpty())
            text.append("_preset ").append(preset).append('\n');
        boolean generation = Integer.valueOf(1).equals(settings.get(VulkanQualityOption.FRAME_GENERATION));
        for (VulkanQualityOption option : VulkanQualityOption.values()) {
            int value = option == VulkanQualityOption.UPSCALER && generation ? VulkanQualityOption.FSR
                    : settings.getOrDefault(option, VulkanQualityOption.PRESET);
            String setting;
            if (value >= 0)
                setting = option.consoleValue(value);
            else if (value == VulkanQualityOption.GAME && !preset.isEmpty()) {
                setting = option.savedCommand(savedOptions);
                if (!option.canRestoreAfterPreset(setting))
                    continue;
            } else
                continue;
            if (option == VulkanQualityOption.RTGI)
                text.append("r_vk_rtgi ").append(Float.parseFloat(setting) > 0 ? "on" : "off").append('\n');
            text.append(option.command).append(' ').append(setting).append('\n');
        }
        if (!language.isEmpty() && GameLanguages.validCode(language))
            text.append("g_language ").append(language).append('\n');

        String name = CONFIG + "-" + profile;
        File destination = new File(appData, name + ".ltx");
        File temporary = File.createTempFile(name, ".tmp", appData);
        try {
            try (FileOutputStream stream = new FileOutputStream(temporary)) {
                stream.write(text.toString().getBytes(StandardCharsets.UTF_8));
            }
            if (!temporary.renameTo(destination) &&
                    !(File.separatorChar == '\\' && destination.isFile() &&
                            destination.delete() && temporary.renameTo(destination)))
                throw new IOException("Cannot replace " + destination.getName());
        } finally {
            if (temporary.exists()) temporary.delete();
        }
        result.add("-ltx");
        result.add(name);
        return result.toArray(new String[0]);
    }

    static Map<String, String> savedOptions(File root, String[] arguments) throws IOException {
        return readOptions(baseConfig(root, baseConfigName(arguments)));
    }

    private static File baseConfig(File root, String name) {
        File config = new File(new File(root, "_appdata_"), name + ".ltx");
        return config.isFile() ? config : new File(root, name + ".ltx");
    }

    private static String baseConfigName(String[] arguments) {
        String base = "user";
        for (int i = 0; i < arguments.length; i++) {
            if (!arguments[i].equals("-ltx"))
                continue;
            if (++i == arguments.length || !arguments[i].matches("[A-Za-z0-9_-]{1,60}(?:\\.ltx)?")
                    || arguments[i].startsWith(CONFIG + "-"))
                throw new IllegalArgumentException("-ltx");
            base = arguments[i].replaceFirst("\\.ltx$", "");
        }
        return base;
    }

    private static Map<String, String> readOptions(File config) throws IOException {
        Map<String, String> values = new HashMap<>();
        if (!config.isFile())
            return values;
        // The commands and their numeric values are ASCII even in a legacy ANSI config.
        try (BufferedReader reader = new BufferedReader(new InputStreamReader(
                new FileInputStream(config), StandardCharsets.ISO_8859_1))) {
            for (String line; (line = reader.readLine()) != null; ) {
                String[] fields = line.split(";", 2)[0].trim().split("\\s+", 2);
                if (fields.length == 2)
                    values.put(fields[0].toLowerCase(Locale.ROOT), fields[1].trim());
            }
        }
        return values;
    }
}
